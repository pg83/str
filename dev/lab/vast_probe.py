#!/usr/bin/env python3
"""Run the static fleet probe on Vast.ai hosts and collect validated fleet.py inputs."""
import argparse
import collections
import json
import lzma
import os
import re
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

import fleet
import lab
import objective
from run import tag_name

API = 'https://console.vast.ai/api'
PROBE = lab.ROOT / '.build/lab_probe'
DEFAULT_IMAGE = 'ubuntu:24.04'
SSH_ONSTART = (
    'command -v sshd >/dev/null 2>&1 || '
    '(export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq openssh-server >/dev/null); '
    'mkdir -p /run/sshd; pgrep -x sshd >/dev/null 2>&1 || /usr/sbin/sshd'
)
SSH_KEY = Path.home() / '.ssh/id_ed25519'

def api_key():

    if os.environ.get('VAST_API_KEY'):
        return os.environ['VAST_API_KEY'].strip()

    for p in (lab.RUNS / 'vast_api_key', Path.home() / '.vast_api_key'):

        if p.is_file():
            return p.read_text().strip()
    raise SystemExit('Set VAST_API_KEY or write key to .lab/vast_api_key or ~/.vast_api_key')

def vapi(path, method='GET', body=None, version='v0'):
    url = f'{API}/{version}/{path}'
    data = json.dumps(body).encode() if body is not None else None
    headers = {
        'Authorization': 'Bearer ' + api_key(),
        'Content-Type': 'application/json',
        'User-Agent': 'str-lab/1.0',
    }

    for attempt in range(7):
        req = urllib.request.Request(url, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=30) as resp:
                raw = resp.read()
                return json.loads(raw) if raw else {}
        except urllib.error.HTTPError as exc:
            msg = exc.read(1024).decode(errors='replace')

            if exc.code in (429, 500, 502, 503, 504) and attempt < 6:
                time.sleep(min(15.0, 2.0 * (attempt + 1)))
                continue
            raise RuntimeError(f'{method} {url}: {exc.code} {msg}') from exc
        except (urllib.error.URLError, TimeoutError):

            if attempt == 6:
                raise
            time.sleep(min(15.0, 2.0 * (attempt + 1)))

def list_instances():
    return vapi('instances/', version='v1').get('instances', [])

def get_instance(iid):

    for inst in list_instances():

        if inst.get('id') == iid:
            return inst
    return None

def destroy_instance(iid):

    for attempt in range(4):
        try:
            vapi(f'instances/{iid}/', method='DELETE')
            return True
        except Exception as exc:

            if attempt == 3:
                print(f'WARNING: failed to destroy Vast instance {iid}: {exc}', file=sys.stderr)
                return False
            time.sleep(2)
    return False

def search_offers(max_dph=0.35, cpu_regex='', full_only=False, min_cores=2, min_ram_gb=4):
    # Query in narrow dph_total bands so Vast's 500-row API cap does not hide offers.
    edges = [0.0, 0.06, 0.10, 0.15, 0.22, 0.32, 0.45, 0.65, 0.90, 1.25, 2.00]
    cuts = [e for e in edges if e < max_dph] + [float(max_dph)]
    seen = {}

    for lo, hi in zip(cuts, cuts[1:]):
        body = {
            'limit': 1000,
            'type': 'on-demand',
            'order': [['dph_total', 'asc']],
            'dph_total': {'gte': lo, 'lte': hi},
            'verified': {'in': [True, False]},
            'rentable': {'eq': True},
            'rented': {'eq': False},
        }

        for o in vapi('bundles/', method='POST', body=body).get('offers', []):
            seen[o['id']] = o

    offers = sorted(seen.values(), key=lambda x: x.get('dph_total', 999))
    rx = re.compile(cpu_regex, re.I) if cpu_regex else None
    out = []

    for o in offers:
        cpu = (o.get('cpu_name') or '').strip()

        if rx and not rx.search(cpu):
            continue
        eff = float(o.get('cpu_cores_effective') or 0)
        tot = float(o.get('cpu_cores') or 1)
        ram_gb = float(o.get('cpu_ram') or 0) / 1024.0

        if eff < min_cores or ram_gb < min_ram_gb:
            continue

        if full_only and eff < tot * 0.9:
            continue
        out.append(o)
    return out

def ssh_base(host, port):
    return [
        'ssh', '-i', str(SSH_KEY),
        '-o', 'BatchMode=yes',
        '-o', 'StrictHostKeyChecking=no',
        '-o', 'UserKnownHostsFile=/dev/null',
        '-o', 'ConnectTimeout=10',
        '-o', 'ServerAliveInterval=15',
        '-o', 'ServerAliveCountMax=8',
        '-p', str(port),
        f'root@{host}',
    ]

def wait_ssh(iid, timeout=240):
    deadline = time.time() + timeout
    last_status = None

    while time.time() < deadline:
        inst = get_instance(iid)

        if not inst:
            raise RuntimeError(f'instance {iid} disappeared')
        status = inst.get('actual_status') or inst.get('cur_state') or '?'
        msg = inst.get('status_msg') or ''
        host = inst.get('ssh_host')
        port = inst.get('ssh_port')

        if status != last_status:
            print(f'[{iid}] status={status} ssh={host}:{port}', flush=True)
            last_status = status

        if 'Error response from daemon' in msg or 'manifest unknown' in msg:
            raise RuntimeError(f'instance {iid} image error: {msg.strip()}')

        if status in ('exited', 'error', 'offline'):
            raise RuntimeError(f'instance {iid} entered terminal status {status}: {msg}')

        if status == 'running' and host and port:
            res = subprocess.run(
                ssh_base(host, port) + ['echo READY'],
                capture_output=True, text=True, timeout=20,
            )

            if res.returncode == 0 and 'READY' in res.stdout:
                return host, int(port)
        time.sleep(12)
    raise RuntimeError(f'instance {iid} did not become SSH-ready within {timeout}s')

def upload_probe(host, port):
    lab.verify_bench_binary(PROBE / 'bench')
    cmd_remote = 'rm -rf /tmp/str-probe && mkdir -p /tmp/str-probe && tar -xzf - -C /tmp/str-probe'
    p_tar = subprocess.Popen(
        ['tar', '-czf', '-', '-h', '-C', str(PROBE), 'bench', 'workload.bin'],
        stdout=subprocess.PIPE,
    )
    p_ssh = subprocess.Popen(
        ssh_base(host, port) + [cmd_remote],
        stdin=p_tar.stdout, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
    )
    p_tar.stdout.close()
    _, err = p_ssh.communicate(timeout=240)
    p_tar.wait(timeout=30)

    if p_tar.returncode != 0 or p_ssh.returncode != 0:
        raise RuntimeError(f'upload failed: tar={p_tar.returncode} ssh={p_ssh.returncode} {err.decode(errors="replace")}')

def _parse_cpu_list(spec):
    out = []

    for part in spec.strip().split(','):
        part = part.strip()

        if not part:
            continue

        if '-' in part:
            lo, hi = part.split('-', 1)
            out.extend(range(int(lo), int(hi) + 1))
        else:
            out.append(int(part))
    return out

def detect_topology(host, port):
    script = (
        'awk -F": *" \'/^model name/{print "MODEL=" $2; exit}\' /proc/cpuinfo; '
        'grep -qw hypervisor /proc/cpuinfo && echo "HV=1" || echo "HV=0"; '
        'awk \'/^Cpus_allowed_list:/{print "ALLOWED=" $2; exit}\' /proc/self/status; '
        'cg=$(cat /sys/fs/cgroup/cpu.max 2>/dev/null || echo max); '
        'echo "CGROUP=$cg"; '
        'for c in $(seq 0 511); do '
        '  [ -d "/sys/devices/system/cpu/cpu$c" ] || continue; '
        '  ct=-1; [ -r "/sys/devices/system/cpu/cpu$c/topology/core_type" ] && '
        '    ct=$(cat "/sys/devices/system/cpu/cpu$c/topology/core_type"); '
        '  l2=-1; [ -r "/sys/devices/system/cpu/cpu$c/cache/index2/size" ] && '
        '    l2=$(cat "/sys/devices/system/cpu/cpu$c/cache/index2/size"); '
        '  l3=-1; [ -r "/sys/devices/system/cpu/cpu$c/cache/index3/shared_cpu_list" ] && '
        '    l3=$(cat "/sys/devices/system/cpu/cpu$c/cache/index3/shared_cpu_list"); '
        '  sib=$(cat "/sys/devices/system/cpu/cpu$c/topology/thread_siblings_list" 2>/dev/null || echo "$c"); '
        '  echo "CPU=$c:$ct:$l2:$sib:$l3"; '
        'done'
    )
    res = subprocess.run(ssh_base(host, port) + [script], capture_output=True, text=True, check=True, timeout=30)
    model = ''
    hypervisor = False
    cgroup_cpus = None
    allowed_filter = None
    by_type = {}
    by_l2 = {}
    has_smt = {}
    sib_of = {}
    l3_of = {}
    allowed = []

    for line in res.stdout.splitlines():

        if line.startswith('MODEL='):
            model = line[6:].strip()
        elif line.startswith('HV='):
            hypervisor = line[3:].strip() == '1'
        elif line.startswith('ALLOWED='):
            allowed_filter = set(_parse_cpu_list(line[8:]))
        elif line.startswith('CGROUP='):
            parts = line[7:].strip().split()

            if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit() and int(parts[1]) > 0:
                cgroup_cpus = int(parts[0]) / float(parts[1])
        elif line.startswith('CPU='):
            c_s, ct_s, l2_s, sib_s, l3_s = line[4:].split(':', 4)
            c = int(c_s)

            if allowed_filter is not None and c not in allowed_filter:
                continue
            ct = int(ct_s, 0)
            allowed.append(c)
            by_type.setdefault(str(ct), []).append(c)
            by_l2.setdefault(l2_s.strip(), []).append(c)
            sibs = [s for s in _parse_cpu_list(sib_s) if allowed_filter is None or s in allowed_filter]
            has_smt[c] = len(sibs) > 1
            sib_of[c] = ','.join(map(str, sorted(sibs))) if sibs else str(c)
            l3_of[c] = l3_s.strip()
    return {
        'model': model, 'hypervisor': hypervisor, 'allowed': allowed, 'by_type': by_type, 'by_l2': by_l2,
        'has_smt': has_smt, 'sib_of': sib_of, 'l3_of': l3_of, 'cgroup_cpus': cgroup_cpus,
    }

def _cap_workers_for_cgroup(cpus, topo):
    """Select a subset of physical cores whose total threads fit inside cgroup cpu.max."""
    cg = topo.get('cgroup_cpus')

    if cg is None or cg >= len(cpus) * 0.92:
        return None
    budget = max(2, int(cg * 0.88))
    l3_of = topo.get('l3_of', {})
    sib_of = topo.get('sib_of', {})
    has_smt = topo.get('has_smt', {})
    first_l3 = l3_of.get(cpus[0], '')
    # Prefer physical cores sharing cpu0's L3 domain so cache contention stays realistic.
    ordered = sorted(cpus, key=lambda c: (0 if l3_of.get(c, '') == first_l3 else 1, c))
    seen_sib = set()
    chosen = []
    threads = 0

    for c in ordered:
        key = sib_of.get(c, str(c))

        if key in seen_sib:
            continue
        need = 2 if has_smt.get(c) else 1

        if chosen and threads + need > budget:
            break
        seen_sib.add(key)
        chosen.append(c)
        threads += need
    return chosen

def run_single(host, port, cpu_arg=None, workers_arg=None, timeout=1800):
    warg = workers_arg if workers_arg else 'auto'
    args = f'./bench --workload workload.bin --workers {warg} --smt 1 --parallel 1 --validate --trace'

    if cpu_arg is not None:
        args += f' --cpu {int(cpu_arg)}'
    cmd = f'cd /tmp/str-probe && chmod +x bench && {args}'
    res = subprocess.run(ssh_base(host, port) + [cmd], capture_output=True, timeout=timeout)

    if res.returncode != 0:
        tail = (res.stderr or res.stdout)[-1000:].decode(errors='replace')
        raise RuntimeError(f'bench exited {res.returncode}: {tail}')
    return res.stdout

def probe_offer(offer_id, tag, runs=2, image=DEFAULT_IMAGE, disk=10, hybrid_split=True, slug_override='', reject_hv=False):
    import rules
    sigs_path = PROBE / 'sigs.json'

    if not (PROBE / 'bench').is_file() or not (PROBE / 'workload.bin').is_file() or not sigs_path.is_file():
        raise SystemExit('Build lab_probe and lab_probe_sigs first: ./build lab_probe lab_probe_sigs')
    sources = rules.Sources(lab.ROOT)
    out_dir = lab.RUNS / tag / 'probes'
    out_dir.mkdir(parents=True, exist_ok=True)

    payload = {
        'image': image,
        'runtype': 'ssh',
        'disk': disk,
        'onstart': SSH_ONSTART,
        'cancel_unavail': True,
        'label': f'str-{tag}-{offer_id}',
    }

    created = vapi(f'asks/{offer_id}/', method='PUT', body=payload)

    if not created.get('success'):
        raise RuntimeError(f'failed to create instance on offer {offer_id}: {created}')
    iid = int(created['new_contract'])
    print(f'Created Vast instance {iid} from offer {offer_id} (tag={tag})', flush=True)

    saved = []
    t0 = time.time()
    try:
        host, port = wait_ssh(iid)
        topo = detect_topology(host, port)
        model = topo['model']
        by_type = topo['by_type']
        base_slug = slug_override or fleet.clean_slug(model)
        print(f'[{iid}] model={model!r} slug={base_slug} hv={int(topo["hypervisor"])} allowed={len(topo["allowed"])} cgroup={topo["cgroup_cpus"]} core_types={ {k: len(v) for k, v in by_type.items()} }', flush=True)

        if reject_hv and topo['hypervisor']:
            raise RuntimeError(f'rejecting hypervisor VM (hv=1) for {model!r} on offer {offer_id}')
        upload_probe(host, port)
        print(f'[{iid}] uploaded bench + workload.bin in {time.time() - t0:.1f}s', flush=True)

        # Build execution plan: split P-cores and E-cores on hybrid Intel CPUs
        # via core_type (0x40 vs 0x20) or L2 cache size / SMT asymmetry.
        plans = []

        if hybrid_split and '64' in by_type and '32' in by_type:
            p_cpus, e_cpus = by_type['64'], by_type['32']
            p_use = _cap_workers_for_cgroup(p_cpus, topo) or p_cpus
            e_use = _cap_workers_for_cgroup(e_cpus, topo) or e_cpus
            plans.append((f'{base_slug}-p-vast', p_use[0], ','.join(map(str, p_use)), 'P-core'))
            plans.append((f'{base_slug}-e-vast', e_use[0], ','.join(map(str, e_use)), 'E-core'))
        elif hybrid_split and len(topo.get('by_l2', {})) == 2 and '-1' not in topo['by_l2']:
            groups = list(topo['by_l2'].values())
            # P-cores either have SMT or lower CPU IDs on Intel hybrid.
            groups.sort(key=lambda cs: (not any(topo['has_smt'].get(c) for c in cs), cs[0]))
            p_cpus, e_cpus = groups[0], groups[1]
            p_use = _cap_workers_for_cgroup(p_cpus, topo) or p_cpus
            e_use = _cap_workers_for_cgroup(e_cpus, topo) or e_cpus
            plans.append((f'{base_slug}-p-vast', p_use[0], ','.join(map(str, p_use)), 'P-core'))
            plans.append((f'{base_slug}-e-vast', e_use[0], ','.join(map(str, e_use)), 'E-core'))
        else:
            capped = _cap_workers_for_cgroup(topo['allowed'], topo)

            if capped:
                plans.append((f'{base_slug}-vast', capped[0], ','.join(map(str, capped)), 'all-capped'))
            else:
                plans.append((f'{base_slug}-vast', None, None, 'all'))

        for slug, cpu_arg, workers_arg, label in plans:

            for r in range(1, runs + 1):
                tr0 = time.time()
                print(f'[{iid}] {slug} [{label}] run {r}/{runs} (cpu={cpu_arg})...', flush=True)
                data = run_single(host, port, cpu_arg=cpu_arg, workers_arg=workers_arg)

                if b'V done bad=0' not in data.splitlines():
                    raise RuntimeError(f'{slug} run {r} failed validation')
                fname = f'{slug}.r{r}-{iid}.txt.xz'
                with tempfile.TemporaryDirectory(dir=out_dir) as tmp:
                    tp = Path(tmp) / fname
                    tp.write_bytes(lzma.compress(data, preset=6))
                    run = objective.Run(tp)
                    errs = rules.validate_run(sources, run, sigs_path=sigs_path)

                    if errs:
                        raise RuntimeError(f'{fname} failed validate_run:\n  ' + '\n  '.join(errs))
                    dst = out_dir / fname
                    tp.replace(dst)
                pb = next((l.decode() for l in data.splitlines() if l.startswith(b'PB phase=all ')), '')
                print(f'[{iid}] saved {fname} in {time.time() - tr0:.1f}s ({pb})', flush=True)
                saved.append(str(dst))
    finally:
        print(f'[{iid}] destroying instance (elapsed {time.time() - t0:.1f}s)...', flush=True)
        destroy_instance(iid)
    return saved

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)

    p_off = sub.add_parser('offers', help='list rentable Vast.ai offers grouped by CPU')
    p_off.add_argument('--max-dph', type=float, default=0.40)
    p_off.add_argument('--cpu', default='', help='regex filter on cpu_name')
    p_off.add_argument('--full-only', action='store_true', help='require >=90%% of host CPU cores')

    p_run = sub.add_parser('run', help='rent one offer, run bench, validate, destroy instance')
    p_run.add_argument('--offer', type=int, required=True)
    p_run.add_argument('--tag', type=tag_name, required=True)
    p_run.add_argument('--runs', type=int, default=2)
    p_run.add_argument('--image', default=DEFAULT_IMAGE)
    p_run.add_argument('--disk', type=int, default=10)
    p_run.add_argument('--no-hybrid-split', action='store_true')
    p_run.add_argument('--no-hv', action='store_true', help='abort immediately if host reports hypervisor bit in /proc/cpuinfo')
    p_run.add_argument('--slug', default='')

    p_cl = sub.add_parser('cleanup', help='destroy all running Vast.ai instances')
    p_cl.add_argument('--apply', action='store_true', help='actually destroy (default dry-run)')

    args = ap.parse_args()

    if args.cmd == 'offers':
        offers = search_offers(max_dph=args.max_dph, cpu_regex=args.cpu, full_only=args.full_only)
        by_cpu = collections.defaultdict(list)

        for o in offers:
            by_cpu[(o.get('cpu_name') or '?').strip()].append(o)

        for cpu, items in sorted(by_cpu.items(), key=lambda kv: min(x['dph_total'] for x in kv[1])):
            best = min(items, key=lambda x: x['dph_total'])
            print(f"{len(items):3d}x  ${best['dph_total']:.3f}/hr  eff={best.get('cpu_cores_effective', 0):4.1f}/{best.get('cpu_cores', 0):2d}c  "
                  f"ram={best.get('cpu_ram', 0) / 1024:4.0f}G  id={best['id']:8d}  {cpu}")
        return 0

    if args.cmd == 'cleanup':
        insts = list_instances()

        if not insts:
            print('No Vast.ai instances running.')
            return 0

        for inst in insts:
            print(f"id={inst['id']} status={inst.get('actual_status')} dph=${inst.get('dph_total', 0):.3f} cpu={inst.get('cpu_name')} label={inst.get('label')}")

            if args.apply:
                destroy_instance(inst['id'])
        return 0

    if args.cmd == 'run':
        saved = probe_offer(
            args.offer, args.tag, runs=args.runs, image=args.image,
            disk=args.disk, hybrid_split=not args.no_hybrid_split, slug_override=args.slug,
            reject_hv=args.no_hv,
        )
        print(f'Done: {len(saved)} validated probe(s) saved.')
        return 0
    return 0

if __name__ == '__main__':
    sys.exit(main())
