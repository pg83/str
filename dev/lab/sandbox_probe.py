#!/usr/bin/env python3
"""Run the static fleet probe on Yandex Sandbox and collect fleet.py inputs."""
import argparse
import csv
import json
import lzma
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from dataclasses import dataclass
from pathlib import Path

import fleet
import lab
import objective
from run import tag_name

SANDBOX = 'https://sandbox.yandex-team.ru'
API = SANDBOX + '/api/v1.0/'
PROXY = 'https://proxy.sandbox.yandex-team.ru/'
PROBE = lab.ROOT / '.build/lab_probe'
# Four cores normally select MULTISLOT. Single-slot Linux hosts can also run
# our static x86-64 binary, including E5645 (no AVX). MULTISLOT_L needs more quota.
POOL = 'GENERIC & LINUX'
OUTPUT = 'str-probe.txt'
FAILED = {'EXCEPTION', 'FAILURE', 'DELETED', 'NO_RES', 'TIMEOUT', 'STOPPED', 'EXPIRED', 'SUSPENDED',
          'DRAFT', 'NOT_RELEASED'}

# RUN_SCRIPT_2 substitutes {resource} and executes in a fresh script directory.
# Let bench choose its first CPU from sched_getaffinity (CPU 0 can be absent).
COMMAND = r"""set -eu
tar -xzf "{resource}" bench workload.bin
chmod +x bench
grep -m1 '^model name' /proc/cpuinfo > str-probe.txt
rc=0
./bench --workload workload.bin --workers auto --smt 1 --parallel 1 --validate --trace >> str-probe.txt || rc=$?
# Sandbox removes the working directory on failure. Keep diagnostics in script_run.out.log.
grep -E '^(model name|H |V |PB phase=all )' str-probe.txt
test "$rc" -eq 0
grep -qx 'V done bad=0' str-probe.txt
"""

def token():

    if os.environ.get('SANDBOX_TOKEN'):
        return os.environ['SANDBOX_TOKEN']

    for path in (Path.home() / '.sandbox/token', Path.home() / '.ya_token'):

        if path.is_file():
            return path.read_text().strip()
    raise SystemExit('Set SANDBOX_TOKEN or run ya whoami --save-token')

def request(url, method='GET', body=None):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(url, data=data, method=method, headers={
        'User-Agent': 'str-lab/1.0', 'Content-Type': 'application/json',
        'X-Request-Id': str(uuid.uuid4()), 'X-Read-Preference': 'PRIMARY',
    })
    req.add_unredirected_header('Authorization', 'OAuth ' + token())

    for attempt in range(4):
        try:
            with urllib.request.urlopen(req, timeout=60) as response:
                return response.read()
        except urllib.error.HTTPError as exc:

            if method != 'GET' or exc.code not in (429, 502, 503, 504) or attempt == 3:
                raise RuntimeError(f'{method} {url}: {exc.code} {exc.read(1024).decode(errors="replace")}') from exc
        except (urllib.error.URLError, TimeoutError):

            if method != 'GET' or attempt == 3:
                raise
        time.sleep(2 ** attempt)

def api(route, method='GET', body=None, **params):
    query = '?' + urllib.parse.urlencode(params) if params else ''
    return json.loads(request(API + route + query, method, body))

@dataclass
class Platform:
    model: str
    ncpu: int = 0
    multi: int = 0
    single: int = 0

    def ram_gib(self):
        # Two 64 MiB class buffers and trace memory per worker or SMT loader.
        # The 254-thread EPYC probes peaked at 51.4 GiB. Allow 224 MiB per
        # logical CPU plus 512 MiB for the parent, workload and executor.
        return max(4, (224 * self.ncpu + 512 + 1023) // 1024)

def platforms():
    """Keep the most specific CPU tag, e.g. INTEL_E5_2660V4 over INTEL_E5_2660."""
    hosts = {}
    offset = 0

    while True:
        page = api('client', alive='true', tags=POOL + ' & LXC & ~MULTISLOT_L',
                   fields='cpu,tags,ncpu', limit=10000, offset=offset)

        for host in page['items']:
            tags = [t for t in host['tags'] if t.startswith(('AMD_', 'INTEL_'))]

            if tags and host['ncpu'] >= 4:
                platform = hosts.setdefault(max(tags, key=len), Platform(host['cpu']))
                platform.ncpu = max(platform.ncpu, host['ncpu'])

                if 'MULTISLOT' in host['tags']:
                    platform.multi += 1
                else:
                    platform.single += 1
        offset += len(page['items'])

        if offset >= page['total'] or not page['items']:
            break
    return hosts

def pack(path):
    lab.verify_bench_binary(PROBE / 'bench')
    with tarfile.open(path, 'w:gz', dereference=True, compresslevel=1) as archive:

        for name in ('bench', 'workload.bin'):
            archive.add(PROBE / name, arcname=name, recursive=False)

def upload(owner):
    env = os.environ.copy()

    if not shutil.which('ld.lld'):
        toolchain = subprocess.check_output(['ya', 'tool', '--print-toolchain-path', 'lld'], text=True).strip()
        env['PATH'] = str(Path(toolchain) / 'bin') + os.pathsep + env['PATH']
    subprocess.run([lab.ROOT / 'build', '-j4', 'lab_probe', 'lab_probe_sigs'], cwd=lab.ROOT, env=env, check=True)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / 'str-probe.tar.gz'
        pack(path)
        cmd = ['ya', 'upload', '--json-output', '--owner', owner, '--ttl', '7', '-d', 'str fleet probe']
        info = json.loads(subprocess.check_output([*cmd, path], cwd=lab.ROOT))
        return int(info['resource_id'])

def task_spec(resource, tag, slot, cpu, owner, platform):
    requirements = {'cores': 4, 'client_tags': POOL}

    if platform:
        single = ' & ~MULTISLOT' if not platform.multi else ''
        requirements['client_tags'] += single + ' & ' + cpu
        requirements['ram'] = platform.ram_gib() << 30  # REST uses bytes
    fields = {
        'resource_select': 'id', 'resource': resource, 'cmdline': COMMAND,
        'save_as_resource': {OUTPUT: 'OTHER_RESOURCE'}, 'resources_ttl': '30',
    }

    return {
        'type': 'RUN_SCRIPT_2', 'owner': owner,
        'description': f'str fleet {tag} #{slot} {cpu or "any CPU"}',
        'kill_timeout': 3600,
        'requirements': requirements,
        'custom_fields': [{'name': k, 'value': v} for k, v in fields.items()],
    }

def submit(args, path):

    if args.runs < 1:
        raise SystemExit('--runs must be positive')

    if not args.dry_run and path.parent.exists():
        raise SystemExit(f'{path.parent} already exists. Use collect or choose a fresh tag.')
    cpus = [None]
    hosts = {}

    if args.all_cpus or args.cpu:
        hosts = platforms()

        if not hosts:
            raise SystemExit('No eligible CPU tags. Omit --all-cpus for untargeted probes.')
        cpus = sorted(hosts) if args.all_cpus else list(dict.fromkeys(args.cpu))

        for cpu in cpus:

            if cpu not in hosts:
                raise SystemExit(f'No eligible clients for {cpu}. Run platforms for the available tags.')
    tasks = [{'cpu': cpu, 'wave': w} for w in range(args.runs) for cpu in cpus]

    if args.dry_run:

        for slot, task in enumerate(tasks, 1):
            cpu = task['cpu']
            print(json.dumps(task_spec(None, args.tag, slot, cpu, args.owner, hosts.get(cpu))))
        return
    owner = args.owner or api('user/current')['login']
    resource = upload(owner)
    sigs_path = PROBE / 'sigs.json'
    sigs_manifest = objective.load_kernel_sigs(lab.ROOT, sigs_path=sigs_path if sigs_path.is_file() else None)
    state = {'tasks': tasks, 'resource': resource, 'owner': owner,
             'code_sig': sigs_manifest['code_sig'],
             'ours_sig': sigs_manifest['ours_sig'],
             'glibc_sig': sigs_manifest.get('glibc_sig', ''),
             'workload_sig': fleet.sha256_file(PROBE / 'workload.bin')}
    path.parent.mkdir(parents=True)
    fleet.save_manifest(state, path)
    print(f"Input resource {state['resource']}", flush=True)

    def start_batch(batch_items):
        ids = []

        for slot, task in batch_items:
            cpu = task['cpu']
            spec = task_spec(state['resource'], args.tag, slot, cpu, owner, hosts.get(cpu))
            draft = api('task', 'POST', spec)
            task['id'] = draft['id']
            ids.append(task['id'])
            fleet.save_manifest(state, path)
            print(f"{task['cpu'] or 'any'}  {SANDBOX}/task/{task['id']}", flush=True)
        failed = set(ids)

        for i in range(0, len(ids), 100):
            started = api('batch/tasks/start', 'PUT', {'id': ids[i:i + 100]})

            for result in started:

                if result['status'] == 'SUCCESS':
                    failed.discard(result['id'])
                else:
                    print(result, file=sys.stderr)

        if failed:
            print(f'Could not confirm start for {sorted(failed)}', file=sys.stderr)
        return failed

    if args.detach:
        failed = start_batch(list(enumerate(tasks, 1)))
        return int(bool(failed))

    # Run one wave at a time (<=1 task per CPU tag per wave) to avoid self-collision on the same Sandbox host.
    rc = 0

    for w in range(args.runs):
        wave_items = [(slot, task) for slot, task in enumerate(tasks, 1) if task.get('wave', 0) == w]

        if args.runs > 1:
            print(f'=== Wave {w + 1}/{args.runs} ({len(wave_items)} task(s)) ===', flush=True)
        failed = start_batch(wave_items)
        wave_rc = collect(path, wait=True)
        rc = rc or int(bool(failed)) or wave_rc
    return rc

MAX_STOLEN = 0.30


def mean_stolen_of(data):
    vals = []

    for raw in data.splitlines():

        if not raw.startswith(b'PB ') or b'phase=all' in raw:
            continue

        for tok in raw.split()[1:]:

            if tok.startswith(b'stolen_ppm='):
                vals.append(int(tok.split(b'=', 1)[1]))
                break
    return (sum(vals) / len(vals) / 1e6) if vals else None


def download(task, state, out, sources):
    import rules
    resources = api(f"task/{task['id']}/resources")['items']
    matches = [r for r in resources if r['type'] == 'OTHER_RESOURCE' and r['state'] == 'READY'
               and Path(r['file_name']).name == OUTPUT]

    if len(matches) != 1:
        raise ValueError(f'expected one ready {OUTPUT}, found {len(matches)}')
    resource = matches[0]['id']
    header, _, data = request(PROXY + str(resource)).partition(b'\n')

    if not header.startswith(b'model name') or b':' not in header:
        raise ValueError('missing CPU model')
    model = header.split(b':', 1)[1].decode().strip()
    slug = fleet.clean_slug(model)

    if not slug or b'V done bad=0' not in data.splitlines():
        raise ValueError('missing model name or validation failed')
    stolen = mean_stolen_of(data)

    if stolen is not None and stolen > MAX_STOLEN:
        raise ValueError(f'CPU contention too high (mean_stolen={stolen:.3f} > {MAX_STOLEN:.2f})')
    out.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        path = Path(tmp) / f"{slug}-sb.{task['id']}.txt.xz"
        path.write_bytes(lzma.compress(data))
        run = objective.Run(path)

        for key in ('code_sig', 'ours_sig', 'glibc_sig', 'workload_sig'):

            if state.get(key) and run.meta.get(key) != state[key]:
                raise ValueError(f'{key} differs from submitted probe')
        sigs_path = PROBE / 'sigs.json'
        errors = rules.validate_run(sources, run, sigs_path=sigs_path if sigs_path.is_file() else None)

        if errors:
            raise ValueError('\n'.join(errors))
        path.replace(out / path.name)
    task.update(output=path.name, result_resource=resource, model=model, config=run.config,
                sha256=fleet.sha256_file(out / path.name))

    if stolen is not None:
        task['mean_stolen'] = round(stolen, 4)

def collected(task, out):

    if not task.get('output'):
        return False
    path = out / task['output']
    return path.is_file() and fleet.sha256_file(path) == task.get('sha256')

def write_summary(out, tasks):
    with (out.parent / 'summary.tsv').open('w', newline='') as f:
        rows = csv.writer(f, delimiter='\t', lineterminator='\n')
        rows.writerow(('Task', 'Host', 'Model', 'Config', 'Facts', 'Physical', 'SMT', 'Stolen', 'Bad', 'Slots', 'glibc best'))

        for task in tasks:
            lines = lab.parse(out / task['output'])
            host = next(x for x in lines if x['kind'] == 'H')
            bad = next(x['bad'] for x in lines if x['kind'] == 'V' and 'bad' in x)
            slots = [x for x in lines if x['kind'] == 'W']
            stolen = task.get('mean_stolen', '')
            rows.writerow((f"{SANDBOX}/task/{task['id']}", task['host'], task['model'], task['config'],
                           host['facts'], host.get('phys'), host.get('smt'), stolen, bad, len(slots),
                           sum(x.get('best', '').endswith('_glibc') for x in slots)))

def collect(path, wait):
    import rules
    state = json.loads(path.read_text())
    tasks = state['tasks']
    out = path.parent / 'probes'
    sources = None
    displayed = {}

    while True:
        pending = {t['id']: t for t in tasks if 'id' in t and not collected(t, out)}
        running = False
        ids = list(pending)

        for i in range(0, len(ids), 100):
            batch = ids[i:i + 100]
            rows = api('task', id=','.join(map(str, batch)), limit=len(batch), fields='id,status,execution.client')
            missing = set(batch) - {row['id'] for row in rows['items']}

            if missing:
                raise RuntimeError(f'Sandbox did not return task(s) {sorted(missing)}')

            for row in rows['items']:
                task = pending[row['id']]
                status = row['status']
                task.update(status=status, host=(row.get('execution.client') or {}).get('id'))

                if status == 'SUCCESS':

                    if sources is None:
                        sources = rules.Sources(lab.ROOT)
                    try:
                        download(task, state, out, sources)
                    except (OSError, ValueError, RuntimeError) as exc:
                        print(f"{task['id']}: {exc}", file=sys.stderr)
                elif status not in FAILED:
                    running = True
        fleet.save_manifest(state, path)

        for i, task in enumerate(tasks):

            if displayed.get(i) != task:
                print(task.get('id', '-'), task['cpu'] or 'any', task.get('host') or '-',
                      task.get('status', 'UNSUBMITTED'), task.get('output', ''), flush=True)
                displayed[i] = task.copy()

        if not wait or not running:
            break
        time.sleep(30)
    submitted = [t for t in tasks if 'id' in t]
    ready = [t for t in submitted if collected(t, out)]
    write_summary(out, ready)
    print(f'{len(ready)}/{len(submitted)} validated probes in {out}')
    return int(len(ready) != len(submitted))

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('platforms', help='show live CPU tags, models and host counts')
    run = sub.add_parser('run', help='build once, upload and launch probes')
    run.add_argument('--tag', type=tag_name, required=True)
    group = run.add_mutually_exclusive_group()
    group.add_argument('--cpu', action='append', help='CPU tag from platforms (repeatable)')
    group.add_argument('--all-cpus', action='store_true', help='one group per live CPU tag')
    run.add_argument('--runs', type=int, default=1, help='probes per tag (default 1)')
    run.add_argument('--owner', help='Sandbox quota owner')
    run.add_argument('--dry-run', action='store_true', help='print planned tasks without submitting')
    run.add_argument('--detach', action='store_true', help='return after scheduling')
    fetch = sub.add_parser('collect', help='download validated outputs from an existing run')
    fetch.add_argument('--tag', type=tag_name, required=True)
    fetch.add_argument('--wait', action='store_true', help='poll until tasks finish')
    args = parser.parse_args()

    if args.command == 'platforms':
        print(f'{"CPU tag":24} {"Model":18} {"Multi":>6} {"Single":>6} {"RAM GiB":>8}')

        for cpu, host in sorted(platforms().items()):
            print(f'{cpu:24} {host.model:18} {host.multi:6} {host.single:6} {host.ram_gib():8}')
        return
    path = lab.RUNS / args.tag / 'sandbox.json'

    if args.command == 'run':
        return submit(args, path)
    return collect(path, args.wait)

if __name__ == '__main__':
    try:
        sys.exit(main())
    except (OSError, RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(str(exc))
