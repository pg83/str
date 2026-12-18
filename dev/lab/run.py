#!/usr/bin/env python3
"""Multi-host runner for dev/lab/bench across local, lab1, lab2, lab3.

Examples:
    dev/lab/run.py --tag r1 --hosts local,lab1,lab2,lab3 --only accept,accept-prims
    dev/lab/run.py --tag f1 --hosts local,lab1,lab2,lab3 --runs 4 --save-fleet
"""
import argparse
import datetime
import gzip
import hashlib
import json
import lzma
import os
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'dev'))
sys.path.insert(0, str(HERE))
import fleet as fleet_cli  # noqa: E402
import objective  # noqa: E402
import rules  # noqa: E402
BUILD = ROOT / '.build/lab'
STATE = '/root/lab/freq.state'
LOCAL_STATE = ROOT / '.lab/freq.state'
fleet_save_lock = threading.Lock()

HOSTS = {
    'local': dict(ssh=None, cpu=2, slug='amd-ryzen-ai-9-hx-370-local', note='AMD Ryzen AI 9 HX 370 (Zen 5, 4c/8t L3)'),
    'lab1': dict(ssh='root@lab1.mesh', cpu=2, slug='intel-xeon-e5-2696-v4-lab1', note='Intel Xeon E5-2696 v4 (Broadwell-EP, 44c/88t)'),
    'lab2': dict(ssh='root@lab2.mesh', cpu=2, slug='intel-xeon-gold-6148-lab2', note='Intel Xeon Gold 6148 (Skylake-SP, 40c/80t, JCC)'),
    'lab3': dict(ssh='root@lab3.mesh', cpu=2, slug='intel-xeon-e5-2690-v4-lab3', note='Intel Xeon E5-2690 v4 (Broadwell-EP, 28c/56t)'),
    'kurma': dict(
        ssh='kurma', remote_dir='/home/pg/.cache/str-bench', cpu=2, workers='0-15', root=False,
        slug='amd-epyc-9654-kurma', note='AMD EPYC 9654 (Zen 4, 96c KVM VM)',
    ),
}


def tag_name(tag):
    if not tag or tag in ('.', '..') or Path(tag).name != tag:
        raise argparse.ArgumentTypeError('expected a single directory name under .lab')
    return tag


def ssh_cmd(host):
    extra = []
    # Inside a wirez container, a host-forwarded tunnel configured as HostName 127.0.0.1
    # is reached via the TUN gateway 10.1.1.2 (-L 10.1.1.2:port:127.0.0.1:port).
    hosts_file = Path('/etc/hosts')
    if hosts_file.exists() and '10.1.1.2 localhost' in hosts_file.read_text(errors='ignore'):
        cfg = subprocess.run(['ssh', '-G', host], capture_output=True, text=True).stdout
        if '\nhostname 127.0.0.1\n' in '\n' + cfg:
            extra = ['-o', 'HostName=10.1.1.2']
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=15', '-o', 'ServerAliveCountMax=12', *extra, host]


def sh(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], check=True, **kw)


def upload_remote(host, remote_dir, binary, workload, bin_name='bench'):
    sh(ssh_cmd(host) + ['mkdir -p %s' % shlex.quote(remote_dir)])
    # Check hashes on remote to avoid re-uploading identical 100 MB workload.bin
    want = {
        bin_name: (binary, hashlib.sha256(binary.read_bytes()).hexdigest()),
        'workload.bin': (workload, hashlib.sha256(workload.read_bytes()).hexdigest()),
        'freq.py': (HERE / 'freq.py', hashlib.sha256((HERE / 'freq.py').read_bytes()).hexdigest()),
    }
    check = subprocess.run(
        ssh_cmd(host) + ['cd %s && sha256sum %s workload.bin freq.py 2>/dev/null || true' % (
            shlex.quote(remote_dir), shlex.quote(bin_name),
        )],
        capture_output=True, text=True).stdout
    have = {}
    for ln in check.splitlines():
        p = ln.split()
        if len(p) == 2:
            have[p[1]] = p[0]
    for rname, (lpath, digest) in want.items():
        if have.get(rname) == digest:
            continue
        cmd = ssh_cmd(host) + ['gzip -d > %s/%s' % (shlex.quote(remote_dir), shlex.quote(rname))]
        p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
        p.communicate(gzip.compress(lpath.read_bytes(), compresslevel=1))
        if p.returncode != 0:
            raise subprocess.CalledProcessError(p.returncode, cmd)
    sh(ssh_cmd(host) + ['chmod +x %s/%s' % (shlex.quote(remote_dir), shlex.quote(bin_name))])


def run_one_host(name, args, binary, workload, info, failed, remote_bin='bench', run_indices=None, skip_upload=False, sources=None):
    if name not in HOSTS:
        failed[name] = 'unknown host %s' % name
        return
    h = HOSTS[name]
    host_dir = ROOT / '.lab' / args.tag / name
    host_dir.mkdir(parents=True, exist_ok=True)
    phases = ['--' + x for x in args.only.split(',')] if args.only else []
    workers = h['workers'] if (args.workers == 'auto' and 'workers' in h) else args.workers
    bargs = ['--cpu', str(h['cpu']), '--workers', workers, '--smt', str(args.smt), '--parallel', str(args.parallel), *phases]
    if args.slots:
        bargs += ['--slots', args.slots]
    if args.selftest:
        bargs += ['--selftest']
    if args.diverse:
        bargs += ['--diverse']
    if args.cold:
        bargs += ['--cold']
    try:
        remote_dir = h.get('remote_dir', '/root/lab/str-bench')
        is_root = h.get('root', True)
        if h['ssh'] and not skip_upload:
            print('%s: syncing %s + workload' % (name, remote_bin), flush=True)
            upload_remote(h['ssh'], remote_dir, binary, workload, bin_name=remote_bin)

        indices = list(range(args.runs)) if run_indices is None else list(run_indices)
        multi = args.runs > 1 or run_indices is not None
        staged_fleet = []
        for run_idx in indices:
            rdir = (host_dir / ('r%d' % run_idx)) if multi else host_dir
            rdir.mkdir(parents=True, exist_ok=True)
            t0 = time.time()
            started = datetime.datetime.now(datetime.timezone.utc).isoformat()
            out_path = rdir / 'out.txt'
            err_path = rdir / 'err.txt'
            print('%s[%d/%d]: starting %s' % (name, run_idx + 1, args.runs, ' '.join(phases) or 'full-plan'), flush=True)

            if not h['ssh']:
                hold = args.clock == 'hold'
                freq_log = rdir / 'freq.log'
                fixed_local = False
                if hold:
                    LOCAL_STATE.parent.mkdir(parents=True, exist_ok=True)
                    fcmd = ['sudo', sys.executable, str(HERE / 'freq.py'), 'fix', '--state', str(LOCAL_STATE)]
                    with open(freq_log, 'w') as fl:
                        fr = subprocess.run(fcmd, stdout=fl, stderr=subprocess.STDOUT)
                    fixed_local = fr.returncode == 0
                try:
                    cmd = [str(binary), '--workload', str(workload), *bargs]
                    with open(out_path, 'w') as o, open(err_path, 'w') as e:
                        rc = subprocess.run(cmd, stdout=o, stderr=e).returncode
                finally:
                    if hold and (fixed_local or LOCAL_STATE.exists()):
                        rcmd = ['sudo', sys.executable, str(HERE / 'freq.py'), 'restore', '--state', str(LOCAL_STATE)]
                        with open(freq_log, 'a') as fl:
                            subprocess.run(rcmd, stdout=fl, stderr=subprocess.STDOUT)
                if rc != 0:
                    raise RuntimeError('bench exited %d (see %s)' % (rc, err_path))
            else:
                hold = args.clock == 'hold' and is_root
                back = 'python3 %s/freq.py restore --state %s >> %s/freq.log 2>&1' % (remote_dir, STATE, remote_dir)
                run_out = '%s/out.%s.%d.txt' % (remote_dir, args.tag, run_idx)
                run_err = '%s/err.%s.%d.txt' % (remote_dir, args.tag, run_idx)
                arg_str = ' '.join(shlex.quote(a) for a in bargs)
                setup = (
                    'trap "%s; exit 129" HUP INT TERM; ' % back +
                    'python3 %s/freq.py fix --state %s > %s/freq.log 2>&1; ' % (remote_dir, STATE, remote_dir)
                ) if hold else ''
                prefix = 'nice -n -5 ' if is_root else ''
                inner = (
                    setup +
                    '%s%s/%s --workload %s/workload.bin %s > %s 2> %s; rc=$?; ' % (
                        prefix, remote_dir, shlex.quote(remote_bin), remote_dir, arg_str,
                        shlex.quote(run_out), shlex.quote(run_err),
                    ) +
                    '%s; exit $rc' % (back if hold else 'true')
                )
                try:
                    rc = subprocess.run(ssh_cmd(h['ssh']) + ['sh -c %s' % shlex.quote(inner)]).returncode
                finally:
                    if hold:
                        subprocess.run(ssh_cmd(h['ssh']) + ['python3 %s/freq.py restore --state %s >> %s/freq.log 2>&1' % (remote_dir, STATE, remote_dir)])
                files = [(run_out, out_path), (run_err, err_path)]
                if hold:
                    files.append(('%s/freq.log' % remote_dir, rdir / 'freq.log'))
                for rfile, lfile in files:
                    p = subprocess.Popen(ssh_cmd(h['ssh']) + ['gzip -c %s 2>/dev/null || true' % shlex.quote(rfile)], stdout=subprocess.PIPE)
                    raw = p.communicate()[0]
                    if p.returncode != 0:
                        raise subprocess.CalledProcessError(p.returncode, p.args)
                    lfile.write_bytes(gzip.decompress(raw) if raw else b'')
                subprocess.run(ssh_cmd(h['ssh']) + ['rm -f %s %s' % (shlex.quote(run_out), shlex.quote(run_err))])
                if rc != 0:
                    raise RuntimeError('remote bench exited %d (see %s)' % (rc, err_path))

            elapsed = time.time() - t0
            raw_bytes = out_path.read_bytes()
            digest = hashlib.sha256(raw_bytes).hexdigest()[:8]
            (rdir / 'run.json').write_text(json.dumps(dict(
                info, host=name, slug=h['slug'], note=h['note'], cpu=h['cpu'],
                run_idx=run_idx, elapsed_s=round(elapsed, 1), out_sha256=digest,
                started=started, ended=datetime.datetime.now(datetime.timezone.utc).isoformat(),
            ), indent=2) + '\n')

            if args.save_fleet:
                run_obj = objective.Run(out_path)
                verrs = rules.validate_run(sources or rules.Sources(ROOT), run_obj)
                if verrs:
                    raise RuntimeError('refusing to save invalid fleet run for %s:\n  %s' % (name, '\n  '.join(verrs)))
                fname = ('%s.r%d.txt.xz' % (h['slug'], run_idx)) if multi else ('%s.txt.xz' % h['slug'])
                tmp_path = rdir / (fname + '.tmp')
                tmp_path.write_bytes(lzma.compress(raw_bytes, preset=6))
                staged_fleet.append((tmp_path, fname))
                print('%s[%d/%d]: done in %.0fs -> %s (staged fleet: %s)' % (name, run_idx + 1, args.runs, elapsed, out_path, fname), flush=True)
            else:
                print('%s[%d/%d]: done in %.0fs -> %s' % (name, run_idx + 1, args.runs, elapsed, out_path), flush=True)
        if args.save_fleet and staged_fleet:
            with fleet_save_lock:
                if fleet_cli.MANIFEST.exists():
                    manifest = fleet_cli.load_manifest(fleet_cli.MANIFEST)
                    for old_name in [k for k in manifest if objective.machine_of(fleet_cli.strip_run_ext(k)) == h['slug']]:
                        manifest.pop(old_name, None)
                    fleet_cli.FLEET_CACHE.mkdir(parents=True, exist_ok=True)
                    for tmp_path, fname in staged_fleet:
                        entry = fleet_cli.upload_to_view(tmp_path, fname)
                        manifest[fname] = entry
                        os.replace(tmp_path, fleet_cli.FLEET_CACHE / fname)
                    fleet_cli.save_manifest(manifest, fleet_cli.MANIFEST)
                else:
                    FLEET_DIR = HERE / 'fleet'
                    FLEET_DIR.mkdir(parents=True, exist_ok=True)
                    new_paths = {FLEET_DIR / fname for _, fname in staged_fleet}
                    for tmp_path, fname in staged_fleet:
                        os.replace(tmp_path, FLEET_DIR / fname)
                    for old in list(FLEET_DIR.glob('%s.*' % h['slug'])):
                        if old not in new_paths:
                            old.unlink()
    except Exception as exc:
        failed[name] = repr(exc)
        print('%s: FAILED %r' % (name, exc), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', required=True, type=tag_name)
    ap.add_argument('--hosts', default=','.join(HOSTS))
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--only', default='', help='comma-separated phases (default: canonical validate,trace)')
    ap.add_argument('--slots', default='')
    ap.add_argument('--workers', default='auto')
    ap.add_argument('--smt', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=1)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--diverse', action='store_true', help='spread calls across 8 staggered call-sites')
    ap.add_argument('--cold', action='store_true', help='8 call-sites + 32 KB L1I/DSB/BTB churn between calls')
    ap.add_argument('--clock', choices=('hold', 'free'), default='hold')
    ap.add_argument('--save-fleet', action='store_true', help='upload validated outputs to view.homelab.cam and update dev/lab/fleet.json')
    ap.add_argument('--binary', type=Path, default=None)
    ap.add_argument('--workload', type=Path, default=None)
    args = ap.parse_args()

    if args.save_fleet:
        for flag, val in (
            ('--only', args.only), ('--slots', args.slots), ('--selftest', args.selftest),
            ('--diverse', args.diverse), ('--cold', args.cold),
        ):
            if val:
                ap.error('--save-fleet forbids %s (fleet runs always execute canonical --validate --trace)' % flag)
        args.only = 'validate,trace'

    default_dir = (ROOT / '.build/lab_probe') if (args.save_fleet and (ROOT / '.build/lab_probe/bench').exists()) else BUILD
    binary = (args.binary or (default_dir / 'bench')).resolve()
    workload = (args.workload or (default_dir / 'workload.bin')).resolve()
    if not binary.exists() or not workload.exists():
        hint = './build lab_probe' if args.save_fleet else './build lab'
        raise SystemExit('missing %s or %s: run "%s" first' % (binary, workload, hint))

    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--short'], capture_output=True, text=True).stdout.strip())
    info = {
        'tag': args.tag, 'commit': commit, 'dirty': dirty, 'clock': args.clock,
        'bench_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'workload_sha256': hashlib.sha256(workload.read_bytes()).hexdigest(),
    }
    failed = {}
    hosts = [h.strip() for h in args.hosts.split(',') if h.strip()]
    if args.runs < 1 or not hosts or len(hosts) != len(set(hosts)):
        ap.error('expected at least one run and distinct hosts')
    sources = None
    if args.save_fleet:
        if args.slots:
            ap.error('--save-fleet cannot be combined with --slots')
        sources = rules.Sources(ROOT)
    threads = [
        threading.Thread(target=run_one_host, args=(h, args, binary, workload, info, failed), kwargs={'sources': sources})
        for h in hosts
    ]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        if args.clock == 'hold' and 'local' in hosts and LOCAL_STATE.exists():
            subprocess.run(['sudo', sys.executable, str(HERE / 'freq.py'), 'restore', '--state', str(LOCAL_STATE)])
    if args.save_fleet and not failed:
        try:
            rules.decide(ROOT)
        except Exception as exc:
            failed['fleet'] = repr(exc)
            print('fleet validation FAILED: %s' % exc, flush=True)
    print('failed: %s' % (failed or 'none'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
