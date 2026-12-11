#!/usr/bin/env python3
"""Multi-host runner for dev/lab/bench across local, lab1, lab2, lab3.

Examples:
    dev/lab/run.py --tag r1 --hosts local,lab1,lab2,lab3 --only accept,accept-prims
    dev/lab/run.py --tag f1 --hosts local,lab1,lab2,lab3 --runs 4 --save-fleet
"""
import argparse
import datetime
import hashlib
import json
import lzma
import shlex
import subprocess
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / '.build/lab'
FLEET = HERE / 'fleet'
STATE = '/root/lab/freq.state'
LOCAL_STATE = ROOT / '.lab/freq.state'

HOSTS = {
    'local': dict(ssh=None, cpu=2, slug='amd-ryzen-ai-9-hx-370-local', note='AMD Ryzen AI 9 HX 370 (Zen 5, 4c/8t L3)'),
    'lab1': dict(ssh='root@lab1.mesh', cpu=2, slug='intel-xeon-e5-2696-v4-lab1', note='Intel Xeon E5-2696 v4 (Broadwell-EP, 44c/88t)'),
    'lab2': dict(ssh='root@lab2.mesh', cpu=2, slug='intel-xeon-gold-6148-lab2', note='Intel Xeon Gold 6148 (Skylake-SP, 40c/80t, JCC)'),
    'lab3': dict(ssh='root@lab3.mesh', cpu=2, slug='intel-xeon-e5-2690-v4-lab3', note='Intel Xeon E5-2690 v4 (Broadwell-EP, 28c/56t)'),
}


def ssh_cmd(host):
    return ['ssh', '-o', 'BatchMode=yes', '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=30', '-o', 'ServerAliveCountMax=6', host]


def sh(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], check=True, **kw)


def upload_remote(host, remote_dir, binary, workload):
    sh(ssh_cmd(host) + ['mkdir -p %s' % shlex.quote(remote_dir)])
    # Check hashes on remote to avoid re-uploading identical 100 MB workload.bin
    want = {
        'bench': (binary, hashlib.sha256(binary.read_bytes()).hexdigest()),
        'workload.bin': (workload, hashlib.sha256(workload.read_bytes()).hexdigest()),
        'freq.py': (HERE / 'freq.py', hashlib.sha256((HERE / 'freq.py').read_bytes()).hexdigest()),
    }
    check = subprocess.run(
        ssh_cmd(host) + ['cd %s && sha256sum bench workload.bin freq.py 2>/dev/null || true' % shlex.quote(remote_dir)],
        capture_output=True, text=True).stdout
    have = {}
    for ln in check.splitlines():
        p = ln.split()
        if len(p) == 2:
            have[p[1]] = p[0]
    for rname, (lpath, digest) in want.items():
        if have.get(rname) == digest:
            continue
        with open(lpath, 'rb') as f:
            sh(ssh_cmd(host) + ['cat > %s/%s' % (shlex.quote(remote_dir), rname)], stdin=f)
    sh(ssh_cmd(host) + ['chmod +x %s/bench' % shlex.quote(remote_dir)])


def run_one_host(name, args, binary, workload, info, failed):
    if name not in HOSTS:
        failed[name] = 'unknown host %s' % name
        return
    h = HOSTS[name]
    host_dir = ROOT / '.lab' / args.tag / name
    host_dir.mkdir(parents=True, exist_ok=True)
    phases = ['--' + x for x in args.only.split(',')] if args.only else []
    bargs = ['--cpu', str(h['cpu']), '--workers', args.workers, '--smt', str(args.smt), '--parallel', str(args.parallel), *phases]
    if args.slots:
        bargs += ['--slots', args.slots]
    if args.selftest:
        bargs += ['--selftest']
    try:
        remote_dir = '/root/lab/str-bench'
        if h['ssh']:
            print('%s: syncing bench + workload' % name, flush=True)
            upload_remote(h['ssh'], remote_dir, binary, workload)

        for run_idx in range(args.runs):
            rdir = host_dir if args.runs == 1 else (host_dir / ('r%d' % run_idx))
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
                    if fixed_local or LOCAL_STATE.exists():
                        rcmd = ['sudo', sys.executable, str(HERE / 'freq.py'), 'restore', '--state', str(LOCAL_STATE)]
                        with open(freq_log, 'a') as fl:
                            subprocess.run(rcmd, stdout=fl, stderr=subprocess.STDOUT)
                if rc != 0:
                    raise RuntimeError('bench exited %d (see %s)' % (rc, err_path))
            else:
                hold = args.clock == 'hold'
                back = 'python3 %s/freq.py restore --state %s >> %s/freq.log 2>&1' % (remote_dir, STATE, remote_dir)
                run_out = '%s/out.%s.%d.txt' % (remote_dir, args.tag, run_idx)
                run_err = '%s/err.%s.%d.txt' % (remote_dir, args.tag, run_idx)
                arg_str = ' '.join(shlex.quote(a) for a in bargs)
                inner = (
                    'trap "%s; exit 129" HUP INT TERM; ' % back +
                    'python3 %s/freq.py %s --state %s > %s/freq.log 2>&1; ' % (remote_dir, 'fix' if hold else 'restore', STATE, remote_dir) +
                    'nice -n -5 %s/bench --workload %s/workload.bin %s > %s 2> %s; rc=$?; ' % (remote_dir, remote_dir, arg_str, run_out, run_err) +
                    '%s; exit $rc' % (back if hold else 'true')
                )
                try:
                    rc = subprocess.run(ssh_cmd(h['ssh']) + ['sh -c %s' % shlex.quote(inner)]).returncode
                finally:
                    if hold:
                        subprocess.run(ssh_cmd(h['ssh']) + ['python3 %s/freq.py restore --state %s >> %s/freq.log 2>&1' % (remote_dir, STATE, remote_dir)])
                for rfile, lfile in ((run_out, out_path), (run_err, err_path), ('%s/freq.log' % remote_dir, rdir / 'freq.log')):
                    with open(lfile, 'wb') as f:
                        subprocess.run(ssh_cmd(h['ssh']) + ['cat %s 2>/dev/null || true' % shlex.quote(rfile)], stdout=f, check=True)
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
                FLEET.mkdir(parents=True, exist_ok=True)
                fpath = FLEET / ('%s.%s.txt.xz' % (h['slug'], digest))
                fpath.write_bytes(lzma.compress(raw_bytes, preset=6))
                print('%s[%d/%d]: done in %.0fs -> %s (fleet: %s)' % (name, run_idx + 1, args.runs, elapsed, out_path, fpath.name), flush=True)
            else:
                print('%s[%d/%d]: done in %.0fs -> %s' % (name, run_idx + 1, args.runs, elapsed, out_path), flush=True)
    except Exception as exc:
        failed[name] = repr(exc)
        print('%s: FAILED %r' % (name, exc), flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--hosts', default='local,lab1,lab2,lab3')
    ap.add_argument('--runs', type=int, default=1)
    ap.add_argument('--only', default='', help='comma-separated phases (default: full validate,trace,grid,accept)')
    ap.add_argument('--slots', default='')
    ap.add_argument('--workers', default='auto')
    ap.add_argument('--smt', type=int, default=1)
    ap.add_argument('--parallel', type=int, default=1)
    ap.add_argument('--selftest', action='store_true')
    ap.add_argument('--clock', choices=('hold', 'free'), default='hold')
    ap.add_argument('--save-fleet', action='store_true', help='save compressed outputs into dev/lab/fleet/')
    ap.add_argument('--binary', type=Path, default=BUILD / 'bench')
    ap.add_argument('--workload', type=Path, default=BUILD / 'workload.bin')
    args = ap.parse_args()

    binary, workload = args.binary.resolve(), args.workload.resolve()
    if not binary.exists() or not workload.exists():
        raise SystemExit('missing %s or %s: run dev/lab/lab.py build first' % (binary, workload))

    commit = subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--short'], capture_output=True, text=True).stdout.strip())
    info = {
        'tag': args.tag, 'commit': commit, 'dirty': dirty, 'clock': args.clock,
        'bench_sha256': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'workload_sha256': hashlib.sha256(workload.read_bytes()).hexdigest(),
    }
    failed = {}
    threads = [threading.Thread(target=run_one_host, args=(h.strip(), args, binary, workload, info, failed))
               for h in args.hosts.split(',') if h.strip()]
    try:
        for t in threads:
            t.start()
        for t in threads:
            t.join()
    finally:
        if LOCAL_STATE.exists():
            subprocess.run(['sudo', sys.executable, str(HERE / 'freq.py'), 'restore', '--state', str(LOCAL_STATE)])
    print('failed: %s' % (failed or 'none'))
    return 1 if failed else 0


if __name__ == '__main__':
    sys.exit(main())
