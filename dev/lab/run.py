#!/usr/bin/env python3
import argparse
import datetime
import hashlib
import os
import json
import re
import shlex
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
HOSTS = {
    'local': dict(ssh=None, cpu=2, note='AMD Ryzen AI 9 HX 370 (Zen 5), AVX-512 on 256-bit units'),
    'lab1': dict(ssh='root@lab1.mesh', cpu=2, note='Intel Xeon E5-2696 v4 (Broadwell-EP), AVX2; usually loaded'),
    'lab2': dict(ssh='root@lab2.mesh', cpu=2, note='Intel Xeon Gold 6148 (Skylake-SP), AVX-512'),
    'lab3': dict(ssh='root@lab3.mesh', cpu=2, note='Intel Xeon E5-2690 v4 (Broadwell-EP), AVX2'),
}
STATE = '/root/lab/freq.state'


def neighbours(err):
    m = re.search(r"^neighbours: (-?[\d.]+)% busy of the SMT siblings' time, (-?[\d.]+)%", err, re.M)
    return dict(sibling=float(m.group(1)), l3=float(m.group(2))) if m else None


def ssh(host):
    return ['ssh', '-q', '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=15', '-o', 'ServerAliveInterval=30', host]


def sh(cmd, **kw):
    return subprocess.run(cmd, check=True, **kw)


def run_host(name, tag, kargs, binary, trace, info, failed, hold):
    h = HOSTS[name]
    out = ROOT / '.lab' / tag / name
    out.mkdir(parents=True, exist_ok=True)
    started = datetime.datetime.now(datetime.timezone.utc).isoformat()
    try:
        if not h['ssh']:
            cpu = h['cpu']
            state = ROOT / '.lab/freq.state'
            freq = [sys.executable, str(ROOT / 'dev/lab/freq.py')]
            sudo = ['sudo'] if shutil.which('sudo') else []
            if sudo:
                log = subprocess.run([*sudo, *freq, 'fix' if hold else 'restore', '--state', str(state)], capture_output=True, text=True)
                (out / 'freq.log').write_text(log.stdout + log.stderr)
            else:
                (out / 'freq.log').write_text('no sudo here: the clock free, no MSRs\n')
            cmd = [*sudo, str(binary), '--cpu', str(cpu), '--jobs', '8', '--meta', str(out / 'meta.json'), '--trace', str(trace), *kargs]
            try:
                with open(out / 'out.csv', 'w') as o, open(out / 'err.log', 'w') as e:
                    sh(cmd, stdout=o, stderr=e)
            finally:
                if hold and sudo:
                    subprocess.run([*sudo, *freq, 'restore', '--state', str(state)], stdout=open(out / 'freq.log', 'a'), stderr=subprocess.STDOUT)
                if sudo:
                    subprocess.run([*sudo, 'chown', '-R', '%d:%d' % (os.getuid(), os.getgid()), str(out)])
            sh(['gzip', '-f', str(out / 'out.csv')])
        else:
            host, remote = h['ssh'], '/root/lab/' + tag
            sh(ssh(host) + ['mkdir -p %s && rm -f %s/out.csv %s/out.csv.gz' % (remote, remote, remote)])
            for local, rname in ((binary, remote + '/kbench'), (trace, remote + '/workload.bin'), (ROOT / 'dev/lab/freq.py', '/root/lab/freq.py')):
                with open(local, 'rb') as f:
                    sh(ssh(host) + ['cat > %s' % rname], stdin=f)
            cpu = h['cpu']
            back = 'python3 /root/lab/freq.py restore --state %s >> freq.log 2>&1' % STATE
            inner = ('trap "%s; exit 129" HUP INT TERM; ' % back +
                     'python3 /root/lab/freq.py %s --state %s > freq.log 2>&1; ' % ('fix' if hold else 'restore', STATE) +
                     'nice -n -5 ./kbench --cpu %s --jobs 8 --meta meta.json --trace workload.bin %s > out.csv 2> err.log; rc=$?; ' % (
                         cpu, ' '.join(shlex.quote(a) for a in kargs)) +
                     '%s; exit $rc' % (back if hold else 'true'))
            print('%s: running on cpu %s' % (name, cpu), flush=True)
            try:
                rc = subprocess.run(ssh(host) + ['cd %s && chmod +x kbench && sh -c %s' % (remote, shlex.quote(inner))]).returncode
            finally:
                if hold:
                    subprocess.run(ssh(host) + ['cd %s && python3 /root/lab/freq.py restore --state %s >> freq.log 2>&1' % (remote, STATE)])
            sh(ssh(host) + ['cd %s && gzip -f out.csv' % remote])
            for rname in ('out.csv.gz', 'err.log', 'meta.json', 'freq.log'):
                with open(out / rname, 'wb') as f:
                    sh(ssh(host) + ['cat %s/%s' % (remote, rname)], stdout=f)
            if rc:
                raise RuntimeError('kbench exited with %s, see %s' % (rc, out / 'err.log'))
        near = neighbours((out / 'err.log').read_text(errors='replace'))
        (out / 'run.json').write_text(json.dumps(dict(info, host=name, note=h['note'], cpu=cpu, neighbours=near, started=started,
                                                      ended=datetime.datetime.now(datetime.timezone.utc).isoformat()), indent=2) + '\n')
        print('%s: done -> %s (cpu %s; %s)' % (name, out, cpu, 'busy while it measured: its SMT sibling %s%%, the rest of its L3 %s%%' % (
            near['sibling'], near['l3']) if near else 'kbench says nothing of its neighbours'), flush=True)
    except Exception as e:
        failed[name] = repr(e)
        print('%s: FAILED %r' % (name, e), flush=True)


def main():
    argv = sys.argv[1:]
    kargs = []
    if '--' in argv:
        i = argv.index('--')
        argv, kargs = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--tag', required=True)
    ap.add_argument('--hosts', default='local,lab2,lab3')
    ap.add_argument('--binary', type=Path, default=ROOT / '.build/lab/kbench')
    ap.add_argument('--trace', type=Path, default=ROOT / '.build/lab/workload.bin')
    ap.add_argument('--clock', choices=('hold', 'free'), default='hold',
                    help='free: leave the clock alone (turbo and the AVX-512 frequency licenses as they come)')
    args = ap.parse_args(argv)
    binary, trace = args.binary.resolve(), args.trace.resolve()
    commit = subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip()
    dirty = bool(subprocess.run(['git', 'status', '--porcelain'], cwd=ROOT, capture_output=True, text=True).stdout.strip())
    info = dict(tag=args.tag, commit=commit, dirty=dirty, kbench_sha256=hashlib.sha256(binary.read_bytes()).hexdigest(),
                trace_sha256=hashlib.sha256(trace.read_bytes()).hexdigest(), options=kargs)
    failed = {}
    info['clock'] = args.clock
    threads = [threading.Thread(target=run_host, args=(n, args.tag, kargs, binary, trace, info, failed, args.clock == 'hold')) for n in args.hosts.split(',')]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    print('failed: %s' % (failed or 'none'))
    sys.exit(1 if failed else 0)


if __name__ == '__main__':
    main()
