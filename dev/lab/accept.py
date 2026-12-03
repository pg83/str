#!/usr/bin/env python3
import argparse
import csv
import glob
import gzip
import json
import math
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from libs import TRACES as TRACE_NAMES, sign_rank

TRACES = ['--no-matrix', '--libs', '--exclude', '.t,alt/']
BINARIES = {'ord1': ROOT / '.build/lab/kbench-base', 'ord2': ROOT / '.build/lab/kbench-base-first'}


def runpy(tag, host, binary, args):
    cmd = [sys.executable, str(HERE / 'run.py'), '--tag', tag, '--hosts', host, '--binary', str(binary), '--'] + args
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip().split('\n')[-1]


def config_of(tag, host):
    runpy('%s-config' % tag, host, BINARIES['ord1'], ['--validate-only'])
    return json.loads((ROOT / '.lab' / ('%s-config' % tag) / host / 'meta.json').read_text())['ours_config']


def cmd_run(args):
    def one(host):
        config = config_of(args.tag, host)
        kernels = ['--kernels', 'ours/%s,base/%s' % (config, config)]
        for i in range(1, args.runs + 1):
            for order, binary in BINARIES.items():
                print('%s %s %d: %s' % (host, order, i, runpy('%s-%s-%d' % (args.tag, order, i), host, binary, TRACES + kernels)), flush=True)
    threads = [threading.Thread(target=one, args=(h,)) for h in args.hosts.split(',')]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


def read(path, ours, base):
    traces = {}
    with gzip.open(path, 'rt') as f:
        for r in csv.DictReader(f):
            if r['prim'] == 'QT' and r['scenario'] == 'lib' and r['n'] == base and r['regime'] in TRACE_NAMES:
                traces[r['regime']] = math.log1p(float(r['align'].split(':')[0]) / 100)
    return traces


def aim(rows):
    return sum(rows.values()) / len(rows) if rows else 0.0


def cmd_report(args):
    hosts = sorted({Path(p).parent.name for p in glob.glob(str(ROOT / '.lab' / ('%s-ord*' % args.tag) / '*' / 'out.csv.gz'))})
    for host in hosts:
        meta = sorted(glob.glob(str(ROOT / '.lab' / ('%s-ord1-1' % args.tag) / host / 'meta.json')))
        config = json.loads(Path(meta[0]).read_text())['ours_config']
        ours, base = 'ours/' + config, 'base/' + config
        runs = [rows for rows in (read(path, ours, base) for path in sorted(glob.glob(str(ROOT / '.lab' / ('%s-ord*' % args.tag) / host / 'out.csv.gz')))) if rows]
        per = [aim(rows) for rows in runs]
        keys = set.intersection(*[set(r) for r in runs])
        median = {k: sorted(r[k] for r in runs)[len(runs) // 2] for k in keys}
        k = sign_rank(len(per))
        srt = sorted(per)
        verdict = 'not told' if not k else 'ours ahead' if srt[k - 1] > 0 else 'base ahead' if srt[-k] < 0 else 'not told'
        print('%s (%s), %d runs, %d traces: base over ours, the geometric mean over the traces %+.2f%%; by the runs at 90%%: %s'
              % (host, config, len(runs), len(median), 100 * math.expm1(aim(median)), verdict))
        for label, rows in (('worst', sorted(median.items(), key=lambda kv: kv[1])[:4]), ('best', sorted(median.items(), key=lambda kv: -kv[1])[:4])):
            print('   ours\' %s traces: %s' % (label, '; '.join('%s %+.1f%%' % (key, 100 * math.expm1(v)) for key, v in rows)))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--tag', required=True)
    r.add_argument('--hosts', default='local,lab1,lab2,lab3')
    r.add_argument('--runs', type=int, default=3)
    p = sub.add_parser('report')
    p.add_argument('--tag', required=True)
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == 'run' else cmd_report(args)


if __name__ == '__main__':
    sys.exit(main())
