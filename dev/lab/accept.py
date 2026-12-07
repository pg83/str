#!/usr/bin/env python3
import argparse
import gzip
import json
import subprocess
import sys
import threading
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BINARY = ROOT / '.build/lab/kbench'


def runpy(tag, host, args):
    cmd = [sys.executable, str(HERE / 'run.py'), '--tag', tag, '--hosts', host, '--binary', str(BINARY), '--'] + args
    return subprocess.run(cmd, capture_output=True, text=True).stdout.strip().split('\n')[-1]


def config_of(tag, host):
    runpy('%s-config' % tag, host, ['--validate-only'])
    return json.loads((ROOT / '.lab' / ('%s-config' % tag) / host / 'meta.json').read_text())['ours_config']


def cmd_run(args):
    def one(host):
        config = config_of(args.tag, host)
        ab = ['--traces', 'mixed', '--tables', 'ours/%s,glibc/dispatch' % config, '--ab']
        print('%s: %s' % (host, runpy(args.tag, host, ab)), flush=True)
    threads = [threading.Thread(target=one, args=(h,)) for h in args.hosts.split(',')]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


def cmd_report(args):
    for path in sorted((ROOT / '.lab' / args.tag).glob('*/out.csv.gz')):
        with gzip.open(path, 'rt') as f:
            lines = [line.rstrip('\n').split(',') for line in f if line.startswith(('ABK,', 'AB,'))]
        head = next((x for x in lines if x[0] == 'ABK'), None)
        looks = [x for x in lines if x[0] == 'AB']
        if not head or not looks:
            print('%s: no A/B' % path.parent.name)
            continue
        last = looks[-1]
        load = 'the same A/B on %s other cores' % head[7] if len(head) > 7 and head[7] != '0' else 'no load'
        print('%s, the %s trace net of %s under %s, %s (left) against %s (right): %s after %s runs a side; ours against glibc %+.2f%%'
              % (path.parent.name, head[1], head[6], load, head[2], head[3], last[6] if last[6] != '-' else 'undecided', last[2],
                 float(last[3])))
        for x in looks:
            print('   %4s runs: %+.3f%%, p(ours faster) %s, p(ours slower) %s' % (x[2], float(x[3]), x[4], x[5]))
    return 0


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest='cmd', required=True)
    r = sub.add_parser('run')
    r.add_argument('--tag', required=True)
    r.add_argument('--hosts', default='local,lab1,lab2,lab3')
    p = sub.add_parser('report')
    p.add_argument('--tag', required=True)
    args = ap.parse_args()
    return cmd_run(args) if args.cmd == 'run' else cmd_report(args)


if __name__ == '__main__':
    sys.exit(main())
