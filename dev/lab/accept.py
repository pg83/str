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
from libs import TRACES, sign_rank

POINTS = '4,8,12,16,24,32,48,64,96,128,192,256,384,512,768,1024,1536,2048,3072,4096,6144,8192,12288,16384'
CELLS = ['--sizes', POINTS, '--regimes', 'var', '--aligns2', '0:0,1:33,pe:pe', '--aligns1', '0,17,pe', '--exclude', '.t,alt/', '--libs']
LONG = ['--sizes', '65536,1048576', '--regimes', 'thr', '--aligns2', '0:0,1:33', '--aligns1', '0,17', '--exclude', '.t,alt/', '--no-trace']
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
                for part, extra in (('v', CELLS), ('t', LONG)):
                    print('%s %s %d %s: %s' % (host, order, i, part, runpy('%s-%s-%d-%s' % (args.tag, order, i, part), host, binary, extra + kernels)), flush=True)
    threads = [threading.Thread(target=one, args=(h,)) for h in args.hosts.split(',')]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return 0


def read(path, ours, base):
    traces, cells = {}, {}
    with gzip.open(path, 'rt') as f:
        for r in csv.DictReader(f):
            if r['prim'] == 'QT' and r['scenario'] == 'lib' and r['n'] == base:
                traces[r['regime']] = math.log1p(float(r['align'].split(':')[0]) / 100)
            elif r['regime'] in ('var', 'thr') and r['kernel'] in (ours, base):
                cells.setdefault((r['prim'], r['scenario'], r['regime'], r['n'], r['align']), {})[r['kernel']] = float(r['med_ns'])
    rows = {('trace', t): v for t, v in traces.items()}
    for key, ks in cells.items():
        if ours in ks and base in ks:
            rows[('cell',) + key] = math.log(ks[base] / ks[ours])
    return rows


def aim(rows):
    fns = [v for (kind, *rest), v in rows.items() if kind == 'trace' and rest[0] != 'mixed' and rest[0] in TRACES]
    s1 = rows.get(('trace', 'mixed'), 0.0)
    s2 = sum(fns) / len(fns) if fns else 0.0
    s3 = min(min(0.0, v) for v in rows.values()) - min(min(0.0, -v) for v in rows.values())
    return s1, s2, s3, (s1 + s2 + s3) / 3


def cmd_report(args):
    hosts = sorted({Path(p).parent.name for p in glob.glob(str(ROOT / '.lab' / ('%s-ord*' % args.tag) / '*' / 'out.csv.gz'))})
    for host in hosts:
        meta = sorted(glob.glob(str(ROOT / '.lab' / ('%s-ord1-1-v' % args.tag) / host / 'meta.json')))
        config = json.loads(Path(meta[0]).read_text())['ours_config']
        ours, base = 'ours/' + config, 'base/' + config
        groups = {}
        for path in sorted(glob.glob(str(ROOT / '.lab' / ('%s-ord*' % args.tag) / host / 'out.csv.gz'))):
            groups.setdefault(Path(path).parent.parent.name[:-2], {}).update(read(path, ours, base))
        runs = [rows for rows in groups.values() if rows]
        per = [aim(rows)[3] for rows in runs]
        keys = set.intersection(*[set(r) for r in runs])
        median = {k: sorted(r[k] for r in runs)[len(runs) // 2] for k in keys}
        s1, s2, s3, a = aim(median)
        k = sign_rank(len(per))
        srt = sorted(per)
        verdict = 'not told' if not k else 'ours ahead' if srt[k - 1] > 0 else 'base ahead' if srt[-k] < 0 else 'not told'
        print('%s (%s), %d runs: S1 %+.4f S2 %+.4f S3 %+.4f aim %+.4f, logs of base over ours; by the runs\' aims at 90%%: %s' % (host, config, len(runs), s1, s2, s3, a, verdict))
        for label, rows in (('worst', sorted(median.items(), key=lambda kv: kv[1])[:4]), ('best', sorted(median.items(), key=lambda kv: -kv[1])[:4])):
            print('   ours\' %s rows: %s' % (label, '; '.join('%s %+.1f%%' % (' '.join(map(str, key)), 100 * math.expm1(v)) for key, v in rows)))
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
