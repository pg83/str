#!/usr/bin/env python3
import argparse
import collections
import csv
import glob
import gzip
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
LIBS = ['ours', 'base', 'glibc', 'freebsd', 'llvm', 'musl', 'asmlib']
TRACES = ['mixed', 'memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strspn_long',
          'strcspn_long', 'strcspn_one', 'memcpy_large', 'memmove_large', 'memset_large', 'bcmp', 'bcopy', 'bzero', 'mempcpy', 'strnlen', 'strncat', 'strlcpy', 'strlcat', 'strpbrk', 'strsep', 'strtok', 'strtok_r',
          'memmem', 'strstr']


def paired_data(pattern, host):
    runs = []
    for d in sorted(glob.glob(str(ROOT / '.lab' / pattern / host))):
        p = Path(d)
        if not (p / 'out.csv.gz').exists():
            continue
        meta = json.loads((p / 'meta.json').read_text())
        ours, base = 'ours/' + meta['ours_config'], 'base/' + meta['ours_config']
        q = {}
        with gzip.open(p / 'out.csv.gz', 'rt') as f:
            for r in csv.DictReader(f):
                if r['prim'] == 'QT' and r['scenario'] == 'lib' and r['align'] and ':' in r['align']:
                    med, half = r['align'].split(':')
                    name = {ours: 'ours', base: 'base', 'glibc/dispatch': 'glibc'}.get(r['n'], r['n'])
                    q[(name, r['regime'])] = (float(med), None if half == '-' else float(half))
        if q:
            runs.append(q)
    return runs


def sign_rank(n):
    p = below = 0.5 ** n
    k = 0
    while k < n // 2 and below <= 0.05:
        k += 1
        p *= (n - k + 1) / k
        below += p
    return k


def paired_report(pattern, hosts):
    out = []
    for host in hosts:
        runs = paired_data(pattern, host)
        if not runs:
            continue
        traces = [t for t in TRACES if any(('base', t) in q for q in runs)] + sorted({t for q in runs for (lib, t) in q if lib == 'base'} - set(TRACES))
        libs = [lib for lib in LIBS if lib != 'ours' and any((lib, t) in q for q in runs for t in traces)]
        out.append('-- %s: each table against ours in the same passes, %d runs: the median of the runs\' medians in percent, and the verdict of a sign '
                   'test over the runs at 90%% (+ slower than ours in every run it can tell, - faster, = not told)' % (host, len(runs)))
        out.append('   %-8s' % '' + ''.join('%13s' % t for t in traces))
        for lib in libs:
            row = '   %-8s' % lib
            for t in traces:
                meds = sorted(q[(lib, t)][0] for q in runs if (lib, t) in q)
                if not meds:
                    row += '%13s' % '-'
                    continue
                k = sign_rank(len(meds))
                mid = meds[len(meds) // 2] if len(meds) & 1 else (meds[len(meds) // 2 - 1] + meds[len(meds) // 2]) / 2
                verdict = '=' if not k else '+' if meds[k - 1] > 0 else '-' if meds[-k] < 0 else '='
                row += '%13s' % ('%+.2f %s' % (mid, verdict))
            out.append(row)
    return '\n'.join(out)


def host_data(pattern, host):
    runs, meta = [], None
    for d in sorted(glob.glob(str(ROOT / '.lab' / pattern / host))):
        p = Path(d)
        if not (p / 'out.csv.gz').exists():
            continue
        meta = json.loads((p / 'meta.json').read_text())
        ours, base = 'ours/' + meta['ours_config'], 'base/' + meta['ours_config']
        t = {}
        with gzip.open(p / 'out.csv.gz', 'rt') as f:
            for r in csv.DictReader(f):
                if r['prim'] != 'lib':
                    continue
                name = {ours: 'ours', base: 'base', 'glibc/dispatch': 'glibc'}.get(r['kernel'], r['kernel'])
                t[(name, r['scenario'][6:])] = float(r['min_ns'])
        net = {(lib, tr): max(v - t.get(('noop', tr), 0), 0.01) for (lib, tr), v in t.items() if lib != 'noop'}
        runs.append(net)
    return runs, meta


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('pattern')
    ap.add_argument('--hosts', default='local,lab2,lab3')
    args = ap.parse_args()
    head, detail = [], []
    for host in args.hosts.split(','):
        runs, meta = host_data(args.pattern, host)
        if not runs:
            continue
        best = collections.defaultdict(lambda: float('inf'))
        for net in runs:
            for k, v in net.items():
                best[k] = min(best[k], v)

        def ratio(lib, tr):
            return best[(lib, tr)] / best[('glibc', tr)] if (lib, tr) in best and ('glibc', tr) in best else None

        def spread(lib, tr):
            rs = [net[(lib, tr)] / net[('glibc', tr)] for net in runs if (lib, tr) in net and ('glibc', tr) in net]
            return (min(rs), max(rs)) if rs else None

        cpu = '%s (%s)' % (host, meta['brand'].strip())
        clock = meta.get('clock_ghz', [0, 0])
        head.append((cpu, meta['ours_config'], clock, len(runs), {lib: (ratio(lib, 'mixed'), spread(lib, 'mixed')) for lib in LIBS},
                     best.get(('glibc', 'mixed'))))
        traces = [t for t in TRACES if ('glibc', t) in best] + sorted({t for (_, t) in best} - set(TRACES))
        lines = ['-- %s: ours = %s, %d runs, clock %.2f..%.2f GHz; ratio to glibc per trace' % (cpu, meta['ours_config'], len(runs), clock[0], clock[1]),
                 '   %-8s' % '' + ''.join('%13s' % t for t in traces)]
        lines.append('   %-8s' % 'glibc ns' + ''.join('%13s' % ('%.2f' % best[('glibc', t)] if ('glibc', t) in best else '-') for t in traces))
        for lib in LIBS:
            if lib == 'glibc':
                continue
            lines.append('   %-8s' % lib + ''.join('%13s' % ('%.2f' % ratio(lib, t) if ratio(lib, t) else '-') for t in traces))
        detail.append('\n'.join(lines))
    print('the mixed workload, ns per call net of the stand, ratio to glibc (the range: each run on its own)')
    print('%-52s %-9s' % ('platform', 'config') + ''.join('%17s' % l for l in LIBS))
    for cpu, cfg, clock, n, cells, gl in head:
        row = '%-52s %-9s' % (cpu[:52], cfg)
        for lib in LIBS:
            r, s = cells[lib]
            row += '%17s' % (('%.2f (%.2f-%.2f)' % (r, s[0], s[1])) if r and s and lib != 'glibc' else ('1 (%.2f ns)' % gl if lib == 'glibc' and gl else '-'))
        print(row)
    print()
    print('\n\n'.join(detail))
    paired = paired_report(args.pattern, args.hosts.split(','))
    if paired:
        print()
        print(paired)


if __name__ == '__main__':
    main()
