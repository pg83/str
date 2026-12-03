#!/usr/bin/env python3
import argparse
import collections
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent.parent
ROW = struct.Struct('<7I')
PAIRED = {'strncat', 'strlcat', 'memmem'}
TWO = {'memcpy', 'memmove', 'memmove_ovl', 'memcpy_dst', 'memcmp', 'strcpy', 'strcat', 'strcmp', 'bcmp', 'bcopy', 'mempcpy', 'strncat', 'strlcpy', 'strlcat'}


def read(path):
    data = Path(path).read_bytes()
    head, body = data.split(b'\n', 1)
    f = head.decode().split(',')
    names = f[9].split(';')
    meta = {'trace': f[2], 'count': int(f[3]), 'reps': int(f[4]), 'ghz': float(f[5]), 'left': f[6], 'right': f[7], 'stand': f[8]}
    calls = [ROW.unpack_from(body, i * ROW.size) for i in range(meta['count'])]
    return meta, names, calls


def where(off, n):
    page = off % 4096
    cross = 'page-cross' if page + n > 4096 else 'page-end' if page > 4096 - 64 else ''
    return '%d-%d' % (off % 64 // 16 * 16, off % 64 // 16 * 16 + 15) + (' ' + cross if cross else '')


def key(names, call, level):
    op, n, a, b = call[:4]
    name = names[op]
    size = n & 0xffff if name in PAIRED else n
    k = [name]
    if level >= 1:
        k.append('n=0' if size == 0 else 'n %d..%d' % (1 << max(0, (size - 1).bit_length() - 1) if size > 1 else 1, 1 << (size - 1).bit_length() if size > 1 else 1))
    if level >= 2:
        k.append('src ' + where(a, size))
        if name in TWO:
            k.append('dst ' + where(b, size))
    return ' / '.join(k)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('tag')
    ap.add_argument('--hosts', default='local')
    ap.add_argument('--top', type=int, default=15)
    args = ap.parse_args()
    for host in args.hosts.split(','):
        meta, names, calls = read(ROOT / '.lab' / args.tag / host / 'calls.bin')
        ghz = meta['ghz'] or 1.0
        total_l = sum(max(c[4] - c[6], 0) for c in calls)
        total_r = sum(max(c[5] - c[6], 0) for c in calls)
        print('%s, the %s trace, %d calls, each the least of %d runs, TSC ticks net of %s (TSC %.3f GHz): %s %.2f ns a call, %s %.2f ns, %s/%s %.3f'
              % (host, meta['trace'], len(calls), meta['reps'], meta['stand'], ghz, meta['left'], total_l / len(calls) / ghz, meta['right'],
                 total_r / len(calls) / ghz, meta['right'], meta['left'], total_r / total_l))
        for level, label in ((0, 'by function'), (1, 'by function and length'), (2, 'by function, length and where each pointer starts')):
            groups = collections.defaultdict(lambda: [0, 0, 0])
            for c in calls:
                g = groups[key(names, c, level)]
                g[0] += 1
                g[1] += max(c[4] - c[6], 0)
                g[2] += max(c[5] - c[6], 0)
            rows = sorted(groups.items(), key=lambda kv: kv[1][1] - kv[1][2])
            print('  %s: where %s loses most (its excess over %s, ns over the whole trace, and the share of the calls)' % (label, meta['right'], meta['left']))
            for k, (n, l, r) in rows[:args.top] if level else rows:
                if level and r <= l:
                    break
                print('    %-70s %6d calls  %s %8.2f  %s %8.2f  excess %+9.1f ns  x%.2f' % (k, n, meta['left'][:5], l / n / ghz, meta['right'][:4], r / n / ghz,
                                                                                (r - l) / ghz, r / l if l else float('inf')))
    return 0


if __name__ == '__main__':
    sys.exit(main())
