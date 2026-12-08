#!/usr/bin/env python3
"""The workload: one mixed trace of calls in a program's proportions.

The mix and the size distributions are the measured ones of the bench that was
removed at f692c5c (dev/lab/workload.py at 848152a): the mix's weights, the
lognormal sizes a call is drawn from, and the objects the calls are made of.

What is not taken from it is the large tail. That generator drew 1% of the
copies and fills from a power law up to 8 MiB, and such a call walks over the
caches between the small ones, so every small size after it is measured with
the caches of a call it has nothing to do with. Here a call is drawn as it was
and the trace keeps the ones at TRACE_MAX bytes or below, which is the cut
trace the old plan decided the slots below 513 bytes on. The classes above the
cut are measured on the grid instead (dev/lab/bench.c), one sequence of calls
of one function a class.
"""
import math
import random
import struct
import sys
from pathlib import Path

TRACE_MAX = 512
DRAW_MAX = 4096
PAGE = 4096
SRC_SIZE = 8 << 20
DST_SIZE = 2 << 20
RECORDS = 1 << 18

OPS = ['memcpy', 'memmove', 'memmove_overlap', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen',
       'strstr', 'memmem', 'strpbrk', 'strlcpy', 'mempcpy', 'strlcat', 'strncat', 'strsep', 'strtok', 'strtok_r', 'bcmp', 'bzero', 'bcopy']
MIX = {'memcpy': 25.0, 'strlen': 20.0, 'strcmp': 12.0, 'memset': 10.0, 'memcmp': 10.0, 'strcpy': 8.0, 'strcspn': 5.0, 'memmove': 5.0, 'memchr': 5.0,
       'strspn': 3.0, 'strcat': 2.0,
       'strnlen': 1.0, 'strstr': 1.0, 'memmem': 0.5, 'strpbrk': 0.5, 'strlcpy': 0.5, 'mempcpy': 0.5, 'strlcat': 0.3, 'strncat': 0.3, 'strsep': 0.3,
       'strtok': 0.3, 'strtok_r': 0.3, 'bcmp': 0.3, 'bzero': 0.3, 'bcopy': 0.2}
LOGNORMAL = {'string': (8, 1.2, 0.04), 'memcpy': (16, 1.8, 0.025), 'memmove': (14, 1.3, 0.01), 'memcmp': (14, 0.95, 0.001), 'memset': (29, 1.6, 0.007)}
LETTERS = b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'
COUNTS = {'memcmp': 4096, 'strlen': 8192, 'strcmp': 4096, 'strspn': 4096, 'strcspn': 4096, 'memchr': 4096, 'strstr': 4096, 'strcat': 8192, 'strsep': 4096}


def align(n):
    return (n + PAGE - 1) // PAGE * PAGE


class Pool:
    def __init__(self, size):
        self.data = bytearray(size)
        self.pos = 0

    def place(self, blob, rng):
        self.pos += rng.randrange(16)
        if self.pos + len(blob) + 64 > len(self.data):
            raise SystemExit('the pool of %d bytes is full' % len(self.data))
        self.data[self.pos:self.pos + len(blob)] = blob
        off = self.pos
        self.pos += len(blob)
        return off


def text(rng, n):
    return bytes(rng.choice(LETTERS) for _ in range(n))


def objects(rng, src, dst, draw):
    sets = {'ws': src.place(b' \t\0', rng), 'd1': src.place(b',\0', rng), 'd2': src.place(b';\0', rng),
            'd3': src.place(b'=\t\0', rng), 'd4': src.place(b' ,;\0', rng)}
    out = {op: [] for op in OPS}
    for _ in range(COUNTS['memcmp']):
        n = draw('memcmp')
        a = rng.randbytes(n)
        b = bytearray(a)

        if n and rng.random() < 0.5:
            b[rng.randrange(n)] ^= 1 + rng.randrange(255)
        out['memcmp'].append((n, src.place(a, rng), src.place(bytes(b), rng)))
    for _ in range(COUNTS['strlen']):
        n = draw('string')
        out['strlen'].append((n, src.place(text(rng, n) + b'\0', rng), 0))
    for _ in range(COUNTS['strcmp']):
        n = draw('string')
        a = text(rng, n)

        if rng.random() < 0.3:
            b = a
        else:
            at = min(n, int(rng.expovariate(1.0)))
            tail = text(rng, draw('string'))
            b = a[:at] + bytes([a[at] ^ 1]) + tail if at < n else a + b'x' + tail
        out['strcmp'].append((n, src.place(a + b'\0', rng), src.place(b + b'\0', rng)))
    for _ in range(COUNTS['strspn']):
        k = min(int(rng.expovariate(1.0)), 3)
        n = draw('string')
        out['strspn'].append((k, src.place(bytes(rng.choice(b' \t') for _ in range(k)) + text(rng, n) + b'\0', rng), sets['ws']))
    for _ in range(COUNTS['strcspn']):
        n = draw('string')
        name = rng.choice(['d1', 'd2', 'd3', 'd4'])
        delim = {'d1': b',', 'd2': b';', 'd3': b'=', 'd4': b','}[name]
        out['strcspn'].append((n, src.place(text(rng, n) + delim + text(rng, rng.randrange(8)) + b'\0', rng), sets[name]))
    for _ in range(COUNTS['memchr']):
        n = draw('string')
        buf = bytearray(text(rng, n))
        c = 0x01

        if n and rng.random() < 0.5:
            buf[rng.randrange(n)] = ord(',')
            c = ord(',')
        out['memchr'].append((n, src.place(bytes(buf), rng), c))
    for _ in range(COUNTS['strstr']):
        hl = min(DRAW_MAX, 8 + 3 * draw('string'))
        hay = text(rng, hl)
        nl = 1 + min(int(rng.expovariate(0.5)), 7)

        if rng.random() < 0.5 and hl >= nl:
            at = rng.randrange(hl - nl + 1)
            needle = hay[at:at + nl]
        else:
            needle = bytes(rng.choice(b'!#$%&*+-./:<>?@^~') for _ in range(nl))
        out['strstr'].append((hl, src.place(hay + b'\0', rng), src.place(needle + b'\0', rng), nl))
    return sets, out


def mutable(rng, dst, sets, out, draw):
    """The strings the trace writes into: strcat's destinations and strsep's and strtok's texts."""
    dst.pos = DST_SIZE // 2
    for _ in range(COUNTS['strcat']):
        n, a, _ = rng.choice(out['strlen'])
        m = min(draw('string'), 64)
        slot = dst.place(text(rng, m) + b'\0' + bytes(n + 1), rng)
        out['strcat'].append((n, m, a, slot))
    for op in ('strsep', 'strtok'):
        for _ in range(COUNTS['strsep']):
            k = min(int(rng.expovariate(1.0)), 2) if op == 'strtok' else 0
            tok = text(rng, draw('string'))
            s = b',' * k + tok + b',' + text(rng, rng.randrange(8)) + b'\0'
            out[op].append((k + len(tok), 0, dst.place(s, rng), sets['d1']))
    out['strtok_r'] = out['strtok']


def make_record(rng, out, draw):
    """A call is (op, n, k, m, a, b): the length, a second number (a limit, the
    byte sought, a needle's length), a third (a destination's prefix) and the
    two objects as offsets into the pools, as dev/lab/bench.c reads them."""
    def dst_at(align=1):
        return rng.randrange(0, DST_SIZE // 2 - 4096, align)

    def body(op):
        if op in ('memcpy', 'memmove'):
            n = draw(op)
            align = 8 if rng.random() < 0.5 else 1

            if op == 'memmove' and rng.random() < 0.5:
                b = rng.randrange(DST_SIZE // 4, DST_SIZE // 2 - 8192, align)
                return ('memmove_overlap', n, 0, 0, b, b + rng.randrange(1, max(2, n + 1)) * rng.choice((-1, 1)))
            return (op, n, 0, 0, rng.randrange(0, SRC_SIZE - 4096, align), dst_at(align))

        if op == 'memset':
            n = draw('memset')
            align = 8 if rng.random() < 0.5 else 1
            return (op, n, 0 if rng.random() < 0.8 else rng.randrange(256), 0, 0, dst_at(align))

        if op == 'strcpy':
            n, a, _ = rng.choice(out['strlen'])
            return (op, n, 0, 0, a, dst_at())

        if op in ('bcopy', 'mempcpy'):
            return (op, *body('memcpy')[1:])

        if op == 'bzero':
            r = body('memset')
            return (op, r[1], 0, 0, 0, r[5])

        if op == 'bcmp':
            n, a, b = rng.choice(out['memcmp'])
            return (op, n, 0, 0, a, b)

        if op == 'strnlen':
            n, a, _ = rng.choice(out['strlen'])
            limit = rng.randrange(n) if n and rng.random() < 0.5 else n + 1 + rng.randrange(16)
            return (op, n, limit, 0, a, 0)

        if op == 'strlcpy':
            n, a, _ = rng.choice(out['strlen'])
            limit = rng.randrange(n + 1) if rng.random() < 0.3 else n + 1 + rng.randrange(8)
            return (op, n, limit, 0, a, dst_at())

        if op == 'strcat':
            n, m, a, slot = rng.choice(out['strcat'])
            return (op, n, 0, m, a, slot)

        if op in ('strncat', 'strlcat'):
            n, m, a, slot = rng.choice(out['strcat'])
            room = rng.randrange(n + 1) if rng.random() < 0.3 else n + 1 + rng.randrange(8)
            return (op, n, room if op == 'strncat' else m + room, m, a, slot)

        if op == 'strpbrk':
            n, a, b = rng.choice(out['strcspn'])
            return (op, n, 0, 0, a, b)

        if op == 'strstr':
            hl, h, nd, _ = rng.choice(out['strstr'])
            return (op, hl, 0, 0, h, nd)

        if op == 'memmem':
            hl, h, nd, nl = rng.choice(out['strstr'])
            return (op, hl, nl, 0, h, nd)
        n, k, a, b = rng.choice(out[op]) if op in ('strsep', 'strtok', 'strtok_r') else (*rng.choice(out[op]), 0)[:4]
        return (op, n, k, 0, a, b)
    return body


def size_of(record):
    """What the cut is on: the bytes the call works over."""
    op, n, m = record[0], record[1], record[3]
    return n + m if op in ('strcat', 'strncat', 'strlcat') else n


def generate(seed=1, records=RECORDS):
    rng = random.Random(seed)
    src, dst = Pool(SRC_SIZE), Pool(DST_SIZE)

    def draw(kind):
        median, sigma, zero = LOGNORMAL[kind]

        if rng.random() < zero:
            return 0
        return max(1, min(DRAW_MAX, int(round(math.exp(rng.gauss(math.log(median), sigma))))))
    sets, out = objects(rng, src, dst, draw)
    mutable(rng, dst, sets, out, draw)
    body = make_record(rng, out, draw)
    ops = list(MIX)
    weights = [MIX[o] for o in ops]
    trace, cut = [], 0
    for op in rng.choices(ops, weights, k=records):
        record = body(op)

        if size_of(record) > TRACE_MAX:
            cut += 1
            continue
        trace.append(record)
    return bytes(src.data), bytes(dst.data), trace, cut


def write(path, seed=1):
    src, dst, trace, cut = generate(seed)
    with open(path, 'wb') as f:
        head = PAGE
        src_off, dst_off = head, head + align(len(src))
        trace_off = dst_off + align(len(dst))
        f.write(b'STRL' + struct.pack('<I6Q', 1, len(src), len(dst), len(trace), src_off, dst_off, trace_off).ljust(PAGE - 4, b'\0'))
        f.write(src.ljust(align(len(src)), b'\0'))
        f.write(dst.ljust(align(len(dst)), b'\0'))
        f.write(b''.join(struct.pack('<4I2Q', OPS.index(op), n, k, m, a, b) for op, n, k, m, a, b in trace))
    return trace, cut


def main():
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    trace, cut = write(out)
    sizes = sorted(size_of(r) for r in trace)
    counts = {}
    for record in trace:
        counts[record[0]] = counts.get(record[0], 0) + 1
    print('%s: %d calls of %d (%d above %d bytes dropped), %.1f MB' % (out, len(trace), len(trace) + cut, cut, TRACE_MAX, out.stat().st_size / 1e6))
    print('  sizes: median %d, p90 %d, p99 %d, max %d' % (sizes[len(sizes) // 2], sizes[int(len(sizes) * 0.9)], sizes[int(len(sizes) * 0.99)], sizes[-1]))
    print('  calls: ' + ', '.join('%s %d' % (op, counts[op]) for op in OPS if op in counts))


if __name__ == '__main__':
    main()
