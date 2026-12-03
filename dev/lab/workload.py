#!/usr/bin/env python3
import math
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OPS = ['memcpy', 'memmove', 'memmove_overlap', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'memcpy_dst',
       'bcmp', 'bcopy', 'bzero', 'mempcpy', 'strnlen', 'strncat', 'strlcpy', 'strlcat', 'strpbrk', 'strsep', 'strtok', 'strtok_r', 'memmem', 'strstr']
PRIMITIVES = ['memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen']
MIX = {'memcpy': 25.0, 'strlen': 20.0, 'strcmp': 12.0, 'memset': 10.0, 'memcmp': 10.0, 'strcpy': 8.0, 'strcspn': 5.0, 'memmove': 5.0, 'memchr': 5.0,
       'strspn': 3.0, 'strcat': 2.0,
       'strnlen': 1.0, 'strstr': 1.0, 'memmem': 0.5, 'strpbrk': 0.5, 'strlcpy': 0.5, 'mempcpy': 0.5, 'strlcat': 0.3, 'strncat': 0.3, 'strsep': 0.3,
       'strtok': 0.3, 'strtok_r': 0.3, 'bcmp': 0.3, 'bzero': 0.3, 'bcopy': 0.2}
SRC_SIZE = 8 << 20
WORK_SET = 2 << 20
DST_SIZE = 2 << 20
RECORDS = 1 << 18
PER_FUNCTION = 1 << 17
LARGE = 4096


LOGNORMAL = {'string': (8, 1.2, 0.04), 'memcpy': (16, 1.8, 0.025), 'memmove': (14, 1.3, 0.01), 'memcmp': (14, 0.95, 0.001), 'memset': (29, 1.6, 0.007)}
TAIL = {'memcpy': 0.01, 'memmove': 0.01, 'memset': 0.01}
TAIL_POWER = 1.0
TAIL_MAX = 8 << 20
BIG = 16 << 20


def make_draw(rng):
    def draw(kind):
        median, sigma, zero = LOGNORMAL[kind]
        if rng.random() < zero:
            return 0
        return max(1, min(4096, int(round(math.exp(rng.gauss(math.log(median), sigma))))))
    return draw


class Pool:
    def __init__(self, size):
        self.data = bytearray(size)
        self.pos = 0

    def place(self, blob, rng, align=None):
        if align:
            self.pos = (self.pos + align - 1) // align * align
        else:
            self.pos += rng.randrange(16)
        if self.pos + len(blob) + 64 > len(self.data):
            raise RuntimeError('pool full')
        self.data[self.pos:self.pos + len(blob)] = blob
        off = self.pos
        self.pos += len(blob)
        return off


LETTERS = b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'


def text(rng, n):
    return bytes(rng.choice(LETTERS) for _ in range(n))


def generate(seed=1, records=RECORDS, per_function=PER_FUNCTION, full=True):
    rng = random.Random(seed)
    tail_rng = random.Random(seed + 1000)
    src, dst = Pool(SRC_SIZE), Pool(DST_SIZE)
    draw = make_draw(rng)
    sets = {'ws': src.place(b' \t\0', rng), 'd1': src.place(b',\0', rng), 'd2': src.place(b';\0', rng), 'd3': src.place(b'=\t\0', rng), 'd4': src.place(b' ,;\0', rng)}
    objects = {op: [] for op in OPS}
    counts = {'memcmp': 4096, 'strlen': 8192, 'strcpy': 8192, 'strcmp': 4096, 'strspn': 4096, 'strcspn': 4096, 'memchr': 4096}
    for _ in range(counts['memcmp']):
        n = draw('memcmp')
        a = rng.randbytes(n)
        b = bytearray(a)
        if n and rng.random() < 0.5:
            k = rng.randrange(n)
            b[k] ^= 1 + rng.randrange(255)
        objects['memcmp'].append((n, src.place(a, rng), src.place(bytes(b), rng)))
    for _ in range(counts['strlen']):
        n = draw('string')
        objects['strlen'].append((n, src.place(text(rng, n) + b'\0', rng), 0))
    objects['strcpy'] = objects['strlen']
    for _ in range(counts['strcmp']):
        n = draw('string')
        a = text(rng, n)
        if rng.random() < 0.3:
            b = a
        else:
            prefix = min(n, int(rng.expovariate(1.0)))
            tail = text(rng, draw('string'))
            b = a[:prefix] + bytes([(a[prefix] if prefix < n else 65) ^ 1]) + tail if prefix < n else a + b'x' + tail
        objects['strcmp'].append((n, src.place(a + b'\0', rng), src.place(b + b'\0', rng)))
    for _ in range(counts['strspn']):
        k = min(int(rng.expovariate(1.0)), 3)
        n = draw('string')
        s = bytes(rng.choice(b' \t') for _ in range(k)) + text(rng, n) + b'\0'
        objects['strspn'].append((k, src.place(s, rng), sets['ws']))
    for _ in range(counts['memchr']):
        n = draw('string')
        buf = bytearray(text(rng, n))
        c = 0x01
        if n and rng.random() < 0.5:
            buf[rng.randrange(n)] = ord(',')
            c = ord(',')
        objects['memchr'].append((n, src.place(bytes(buf), rng), c))
    strcat_dst = Pool(DST_SIZE)
    strcat_dst.pos = DST_SIZE // 2
    for _ in range(8192):
        n, a, _ = rng.choice(objects['strlen'])
        m = min(draw('string'), 64)
        slot = strcat_dst.place(text(rng, m) + b'\0' + bytes(n + 1), rng)
        dst.data[slot:slot + m + 1] = strcat_dst.data[slot:slot + m + 1]
        objects['strcat'].append((m, a, slot))
        objects['strncat'].append((m, n, a, slot))
    for op in ('strsep', 'strtok'):
        for _ in range(4096):
            k = min(int(rng.expovariate(1.0)), 2) if op == 'strtok' else 0
            tok = text(rng, draw('string'))
            s = b',' * k + tok + b',' + text(rng, rng.randrange(8)) + b'\0'
            slot = strcat_dst.place(s, rng)
            dst.data[slot:slot + len(s)] = s
            objects[op].append((k + len(tok), slot, sets['d1']))
    objects['strtok_r'] = objects['strtok']
    for _ in range(4096):
        hl = min(4096, 8 + 3 * draw('string'))
        hay = text(rng, hl)
        nl = 1 + min(int(rng.expovariate(0.5)), 7)
        if rng.random() < 0.5:
            at = rng.randrange(hl - nl + 1)
            needle = hay[at:at + nl]
        else:
            needle = bytes(rng.choice(b'!#$%&*+-./:<>?@^~') for _ in range(nl))
        objects['strstr'].append((hl, src.place(hay + b'\0', rng), src.place(needle + b'\0', rng), nl))
    for _ in range(counts['strcspn']):
        n = draw('string')
        setname = rng.choice(['d1', 'd2', 'd3', 'd4'])
        delim = {'d1': b',', 'd2': b';', 'd3': b'=', 'd4': b','}[setname]
        s = text(rng, n) + delim + text(rng, rng.randrange(8)) + b'\0'
        objects['strcspn'].append((n, src.place(s, rng), sets[setname]))
    def record(op):
        r = body(op)
        if op in TAIL and tail_rng.random() < TAIL[op]:
            n = min(TAIL_MAX, max(4097, int(4096 / (1 - tail_rng.random()) ** (1 / TAIL_POWER))))
            a, b = SRC_SIZE + tail_rng.randrange(BIG - n), DST_SIZE + tail_rng.randrange(BIG - n)
            if full:
                return (op, n, r[2], b) if op == 'memset' else (op, n, a, b)
        return r

    def body(op):
        if op in ('memcpy', 'memmove'):
            n = draw(op)
            align = 8 if rng.random() < 0.5 else 1
            a = rng.randrange(0, WORK_SET - 4096, align)
            if op == 'memmove' and rng.random() < 0.5:
                b = rng.randrange(DST_SIZE // 4, DST_SIZE // 2 - 8192, align)
                delta = rng.randrange(1, max(2, n + 1)) * rng.choice((-1, 1))
                return ('memmove_overlap', n, b, b + delta)
            return (op, n, a, rng.randrange(0, DST_SIZE // 2 - 4096, align))
        if op == 'memset':
            n = draw('memset')
            align = 8 if rng.random() < 0.5 else 1
            b = rng.randrange(0, DST_SIZE // 2 - 4096, align)
            return (op, n, 0 if rng.random() < 0.8 else rng.randrange(256), b)
        if op == 'strcpy':
            n, a, _ = rng.choice(objects['strcpy'])
            return (op, n, a, rng.randrange(0, DST_SIZE // 2 - 4096))
        if op in ('bcopy', 'mempcpy'):
            r = body('memcpy')
            return (op, *r[1:])
        if op == 'bzero':
            r = body('memset')
            return (op, r[1], 0, r[3])
        if op == 'bcmp':
            return (op, *rng.choice(objects['memcmp']))
        if op == 'strnlen':
            n, a, _ = rng.choice(objects['strlen'])
            return (op, rng.randrange(n) if n and rng.random() < 0.5 else n + 1 + rng.randrange(16), a, 0)
        if op == 'strlcpy':
            n, a, _ = rng.choice(objects['strcpy'])
            limit = rng.randrange(n + 1) if rng.random() < 0.3 else n + 1 + rng.randrange(8)
            return (op, limit, a, rng.randrange(0, DST_SIZE // 2 - 4096))
        if op in ('strncat', 'strlcat'):
            m, n, a, slot = rng.choice(objects['strncat'])
            if op == 'strncat':
                limit = rng.randrange(n + 1) if rng.random() < 0.3 else n + 1 + rng.randrange(8)
            else:
                limit = m + rng.randrange(n + 1) if rng.random() < 0.3 else m + n + 1 + rng.randrange(8)
            return (op, limit << 16 | m, a, slot)
        if op == 'strpbrk':
            return (op, *rng.choice(objects['strcspn']))
        if op == 'strstr':
            hl, h, nd, _ = rng.choice(objects['strstr'])
            return (op, hl, h, nd)
        if op == 'memmem':
            hl, h, nd, nl = rng.choice(objects['strstr'])
            return (op, nl << 16 | hl, h, nd)
        n, a, b = rng.choice(objects[op])
        return (op, n, a, b)

    ops = list(MIX)
    weights = [MIX[o] for o in ops]
    traces = [('mixed', [record(op) for op in rng.choices(ops, weights, k=records)])]
    for op in ops:
        traces.append((op, [record(op) for _ in range(per_function if op in PRIMITIVES else per_function // 4)]))
    src.pos = max(src.pos, WORK_SET)
    long_sets = []
    for _ in range(16):
        k = 8 + rng.randrange(40)
        long_sets.append(src.place(bytes(sorted(set(rng.sample(range(1, 128), k)))) + b'\0', rng))
    spn_long, cspn_long = [], []
    for _ in range(4096):
        n = 64 + rng.randrange(961)
        setpos = rng.choice(long_sets)
        setbytes = src.data[setpos:src.data.index(0, setpos)]
        body = bytes(rng.choice(setbytes) for _ in range(n)) + b'x' + text(rng, 8) + b'\0'
        spn_long.append(('strspn', n, src.place(body, rng), setpos))
        others = bytes(b for b in LETTERS if b not in setbytes) or b'a'
        body = bytes(rng.choice(others) for _ in range(n)) + bytes([setbytes[0]]) + text(rng, 8) + b'\0'
        cspn_long.append(('strcspn', n, src.place(body, rng), setpos))
    traces.append(('strspn_long', spn_long))
    traces.append(('strcspn_long', cspn_long))
    one = [o for o in objects['strcspn'] if o[2] == sets['d4']]
    traces.append(('strcspn_one', [('strcspn', *rng.choice(one)) for _ in range(per_function)]))
    by = dict(traces)
    for name in ('memcpy', 'memmove', 'memset') if full else ():
        traces.append((name + '_large', [r for r in by[name] if r[1] >= LARGE]))
    return bytes(src.data), bytes(dst.data), traces


def write(path, seed=1):
    src, dst, traces = generate(seed)
    with open(path, 'wb') as f:
        f.write(b'STRW' + struct.pack('<IQQI', 3, len(src), len(dst), len(traces)) + struct.pack('<QQ', BIG, BIG))
        f.write(src)
        f.write(dst)
        for name, records in traces:
            f.write(struct.pack('<I', len(name)) + name.encode() + struct.pack('<Q', len(records)))
            f.write(b''.join(struct.pack('<B3xIQQ', OPS.index(op), n, a, b) for op, n, a, b in records))
    return traces


if __name__ == '__main__':
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    traces = write(out)
    print('%s: %d records in %d traces, %.1f MB' % (out, len(traces[0][1]), len(traces), out.stat().st_size / 1e6))
    for name, records in traces[1:]:
        sizes = sorted(r[1] & 0xffff if name in ('strncat', 'strlcat', 'memmem') else r[1] for r in records)
        print('  %-8s %6d calls, size median %d, p90 %d' % (name, len(records), sizes[len(sizes) // 2], sizes[int(len(sizes) * 0.9)]))
