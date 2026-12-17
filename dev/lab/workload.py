#!/usr/bin/env python3
"""The workload: one mixed trace of calls in a program's proportions, and after
it a block of calls for each slot the mixed trace hardly enters.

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

The blocks are for the slots in between, which the mixed trace enters a dozen
times or not at all: what the distribution is short of is not always a length.
It hardly draws an overlapping move of 300 bytes, a compare whose first 64
bytes are equal, a search whose byte is past the entry's first 192, a set of
one byte with a long run of it to skip, a string with no end in its first
hundred bytes. A verdict drawn from a dozen calls is a verdict about the noise,
so each such slot -- a size class of a family, or a kernel behind an entry --
gets a block of its own: the calls of the one primitive that enters it, in the
one shape that does, over the same pools and through the same entry, which is
what keeps a kernel's contract and its way out in the measurement. The bench
picks a block only where the mixed trace is thin, and says in its output which
of the two decided a slot.

Every record is checked against what dev/lab/bench.c reads it as: the fields
are a union over the primitives, and the bench and the generator have to agree
on them call by call, so verify() replays the trace as the bench would and
holds each call to what its primitive promises.
"""
import bisect
import lzma
import math
import random
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REAL_PACK = HERE / 'real_calls.bin.xz'
PACK_FMT = '<BBBBIIIIIHH16s'
PACK_SZ = struct.calcsize(PACK_FMT)

TRACE_MAX = 512
DRAW_MAX = 4096
PAGE = 4096
# The pool the calls read from, and the part of it the mixed trace draws its
# addresses in. The trace's own objects and the addresses its copies read from
# are inside TRACE_SRC, as they were in the generator this one comes from: how
# far a trace reaches over memory is part of what it measures, and the objects
# the blocks need are placed past it so that adding them moves nothing.
SRC_SIZE = 40 << 20
TRACE_SRC = 8 << 20
DST_SIZE = 2 << 20
BIG_POOL = 16 << 20
TAIL = {'memcpy': 0.01, 'memmove': 0.01, 'memset': 0.01}
TAIL_POWER = 1.0
TAIL_MAX = 8 << 20
RECORDS = 1 << 18
PRIM_RECORDS = 1 << 15
DERIVED_RECORDS = 1 << 14
BOOST_RECORDS = 1 << 16
CORE_PRIMS = ['memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen']
DERIVED_PRIMS = ['strstr', 'memmem', 'strpbrk', 'strlcpy', 'mempcpy', 'strlcat', 'strncat', 'strsep', 'strtok', 'strtok_r', 'bcmp', 'bzero', 'bcopy']
BOOST_PRIMS = ['strcpy', 'strcspn', 'memchr', 'memmove', 'strspn', 'strcat', 'strnlen']
EXTRA_BOOST_PRIMS = [op for op in CORE_PRIMS if op not in BOOST_PRIMS]

SEG_BIG = 1

FOCUS_FROM = 4
FOCUS_TO = 8
FOCUS_BYTES = 1 << 20
FOCUS_CALLS = 400000
FOCUS_MIN = 6144
FOCUS_MAX = 16384
FOCUS_SPAN = 1 << 19
CMP_KEPT = 128
CHR_KEPT = 192

OPS = ['memcpy', 'memmove', 'memmove_overlap', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen',
       'strstr', 'memmem', 'strpbrk', 'strlcpy', 'mempcpy', 'strlcat', 'strncat', 'strsep', 'strtok', 'strtok_r', 'bcmp', 'bzero', 'bcopy']
MIX = {'memcpy': 25.0, 'strlen': 20.0, 'strcmp': 12.0, 'memset': 10.0, 'memcmp': 10.0, 'strcpy': 8.0, 'strcspn': 5.0, 'memmove': 5.0, 'memchr': 5.0,
       'strspn': 3.0, 'strcat': 2.0,
       'strnlen': 1.0, 'strstr': 1.0, 'memmem': 0.5, 'strpbrk': 0.5, 'strlcpy': 0.5, 'mempcpy': 0.5, 'strlcat': 0.3, 'strncat': 0.3, 'strsep': 0.3,
       'strtok': 0.3, 'strtok_r': 0.3, 'bcmp': 0.3, 'bzero': 0.3, 'bcopy': 0.2}
LOGNORMAL = {'string': (8, 1.2, 0.04), 'memcpy': (16, 1.8, 0.025), 'memmove': (14, 1.3, 0.01), 'memcmp': (14, 0.95, 0.001), 'memset': (29, 1.6, 0.007)}
LETTERS = b'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_'
COUNTS = {'memcmp': 4096, 'strlen': 8192, 'strcmp': 4096, 'strspn': 4096, 'strcspn': 4096, 'memchr': 4096, 'strstr': 4096, 'strcat': 8192, 'strsep': 4096}

# What a class's calls go through, by the family of kernels the entry hands
# them to: copy_no, copy_of, copy_ob, fill, cmp, chr.
FAMILIES = ['copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr']
PRIMITIVES = ['memcpy', 'memmove_forth', 'memmove_back', 'memset', 'memcmp', 'memchr']

# The scalar slots a block is drawn for: a kernel behind an entry that the
# mixed trace enters too seldom to decide, because what reaches it is not a
# length the distribution is short of but a shape it is short of -- a set of
# one or two bytes with a long run of them to skip, a string with no end in its
# first hundred bytes, two strings equal for their first two hundred.
SCALARS = ['strspn_1', 'strspn_2', 'strcspn_1', 'strcspn_2', 'strcpy_long', 'strnlen_large', 'strcmp_tail', 'strlen_tail']

# A search is entered with the bytes before align_down(s, 64) + 192 already
# read, so the length the table sees is the call's less 97 to 160 bytes. The
# block's lengths are shifted by that, and the bench counts how many of them
# land in the class it is deciding.
CHR_LOW = 98
CHR_HIGH = 160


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
    two objects as offsets into the pools, as dev/lab/bench.c reads them. The
    bench reads a as an offset into the source pool and b as one into the
    destination pool or the source, by the primitive; the one call whose first
    object it writes to, a token of strsep's or strtok's, has that object in a
    and its separators in b."""
    def dst_at(align=1):
        return rng.randrange(0, DST_SIZE // 2 - 4096, align)

    def body(op):
        if op in ('memcpy', 'memmove'):
            n = draw(op)
            align = 8 if rng.random() < 0.5 else 1

            if op == 'memmove' and n > 1 and rng.random() < 0.5:
                b = rng.randrange(DST_SIZE // 4, DST_SIZE // 2 - 8192, align)
                return ('memmove_overlap', n, 0, 0, b, b + rng.randrange(1, n) * rng.choice((-1, 1)))
            return (op, n, 0, 0, rng.randrange(0, TRACE_SRC - 4096, align), dst_at(align))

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

        if op in ('memcmp', 'bcmp'):
            n, a, b = rng.choice(out['memcmp'])
            return (op, n, 0, 0, a, b)

        if op == 'strlen':
            n, a, _ = rng.choice(out['strlen'])
            return (op, n, 0, 0, a, 0)

        if op == 'strcmp':
            n, a, b = rng.choice(out['strcmp'])
            return (op, n, 0, 0, a, b)

        if op in ('strspn', 'strcspn'):
            n, a, b = rng.choice(out[op])
            return (op, n, 0, 0, a, b)

        if op == 'memchr':
            n, a, c = rng.choice(out['memchr'])
            return (op, n, c, 0, a, 0)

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

        n, k, a, b = rng.choice(out[op])
        return (op, n, k, 0, a, b)
    return body


def placed(rng, src, blob):
    """The object with a few bytes of its own before it, so that the pointer a
    call is given has every alignment the entry can take a different path on,
    not the sixteen the pool hands out."""
    pad = rng.randrange(64)
    return src.place(b'z' * pad + blob, rng) + pad


def cmp_objects(rng, src, room, span=FOCUS_SPAN):
    """What a block of compares is made of: pairs of equal objects, three in
    four with one byte of their own past the 128 the entry has read for itself."""
    pairs = []
    for i in range(max(16, span // room)):
        a = rng.randbytes(room)
        b = bytearray(a)

        if i % 4:
            b[rng.randrange(min(CMP_KEPT, room - 1), room)] ^= 1 + rng.randrange(255)
        pairs.append((placed(rng, src, a), placed(rng, src, bytes(b))))
    return pairs


def chr_objects(rng, src, room, span=FOCUS_SPAN):
    """What a block of searches is made of: buffers that hold the byte sought at
    a place of their own, spread from the 192 bytes the entry reads before it
    hands the search on out to a third past the end of the longest call."""
    kept = min(CHR_KEPT, room - 1)
    count = max(16, span // room)
    at = []
    for i in range(count):
        b = bytearray(b'z' * room)
        where = kept + (room * 4 // 3 - kept) * i // count

        if where < room:
            b[where] = 0x01
        at.append((where, placed(rng, src, bytes(b))))
    at.sort()
    return [x[0] for x in at], [x[1] for x in at]


def letters(rng, n):
    """As text(), and the same alphabet, drawn the quicker way: the blocks need
    megabytes of it and the mixed trace is drawn before them, so this cannot be
    what draws the trace without drawing another trace."""
    return bytes(rng.choices(LETTERS, k=n))


def bank_of(rng, src, draw_one):
    """Objects for one block until they fill FOCUS_SPAN, so that a block reaches
    over as much memory as the trace does and not over an L1's worth."""
    bank, bytes_in = [], 0
    while bytes_in < FOCUS_SPAN:
        item = draw_one()
        bytes_in += sum(len(x) for x in item[1:])
        bank.append((item[0], *(placed(rng, src, x) for x in item[1:])))
    return bank


def at_of(item):
    """A bank's (length, offset) as the first four fields of a record."""
    return (item[0], 0, 0, item[1])


def scalar_block(rng, src, slot):
    """One block for a scalar slot: the calls that enter it."""
    def dst_at():
        return rng.randrange(0, DST_SIZE // 2 - 4096)

    if slot in ('strspn_1', 'strspn_2'):
        chars = b' ' if slot == 'strspn_1' else b' \t'
        set_off = src.place(chars + b'\0', rng)

        def one():
            span = rng.randrange(17, 400)
            return (span, bytes(rng.choices(chars, k=span)) + letters(rng, 1 + rng.randrange(32)) + b'\0')
        bank = bank_of(rng, src, one)
        return [('strspn', *at_of(rng.choice(bank)), set_off) for _ in range(calls_for(bank))]

    if slot in ('strcspn_1', 'strcspn_2'):
        chars = b',' if slot == 'strcspn_1' else b',;'
        set_off = src.place(chars + b'\0', rng)

        def one():
            span = rng.randrange(17, 400)
            return (span, letters(rng, span) + bytes([rng.choice(chars)]) + letters(rng, rng.randrange(8)) + b'\0')
        bank = bank_of(rng, src, one)
        return [('strcspn', *at_of(rng.choice(bank)), set_off) for _ in range(calls_for(bank))]

    if slot == 'strcpy_long':
        bank = bank_of(rng, src, lambda: (lambda n: (n, letters(rng, n) + b'\0'))(rng.randrange(120, 480)))
        return [('strcpy', *at_of(rng.choice(bank)), dst_at()) for _ in range(calls_for(bank))]

    if slot == 'strlen_tail':
        bank = bank_of(rng, src, lambda: (lambda n: (n, letters(rng, n) + b'\0'))(rng.randrange(64, 480)))
        return [('strlen', *at_of(rng.choice(bank)), 0) for _ in range(calls_for(bank))]

    if slot == 'strnlen_large':
        bank = bank_of(rng, src, lambda: (lambda n: (n, letters(rng, n) + b'\0'))(rng.randrange(300, 480)))
        out = []
        for _ in range(calls_for(bank)):
            n, off = rng.choice(bank)
            out.append(('strnlen', n, rng.randrange(260, n) if rng.random() < 0.5 else n + 1, 0, off, 0))
        return out

    def pair():
        n = rng.randrange(200, 480)
        a = letters(rng, n)
        at = rng.randrange(192, n)
        return (n, a + b'\0', a if rng.random() < 0.25 else a[:at] + bytes([a[at] ^ 1]) + letters(rng, rng.randrange(16)) + b'\0')
    bank = bank_of(rng, src, pair)
    out = []
    for _ in range(calls_for(bank)):
        n, a, b = rng.choice(bank)
        out.append(('strcmp', n, 0, 0, a, b))
    return out


def calls_for(bank):
    average = sum(x[0] for x in bank) // len(bank)
    return max(FOCUS_MIN, min(FOCUS_MAX, FOCUS_BYTES // max(1, average)))


def focus(rng, src, cls, family):
    """One block: the calls of one primitive whose lengths fall in one class."""
    kind = PRIMITIVES[family]
    low, high = (1 << cls) + 1, min(TRACE_MAX, 2 << cls)
    trace = []

    if kind == 'memchr':
        low, high = min(TRACE_MAX - 64, (1 << cls) + CHR_LOW), min(TRACE_MAX, (2 << cls) + CHR_HIGH)

    calls = max(FOCUS_MIN, min(FOCUS_MAX, FOCUS_BYTES // ((low + high) // 2)))
    room = high + CMP_KEPT
    # Smooth the 512/513 B boundary: classes 7..8 mix ~60% warm (512 KiB) and
    # ~40% wider cold span (2 MiB) so they meet class 9's composite grid smoothly.
    wide = cls >= 7
    pairs = cmp_objects(rng, src, room) if kind == 'memcmp' else []
    pairs_cold = cmp_objects(rng, src, room, span=FOCUS_SPAN * 2) if (kind == 'memcmp' and wide) else []
    found, buffers = chr_objects(rng, src, room) if kind == 'memchr' else ([], [])
    found_cold, buffers_cold = chr_objects(rng, src, room, span=FOCUS_SPAN * 2) if (kind == 'memchr' and wide) else ([], [])

    for _ in range(calls):
        n = rng.randrange(low, high + 1)

        if kind == 'memcpy':
            src_span = FOCUS_SPAN if (not wide or rng.random() < 0.6) else TRACE_SRC
            trace.append(('memcpy', n, 0, 0, rng.randrange(0, src_span - 4096), rng.randrange(0, DST_SIZE // 2 - 4096)))
        elif kind == 'memset':
            dst_span = FOCUS_SPAN if (not wide or rng.random() < 0.6) else DST_SIZE // 2
            trace.append(('memset', n, 0 if rng.random() < 0.8 else rng.randrange(256), 0, 0, rng.randrange(0, dst_span - 4096)))
        elif kind == 'memcmp':
            use_pairs = pairs_cold if (pairs_cold and rng.random() < 0.4) else pairs
            one, two = rng.choice(use_pairs)
            trace.append(('memcmp', n, 0, 0, one, two))
        elif kind == 'memchr':
            # Three calls in four take a buffer whose byte is inside the
            # length, the fourth one past it.
            use_f, use_b = (found_cold, buffers_cold) if (buffers_cold and rng.random() < 0.4) else (found, buffers)
            reach = bisect.bisect_left(use_f, n)
            take = rng.randrange(reach) if reach and rng.random() < 0.75 else rng.randrange(reach, len(use_b)) if reach < len(use_b) else 0
            trace.append(('memchr', n, 0x01, 0, use_b[take], 0))
        else:
            delta = rng.randrange(1, n)
            one = rng.randrange(DST_SIZE // 4, DST_SIZE // 2 - 8192)
            trace.append(('memmove_overlap', n, 0, 0, one, one - delta if kind == 'memmove_forth' else one + delta))
    return trace


def scan_tables_block(rng, src):
    """Long strspn/strcspn calls with 4..48 byte sets over 64..2048 B strings
    where str_table.scan_tables decides between SIMD scan and 256-byte table."""
    sets = []
    for _ in range(16):
        k = rng.randrange(4, 49)
        chars = bytes(sorted(rng.sample(range(33, 127), k)))
        sets.append((chars, src.place(chars + b'\0', rng)))
    bank = []
    for _ in range(512):
        chars, set_off = rng.choice(sets)
        n = rng.randrange(64, 2049)
        if rng.random() < 0.5:
            stop = next(b for b in range(33, 127) if b not in chars)
            s = bytes(rng.choices(chars, k=n)) + bytes([stop]) + letters(rng, 8) + b'\0'
            bank.append(('strspn', n, 0, 0, placed(rng, src, s), set_off))
        else:
            others = [b for b in range(33, 127) if b not in chars]
            s = bytes(rng.choices(others, k=n)) + bytes([rng.choice(chars)]) + letters(rng, 8) + b'\0'
            bank.append(('strcspn', n, 0, 0, placed(rng, src, s), set_off))
    return [rng.choice(bank) for _ in range(8192)]


def real_trace_block(rng, src, dst):
    """Unpack dev/lab/real_calls.bin.xz (recorded via LD_PRELOAD from sqlite3,
    bash, sort, xmllint, find, brotli, zstd) into replayable records preserving
    real call bursts, page-level address locality, alignments, overlaps,
    mismatch/match positions, and delimiter sets."""
    if not REAL_PACK.exists():
        return []
    raw = lzma.decompress(REAL_PACK.read_bytes())
    assert raw[:4] == b'STRR'
    ver, count = struct.unpack_from('<II', raw, 4)
    assert ver == 1
    big_pages = (BIG_POOL // PAGE) - 2
    cache = {}
    str_budget = 6 << 20
    str_start = src.pos
    out = []

    def place_aligned(blob, align64):
        need = align64 & 63
        pad = (need - (src.pos & 63)) & 63
        if src.pos + pad + len(blob) + 64 > min(len(src.data), str_start + str_budget):
            return None
        src.pos += pad
        off = src.pos
        src.data[off:off + len(blob)] = blob
        src.pos += len(blob)
        return off

    def map_big(base, pid, off, n):
        # Place compacted 4 KiB page inside BIG_POOL while keeping exact page offset & identity
        max_start = BIG_POOL - n - 64
        if max_start <= 0:
            return base
        p = ((pid * PAGE) + off) % max_start
        # Preserve exact alignment mod 64 while respecting max_start
        a = (p & ~63) | (off & 63)
        if a + n > BIG_POOL:
            a = max(0, (max_start & ~63) | (off & 63))
            if a + n > BIG_POOL:
                a = 0
        return base + a

    pos = 12
    for _ in range(count):
        op_i, flags, slen, _, n, k, m, dp, sp, doff, soff, samp = struct.unpack_from(PACK_FMT, raw, pos)
        pos += PACK_SZ
        op = OPS[op_i]
        align_s = soff & 63
        align_d = doff & 63

        if op in ('memcpy', 'memmove', 'mempcpy'):
            a = map_big(SRC_SIZE, sp, soff, n)
            b = map_big(DST_SIZE, dp, doff, n)
            out.append((op, n, 0, 0, a, b))
        elif op == 'memmove_overlap':
            neg = (m >> 31) & 1
            delta = m & 0x7fffffff
            if delta == 0 or delta >= n or n + delta + 64 >= BIG_POOL:
                continue
            base = map_big(DST_SIZE, dp, soff, n + delta)
            if neg:
                out.append(('memmove_overlap', n, 0, 0, base + delta, base))
            else:
                out.append(('memmove_overlap', n, 0, 0, base, base + delta))
        elif op == 'memset':
            b = map_big(DST_SIZE, dp, doff, n)
            out.append(('memset', n, k & 0xff, 0, 0, b))
        elif op == 'strlen':
            n_cap = min(n, 4096)
            key = ('strlen', n_cap, sp, align_s)
            off = cache.get(key)
            if off is None:
                off = place_aligned(letters(rng, n_cap) + b'\0', align_s)
                if off is None:
                    off = cache.get(('strlen_fb', n_cap))
                if off is None:
                    continue
                cache[key] = off
                cache.setdefault(('strlen_fb', n_cap), off)
            out.append(('strlen', n_cap, 0, 0, off, 0))
        elif op == 'strnlen':
            n_cap = min(n, 4096)
            lim = min(k, 8192)
            s_len = n_cap + (16 if flags else 0)
            key = ('strnlen', s_len, sp, align_s)
            off = cache.get(key)
            if off is None:
                off = place_aligned(letters(rng, s_len) + b'\0', align_s)
                if off is None:
                    off = cache.get(('strnlen_fb', s_len))
                if off is None:
                    continue
                cache[key] = off
                cache.setdefault(('strnlen_fb', s_len), off)
            out.append(('strnlen', s_len, lim, 0, off, 0))
        elif op == 'strcpy':
            n_cap = min(n, 4096)
            key = ('strlen', n_cap, sp, align_s)
            off = cache.get(key)
            if off is None:
                off = place_aligned(letters(rng, n_cap) + b'\0', align_s)
                if off is None:
                    off = cache.get(('strlen_fb', n_cap))
                if off is None:
                    continue
                cache[key] = off
                cache.setdefault(('strlen_fb', n_cap), off)
            b = map_big(DST_SIZE, dp, doff, n_cap + 1)
            out.append(('strcpy', n_cap, 0, 0, off, b))
        elif op == 'memcmp':
            n_cap = min(n, 4096)
            at = min(k, n_cap) if flags else n_cap
            key = ('memcmp', n_cap, at, sp, align_s, align_d)
            pair = cache.get(key)
            if pair is None:
                a_bytes = rng.randbytes(n_cap)
                b_bytes = bytearray(a_bytes)
                if at < n_cap:
                    b_bytes[at] ^= 0x01
                oa = place_aligned(a_bytes, align_s)
                ob = place_aligned(bytes(b_bytes), align_d) if oa is not None else None
                if ob is None:
                    pair = cache.get(('memcmp_fb', n_cap, at))
                else:
                    pair = (oa, ob)
                    cache[key] = pair
                    cache.setdefault(('memcmp_fb', n_cap, at), pair)
                if pair is None:
                    continue
            out.append(('memcmp', n_cap, 0, 0, pair[0], pair[1]))
        elif op == 'strcmp':
            at = min(n, 4096)
            key = ('strcmp', at, flags, sp, align_s, align_d)
            pair = cache.get(key)
            if pair is None:
                prefix = letters(rng, at)
                if flags:
                    a_s = prefix + b'a' + letters(rng, 4) + b'\0'
                    b_s = prefix + b'b' + letters(rng, 4) + b'\0'
                    alen = at + 5
                else:
                    a_s = prefix + b'\0'
                    b_s = prefix + b'\0'
                    alen = at
                oa = place_aligned(a_s, align_s)
                ob = place_aligned(b_s, align_d) if oa is not None else None
                if ob is None:
                    pair = cache.get(('strcmp_fb', at, flags))
                else:
                    pair = (alen, oa, ob)
                    cache[key] = pair
                    cache.setdefault(('strcmp_fb', at, flags), pair)
                if pair is None:
                    continue
            out.append(('strcmp', pair[0], 0, 0, pair[1], pair[2]))
        elif op == 'memchr':
            # Real memchr often passes remaining buffer size up to 650 KiB while matching early!
            n_cap = min(n, 4096)
            at = min(m, n_cap) if flags else n_cap
            ch = k & 0xff
            if ch == 0:
                ch = 0x01
            fill = ord('z') if ch != ord('z') else ord('a')
            key = ('memchr', n_cap, at, ch, sp, align_s)
            off = cache.get(key)
            if off is None:
                buf = bytearray([fill] * n_cap)
                if at < n_cap:
                    buf[at] = ch
                off = place_aligned(bytes(buf), align_s)
                if off is None:
                    off = cache.get(('memchr_fb', n_cap, at, ch))
                if off is None:
                    continue
                cache[key] = off
                cache.setdefault(('memchr_fb', n_cap, at, ch), off)
            out.append(('memchr', n_cap, ch, 0, off, 0))
        elif op in ('strspn', 'strcspn', 'strpbrk'):
            n_cap = min(n, 4096)
            sbytes = bytes(b for b in samp[:slen] if b != 0)
            if not sbytes or len(sbytes) >= 8:
                sbytes = sbytes[:7] or b','
            set_key = ('set', sbytes)
            set_off = cache.get(set_key)
            if set_off is None:
                set_off = place_aligned(sbytes + b'\0', 0)
                if set_off is None:
                    continue
                cache[set_key] = set_off
            key = (op, n_cap, sbytes, flags, sp, align_s)
            off = cache.get(key)
            if off is None:
                if op == 'strspn':
                    stop = next(b for b in LETTERS if b not in sbytes)
                    s_data = bytes(rng.choices(sbytes, k=n_cap)) + bytes([stop]) + b'\0'
                else:
                    others = [b for b in LETTERS if b not in sbytes] or [ord('A')]
                    tail = bytes([sbytes[0]]) + b'x\0' if flags else b'\0'
                    s_data = bytes(rng.choices(others, k=n_cap)) + tail
                off = place_aligned(s_data, align_s)
                if off is None:
                    off = cache.get((op + '_fb', n_cap, sbytes, flags))
                if off is None:
                    continue
                cache[key] = off
                cache.setdefault((op + '_fb', n_cap, sbytes, flags), off)
            out.append((op, n_cap, 0, 0, off, set_off))
    return out


def size_of(record):
    """What the cut is on: the bytes the call works over."""
    op, n, m = record[0], record[1], record[3]
    return n + m if op in ('strcat', 'strncat', 'strlcat') else n


def nul_at(pool, off):
    end = pool.index(0, off)
    return end - off


def verify(src, dst, trace, full_from=None):
    """Every record as the bench will read it, held to what its primitive
    promises: the one defect this cannot see is a field both sides read the
    same way and nobody means."""
    def fail(i, op, what):
        raise SystemExit('record %d (%s): %s' % (i, op, what))

    def string(pool, off, limit):
        if off >= len(pool) or 0 not in pool[off:off + limit + 2]:
            return -1
        return nul_at(pool, off)

    for i, (op, n, k, m, a, b) in enumerate(trace):
        is_big = full_from is not None and i >= full_from
        src_lim = SRC_SIZE + (BIG_POOL if is_big else 0)
        dst_lim = DST_SIZE + (BIG_POOL if is_big else 0)
        if op not in OPS:
            fail(i, op, 'not a primitive')

        if op in ('memcpy', 'memmove', 'mempcpy', 'bcopy'):
            max_dst = dst_lim if is_big and b >= DST_SIZE else DST_SIZE // 2
            if a + n > src_lim or b + n > max_dst:
                fail(i, op, 'outside the pools')
        elif op == 'memmove_overlap':
            max_dst = dst_lim if is_big and min(a, b) >= DST_SIZE else DST_SIZE // 2
            if max(a, b) + n > max_dst or not 0 < abs(a - b) < n:
                fail(i, op, 'a move of %d bytes by %d is not an overlap' % (n, a - b))
        elif op in ('memset', 'bzero'):
            max_dst = dst_lim if is_big and b >= DST_SIZE else DST_SIZE // 2
            if b + n > max_dst or not 0 <= k < 256:
                fail(i, op, 'outside the pool or not a byte')
        elif op in ('memcmp', 'bcmp'):
            if a + n > SRC_SIZE or b + n > SRC_SIZE:
                fail(i, op, 'outside the pool')
        elif op == 'strlen':
            if string(src, a, n) != n:
                fail(i, op, 'the string at %d is not %d bytes' % (a, n))
        elif op in ('strcpy', 'strlcpy'):
            max_dst = dst_lim if is_big and b >= DST_SIZE else DST_SIZE // 2
            if string(src, a, n) != n or b + n + 1 > max_dst:
                fail(i, op, 'the string is not %d bytes or there is no room for it' % n)
        elif op in ('strcat', 'strncat', 'strlcat'):
            if string(src, a, n) != n:
                fail(i, op, 'the string at %d is not %d bytes' % (a, n))

            if b + m + n + 1 > DST_SIZE or dst[b + m] != 0:
                fail(i, op, 'the destination at %d+%d has no end' % (b, m))
        elif op == 'strcmp':
            if string(src, a, n) != n or string(src, b, DRAW_MAX + 32) < 0:
                fail(i, op, 'one of the two is not a string')
        elif op in ('strspn', 'strcspn', 'strpbrk'):
            set_at = string(src, b, 64)

            if not 0 < set_at < 64 or string(src, a, DRAW_MAX + 32) < 0:
                fail(i, op, 'the set at %d is not one' % b)

            want = span_of(src, a, b, op == 'strspn')

            if op != 'strpbrk' and want != n:
                fail(i, op, 'the span is %d, not %d' % (want, n))
        elif op == 'memchr':
            if a + n > SRC_SIZE or not 0 < k < 256:
                fail(i, op, 'outside the pool or not a byte')
        elif op == 'strnlen':
            if string(src, a, n) != n:
                fail(i, op, 'the string at %d is not %d bytes' % (a, n))
        elif op in ('strstr', 'memmem'):
            if string(src, a, n) != n or string(src, b, 16) < 0:
                fail(i, op, 'the haystack is not %d bytes or the needle is not a string' % n)
        elif op in ('strsep', 'strtok', 'strtok_r'):
            if a + n + 1 > DST_SIZE or 0 in dst[a:a + n] or not 0 < string(src, b, 8) < 8:
                fail(i, op, 'the token at %d is not %d bytes, or the separators are not a string' % (a, n))
        else:
            fail(i, op, 'unchecked')


def span_of(pool, off, set_off, inside):
    chars = set(pool[set_off:pool.index(0, set_off)])
    i = 0
    while pool[off + i] and (pool[off + i] in chars) == inside:
        i += 1
    return i


def generate(seed=1, records=RECORDS, include_real=True):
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
    calls = len(trace)
    blocks = []
    src.pos = max(src.pos, TRACE_SRC)

    def add(name, block, passes=None, flags=0):
        # A run over a block is as many calls as a run over the mixed trace, so
        # the two instruments measure over the same stretch of time and the
        # same share of it is the timer's and the fork's.
        p = passes if passes is not None else max(2, min(64, FOCUS_CALLS // len(block)))
        blocks.append((name, len(trace), len(block), p, flags))
        return block
    for family in range(6):
        for cls in range(FOCUS_FROM, FOCUS_TO + 1):
            trace += add('%s.%d' % (FAMILIES[family], cls), focus(rng, src, cls, family))
    for slot in SCALARS:
        trace += add(slot, scalar_block(rng, src, slot))
    trace += add('scan_tables', scan_tables_block(rng, src), passes=4)

    # 50/50 boosted mixes for low-weight scalar slots: realistic 8-call bursts
    # of the target primitive interleaved with cut mixed trace background.
    # For memcpy/memmove (where str_memcpy/str_memmove inline <= 32B), advance rng
    # identically so full/real/prim/derived/emu RNG streams stay bit-identical,
    # then build the actual block with n > 32 from a dedicated stream.
    cut_calls = trace[:calls]
    gt32_rng = random.Random(seed + 7000)

    def draw_gt32(kind):
        median, sigma, zero = LOGNORMAL[kind]
        if gt32_rng.random() < zero:
            return 0
        return max(1, min(DRAW_MAX, int(round(math.exp(gt32_rng.gauss(math.log(median), sigma))))))

    body_gt32 = make_record(gt32_rng, out, draw_gt32)

    def build_gt32_boost(op):
        bblock = []
        bg_i = 0
        while len(bblock) < BOOST_RECORDS:
            got = 0
            while got < 8:
                r = body_gt32(op)
                sz = size_of(r)
                if 32 < sz <= TRACE_MAX:
                    bblock.append(r)
                    got += 1
            for _ in range(8):
                bblock.append(cut_calls[bg_i % len(cut_calls)])
                bg_i += 1
        return bblock[:BOOST_RECORDS]

    for op in BOOST_PRIMS:
        bblock = []
        bg_i = 0
        while len(bblock) < BOOST_RECORDS:
            for _ in range(8):
                r = body(op)
                if size_of(r) <= TRACE_MAX:
                    bblock.append(r)
            for _ in range(8):
                bblock.append(cut_calls[bg_i % len(cut_calls)])
                bg_i += 1
        if op == 'memmove':
            bblock = build_gt32_boost(op)
        trace += add('boost.' + op, bblock[:BOOST_RECORDS], passes=4)

    # Full mixed trace (with 1% power-law large tail up to 8 MiB), real recorded
    # program trace, and per-primitive traces for honest acceptance.
    full_from = len(trace)
    tail_rng = random.Random(seed + 1000)

    def with_tail(op):
        r = body(op)
        if op in TAIL and tail_rng.random() < TAIL[op]:
            n = min(TAIL_MAX, max(4097, int(4096 / (1.0 - tail_rng.random()) ** (1.0 / TAIL_POWER))))
            if op == 'memset':
                b = DST_SIZE + tail_rng.randrange(BIG_POOL - n)
                return ('memset', n, r[2], 0, 0, b)
            if op == 'memmove' and tail_rng.random() < 0.35 and 2 * n < BIG_POOL:
                delta = tail_rng.randrange(1, n)
                base = DST_SIZE + tail_rng.randrange(BIG_POOL - n - delta)
                if tail_rng.random() < 0.5:
                    return ('memmove_overlap', n, 0, 0, base + delta, base)
                return ('memmove_overlap', n, 0, 0, base, base + delta)
            a = SRC_SIZE + tail_rng.randrange(BIG_POOL - n)
            b = DST_SIZE + tail_rng.randrange(BIG_POOL - n)
            return (op, n, 0, 0, a, b)
        return r

    full_trace = [with_tail(op) for op in rng.choices(ops, weights, k=records)]
    trace += add('full', full_trace, passes=1, flags=SEG_BIG)

    real_calls = real_trace_block(rng, src, dst) if include_real else []
    if real_calls:
        trace += add('real', real_calls, passes=4, flags=SEG_BIG)

    for op in CORE_PRIMS:
        uses_big = SEG_BIG if op in TAIL else 0
        pblock = [with_tail(op) for _ in range(PRIM_RECORDS)]
        # Target ~15-20 ms per run across both large-tail and small-only primitives.
        ppasses = 2 if uses_big else 24
        trace += add('prim.' + op, pblock, passes=ppasses, flags=uses_big)

    # Extra 50/50 boosted mixes for the remaining core primitives (appended after
    # prim.* so full, real, and prim.* RNG streams stay bit-identical).
    for op in EXTRA_BOOST_PRIMS:
        bblock = []
        bg_i = 0
        while len(bblock) < BOOST_RECORDS:
            for _ in range(8):
                r = body(op)
                if size_of(r) <= TRACE_MAX:
                    bblock.append(r)
            for _ in range(8):
                bblock.append(cut_calls[bg_i % len(cut_calls)])
                bg_i += 1
        if op == 'memcpy':
            bblock = build_gt32_boost(op)
        trace += add('boost.' + op, bblock[:BOOST_RECORDS], passes=4)

    # Per-function acceptance traces for derived str_* wrappers (appended after
    # existing segments so full, real, and prim.* RNG streams stay bit-identical).
    for op in DERIVED_PRIMS:
        dblock = [body(op) for _ in range(DERIVED_RECORDS)]
        dpasses = 8 if op in ('strstr', 'memmem') else 16
        trace += add('derived.' + op, dblock, passes=dpasses, flags=0)

    # Trace-free procedural workload emulator (appended last so all prior
    # segments keep bit-identical RNG streams).
    import emu
    emu_calls = emu.generate_emu(src, dst, SRC_SIZE, DST_SIZE, BIG_POOL, seed=seed + 2025)
    trace += add('emu', emu_calls, passes=4, flags=SEG_BIG)

    # Unified acceptance/search core mix (emu <= 512B, strictly orthogonal to
    # k >= 9 classes; sort_scan memchr('\n', 4096) hits <= 120B so clamping n
    # to 512 preserves exact behavior while keeping memchr well-represented).
    mix_calls = []
    for rec in emu_calls:
        if size_of(rec) <= TRACE_MAX:
            mix_calls.append(rec)
        elif rec[0] == 'memchr' and rec[4] + TRACE_MAX <= len(src.data) and src.data.find(bytes([rec[2] & 0xff]), rec[4], rec[4] + TRACE_MAX) >= 0:
            mix_calls.append((rec[0], TRACE_MAX, rec[2], rec[3], rec[4], rec[5]))
    trace += add('mix', mix_calls, passes=1, flags=SEG_BIG)

    # Balanced interleaved tail-scalar workload covering all 8 tail slots +
    # scan_tables (~11% runtime share each, reusing already-verified blocks).
    long_rng = random.Random(seed + 9000)
    seg_by_name = {name: (first, cnt) for name, first, cnt, _, _ in blocks}
    long_plan = [
        ('strspn_1', 128), ('strspn_2', 128), ('strcspn_1', 128), ('strcspn_2', 128),
        ('strcpy_long', 96), ('strnlen_large', 128), ('strcmp_tail', 128),
        ('strlen_tail', 160), ('scan_tables', 48),
    ]
    bursts = []
    for sname, nbursts in long_plan:
        sfirst, scnt = seg_by_name[sname]
        for bi in range(nbursts):
            off = (bi * 16) % scnt
            bursts.append([trace[sfirst + ((off + j) % scnt)] for j in range(16)])
    long_rng.shuffle(bursts)
    str_long_calls = [r for b in bursts for r in b]
    trace += add('str_long', str_long_calls, passes=2, flags=0)

    verify(src.data, dst.data, trace, full_from=full_from)
    return bytes(src.data), bytes(dst.data), trace, calls, blocks, cut


def write(path, seed=1, include_real=True):
    src, dst, trace, calls, blocks, cut = generate(seed, include_real=include_real)
    with open(path, 'wb') as f:
        head = PAGE
        src_off, dst_off = head, head + align(len(src))
        trace_off = dst_off + align(len(dst))
        segs_off = trace_off + 32 * len(trace)
        assert all(len(name) < 20 for name, *_ in blocks)
        header = struct.pack('<I11Q', 3, len(src), len(dst), calls, len(trace), len(blocks), src_off, dst_off, trace_off, segs_off, BIG_POOL, BIG_POOL)
        f.write(b'STRL' + header.ljust(PAGE - 4, b'\0'))
        f.write(src.ljust(align(len(src)), b'\0'))
        f.write(dst.ljust(align(len(dst)), b'\0'))
        f.write(b''.join(struct.pack('<4I2Q', OPS.index(op), n, k, m, a, b) for op, n, k, m, a, b in trace))
        f.write(b''.join(struct.pack('<20s4I', name.encode(), first, count, passes, flags) for name, first, count, passes, flags in blocks))
    return trace, calls, blocks, cut


def main():
    args = sys.argv[1:]
    include_real = True
    if '--no-traces' in args:
        include_real = False
        args = [a for a in args if a != '--no-traces']
    out = Path(args[0])
    out.parent.mkdir(parents=True, exist_ok=True)
    trace, calls, blocks, cut = write(out, include_real=include_real)
    sizes = sorted(size_of(r) for r in trace[:calls])
    counts = {}
    for record in trace[:calls]:
        counts[record[0]] = counts.get(record[0], 0) + 1
    print('%s: %d calls of %d (%d above %d bytes dropped), %d in %d blocks, %.1f MB'
          % (out, calls, calls + cut, cut, TRACE_MAX, len(trace) - calls, len(blocks), out.stat().st_size / 1e6))
    print('  sizes: median %d, p90 %d, p99 %d, max %d' % (sizes[len(sizes) // 2], sizes[int(len(sizes) * 0.9)], sizes[int(len(sizes) * 0.99)], sizes[-1]))
    print('  calls: ' + ', '.join('%s %d' % (op, counts[op]) for op in OPS if op in counts))


if __name__ == '__main__':
    main()
