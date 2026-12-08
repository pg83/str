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
import math
import random
import struct
import sys
from pathlib import Path

TRACE_MAX = 512
DRAW_MAX = 4096
PAGE = 4096
# The pool the calls read from, and the part of it the mixed trace draws its
# addresses in. The trace's own objects and the addresses its copies read from
# are inside TRACE_SRC, as they were in the generator this one comes from: how
# far a trace reaches over memory is part of what it measures, and the objects
# the blocks need are placed past it so that adding them moves nothing.
SRC_SIZE = 24 << 20
TRACE_SRC = 8 << 20
DST_SIZE = 2 << 20
RECORDS = 1 << 18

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


def cmp_objects(rng, src, room):
    """What a block of compares is made of: pairs of equal objects, three in
    four with one byte of their own past the 128 the entry has read for itself,
    so a quarter of the calls run to the end and the rest meet their difference
    somewhere in the length. The two of a pair are placed apart and each with a
    pad of its own, so neither the alignment of a pointer nor the distance
    between them is one number for the whole block. There are as many pairs as
    fill FOCUS_SPAN: a block whose objects are a few kilobytes would measure
    the kernels on data in the L1, and the trace reaches its objects over a
    megabyte of pool."""
    pairs = []
    for i in range(max(16, FOCUS_SPAN // room)):
        a = rng.randbytes(room)
        b = bytearray(a)

        if i % 4:
            b[rng.randrange(min(CMP_KEPT, room - 1), room)] ^= 1 + rng.randrange(255)
        pairs.append((placed(rng, src, a), placed(rng, src, bytes(b))))
    return pairs


def chr_objects(rng, src, room):
    """What a block of searches is made of: buffers that hold the byte sought at
    a place of their own, spread from the 192 bytes the entry reads before it
    hands the search on out to a third past the end of the longest call, so
    that a call of length n has both buffers whose byte it reaches and buffers
    whose byte is past it. What a kernel is timed on has to be a search that
    finds its byte and not only one that runs off the end: that difference was
    a quarter of the time of a search on this machine, and it is what the grid
    of the bench before this one could not see."""
    kept = min(CHR_KEPT, room - 1)
    count = max(16, FOCUS_SPAN // room)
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
    pairs = cmp_objects(rng, src, room) if kind == 'memcmp' else []
    found, buffers = chr_objects(rng, src, room) if kind == 'memchr' else ([], [])

    for _ in range(calls):
        n = rng.randrange(low, high + 1)

        if kind == 'memcpy':
            trace.append(('memcpy', n, 0, 0, rng.randrange(0, TRACE_SRC - 4096), rng.randrange(0, DST_SIZE // 2 - 4096)))
        elif kind == 'memset':
            trace.append(('memset', n, 0 if rng.random() < 0.8 else rng.randrange(256), 0, 0, rng.randrange(0, DST_SIZE // 2 - 4096)))
        elif kind == 'memcmp':
            one, two = rng.choice(pairs)
            trace.append(('memcmp', n, 0, 0, one, two))
        elif kind == 'memchr':
            # Three calls in four take a buffer whose byte is inside the
            # length, the fourth one past it.
            reach = bisect.bisect_left(found, n)
            take = rng.randrange(reach) if reach and rng.random() < 0.75 else rng.randrange(reach, len(buffers)) if reach < len(buffers) else 0
            trace.append(('memchr', n, 0x01, 0, buffers[take], 0))
        else:
            delta = rng.randrange(1, n)
            one = rng.randrange(DST_SIZE // 4, DST_SIZE // 2 - 8192)
            trace.append(('memmove_overlap', n, 0, 0, one, one - delta if kind == 'memmove_forth' else one + delta))
    return trace


def size_of(record):
    """What the cut is on: the bytes the call works over."""
    op, n, m = record[0], record[1], record[3]
    return n + m if op in ('strcat', 'strncat', 'strlcat') else n


def nul_at(pool, off):
    end = pool.index(0, off)
    return end - off


def verify(src, dst, trace):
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
        if op not in OPS:
            fail(i, op, 'not a primitive')

        if op in ('memcpy', 'memmove', 'mempcpy', 'bcopy'):
            if a + n > SRC_SIZE or b + n > DST_SIZE // 2:
                fail(i, op, 'outside the pools')
        elif op == 'memmove_overlap':
            if max(a, b) + n > DST_SIZE // 2 or not 0 < abs(a - b) < n:
                fail(i, op, 'a move of %d bytes by %d is not an overlap' % (n, a - b))
        elif op in ('memset', 'bzero'):
            if b + n > DST_SIZE // 2 or not 0 <= k < 256:
                fail(i, op, 'outside the pool or not a byte')
        elif op in ('memcmp', 'bcmp'):
            if a + n > SRC_SIZE or b + n > SRC_SIZE:
                fail(i, op, 'outside the pool')
        elif op == 'strlen':
            if string(src, a, n) != n:
                fail(i, op, 'the string at %d is not %d bytes' % (a, n))
        elif op in ('strcpy', 'strlcpy'):
            if string(src, a, n) != n or b + n + 1 > DST_SIZE // 2:
                fail(i, op, 'the string is not %d bytes or there is no room for it' % n)
        elif op in ('strcat', 'strncat', 'strlcat'):
            if string(src, a, n) != n:
                fail(i, op, 'the string at %d is not %d bytes' % (a, n))

            if b + m + n + 1 > DST_SIZE or dst[b + m] != 0:
                fail(i, op, 'the destination at %d+%d has no end' % (b, m))
        elif op == 'strcmp':
            if string(src, a, n) != n or string(src, b, DRAW_MAX) < 0:
                fail(i, op, 'one of the two is not a string')
        elif op in ('strspn', 'strcspn', 'strpbrk'):
            set_at = string(src, b, 8)

            if not 0 < set_at < 8 or string(src, a, DRAW_MAX) < 0:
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
    calls = len(trace)
    blocks = []
    src.pos = max(src.pos, TRACE_SRC)

    def add(name, block):
        # A run over a block is as many calls as a run over the mixed trace, so
        # the two instruments measure over the same stretch of time and the
        # same share of it is the timer's and the fork's.
        blocks.append((name, len(trace), len(block), max(2, min(64, FOCUS_CALLS // len(block)))))
        return block
    for family in range(6):
        for cls in range(FOCUS_FROM, FOCUS_TO + 1):
            trace += add('%s.%d' % (FAMILIES[family], cls), focus(rng, src, cls, family))
    for slot in SCALARS:
        trace += add(slot, scalar_block(rng, src, slot))
    verify(src.data, dst.data, trace)
    return bytes(src.data), bytes(dst.data), trace, calls, blocks, cut


def write(path, seed=1):
    src, dst, trace, calls, blocks, cut = generate(seed)
    with open(path, 'wb') as f:
        head = PAGE
        src_off, dst_off = head, head + align(len(src))
        trace_off = dst_off + align(len(dst))
        segs_off = trace_off + 32 * len(trace)
        assert all(len(name) < 20 for name, *_ in blocks)
        header = struct.pack('<I9Q', 2, len(src), len(dst), calls, len(trace), len(blocks), src_off, dst_off, trace_off, segs_off)
        f.write(b'STRL' + header.ljust(PAGE - 4, b'\0'))
        f.write(src.ljust(align(len(src)), b'\0'))
        f.write(dst.ljust(align(len(dst)), b'\0'))
        f.write(b''.join(struct.pack('<4I2Q', OPS.index(op), n, k, m, a, b) for op, n, k, m, a, b in trace))
        f.write(b''.join(struct.pack('<20s3I', name.encode(), first, count, passes) for name, first, count, passes in blocks))
    return trace, calls, blocks, cut


def main():
    out = Path(sys.argv[1])
    out.parent.mkdir(parents=True, exist_ok=True)
    trace, calls, blocks, cut = write(out)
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
