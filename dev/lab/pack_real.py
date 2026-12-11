#!/usr/bin/env python3
"""Record real dynamic programs (via LD_PRELOAD + ../arch/root) and pack a
compact, deterministic real-program call trace (dev/lab/real_calls.bin.xz)
preserving real call mix, bursts, alignments, overlaps, page-level locality,
mismatch/match offsets, and delimiter sets.
"""
import collections
import lzma
import os
import struct
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / '.build/lab'
TRACES = BUILD / 'traces'
OUT = HERE / 'real_calls.bin.xz'

OPS = ['memcpy', 'memmove', 'memmove_overlap', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen',
       'strstr', 'memmem', 'strpbrk', 'strlcpy', 'mempcpy', 'strlcat', 'strncat', 'strsep', 'strtok', 'strtok_r', 'bcmp', 'bzero', 'bcopy']

REC_FMT = '<BBHIIIQQ32s'
REC_SZ = struct.calcsize(REC_FMT)

# Compact packed format: op(B), flags(B), slen(B), pad(B), n(I), k(I), m(I), dst_id(I), src_id(I), dst_off(H), src_off(H), sample(16s)
PACK_FMT = '<BBBBIIIIIHH16s'
PACK_SZ = struct.calcsize(PACK_FMT)


def sample_windows(path, target_calls, window=4096):
    data = path.read_bytes()
    nrec = len(data) // REC_SZ
    if nrec == 0:
        return []
    recs = [struct.unpack_from(REC_FMT, data, i * REC_SZ) for i in range(nrec)]
    # Drop unsupported/empty records (e.g. huge > 4 MiB or invalid op)
    keep = []
    for r in recs:
        op, flags, slen, n, k, m, dst, src, samp = r
        if op >= len(OPS):
            continue
        if op in (13, 14):  # skip strstr/memmem if needle > 15 bytes
            if k == 0 or k > 15 or n > 4096:
                continue
        if op in (9, 10, 15):  # strspn/strcspn/strpbrk: keep sets 1..15 bytes
            if k == 0 or k > 15 or n > 4096:
                continue
        if op in (4, 5, 6, 7, 8, 12, 19) and n > 4096:
            continue
        if op == 11 and n > 1 << 20:  # memchr up to 1 MiB
            continue
        if n > (4 << 20):
            continue
        keep.append(r)
    if len(keep) <= target_calls:
        return keep
    # Take evenly spaced contiguous windows of `window` calls to preserve bursts & locality.
    nwin = max(1, target_calls // window)
    step = max(window, (len(keep) - window) // max(1, nwin - 1)) if nwin > 1 else 0
    out = []
    for w in range(nwin):
        start = min(len(keep) - window, w * step)
        out.extend(keep[start:start + window])
    return out[:target_calls]


def compact_program(recs, base_id):
    """Compact raw virtual page numbers into small dense IDs per program while
    preserving exact 4 KiB page offsets, page identity, and overlap deltas."""
    page_map = {}
    next_id = base_id
    packed = []
    for op, flags, slen, n, k, m, dst, src, samp in recs:
        def page_id(addr):
            nonlocal next_id
            if not addr:
                return 0
            p = addr >> 12
            pid = page_map.get(p)
            if pid is None:
                pid = next_id
                page_map[p] = pid
                next_id += 1
            return pid

        if op == 2:  # memmove_overlap: encode signed delta in m (with bit 31 = negative), src alignment in src_off
            delta = dst - src
            if delta == 0 or abs(delta) >= n or n <= 1:
                continue
            neg = 1 if delta < 0 else 0
            m_enc = (abs(delta) & 0x7fffffff) | (neg << 31)
            dp = page_id(min(dst, src))
            packed.append(struct.pack(PACK_FMT, op, flags, min(slen, 16), 0, n, k, m_enc, dp, dp,
                                      dst & 4095, src & 4095, samp[:16]))
        else:
            dp = page_id(dst)
            sp = page_id(src)
            packed.append(struct.pack(PACK_FMT, op, flags, min(slen, 16), 0, n, k, m, dp, sp,
                                      dst & 4095, src & 4095, samp[:16]))
    return packed, next_id


def main():
    # Program quotas (total ~240k calls balancing DB, shell, sort, XML, find, compressors)
    plan = [
        ('sqlite3.rec', 73728),
        ('bash.rec', 57344),
        ('sort.rec', 40960),
        ('xmllint.rec', 40960),
        ('find.rec', 24576),
        ('brotli.rec', 8192),
        ('zstd.rec', 8192),
    ]
    all_packed = []
    next_id = 1
    cnt = collections.Counter()
    for fname, quota in plan:
        p = TRACES / fname
        if not p.exists():
            print('skip missing', p)
            continue
        recs = sample_windows(p, quota)
        pk, next_id = compact_program(recs, next_id)
        all_packed.extend(pk)
        for r in recs:
            cnt[OPS[r[0]]] += 1
        print('%-14s -> %6d calls (pages so far: %d)' % (fname, len(pk), next_id - 1))

    raw = b'STRR' + struct.pack('<II', 1, len(all_packed)) + b''.join(all_packed)
    comp = lzma.compress(raw, preset=6)
    OUT.write_bytes(comp)
    print('%s: %d calls, %.1f KB raw -> %.1f KB xz' % (OUT, len(all_packed), len(raw) / 1e3, len(comp) / 1e3))
    print('  mix: ' + ', '.join('%s %.1f%%' % (k, v * 100 / len(all_packed)) for k, v in cnt.most_common(12)))


if __name__ == '__main__':
    main()
