#!/usr/bin/env python3
import argparse
import random
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import smt as S
from smt import const
import machine as X

PAGES = 2 * 4096


def offset(rng, room=0):
    k = rng.random()
    if k < 0.4:
        return max(0, min(PAGES - 1 - room, 4096 - rng.randrange(1, 130)))
    if k < 0.6:
        return max(0, min(PAGES - 1 - room, PAGES - rng.randrange(1, 130) - room))
    return rng.randrange(0, max(1, PAGES - room))


def length(rng, most):
    k = rng.random()
    n = rng.randrange(0, 70) if k < 0.5 else rng.randrange(0, 600) if k < 0.85 else rng.randrange(0, most + 1)
    return min(n, most)


def nonzero(rng):
    return rng.randrange(1, 256)


def gen_strlen(rng):
    buf = bytearray(rng.randrange(0, 256) for _ in range(PAGES))
    s = offset(rng)
    n = length(rng, PAGES - 1 - s)
    for i in range(n):
        buf[s + i] = nonzero(rng)
    buf[s + n] = 0
    return ['p%d' % s], buf


def gen_strnlen(rng):
    s = rng.choice((PAGES // 2 - 63, offset(rng)))
    n = length(rng, PAGES - s)
    buf = bytearray([17]) * PAGES
    if n and rng.getrandbits(1):
        buf[s + rng.randrange(n)] = 0
    return ['p%d' % s, 'i%d' % n], buf


def gen_strcat(rng):
    # Keep both strings disjoint even after appending. Place the source
    # against either guard page to exercise masked loads at both edges.
    limit = PAGES // 8 - 1
    n, m = length(rng, limit), length(rng, limit)
    middle = PAGES // 2 - 1
    d, s = rng.choice(((middle, 0), (PAGES - 1 - n - m, 0), (0, PAGES - 1 - m), (middle, PAGES - 1 - m)))
    buf = bytearray([0xa5]) * PAGES
    buf[d + n] = 0
    buf[s:s + m] = bytes(nonzero(rng) for _ in range(m))
    buf[s + m] = 0
    return ['p%d' % d, 'p%d' % s], buf


def gen_memchr(rng):
    buf = bytearray(rng.randrange(1, 256) for _ in range(PAGES))
    s = offset(rng)
    n = length(rng, PAGES - s)
    c = rng.randrange(256)
    if n and rng.random() < 0.6:
        buf[s + rng.randrange(n)] = c
    return ['p%d' % s, 'i%d' % (c | rng.choice((0, 0x100, -0x100 & 0xffffffff))), 'i%d' % n], buf


def gen_search(rng, text):
    nl = rng.choice((0, 1, 2, 3, 7, 14, 15, 16, 17, 31, 32, 63, 64, 255, 256, 257, rng.randrange(512)))
    hl = rng.choice((rng.randrange(64), nl, nl + rng.randrange(32), nl + rng.randrange(320, 768)))
    # Many candidates with one mismatching interior byte exhaust the
    # comparison budget and reach the two-way search.
    pattern = rng.choice((b'a', b'ab', b'aaab', b'\x80\xff' if text else b'\0\xff', None))

    def data(n):
        if pattern is None:
            return bytearray(rng.randrange(int(text), 256) for _ in range(n))
        return bytearray((pattern * (n // len(pattern) + 1))[:n])

    h, n = data(hl), data(nl)
    if pattern and nl > 2:
        n[rng.randrange(1, nl - 1)] = 0xfe
    if hl >= nl and rng.getrandbits(1):
        i = rng.choice((hl - nl, rng.randrange(hl - nl + 1)))
        h[i:i + nl] = n
    if text:
        h.append(0)
        n.append(0)
    # Put either argument against a guard. Keep the two regions disjoint.
    a, b = rng.choice(((0, PAGES - len(n)), (PAGES - len(h), 0), (4096 - len(h) // 2, PAGES - len(n))))
    buf = bytearray([0xa5]) * PAGES
    buf[a:a + len(h)] = h
    buf[b:b + len(n)] = n
    args = [f'p{a}', f'p{b}'] if text else [f'p{a}', f'i{hl}', f'p{b}', f'i{nl}']
    return args, buf


def search_result(args, base, buf):
    offsets = [int(a[1:]) for a in args]
    if len(args) == 2:
        a, b = offsets
        hl, nl = buf.index(0, a) - a, buf.index(0, b) - b
    else:
        a, hl, b, nl = offsets
    pos = bytes(buf[a:a + hl]).find(buf[b:b + nl])
    return 0 if pos < 0 else base + a + pos


def gen_memset(rng):
    buf = bytearray(rng.randrange(0, 256) for _ in range(PAGES))
    d = offset(rng)
    n = length(rng, PAGES - d)
    return ['p%d' % d, 'i%d' % rng.randrange(1 << 32), 'i%d' % n], buf


def gen_memcpy(rng):
    buf = bytearray(rng.randrange(0, 256) for _ in range(PAGES))
    n = length(rng, PAGES // 2)
    d = rng.randrange(0, PAGES // 2 - n + 1)
    s = rng.randrange(PAGES // 2, PAGES - n + 1)
    if rng.random() < 0.5:
        d, s = s, d
    return ['p%d' % d, 'p%d' % s, 'i%d' % n], buf


def gen_span(rng):
    buf = bytearray(rng.randrange(0, 256) for _ in range(PAGES))
    m = rng.choice([rng.randrange(0, 4), rng.randrange(0, 17), rng.randrange(0, 33), rng.randrange(0, 49)])
    alphabet = rng.sample(range(1, 256), m) if m else []
    t = offset(rng, m + 1)
    for i in range(m):
        buf[t + i] = alphabet[i]
    buf[t + m] = 0
    s = offset(rng)
    n = length(rng, PAGES - 1 - s)
    taken = set(range(t, t + m + 1))
    for i in range(n):
        if s + i in taken:
            continue
        buf[s + i] = rng.choice(alphabet) if alphabet and rng.random() < 0.9 else nonzero(rng)
    if s + n not in taken:
        buf[s + n] = 0
    return ['p%d' % s, 'p%d' % t], buf


GENS = {'strlen': gen_strlen, 'strnlen': gen_strnlen, 'strcat': gen_strcat, 'memchr': gen_memchr,
        'memmem': lambda rng: gen_search(rng, False), 'strstr': lambda rng: gen_search(rng, True),
        'memset': gen_memset, 'memcpy': gen_memcpy, 'strspn': gen_span, 'strcspn': gen_span}

HOST_SUITE = (
    ('strlen', ('base', 'avx2', 'evex512')),
    ('strnlen', ('base', 'avx2', 'evex512')),
    ('memset', ('base', 'avx2', 'evex512')),
    ('memcpy', ('base', 'avx2', 'evex512')),
    ('memchr', ('base', 'avx2', 'evex512')),
    ('strcat', ('base', 'avx2', 'evex', 'evex512')),
    ('strspn', ('base', 'sse42', 'avx2', 'evex512')),
    ('strcspn', ('base', 'sse42', 'avx2_jcc', 'evex512')),
    ('memmem', ('str_memmem', 'memmem_scan_sse2', 'memmem_scan_avx2', 'memmem_scan_evex', 'memmem_scan_evex512')),
    ('strstr', ('str_strstr', 'strstr_scan_sse2', 'strstr_scan_avx2', 'strstr_scan_evex', 'strstr_scan_evex512')),
)


def host_isa_tiers():
    flags = set()
    with open('/proc/cpuinfo') as f:
        for line in f:
            if line.startswith('flags'):
                flags.update(line.split(':', 1)[1].split())
                break
    tiers = {'base'}
    if 'sse4_2' in flags:
        tiers.add('sse42')
    if {'avx2', 'bmi1', 'bmi2'} <= flags:
        tiers.add('avx2')
    if {'avx512f', 'avx512bw', 'avx512vl', 'bmi1', 'bmi2'} <= flags:
        tiers.add('evex')
    return tiers


def func_isa_tier(name):
    if name.startswith(('evex.', 'evex_jcc.', 'evex512.')) or name.endswith(('_evex', '_evex512')):
        return 'evex'
    if name.startswith(('avx2.', 'avx2_jcc.')) or name.endswith(('_avx2', '_avx2_jcc')):
        return 'avx2'
    if name.startswith('sse42.') or name.endswith('_sse42'):
        return 'sse42'
    return 'base'


def host_suite_cases(tiers):
    import targets
    cases = []
    for spec, entries in HOST_SUITE:
        funcs = []
        for entry in entries:
            fn = targets.FUNCS[spec][entry] if spec in targets.FUNCS else entry
            if func_isa_tier(fn) in tiers:
                funcs.append(fn)
        if funcs:
            cases.append((spec, funcs))
    return cases


def emulate(img, mach, func, args, base, buf):
    regs = []
    for a in args:
        regs.append(const(64, base + int(a[1:]) if a[0] == 'p' else int(a[1:], 0)))
    st = X.fresh_state(img.symbols[func], regs)
    st.crsp0 = st.gpr['rsp'] = const(64, 0x7fff00000008)
    for r in st.gpr:
        if r not in ('rsp',) and not any(r == x for x in ('rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9')[:len(regs)]):
            st.gpr[r] = const(64, 0x5a5a5a5a5a5a5a5a)
    st.cmem = (base, bytearray(buf))
    while not st.done:
        if st.steps > 200000:
            raise X.Unsupported('no return after %d instructions' % st.steps)
        succ = mach.step(st)
        live = [s for s, c in succ if c is not S.FALSE]
        if len(live) != 1:
            raise X.Unsupported('a branch on an unknown value at %#x' % st.rip)
        st = live[0]
    return st.gpr['rax'], st.cmem[1]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--elf', default=str(ROOT / '.build/proof/libstr.elf'))
    ap.add_argument('--oracle', default=str(ROOT / '.build/proof/oracle'))
    ap.add_argument('--func', help='comma list')
    ap.add_argument('--spec', choices=sorted(GENS))
    ap.add_argument('--host-suite', action='store_true', help='replay every suite entry supported by the host CPU')
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    if args.n < 1:
        ap.error('--n must be positive')
    if args.host_suite:
        if args.func or args.spec:
            ap.error('--host-suite cannot be combined with --func/--spec')
        tiers = host_isa_tiers()
        cases = host_suite_cases(tiers)
        if not cases:
            sys.exit('host-suite selected no replay targets')
        print('host replay ISA tiers:', ','.join(sorted(tiers)), flush=True)
    else:
        if not args.func or not args.spec:
            ap.error('--func and --spec are required unless --host-suite is set')
        cases = [(args.spec, args.func.split(','))]
    img = X.Image(args.elf)
    with subprocess.Popen([args.oracle], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1) as o:
        bad = replay_cases(cases, args.n, args.seed, img, o)
    sys.exit(1 if bad or o.returncode else 0)


def replay(args, img, o):
    return replay_cases([(args.spec, args.func.split(','))], args.n, args.seed, img, o)


def replay_cases(cases, count, seed, img, o):
    import prove
    base = int(o.stdout.readline().split()[1], 16)
    rng = random.Random(seed)
    bad = 0
    for spec, funcs in cases:
        for func in funcs:
            before = bad
            mach = X.Machine(img, bmi=prove.has_bmi(func))
            for k in range(count):
                fargs, buf = GENS[spec](rng)
                o.stdin.write('%s %s x%s\n' % (func, ' '.join(fargs), buf.hex()))
                o.stdin.flush()
                line = o.stdout.readline()
                if not line:
                    sys.exit(f'{func} lost the native oracle at input {k + 1} with seed {seed}')
                r, after = line.split()
                r, after = int(r, 16), bytes.fromhex(after)
                if spec in ('memmem', 'strstr'):
                    expected = search_result(fargs, base, buf)
                    if r != expected or after != buf:
                        print(f'MISMATCH {func} input {k + 1} seed {seed}: native {r:#x}, expected {expected:#x}, memory changed {after != buf}')
                        return bad + 1
                er, eafter = emulate(img, mach, func, fargs, base, buf)
                if not S.is_const(er) or er.val != r or eafter != after:
                    bad += 1
                    print('MISMATCH %s %s: native %#x, machine %r%s' % (func, ' '.join(fargs), r, er, '' if eafter == after else ', memory differs'))
                    if bad > 10:
                        return bad
            if bad == before:
                print('%s: %d inputs, the machine agrees with the hardware' % (func, count), flush=True)
    return bad


if __name__ == '__main__':
    main()
