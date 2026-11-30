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


def gen_memchr(rng):
    buf = bytearray(rng.randrange(1, 256) for _ in range(PAGES))
    s = offset(rng)
    n = length(rng, PAGES - s)
    c = rng.randrange(256)
    if n and rng.random() < 0.6:
        buf[s + rng.randrange(n)] = c
    return ['p%d' % s, 'i%d' % (c | rng.choice((0, 0x100, -0x100 & 0xffffffff))), 'i%d' % n], buf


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


GENS = {'strlen': gen_strlen, 'memchr': gen_memchr, 'memset': gen_memset, 'memcpy': gen_memcpy, 'strspn': gen_span}


def emulate(img, mach, func, args, base, buf):
    regs = []
    for a in args:
        regs.append(const(64, base + int(a[1:]) if a[0] == 'p' else int(a[1:], 0)))
    st = X.fresh_state(img.symbols[func], regs)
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
    ap.add_argument('--func', required=True, help='comma list')
    ap.add_argument('--spec', required=True, choices=sorted(GENS))
    ap.add_argument('--n', type=int, default=1000)
    ap.add_argument('--seed', type=int, default=1)
    args = ap.parse_args()
    img = X.Image(args.elf)
    o = subprocess.Popen([args.oracle], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, bufsize=1)
    base = int(o.stdout.readline().split()[1], 16)
    rng = random.Random(args.seed)
    bad = 0
    for func in args.func.split(','):
        mach = X.Machine(img, bmi=not func.startswith(('sse2.', 'sse42.')))
        for k in range(args.n):
            fargs, buf = GENS[args.spec](rng)
            o.stdin.write('%s %s x%s\n' % (func, ' '.join(fargs), buf.hex()))
            o.stdin.flush()
            r, after = o.stdout.readline().split()
            r, after = int(r, 16), bytes.fromhex(after)
            er, eafter = emulate(img, mach, func, fargs, base, buf)
            if not S.is_const(er) or er.val != r or eafter != after:
                bad += 1
                print('MISMATCH %s %s: native %#x, machine %r%s' % (func, ' '.join(fargs), r, er, '' if eafter == after else ', memory differs'))
                if bad > 10:
                    sys.exit(1)
        print('%s: %d inputs, the machine agrees with the hardware' % (func, args.n), flush=True)
    sys.exit(1 if bad else 0)


if __name__ == '__main__':
    main()
