#!/usr/bin/env python3
import argparse
import itertools
import json
import os
import queue
import re
import sys
import threading
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import smt as S
from smt import const, var
import machine as X

threading.stack_size(64 << 20)

USER_LO, USER_HI = 0x10000, (1 << 47) - (1 << 32)
ALIGN = int(os.environ.get('PROVE_ALIGN', '64'))
K_LIMIT = 1 << 47


def page(a):
    return S.lshr(a, const(64, 12))


def prefix_count(lanes):
    k, n, ln = None, 0, lanes[0][1]
    for i, (la, nb, _, c) in enumerate(lanes):
        if c is S.FALSE:
            continue
        if nb != ln or c.op != 'eq' or c.args[1] is not const(1, 1) or c.args[0].op != 'extract' or c.args[0].args[1:] != (i, i):
            return None
        if k is None:
            k = c.args[0].args[0]
        if c.args[0].args[0] is not k or not S.is_const(S.sub(la, lanes[0][0])) or S.sub(la, lanes[0][0]).val != i * ln:
            return None
        n = i + 1
    if k is None or k.op != 'ite':
        return None
    big, ones, low = k.args
    w = k.w
    if not (S.is_const(ones) and ones.val == S.mask(w) and big.op == 'ule' and S.is_const(big.args[0]) and big.args[0].val == w):
        return None
    idx = big.args[1]
    if low is not S.sub(S.shl(const(w, 1), idx), const(w, 1)) or n > w:
        return None
    return S.ite(S.ult(idx, const(w, n)), S.zext(idx, 64), const(64, n))


def last_of(a, n):
    return S.add(a, S.sub(n, const(64, 1)) if isinstance(n, S.T) else const(64, n - 1))


def nonempty(n):
    return S.not_(S.is_zero(n)) if isinstance(n, S.T) else S.TRUE


class Failure(Exception):
    pass


class Counterexample(Exception):
    pass


def align_of(img, entry):
    best, seen, todo = 1, set(), [entry]
    while todo:
        a = todo.pop()
        while a not in seen:
            seen.add(a)
            j = img.decode(a)
            mn = j['mnemonic']
            if mn == 'int3':
                break
            if mn == 'and' and j['ops'][0]['kind'] == 'Register' and j['ops'][0]['size'] == 64 and j['ops'][0]['reg'] != 'rsp':
                for o in j['ops']:
                    if o['kind'] == 'Immediate':
                        v = S.signed(S.sext(const(o['size'], o['imm']), 64)) if o.get('signed') else o['imm']
                        if v < 0 and (-v) & (-v - 1) == 0 and -v <= 4096:
                            best = max(best, -v)
            if j.get('branch_target') is not None:
                todo.append(j['branch_target'])
            elif mn in ('call', 'jmp') and j['ops'][0]['kind'] == 'Memory' and j['ops'][0]['mem'].get('rip_rel'):
                at = j['offset'] + j['len'] + j['ops'][0]['mem']['disp']
                todo.append(sum(img.byte(at + i) << 8 * i for i in range(8)))
            if mn in ('ret', 'jmp'):
                break
            a += j['len']
    return max(best, ALIGN) if best > 1 else 1


def aligned_pointer(name, a, align):
    sh = align.bit_length() - 1
    base = S.concat(var(name + '_hi', 64 - sh), const(sh, 0)) if sh else var(name + '_hi', 64)
    return base, S.add(base, const(64, a)), S.mem_var(name + '_mem')


SPANS = (16, 32, 64, 128, 256, 512, 1024)
AUX = 20


CHUNK = 32


def chunked(part):
    for i, c in enumerate(part):
        if c.op == 'or_b' and len(c.args) > 3 * CHUNK // 2:
            rest = part[:i] + part[i + 1:]
            return [rest + [c.args[j] if j + 1 == len(c.args) else S._mk('or_b', S.BOOL, tuple(c.args[j:j + CHUNK]))]
                    for j in range(0, len(c.args), CHUNK)]
    return [part]


def chunked_ways(ways):
    return [[q for part in way for q in chunked(part)] for way in ways]


class Alt:

    def __init__(self, alts, lazy=None):
        self.alts = alts
        self.lazy = lazy

    def __radd__(self, prefix):
        p = list(prefix)
        lazy = None if self.lazy is None else (lambda fn=self.lazy, p=p: [[p + part for part in alt] for alt in fn()])
        return Alt([[p + part for part in alt] for alt in self.alts], lazy=lazy)


def split_length(spec, st, n, given=()):
    if st is None or S.is_const(n):
        return None
    f, c = S.linear(n)
    if not f or not 0 < c <= 4096:
        return None
    r = S.from_linear(n.w, f, 0)
    for b in SPANS[:3]:
        if spec.solver.check(*st.pc, *given, S.ule(const(64, b), r), timeout=AUX) == 'unsat':
            return c, r, b
    return None


def _span_slow(spec, st, lo, hi, pred, given=(), down=False, anchor=None, cut=True):
    n = S.sub(hi, lo)
    out = []
    cinfo = split_length(spec, st, n, given) if cut else None
    if cinfo is not None:
        c, r, b = cinfo
        whole = S.or_(*[pred(S.add(lo, const(64, j))) for j in range(c)],
                      *[S.and_(S.ult(const(64, j), r), pred(S.add(lo, const(64, c + j)))) for j in range(b)])
        out.append([[whole]])
    if st is not None:
        for b in SPANS:
            if spec.solver.check(*st.pc, *given, S.ult(const(64, b), n), timeout=AUX) == 'unsat':
                up = S.or_(*[S.and_(S.ult(const(64, j), n), pred(S.add(lo, const(64, j)))) for j in range(b)])
                if down:
                    a = hi if anchor is None else anchor
                    inside = lambda x: S.and_(S.ule(lo, x), S.ult(x, hi))
                    for c in (16, 32, 64, 128):
                        if c < b:
                            upc = S.or_(*[S.and_(S.ult(const(64, j), n), S.ult(S.add(lo, const(64, j)), S.sub(a, const(64, c))), pred(S.add(lo, const(64, j))))
                                          for j in range(b)])
                            dnc = S.or_(*[S.and_(inside(S.sub(a, const(64, j + 1))), pred(S.sub(a, const(64, j + 1)))) for j in range(c)])
                            out.append([[upc], [dnc]])
                out.append([[up]])
                return out
    out.append([[S.ule(lo, spec.i), S.ult(spec.i, hi), pred(spec.i)]])
    return out


def span(spec, st, lo, hi, pred, given=(), down=False, anchor=None, by_loads=True, cut=True):
    n = S.sub(hi, lo)
    if S.is_const(n) and n.val <= 4096:
        return [S.or_(*[pred(S.add(lo, const(64, j))) for j in range(n.val)])]
    way = loaded(spec, st, lo, hi, pred) if st is not None and by_loads else None
    if way is not None:
        return Alt([way], lazy=lambda: _span_slow(spec, st, lo, hi, pred, given, down, anchor, cut))
    ways = _span_slow(spec, st, lo, hi, pred, given, down, anchor, cut and by_loads)
    return ways[0][0] if len(ways) == 1 and len(ways[0]) == 1 else Alt(ways)


def loaded(spec, st, lo, hi, pred):
    own, i = getattr(spec, 'owner', lambda a: spec.s), getattr(spec, 'i', None)
    if i is None:
        return None
    offs, ranges = {}, []
    for a, nb, _, c in st.loads:
        if not isinstance(nb, int):
            return None
        try:
            o = S.sub(a, own(a))
        except Failure:
            continue
        ranges.append((o, nb))
        for j in range(nb):
            x = S.add(o, const(64, j))
            offs[x.id] = x
    if not ranges or len(offs) > 2048:
        return None
    inside = lambda x: S.and_(S.ule(lo, x), S.ult(x, hi))
    hit = S.or_(*[S.and_(inside(x), pred(x)) for x in offs.values()])
    gap = [inside(i)] + [S.not_(S.ult(S.sub(i, o), const(64, nb))) for o, nb in ranges] + [pred(i)]
    return [[hit], gap]


def _pinned_slow(spec, st, idx, pred, ends, given=()):
    forms = []
    for lo, hi in ends:
        cut = split_length(spec, st, S.sub(idx, lo), given) if lo is not None else None
        if cut is not None:
            c, r, b = cut
            forms.append(S.or_(*[S.and_(S.eq(r, const(64, j)), pred(S.add(lo, const(64, c + j)))) for j in range(b)]))
        for b in SPANS[:4]:
            if lo is not None and spec.solver.check(*st.pc, *given, S.ule(const(64, b), S.sub(idx, lo)), timeout=AUX) == 'unsat':
                forms.append(S.or_(*[S.and_(S.eq(idx, S.add(lo, const(64, j))), pred(S.add(lo, const(64, j)))) for j in range(b)]))
                break
            if hi is not None and spec.solver.check(*st.pc, *given, S.ule(const(64, b), S.sub(S.sub(hi, idx), const(64, 1))), timeout=AUX) == 'unsat':
                forms.append(S.or_(*[S.and_(S.eq(idx, S.sub(hi, const(64, j + 1))), pred(S.sub(hi, const(64, j + 1)))) for j in range(b)]))
                break
    return forms


def pinned(spec, st, idx, pred, ends, given=()):
    direct = pred(idx)
    if direct is S.TRUE or direct is S.FALSE:
        return [direct]
    if st is not None and not any(S.has_quantifier(c) for c in st.pc):
        return [direct]
    return _pinned_slow(spec, st, idx, pred, ends, given) + [direct]


def pinned_not_alt(spec, st, idx, pred, ends, given=()):
    direct = pred(idx)
    if direct is S.TRUE or direct is S.FALSE:
        return Alt([[[S.not_(direct)]]])
    return Alt([[[S.not_(direct)]]], lazy=lambda: [[[S.not_(f)]] for f in _pinned_slow(spec, st, idx, pred, ends, given)])


def owner(addr, objects):
    for p, base in objects:
        if X.offset_from(addr, base) is not None:
            return p
    for x, rest in X.rounded(addr):
        p = owner(x, objects)
        if not any(X.offset_from(rest, b) is not None for q, b in objects if q is not p):
            return p
    hits = [p for p, base in objects if S.variables(base) & S.variables(addr)]
    if len(hits) != 1:
        raise Failure('an address of no single object: %r' % addr)
    return hits[0]


class Scan:
    bounded = False

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def setup(self, a, align):
        self.base, self.s, arr = aligned_pointer('s', a, align)
        self.regions = [(self.base, arr)]
        self.z = var('z', 64)
        self.i = var('i', 64)
        params = self.params()
        stop = self.match(self.byte(S.add(self.s, self.z)))
        if self.bounded:
            stop = S.or_(S.and_(S.ult(self.z, self.n), stop), S.eq(self.z, self.n))
        assume = [S.ule(const(64, USER_LO), self.s), S.ult(self.s, const(64, USER_HI)), stop, S.ult(self.z, const(64, USER_HI - USER_LO)),
                  S.ule(S.add(self.s, self.z), const(64, USER_HI))]
        if not self.induct:
            assume.append(S.ule(self.z, const(64, self.maxlen)))
        return params, assume

    def byte(self, addr):
        st = X.State()
        st.regions, st.mem = self.regions, S.mem_var('M')
        return X.byte(st, addr)

    def at(self, off):
        return self.match(self.byte(S.add(self.s, off)))

    def some_match(self, lo, hi, st=None, given=(), down=False, anchor=None):
        return span(self, st, lo, hi, self.at, given, down, anchor)

    def last_readable(self):
        return S.ite(S.eq(self.z, self.n), S.sub(self.n, const(64, 1)), self.z) if self.bounded else self.z

    def stop_end(self, a, n):
        if self.bounded:
            return None
        p = self.owner(a) if hasattr(self, 'owner') else self.s
        if p is not self.s and p is not getattr(self, 'b', None):
            return None
        start = S.shl(page(last_of(a, n)), const(64, 12))
        return [S.sub(last_of(a, n), p), S.ite(S.ult(p, start), S.sub(start, p), const(64, 0))]

    def early(self, a, n):
        out = [S.ult(page(S.add(self.s, self.last_readable())), page(last_of(a, n))), S.ult(page(a), page(self.s))]
        if self.bounded:
            out.append(S.is_zero(self.n))
        return S.and_(nonempty(n), S.or_(*out))

    def early_store(self, e):
        return S.and_(e[3], S.TRUE)

    def loads_unsafe(self, st, last):
        out = []
        s = self.s
        unsafe = [S.and_(c, S.or_(S.ult(page(a), page(s)), S.ult(page(S.add(s, last)), page(S.add(a, const(64, n - 1)))))) for a, n, _, c in st.loads]
        if unsafe:
            if self.bounded:
                unsafe.append(S.is_zero(self.n))
            out.append(('every load in the pages of the object', [S.or_(*unsafe)]))
        mis = [S.not_(S.is_zero(S.band(a, const(64, n - 1)))) for a, n, _ in st.aligned]
        if mis:
            out.append(('aligned loads aligned', [S.or_(*mis)]))
        if st.stores:
            raise Failure('stores at %s' % ', '.join('%#x' % e[2] for e in st.stores))
        return out

    def obligations(self, st):
        s = self.s
        found, idx = self.answer(st)
        lo = S.sub(st.front_lo, s) if st.front_lo is not None else const(64, 0)
        ends = [(lo, None)] + ([(None, self.n)] if self.bounded else [])
        out = [('the answer is a match', [found] + pinned_not_alt(self, st, idx, self.at, ends, [found]))]
        if self.bounded:
            out.append(('the answer within the n bytes', [found, S.not_(S.ult(idx, self.n))]))
        out.append(('no match before the answer', [found] + self.some_match(lo, idx, st, [found], down=self.bounded, anchor=self.n if self.bounded else None)))
        if st.front_lo is not None:
            out.append(('the answer at or past the frontier', [found, S.ult(idx, lo)]))
        last = idx
        if self.bounded:
            out.append(('no match in the n bytes when there is no answer', [S.not_(found)] + self.some_match(lo, self.n, st, [S.not_(found)], down=True)))
            last = S.ite(found, idx, S.sub(self.n, const(64, 1)))
        for f in st.front_bytes:
            out.append(('the byte at a loop\'s frontier in the object', [S.ult(S.add(s, last), f)]))
        return out + self.loads_unsafe(st, last), [s, idx, self.z] + ([self.n] if self.bounded else [])

    def frontier_checks(self, st, f, lo):
        s = self.s
        out = [('the frontier past s', [S.ule(f, s)])]
        if lo is not None:
            out.append(('the frontier at or past the previous loop\'s', [S.ult(f, lo)]))
        if self.bounded:
            out.append(('the frontier within the object', [S.ult(self.n, S.sub(f, s))]))
        return out

    def loads_by(self, st, f, mode, step, what):
        out = []
        s = self.s
        if st.loads:
            if mode == 'B':
                bad = [S.and_(c, S.ult(page(S.sub(f, const(64, 1))), page(S.add(a, const(64, n - 1))))) for a, n, _, c in st.loads]
                out.append(('%s in the pages up to the frontier\'s' % what, [S.or_(*bad)]))
            else:
                bad = [S.and_(c, S.ult(S.add(f, const(64, step)), S.add(a, const(64, n)))) for a, n, _, c in st.loads]
                out.append(('%s end by the frontier and a step' % what, [S.or_(*bad)]))
            out.append(('%s after s\'s page' % what, [S.or_(*[S.and_(c, S.ult(page(a), page(s))) for a, _, _, c in st.loads])]))
        mis = [S.not_(S.is_zero(S.band(a, const(64, n - 1)))) for a, n, _ in st.aligned]
        if mis:
            out.append(('%s: aligned ones aligned' % what, [S.or_(*mis)]))
        return out

    def base_case(self, st, f, mode, step):
        s = self.s
        lo = S.sub(st.front_lo, s) if st.front_lo is not None else const(64, 0)
        out = self.frontier_checks(st, f, st.front_lo)
        out.append(('no match before the loop', self.some_match(lo, S.sub(f, s), st)))
        return out + self.loads_by(st, f, mode, step, 'the loads before the loop')

    def general(self, f):
        return [S.ule(S.sub(f, self.s), self.z)]

    def candidates(self, step):
        out = [('no stop in the %d bytes from F' % c,
                (lambda c: lambda st, f: S.and_(*[S.not_(self.at(S.add(S.sub(f, self.s), const(64, j)))) for j in range(c)]))(c))
               for c in sorted({32, 64, 128, step, 2 * step}) if c <= 256]
        if not self.bounded:
            return out
        return out + [('the next iteration inside the object', lambda st, f: S.ule(S.add(S.sub(f, self.s), const(64, step)), self.n)),
                      ('the frontier inside the object', lambda st, f: S.ule(S.sub(f, self.s), self.n))]

    def step_case(self, st, f, f2, mode, step, cov=None):
        s = self.s
        out = [('no match in the iteration', self.some_match(S.sub(st.front_lo, s), S.sub(f2, s), st))]
        if self.bounded:
            out.append(('the next frontier within the object', [S.ult(self.n, S.sub(f2, s))]))
        return out + self.loads_by(st, f2, mode, step, 'the iteration\'s loads')

    def mode(self, solver, st, f, step):
        if not st.loads or solver.check(*st.pc, S.or_(*[S.and_(c, S.ult(page(S.sub(f, const(64, 1))), page(S.add(a, const(64, n - 1)))))
                                                         for a, n, _, c in st.loads])) == 'unsat':
            return 'B'
        if step <= 4096 and solver.check(*st.pc, S.not_(S.is_zero(S.band(f, const(64, step - 1))))) == 'unsat':
            return 'A'
        return 'B'

    def show(self):
        return [self.s, self.z] + ([self.n] if self.bounded else [])


def strlen_tail_checks(spec, st, start, lo, at):
    a = st.gpr['rdi']
    return [('strlen_tail is given the string start', [S.not_(S.eq(st.gpr['rsi'], start))]),
            ('strlen_tail needs a 16-aligned pointer', [S.not_(S.is_zero(S.band(a, const(64, 15))))]),
            ('strlen_tail starts past the string start', [S.ule(a, start)]),
            ('no NUL before the strlen_tail pointer', span(spec, st, lo, S.sub(a, start), at))]


class Strlen(Scan):

    def params(self):
        return [self.s]

    def match(self, b):
        return S.is_zero(b)

    def answer(self, st):
        return S.TRUE, st.gpr['rax']

    def contracts(self, img, entry):
        return {t: self.c_tail for t in named_targets(img, entry, ('strlen_tail_',))}

    def c_tail(self, prover, st):
        lo = S.sub(st.front_lo, self.s) if st.front_lo is not None else const(64, 0)
        return tail_call(self, prover, st, strlen_tail_checks(self, st, self.s, lo, self.at))


class StrlenTail(Strlen):

    def setup(self, al, align):
        params, assume = Strlen.setup(self, al, align)
        delta = var('adelta', 64)
        self.a = self.front0 = S.add(self.s, delta)
        return [self.a, self.s], assume + [S.is_zero(S.band(self.a, const(64, 15))), S.ult(const(64, 0), delta), S.ule(delta, self.z)]

    def contracts(self, img, entry):
        return {}


class Memchr(Scan):
    bounded = True
    table_slots = ('chr',)

    def params(self):
        self.c = var('c', 64)
        self.n = var('n', 64)
        return [self.s, self.c, self.n]

    def match(self, b):
        return S.eq(b, S.extract(self.c, 7, 0))

    def answer(self, st):
        r = st.gpr['rax']
        return S.not_(S.is_zero(r)), S.sub(r, self.s)

    def contracts(self, img, entry):
        return {t: self.c_large for t in named_targets(img, entry, ('memchr_large_', 'chr_loop_', 'chr_scan_'))}

    def c_large(self, prover, st):
        frm = st.gpr['rdi']
        f, d = S.sub(frm, self.s), large_head(frm)
        out = [('memchr_large is given a pointer at or past s', [S.ult(frm, self.s)]),
               ('memchr_large is given c', [S.not_(S.eq(S.extract(st.gpr['rsi'], 7, 0), S.extract(self.c, 7, 0)))]),
               ('memchr_large is given the rest of n', [S.not_(S.eq(st.gpr['rdx'], S.sub(self.n, f)))]),
               ('memchr_large\'s n past its head', [S.ule(st.gpr['rdx'], d)])]
        lo = S.sub(st.front_lo, self.s) if st.front_lo is not None else const(64, 0)
        out.append(('no match before memchr_large\'s head ends', self.some_match(lo, S.add(f, d), st)))
        return tail_call(self, prover, st, out)


def large_head(s):
    return S.sub(const(64, 32), S.band(s, const(64, 15)))


class MemchrLarge(Memchr):

    def setup(self, a, align):
        params, assume = Memchr.setup(self, a, align)
        d = large_head(self.s)
        return params, assume + [S.ult(d, self.n)] + [S.or_(S.ule(d, const(64, j)), S.not_(self.at(const(64, j)))) for j in range(32)]

    def keep_unrolling(self, prev, now):
        # Short alignment loops in multi-loop kernels consume one vector while
        # the main loop consumes 4+ vectors; single-loop chr_scan inducts at 1.
        return False

    def contracts(self, img, entry):
        return {}


class Strnlen(Scan):
    bounded = True

    def params(self):
        self.n = var('n', 64)
        return [self.s, self.n]

    def match(self, b):
        return S.is_zero(b)

    def answer(self, st):
        r = st.gpr['rax']
        return S.ult(r, self.n), r

    def obligations(self, st):
        out, show = Scan.obligations(self, st)
        r = st.gpr['rax']
        return out + [('the answer n without a NUL in the n bytes', [S.ule(self.n, r), S.not_(S.eq(r, self.n))])], show

    def contracts(self, img, entry):
        return {t: self.c_large for t in named_targets(img, entry, ('strnlen_large_',))}

    def c_large(self, prover, st):
        frm = st.gpr['rsi']
        delta = S.sub(frm, self.s)
        d = S.add(delta, large_head(frm))
        out = [('strnlen_large is given s', [S.not_(S.eq(st.gpr['rdi'], self.s))]),
               ('strnlen_large is given from at or past s', [S.ult(frm, self.s)]),
               ('strnlen_large head length does not wrap', [S.ult(d, delta)]),
               ('strnlen_large is given n', [S.not_(S.eq(st.gpr['rdx'], self.n))]),
               ('strnlen_large\'s n past its head', [S.ule(self.n, d)])]
        lo = S.sub(st.front_lo, self.s) if st.front_lo is not None else const(64, 0)
        out.append(('no NUL before strnlen_large\'s head ends', self.some_match(lo, d, st)))
        return tail_call(self, prover, st, out)


class StrnlenLarge(Strnlen):

    def setup(self, a, align):
        params, assume = Strnlen.setup(self, a, align)
        delta = var('fdelta', 64)
        self.frm = S.add(self.s, delta)
        d = S.add(delta, large_head(self.frm))
        # The caller has ruled out NULs through align_down(from, 16) + 32
        # (exclusive). Rounding to 32 can revisit its final 16 bytes.
        known = S.sub(d, const(64, 16))
        self.front0 = S.add(self.s, known)
        assume += [S.ule(delta, d), S.ult(d, self.n), S.ule(d, self.z)]
        assume += [S.not_(self.at(S.add(known, const(64, j)))) for j in range(16)]
        return [self.s, self.frm, self.n], assume

    def contracts(self, img, entry):
        return {}


class StrCompare(Scan):

    def setup(self, a, align):
        self.base, self.s, self.A = aligned_pointer('a', a, align)
        self.bbase, self.b, self.B = aligned_pointer('b', 0, 1)
        self.regions = [(self.base, self.A), (self.bbase, self.B)]
        self.z, self.i = var('z', 64), var('i', 64)
        s, b, z = self.s, self.b, self.z
        assume = [S.ule(const(64, USER_LO), s), S.ult(s, const(64, USER_HI)), S.ule(const(64, USER_LO), b), S.ult(b, const(64, USER_HI)),
                  self.at(z), S.ult(z, const(64, USER_HI - USER_LO)), S.ule(S.add(s, z), const(64, USER_HI)), S.ule(S.add(b, z), const(64, USER_HI))]
        if not self.induct:
            assume.append(S.ule(z, const(64, self.maxlen)))
        return [s, b], assume

    def bytes_at(self, off):
        return S.select(self.A, S.add(S.sub(self.s, self.base), off)), S.select(self.B, S.add(S.sub(self.b, self.bbase), off))

    def at(self, off):
        x, y = self.bytes_at(off)
        return S.or_(S.not_(S.eq(x, y)), S.is_zero(x))

    def owner(self, addr):
        return owner(addr, ((self.s, self.base), (self.b, self.bbase)))

    def twin(self, p, f):
        return f if p is self.s else S.add(self.b, S.sub(f, self.s))

    def early(self, a, n):
        p = self.owner(a)
        return S.and_(nonempty(n), S.or_(S.ult(page(S.add(p, self.z)), page(last_of(a, n))), S.ult(page(a), page(p))))

    def loads_unsafe(self, st, last):
        out = []
        unsafe = [S.and_(c, S.or_(S.ult(page(a), page(self.owner(a))), S.ult(page(S.add(self.owner(a), last)), page(last_of(a, n)))))
                  for a, n, _, c in st.loads]
        if unsafe:
            out.append(('every load in the pages of its string up to the answer', [S.or_(*unsafe)]))
        if st.stores:
            raise Failure('stores at %s' % ', '.join('%#x' % e[2] for e in st.stores))
        return out

    def loads_by(self, st, f, mode, step, what):
        return []

    def mode(self, solver, st, f, step):
        return 'B'

    def frontier_checks(self, st, f, lo):
        out = [('the frontier at or past a', [S.ult(f, self.s)])]
        if lo is not None:
            out.append(('the frontier at or past the previous loop\'s', [S.ult(f, lo)]))
        return out

    def contracts(self, img, entry):
        return {t: self.c_tail for t in named_targets(img, entry, ('strcmp_tail_',))}

    def c_tail(self, prover, st):
        f = st.gpr['rdi']
        out = [('strcmp_tail is given b as far on as a', [S.not_(S.eq(S.sub(st.gpr['rsi'], self.b), S.sub(f, self.s)))])]
        return tail_call(self, prover, st, out + self.base_case(st, f, 'B', 1))

    def answer(self, st):
        r = S.extract(st.gpr['rax'], 31, 0)
        sa = {x.args[1].id: x for x in selects(r) if x.args[0] is self.A}
        if len(sa) == 1:
            return S.TRUE, S.sub(next(iter(sa.values())).args[1], S.sub(self.s, self.base))
        if sa or not S.is_const(r):
            raise Failure('an answer from %d of a\'s bytes' % len(sa))
        for a, n, _, c in reversed(st.loads):
            if n == 1 and c is S.TRUE and self.owner(a) is self.s:
                w = S.sub(a, self.s)
                x, y = self.bytes_at(w)
                if self.solver.check(*st.pc, S.not_(S.and_(self.at(w), S.eq(r, S.sub(S.zext(x, 32), S.zext(y, 32)))))) == 'unsat':
                    return S.TRUE, w
        raise Failure('a constant answer with no byte of a to witness it')

    def obligations(self, st):
        out, show = Scan.obligations(self, st)
        r = S.extract(st.gpr['rax'], 31, 0)
        lo = S.sub(st.front_lo, self.s) if st.front_lo is not None else const(64, 0)

        def right(j):
            x, y = self.bytes_at(j)
            return S.eq(r, S.sub(S.zext(x, 32), S.zext(y, 32)))
        forms = pinned(self, st, self.answer(st)[1], right, [(lo, None)])
        return [('the answer the difference of the bytes at its index', [S.not_(f) for f in forms])] + out, show

    def show(self):
        return [self.s, self.b, self.z, self.i]


class Writer:

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def inside(self, a, nb):
        return S.and_(S.ule(self.d, a), S.ule(S.add(a, nb), S.add(self.d, self.n)))

    def early_store(self, e):
        a, nb, rip, c, lanes = e
        if isinstance(nb, S.T):
            return S.and_(c, S.not_(S.is_zero(nb)), S.not_(self.inside(a, nb)))
        return S.and_(c, S.not_(self.inside(a, const(64, nb))))

    def intervals(self, stores):
        out = []
        for a, nb, rip, c, lanes in stores:
            lo = S.sub(a, self.d)
            out.append((lo, S.add(lo, nb if isinstance(nb, S.T) else const(64, nb)), c))
        return out

    def wrong_values(self, stores):
        bad = []
        for a, nb, rip, c, lanes in stores:
            idx = S.sub(a, self.d)
            if isinstance(lanes, tuple):
                bad.append(S.and_(c, S.not_(S.is_zero(nb)), self.movs_wrong(idx, nb, *lanes[1:])))
                continue
            for j, v in enumerate(lanes):
                cond = S.and_(c, S.not_(S.eq(v, self.expected_at(S.add(idx, const(64, j))))))
                if isinstance(nb, S.T):
                    cond = S.and_(cond, S.not_(S.is_zero(nb)))
                bad.append(cond)
        return S.or_(*bad)

    def uncovered(self, ivs, lo, hi):
        i = self.i
        return [S.ule(lo, i), S.ult(i, hi)] + [S.not_(S.and_(c, S.ule(a, i), S.ult(i, b))) for a, b, c in ivs]

    def obligations(self, st):
        out = [('the answer is d', [S.not_(S.eq(st.gpr['rax'], self.d))])]
        wv = self.wrong_values(st.stores)
        if wv is not S.FALSE:
            out.append(('every store writes the expected bytes', [wv]))
        out.append(('every byte of the object written', self.uncovered(st.cover + self.intervals(st.stores), const(64, 0), self.n)))
        return out, self.show()

    def base_case(self, st, f, mode, step, down=False):
        out = [('the frontier at or past d', [S.ult(f, self.d)])]
        if st.front_lo is not None and not down:
            out.append(('the frontier at or past the previous loop\'s', [S.ult(f, st.front_lo)]))
        wv = self.wrong_values(st.stores)
        if wv is not S.FALSE:
            out.append(('the stores before the loop write the expected bytes', [wv]))
        return out

    def cover_general(self, st, lo, hi):
        return st.cover + self.intervals(st.stores) + ([(lo, hi, S.TRUE)] if lo is not None else [])

    def step_case(self, st, f, f2, mode, step, cov=None):
        out = []
        wv = self.wrong_values(st.stores)
        if wv is not S.FALSE:
            out.append(('the iteration\'s stores write the expected bytes', [wv]))
        if cov is not None:
            out.append(('the iteration covers its part of d', self.uncovered(st.cover + self.intervals(st.stores), *cov)))
        return out

    def candidates(self, step):
        return [('the next iteration inside the object', lambda st, f: S.ule(S.add(S.sub(f, self.d), const(64, step)), self.n)),
                ('the frontier inside the object', lambda st, f: S.ule(S.sub(f, self.d), self.n)),
                ('the frontier at or past d', lambda st, f: S.ule(self.d, f))]

    def general(self, f):
        return []

    def mode(self, solver, st, f, step):
        return 'B'


class Fill(Writer):
    table_slots = ('fill',)

    def setup(self, a, align):
        self.base, self.d, arr = aligned_pointer('d', a, align)
        self.regions = [(self.base, arr)]
        self.c, self.n, self.i = var('c', 64), var('n', 64), var('i', 64)
        assume = [S.ule(const(64, USER_LO), self.d), S.ult(self.d, const(64, USER_HI)), S.ult(self.n, const(64, USER_HI)),
                  S.ule(S.add(self.d, self.n), const(64, USER_HI))]
        if not self.induct:
            assume.append(S.ule(self.n, const(64, self.maxlen)))
        return [self.d, self.c, self.n], assume

    def expected_at(self, idx):
        return S.extract(self.c, 7, 0)

    def contracts(self, img, entry):
        return {t: self.c_large for t in named_targets(img, entry, ('fill_large_', 'fill_'))}

    def c_large(self, prover, st):
        out = [('fill_large is given d', [S.not_(S.eq(st.gpr['rdi'], self.d))]),
               ('fill_large is given c', [S.not_(S.eq(S.extract(st.gpr['rsi'], 7, 0), S.extract(self.c, 7, 0)))]),
               ('fill_large is given n', [S.not_(S.eq(st.gpr['rdx'], self.n))]),
               ('fill_large\'s n past 512', [S.ule(self.n, const(64, 512))])]
        return tail_call(self, prover, st, out)

    def movs_wrong(self, idx, count, src, arr, off):
        return S.TRUE

    def early(self, a, n):
        return S.and_(nonempty(n), S.not_(self.inside(a, n if isinstance(n, S.T) else const(64, n))))

    def show(self):
        return [self.d, self.n, self.c, self.i]


class FillLarge(Fill):

    def setup(self, a, align):
        params, assume = Fill.setup(self, a, align)
        return params, assume + [S.ult(const(64, 512), self.n)]

    def contracts(self, img, entry):
        return {}


class Copy(Writer):
    table_slots = ('copy_no',)

    def setup(self, a, align):
        self.base, self.d, darr = aligned_pointer('d', a, align)
        self.sbase, self.s, sarr = aligned_pointer('s', 0, 1)
        self.regions = [(self.base, darr), (self.sbase, sarr)]
        self.src = sarr
        self.n, self.i = var('n', 64), var('i', 64)
        d, s, n = self.d, self.s, self.n
        assume = [S.ule(const(64, USER_LO), d), S.ult(d, const(64, USER_HI)), S.ule(const(64, USER_LO), s), S.ult(s, const(64, USER_HI)),
                  S.ult(n, const(64, USER_HI)), S.ule(S.add(d, n), const(64, USER_HI)), S.ule(S.add(s, n), const(64, USER_HI)),
                  S.or_(S.ule(S.add(d, n), s), S.ule(S.add(s, n), d))]
        if not self.induct:
            assume.append(S.ule(n, const(64, self.maxlen)))
        return [d, s, n], assume

    def expected_at(self, idx):
        return S.select(self.src, S.add(S.sub(self.s, self.sbase), idx))

    def contracts(self, img, entry):
        out = {t: self.c_large for t in named_targets(img, entry, ('copy_large_',))}
        for slot in ('copy_no', 'copy_of', 'copy_ob'):
            for t in named_targets(img, entry, (slot + '_',)):
                out[t] = (lambda s: lambda prover, st: self.c_large(prover, st, s))(slot)
        return out

    def c_large(self, prover, st, slot=None):
        if getattr(self, 'window', False) and st.stores:
            raise Failure('stores before copy_large: the source it copies may have changed')
        out = [('copy_large is given d', [S.not_(S.eq(st.gpr['rdi'], self.d))]),
               ('copy_large is given s', [S.not_(S.eq(st.gpr['rsi'], self.s))]),
               ('copy_large is given n', [S.not_(S.eq(st.gpr['rdx'], self.n))]),
               ('copy_large\'s n past 512', [S.ule(self.n, const(64, 512))])]
        if getattr(self, 'window', False):
            if slot == 'copy_ob':
                out.append(('copy_ob\'s d - s < n', [S.not_(S.ult(S.sub(self.d, self.s), self.n))]))
            elif slot == 'copy_of':
                out.append(('copy_of\'s s - d < n', [S.not_(S.ult(S.sub(self.s, self.d), self.n))]))
            elif slot == 'copy_no':
                out.append(('copy_no\'s d and s disjoint',
                            [S.not_(S.or_(S.ule(S.add(self.d, self.n), self.s), S.ule(S.add(self.s, self.n), self.d)))]))
        return tail_call(self, prover, st, out)

    def movs_wrong(self, idx, count, src, arr, off):
        return S.not_(S.eq(idx, S.sub(src, self.s)))

    def early(self, a, n):
        s = self.s
        return S.and_(nonempty(n), S.or_(S.is_zero(self.n), S.ult(page(a), page(s)), S.ult(page(S.add(s, S.sub(self.n, const(64, 1)))),
                                                                                         page(last_of(a, n)))))

    def early_strict(self, a, n):
        # Sufficient byte-range check: [a, a + n) <= [s, s + self.n) implies page safety
        # and cancels self.s symbolically when a = s + (dp - d) + off.
        nb = n if isinstance(n, S.T) else const(64, n)
        lo = S.sub(a, self.s)
        hi = S.add(lo, nb)
        return S.and_(nonempty(n), S.or_(S.ult(hi, lo), S.ult(self.n, hi)))

    def show(self):
        return [self.d, self.s, self.n, self.i]


class Move(Copy):
    window = True
    table_slots = ('copy_no', 'copy_of', 'copy_ob')

    def setup(self, a, align):
        self.base, self.d, arr = aligned_pointer('d', a, align)
        self.s = var('s', 64)
        self.sbase = self.base
        self.regions = [(self.base, arr)]
        self.aliases = [(self.s, 0, S.sub(self.s, self.base))]
        self.src = arr
        self.foreign = S.variables(self.s)
        self.n, self.i = var('n', 64), var('i', 64)
        d, s, n = self.d, self.s, self.n
        assume = [S.ule(const(64, USER_LO), d), S.ult(d, const(64, USER_HI)), S.ule(const(64, USER_LO), s), S.ult(s, const(64, USER_HI)),
                  S.ult(n, const(64, USER_HI)), S.ule(S.add(d, n), const(64, USER_HI)), S.ule(S.add(s, n), const(64, USER_HI))]
        if not self.induct:
            assume.append(S.ule(n, const(64, self.maxlen)))
        return [d, s, n], assume

    def movs_wrong(self, idx, count, src, arr, off):
        j = var('j', 64)
        return S.or_(S.not_(S.eq(idx, S.sub(src, self.s))),
                     S.and_(S.ult(j, count), S.not_(S.eq(S.select(arr, S.add(off, j)), S.select(self.src, S.add(off, j))))))


class CopyLarge(Move):

    def setup(self, a, align):
        params, assume = Move.setup(self, a, align)
        return params, assume + [S.ult(const(64, 64), self.n)]

    def contracts(self, img, entry):
        return {}


class CopyNo(Copy):

    def setup(self, a, align):
        params, assume = Copy.setup(self, a, align)
        return params, assume + [S.ult(const(64, 512), self.n)]

    def contracts(self, img, entry):
        return {}

    def loop_specs(self, img, entry):
        # Detect custom multi-pointer loops in copy_no_nt2 (two-page streaming,
        # 2 back-edges) and copy_no_bidir / copy_no_ntb (head+tail converging,
        # 1 back-edge with +64/-64 pointer pairs).
        loops = _search.natural_loops(img, entry)
        out = {}
        for head, info in loops.items():
            insns = info['insns']
            body = info['body']
            if len(info['backs']) == 1:
                spec = self._detect_bidir_loop(body, insns)
                if spec is not None:
                    out[head] = spec
                continue
            if len(info['backs']) != 2:
                continue
            nt_stores = []
            loads = []
            decs = set()
            cmps = []
            written = set()
            for pc in sorted(body):
                j = insns[pc]
                mn = j['mnemonic']
                ops = j['ops']
                for r in j['regs']:
                    if r['access'] in ('Write', 'ReadWrite', 'CondWrite') and r['full'] in X.GPR:
                        written.add(X.GPR[r['full']][0])
                if mn in ('movntdq', 'vmovntdq') and ops and ops[0]['kind'] == 'Memory':
                    m = ops[0]['mem']
                    if m.get('base') in X.GPR and m.get('index') in (None, 'none'):
                        nt_stores.append((X.GPR[m['base']][0], m.get('disp', 0), m['size']))
                elif mn in ('movdqu', 'movups', 'vmovdqu', 'vmovdqu64', 'vmovdqu32', 'vmovdqu8', 'vmovups') and len(ops) >= 2 and ops[1]['kind'] == 'Memory':
                    m = ops[1]['mem']
                    if m.get('base') in X.GPR and m.get('index') in (None, 'none'):
                        loads.append((X.GPR[m['base']][0], m.get('disp', 0), m['size']))
                elif mn == 'dec' and ops and ops[0]['kind'] == 'Register' and ops[0]['reg'] in X.GPR:
                    decs.add(X.GPR[ops[0]['reg']][0])
                elif mn == 'cmp' and len(ops) == 2 and all(o['kind'] == 'Register' and o['reg'] in X.GPR for o in ops):
                    cmps.append((X.GPR[ops[0]['reg']][0], X.GPR[ops[1]['reg']][0]))
            if not nt_stores or len(decs) != 1:
                continue
            dp_regs = {r for r, _, _ in nt_stores}
            if len(dp_regs) != 1:
                continue
            reg_dp = next(iter(dp_regs))
            low_sts = [(disp, sz) for _, disp, sz in nt_stores if 0 <= disp < 4096]
            hi_sts = [(disp - 4096, sz) for _, disp, sz in nt_stores if 4096 <= disp < 8192]
            if not low_sts or sorted(low_sts) != sorted(hi_sts):
                continue
            step = sum(sz for _, sz in low_sts)
            if step <= 0 or 4096 % step != 0 or (step & (step - 1)):
                continue
            sp_regs = {r for r, disp, _ in loads if disp == 0} & {r for r, disp, _ in loads if disp == 4096}
            end2_regs = {b for a, b in cmps if a == reg_dp} | {a for a, b in cmps if b == reg_dp}
            if len(sp_regs) != 1 or len(end2_regs) != 1:
                continue
            reg_sp = next(iter(sp_regs))
            reg_j = next(iter(decs))
            reg_end2 = next(iter(end2_regs))
            if written != {reg_dp, reg_sp, reg_j}:
                continue
            out[head] = self._nt2_loop_spec(body, reg_dp, reg_sp, reg_j, reg_end2, step)
        return out

    def _detect_bidir_loop(self, body, insns):
        stores = {}
        loads = {}
        adds = {}
        cmps = []
        written = set()
        store_mns = ('movntdq', 'vmovntdq', 'movdqa', 'vmovdqa', 'vmovdqa64', 'vmovdqa32', 'movdqu', 'vmovdqu', 'vmovdqu64', 'vmovdqu32')
        load_mns = ('movdqu', 'movups', 'vmovdqu', 'vmovdqu64', 'vmovdqu32', 'vmovdqu8', 'vmovups')
        for pc in sorted(body):
            j = insns[pc]
            mn = j['mnemonic']
            ops = j['ops']
            for r in j['regs']:
                if r['access'] in ('Write', 'ReadWrite', 'CondWrite') and r['full'] in X.GPR:
                    written.add(X.GPR[r['full']][0])
            if mn in store_mns and ops and ops[0]['kind'] == 'Memory':
                m = ops[0]['mem']
                if m.get('base') in X.GPR and m.get('index') in (None, 'none'):
                    stores.setdefault(X.GPR[m['base']][0], []).append((m.get('disp', 0), m['size']))
            elif mn in load_mns and len(ops) >= 2 and ops[1]['kind'] == 'Memory':
                m = ops[1]['mem']
                if m.get('base') in X.GPR and m.get('index') in (None, 'none'):
                    loads.setdefault(X.GPR[m['base']][0], []).append((m.get('disp', 0), m['size']))
            elif mn == 'add' and len(ops) == 2 and ops[0]['kind'] == 'Register' and ops[0]['reg'] in X.GPR and ops[1]['kind'] == 'Immediate':
                reg = X.GPR[ops[0]['reg']][0]
                imm = ops[1]['imm']
                if imm >= (1 << 63):
                    imm -= (1 << 64)
                adds[reg] = adds.get(reg, 0) + imm
            elif mn == 'cmp' and len(ops) == 2 and all(o['kind'] == 'Register' and o['reg'] in X.GPR for o in ops):
                cmps.append((X.GPR[ops[0]['reg']][0], X.GPR[ops[1]['reg']][0]))
        if len(stores) != 2 or len(loads) != 2:
            return None
        dp_pos = [r for r, vs in stores.items() if adds.get(r) == 64 and sum(sz for _, sz in vs) == 64]
        dp_neg = [r for r, vs in stores.items() if adds.get(r) == -64 and sum(sz for _, sz in vs) == 64]
        sp_pos = [r for r, vs in loads.items() if adds.get(r) == 64 and sum(sz for _, sz in vs) == 64]
        sp_neg = [r for r, vs in loads.items() if adds.get(r) == -64 and sum(sz for _, sz in vs) == 64]
        if len(dp_pos) != 1 or len(dp_neg) != 1 or len(sp_pos) != 1 or len(sp_neg) != 1:
            return None
        reg_dp_lo, reg_dp_hi, reg_sp_lo, reg_sp_hi = dp_pos[0], dp_neg[0], sp_pos[0], sp_neg[0]
        if written != {reg_dp_lo, reg_dp_hi, reg_sp_lo, reg_sp_hi}:
            return None
        if (reg_dp_lo, reg_dp_hi) not in cmps and (reg_dp_hi, reg_dp_lo) not in cmps:
            return None
        return self._bidir_loop_spec(body, reg_dp_lo, reg_dp_hi, reg_sp_lo, reg_sp_hi)

    def _bidir_loop_spec(self, body, reg_dp_lo, reg_dp_hi, reg_sp_lo, reg_sp_hi):
        d, s, n = self.d, self.s, self.n

        def check(prover, st, hit, back=False):
            if not back:
                dp_lo0, dp_hi0 = st.gpr[reg_dp_lo], st.gpr[reg_dp_hi]
                sp_lo0, sp_hi0 = st.gpr[reg_sp_lo], st.gpr[reg_sp_hi]
                obs = [
                    ('bidir base: dp_lo0 aligned to 64', [S.not_(S.is_zero(S.band(dp_lo0, const(64, 63))))]),
                    ('bidir base: dp_hi0 aligned to 64', [S.not_(S.is_zero(S.band(dp_hi0, const(64, 63))))]),
                    ('bidir base: dp_lo0 at or past d', [S.ult(dp_lo0, d)]),
                    ('bidir base: dp_lo0 < dp_hi0', [S.ule(dp_hi0, dp_lo0)]),
                    ('bidir base: dp_hi0 + 64 <= d + n', [S.ult(S.add(d, n), S.add(dp_hi0, const(64, 64)))]),
                    ('bidir base: dp_hi0 + 64 >= d + n - 64', [S.ult(S.add(dp_hi0, const(64, 64)), S.sub(S.add(d, n), const(64, 64)))]),
                    ('bidir base: sp_lo0 - s == dp_lo0 - d', [S.not_(S.eq(S.sub(sp_lo0, s), S.sub(dp_lo0, d)))]),
                    ('bidir base: sp_hi0 - s == dp_hi0 - d', [S.not_(S.eq(S.sub(sp_hi0, s), S.sub(dp_hi0, d)))]),
                ]
                wv = self.wrong_values(st.stores)
                if wv is not S.FALSE:
                    obs.append(('bidir base: pre-loop stores write expected bytes', [wv]))
                prover.later(prover.prove, st, obs, self.show())
                return {'dp_lo0': dp_lo0, 'dp_hi0': dp_hi0, 'sp_lo0': sp_lo0, 'sp_hi0': sp_hi0,
                        'w_lo0': S.sub(dp_lo0, d), 'w_hi0': S.sub(dp_hi0, d)}

            ctx = hit['ctx']
            dp_lo0, dp_hi0 = ctx['dp_lo0'], ctx['dp_hi0']
            sp_lo0, sp_hi0 = ctx['sp_lo0'], ctx['sp_hi0']
            w_lo0, w_hi0, k = ctx['w_lo0'], ctx['w_hi0'], ctx['k']
            k_next = S.add(k, const(64, 64))
            dp_lo_next = S.add(dp_lo0, k_next)
            dp_hi_next = S.sub(dp_hi0, k_next)
            ivs = self.intervals(st.stores)
            lo_start = S.add(w_lo0, k)
            hi_start = S.sub(w_hi0, k)
            obs = [
                ('bidir step: dp_lo == dp_lo0 + k + 64', [S.not_(S.eq(st.gpr[reg_dp_lo], dp_lo_next))]),
                ('bidir step: dp_hi == dp_hi0 - k - 64', [S.not_(S.eq(st.gpr[reg_dp_hi], dp_hi_next))]),
                ('bidir step: sp_lo == sp_lo0 + k + 64', [S.not_(S.eq(st.gpr[reg_sp_lo], S.add(sp_lo0, k_next)))]),
                ('bidir step: sp_hi == sp_hi0 - k - 64', [S.not_(S.eq(st.gpr[reg_sp_hi], S.sub(sp_hi0, k_next)))]),
                ('bidir step: k_next < K_LIMIT', [S.ule(const(64, K_LIMIT), k_next)]),
                ('bidir step: dp_lo_next < dp_hi_next', [S.ule(dp_hi_next, dp_lo_next)]),
                ('bidir step: dp_lo0 <= dp_lo_next', [S.ult(dp_lo_next, dp_lo0)]),
                ('bidir step: dp_hi_next <= dp_hi0', [S.ult(dp_hi0, dp_hi_next)]),
                ('bidir step: low stripe covered', self.uncovered(ivs, lo_start, S.add(lo_start, const(64, 64)))),
                ('bidir step: high stripe covered', self.uncovered(ivs, hi_start, S.add(hi_start, const(64, 64)))),
            ]
            wv = self.wrong_values(st.stores)
            if wv is not S.FALSE:
                obs.append(('bidir step: stores write expected bytes', [wv]))
            prover.later(prover.prove, st, obs, self.show())
            return None

        def havoc(prover, st, ctx):
            dp_lo0, dp_hi0 = ctx['dp_lo0'], ctx['dp_hi0']
            sp_lo0, sp_hi0 = ctx['sp_lo0'], ctx['sp_hi0']
            w_lo0, w_hi0 = ctx['w_lo0'], ctx['w_hi0']
            tag = 'bidir_%d_' % (prover.loops + 1)
            k = S.concat(var(tag + 'k_hi', 58), const(6, 0))
            ctx['k'] = k
            dp_lo = S.add(dp_lo0, k)
            dp_hi = S.sub(dp_hi0, k)
            g = st.copy()
            g.gpr[reg_dp_lo] = dp_lo
            g.gpr[reg_dp_hi] = dp_hi
            g.gpr[reg_sp_lo] = S.add(sp_lo0, k)
            g.gpr[reg_sp_hi] = S.sub(sp_hi0, k)
            g.regions[0] = (g.regions[0][0], S.mem_var(tag + 'dst'))
            g.vec, g.k, g.flags = {}, {}, {}
            g.cover = st.cover + self.intervals(st.stores) + [
                (w_lo0, S.add(w_lo0, k), S.TRUE),
                (S.sub(S.add(w_hi0, const(64, 64)), k), S.add(w_hi0, const(64, 64)), S.TRUE),
            ]
            g.pc = list(st.pc) + [
                S.ult(k, const(64, K_LIMIT)),
                S.is_zero(S.band(dp_lo0, const(64, 63))),
                S.is_zero(S.band(dp_hi0, const(64, 63))),
                S.ult(dp_lo, dp_hi),
                S.ule(dp_lo0, dp_lo),
                S.ule(dp_hi, dp_hi0),
            ]
            frame = {'gprs': frozenset({reg_dp_lo, reg_dp_hi, reg_sp_lo, reg_sp_hi}), 'vecs': 'all', 'ks': 'all', 'regions': {0: True}}
            return g, frame

        return _search.LoopSpec(body, check, havoc)

    def _nt2_loop_spec(self, body, reg_dp, reg_sp, reg_j, reg_end2, step):
        page_step = 4096 // step
        sh = step.bit_length() - 1
        d, s, n = self.d, self.s, self.n

        def check(prover, st, hit, back=False):
            if not back:
                dp0, sp0, end2 = st.gpr[reg_dp], st.gpr[reg_sp], st.gpr[reg_end2]
                obs = [
                    ('nt2 base: dp0 at or past d', [S.ult(dp0, d)]),
                    ('nt2 base: sp0 - s == dp0 - d', [S.not_(S.eq(S.sub(sp0, s), S.sub(dp0, d)))]),
                    ('nt2 base: j == page_step', [S.not_(S.eq(st.gpr[reg_j], const(64, page_step)))]),
                    ('nt2 base: dp0 <= end2', [S.ult(end2, dp0)]),
                    ('nt2 base: end2 == d + n - step - 8192', [S.not_(S.eq(end2, S.sub(S.add(d, n), const(64, 8192 + step))))]),
                    ('nt2 base: dp0 + 8192 + step <= d + n', [S.ult(S.add(d, n), S.add(dp0, const(64, 8192 + step)))]),
                    ('nt2 base: dp0 + 8192 + step does not wrap', [S.ult(S.add(dp0, const(64, 8192 + step)), dp0)]),
                ]
                wv = self.wrong_values(st.stores)
                if wv is not S.FALSE:
                    obs.append(('nt2 base: pre-loop stores write expected bytes', [wv]))
                prover.later(prover.prove, st, obs, self.show())
                return {'dp0': dp0, 'sp0': sp0, 'end2': end2, 'w0': S.sub(dp0, d)}

            ctx = hit['ctx']
            dp0, sp0, end2, w0 = ctx['dp0'], ctx['sp0'], ctx['end2'], ctx['w0']
            k_out, k_in = ctx['k_out'], ctx['k_in']
            done_inner = S.eq(k_in, const(64, 4096 - step))
            k_out_next = S.ite(done_inner, S.add(k_out, const(64, 8192)), k_out)
            k_in_next = S.ite(done_inner, const(64, 0), S.add(k_in, const(64, step)))
            dp_out_next = S.add(dp0, k_out_next)
            j_next = S.sub(const(64, page_step), S.lshr(k_in_next, const(64, sh)))
            ivs = self.intervals(st.stores)
            stripe0_lo = S.add(S.add(w0, k_out), k_in)
            stripe1_lo = S.add(stripe0_lo, const(64, 4096))
            obs = [
                ('nt2 step: dp matches (k_out, k_in)', [S.not_(S.eq(st.gpr[reg_dp], S.add(dp_out_next, k_in_next)))]),
                ('nt2 step: sp matches (k_out, k_in)', [S.not_(S.eq(st.gpr[reg_sp], S.add(S.add(sp0, k_out_next), k_in_next)))]),
                ('nt2 step: j matches k_in', [S.not_(S.eq(st.gpr[reg_j], j_next))]),
                ('nt2 step: k_in < 4096', [S.ule(const(64, 4096), k_in_next)]),
                ('nt2 step: k_out < K_LIMIT', [S.ule(const(64, K_LIMIT), k_out_next)]),
                ('nt2 step: dp_out <= end2', [S.ult(end2, dp_out_next)]),
                ('nt2 step: dp0 <= dp_out', [S.ult(dp_out_next, dp0)]),
                ('nt2 step: dp_out + 8192 + step <= d + n', [S.ult(S.add(d, n), S.add(dp_out_next, const(64, 8192 + step)))]),
                ('nt2 step: dp_out + 8192 + step does not wrap', [S.ult(S.add(dp_out_next, const(64, 8192 + step)), dp_out_next)]),
                ('nt2 step: stripe 0 covered', self.uncovered(ivs, stripe0_lo, S.add(stripe0_lo, const(64, step)))),
                ('nt2 step: stripe 1 covered', self.uncovered(ivs, stripe1_lo, S.add(stripe1_lo, const(64, step)))),
            ]
            wv = self.wrong_values(st.stores)
            if wv is not S.FALSE:
                obs.append(('nt2 step: stores write expected bytes', [wv]))
            prover.later(prover.prove, st, obs, self.show())
            return None

        def havoc(prover, st, ctx):
            dp0, sp0, end2, w0 = ctx['dp0'], ctx['sp0'], ctx['end2'], ctx['w0']
            tag = 'nt2_%d_' % (prover.loops + 1)
            k_out = S.concat(var(tag + 'kout_hi', 51), const(13, 0))
            k_in = S.concat(var(tag + 'kin_hi', 64 - sh), const(sh, 0))
            ctx['k_out'], ctx['k_in'] = k_out, k_in
            dp_out = S.add(dp0, k_out)
            sp_out = S.add(sp0, k_out)
            g = st.copy()
            g.gpr[reg_dp] = S.add(dp_out, k_in)
            g.gpr[reg_sp] = S.add(sp_out, k_in)
            g.gpr[reg_j] = S.sub(const(64, page_step), S.lshr(k_in, const(64, sh)))
            g.regions[0] = (g.regions[0][0], S.mem_var(tag + 'dst'))
            g.vec, g.k, g.flags = {}, {}, {}
            w_out = S.add(w0, k_out)
            g.cover = st.cover + self.intervals(st.stores) + [
                (w0, w_out, S.TRUE),
                (w_out, S.add(w_out, k_in), S.TRUE),
                (S.add(w_out, const(64, 4096)), S.add(S.add(w_out, const(64, 4096)), k_in), S.TRUE),
            ]
            g.pc = list(st.pc) + [
                S.ult(k_out, const(64, K_LIMIT)),
                S.ult(k_in, const(64, 4096)),
                S.ule(dp_out, end2),
                S.ule(dp0, dp_out),
                S.ule(S.add(dp_out, const(64, 8192 + step)), S.add(d, n)),
                S.ule(dp_out, S.add(dp_out, const(64, 8192 + step))),
            ]
            frame = {'gprs': frozenset({reg_dp, reg_sp, reg_j}), 'vecs': 'all', 'ks': 'all', 'regions': {0: True}}
            return g, frame

        return _search.LoopSpec(body, check, havoc)


class CopyOf(Move):

    def setup(self, a, align):
        params, assume = Move.setup(self, a, align)
        return params, assume + [S.ult(const(64, 512), self.n), S.ult(S.sub(self.s, self.d), self.n)]

    def contracts(self, img, entry):
        return {}


class CopyOb(Move):

    def setup(self, a, align):
        params, assume = Move.setup(self, a, align)
        return params, assume + [S.ult(const(64, 512), self.n), S.ult(S.sub(self.d, self.s), self.n)]

    def contracts(self, img, entry):
        return {}


def selects(t, out=None, seen=None):
    if out is None:
        out, seen = [], set()
    if t.id in seen:
        return out
    seen.add(t.id)
    if t.op == 'select':
        out.append(t)
        return out
    for x in t.args:
        if isinstance(x, S.T) and x.w != S.MEM:
            selects(x, out, seen)
    return out


class Compare:
    bounded = True
    table_slots = ('cmp',)

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def setup(self, a, align):
        self.base, self.a, self.A = aligned_pointer('a', a, align)
        self.bbase, self.b, self.B = aligned_pointer('b', 0, 1)
        self.regions = [(self.base, self.A), (self.bbase, self.B)]
        self.n, self.i, self.z = var('n', 64), var('i', 64), var('z', 64)
        a, b, n = self.a, self.b, self.n
        stop = S.or_(S.and_(S.ult(self.z, n), self.differ(self.z)), S.eq(self.z, n))
        assume = [S.ule(const(64, USER_LO), a), S.ult(a, const(64, USER_HI)), S.ule(const(64, USER_LO), b), S.ult(b, const(64, USER_HI)),
                  S.ult(n, const(64, USER_HI)), S.ule(S.add(a, n), const(64, USER_HI)), S.ule(S.add(b, n), const(64, USER_HI)), stop,
                  S.ule(self.z, n)]
        if not self.induct:
            assume.append(S.ule(n, const(64, self.maxlen)))
        return [a, b, n], assume

    def at(self, arr, base, p, off):
        return S.select(arr, S.add(S.sub(p, base), off))

    def differ(self, off):
        return S.not_(S.eq(self.at(self.A, self.base, self.a, off), self.at(self.B, self.bbase, self.b, off)))

    def some_diff(self, lo, hi, st=None, given=(), down=False, anchor=None):
        return span(self, st, lo, hi, self.differ, given, down, anchor)

    @staticmethod
    def alt_parts(x):
        return [p for alt in x.alts for p in [alt]] if isinstance(x, Alt) else [[x]]

    def owner(self, addr):
        return owner(addr, ((self.a, self.base), (self.b, self.bbase)))

    def early(self, addr, nb):
        p = self.owner(addr)
        return S.and_(nonempty(nb), S.or_(S.is_zero(self.n), S.ult(page(addr), page(p)),
                                          S.ult(page(S.add(p, S.sub(self.n, const(64, 1)))), page(last_of(addr, nb)))))

    def early_store(self, e):
        return e[3]

    def contracts(self, img, entry):
        return {t: self.c_large for t in named_targets(img, entry, ('memcmp_large_', 'cmp_loop_', 'cmp_scan_'))}

    def c_large(self, prover, st):
        lo = S.sub(st.front_lo, self.a) if st.front_lo is not None else const(64, 0)
        out = [('memcmp_large is given a', [S.not_(S.eq(st.gpr['rdi'], self.a))]),
               ('memcmp_large is given b', [S.not_(S.eq(st.gpr['rsi'], self.b))]),
               ('memcmp_large is given n', [S.not_(S.eq(st.gpr['rdx'], self.n))]),
               ('memcmp_large\'s n past 128', [S.ule(self.n, const(64, 128))]),
               ('no difference in memcmp_large\'s first 64 bytes', self.some_diff(lo, const(64, 64), st))]
        return tail_call(self, prover, st, out)

    def answer_index(self, r):
        if S.is_const(r):
            return None
        sa = {x.args[1].id: x for x in selects(r) if x.args[0] is self.A}
        if len(sa) != 1:
            raise Failure('an answer not from one byte of a: %d of its bytes' % len(sa))
        return S.sub(next(iter(sa.values())).args[1], S.sub(self.a, self.base))

    def obligations(self, st):
        lo = S.sub(st.front_lo, self.a) if st.front_lo is not None else const(64, 0)
        r = S.extract(st.gpr['rax'], 31, 0)
        idx = self.answer_index(r)
        if idx is None:
            out = [('a constant answer is 0', [S.not_(S.is_zero(r))]),
                   ('no difference in the n bytes when the answer is 0', self.some_diff(lo, self.n, st, down=True))]
        else:
            ends = [(lo, None), (None, self.n)]
            right = lambda j: S.eq(r, S.sub(S.zext(self.at(self.A, self.base, self.a, j), 32), S.zext(self.at(self.B, self.bbase, self.b, j), 32)))
            same = pinned(self, st, idx, lambda j: S.not_(self.differ(j)), ends)
            out = [('the answer the difference of the bytes at its index', pinned_not_alt(self, st, idx, right, ends)),
                   ('the index within n', [S.not_(S.ult(idx, self.n))]),
                   ('no difference before the index', self.some_diff(lo, idx, st, down=True, anchor=self.n)),
                   ('no difference at all when the bytes at the index are equal', Alt([[[f] + x for x in part] for f in same for part in
                                                                                     self.alt_parts(self.some_diff(lo, self.n, st, [f], down=True))]))]
        return out, self.show()

    def general(self, f):
        return [S.ule(S.sub(f, self.a), self.z)]

    def base_case(self, st, f, mode, step):
        lo = S.sub(st.front_lo, self.a) if st.front_lo is not None else const(64, 0)
        out = [('the frontier at or past a', [S.ult(f, self.a)])]
        if st.front_lo is not None:
            out.append(('the frontier at or past the previous loop\'s', [S.ult(f, st.front_lo)]))
        out.append(('no difference before the loop', self.some_diff(lo, S.sub(f, self.a), st)))
        return out

    def step_case(self, st, f, f2, mode, step, cov=None):
        return [('no difference in the iteration', self.some_diff(S.sub(st.front_lo, self.a), S.sub(f2, self.a), st))]

    def candidates(self, step):
        return [('the next iteration inside the object', lambda st, f: S.ule(S.add(S.sub(f, self.a), const(64, step)), self.n)),
                ('the frontier inside the object', lambda st, f: S.ule(S.sub(f, self.a), self.n))]

    def mode(self, solver, st, f, step):
        return 'B'

    def show(self):
        return [self.a, self.b, self.n, self.i, self.z]


class MemcmpLarge(Compare):

    def setup(self, a, align):
        params, assume = Compare.setup(self, a, align)
        return params, assume + [S.ult(const(64, 128), self.n)] + [S.not_(self.differ(const(64, j))) for j in range(64)]

    def contracts(self, img, entry):
        return {}


def accepts_copied_prefix(kernel):
    return kernel.removeprefix('jcc.') == 'strcpy_long_evex512'


def strcpy_frontier(s, a, kernel=''):
    # The EVEX512 entry can also resume at the end of four vectors, but
    # only after it has already copied the entire prefix up to that point.
    delta = S.sub(a, s)
    resume = S.FALSE
    if accepts_copied_prefix(kernel):
        resume = S.eq(a, S.add(S.band(s, const(64, -64)), const(64, 256)))
    checks = [
        ('strcpy_long needs a 16-aligned pointer', S.is_zero(S.band(a, const(64, 15)))),
        ('strcpy_long needs 1..128 known bytes or a copied EVEX512 prefix',
         S.or_(S.and_(S.ult(s, a), S.ule(delta, const(64, 128))), resume)),
        ('strcpy_long needs a 32-aligned pointer after 16 bytes',
         S.or_(S.is_zero(S.band(a, const(64, 31))), S.ule(delta, const(64, 16)))),
    ]
    return checks, resume


class StrCopy(Scan, Writer):
    bounded = False

    def setup(self, a, align):
        self.base, self.s, self.src = aligned_pointer('s', a, align)
        self.dbase, self.d, self.D = aligned_pointer('d', 0, 1)
        self.regions = [(self.base, self.src), (self.dbase, self.D)]
        self.z, self.i = var('z', 64), var('i', 64)
        s, d, z = self.s, self.d, self.z
        assume = [S.ule(const(64, USER_LO), s), S.ult(s, const(64, USER_HI)), S.ule(const(64, USER_LO), d), S.ult(d, const(64, USER_HI)),
                  self.at(z), S.ult(z, const(64, USER_HI - USER_LO)), S.ule(S.add(s, z), const(64, USER_HI)),
                  S.ult(S.add(d, z), const(64, USER_HI)), S.or_(S.ult(S.add(d, z), s), S.ult(S.add(s, z), d))]
        if not self.induct:
            assume.append(S.ule(z, const(64, self.maxlen)))
        return self.params(), assume

    def params(self):
        return [self.d, self.s]

    def contracts(self, img, entry):
        return {t: self.c_long for t in named_targets(img, entry, ('strcpy_long_',))}

    def c_long(self, prover, st):
        a = st.gpr['rdx']
        out = [('strcpy_long is given d', [S.not_(S.eq(st.gpr['rdi'], self.d))]),
               ('strcpy_long is given s', [S.not_(S.eq(st.gpr['rsi'], self.s))])]
        checks, resume = strcpy_frontier(self.s, a, prover.mach.image.names[st.rip])
        out.extend((what, [S.not_(cond)]) for what, cond in checks)
        if resume is not S.FALSE:
            ivs = st.cover + self.intervals(st.stores)
            out.append(('strcpy_long receives a fully copied EVEX512 prefix',
                        [resume, *self.uncovered(ivs, const(64, 0), S.sub(a, self.s))]))
        return tail_call(self, prover, st, out + self.base_case(st, a, 'B', 1))

    def at(self, off):
        return S.is_zero(S.select(self.src, S.add(S.sub(self.s, self.base), off)))

    def expected_at(self, idx):
        return S.select(self.src, S.add(S.sub(self.s, self.base), idx))

    def movs_wrong(self, idx, count, src, arr, off):
        return S.not_(S.eq(idx, S.sub(src, self.s)))

    def owner(self, addr):
        return owner(addr, ((self.s, self.base), (self.d, self.dbase)))

    def last_readable(self):
        return self.z

    def early(self, a, n):
        if self.owner(a) is self.d:
            return nonempty(n)
        return Scan.early(self, a, n)

    def early_store(self, e):
        a, nb, rip, c, lanes = e
        nb = nb if isinstance(nb, S.T) else const(64, nb)
        return S.and_(c, S.not_(S.is_zero(nb)), S.not_(S.and_(S.ule(self.d, a), S.ule(S.add(a, nb), S.add(S.add(self.d, self.z), const(64, 1))))))

    def store_stop_end(self, e):
        a, nb, rip, c, lanes = e
        if not isinstance(nb, int):
            return None
        last = S.add(a, const(64, nb - 1))
        return S.ite(S.ult(self.d, last), S.sub(last, self.d), const(64, 0))

    def extent(self, st, ivs):
        e = const(64, 0)
        for _, b, c in ivs:
            e = S.ite(S.and_(c, S.ult(e, b)), b, e)
        return e

    def obligations(self, st):
        ivs = st.cover + self.intervals(st.stores)
        if not ivs:
            raise Failure('nothing written')
        e = self.extent(st, ivs)
        last = S.sub(e, const(64, 1))
        lo = S.sub(st.front_lo, self.s) if st.front_lo is not None else const(64, 0)
        out = [('the answer is d', [S.not_(S.eq(st.gpr['rax'], self.d))]),
               ('the copy ends with a NUL', [S.not_(self.at(last))]),
               ('no NUL before the end of the copy', self.some_match(lo, last, st))]
        if st.front_lo is not None:
            out.append(('the end at or past the frontier', [S.ult(last, lo)]))
        wv = self.wrong_values(st.stores)
        if wv is not S.FALSE:
            out.append(('every store writes the bytes of s', [wv]))
        out.append(('every byte of the copy written', self.uncovered(ivs, const(64, 0), e)))
        for f in st.front_bytes:
            out.append(('the byte at a loop\'s frontier in the string', [S.ult(S.add(self.s, last), f)]))
        return out + self.loads_unsafe(st, last), self.show()

    def loads_unsafe(self, st, last):
        out = []
        s = self.s
        unsafe = [S.and_(c, S.or_(S.ult(page(a), page(s)), S.ult(page(S.add(s, last)), page(S.add(a, const(64, n - 1))))))
                  for a, n, _, c in st.loads if self.owner(a) is s]
        if unsafe:
            out.append(('every load in the pages of the string', [S.or_(*unsafe)]))
        return out

    def loads_by(self, st, f, mode, step, what):
        return []

    def mode(self, solver, st, f, step):
        return 'B'

    def frontier_checks(self, st, f, lo):
        out = [('the frontier at or past s', [S.ult(f, self.s)])]
        if lo is not None:
            out.append(('the frontier at or past the previous loop\'s', [S.ult(f, lo)]))
        return out

    def base_case(self, st, f, mode, step):
        out = Scan.base_case(self, st, f, mode, step)
        wv = self.wrong_values(st.stores)
        if wv is not S.FALSE:
            out.append(('the stores before the loop write the bytes of s', [wv]))
        return out

    def step_case(self, st, f, f2, mode, step, cov=None):
        return Scan.step_case(self, st, f, f2, mode, step) + Writer.step_case(self, st, f, f2, mode, step, cov)

    def show(self):
        return [self.d, self.s, self.z, self.i]


class StrCopyLong(StrCopy):
    kernel = ''

    def contracts(self, img, entry):
        return {}

    def setup(self, a, align):
        params, assume = StrCopy.setup(self, a, align)
        delta = var('adelta', 64)
        self.a = S.add(self.s, delta)
        checks, resume = strcpy_frontier(self.s, self.a, self.kernel)
        assume += [cond for _, cond in checks] + [S.ule(delta, self.z)]
        limit = 128
        if resume is not S.FALSE:
            self.cover0 = [(const(64, 0), delta, resume)]
            limit = 256
        assume += [S.or_(S.ule(delta, const(64, j)), S.not_(self.at(const(64, j)))) for j in range(limit)]
        return [self.d, self.s, self.a], assume


def contract_targets(img, entry):
    out, seen, todo = set(), set(), [entry]
    while todo:
        a = todo.pop()
        while a not in seen:
            seen.add(a)
            j = img.decode(a)
            mn = j['mnemonic']
            if mn == 'int3':
                break
            tgt = j.get('branch_target')
            if mn == 'call' and tgt is not None:
                out.add(tgt)
            elif tgt is not None:
                todo.append(tgt)
            if mn in ('ret', 'jmp'):
                break
            a += j['len']
    return out


def named_targets(img, entry, fns):
    names = {a: n for n, a in img.symbols.items()}
    out, seen, todo = {}, set(), [entry]
    while todo:
        a = todo.pop()
        while a not in seen:
            seen.add(a)
            j = img.decode(a)
            if j['mnemonic'] == 'int3':
                break
            tgt = j.get('branch_target')
            if tgt is not None:
                fn = names.get(tgt, '').split('.', 1)[-1].removesuffix('_jcc')
                if tgt != entry and (fn in fns or any(fn.startswith(x) for x in fns if x.endswith('_'))):
                    out[tgt] = fn
                else:
                    todo.append(tgt)
            if j['mnemonic'] in ('ret', 'jmp'):
                break
            a += j['len']
    return out


class StrCat(Writer):
    unroll = 4

    def setup(self, a, align):
        self.base, self.d, self.D = aligned_pointer('d', a, align)
        self.sbase, self.s, self.S = aligned_pointer('s', 0, 1)
        self.regions = [(self.base, self.D), (self.sbase, self.S)]
        self.z0, self.z, self.i = var('z0', 64), var('z', 64), var('i', 64)
        d, s, z0, z = self.d, self.s, self.z0, self.z
        top = const(64, USER_HI)
        assume = [S.ule(const(64, USER_LO), d), S.ult(d, top), S.ule(const(64, USER_LO), s), S.ult(s, top),
                  self.dnul(z0), self.snul(z), S.ult(z0, const(64, USER_HI - USER_LO)), S.ult(z, const(64, USER_HI - USER_LO)),
                  S.ult(S.add(S.add(d, z0), z), top), S.ule(S.add(s, z), top),
                  S.or_(S.ult(S.add(S.add(d, z0), z), s), S.ult(S.add(s, z), d))]
        if not self.induct:
            assume += [S.ule(z0, const(64, self.maxlen)), S.ule(z, const(64, self.maxlen))]
        self.calls = 0
        return [d, s], assume

    def dbyte(self, j):
        return S.select(self.D, S.add(S.sub(self.d, self.base), j))

    def sbyte(self, j):
        return S.select(self.S, S.add(S.sub(self.s, self.sbase), j))

    def dnul(self, j):
        return S.is_zero(self.dbyte(j))

    def snul(self, j):
        return S.is_zero(self.sbyte(j))

    def owner(self, addr):
        return owner(addr, ((self.d, self.base), (self.s, self.sbase)))

    def early(self, a, n):
        p = self.owner(a)
        last = self.z0 if p is self.d else self.z
        return S.and_(nonempty(n), S.or_(S.ult(page(a), page(p)), S.ult(page(S.add(p, last)), page(last_of(a, n)))))

    def early_store(self, e):
        a, nb, rip, c, lanes = e
        nb = nb if isinstance(nb, S.T) else const(64, nb)
        end = S.add(S.add(S.add(self.d, self.z0), self.z), const(64, 1))
        return S.and_(c, S.not_(S.is_zero(nb)), S.not_(S.and_(S.ule(self.d, a), S.ule(S.add(a, nb), end))))

    def contracts(self, img, entry):
        names = {a: n for n, a in img.symbols.items()}
        out = {}
        for tgt in contract_targets(img, entry):
            n = names.get(tgt, '')
            fn = n.split('.', 1)[-1]
            if fn.startswith('strlen_tail_'):
                out[tgt] = self.c_strlen_tail
            elif fn.startswith('strlen'):
                out[tgt] = self.c_strlen
            elif fn.startswith('strcpy_long'):
                out[tgt] = self.c_strcpy_long
            elif fn.startswith('strcpy'):
                out[tgt] = self.c_strcpy
        return out

    def c_strlen(self, prover, st):
        prover.prove(st, [('strlen is called on d', [S.not_(S.eq(st.gpr['rdi'], self.d))])], self.show())
        self.length_result(prover, st)

    def c_strlen_tail(self, prover, st):
        checks = strlen_tail_checks(self, st, self.d, const(64, 0), self.dnul)
        prover.prove(st, checks, self.show())
        self.length_result(prover, st, S.sub(st.gpr['rdi'], self.d))

    def length_result(self, prover, st, scanned=None):
        if st.stores:
            raise Failure('strlen of d after stores')
        self.calls += 1
        r = var('len%d' % self.calls, 64)
        st.pc += [self.dnul(r), S.ule(r, self.z0)]
        if scanned is not None:
            st.pc.append(S.ule(scanned, r))
        st.facts = getattr(st, 'facts', []) + [('d', const(64, 0), r)]
        st.dfront = r
        X.call_return(st, r, 'c%d_' % self.calls, preserved=preserved_gprs(prover.mach.image, st.rip))

    def copy_call(self, prover, st, what):
        dst, src = st.gpr['rdi'], st.gpr['rsi']
        front = getattr(st, 'dfront', None)
        q = S.sub(dst, self.d)
        if front is None:
            dpred = lambda j: S.and_(self.dnul(j), *self.instances(st, 'd', j))
            prover.prove(st, [('%s copies to a NUL of d' % what, [S.not_(self.dnul(q))]),
                              ('no NUL of d before where %s copies to' % what, span(self, st, const(64, 0), q, dpred))], self.show())
            st.facts = getattr(st, 'facts', []) + [('d', const(64, 0), q)]
            st.dfront = front = q
        prover.prove(st, [('%s copies from s' % what, [S.not_(S.eq(src, self.s))]),
                          ('%s copies to d\'s end' % what, [S.not_(S.eq(q, front))])], self.show())
        self.calls += 1
        L = var('len%d' % self.calls, 64)
        st.pc += [self.snul(L), S.ule(L, self.z)]
        st.facts = getattr(st, 'facts', []) + [('s', const(64, 0), L)]
        st.sfront = L
        x = var('xc%d' % self.calls, 64)
        q = S.sub(dst, self.base)
        n = S.add(L, const(64, 1))
        old = st.regions[0][1]
        st.regions[0] = (self.base, S.lam(x, S.ite(S.and_(S.ule(q, x), S.ult(x, S.add(q, n))),
                                                  S.select(self.S, S.add(S.sub(self.s, self.sbase), S.sub(x, q))), S.select(old, x))))
        st.stores.append((dst, n, st.rip, S.TRUE, ('movs', src, self.S, S.sub(src, self.sbase))))
        X.call_return(st, dst, 'c%d_' % self.calls, preserved=preserved_gprs(prover.mach.image, st.rip))
        return L

    def c_strcpy(self, prover, st):
        self.copy_call(prover, st, 'strcpy')

    def c_strcpy_long(self, prover, st):
        a = st.gpr['rdx']
        # strcat hands over an ordinary prefix with no stores guaranteed.
        checks, _ = strcpy_frontier(self.s, a)
        out = [(what, [S.not_(cond)]) for what, cond in checks]
        out.append(('no NUL before the strcpy_long pointer', span(self, st, const(64, 0), S.sub(a, self.s), self.snul)))
        prover.prove(st, out, self.show())
        L = self.copy_call(prover, st, 'strcpy_long')
        st.pc.append(S.ule(S.sub(a, self.s), L))

    def instances(self, st, which, j):
        out = []
        for w, lo, hi in getattr(st, 'facts', []):
            if w == which:
                out.append(S.not_(S.and_(S.ule(lo, j), S.ult(j, hi), (self.dnul if w == 'd' else self.snul)(j))))
        return out

    def expected_at(self, idx):
        return self.sbyte(S.sub(idx, self.P))

    def movs_wrong(self, idx, count, src, arr, off):
        if arr is not self.S:
            raise Failure('a copy from other than s')
        return S.not_(S.eq(S.sub(idx, self.P), S.sub(src, self.s)))

    def obligations(self, st):
        ivs = self.intervals(st.stores)
        if not ivs:
            raise Failure('nothing written')
        P = self.first(st, ivs)
        self.P = P
        E = StrCopy.extent(self, st, ivs)
        last = S.sub(S.sub(E, P), const(64, 1))
        dpred = lambda j: S.and_(self.dnul(j), *self.instances(st, 'd', j))
        spred = lambda j: S.and_(self.snul(j), *self.instances(st, 's', j))
        out = [('the answer is d', [S.not_(S.eq(st.gpr['rax'], self.d))]),
               ('the copy starts at a NUL of d', [S.not_(self.dnul(P))]),
               ('no NUL of d before the copy', span(self, st, const(64, 0), P, dpred)),
               ('the copy ends with a NUL of s', [S.not_(self.snul(last))]),
               ('no NUL of s before the end of the copy', span(self, st, const(64, 0), last, spred))]
        wv = self.wrong_values(st.stores)
        if wv is not S.FALSE:
            out.append(('every store writes the bytes of s', [wv]))
        out.append(('every byte of the copy written', self.uncovered(ivs, P, E)))
        return out, self.show()

    def first(self, st, ivs):
        p = const(64, (1 << 64) - 1)
        for a, _, c in ivs:
            p = S.ite(S.and_(c, S.ult(a, p)), a, p)
        return p

    def base_case(self, *a):
        raise Failure('a loop in strcat itself past the unrolling')

    def show(self):
        return [self.d, self.s, self.z0, self.z, self.i]


SETMAX = 32


class Span(Scan):
    bounded = False
    spn = True
    lane_terms = True
    setmax = SETMAX

    def __init__(self, maxlen, induct):
        Scan.__init__(self, maxlen, induct)
        self.abstraction = {}
        self.canon = 0

    def setup(self, a, align):
        self.base, self.s, self.S = aligned_pointer('s', a, align)
        self.tbase, self.t, self.T = aligned_pointer('set', 0, 1)
        self.regions = [(self.base, self.S), (self.tbase, self.T)]
        self.z, self.i, self.L = var('z', 64), var('i', 64), var('L', 64)
        s, t, z, L = self.s, self.t, self.z, self.L
        top = const(64, USER_HI)
        assume = [S.ule(const(64, USER_LO), s), S.ult(s, top), S.ule(const(64, USER_LO), t), S.ult(t, top),
                  S.ule(L, const(64, self.setmax)), S.is_zero(self.tbyte(L)), S.ule(S.add(t, L), top)]
        assume += [S.or_(S.ule(L, const(64, m)), S.not_(S.is_zero(self.tbyte(const(64, m))))) for m in range(self.setmax)]
        assume += [self.at(z), S.ult(z, const(64, USER_HI - USER_LO)), S.ule(S.add(s, z), top)]
        if not self.induct:
            assume.append(S.ule(z, const(64, self.maxlen)))
        return [s, t], assume

    def tbyte(self, j):
        return S.select(self.T, S.add(S.sub(self.t, self.tbase), j))

    def canonical(self, prover, st):
        if not self.lane_terms:
            return
        for n, lanes in list(st.vec.items()):
            lo = lanes[:16]
            if not any('set_mem' in S.variables(x) for x in lo):
                continue
            for j in (0, 16):
                want = [self.tbyte(const(64, j + k)) for k in range(16)]
                if all(x is w or x.op == 'ite' and x.args[1] is w for x, w in zip(lo, want)):
                    break
                if j and prover.solver.check(*st.pc, S.ult(self.L, const(64, j)), timeout=6 * AUX) != 'unsat':
                    continue
                bad = S.or_(*[S.and_(S.ule(const(64, j + k), self.L), S.not_(S.eq(x, w))) for k, (x, w) in enumerate(zip(lo, want))])
                if prover.solver.check(*st.pc, bad, timeout=6 * AUX) == 'unsat':
                    self.canon += 1
                    st.vec[n] = [S.ite(S.ule(const(64, j + k), self.L), w, var('canon%d_%d' % (self.canon, k), 8)) for k, w in enumerate(want)] + lanes[16:]
                    if prover.args.verbose:
                        print('    zmm%d: the set\'s bytes from %d up to its NUL, unknown past it' % (n, j), flush=True)
                    break

    def contracts(self, img, entry):
        got = named_targets(img, entry, ('truffle_scan32', 'strlen_'))
        if 'truffle_scan32' not in got.values():
            return {}
        return {t: self.c_scan32 if fn == 'truffle_scan32' else self.c_strlen for t, fn in got.items()}

    def c_scan32(self, prover, st):
        frm, x = st.gpr['rdi'], var('cx', 8)
        lanes = X.read_vec(st, 'xmm0')[:16] + X.read_vec(st, 'xmm1')[:16]
        count = st.gpr['rdx']
        want = S.or_(*[S.and_(S.ult(const(64, k), count), S.eq(lanes[k], x)) for k in range(SETMAX)])
        out = [('truffle_scan32 is given s', [S.not_(S.eq(st.gpr['rsi'], self.s))]),
               ('truffle_scan32 stops at what the spec does', [S.not_(S.eq(S.extract(st.gpr['rcx'], 31, 0), const(32, 0 if self.spn else 1)))]),
               ('truffle_scan32\'s count at most its two registers', [S.ult(const(64, SETMAX), count)]),
               ('truffle_scan32\'s registers and count the set', [S.not_(S.eq(self.member(x), want))])]
        out += self.base_case(st, frm, 'B', 1)
        st2 = st.copy()
        st2.pc = st.pc + self.general(frm)
        prover.later(prover.prove, st2, [('truffle_scan32\'s from in user space', [S.ult(const(64, USER_HI), frm)])], self.show())
        return tail_call(self, prover, st, out)

    def c_strlen(self, prover, st):
        out = [('strlen is given s', [S.not_(S.eq(st.gpr['rdi'], self.s))]),
               ('strlen\'s stop the spec\'s: the set empty', [self.member(var('cx', 8))])]
        if self.spn:
            raise Failure('strlen from strspn')
        return tail_call(self, prover, st, out)

    def lane_facts(self, prover, st):
        if not self.lane_terms:
            return []
        if not hasattr(self, 'lanes'):
            self.lanes = {'one': {}, 'cands': {}, 'node': {}, 'lemma': {}, 'f': {}, 'parts': {}, 'x': var('lane_x', 8)}
        L = self.lanes
        if 'scope' not in L:
            L['scope'] = frozenset().union(*[S.variables(m) for m in self.lane_forms(L['x'])]) - S.variables(L['x']) | {'L', 'set_hi'}
        in_scope = lambda names: all(v in L['scope'] or v.startswith('canon') for v in names)
        found = set()
        for c in st.pc:
            got = L['cands'].get(c.id)
            if got is None:
                got = L['cands'][c.id] = self.lane_scan(c)
            found |= got
        if not found:
            return []
        setpc = []

        def sign_of(f):
            sign = L['lemma'].get(f.id)
            if sign is None:
                sign = L['lemma'][f.id] = self.lane_lemma(prover, f, []) if in_scope(S.variables(f) - S.variables(L['x'])) else -1
            if sign == 0:
                if not setpc:
                    setpc.extend(c for c in st.pc if in_scope(S.variables(c)))
                key = ('given', f.id, frozenset(c.id for c in setpc))
                sign = L['lemma'].get(key)
                if sign is None:
                    sign = L['lemma'][key] = self.lane_lemma(prover, f, setpc)
            return max(sign, 0)

        out, per_byte = [], {}
        subst = L['last_subst'] = {}
        for n in found:
            node, b = L['node'][n], L['node'][L['one'][n]]
            f = L['f'].get(n)
            if f is None:
                f = L['f'][n] = S.subst(node, b, L['x'])
            per_byte.setdefault(b.id, (b, []))[1].append((f, node))
        for b, terms in per_byte.values():
            terms.sort(key=lambda t: t[0].id)
            done = False
            for f, node in terms:
                sign = sign_of(f)
                if sign:
                    form = self.lane_forms(b)[sign - 1]
                    out.append(S.eq(self.lane_bool(node), form))
                    done = True
                    ab = self.abstraction.get(self.member(b).id) if sign <= 2 else None
                    if ab is not None:
                        subst[node.id] = (ab if sign == 1 else S.not_(ab)) if node.w == S.BOOL else S.ite(ab if sign == 1 else S.not_(ab), const(1, 1), const(1, 0))
            if not done and len(terms) > 1:
                key = tuple(node.id for _, node in terms)
                parts = L['parts'].get(key)
                if parts is None:
                    inner = set()
                    for f, node in terms:
                        stack = [node]
                        while stack:
                            t = stack.pop()
                            for y in t.args:
                                if isinstance(y, S.T) and y.id not in inner:
                                    inner.add(y.id)
                                    stack.append(y)
                    parts = L['parts'][key] = [(f, node) for f, node in terms if node.id not in inner]
                for size in range(2, len(parts) + 1):
                    for group in itertools.combinations(parts, size):
                        f = S.or_(*[self.lane_bool(f) for f, _ in group])
                        sign = sign_of(f)
                        if sign:
                            c = S.or_(*[self.lane_bool(node) for _, node in group])
                            out.append(S.eq(c, self.lane_forms(b)[sign - 1]))
                            break
                    else:
                        continue
                    break
        return out

    @staticmethod
    def lane_bool(t):
        return t if t.w == S.BOOL else S.eq(t, const(1, 1))

    def lane_forms(self, b):
        return [self.member(b), S.not_(self.member(b))]

    def lane_lemma(self, prover, f, given):
        x, fb, t0 = self.lanes['x'], self.lane_bool(f), time.time()
        rs, sign = [], 0
        for k, m in enumerate(self.lane_forms(x)):
            rs.append(prover.solver.check(*given, S.not_(S.eq(fb, m)), timeout=6 * AUX))
            if rs[-1] == 'unsat':
                sign = k + 1
                break
        if prover.args.verbose and (sign or 'unknown' in rs):
            print('   lane lemma (%d variables%s): %s, form %d %.1f s' % (len(S.variables(f)), ', under the path' if given else '', '/'.join(rs), sign, time.time() - t0),
                  flush=True)
        return sign

    def lane_scan(self, root):
        L = self.lanes
        one, node, out, seen, stack = L['one'], L['node'], set(), set(), [root]
        while stack:
            t = stack[-1]
            if t.id in one:
                stack.pop()
                if t.id not in seen:
                    seen.add(t.id)
                    if one[t.id] == -1:
                        stack.extend(y for y in t.args if isinstance(y, S.T) and y.id not in seen)
                    elif one[t.id] is not None and one[t.id] != t.id and t.w in (S.BOOL, 1) and not S.is_const(t):
                        out.add(t.id)
                continue
            kids = [y for y in t.args if isinstance(y, S.T) and y.id not in one]
            if kids:
                stack.extend(kids)
                continue
            if t.op == 'select' and t.args[0] is self.S:
                b = t.id
            elif t.op == 'var' and not (t.args[0] in L['scope'] or t.args[0].startswith('canon')):
                b = -1
            else:
                bs = {one[y.id] for y in t.args if isinstance(y, S.T)} - {None}
                b = -1 if -1 in bs or len(bs) > 1 else next(iter(bs)) if bs else None
            one[t.id], node[t.id] = b, t
        return frozenset(out)

    def member(self, b):
        tb = [self.tbyte(const(64, k)) for k in range(self.setmax)]
        m = S.or_(*[S.and_(S.not_(S.or_(*[S.is_zero(x) for x in tb[:k + 1]])), S.eq(tb[k], b)) for k in range(self.setmax)])
        if self.lane_terms and m.id not in self.abstraction:
            self.abstraction[m.id] = S.not_(S.is_zero(S.select(S.mem_var('member_of'), S.zext(b, 64))))
        return m

    def at(self, off):
        b = S.select(self.S, S.add(S.sub(self.s, self.base), off))
        if self.spn:
            return S.not_(self.member(b))
        return S._mk('or_b', S.BOOL, (self.member(b), S.is_zero(b)))

    def owner(self, addr):
        return owner(addr, ((self.s, self.base), (self.t, self.tbase)))

    def early(self, a, n):
        p = self.owner(a)
        last = self.z if p is self.s else self.L
        return S.and_(nonempty(n), S.or_(S.ult(page(a), page(p)), S.ult(page(S.add(p, last)), page(last_of(a, n)))))

    def loads_unsafe(self, st, last):
        bad = []
        for a, n, _, c in st.loads:
            p = self.owner(a)
            end = last if p is self.s else self.L
            bad.append(S.and_(c, S.or_(S.ult(page(a), page(p)), S.ult(page(S.add(p, end)), page(last_of(a, n))))))
        if st.stores:
            raise Failure('stores at %s' % ', '.join('%#x' % e[2] for e in st.stores))
        return [('every load in the pages of its string up to the answer or the set\'s NUL', [S.or_(*bad)])] if bad else []

    def loads_by(self, st, f, mode, step, what):
        return []

    def mode(self, solver, st, f, step):
        return 'B'

    def frontier_checks(self, st, f, lo):
        out = [('the frontier at or past s', [S.ult(f, self.s)])]
        if lo is not None:
            out.append(('the frontier at or past the previous loop\'s', [S.ult(f, lo)]))
        return out

    def params(self):
        return [self.s, self.t]

    def answer(self, st):
        return S.TRUE, st.gpr['rax']

    def keep_unrolling(self, prev, now):
        return not any(self.owner(a) is self.s for a, _, _, _ in now.loads[len(prev.loads):])

    def show(self):
        return [self.s, self.t, self.z, self.L, self.i]


class Cspan(Span):
    spn = False


class SpanLong(Span):
    lane_terms = False

    def contracts(self, img, entry):
        return {}

    def setup(self, a, align):
        self.M = var('inset', 256)
        params, assume = Span.setup(self, a, align)
        L, t, top = self.L, self.t, const(64, USER_HI)
        qk, qm = var('qk0', 64), var('qm', 8)
        assume = [c for c in assume if c is not S.ule(L, const(64, self.setmax))]
        assume += [S.ult(const(64, self.setmax), L), S.ult(L, const(64, USER_HI - USER_LO)),
                   S.forall_(qk, S.or_(S.ule(L, qk), S.not_(S.is_zero(self.tbyte(qk))))),
                   *[S.or_(S.ule(L, const(64, m)), S.not_(S.is_zero(self.tbyte(const(64, m))))) for m in range(self.setmax, 2 * self.setmax)],
                   S.forall_(qm, S.eq(self.member(qm), self.in_first(qm, L)))]
        self.side_base = self.tbase
        self.table_forms, self.table_v = {}, {}
        self.tables = {}
        return params, assume

    def member(self, b):
        if S.is_const(b):
            return S.eq(S.extract(self.M, b.val, b.val), const(1, 1))
        return S.eq(S.extract(S.lshr(self.M, S.zext(b, 256)), 0, 0), const(1, 1))

    def settle(self, prover, st, new):
        if not any(self.owner(a) is self.s for a, _, _, _ in new):
            return
        for i, c in enumerate(st.pc):
            if c not in self.tables:
                continue
            gmem, kind, off, d, nul, n = self.tables[c]
            plain = [y for y in prover.solver.assumed + st.pc if not S.has_quantifier(y)]
            for j in range(3):
                m = S.add(n, const(64, j))
                inst = S.or_(S.ule(self.L, m), S.not_(S.is_zero(self.tbyte(m))))
                if prover.solver._check(*plain, inst, S.not_(S.eq(m, self.L)), bare=True, timeout=AUX) == 'unsat':
                    break
            else:
                continue
            x, p = var('sx', 8), var('sp', S.BOOL)
            cur = st.regions[-1][1]
            ih = self.table_is(gmem, kind, off, x, S.or_(p, S.and_(S.boolean(nul), S.is_zero(x))))
            mdef = S.eq(self.member(x), S.or_(p, *[S.eq(self.tbyte(S.add(n, const(64, e))), x) for e in range(j)]))
            for now in (nul, not nul):
                goal = self.table_is(cur, kind, off, x, S.or_(self.member(x), S.and_(S.boolean(now), S.is_zero(x))))
                if prover.solver._check(*plain, ih, mdef, S.not_(goal), bare=True, timeout=6 * AUX) == 'unsat':
                    break
            else:
                del st.pc[i]
                name = next(nm for nm, form in self.table_forms.items() if form == (kind, off, d, nul))
                g = st.gen
                while g is not None and name not in [nm for nm, _ in g['kept']]:
                    g = g['parent']
                if g is not None:
                    prover.lost.setdefault(g['head'], set()).add(name)
                if prover.args.verbose:
                    print('    past the set loop: not kept: %s' % name, flush=True)
                return self.settle(prover, st, new)
            st.pc[i:i + 1] = [self.table_is(cur, kind, off, const(8, y), S.or_(self.member(const(8, y)), S.boolean(now and y == 0)))
                              for y in range(256)]
            if prover.args.verbose:
                print('    past the set loop: the %s table at rsp0%+d holds the set%s (L = n + %d; 256 facts)' % (kind, off, ' and the NUL' if now else '', j),
                      flush=True)
            return self.settle(prover, st, new)

    def keep_unrolling(self, prev, now):
        return not now.loads[len(prev.loads):]

    def in_first(self, x, n):
        if S.is_const(n) and n.val <= 64:
            return S.or_(*[S.eq(self.tbyte(const(64, j)), x) for j in range(n.val)])
        k = var('qk', 64)
        return S.exists_(k, S.and_(S.ult(k, n), S.eq(self.tbyte(k), x)))

    def table_holds(self, st, name, f):
        kind, c, d, nul = self.table_forms[name]
        n = S.add(S.sub(f, self.t), const(64, d & S.mask(64)))
        if not S.is_const(n):
            return None
        x = var('bx', 8)
        want = self.in_first(x, n)
        if nul:
            want = S.or_(want, S.is_zero(x))
        plain = [c for c in st.pc if not S.has_quantifier(c)]
        return self.solver._check(*plain, S.not_(self.table_is(st.regions[-1][1], kind, c, x, want)), bare=True,
                                  timeout=6 * AUX) == 'unsat'

    def side_base_case(self, st, f, step):
        return [('the set loop\'s frontier in the set', [S.ult(f, self.t)])]

    def side_step_case(self, st, f, f2, step):
        return []

    def side_candidates(self, s1, s2, a1, step):
        t, L = self.t, self.L
        out = [('the set frontier at most its length', lambda st, f: S.ule(S.sub(f, t), L))]
        tb = S.sub(t, self.tbase)
        for r, v in s1.gpr.items():
            if v.op == 'zext' and v.args[0].op == 'select' and v.args[0].args[0] is self.T:
                d = S.sub(v.args[0].args[1], S.add(tb, S.sub(a1, t)))
                if S.is_const(d):
                    out.append(('%s the set byte at F%+d' % (r, S.signed(d)),
                                (lambda r, d, w: lambda st, f: S.eq(st.gpr[r], S.zext(self.tbyte(S.add(S.sub(f, t), d)), w)))(r, d, v.w)))
        offs, m = set(), s1.regions[-1][1]
        while m.op == 'store':
            if S.is_const(m.args[1]):
                offs.add(S.signed(m.args[1]))
            m = m.args[0]
        runs, start = [], None
        for o in sorted(offs):
            if start is None or o != prev + 1:
                if start is not None:
                    runs.append((start, prev + 1))
                start = o
            prev = o
        if start is not None:
            runs.append((start, prev + 1))
        forms = []
        for lo, hi in runs:
            for kind, size in (('byte', 256), ('bit', 32)):
                if hi - lo >= size:
                    forms += [(kind, lo), (kind, hi - size)]
        vals, m2 = set(), s2.regions[-1][1]
        while m2.op == 'store' and m2 is not s1.regions[-1][1]:
            if not S.is_const(m2.args[1]):
                vals.add(m2.args[2])
            m2 = m2.args[0]
        v = next(iter(vals)) if len(vals) == 1 and S.is_const(next(iter(vals))) and next(iter(vals)).val else None
        for kind, c in sorted(set(forms)):
            if kind == 'byte' and v is not None:
                self.table_v[(kind, c)] = v
            for d in (-1, 0):
                for nul in (False, True):
                    name = 'the %s table at rsp0%+d, the set before F%+d%s' % (kind, c, d, ', the NUL' if nul else '')
                    self.table_forms[name] = (kind, c, d, nul)
                    out.append((name, (lambda kind, c, d, nul: lambda st, f: self.table_inv(st, kind, c, d, nul, f))(kind, c, d, nul)))
        return out

    def table_step(self, st, gen, name, f, f2):
        if S.sub(f2, f) is not const(64, 1):
            return None
        kind, c, d, nul = self.table_forms[name]
        x, p = var('sx', 8), var('sp', S.BOOL)
        n = S.add(S.sub(f, self.t), const(64, d & S.mask(64)))
        nulx = S.and_(S.boolean(nul), S.is_zero(x))
        ih = self.table_is(gen['mem'][-1], kind, c, x, S.or_(p, nulx))
        goal = self.table_is(st.regions[-1][1], kind, c, x, S.or_(p, S.eq(self.tbyte(n), x), nulx))
        plain = [c for c in st.pc if not S.has_quantifier(c)]
        return self.solver._check(*plain, ih, S.not_(goal), bare=True, timeout=6 * AUX) == 'unsat'

    def table_is(self, mem, kind, c, x, want):
        v = self.table_v.get((kind, c))
        if v is not None:
            return S.eq(S.select(mem, S.add(const(64, c), S.zext(x, 64))), S.ite(want, v, const(8, 0)))
        return S.eq(self.table_bit(mem, kind, c, x), want)

    def table_bit(self, mem, kind, c, x):
        if kind == 'byte':
            return S.not_(S.is_zero(S.select(mem, S.add(const(64, c), S.zext(x, 64)))))
        hi = S.zext(S.lshr(x, const(8, 7)), 64)
        lo = S.zext(S.band(x, const(8, 15)), 64)
        byte = S.select(mem, S.add(S.add(const(64, c), S.mul(hi, const(64, 16))), lo))
        return S.not_(S.is_zero(S.band(S.lshr(byte, S.band(S.lshr(x, const(8, 4)), const(8, 7))), const(8, 1))))

    def table_inv(self, st, kind, c, d, nul, f):
        x = var('qx', 8)
        n = S.add(S.sub(f, self.t), const(64, d & S.mask(64)))
        want = self.in_first(x, n)
        if nul:
            want = S.or_(want, S.is_zero(x))
        mem = st.regions[-1][1]
        inv = S.forall_(x, self.table_is(mem, kind, c, x, want))
        self.tables[inv] = (mem, kind, c, d, nul, n)
        return inv


class CspanLong(SpanLong):
    spn = False


def truffle_bit(lanes, x):
    idx = S.concat(S.extract(x, 7, 7), S.extract(x, 3, 0), S.extract(x, 6, 4))
    return S.eq(S.extract(S.lshr(X.to_bv(lanes), S.zext(idx, 256)), 0, 0), const(1, 1))


def members_arg(name, members):
    return S.concat(var(name + '_hi', 32), S.zext(members, 32))


class TruffleScan(Span):

    def setup(self, a, align):
        self.base, self.s, self.S = aligned_pointer('s', a, align)
        self.regions = [(self.base, self.S)]
        self.z, self.i, self.F, self.members = var('z', 64), var('i', 64), var('F', 64), var('members', 1)
        self.tables = [var('init_zmm0_%d' % j, 8) for j in range(16)] + [var('init_zmm1_%d' % j, 8) for j in range(16)]
        s, z, top = self.s, self.z, const(64, USER_HI)
        assume = [S.ule(const(64, USER_LO), s), S.ule(s, top), self.at(z), S.ult(z, const(64, USER_HI - USER_LO)), S.ule(S.add(s, z), top)]
        return [s, S.sub(s, self.F), members_arg('members', self.members)], assume

    def member(self, b):
        return truffle_bit(self.tables, b)

    def stop(self, b):
        return S.eq(S.bit(self.member(b)), self.members)

    def lane_forms(self, b):
        return [self.member(b), S.not_(self.member(b)), self.stop(b), S.not_(self.stop(b))]

    def at(self, off):
        return self.stop(S.select(self.S, S.add(S.sub(self.s, self.base), off)))

    def owner(self, addr):
        return owner(addr, ((self.s, self.base),))

    def answer(self, st):
        return S.TRUE, S.sub(st.gpr['rax'], self.F)

    def contracts(self, img, entry):
        return {}

    def keep_unrolling(self, prev, now):
        return False

    def show(self):
        return [self.s, self.F, self.members, self.z, self.i]


class TruffleScan32:

    def __init__(self, maxlen, induct):
        pass

    def setup(self, a, align):
        self.regions = []
        self.frm, self.sp = var('from', 64), var('s', 64)
        self.count, self.members, self.r = var('count', 64), var('members', 1), var('scan_r', 64)
        self.set = [var('init_zmm0_%d' % j, 8) for j in range(16)] + [var('init_zmm1_%d' % j, 8) for j in range(16)]
        return [self.frm, self.sp, self.count, members_arg('members', self.members)], [S.ule(self.count, const(64, SETMAX))]

    def want(self, x):
        return S.or_(S.and_(S.eq(self.members, const(1, 1)), S.is_zero(x)),
                     *[S.and_(S.ult(const(64, k), self.count), S.eq(self.set[k], x)) for k in range(SETMAX)])

    def contracts(self, img, entry):
        return {t: self.c_scan for t in named_targets(img, entry, ('truffle_scan',))}

    def c_scan(self, prover, st):
        x = var('cx', 8)
        tables = X.read_vec(st, 'xmm0')[:16] + X.read_vec(st, 'xmm1')[:16]
        pre = [('truffle_scan is given from', [S.not_(S.eq(st.gpr['rdi'], self.frm))]),
               ('truffle_scan is given s', [S.not_(S.eq(st.gpr['rsi'], self.sp))]),
               ('truffle_scan is given members', [S.not_(S.eq(S.extract(st.gpr['rdx'], 31, 0), S.zext(self.members, 32)))]),
               ('the stack aligned at the call', [S.not_(S.is_zero(S.band(st.gpr['rsp'], const(64, 7))))]),
               ('the tables say which bytes are in the set', [S.not_(S.eq(truffle_bit(tables, x), self.want(x)))])]
        if st.gpr['rsp'] is X.RSP0:
            return tail_call(self, prover, st, pre)
        prover.later(prover.prove, st, pre, self.show())
        X.call_return(st, self.r, 'c_', preserved=preserved_gprs(prover.mach.image, st.rip))

    def early(self, a, n):
        return nonempty(n)

    def early_store(self, e):
        return e[3]

    def keep_unrolling(self, prev, now):
        return True

    def obligations(self, st):
        return [('the answer truffle_scan\'s', [S.not_(S.eq(st.gpr['rax'], self.r))])], self.show()

    def show(self):
        return [self.count, self.members, self.r]


DERIVED_ENTRIES = ('str_memchr', 'str_strnlen', 'str_strlen', 'str_strspn', 'str_strcspn', 'str_memcpy', 'str_memmove', 'str_memset', 'str_memcmp')


class Obj:

    def __init__(self, name, base, arr, k):
        self.name, self.base, self.arr, self.k = name, base, arr, k
        self.read = self.write = const(64, 0)
        self.stop = self.n = None


def member(inset, x):
    return S.eq(S.extract(S.lshr(inset, S.zext(x, 256)), 0, 0), const(1, 1))


def fits(off, n, limit):
    return S.and_(S.ule(n, limit), S.ule(off, S.sub(limit, n)))


class Over:
    unroll = 1

    @property
    def base(self):
        raise Failure('a loop in a derived wrapper')

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct
        self.objs, self.regions, self.assume = [], [], []
        self.calls = 0
        self.inset = var('inset', 256)

    def setup(self, a, align):
        self.case = a
        params = self.objects(a)
        self.assume.append(S.not_(member(self.inset, const(8, 0))))
        return params, self.assume


    def obj(self, name, base=None):
        o = Obj(name, var(name, 64) if base is None else base, S.mem_var(name + '_mem'), len(self.regions))
        self.objs.append(o)
        self.regions.append((o.base, o.arr))
        return o

    def place(self, o, extent, nullable=False):
        top = const(64, USER_HI)
        inside = S.and_(S.ule(const(64, USER_LO), o.base), S.ult(o.base, top), S.ult(extent, const(64, USER_HI - USER_LO)), S.ule(S.add(o.base, extent), top))
        self.assume.append(S.or_(S.is_zero(o.base), inside) if nullable else inside)

    def string(self, name, writable=False, base=None, nullable=False):
        o = self.obj(name, base)
        o.stop = var(name + '_z', 64)
        o.read = S.add(o.stop, const(64, 1))
        o.write = o.read if writable else const(64, 0)
        self.assume += [S.is_zero(S.select(o.arr, o.stop)), S.ult(o.stop, const(64, USER_HI - USER_LO))]
        self.place(o, o.read, nullable)
        return o

    def bounded(self, name, n, write=None):
        o = self.obj(name)
        o.n, o.stop = n, var(name + '_z', 64)
        o.read = S.ite(S.eq(o.stop, n), n, S.add(o.stop, const(64, 1)))
        o.write = const(64, 0) if write is None else write
        self.assume.append(S.or_(S.and_(S.ult(o.stop, n), S.is_zero(S.select(o.arr, o.stop))), S.eq(o.stop, n)))
        self.place(o, o.read if write is None else S.ite(S.ult(o.read, write), write, o.read))
        return o

    def buffer(self, name, n, readable=False):
        o = self.obj(name)
        o.write = n
        o.read = n if readable else const(64, 0)
        self.place(o, n)
        return o

    def cell(self, name):
        o = self.obj(name)
        o.value = X.to_bv([S.select(o.arr, const(64, i)) for i in range(8)])
        o.read = o.write = const(64, 8)
        self.place(o, o.read)
        return o

    def owner_of(self, addr):
        for o in self.objs:
            off = X.offset_from(addr, o.base)
            if off is not None:
                return o, off
        return None, None

    def early(self, a, n):
        o, off = self.owner_of(a)
        if o is None:
            raise Failure('a load of no object: %r' % a)
        return S.not_(fits(off, const(64, n), o.read))

    def early_store(self, e):
        a, nb, rip, c, lanes = e
        nb = nb if isinstance(nb, S.T) else const(64, nb)
        o, off = self.owner_of(a)
        if o is None:
            raise Failure('a store to no object at %#x' % rip)
        w = o.write
        return S.and_(c, S.not_(fits(off, nb, w if w is not None else const(64, 0))))


    def contracts(self, img, entry):
        return {t: getattr(self, 'c_' + n.replace('str_', '', 1)) for t, n in named_targets(img, entry, DERIVED_ENTRIES).items()}

    def log(self, st, *entry):
        st.log = getattr(st, 'log', ()) + (entry,)

    def calls_of(self, st, name):
        return [e for e in getattr(st, 'log', ()) if e[0] == name]

    def one(self, st, name):
        got = self.calls_of(st, name)
        if len(got) != 1:
            raise Failure('%d calls of %s on a path' % (len(got), name))
        return got[0]

    def returns(self, prover, st, rax):
        self.calls += 1
        X.call_return(st, rax, 'c%d_' % self.calls, preserved=preserved_gprs(prover.mach.image, st.rip))

    def tail(self, st):
        return st.gpr['rsp'] is X.RSP0

    def untouched(self, st, o, what):
        if st.regions[o.k][1] is not o.arr:
            raise Failure('%s of %s after stores to it' % (what, o.name))

    def c_memchr(self, prover, st):
        p, c, n = st.gpr['rdi'], S.extract(st.gpr['rsi'], 7, 0), st.gpr['rdx']
        o, off = self.owner_of(p)
        if o is None or o.n is None or self.tail(st):
            raise Failure('memchr of no bounded object, or as a tail call: %r' % p)
        self.untouched(st, o, 'memchr')
        prover.prove(st, [('memchr is given %s, a NUL and its n' % o.name, [S.or_(S.not_(S.is_zero(off)), S.not_(S.is_zero(c)), S.not_(S.eq(n, o.n)))])], self.show())
        r = var('at%d' % (self.calls + 1), 64)
        none = st.copy()
        none.pc.append(S.eq(o.stop, n))
        self.log(none, 'memchr', o, S.FALSE, r)
        st.pc += [S.ult(r, n), S.is_zero(S.select(o.arr, r)), S.ule(r, o.stop)]
        self.log(st, 'memchr', o, S.TRUE, r)
        self.returns(prover, st, S.add(p, r))
        self.returns(prover, none, const(64, 0))
        prover.works[-1].append(none)

    def c_strnlen(self, prover, st):
        p, n = st.gpr['rdi'], st.gpr['rsi']
        o, off = self.owner_of(p)
        if o is None or o.n is None or self.tail(st):
            raise Failure('strnlen of no bounded object, or as a tail call: %r' % p)
        self.untouched(st, o, 'strnlen')
        prover.prove(st, [('strnlen is given %s and its n' % o.name, [S.or_(S.not_(S.is_zero(off)), S.not_(S.eq(n, o.n)))])], self.show())
        r = var('at%d' % (self.calls + 1), 64)
        none = st.copy()
        none.pc.append(S.eq(o.stop, n))
        self.log(none, 'strnlen', o, S.FALSE, r)
        st.pc += [S.ult(r, n), S.is_zero(S.select(o.arr, r)), S.ule(r, o.stop)]
        self.log(st, 'strnlen', o, S.TRUE, r)
        self.returns(prover, st, r)
        self.returns(prover, none, n)
        prover.works[-1].append(none)

    def c_strlen(self, prover, st):
        p = st.gpr['rdi']
        o, off = self.owner_of(p)
        if o is None or o.stop is None or o.n is not None or self.tail(st):
            raise Failure('strlen of no string, or as a tail call: %r' % p)
        self.untouched(st, o, 'strlen')
        prover.prove(st, [('strlen is given %s at or before its NUL' % o.name, [S.not_(S.ule(off, o.stop))])], self.show())
        L = var('len%d' % (self.calls + 1), 64)
        st.pc += [S.is_zero(S.select(o.arr, S.add(off, L))), S.ule(L, S.sub(o.stop, off))]
        self.log(st, 'strlen', o, off, L)
        self.returns(prover, st, L)

    def span_call(self, prover, st, name, stops):
        p, setp = st.gpr['rdi'], st.gpr['rsi']
        o, off = self.owner_of(p)
        if o is None or o.stop is None or o.n is not None or self.tail(st):
            raise Failure('%s of no string, or as a tail call: %r' % (name, p))
        self.untouched(st, o, name)
        prover.prove(st, [('%s is given %s at or before its NUL' % (name, o.name), [S.not_(S.ule(off, o.stop))]),
                          ('%s is given the set' % name, [S.not_(S.eq(setp, self.set.base))])], self.show())
        r = var('span%d' % (self.calls + 1), 64)
        st.pc += [S.ule(r, S.sub(o.stop, off)), stops(S.select(o.arr, S.add(off, r)))]
        self.log(st, name, o, off, r)
        self.returns(prover, st, r)

    def c_strspn(self, prover, st):
        self.span_call(prover, st, 'strspn', lambda b: S.not_(member(self.inset, b)))

    def c_strcspn(self, prover, st):
        self.span_call(prover, st, 'strcspn', lambda b: S.or_(S.is_zero(b), member(self.inset, b)))

    def c_memcpy(self, prover, st):
        d, s, n = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx']
        od, xd = self.owner_of(d)
        os_, xs = self.owner_of(s)
        if od is None or os_ is None or od is os_:
            raise Failure('memcpy between %r and %r' % (d, s))
        w = od.write
        out = [('memcpy writes inside what %s allows' % od.name, [S.not_(fits(xd, n, w if w is not None else const(64, 0)))]),
               ('memcpy reads inside what %s allows' % os_.name, [S.not_(fits(xs, n, os_.read))])]
        if self.tail(st):
            self.log(st, 'memcpy', od, xd, os_, xs, n)
            return tail_call(self, prover, st, out + self.tail_args(st, 'memcpy'))
        prover.prove(st, out, self.show())
        x = var('xm%d' % (self.calls + 1), 64)
        old, src = st.regions[od.k][1], st.regions[os_.k][1]
        st.regions[od.k] = (od.base, S.lam(x, S.ite(X.within(x, xd, n), S.select(src, S.add(xs, S.sub(x, xd))), S.select(old, x))))
        self.log(st, 'memcpy', od, xd, os_, xs, n)
        self.returns(prover, st, d)

    def tail_only(self, prover, st, name):
        if not self.tail(st):
            raise Failure('%s called, not jumped to' % name)
        return tail_call(self, prover, st, self.tail_args(st, name))

    def c_memmove(self, prover, st):
        return self.tail_only(prover, st, 'memmove')

    def c_memset(self, prover, st):
        return self.tail_only(prover, st, 'memset')

    def c_memcmp(self, prover, st):
        return self.tail_only(prover, st, 'memcmp')

    def tail_args(self, st, name):
        raise Failure('a jump to %s' % name)


    def final(self, st, o):
        return st.regions[o.k][1]

    def memory_is(self, st, o, want, what, upto=None):
        x = var('x_' + o.name, 64)
        bad = S.not_(S.eq(S.select(self.final(st, o), x), want(x)))
        return [(what, [S.and_(S.ult(x, upto), bad) if upto is not None else bad])]

    def unchanged(self, st, *changed):
        out = []
        for o in self.objs:
            if o not in changed and self.final(st, o) is not o.arr:
                out += self.memory_is(st, o, lambda x, o=o: S.select(o.arr, x), '%s unchanged' % o.name)
        return out

    def answer(self, st, want, what):
        return [(what, [S.not_(S.eq(st.gpr['rax'], want))])]

    def show(self):
        return [o.base for o in self.objs] + [o.stop for o in self.objs if o.stop is not None]


class OverTail(Over):
    callee = None
    arity = 3

    def objects(self, a):
        self.p = [var('a%d' % i, 64) for i in range(self.arity)]
        return self.p

    def jump_ok(self, st):
        return S.and_(*[S.eq(st.gpr[r], w) for r, w in zip(('rdi', 'rsi', 'rdx'), self.p)])

    def tail_args(self, st, name):
        if name != self.callee:
            raise Failure('a jump to %s, not %s' % (name, self.callee))
        return [('the jump to %s with the arguments of the definition' % name, [S.not_(self.jump_ok(st))])]

    def obligations(self, st):
        raise Failure('a return, not a jump to %s' % self.callee)

    def show(self):
        return self.p


class OverBcmp(OverTail):
    callee = 'memcmp'


class OverBcopy(OverTail):
    callee = 'memmove'

    def jump_ok(self, st):
        return S.and_(S.eq(st.gpr['rdi'], self.p[1]), S.eq(st.gpr['rsi'], self.p[0]), S.eq(st.gpr['rdx'], self.p[2]))


class OverBzero(OverTail):
    callee = 'memset'
    arity = 2

    def jump_ok(self, st):
        return S.and_(S.eq(st.gpr['rdi'], self.p[0]), S.is_zero(S.extract(st.gpr['rsi'], 7, 0)), S.eq(st.gpr['rdx'], self.p[1]))


class OverMempcpy(Over):

    def objects(self, a):
        self.n = var('n', 64)
        self.d, self.s = self.buffer('d', self.n), self.buffer('s', self.n, readable=True)
        return [self.d.base, self.s.base, self.n]

    def obligations(self, st):
        want = lambda x: S.ite(S.ult(x, self.n), S.select(self.s.arr, x), S.select(self.d.arr, x))
        return (self.answer(st, S.add(self.d.base, self.n), 'the answer d + n') + self.memory_is(st, self.d, want, 'd: s\'s n bytes, nothing else')
                + self.unchanged(st, self.d)), self.show()


class OverStrncat(Over):

    def objects(self, a):
        self.n, self.cap = var('n', 64), var('cap', 64)
        self.d, self.s = self.string('d'), self.bounded('s', self.n)
        self.d.write = self.cap
        self.assume.append(S.ule(S.add(S.add(self.d.stop, self.s.stop), const(64, 1)), self.cap))
        self.place(self.d, self.cap)
        return [self.d.base, self.s.base, self.n]

    def obligations(self, st):
        L = self.one(st, 'strlen')[3]
        _, _, f, r = self.one(st, 'strnlen')
        k = S.ite(f, r, self.n)
        want = lambda x: S.ite(X.within(x, L, k), S.select(self.s.arr, S.sub(x, L)),
                               S.ite(S.eq(x, S.add(L, k)), const(8, 0), S.select(self.d.arr, x)))
        return (self.answer(st, self.d.base, 'the answer d') + self.memory_is(st, self.d, want, 'd: s\'s k bytes at its NUL and a NUL, nothing else')
                + self.unchanged(st, self.d)), self.show()


class OverStrlcpy(Over):

    def objects(self, a):
        self.n = var('n', 64)
        self.d, self.s = self.buffer('d', self.n), self.string('s')
        return [self.d.base, self.s.base, self.n]

    def early(self, a, n):
        o, off = self.owner_of(a)
        if o is None:
            raise Failure('a load of no object: %r' % a)
        if o is self.s:
            return S.and_(nonempty(n), S.or_(
                S.ult(page(a), page(o.base)),
                S.ult(page(S.add(o.base, o.stop)), page(last_of(a, n))),
            ))
        return S.not_(fits(off, const(64, n), o.read))

    def obligations(self, st):
        L_fast = const(64, 16)
        for j in range(15, -1, -1):
            L_fast = S.ite(S.is_zero(S.select(self.s.arr, const(64, j))), const(64, j), L_fast)
        calls = self.calls_of(st, 'strlen')
        extra = []
        if not calls:
            L = L_fast
            extra.append(('fast path only when a NUL lies in the first 16 bytes', [S.not_(S.ult(L_fast, const(64, 16)))]))
        else:
            _, o, off, r = self.one(st, 'strlen')
            if o is not self.s:
                raise Failure('strlen of %s, not s' % o.name)
            L = S.add(off, r)
            extra.append(('strlen starts at 0 or past 16 non-NUL bytes', [S.not_(S.or_(
                S.is_zero(off),
                S.and_(S.eq(off, const(64, 16)), S.eq(L_fast, const(64, 16))),
            ))]))
        last = S.sub(self.n, const(64, 1))
        k = S.ite(S.ult(L, last), L, last)
        want = lambda x: S.ite(S.is_zero(self.n), S.select(self.d.arr, x), S.ite(S.ult(x, k), S.select(self.s.arr, x),
                               S.ite(S.eq(x, k), const(8, 0), S.select(self.d.arr, x))))
        return (extra + self.answer(st, L, 'the answer s\'s length')
                + self.memory_is(st, self.d, want, 'd: s\'s first k bytes and a NUL, nothing else')
                + self.unchanged(st, self.d)), self.show()


class OverStrlcat(Over):

    def objects(self, a):
        self.n = var('n', 64)
        self.d, self.s = self.bounded('d', self.n, write=self.n), self.string('s')
        return [self.d.base, self.s.base, self.n]

    def obligations(self, st):
        _, _, f, r = self.one(st, 'strnlen')
        L = self.one(st, 'strlen')[3]
        room = S.sub(S.sub(self.n, r), const(64, 1))
        k = S.ite(S.ult(L, room), L, room)
        want = lambda x: S.ite(f, S.ite(X.within(x, r, k), S.select(self.s.arr, S.sub(x, r)),
                                        S.ite(S.eq(x, S.add(r, k)), const(8, 0), S.select(self.d.arr, x))), S.select(self.d.arr, x))
        return (self.answer(st, S.add(S.ite(f, r, self.n), L), 'the answer d\'s length (n at most) and s\'s')
                + self.memory_is(st, self.d, want, 'd: s\'s first k bytes and a NUL at its NUL, nothing else') + self.unchanged(st, self.d)), self.show()


class OverStrpbrk(Over):

    def objects(self, a):
        self.s, self.set = self.string('s'), self.string('set')
        return [self.s.base, self.set.base]

    def obligations(self, st):
        r = self.one(st, 'strcspn')[3]
        at = S.select(self.s.arr, r)
        return self.answer(st, S.ite(S.is_zero(at), const(64, 0), S.add(self.s.base, r)), 'the answer the first byte in the set, or null') + \
            self.unchanged(st), self.show()


class TokenSpec(Over):

    def token_end(self, st, o, t, cellv):
        _, _, off, r2 = self.one(st, 'strcspn')
        e = S.add(off, r2)
        cut = S.not_(S.is_zero(S.select(o.arr, e)))
        want = lambda x: S.ite(S.and_(cut, S.eq(x, e)), const(8, 0), S.select(o.arr, x))
        return ([('strcspn from the token\'s start', [S.not_(S.eq(off, t))])]
                + self.memory_is(st, o, want, 'the token\'s end a NUL when a byte of the set is there, nothing else')
                + [('the cell past the token\'s end, else null', [S.not_(S.eq(cellv, S.ite(cut, S.add(S.add(o.base, e), const(64, 1)), const(64, 0))))])])

    def cell_now(self, st, c):
        return X.to_bv([S.select(self.final(st, c), const(64, i)) for i in range(8)])


class OverStrsep(TokenSpec):

    def objects(self, a):
        self.sp = self.cell('sp')
        self.v = self.sp.value
        self.s, self.set = self.string('s', writable=True, base=self.v, nullable=True), self.string('set')
        return [self.sp.base, self.set.base]

    def obligations(self, st):
        out = self.answer(st, self.v, 'the answer *sp')
        if not self.calls_of(st, 'strcspn'):
            return out + [('*sp null there', [S.not_(S.is_zero(self.v))])] + self.unchanged(st), self.show()
        return out + self.token_end(st, self.s, const(64, 0), self.cell_now(st, self.sp)) + self.unchanged(st, self.s, self.sp), self.show()


class OverStrtokR(TokenSpec):

    def objects(self, a):
        self.last = self.state_cell()
        self.v = self.state_value()
        if a == 0:
            self.s = self.string('s', writable=True)
            first = self.s.base
        else:
            self.s = self.string('s', writable=True, base=self.v, nullable=True)
            first = const(64, 0)
        self.set = self.string('set')
        return [first, self.set.base] + ([self.last.base] if self.last is not None else [])

    def state_cell(self):
        return self.cell('last')

    def state_value(self):
        return self.last.value

    def state_now(self, st):
        return self.cell_now(st, self.last)

    def obligations(self, st):
        cellv = self.state_now(st)
        if not self.calls_of(st, 'strspn'):
            if self.case == 0:
                raise Failure('a string and no strspn')
            return (self.answer(st, const(64, 0), 'the answer null') + [('*last null there', [S.not_(S.is_zero(self.v))]),
                                                                       ('the cell unchanged', [S.not_(S.eq(cellv, self.v))])]
                    + self.unchanged(st)), self.show()
        _, _, off1, r1 = self.one(st, 'strspn')
        out = [('strspn from the string\'s start', [S.not_(S.is_zero(off1))])]
        if not self.calls_of(st, 'strcspn'):
            return (out + self.answer(st, const(64, 0), 'the answer null past the set\'s bytes at the NUL')
                    + [('the NUL there', [S.not_(S.is_zero(S.select(self.s.arr, r1)))]), ('the cell null', [S.not_(S.is_zero(cellv))])]
                    + self.unchanged(st, self.last)), self.show()
        return (out + self.answer(st, S.add(self.s.base, r1), 'the answer the token past the set\'s bytes')
                + [('not at the NUL', [S.is_zero(S.select(self.s.arr, r1))])] + self.token_end(st, self.s, r1, cellv)
                + self.unchanged(st, self.s, self.last)), self.show()


class OverStrtok(OverStrtokR):

    def state_cell(self):
        self.addr = self.image.symbols['strtok_last']
        self.cellobj = Obj('strtok_last', const(64, self.addr), None, None)
        self.cellobj.read = self.cellobj.write = const(64, 8)
        return None

    def state_value(self):
        return X.to_bv([S.select(S.mem_var('M'), self.at(i)) for i in range(8)])

    def at(self, i):
        return const(64, self.addr + i)

    def owner_of(self, addr):
        o, off = Over.owner_of(self, addr)
        if o is None and S.is_const(addr) and self.addr <= addr.val < self.addr + 8:
            return self.cellobj, const(64, addr.val - self.addr)
        return o, off

    def state_now(self, st):
        return X.to_bv([S.select(st.mem, self.at(i)) for i in range(8)])


SPECS = {'strlen': Strlen, 'strlen_tail': StrlenTail, 'memchr': Memchr, 'memchr_large': MemchrLarge, 'strnlen': Strnlen, 'strnlen_large': StrnlenLarge,
         'memset': Fill, 'fill_large': FillLarge, 'memcpy': Copy,
         'memmove': Move, 'copy_large': CopyLarge, 'copy_no': CopyNo, 'copy_of': CopyOf, 'copy_ob': CopyOb,
         'memcmp': Compare, 'memcmp_large': MemcmpLarge, 'strcmp': StrCompare, 'strcmp_tail': StrCompare, 'strcpy': StrCopy, 'strcpy_long': StrCopyLong, 'strcat': StrCat, 'strspn': Span, 'strcspn': Cspan, 'strspn_long': SpanLong, 'strcspn_long': CspanLong, 'truffle_scan': TruffleScan, 'truffle_scan32': TruffleScan32,
         'bcmp': OverBcmp, 'bcopy': OverBcopy, 'bzero': OverBzero, 'explicit_bzero': OverBzero, 'mempcpy': OverMempcpy, 'strncat': OverStrncat, 'strlcpy': OverStrlcpy, 'strlcat': OverStrlcat, 'strpbrk': OverStrpbrk, 'strsep': OverStrsep, 'strtok_r': OverStrtokR,
         'strtok': OverStrtok}


def has_bmi(func):
    cfg = func.partition('.')[0] if '.' in func else ''
    # EVEX bundles pass the same AVX2 + BMI gate even for entries named *_sse42.
    return ('avx2' in cfg or 'avx512' in cfg or cfg.startswith('evex')
            or func.removesuffix('_jcc').endswith(('_avx2', '_evex', '_evex512')))


CALLER_GPRS = ('rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9', 'r10', 'r11')
TABLE_FAMILIES = ('copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr')


def preserved_gprs(img, addr):
    """Caller-saved GPRs provably untouched by every reachable instruction of addr in img."""
    cache = getattr(img, '_preserved_gprs', None)
    if cache is None:
        cache = img._preserved_gprs = {}
    if addr in cache:
        return cache[addr]
    import node as proof_node
    slots = proof_node.table_slots()
    table_base = img.symbols.get('str_table')
    bundle_fields = {name for name, _, _ in proof_node.records()['str_bundle'].fields}
    seen = set()
    written = set()
    todo = [addr]
    lea_table = {}
    while todo:
        pc = todo.pop()
        if pc in seen:
            continue
        seen.add(pc)
        ins = img.decode(pc)
        nxt = pc + ins['len']
        w = {r['full'] for r in ins['regs'] if r['access'] in ('Write', 'ReadWrite', 'CondWrite')}
        written.update(w & set(CALLER_GPRS))
        mn = ins['mnemonic']
        op0 = ins['ops'][0] if ins['ops'] else None
        op1 = ins['ops'][1] if len(ins['ops']) > 1 else None
        if mn == 'lea' and table_base is not None and op0 and op0['kind'] == 'Register' \
                and op1 and op1['kind'] == 'Memory' and op1['mem'].get('rip_rel'):
            lea_table[pc] = (op0['reg'], nxt + op1['mem']['disp'] - table_base)
        flow = ins['flow']
        if flow in ('Return', 'Exception'):
            continue
        if flow == 'Next':
            todo.append(nxt)
            continue
        if flow == 'ConditionalBranch':
            todo.append(nxt)
            if ins.get('branch_target') is not None:
                todo.append(ins['branch_target'])
            continue
        if flow in ('UnconditionalBranch', 'Call'):
            if flow == 'Call':
                todo.append(nxt)
            tgt = ins.get('branch_target')
            if tgt is None:
                cache[addr] = frozenset()
                return frozenset()
            todo.append(tgt)
            continue
        if flow in ('IndirectBranch', 'IndirectCall'):
            if flow == 'IndirectCall':
                todo.append(nxt)
            k = proof_node.entry_slot(img, pc)
            if k is not None and 0 <= k < len(slots):
                slot = slots[k]
                if slot in bundle_fields:
                    for impl in proof_node.slot_implementations(img, slot):
                        todo.append(img.symbols[impl])
                    continue
                if slot in TABLE_FAMILIES:
                    for name, a in img.symbols.items():
                        base = name[4:] if name.startswith('jcc.') else name
                        if base.startswith(slot + '_'):
                            todo.append(a)
                    continue
            if op0 and op0['kind'] == 'Memory' and table_base is not None:
                base_reg = op0['mem'].get('base')
                disp = op0['mem'].get('disp', 0)
                matched = [off + disp for lpc, (reg, off) in lea_table.items()
                           if reg == base_reg and lpc < pc and pc - lpc <= 16]
                if len(matched) == 1 and matched[0] % 8 == 0:
                    k = matched[0] // 8
                    if 0 <= k < len(slots) and slots[k] in TABLE_FAMILIES:
                        fam = slots[k]
                        for name, a in img.symbols.items():
                            base = name[4:] if name.startswith('jcc.') else name
                            if base.startswith(fam + '_'):
                                todo.append(a)
                        continue
            cache[addr] = frozenset()
            return frozenset()
        cache[addr] = frozenset()
        return frozenset()
    res = frozenset(CALLER_GPRS) - written
    cache[addr] = res
    return res


def table_slot_preserved(img, slot):
    """Caller-saved GPRs provably untouched by every runtime implementation of str_table.<slot>."""
    cache = getattr(img, '_table_slot_preserved', None)
    if cache is None:
        cache = img._table_slot_preserved = {}
    if slot in cache:
        return cache[slot]
    import node as proof_node
    impls = list(proof_node.slot_implementations(img, slot))
    if not impls:
        res = frozenset()
    else:
        res = frozenset(CALLER_GPRS)
        for impl in impls:
            res &= preserved_gprs(img, img.symbols[impl])
    cache[slot] = res
    return res


def contract_stops(spec, img, entry):
    x = SPECS[spec](0, True)
    return set(x.contracts(img, entry)) if hasattr(x, 'contracts') else set()


def contract_callees(spec, img, entry):
    return contract_stops(spec, img, entry) | (contract_targets(img, entry) if spec == 'strcat' else set())


def moved_by(v, d, step, k):
    if d == step:
        return S.add(v, k)
    if d == -step:
        return S.sub(v, k)
    if d % step == 0:
        return S.add(v, S.mul(k, const(64, d // step)))
    return S.add(v, S.mul(S.lshr(k, const(64, step.bit_length() - 1)), const(64, d)))


def result(args, a, what, paths, obligations, queries, seconds, detail):
    print('RESULT ' + json.dumps({'func': args.func, 'spec': args.spec, 'max': 'induct' if args.induct else args.max, 'classes': args.classes,
                                  'class_lo': args.class_lo, 'class_hi': args.class_hi,
                                  'align': a, 'prefix': getattr(args, 'prefix', '') or '', 'setmax': getattr(args, 'setmax', SETMAX), 'result': what,
                                  'paths': paths, 'obligations': obligations, 'queries': queries, 'seconds': round(seconds, 1),
                                  'detail': detail}), flush=True)


class Current:

    def __init__(self, prover):
        self.prover = prover

    def __getattr__(self, name):
        return getattr(self.prover.solver, name)


def check_abi(st, solver):
    for r in X.CALLEE_SAVED:
        v, v0 = st.gpr[r], var('init_' + r, 64)
        if v is not v0 and solver.check(*st.pc, S.not_(S.eq(v, v0))) != 'unsat':
            raise Failure('%s not preserved' % r)
    if st.gpr['rsp'] is not S.add(X.RSP0, const(64, 8)):
        raise Failure('rsp at the return: %r' % st.gpr['rsp'])


def tail_call(spec, prover, st, out):
    prover.later(prover.prove, st, out, spec.show())
    check_tail(st, prover.solver)
    return True


def check_tail(st, solver):
    for r in X.CALLEE_SAVED:
        v, v0 = st.gpr[r], var('init_' + r, 64)
        if v is not v0 and solver.check(*st.pc, S.not_(S.eq(v, v0))) != 'unsat':
            raise Failure('%s not preserved at the tail call' % r)
    if st.gpr['rsp'] is not X.RSP0:
        raise Failure('a tail call with rsp at %r' % st.gpr['rsp'])
    ret = X.pop64(st.copy())
    if ret is not const(64, X.RET_MARK):
        if X.slot_guess(st, st.gpr['rsp']) is not const(64, X.RET_MARK) or \
                solver.check(*st.pc, S.not_(S.eq(ret, const(64, X.RET_MARK)))) != 'unsat':
            raise Failure('a tail call with the return address not in its place')


class Pool:

    def __init__(self, prover, n):
        self.prover, self.jobs, self.error, self.solvers = prover, queue.Queue(maxsize=2 * n), None, []
        for _ in range(n):
            solver = S.Solver()
            for c in prover.main_solver.assumed:
                solver.assume(c)
            self.solvers.append(solver)
        self.threads = [threading.Thread(target=self.work, args=(x,), daemon=True) for x in self.solvers]
        for t in self.threads:
            t.start()

    def work(self, solver):
        self.prover.tls.solver = solver
        while True:
            job = self.jobs.get()
            if job is None:
                break
            check, st, args, kw = job
            try:
                if self.error is None:
                    check(st, *args, **kw)
            except Counterexample as e:
                self.error = self.error or ('fail', str(e))
            except Failure as e:
                self.error = self.error or ('error', str(e))
            except Exception as e:
                self.error = self.error or ('error', '%s in a checking thread: %s' % (type(e).__name__, e))
            finally:
                self.jobs.task_done()

    def submit(self, check, st, args, kw):
        self.raise_error()
        self.jobs.put((check, st, args, kw))

    def raise_error(self):
        if self.error is None:
            return
        kind, detail = self.error
        if kind == 'fail':
            self.prover.report(detail)
        raise Failure(detail)

    def finish(self):
        self.jobs.join()
        for _ in self.threads:
            self.jobs.put(None)
        for t in self.threads:
            t.join()
        self.prover.queries = sum(x.queries for x in self.solvers)
        for x in self.solvers:
            x.close()
        self.raise_error()


class Prover:
    def __init__(self, args, mach, spec, solver, a):
        self.args, self.mach, self.spec, self.main_solver, self.a = args, mach, spec, solver, a
        self.abstract = getattr(spec, 'abstraction', None) if os.environ.get('PROVE_ABSTRACT') != '0' else None
        self.tls, self.pool, self.works, self.status_thread = threading.local(), None, [], None
        self.paths = self.proved = self.loops = 0
        self.dropped = {}
        self.lost = {}
        self.widen = {}
        self.best_way = {}
        self.best_stop = {}
        self.covered = {}
        self.few = {}
        self.loops_ahead = {}
        self._reach_cache = {}
        self.stabilizing = False
        self.prefix = getattr(args, 'prefix', '') or ''
        self.backs = set()
        self.t0 = time.time()

    @property
    def solver(self):
        return getattr(self.tls, 'solver', None) or self.main_solver

    def fail(self, what, st, show):
        if st.gen is not None:
            show = list(show) + [st.gen['k'], st.gen['front']]
        detail = '%s; branches at %s; %s' % (what, ' '.join('%#x' % x for x in st.trace), ' '.join(self.solver.values(show).split()))
        if threading.current_thread() is not threading.main_thread():
            raise Counterexample(detail)
        self.report(detail)

    def report(self, detail):
        print('FAIL %s, s %% %d == %d: %s' % (self.args.func, self.align, self.a, detail))
        result(self.args, self.a, 'fail', self.paths, self.proved, self.solver.queries, time.time() - self.t0, detail)
        sys.exit(1)

    SHIFTS = ('shrx', 'shlx', 'sarx', 'shr', 'shl', 'sar')

    def shift_cases(self, st, most=4, span_most=32):
        j = self.mach.image.decode(st.rip)
        mn = j['mnemonic']
        if mn not in self.SHIFTS:
            return None
        cnt = j['ops'][2] if mn.endswith('x') else j['ops'][1] if len(j['ops']) > 1 else None
        if cnt is None or cnt['kind'] != 'Register' or cnt['reg'] not in X.GPR:
            return None
        full = X.GPR[cnt['reg']][0]
        t = st.gpr[full]
        if S.is_const(t):
            return None
        key = (st.rip, t.id)
        if key not in self.few:
            ahead = self.loops_ahead.get(st.rip)
            if ahead is None:
                ahead = self.loops_ahead[st.rip] = bool(X.backward_targets(self.mach.image, st.rip))
            self.few[key] = self.few_values(st, t, most) or (None if ahead else self.count_range(st, t, span_most))
        vals = self.few[key]
        if not vals or len(vals) < 2:
            return None
        out = []
        for v in vals:
            s = st.copy()
            s.pc.append(S.eq(t, const(64, v)))
            s.gpr[full] = const(64, v)
            s.trace.append(st.rip)
            out.append(s)
        if self.args.verbose:
            print('    the count %s at %#x: %d cases (%s)' % (full, st.rip, len(vals), ', '.join(str(v) for v in vals)), flush=True)
        return out

    def count_range(self, st, t, most):
        for hi in (most - 1, 2 * most - 1):
            if self.solver.check(*st.pc, S.ult(const(t.w, hi), t), timeout=AUX) == 'unsat':
                break
        else:
            return None
        lo = max(0, hi - most + 1)
        if lo and self.solver.check(*st.pc, S.ult(t, const(t.w, lo)), timeout=AUX) != 'unsat':
            return None
        for _ in range(2):
            if lo < hi and self.solver.check(*st.pc, S.eq(t, const(t.w, lo)), timeout=AUX) == 'unsat':
                lo += 1
        return list(range(lo, hi + 1))

    def few_values(self, st, t, most):
        vals = []
        for _ in range(most + 1):
            r = self.solver.check(*st.pc, *[S.not_(S.eq(t, const(t.w, v))) for v in vals], keep=True, timeout=AUX)
            if r == 'unsat':
                return vals
            if r != 'sat' or len(vals) == most:
                if r == 'sat':
                    self.solver.values([t])
                return None
            text = self.solver.values([t])
            m = re.search(r'#b([01]+)|#x([0-9a-fA-F]+)|\(_ bv(\d+) \d+\)', text)
            if m is None:
                return None
            vals.append(int(m.group(1), 2) if m.group(1) else int(m.group(2), 16) if m.group(2) else int(m.group(3)))
        return None

    def abstract_of(self, st):
        extra = getattr(st, 'lane_abstract', None)
        if not extra or self.abstract is None:
            return self.abstract
        return {**self.abstract, **extra}

    def later(self, check, st, *args, **kw):
        if self.stabilizing:
            return
        facts = self.spec.lane_facts(self, st) if hasattr(self.spec, 'lane_facts') else []
        if facts:
            st = st.copy()
            st.pc = st.pc + facts
            st.lane_abstract = self.spec.lanes.get('last_subst')
        if self.pool is None:
            return check(st, *args, **kw)
        self.pool.submit(check, st if facts else st.copy(), args, kw)

    def plain(self, st):
        return [c for c in self.solver.assumed + st.pc if not S.has_array(c)]

    def no_stop_below(self, st, end):
        spec, t0 = self.spec, time.time()
        lo = S.sub(st.front_lo, spec.s) if st.front_lo is not None else const(64, 0)
        sp = span(spec, st, lo, end, spec.at)
        # The gap between loads can be much harder than checking a bounded
        # span. Try both formulations, splitting large disjunctions as at returns.
        if not isinstance(sp, Alt):
            sp = Alt([[sp]])
        ways = chunked_ways(sp.alts if sp.lazy is None else [*sp.alts, *sp.lazy()])
        order = list(reversed(range(len(ways))))
        best = self.best_stop.get((st.rip, len(ways)))
        rounds = [(k, AUX) for k in order] + ([(best, None)] if best is not None else []) + [(order[0], None)] + [(k, 6 * AUX) for k in order[1:]]
        done = set()
        for k, limit in rounds:
            rs = []
            for i, part in enumerate(ways[k]):
                r = 'unsat' if (k, i) in done else self.solver.check(*st.pc, *part, timeout=limit, abstract=self.abstract_of(st))
                if r == 'unsat':
                    done.add((k, i))
                rs.append(r)
                if r != 'unsat':
                    break
            if self.args.verbose:
                print('   no stop below the access before %#x: %s (way %d of %d, %s s) %.1f s' % (st.rip, '/'.join(rs), k + 1, len(ways), limit or 'all',
                                                                                          time.time() - t0), flush=True)
            if len(rs) == len(ways[k]) and all(r == 'unsat' for r in rs):
                self.best_stop[(st.rip, len(ways))] = k
                return S.not_(S.and_(S.ule(lo, spec.z), S.ult(spec.z, end)))
        return None

    def checked_block(self, st, load, plain, recent, flat):
        # Try one step, or half a step in loops that test two blocks.
        spec, f = self.spec, st.front_lo
        if f is None or not isinstance(spec, (StrCopyLong, StrnlenLarge, MemchrLarge)):
            return False
        step = st.gen['step']
        delta = S.sub(load, f)
        if S.is_const(delta):
            gap = S.signed(delta)
            size = step if gap >= step else step // 2 if gap >= step // 2 else 0
        elif S.has_array(load):
            # strcpy reloads a vector ending at the first set bit of a
            # mask. Keep the tests on that mask when checking the address.
            size = step // 2
            plain = plain + recent
        else:
            return False
        if size > 256 or (size and not recent):
            return False
        lo, stop = S.sub(f, spec.s), S.add(spec.s, spec.z)
        # A match at z >= lo must follow a block without a match. Keep
        # wraparound and the bounded scan's z == n sentinel as alternatives.
        # At the loop head size is zero and the bound is just the address
        # form of lo <= z, valid even when z == n.
        limit = S.or_(S.ult(spec.z, lo), S.ult(stop, spec.s), S.ule(S.add(f, const(64, size)), stop),
                      S.eq(spec.z, spec.n) if size and spec.bounded else S.FALSE)
        if self.solver.check(*plain, limit, *flat, bare=True, timeout=AUX) != 'unsat':
            return False
        # Just the tests in this iteration must rule out every matching byte.
        for start in range(0, size, CHUNK):
            hit = S.or_(*[spec.at(S.add(lo, const(64, i))) for i in range(start, min(start + CHUNK, size))])
            if self.solver.check(*recent, hit, bare=True, timeout=AUX) != 'unsat':
                return False
        return True

    def never(self, st, conds, what, lanes=True, end=None, load=None, fast=None):
        self.solver.doing = what
        if fast is not None:
            if self.solver.check(*self.plain(st), *fast, bare=True, timeout=AUX) == 'unsat':
                return
        flat = []
        for c in conds:
            for x in (c.args if c.op == 'and_b' else (c,)):
                if x is S.FALSE:
                    return
                if x is not S.TRUE:
                    flat.append(x)
        known = set(self.solver.assumed) | set(st.pc)
        if any(S.not_(x) in known for x in flat):
            return
        ors = [c for c in flat if c.op == 'or_b' and len(c.args) <= 4]
        if ors:
            rest = [c for c in flat if c is not ors[0]]
            for x in ors[0].args:
                self.never(st, rest + [x], what, lanes, end, load)
            return
        plain = self.plain(st)
        if len(plain) < len(self.solver.assumed) + len(st.pc) and self.solver.check(*plain, *flat, bare=True, timeout=AUX, abstract=self.abstract_of(st)) == 'unsat':
            return
        recent = [c for c in st.pc[st.gen['pc']:] if S.has_array(c)] if st.gen is not None and 'pc' in st.gen else []
        if load is not None and st.gen and self.checked_block(st, load, plain, recent, flat):
            return
        if recent:
            recent = [c for c in self.solver.assumed if S.has_array(c)] + recent
        if recent and len(plain) + len(recent) < len(self.solver.assumed) + len(st.pc) and \
                self.solver.check(*plain, *recent, *flat, bare=True, timeout=6 * AUX, abstract=self.abstract_of(st)) == 'unsat':
            return
        each = next((c for c in flat if c.op == 'or_b'), None) if lanes else None
        self.solver.doing = what + ': the path'
        r = self.solver.check(*st.pc, *flat, keep=True, timeout=AUX if each is not None else 3 * AUX if end is not None else None, abstract=self.abstract_of(st))
        if r == 'unknown' and end is not None:
            lemma = None
            for k, e in enumerate(end if isinstance(end, list) else [end]):
                self.solver.doing = what + ': no stop below it (%d)' % (k + 1)
                got = self.no_stop_below(st, e)
                if got is not None and self.solver.check(*plain, got, *flat, bare=True, timeout=AUX) == 'unsat':
                    return
                lemma = lemma or got
            self.solver.doing = what + ': the path%s' % (' and the lemma' if lemma is not None else ', no lemma')
            r = self.solver.check(*st.pc, *([lemma] if lemma is not None else []), *flat, keep=True, abstract=self.abstract_of(st))
        if r == 'unknown' and each is not None:
            rest = [c for c in flat if c is not each]
            for x in each.args:
                self.never(st, rest + [x], what, False)
            return
        if r == 'sat':
            self.fail(what, st, self.spec.show())
        if r != 'unsat':
            raise Failure('%s: z3 answered %s' % (what, r))

    def prove(self, st, obligations, show):
        for what, conds in obligations:
            if not isinstance(conds, Alt) and len(chunked(conds)) > 1:
                conds = Alt([[conds]])
            if isinstance(conds, Alt):
                self.prove_alt(st, what, conds, show)
                continue
            t1 = time.time()
            self.solver.doing = what
            r = self.solver.check(*st.pc, *conds, keep=True, abstract=self.abstract_of(st))
            if self.args.verbose:
                print('   %-50s %s %.1f s' % (what, r, time.time() - t1), flush=True)
            if r == 'sat':
                self.fail(what, st, show)
            if r == 'unknown':
                raise Failure('%s: z3 answered unknown; branches at %s' % (what, ' '.join('%#x' % x for x in st.trace)))
            self.proved += 1

    def prove_alt(self, st, what, alt, show):
        ways = chunked_ways(alt.alts)
        has_lazy = alt.lazy is not None
        lazy_expanded = False

        def try_way(k, limit):
            t1 = time.time()
            rs = []
            for i, conds in enumerate(ways[k]):
                r = 'unsat' if (k, i) in done else self.solver.check(*st.pc, *conds, keep=True, timeout=limit, abstract=self.abstract_of(st))
                if r == 'unsat':
                    done.add((k, i))
                if r == 'sat':
                    self.fail(what, st, show)
                rs.append(r)
                if r != 'unsat':
                    break
            if self.args.verbose:
                print('   %-50s %s (way %d of %d, %s s) %.1f s' % (what, '/'.join(rs), k + 1, len(ways), limit or 'all', time.time() - t1), flush=True)
            if len(rs) == len(ways[k]) and all(r == 'unsat' for r in rs):
                self.proved += 1
                self.best_way[(what, len(ways))] = k
                return True
            return False

        done = set()
        self.solver.doing = what
        self.solver.note = 'at %#x, branches at %s' % (st.rip, ' '.join('%#x' % x for x in st.trace[-12:]))
        fast_limit = AUX // 2 if (has_lazy or len(ways) > 1) else None
        for k in range(len(ways)):
            if try_way(k, fast_limit):
                return
        if has_lazy and not lazy_expanded:
            lazy_expanded = True
            ways.extend(chunked_ways(alt.lazy()))
        rounds = [(k, AUX // 2) for k in range(len(alt.alts), len(ways))] + [(k, 6 * AUX) for k in range(len(ways))] + [(k, None) for k in range(len(ways))]
        best = self.best_way.get((what, len(ways)))
        if best is not None:
            rounds.insert(0, (best, 6 * AUX))
        for k, limit in rounds:
            if try_way(k, limit):
                return
        raise Failure('%s: z3 answered unknown every way; branches at %s' % (what, ' '.join('%#x' % x for x in st.trace)))

    def generalize(self, s1, s2, dropped=frozenset(), widen=frozenset()):
        moved, havoc, deltas = {}, [], {}
        for r in s1.gpr:
            if s2.gpr[r] is s1.gpr[r]:
                continue
            d = S.sub(s2.gpr[r], s1.gpr[r])
            if S.is_const(d) and r not in widen:
                moved[r] = S.signed(d)
            else:
                havoc.append(r)
                deltas[r] = d
        for r in widen:
            if r in s1.gpr and r not in havoc:
                havoc.append(r)
        deltas = {r: d for r, d in deltas.items() if r not in widen}
        def detect(base, moved, havoc):
            moved, havoc = dict(moved), list(havoc)
            bv = S.variables(base)
            others = frozenset().union(*[S.variables(b) for b, _ in s1.regions if b is not base], getattr(self.spec, 'foreign', frozenset())) - bv

            foreign = getattr(self.spec, 'foreign', frozenset())

            def inside(x):
                if foreign & S.variables(x):
                    return False
                if X.offset_from(x, base) is not None or any(inside(y) and not any(X.offset_from(r, b) is not None for b, _ in s1.regions
                                                                                              if b is not base) for y, r in X.rounded(x)):
                    return True
                return bv & S.variables(x) and not others & S.variables(x) and S.interval(x) is None

            def into(r):
                return inside(s1.gpr[r])

            front = [r for r in moved if X.offset_from(s1.gpr[r], base) is not None and moved[r] > 0 and not others & S.variables(s1.gpr[r])]
            if not front:
                front = [r for r in moved if moved[r] > 0 and into(r)]
                if len(front) > 1:
                    acc = [e[0] for e in s2.loads[len(s1.loads):] + s2.stores[len(s1.stores):]]
                    front = [r for r in front if any(X.offset_from(x, s1.gpr[r]) is not None and S.is_const(X.offset_from(x, s1.gpr[r])) for x in acc)]
            if len(front) > 1 and all(s1.gpr[r] is s1.gpr[front[0]] and s2.gpr[r] is s2.gpr[front[0]] for r in front):
                front = front[:1]
            down = variable = False
            if len(front) == 1:
                step = moved[front[0]]
                a1 = s1.gpr[front[0]]
                acc = [e[0] for e in s2.loads[len(s1.loads):] + s2.stores[len(s1.stores):] if inside(e[0])]
                below = [S.signed(S.sub(x, a1)) for x in acc if S.is_const(S.sub(x, a1))]
                if below and (min(below) < 0 or len(below) == len(acc) and min(below) > 0):
                    a1 = S.add(a1, const(64, min(below)))
            elif not front and not moved and [r for r in deltas if into(r)]:
                cand = [r for r in deltas if into(r)]
                r0 = max(cand, key=lambda r: (sum(deltas[x] is deltas[r] for x in deltas), X.offset_from(s1.gpr[r], base) is not None))
                front, step, a1, variable = [r0], 1, s1.gpr[r0], True
                for r in list(havoc):
                    if deltas.get(r) is deltas[r0]:
                        havoc.remove(r)
                        moved[r] = 1
                for r in [r for r in moved if r not in deltas or deltas[r] is not deltas[r0]]:
                    del moved[r]
                    havoc.append(r)
            else:
                steps = [d for d in moved.values() if d > 0]
                if not steps and not front:
                    steps, down = [-d for d in moved.values() if d < 0], True
                acc = [e[0] for e in s2.loads[len(s1.loads):] + s2.stores[len(s1.stores):] if inside(e[0])]
                low = [x for x in acc if all(S.is_const(S.sub(y, x)) and S.signed(S.sub(y, x)) >= 0 for y in acc)]
                if not steps or not low:
                    raise Failure('loop at %#x: no frontier (registers %s, %d accesses into the object, none the lowest)' % (s1.rip, front, len(acc)))
                step = min(steps)
                a1 = low[0]
            return front, step, a1, down, variable, moved, havoc

        side = False
        try:
            front, step, a1, down, variable, moved, havoc = detect(self.spec.base, moved, havoc)
        except Failure:
            if getattr(self.spec, 'side_base', None) is None:
                raise
            front, step, a1, down, variable, moved, havoc = detect(self.spec.side_base, moved, havoc)
            side = True
        if down and not hasattr(self.spec, 'cover_general'):
            raise Failure('loop at %#x runs down: only the writers have that' % s1.rip)
        lane_step = step
        if '#step' in widen and step > 1 and not variable:
            for r in list(moved):
                if moved[r] == step:
                    moved[r] = 1
                elif moved[r] == -step:
                    moved[r] = -1
                else:
                    del moved[r]
                    havoc.append(r)
            step = 1
        if step & (step - 1):
            raise Failure('loop at %#x: the frontier\'s step %d, not a power of two' % (s1.rip, step))
        mode = 'B' if variable or side else self.spec.mode(self.solver, s1, a1, step)
        if side:
            self.later(self.prove, s1, self.spec.side_base_case(s1, a1, step), self.spec.show())
        else:
            self.later(self.prove, s1, self.spec.base_case(s1, a1, mode, step, down) if down else self.spec.base_case(s1, a1, mode, step), self.spec.show())
        kept = [(n, f) for n, f in self.candidates(s1, moved, havoc, step, a1, side, s2) if n not in dropped and self.holds(s1, n, f, a1)]
        self.proved += len(kept)
        self.loops += 1
        sh = step.bit_length() - 1
        k = S.concat(var('k%d_hi' % self.loops, 64 - sh), const(sh, 0)) if sh else var('k%d' % self.loops, 64)
        g = s1.copy()
        g.fresh = 'g%d_' % self.loops
        for r, d in moved.items():
            g.gpr[r] = moved_by(s1.gpr[r], d, step, k)
        for r in havoc:
            g.gpr[r] = var(g.fresh + r, 64)
        g.regions = [(b, a if a is s2.regions[i][1] else S.mem_var('%smem%d' % (g.fresh, i))) for i, (b, a) in enumerate(s1.regions)]
        swin = None
        if s1.regions[-1][1] is not s2.regions[-1][1] and '#stack' not in widen:
            offs, m = [], s2.regions[-1][1]
            while m is not s1.regions[-1][1] and m.op == 'store':
                offs.append(m.args[1])
                m = m.args[0]
            ivs = [S.interval(o) for o in offs]
            if m is s1.regions[-1][1] and offs and all(iv is not None for iv in ivs):
                lo, hi = min(iv[0] for iv in ivs), max(iv[1] for iv in ivs) + 1
                swin = (lo, hi)
                g.regions[-1] = (X.RSP0, S.win(s1.regions[-1][1], const(64, lo & S.mask(64)), const(64, hi & S.mask(64)), S.mem_var('%sstack' % g.fresh)))
        windows = []
        a = S.sub(a1, k) if down else S.add(a1, k)
        lo, hi = (S.add(a, const(64, step)), S.add(a1, const(64, step))) if down else (a1, a)
        w = None
        if hasattr(self.spec, 'cover_general'):
            sts = [e[0] for e in s2.stores[len(s1.stores):]]
            low = [x for x in sts if all(S.is_const(S.sub(y, x)) and S.signed(S.sub(y, x)) >= 0 for y in sts)]
            if sts and not low:
                raise Failure('loop at %#x: no store of the first iteration the lowest' % s1.rip)
            w1 = S.sub(low[0], self.spec.d) if sts else None
            if w1 is not None:
                w = S.sub(w1, k) if down else S.add(w1, k)
                g.cover = self.spec.cover_general(s1, S.add(w, const(64, step)), S.add(w1, const(64, step))) if down else self.spec.cover_general(s1, w1, w)
            else:
                g.cover = self.spec.cover_general(s1, None, None)
        if getattr(self.spec, 'window', False):
            for i, (b, arr) in enumerate(s1.regions):
                if arr is not s2.regions[i][1]:
                    windows.append((i, b, arr))
                    g.regions[i] = (b, self.window(arr, S.sub(lo, b), S.sub(hi, b), S.mem_var('%swin%d' % (g.fresh, i))))
                    g.win = dict(g.win)
                    g.win[i] = (S.sub(lo, b), S.sub(hi, b), arr)
        g.vec, vmoved = {}, {}
        for n, v1 in s1.vec.items():
            v2 = s2.vec.get(n)
            if v2 is None:
                continue
            if 'zmm%d' % n in widen:
                continue
            if all(x is y for x, y in zip(v1, v2)):
                g.vec[n] = v1
                continue
            if variable:
                continue
            lanes = []
            for x, y in zip(v1, v2):
                if x is y:
                    lanes.append((None, x, 0))
                    continue
                if x.op == 'select' and y.op == 'select':
                    dlt = S.sub(y.args[1], x.args[1])
                    if S.is_const(dlt) and S.signed(dlt) % lane_step == 0:
                        lanes.append((x.args[0], x.args[1], S.signed(dlt) // lane_step))
                        continue
                lanes = None
                break
            if lanes:
                g.vec[n] = [o if a is None else S.select(a, S.add(o, k if m == 1 else S.mul(k, const(64, m)))) for a, o, m in lanes]
                vmoved[n] = [(a, o, m) for a, o, m in lanes]
            elif self.args.verbose:
                x, y = v1[0], v2[0]
                print('    zmm%d not moved: %s(%s) / %s(%s)' % (n, x.op, ','.join(getattr(z, 'op', str(z)) for z in x.args), y.op,
                                                           ','.join(getattr(z, 'op', str(z)) for z in y.args)), flush=True)
        g.k = {n: v for n, v in s1.k.items() if s2.k.get(n) is v and n not in widen}
        g.flags = {}
        g.loads, g.aligned, g.stores, g.requires = [], [], [], []
        g.snaps = dict(s1.snaps)
        if not side:
            g.front_lo = a
            g.front_bytes = list(s1.front_bytes) + ([a] if mode == 'A' else [])
        g.pc = list(s1.pc) + [S.ult(k, const(64, K_LIMIT))] + ([] if side else self.spec.general(a)) + [f(g, a) for n, f in kept]
        g.gen = {'head': s1.rip, 'front': a, 'moved': moved, 'havoc': havoc, 'step': step, 'mode': mode, 'regs': dict(g.gpr), 'pc': len(g.pc),
                 'steps': g.steps, 'kept': kept, 'k': k, 'vec': dict(g.vec), 'vmoved': vmoved, 'kregs': dict(g.k),
                 'mem': [arr for _, arr in g.regions], 'down': down, 'a1': a1, 'windows': windows, 'parent': s1.gen, 'fresh': g.fresh, 'w': w,
                 'side': side, 'swin': swin}
        if self.args.verbose:
            print('  loop at %#x: step %s, frontier %s, loads %s, %s move, %s recomputed, %d invariant candidates; vectors kept %s, moved %s' % (
                s1.rip, 'any' if variable else ('-' if down else '') + str(step), front[0] if len(front) == 1 else 'from the accesses', mode,
                sorted(moved), sorted(havoc), len(kept), sorted(set(g.vec) - set(vmoved)), sorted(vmoved)), flush=True)
            if side:
                print('    side loop, kept: %s' % '; '.join(n for n, f in kept), flush=True)
            print('    arrived by %s (%d branches, %d conditions)' % (' '.join('%#x' % x for x in s1.trace[-14:]), len(s1.trace), len(s1.pc)), flush=True)
        return g

    def window(self, arr, lo, hi, h):
        return S.win(arr, lo, hi, h)

    def holds(self, st, name, f, front):
        way = getattr(self.spec, 'candidate_holds', None)
        if way is not None:
            r = way(st, name, front)
            if r is not None:
                return r
        table = ' table ' in name
        if table and hasattr(self.spec, 'table_holds'):
            r = self.spec.table_holds(st, name, front)
            if r is not None:
                return r
        return self.solver.check(*st.pc, S.not_(f(st, front)), bare=table, timeout=6 * AUX if table else None, qtimeout=AUX) == 'unsat'

    def candidates(self, s1, moved, havoc, step, a1, side=False, s2=None):
        out = list(self.spec.side_candidates(s1, s2, a1, step) if side else self.spec.candidates(step))
        rels = [('<u', S.ult), ('<=u', S.ule), ('<s', S.slt), ('<=s', S.sle)]
        pairs, consts = set(), {}
        a = s1.rip
        for _ in range(400):
            j = self.mach.image.decode(a)
            if j['mnemonic'] in ('cmp', 'test'):
                regs = [X.GPR[o['reg']][0] for o in j['ops'] if o['kind'] == 'Register' and o['reg'] in X.GPR]
                imms = [o for o in j['ops'] if o['kind'] == 'Immediate']
                if len(regs) == 2 and regs[0] != regs[1]:
                    pairs.add(tuple(regs))
                for o in imms:
                    v = S.sext(const(o['size'], o['imm']), 64) if o.get('signed') else const(64, o['imm'])
                    for r in regs:
                        consts.setdefault(r, set()).update({v.val, (v.val + 1) & S.mask(64), (v.val - 1) & S.mask(64)})
            if j.get('branch_target') == s1.rip:
                break
            a += j['len']
        for r, d in moved.items():
            r1 = s1.gpr[r]
            if d < 0:
                out.append(('%s >=u 1' % r, (lambda r: lambda st, f: S.ule(const(64, 1), st.gpr[r]))(r)))
                out.append(('%s <=u its first' % r, (lambda r, r1: lambda st, f: S.ule(st.gpr[r], r1))(r, r1)))
            else:
                out.append(('%s >=u its first' % r, (lambda r, r1: lambda st, f: S.ule(r1, st.gpr[r]))(r, r1)))
        for x, y in pairs:
            if x not in moved and y not in moved:
                continue
            if x in havoc or y in havoc:
                continue
            for nm, op in rels:
                out.append(('%s %s %s' % (x, nm, y), (lambda x, y, op: lambda st, f: op(st.gpr[x], st.gpr[y]))(x, y, op)))
                out.append(('%s %s %s' % (y, nm, x), (lambda x, y, op: lambda st, f: op(st.gpr[y], st.gpr[x]))(x, y, op)))
        for m, cs in consts.items():
            if m not in moved:
                continue
            for cv in sorted(cs):
                for nm, op in rels:
                    out.append(('%s %s %#x' % (m, nm, cv), (lambda m, cv, op: lambda st, f: op(st.gpr[m], const(64, cv)))(m, cv, op)))
                    out.append(('%#x %s %s' % (cv, nm, m), (lambda m, cv, op: lambda st, f: op(const(64, cv), st.gpr[m]))(m, cv, op)))
        return out

    def back_at_head(self, st, gen):
        step, regs, moved = gen['step'], gen['regs'], gen['moved']
        ref = [r for r in moved if moved[r] in (step, -step)]
        if not ref:
            raise Failure('loop at %#x: no register moves by the frontier\'s step' % st.rip)
        dd = S.sub(st.gpr[ref[0]], regs[ref[0]])
        D = dd if moved[ref[0]] > 0 else S.neg(dd)
        off_form, changed = [], set()
        for r, v in regs.items():
            if r in gen['havoc']:
                continue
            if r in moved:
                want = moved_by(v, moved[r], step, D)
                if st.gpr[r] is not want:
                    off_form.append(S.not_(S.eq(st.gpr[r], want)))
            elif st.gpr[r] is not v:
                changed.add(r)
        k1 = S.add(gen['k'], D)
        lanes_differ = []
        for n, lanes in gen['vec'].items():
            now = X.read_vec(st, 'zmm%d' % n)
            if n in gen['vmoved']:
                want = [o if a is None else S.select(a, S.add(o, k1 if m == 1 else S.mul(k1, const(64, m)))) for a, o, m in gen['vmoved'][n]]
                mine = []
                for x, y in zip(now, want):
                    if x is not y:
                        if x.op != 'select' or y.op != 'select':
                            changed.add('zmm%d' % n)
                            break
                        mine.append(S.not_(S.eq(x, y)))
                if mine and 'zmm%d' % n not in changed:
                    if self.solver.check(*st.pc, S.or_(*mine)) == 'unsat':
                        lanes_differ += mine
                    else:
                        changed.add('zmm%d' % n)
            elif any(x is not y for x, y in zip(now, lanes)):
                changed.add('zmm%d' % n)
        for n, v in gen['kregs'].items():
            if st.k.get(n) is not v:
                changed.add(n)
        if changed:
            self.widen.setdefault(gen['head'], set()).update(changed)
            return
        win = {i for i, _, _ in gen['windows']}
        if gen['swin'] is not None:
            win.add(len(gen['mem']) - 1)
            m = st.regions[-1][1]
            while m is not gen['mem'][-1] and m.op == 'store':
                iv = S.interval(m.args[1])
                if iv is None or not gen['swin'][0] <= iv[0] <= iv[1] < gen['swin'][1]:
                    self.widen.setdefault(gen['head'], set()).add('#stack')
                    return
                m = m.args[0]
            if m is not gen['mem'][-1]:
                self.widen.setdefault(gen['head'], set()).add('#stack')
                return
        for i, arr in enumerate(gen['mem']):
            if i in win or arr.op == 'var' and arr.args[0].startswith(gen['fresh']):
                continue
            if st.regions[i][1] is not arr:
                raise Failure('loop at %#x: region %d written though the general state keeps it' % (st.rip, i))
        a = gen['front']
        a2 = S.sub(a, D) if gen['down'] else S.add(a, D)
        plain = [(n, f) for n, f in gen['kept'] if ' table ' not in n]
        if plain and self.solver.check(*st.pc, S.or_(*[S.not_(f(st, a2)) for n, f in plain])) == 'unsat':
            lost = []
        else:
            lost = [n for n, f in plain if not self.holds(st, n, f, a2)]
        for n, f in gen['kept']:
            if ' table ' in n:
                way = getattr(self.spec, 'table_step', None)
                r = way(st, gen, n, a, a2) if way is not None else None
                if r is None:
                    r = self.holds(st, n, f, a2)
                if not r:
                    lost.append(n)
        if lost:
            self.lost.setdefault(gen['head'], set()).update(lost)
            return
        self.proved += len(gen['kept'])
        st = st.copy()
        st.pc += [f(st, a2) for n, f in gen['kept']]
        out = []
        if off_form:
            out.append(('the registers come back in the general form', [S.or_(*off_form)]))
        if gen['down']:
            out.append(('a loop down moves by its step', [S.not_(S.eq(D, const(64, step)))]))
        elif step > 1 and (not S.is_const(D) or D.val % step) and \
                self.solver.check(*st.pc, S.not_(S.is_zero(S.band(D, const(64, step - 1))))) != 'unsat':
            self.widen.setdefault(gen['head'], set()).add('#step')
            return
        out.append(('the distance from the first iteration below the limit', [S.not_(S.ult(k1, const(64, K_LIMIT)))]))
        if lanes_differ:
            out.append(('the vectors loaded ahead hold the bytes of the general state\'s form', [S.or_(*lanes_differ)]))
        xo = var('xo', 64)
        for i, b, arr in gen['windows']:
            lo, hi = (S.sub(S.add(gen['a1'], const(64, step)), k1), S.add(gen['a1'], const(64, step))) if gen['down'] else (gen['a1'], S.add(gen['a1'], k1))
            lo, hi = S.sub(lo, b), S.sub(hi, b)
            bad = []
            for sa, nb, _, c, _ in st.stores:
                r = X.region_of(st, sa)
                if r is not None and r[0] == i:
                    x = S.add(r[1], xo)
                    bad.append(S.and_(c, S.ult(xo, nb if isinstance(nb, S.T) else const(64, nb)), S.not_(S.and_(S.ule(lo, x), S.ult(x, hi)))))
            if bad:
                out.append(('the iteration writes only inside the window grown by it', [S.or_(*bad)]))
        self.later(self.prove, st, out, self.spec.show())
        w = gen['w']
        cov = None if w is None else (w, S.add(w, const(64, step)) if gen['down'] else S.add(w, D))
        if gen['side']:
            self.later(self.prove, st, self.spec.side_step_case(st, a, a2, step), self.spec.show())
            return
        self.later(self.prove, st, self.spec.step_case(st, a, S.add(a, const(64, step)) if gen['down'] else a2, gen['mode'], step, cov), self.spec.show())

    def run(self, entry, params):
        self.lost = {}
        self.unroll = getattr(self.spec, 'unroll', 1)
        self.contracts = self.spec.contracts(self.mach.image, entry) if hasattr(self.spec, 'contracts') else {}
        self.loop_specs = self.spec.loop_specs(self.mach.image, entry) if hasattr(self.spec, 'loop_specs') else {}
        st = X.fresh_state(entry, params, self.spec.regions, getattr(self.spec, 'aliases', ()))
        if hasattr(self.spec, 'memory'):
            st.mem = self.spec.memory(st.mem)
        st.front_lo = getattr(self.spec, 'front0', None)
        st.cover.extend(getattr(self.spec, 'cover0', ()))
        if self.prefix:
            self.backs = X.backward_targets(self.mach.image, entry)
        if self.args.workers > 1:
            self.pool = Pool(self, self.args.workers)
        self.explore(st)
        if self.pool is not None:
            self.pool.finish()

    def check_loop_frame(self, st, hit):
        """Machine-check that every register, vector, mask, stack pointer, and memory region
        not havoced by an explicit Floyd-Hoare loop spec is genuinely preserved on back-edges."""
        g, frame = hit['g'], hit['frame']
        havoc_gprs = frame.get('gprs', frozenset())
        havoc_vecs = frame.get('vecs', frozenset())
        havoc_ks = frame.get('ks', frozenset())
        havoc_regions = frame.get('regions', {})
        if st.gpr['rsp'] is not g.gpr['rsp']:
            if self.solver.check(*st.pc, S.not_(S.eq(st.gpr['rsp'], g.gpr['rsp']))) != 'unsat':
                raise Failure('explicit loop at %#x changed rsp: %r vs %r' % (hit['head'], st.gpr['rsp'], g.gpr['rsp']))
        for r, gv in g.gpr.items():
            if r == 'rsp' or r in havoc_gprs:
                continue
            sv = st.gpr[r]
            if sv is not gv and self.solver.check(*st.pc, S.not_(S.eq(sv, gv))) != 'unsat':
                raise Failure('explicit loop at %#x modified un-havoced %s' % (hit['head'], r))
        if havoc_vecs != 'all':
            for n, glanes in g.vec.items():
                if n in havoc_vecs:
                    continue
                slanes = X.read_vec(st, 'zmm%d' % n)
                diffs = [S.not_(S.eq(a, b)) for a, b in zip(slanes, glanes) if a is not b]
                if diffs and self.solver.check(*st.pc, S.or_(*diffs)) != 'unsat':
                    raise Failure('explicit loop at %#x modified un-havoced zmm%d' % (hit['head'], n))
        if havoc_ks != 'all':
            for n, gv in g.k.items():
                if n in havoc_ks:
                    continue
                sv = st.k.get(n)
                if sv is not gv and (sv is None or self.solver.check(*st.pc, S.not_(S.eq(sv, gv))) != 'unsat'):
                    raise Failure('explicit loop at %#x modified un-havoced %s' % (hit['head'], n))
        for i, (_, garr) in enumerate(g.regions):
            sarr = st.regions[i][1]
            if sarr is garr:
                continue
            allowed = havoc_regions.get(i)
            if allowed is True:
                continue
            if isinstance(allowed, (tuple, list)) and i == len(g.regions) - 1:
                ranges = (allowed,) if len(allowed) == 2 and isinstance(allowed[0], int) else tuple(allowed)
                m = sarr
                while m is not garr and m.op == 'store':
                    iv = S.interval(m.args[1])
                    if iv is None or not any(lo <= iv[0] <= iv[1] < hi for lo, hi in ranges):
                        raise Failure('explicit loop at %#x stored to stack outside %r' % (hit['head'], ranges))
                    m = m.args[0]
                if m is not garr:
                    raise Failure('explicit loop at %#x modified stack outside %r' % (hit['head'], ranges))
                continue
            raise Failure('explicit loop at %#x modified un-havoced region %d' % (hit['head'], i))

    def _can_reach(self, head):
        got = self._reach_cache.get(head)
        if got is not None:
            return got
        img = self.mach.image
        t = img.text
        preds = {}
        for name, start in img.symbols.items():
            size = img.sizes.get(name, 0)
            if not (t.addr <= start < t.addr + t.size) or not size or not (start <= head < start + size):
                continue
            a = start
            while a < start + size:
                try:
                    j = img.decode(a)
                except Exception:
                    a += 1
                    continue
                mn = j['mnemonic']
                nxt = a + j['len']
                if mn in ('int3', 'ret'):
                    succs = ()
                elif mn == 'jmp':
                    succs = (j['branch_target'],) if j.get('branch_target') is not None else ()
                elif mn == 'call':
                    succs = tuple(x for x in (j.get('branch_target'), nxt) if x is not None)
                elif mn.startswith('j') and mn[1:] in X.CC:
                    succs = (j['branch_target'], nxt)
                else:
                    succs = (nxt,)
                for s in succs:
                    preds.setdefault(s, []).append(a)
                a = nxt
        reach = {head}
        todo = [head]
        while todo:
            cur = todo.pop()
            for p in preds.get(cur, ()):
                if p not in reach:
                    reach.add(p)
                    todo.append(p)
        self._reach_cache[head] = reach
        return reach

    def explore_loop(self, s1, s2):
        dropped, widen = set(), set()
        if not self.stabilizing:
            saved = (self.paths, self.proved, self.loops, dict(self.covered))
            self.stabilizing = True
            try:
                while True:
                    g = self.generalize(s1, s2, frozenset(dropped), frozenset(widen))
                    self.lost.pop(s1.rip, None)
                    self.widen.pop(s1.rip, None)
                    self.explore(g)
                    lost = self.lost.pop(s1.rip, set())
                    wider = self.widen.pop(s1.rip, set()) - widen
                    if not lost and not wider:
                        break
                    dropped |= lost
                    widen |= wider
            finally:
                self.stabilizing = False
                self.paths, self.proved, self.loops, self.covered = saved
        while True:
            g = self.generalize(s1, s2, frozenset(dropped), frozenset(widen))
            self.lost.pop(s1.rip, None)
            self.widen.pop(s1.rip, None)
            self.explore(g)
            lost = self.lost.pop(s1.rip, set())
            wider = self.widen.pop(s1.rip, set()) - widen
            if not lost and not wider:
                return
            dropped |= lost
            widen |= wider
            if self.args.verbose:
                print('  the loop at %#x: %d candidates not kept (%s), %s changed elsewhere; its subtree again' % (
                    s1.rip, len(lost), ', '.join(sorted(lost)[:4]), ', '.join(sorted(wider)) or 'nothing'), flush=True)

    def status(self, st):
        self.where = st
        if self.status_thread is None:
            self.status_thread = threading.Thread(target=self.status_loop, daemon=True)
            self.status_thread.start()

    def status_loop(self):
        name = '%s-%s-%s-%s%s.txt' % (self.args.func, self.args.spec, self.args.classes or self.align, self.a, '-p' + self.prefix if self.prefix else '')
        while True:
            time.sleep(60)
            now, st = time.time(), self.where
            solvers = [self.main_solver] + (self.pool.solvers if self.pool else [])
            busy = sorted(([round(now - x.since), x.doing] for x in solvers if x.since and now - x.since > 60), reverse=True)
            line = {'s': round(now - self.t0), 'paths': self.paths, 'obligations': self.proved, 'loops': self.loops,
                    'ways': [len(w) for w in self.works], 'rip': '%#x' % st.rip, 'loop': None if st.gen is None else '%#x' % st.gen['head'],
                    'queries': sum(x.queries for x in solvers), 'backlog': self.pool.jobs.qsize() if self.pool else 0, 'busy': busy}
            try:
                with open(os.path.join(os.environ['PROVE_STATUS'], name), 'a') as f:
                    f.write(json.dumps(line) + '\n')
            except OSError:
                pass

    def _table_call(self, fn, prover, st, nxt, slot):
        X.push64(st, const(64, nxt))
        return fn(prover, st, slot=slot)

    def table_contract(self, st):
        slots = getattr(self.spec, 'table_slots', ())
        if not slots:
            return None
        j = self.mach.image.decode(st.rip)
        if j['mnemonic'] not in ('jmp', 'call') or not j['ops'] or j['ops'][0]['kind'] != 'Memory':
            return None
        tbase = self.mach.image.symbols.get('str_table')
        if tbase is None:
            return None
        if not hasattr(self, '_table_ranges'):
            from opt.lang import parse_file
            rec = parse_file(HERE.parent.parent / 'common.sk', isa='sse2').records['str_table']
            self._table_ranges = {fn: (tbase + foff, tbase + foff + fty.size) for fn, fty, foff in rec.fields}
        addr = X.mem_addr(st, j, j['ops'][0]['mem'])
        aligned8 = S.is_zero(S.band(addr, const(64, 7)))
        for s in slots:
            if s not in self._table_ranges:
                continue
            lo_a, hi_a = self._table_ranges[s]
            in_slot = S.and_(S.ule(const(64, lo_a), addr), S.ult(addr, const(64, hi_a)), aligned8)
            if self.solver.check(*st.pc, S.not_(in_slot)) == 'unsat':
                fn = getattr(self.spec, 'c_' + s, None)
                if fn is not None:
                    if j['mnemonic'] == 'call':
                        nxt = j['offset'] + j['len']
                        return lambda prover, st, fn=fn, nxt=nxt, s=s: self._table_call(fn, prover, st, nxt, s)
                    return lambda prover, st, fn=fn, s=s: fn(prover, st, slot=s)
                if j['mnemonic'] == 'jmp':
                    if s.startswith('copy_'):
                        return lambda prover, st, s=s: self.spec.c_large(prover, st, s)
                    return self.spec.c_large
        return None

    def explore(self, st0):
        work = [st0]
        self.works.append(work)
        targets = self.mach.targets
        report = 'PROVE_STATUS' in os.environ
        top = len(self.works) == 1 and bool(self.prefix)
        while work:
            st = work.pop()
            closed = dropped = False
            while not st.done:
                if report:
                    self.status(st)
                if top and not st.free and (st.rip in self.backs or st.rip in self.contracts):
                    if '1' in self.prefix[st.fork:]:
                        dropped = closed = True
                        break
                    st.free = True
                if st.steps > self.args.steps:
                    raise Failure('a path past %d instructions at %#x' % (self.args.steps, st.rip))
                if self.stabilizing and st.gen is not None and st.gpr['rsp'] is X.RSP0 and not hasattr(self.spec, 'settle'):
                    if st.rip not in self._can_reach(st.gen['head']):
                        closed = True
                        break
                contract = self.contracts.get(st.rip) or self.table_contract(st)
                if contract is not None:
                    if self.stabilizing or contract(self, st):
                        closed = True
                        break
                    continue
                act = getattr(st, 'loop_stack', ())
                while act and st.rip not in act[-1]['body']:
                    act = act[:-1]
                if act != getattr(st, 'loop_stack', ()):
                    st.loop_stack = act
                if self.args.induct and st.rip in self.loop_specs:
                    lspec = self.loop_specs[st.rip]
                    hit = next((e for e in reversed(act) if e['head'] == st.rip), None)
                    if hit is not None and st.steps > hit['steps']:
                        self.check_loop_frame(st, hit)
                        lspec.check(self, st, hit, back=True)
                        closed = True
                        break
                    if hit is None:
                        ctx = lspec.check(self, st, None, back=False)
                        g, frame = lspec.havoc(self, st, ctx)
                        if g is None:
                            closed = True
                            break
                        self.loops += 1
                        g.loop_stack = act + ({'head': st.rip, 'body': lspec.body, 'ctx': ctx, 'g': g.copy(), 'frame': frame, 'steps': g.steps},)
                        g.loads, g.aligned, g.stores, g.requires = [], [], [], []
                        st = g
                        continue
                if self.args.induct and not getattr(self.spec, 'explicit_loops', False) and st.rip in targets:
                    g = st.gen
                    while g is not None and g['head'] != st.rip:
                        g = g['parent']
                    if g is not None and (g is not st.gen or st.steps > g['steps']):
                        self.back_at_head(st, g)
                        closed = True
                        break
                    seen_n, snap = st.snaps.get(st.rip, (0, None))
                    if seen_n < self.unroll or (snap is not None and seen_n < 4 * SETMAX and hasattr(self.spec, 'keep_unrolling')
                                                and self.spec.keep_unrolling(snap, st)):
                        if seen_n == 0 and hasattr(self.spec, 'canonical') and os.environ.get('PROVE_CANON') != '0':
                            self.spec.canonical(self, st)
                        st.snaps[st.rip] = (seen_n + 1, st.copy())
                    else:
                        if id(snap) not in self.covered:
                            self.explore_loop(snap, st)
                            self.covered[id(snap)] = snap
                        closed = True
                        break
                forks = self.shift_cases(st)
                if forks:
                    st = forks[0]
                    work.extend(forks[1:])
                seen, seen_st, seen_al, seen_rq = len(st.loads), len(st.stores), len(st.aligned), len(st.requires)
                succ = self.mach.step(st)
                for bad, what, rrip in st.requires[seen_rq:]:
                    self.later(self.never, st, [bad], '%s at %#x' % (what, rrip))
                for aa, an, arip in st.aligned[seen_al:]:
                    self.later(self.never, st, [S.not_(S.is_zero(S.band(aa, const(64, an - 1))))], 'the access at %#x needs %d-byte alignment and may not have it' % (arip, an))
                new = st.loads[seen:]
                if new and hasattr(self.spec, 'settle'):
                    self.spec.settle(self, st, new)
                stop_end = getattr(self.spec, 'stop_end', lambda a, n: None)
                if len(new) == 1:
                    la, ln, lrip, lc = new[0]
                    early_fast = [lc, self.spec.early_strict(la, ln)] if hasattr(self.spec, 'early_strict') else None
                    self.later(self.never, st, [lc, self.spec.early(la, ln)], 'the load at %#x reaches past what the object allows' % lrip,
                               end=stop_end(la, ln), load=la, fast=early_fast)
                elif new:
                    what = 'the load at %#x reaches past what the object allows' % new[0][2]
                    la0, p0 = new[0][0], page(new[0][0])
                    cnt = prefix_count(new)
                    if cnt is not None:
                        some = S.ult(const(64, 0), cnt)
                        last = S.sub(S.add(la0, S.mul(cnt, const(64, new[0][1]))), const(64, 1))
                        off = S.and_(some, S.or_(S.not_(S.eq(page(last), p0)), S.ult(last, la0)))
                    else:
                        some = S.or_(*[lc for _, _, _, lc in new])
                        off = S.or_(*[S.and_(lc, S.not_(S.and_(S.eq(page(la), p0), S.eq(page(last_of(la, ln)), p0)))) for la, ln, _, lc in new])
                    if self.solver.check(*self.plain(st), off, bare=True, timeout=AUX) == 'unsat':
                        self.later(self.never, st, [some, self.spec.early(la0, 1)], what, False, stop_end(la0, 1))
                    else:
                        self.later(self.never, st, [S.or_(*[S.and_(lc, self.spec.early(la, ln)) for la, ln, _, lc in new])], what)
                bads = [b for b in (self.spec.early_store(e) for e in st.stores[seen_st:]) if b is not S.FALSE]
                if bads:
                    one = st.stores[seen_st] if len(st.stores) == seen_st + 1 else None
                    self.later(self.never, st, [S.or_(*bads)], 'the store at %#x lands outside the object' % st.stores[seen_st][2],
                               end=getattr(self.spec, 'store_stop_end', lambda e: None)(one) if one is not None else None)
                if len(succ) == 1:
                    st = succ[0][0]
                    continue
                if top and not st.free and len(succ) == 2 and not any(c is S.TRUE or c is S.FALSE for _, c in succ):
                    s, c = succ[int(self.prefix[st.fork])]
                    s.fork = st.fork + 1
                    s.free = s.fork == len(self.prefix)
                    if self.solver.check(*s.pc, c, loose=True) == 'unsat':
                        dropped = closed = True
                        break
                    s.pc.append(c)
                    s.trace.append(s.rip)
                    st = s
                    continue
                live, dead = [], 0
                known_pc = None
                for s, c in succ:
                    if c is S.FALSE:
                        continue
                    if c is S.TRUE:
                        live.append(s)
                        continue
                    if known_pc is None:
                        known_pc = set(self.solver.assumed) | set(s.pc)
                    if S.not_(c) in known_pc:
                        dead += 1
                        continue
                    if c in known_pc or (dead and len(succ) == 2) or self.solver.check(*s.pc, c, loose=True) != 'unsat':
                        s.pc.append(c)
                        s.trace.append(s.rip)
                        live.append(s)
                    else:
                        dead += 1
                if not live:
                    if self.solver.check(*st.pc) != 'unsat':
                        raise Failure('no feasible way on at %#x' % st.rip)
                    closed = True
                    break
                st = live[0]
                work.extend(live[1:])
            if dropped or (top and not st.free and '1' in self.prefix[st.fork:]):
                continue
            self.paths += 1
            if closed or self.stabilizing:
                continue
            check_abi(st, self.solver)
            obligations, show = self.spec.obligations(st)
            self.later(self.prove, st, obligations, show)
        self.works.pop()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--elf', required=True)
    ap.add_argument('--func', required=True)
    ap.add_argument('--spec', required=True, choices=sorted(SPECS))
    ap.add_argument('--max', type=int, default=256, help='bounded: the bound on the length or size')
    ap.add_argument('--induct', action='store_true', help='unbounded: the loops by induction')
    ap.add_argument('--steps', type=int, default=20000, help='instructions on one path at most')
    ap.add_argument('--log', help='the SMT-LIB sent to z3')
    ap.add_argument('--verbose', action='store_true', help='each obligation and its time')
    ap.add_argument('--align', default='all', help="the pointer's low bits to prove for: all, or a list")
    ap.add_argument('--classes', type=int, help='the number of alignment classes (a power of two), not align_of\'s')
    ap.add_argument('--workers', type=int, default=int(os.environ.get('PROVE_WORKERS', '2')),
                    help='checking threads, each with its own solvers (1: the walk checks as it goes)')
    ap.add_argument('--prefix', default='', help='0s and 1s: the ways this run takes at a path\'s first two-way branches (the runs of every prefix of a length: one proof)')
    ap.add_argument('--setmax', type=int, default=SETMAX, help='strspn, strcspn: the short spec takes the sets of up to this many bytes, '
                    'the long one the longer ones (the same for both: together every set; sse2\'s table scan, one code from 2 bytes on: 1)')
    ap.add_argument('--class-lo', type=int, default=None, help='@kernel size-class lower bound lo: (1 << lo) < n')
    ap.add_argument('--class-hi', type=int, default=None, help='@kernel size-class upper bound hi: n <= (1 << (hi + 1))')
    args = ap.parse_args()
    img = X.Image(args.elf)
    mach = X.Machine(img, bmi=has_bmi(args.func))
    mach.targets = X.branch_targets(img) if args.induct else set()
    entry = img.symbols[args.func]
    align = align_of(img, entry) if args.classes is None else args.classes
    if align < 1 or align & (align - 1):
        ap.error('--classes must be a positive power of two')
    args.classes = align
    classes = range(align) if args.align == 'all' else [int(x) for x in args.align.split(',')]
    if any(a < 0 or a >= align for a in classes):
        ap.error(f'--align must be between 0 and {align - 1} for {align} classes')
    log = open(args.log, 'w') if args.log else None
    t0 = time.time()
    total = [0, 0, 0]
    for a in classes:
        spec = SPECS[args.spec](args.max, args.induct)
        spec.image = img
        spec.entry = entry
        if isinstance(spec, StrCopyLong):
            spec.kernel = args.func
        if isinstance(spec, Span):
            spec.setmax = args.setmax
        solver = S.Solver(log=log)
        params, assume = spec.setup(a, align)
        if args.class_lo is not None and hasattr(spec, 'n'):
            assume.append(S.ult(const(64, 1 << args.class_lo), spec.n))
        if args.class_hi is not None and args.class_hi < 46 and hasattr(spec, 'n'):
            assume.append(S.ule(spec.n, const(64, 1 << (args.class_hi + 1))))
        for c in assume:
            solver.assume(c)
        if solver.check() != 'sat':
            raise Failure('the assumptions contradict each other: the proof would be empty')
        p = Prover(args, mach, spec, solver, a)
        p.align = align
        spec.solver = Current(p)
        mach.decide = lambda st, bad, solver=solver: solver.check(*st.pc, bad, keep=True) == 'unsat'
        p.run(entry, params)
        queries = solver.queries + getattr(p, 'queries', 0)
        print('s %% %d == %2d: %d paths, %d loops by induction, %d obligations, %d queries (%.1f s)' % (
            align, a, p.paths, p.loops, p.proved, queries, time.time() - t0), flush=True)
        result(args, a, 'proved', p.paths, p.proved, queries, time.time() - p.t0, '')
        total[0] += p.paths
        total[1] += p.proved
        total[2] += queries
        solver.close()
    print('%s: %s proved %s, %d alignment classes: %d paths, %d obligations, %d solver queries, %.1f s' % (
        args.func, args.spec, 'for every length (loops by induction)' if args.induct else 'for lengths up to %d' % args.max, len(classes),
        total[0], total[1], total[2], time.time() - t0))


import search as _search
SPECS.update(_search.register(sys.modules[__name__]))

if __name__ == '__main__':
    main()
