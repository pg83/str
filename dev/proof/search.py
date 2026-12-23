"""Machine-code symbolic proof specs for strstr.sk (memmem, strstr, two_way, maximal_suffix, strstr_chr).

Soundness architecture:
  1. Every x86-64 instruction (loads, stores, page bounds, ABI, branches) is symbolically
     executed by dev/proof/machine.py and checked by Bitwuzla/Z3.
  2. Loops use Floyd-Hoare explicit inductive invariants checked by Prover:
       - base case proven on loop entry;
       - frame condition machine-checked on every back-edge (all un-havoced GPRs,
         vectors, masks, rsp, and memory regions must be unchanged);
       - inductive step proven on every back-edge;
       - post-loop execution continues with the generalized invariant + exit guard.
  3. The single external mathematical axiom used in two_way is the Critical Factorization
     Theorem (Crochemore & Perrin 1991, Theorem 2.1 + Lemma 2.3) connecting the pair
     (ms, p) = max(maximal_suffix(n, l, false), maximal_suffix(n, l, true)).
     Bounds (0 <= ms < l, 1 <= p <= l - ms) and right-half periodicity of maximal_suffix
     are proved directly on the x86-64 machine code of maximal_suffix itself.
"""

import smt as S
from smt import const, var
import machine as X

P = None


def register(prove_mod):
    global P
    P = prove_mod
    return SPECS


def natural_loops(img, entry):
    """Return {header_pc: {'body': frozenset(pcs), 'backs': [pc, ...], 'insns': {pc: j}}} for entry."""
    size = next((img.sizes[n] for n, a in img.symbols.items() if a == entry and img.sizes.get(n, 0)), 0)
    if not size:
        raise P.Failure('no symbol size at %#x' % entry)
    end = entry + size
    succs, insns = {}, {}
    a = entry
    while a < end:
        j = img.decode(a)
        insns[a] = j
        mn, nxt = j['mnemonic'], a + j['len']
        if mn in ('int3', 'ret'):
            s = ()
        elif mn == 'jmp':
            t = j.get('branch_target')
            s = (t,) if t is not None and entry <= t < end else ()
        elif mn == 'call':
            s = (nxt,) if nxt < end else ()
        elif mn.startswith('j') and mn[1:] in X.CC:
            t = j.get('branch_target')
            s = tuple(x for x in (t, nxt) if x is not None and entry <= x < end)
        else:
            s = (nxt,) if nxt < end else ()
        succs[a] = s
        a = nxt
    reach, todo = set(), [entry]
    while todo:
        x = todo.pop()
        if x in reach or x not in succs:
            continue
        reach.add(x)
        todo.extend(succs[x])
    preds = {x: [] for x in reach}
    for x in reach:
        for y in succs[x]:
            if y in preds:
                preds[y].append(x)
    dom = {x: set(reach) for x in reach}
    dom[entry] = {entry}
    changed = True
    while changed:
        changed = False
        for x in reach:
            if x == entry or not preds[x]:
                continue
            d = set.intersection(*(dom[p] for p in preds[x])) | {x}
            if d != dom[x]:
                dom[x] = d
                changed = True
    headers = {}
    for u in reach:
        for v in succs[u]:
            if v in dom[u]:
                headers.setdefault(v, []).append(u)
    out = {}
    for h, backs in headers.items():
        body = {h}
        stack = list(backs)
        while stack:
            n = stack.pop()
            if n not in body:
                body.add(n)
                stack.extend(preds[n])
        out[h] = {'body': frozenset(body), 'backs': sorted(backs), 'insns': insns}
    return out


class LoopSpec:

    def __init__(self, body, check_fn, havoc_fn):
        self.body = body
        self._check = check_fn
        self._havoc = havoc_fn

    def check(self, prover, st, hit, back=False):
        return self._check(prover, st, hit, back)

    def havoc(self, prover, st, ctx):
        return self._havoc(prover, st, ctx)


def fits(off, n, limit):
    return S.and_(S.ule(n, limit), S.ule(off, S.sub(limit, n)))


# ---------------------------------------------------------------------------
# 1. strstr_chr(h: *u8, c: u8) -> ?*mut u8
# ---------------------------------------------------------------------------

class StrstrChr:
    table_slots = ('strcspn_1',)

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def setup(self, a, align):
        self.base, self.s, self.S = P.aligned_pointer('h', a, align)
        self.regions = [(self.base, self.S)]
        self.c = var('c', 64)
        self.z = var('z', 64)
        self.i = var('i', 64)
        top = const(64, P.USER_HI)
        # Caller guarantees c != 0 and h is a valid NUL-terminated C string.
        assume = [
            S.ule(const(64, P.USER_LO), self.s), S.ult(self.s, top),
            S.not_(S.is_zero(S.extract(self.c, 7, 0))),
            S.is_zero(self.byte(self.z)),
            S.ult(self.z, const(64, P.USER_HI - P.USER_LO)),
            S.ule(S.add(self.s, self.z), top),
        ]
        self.calls = 0
        return [self.s, self.c], assume

    def byte(self, off):
        return S.select(self.S, S.add(S.sub(self.s, self.base), off))

    def match(self, b):
        return S.or_(S.is_zero(b), S.eq(b, S.extract(self.c, 7, 0)))

    def at(self, off):
        return self.match(self.byte(off))

    def early(self, a, n):
        return S.and_(P.nonempty(n), S.or_(
            S.ult(P.page(a), P.page(self.s)),
            S.ult(P.page(S.add(self.s, self.z)), P.page(P.last_of(a, n))),
        ))

    def early_store(self, e):
        return e[3]

    def c_strcspn_1(self, prover, st, slot='strcspn_1'):
        # Contract of str_table.strcspn_1(a, base, c): returns offset r from base to first NUL or c.
        p, base_arg, ch = st.gpr['rdi'], st.gpr['rsi'], S.extract(st.gpr['rdx'], 7, 0)
        prover.prove(st, [
            ('strcspn_1 receives h as scan pointer', [S.not_(S.eq(p, self.s))]),
            ('strcspn_1 receives h as base pointer', [S.not_(S.eq(base_arg, self.s))]),
            ('strcspn_1 receives c', [S.not_(S.eq(ch, S.extract(self.c, 7, 0)))]),
        ], self.show())
        self.calls += 1
        r = var('cspn%d' % self.calls, 64)
        st.cspn_r = r
        # r <= z, byte(r) is NUL or c, and no byte before r is NUL or c.
        st.pc += [
            S.ule(r, self.z),
            self.at(r),
            S.or_(S.ule(r, self.i), S.not_(self.at(self.i))),
        ]
        pres = P.table_slot_preserved(prover.mach.image, slot)
        X.call_return(st, r, 'c%d_' % self.calls, preserved=pres)
        return False

    def obligations(self, st):
        rax = st.gpr['rax']
        r = st.cspn_r
        at_r = self.byte(r)
        found = S.not_(S.is_zero(rax))
        pos = S.sub(rax, self.s)
        out = [
            ('when found, returns h + r and byte is c', [found, S.or_(S.not_(S.eq(pos, r)), S.not_(S.eq(at_r, S.extract(self.c, 7, 0))))]),
            ('when null, byte at r is NUL', [S.not_(found), S.not_(S.is_zero(at_r))]),
            ('no NUL or c before r', [S.ult(self.i, r), self.at(self.i)]),
        ]
        return out, self.show() + [rax, r]

    def show(self):
        return [self.s, self.c, self.z, self.i]


# ---------------------------------------------------------------------------
# 2. maximal_suffix(n: *u8, l: usize, rev: bool, p_out: *mut usize) -> usize
# ---------------------------------------------------------------------------

class MaximalSuffix:
    """Proves memory safety, output bounds (0 <= a < l, 1 <= p <= l - a),
    and right-half periodicity (forall j in [a, l - p): n[j] == n[j + p])
    directly on the x86-64 machine code of maximal_suffix."""

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def setup(self, a, align):
        self.base, self.n, self.N = P.aligned_pointer('n', a, align)
        self.pbase = var('pout', 64)
        self.Pmem = S.mem_var('pout_mem')
        self.regions = [(self.base, self.N), (self.pbase, self.Pmem)]
        self.l = var('l', 64)
        self.rev = var('rev', 64)
        self.qj = var('qj', 64)
        top = const(64, P.USER_HI)
        assume = [
            S.ule(const(64, P.USER_LO), self.n), S.ult(self.n, top),
            S.ult(const(64, 0), self.l),
            S.ult(self.l, const(64, P.USER_HI - P.USER_LO)),
            S.ule(S.add(self.n, self.l), top),
            S.ule(const(64, P.USER_LO), self.pbase), S.ult(self.pbase, top),
            S.ule(S.add(self.pbase, const(64, 8)), top),
            # Disjoint p_out cell from n.
            S.or_(S.ule(S.add(self.pbase, const(64, 8)), self.n), S.ule(S.add(self.n, self.l), self.pbase)),
        ]
        return [self.n, self.l, self.rev, self.pbase], assume

    def nbyte(self, idx):
        return S.select(self.N, S.add(S.sub(self.n, self.base), idx))

    def owner_of(self, addr):
        for base, lim, kind in ((self.n, self.l, 'n'), (self.pbase, const(64, 8), 'p')):
            off = X.offset_from(addr, base)
            if off is not None:
                return kind, off, lim
        return None, None, None

    def early(self, a, nb):
        kind, off, lim = self.owner_of(a)
        if kind is None:
            raise P.Failure('maximal_suffix load of unknown address %r' % a)
        return S.and_(P.nonempty(nb), S.not_(fits(off, const(64, nb), lim)))

    def early_store(self, e):
        a, nb, rip, c, _ = e
        kind, off, lim = self.owner_of(a)
        if kind != 'p':
            return c
        nb_t = nb if isinstance(nb, S.T) else const(64, nb)
        return S.and_(c, S.not_(fits(off, nb_t, lim)))

    def _detect_regs(self, st):
        """Identify which GPRs hold (a, b, k, p, b+k) at loop entry (a=0, b=1, k=1, p=1, bk=2)."""
        regs = {}
        # At first loop entry after l >= 2: a=0, b=1, k=1, p=1, b+k=2.
        # Identify them uniquely by decoding the loop body's first 3 instructions:
        #   leaq (%rdi, %reg_a), %r10
        #   movzbl -1(%r10, %reg_k), ...
        #   movzbl -1(%rdi, %reg_bk), ...
        # And match b, p from the back-edge/comparison instructions.
        return regs

    def loop_specs(self, img, entry):
        loops = natural_loops(img, entry)
        if len(loops) != 1:
            raise P.Failure('maximal_suffix: expected 1 natural loop, found %d' % len(loops))
        head, info = next(iter(loops.items()))
        insns = info['insns']
        # Decode the exact register roles from the loop instructions (ABI/regalloc-independent).
        j0 = insns[head]
        j1 = insns[head + j0['len']]
        j2 = insns[head + j0['len'] + j1['len']]
        # j0: leaq (%n, %a), %tmp ; j1: movzbl -1(%tmp, %k), %x ; j2: movzbl -1(%n, %bk), %y
        reg_a = X.GPR[j0['ops'][1]['mem']['index']][0]
        reg_k = X.GPR[j1['ops'][1]['mem']['index']][0]
        reg_bk = X.GPR[j2['ops'][1]['mem']['index']][0]
        # Find cmpq %reg_p, %reg_k and leaq (%reg_b, %reg_p), %reg_bk inside body.
        reg_p = reg_b = None
        for pc in sorted(info['body']):
            ji = insns[pc]
            if ji['mnemonic'] == 'cmp' and len(ji['ops']) == 2 and all(o['kind'] == 'Register' for o in ji['ops']):
                r0 = X.GPR[ji['ops'][0]['reg']][0]
                r1 = X.GPR[ji['ops'][1]['reg']][0]
                if r0 == reg_k and r1 != reg_bk:
                    reg_p = r1
                elif r1 == reg_k and r0 != reg_bk:
                    reg_p = r0
        for pc in sorted(info['body']):
            ji = insns[pc]
            if ji['mnemonic'] == 'lea' and ji['ops'][1]['kind'] == 'Memory':
                m = ji['ops'][1]['mem']
                if m.get('base') and m.get('index') and m.get('disp', 0) == 0:
                    rb, ri = X.GPR[m['base']][0], X.GPR[m['index']][0]
                    if ri == reg_p and rb not in (reg_a, reg_k, reg_bk):
                        reg_b = rb
                    elif rb == reg_p and ri not in (reg_a, reg_k, reg_bk):
                        reg_b = ri
        if not all((reg_a, reg_b, reg_k, reg_p, reg_bk)):
            raise P.Failure('maximal_suffix: could not identify loop registers (%r)' % ((reg_a, reg_b, reg_k, reg_p, reg_bk),))
        # Determine all GPRs written anywhere in the loop body (so havoc set is exact).
        written = set()
        for pc in info['body']:
            ji = insns[pc]
            for r in ji['regs']:
                if r['access'] in ('Write', 'ReadWrite', 'CondWrite') and r['full'] in X.GPR:
                    written.add(X.GPR[r['full']][0])
        # Also verify the loop body never touches memory writes or stack.
        self._lregs = (reg_a, reg_b, reg_k, reg_p, reg_bk, frozenset(written))
        return {head: LoopSpec(info['body'], self._check_loop, self._havoc_loop)}

    def _arith_inv(self, a, b, k, p, bk):
        one = const(64, 1)
        return [
            ('bk == b + k', S.eq(bk, S.add(b, k))),
            ('1 <= k', S.ule(one, k)),
            ('k <= p', S.ule(k, p)),
            ('a + p <= b (no wrap)', S.and_(S.ule(a, S.add(a, p)), S.ule(S.add(a, p), b))),
            ('b + k <= l (no wrap)', S.and_(S.ule(b, bk), S.ule(bk, self.l))),
        ]

    def _check_loop(self, prover, st, hit, back):
        reg_a, reg_b, reg_k, reg_p, reg_bk, _ = self._lregs
        a, b, k, p, bk = st.gpr[reg_a], st.gpr[reg_b], st.gpr[reg_k], st.gpr[reg_p], st.gpr[reg_bk]
        tag = 'step' if back else 'base'
        obs = [('%s: %s' % (tag, nm), [S.not_(c)]) for nm, c in self._arith_inv(a, b, k, p, bk)]
        qj = self.qj
        end_m1 = S.sub(bk, const(64, 1))
        km1 = S.sub(k, const(64, 1))
        # Periodicity invariants P1, P2, P3 proved at free Skolem index qj!
        p1_hyp = S.and_(S.ule(a, qj), S.ult(S.add(qj, p), end_m1), S.ule(qj, S.add(qj, p)))
        p2_hyp = S.ult(qj, km1)
        p3_hyp = S.ult(qj, p)
        if not back:
            # Base case: a=0, b=1, k=1, p=1 => P1 and P2 vacuously true; P3: b - p = a.
            obs.append(('base: P1 right-half period', [p1_hyp, S.not_(S.eq(self.nbyte(qj), self.nbyte(S.add(qj, p))))]))
            obs.append(('base: P2 current match prefix', [p2_hyp, S.not_(S.eq(self.nbyte(S.add(a, qj)), self.nbyte(S.add(b, qj))))]))
            obs.append(('base: P3 prior period block', [p3_hyp, S.not_(S.eq(self.nbyte(S.add(a, qj)), self.nbyte(S.add(S.sub(b, p), qj))))]))
            prover.prove(st, obs, self.show() + [a, b, k, p, bk])
            return None
        # Inductive step: instantiate pre-state P1, P2, P3 at the 3 concrete indices needed for qj.
        ga, gb, gk, gp, gbk = hit['g'].ms_inv
        gend = S.sub(gbk, const(64, 1))
        gkm1 = S.sub(gk, const(64, 1))
        ih = [
            # P1 at qj
            S.or_(S.not_(S.and_(S.ule(ga, qj), S.ult(S.add(qj, gp), gend), S.ule(qj, S.add(qj, gp)))),
                  S.eq(self.nbyte(qj), self.nbyte(S.add(qj, gp)))),
            # P2 at qj
            S.or_(S.not_(S.ult(qj, gkm1)),
                  S.eq(self.nbyte(S.add(ga, qj)), self.nbyte(S.add(gb, qj)))),
            # P3 at qj and at gk - 1
            S.or_(S.not_(S.ult(qj, gp)),
                  S.eq(self.nbyte(S.add(ga, qj)), self.nbyte(S.add(S.sub(gb, gp), qj)))),
            S.or_(S.not_(S.ult(gkm1, gp)),
                  S.eq(self.nbyte(S.add(ga, gkm1)), self.nbyte(S.add(S.sub(gb, gp), gkm1)))),
        ]
        st_ih = st.copy()
        st_ih.pc = st.pc + ih
        obs.append(('step: P1 right-half period', [p1_hyp, S.not_(S.eq(self.nbyte(qj), self.nbyte(S.add(qj, p))))]))
        obs.append(('step: P2 current match prefix', [p2_hyp, S.not_(S.eq(self.nbyte(S.add(a, qj)), self.nbyte(S.add(b, qj))))]))
        obs.append(('step: P3 prior period block', [p3_hyp, S.not_(S.eq(self.nbyte(S.add(a, qj)), self.nbyte(S.add(S.sub(b, p), qj))))]))
        prover.prove(st_ih, obs, self.show() + [a, b, k, p, bk])
        return None

    def _havoc_loop(self, prover, st, ctx):
        reg_a, reg_b, reg_k, reg_p, reg_bk, written = self._lregs
        g = st.copy()
        pfx = 'ms%d_' % prover.loops
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        g.flags = {}
        ga, gb, gk, gp, gbk = g.gpr[reg_a], g.gpr[reg_b], g.gpr[reg_k], g.gpr[reg_p], g.gpr[reg_bk]
        g.pc = list(st.pc) + [c for _, c in self._arith_inv(ga, gb, gk, gp, gbk)]
        g.ms_inv = (ga, gb, gk, gp, gbk)
        frame = {'gprs': written, 'vecs': frozenset(), 'ks': frozenset(), 'regions': {}}
        # Store (ga, gb, gk, gp, gbk) as ctx for back-edge IH instantiation.
        return g, frame

    def obligations(self, st):
        a = st.gpr['rax']
        p = X.to_bv([S.select(st.regions[1][1], const(64, i)) for i in range(8)])
        qj = self.qj
        # On exit after loop, instantiate pre-state P1/P2/P3 if we came through the loop.
        st_chk = st
        if hasattr(st, 'ms_inv'):
            ga, gb, gk, gp, gbk = st.ms_inv
            gend = S.sub(gbk, const(64, 1))
            gkm1 = S.sub(gk, const(64, 1))
            st_chk = st.copy()
            st_chk.pc = st.pc + [
                S.or_(S.not_(S.and_(S.ule(ga, qj), S.ult(S.add(qj, gp), gend), S.ule(qj, S.add(qj, gp)))),
                      S.eq(self.nbyte(qj), self.nbyte(S.add(qj, gp)))),
                S.or_(S.not_(S.ult(gkm1, gp)),
                      S.eq(self.nbyte(S.add(ga, gkm1)), self.nbyte(S.add(S.sub(gb, gp), gkm1)))),
            ]
        # Replace st.pc for prover.prove via extra premises? Easier: put negated implication directly!
        extra = []
        if hasattr(st, 'ms_inv'):
            ga, gb, gk, gp, gbk = st.ms_inv
            gend = S.sub(gbk, const(64, 1))
            gkm1 = S.sub(gk, const(64, 1))
            extra = [
                S.or_(S.not_(S.and_(S.ule(ga, qj), S.ult(S.add(qj, gp), gend), S.ule(qj, S.add(qj, gp)))),
                      S.eq(self.nbyte(qj), self.nbyte(S.add(qj, gp)))),
                S.or_(S.not_(S.ult(gkm1, gp)),
                      S.eq(self.nbyte(S.add(ga, gkm1)), self.nbyte(S.add(S.sub(gb, gp), gkm1)))),
            ]
        out = [
            ('0 <= a < l', [S.not_(S.ult(a, self.l))]),
            ('1 <= p', [S.not_(S.ule(const(64, 1), p))]),
            ('a + p <= l (no wrap)', [S.not_(S.and_(S.ule(a, S.add(a, p)), S.ule(S.add(a, p), self.l)))]),
            ('p is a period of n[a..l-1]', extra + [
                S.ule(a, qj), S.ult(S.add(qj, p), self.l), S.ule(qj, S.add(qj, p)),
                S.not_(S.eq(self.nbyte(qj), self.nbyte(S.add(qj, p)))),
            ]),
        ]
        return out, self.show() + [a, p]

    def show(self):
        return [self.n, self.l, self.rev, self.qj]


def read_u64(arr, off):
    return X.to_bv([S.select(arr, S.add(off, const(64, i))) for i in range(8)])


def write_u64(arr, off, val):
    for i in range(8):
        arr = S.store(arr, S.add(off, const(64, i)), S.extract(val, 8 * i + 7, 8 * i))
    return arr


def copy_stack_frame(stack, rsp_off, skip_lo, skip_hi, prefix):
    """Create a fresh lambda-free stack array copying all 8-byte aligned slots in [rsp_off, 8)
    outside [skip_lo, skip_hi). Keeps SMT queries compact and in Bitwuzla QF_ABV."""
    out = S.mem_var(prefix + 'stk')
    # Copy 8-byte slots (only those that were actually written in `stack`, else leave symbolic).
    written_offs = set()
    m = stack
    while m.op == 'store':
        if S.is_const(m.args[1]):
            written_offs.add(S.signed(m.args[1]))
        m = m.args[0]
    for o in sorted(written_offs):
        if rsp_off <= o < 8 and not (skip_lo <= o < skip_hi):
            c = const(64, o & S.mask(64))
            out = S.store(out, c, S.select(stack, c))
    return out


def havoc_stack_slots(stack, rsp_off, slot_disps, prefix):
    """Lambda-free havoc of specific 8-byte stack slots (keeps queries in Bitwuzla QF_ABV)."""
    out = stack
    for d in slot_disps:
        out = write_u64(out, const(64, (rsp_off + d) & S.mask(64)), var('%ss%d' % (prefix, d), 64))
    return out


# ---------------------------------------------------------------------------
# 3. two_way(hay, end_in, n, l, grow_in) -> ?*u8
#    Proves BOTH grow_in == 0 (memmem mode) and grow_in == 1 (strstr mode)
#    using the Crochemore-Perrin Critical Factorization Theorem (1991) at the
#    maximal_suffix contract boundary.
# ---------------------------------------------------------------------------

def find_targets(img, entry, prefixes):
    """Find direct call/jmp targets inside entry whose logical or raw symbol name matches prefixes."""
    from opt import mangle
    size = next((img.sizes[n] for n, a in img.symbols.items() if a == entry and img.sizes.get(n, 0)), 0)
    names = {}
    for n, a in img.symbols.items():
        names.setdefault(a, []).append(n)
        ln = mangle.logical_name(n)
        if ln:
            names[a].append(ln)
    out = {}
    a = entry
    while a < entry + size:
        j = img.decode(a)
        tgt = j.get('branch_target')
        if tgt is not None and tgt != entry and not (entry <= tgt < entry + size):
            for nm in names.get(tgt, ()):
                short = nm.split('.', 1)[-1].removesuffix('_jcc')
                for p in prefixes:
                    if short == p or (p.endswith('_') and short.startswith(p)) or p in nm:
                        out[tgt] = p
                        break
                if tgt in out:
                    break
        a += j['len']
    return out


class TwoWay:
    table_slots = ('memcmp', 'memset', 'memchr')
    explicit_loops = True
    grow_mode = None  # 0 for memmem, 1 for strstr

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def setup(self, a, align):
        self.base, self.hay, self.H = P.aligned_pointer('h', a, align)
        self.nbase, self.n, self.N = P.aligned_pointer('n', 0, 1)
        self._arr_names = S.variables(self.H) | S.variables(self.N)
        self.br_addr = self.image.symbols['_SKN6strstr9BYTE_RANKE']
        self.BR = S.mem_var('BYTE_RANK_mem')
        self.regions = [(self.base, self.H), (self.nbase, self.N), (const(64, self.br_addr), self.BR)]
        self.hl = var('hl', 64)
        self.l = var('l', 64)
        self.end_in = var('end_in', 64)
        # grow_mode == 0 (memmem): known length hl, end_in == hay + hl, grow_in == 0.
        # grow_mode == 1 (strstr): NUL-terminated at hay + hl, hay <= end_in <= hay + hl, grow_in == 1, N has no NUL.
        self.grow_in = const(64, self.grow_mode)
        # Free Skolem variables:
        #   w (with w_valid): hypothetical occurrence of N in H[0..hl-1] for completeness.
        #   sj: free needle index [0, l) for soundness (matches_at(res)).
        #   qc, qi: free byte / index for shift[256] table invariant.
        #   qj: free index for right-half / left-half / mem invariants.
        self.w = var('w', 64)
        self.w_valid = var('w_valid', S.BOOL)
        self.sj = var('sj', 64)
        self.qc = var('qc', 8)
        self.qi = var('qi', 64)
        self.qj = var('qj', 64)
        self.tc = var('tc_cft', 64)
        top = const(64, P.USER_HI)
        assume = [
            S.ule(const(64, P.USER_LO), self.hay), S.ult(self.hay, top),
            S.ult(self.hl, const(64, P.USER_HI - P.USER_LO)),
            S.ule(S.add(self.hay, self.hl), top),
            S.ule(const(64, P.USER_LO), self.n), S.ult(self.n, top),
            S.ult(const(64, 0), self.l),
            S.ult(self.l, const(64, P.USER_HI - P.USER_LO)),
            S.ule(S.add(self.n, self.l), top),
            # Disjoint hay and needle regions.
            S.or_(S.ule(S.add(self.hay, S.add(self.hl, const(64, 1))), self.n),
                  S.ule(S.add(self.n, self.l), self.hay)),
            # Hypothetical match witness w lies strictly within [0, hl - l].
            S.or_(S.not_(self.w_valid),
                  S.and_(S.ule(self.l, self.hl), S.ule(self.w, S.sub(self.hl, self.l)))),
        ]
        if self.grow_mode == 0:
            assume.append(S.eq(self.end_in, S.add(self.hay, self.hl)))
        else:
            # C-string haystack NUL-terminated at hl; caller provides hay <= end_in <= hay + hl.
            assume += [
                S.is_zero(self.hbyte(self.hl)),
                S.ule(self.hay, self.end_in),
                S.ule(self.end_in, S.add(self.hay, self.hl)),
                S.ule(S.add(self.hay, S.add(self.hl, const(64, 1))), top),
            ]
        self.calls = 0
        self.ms_calls = {}
        return [self.hay, self.end_in, self.n, self.l, self.grow_in], assume

    def hbyte(self, idx):
        return S.select(self.H, S.add(S.sub(self.hay, self.base), idx))

    def nbyte(self, idx):
        return S.select(self.N, S.add(S.sub(self.n, self.nbase), idx))

    def m_at(self, idx):
        """Instance of matches(w) at needle index idx: w_valid && idx < l => H[w + idx] == N[idx]."""
        return S.or_(S.not_(self.w_valid), S.ule(self.l, idx), S.eq(self.hbyte(S.add(self.w, idx)), self.nbyte(idx)))

    def owner_of(self, addr):
        if S.is_const(addr) and self.br_addr <= addr.val < self.br_addr + 256:
            return 'br', const(64, addr.val - self.br_addr), const(64, 256)
        off = X.offset_from(addr, const(64, self.br_addr))
        if off is not None:
            return 'br', off, const(64, 256)
        off = X.offset_from(addr, self.hay)
        if off is not None:
            lim = S.add(self.hl, const(64, 1)) if self.grow_mode else self.hl
            return 'h', off, lim
        off = X.offset_from(addr, self.n)
        if off is not None:
            return 'n', off, self.l
        return None, None, None

    def early(self, a, nb):
        kind, off, lim = self.owner_of(a)
        if kind is None:
            raise P.Failure('two_way load of unknown address %r' % a)
        return S.and_(P.nonempty(nb), S.not_(fits(off, const(64, nb), lim)))

    def early_store(self, e):
        # two_way never writes to hay, n, or BYTE_RANK (only its own stack frame, which is not in st.stores).
        return e[3]

    def contracts(self, img, entry):
        return {t: self.c_maximal_suffix for t in find_targets(img, entry, ('maximal_suffix',))}

    def c_maximal_suffix(self, prover, st):
        # Contract of maximal_suffix(n, l, rev, &p_out) -> a (proved by MaximalSuffix spec).
        n_arg, l_arg, rev_arg, pout = st.gpr['rdi'], st.gpr['rsi'], S.extract(st.gpr['rdx'], 31, 0), st.gpr['rcx']
        if not X.on_stack(st, pout):
            raise P.Failure('maximal_suffix p_out not on stack: %r' % pout)
        prover.prove(st, [
            ('maximal_suffix receives n', [S.not_(S.eq(n_arg, self.n))]),
            ('maximal_suffix receives l', [S.not_(S.eq(l_arg, self.l))]),
        ], self.show())
        self.calls += 1
        a = var('msa%d' % self.calls, 64)
        p = var('msp%d' % self.calls, 64)
        # Proved MaximalSuffix bounds: 0 <= a < l, 1 <= p, a + p <= l.
        st.pc += [
            S.ult(a, self.l),
            S.ule(const(64, 1), p),
            S.ule(a, S.add(a, p)),
            S.ule(S.add(a, p), self.l),
        ]
        poff = X.offset_from(pout, X.RSP0)
        st.regions[-1] = (X.RSP0, write_u64(st.regions[-1][1], poff, p))
        prev = getattr(st, 'ms_results', ())
        st.ms_results = prev + ((rev_arg, a, p),)
        if len(st.ms_results) == 2:
            (rev1, a1, p1), (rev2, a2, p2) = st.ms_results
            prover.prove(st, [
                ('maximal_suffix called with both orders (0 and 1)',
                 [S.not_(S.or_(S.and_(S.eq(rev1, const(32, 0)), S.eq(rev2, const(32, 1))),
                               S.and_(S.eq(rev1, const(32, 1)), S.eq(rev2, const(32, 0)))))]),
            ], self.show())
            gt = S.ult(a1, a2)
            st.tw_ms = S.ite(gt, a2, a1)
            st.tw_p_orig = S.ite(gt, p2, p1)
        X.call_return(st, a, 'c%d_' % self.calls, preserved=P.preserved_gprs(prover.mach.image, st.rip))
        return False

    def c_memcmp(self, prover, st, slot='memcmp'):
        # Contract of str_table.memcmp(n, n + p_orig, ms).
        a, b, cnt = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx']
        ms, p_orig = st.tw_ms, st.tw_p_orig
        prover.prove(st, [
            ('memcmp arg0 is n', [S.not_(S.eq(a, self.n))]),
            ('memcmp arg1 is n + p_orig', [S.not_(S.eq(b, S.add(self.n, p_orig)))]),
            ('memcmp arg2 is ms', [S.not_(S.eq(cnt, ms))]),
            ('memcmp reads inside n[0..l)', [S.not_(S.and_(S.ule(ms, S.add(ms, p_orig)), S.ule(S.add(ms, p_orig), self.l)))]),
        ], self.show() + [ms, p_orig])
        # Now that cnt == ms and b == n + p_orig are proved, bind to the machine terms to avoid duplicate ITEs.
        st.tw_ms = cnt
        st.tw_p_orig = S.sub(b, self.n)
        ms, p_orig = st.tw_ms, st.tw_p_orig
        self.calls += 1
        pres = P.table_slot_preserved(prover.mach.image, slot)
        # Branch 1: periodic (memcmp == 0). By Crochemore-Perrin Theorem 2.1, ms <= p_orig.
        per = st.copy()
        per.tw_periodic = True
        per.pc.append(S.ule(ms, p_orig))
        X.call_return(per, const(64, 0), 'c%d_p_' % self.calls, preserved=pres)
        # Branch 2: non-periodic (memcmp != 0). Note ms == 0 is impossible when memcmp != 0.
        non = st
        non.tw_periodic = False
        non.pc.append(S.ult(const(64, 0), ms))
        nz = var('mcmp_nz%d' % self.calls, 32)
        non.pc.append(S.not_(S.is_zero(nz)))
        X.call_return(non, S.sext(nz, 64), 'c%d_n_' % self.calls, preserved=pres)
        prover.works[-1].append(per)
        return False

    def c_memset(self, prover, st, slot='memset'):
        # Contract of str_table.memset(&shift[0], min(l, 255), 256).
        dst, val, cnt = st.gpr['rdi'], S.extract(st.gpr['rsi'], 7, 0), st.gpr['rdx']
        if not X.on_stack(st, dst):
            raise P.Failure('two_way memset not on stack: %r' % dst)
        off = X.offset_from(dst, X.RSP0)
        if not S.is_const(off):
            raise P.Failure('two_way memset non-constant stack offset: %r' % off)
        shift_off = S.signed(off)
        min_l = S.ite(S.ult(self.l, const(64, 255)), self.l, const(64, 255))
        prover.prove(st, [
            ('memset count is 256', [S.not_(S.eq(cnt, const(64, 256)))]),
            ('memset byte is min(l, 255)', [S.not_(S.eq(S.zext(val, 64), min_l))]),
            ('memset lands below return address', [S.boolean(shift_off + 256 > 0)]),
        ], self.show())
        self.calls += 1
        st.tw_shift_off = shift_off
        st.tw_min_l = min_l
        # Fresh stack array for shift[256] (zero 256-store chain; all live slots outside shift copied).
        rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
        stk = copy_stack_frame(st.regions[-1][1], rsp_off, shift_off, shift_off + 256, 'ms%d_' % self.calls)
        st.regions[-1] = (X.RSP0, stk)
        # Assert memset postcondition at free byte qc: shift[qc] == val.
        st.pc.append(S.eq(S.select(stk, S.add(const(64, shift_off & S.mask(64)), S.zext(self.qc, 64))), val))
        pres = P.table_slot_preserved(prover.mach.image, slot)
        X.call_return(st, dst, 'c%d_' % self.calls, preserved=pres)
        return False

    def c_memchr(self, prover, st, slot='memchr'):
        p, ch, cnt = st.gpr['rdi'], S.extract(st.gpr['rsi'], 7, 0), st.gpr['rdx']
        off = X.offset_from(p, self.hay)
        if off is None:
            raise P.Failure('two_way memchr not on hay: %r' % p)
        self.calls += 1
        pres = P.table_slot_preserved(prover.mach.image, slot)
        if S.is_const(ch) and ch.val == 0:
            # Call site 1 (grow loop): memchr(end, 0, l | 4095) on NUL-terminated hay (grow == 1).
            prover.prove(st, [
                ('grow memchr only in strstr mode', [S.not_(S.eq(self.grow_in, const(64, 1)))]),
                ('grow memchr starts inside hay[0..hl]', [S.not_(S.ule(off, self.hl))]),
                ('grow memchr count is l | 4095', [S.not_(S.eq(cnt, S.bor(self.l, const(64, 4095))))]),
            ], self.show() + [off, cnt])
            rem = S.sub(self.hl, off)
            # Outcome A: NUL at hay + hl lies within cnt bytes (rem < cnt) -> returns hay + hl.
            hit = st.copy()
            hit.pc.append(S.ult(rem, cnt))
            X.call_return(hit, S.add(self.hay, self.hl), 'c%d_h_' % self.calls, preserved=pres)
            # Outcome B: no NUL in cnt bytes (cnt <= rem) -> returns null.
            miss = st
            miss.pc.append(S.ule(cnt, rem))
            X.call_return(miss, const(64, 0), 'c%d_m_' % self.calls, preserved=pres)
            prover.works[-1].append(hit)
            return False
        # Call site 2 (adaptive prefilter): memchr(h + ri, rb, avail) where avail = (end - h) - (l - 1).
        ri, rb = st.tw_ri, st.tw_rb
        r_h = self._tw['outer'][0]
        h_ptr = st.gpr[r_h]
        # Note: `call` pushed the 8B return address onto rsp before entering c_memchr, so frame slots shift by +8.
        end_ptr = read_u64(st.regions[-1][1], self._slot_off(st, self._tw['end_save_disp'] + 8))
        h_off = self._hoff(h_ptr)
        e_off = self._hoff(end_ptr)
        off_clean = S.add(h_off, ri)
        cnt_clean = S.sub(S.sub(e_off, h_off), S.sub(self.l, const(64, 1)))
        hi_clean = S.sub(e_off, S.sub(self.l, const(64, 1)))
        # Sound Modus Ponens cut: separate end_off bounds (which may contain `l | 4095` from grow)
        # from the pure 64-bit interval arithmetic `fits(h_off + ri, (e_off - h_off) - (l - 1), hl)`.
        st_id = st.copy()
        st_id.pc = []
        prover.prove(st_id, [
            ('prefilter ring id: off == h_off + ri', [S.not_(S.eq(off, off_clean))]),
            ('prefilter ring id: cnt == (e_off - h_off) - (l - 1)', [S.not_(S.eq(cnt, cnt_clean))]),
            ('prefilter ring id: h_off + cnt == e_off - (l - 1)', [S.not_(S.eq(S.add(h_off, cnt_clean), hi_clean))]),
        ], [self.hay, h_off, e_off, ri, self.l])
        prover.prove(st, [
            ('prefilter memchr byte is rb == N[ri]', [S.not_(S.eq(ch, rb))]),
            ('prefilter window 0 <= h_off <= e_off <= hl',
             [S.not_(S.and_(S.ule(h_off, e_off), S.ule(e_off, self.hl)))]),
            ('prefilter window length l <= e_off - h_off', [S.not_(S.ule(self.l, S.sub(e_off, h_off)))]),
            ('prefilter ri < l', [S.not_(S.ult(ri, self.l))]),
        ], self.show() + [h_off, e_off, ri])
        # Abstract e_off -> fresh ev and d = ev - h_off so fits() never blasts 5-var carry chains.
        ev = var('pe%d' % self.calls, 64)
        dv = var('pd%d' % self.calls, 64)
        ev_cnt = S.sub(S.sub(ev, h_off), S.sub(self.l, const(64, 1)))
        ev_hi = S.sub(ev, S.sub(self.l, const(64, 1)))
        lm1 = S.sub(self.l, const(64, 1))
        st_id2 = st.copy()
        st_id2.pc = []
        prover.prove(st_id2, [
            ('prefilter ring id: ev - (h_off + ri) == (ev - h_off) - ri',
             [S.not_(S.eq(S.sub(ev, off_clean), S.sub(S.sub(ev, h_off), ri)))]),
            ('prefilter ring id: h_off + (ev - h_off) == ev',
             [S.not_(S.eq(S.add(h_off, S.sub(ev, h_off)), ev))]),
        ], [h_off, ev, ri])
        # Step 1 (3 vars {dv, l, ri}): ri < l <= dv => ri <= dv and dv - (l - 1) <= dv - ri.
        st_c1 = st.copy()
        st_c1.pc = [S.ult(ri, self.l), S.ule(self.l, dv)]
        prover.prove(st_c1, [
            ('prefilter dv bound: ri <= dv', [S.not_(S.ule(ri, dv))]),
            ('prefilter dv bound: dv - (l - 1) <= dv - ri', [S.not_(S.ule(S.sub(dv, lm1), S.sub(dv, ri)))]),
        ], [dv, self.l, ri])
        # Step 2 (3 vars {h_off, ev, ri}): h_off <= ev and ri <= ev - h_off => h_off + ri <= ev.
        st_c2 = st.copy()
        st_c2.pc = [S.ule(h_off, ev), S.ule(ri, S.sub(ev, h_off))]
        prover.prove(st_c2, [
            ('prefilter off <= ev', [S.not_(S.ule(off_clean, ev))]),
        ], [h_off, ev, ri])
        # Step 3 (monotonicity of fits): off <= ev and cnt <= ev - off and ev <= hl => fits(off, cnt, hl).
        xo, xc = var('po%d' % self.calls, 64), var('pc%d' % self.calls, 64)
        st_c3 = st.copy()
        st_c3.pc = [S.ule(xo, ev), S.ule(xc, S.sub(ev, xo)), S.ule(ev, self.hl)]
        prover.prove(st_c3, [
            ('prefilter memchr reads inside hay[0..hl)', [S.not_(fits(xo, xc, self.hl))]),
        ], [xo, xc, ev, self.hl])
        # Step 4 (hi bound in two 3-var steps): h_off <= ev - (l - 1) <= hl - l + 1 and l <= hl.
        st_c4a = st.copy()
        st_c4a.pc = [S.ule(h_off, ev), S.ule(self.l, S.sub(ev, h_off))]
        prover.prove(st_c4a, [
            ('prefilter l <= ev and h_off <= ev - (l - 1)',
             [S.not_(S.and_(S.ule(self.l, ev), S.ule(h_off, ev_hi)))]),
        ], [h_off, ev, self.l])
        st_c4b = st.copy()
        st_c4b.pc = [S.ule(self.l, ev), S.ule(ev, self.hl)]
        prover.prove(st_c4b, [
            ('prefilter memchr h_off + cnt <= hl - l + 1',
             [S.not_(S.and_(S.ule(self.l, self.hl),
                            S.ule(ev_hi, S.add(S.sub(self.hl, self.l), const(64, 1)))))]),
        ], [ev, self.l, self.hl])
        # Outcome A: not found -> no byte in [off, off + cnt) equals rb, so no match starts in [h_off, hi_clean).
        miss = st.copy()
        miss.pc += [
            S.ule(h_off, e_off), S.ule(e_off, self.hl), S.ule(self.l, S.sub(e_off, h_off)),
            S.or_(S.not_(self.w_valid), S.ult(self.w, h_off), S.ule(hi_clean, self.w),
                  S.not_(S.eq(self.hbyte(S.add(self.w, ri)), rb))),
            self.m_at(ri),
        ]
        X.call_return(miss, const(64, 0), 'c%d_pm_' % self.calls, preserved=pres)
        # Outcome B: found at hay + h_next + ri (h_off <= h_next <= e_off - l), no rb in [h_off + ri, h_next + ri).
        h_next = var('hn%d' % self.calls, 64)
        hit = st
        hit.pc += [
            S.ule(h_off, h_next),
            S.ule(self.l, e_off),
            S.ule(e_off, self.hl),
            S.ule(h_next, S.sub(e_off, self.l)),
            S.ule(self.l, self.hl),
            S.ule(h_next, S.sub(self.hl, self.l)),
            S.eq(self.hbyte(S.add(h_next, ri)), rb),
            # No match at w if h_off <= w < h_next!
            S.or_(S.not_(self.w_valid), S.ult(self.w, h_off), S.ule(h_next, self.w),
                  S.not_(S.eq(self.hbyte(S.add(self.w, ri)), rb))),
            self.m_at(ri),
        ]
        X.call_return(hit, S.add(self.hay, S.add(h_next, ri)), 'c%d_ph_' % self.calls, preserved=pres)
        prover.works[-1].append(miss)
        return False

    def _shift_byte(self, stack, shift_off, ch):
        return S.zext(S.select(stack, S.add(const(64, shift_off & S.mask(64)), S.zext(ch, 64))), 64)

    def _shift_safe(self, stack, shift_off, min_l, lim, ch, idx):
        sb = self._shift_byte(stack, shift_off, ch)
        return S.and_(
            S.ule(sb, min_l),
            S.or_(S.ule(lim, idx), S.not_(S.eq(self.nbyte(idx), ch)),
                  S.ule(sb, S.sub(S.sub(self.l, const(64, 1)), idx))),
        )

    def _cft_right_axiom(self, ms, k, d):
        """Crochemore-Perrin (1991) Theorem 2.1 (Right-Half Mismatch Shift),
        formally proved in Lean 4 (`StrCFT.cft_right` / `StrCFT.cft_u8_complete`
        in dev/proof/cft.lean, zero Mathlib, zero sorry):
        For (ms, p) = max(maximal_suffix(n, l, false), maximal_suffix(n, l, true)),
        for any k in [ms, l) and any shift d in [1, k - ms]:
          either N[k - d] == N[k],
          or there exists tc with max(ms, d) <= tc < k such that N[tc - d] != N[tc].
        """
        tc = self.tc
        ok_kd = S.and_(S.ule(ms, k), S.ult(k, self.l), S.ule(const(64, 1), d), S.ule(d, S.sub(k, ms)))
        witness = S.and_(S.ule(ms, tc), S.ule(d, tc), S.ult(tc, k),
                         S.not_(S.eq(self.nbyte(S.sub(tc, d)), self.nbyte(tc))))
        return S.or_(S.not_(ok_kd), S.eq(self.nbyte(S.sub(k, d)), self.nbyte(k)), witness)

    def _cft_left_axiom(self, ms, p_orig, periodic, d):
        """Crochemore-Perrin (1991) Theorem 2.1 & Lemma 2.3 (Left-Half Mismatch Shift),
        formally proved in Lean 4 (`StrCFT.cft_left` / `StrCFT.cft_u8_complete`
        in dev/proof/cft.lean, zero Mathlib, zero sorry):
        For (ms, p_orig) = max(maximal_suffix(n, l, false), maximal_suffix(n, l, true)):
          - If periodic (n[0..ms-1] == n[p_orig..p_orig+ms-1]): for any 1 <= d < p_orig,
            there exists tc with max(ms, d) <= tc < l such that N[tc - d] != N[tc].
          - If non-periodic: let p_non = ms if ms > l - ms else l - ms + 1;
            for any 1 <= d < p_non, there exists tc with max(ms, d) <= tc < l
            such that N[tc - d] != N[tc].
        """
        tc = self.tc
        hi = p_orig if periodic else S.ite(S.ult(S.sub(self.l, ms), ms), ms, S.add(S.sub(self.l, ms), const(64, 1)))
        ok_d = S.and_(S.ule(const(64, 1), d), S.ult(d, hi))
        witness = S.and_(S.ule(ms, tc), S.ule(d, tc), S.ult(tc, self.l),
                         S.not_(S.eq(self.nbyte(S.sub(tc, d)), self.nbyte(tc))))
        return S.or_(S.not_(ok_d), witness)

    def loop_specs(self, img, entry):
        loops = natural_loops(img, entry)
        # Classify all 7 natural loops of two_way structurally from their body instructions.
        by_role = {}
        for head, info in sorted(loops.items()):
            insns = info['insns']
            body = info['body']
            body_j = [insns[pc] for pc in sorted(body)]
            mns = [j['mnemonic'] for j in body_j]
            # 1. Shift-table loops write byte into [rsp + disp + reg] with disp >= 0x80.
            shift_stores = [j for j in body_j if j['mnemonic'] == 'mov' and j['ops'][0]['kind'] == 'Memory'
                            and j['ops'][0]['mem'].get('base') == 'rsp'
                            and j['ops'][0]['mem'].get('index') not in (None, 'none')
                            and j['ops'][0]['mem'].get('size') == 1]
            if shift_stores and len(shift_stores) >= 4:
                by_role['shift4'] = (head, info)
            elif shift_stores and len(shift_stores) == 1:
                by_role['shift1'] = (head, info)
            # 2. Prefilter rare-byte loop loads RIP-relative BYTE_RANK.
            elif any(j['mnemonic'] == 'lea' and j['ops'][1]['kind'] == 'Memory'
                     and j['ops'][1]['mem'].get('rip_rel')
                     and (j['offset'] + j['len'] + j['ops'][1]['mem']['disp']) == self.br_addr
                     for j in body_j):
                by_role['rare'] = (head, info)
            # 3. Outer two_way loop encloses grow, right, and left; grow loop is the small call-containing loop inside it.
            elif any(j['mnemonic'] == 'call' for j in body_j):
                if len(body) > 40:
                    by_role['outer'] = (head, info)
                else:
                    by_role['grow'] = (head, info)
            # 4. Right-half compare has `inc`, left-half compare has `lea -1(...)`!
            elif 'inc' in mns:
                by_role['right'] = (head, info)
            elif any(j['mnemonic'] == 'lea' and j['ops'][1]['kind'] == 'Memory' and j['ops'][1]['mem'].get('disp') == -1 for j in body_j):
                by_role['left'] = (head, info)
        need = ('shift4', 'shift1', 'rare', 'outer', 'grow', 'right', 'left')
        if not all(k in by_role for k in need):
            raise P.Failure('two_way: missing loop roles %s (found %s)' % ([k for k in need if k not in by_role], sorted(by_role)))
        self._loops = by_role
        # Extract key stack/register bindings directly from each loop's instructions.
        self._analyze_two_way(by_role)
        return {
            by_role['shift4'][0]: LoopSpec(by_role['shift4'][1]['body'], self._chk_shift4, self._hav_shift4),
            by_role['shift1'][0]: LoopSpec(by_role['shift1'][1]['body'], self._chk_shift1, self._hav_shift1),
            by_role['rare'][0]: LoopSpec(by_role['rare'][1]['body'], self._chk_rare, self._hav_rare),
            by_role['outer'][0]: LoopSpec(by_role['outer'][1]['body'], self._chk_outer, self._hav_outer),
            by_role['grow'][0]: LoopSpec(by_role['grow'][1]['body'], self._chk_grow, self._hav_grow),
            by_role['right'][0]: LoopSpec(by_role['right'][1]['body'], self._chk_right, self._hav_right),
            by_role['left'][0]: LoopSpec(by_role['left'][1]['body'], self._chk_left, self._hav_left),
        }

    def _written_gprs(self, info):
        out = set()
        insns = info['insns']
        for pc in info['body']:
            for r in insns[pc]['regs']:
                if r['access'] in ('Write', 'ReadWrite', 'CondWrite') and r['full'] in X.GPR:
                    g = X.GPR[r['full']][0]
                    if g != 'rsp':
                        out.add(g)
        return frozenset(out)

    def _analyze_two_way(self, by_role):
        # Extract registers & stack offsets cleanly from decoded instructions.
        self._tw = {}
        # shift4 & shift1: counter register is index of `movzbl (%r15, %i), ...`
        for role in ('shift4', 'shift1'):
            head, info = by_role[role]
            j_ld = next(info['insns'][pc] for pc in sorted(info['body'])
                        if info['insns'][pc]['mnemonic'] == 'movzb' and info['insns'][pc]['ops'][1]['kind'] == 'Memory')
            r_i = X.GPR[j_ld['ops'][1]['mem']['index']][0]
            self._tw[role] = (r_i, self._written_gprs(info))
        # rare loop: leaq 1(%r9), %rsi ; movzbl (%r15, %r9), %edx ; cmovl %edx, %r8d ; cmovl %r9, %r10
        head, info = by_role['rare']
        j_ld = next(info['insns'][pc] for pc in sorted(info['body'])
                    if info['insns'][pc]['mnemonic'] == 'movzb' and info['insns'][pc]['ops'][1]['kind'] == 'Memory'
                    and info['insns'][pc]['ops'][1]['mem'].get('base') not in (None, 'none'))
        r_i = X.GPR[j_ld['ops'][1]['mem']['index']][0]
        r_b = X.GPR[j_ld['ops'][0]['reg']][0]
        cmovs = [info['insns'][pc] for pc in sorted(info['body']) if info['insns'][pc]['mnemonic'] == 'cmovl']
        r_rb = next(X.GPR[j['ops'][0]['reg']][0] for j in cmovs if X.GPR[j['ops'][1]['reg']][0] == r_b)
        r_ri = next(X.GPR[j['ops'][0]['reg']][0] for j in cmovs if X.GPR[j['ops'][1]['reg']][0] == r_i)
        j_next = next(info['insns'][pc] for pc in sorted(info['body'])
                      if info['insns'][pc]['mnemonic'] == 'lea' and info['insns'][pc]['ops'][1]['mem'].get('disp') == 1)
        r_next = X.GPR[j_next['ops'][0]['reg']][0]
        j_cmp = next(info['insns'][pc] for pc in sorted(info['body'])
                     if info['insns'][pc]['mnemonic'] == 'cmp' and info['insns'][pc]['ops'][0]['size'] == 64)
        c0, c1 = X.GPR[j_cmp['ops'][0]['reg']][0], X.GPR[j_cmp['ops'][1]['reg']][0]
        r_lim = c1 if c0 == r_next else c0
        self._tw['rare'] = (r_i, r_ri, r_rb, r_lim, self._written_gprs(info))
        # outer loop: at head: movq %end, %rdx; subq %h, %rdx; cmpq %l, %rdx
        head, info = by_role['outer']
        j0 = info['insns'][head]
        j1 = info['insns'][head + j0['len']]
        r_end = X.GPR[j0['ops'][1]['reg']][0]
        r_h = X.GPR[j1['ops'][1]['reg']][0]
        # Stack slots written in outer loop (all 8B movq reg, disp(%rsp)):
        outer_slots = set()
        for pc in info['body']:
            ji = info['insns'][pc]
            if ji['mnemonic'] == 'mov' and ji['ops'][0]['kind'] == 'Memory' and ji['ops'][0]['mem'].get('base') == 'rsp' \
                    and ji['ops'][0]['mem'].get('index') in (None, 'none'):
                outer_slots.add(ji['ops'][0]['mem'].get('disp', 0))
        # Identify mem slot (loaded in left loop head `movq disp(%rsp), %rax`), pre_on slot (first stack load after outer head `movq disp(%rsp), %rax; testl %eax, %eax`),
        # and grow reg (tested in grow loop head `testl %ebp, %ebp`).
        lhead, linfo = by_role['left']
        mem_disp = linfo['insns'][lhead]['ops'][1]['mem'].get('disp', 0)
        ghead, ginfo = by_role['grow']
        r_grow = X.GPR[ginfo['insns'][ghead]['ops'][0]['reg']][0]
        # pre_on slot: loaded right after jae target of outer head (+0x356 -> +0x360)
        j_jae = info['insns'][head + j0['len'] + j1['len'] + info['insns'][head + j0['len'] + j1['len']]['len']]
        after_jae = j_jae['branch_target']
        j_es = info['insns'][after_jae]
        if not (j_es['mnemonic'] == 'mov' and j_es['ops'][0]['kind'] == 'Memory'
                and j_es['ops'][0]['mem'].get('base') == 'rsp'):
            raise P.Failure('two_way: could not locate end_save_disp at %#x' % after_jae)
        end_save_disp = j_es['ops'][0]['mem'].get('disp', 0)
        # scan forward for `movq disp(%rsp), %r; testl`
        pc = after_jae
        pre_disp = None
        for _ in range(10):
            ji = info['insns'][pc]
            if ji['mnemonic'] == 'mov' and ji['ops'][1]['kind'] == 'Memory' and ji['ops'][1]['mem'].get('base') == 'rsp':
                nxt = info['insns'][pc + ji['len']]
                if nxt['mnemonic'] == 'test':
                    pre_disp = ji['ops'][1]['mem'].get('disp', 0)
                    break
            pc += ji['len']
        # grow end slot: loaded as rdi before call memchr inside grow loop
        grow_end_disp = None
        for pc in sorted(ginfo['body']):
            ji = ginfo['insns'][pc]
            if ji['mnemonic'] == 'mov' and ji['ops'][0]['kind'] == 'Register' and ji['ops'][0]['reg'] == 'rdi' \
                    and ji['ops'][1]['kind'] == 'Memory' and ji['ops'][1]['mem'].get('base') == 'rsp':
                grow_end_disp = ji['ops'][1]['mem'].get('disp', 0)
                break
        # right loop: movzbl (%h, %k), %tmp; cmpb (%n, %k), %tmp; jne; incq %k; cmpq %l, %k; setb %r8b; jb
        rhead, rinfo = by_role['right']
        rj0 = rinfo['insns'][rhead]
        r_rk = X.GPR[rj0['ops'][1]['mem']['index']][0]
        r_rflag = next(X.GPR[rinfo['insns'][pc]['ops'][0]['reg']][0] for pc in rinfo['body'] if rinfo['insns'][pc]['mnemonic'] == 'setb')
        # left loop: movq mem(%rsp), %rax; cmpq %rax, %k; jbe; leaq -1(%k), %rdi; ...
        lj1 = linfo['insns'][lhead + linfo['insns'][lhead]['len']]
        r_lk = X.GPR[lj1['ops'][0]['reg']][0]
        # Extract r_ms (used in `movq %r_ms, %r_lk` before left loop), p_disp and mem0_disp (loaded on left mismatch).
        r_ms = p_disp = mem0_disp = None
        for pc in sorted(info['body']):
            ji = info['insns'][pc]
            if ji['mnemonic'] == 'mov' and ji['ops'][0]['kind'] == 'Register' and ji['ops'][1]['kind'] == 'Register' \
                    and X.GPR[ji['ops'][0]['reg']][0] == r_lk:
                r_ms = X.GPR[ji['ops'][1]['reg']][0]
            if ji['mnemonic'] == 'lea' and ji['ops'][0]['kind'] == 'Register' and X.GPR[ji['ops'][0]['reg']][0] == r_h \
                    and ji['ops'][1]['kind'] == 'Memory' and ji['ops'][1]['mem'].get('base') == r_h \
                    and ji['ops'][1]['mem'].get('disp', 0) == 0:
                idx = ji['ops'][1]['mem'].get('index')
                if idx not in (None, 'none'):
                    prev_pcs = [p for p in sorted(info['body']) if p < pc]
                    nxt = info['insns'].get(pc + ji['len'])
                    if prev_pcs:
                        jp = info['insns'][prev_pcs[-1]]
                        if jp['mnemonic'] == 'mov' and jp['ops'][1]['kind'] == 'Memory' \
                                and jp['ops'][1]['mem'].get('base') == 'rsp' \
                                and jp['ops'][0]['kind'] == 'Register' and X.GPR[jp['ops'][0]['reg']][0] == X.GPR[idx][0]:
                            if nxt and nxt['mnemonic'] == 'mov' and nxt['ops'][1]['kind'] == 'Memory' \
                                    and nxt['ops'][1]['mem'].get('base') == 'rsp':
                                p_disp = jp['ops'][1]['mem'].get('disp', 0)
                                mem0_disp = nxt['ops'][1]['mem'].get('disp', 0)
        if None in (r_ms, p_disp, mem0_disp):
            raise P.Failure('two_way: could not locate r_ms/p_disp/mem0_disp (%r, %r, %r)' % (r_ms, p_disp, mem0_disp))
        # All GPRs modified in outer (including caller-saved clobbered by calls!).
        outer_written = set(self._written_gprs(info)) | set(P.CALLER_GPRS) | {r_h, r_end, r_grow}
        grow_written = set(self._written_gprs(ginfo)) | set(P.CALLER_GPRS) | {r_grow}
        self._tw['outer'] = (r_h, r_end, r_grow, mem_disp, pre_disp, sorted(outer_slots), frozenset(outer_written))
        self._tw['end_save_disp'] = end_save_disp
        self._tw['outer_const'] = (r_ms, p_disp, mem0_disp)
        self._tw['grow'] = (r_grow, grow_end_disp, frozenset(grow_written))
        self._tw['right'] = (r_rk, r_rflag, self._written_gprs(rinfo))
        self._tw['left'] = (r_lk, self._written_gprs(linfo))

    # --- Loop 1 & 2: shift[256] construction ---

    def _chk_shift(self, role, step, prover, st, hit, back):
        r_i, _ = self._tw[role]
        i = st.gpr[r_i]
        shift_off, min_l = st.tw_shift_off, st.tw_min_l
        stack = st.regions[-1][1]
        tag = '%s_%s' % (role, 'step' if back else 'base')
        bound = S.ult(S.add(i, const(64, step - 1)), self.l) if step > 1 else S.ult(i, self.l)
        obs = [
            ('%s: i within l' % tag, [S.not_(S.and_(S.ule(i, S.add(i, const(64, step - 1))), bound))]),
        ]
        if not back:
            obs.append(('%s: ShiftSafe(i)' % tag, [S.not_(self._shift_safe(stack, shift_off, min_l, i, self.qc, self.qi))]))
            prover.prove(st, obs, self.show() + [i, self.qc, self.qi])
            return None
        gi = hit['g'].gpr[r_i]
        gstack = hit['g'].regions[-1][1]
        st_ih = st.copy()
        st_ih.pc = st.pc + [self._shift_safe(gstack, shift_off, min_l, gi, self.qc, self.qi)]
        obs.append(('%s: ShiftSafe(i)' % tag, [S.not_(self._shift_safe(stack, shift_off, min_l, i, self.qc, self.qi))]))
        prover.prove(st_ih, obs, self.show() + [i, self.qc, self.qi])
        return None

    def _hav_shift(self, role, step, prover, st, ctx):
        r_i, written = self._tw[role]
        shift_off, min_l = st.tw_shift_off, st.tw_min_l
        g = st.copy()
        pfx = '%s_%d_' % (role, prover.loops)
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        g.flags = {}
        lo, hi = shift_off, shift_off + 256
        rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
        g.regions[-1] = (X.RSP0, copy_stack_frame(st.regions[-1][1], rsp_off, lo, hi, pfx))
        gi = g.gpr[r_i]
        bound = S.ult(S.add(gi, const(64, step - 1)), self.l) if step > 1 else S.ult(gi, self.l)
        g.pc = list(st.pc) + [
            S.ule(gi, S.add(gi, const(64, step - 1))),
            bound,
        ]
        # Track the generalized shift stack & index so post-loop / next loop can instantiate ShiftSafe!
        g.tw_shift_inv = (g.regions[-1][1], gi)
        frame = {'gprs': written, 'vecs': frozenset(), 'ks': frozenset(), 'regions': {len(g.regions) - 1: (lo, hi)}}
        return g, frame

    def _chk_shift4(self, prover, st, hit, back):
        return self._chk_shift('shift4', 4, prover, st, hit, back)

    def _hav_shift4(self, prover, st, ctx):
        return self._hav_shift('shift4', 4, prover, st, ctx)

    def _chk_shift1(self, prover, st, hit, back):
        # On entry to shift1, we may come from shift4 exit (where st.tw_shift_inv has pre-exit ShiftSafe).
        if not back and hasattr(st, 'tw_shift_inv'):
            gstack, gi = st.tw_shift_inv
            st2 = st.copy()
            st2.pc = st.pc + [self._shift_safe(gstack, st.tw_shift_off, st.tw_min_l, gi, self.qc, self.qi)]
            return self._chk_shift('shift1', 1, prover, st2, hit, back)
        return self._chk_shift('shift1', 1, prover, st, hit, back)

    def _hav_shift1(self, prover, st, ctx):
        return self._hav_shift('shift1', 1, prover, st, ctx)

    # --- Loop 3: rare byte scan for prefilter ---

    def _chk_rare(self, prover, st, hit, back):
        r_i, r_ri, r_rb, r_lim, _ = self._tw['rare']
        i, ri, rb, lim = st.gpr[r_i], st.gpr[r_ri], S.extract(st.gpr[r_rb], 7, 0), st.gpr[r_lim]
        tag = 'rare_%s' % ('step' if back else 'base')
        obs = [
            ('%s: 1 <= i < lim <= l' % tag, [S.not_(S.and_(S.ule(const(64, 1), i), S.ult(i, lim), S.ule(lim, self.l)))]),
            ('%s: ri < l' % tag, [S.not_(S.ult(ri, self.l))]),
            ('%s: rb == N[ri]' % tag, [S.not_(S.eq(rb, self.nbyte(ri)))]),
        ]
        prover.prove(st, obs, self.show() + [i, ri, lim])
        return None

    def _hav_rare(self, prover, st, ctx):
        r_i, r_ri, r_rb, r_lim, written = self._tw['rare']
        g = st.copy()
        pfx = 'rare%d_' % prover.loops
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        g.flags = {}
        i, ri, rb, lim = g.gpr[r_i], g.gpr[r_ri], S.extract(g.gpr[r_rb], 7, 0), g.gpr[r_lim]
        g.pc = list(st.pc) + [
            S.ule(const(64, 1), i), S.ult(i, lim), S.ule(lim, self.l),
            S.ult(ri, self.l), S.eq(rb, self.nbyte(ri)),
        ]
        frame = {'gprs': written, 'vecs': frozenset(), 'ks': frozenset(), 'regions': {}}
        return g, frame

    # --- Loop 4: Outer two_way loop ---

    def _slot_off(self, st, disp):
        return S.add(X.offset_from(st.gpr['rsp'], X.RSP0), const(64, disp))

    def _hoff(self, ptr):
        o = X.offset_from(ptr, self.hay)
        return o if o is not None else S.sub(ptr, self.hay)

    def _outer_state(self, st):
        r_h, r_end, r_grow, mem_disp, pre_disp, _, _ = self._tw['outer']
        stack = st.regions[-1][1]
        h = st.gpr[r_h]
        end = st.gpr[r_end]
        grow = S.extract(st.gpr[r_grow], 31, 0)
        mem = read_u64(stack, self._slot_off(st, mem_disp))
        pre_on = S.extract(read_u64(stack, self._slot_off(st, pre_disp)), 31, 0)
        return h, end, grow, mem, pre_on

    def _outer_basic_inv(self, st, h, end, grow, mem, pre_on):
        p_orig = st.tw_p_orig
        h_off = self._hoff(h)
        e_off = self._hoff(end)
        mem_ok = S.is_zero(mem) if not st.tw_periodic else S.or_(S.is_zero(mem), S.eq(mem, S.sub(self.l, p_orig)))
        return [
            ('0 <= h_off <= end_off <= hl', S.and_(S.ule(h_off, e_off), S.ule(e_off, self.hl))),
            ('grow in {0, 1}', S.or_(S.is_zero(grow), S.eq(grow, const(32, 1)))),
            ('grow == 0 => end == hay + hl', S.or_(S.not_(S.is_zero(grow)), S.eq(e_off, self.hl))),
            ('grow == 1 => grow_in == 1', S.or_(S.is_zero(grow), S.eq(self.grow_in, const(64, 1)))),
            ('mem valid', mem_ok),
        ]

    def _chk_outer(self, prover, st, hit, back):
        h, end, grow, mem, pre_on = self._outer_state(st)
        h_off = self._hoff(h)
        ms, p_orig = st.tw_ms, st.tw_p_orig
        tag = 'outer_%s' % ('step' if back else 'base')
        obs = [('%s: %s' % (tag, nm), [S.not_(c)]) for nm, c in self._outer_basic_inv(st, h, end, grow, mem, pre_on)]
        if not back:
            # Verify ms, p_slot, mem0_slot, plus ShiftSafe(l) from shift1/shift4 before outer loop!
            stack = st.regions[-1][1]
            r_ms, p_disp, mem0_disp = self._tw['outer_const']
            exp_p = p_orig if st.tw_periodic else S.ite(S.ult(S.sub(self.l, ms), ms), ms, S.add(S.sub(self.l, ms), const(64, 1)))
            exp_mem0 = S.sub(self.l, p_orig) if st.tw_periodic else const(64, 0)
            obs += [
                ('base: r_ms == ms', [S.not_(S.eq(st.gpr[r_ms], ms))]),
                ('base: p_slot matches period', [S.not_(S.eq(read_u64(stack, self._slot_off(st, p_disp)), exp_p))]),
                ('base: mem0_slot matches mem0', [S.not_(S.eq(read_u64(stack, self._slot_off(st, mem0_disp)), exp_mem0))]),
            ]
            # Find ShiftSafe(l) at (qc, qi) from previous shift loop exit.
            st_chk = st.copy()
            if hasattr(st, 'tw_shift_inv'):
                gstack, gi = st.tw_shift_inv
                st_chk.pc = st.pc + [self._shift_safe(gstack, st.tw_shift_off, st.tw_min_l, gi, self.qc, self.qi)]
            obs.append(('base: ShiftSafe(l) before outer loop',
                        [S.not_(self._shift_safe(stack, st.tw_shift_off, st.tw_min_l, self.l, self.qc, self.qi))]))
            obs.append(('base: completeness h - hay <= w', [self.w_valid, S.ult(self.w, h_off)]))
            obs.append(('base: mem prefix matches', [S.ult(self.qj, mem), S.not_(S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]))
            prover.prove(st_chk, obs, self.show() + [h_off, mem])
            return None
        # Back-edge of outer loop: classify which of the 3 shifts brought us back:
        #   (A) bad-character shift: not hasattr(st, 'tw_right_k')
        #   (B) right-half mismatch: hasattr(st, 'tw_right_k') and not hasattr(st, 'tw_left_k')  (uses CFT-1)
        #   (C) left-half mismatch:  hasattr(st, 'tw_left_k')                                    (uses CFT-2a/2b)
        h_mid = getattr(st, 'tw_h_mid', None)
        if h_mid is None:
            hay_loads = [a for a, nb, _, _ in st.loads if nb == 1 and X.offset_from(a, self.hay) is not None]
            if hay_loads:
                h_mid = S.sub(hay_loads[-1], S.sub(self.l, const(64, 1)))
        # Prove basic pointer/register invariants cleanly (only adding shift[c_last] <= min_l on bad-char shift).
        st_basic = st.copy()
        if h_mid is not None and not hasattr(st, 'tw_right_k'):
            hm_off0 = self._hoff(h_mid)
            c_last0 = self.hbyte(S.add(hm_off0, S.sub(self.l, const(64, 1))))
            st_basic.pc = st.pc + [S.ule(self._shift_byte(st.regions[-1][1], st.tw_shift_off, c_last0), st.tw_min_l)]
        prover.prove(st_basic, obs, self.show() + [h_off, mem])
        st_ih = st.copy()
        extra = []
        gh_off = self._hoff(hit['g'].tw_h_entry)
        extra.append(S.or_(S.not_(self.w_valid), S.ule(gh_off, self.w)))
        if h_mid is not None:
            hm_off = self._hoff(h_mid)
            d_w = S.sub(self.w, hm_off)
            if not hasattr(st, 'tw_right_k'):
                # (A) Bad-character shift: h' = h_mid + shift[H[h_mid + l - 1]], mem' = 0.
                c_last = self.hbyte(S.add(hm_off, S.sub(self.l, const(64, 1))))
                j_bc = S.sub(S.sub(self.l, const(64, 1)), d_w)
                extra.append(self._shift_safe(st.regions[-1][1], st.tw_shift_off, st.tw_min_l, self.l, c_last, j_bc))
                extra.append(self.m_at(j_bc))
            elif not hasattr(st, 'tw_left_k'):
                # (B) Right-half mismatch at rk: h' = h_mid + (rk - ms + 1), mem' = 0.
                rk = st.tw_right_k
                tc = self.tc
                # Sound Modus Ponens cut: prove hm_off <= w and h_off == hm_off + (rk - ms) + 1 on st_ih,
                # then derive d_w <= rk - ms purely in QF_BV (no arrays -> 0.2s instead of 35s).
                h_rhs = S.add(hm_off, S.add(S.sub(rk, ms), const(64, 1)))
                arith_pre = [
                    S.ule(ms, rk), S.ult(rk, self.l), S.ule(self.l, self.hl),
                    S.ule(hm_off, S.sub(self.hl, self.l)), S.ult(self.hl, const(64, P.USER_HI - P.USER_LO)),
                ]
                prover.prove(st_ih, [
                    ('step: right-shift hm_off <= w', extra + [self.w_valid, S.ult(self.w, hm_off)]),
                    ('step: right-shift h_off == hm_off + (rk - ms) + 1', [S.not_(S.eq(h_off, h_rhs))]),
                    ('step: right-shift arith premises', [S.not_(S.and_(*arith_pre))]),
                ], self.show() + [h_off, hm_off, rk, ms])
                st_arith = st.copy()
                st_arith.pc = arith_pre + [S.ule(hm_off, self.w), S.ult(self.w, h_rhs)]
                prover.prove(st_arith, [
                    ('step: right-shift bound d_w <= rk - ms', [S.not_(S.ule(d_w, S.sub(rk, ms)))]),
                ], self.show() + [h_off, hm_off, rk, ms])
                extra.append(S.or_(S.not_(self.w_valid), S.ule(hm_off, self.w)))
                extra.append(S.or_(S.not_(S.and_(self.w_valid, S.ult(self.w, h_off))), S.ule(d_w, S.sub(rk, ms))))
                extra.append(S.or_(S.not_(S.and_(S.ule(ms, tc), S.ult(tc, rk))),
                                   S.eq(self.hbyte(S.add(hm_off, tc)), self.nbyte(tc))))
                extra.append(self.m_at(rk))
                extra.append(self.m_at(S.sub(rk, d_w)))
                extra.append(self.m_at(S.sub(tc, d_w)))
                extra.append(self._cft_right_axiom(ms, rk, d_w))
            else:
                # (C) Left-half mismatch at lk - 1: h' = h_mid + p, mem' = mem0.
                tc = self.tc
                p_cur = S.sub(h_off, hm_off)
                prover.prove(st_ih, [
                    ('step: left-shift bound d_w < p',
                     extra + [self.w_valid, S.ult(self.w, h_off), S.not_(S.ult(d_w, p_cur))]),
                ], self.show() + [h_off, hm_off, p_cur])
                extra.append(S.or_(S.not_(S.and_(self.w_valid, S.ult(self.w, h_off))), S.ult(d_w, p_cur)))
                extra.append(S.or_(S.not_(S.and_(S.ule(ms, tc), S.ult(tc, self.l))),
                                   S.eq(self.hbyte(S.add(hm_off, tc)), self.nbyte(tc))))
                extra.append(self.m_at(S.sub(tc, d_w)))
                extra.append(self.m_at(S.sub(st.tw_left_k, const(64, 1))))
                extra.append(self._cft_left_axiom(ms, p_orig, st.tw_periodic, d_w))
                if st.tw_periodic:
                    extra.append(S.or_(S.not_(S.and_(S.ule(ms, S.add(self.qj, p_orig)), S.ult(S.add(self.qj, p_orig), self.l))),
                                       S.eq(self.hbyte(S.add(hm_off, S.add(self.qj, p_orig))), self.nbyte(S.add(self.qj, p_orig)))))
                    extra.append(S.or_(S.not_(S.ult(S.add(self.qj, p_orig), self.l)),
                                       S.eq(self.nbyte(self.qj), self.nbyte(S.add(self.qj, p_orig)))))
        st_ih.pc = st.pc + extra
        step_obs = [
            ('step: completeness h - hay <= w', [self.w_valid, S.ult(self.w, h_off)]),
            ('step: mem prefix matches', [S.ult(self.qj, mem), S.not_(S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]),
        ]
        prover.prove(st_ih, step_obs, self.show() + [h_off, mem])
        return None

    def _hav_outer(self, prover, st, ctx):
        seen = getattr(self, '_outer_done', None)
        if seen is None:
            seen = self._outer_done = set()
        if st.tw_periodic in seen:
            return None, None
        seen.add(st.tw_periodic)
        r_h, r_end, r_grow, mem_disp, pre_disp, outer_slots, written = self._tw['outer']
        rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
        # Capture ri and rb from stack (stored right before outer loop) for c_memchr!
        # Find ri and rb by reading 0x48(%rsp) and 0x60(%rsp) (or from rare loop's stack stores).
        # Discover ri_disp and rb_disp directly from the call site of prefilter memchr in outer loop!
        ri_disp = rb_disp = None
        oinfo = self._loops['outer'][1]
        gbody = self._loops['grow'][1]['body']
        for pc in sorted(oinfo['body'] - gbody):
            ji = oinfo['insns'][pc]
            if ji['mnemonic'] == 'call':
                # Walk back up to 6 insns to find `movq ri(%rsp), %rax` and `movq rb(%rsp), %rsi`.
                prev_pcs = [p for p in sorted(oinfo['body']) if pc - 32 <= p < pc]
                for p2 in prev_pcs:
                    j2 = oinfo['insns'][p2]
                    if j2['mnemonic'] == 'mov' and j2['ops'][1]['kind'] == 'Memory' and j2['ops'][1]['mem'].get('base') == 'rsp':
                        if j2['ops'][0]['reg'] == 'rsi':
                            rb_disp = j2['ops'][1]['mem'].get('disp', 0)
                        elif j2['ops'][0]['reg'] == 'rax':
                            ri_disp = j2['ops'][1]['mem'].get('disp', 0)
        if ri_disp is None or rb_disp is None:
            raise P.Failure('two_way: could not locate ri/rb stack slots')
        stack0 = st.regions[-1][1]
        ri_val = read_u64(stack0, self._slot_off(st, ri_disp))
        rb_val = S.extract(read_u64(stack0, self._slot_off(st, rb_disp)), 7, 0)
        # Merge contiguous 8B outer_slots + call return-address slot [rsp_off - 8, rsp_off) into allowed ranges.
        ranges = [(rsp_off - 8, rsp_off)]
        for d in outer_slots:
            lo, hi = rsp_off + d, rsp_off + d + 8
            if ranges and ranges[-1][1] == lo:
                ranges[-1] = (ranges[-1][0], hi)
            else:
                ranges.append((lo, hi))
        g = st.copy()
        pfx = 'out%d_' % prover.loops
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        # Keep h and end structurally anchored to self.hay so region_of() and offset_from() resolve hay loads.
        g.gpr[r_h] = S.add(self.hay, var(pfx + 'hoff', 64))
        g.gpr[r_end] = S.add(self.hay, var(pfx + 'eoff', 64))
        g.flags = {}
        # Fresh clean stack with shift[256] as a clean uninterpreted array (ShiftSafe(l) already proved at base!)
        # and only live frame slots copied + mutable outer slots havoced.
        # Also scalarize read-only (r_ms, p_slot, mem0_slot) with fresh 64-bit vars (validated at outer_base!)
        # so the outer loop body never bit-blasts nested maximal_suffix ITEs.
        r_ms, p_disp, mem0_disp = self._tw['outer_const']
        ms_v = var(pfx + 'ms', 64)
        po_v = var(pfx + 'po', 64)
        p_v = po_v if st.tw_periodic else var(pfx + 'p', 64)
        mem0_v = S.sub(self.l, po_v) if st.tw_periodic else const(64, 0)
        g.gpr[r_ms] = ms_v
        g.tw_ms = ms_v
        g.tw_p_orig = po_v
        clean_stk = copy_stack_frame(stack0, rsp_off, st.tw_shift_off, st.tw_shift_off + 256, pfx)
        clean_stk = write_u64(clean_stk, self._slot_off(g, p_disp), p_v)
        clean_stk = write_u64(clean_stk, self._slot_off(g, mem0_disp), mem0_v)
        g.regions[-1] = (X.RSP0, havoc_stack_slots(clean_stk, rsp_off, outer_slots, pfx))
        h, end, grow, mem, pre_on = self._outer_state(g)
        g.tw_h_entry = h
        g.tw_mem_entry = mem
        g.tw_ri = ri_val
        g.tw_rb = rb_val
        # Clean minimal outer pc: drop dead pre-loop shift/rare branch conditions (strictly sound weakening!).
        g.pc = [
            S.ult(ms_v, self.l), S.ule(const(64, 1), po_v),
            S.ule(ms_v, S.add(ms_v, po_v)), S.ule(S.add(ms_v, po_v), self.l),
            S.ule(ms_v, po_v) if st.tw_periodic else S.ult(const(64, 0), ms_v),
            S.ult(ri_val, self.l), S.eq(rb_val, self.nbyte(ri_val)),
        ] + [c for _, c in self._outer_basic_inv(g, h, end, grow, mem, pre_on)]
        if not st.tw_periodic:
            # p_v = select(ms_v > l - ms_v, ms_v, l - ms_v + 1), which satisfies 1 <= p_v <= max(ms_v, l - ms_v) + 1.
            g.pc.append(S.eq(p_v, S.ite(S.ult(S.sub(self.l, ms_v), ms_v), ms_v, S.add(S.sub(self.l, ms_v), const(64, 1)))))
        frame = {'gprs': written, 'vecs': 'all', 'ks': 'all', 'regions': {len(g.regions) - 1: tuple(ranges)}}
        return g, frame

    # --- Loop 5: grow loop (while end - h < l) ---

    def _chk_grow(self, prover, st, hit, back):
        r_h = self._tw['outer'][0]
        r_grow, end_disp, _ = self._tw['grow']
        h = st.gpr[r_h]
        end = read_u64(st.regions[-1][1], self._slot_off(st, end_disp))
        grow = S.extract(st.gpr[r_grow], 31, 0)
        tag = 'grow_%s' % ('step' if back else 'base')
        h_off = self._hoff(h)
        e_off = self._hoff(end)
        obs = [
            ('%s: 0 <= h_off <= end_off <= hl' % tag, [S.not_(S.and_(S.ule(h_off, e_off), S.ule(e_off, self.hl)))]),
            ('%s: end - h < l' % tag, [S.not_(S.ult(S.sub(e_off, h_off), self.l))]),
            ('%s: grow in {0, 1}' % tag, [S.not_(S.or_(S.is_zero(grow), S.eq(grow, const(32, 1))))]),
            ('%s: grow == 0 => end == hay + hl' % tag, [S.not_(S.or_(S.not_(S.is_zero(grow)), S.eq(e_off, self.hl)))]),
            ('%s: grow == 1 => grow_in == 1' % tag, [S.not_(S.or_(S.is_zero(grow), S.eq(self.grow_in, const(64, 1))))]),
        ]
        prover.prove(st, obs, self.show() + [h, end, grow])
        return None

    def _hav_grow(self, prover, st, ctx):
        r_h = self._tw['outer'][0]
        r_grow, end_disp, written = self._tw['grow']
        rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
        lo, hi = rsp_off + end_disp, rsp_off + end_disp + 8
        g = st.copy()
        pfx = 'grw%d_' % prover.loops
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        g.flags = {}
        e_off = var(pfx + 'eoff', 64)
        end_v = S.add(self.hay, e_off)
        g.regions[-1] = (X.RSP0, write_u64(st.regions[-1][1], self._slot_off(g, end_disp), end_v))
        h = g.gpr[r_h]
        h_off = self._hoff(h)
        grow = S.extract(g.gpr[r_grow], 31, 0)
        g.pc = list(st.pc) + [
            S.ule(h_off, e_off), S.ule(e_off, self.hl),
            S.ult(S.sub(e_off, h_off), self.l),
            S.or_(S.is_zero(grow), S.eq(grow, const(32, 1))),
            S.or_(S.not_(S.is_zero(grow)), S.eq(e_off, self.hl)),
            S.or_(S.is_zero(grow), S.eq(self.grow_in, const(64, 1))),
        ]
        frame = {'gprs': written, 'vecs': 'all', 'ks': 'all', 'regions': {len(g.regions) - 1: ((rsp_off - 8, rsp_off), (lo, hi))}}
        return g, frame

    # --- Loop 6: right-half compare (while k < l and n[k] == h[k]) ---

    def _chk_right(self, prover, st, hit, back):
        r_h, _, _, mem_disp, _, _, _ = self._tw['outer']
        r_rk, r_rflag, _ = self._tw['right']
        h, k, fl = st.gpr[r_h], st.gpr[r_rk], S.extract(st.gpr[r_rflag], 7, 0)
        mem = read_u64(st.regions[-1][1], self._slot_off(st, mem_disp))
        ms = st.tw_ms
        h_off = self._hoff(h)
        tag = 'right_%s' % ('step' if back else 'base')
        obs = [
            ('%s: ms <= k < l' % tag, [S.not_(S.and_(S.ule(ms, k), S.ult(k, self.l)))]),
            ('%s: mem <= k' % tag, [S.not_(S.ule(mem, k))]),
            ('%s: flag == 1' % tag, [S.not_(S.eq(fl, const(8, 1)))]),
        ]
        if not back:
            # Sound cut through saved end_off so Bitwuzla never bit-blasts `l | 4095` inside `h_off + l <= hl`.
            end_ptr = read_u64(st.regions[-1][1], self._slot_off(st, self._tw['end_save_disp']))
            e_off = self._hoff(end_ptr)
            obs += [
                ('right_base: 0 <= h_off <= e_off <= hl', [S.not_(S.and_(S.ule(h_off, e_off), S.ule(e_off, self.hl)))]),
                ('right_base: l <= e_off - h_off', [S.not_(S.ule(self.l, S.sub(e_off, h_off)))]),
            ]
            ev = var('rbe_%d' % prover.loops, 64)
            st_cut = st.copy()
            st_cut.pc = [S.ule(h_off, ev), S.ule(ev, self.hl), S.ule(self.l, S.sub(ev, h_off))]
            prover.prove(st_cut, [('right_base: h + l <= hay + hl', [S.not_(S.ule(S.add(h_off, self.l), self.hl))])],
                         [h_off, ev, self.l, self.hl])
            # On entry: k = max(ms, mem). For qj in [ms, k), qj < mem => H[h_off + qj] == N[qj] from outer mem IH!
            st_ih = st.copy()
            # Outer mem IH holds for st.tw_h_entry (note if prefilter ran, mem was 0, so mem > 0 => h == tw_h_entry!).
            st_ih.pc = st.pc + [S.or_(S.not_(S.ult(self.qj, mem)),
                                      S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]
            obs.append(('base: H[h + ms..k) == N[ms..k)',
                        [S.ule(ms, self.qj), S.ult(self.qj, k),
                         S.not_(S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]))
            prover.prove(st_ih, obs, self.show() + [h_off, k, ms, mem])
            return None
        obs.append(('%s: h + l <= hay + hl' % tag, [S.not_(S.ule(S.add(h_off, self.l), self.hl))]))
        gk = hit['g'].gpr[r_rk]
        st_ih = st.copy()
        st_ih.pc = st.pc + [S.or_(S.not_(S.and_(S.ule(ms, self.qj), S.ult(self.qj, gk))),
                                  S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]
        obs.append(('step: H[h + ms..k) == N[ms..k)',
                    [S.ule(ms, self.qj), S.ult(self.qj, k),
                     S.not_(S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]))
        prover.prove(st_ih, obs, self.show() + [h_off, k, ms, mem])
        return None

    def _hav_right(self, prover, st, ctx):
        r_h, _, _, mem_disp, _, _, _ = self._tw['outer']
        r_rk, r_rflag, written = self._tw['right']
        g = st.copy()
        pfx = 'rhs%d_' % prover.loops
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        g.flags = {}
        h, k, fl = g.gpr[r_h], g.gpr[r_rk], S.extract(g.gpr[r_rflag], 7, 0)
        h_off = self._hoff(h)
        mem = read_u64(g.regions[-1][1], self._slot_off(g, mem_disp))
        ms = g.tw_ms
        g.tw_h_mid = h
        g.tw_right_k = k
        g.pc = list(st.pc) + [
            S.ule(ms, k), S.ult(k, self.l), S.ule(mem, k),
            S.eq(fl, const(8, 1)),
            S.ule(self.l, self.hl), S.ule(h_off, S.sub(self.hl, self.l)),
        ]
        frame = {'gprs': written, 'vecs': frozenset(), 'ks': frozenset(), 'regions': {}}
        return g, frame

    # --- Loop 7: left-half compare (while k > mem and n[k - 1] == h[k - 1]) ---

    def _chk_left(self, prover, st, hit, back):
        r_h, _, _, mem_disp, _, _, _ = self._tw['outer']
        r_lk, _ = self._tw['left']
        h, k = st.gpr[r_h], st.gpr[r_lk]
        mem = read_u64(st.regions[-1][1], self._slot_off(st, mem_disp))
        ms = st.tw_ms
        h_off = self._hoff(h)
        tag = 'left_%s' % ('step' if back else 'base')
        obs = [
            ('%s: k <= ms' % tag, [S.not_(S.ule(k, ms))]),
            ('%s: k < ms => mem <= k' % tag, [S.ult(k, ms), S.ult(k, mem)]),
            ('%s: h + l <= hay + hl' % tag, [S.not_(S.ule(S.add(h_off, self.l), self.hl))]),
        ]
        if not back:
            # Base case: k == ms, [k, ms) empty!
            obs.append(('base: H[h + k..ms) == N[k..ms)',
                        [S.ule(k, self.qj), S.ult(self.qj, ms),
                         S.not_(S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]))
            prover.prove(st, obs, self.show() + [h_off, k, ms, mem])
            return None
        gk = hit['g'].gpr[r_lk]
        st_ih = st.copy()
        st_ih.pc = st.pc + [S.or_(S.not_(S.and_(S.ule(gk, self.qj), S.ult(self.qj, ms))),
                                  S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]
        obs.append(('step: H[h + k..ms) == N[k..ms)',
                    [S.ule(k, self.qj), S.ult(self.qj, ms),
                     S.not_(S.eq(self.hbyte(S.add(h_off, self.qj)), self.nbyte(self.qj)))]))
        prover.prove(st_ih, obs, self.show() + [h_off, k, ms, mem])
        return None

    def _hav_left(self, prover, st, ctx):
        r_h, _, _, mem_disp, _, _, _ = self._tw['outer']
        r_lk, written = self._tw['left']
        g = st.copy()
        pfx = 'lhs%d_' % prover.loops
        for r in sorted(written):
            g.gpr[r] = var(pfx + r, 64)
        g.flags = {}
        h, k = g.gpr[r_h], g.gpr[r_lk]
        h_off = self._hoff(h)
        mem = read_u64(g.regions[-1][1], self._slot_off(g, mem_disp))
        ms = g.tw_ms
        g.tw_h_mid = h
        # If right loop did not execute (when mem >= l, impossible, or when right loop exited with k == l),
        # right half [ms, l) is completely matched!
        g.tw_right_k = self.l
        g.tw_left_k = k
        g.pc = list(st.pc) + [
            S.ule(k, ms),
            S.or_(S.not_(S.ult(k, ms)), S.ule(mem, k)),
            S.ule(self.l, self.hl), S.ule(h_off, S.sub(self.hl, self.l)),
        ]
        frame = {'gprs': written, 'vecs': frozenset(), 'ks': frozenset(), 'regions': {}}
        return g, frame

    def obligations(self, st):
        rax = st.gpr['rax']
        found = S.not_(S.is_zero(rax))
        pos = S.sub(rax, self.hay)
        sj = self.sj
        # Instantiate outer completeness IH + right/left/mem invariants at free sj!
        extra = []
        if hasattr(st, 'tw_h_entry'):
            gh_off = self._hoff(st.tw_h_entry)
            extra.append(S.or_(S.not_(self.w_valid), S.ule(gh_off, self.w)))
        if hasattr(st, 'tw_left_k'):
            hm_off = self._hoff(st.tw_h_mid)
            # Note: at retq the epilogue has already restored rsp, so read the saved outer-loop mem value.
            mem = st.tw_mem_entry
            ms = st.tw_ms
            lk = st.tw_left_k
            # mem invariant: sj < mem => H[hm_off + sj] == N[sj]
            extra.append(S.or_(S.not_(S.ult(sj, mem)), S.eq(self.hbyte(S.add(hm_off, sj)), self.nbyte(sj))))
            # left loop invariant: lk <= sj < ms => H[hm_off + sj] == N[sj]
            extra.append(S.or_(S.not_(S.and_(S.ule(lk, sj), S.ult(sj, ms))), S.eq(self.hbyte(S.add(hm_off, sj)), self.nbyte(sj))))
            # right loop exit: ms <= sj < l => H[hm_off + sj] == N[sj]
            extra.append(S.or_(S.not_(S.and_(S.ule(ms, sj), S.ult(sj, self.l))), S.eq(self.hbyte(S.add(hm_off, sj)), self.nbyte(sj))))
        out = [
            ('when found, answer inside [hay, hay + hl - l]',
             extra + [found, S.not_(S.and_(S.ule(self.l, self.hl), S.ule(self.hay, rax), S.ule(pos, S.sub(self.hl, self.l))))]),
            ('when found, H[pos + sj] == N[sj] for every sj < l (soundness)',
             extra + [found, S.ult(sj, self.l), S.not_(S.eq(self.hbyte(S.add(pos, sj)), self.nbyte(sj)))]),
            ('when found, no earlier match w < pos (completeness)',
             extra + [found, self.w_valid, S.ult(self.w, pos)]),
            ('when null, no match w exists in H[0..hl) (completeness)',
             extra + [S.not_(found), self.w_valid]),
        ]
        return out, self.show() + [rax]

    def show(self):
        return [self.hay, self.hl, self.n, self.l, self.w, self.sj]


class TwoWayMemmem(TwoWay):
    grow_mode = 0


class TwoWayStrstr(TwoWay):
    grow_mode = 1


def func_insns(img, entry):
    """Decode all instructions of the function containing entry."""
    t = img.text
    f_end = t.addr + t.size
    for name, start in img.symbols.items():
        sz = img.sizes.get(name, 0)
        if sz and start <= entry < start + sz:
            f_end = start + sz
            break
    insns = {}
    a = entry
    while a < f_end:
        try:
            j = img.decode(a)
        except Exception:
            break
        insns[a] = j
        if j['mnemonic'] == 'int3':
            break
        a += j['len']
    return insns


def func_vec_width(img, entry):
    """Infer SIMD vector width W (16, 32, or 64 bytes) directly from decoded instructions."""
    insns = func_insns(img, entry)
    w = 16
    for j in insns.values():
        for op in j['ops']:
            if op['kind'] == 'Register':
                r = op['reg']
                if r.startswith('zmm'):
                    return 64
                if r.startswith('ymm'):
                    w = max(w, 32)
    return w


def written_in_body(info):
    """Return (gprs, vecs, ks, stack_disps) written anywhere in a natural loop body."""
    gprs, vecs, ks, disps = set(), set(), set(), set()
    insns = info['insns']
    for pc in info['body']:
        ji = insns[pc]
        for r in ji['regs']:
            if r['access'] in ('Write', 'ReadWrite', 'CondWrite'):
                f = r['full']
                if f in X.GPR:
                    g = X.GPR[f][0]
                    if g != 'rsp':
                        gprs.add(g)
                elif f.startswith('zmm'):
                    vecs.add(int(f[3:]))
                elif f.startswith('k') and len(f) == 2 and f[1].isdigit():
                    ks.add(f)
        if ji['mnemonic'] == 'mov' and ji['ops'] and ji['ops'][0]['kind'] == 'Memory':
            m = ji['ops'][0]['mem']
            if m.get('base') == 'rsp' and m.get('index') in (None, 'none'):
                disps.add(m.get('disp', 0))
    return frozenset(gprs), frozenset(vecs), frozenset(ks), tuple(sorted(disps))


def extract_bit(t, j):
    """Extract bit j from a bitvector term, pushing through band/bor/zext/extract/concat to isolate a single SIMD lane."""
    if t.op == 'and':
        return S.band(extract_bit(t.args[0], j), extract_bit(t.args[1], j))
    if t.op == 'or':
        return S.bor(extract_bit(t.args[0], j), extract_bit(t.args[1], j))
    if t.op == 'zext':
        return const(1, 0) if j >= t.args[0].w else extract_bit(t.args[0], j)
    if t.op == 'extract':
        return extract_bit(t.args[0], j + t.args[2])
    if t.op == 'concat':
        off = 0
        for a in reversed(t.args):
            if j < off + a.w:
                return extract_bit(a, j - off)
            off += a.w
    return S.extract(t, j, j)


def havoc_regs(g, pfx, gprs, vecs, ks):
    """Havoc the specified GPRs, vector registers, and mask registers on state g."""
    for r in sorted(gprs):
        g.gpr[r] = var(pfx + r, 64)
    for n in sorted(vecs):
        g.vec[n] = [var('%sv%d_%d' % (pfx, n, i), 64) for i in range(8)]
    for k in sorted(ks):
        g.k[k] = var(pfx + k, 64)
    g.flags = {}


class MemmemBase:
    """Shared inductive proof machinery for memmem_long and memmem_scan across SSE2/AVX2/EVEX/EVEX-512."""
    explicit_loops = True
    min_nl = 0
    min_span = 0

    def __init__(self, maxlen, induct):
        self.maxlen, self.induct = maxlen, induct

    def _init_common(self, a, align):
        self.W = func_vec_width(self.image, self.entry)
        self.base, self.hay, self.H = P.aligned_pointer('h', a, align)
        self.nbase, self.n, self.N = P.aligned_pointer('n', 0, 1)
        self._arr_names = S.variables(self.H) | S.variables(self.N)
        self.br_addr = self.image.symbols['_SKN6strstr9BYTE_RANKE']
        self.BR = S.mem_var('BYTE_RANK_mem')
        self.regions = [(self.base, self.H), (self.nbase, self.N), (const(64, self.br_addr), self.BR)]
        self.hl = var('hl', 64)
        self.nl = var('nl', 64)
        self.w = var('w', 64)
        self.w_valid = var('w_valid', S.BOOL)
        self.sj = var('sj', 64)
        top = const(64, P.USER_HI)
        assume = [
            S.ule(const(64, P.USER_LO), self.hay), S.ult(self.hay, top),
            S.ult(self.hl, const(64, P.USER_HI - P.USER_LO)),
            S.ule(S.add(self.hay, self.hl), top),
            S.ule(const(64, P.USER_LO), self.n), S.ult(self.n, top),
            S.ult(self.nl, const(64, P.USER_HI - P.USER_LO)),
            S.ule(S.add(self.n, self.nl), top),
            S.or_(S.ule(S.add(self.hay, self.hl), self.n),
                  S.ule(S.add(self.n, self.nl), self.hay)),
            S.or_(S.not_(self.w_valid),
                  S.and_(S.ule(self.nl, self.hl), S.ule(self.w, S.sub(self.hl, self.nl)))),
        ]
        if self.min_nl:
            assume.append(S.ule(const(64, self.min_nl), self.nl))
        if self.min_span:
            assume += [
                S.ule(self.nl, self.hl),
                S.ule(const(64, self.min_span), S.sub(self.hl, self.nl)),
            ]
        return [self.hay, self.hl, self.n, self.nl], assume

    def hbyte(self, idx):
        return S.select(self.H, S.add(S.sub(self.hay, self.base), idx))

    def nbyte(self, idx):
        return S.select(self.N, S.add(S.sub(self.n, self.nbase), idx))

    def m_at(self, idx):
        return S.or_(S.not_(self.w_valid), S.ule(self.nl, idx), S.eq(self.hbyte(S.add(self.w, idx)), self.nbyte(idx)))

    def m_at_pos(self, p_off, idx):
        return S.or_(S.not_(self.w_valid), S.ule(self.nl, idx), S.eq(self.hbyte(S.add(p_off, idx)), self.nbyte(idx)))

    def _slot_off(self, st, disp):
        return S.add(X.offset_from(st.gpr['rsp'], X.RSP0), const(64, disp))

    def _pair_of(self, st):
        return const(64, 0), S.sub(self.nl, const(64, 1))

    def m_pair_witnesses(self, st):
        i1, i2 = self._pair_of(st)
        return [self.m_at(i1), self.m_at(i2)]

    def m_eq_witnesses_at(self, p_off, st):
        """Quantifier-free instances of matches(w) specialized at w == p_off (exact DAG match for memmem_eq loads!)."""
        def at(idx):
            return S.or_(S.not_(self.w_valid), S.ule(self.nl, idx),
                         S.eq(self.hbyte(S.add(p_off, idx)), self.nbyte(idx)))
        out = [at(const(64, k)) for k in range(8)]
        for k in range(4):
            out.append(at(S.sub(self.nl, const(64, 4 - k))))
        for k in range(8):
            out.append(at(S.sub(self.nl, const(64, 8 - k))))
        for gi in getattr(st, 'eq8_is', ()):
            for k in range(8):
                out.append(at(S.add(gi, const(64, k))))
        return out

    def m_eq_witnesses(self, st):
        """Quantifier-free instances of matches(w) covering memmem_eq comparisons (nl >= 3)."""
        return self.m_eq_witnesses_at(self.w, st)

    def m_witnesses(self, st):
        """All quantifier-free matches(w) instances needed for completeness."""
        out = self.m_pair_witnesses(st)
        # Only add memmem_eq byte witnesses when a candidate verification could have run (nl >= 3).
        if getattr(self, 'min_nl', 0) >= 3 or hasattr(st, 'tz_links') or hasattr(st, 'used_eq'):
            out += self.m_eq_witnesses(st)
        return out

    def _candidate_ranges(self, st):
        """Extract deduplicated scanned candidate windows [(base_off, width), ...].
        Only keeps loads where BOTH (o + i1, nb) and (o + i2, nb) were loaded (eliminating bogus i2 - i1 windows).
        Also preserves windows scanned before inner tzcnt loops cleared st.loads.
        """
        i1, i2 = self._pair_of(st)
        loaded_set = set()
        for a, nb, _, _ in st.loads:
            if isinstance(nb, int) and nb <= 64:
                a_off = X.offset_from(a, self.hay)
                if a_off is not None:
                    loaded_set.add((a_off.id, nb))
        seen = set()
        ranges = []
        # Earlier windows first (so disjoint partitioning puts W-block before overlap tail!).
        for o, nb in getattr(st, 'saved_ranges', ()):
            k = (o.id, nb)
            if k not in seen:
                seen.add(k)
                ranges.append((o, nb))
        min_nb = 16 if getattr(self, '_require_h_load', False) else 1
        # Collapse masked 64B/32B loads (recorded as consecutive 1-byte loads at one rip) into a single range.
        by_rip = {}
        for idx_l, (a, nb, rip, _) in enumerate(st.loads):
            if nb == 1:
                by_rip.setdefault(rip, []).append(a)
        masked_starts = {}
        for rip, addrs in by_rip.items():
            if len(addrs) in (16, 32, 64):
                a0 = X.offset_from(addrs[0], self.hay)
                if a0 is not None:
                    masked_starts[rip] = (a0, len(addrs))
        loaded_masked = set(masked_starts.values())
        for a, nb, rip, _ in st.loads:
            if nb == 1 and rip in masked_starts:
                a0, mnb = masked_starts[rip]
                if a is by_rip[rip][0]:
                    o = S.sub(a0, i1)
                    if (S.add(o, i2).id, mnb) in {(x.id, y) for x, y in loaded_masked} or (
                        any(x.id == S.add(o, i2).id and y == mnb for x, y in loaded_masked)
                    ):
                        k = (o.id, mnb)
                        if k not in seen:
                            seen.add(k)
                            ranges.append((o, mnb))
                continue
            if not isinstance(nb, int) or nb < min_nb or nb > 64:
                continue
            a_off = X.offset_from(a, self.hay)
            if a_off is None:
                continue
            o = S.sub(a_off, i1)
            # Verify the paired i2 load (and h load when required) also occurred at nb!
            if (S.add(o, i2).id, nb) not in loaded_set:
                continue
            if getattr(self, '_require_h_load', False) and (o.id, nb) not in loaded_set:
                continue
            k = (o.id, nb)
            if k not in seen:
                seen.add(k)
                ranges.append((o, nb))
        for _, _, _, base_off, w_win, _ in getattr(st, 'tz_links', ()):
            k = (base_off.id, w_win)
            if k not in seen:
                seen.add(k)
                ranges.append((base_off, w_win))
        return ranges

    def _offset_pc(self, prover, st, clean_pc):
        """Cancel symbolic self.hay from pointer comparisons (hay + a < hay + b => a < b) via Modus Ponens.

        Bitwuzla spends seconds/minutes on 64-bit carry chains when several `hay + off` comparisons
        sit together; proving `a < 2^48`, `b < 2^48`, and the 5-term cancellation lemma drops `hay`
        and cuts gap/bound queries from >180s to ~0.04s.
        """
        hay_vars = S.variables(self.hay)
        top = const(64, P.USER_HI)
        bnd = const(64, 1 << 48)
        off_pc = [c for c in clean_pc if not (S.variables(c) & hay_vars)]
        ptr_cmps = [c for c in clean_pc if (S.variables(c) & hay_vars)]
        if not ptr_cmps:
            return off_pc
        # Prove universal pointer-cancellation lemmas once (0.005s):
        #   h < USER_HI /\ x < 2^48 /\ y < 2^48 /\ (h + x < h + y) => x < y (and <=).
        if not getattr(self, '_hay_cancel_proved', False):
            hc_h, hc_x, hc_y = var('hc_h', 64), var('hc_x', 64), var('hc_y', 64)
            st_lem = st.copy()
            st_lem.pc = [S.ult(hc_h, top), S.ult(hc_x, bnd), S.ult(hc_y, bnd)]
            prover.prove(st_lem, [
                ('ptr-cmp cancel lemma (<)', [S.ult(S.add(hc_h, hc_x), S.add(hc_h, hc_y)), S.not_(S.ult(hc_x, hc_y))]),
                ('ptr-cmp cancel lemma (<=)', [S.ule(S.add(hc_h, hc_x), S.add(hc_h, hc_y)), S.not_(S.ule(hc_x, hc_y))]),
            ], [hc_h, hc_x, hc_y])
            self._hay_cancel_proved = True
        # Cache already-checked ring identities (p0 == hay + a, p1 == hay + b) per term id.
        id_cache = getattr(self, '_hay_id_cache', None)
        if id_cache is None:
            id_cache = self._hay_id_cache = set()
        st_off = st.copy()
        st_off.pc = off_pc
        for c in ptr_cmps:
            op, p0, p1 = c.op, None, None
            if op in ('ult', 'ule'):
                p0, p1 = c.args
            elif op == 'not' and c.args[0].op in ('ult', 'ule'):
                inner = c.args[0]
                op = 'ule' if inner.op == 'ult' else 'ult'
                p0, p1 = inner.args[1], inner.args[0]
            else:
                continue
            a = X.offset_from(p0, self.hay)
            b = X.offset_from(p1, self.hay)
            if a is None or b is None or (S.variables(a) & hay_vars) or (S.variables(b) & hay_vars):
                continue
            # 1) Machine-check pure mod-2^64 ring identities p0 == hay + a and p1 == hay + b (0.0005s).
            if c.id not in id_cache:
                if (self.solver.check(S.not_(S.eq(p0, S.add(self.hay, a))), bare=True, timeout=2) != 'unsat'
                        or self.solver.check(S.not_(S.eq(p1, S.add(self.hay, b))), bare=True, timeout=2) != 'unsat'):
                    continue
                st_id = st.copy()
                st_id.pc = []
                prover.prove(st_id, [
                    ('ptr-cmp cancel: lhs == hay + a', [S.not_(S.eq(p0, S.add(self.hay, a)))]),
                    ('ptr-cmp cancel: rhs == hay + b', [S.not_(S.eq(p1, S.add(self.hay, b)))]),
                ], [self.hay, a, b])
                id_cache.add(c.id)
            c_off = S.ult(a, b) if op == 'ult' else S.ule(a, b)
            # 2) Machine-check a < 2^48 and b < 2^48 from hay-free off_pc + base (0.002s each).
            if self.solver.check(*off_pc, S.not_(S.ult(a, bnd)), timeout=2) != 'unsat':
                continue
            if self.solver.check(*off_pc, S.not_(S.ult(b, bnd)), timeout=2) != 'unsat':
                continue
            st_off.pc = list(off_pc)
            prover.prove(st_off, [
                ('ptr-cmp cancel: lhs offset < 2^48', [S.not_(S.ult(a, bnd))]),
                ('ptr-cmp cancel: rhs offset < 2^48', [S.not_(S.ult(b, bnd))]),
            ], self.show())
            off_pc.append(c_off)
        return off_pc

    def _completeness_obs(self, st, tag, w_cond, pos=None):
        """Build fast, sound Modus Ponens completeness obligations using disjoint per-window concrete lane splits."""
        # Fast exit if w_cond is already impossible on this path (e.g. `found` on a `return null` path).
        if self.solver.check(*st.pc, *w_cond, timeout=2) == 'unsat':
            return [(tag, list(w_cond))]
        i1, i2 = self._pair_of(st)
        tz_links = getattr(st, 'tz_links', ())
        obs = []
        saved_simd = list(getattr(st, 'saved_simd_pc', ()))
        # Step 1: For every tzcnt drain window on this path, prove w cannot hit a cleared bit (0.01s pure BV + eq).
        tz_zero_by_base = {}
        nul_facts = []
        early_bounds = []
        for bo, b_orig, b_cur, base_off, w_win, mbits in tz_links:
            c_cur = X.tzcnt(b_cur)
            c64 = S.zext(c_cur, 64) if mbits < 64 else c_cur
            p_last = S.add(base_off, c64)
            b_next = S.band(b_cur, S.sub(b_cur, const(mbits, 1)))
            if self.solver.check(*st.pc, S.not_(S.is_zero(b_next)), timeout=2) == 'unsat':
                # Drained to 0: verify b_next == 0 and memmem_eq / match_tail failure => w != p_last.
                obs.append(('%s: drained mask b_next == 0' % tag, [S.not_(S.is_zero(b_next))]))
                if hasattr(st, 'mt_js') or getattr(self, '_head_only_drain', False):
                    eq_w = [self.m_at_pos(p_last, const(64, 2))] + [self.m_at_pos(p_last, j) for j in getattr(st, 'mt_js', ())]
                else:
                    eq_w = self.m_eq_witnesses_at(p_last, st)
                # Earlier drained tzcnt loops may have had their failure moved to saved_simd.
                need_simd = self.solver.check(*st.pc, *eq_w, *w_cond, S.eq(self.w, p_last), timeout=2) != 'unsat'
                obs.append(('%s: drained candidate w != p_last' % tag,
                            (saved_simd if need_simd else []) + eq_w + list(w_cond) + [S.eq(self.w, p_last)]))
                tz_zero_by_base.setdefault(base_off.id, []).append((base_off, b_orig, w_win))
            elif pos is not None and self.solver.check(*st.pc, *w_cond, S.not_(S.ult(self.w, p_last)), timeout=2) == 'unsat':
                # Early match at pos == p_last: since w < base_off + ctz(b_cur), bit (w - base_off) is 0 in b_cur & bo.
                obs.append(('%s: early match w < base + ctz(b_cur)' % tag, list(w_cond) + [S.not_(S.ult(self.w, p_last))]))
                early_bounds.append((p_last, S.add(base_off, const(64, w_win))))
                tz_zero_by_base.setdefault(base_off.id, []).append((base_off, b_orig, w_win))
            elif hasattr(self, 'h_no_nul'):
                p_nul = S.add(p_last, self.i1) if getattr(self, '_nul_at_i1', False) else p_last
                if self.solver.check(*st.pc, self.h_no_nul(p_nul), *w_cond,
                                     S.not_(S.ult(self.w, p_last)), timeout=2) == 'unsat':
                    # Early NUL at p_nul: H[p_nul] == 0 and p_nul <= hl => p_nul == hl => w < p_last.
                    nf = self.h_no_nul(p_nul)
                    nul_facts.append(nf)
                    obs.append(('%s: early NUL w < base + ctz(b_cur)' % tag,
                                [nf] + list(w_cond) + [S.not_(S.ult(self.w, p_last))]))
                    early_bounds.append((p_last, S.add(base_off, const(64, w_win))))
                    tz_zero_by_base.setdefault(base_off.id, []).append((base_off, b_orig, w_win))
        tz_drop = self._arr_names | getattr(st, 'tz_mask_vars', frozenset())
        clean_pc = [c for c in st.pc if not (S.variables(c) & tz_drop)]
        # Step 2: Partition symbolic w disjointly across concrete scanned windows (0.01s per window!).
        ranges = self._candidate_ranges(st)
        total_offs = sum(nb for _, nb in ranges)
        if ranges and total_offs <= 512 and not hasattr(st, 'used_eq'):
            excl_all = [S.not_(S.ult(S.sub(self.w, o), const(64, nb))) for o, nb in ranges]
            gap = nul_facts + list(w_cond) + excl_all
            gap_ok = False
            clean_w = [c for c in w_cond if not (S.variables(c) & tz_drop)]
            # Sound weakening: discharge gap under hay-free & array-free off_pc first (~0.03s instead of 180s+ carry-chain blowup).
            off_pc = None
            if len(clean_w) == len(w_cond) and not any(S.variables(c) & tz_drop for c in nul_facts + excl_all):
                off_pc = self._offset_pc(self.solver.prover, st, clean_pc)
                if self.solver.check(*off_pc, *gap, timeout=2) == 'unsat':
                    st_gap = st.copy()
                    st_gap.pc = off_pc
                    self.solver.prover.prove(st_gap, [('%s (gap: w covered by scanned windows)' % tag, gap)], self.show())
                    gap_ok = True
            if not gap_ok and early_bounds:
                # Step 1 already proved w < p_last; by u64 transitivity with p_last < base_off + w_win (pure BV),
                # w < base_off + w_win (array-free & tzcnt-free!), letting off_pc discharge the gap in ~0.005s!
                if off_pc is None:
                    off_pc = self._offset_pc(self.solver.prover, st, clean_pc)
                for p_last, hi in reversed(early_bounds):
                    gap_hi = clean_w + [S.ult(self.w, hi)] + excl_all
                    if not any(S.variables(c) & tz_drop for c in gap_hi) and self.solver.check(*off_pc, *gap_hi, timeout=2) == 'unsat':
                        p_bnd = [S.not_(S.ult(p_last, hi))]
                        if self.solver.check(*st.pc, *p_bnd, timeout=2) == 'unsat':
                            obs.append(('%s (gap: p_last < window end)' % tag, p_bnd))
                            st_gap = st.copy()
                            st_gap.pc = off_pc
                            self.solver.prover.prove(st_gap, [('%s (gap: w covered by scanned windows)' % tag, gap_hi)], self.show())
                            gap_ok = True
                            break
            if not gap_ok and pos is not None and any(c.op == 'ult' and c.args == (self.w, pos) for c in w_cond):
                # On found paths, w < pos carries H/N arrays inside pos = o_hit + tzcnt(m).
                # By transitivity of unsigned < on u64: if pos < o_hit + nb_hit, then w < o_hit + nb_hit
                # (array-free!), letting off_pc discharge the gap in ~0.03s.
                if off_pc is None:
                    off_pc = self._offset_pc(self.solver.prover, st, clean_pc)
                for o_hit, nb_hit in reversed(ranges):
                    hi = S.add(o_hit, const(64, nb_hit))
                    gap_hi = nul_facts + clean_w + [S.ult(self.w, hi)] + excl_all
                    if not any(S.variables(c) & tz_drop for c in gap_hi) and self.solver.check(*off_pc, *gap_hi, timeout=2) == 'unsat':
                        pos_bound = [S.not_(S.ult(pos, hi))]
                        if self.solver.check(*st.pc, *w_cond, *pos_bound, timeout=2) == 'unsat':
                            obs.append(('%s (gap: pos < window end)' % tag, list(w_cond) + pos_bound))
                            st_gap = st.copy()
                            st_gap.pc = off_pc
                            self.solver.prover.prove(st_gap, [('%s (gap: w covered by scanned windows)' % tag, gap_hi)], self.show())
                            gap_ok = True
                            break
            if not gap_ok and self.solver.check(*st.pc, *gap, timeout=2) == 'unsat':
                obs.append(('%s (gap: w covered by scanned windows)' % tag, gap))
                gap_ok = True
            if gap_ok:
                excl = []
                for widx, (o, nb) in enumerate(ranges):
                    tz_list = tz_zero_by_base.get(o.id, ())
                    o1, o2 = S.add(o, i1), S.add(o, i2)
                    if not tz_list:
                        # Also handle zero-mask clear_low paths (`(raw & clear_mask) == 0` in st.pc): split raw vs clear_mask!
                        # Only bind a zero-mask to window `o` if its raw mask actually matches window `o` (bare unsat on lane 0).
                        zero_clear = []
                        for c in st.pc:
                            if c.op == 'eq' and len(c.args) == 2:
                                z_cand = None
                                if c.args[1].op == 'const' and c.args[1].val == 0:
                                    z_cand = c.args[0]
                                elif c.args[0].op == 'const' and c.args[0].val == 0:
                                    z_cand = c.args[1]
                                if z_cand is not None and z_cand.op == 'and':
                                    a0, a1 = z_cand.args
                                    if bool(S.variables(a0) & self._arr_names) != bool(S.variables(a1) & self._arr_names):
                                        raw_part = a0 if (S.variables(a0) & self._arr_names) else a1
                                        probe_j = min(nb, z_cand.w) - 1
                                        if self.solver.check(
                                            S.eq(self.hbyte(S.add(o1, const(64, probe_j))), self.nbyte(i1)),
                                            S.eq(self.hbyte(S.add(o2, const(64, probe_j))), self.nbyte(i2)),
                                            S.is_zero(extract_bit(raw_part, probe_j)),
                                            bare=True, timeout=1,
                                        ) == 'unsat':
                                            zero_clear.append((o, z_cand, min(nb, z_cand.w)))
                        if zero_clear:
                            tz_list = zero_clear
                    if tz_list:
                        # Split b_orig = raw & pure_mask into: (A) raw bit == 0 vs H/N (0.002s bare!) and (B) pure_mask bit == 0 (0.003s pure BV!).
                        clean_w = [c for c in w_cond if not (S.variables(c) & tz_drop)]
                        raw_hits, mask_hits = [], []
                        for j in range(nb):
                            x = S.add(o, const(64, j))
                            raw_cs = [S.eq(self.w, x),
                                      S.eq(self.hbyte(S.add(o1, const(64, j))), self.nbyte(i1)),
                                      S.eq(self.hbyte(S.add(o2, const(64, j))), self.nbyte(i2))]
                            m_disj = []
                            for _, b_orig, w_win in tz_list:
                                if j < w_win:
                                    if b_orig.op == 'and' and not (S.variables(b_orig.args[1]) & self._arr_names):
                                        raw_cs.append(S.is_zero(extract_bit(b_orig.args[0], j)))
                                        m_disj.append(S.is_zero(extract_bit(b_orig.args[1], j)))
                                    elif b_orig.op == 'and' and not (S.variables(b_orig.args[0]) & self._arr_names):
                                        raw_cs.append(S.is_zero(extract_bit(b_orig.args[1], j)))
                                        m_disj.append(S.is_zero(extract_bit(b_orig.args[0], j)))
                                    else:
                                        raw_cs.append(S.is_zero(extract_bit(b_orig, j)))
                            raw_hits.append(S.and_(*raw_cs))
                            if m_disj:
                                mask_hits.append(S.and_(S.eq(self.w, x), S.or_(*m_disj)))
                        st_sc = st.copy()
                        st_sc.pc = clean_pc
                        # Sound weakening: check raw SIMD bit match in 16-lane chunks (bare if possible, else clean_pc), then pure-BV clear_low mask.
                        raw_chunks = [raw_hits[i:i + 16] for i in range(0, len(raw_hits), 16)]
                        bare_ok = all(self.solver.check(S.or_(*ch), bare=True, timeout=2) == 'unsat' for ch in raw_chunks)
                        st_raw = st.copy()
                        st_raw.pc = [] if bare_ok else clean_pc
                        raw_obs = [('%s (hit window %d.%d)' % (tag, widx, ci),
                                    ([] if bare_ok else clean_w + list(excl)) + [S.or_(*ch)])
                                   for ci, ch in enumerate(raw_chunks)]
                        self.solver.prover.prove(st_raw, raw_obs, self.show())
                        if mask_hits:
                            self.solver.prover.prove(st_sc, [('%s (hit window %d mask)' % (tag, widx),
                                                              clean_w + list(excl) + [S.or_(*mask_hits)])], self.show())
                    else:
                        hits = []
                        for j in range(nb):
                            x = S.add(o, const(64, j))
                            hits.append(S.and_(S.eq(self.w, x),
                                               S.eq(self.hbyte(S.add(o1, const(64, j))), self.nbyte(i1)),
                                               S.eq(self.hbyte(S.add(o2, const(64, j))), self.nbyte(i2))))
                        # Sound weakening: discharge pure SIMD window mismatch in 16-lane chunks under SIMD-only constraints
                        # (drops tzcnt / hay / page_end / work / slack from st.pc -> ~0.05s per chunk on EVEX-512!).
                        simd_only = [c for c in st.pc if (S.variables(c) & self._arr_names) and not (S.variables(c) & getattr(st, 'tz_mask_vars', frozenset()))] + saved_simd
                        hit_chunks = [hits[i:i + 16] for i in range(0, len(hits), 16)]
                        if simd_only and all(self.solver.check(*simd_only, S.or_(*ch), timeout=2) == 'unsat' for ch in hit_chunks):
                            st_win = st.copy()
                            st_win.pc = simd_only
                            win_obs = [('%s (hit window %d.%d)' % (tag, widx, ci), [S.or_(*ch)]) for ci, ch in enumerate(hit_chunks)]
                            self.solver.prover.prove(st_win, win_obs, self.show())
                        else:
                            obs.append(('%s (hit window %d)' % (tag, widx),
                                        nul_facts + saved_simd + list(w_cond) + list(excl) + [S.or_(*hits)]))
                    excl.append(S.not_(S.ult(S.sub(self.w, o), const(64, nb))))
                return obs
        # Fallback for scalar/uncovered paths: direct check with m_witnesses + tz_links.
        extra = saved_simd + self.m_witnesses(st) + [S.eq(bo, b_orig) for bo, b_orig, *_ in tz_links]
        obs.append((tag, extra + list(w_cond)))
        return obs

    def _soundness_obs(self, st, found, pos):
        """Build fast soundness obligations using exact concrete-offset splits (0.01s even with 64-bit tzcnt!)."""
        sj = self.sj
        if self.solver.check(*st.pc, found, timeout=2) == 'unsat':
            return [('when found, H[pos + sj] == N[sj] for every sj < nl (soundness)', [found])]
        if not hasattr(st, 'eq8_ih') and not hasattr(st, 'used_eq') and getattr(self, 'min_nl', 0) < 3:
            if self.solver.check(*st.pc, found, S.not_(S.eq(self.nl, const(64, 2))), timeout=2) == 'unsat':
                ranges = self._candidate_ranges(st)
                single = next(((o, nb) for o, nb in reversed(ranges)
                               if self.solver.check(*st.pc, found, S.not_(S.ult(S.sub(pos, o), const(64, nb))), timeout=2) == 'unsat'), None)
                if single is not None:
                    o, nb = single
                    hits = []
                    for j in range(nb):
                        x = S.add(o, const(64, j))
                        bad = S.or_(S.not_(S.eq(self.hbyte(x), self.nbyte(const(64, 0)))),
                                    S.not_(S.eq(self.hbyte(S.add(x, const(64, 1))), self.nbyte(const(64, 1)))))
                        hits.append(S.and_(S.eq(pos, x), bad))
                    return [
                        ('when found, pos in target window (soundness gap)', [found, S.not_(S.ult(S.sub(pos, o), const(64, nb)))]),
                        ('when found, H[pos..pos+2) == N[0..2) (soundness)', [found, S.or_(*hits)]),
                    ]
        def diff_at(idx):
            return S.not_(S.eq(self.hbyte(S.add(pos, idx)), self.nbyte(idx)))
        # Split sj cleanly across the exact byte chunks checked by memmem_eq (eliminates 64-bit carry-chain blowup!).
        if hasattr(st, 'eq8_ih'):
            ep, egi, rotated = st.eq8_ih
            if self.solver.check(*st.pc, found, S.not_(S.eq(S.add(self.hay, pos), ep)), timeout=2) == 'unsat':
                nl8 = S.sub(self.nl, const(64, 8))
                gap = [found, S.ult(sj, self.nl), S.not_(S.ult(sj, egi)),
                       S.not_(S.ult(S.sub(sj, nl8), const(64, 8)))]
                if not rotated:
                    gap.append(S.not_(S.ult(S.sub(sj, egi), const(64, 8))))
                out = [
                    ('when found, sj covered by eq8 + tail (soundness gap)', gap),
                    ('when found, H[pos + nl-8..nl) == N[nl-8..nl) (soundness tail)',
                     [found, S.or_(*[diff_at(S.add(nl8, const(64, k))) for k in range(8)])]),
                ]
                if not rotated:
                    out.append(('when found, H[pos + gi..gi+8) == N[gi..gi+8) (soundness last chunk)',
                                [found, S.or_(*[diff_at(S.add(egi, const(64, k))) for k in range(8)])]))
                # sj < egi is directly discharged by eq8_ih (proved by induction in eq8_base/eq8_step!).
                ep_off = S.sub(ep, self.hay)
                ih = S.or_(S.not_(S.ult(sj, egi)), S.eq(self.hbyte(S.add(ep_off, sj)), self.nbyte(sj)))
                out.append(('when found, H[pos + 0..gi) == N[0..gi) (soundness IH)',
                            [ih, found, S.ult(sj, egi), diff_at(sj)]))
                return out
        # Non-eq8 memmem_eq regimes (nl == 3, 4 <= nl <= 8, 9 <= nl <= 16): split sj across concrete head + tail!
        for lo_n, hi_n, chunk in ((3, 3, 3), (4, 8, 4), (9, 16, 8)):
            if self.solver.check(*st.pc, found, S.not_(S.and_(S.ule(const(64, lo_n), self.nl), S.ule(self.nl, const(64, hi_n)))), timeout=2) == 'unsat':
                tail_base = S.sub(self.nl, const(64, chunk))
                gap = [found, S.ult(sj, self.nl), S.not_(S.ult(sj, const(64, chunk))),
                       S.not_(S.ult(S.sub(sj, tail_base), const(64, chunk)))]
                return [
                    ('when found, sj covered by head+tail (soundness gap)', gap),
                    ('when found, head %dB matches (soundness)' % chunk,
                     [found, S.or_(*[diff_at(const(64, k)) for k in range(chunk)])]),
                    ('when found, tail %dB matches (soundness)' % chunk,
                     [found, S.or_(*[diff_at(S.add(tail_base, const(64, k))) for k in range(chunk)])]),
                ]
        return [
            ('when found, H[pos + sj] == N[sj] for every sj < nl (soundness)',
             [found, S.ult(sj, self.nl), diff_at(sj)]),
        ]

    def tz_link_eqs(self, st):
        return [S.eq(bo, b_orig) for bo, b_orig, *_ in getattr(st, 'tz_links', ())]

    def owner_of(self, addr):
        if S.is_const(addr) and self.br_addr <= addr.val < self.br_addr + 256:
            return 'br', const(64, addr.val - self.br_addr), const(64, 256)
        off = X.offset_from(addr, const(64, self.br_addr))
        if off is not None:
            return 'br', off, const(64, 256)
        off = X.offset_from(addr, self.hay)
        if off is not None:
            return 'h', off, self.hl
        off = X.offset_from(addr, self.n)
        if off is not None:
            return 'n', off, self.nl
        return None, None, None

    def early(self, a, nb):
        kind, off, lim = self.owner_of(a)
        if kind is None:
            raise P.Failure('memmem load of unknown address %r' % a)
        return S.and_(P.nonempty(nb), S.not_(fits(off, const(64, nb), lim)))

    def early_store(self, e):
        return e[3]

    # --- Reusable loop builders ---

    def _build_pick_rare(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        j_ld = next(j for j in bj if j['mnemonic'] == 'movzb' and j['ops'][1]['kind'] == 'Memory'
                    and j['ops'][1]['mem'].get('index') not in (None, 'none'))
        r_i = X.GPR[j_ld['ops'][1]['mem']['index']][0]
        j_cmp = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][0]['size'] == 64)
        c0, c1 = X.GPR[j_cmp['ops'][0]['reg']][0], X.GPR[j_cmp['ops'][1]['reg']][0]
        r_lim = c1 if c0 == r_i else c0
        j_mi1 = next(j for j in bj if j['mnemonic'] == 'mov' and j['ops'][0]['kind'] == 'Register'
                     and j['ops'][1]['kind'] == 'Register' and j['ops'][0]['size'] == 64
                     and X.GPR[j['ops'][1]['reg']][0] == r_i)
        r_i1 = X.GPR[j_mi1['ops'][0]['reg']][0]
        j_mi2 = next(j for j in bj if j['mnemonic'] == 'cmovne' and j['ops'][0]['size'] == 64
                     and X.GPR[j['ops'][1]['reg']][0] == r_i1)
        r_i2 = X.GPR[j_mi2['ops'][0]['reg']][0]
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            i, lim, i1, i2 = st.gpr[r_i], st.gpr[r_lim], st.gpr[r_i1], st.gpr[r_i2]
            tag = 'pick_rare_%s' % ('step' if back else 'base')
            prover.prove(st, [
                ('%s: 1 <= i < lim <= min(nl - 1, 255)' % tag,
                 [S.not_(S.and_(S.ule(const(64, 1), i), S.ult(i, lim), S.ult(lim, self.nl), S.ule(lim, const(64, 255))))]),
                ('%s: i1 < nl' % tag, [S.not_(S.ult(i1, self.nl))]),
                ('%s: i2 < nl' % tag, [S.not_(S.ult(i2, self.nl))]),
            ], self.show() + [i, lim, i1, i2])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'pr%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            i, lim, i1, i2 = g.gpr[r_i], g.gpr[r_lim], g.gpr[r_i1], g.gpr[r_i2]
            g.pc = list(st.pc) + [
                S.ule(const(64, 1), i), S.ult(i, lim), S.ult(lim, self.nl), S.ule(lim, const(64, 255)),
                S.ult(i1, self.nl), S.ult(i2, self.nl),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _build_eq8(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        j0 = info['insns'][head]
        rotated = j0['mnemonic'] == 'cmp'
        jm = next(j for j in bj if j['mnemonic'] == 'mov' and j['ops'][1]['kind'] == 'Memory')
        jc = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][1]['kind'] == 'Memory')
        r_n = X.GPR[jm['ops'][1]['mem']['base']][0]
        r_i = X.GPR[jm['ops'][1]['mem']['index']][0]
        r_p = X.GPR[jc['ops'][1]['mem']['base']][0]
        jend = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register'
                    and j['ops'][1]['kind'] == 'Register')
        e0, e1 = X.GPR[jend['ops'][0]['reg']][0], X.GPR[jend['ops'][1]['reg']][0]
        r_end = e1 if e0 == r_i else e0
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            n_p, p, i, end = st.gpr[r_n], st.gpr[r_p], st.gpr[r_i], st.gpr[r_end]
            p_off = S.sub(p, self.hay)
            tag = 'eq8_%x_%s' % (head, 'step' if back else 'base')
            hi_lim = self.nl if rotated else end
            obs = [
                ('%s: n == needle' % tag, [S.not_(S.eq(n_p, self.n))]),
                ('%s: nl > 16 and end == nl - 8' % tag, [S.not_(S.and_(S.ult(const(64, 16), self.nl), S.eq(end, S.sub(self.nl, const(64, 8)))))]),
                ('%s: 8 <= i < lim' % tag, [S.not_(S.and_(S.ule(const(64, 8), i), S.ult(i, hi_lim)))]),
                ('%s: p + nl <= hay + hl' % tag, [S.not_(fits(p_off, self.nl, self.hl))]),
            ]
            if not back:
                obs.append(('%s: i == 8' % tag, [S.not_(S.eq(i, const(64, 8)))]))
                obs.append(('%s: H[p..p+8) == N[0..8)' % tag,
                            [S.or_(*[S.not_(S.eq(self.hbyte(S.add(p_off, const(64, k))), self.nbyte(const(64, k)))) for k in range(8)])]))
                prover.prove(st, obs, self.show() + [p_off, i])
                return None
            gi = hit['g'].gpr[r_i]
            obs.append(('%s: i == gi + 8' % tag, [S.not_(S.eq(i, S.add(gi, const(64, 8))))]))
            obs.append(('%s: H[p+gi..p+gi+8) == N[gi..gi+8)' % tag,
                        [S.or_(*[S.not_(S.eq(self.hbyte(S.add(p_off, S.add(gi, const(64, k)))),
                                             self.nbyte(S.add(gi, const(64, k))))) for k in range(8)])]))
            prover.prove(st, obs, self.show() + [p_off, i])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'eq8_%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            i, end = g.gpr[r_i], g.gpr[r_end]
            hi_lim = self.nl if rotated else end
            g.pc = list(st.pc) + [S.ule(const(64, 8), i), S.ult(i, hi_lim)]
            g.eq8_ih = (g.gpr[r_p], i, rotated)
            g.eq8_is = getattr(st, 'eq8_is', ()) + (i,)
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _build_tzcnt(self, head, info):
        j0 = info['insns'][head]
        r_mask = X.GPR[j0['ops'][1]['reg']][0]
        mbits = j0['ops'][1]['size']
        r_idx = X.GPR[j0['ops'][0]['reg']][0]
        j1 = info['insns'][head + j0['len']]
        if j1['mnemonic'] == 'lea':
            m = j1['ops'][1]['mem']
            r_base = X.GPR[m['base']][0] if X.GPR[m['index']][0] == r_idx else X.GPR[m['index']][0]
            base_src = ('reg', r_base)
        else:
            base_src = ('stack', j1['ops'][1]['mem'].get('disp', 0))
        gprs, vecs, ks, disps = written_in_body(info)

        def get_base(st):
            if base_src[0] == 'reg':
                return st.gpr[base_src[1]]
            return read_u64(st.regions[-1][1], self._slot_off(st, base_src[1]))

        def get_mask(st):
            return S.extract(st.gpr[r_mask], mbits - 1, 0)

        def bit_set(mval, dw):
            return S.eq(S.extract(S.lshr(mval, S.extract(dw, mbits - 1, 0)), 0, 0), const(1, 1))

        def in_win(base_off):
            return S.and_(S.ule(base_off, self.w), S.ult(S.sub(self.w, base_off), const(64, mbits)))

        def chk(prover, st, hit, back):
            tag = 'tzcnt_%x_%s' % (head, 'step' if back else 'base')
            b_now = get_mask(st)
            if not back:
                base_off = S.sub(get_base(st), self.hay)
                span = S.sub(self.hl, self.nl)
                # Prove mask != 0 and every set bit k satisfies base_off + k <= span (clean bound without carrying SIMD expr!).
                # Compute highest allowed lane width w_win <= mbits; for EVEX-512 masked span < 64, use symbolic span - base_off + 1.
                w_win = mbits
                for cand in (16, 32):
                    if cand < mbits:
                        hi = ((1 << mbits) - 1) ^ ((1 << cand) - 1)
                        if prover.solver.check(*st.pc, S.not_(S.is_zero(S.band(b_now, const(mbits, hi))))) == 'unsat':
                            w_win = cand
                            break
                sym_masked = (
                    prover.solver.check(*st.pc, S.not_(S.ule(S.add(base_off, const(64, w_win - 1)), span)), timeout=2) != 'unsat'
                )
                if sym_masked:
                    rem_lim = S.add(S.sub(span, base_off), const(64, 1))
                    # low_mask(rem_lim) = ~0 >> (mbits - rem_lim) (valid for 1 <= rem_lim <= mbits without shift-by-64 UB).
                    low_m = S.lshr(const(mbits, (1 << mbits) - 1),
                                   S.sub(const(mbits, mbits), S.extract(rem_lim, mbits - 1, 0)))
                    obs = [
                        ('%s: mask != 0' % tag, [S.is_zero(b_now)]),
                        ('%s: 1 <= span - base + 1 <= %d' % (tag, mbits),
                         [S.not_(S.and_(S.ule(base_off, span), S.ult(S.sub(span, base_off), const(64, mbits))))]),
                        ('%s: mask high bits zero (>= span - base + 1)' % tag,
                         [S.not_(S.is_zero(S.band(b_now, S.bnot(low_m))))]),
                    ]
                    prover.prove(st, obs, self.show() + [base_off, b_now])
                    b_t = var('tz_b_%x' % head, mbits)
                    n_t = var('tz_n_%x' % head, mbits)
                    lm_t = S.lshr(const(mbits, (1 << mbits) - 1), S.sub(const(mbits, mbits), n_t))
                    st_b = st.copy()
                    st_b.pc = [S.not_(S.is_zero(b_t)), S.ule(const(mbits, 1), n_t), S.ule(n_t, const(mbits, mbits)),
                               S.is_zero(S.band(b_t, S.bnot(lm_t)))]
                    prover.prove(st_b, [('%s: ctz(b) < n' % tag, [S.not_(S.ult(X.tzcnt(b_t), n_t))])], [b_t, n_t])
                    return (b_now, base_off, mbits, rem_lim, low_m)
                hi_mask = ((1 << mbits) - 1) ^ ((1 << w_win) - 1)
                obs = [
                    ('%s: mask != 0' % tag, [S.is_zero(b_now)]),
                    ('%s: base + w_win - 1 <= span' % tag, [S.not_(S.ule(S.add(base_off, const(64, w_win - 1)), span))]),
                ]
                if hi_mask:
                    obs.append(('%s: mask high bits zero (>= %d)' % (tag, w_win),
                                [S.not_(S.is_zero(S.band(b_now, const(mbits, hi_mask))))]))
                prover.prove(st, obs, self.show() + [base_off, b_now])
                # Pure-BV lemma (0.002s): non-zero mask with bits >= w_win zero implies ctz(b) < w_win.
                b_t = var('tz_b_%x' % head, mbits)
                st_b = st.copy()
                st_b.pc = [S.not_(S.is_zero(b_t))] + ([S.is_zero(S.band(b_t, const(mbits, hi_mask)))] if hi_mask else [])
                prover.prove(st_b, [('%s: ctz(b) < %d' % (tag, w_win), [S.not_(S.ult(X.tzcnt(b_t), const(mbits, w_win)))])], [b_t])
                return (b_now, base_off, w_win, None, None)
            b_orig, base_off, w_win, rem_lim, low_m = hit['ctx']
            b_prev = get_mask(hit['g'])
            b_expected = S.band(b_prev, S.sub(b_prev, const(mbits, 1)))
            c_prev = X.tzcnt(b_prev)
            c64 = S.zext(c_prev, 64) if mbits < 64 else c_prev
            p_off = S.add(base_off, c64)
            # Sound 2-step Modus Ponens cut (0.01s even on 64-bit EVEX-512!):
            #   (1) b_now == b_prev & (b_prev - 1) and b_now != 0
            #   (2) Pure BV lemma: bit(b_prev, dw) && !bit(b_prev & (b_prev - 1), dw) => dw == ctz(b_prev)
            #   (3) Array check: memmem_eq(base + ctz(b_prev)) == false => w != base_off + ctz(b_prev)
            prover.prove(st, [
                ('%s: mask != 0' % tag, [S.is_zero(b_now)]),
                ('%s: mask == b_prev & (b_prev - 1)' % tag, [S.not_(S.eq(b_now, b_expected))]),
            ], self.show() + [base_off, b_prev, b_now])
            dw_bv = var('dw_bv', mbits)
            st_bv = st.copy()
            st_bv.pc = [
                S.not_(S.is_zero(b_prev)),
                S.ult(dw_bv, const(mbits, mbits)),
                S.eq(S.extract(S.lshr(b_prev, dw_bv), 0, 0), const(1, 1)),
                S.is_zero(S.extract(S.lshr(b_expected, dw_bv), 0, 0)),
            ]
            prover.prove(st_bv, [
                ('%s: blsr clears only bit ctz(b_prev)' % tag, [S.not_(S.eq(dw_bv, c_prev))]),
            ], [b_prev, dw_bv])
            st_eq = st.copy()
            st_eq.pc = st.pc + self.m_eq_witnesses_at(p_off, st)
            prover.prove(st_eq, [
                ('%s: failed candidate w != base + ctz(b_prev)' % tag, [self.w_valid, S.eq(self.w, p_off)]),
            ], self.show() + [p_off])
            return None

        def hav(prover, st, ctx):
            b_orig, base_off, w_win, rem_lim, low_m = ctx
            g = st.copy()
            pfx = 'tz%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            b_cur = get_mask(g)
            # Decouple SIMD b_orig behind fresh scalar bo inside the loop body (re-linked on completeness exits!).
            bo = var(pfx + 'bo', mbits)
            hi_mask = ((1 << mbits) - 1) ^ ((1 << w_win) - 1)
            dw = S.sub(self.w, base_off)
            # Move prior H/N SIMD constraints out of g.pc while inside the tzcnt loop (re-attached on completeness!).
            scalar_pc = [c for c in st.pc if not (S.variables(c) & self._arr_names)]
            simd_pc = [c for c in st.pc if S.variables(c) & self._arr_names]
            g.saved_simd_pc = getattr(st, 'saved_simd_pc', ()) + tuple(simd_pc)
            tz_lim = rem_lim if rem_lim is not None else const(64, w_win)
            g.pc = scalar_pc + [
                S.not_(S.is_zero(b_cur)),
                S.is_zero(S.band(b_cur, S.bnot(bo))),
                S.ult(S.zext(X.tzcnt(b_cur), 64) if mbits < 64 else X.tzcnt(b_cur), tz_lim),
                S.or_(S.not_(S.and_(self.w_valid, in_win(base_off), bit_set(bo, dw))), bit_set(b_cur, dw)),
            ]
            if low_m is not None:
                g.pc.append(S.is_zero(S.band(bo, S.bnot(low_m))))
            elif hi_mask:
                g.pc.append(S.is_zero(S.band(bo, const(mbits, hi_mask))))
            g.saved_ranges = tuple(self._candidate_ranges(st))
            g.tz_mask_vars = getattr(st, 'tz_mask_vars', frozenset()) | S.variables(bo) | S.variables(b_cur)
            g.tz_links = getattr(st, 'tz_links', ()) + ((bo, b_orig, b_cur, base_off, w_win, mbits),)
            regions = {}
            if disps:
                rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
                g.regions[-1] = (X.RSP0, havoc_stack_slots(st.regions[-1][1], rsp_off, disps, pfx))
                regions[len(g.regions) - 1] = tuple((rsp_off + d, rsp_off + d + 8) for d in disps)
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': regions}

        return LoopSpec(info['body'], chk, hav)

    def _build_scalar(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        j_inc = next(j for j in bj if j['mnemonic'] == 'inc')
        r_h = X.GPR[j_inc['ops'][0]['reg']][0]
        j_cmp = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register'
                     and j['ops'][1]['kind'] == 'Register')
        c0, c1 = X.GPR[j_cmp['ops'][0]['reg']][0], X.GPR[j_cmp['ops'][1]['reg']][0]
        r_last = c1 if c0 == r_h else c0
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            h_off = S.sub(st.gpr[r_h], self.hay)
            span = S.sub(self.hl, self.nl)
            tag = 'scalar_%x_%s' % (head, 'step' if back else 'base')
            st_chk = st.copy()
            if back:
                st_chk.pc = st.pc + self.m_witnesses(st) + self.tz_link_eqs(st)
            prover.prove(st_chk, [
                ('%s: h <= last' % tag, [S.not_(S.ule(h_off, span))]),
                ('%s: last == hay + span' % tag, [S.not_(S.eq(st.gpr[r_last], S.add(self.hay, span)))]),
                ('%s: completeness h - hay <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]),
            ], self.show() + [h_off])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'sc%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            g.gpr[r_h] = S.add(self.hay, h_off)
            g.saved_ranges = ()
            g.tz_links = ()
            if len(info['body']) > 12:
                g.used_eq = True
            span = S.sub(self.hl, self.nl)
            g.pc = list(st.pc) + [
                S.ule(h_off, span),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def obligations(self, st):
        rax = st.gpr['rax']
        found = S.not_(S.is_zero(rax))
        pos = S.sub(rax, self.hay)
        out = [
            ('when found, answer inside [hay, hay + hl - nl]',
             [found, S.not_(S.and_(S.ule(self.nl, self.hl), S.ule(self.hay, rax), S.ule(pos, S.sub(self.hl, self.nl))))]),
        ]
        out += self._soundness_obs(st, found, pos)
        out += self._completeness_obs(st, 'when found, no earlier match w < pos (completeness)',
                                      [found, self.w_valid, S.ult(self.w, pos)], pos=pos)
        out += self._completeness_obs(st, 'when null, no match w exists in H[0..hl) (completeness)',
                                      [S.not_(found), self.w_valid])
        return out, self.show() + [rax]

    def show(self):
        return [self.hay, self.hl, self.n, self.nl, self.w, self.sj]


class MemmemLong(MemmemBase):
    """Formal proof of memmem_long (SSE2, AVX2, EVEX, EVEX-512) for arbitrary lengths."""
    min_nl = 3

    def setup(self, a, align):
        self.W = func_vec_width(self.image, self.entry)
        self.min_span = self.W - 1
        return self._init_common(a, align)

    def _pair_of(self, st):
        if hasattr(st, 'mm_pair'):
            return st.mm_pair
        if hasattr(self, '_i1_disp'):
            stk = st.regions[-1][1]
            rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
            base = self._frame_off if rsp_off >= 0 else rsp_off
            return (read_u64(stk, const(64, (base + self._i1_disp) & S.mask(64))),
                    read_u64(stk, const(64, (base + self._i2_disp) & S.mask(64))))
        return const(64, 0), S.sub(self.nl, const(64, 1))

    def contracts(self, img, entry):
        c = {t: self.c_two_way for t in find_targets(img, entry, ('two_way',))}
        if hasattr(self, 'W'):
            self._init_long_meta(img, entry)
            if self._pair_join_pc is not None:
                c[self._pair_join_pc] = self.c_pair_join
            if self._w_join_pc is not None:
                c[self._w_join_pc] = self.c_w_join
            if self._ov_join_pc is not None:
                c[self._ov_join_pc] = self.c_ov_join
        return c

    def _init_long_meta(self, img, entry):
        if hasattr(self, '_w_join_pc'):
            return
        loops = natural_loops(img, entry)
        insns_all = func_insns(img, entry)
        pair_disps = []
        self._pair_join_pc = None
        self._pair_join_done = False
        pcs = sorted(insns_all)
        for idx, pc in enumerate(pcs[:-1]):
            j0, j1 = insns_all[pc], insns_all[pcs[idx + 1]]
            if j0['mnemonic'] == 'mov' and j0['ops'][1]['kind'] == 'Memory' and j0['ops'][1]['mem'].get('base') == 'rsp' \
                    and j0['ops'][0]['kind'] == 'Register':
                r = X.GPR[j0['ops'][0]['reg']][0]
                if j1['mnemonic'] in ('movzb', 'vpbroadcastb') and j1['ops'][1]['kind'] == 'Memory' \
                        and j1['ops'][1]['mem'].get('base') == 'rdx' \
                        and j1['ops'][1]['mem'].get('index') not in (None, 'none') \
                        and X.GPR[j1['ops'][1]['mem']['index']][0] == r:
                    if self._pair_join_pc is None:
                        self._pair_join_pc = pc
                    pair_disps.append(j0['ops'][1]['mem'].get('disp', 0))
        if len(pair_disps) < 2:
            raise P.Failure('memmem_long: could not find i1/i2 stack slots (%r)' % pair_disps)
        self._i1_disp, self._i2_disp = pair_disps[0], pair_disps[1]
        frame_off = 0
        pushed_regs = []
        for pc in pcs[:12]:
            j = insns_all[pc]
            if j['mnemonic'] == 'push':
                frame_off -= 8
                pushed_regs.append(X.GPR[j['ops'][0]['reg']][0])
            elif j['mnemonic'] == 'sub' and j['ops'][0].get('reg') == 'rsp' and j['ops'][1]['kind'] == 'Immediate':
                frame_off -= j['ops'][1]['imm']
            else:
                break
        self._frame_off = frame_off
        self._pushed_regs = tuple(pushed_regs)
        r_nl = None
        pro_disps = []
        for pc in pcs[:20]:
            j = insns_all[pc]
            if r_nl is None and j['mnemonic'] == 'sub' and j['ops'][0].get('reg') == 'rax' \
                    and j['ops'][1]['kind'] == 'Register':
                r_nl = X.GPR[j['ops'][1]['reg']][0]
            if j['mnemonic'] == 'mov' and j['ops'][0]['kind'] == 'Memory' \
                    and j['ops'][0]['mem'].get('base') == 'rsp' and len(pro_disps) < 2:
                pro_disps.append(j['ops'][0]['mem'].get('disp', 0))
        if r_nl is None or len(pro_disps) < 2:
            raise P.Failure('memmem_long: could not parse prologue r_nl=%r disps=%r' % (r_nl, pro_disps))
        self._r_nl = r_nl
        self._last_disp, self._lim_disp = pro_disps[0], pro_disps[1]
        # Locate W_join PC (ja exit of simd2w) and (r_p1, r_p2_exit) registers live into W-block!
        self._w_join_pc = None
        self._w_join_done = set()
        step = 2 * self.W
        for head, info in sorted(loops.items()):
            bj = [info['insns'][pc] for pc in sorted(info['body'])]
            mns = [j['mnemonic'] for j in bj]
            if any(m in mns for m in ('pcmpeqb', 'vpcmpeqb', 'vpternlogd')):
                stepped = []
                for j in bj:
                    if j['mnemonic'] in ('add', 'sub') and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Immediate':
                        v = -j['ops'][1]['imm'] if j['mnemonic'] == 'sub' else j['ops'][1]['imm']
                        if v == step:
                            r = X.GPR[j['ops'][0]['reg']][0]
                            if r not in stepped:
                                stepped.append(r)
                r_p1 = stepped[0]
                for j in bj:
                    if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Register':
                        c0, c1 = X.GPR[j['ops'][0]['reg']][0], X.GPR[j['ops'][1]['reg']][0]
                        if c0 in stepped and c1 not in stepped:
                            r_p1 = c0
                        elif c1 in stepped and c0 not in stepped:
                            r_p1 = c1
                        nxt = info['insns'].get(j['offset'] + j['len'])
                        if nxt and nxt['mnemonic'] == 'ja':
                            self._w_join_pc = nxt['branch_target']
                r_p2 = stepped[1] if stepped[0] == r_p1 else stepped[0]
                r_p2_exit = r_p2
                for j in bj:
                    if j['mnemonic'] == 'lea' and j['ops'][1]['kind'] == 'Memory' \
                            and j['ops'][1]['mem'].get('base') == r_p2 and j['ops'][1]['mem'].get('disp') == step:
                        r_p2_exit = X.GPR[j['ops'][0]['reg']][0]
                self._w_join_regs = (r_p1, r_p2_exit)
                break
        # Locate overlap tail entry (right after `if h <= last:` ja) and its live h register.
        self._ov_join_pc = None
        self._ov_join_done = set()
        for idx, pc in enumerate(pcs):
            if insns_all[pc]['mnemonic'] in ('shl', 'shlx'):
                for k in range(idx - 1, max(0, idx - 25), -1):
                    if insns_all[pcs[k]]['mnemonic'] == 'ja':
                        sub_j = next(insns_all[pcs[m]] for m in range(idx - 1, k, -1) if insns_all[pcs[m]]['mnemonic'] == 'sub')
                        self._ov_join_pc = pcs[k + 1]
                        self._ov_join_r = X.GPR[sub_j['ops'][0]['reg']][0]
                        break
                break

    def c_pair_join(self, prover, st):
        # Join-point cut right after pick_rare_pair (collapses all 3 pair-selection branches & drops BYTE_RANK arrays!).
        stk = st.regions[-1][1]
        i1 = read_u64(stk, self._slot_off(st, self._i1_disp))
        i2 = read_u64(stk, self._slot_off(st, self._i2_disp))
        span = S.sub(self.hl, self.nl)
        lim_off = S.sub(span, const(64, self.W - 1))
        frame_c = const(64, self._frame_off & S.mask(64))
        obs = [
            ('pair_join: rsp == RSP0 + frame_off', [S.not_(S.eq(st.gpr['rsp'], S.add(X.RSP0, frame_c)))]),
            ('pair_join: rdi == hay', [S.not_(S.eq(st.gpr['rdi'], self.hay))]),
            ('pair_join: rdx == n', [S.not_(S.eq(st.gpr['rdx'], self.n))]),
            ('pair_join: rax == span', [S.not_(S.eq(st.gpr['rax'], span))]),
            ('pair_join: r_nl == nl', [S.not_(S.eq(st.gpr[self._r_nl], self.nl))]),
            ('pair_join: last slot == hay + span',
             [S.not_(S.eq(read_u64(stk, self._slot_off(st, self._last_disp)), S.add(self.hay, span)))]),
            ('pair_join: limit slot == hay + lim_off',
             [S.not_(S.eq(read_u64(stk, self._slot_off(st, self._lim_disp)), S.add(self.hay, lim_off)))]),
            ('pair_join: ret addr preserved',
             [S.not_(S.eq(read_u64(stk, const(64, 0)), const(64, X.RET_MARK)))]),
            ('pair_join: i1 < nl and i2 < nl', [S.not_(S.and_(S.ult(i1, self.nl), S.ult(i2, self.nl)))]),
        ]
        for k, r in enumerate(self._pushed_regs):
            slot = const(64, (-8 * (k + 1)) & S.mask(64))
            obs.append(('pair_join: saved %s preserved' % r, [S.not_(S.eq(read_u64(stk, slot), var('init_' + r, 64)))]))
        prover.prove(st, obs, self.show() + [i1, i2])
        if self._pair_join_done:
            return True
        self._pair_join_done = True
        g = st.copy()
        live = {'rsp', 'rdi', 'rdx', 'rax', self._r_nl}
        dead_gprs = sorted({v[0] for v in X.GPR.values()} - live)
        havoc_regs(g, 'pj_', dead_gprs, (), ())
        g.gpr['rsp'] = S.add(X.RSP0, frame_c)
        g.gpr['rdi'] = self.hay
        g.gpr['rdx'] = self.n
        g.gpr['rax'] = span
        g.gpr[self._r_nl] = self.nl
        pi1, pi2 = var('pj_i1', 64), var('pj_i2', 64)
        gstk = write_u64(S.mem_var('pj_stk'), const(64, 0), const(64, X.RET_MARK))
        for k, r in enumerate(self._pushed_regs):
            slot = const(64, (-8 * (k + 1)) & S.mask(64))
            gstk = write_u64(gstk, slot, var('init_' + r, 64))
        gstk = write_u64(gstk, const(64, (self._frame_off + self._last_disp) & S.mask(64)), S.add(self.hay, span))
        gstk = write_u64(gstk, const(64, (self._frame_off + self._lim_disp) & S.mask(64)), S.add(self.hay, lim_off))
        gstk = write_u64(gstk, const(64, (self._frame_off + self._i1_disp) & S.mask(64)), pi1)
        gstk = write_u64(gstk, const(64, (self._frame_off + self._i2_disp) & S.mask(64)), pi2)
        g.regions[-1] = (X.RSP0, gstk)
        g.mm_pair = (pi1, pi2)
        g.loads, g.aligned, g.stores, g.requires = [], [], [], []
        g.pc = [S.ult(pi1, self.nl), S.ult(pi2, self.nl)]
        succ = prover.mach.step(g)
        for s_nxt, cond in succ:
            if cond is not S.TRUE:
                s_nxt.pc.append(cond)
            prover.works[-1].append(s_nxt)
        return True

    def c_w_join(self, prover, st):
        # Join-point cut before the W-block + overlap tail (collapses all simd2w exits & skip paths cleanly!).
        r_p1, r_p2_exit = self._w_join_regs
        stk = st.regions[-1][1]
        i1 = read_u64(stk, self._slot_off(st, self._i1_disp))
        i2 = read_u64(stk, self._slot_off(st, self._i2_disp))
        st.mm_pair = (i1, i2)
        p1_off = S.sub(st.gpr[r_p1], self.hay)
        p2_off = S.sub(st.gpr[r_p2_exit], self.hay)
        h_off = S.sub(p1_off, i1)
        span = S.sub(self.hl, self.nl)
        lim_off = S.sub(span, const(64, self.W - 1))
        tz_drop = self._arr_names | getattr(st, 'tz_mask_vars', frozenset())
        clean_pc = [c for c in st.pc if not (S.variables(c) & tz_drop)]
        off_pc = self._offset_pc(prover, st, clean_pc)
        st_off = st.copy()
        st_off.pc = off_pc
        w_lim_q1 = [S.not_(S.ule(h_off, S.add(h_off, const(64, self.W))))]
        w_lim_q2 = [S.not_(S.ult(lim_off, S.add(h_off, const(64, self.W))))]
        obs = [
            ('w_join: i1 < nl', [S.not_(S.ult(i1, self.nl))]),
            ('w_join: i2 < nl', [S.not_(S.ult(i2, self.nl))]),
            ('w_join: p2 == hay + h_off + i2', [S.not_(S.eq(p2_off, S.add(h_off, i2)))]),
            ('w_join: h_off <= span + 1', [S.not_(S.ule(h_off, S.add(span, const(64, 1))))]),
        ]
        for lbl, q in (('w_join: h_off + W no-wrap', w_lim_q1), ('w_join: limit < h_off + W', w_lim_q2)):
            if self.solver.check(*off_pc, *q, timeout=2) == 'unsat':
                prover.prove(st_off, [(lbl, q)], self.show() + [h_off, i1, i2])
            else:
                obs.append((lbl, q))
        obs += self._completeness_obs(st, 'w_join: completeness h_off <= w', [self.w_valid, S.ult(self.w, h_off)])
        prover.prove(st, obs, self.show() + [h_off, i1, i2])
        key = (i1.id, i2.id)
        if key in self._w_join_done:
            return True
        self._w_join_done.add(key)
        g = st.copy()
        gh_off = var('wj%d_hoff' % len(self._w_join_done), 64)
        g.gpr[r_p1] = S.add(self.hay, S.add(gh_off, i1))
        g.gpr[r_p2_exit] = S.add(self.hay, S.add(gh_off, i2))
        g.mm_pair = (i1, i2)
        g.saved_ranges = ()
        g.saved_simd_pc = ()
        g.tz_mask_vars = frozenset()
        g.tz_links = ()
        g.eq8_is = ()
        g.loads, g.aligned, g.stores, g.requires = [], [], [], []
        base_pc = [
            S.ult(i1, self.nl), S.ult(i2, self.nl),
            S.ule(gh_off, S.add(span, const(64, 1))),
            S.ule(gh_off, S.add(gh_off, const(64, self.W))),
            S.ult(lim_off, S.add(gh_off, const(64, self.W))),
            S.or_(S.not_(self.w_valid), S.ule(gh_off, self.w)),
        ]
        # Case-split gh_off <= lim_off vs lim_off < gh_off at the offset level (cancels hay from 64-bit carry chains!).
        # On the gh_off <= lim_off branch, pre-prove gh_off + i1/i2 <= hl - W so early() loads discharge in 0.02s.
        w_bounds = [
            S.ule(gh_off, S.add(gh_off, i1)), S.ule(S.add(gh_off, i1), S.sub(self.hl, const(64, self.W))),
            S.ule(gh_off, S.add(gh_off, i2)), S.ule(S.add(gh_off, i2), S.sub(self.hl, const(64, self.W))),
        ]
        st_wb = g.copy()
        st_wb.pc = [S.ult(i1, self.nl), S.ult(i2, self.nl), S.ule(gh_off, lim_off)]
        prover.prove(st_wb, [
            ('w_join: gh_off + i1 no-wrap', [S.not_(w_bounds[0])]),
            ('w_join: gh_off + i1 <= hl - W', [S.not_(w_bounds[1])]),
            ('w_join: gh_off + i2 no-wrap', [S.not_(w_bounds[2])]),
            ('w_join: gh_off + i2 <= hl - W', [S.not_(w_bounds[3])]),
        ], self.show() + [gh_off, i1, i2])
        for br_cond, extra in ((S.ule(gh_off, lim_off), w_bounds), (S.ult(lim_off, gh_off), [])):
            gb = g.copy()
            gb.pc = base_pc + [br_cond] + extra
            succ = prover.mach.step(gb)
            for s_nxt, cond in succ:
                if cond is not S.TRUE:
                    s_nxt.pc.append(cond)
                prover.works[-1].append(s_nxt)
        return True

    def c_ov_join(self, prover, st):
        # Join-point cut at entry of overlap tail (collapses W-block exits and removes hay+limit from PC!).
        stk = st.regions[-1][1]
        i1 = read_u64(stk, self._slot_off(st, self._i1_disp))
        i2 = read_u64(stk, self._slot_off(st, self._i2_disp))
        st.mm_pair = (i1, i2)
        h_off = S.sub(st.gpr[self._ov_join_r], self.hay)
        span = S.sub(self.hl, self.nl)
        lim_off = S.sub(span, const(64, self.W - 1))
        tz_drop = self._arr_names | getattr(st, 'tz_mask_vars', frozenset())
        clean_pc = [c for c in st.pc if not (S.variables(c) & tz_drop)]
        off_pc = self._offset_pc(prover, st, clean_pc)
        st_off = st.copy()
        st_off.pc = off_pc
        obs = []
        for lbl, q in (('ov_join: limit < h_off', [S.not_(S.ult(lim_off, h_off))]),
                       ('ov_join: h_off <= span', [S.not_(S.ule(h_off, span))])):
            if self.solver.check(*off_pc, *q, timeout=2) == 'unsat':
                prover.prove(st_off, [(lbl, q)], self.show() + [h_off, i1, i2])
            else:
                obs.append((lbl, q))
        obs += self._completeness_obs(st, 'ov_join: completeness h_off <= w', [self.w_valid, S.ult(self.w, h_off)])
        prover.prove(st, obs, self.show() + [h_off, i1, i2])
        key = (i1.id, i2.id)
        if key in self._ov_join_done:
            return True
        self._ov_join_done.add(key)
        g = st.copy()
        ov_hoff = var('ovj%d_hoff' % len(self._ov_join_done), 64)
        g.gpr[self._ov_join_r] = S.add(self.hay, ov_hoff)
        g.mm_pair = (i1, i2)
        g.saved_ranges = ()
        g.saved_simd_pc = ()
        g.tz_mask_vars = frozenset()
        g.tz_links = ()
        g.eq8_is = ()
        g.loads, g.aligned, g.stores, g.requires = [], [], [], []
        ov_bounds = [
            S.ule(lim_off, S.add(lim_off, i1)), S.ule(S.add(lim_off, i1), S.sub(self.hl, const(64, self.W))),
            S.ule(lim_off, S.add(lim_off, i2)), S.ule(S.add(lim_off, i2), S.sub(self.hl, const(64, self.W))),
        ]
        g.pc = [
            S.ult(i1, self.nl), S.ult(i2, self.nl),
            S.ult(lim_off, ov_hoff), S.ule(ov_hoff, span),
            S.or_(S.not_(self.w_valid), S.ule(ov_hoff, self.w)),
        ]
        st_ov = g.copy()
        st_ov.pc = [S.ult(i1, self.nl), S.ult(i2, self.nl)]
        prover.prove(st_ov, [
            ('ov_join: lim_off + i1 no-wrap', [S.not_(ov_bounds[0])]),
            ('ov_join: lim_off + i1 <= hl - W', [S.not_(ov_bounds[1])]),
            ('ov_join: lim_off + i2 no-wrap', [S.not_(ov_bounds[2])]),
            ('ov_join: lim_off + i2 <= hl - W', [S.not_(ov_bounds[3])]),
        ], self.show() + [ov_hoff, i1, i2])
        g.pc += ov_bounds
        succ = prover.mach.step(g)
        for s_nxt, cond in succ:
            if cond is not S.TRUE:
                s_nxt.pc.append(cond)
            prover.works[-1].append(s_nxt)
        return True

    def c_two_way(self, prover, st):
        # Tail call: two_way(h_cur + 2*W, last + nl, n, nl, false)
        h_arg, end_arg, n_arg, l_arg, grow_arg = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx'], st.gpr['rcx'], st.gpr['r8']
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None:
            raise P.Failure('memmem_long tail two_way not on hay: %r' % h_arg)
        obs = [
            ('tail two_way restores rsp', [S.not_(S.eq(st.gpr['rsp'], X.RSP0))]),
            ('tail two_way h_arg in [hay, hay + hl]', [S.not_(S.ule(h_off, self.hl))]),
            ('tail two_way end_arg == hay + hl', [S.not_(S.eq(end_arg, S.add(self.hay, self.hl)))]),
            ('tail two_way n_arg == n', [S.not_(S.eq(n_arg, self.n))]),
            ('tail two_way l_arg == nl', [S.not_(S.eq(l_arg, self.nl))]),
            ('tail two_way grow_arg == 0', [S.not_(S.is_zero(S.extract(grow_arg, 31, 0)))]),
        ]
        obs += self._completeness_obs(st, 'tail two_way no earlier match before h_arg',
                                      [self.w_valid, S.ult(self.w, h_off)])
        prover.prove(st, obs, self.show() + [h_off])
        return True

    def loop_specs(self, img, entry):
        self._init_long_meta(img, entry)
        loops = natural_loops(img, entry)
        specs = {}
        for head, info in sorted(loops.items()):
            bj = [info['insns'][pc] for pc in sorted(info['body'])]
            j0 = info['insns'][head]
            mns = [j['mnemonic'] for j in bj]
            if any(j['mnemonic'] == 'lea' and j['ops'][1]['kind'] == 'Memory' and j['ops'][1]['mem'].get('rip_rel')
                   and j['offset'] + j['len'] + j['ops'][1]['mem']['disp'] == self.br_addr for j in bj):
                specs[head] = self._build_pick_rare(head, info)
            elif j0['mnemonic'] == 'tzcnt':
                specs[head] = self._build_tzcnt(head, info)
            elif len(info['body']) == 6 and any(j['mnemonic'] == 'cmp' and j['ops'][1]['kind'] == 'Memory'
                                                and j['ops'][1]['mem'].get('size') == 8 for j in bj):
                specs[head] = self._build_eq8(head, info)
            elif any(m in mns for m in ('pcmpeqb', 'vpcmpeqb', 'vpternlogd')):
                specs[head] = self._build_long_simd2w(head, info)
            else:
                raise P.Failure('memmem_long: unexpected loop at %#x (%s)' % (head, mns[:8]))
        return specs

    def _build_long_simd2w(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        step = 2 * self.W
        stepped = []
        for j in bj:
            if j['mnemonic'] in ('add', 'sub') and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Immediate':
                v = j['ops'][1]['imm']
                if j['mnemonic'] == 'sub':
                    v = -v
                if v == step:
                    r = X.GPR[j['ops'][0]['reg']][0]
                    if r not in stepped:
                        stepped.append(r)
        if len(stepped) != 2:
            raise P.Failure('memmem_long simd2w: expected 2 stepped regs, got %r' % stepped)
        # r_p1 is the one compared against p1_lim2 in the loop latch (`cmpq %tmp, %r_p1; ja`).
        r_p1 = None
        for j in bj:
            if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Register':
                c0, c1 = X.GPR[j['ops'][0]['reg']][0], X.GPR[j['ops'][1]['reg']][0]
                if c0 in stepped and c1 not in stepped:
                    r_p1 = c0
                elif c1 in stepped and c0 not in stepped:
                    r_p1 = c1
        if r_p1 is None:
            r_p1 = stepped[0]
        r_p2 = stepped[1] if stepped[0] == r_p1 else stepped[0]
        gprs, vecs, ks, disps = written_in_body(info)

        def chk(prover, st, hit, back):
            stk = st.regions[-1][1]
            i1 = read_u64(stk, self._slot_off(st, self._i1_disp))
            i2 = read_u64(stk, self._slot_off(st, self._i2_disp))
            st.mm_pair = (i1, i2)
            p1_off = S.sub(st.gpr[r_p1], self.hay)
            p2_off = S.sub(st.gpr[r_p2], self.hay)
            h_off = S.sub(p1_off, i1)
            span = S.sub(self.hl, self.nl)
            lim2 = S.sub(span, const(64, 2 * self.W - 1))
            tag = 'simd2w_%s' % ('step' if back else 'base')
            tz_drop = self._arr_names | getattr(st, 'tz_mask_vars', frozenset())
            clean_pc = [c for c in st.pc if not (S.variables(c) & tz_drop)]
            off_pc = self._offset_pc(prover, st, clean_pc)
            st_off = st.copy()
            st_off.pc = off_pc
            lim2_q1 = [S.not_(S.ule(const(64, 2 * self.W - 1), span))]
            lim2_q2 = [S.not_(S.ule(h_off, lim2))]
            obs = [
                ('%s: i1 < nl' % tag, [S.not_(S.ult(i1, self.nl))]),
                ('%s: i2 < nl' % tag, [S.not_(S.ult(i2, self.nl))]),
                ('%s: p2 == hay + h_off + i2' % tag, [S.not_(S.eq(p2_off, S.add(h_off, i2)))]),
            ]
            for lbl, q in (('%s: 2*W - 1 <= span' % tag, lim2_q1), ('%s: h_off <= span - (2*W - 1)' % tag, lim2_q2)):
                if self.solver.check(*off_pc, *q, timeout=2) == 'unsat':
                    prover.prove(st_off, [(lbl, q)], self.show() + [h_off, i1, i2])
                else:
                    obs.append((lbl, q))
            if back:
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag,
                                              [self.w_valid, S.ult(self.w, h_off)])
            else:
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
            prover.prove(st, obs, self.show() + [h_off, i1, i2])
            # Modus Ponens: derive the 4 pointer-range bounds directly from the proved loop facts (0.002s, zero hay/arrays).
            st_bnd = st.copy()
            st_bnd.pc = [
                S.ult(i1, self.nl), S.ult(i2, self.nl),
                S.eq(p2_off, S.add(h_off, i2)),
                S.ule(const(64, 2 * self.W - 1), span), S.ule(h_off, lim2),
            ]
            prover.prove(st_bnd, [
                ('%s: h_off + i1 no-wrap' % tag, [S.not_(S.ule(h_off, p1_off))]),
                ('%s: h_off + i1 <= hl - 2*W' % tag, [S.not_(S.ule(p1_off, S.sub(self.hl, const(64, 2 * self.W))))]),
                ('%s: h_off + i2 no-wrap' % tag, [S.not_(S.ule(h_off, p2_off))]),
                ('%s: h_off + i2 <= hl - 2*W' % tag, [S.not_(S.ule(p2_off, S.sub(self.hl, const(64, 2 * self.W))))]),
            ], self.show() + [h_off, i1, i2])
            return (i1, i2)

        def hav(prover, st, ctx):
            i1, i2 = ctx
            g = st.copy()
            pfx = 's2w%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            g.gpr[r_p1] = S.add(self.hay, S.add(h_off, i1))
            g.gpr[r_p2] = S.add(self.hay, S.add(h_off, i2))
            g.mm_pair = (i1, i2)
            g.saved_ranges = ()
            g.tz_links = ()
            span = S.sub(self.hl, self.nl)
            lim2 = S.sub(span, const(64, 2 * self.W - 1))
            g.pc = list(st.pc) + [
                S.ule(const(64, 2 * self.W - 1), span),
                S.ule(h_off, lim2),
                S.ule(h_off, S.add(h_off, i1)), S.ule(S.add(h_off, i1), S.sub(self.hl, const(64, 2 * self.W))),
                S.ule(h_off, S.add(h_off, i2)), S.ule(S.add(h_off, i2), S.sub(self.hl, const(64, 2 * self.W))),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            regions = {}
            if disps:
                rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
                g.regions[-1] = (X.RSP0, havoc_stack_slots(st.regions[-1][1], rsp_off, disps, pfx))
                regions[len(g.regions) - 1] = tuple((rsp_off + d, rsp_off + d + 8) for d in disps)
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': regions}

        return LoopSpec(info['body'], chk, hav)


class MemmemScan(MemmemBase):
    """Formal proof of memmem_scan (SSE2, AVX2, EVEX, EVEX-512) for arbitrary lengths."""
    table_slots = ('memchr',)

    def setup(self, a, align):
        return self._init_common(a, align)

    def _pair_of(self, st):
        # On nl == 2 paths, loads use literal offset +1 rather than nl - 1.
        if hasattr(self, 'solver') and self.solver.check(*st.pc, S.not_(S.eq(self.nl, const(64, 2))), timeout=2) == 'unsat':
            return const(64, 0), const(64, 1)
        return const(64, 0), S.sub(self.nl, const(64, 1))

    def contracts(self, img, entry):
        return {t: self.c_memmem_long for t in find_targets(img, entry, ('memmem_long',))}

    def c_memchr(self, prover, st, slot='memchr'):
        # Tail call: str_table.memchr(h, n[0], hl) when nl == 1 and hl >= 1.
        h_arg, c_arg, cnt_arg = st.gpr['rdi'], S.extract(st.gpr['rsi'], 7, 0), st.gpr['rdx']
        prover.prove(st, [
            ('tail memchr restores rsp', [S.not_(S.eq(st.gpr['rsp'], X.RSP0))]),
            ('tail memchr only when nl == 1', [S.not_(S.eq(self.nl, const(64, 1)))]),
            ('tail memchr h_arg == hay', [S.not_(S.eq(h_arg, self.hay))]),
            ('tail memchr byte == N[0]', [S.not_(S.eq(c_arg, self.nbyte(const(64, 0))))]),
            ('tail memchr count == hl', [S.not_(S.eq(cnt_arg, self.hl))]),
        ], self.show())
        return True

    def c_memmem_long(self, prover, st):
        # Tail call: memmem_long(h, hl, n, nl) when nl >= 3 and hl - nl >= W - 1.
        h_arg, hl_arg, n_arg, nl_arg = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx'], st.gpr['rcx']
        prover.prove(st, [
            ('tail memmem_long restores rsp', [S.not_(S.eq(st.gpr['rsp'], X.RSP0))]),
            ('tail memmem_long h_arg == hay', [S.not_(S.eq(h_arg, self.hay))]),
            ('tail memmem_long hl_arg == hl', [S.not_(S.eq(hl_arg, self.hl))]),
            ('tail memmem_long n_arg == n', [S.not_(S.eq(n_arg, self.n))]),
            ('tail memmem_long nl_arg == nl', [S.not_(S.eq(nl_arg, self.nl))]),
            ('tail memmem_long nl >= 3', [S.ult(self.nl, const(64, 3))]),
            ('tail memmem_long span >= W - 1', [S.not_(S.and_(S.ule(self.nl, self.hl), S.ule(const(64, self.W - 1), S.sub(self.hl, self.nl))))]),
        ], self.show())
        return True

    def loop_specs(self, img, entry):
        loops = natural_loops(img, entry)
        specs = {}
        for head, info in sorted(loops.items()):
            bj = [info['insns'][pc] for pc in sorted(info['body'])]
            j0 = info['insns'][head]
            mns = [j['mnemonic'] for j in bj]
            if j0['mnemonic'] == 'tzcnt':
                specs[head] = self._build_tzcnt(head, info)
            elif len(info['body']) == 6 and any(j['mnemonic'] == 'cmp' and j['ops'][1]['kind'] == 'Memory'
                                                and j['ops'][1]['mem'].get('size') == 8 for j in bj):
                specs[head] = self._build_eq8(head, info)
            elif any(m in mns for m in ('pcmpeqb', 'vpcmpeqb', 'vpternlogd')):
                specs[head] = self._build_scan_simd2w(head, info)
            elif any(j['mnemonic'] == 'inc' for j in bj):
                specs[head] = self._build_scalar(head, info)
            else:
                raise P.Failure('memmem_scan: unexpected loop at %#x (%s)' % (head, mns[:8]))
        return specs

    def _build_scan_simd2w(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        step = 2 * self.W
        r_h = None
        for j in bj:
            if j['mnemonic'] in ('add', 'sub') and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Immediate':
                v = -j['ops'][1]['imm'] if j['mnemonic'] == 'sub' else j['ops'][1]['imm']
                if v == step:
                    r_h = X.GPR[j['ops'][0]['reg']][0]
                    break
        if r_h is None:
            raise P.Failure('memmem_scan simd2w: could not find stepped h reg')
        gprs, vecs, ks, disps = written_in_body(info)

        def chk(prover, st, hit, back):
            h_off = S.sub(st.gpr[r_h], self.hay)
            span = S.sub(self.hl, self.nl)
            lim2 = S.sub(span, const(64, 2 * self.W - 1))
            tag = 'scan2w_%s' % ('step' if back else 'base')
            obs = [
                ('%s: nl == 2' % tag, [S.not_(S.eq(self.nl, const(64, 2)))]),
                ('%s: h_off <= span - (2*W - 1)' % tag, [S.not_(S.and_(S.ule(const(64, 2 * self.W - 1), span), S.ule(h_off, lim2)))]),
            ]
            if back:
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag,
                                              [self.w_valid, S.ult(self.w, h_off)])
            else:
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
            prover.prove(st, obs, self.show() + [h_off])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'sc2w%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            g.gpr[r_h] = S.add(self.hay, h_off)
            g.saved_ranges = ()
            g.tz_links = ()
            span = S.sub(self.hl, self.nl)
            lim2 = S.sub(span, const(64, 2 * self.W - 1))
            g.pc = list(st.pc) + [
                S.ule(const(64, 2 * self.W - 1), span),
                S.ule(h_off, lim2),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)


class StrstrBase(MemmemBase):
    """Shared inductive proof machinery for C-string strstr_page_scan, strstr_long, and strstr_scan."""
    _require_h_load = True

    def _init_strstr(self, a, align, min_nl=0, max_nl=None, with_out=False):
        self.W = func_vec_width(self.image, self.entry)
        self.base, self.hay, self.H = P.aligned_pointer('h', a, align)
        self.nbase, self.n, self.N = P.aligned_pointer('n', 0, 1)
        self._arr_names = S.variables(self.H) | S.variables(self.N)
        self.br_addr = self.image.symbols['_SKN6strstr9BYTE_RANKE']
        self.BR = S.mem_var('BYTE_RANK_mem')
        self.regions = [(self.base, self.H), (self.nbase, self.N), (const(64, self.br_addr), self.BR)]
        if with_out:
            self.out_base, self.out, self.OUT = P.aligned_pointer('out', 0, 8)
            self.out_reg_idx = len(self.regions)
            self.regions.append((self.out_base, self.OUT))
        self.hl = var('hl', 64)
        self.nl = var('nl', 64)
        self.w = var('w', 64)
        self.w_valid = var('w_valid', S.BOOL)
        self.sj = var('sj', 64)
        self.page_end = S.add(S.band(self.hay, const(64, ~0xfff & S.mask(64))), const(64, 4096))
        top = const(64, P.USER_HI)
        assume = [
            S.ule(const(64, P.USER_LO), self.hay), S.ult(self.hay, top),
            S.ult(self.hl, const(64, P.USER_HI - P.USER_LO - 1)),
            S.ule(S.add(self.hay, S.add(self.hl, const(64, 1))), top),
            S.ule(const(64, P.USER_LO), self.n), S.ult(self.n, top),
            S.ult(self.nl, const(64, P.USER_HI - P.USER_LO - 1)),
            S.ule(S.add(self.n, S.add(self.nl, const(64, 1))), top),
            S.is_zero(self.hbyte(self.hl)),
            S.is_zero(self.nbyte(self.nl)),
            S.or_(S.not_(self.w_valid),
                  S.and_(S.ule(self.nl, self.hl), S.ule(self.w, S.sub(self.hl, self.nl)))),
        ]
        if min_nl:
            assume.append(S.ule(const(64, min_nl), self.nl))
        if max_nl is not None:
            assume.append(S.ult(self.nl, const(64, max_nl)))
        if with_out:
            assume += [S.ule(const(64, P.USER_LO), self.out), S.ult(self.out, const(64, P.USER_HI - 8))]
        return assume

    def h_no_nul(self, idx):
        return S.or_(S.ule(self.hl, idx), S.not_(S.is_zero(self.hbyte(idx))))

    def n_no_nul(self, idx):
        return S.or_(S.ule(self.nl, idx), S.not_(S.is_zero(self.nbyte(idx))))

    def owner_of(self, addr):
        if hasattr(self, 'out'):
            off = X.offset_from(addr, self.out)
            if off is not None:
                return 'out', off, const(64, 8)
        if S.is_const(addr) and self.br_addr <= addr.val < self.br_addr + 256:
            return 'br', const(64, addr.val - self.br_addr), const(64, 256)
        off = X.offset_from(addr, const(64, self.br_addr))
        if off is not None:
            return 'br', off, const(64, 256)
        off = X.offset_from(addr, self.hay)
        if off is not None:
            return 'h', off, self.hl
        off = X.offset_from(addr, self.n)
        if off is not None:
            return 'n', off, S.add(self.nl, const(64, 1))
        return None, None, None

    def early(self, a, nb):
        kind, off, lim = self.owner_of(a)
        if kind is None:
            raise P.Failure('strstr load of unknown address %r' % a)
        if kind == 'h':
            if getattr(self, '_byte_safe_scalar', False) and isinstance(nb, int) and nb == 1:
                return S.ult(self.hl, off)
            last = P.last_of(a, nb)
            return S.and_(P.nonempty(nb),
                          S.or_(S.ult(last, a),
                                S.ult(P.page(a), P.page(self.hay)),
                                S.ult(P.page(S.add(self.hay, self.hl)), P.page(last))))
        return S.and_(P.nonempty(nb), S.not_(fits(off, const(64, nb), lim)))

    def early_store(self, e):
        a, nb, _, c = e[:4]
        if hasattr(self, 'out'):
            kind, off, lim = self.owner_of(a)
            if kind == 'out':
                return S.and_(c, P.nonempty(nb), S.not_(fits(off, const(64, nb), lim)))
        return c

    def _no_nul_obs(self, st, tag, target_off, extra_cond=()):
        """Prove extra_cond => target_off + nul_off <= hl using drained tzcnt windows and scanned SIMD windows."""
        nul_off = self.i1 if getattr(self, '_nul_at_i1', False) else const(64, 0)
        chk_off = S.add(target_off, nul_off) if getattr(self, '_nul_at_i1', False) else target_off
        cond = list(extra_cond) + [S.ult(self.hl, chk_off)]
        if self.solver.check(*st.pc, *cond, timeout=2) == 'unsat':
            return [(tag, cond)]
        tz_links = getattr(st, 'tz_links', ())
        saved_simd = list(getattr(st, 'saved_simd_pc', ()))
        obs = []
        drained_bases = set()
        for bo, b_orig, b_cur, base_off, w_win, mbits in tz_links:
            c_cur = X.tzcnt(b_cur)
            c64 = S.zext(c_cur, 64) if mbits < 64 else c_cur
            n_base = S.add(base_off, nul_off) if getattr(self, '_nul_at_i1', False) else base_off
            p_last = S.add(n_base, c64)
            b_next = S.band(b_cur, S.sub(b_cur, const(mbits, 1)))
            if self.solver.check(*st.pc, S.not_(S.is_zero(b_next)), timeout=2) == 'unsat':
                # Pure BV: drained mask with p_last != hl contradicts bit_set(b_cur, hl - n_base)!
                obs.append(('%s: drained mask b_next == 0' % tag, [S.not_(S.is_zero(b_next))]))
                need_simd = self.solver.check(*st.pc, *extra_cond, S.eq(self.hl, p_last), timeout=2) != 'unsat'
                obs.append(('%s: drained p_last != hl' % tag,
                            (saved_simd if need_simd else []) + list(extra_cond) + [S.eq(self.hl, p_last)]))
                obs.append(('%s: drained window excludes hl' % tag,
                            list(extra_cond) + [S.ule(n_base, self.hl), S.ult(S.sub(self.hl, n_base), const(64, w_win))]))
                drained_bases.add(base_off.id)
        ranges = self._candidate_ranges(st)
        fast_ranges = [(o, nb) for o, nb in ranges if o.id not in drained_bases]
        def n_win(o):
            if not getattr(self, '_nul_at_i1', False):
                return o
            # Avoid nested (a_off - i1) + i1 carry chains when o came directly from p1 = h + i1.
            if o.op == 'sub' and o.args[1].id == nul_off.id:
                return o.args[0]
            return S.add(o, nul_off)
        gap = list(cond) + [S.not_(S.ult(S.sub(self.hl, n_win(o)), const(64, nb))) for o, nb in ranges]
        gap_ok = False
        if ranges:
            tz_drop = self._arr_names | getattr(st, 'tz_mask_vars', frozenset())
            clean_pc = [c for c in st.pc if not (S.variables(c) & tz_drop)]
            if not any(S.variables(c) & tz_drop for c in gap):
                off_pc = self._offset_pc(self.solver.prover, st, clean_pc)
                if self.solver.check(*off_pc, *gap, timeout=2) == 'unsat':
                    st_gap = st.copy()
                    st_gap.pc = off_pc
                    self.solver.prover.prove(st_gap, [('%s (gap: hl covered by scanned windows)' % tag, gap)], self.show())
                    gap_ok = True
            if not gap_ok and self.solver.check(*st.pc, *gap, timeout=2) == 'unsat':
                obs.append(('%s (gap: hl covered by scanned windows)' % tag, gap))
                gap_ok = True
        if gap_ok:
            excl = [S.not_(S.ult(S.sub(self.hl, n_win(o)), const(64, nb))) for o, nb in ranges if o.id in drained_bases]
            simd_only = [c for c in st.pc if (S.variables(c) & self._arr_names) and not (S.variables(c) & getattr(st, 'tz_mask_vars', frozenset()))] + saved_simd
            for widx, (o, nb) in enumerate(fast_ranges):
                no = n_win(o)
                hits = [S.and_(S.eq(self.hl, S.add(no, const(64, j))), S.is_zero(self.hbyte(S.add(no, const(64, j)))))
                        for j in range(nb)]
                hit_chunks = [hits[i:i + 16] for i in range(0, len(hits), 16)]
                if simd_only and all(self.solver.check(*simd_only, S.or_(*ch), timeout=2) == 'unsat' for ch in hit_chunks):
                    st_win = st.copy()
                    st_win.pc = simd_only
                    win_obs = [('%s (hit window %d.%d)' % (tag, widx, ci), [S.or_(*ch)]) for ci, ch in enumerate(hit_chunks)]
                    self.solver.prover.prove(st_win, win_obs, self.show())
                else:
                    obs.append(('%s (hit window %d)' % (tag, widx), saved_simd + list(cond) + list(excl) + [S.or_(*hits)]))
                excl.append(S.not_(S.ult(S.sub(self.hl, no), const(64, nb))))
            return obs
        obs.append((tag, saved_simd + cond))
        return obs

    def _build_strstr_tzcnt(self, head, info, in_page_nl=False, head_sound=False):
        j0 = info['insns'][head]
        r_mask = X.GPR[j0['ops'][1]['reg']][0]
        mbits = j0['ops'][1]['size']
        r_idx = X.GPR[j0['ops'][0]['reg']][0]
        j1 = info['insns'][head + j0['len']]
        if j1['mnemonic'] == 'cmp':
            m = j1['ops'][0]['mem']
            disp = m.get('disp', 0)
        else:
            m = j1['ops'][1]['mem']
            disp = m.get('disp', 0)
            if j1['mnemonic'] == 'lea' and j1['ops'][0]['kind'] == 'Register':
                r_p = X.GPR[j1['ops'][0]['reg']][0]
                pc_cur = head + j0['len'] + j1['len']
                for _ in range(3):
                    jc = info['insns'].get(pc_cur)
                    if not jc:
                        break
                    if jc['mnemonic'] == 'cmp' and jc['ops'][0]['kind'] == 'Memory':
                        cm = jc['ops'][0]['mem']
                        if cm.get('base') == r_p or cm.get('index') == r_p:
                            disp += cm.get('disp', 0)
                            break
                    pc_cur += jc['len']
        r_h = X.GPR[m['base']][0] if X.GPR[m['index']][0] == r_idx else X.GPR[m['index']][0]
        gprs, vecs, ks, disps = written_in_body(info)

        def get_base(st):
            return S.add(st.gpr[r_h], const(64, disp))

        def get_mask(st):
            return S.extract(st.gpr[r_mask], mbits - 1, 0)

        def bit_set(mval, dw):
            return S.eq(S.extract(S.lshr(mval, S.extract(dw, mbits - 1, 0)), 0, 0), const(1, 1))

        def in_win(base_off, x):
            return S.and_(S.ule(base_off, x), S.ult(S.sub(x, base_off), const(64, self.W)))

        def nul_shift():
            return self.i1 if getattr(self, '_nul_at_i1', False) else const(64, 0)

        def chk(prover, st, hit, back):
            tag = 'stz_%x_%s' % (head, 'step' if back else 'base')
            b_now = get_mask(st)
            w_win = self.W
            hi_mask = ((1 << mbits) - 1) ^ ((1 << w_win) - 1)
            nsh = nul_shift()
            if not back:
                base_ptr = get_base(st)
                base_off = S.sub(base_ptr, self.hay)
                n_base = S.add(base_off, nsh) if getattr(self, '_nul_at_i1', False) else base_off
                obs = [
                    ('%s: mask != 0' % tag, [S.is_zero(b_now)]),
                    ('%s: base_off + nul_off <= hl' % tag, [S.not_(S.ule(n_base, self.hl))]),
                ]
                if in_page_nl:
                    obs.append(('%s: base + nl + W <= page_end' % tag,
                                [S.not_(S.ule(S.add(base_ptr, S.add(self.nl, const(64, w_win))), self.page_end))]))
                if hi_mask:
                    obs.append(('%s: mask high bits zero (>= %d)' % (tag, w_win),
                                [S.not_(S.is_zero(S.band(b_now, const(mbits, hi_mask))))]))
                # NUL coverage: if hl == n_base + j, bit j of b_now must be 1.
                nul_miss = [S.and_(S.eq(self.hl, S.add(n_base, const(64, j))), S.is_zero(extract_bit(b_now, j)))
                            for j in range(w_win)]
                obs.append(('%s: NUL byte covered by mask' % tag, [S.or_(*nul_miss)]))
                prover.prove(st, obs, self.show() + [base_off, b_now])
                if head_sound:
                    # Prove every set non-NUL bit in b_now matches N[0] and N[1] (bare/clean split, 0.01s!).
                    bad_lanes = [S.and_(S.not_(S.is_zero(extract_bit(b_now, j))),
                                        S.not_(S.is_zero(self.hbyte(S.add(base_off, const(64, j))))),
                                        S.or_(S.not_(S.eq(self.hbyte(S.add(base_off, const(64, j))), self.nbyte(const(64, 0)))),
                                              S.not_(S.eq(self.hbyte(S.add(base_off, const(64, j + 1))), self.nbyte(const(64, 1))))))
                                 for j in range(w_win)]
                    st_hs = st.copy()
                    st_hs.pc = [] if prover.solver.check(S.or_(*bad_lanes), bare=True, timeout=2) == 'unsat' else st.pc
                    prover.prove(st_hs, [('%s: set non-NUL bit matches N[0..2)' % tag, [S.or_(*bad_lanes)])], self.show())
                # Pure-BV lemmas (0.004s): ctz(b) < w_win and bit(b, k) => ctz(b) <= k.
                b_t = var('stz_b_%x' % head, mbits)
                k_t = var('stz_k_%x' % head, mbits)
                st_b = st.copy()
                st_b.pc = [S.not_(S.is_zero(b_t))] + ([S.is_zero(S.band(b_t, const(mbits, hi_mask)))] if hi_mask else [])
                prover.prove(st_b, [
                    ('%s: ctz(b) < %d' % (tag, w_win), [S.not_(S.ult(X.tzcnt(b_t), const(mbits, w_win)))]),
                    ('%s: bit(b, k) => ctz(b) <= k' % tag,
                     [S.ult(k_t, const(mbits, mbits)),
                      S.eq(S.extract(S.lshr(b_t, k_t), 0, 0), const(1, 1)),
                      S.ult(k_t, X.tzcnt(b_t))]),
                ], [b_t, k_t])
                return (b_now, base_off, w_win)
            b_orig, base_off, w_win = hit['ctx']
            b_prev = get_mask(hit['g'])
            b_expected = S.band(b_prev, S.sub(b_prev, const(mbits, 1)))
            c_prev = X.tzcnt(b_prev)
            c64 = S.zext(c_prev, 64) if mbits < 64 else c_prev
            p_off = S.add(base_off, c64)
            np_off = S.add(p_off, nsh) if getattr(self, '_nul_at_i1', False) else p_off
            prover.prove(st, [
                ('%s: mask != 0' % tag, [S.is_zero(b_now)]),
                ('%s: mask == b_prev & (b_prev - 1)' % tag, [S.not_(S.eq(b_now, b_expected))]),
                ('%s: non-NUL candidate p + nul_off != hl' % tag, [S.eq(self.hl, np_off)]),
            ], self.show() + [base_off, b_prev, b_now])
            dw_bv = var('dw_bv', mbits)
            st_bv = st.copy()
            st_bv.pc = [
                S.not_(S.is_zero(b_prev)),
                S.ult(dw_bv, const(mbits, mbits)),
                S.eq(S.extract(S.lshr(b_prev, dw_bv), 0, 0), const(1, 1)),
                S.is_zero(S.extract(S.lshr(b_expected, dw_bv), 0, 0)),
            ]
            prover.prove(st_bv, [
                ('%s: blsr clears only bit ctz(b_prev)' % tag, [S.not_(S.eq(dw_bv, c_prev))]),
            ], [b_prev, dw_bv])
            st_eq = st.copy()
            if head_sound:
                wits = [self.m_at_pos(p_off, const(64, 2))] + [self.m_at_pos(p_off, j) for j in getattr(st, 'mt_js', ())]
            else:
                wits = self.m_eq_witnesses_at(p_off, st)
            st_eq.pc = st.pc + wits
            prover.prove(st_eq, [
                ('%s: failed candidate w != base + ctz(b_prev)' % tag, [self.w_valid, S.eq(self.w, p_off)]),
            ], self.show() + [p_off])
            return None

        def hav(prover, st, ctx):
            b_orig, base_off, w_win = ctx
            nsh = nul_shift()
            n_base = S.add(base_off, nsh) if getattr(self, '_nul_at_i1', False) else base_off
            g = st.copy()
            pfx = 'stz%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            b_cur = get_mask(g)
            bo = var(pfx + 'bo', mbits)
            hi_mask = ((1 << mbits) - 1) ^ ((1 << w_win) - 1)
            c64 = S.zext(X.tzcnt(b_cur), 64) if mbits < 64 else X.tzcnt(b_cur)
            p_cur = S.add(base_off, c64)
            np_cur = S.add(p_cur, nsh) if getattr(self, '_nul_at_i1', False) else p_cur
            dw = S.sub(self.w, base_off)
            dw_nul = S.sub(self.hl, n_base)
            scalar_pc = [c for c in st.pc if not (S.variables(c) & self._arr_names)]
            simd_pc = [c for c in st.pc if S.variables(c) & self._arr_names]
            g.saved_simd_pc = getattr(st, 'saved_simd_pc', ()) + tuple(simd_pc)
            g.pc = scalar_pc + [
                S.not_(S.is_zero(b_cur)),
                S.is_zero(S.band(b_cur, S.bnot(bo))),
                S.ult(c64, const(64, w_win)),
                S.ule(np_cur, self.hl),
                S.or_(S.not_(in_win(n_base, self.hl)), bit_set(b_cur, dw_nul)),
                S.or_(S.not_(S.and_(self.w_valid, in_win(base_off, self.w), bit_set(bo, dw))), bit_set(b_cur, dw)),
            ]
            if hi_mask:
                g.pc.append(S.is_zero(S.band(bo, const(mbits, hi_mask))))
            if head_sound:
                g.pc += [
                    S.or_(S.is_zero(self.hbyte(p_cur)),
                          S.and_(S.eq(self.hbyte(p_cur), self.nbyte(const(64, 0))),
                                 S.eq(self.hbyte(S.add(p_cur, const(64, 1))), self.nbyte(const(64, 1))))),
                    self.h_no_nul(S.add(p_cur, const(64, 1))),
                    self.n_no_nul(const(64, 1)),
                ]
            g.saved_ranges = tuple(self._candidate_ranges(st))
            g.tz_mask_vars = getattr(st, 'tz_mask_vars', frozenset()) | S.variables(bo) | S.variables(b_cur)
            g.tz_links = getattr(st, 'tz_links', ()) + ((bo, b_orig, b_cur, base_off, w_win, mbits),)
            regions = {}
            if disps:
                rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
                g.regions[-1] = (X.RSP0, havoc_stack_slots(st.regions[-1][1], rsp_off, disps, pfx))
                regions[len(g.regions) - 1] = tuple((rsp_off + d, rsp_off + d + 8) for d in disps)
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': regions}

        return LoopSpec(info['body'], chk, hav)

    def _build_strstr_eq8(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        jm = next(j for j in bj if j['mnemonic'] == 'mov' and j['ops'][1]['kind'] == 'Memory')
        jl = next(j for j in bj if j['mnemonic'] == 'lea' and j['ops'][1]['kind'] == 'Memory')
        jc = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][1]['kind'] == 'Memory')
        r_n = X.GPR[jm['ops'][1]['mem']['base']][0]
        r_i = X.GPR[jm['ops'][1]['mem']['index']][0]
        r_h = X.GPR[jl['ops'][1]['mem']['base']][0]
        r_idx = X.GPR[jl['ops'][1]['mem']['index']][0]
        p_disp = jl['ops'][1]['mem'].get('disp', 0) + jc['ops'][1]['mem'].get('disp', 0)
        jend = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register'
                    and j['ops'][1]['kind'] == 'Register')
        e0, e1 = X.GPR[jend['ops'][0]['reg']][0], X.GPR[jend['ops'][1]['reg']][0]
        r_end = e1 if e0 == r_i else e0
        gprs, vecs, ks, _ = written_in_body(info)

        def p_expr(st):
            return S.add(S.add(st.gpr[r_h], st.gpr[r_idx]), const(64, p_disp))

        def chk(prover, st, hit, back):
            n_p, p, i, end = st.gpr[r_n], p_expr(st), st.gpr[r_i], st.gpr[r_end]
            p_off = S.sub(p, self.hay)
            tag = 'seq8_%x_%s' % (head, 'step' if back else 'base')
            obs = [
                ('%s: n == needle' % tag, [S.not_(S.eq(n_p, self.n))]),
                ('%s: nl > 16 and end == nl - 8' % tag, [S.not_(S.and_(S.ult(const(64, 16), self.nl), S.eq(end, S.sub(self.nl, const(64, 8)))))]),
                ('%s: 8 <= i < end' % tag, [S.not_(S.and_(S.ule(const(64, 8), i), S.ult(i, end)))]),
                ('%s: p_off <= hl and p + nl <= page_end' % tag,
                 [S.not_(S.and_(S.ule(p_off, self.hl), S.ule(S.add(p, self.nl), self.page_end)))]),
            ]
            if not back:
                obs.append(('%s: i == 8' % tag, [S.not_(S.eq(i, const(64, 8)))]))
                obs.append(('%s: H[p..p+8) == N[0..8)' % tag,
                            [S.or_(*[S.not_(S.eq(self.hbyte(S.add(p_off, const(64, k))), self.nbyte(const(64, k)))) for k in range(8)])]))
                prover.prove(st, obs, self.show() + [p_off, i])
                return None
            gi = hit['g'].gpr[r_i]
            obs.append(('%s: i == gi + 8' % tag, [S.not_(S.eq(i, S.add(gi, const(64, 8))))]))
            obs.append(('%s: H[p+gi..p+gi+8) == N[gi..gi+8)' % tag,
                        [S.or_(*[S.not_(S.eq(self.hbyte(S.add(p_off, S.add(gi, const(64, k)))),
                                             self.nbyte(S.add(gi, const(64, k))))) for k in range(8)])]))
            prover.prove(st, obs, self.show() + [p_off, i])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'seq8_%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            i, end = g.gpr[r_i], g.gpr[r_end]
            g.pc = list(st.pc) + [S.ule(const(64, 8), i), S.ult(i, end)]
            g.eq8_ih = (p_expr(g), i, False)
            g.eq8_is = getattr(st, 'eq8_is', ()) + (i,)
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)


class StrstrPageScan(StrstrBase):
    """Formal proof of strstr_page_scan (SSE2, AVX2, EVEX, EVEX-512) for arbitrary lengths."""
    min_nl = 3
    _require_h_load = False
    _nul_at_i1 = True

    def setup(self, a, align):
        assume = self._init_strstr(a, align, min_nl=3, max_nl=256, with_out=True)
        self.i1 = var('i1', 64)
        self.i2 = var('i2', 64)
        self.pair = S.bor(self.i1, S.shl(self.i2, const(64, 8)))
        self.slack = var('slack', 64)
        self._simd1w_done = False
        assume += [
            S.ult(self.i1, self.nl), S.ult(self.i2, self.nl),
            S.ult(self.i1, const(64, 256)), S.ult(self.i2, const(64, 256)),
            # Caller guarantees hay[0..nl-2] has no NUL (so i1 <= nl - 1 <= hl).
            S.ule(S.sub(self.nl, const(64, 1)), self.hl),
            S.ult(self.slack, const(64, 1 << 50)),
        ]
        return [self.hay, self.n, self.nl, self.pair, self.slack, self.out], assume

    def _pair_of(self, st):
        return self.i1, self.i2

    def loop_specs(self, img, entry):
        loops = natural_loops(img, entry)
        specs = {}
        self._written_2w = frozenset()
        for head, info in sorted(loops.items()):
            if len(info['body']) > 100:
                self._written_2w = written_in_body(info)[0]
        for head, info in sorted(loops.items()):
            bj = [info['insns'][pc] for pc in sorted(info['body'])]
            j0 = info['insns'][head]
            if j0['mnemonic'] == 'tzcnt':
                specs[head] = self._build_strstr_tzcnt(head, info, in_page_nl=True)
            elif len(info['body']) == 7 and any(j['mnemonic'] == 'cmp' and j['ops'][1]['kind'] == 'Memory'
                                                and j['ops'][1]['mem'].get('size') == 8 for j in bj):
                specs[head] = self._build_strstr_eq8(head, info)
            elif len(info['body']) > 100:
                specs[head] = self._build_page_simd(head, info, is_2w=True)
            elif len(info['body']) > 55:
                specs[head] = self._build_page_simd(head, info, is_2w=False)
            else:
                raise P.Failure('strstr_page_scan: unexpected loop at %#x (len=%d)' % (head, len(bj)))
        return specs

    def _build_page_simd(self, head, info, is_2w):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        step = 2 * self.W if is_2w else self.W
        stepped = []
        for j in bj:
            if j['mnemonic'] in ('add', 'sub') and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Immediate':
                v = -j['ops'][1]['imm'] if j['mnemonic'] == 'sub' else j['ops'][1]['imm']
                if v == step:
                    r = X.GPR[j['ops'][0]['reg']][0]
                    if r not in stepped:
                        stepped.append(r)
        gprs, vecs, ks, disps = written_in_body(info)
        # Only treat stack slots that are read-modify-written by `step` (via add/sub or lea step(r)) as stepped pointer slots.
        spilled_regs = set()
        stepped_disps = []
        pcs = sorted(info['body'])
        for idx, pc in enumerate(pcs):
            j = info['insns'][pc]
            r_in = r_out = None
            if j['mnemonic'] in ('add', 'sub') and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Immediate':
                v = -j['ops'][1]['imm'] if j['mnemonic'] == 'sub' else j['ops'][1]['imm']
                if v == step:
                    r_in = r_out = X.GPR[j['ops'][0]['reg']][0]
            elif j['mnemonic'] == 'lea' and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Memory':
                m = j['ops'][1]['mem']
                if m.get('base') not in (None, 'none') and m.get('index') in (None, 'none') and m.get('disp', 0) == step:
                    r_in = X.GPR[m['base']][0]
                    r_out = X.GPR[j['ops'][0]['reg']][0]
            if r_in is None:
                continue
            d_load = None
            for k in range(max(0, idx - 3), idx):
                jk = info['insns'][pcs[k]]
                if jk['mnemonic'] == 'mov' and jk['ops'][0]['kind'] == 'Register' and X.GPR[jk['ops'][0]['reg']][0] == r_in \
                        and jk['ops'][1]['kind'] == 'Memory' and jk['ops'][1]['mem'].get('base') == 'rsp':
                    d_load = jk['ops'][1]['mem'].get('disp', 0)
            if d_load is not None:
                for k in range(idx + 1, min(len(pcs), idx + 6)):
                    jk = info['insns'][pcs[k]]
                    if jk['mnemonic'] == 'mov' and jk['ops'][0]['kind'] == 'Memory' and jk['ops'][0]['mem'].get('base') == 'rsp' \
                            and jk['ops'][0]['mem'].get('disp', 0) == d_load \
                            and jk['ops'][1]['kind'] == 'Register' and X.GPR[jk['ops'][1]['reg']][0] == r_out:
                        spilled_regs.add(r_in)
                        spilled_regs.add(r_out)
                        if d_load not in stepped_disps:
                            stepped_disps.append(d_load)
                        break
        stepped = [r for r in stepped if r not in spilled_regs]
        # Find r_h (stepped reg compared against lim) and r_work (unstepped reg compared in work escalation).
        r_h, r_work = None, None
        for j in bj:
            if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Register' and j['ops'][0]['size'] == 64:
                c0, c1 = X.GPR[j['ops'][0]['reg']][0], X.GPR[j['ops'][1]['reg']][0]
                if c0 in stepped and c1 not in stepped:
                    r_h = c0
                elif c1 in stepped and c0 not in stepped:
                    r_h = c1
                elif c0 not in stepped and c1 not in stepped and r_work is None:
                    r_work = c0 if c1 in ('rax', 'r11') else c1
        locs = [('stack', d) for d in stepped_disps] + [('reg', r) for r in stepped if r != r_h]
        if r_h is None or r_work is None or len(locs) != 2:
            raise P.Failure('strstr_page_scan simd: bad regs r_h=%r r_work=%r locs=%r' % (r_h, r_work, locs))

        def read_loc(st, loc):
            if loc[0] == 'reg':
                return st.gpr[loc[1]]
            return read_u64(st.regions[-1][1], self._slot_off(st, loc[1]))

        def write_loc(g, loc, val):
            if loc[0] == 'reg':
                g.gpr[loc[1]] = val
            else:
                g.regions[-1] = (X.RSP0, write_u64(g.regions[-1][1], self._slot_off(g, loc[1]), val))

        def chk(prover, st, hit, back):
            h_ptr = st.gpr[r_h]
            h_off = S.sub(h_ptr, self.hay)
            work = st.gpr[r_work]
            tag = 'ps_%s_%s' % ('2w' if is_2w else '1w', 'step' if back else 'base')
            if not back:
                v0 = read_loc(st, locs[0])
                is_l0_p1 = prover.solver.check(*st.pc, S.not_(S.eq(v0, S.add(h_ptr, self.i1))), timeout=2) == 'unsat'
                loc_p1, loc_p2 = (locs[0], locs[1]) if is_l0_p1 else (locs[1], locs[0])
            else:
                loc_p1, loc_p2 = hit['ctx']
            p1, p2 = read_loc(st, loc_p1), read_loc(st, loc_p2)
            lim2 = S.sub(self.page_end, S.add(self.nl, const(64, 2 * self.W)))
            bound = S.and_(S.ule(self.hay, h_ptr), S.ule(h_ptr, lim2)) if is_2w else S.and_(S.ule(self.hay, h_ptr), S.ult(h_ptr, self.page_end))
            obs = [
                ('%s: h within page' % tag, [S.not_(bound)]),
                ('%s: p1 == h + i1' % tag, [S.not_(S.eq(p1, S.add(h_ptr, self.i1)))]),
                ('%s: p2 == h + i2' % tag, [S.not_(S.eq(p2, S.add(h_ptr, self.i2)))]),
                ('%s: work <= slack + h_off' % tag, [S.not_(S.ule(work, S.add(self.slack, h_off)))]),
            ]
            if back or not is_2w:
                obs += self._no_nul_obs(st, '%s: h_off + i1 <= hl' % tag, h_off)
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)])
            else:
                obs.append(('%s: h_off + i1 <= hl' % tag, [S.ult(self.hl, S.add(h_off, self.i1))]))
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
            prover.prove(st, obs, self.show() + [h_off, work])
            return (loc_p1, loc_p2)

        def hav(prover, st, ctx):
            loc_p1, loc_p2 = ctx
            if not is_2w:
                if self._simd1w_done:
                    return None, None
                self._simd1w_done = True
            g = st.copy()
            pfx = 'ps%s%d_' % ('2w' if is_2w else '1w', prover.loops)
            # For deduplicated simd1w, havoc scratch GPRs written in 1w or 2w (preserve hoisted prologue constants!).
            hgprs = gprs if is_2w else (gprs | self._written_2w | frozenset(('rax', 'rcx', 'rdi', 'r8', 'r9', 'r10', 'r11')))
            havoc_regs(g, pfx, hgprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            h_ptr = S.add(self.hay, h_off)
            g.gpr[r_h] = h_ptr
            for d in disps:
                if ('stack', d) not in (loc_p1, loc_p2):
                    write_loc(g, ('stack', d), var(pfx + 'slot_%d' % abs(d), 64))
            write_loc(g, loc_p1, S.add(h_ptr, self.i1))
            write_loc(g, loc_p2, S.add(h_ptr, self.i2))
            work = g.gpr[r_work]
            g.saved_ranges = ()
            g.saved_simd_pc = ()
            g.tz_mask_vars = frozenset()
            g.tz_links = ()
            g.eq8_is = ()
            lim2 = S.sub(self.page_end, S.add(self.nl, const(64, 2 * self.W)))
            bound = S.and_(S.ule(self.hay, h_ptr), S.ule(h_ptr, lim2)) if is_2w else S.and_(S.ule(self.hay, h_ptr), S.ult(h_ptr, self.page_end))
            g.pc = [
                bound,
                S.ule(S.add(h_off, self.i1), self.hl),
                S.ule(work, S.add(self.slack, h_off)),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            regions = {}
            if disps:
                rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
                regions[len(g.regions) - 1] = tuple((rsp_off + d, rsp_off + d + 8) for d in disps)
            return g, {'gprs': hgprs, 'vecs': vecs, 'ks': ks, 'regions': regions}

        return LoopSpec(info['body'], chk, hav)

    def obligations(self, st):
        code = st.gpr['rax']
        out_val = read_u64(st.regions[self.out_reg_idx][1], const(64, 0))
        pos = S.sub(out_val, self.hay)
        is_done = S.is_zero(code)
        is_found = S.and_(is_done, S.not_(S.is_zero(out_val)))
        is_null = S.and_(is_done, S.is_zero(out_val))
        is_esc = S.eq(code, const(64, 1))
        is_seam = S.ule(const(64, 2), code)
        out = [
            ('when found, hay <= out_ptr <= hay + hl',
             [is_found, S.not_(S.and_(S.ule(self.hay, out_val), S.ule(pos, self.hl)))]),
        ]
        # Soundness of match bytes H[pos + sj] == N[sj] for every sj < nl.
        out += self._soundness_obs(st, is_found, pos)
        # By soundness + N[k] != 0 for k < nl + H[hl] == 0, match cannot cross hl => pos + nl <= hl.
        k_hl = S.sub(self.hl, pos)
        snd_at_hl = S.or_(S.not_(is_found), S.not_(S.ult(k_hl, self.nl)), S.eq(self.hbyte(self.hl), self.nbyte(k_hl)))
        out.append(('when found, pos + nl <= hl (needle has no NUL)',
                    [snd_at_hl, self.n_no_nul(k_hl), is_found, S.ule(pos, self.hl), S.ult(k_hl, self.nl)]))
        # Completeness when found (no match w < pos).
        out += self._completeness_obs(st, 'when found, no earlier match w < pos (completeness)',
                                      [is_found, self.w_valid, S.ult(self.w, pos)], pos=pos)
        # Completeness when null (no match exists in H[0..hl)).
        out += self._completeness_obs(st, 'when null, no match w exists in H[0..hl) (completeness)',
                                      [is_null, self.w_valid])
        # Escalate (code == 1): valid non-null frontier on hay, <= hl, no earlier match.
        out.append(('when escalate, out_ptr != 0 and hay <= out_ptr',
                    [is_esc, S.not_(S.and_(S.not_(S.is_zero(out_val)), S.ule(self.hay, out_val)))]))
        out += self._no_nul_obs(st, 'when escalate, out_ptr - hay <= hl', pos, extra_cond=[is_esc])
        out += self._completeness_obs(st, 'when escalate, no earlier match w < out_ptr',
                                      [is_esc, self.w_valid, S.ult(self.w, pos)])
        # Seam (code >= 2): valid frontier in same page, <= hl, bounded slack code, no earlier match.
        out.append(('when seam, hay <= out_ptr < page_end and code <= slack + pos + 2',
                    [is_seam, S.not_(S.and_(S.not_(S.is_zero(out_val)), S.ule(self.hay, out_val),
                                            S.ult(out_val, self.page_end),
                                            S.ule(code, S.add(S.add(self.slack, pos), const(64, 2)))))]))
        out += self._no_nul_obs(st, 'when seam, out_ptr - hay <= hl', pos, extra_cond=[is_seam])
        out += self._completeness_obs(st, 'when seam, no earlier match w < out_ptr',
                                      [is_seam, self.w_valid, S.ult(self.w, pos)])
        return out, self.show() + [code, out_val]


class StrstrLong(StrstrBase):
    """Formal proof of strstr_long (SSE2, AVX2, EVEX, EVEX-512) for arbitrary lengths (nl >= 3)."""
    min_nl = 3
    table_slots = ('strlen', 'strnlen')

    def setup(self, a, align):
        assume = self._init_strstr(a, align, min_nl=3)
        self.calls = 0
        return [self.hay, self.n], assume

    def contracts(self, img, entry):
        c = {}
        for t in find_targets(img, entry, ('two_way',)):
            c[t] = self.c_two_way
        for t in find_targets(img, entry, ('strstr_page_scan',)):
            c[t] = self.c_strstr_page_scan
        for t in find_targets(img, entry, ('memmem_scan',)):
            c[t] = self.c_memmem_scan
        return c

    def c_strlen(self, prover, st, slot='strlen'):
        prover.prove(st, [('strlen arg0 == n', [S.not_(S.eq(st.gpr['rdi'], self.n))])], self.show())
        self.calls += 1
        X.call_return(st, self.nl, 'cl%d_' % self.calls, preserved=P.table_slot_preserved(prover.mach.image, slot))
        return False

    def c_strnlen(self, prover, st, slot='strnlen'):
        h_arg, want = st.gpr['rdi'], st.gpr['rsi']
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None:
            raise P.Failure('strstr_long strnlen not on hay: %r' % h_arg)
        prover.prove(st, [('strnlen h_off <= hl', [S.not_(S.ule(h_off, self.hl))])], self.show() + [h_off, want])
        self.calls += 1
        rem = S.sub(self.hl, h_off)
        seg = S.ite(S.ult(rem, want), rem, want)
        X.call_return(st, seg, 'csn%d_' % self.calls, preserved=P.table_slot_preserved(prover.mach.image, slot))
        return False

    def c_two_way(self, prover, st):
        h_arg, end_arg, n_arg, l_arg, grow_arg = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx'], st.gpr['rcx'], st.gpr['r8']
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None:
            raise P.Failure('strstr_long two_way not on hay: %r' % h_arg)
        prover.prove(st, [
            ('two_way h_off <= hl', [S.not_(S.ule(h_off, self.hl))]),
            ('two_way end_arg == h_arg', [S.not_(S.eq(end_arg, h_arg))]),
            ('two_way n_arg == n', [S.not_(S.eq(n_arg, self.n))]),
            ('two_way l_arg == nl', [S.not_(S.eq(l_arg, self.nl))]),
            ('two_way grow_arg == 1', [S.not_(S.eq(S.extract(grow_arg, 31, 0), const(32, 1)))]),
            ('two_way no earlier match before h_arg', [self.w_valid, S.ult(self.w, h_off)]),
        ], self.show() + [h_off])
        self.calls += 1
        pres = P.preserved_gprs(prover.mach.image, st.rip)
        # Outcome A: found at hay + pos (proved by TwoWayStrstr).
        found = st.copy()
        pos = var('twp%d' % self.calls, 64)
        found.pc += [
            S.ule(h_off, pos), S.ule(self.nl, self.hl), S.ule(pos, S.sub(self.hl, self.nl)),
            S.or_(S.not_(S.ult(self.sj, self.nl)), S.eq(self.hbyte(S.add(pos, self.sj)), self.nbyte(self.sj))),
            S.or_(S.not_(self.w_valid), S.ule(pos, self.w)),
        ]
        X.call_return(found, S.add(self.hay, pos), 'ctwf%d_' % self.calls, preserved=pres)
        # Outcome B: null (no match in H[0..hl)).
        miss = st
        miss.pc.append(S.not_(self.w_valid))
        X.call_return(miss, const(64, 0), 'ctwm%d_' % self.calls, preserved=pres)
        prover.works[-1].append(found)
        return False

    def c_strstr_page_scan(self, prover, st):
        h_arg, n_arg, nl_arg, pair_arg, slack_arg, out_arg = (
            st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx'], st.gpr['rcx'], st.gpr['r8'], st.gpr['r9']
        )
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None or not X.on_stack(st, out_arg):
            raise P.Failure('strstr_long page_scan bad args: h=%r out=%r' % (h_arg, out_arg))
        i1 = S.band(pair_arg, const(64, 255))
        i2 = S.lshr(pair_arg, const(64, 8))
        prover.prove(st, [
            ('page_scan h_off <= hl and h_off + nl - 1 <= hl',
             [S.not_(S.and_(S.ule(h_off, self.hl), S.ule(S.add(h_off, S.sub(self.nl, const(64, 1))), self.hl)))]),
            ('page_scan n_arg == n', [S.not_(S.eq(n_arg, self.n))]),
            ('page_scan nl_arg == nl and 3 <= nl < 256',
             [S.not_(S.and_(S.eq(nl_arg, self.nl), S.ule(const(64, 3), self.nl), S.ult(self.nl, const(64, 256))))]),
            ('page_scan pair valid (i1, i2 < min(nl, 256))',
             [S.not_(S.and_(S.ult(i1, self.nl), S.ult(i2, self.nl), S.ult(i2, const(64, 256))))]),
            ('page_scan slack < 2^50', [S.not_(S.ult(slack_arg, const(64, 1 << 50)))]),
            ('page_scan no earlier match before h_arg', [self.w_valid, S.ult(self.w, h_off)]),
        ], self.show() + [h_off, pair_arg, slack_arg])
        self.calls += 1
        pres = P.preserved_gprs(prover.mach.image, st.rip)
        poff = X.offset_from(out_arg, X.RSP0)
        h_page = P.page(h_arg)

        def finish(dst, code_v, out_v, tag):
            dst.regions[-1] = (X.RSP0, write_u64(dst.regions[-1][1], poff, out_v))
            X.call_return(dst, code_v, 'cps%d_%s_' % (self.calls, tag), preserved=pres)

        # Outcome 0a: found (code == 0, out != 0).
        s_f = st.copy()
        pf = var('psf%d' % self.calls, 64)
        s_f.pc += [
            S.ule(h_off, pf), S.ule(self.nl, self.hl), S.ule(pf, S.sub(self.hl, self.nl)),
            S.or_(S.not_(S.ult(self.sj, self.nl)), S.eq(self.hbyte(S.add(pf, self.sj)), self.nbyte(self.sj))),
            S.or_(S.not_(self.w_valid), S.ule(pf, self.w)),
        ]
        finish(s_f, const(64, 0), S.add(self.hay, pf), 'f')
        # Outcome 0b: not found (code == 0, out == 0).
        s_n = st.copy()
        s_n.pc.append(S.not_(self.w_valid))
        finish(s_n, const(64, 0), const(64, 0), 'n')
        # Outcome 1: escalate to two_way (code == 1).
        s_e = st.copy()
        pe = var('pse%d' % self.calls, 64)
        s_e.pc += [S.ule(h_off, pe), S.ule(pe, self.hl), S.or_(S.not_(self.w_valid), S.ule(pe, self.w))]
        finish(s_e, const(64, 1), S.add(self.hay, pe), 'e')
        # Outcome 2: page seam (code >= 2).
        s_s = st
        ps = var('pss%d' % self.calls, 64)
        cs = var('psc%d' % self.calls, 64)
        s_s.pc += [
            S.ule(h_off, ps), S.ule(ps, self.hl),
            S.eq(P.page(S.add(self.hay, ps)), h_page),
            S.ule(const(64, 2), cs),
            S.ule(cs, S.add(S.add(slack_arg, S.sub(ps, h_off)), const(64, 2))),
            S.or_(S.not_(self.w_valid), S.ule(ps, self.w)),
        ]
        finish(s_s, cs, S.add(self.hay, ps), 's')
        prover.works[-1].extend([s_f, s_n, s_e])
        return False

    def c_memmem_scan(self, prover, st):
        h_arg, seg_arg, n_arg, nl_arg = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rdx'], st.gpr['rcx']
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None:
            raise P.Failure('strstr_long memmem_scan not on hay: %r' % h_arg)
        prover.prove(st, [
            ('memmem_scan h_off + seg <= hl', [S.not_(fits(h_off, seg_arg, self.hl))]),
            ('memmem_scan n_arg == n', [S.not_(S.eq(n_arg, self.n))]),
            ('memmem_scan nl_arg == nl', [S.not_(S.eq(nl_arg, self.nl))]),
        ], self.show() + [h_off, seg_arg])
        self.calls += 1
        pres = P.preserved_gprs(prover.mach.image, st.rip)
        end_off = S.add(h_off, seg_arg)
        in_seg = S.and_(self.w_valid, S.ule(h_off, self.w), S.ule(S.add(self.w, self.nl), end_off))
        # Outcome A: found in [h_off, h_off + seg).
        found = st.copy()
        pf = var('mmf%d' % self.calls, 64)
        found.pc += [
            S.ule(self.nl, seg_arg), S.ule(h_off, pf), S.ule(pf, S.sub(end_off, self.nl)),
            S.or_(S.not_(S.ult(self.sj, self.nl)), S.eq(self.hbyte(S.add(pf, self.sj)), self.nbyte(self.sj))),
            S.or_(S.not_(in_seg), S.ule(pf, self.w)),
        ]
        X.call_return(found, S.add(self.hay, pf), 'cmmf%d_' % self.calls, preserved=pres)
        # Outcome B: not found in [h_off, h_off + seg).
        miss = st
        miss.pc.append(S.not_(in_seg))
        X.call_return(miss, const(64, 0), 'cmmm%d_' % self.calls, preserved=pres)
        prover.works[-1].append(found)
        return False

    def loop_specs(self, img, entry):
        loops = natural_loops(img, entry)
        ps_targets = set(find_targets(img, entry, ('strstr_page_scan',)))
        specs = {}
        for head, info in sorted(loops.items()):
            bj = [info['insns'][pc] for pc in sorted(info['body'])]
            if any(j['mnemonic'] == 'lea' and j['ops'][1]['kind'] == 'Memory' and j['ops'][1]['mem'].get('rip_rel')
                   and j['offset'] + j['len'] + j['ops'][1]['mem']['disp'] == self.br_addr for j in bj):
                specs[head] = self._build_pick_rare(head, info)
            elif any(j['mnemonic'] == 'call' and j.get('branch_target') in ps_targets for j in bj):
                specs[head] = self._build_long_outer(head, info)
            else:
                specs[head] = self._build_chunk_loop(head, info)
        return specs

    def _build_chunk_loop(self, head, info):
        gprs, vecs, ks, disps = written_in_body(info)
        disps = tuple(sorted(set(disps) | {-8}))
        hgprs = gprs | frozenset(P.CALLER_GPRS) | frozenset(('rax',))
        j0 = info['insns'][head]
        j1 = info['insns'][head + j0['len']]
        r_h = X.GPR[j0['ops'][1]['reg']][0]
        r_chunk = X.GPR[j1['ops'][1]['reg']][0]
        self._chunk_done = False

        def want_chunk():
            return S.ite(S.ult(self.nl, const(64, 1024)), const(64, 16384), S.shl(self.nl, const(64, 4)))

        def chk(prover, st, hit, back):
            h_off = S.sub(st.gpr[r_h], self.hay)
            chunk = st.gpr[r_chunk]
            tag = 'slong_chunk_%s' % ('step' if back else 'base')
            prover.prove(st, [
                ('%s: 256 <= nl <= 2^28' % tag,
                 [S.not_(S.and_(S.ule(const(64, 256), self.nl), S.ule(self.nl, const(64, 1 << 28))))]),
                ('%s: chunk matches' % tag, [S.not_(S.eq(chunk, want_chunk()))]),
                ('%s: h_off <= hl' % tag, [S.not_(S.ule(h_off, self.hl))]),
                ('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]),
            ], self.show() + [h_off, chunk])
            return None

        def hav(prover, st, ctx):
            if self._chunk_done:
                return None, None
            self._chunk_done = True
            g = st.copy()
            pfx = 'slc%d_' % prover.loops
            havoc_regs(g, pfx, hgprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            g.gpr[r_h] = S.add(self.hay, h_off)
            g.gpr[r_chunk] = want_chunk()
            g.pc = [
                S.ule(const(64, 256), self.nl), S.ule(self.nl, const(64, 1 << 28)),
                S.ule(h_off, self.hl),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            regions = {}
            if disps:
                rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
                g.regions[-1] = (X.RSP0, havoc_stack_slots(st.regions[-1][1], rsp_off, disps, pfx))
                regions[len(g.regions) - 1] = tuple((rsp_off + d, rsp_off + d + 8) for d in disps)
            return g, {'gprs': hgprs, 'vecs': 'all', 'ks': 'all', 'regions': regions}

        return LoopSpec(info['body'], chk, hav)

    def _build_long_outer(self, head, info):
        gprs, vecs, ks, disps = written_in_body(info)
        # -8(%rsp) is the call return-address slot; 0(%rsp) is written by strstr_page_scan(&res).
        disps = tuple(sorted(set(disps) | {-8, 0}))
        hgprs = gprs | frozenset(P.CALLER_GPRS) | frozenset(('rax',)) | frozenset(('rdi', 'r8'))
        # Locate stack disp holding `pair` (`mov disp(%rsp), %rcx` inside outer loop body before `call strstr_page_scan`).
        pair_disp = next(info['insns'][pc]['ops'][1]['mem'].get('disp', 0) for pc in sorted(info['body'])
                         if info['insns'][pc]['mnemonic'] == 'mov' and info['insns'][pc]['ops'][0].get('reg') == 'rcx'
                         and info['insns'][pc]['ops'][1]['kind'] == 'Memory' and info['insns'][pc]['ops'][1]['mem'].get('base') == 'rsp')
        self._long_outer_done = False

        def chk(prover, st, hit, back):
            h_off = S.sub(st.gpr['rdi'], self.hay)
            slack = st.gpr['r8']
            pair = read_u64(st.regions[-1][1], self._slot_off(st, pair_disp))
            i1, i2 = S.band(pair, const(64, 255)), S.lshr(pair, const(64, 8))
            tag = 'slong_outer_%s' % ('step' if back else 'base')
            # Drop BYTE_RANK array constraints from base check (pure scalar arithmetic!).
            st_c = st.copy()
            if not back:
                st_c.pc = [c for c in st.pc if not S.has_array(c)]
            prover.prove(st_c, [
                ('%s: 3 <= nl < 256' % tag, [S.not_(S.and_(S.ule(const(64, 3), self.nl), S.ult(self.nl, const(64, 256))))]),
                ('%s: pair valid' % tag, [S.not_(S.and_(S.ult(i1, self.nl), S.ult(i2, self.nl), S.ult(i2, const(64, 256))))]),
                ('%s: h_off <= hl and h_off + nl - 1 <= hl' % tag,
                 [S.not_(S.and_(S.ule(h_off, self.hl), S.ule(S.add(h_off, S.sub(self.nl, const(64, 1))), self.hl)))]),
                ('%s: slack <= 256 + h_off' % tag, [S.not_(S.ule(slack, S.add(const(64, 256), h_off)))]),
                ('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]),
            ], self.show() + [h_off, slack, pair])
            return None

        def hav(prover, st, ctx):
            if self._long_outer_done:
                return None, None
            self._long_outer_done = True
            g = st.copy()
            pfx = 'slo%d_' % prover.loops
            havoc_regs(g, pfx, hgprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            slack = var(pfx + 'slack', 64)
            g.gpr['rdi'] = S.add(self.hay, h_off)
            g.gpr['r8'] = slack
            pair = read_u64(st.regions[-1][1], self._slot_off(st, pair_disp))
            i1, i2 = S.band(pair, const(64, 255)), S.lshr(pair, const(64, 8))
            g.pc = [
                S.ule(const(64, 3), self.nl), S.ult(self.nl, const(64, 256)),
                S.ult(i1, self.nl), S.ult(i2, self.nl), S.ult(i2, const(64, 256)),
                S.ule(h_off, self.hl), S.ule(S.add(h_off, S.sub(self.nl, const(64, 1))), self.hl),
                S.ule(slack, S.add(const(64, 256), h_off)),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            regions = {}
            if disps:
                rsp_off = S.signed(X.offset_from(st.gpr['rsp'], X.RSP0))
                g.regions[-1] = (X.RSP0, havoc_stack_slots(st.regions[-1][1], rsp_off, disps, pfx))
                regions[len(g.regions) - 1] = tuple((rsp_off + d, rsp_off + d + 8) for d in disps)
            return g, {'gprs': hgprs, 'vecs': 'all', 'ks': 'all', 'regions': regions}

        return LoopSpec(info['body'], chk, hav)

    def obligations(self, st):
        rax = st.gpr['rax']
        found = S.not_(S.is_zero(rax))
        pos = S.sub(rax, self.hay)
        return [
            ('when found, answer inside [hay, hay + hl - nl]',
             [found, S.not_(S.and_(S.ule(self.nl, self.hl), S.ule(self.hay, rax), S.ule(pos, S.sub(self.hl, self.nl))))]),
            ('when found, H[pos + sj] == N[sj] for every sj < nl (soundness)',
             [found, S.ult(self.sj, self.nl), S.not_(S.eq(self.hbyte(S.add(pos, self.sj)), self.nbyte(self.sj)))]),
            ('when found, no earlier match w < pos (completeness)', [found, self.w_valid, S.ult(self.w, pos)]),
            ('when null, no match w exists in H[0..hl) (completeness)', [S.not_(found), self.w_valid]),
        ], self.show() + [rax]


class StrstrScan(StrstrBase):
    """Formal proof of strstr_scan (SSE2, AVX2, EVEX, EVEX-512) for arbitrary C-strings."""
    _head_only_drain = True
    _byte_safe_scalar = True

    def setup(self, a, align):
        assume = self._init_strstr(a, align, min_nl=0)
        # Instantiate needle non-NUL at 0, 1, 2 for clean nl == 0/1/2/3+ dispatch.
        assume += [self.n_no_nul(const(64, k)) for k in range(3)]
        return [self.hay, self.n], assume

    def _pair_of(self, st):
        if hasattr(self, 'solver') and self.solver.check(*st.pc, S.not_(S.eq(self.nl, const(64, 1))), timeout=2) == 'unsat':
            return const(64, 0), const(64, 0)
        return const(64, 0), const(64, 1)

    def contracts(self, img, entry):
        c = {}
        for t in find_targets(img, entry, ('strstr_chr',)):
            c[t] = self.c_strstr_chr
        for t in find_targets(img, entry, ('strstr_long',)):
            c[t] = self.c_strstr_long
        return c

    def c_strstr_chr(self, prover, st):
        h_arg, c_arg = st.gpr['rdi'], S.extract(st.gpr['rsi'], 7, 0)
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None:
            raise P.Failure('strstr_scan tail strstr_chr not on hay: %r' % h_arg)
        obs = [
            ('tail strstr_chr restores rsp', [S.not_(S.eq(st.gpr['rsp'], X.RSP0))]),
            ('tail strstr_chr only when nl == 1', [S.not_(S.eq(self.nl, const(64, 1)))]),
            ('tail strstr_chr byte == N[0]', [S.not_(S.eq(c_arg, self.nbyte(const(64, 0))))]),
        ]
        obs += self._no_nul_obs(st, 'tail strstr_chr h_off <= hl', h_off)
        obs += self._completeness_obs(st, 'tail strstr_chr completeness h_off <= w', [self.w_valid, S.ult(self.w, h_off)])
        prover.prove(st, obs, self.show() + [h_off])
        return True

    def c_strstr_long(self, prover, st):
        h_arg, n_arg = st.gpr['rdi'], st.gpr['rsi']
        h_off = X.offset_from(h_arg, self.hay)
        if h_off is None:
            raise P.Failure('strstr_scan tail strstr_long not on hay: %r' % h_arg)
        obs = [
            ('tail strstr_long restores rsp', [S.not_(S.eq(st.gpr['rsp'], X.RSP0))]),
            ('tail strstr_long only when nl >= 3', [S.ult(self.nl, const(64, 3))]),
            ('tail strstr_long n_arg == n', [S.not_(S.eq(n_arg, self.n))]),
        ]
        has_simd = bool(getattr(st, 'tz_links', ())) or any(isinstance(nb, int) and nb >= 16 for _, nb, _, _ in st.loads)
        if not has_simd:
            prev_off = S.sub(h_off, const(64, 1))
            wits = [self.h_no_nul(prev_off), self.m_at_pos(prev_off, const(64, 0)),
                    self.m_at_pos(prev_off, const(64, 1)), self.m_at_pos(prev_off, const(64, 2))]
            wits += [self.m_at_pos(prev_off, j) for j in getattr(st, 'mt_js', ())]
            st_c = st.copy()
            st_c.pc = st.pc + wits
            obs.append(('tail strstr_long h_off <= hl', [S.ult(self.hl, h_off)]))
            obs.append(('tail strstr_long completeness h_off <= w', [self.w_valid, S.ult(self.w, h_off)]))
            prover.prove(st_c, obs, self.show() + [h_off])
            return True
        obs += self._no_nul_obs(st, 'tail strstr_long h_off <= hl', h_off)
        obs += self._completeness_obs(st, 'tail strstr_long completeness h_off <= w', [self.w_valid, S.ult(self.w, h_off)])
        prover.prove(st, obs, self.show() + [h_off])
        return True

    def loop_specs(self, img, entry):
        loops = natural_loops(img, entry)
        specs = {}
        for head, info in sorted(loops.items()):
            bj = [info['insns'][pc] for pc in sorted(info['body'])]
            j0 = info['insns'][head]
            mns = [j['mnemonic'] for j in bj]
            if j0['mnemonic'] == 'tzcnt':
                specs[head] = self._build_strstr_tzcnt(head, info, in_page_nl=False, head_sound=True)
            elif len(bj) == 6 and j0['mnemonic'] == 'cmp':
                specs[head] = self._build_match_tail(head, info)
            elif len(bj) == 9 and any(j['mnemonic'] == 'inc' for j in bj):
                specs[head] = self._build_nl2_scalar(head, info)
            elif j0['mnemonic'] in ('movdqu', 'vmovdqu', 'vmovdqu64'):
                specs[head] = self._build_nl2_simd(head, info)
            elif mns[:3] == ['mov', 'and', 'lea']:
                specs[head] = self._build_nl2_outer(head, info)
            elif mns[:4] == ['mov', 'and', 'cmp', 'ja']:
                specs[head] = self._build_p1_loop(head, info, is_outer=True)
            elif mns[:4] == ['mov', 'and', 'cmp', 'jbe']:
                specs[head] = self._build_p1_loop(head, info, is_outer=False)
            else:
                raise P.Failure('strstr_scan: unexpected loop at %#x (len=%d, mns=%s)' % (head, len(bj), mns[:6]))
        return specs

    def _build_nl2_outer(self, head, info):
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            h_off = S.sub(st.gpr['rdi'], self.hay)
            tag = 'nl2_outer_%s' % ('step' if back else 'base')
            obs = [
                ('%s: nl == 2' % tag, [S.not_(S.eq(self.nl, const(64, 2)))]),
                ('%s: hay <= h' % tag, [S.not_(S.ule(self.hay, st.gpr['rdi']))]),
            ]
            if back:
                has_simd = any(isinstance(nb, int) and nb >= 16 for _, nb, _, _ in st.loads)
                if not has_simd:
                    st_c = st.copy()
                    st_c.pc = st.pc + [self.m_at(const(64, 0)), self.m_at(const(64, 1)), self.h_no_nul(S.sub(h_off, const(64, 1)))]
                    obs.append(('%s: h_off <= hl' % tag, [S.ult(self.hl, h_off)]))
                    obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
                    prover.prove(st_c, obs, self.show() + [h_off])
                    return None
                obs += self._no_nul_obs(st, '%s: h_off <= hl' % tag, h_off)
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)])
            else:
                obs.append(('%s: h_off <= hl' % tag, [S.ult(self.hl, h_off)]))
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
            prover.prove(st, obs, self.show() + [h_off])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'n2o%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            g.gpr['rdi'] = S.add(self.hay, h_off)
            g.saved_ranges = ()
            g.tz_links = ()
            g.pc = list(st.pc) + [
                S.ule(h_off, self.hl),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _build_nl2_simd(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        step = next((-j['ops'][1]['imm'] if j['mnemonic'] == 'sub' else j['ops'][1]['imm'])
                    for j in bj if j['mnemonic'] in ('add', 'sub') and j['ops'][0]['kind'] == 'Register'
                    and j['ops'][1]['kind'] == 'Immediate' and X.GPR[j['ops'][0]['reg']][0] == 'rdi')
        j_cmp = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Register')
        c0, c1 = X.GPR[j_cmp['ops'][0]['reg']][0], X.GPR[j_cmp['ops'][1]['reg']][0]
        r_lim = c1 if c0 == 'rdi' else c0
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            h_ptr = st.gpr['rdi']
            h_off = S.sub(h_ptr, self.hay)
            lim = st.gpr[r_lim]
            h_pe = S.add(S.band(h_ptr, const(64, ~0xfff & S.mask(64))), const(64, 4096))
            tag = 'nl2_simd%d_%s' % (step, 'step' if back else 'base')
            obs = [
                ('%s: nl == 2' % tag, [S.not_(S.eq(self.nl, const(64, 2)))]),
                ('%s: hay <= h <= lim == page_end - %d' % (tag, step + 1),
                 [S.not_(S.and_(S.ule(self.hay, h_ptr), S.ule(h_ptr, lim),
                                S.eq(lim, S.sub(h_pe, const(64, step + 1)))))]),
            ]
            if back:
                obs += self._no_nul_obs(st, '%s: h_off <= hl' % tag, h_off)
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)])
            else:
                obs += self._no_nul_obs(st, '%s: h_off <= hl' % tag, h_off)
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)])
            prover.prove(st, obs, self.show() + [h_off, lim])
            return lim

        def hav(prover, st, lim):
            g = st.copy()
            pfx = 'n2s%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            h_ptr = S.add(self.hay, h_off)
            h_pe = S.add(S.band(h_ptr, const(64, ~0xfff & S.mask(64))), const(64, 4096))
            g.gpr['rdi'] = h_ptr
            g.saved_ranges = ()
            g.tz_links = ()
            # Preserve page_end relationship for subsequent inner loops in nl2_outer.
            pe_base = S.add(lim, const(64, step + 1))
            g.pc = list(st.pc) + [
                S.ule(self.hay, h_ptr), S.ule(h_ptr, lim), S.eq(h_pe, pe_base),
                S.ule(h_off, self.hl),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _build_nl2_scalar(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        j_cmp = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][0]['kind'] == 'Register' and j['ops'][1]['kind'] == 'Register')
        c0, c1 = X.GPR[j_cmp['ops'][0]['reg']][0], X.GPR[j_cmp['ops'][1]['reg']][0]
        r_pe = c1 if c0 == 'rdi' else c0
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            h_ptr = st.gpr['rdi']
            h_off = S.sub(h_ptr, self.hay)
            pe = st.gpr[r_pe]
            tag = 'nl2_sc_%s' % ('step' if back else 'base')
            obs = [
                ('%s: nl == 2' % tag, [S.not_(S.eq(self.nl, const(64, 2)))]),
                ('%s: hay <= h < page_end' % tag, [S.not_(S.and_(S.ule(self.hay, h_ptr), S.ult(h_ptr, pe)))]),
            ]
            if back:
                st_c = st.copy()
                st_c.pc = st.pc + [self.m_at(const(64, 0)), self.m_at(const(64, 1)), self.h_no_nul(S.sub(h_off, const(64, 1)))]
                obs.append(('%s: h_off <= hl' % tag, [S.ult(self.hl, h_off)]))
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
                prover.prove(st_c, obs, self.show() + [h_off, pe])
                return pe
            obs += self._no_nul_obs(st, '%s: h_off <= hl' % tag, h_off)
            obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)])
            prover.prove(st, obs, self.show() + [h_off, pe])
            return pe

        def hav(prover, st, pe):
            g = st.copy()
            pfx = 'n2sc%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            h_ptr = S.add(self.hay, h_off)
            g.gpr['rdi'] = h_ptr
            g.saved_ranges = ()
            g.tz_links = ()
            g.pc = list(st.pc) + [
                S.ule(self.hay, h_ptr), S.ult(h_ptr, pe),
                S.ule(h_off, self.hl),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _build_p1_loop(self, head, info, is_outer):
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            h_ptr = st.gpr['r11']
            h_off = S.sub(h_ptr, self.hay)
            tag = 'p1_%s_%s' % ('simd' if is_outer else 'sc', 'step' if back else 'base')
            obs = [
                ('%s: nl >= 3' % tag, [S.ult(self.nl, const(64, 3))]),
                ('%s: rdi == hay and rsi == n' % tag, [S.not_(S.and_(S.eq(st.gpr['rdi'], self.hay), S.eq(st.gpr['rsi'], self.n)))]),
                ('%s: hay <= h' % tag, [S.not_(S.ule(self.hay, h_ptr))]),
            ]
            if back and not is_outer:
                prev_off = S.sub(h_off, const(64, 1))
                wits = [self.h_no_nul(prev_off), self.m_at_pos(prev_off, const(64, 0)),
                        self.m_at_pos(prev_off, const(64, 1)), self.m_at_pos(prev_off, const(64, 2))]
                wits += [self.m_at_pos(prev_off, j) for j in getattr(st, 'mt_js', ())]
                st_c = st.copy()
                st_c.pc = st.pc + wits
                obs.append(('%s: h_off <= hl' % tag, [S.ult(self.hl, h_off)]))
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
                prover.prove(st_c, obs, self.show() + [h_off])
                return None
            if back:
                obs += self._no_nul_obs(st, '%s: h_off <= hl' % tag, h_off)
                obs += self._completeness_obs(st, '%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)])
            else:
                obs.append(('%s: h_off <= hl' % tag, [S.ult(self.hl, h_off)]))
                obs.append(('%s: completeness h_off <= w' % tag, [self.w_valid, S.ult(self.w, h_off)]))
            prover.prove(st, obs, self.show() + [h_off])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'p1%s%d_' % ('o' if is_outer else 's', prover.loops)
            havoc_regs(g, pfx, gprs, vecs, ks)
            h_off = var(pfx + 'hoff', 64)
            h_ptr = S.add(self.hay, h_off)
            g.gpr['r11'] = h_ptr
            g.saved_ranges = ()
            g.saved_simd_pc = ()
            g.tz_mask_vars = frozenset()
            g.tz_links = ()
            g.mt_js = ()
            g.pc = [
                S.ule(const(64, 3), self.nl),
                S.ule(h_off, self.hl),
                S.or_(S.not_(self.w_valid), S.ule(h_off, self.w)),
            ]
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _build_match_tail(self, head, info):
        bj = [info['insns'][pc] for pc in sorted(info['body'])]
        jm = next(j for j in bj if j['mnemonic'] == 'movzb' and j['ops'][1]['kind'] == 'Memory')
        jc = next(j for j in bj if j['mnemonic'] == 'cmp' and j['ops'][1]['kind'] == 'Memory')
        r_n = X.GPR[jm['ops'][1]['mem']['base']][0]
        r_j = X.GPR[jm['ops'][1]['mem']['index']][0]
        r_p = X.GPR[jc['ops'][1]['mem']['base']][0]
        gprs, vecs, ks, _ = written_in_body(info)

        def chk(prover, st, hit, back):
            n_p, p, j = st.gpr[r_n], st.gpr[r_p], st.gpr[r_j]
            p_off = S.sub(p, self.hay)
            tag = 'mtail_%x_%s' % (head, 'step' if back else 'base')
            st_c = st.copy()
            if not back:
                # Base (j == 3): p[0..2] == n[0..2] != 0 => p_off + 3 <= hl and H[p..p+3) == N[0..3).
                st_c.pc = st.pc + [self.h_no_nul(S.add(p_off, const(64, 2))), self.n_no_nul(const(64, 2))]
                obs = [
                    ('%s: n == needle' % tag, [S.not_(S.eq(n_p, self.n))]),
                    ('%s: j == 3 and 3 <= nl' % tag, [S.not_(S.and_(S.eq(j, const(64, 3)), S.ule(const(64, 3), self.nl)))]),
                    ('%s: p_off + 3 <= hl' % tag, [S.not_(fits(p_off, const(64, 3), self.hl))]),
                    ('%s: H[p..p+3) == N[0..3)' % tag,
                     [S.or_(*[S.not_(S.eq(self.hbyte(S.add(p_off, const(64, k))), self.nbyte(const(64, k)))) for k in range(3)])]),
                ]
                prover.prove(st_c, obs, self.show() + [p_off, j])
                return None
            gj = hit['g'].gpr[r_j]
            # Step (j == gj + 1): n[gj] != 0 and p[gj] == n[gj] => gj < nl and p_off + gj < hl => p_off + gj + 1 <= hl.
            st_c.pc = st.pc + [self.h_no_nul(S.add(p_off, gj)), self.n_no_nul(gj)]
            obs = [
                ('%s: n == needle' % tag, [S.not_(S.eq(n_p, self.n))]),
                ('%s: j == gj + 1 and j <= nl' % tag, [S.not_(S.and_(S.eq(j, S.add(gj, const(64, 1))), S.ule(j, self.nl)))]),
                ('%s: p_off + j <= hl' % tag, [S.not_(fits(p_off, j, self.hl))]),
                ('%s: H[p + gj] == N[gj]' % tag, [S.not_(S.eq(self.hbyte(S.add(p_off, gj)), self.nbyte(gj)))]),
            ]
            prover.prove(st_c, obs, self.show() + [p_off, j])
            return None

        def hav(prover, st, ctx):
            g = st.copy()
            pfx = 'mt%d_' % prover.loops
            havoc_regs(g, pfx, gprs, vecs, ks)
            j = g.gpr[r_j]
            p_off = S.sub(g.gpr[r_p], self.hay)
            g.pc = list(st.pc) + [
                S.ule(const(64, 3), j), S.ule(j, self.nl),
                fits(p_off, j, self.hl),
                self.h_no_nul(S.add(p_off, j)),
                self.n_no_nul(j),
            ]
            g.mt_ih = (g.gpr[r_p], j)
            g.mt_js = getattr(st, 'mt_js', ()) + (j,)
            return g, {'gprs': gprs, 'vecs': vecs, 'ks': ks, 'regions': {}}

        return LoopSpec(info['body'], chk, hav)

    def _straight_tzcnt_obs(self, st, rax):
        """Fast split for straight-line `p = o + ctz(m); return select(*p, p, null)` on nl == 1 and nl == 2."""
        # Identify p_cand = o + ctz(m) inside ite(cond, hay + p_off, 0) or ite(cond, 0, hay + p_off).
        if rax.op != 'ite':
            return None
        p_ptr = rax.args[1] if (rax.args[2].op == 'const' and rax.args[2].val == 0) else (
            rax.args[2] if (rax.args[1].op == 'const' and rax.args[1].val == 0) else None)
        if p_ptr is None:
            return None
        p_off = X.offset_from(p_ptr, self.hay)
        if p_off is None:
            return None
        # Find X.tzcnt inside p_off: either bare spine ite(c0, 0, ite(c1, 1, ...)) or wrapped ite(m==0, undef, spine).
        tz_outer, tz_spine, zero_guard = None, None, None

        def is_spine(t):
            return (t.op == 'ite' and t.args[1].op == 'const' and t.args[1].val == 0
                    and t.args[2].op == 'ite' and t.args[2].args[1].op == 'const' and t.args[2].args[1].val == 1)

        def find_tz(t):
            nonlocal tz_outer, tz_spine, zero_guard
            if tz_outer is not None or not hasattr(t, 'op'):
                return
            if t.op == 'ite' and is_spine(t.args[2]):
                tz_outer, tz_spine, zero_guard = t, t.args[2], t.args[0]
                return
            if is_spine(t):
                tz_outer, tz_spine, zero_guard = t, t, None
                return
            for a in t.args:
                find_tz(a)

        find_tz(p_off)
        if tz_outer is None:
            return None
        # Walk the ite spine to extract per-lane trigger predicates c_0, c_1, ..., c_{k-1}.
        bit_conds = []
        cur = tz_spine
        while cur.op == 'ite' and cur.args[1].op == 'const' and cur.args[1].val == len(bit_conds):
            bit_conds.append(cur.args[0])
            cur = cur.args[2]
        c64 = S.zext(tz_outer, 64) if tz_outer.w < 64 else tz_outer
        o = S.sub(p_off, c64)
        ranges = self._candidate_ranges(st)
        nb = next((w for ro, w in ranges if ro.id == o.id), None)
        if nb is None:
            nb = next((w for a, w, _, _ in st.loads if isinstance(w, int) and w <= 64 and X.offset_from(a, self.hay) is o), None)
        if nb is None or len(bit_conds) < nb:
            return None
        bit_conds = bit_conds[:nb]
        is_nl1 = self.solver.check(*st.pc, S.not_(S.eq(self.nl, const(64, 1))), timeout=2) == 'unsat'
        # Verify zero_guard is false (tz_outer == tz_spine) and at least one lane j < nb triggered.
        out = [
            ('straight ctz: some lane j < %d triggered' % nb, [S.not_(S.or_(*bit_conds))]),
        ]
        if zero_guard is not None:
            out.append(('straight ctz: input mask non-zero (tz_outer == spine)', [zero_guard]))
        # NUL coverage: if hl == o + j, then c_j MUST hold (which guarantees p_off <= hl by spine minimality!).
        nul_miss = [S.and_(S.eq(self.hl, S.add(o, const(64, j))), S.not_(bit_conds[j])) for j in range(nb)]
        st_nul = st.copy()
        st_nul.pc = [] if self.solver.check(S.is_zero(self.hbyte(self.hl)), S.or_(*nul_miss), bare=True, timeout=2) == 'unsat' else st.pc
        self.solver.prover.prove(st_nul, [('straight ctz: NUL covered by spine (proves p_off <= hl)',
                                           [S.is_zero(self.hbyte(self.hl)), S.or_(*nul_miss)])], self.show())
        # Soundness: every triggered non-NUL lane j matches N[0] (and N[1] if nl == 2).
        snd_bad = []
        for j in range(nb):
            x = S.add(o, const(64, j))
            mismatch = S.not_(S.eq(self.hbyte(x), self.nbyte(const(64, 0)))) if is_nl1 else S.or_(
                S.not_(S.eq(self.hbyte(x), self.nbyte(const(64, 0)))),
                S.not_(S.eq(self.hbyte(S.add(x, const(64, 1))), self.nbyte(const(64, 1)))))
            snd_bad.append(S.and_(bit_conds[j], S.not_(S.is_zero(self.hbyte(x))), mismatch))
        st_raw = st.copy()
        st_raw.pc = [] if self.solver.check(S.or_(*snd_bad), bare=True, timeout=2) == 'unsat' else st.pc
        self.solver.prover.prove(st_raw, [('straight ctz: triggered non-NUL lane matches needle (soundness)',
                                           [S.or_(*snd_bad)])], self.show())
        # Spine property (proved on abstract booleans b_0..b_{nb-1} -> 0.002s):
        #   if some b_j holds, spine(b) == k < nb satisfies: b_k holds, all j < k have !b_j, and b_t => k <= t.
        bs = [var('spb_%d' % j, S.BOOL) for j in range(nb)]
        sp = const(64, nb)
        for j in reversed(range(nb)):
            sp = S.ite(bs[j], const(64, j), sp)
        jt = var('spj', 64)
        st_sp = st.copy()
        st_sp.pc = [S.or_(*bs)]
        self.solver.prover.prove(st_sp, [
            ('straight ctz: spine < %d' % nb, [S.not_(S.ult(sp, const(64, nb)))]),
            ('straight ctz: spine(b) triggers b_k', [S.or_(*[S.and_(S.eq(sp, const(64, j)), S.not_(bs[j])) for j in range(nb)])]),
            ('straight ctz: spine(b) minimal (b_j => spine <= j)',
             [S.or_(*[S.and_(bs[j], S.ult(const(64, j), sp)) for j in range(nb)])]),
        ], bs)
        # Soundness length: when H[p_off] != 0, p_off + nl <= hl (using p_off <= hl and non-NUL needle bytes).
        p_le_hl = S.ule(p_off, self.hl)
        if is_nl1:
            out.append(('straight ctz: when found, p_off + 1 <= hl',
                        [p_le_hl, S.not_(S.is_zero(self.hbyte(p_off))), S.not_(S.ult(p_off, self.hl))]))
        else:
            out.append(('straight ctz: when found, p_off + 2 <= hl',
                        [p_le_hl, S.not_(S.is_zero(self.hbyte(p_off))),
                         S.eq(self.hbyte(S.add(p_off, const(64, 1))), self.nbyte(const(64, 1))),
                         self.h_no_nul(S.add(p_off, const(64, 1))),
                         S.not_(fits(p_off, const(64, 2), self.hl))]))
        # Completeness: when null, H[p_off] == 0 and p_off <= hl => p_off == hl => w < p_off.
        out.append(('straight ctz: when null, p_off == hl => w < p_off',
                    [p_le_hl, self.h_no_nul(p_off), S.is_zero(self.hbyte(p_off)), self.w_valid, S.not_(S.ult(self.w, p_off))]))
        # No match at any lane j with !c_j (bare check -> 0.002s!).
        w_hits = []
        for j in range(nb):
            x = S.add(o, const(64, j))
            mcond = [S.eq(self.hbyte(x), self.nbyte(const(64, 0)))] if is_nl1 else [
                S.eq(self.hbyte(x), self.nbyte(const(64, 0))),
                S.eq(self.hbyte(S.add(x, const(64, 1))), self.nbyte(const(64, 1))),
            ]
            w_hits.append(S.and_(S.eq(self.w, x), S.not_(bit_conds[j]), *mcond))
        st_w = st.copy()
        st_w.pc = [] if self.solver.check(S.or_(*w_hits), bare=True, timeout=2) == 'unsat' else st.pc
        self.solver.prover.prove(st_w, [('straight ctz: no match at non-triggered lane (completeness)',
                                         [S.or_(*w_hits)])], self.show())
        # Check any earlier window (e.g. d0 in 2*W when hit is in d1!) also has no match.
        earlier = [(ro, rw) for ro, rw in ranges if ro.id != o.id]
        gap = [self.w_valid, S.ult(self.w, p_off), S.not_(S.ult(S.sub(self.w, o), const(64, nb)))] + [
            S.not_(S.ult(S.sub(self.w, ro), const(64, rw))) for ro, rw in earlier
        ]
        out.append(('straight ctz: w < p_off covered by scanned windows (gap)', gap))
        for eidx, (ro, rw) in enumerate(earlier):
            ehits = []
            for j in range(rw):
                x = S.add(ro, const(64, j))
                ehits.append(S.and_(S.eq(self.w, x),
                                    S.eq(self.hbyte(x), self.nbyte(const(64, 0))),
                                    S.eq(self.hbyte(S.add(x, const(64, 1))), self.nbyte(const(64, 1)))))
            out.append(('straight ctz: no match in earlier window %d' % eidx, [self.w_valid, S.ult(self.w, p_off), S.or_(*ehits)]))
        # Check return value formula: rax == ite(H[p_off] != 0, hay + p_off, 0).
        expected = S.ite(S.is_zero(self.hbyte(p_off)), const(64, 0), p_ptr)
        out.append(('straight ctz: rax == select(*p, p, null)', [S.not_(S.eq(rax, expected))]))
        return out

    def obligations(self, st):
        rax = st.gpr['rax']
        stz = self._straight_tzcnt_obs(st, rax)
        if stz is not None:
            return stz, self.show() + [rax]
        found = S.not_(S.is_zero(rax))
        pos = S.sub(rax, self.hay)
        out = [
            ('when found, answer inside [hay, hay + hl - nl]',
             [found, S.not_(S.and_(S.ule(self.nl, self.hl), S.ule(self.hay, rax), S.ule(pos, S.sub(self.hl, self.nl))))]),
        ]
        # Soundness: either nl == 0 (trivially true), nl == 2 (scalar), or match_tail IH!
        if hasattr(st, 'mt_ih'):
            ep, ej = st.mt_ih
            if self.solver.check(*st.pc, found, S.not_(S.eq(rax, ep)), timeout=2) == 'unsat':
                # At match return: N[ej] == 0 and ej <= nl and n_no_nul(ej) => ej == nl => IH proves all sj < nl!
                ep_off = S.sub(ep, self.hay)
                ih = S.or_(S.not_(S.ult(self.sj, ej)), S.eq(self.hbyte(S.add(ep_off, self.sj)), self.nbyte(self.sj)))
                out.append(('when found, ej == nl (match_tail soundness)', [found, S.not_(S.eq(ej, self.nl))]))
                out.append(('when found, H[pos + sj] == N[sj] (match_tail IH)',
                            [ih, found, S.ult(self.sj, self.nl), S.not_(S.eq(self.hbyte(S.add(pos, self.sj)), self.nbyte(self.sj)))]))
            else:
                out += self._soundness_obs(st, found, pos)
        else:
            out.append(('when found, H[pos + sj] == N[sj] for every sj < nl (soundness)',
                        [found, S.ult(self.sj, self.nl), S.not_(S.eq(self.hbyte(S.add(pos, self.sj)), self.nbyte(self.sj)))]))
        # Completeness on found and null paths (include h_no_nul at match_tail NUL exit!).
        extra_null = []
        if hasattr(st, 'mt_ih'):
            ep, ej = st.mt_ih
            extra_null.append(self.h_no_nul(S.add(S.sub(ep, self.hay), ej)))
        out += self._completeness_obs(st, 'when found, no earlier match w < pos (completeness)',
                                      [found, self.w_valid, S.ult(self.w, pos)], pos=pos)
        # On return null from match_tail (p[j] == 0 and n[j] != 0): p + j == hl < p + nl => w < p!
        if hasattr(st, 'mt_ih') and not getattr(st, 'tz_links', ()):
            # Scalar Phase 1 return null (either h[0] == 0 or match_tail p[j] == 0).
            out.append(('when null, no match w exists in H[0..hl) (completeness)',
                        extra_null + [S.not_(found), self.w_valid]))
        elif getattr(st, 'tz_links', ()):
            # SIMD Phase 1 return null: either *p == 0 or match_tail p[j] == 0 => p + j == hl < p + nl => w < p!
            # Pass extra_null inside w_cond so Step 1 early-NUL check sees p + j == hl => w < p_last!
            out += self._completeness_obs(st, 'when null, no match w exists in H[0..hl) (completeness)',
                                          extra_null + [S.not_(found), self.w_valid])
        else:
            # Scalar nl == 2 uses rdi; scalar Phase 1 (nl >= 3) uses r11.
            is_p1 = self.solver.check(*st.pc, S.not_(found), S.ult(self.nl, const(64, 3)), timeout=2) == 'unsat'
            h_cur_off = S.sub(st.gpr['r11'] if is_p1 else st.gpr['rdi'], self.hay)
            out.append(('when null, no match w exists in H[0..hl) (completeness)',
                        [self.h_no_nul(h_cur_off), S.not_(found), self.w_valid]))
        return out, self.show() + [rax]


SPECS = {
    'strstr_chr': StrstrChr,
    'maximal_suffix': MaximalSuffix,
    'two_way_memmem': TwoWayMemmem,
    'two_way_strstr': TwoWayStrstr,
    'memmem_long': MemmemLong,
    'memmem_scan': MemmemScan,
    'strstr_page_scan': StrstrPageScan,
    'strstr_long': StrstrLong,
    'strstr_scan': StrstrScan,
}
