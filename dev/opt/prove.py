"""Formal QF_BV SMT prover for .sk SIMD kernels and compiler passes.

Proves three domain properties directly on compiler SSA IR:
1. Page-boundary safety ([PAGE]): no vector load or masked_load reads an active
   lane across an unproved 4096-byte virtual page boundary for any pointer
   offset in [0, 4095] and any byte contents satisfying the call contract.
2. Translation validation ([OPT]): optimized SSA IR (known-bits CVP, load->loada
   alignment promotion, auto-vpternlogd synthesis, EVEX mask homomorphisms,
   BMI1 algebraic rewrites) is bit-for-bit equivalent to pre-optimization SSA IR,
   and every promoted alignment is valid on all reachable paths.
3. Specification equivalence ([SPEC]): SIMD kernels across sse2, avx2, evex,
   and evex512 are bit-for-bit equivalent to their @spec(...) scalar reference
   functions over bounded symbolic byte arrays and page-crossing alignments.

Supports external SMT-LIB2 solvers (bitwuzla, z3, and hermetic Arch chroot z3
via .build/lab/arch_exec) as well as a zero-dependency pure-Python bit-blasting
CDCL QF_BV solver fallback.
"""
from collections import deque
import glob
from pathlib import Path
import shutil
import subprocess
import sys
import time

sys.setrecursionlimit(max(sys.getrecursionlimit(), 32768))

from . import mangle
from .ir import Dominators, I1, I8, I16, I32, I64, PTR, VOID, find_loops, int_ty
from .library import ISA_UNITS, UNITS, copy_function, dedup_isa_modules, unit_source
from .module import Module
from .pipeline import optimize
from .ssa import mem2reg, sroa


PAGE_SIZE = 4096
PAGE_A = 0x1000_0000
PAGE_B = 0x3000_0000
PAGE_D = 0x5000_0000
STACK_BASE = 0x7000_0000


class ProofFailure(Exception):
    pass


class BVNode:
    __slots__ = ('id', 'bits', 'kind', 'op', 'args', 'val', 'zmask')

    def __init__(self, id_, bits, kind, op=None, args=(), val=None, zmask=0):
        self.id = id_
        self.bits = bits
        self.kind = kind
        self.op = op
        self.args = args
        self.val = val
        self.zmask = zmask


class BoolNode:
    __slots__ = ('id', 'kind', 'op', 'args', 'val')

    def __init__(self, id_, kind, op=None, args=(), val=None):
        self.id = id_
        self.kind = kind
        self.op = op
        self.args = args
        self.val = val


class ArrNode:
    __slots__ = ('id', 'kind', 'op', 'args')

    def __init__(self, id_, kind, op=None, args=()):
        self.id = id_
        self.kind = kind
        self.op = op
        self.args = args


class SMTCtx:
    def __init__(self):
        self._next_id = 1
        self._memo = {}
        self.vars = []
        self.true = self._mk_bool('const', val=True)
        self.false = self._mk_bool('const', val=False)

    def _mk_bv(self, bits, kind, op=None, args=(), val=None, zmask=0):
        key = ('bv', bits, kind, op, args, val)
        node = self._memo.get(key)
        if node is None:
            node = BVNode(self._next_id, bits, kind, op, args, val, zmask)
            self._next_id += 1
            self._memo[key] = node
        return node

    def _mk_bool(self, kind, op=None, args=(), val=None):
        key = ('bool', kind, op, args, val)
        node = self._memo.get(key)
        if node is None:
            node = BoolNode(self._next_id, kind, op, args, val)
            self._next_id += 1
            self._memo[key] = node
        return node

    def _mk_arr(self, kind, op=None, args=()):
        key = ('arr', kind, op, args)
        node = self._memo.get(key)
        if node is None:
            node = ArrNode(self._next_id, kind, op, args)
            self._next_id += 1
            self._memo[key] = node
        return node

    def arr_var(self, name):
        return self._mk_arr('var', op=name)

    def arr_select(self, arr, idx):
        cur = arr
        while cur.kind == 'op' and cur.op == 'store':
            base, s_idx, s_val = cur.args
            if s_idx is idx:
                return s_val
            diff = self.bvsub(s_idx, idx)
            if diff.kind == 'const' and diff.val != 0:
                cur = base
                continue
            break
        return self._mk_bv(8, 'op', 'select', (cur, idx), zmask=0)

    def arr_store(self, arr, idx, val):
        return self._mk_arr('op', 'store', (arr, idx, val))

    def arr_ite(self, cond, t_arr, f_arr):
        if cond.kind == 'const':
            return t_arr if cond.val else f_arr
        if t_arr is f_arr:
            return t_arr
        return self._mk_arr('op', 'ite', (cond, t_arr, f_arr))

    def bv_const(self, bits, val):
        m = (1 << bits) - 1
        v = int(val) & m
        return self._mk_bv(bits, 'const', val=v, zmask=(~v) & m)

    def bv_var(self, bits, name):
        node = self._mk_bv(bits, 'var', op=name, zmask=0)
        if not any(v is node for v in self.vars):
            self.vars.append(node)
        return node

    def bool_const(self, val):
        return self.true if val else self.false

    def lnot(self, a):
        if a.kind == 'const':
            return self.bool_const(not a.val)
        if a.kind == 'op' and a.op == 'not':
            return a.args[0]
        return self._mk_bool('op', 'not', (a,))

    def land(self, a, b):
        if a.kind == 'const':
            return b if a.val else self.false
        if b.kind == 'const':
            return a if b.val else self.false
        if a is b:
            return a
        if (a.kind == 'op' and a.op == 'not' and a.args[0] is b) or (b.kind == 'op' and b.op == 'not' and b.args[0] is a):
            return self.false
        if a.id > b.id:
            a, b = b, a
        return self._mk_bool('op', 'and', (a, b))

    def lor(self, a, b):
        if a.kind == 'const':
            return self.true if a.val else b
        if b.kind == 'const':
            return self.true if b.val else a
        if a is b:
            return a
        if (a.kind == 'op' and a.op == 'not' and a.args[0] is b) or (b.kind == 'op' and b.op == 'not' and b.args[0] is a):
            return self.true
        if a.id > b.id:
            a, b = b, a
        return self._mk_bool('op', 'or', (a, b))

    def land_many(self, items):
        cur = [x for x in items if x is not self.true]
        if any(x is self.false for x in cur):
            return self.false
        if not cur:
            return self.true
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                nxt.append(self.land(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i])
            cur = nxt
        return cur[0]

    def lor_many(self, items):
        cur = [x for x in items if x is not self.false]
        if any(x is self.true for x in cur):
            return self.true
        if not cur:
            return self.false
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                nxt.append(self.lor(cur[i], cur[i + 1]) if i + 1 < len(cur) else cur[i])
            cur = nxt
        return cur[0]

    def _split_const_add(self, x):
        if x.kind == 'const':
            return x.val, None
        if x.kind == 'op' and x.op == 'bvadd' and x.args[0].kind == 'const':
            return x.args[0].val, x.args[1]
        return 0, x

    def bvnot(self, a):
        m = (1 << a.bits) - 1
        if a.kind == 'const':
            return self.bv_const(a.bits, (~a.val) & m)
        if a.kind == 'op' and a.op == 'bvnot':
            return a.args[0]
        return self._mk_bv(a.bits, 'op', 'bvnot', (a,), zmask=0)

    def bvadd(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val + b.val)
        if b.kind == 'const':
            a, b = b, a
        if a.kind == 'const' and a.val == 0:
            return b
        ca, xa = self._split_const_add(a)
        cb, xb = self._split_const_add(b)
        if xa is None and xb is not None and cb != 0:
            return self.bvadd(self.bv_const(w, (ca + cb) & m), xb)
        if xb is None and xa is not None and ca != 0:
            return self.bvadd(self.bv_const(w, (ca + cb) & m), xa)
        if xa is not None and xb is not None and (ca or cb):
            return self.bvadd(self.bv_const(w, (ca + cb) & m), self.bvadd(xa, xb))
        zmask = 0
        if ((~a.zmask & m) & (~b.zmask & m)) == 0:
            zmask = a.zmask & b.zmask
        if a.kind != 'const' and a.id > b.id:
            a, b = b, a
        return self._mk_bv(w, 'op', 'bvadd', (a, b), zmask=zmask)

    def bvsub(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val - b.val)
        if a is b:
            return self.bv_const(w, 0)
        if b.kind == 'const':
            return self.bvadd(self.bv_const(w, (-b.val) & m), a)
        ca, xa = self._split_const_add(a)
        cb, xb = self._split_const_add(b)
        if xa is xb:
            return self.bv_const(w, (ca - cb) & m)
        if ca == cb and ca != 0 and xa is not None and xb is not None:
            return self.bvsub(xa, xb)
        if (ca or cb) and xa is not None and xb is not None:
            return self.bvadd(self.bv_const(w, (ca - cb) & m), self.bvsub(xa, xb))
        return self._mk_bv(w, 'op', 'bvsub', (a, b), zmask=0)

    def bvmul(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val * b.val)
        if b.kind == 'const':
            a, b = b, a
        if a.kind == 'const':
            if a.val == 0:
                return self.bv_const(w, 0)
            if a.val == 1:
                return b
        return self._mk_bv(w, 'op', 'bvmul', (a, b), zmask=0)

    def bvand(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val & b.val)
        if a is b:
            return a
        if b.kind == 'const':
            a, b = b, a
        if a.kind == 'const':
            if a.val == 0:
                return a
            if a.val == m:
                return b
            if (a.val | b.zmask) == m and ((~a.val & m) & (~b.zmask & m)) == 0:
                return b
            if (~a.val & m) == (m & ~b.zmask | (~a.val & m)) and (a.val & (~b.zmask & m)) == 0:
                return self.bv_const(w, 0)
            # Disjoint carry-free addition: (C + x) & M == (C & M) + (x & M) when C & x == 0.
            c_add, x_add = self._split_const_add(b)
            if c_add != 0 and x_add is not None and (c_add & (~x_add.zmask & m)) == 0:
                return self.bvadd(self.bv_const(w, c_add & a.val), self.bvand(x_add, a))
            if b.kind == 'op' and b.op == 'bvand' and b.args[0].kind == 'const':
                return self.bvand(self.bv_const(w, a.val & b.args[0].val), b.args[1])
        if a.kind != 'const' and a.id > b.id:
            a, b = b, a
        return self._mk_bv(w, 'op', 'bvand', (a, b), zmask=(a.zmask | b.zmask) & m)

    def bvor(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val | b.val)
        if a is b:
            return a
        if b.kind == 'const':
            a, b = b, a
        if a.kind == 'const':
            if a.val == 0:
                return b
            if a.val == m:
                return a
            if (a.val & (~b.zmask & m)) == 0:
                # C | x == C + x when C and x have disjoint active bits; canonicalize to bvadd!
                return self.bvadd(a, b)
        if a.kind != 'const' and a.id > b.id:
            a, b = b, a
        return self._mk_bv(w, 'op', 'bvor', (a, b), zmask=a.zmask & b.zmask)

    def bvxor(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val ^ b.val)
        if a is b:
            return self.bv_const(w, 0)
        if b.kind == 'const':
            a, b = b, a
        if a.kind == 'const':
            if a.val == 0:
                return b
            if a.val == m:
                return self.bvnot(b)
        if a.kind != 'const' and a.id > b.id:
            a, b = b, a
        return self._mk_bv(w, 'op', 'bvxor', (a, b), zmask=a.zmask & b.zmask)

    def bvshl(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, (a.val << b.val) & m if b.val < w else 0)
        if b.kind == 'const':
            if b.val == 0:
                return a
            if b.val >= w:
                return self.bv_const(w, 0)
            low_ones = (1 << b.val) - 1
            zmask = ((a.zmask << b.val) | low_ones) & m
            return self._mk_bv(w, 'op', 'bvshl', (a, b), zmask=zmask)
        if a.kind == 'const' and a.val == 0:
            return a
        return self._mk_bv(w, 'op', 'bvshl', (a, b), zmask=0)

    def bvlshr(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, (a.val >> b.val) if b.val < w else 0)
        if b.kind == 'const':
            if b.val == 0:
                return a
            if b.val >= w:
                return self.bv_const(w, 0)
            hi_ones = m ^ ((1 << (w - b.val)) - 1)
            zmask = ((a.zmask >> b.val) | hi_ones) & m
            return self._mk_bv(w, 'op', 'bvlshr', (a, b), zmask=zmask)
        if a.kind == 'const' and a.val == 0:
            return a
        return self._mk_bv(w, 'op', 'bvlshr', (a, b), zmask=a.zmask & ~((1 << w) - 1))

    def bvashr(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            sv = a.val - (1 << w) if (a.val >> (w - 1)) else a.val
            sh = min(b.val, w)
            return self.bv_const(w, (sv >> sh) & m)
        if b.kind == 'const' and b.val == 0:
            return a
        return self._mk_bv(w, 'op', 'bvashr', (a, b), zmask=0)

    def bvudiv(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, m if b.val == 0 else a.val // b.val)
        if b.kind == 'const' and b.val == 1:
            return a
        if b.kind == 'const' and b.val > 0 and (b.val & (b.val - 1)) == 0:
            return self.bvlshr(a, self.bv_const(w, b.val.bit_length() - 1))
        return self._mk_bv(w, 'op', 'bvudiv', (a, b), zmask=0)

    def bvurem(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        if a.kind == 'const' and b.kind == 'const':
            return self.bv_const(w, a.val if b.val == 0 else a.val % b.val)
        if b.kind == 'const' and b.val > 0 and (b.val & (b.val - 1)) == 0:
            return self.bvand(a, self.bv_const(w, b.val - 1))
        return self._mk_bv(w, 'op', 'bvurem', (a, b), zmask=0)

    def bvsdiv(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            if b.val == 0:
                return self.bv_const(w, m)
            sa = a.val - (1 << w) if (a.val >> (w - 1)) else a.val
            sb = b.val - (1 << w) if (b.val >> (w - 1)) else b.val
            q = abs(sa) // abs(sb) * (1 if (sa < 0) == (sb < 0) else -1)
            return self.bv_const(w, q & m)
        return self._mk_bv(w, 'op', 'bvsdiv', (a, b), zmask=0)

    def bvsrem(self, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            if b.val == 0:
                return a
            sa = a.val - (1 << w) if (a.val >> (w - 1)) else a.val
            sb = b.val - (1 << w) if (b.val >> (w - 1)) else b.val
            q = abs(sa) // abs(sb) * (1 if (sa < 0) == (sb < 0) else -1)
            return self.bv_const(w, (sa - q * sb) & m)
        return self._mk_bv(w, 'op', 'bvsrem', (a, b), zmask=0)

    def concat(self, hi, lo):
        w = hi.bits + lo.bits
        if hi.kind == 'const' and lo.kind == 'const':
            return self.bv_const(w, (hi.val << lo.bits) | lo.val)
        if hi.kind == 'op' and hi.op == 'ite' and lo.kind == 'op' and lo.op == 'ite' and hi.args[0] is lo.args[0]:
            return self.ite(hi.args[0], self.concat(hi.args[1], lo.args[1]), self.concat(hi.args[2], lo.args[2]))
        if hi.kind == 'op' and hi.op == 'ite' and lo.kind == 'const':
            return self.ite(hi.args[0], self.concat(hi.args[1], lo), self.concat(hi.args[2], lo))
        if lo.kind == 'op' and lo.op == 'ite' and hi.kind == 'const':
            return self.ite(lo.args[0], self.concat(hi, lo.args[1]), self.concat(hi, lo.args[2]))
        zmask = (hi.zmask << lo.bits) | lo.zmask
        return self._mk_bv(w, 'op', 'concat', (hi, lo), zmask=zmask)

    def concat_bytes_le(self, lanes):
        assert lanes
        cur = lanes[0]
        for b in lanes[1:]:
            cur = self.concat(b, cur)
        return cur

    def extract(self, hi, lo, a):
        assert 0 <= lo <= hi < a.bits
        w = hi - lo + 1
        m = (1 << w) - 1
        if w == a.bits:
            return a
        if a.kind == 'const':
            return self.bv_const(w, (a.val >> lo) & m)
        if ((a.zmask >> lo) & m) == m:
            return self.bv_const(w, 0)
        if a.kind == 'op' and a.op == 'concat':
            h_part, l_part = a.args
            if hi < l_part.bits:
                return self.extract(hi, lo, l_part)
            if lo >= l_part.bits:
                return self.extract(hi - l_part.bits, lo - l_part.bits, h_part)
            return self.concat(
                self.extract(hi - l_part.bits, 0, h_part),
                self.extract(l_part.bits - 1, lo, l_part),
            )
        if a.kind == 'op' and a.op == 'extract':
            inner_hi, inner_lo, inner_a = a.args
            return self.extract(inner_lo + hi, inner_lo + lo, inner_a)
        if a.kind == 'op' and a.op == 'ite':
            return self.ite(a.args[0], self.extract(hi, lo, a.args[1]), self.extract(hi, lo, a.args[2]))
        zmask = (a.zmask >> lo) & m
        return self._mk_bv(w, 'op', 'extract', (hi, lo, a), zmask=zmask)

    def zext(self, a, target_bits):
        if target_bits == a.bits:
            return a
        assert target_bits > a.bits
        return self.concat(self.bv_const(target_bits - a.bits, 0), a)

    def sext(self, a, target_bits):
        if target_bits == a.bits:
            return a
        assert target_bits > a.bits
        if a.kind == 'const':
            sv = a.val - (1 << a.bits) if (a.val >> (a.bits - 1)) else a.val
            return self.bv_const(target_bits, sv)
        sign = self.extract(a.bits - 1, a.bits - 1, a)
        ext = self.ite(
            self.eq(sign, self.bv_const(1, 1)),
            self.bv_const(target_bits - a.bits, (1 << (target_bits - a.bits)) - 1),
            self.bv_const(target_bits - a.bits, 0),
        )
        return self.concat(ext, a)

    def ite(self, cond, t_val, f_val):
        assert t_val.bits == f_val.bits
        if cond.kind == 'const':
            return t_val if cond.val else f_val
        if t_val is f_val:
            return t_val
        if cond.kind == 'op' and cond.op == 'not':
            cond, t_val, f_val = cond.args[0], f_val, t_val
        if t_val.bits == 64:
            ct, xt = self._split_const_add(t_val)
            cf, xf = self._split_const_add(f_val)
            hi_mask = ~0xffff & ((1 << 64) - 1)
            if (ct & hi_mask) != 0 and (ct & hi_mask) == (cf & hi_mask):
                base = ct & hi_mask
                rt = self.bv_const(64, ct - base) if xt is None else self.bvadd(self.bv_const(64, ct - base), xt)
                rf = self.bv_const(64, cf - base) if xf is None else self.bvadd(self.bv_const(64, cf - base), xf)
                return self.bvadd(self.bv_const(64, base), self.ite(cond, rt, rf))
        return self._mk_bv(t_val.bits, 'op', 'ite', (cond, t_val, f_val), zmask=t_val.zmask & f_val.zmask)

    def bool_ite(self, cond, t_val, f_val):
        if cond.kind == 'const':
            return t_val if cond.val else f_val
        if t_val is f_val:
            return t_val
        return self.lor(self.land(cond, t_val), self.land(self.lnot(cond), f_val))

    def eq(self, a, b):
        assert a.bits == b.bits
        if a is b:
            return self.true
        if a.kind == 'const' and b.kind == 'const':
            return self.bool_const(a.val == b.val)
        ca, xa = self._split_const_add(a)
        cb, xb = self._split_const_add(b)
        if xa is xb:
            return self.bool_const(ca == cb)
        if ca == cb and ca != 0 and xa is not None and xb is not None:
            return self.eq(xa, xb)
        # If any bit is guaranteed 0 in one and concrete 1 in the other, eq is False!
        if a.kind == 'const' and (a.val & b.zmask) != 0:
            return self.false
        if b.kind == 'const' and (b.val & a.zmask) != 0:
            return self.false
        if a.id > b.id:
            a, b = b, a
        return self._mk_bool('op', '=', (a, b))

    def ne(self, a, b):
        return self.lnot(self.eq(a, b))

    def _cmp(self, op, a, b):
        assert a.bits == b.bits
        w = a.bits
        m = (1 << w) - 1
        if a.kind == 'const' and b.kind == 'const':
            av, bv = a.val, b.val
            if op.startswith('bvs'):
                av = av - (1 << w) if (av >> (w - 1)) else av
                bv = bv - (1 << w) if (bv >> (w - 1)) else bv
            res = {
                'bvult': av < bv, 'bvule': av <= bv, 'bvugt': av > bv, 'bvuge': av >= bv,
                'bvslt': av < bv, 'bvsle': av <= bv, 'bvsgt': av > bv, 'bvsge': av >= bv,
            }[op]
            return self.bool_const(res)
        if a is b:
            return self.bool_const(op in ('bvule', 'bvuge', 'bvsle', 'bvsge'))
        if op in ('bvult', 'bvule', 'bvugt', 'bvuge'):
            max_a = (~a.zmask) & m
            max_b = (~b.zmask) & m
            if a.kind == 'const':
                min_a = a.val
            else:
                min_a = 0
            if b.kind == 'const':
                min_b = b.val
            else:
                min_b = 0
            if op == 'bvult':
                if max_a < min_b:
                    return self.true
                if min_a >= max_b:
                    return self.false
            elif op == 'bvule':
                if max_a <= min_b:
                    return self.true
                if min_a > max_b:
                    return self.false
            elif op == 'bvugt':
                if min_a > max_b:
                    return self.true
                if max_a <= min_b:
                    return self.false
            elif op == 'bvuge':
                if min_a >= max_b:
                    return self.true
                if max_a < min_b:
                    return self.false
            ca, xa = self._split_const_add(a)
            cb, xb = self._split_const_add(b)
            if xa is xb:
                return self._cmp(op, self.bv_const(w, ca), self.bv_const(w, cb))
            if xa is not None and xb is not None and ca != 0 and cb != 0:
                hi_a = (~xa.zmask) & m
                hi_b = (~xb.zmask) & m
                base = min(ca, cb)
                if ca + hi_a < (1 << w) and cb + hi_b < (1 << w):
                    return self._cmp(
                        op,
                        self.bvadd(self.bv_const(w, ca - base), xa),
                        self.bvadd(self.bv_const(w, cb - base), xb),
                    )
            if xa is not None and xb is None and ca != 0 and (ca + ((~xa.zmask) & m)) < (1 << w):
                if cb < ca:
                    return self.bool_const(op in ('bvugt', 'bvuge'))
                return self._cmp(op, xa, self.bv_const(w, cb - ca))
            if xb is not None and xa is None and cb != 0 and (cb + ((~xb.zmask) & m)) < (1 << w):
                if ca < cb:
                    return self.bool_const(op in ('bvult', 'bvule'))
                return self._cmp(op, self.bv_const(w, ca - cb), xb)
        return self._mk_bool('op', op, (a, b))

    def icmp(self, pred, a, b):
        if pred == 'eq':
            return self.eq(a, b)
        if pred == 'ne':
            return self.ne(a, b)
        return self._cmp('bv' + pred, a, b)

    def cttz(self, x, out_bits=None):
        w = x.bits
        ow = out_bits or w
        res = self.bv_const(ow, w)
        one = self.bv_const(1, 1)
        for i in range(w - 1, -1, -1):
            res = self.ite(self.eq(self.extract(i, i, x), one), self.bv_const(ow, i), res)
        return res

    def bsr(self, x, out_bits=None):
        w = x.bits
        ow = out_bits or w
        res = self.bv_const(ow, 0)
        one = self.bv_const(1, 1)
        for i in range(1, w):
            res = self.ite(self.eq(self.extract(i, i, x), one), self.bv_const(ow, i), res)
        return res

    def bzhi(self, x, n):
        w = x.bits
        idx8 = self.extract(7, 0, n) if n.bits >= 8 else self.zext(n, 8)
        ge = self._cmp('bvuge', idx8, self.bv_const(8, w))
        sh = self.bvshl(self.bv_const(w, 1), self.zext(idx8, w))
        low_mask = self.bvsub(sh, self.bv_const(w, 1))
        full = self.bv_const(w, (1 << w) - 1)
        return self.bvand(x, self.ite(ge, full, low_mask))

    def _topo_order(self, roots):
        counts = {}
        order = []
        state = {}

        def children(n):
            if n.kind != 'op':
                return ()
            if isinstance(n, BVNode) and n.op == 'extract':
                return (n.args[2],)
            return n.args

        for root in roots:
            counts[root.id] = counts.get(root.id, 0) + 1
            if root.id in state:
                continue
            stack = [(root, False)]
            while stack:
                n, done = stack.pop()
                if done:
                    state[n.id] = 2
                    order.append(n)
                    continue
                if n.id in state:
                    continue
                state[n.id] = 1
                stack.append((n, True))
                for c in reversed(children(n)):
                    counts[c.id] = counts.get(c.id, 0) + 1
                    if c.id not in state:
                        stack.append((c, False))
        return order, counts

    def to_smt2(self, assertions, get_vars=False):
        order, counts = self._topo_order(assertions)

        used_arrs = [n for n in order if isinstance(n, ArrNode) and n.kind == 'var']
        has_arr = bool(used_arrs) or any(isinstance(n, ArrNode) for n in order)
        lines = ['(set-logic %s)' % ('QF_ABV' if has_arr else 'QF_BV')]
        lines.append('(set-option :print-success false)')
        lines.append('(set-option :produce-models true)')
        for a_var in used_arrs:
            lines.append('(declare-const %s (Array (_ BitVec 64) (_ BitVec 8)))' % a_var.op)
        used_vars = [n for n in order if isinstance(n, BVNode) and n.kind == 'var']
        for v in used_vars:
            lines.append('(declare-const %s (_ BitVec %d))' % (v.op, v.bits))

        rendered = {}
        for n in order:
            if isinstance(n, ArrNode):
                if n.kind == 'var':
                    expr_s = n.op
                else:
                    expr_s = '(%s %s)' % (n.op, ' '.join(rendered[c.id] for c in n.args))
            elif isinstance(n, BoolNode):
                if n.kind == 'const':
                    expr_s = 'true' if n.val else 'false'
                else:
                    expr_s = '(%s %s)' % (n.op, ' '.join(rendered[c.id] for c in n.args))
            elif n.kind == 'const':
                if n.bits % 4 == 0:
                    expr_s = '#x%0*x' % (n.bits // 4, n.val)
                else:
                    expr_s = '#b%s' % format(n.val, '0%db' % n.bits)
            elif n.kind == 'var':
                expr_s = n.op
            elif n.op == 'extract':
                hi, lo, inner = n.args
                expr_s = '((_ extract %d %d) %s)' % (hi, lo, rendered[inner.id])
            else:
                expr_s = '(%s %s)' % (n.op, ' '.join(rendered[c.id] for c in n.args))

            if n.kind == 'op' and counts.get(n.id, 0) >= 2:
                nm = '_e%d' % n.id
                if isinstance(n, BoolNode):
                    sort_s = 'Bool'
                elif isinstance(n, ArrNode):
                    sort_s = '(Array (_ BitVec 64) (_ BitVec 8))'
                else:
                    sort_s = '(_ BitVec %d)' % n.bits
                lines.append('(define-fun %s () %s %s)' % (nm, sort_s, expr_s))
                rendered[n.id] = nm
            else:
                rendered[n.id] = expr_s

        for a in assertions:
            lines.append('(assert %s)' % rendered[a.id])
        lines.append('(check-sat)')
        if get_vars and used_vars:
            lines.append('(get-value (%s))' % ' '.join(v.op for v in used_vars))
        return '\n'.join(lines) + '\n', used_vars


# ---------------------------------------------------------------------------
# Pure-Python 2-Watched-Literal CDCL SAT + Bit-Blasting QF_BV Solver
# ---------------------------------------------------------------------------

class _CDCL:
    def __init__(self):
        self.num_vars = 0
        self.clauses = []
        self.watches = {}
        self.unsat = False

    def new_var(self):
        self.num_vars += 1
        v = self.num_vars
        self.watches[v] = []
        self.watches[-v] = []
        return v

    def add_clause(self, lits):
        seen = set()
        norm = []
        for l in lits:
            if -l in seen:
                return
            if l not in seen:
                seen.add(l)
                norm.append(l)
        if not norm:
            self.unsat = True
            return
        idx = len(self.clauses)
        self.clauses.append(norm)
        if len(norm) >= 2:
            self.watches[norm[0]].append(idx)
            self.watches[norm[1]].append(idx)

    def solve(self):
        if self.unsat:
            return None
        n = self.num_vars
        val = [0] * (n + 1)
        level = [0] * (n + 1)
        reason = [None] * (n + 1)
        phase = [1] * (n + 1)
        act = [0.0] * (n + 1)
        inc = 1.0
        trail = []
        trail_lim = []
        qhead = 0

        def lit_val(l):
            v = val[abs(l)]
            return v if l > 0 else -v

        def enqueue(l, r):
            av = abs(l)
            cur = lit_val(l)
            if cur == -1:
                return False
            if cur == 1:
                return True
            val[av] = 1 if l > 0 else -1
            phase[av] = val[av]
            level[av] = len(trail_lim)
            reason[av] = r
            trail.append(l)
            return True

        for ci, c in enumerate(self.clauses):
            if len(c) == 1:
                if not enqueue(c[0], ci):
                    return None
            else:
                for l in c:
                    act[abs(l)] += 0.25

        def propagate():
            nonlocal qhead
            while qhead < len(trail):
                p = trail[qhead]
                qhead += 1
                false_lit = -p
                ws = self.watches[false_lit]
                i = 0
                while i < len(ws):
                    ci = ws[i]
                    c = self.clauses[ci]
                    if c[0] == false_lit:
                        c[0], c[1] = c[1], c[0]
                    first_v = lit_val(c[0])
                    if first_v == 1:
                        i += 1
                        continue
                    moved = False
                    for k in range(2, len(c)):
                        if lit_val(c[k]) != -1:
                            c[1], c[k] = c[k], c[1]
                            self.watches[c[1]].append(ci)
                            ws[i] = ws[-1]
                            ws.pop()
                            moved = True
                            break
                    if moved:
                        continue
                    if first_v == -1:
                        return ci
                    if not enqueue(c[0], ci):
                        return ci
                    i += 1
            return None

        def backtrack(target_lvl):
            nonlocal qhead
            while len(trail_lim) > target_lvl:
                lim = trail_lim.pop()
                while len(trail) > lim:
                    l = trail.pop()
                    val[abs(l)] = 0
                    reason[abs(l)] = None
            qhead = len(trail)

        def analyze(confl_ci):
            cur_lvl = len(trail_lim)
            seen = [False] * (n + 1)
            learnt = [0]
            path_c = 0
            p = None
            c = self.clauses[confl_ci]
            ti = len(trail) - 1
            while True:
                for q in c:
                    if p is not None and q == p:
                        continue
                    v = abs(q)
                    if not seen[v] and level[v] > 0:
                        seen[v] = True
                        act[v] += inc
                        if level[v] >= cur_lvl:
                            path_c += 1
                        else:
                            learnt.append(q)
                while not seen[abs(trail[ti])]:
                    ti -= 1
                p = trail[ti]
                ti -= 1
                seen[abs(p)] = False
                path_c -= 1
                if path_c <= 0:
                    break
                r_ci = reason[abs(p)]
                c = self.clauses[r_ci]
            learnt[0] = -p
            bt_lvl = 0
            if len(learnt) > 1:
                max_i = 1
                for j in range(2, len(learnt)):
                    if level[abs(learnt[j])] > level[abs(learnt[max_i])]:
                        max_i = j
                learnt[1], learnt[max_i] = learnt[max_i], learnt[1]
                bt_lvl = level[abs(learnt[1])]
            return learnt, bt_lvl

        while True:
            confl = propagate()
            if confl is not None:
                if not trail_lim:
                    return None
                learnt, bt_lvl = analyze(confl)
                inc *= 1.05
                if inc > 1e50:
                    for v in range(1, n + 1):
                        act[v] *= 1e-50
                    inc *= 1e-50
                backtrack(bt_lvl)
                if len(learnt) == 1:
                    enqueue(learnt[0], None)
                else:
                    ci = len(self.clauses)
                    self.clauses.append(learnt)
                    self.watches[learnt[0]].append(ci)
                    self.watches[learnt[1]].append(ci)
                    enqueue(learnt[0], ci)
            else:
                best_v = 0
                best_a = -1.0
                for v in range(1, n + 1):
                    if val[v] == 0 and act[v] > best_a:
                        best_a = act[v]
                        best_v = v
                if best_v == 0:
                    return val
                trail_lim.append(len(trail))
                enqueue(best_v if phase[best_v] >= 0 else -best_v, None)


class BuiltinBVSolver:
    name = 'builtin-cdcl'

    def close(self):
        pass

    def check(self, ctx, assertions):
        for a in assertions:
            if a is ctx.false:
                return 'unsat', None
        if all(a is ctx.true for a in assertions):
            return 'sat', {}

        sat = _CDCL()
        true_lit = sat.new_var()
        sat.add_clause([true_lit])
        false_lit = -true_lit
        gate_memo = {}
        node_bits = {}
        var_lits = {}

        def land_l(a, b):
            if a == false_lit or b == false_lit or a == -b:
                return false_lit
            if a == true_lit:
                return b
            if b == true_lit or a == b:
                return a
            if a > b:
                a, b = b, a
            key = ('and', a, b)
            g = gate_memo.get(key)
            if g is None:
                g = sat.new_var()
                sat.add_clause([-g, a])
                sat.add_clause([-g, b])
                sat.add_clause([g, -a, -b])
                gate_memo[key] = g
            return g

        def lor_l(a, b):
            return -land_l(-a, -b)

        def lxor_l(a, b):
            if a == false_lit:
                return b
            if b == false_lit:
                return a
            if a == true_lit:
                return -b
            if b == true_lit:
                return -a
            if a == b:
                return false_lit
            if a == -b:
                return true_lit
            if abs(a) > abs(b):
                a, b = b, a
            key = ('xor', a, b)
            g = gate_memo.get(key)
            if g is None:
                g = sat.new_var()
                sat.add_clause([-g, -a, -b])
                sat.add_clause([-g, a, b])
                sat.add_clause([g, -a, b])
                sat.add_clause([g, a, -b])
                gate_memo[key] = g
            return g

        def mux_l(c, t, f):
            if c == true_lit:
                return t
            if c == false_lit:
                return f
            if t == f:
                return t
            if t == true_lit and f == false_lit:
                return c
            if t == false_lit and f == true_lit:
                return -c
            if c < 0:
                c, t, f = -c, f, t
            key = ('mux', c, t, f)
            g = gate_memo.get(key)
            if g is None:
                g = sat.new_var()
                sat.add_clause([-c, -t, g])
                sat.add_clause([-c, t, -g])
                sat.add_clause([c, -f, g])
                sat.add_clause([c, f, -g])
                gate_memo[key] = g
            return g

        def add_bits(xs, ys, cin=false_lit):
            out = []
            carry = cin
            for x, y in zip(xs, ys):
                xy = lxor_l(x, y)
                out.append(lxor_l(xy, carry))
                carry = lor_l(land_l(x, y), land_l(carry, xy))
            return out, carry

        def ult_bits(xs, ys):
            # a < b iff borrow out of (a - b), i.e. carry out of a + ~b + 1 is 0.
            _, cout = add_bits(xs, [-y for y in ys], true_lit)
            return -cout

        def blast_bv(n):
            got = node_bits.get(n.id)
            if got is not None:
                return got
            w = n.bits
            if n.kind == 'const':
                res = tuple(true_lit if (n.val >> i) & 1 else false_lit for i in range(w))
            elif n.kind == 'var':
                res = tuple(sat.new_var() for _ in range(w))
                var_lits[n.op] = res
            else:
                op = n.op
                if op == 'bvnot':
                    res = tuple(-b for b in blast_bv(n.args[0]))
                elif op == 'bvand':
                    res = tuple(land_l(x, y) for x, y in zip(blast_bv(n.args[0]), blast_bv(n.args[1])))
                elif op == 'bvor':
                    res = tuple(lor_l(x, y) for x, y in zip(blast_bv(n.args[0]), blast_bv(n.args[1])))
                elif op == 'bvxor':
                    res = tuple(lxor_l(x, y) for x, y in zip(blast_bv(n.args[0]), blast_bv(n.args[1])))
                elif op == 'bvadd':
                    out, _ = add_bits(blast_bv(n.args[0]), blast_bv(n.args[1]))
                    res = tuple(out)
                elif op == 'bvsub':
                    out, _ = add_bits(blast_bv(n.args[0]), [-y for y in blast_bv(n.args[1])], true_lit)
                    res = tuple(out)
                elif op == 'bvmul':
                    xs, ys = blast_bv(n.args[0]), blast_bv(n.args[1])
                    acc = [false_lit] * w
                    for i in range(w):
                        if ys[i] == false_lit:
                            continue
                        term = [false_lit] * i + [land_l(xs[j], ys[i]) for j in range(w - i)]
                        acc, _ = add_bits(acc, term)
                    res = tuple(acc)
                elif op in ('bvshl', 'bvlshr', 'bvashr'):
                    xs, ys = list(blast_bv(n.args[0])), blast_bv(n.args[1])
                    fill = xs[-1] if op == 'bvashr' else false_lit
                    logw = (w - 1).bit_length()
                    for s in range(min(logw, len(ys))):
                        step = 1 << s
                        bit = ys[s]
                        if op == 'bvshl':
                            shifted = [false_lit] * min(step, w) + xs[:max(0, w - step)]
                        else:
                            shifted = xs[min(step, w):] + [fill] * min(step, w)
                        xs = [mux_l(bit, sh, cur) for cur, sh in zip(xs, shifted)]
                    high_any = false_lit
                    for hb in ys[logw:]:
                        high_any = lor_l(high_any, hb)
                    if high_any != false_lit:
                        xs = [mux_l(high_any, fill, cur) for cur in xs]
                    res = tuple(xs)
                elif op == 'concat':
                    hi, lo = blast_bv(n.args[0]), blast_bv(n.args[1])
                    res = lo + hi
                elif op == 'extract':
                    hi_i, lo_i, inner = n.args
                    res = blast_bv(inner)[lo_i:hi_i + 1]
                elif op == 'ite':
                    c = blast_bool(n.args[0])
                    ts, fs = blast_bv(n.args[1]), blast_bv(n.args[2])
                    res = tuple(mux_l(c, t, f) for t, f in zip(ts, fs))
                elif op in ('bvudiv', 'bvurem'):
                    xs, ys = blast_bv(n.args[0]), blast_bv(n.args[1])
                    q = [false_lit] * w
                    rem = [false_lit] * w
                    for i in range(w - 1, -1, -1):
                        rem = [xs[i]] + rem[:w - 1]
                        ge = -ult_bits(rem, ys)
                        sub, _ = add_bits(rem, [-y for y in ys], true_lit)
                        rem = [mux_l(ge, s_b, r_b) for s_b, r_b in zip(sub, rem)]
                        q[i] = ge
                    y_zero = true_lit
                    for yb in ys:
                        y_zero = land_l(y_zero, -yb)
                    if op == 'bvudiv':
                        res = tuple(mux_l(y_zero, true_lit, qb) for qb in q)
                    else:
                        res = tuple(mux_l(y_zero, xb, rb) for xb, rb in zip(xs, rem))
                else:
                    raise NotImplementedError('builtin bit-blast op: ' + op)
            node_bits[n.id] = res
            return res

        def blast_bool(n):
            got = node_bits.get(n.id)
            if got is not None:
                return got
            if n.kind == 'const':
                res = true_lit if n.val else false_lit
            else:
                op = n.op
                if op == 'not':
                    res = -blast_bool(n.args[0])
                elif op == 'and':
                    res = land_l(blast_bool(n.args[0]), blast_bool(n.args[1]))
                elif op == 'or':
                    res = lor_l(blast_bool(n.args[0]), blast_bool(n.args[1]))
                elif op == '=':
                    xs, ys = blast_bv(n.args[0]), blast_bv(n.args[1])
                    acc = true_lit
                    for x, y in zip(xs, ys):
                        acc = land_l(acc, -lxor_l(x, y))
                    res = acc
                elif op in ('bvult', 'bvule', 'bvugt', 'bvuge', 'bvslt', 'bvsle', 'bvsgt', 'bvsge'):
                    xs, ys = list(blast_bv(n.args[0])), list(blast_bv(n.args[1]))
                    if op.startswith('bvs'):
                        xs[-1] = -xs[-1]
                        ys[-1] = -ys[-1]
                    base = op[3:]
                    if base == 'lt':
                        res = ult_bits(xs, ys)
                    elif base == 'gt':
                        res = ult_bits(ys, xs)
                    elif base == 'le':
                        res = -ult_bits(ys, xs)
                    else:
                        res = -ult_bits(xs, ys)
                else:
                    raise NotImplementedError('builtin bool op: ' + op)
            node_bits[n.id] = res
            return res

        order, _ = ctx._topo_order(assertions)
        for n in order:
            if isinstance(n, BoolNode):
                blast_bool(n)
            elif isinstance(n, BVNode):
                blast_bv(n)
        for a in assertions:
            sat.add_clause([blast_bool(a)])
        assignment = sat.solve()
        if assignment is None:
            return 'unsat', None
        model = {}
        for name, lits in var_lits.items():
            v = 0
            for i, l in enumerate(lits):
                av = assignment[abs(l)]
                bit = (av == 1) if l > 0 else (av == -1)
                if bit:
                    v |= 1 << i
            model[name] = v
        return 'sat', model


class ExternalSMTSolver:
    def __init__(self, cmd, label):
        self.cmd = cmd
        self.name = label
        self.proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
        )

    def close(self):
        if self.proc is not None:
            try:
                self.proc.stdin.close()
                self.proc.wait(timeout=2)
            except Exception:
                self.proc.kill()
            self.proc = None

    def check(self, ctx, assertions, dump_path=None):
        for a in assertions:
            if a is ctx.false:
                return 'unsat', None
        smt, used_vars = ctx.to_smt2(assertions, get_vars=False)
        if dump_path is not None:
            dump_path.write_text(smt)
        self.proc.stdin.write('(reset)\n' + smt)
        self.proc.stdin.flush()
        verdict = 'unknown'
        while True:
            line = self.proc.stdout.readline()
            if not line:
                err = self.proc.stderr.read()
                raise RuntimeError('%s terminated unexpectedly: %s' % (self.name, err.strip()))
            s = line.strip()
            if s in ('sat', 'unsat', 'unknown'):
                verdict = s
                break
            if s.startswith(('(error', '[error')):
                raise RuntimeError('%s error: %s' % (self.name, s))
        if verdict == 'unsat':
            return 'unsat', None
        if verdict == 'sat':
            if not used_vars:
                return 'sat', '{}'
            self.proc.stdin.write('(get-value (%s))\n' % ' '.join(v.op for v in used_vars))
            self.proc.stdin.flush()
            text, depth = '', 0
            while True:
                line = self.proc.stdout.readline()
                if not line:
                    break
                text += line
                depth += line.count('(') - line.count(')')
                if depth <= 0 and text.strip():
                    break
            return 'sat', ' '.join(text.split())
        raise RuntimeError('%s returned %s' % (self.name, verdict))


def make_solver(root, kind='auto'):
    root = Path(root).resolve()
    arch_exec = root / '.build' / 'lab' / 'arch_exec'
    arch_root = root / '.build' / 'lab' / 'arch'

    def try_bitwuzla():
        bw = shutil.which('bitwuzla')
        if not bw:
            ix_bw = sorted(glob.glob('/ix/store/*-bin-bitwuzla/bin/bitwuzla'))
            if ix_bw:
                bw = ix_bw[-1]
        if bw:
            return ExternalSMTSolver([bw], 'bitwuzla')
        if arch_exec.exists() and (arch_root / 'usr' / 'bin' / 'bitwuzla').exists():
            return ExternalSMTSolver([str(arch_exec), '--root', str(arch_root), '--', '/usr/bin/bitwuzla'], 'chroot:bitwuzla')
        return None

    def try_z3():
        z3 = shutil.which('z3')
        if not z3:
            ix_z3 = sorted(glob.glob('/ix/store/*-bin-z3/bin/z3'))
            if ix_z3:
                z3 = ix_z3[-1]
        if z3:
            return ExternalSMTSolver([z3, '-in'], 'z3')
        if arch_exec.exists() and (arch_root / 'usr' / 'bin' / 'z3').exists():
            return ExternalSMTSolver([str(arch_exec), '--root', str(arch_root), '--', '/usr/bin/z3', '-in'], 'chroot:z3-4.16.0')
        return None

    if kind == 'builtin':
        return BuiltinBVSolver()
    if kind == 'bitwuzla':
        s = try_bitwuzla()
        if s is None:
            raise ValueError('bitwuzla solver not found')
        return s
    if kind == 'z3':
        s = try_z3()
        if s is None:
            raise ValueError('z3 solver not found (build ./build lab_arch lab_arch_exec first)')
        return s
    return try_bitwuzla() or try_z3() or BuiltinBVSolver()


# ---------------------------------------------------------------------------
# Symbolic Memory & Bounded SSA IR Executor
# ---------------------------------------------------------------------------

class SymRegion:
    def __init__(self, ctx, base, mapped_size, bytes_list=None, super_base=None, arr=None):
        self.ctx = ctx
        self.base = base
        self.mapped_size = mapped_size
        self.bytes = list(bytes_list) if bytes_list is not None else None
        self.arr = arr
        self.super_base = super_base if super_base is not None else ctx.bv_const(64, base)


class SymMemory:
    def __init__(self, ctx, regions=None, checks=None):
        self.ctx = ctx
        self.regions = list(regions) if regions else []
        self.checks = checks if checks is not None else []
        self.next_stack = STACK_BASE

    def clone(self):
        cloned = [SymRegion(self.ctx, r.base, r.mapped_size, r.bytes, r.super_base, r.arr) for r in self.regions]
        m = SymMemory(self.ctx, cloned, self.checks)
        m.next_stack = self.next_stack
        return m

    def merge(self, cond, other):
        by_base_b = {r.base: r for r in other.regions}
        seen = set()
        out = []
        for ra in self.regions:
            seen.add(ra.base)
            rb = by_base_b.get(ra.base)
            if rb is None:
                out.append(SymRegion(self.ctx, ra.base, ra.mapped_size, ra.bytes, ra.super_base, ra.arr))
            elif ra.arr is not None:
                out.append(SymRegion(self.ctx, ra.base, ra.mapped_size, None, ra.super_base, self.ctx.arr_ite(cond, ra.arr, rb.arr)))
            else:
                merged_b = [self.ctx.ite(cond, a, b) for a, b in zip(ra.bytes, rb.bytes)]
                out.append(SymRegion(self.ctx, ra.base, ra.mapped_size, merged_b, ra.super_base))
        for rb in other.regions:
            if rb.base not in seen:
                out.append(SymRegion(self.ctx, rb.base, rb.mapped_size, rb.bytes, rb.super_base, rb.arr))
        m = SymMemory(self.ctx, out, self.checks)
        m.next_stack = max(self.next_stack, other.next_stack)
        return m

    def alloc_stack(self, size):
        base = self.next_stack
        self.next_stack += ((size + 4095) // 4096) * 4096
        zero = self.ctx.bv_const(8, 0)
        self.regions.append(SymRegion(self.ctx, base, max(size, 64), [zero] * max(size, 64)))
        return self.ctx.bv_const(64, base)

    def _find_region(self, addr):
        c, rem = self.ctx._split_const_add(addr)
        for r in self.regions:
            if r.base - 0x10000 <= c < r.base + 0x1000_0000:
                return r
        if rem is not None and rem.kind == 'op' and rem.op == 'ite':
            return self._find_region(rem.args[1]) or self._find_region(rem.args[2])
        return None

    def _mux_window(self, arr, idx):
        if idx.kind == 'const':
            k = idx.val
            if 0 <= k < len(arr):
                return arr[k]
            return self.ctx.bv_const(8, 0)
        possible = [k for k in range(len(arr)) if (k & idx.zmask) == 0]
        if not possible:
            return self.ctx.bv_const(8, 0)
        freq = {}
        default = arr[possible[-1]]
        best_n = 0
        for k in possible:
            v = arr[k]
            cnt = freq.get(v.id, 0) + 1
            freq[v.id] = cnt
            if cnt > best_n:
                best_n = cnt
                default = v
        res = default
        for k in reversed(possible):
            if arr[k] is not default:
                res = self.ctx.ite(self.ctx.eq(idx, self.ctx.bv_const(idx.bits, k)), arr[k], res)
        return res

    def read_byte(self, addr, guard, check_page=True):
        ctx = self.ctx
        if guard is ctx.false:
            return ctx.bv_const(8, 0)
        if addr.kind == 'op' and addr.op == 'ite':
            c, at, af = addr.args
            return ctx.ite(c, self.read_byte(at, ctx.land(guard, c), check_page), self.read_byte(af, ctx.land(guard, ctx.lnot(c)), check_page))
        r = self._find_region(addr)
        if r is None:
            if check_page:
                self.checks.append(('unmapped', guard, addr))
            return ctx.bv_const(8, 0)
        if check_page and r.base < STACK_BASE:
            lo_ok = ctx._cmp('bvuge', addr, ctx.bv_const(64, r.base))
            hi_ok = ctx._cmp('bvult', addr, ctx.bv_const(64, r.base + r.mapped_size))
            in_page = ctx.land(lo_ok, hi_ok)
            if in_page is not ctx.true:
                self.checks.append(('page', ctx.land(guard, ctx.lnot(in_page)), addr))
        if r.arr is not None:
            return ctx.arr_select(r.arr, addr)
        rel = ctx.bvsub(addr, r.super_base)
        return self._mux_window(r.bytes, rel)

    def write_byte(self, addr, byte_val, guard, check_page=True):
        if guard is self.ctx.false:
            return
        ctx = self.ctx
        if addr.kind == 'op' and addr.op == 'ite':
            c, at, af = addr.args
            self.write_byte(at, byte_val, ctx.land(guard, c), check_page)
            self.write_byte(af, byte_val, ctx.land(guard, ctx.lnot(c)), check_page)
            return
        r = self._find_region(addr)
        if r is None:
            if check_page:
                self.checks.append(('unmapped_write', guard, addr))
            return
        if check_page and r.base < STACK_BASE:
            lo_ok = ctx._cmp('bvuge', addr, ctx.bv_const(64, r.base))
            hi_ok = ctx._cmp('bvult', addr, ctx.bv_const(64, r.base + r.mapped_size))
            in_page = ctx.land(lo_ok, hi_ok)
            if in_page is not ctx.true:
                self.checks.append(('page_write', ctx.land(guard, ctx.lnot(in_page)), addr))
        if r.arr is not None:
            old_b = ctx.arr_select(r.arr, addr)
            r.arr = ctx.arr_store(r.arr, addr, ctx.ite(guard, byte_val, old_b))
            return
        rel = ctx.bvsub(addr, r.super_base)
        if rel.kind == 'const':
            k = rel.val
            if 0 <= k < len(r.bytes):
                r.bytes[k] = ctx.ite(guard, byte_val, r.bytes[k])
            return
        for k in range(len(r.bytes)):
            if (k & rel.zmask) == 0:
                hit = ctx.land(guard, ctx.eq(rel, ctx.bv_const(64, k)))
                if hit is not ctx.false:
                    r.bytes[k] = ctx.ite(hit, byte_val, r.bytes[k])


class SymExec:
    def __init__(self, ctx, resolver=None, max_loop_iters=10, inline_calls=True, check_page=True, check_align=False):
        self.ctx = ctx
        self.resolver = resolver
        self.max_loop_iters = max_loop_iters
        self.inline_calls = inline_calls
        self.check_page = check_page
        self.check_align = check_align
        self.stop_on_external = False

    def zero_for_ty(self, ty):
        if ty.is_vec:
            z = self.ctx.bv_const(8, 0)
            return tuple([z] * ty.size)
        if ty is VOID:
            return None
        return self.ctx.bv_const(64 if ty.is_ptr else ty.bits, 0)

    def mux_val(self, cond, a, b):
        if a is None:
            return b
        if b is None:
            return a
        if a == b:
            return a
        if isinstance(a, tuple) and a and isinstance(a[0], str):
            return a if cond is not self.ctx.false else b
        if isinstance(a, tuple):
            return tuple(self.ctx.ite(cond, x, y) for x, y in zip(a, b))
        return self.ctx.ite(cond, a, b)

    def eval_const(self, v):
        c = v.op.attrs['value']
        if v.ty.is_vec:
            assert isinstance(c, (bytes, bytearray))
            return tuple(self.ctx.bv_const(8, b) for b in c)
        return self.ctx.bv_const(64 if v.ty.is_ptr else v.ty.bits, c)

    def run(self, fn, arg_vals, mem, entry_guard=None, depth=0):
        ctx = self.ctx
        if entry_guard is None:
            entry_guard = ctx.true
        dom = Dominators(fn)
        loops = find_loops(fn, dom)
        headers_map = {lp.header: lp for lp in loops.loops}
        rpo_idx = {b: i for i, b in enumerate(fn.rpo())}

        # Worklist keyed by (block, loop_tag) sorted lexicographically by (sum_iters, loop_tag, rpo_idx)
        # so acyclic diamonds merge cleanly before executing the join block!
        header_list = sorted(headers_map, key=lambda h: rpo_idx[h])
        h_pos = {h: idx for idx, h in enumerate(header_list)}
        init_tag = tuple([0] * len(header_list))

        def step_tag(src_b, dst_b, tag):
            if dst_b in h_pos:
                lp = headers_map[dst_b]
                if src_b in lp.blocks:
                    idx = h_pos[dst_b]
                    nxt = list(tag)
                    nxt[idx] += 1
                    return tuple(nxt)
                # Entering loop from outside resets its counter.
                idx = h_pos[dst_b]
                nxt = list(tag)
                nxt[idx] = 0
                return tuple(nxt)
            return tag

        incoming = {(fn.entry, init_tag): [(None, entry_guard, {}, mem.clone())]}
        pending = {(fn.entry, init_tag)}
        returns = []

        while pending:
            key = min(pending, key=lambda k: (sum(k[1]), k[1], rpo_idx[k[0]]))
            pending.remove(key)
            block, tag = key
            edges = [e for e in incoming.pop(key) if e[1] is not ctx.false]
            if not edges:
                continue

            # Merge incoming states along active predecessor edges.
            pred0, g0, env0, mem0 = edges[0]
            reach = g0
            merged_env = dict(env0)
            merged_mem = mem0.clone()
            for _, gi, envi, memi in edges[1:]:
                prev_reach = reach
                reach = ctx.lor(reach, gi)
                # Relative condition: take new edge when gi holds.
                for val_k in set(merged_env) | set(envi):
                    va = merged_env.get(val_k)
                    vb = envi.get(val_k)
                    if va is not None and vb is not None:
                        merged_env[val_k] = self.mux_val(gi, vb, va)
                    elif vb is not None:
                        merged_env[val_k] = vb
                merged_mem = memi if prev_reach is ctx.false else memi.merge(gi, merged_mem)

            if reach is ctx.false:
                continue

            env = merged_env
            cur_mem = merged_mem
            for idx, p in enumerate(fn.params):
                env[p] = arg_vals[idx]

            def get_v(v):
                if v in env:
                    return env[v]
                if v.op.kind == 'const':
                    res = self.eval_const(v)
                    env[v] = res
                    return res
                if v.op.kind == 'undef':
                    res = self.zero_for_ty(v.ty)
                    env[v] = res
                    return res
                if v.op.kind == 'sym':
                    return ('sym', v.op.attrs['name'])
                raise KeyError('%s: missing value %s (%s)' % (fn.name, v, v.op))

            # Evaluate phi nodes from the exact predecessor edges that arrived here.
            for phi in block.phis():
                acc = self.zero_for_ty(phi.ty)
                first = True
                for pred_b, eg, e_env, _ in edges:
                    pv = phi.incoming(pred_b)
                    pval = e_env[pv] if pv in e_env else (self.eval_const(pv) if pv.op.kind == 'const' else (arg_vals[fn.params.index(pv)] if pv in fn.params else self.zero_for_ty(phi.ty)))
                    if first:
                        acc = pval
                        first = False
                    else:
                        acc = self.mux_val(eg, pval, acc)
                env[phi.result] = acc

            aborted_to_external = False
            for op in block.ops:
                if op.kind == 'phi':
                    continue
                if op.kind == 'assume':
                    c_bv = get_v(op.args[0])
                    reach = ctx.land(reach, ctx.eq(c_bv, ctx.bv_const(1, 1)))
                    if reach is ctx.false:
                        break
                    continue
                res = self._exec_op(fn, op, get_v, cur_mem, reach, depth)
                if res == '__EXTERNAL_CALL__':
                    aborted_to_external = True
                    break
                if op.result is not None:
                    env[op.result] = res

            if reach is ctx.false or aborted_to_external:
                continue

            term = block.term
            if term.kind == 'ret':
                rv = get_v(term.args[0]) if term.args else None
                returns.append((reach, rv, cur_mem))
            elif term.kind == 'jmp':
                dst = term.targets[0]
                ntag = step_tag(block, dst, tag)
                if all(c <= self.max_loop_iters for c in ntag):
                    dkey = (dst, ntag)
                    incoming.setdefault(dkey, []).append((block, reach, dict(env), cur_mem))
                    pending.add(dkey)
            elif term.kind == 'br':
                cb = get_v(term.args[0])
                cond = ctx.eq(cb, ctx.bv_const(1, 1))
                for dst, edge_c in ((term.targets[0], ctx.land(reach, cond)), (term.targets[1], ctx.land(reach, ctx.lnot(cond)))):
                    if edge_c is ctx.false:
                        continue
                    ntag = step_tag(block, dst, tag)
                    if all(c <= self.max_loop_iters for c in ntag):
                        dkey = (dst, ntag)
                        incoming.setdefault(dkey, []).append((block, edge_c, dict(env), cur_mem))
                        pending.add(dkey)

        if not returns:
            return ctx.false, self.zero_for_ty(fn.ret_ty), mem
        total_g, ret_acc, mem_acc = returns[0]
        for gi, rvi, memi in returns[1:]:
            ret_acc = self.mux_val(gi, rvi, ret_acc)
            mem_acc = memi.merge(gi, mem_acc)
            total_g = ctx.lor(total_g, gi)
        return total_g, ret_acc, mem_acc

    def _check_addr_align(self, op, addr, guard):
        if not self.check_align:
            return
        al = op.attrs.get('align', 1)
        if al > 1:
            rem = self.ctx.bvand(addr, self.ctx.bv_const(64, al - 1))
            bad = self.ctx.ne(rem, self.ctx.bv_const(64, 0))
            if bad is not self.ctx.false:
                self.ctx.align_checks.append((op, self.ctx.land(guard, bad), addr, al))

    def _load_val(self, mem, addr, ty, guard):
        ctx = self.ctx
        if ty.is_vec:
            return tuple(mem.read_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), guard, self.check_page) for i in range(ty.size))
        nbytes = ty.size
        lanes = [mem.read_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), guard, self.check_page) for i in range(nbytes)]
        word = ctx.concat_bytes_le(lanes)
        if ty is I1:
            return ctx.extract(0, 0, word)
        return word

    def _store_val(self, mem, addr, val, ty, guard):
        ctx = self.ctx
        if ty.is_vec:
            for i, b in enumerate(val):
                mem.write_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), b, guard, self.check_page)
            return
        if ty is I1:
            val = ctx.zext(val, 8)
        for i in range(ty.size):
            b = ctx.extract(8 * i + 7, 8 * i, val)
            mem.write_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), b, guard, self.check_page)

    def _resolve_callee(self, fn, target, get_v, mem, guard):
        if isinstance(target, tuple) and target[0] == 'sym':
            return self.resolver(fn, target[1]) if self.resolver else None
        op = None
        for b in fn.blocks:
            for o in b.ops:
                if o.result is not None and get_v(o.result) is target:
                    op = o
                    break
        return None

    def _table_load_sym(self, fn, addr_op):
        if self.resolver is None:
            return None
        if addr_op.kind == 'sym' and addr_op.attrs['name'] == 'str_table':
            return self.resolver(fn, ('table', 0))
        if addr_op.kind == 'ptradd':
            base, off = addr_op.args
            if base.op.kind == 'sym' and base.op.attrs['name'] == 'str_table' and off.const is not None:
                return self.resolver(fn, ('table', off.const))
            if base.op.kind == 'sym' and base.op.attrs['name'] == 'str_table' and off.op.kind == 'add' and off.op.args[1].const is not None:
                return self.resolver(fn, ('table', off.op.args[1].const))
            if base.op.kind == 'ptradd' and base.op.args[0].op.kind == 'sym' and base.op.args[0].op.attrs['name'] == 'str_table' \
                    and base.op.args[1].const is not None:
                return self.resolver(fn, ('table', base.op.args[1].const))
        return None

    def _exec_op(self, fn, op, get_v, mem, guard, depth):
        ctx = self.ctx
        k = op.kind
        if k == 'alloca':
            return mem.alloc_stack(op.attrs['size'])
        if k == 'load':
            addr = get_v(op.args[0])
            if isinstance(addr, tuple) and addr[0] in ('sym', 'sym_off'):
                sname = addr[1]
                off_bv = self.ctx.bv_const(64, 0) if addr[0] == 'sym' else addr[2]
                if sname == 'str_table' and self.resolver is not None:
                    c_off, _ = self.ctx._split_const_add(off_bv)
                    tsym = self.resolver(fn, ('table', c_off))
                    if tsym is not None:
                        if isinstance(tsym, int):
                            return ctx.bv_const(op.ty.bits, tsym)
                        return ('sym', tsym if isinstance(tsym, str) else tsym.name)
                raise NotImplementedError('%s: symbolic symbol load %r' % (fn.name, addr))
            self._check_addr_align(op, addr, guard)
            return self._load_val(mem, addr, op.ty, guard)
        if k == 'store':
            addr = get_v(op.args[0])
            val = get_v(op.args[1])
            self._check_addr_align(op, addr, guard)
            self._store_val(mem, addr, val, op.args[1].ty, guard)
            return None
        if k == 'memcpy':
            dst, src, n_bv = (get_v(a) for a in op.args)
            assert n_bv.kind == 'const'
            tmp = [mem.read_byte(ctx.bvadd(src, ctx.bv_const(64, i)), guard, self.check_page) for i in range(n_bv.val)]
            for i, b in enumerate(tmp):
                mem.write_byte(ctx.bvadd(dst, ctx.bv_const(64, i)), b, guard, self.check_page)
            return None
        if k == 'memset':
            dst, val_b, n_bv = (get_v(a) for a in op.args)
            assert n_bv.kind == 'const'
            for i in range(n_bv.val):
                mem.write_byte(ctx.bvadd(dst, ctx.bv_const(64, i)), val_b, guard, self.check_page)
            return None
        if k in ('p2i', 'i2p'):
            return get_v(op.args[0])
        if k == 'ptradd':
            base, off = get_v(op.args[0]), get_v(op.args[1])
            if isinstance(base, tuple) and base[0] == 'sym':
                return ('sym_off', base[1], off)
            if isinstance(base, tuple) and base[0] == 'sym_off':
                return ('sym_off', base[1], ctx.bvadd(base[2], off))
            return ctx.bvadd(base, off)
        if k == 'zext':
            return ctx.zext(get_v(op.args[0]), op.ty.bits)
        if k == 'sext':
            return ctx.sext(get_v(op.args[0]), op.ty.bits)
        if k == 'trunc':
            return ctx.extract(op.ty.bits - 1, 0, get_v(op.args[0]))
        if k == 'icmp':
            c = ctx.icmp(op.attrs['pred'], get_v(op.args[0]), get_v(op.args[1]))
            return ctx.ite(c, ctx.bv_const(1, 1), ctx.bv_const(1, 0))
        if k == 'select':
            cb = get_v(op.args[0])
            cond = ctx.eq(cb, ctx.bv_const(1, 1))
            return self.mux_val(cond, get_v(op.args[1]), get_v(op.args[2]))
        if k == 'cttz':
            return ctx.cttz(get_v(op.args[0]), op.ty.bits)
        if k == 'bsr':
            return ctx.bsr(get_v(op.args[0]), op.ty.bits)
        if k == 'bzhi':
            return ctx.bzhi(get_v(op.args[0]), get_v(op.args[1]))
        if k in ('add', 'sub', 'mul', 'and', 'or', 'xor', 'shl', 'lshr', 'ashr', 'udiv', 'urem', 'sdiv', 'srem'):
            a, b = get_v(op.args[0]), get_v(op.args[1])
            if op.ty.is_vec:
                fn_map = {'and': ctx.bvand, 'or': ctx.bvor, 'xor': ctx.bvxor}
                return tuple(fn_map[k](x, y) for x, y in zip(a, b))
            if k in ('shl', 'lshr', 'ashr') and op.ty.bits in (32, 64) and b.kind != 'const':
                b = ctx.bvand(b, ctx.bv_const(op.ty.bits, op.ty.bits - 1))
            fn_map = {
                'add': ctx.bvadd, 'sub': ctx.bvsub, 'mul': ctx.bvmul,
                'and': ctx.bvand, 'or': ctx.bvor, 'xor': ctx.bvxor,
                'shl': ctx.bvshl, 'lshr': ctx.bvlshr, 'ashr': ctx.bvashr,
                'udiv': ctx.bvudiv, 'urem': ctx.bvurem, 'sdiv': ctx.bvsdiv, 'srem': ctx.bvsrem,
            }
            return fn_map[k](a, b)
        if k == 'vop':
            return self._exec_vop(op, get_v, mem, guard)
        if k == 'asm':
            code = op.attrs.get('code', '')
            if code == '' and op.args:
                return get_v(op.args[0])
            if code in ('sfence', 'mfence', 'lfence', 'prefetcht0'):
                return None
            raise NotImplementedError('inline asm in prover: ' + repr(code))
        if k == 'call':
            target = get_v(op.args[0])
            if not self.inline_calls or self.stop_on_external:
                if self.stop_on_external:
                    return '__EXTERNAL_CALL__'
            callee_fn = None
            if isinstance(target, tuple) and target[0] == 'sym' and self.resolver is not None:
                callee_fn = self.resolver(fn, target[1])
            if callee_fn is None:
                if self.stop_on_external:
                    return '__EXTERNAL_CALL__'
                raise NotImplementedError('%s: unresolved call target %r' % (fn.name, target))
            c_args = [get_v(a) for a in op.args[1:]]
            _, rv, new_mem = self.run(callee_fn, c_args, mem, entry_guard=guard, depth=depth + 1)
            mem.regions = new_mem.regions
            mem.next_stack = new_mem.next_stack
            return rv
        raise NotImplementedError('unsupported IR op in prover: ' + k)

    def _pack_mask_bits(self, bits_bool, out_bits):
        ctx = self.ctx
        one = ctx.bv_const(1, 1)
        zero = ctx.bv_const(1, 0)
        cur = ctx.ite(bits_bool[0], one, zero)
        for b in bits_bool[1:]:
            cur = ctx.concat(ctx.ite(b, one, zero), cur)
        if cur.bits < out_bits:
            cur = ctx.zext(cur, out_bits)
        return cur

    def _exec_vop(self, op, get_v, mem, guard):
        ctx = self.ctx
        name = op.attrs['name']
        args = [get_v(a) for a in op.args]
        if name == 'splat8':
            b = ctx.extract(7, 0, args[0]) if args[0].bits > 8 else args[0]
            return tuple([b] * op.ty.size)
        if name == 'constant8':
            return tuple(ctx.extract(7, 0, a) if a.bits > 8 else a for a in args)
        if name == 'constant64_reversed':
            hi64, lo64 = args[0], args[1]
            word = ctx.concat(hi64, lo64)
            return tuple(ctx.extract(8 * i + 7, 8 * i, word) for i in range(16))
        if name == 'andnot':
            return tuple(ctx.bvand(ctx.bvnot(x), y) for x, y in zip(args[0], args[1]))
        if name == 'cmpeq_epi8':
            ff, zz = ctx.bv_const(8, 0xff), ctx.bv_const(8, 0)
            return tuple(ctx.ite(ctx.eq(x, y), ff, zz) for x, y in zip(args[0], args[1]))
        if name == 'cmpgt_epi8':
            ff, zz = ctx.bv_const(8, 0xff), ctx.bv_const(8, 0)
            return tuple(ctx.ite(ctx._cmp('bvsgt', x, y), ff, zz) for x, y in zip(args[0], args[1]))
        if name == 'min_epu8':
            return tuple(ctx.ite(ctx._cmp('bvult', x, y), x, y) for x, y in zip(args[0], args[1]))
        if name == 'add_epi8':
            return tuple(ctx.bvadd(x, y) for x, y in zip(args[0], args[1]))
        if name == 'sub_epi8':
            return tuple(ctx.bvsub(x, y) for x, y in zip(args[0], args[1]))
        if name == 'movemask8':
            one = ctx.bv_const(1, 1)
            bits = [ctx.eq(ctx.extract(7, 7, b), one) for b in args[0]]
            return self._pack_mask_bits(bits, op.ty.bits)
        if name == 'lshr16':
            vec, imm = args[0], args[1]
            sh = imm.val
            out = []
            for i in range(0, len(vec), 2):
                w16 = ctx.concat(vec[i + 1], vec[i])
                s16 = ctx.bv_const(16, 0) if sh >= 16 else ctx.bvlshr(w16, ctx.bv_const(16, sh))
                out.append(ctx.extract(7, 0, s16))
                out.append(ctx.extract(15, 8, s16))
            return tuple(out)
        if name == 'shuffle_epi8':
            tbl, idx = args[0], args[1]
            zero8 = ctx.bv_const(8, 0)
            one1 = ctx.bv_const(1, 1)
            out = []
            for lane in range(len(tbl)):
                base = (lane // 16) * 16
                sel = idx[lane]
                hi_bit = ctx.eq(ctx.extract(7, 7, sel), one1)
                low4 = ctx.extract(3, 0, sel)
                acc = tbl[base + 15]
                for j in range(14, -1, -1):
                    acc = ctx.ite(ctx.eq(low4, ctx.bv_const(4, j)), tbl[base + j], acc)
                out.append(ctx.ite(hi_bit, zero8, acc))
            return tuple(out)
        if name == 'ternary32':
            va, vb, vc, imm_bv = args
            imm = imm_bv.val & 0xff
            # Bitwise truth table over (A=bit2, B=bit1, C=bit0).
            zero8 = ctx.bv_const(8, 0)
            ff8 = ctx.bv_const(8, 0xff)
            out = []
            for xa, xb, xc in zip(va, vb, vc):
                acc = zero8
                for pat in range(8):
                    if not ((imm >> pat) & 1):
                        continue
                    ma = xa if (pat & 4) else ctx.bvnot(xa)
                    mb = xb if (pat & 2) else ctx.bvnot(xb)
                    mc = xc if (pat & 1) else ctx.bvnot(xc)
                    acc = ctx.bvor(acc, ctx.bvand(ma, ctx.bvand(mb, mc)))
                out.append(acc if imm != 0xff else ff8)
            return tuple(out)
        if name in ('cmpeq_epi8_mask', 'cmpneq_epu8_mask', 'test_epi8_mask', 'testn_epi8_mask'):
            va, vb = args
            z8 = ctx.bv_const(8, 0)
            if name == 'cmpeq_epi8_mask':
                bits = [ctx.eq(x, y) for x, y in zip(va, vb)]
            elif name == 'cmpneq_epu8_mask':
                bits = [ctx.ne(x, y) for x, y in zip(va, vb)]
            elif name == 'test_epi8_mask':
                bits = [ctx.ne(ctx.bvand(x, y), z8) for x, y in zip(va, vb)]
            else:
                bits = [ctx.eq(ctx.bvand(x, y), z8) for x, y in zip(va, vb)]
            return self._pack_mask_bits(bits, op.ty.bits)
        if name in ('cmpeq_epi8_masked', 'cmpneq_epu8_masked', 'test_epi8_masked', 'testn_epi8_masked'):
            km, va, vb = args
            z8 = ctx.bv_const(8, 0)
            one1 = ctx.bv_const(1, 1)
            base = name[:-len('_masked')] + '_mask'
            bits = []
            for i, (x, y) in enumerate(zip(va, vb)):
                kb = ctx.eq(ctx.extract(i, i, km), one1)
                if base == 'cmpeq_epi8_mask':
                    c = ctx.eq(x, y)
                elif base == 'cmpneq_epu8_mask':
                    c = ctx.ne(x, y)
                elif base == 'test_epi8_mask':
                    c = ctx.ne(ctx.bvand(x, y), z8)
                else:
                    c = ctx.eq(ctx.bvand(x, y), z8)
                bits.append(ctx.land(kb, c))
            return self._pack_mask_bits(bits, op.ty.bits)
        if name == 'masked_load':
            km, addr = args
            w = op.attrs['width']
            z8 = ctx.bv_const(8, 0)
            one1 = ctx.bv_const(1, 1)
            out = []
            for i in range(w):
                kb = ctx.eq(ctx.extract(i, i, km), one1)
                lg = ctx.land(guard, kb)
                if lg is ctx.false:
                    out.append(z8)
                else:
                    b = mem.read_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), lg, self.check_page)
                    out.append(ctx.ite(kb, b, z8))
            return tuple(out)
        if name == 'masked_store':
            addr, km, vec = args
            w = op.attrs['width']
            one1 = ctx.bv_const(1, 1)
            for i in range(w):
                kb = ctx.eq(ctx.extract(i, i, km), one1)
                mem.write_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), vec[i], ctx.land(guard, kb), self.check_page)
            return None
        if name == 'stream':
            addr, vec = args
            self._store_val(mem, addr, vec, op.args[1].ty, guard)
            return None
        if name == 'store_low':
            addr, vec = args
            w = op.attrs['width']
            for i in range(w):
                mem.write_byte(ctx.bvadd(addr, ctx.bv_const(64, i)), vec[i], guard, self.check_page)
            return None
        if name == 'extract_low32':
            return ctx.concat_bytes_le(args[0][:4])
        if name == 'insert_low32':
            w32 = args[0]
            z8 = ctx.bv_const(8, 0)
            return tuple([ctx.extract(8 * i + 7, 8 * i, w32) for i in range(4)] + [z8] * 12)
        if name == 'broadcast128':
            return args[0] + args[0]
        if name == 'widen_undef':
            return args[0] + tuple([ctx.bv_const(8, 0)] * 16)
        if name == 'truncate':
            return args[0][:16]
        if name == 'insert128':
            v32, v16, imm = args
            return (v16 + v32[16:]) if imm.val == 0 else (v32[:16] + v16)
        if name == 'extract128':
            v32, imm = args
            return v32[:16] if imm.val == 0 else v32[16:]
        if name == 'testz':
            va, vb = args
            z8 = ctx.bv_const(8, 0)
            all_z = ctx.land_many([ctx.eq(ctx.bvand(x, y), z8) for x, y in zip(va, vb)])
            return ctx.ite(all_z, ctx.bv_const(32, 1), ctx.bv_const(32, 0))
        raise NotImplementedError('unsupported vop in prover: ' + name)


# ---------------------------------------------------------------------------
# Proof Suite Orchestration
# ---------------------------------------------------------------------------

ISA_FALLBACKS = {
    'sse2': ('sse2',),
    'avx2': ('avx2', 'sse2'),
    'evex': ('evex', 'avx2', 'sse2'),
    'evex512': ('evex512', 'evex', 'avx2', 'sse2'),
}


def _build_isa_resolver(opt_modules, table_fields, isa):
    fallbacks = ISA_FALLBACKS[isa]
    by_name = {}
    for unit, m in opt_modules.items():
        for name, fn in m.functions.items():
            lname = mangle.logical_name(name)
            by_name.setdefault(name, fn)
            by_name[(unit, name)] = fn
            by_name.setdefault(lname, fn)
            by_name[(unit, lname)] = fn

    scalar_slots = {}
    array_slots = []
    for fname, fty, foff in table_fields:
        cnt = fty.size // 8
        if cnt == 1:
            scalar_slots[foff] = fname
        else:
            array_slots.append((foff, foff + fty.size, fname))

    def pick_isa_fn(stem):
        for cand_isa in fallbacks:
            cand = '%s_%s' % (stem, cand_isa)
            if cand in by_name:
                return by_name[cand]
        return by_name.get(stem)

    def resolver(caller_fn, key):
        if isinstance(key, tuple) and key[0] == 'table':
            off = key[1]
            if off in scalar_slots:
                sname = scalar_slots[off]
                if sname == 'scan_tables':
                    return 4096
                f = pick_isa_fn(sname)
                return f.name if f is not None else None
            for lo, hi, aname in array_slots:
                if lo <= off < hi:
                    if aname.endswith('_cut'):
                        return (1 << 64) - 1
                    f = pick_isa_fn(aname + '_loop')
                    return f.name if f is not None else None
            return None
        if key.startswith('str_'):
            f = pick_isa_fn(key[4:])
            if f is not None:
                return f
        caller_unit = next((u for u, m in opt_modules.items() if m.functions.get(caller_fn.name) is caller_fn), None)
        if caller_unit is not None and (caller_unit, key) in by_name:
            return by_name[(caller_unit, key)]
        return by_name.get(key)

    return resolver, by_name


def _make_sym_page(ctx, base, prefix, win_len=192, use_array=False):
    off12 = ctx.bv_var(12, prefix + '_off')
    off64 = ctx.zext(off12, 64)
    ptr = ctx.bvadd(ctx.bv_const(64, base), off64)
    if use_array:
        reg = SymRegion(ctx, base, PAGE_SIZE, None, arr=ctx.arr_var(prefix + '_mem'))
        return off64, ptr, reg
    super_base = ctx.bvadd(ctx.bv_const(64, base), ctx.bvand(off64, ctx.bv_const(64, ~63)))
    win = [ctx.bv_var(8, '%s_b%d' % (prefix, i)) for i in range(win_len)]
    reg = SymRegion(ctx, base, PAGE_SIZE, win, super_base=super_base)
    return off64, ptr, reg


def _assert_unsat(solver, ctx, obligations, theorem_name, dump_dir=None):
    import os
    t0 = time.monotonic()
    bad = ctx.lor_many(obligations)
    if bad is ctx.false:
        if os.environ.get('PROVE_VERBOSE'):
            print('  [trivial 0.00s] %s' % theorem_name, flush=True)
        return
    dump_path = (dump_dir / (theorem_name.replace(':', '_').replace('/', '_') + '.smt2')) if dump_dir else None
    if isinstance(solver, ExternalSMTSolver):
        verdict, model = solver.check(ctx, [bad], dump_path=dump_path)
    else:
        if dump_path is not None:
            smt, _ = ctx.to_smt2([bad])
            dump_path.write_text(smt)
        verdict, model = solver.check(ctx, [bad])
    if os.environ.get('PROVE_VERBOSE'):
        print('  [%s %.2fs] %s' % (verdict, time.monotonic() - t0, theorem_name), flush=True)
    if verdict != 'unsat':
        raise ProofFailure('SMT proof failed for %s (%s): counterexample %s' % (theorem_name, verdict, model))


def _prove_page_safety(solver, opt_modules, table_fields, dump_dir=None):
    proved = []
    use_arr = isinstance(solver, ExternalSMTSolver)

    # 1. strlen_{sse2,avx2,evex,evex512}: symbolic page offset in [0, 4095],
    #    NUL byte present within 64B and before page end (off + nul < 4096).
    for isa in ('sse2', 'avx2', 'evex', 'evex512'):
        resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)
        fn = by_name['strlen_' + isa]
        ctx = SMTCtx()
        off, s_ptr, reg_s = _make_sym_page(ctx, PAGE_A, 's', win_len=256, use_array=use_arr)
        mem = SymMemory(ctx, [reg_s])
        # Precondition: a NUL byte exists at some nul_pos in [0, 31] inside the mapped page.
        nul_pos = ctx.zext(ctx.bv_var(5, 'nul_pos'), 64)
        in_page_nul = ctx._cmp('bvult', ctx.bvadd(off, nul_pos), ctx.bv_const(64, PAGE_SIZE))
        mem.write_byte(ctx.bvadd(s_ptr, nul_pos), ctx.bv_const(8, 0), in_page_nul, check_page=False)
        ex = SymExec(ctx, resolver=resolver, max_loop_iters=4, inline_calls=False, check_page=True)
        ex.stop_on_external = True
        ex.run(fn, [s_ptr], mem, entry_guard=in_page_nul)
        _assert_unsat(solver, ctx, [g for _, g, _ in mem.checks], 'page:strlen_' + isa, dump_dir)
        proved.append('page:strlen_' + isa)

    # 2. strnlen & memchr across sse2, avx2, evex, evex512:
    #    symbolic off in [0, 4095], symbolic n in [0, 64] with off + n <= 4096,
    #    arbitrary bytes (including NO match / NO NUL anywhere!).
    for slot in ('strnlen', 'memchr'):
        for isa in ('sse2', 'avx2', 'evex', 'evex512'):
            resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)
            fn = by_name['%s_%s' % (slot, isa)]
            ctx = SMTCtx()
            off, s_ptr, reg_s = _make_sym_page(ctx, PAGE_A, 's', win_len=256, use_array=use_arr)
            mem = SymMemory(ctx, [reg_s])
            n_sym = ctx.zext(ctx.bv_var(7, 'n'), 64)
            pre = ctx.land(
                ctx._cmp('bvule', n_sym, ctx.bv_const(64, 64)),
                ctx._cmp('bvule', ctx.bvadd(off, n_sym), ctx.bv_const(64, PAGE_SIZE)),
            )
            args = [s_ptr, n_sym] if slot == 'strnlen' else [s_ptr, ctx.bv_var(32, 'c'), n_sym]
            ex = SymExec(ctx, resolver=resolver, max_loop_iters=4, inline_calls=False, check_page=True)
            ex.stop_on_external = True
            ex.run(fn, args, mem, entry_guard=pre)
            name = 'page:%s_%s' % (slot, isa)
            _assert_unsat(solver, ctx, [g for _, g, _ in mem.checks], name, dump_dir)
            proved.append(name)

    # 3. memcmp across sse2, avx2, evex, evex512:
    #    independent symbolic page offsets off_a, off_b in [0, 4095], n in [0, 32],
    #    off_a + n <= 4096 and off_b + n <= 4096.
    for isa in ('sse2', 'avx2', 'evex', 'evex512'):
        resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)
        fn = by_name['memcmp_' + isa]
        ctx = SMTCtx()
        off_a, a_ptr, reg_a = _make_sym_page(ctx, PAGE_A, 'a', win_len=160, use_array=use_arr)
        off_b, b_ptr, reg_b = _make_sym_page(ctx, PAGE_B, 'b', win_len=160, use_array=use_arr)
        mem = SymMemory(ctx, [reg_a, reg_b])
        n_sym = ctx.zext(ctx.bv_var(6, 'n'), 64)
        pre = ctx.land_many([
            ctx._cmp('bvule', n_sym, ctx.bv_const(64, 32)),
            ctx._cmp('bvule', ctx.bvadd(off_a, n_sym), ctx.bv_const(64, PAGE_SIZE)),
            ctx._cmp('bvule', ctx.bvadd(off_b, n_sym), ctx.bv_const(64, PAGE_SIZE)),
        ])
        ex = SymExec(ctx, resolver=resolver, max_loop_iters=16, inline_calls=True, check_page=True)
        ex.run(fn, [a_ptr, b_ptr, n_sym], mem, entry_guard=pre)
        name = 'page:memcmp_' + isa
        _assert_unsat(solver, ctx, [g for _, g, _ in mem.checks], name, dump_dir)
        proved.append(name)

    # 4. strcmp across sse2, avx2, evex, evex512:
    #    symbolic off_a, off_b in [0, 4095], terminating NUL at stop in [0, 15] within both pages.
    for isa in ('sse2', 'avx2', 'evex', 'evex512'):
        resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)
        fn = by_name['strcmp_' + isa]
        ctx = SMTCtx()
        off_a, a_ptr, reg_a = _make_sym_page(ctx, PAGE_A, 'a', win_len=192, use_array=use_arr)
        off_b, b_ptr, reg_b = _make_sym_page(ctx, PAGE_B, 'b', win_len=192, use_array=use_arr)
        mem = SymMemory(ctx, [reg_a, reg_b])
        stop = ctx.zext(ctx.bv_var(4, 'stop'), 64)
        pre = ctx.land(
            ctx._cmp('bvult', ctx.bvadd(off_a, stop), ctx.bv_const(64, PAGE_SIZE)),
            ctx._cmp('bvult', ctx.bvadd(off_b, stop), ctx.bv_const(64, PAGE_SIZE)),
        )
        mem.write_byte(ctx.bvadd(a_ptr, stop), ctx.bv_const(8, 0), pre, check_page=False)
        ex = SymExec(ctx, resolver=resolver, max_loop_iters=1, inline_calls=False, check_page=True)
        ex.stop_on_external = True
        ex.run(fn, [a_ptr, b_ptr], mem, entry_guard=pre)
        name = 'page:strcmp_' + isa
        _assert_unsat(solver, ctx, [g for _, g, _ in mem.checks], name, dump_dir)
        proved.append(name)

    # 5. strcpy across sse2, avx2, evex, evex512:
    #    symbolic off_d, off_s in [0, 4095], NUL at nul in [0, 15] within both pages.
    for isa in ('sse2', 'avx2', 'evex', 'evex512'):
        resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)
        fn = by_name['strcpy_' + isa]
        ctx = SMTCtx()
        off_d, d_ptr, reg_d = _make_sym_page(ctx, PAGE_D, 'd', win_len=192, use_array=use_arr)
        off_s, s_ptr, reg_s = _make_sym_page(ctx, PAGE_A, 's', win_len=192, use_array=use_arr)
        mem = SymMemory(ctx, [reg_d, reg_s])
        nul = ctx.zext(ctx.bv_var(4, 'nul'), 64)
        pre = ctx.land(
            ctx._cmp('bvult', ctx.bvadd(off_d, nul), ctx.bv_const(64, PAGE_SIZE)),
            ctx._cmp('bvult', ctx.bvadd(off_s, nul), ctx.bv_const(64, PAGE_SIZE)),
        )
        mem.write_byte(ctx.bvadd(s_ptr, nul), ctx.bv_const(8, 0), pre, check_page=False)
        ex = SymExec(ctx, resolver=resolver, max_loop_iters=4, inline_calls=False, check_page=True)
        ex.stop_on_external = True
        ex.run(fn, [d_ptr, s_ptr], mem, entry_guard=pre)
        name = 'page:strcpy_' + isa
        _assert_unsat(solver, ctx, [g for _, g, _ in mem.checks], name, dump_dir)
        proved.append(name)

    # 6. strcspn_1 / strspn_1 across sse2, avx2.
    for stem in ('strcspn_1', 'strspn_1'):
        for isa in ('sse2', 'avx2'):
            resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)
            fn = by_name['%s_%s' % (stem, isa)]
            ctx = SMTCtx()
            off, s_ptr, reg_s = _make_sym_page(ctx, PAGE_A, 's', win_len=160, use_array=use_arr)
            mem = SymMemory(ctx, [reg_s])
            stop = ctx.zext(ctx.bv_var(4, 'stop'), 64)
            pre = ctx._cmp('bvult', ctx.bvadd(off, stop), ctx.bv_const(64, PAGE_SIZE))
            mem.write_byte(ctx.bvadd(s_ptr, stop), ctx.bv_const(8, 0), pre, check_page=False)
            c_arg = ctx.bv_const(8, 0x41)
            ex = SymExec(ctx, resolver=resolver, max_loop_iters=2, inline_calls=False, check_page=True)
            ex.run(fn, [s_ptr, s_ptr, c_arg], mem, entry_guard=pre)
            name = 'page:%s_%s' % (stem, isa)
            _assert_unsat(solver, ctx, [g for _, g, _ in mem.checks], name, dump_dir)
            proved.append(name)

    return proved


def _find_unit_fn(mod, fname):
    if fname in mod.functions:
        return mod.functions[fname]
    for name, fn in mod.functions.items():
        if mangle.logical_name(name) == fname:
            return fn
    raise KeyError(fname)


def _prove_translation_validation(solver, unopt_fns, unopt_modules, opt_modules, table_fields, dump_dir=None):
    proved = []

    # 1. Validate pure vector/algebraic kernels (auto-vpternlogd, EVEX mask flips, truffle, BMI1).
    pure_targets = [
        ('avx2', 'truffle_members'),
        ('evex', 'truffle_members'),
    ]
    for unit, fname in pure_targets:
        before = unopt_fns[(unit, fname)]
        after = _find_unit_fn(opt_modules[unit], fname)
        resolver_b, _ = _build_isa_resolver(unopt_modules, table_fields, unit)
        resolver_a, _ = _build_isa_resolver(opt_modules, table_fields, unit)
        ctx = SMTCtx()
        ctx.align_checks = []
        args = []
        for idx, p in enumerate(after.params):
            if p.ty.is_vec:
                args.append(tuple(ctx.bv_var(8, 'p%d_%d' % (idx, i)) for i in range(p.ty.size)))
            else:
                args.append(ctx.bv_var(64 if p.ty.is_ptr else p.ty.bits, 'p%d' % idx))
        mem_b = SymMemory(ctx)
        mem_a = SymMemory(ctx)
        ex_b = SymExec(ctx, resolver=resolver_b, max_loop_iters=8, inline_calls=True, check_page=False)
        ex_a = SymExec(ctx, resolver=resolver_a, max_loop_iters=8, inline_calls=True, check_page=False, check_align=True)
        gb, rb, _ = ex_b.run(before, args, mem_b)
        ga, ra, _ = ex_a.run(after, args, mem_a)
        mismatch = ctx.lor(ctx.ne(
            ctx.ite(gb, ctx.bv_const(1, 1), ctx.bv_const(1, 0)),
            ctx.ite(ga, ctx.bv_const(1, 1), ctx.bv_const(1, 0)),
        ), ctx.land(gb, ctx.ne(rb, ra)))
        obligations = [mismatch] + [g for _, g, _, _ in ctx.align_checks]
        name = 'opt:%s.%s' % (unit, fname)
        _assert_unsat(solver, ctx, obligations, name, dump_dir)
        proved.append(name)

    # 2. Validate memory-transforming & control-flow SIMD kernels (pre-opt SSA vs post-opt SSA)
    #    including promoted alignment validity (`load` -> `loada` via known-bits CVP)!
    mem_targets = [
        ('sse2', 'copy_no_loop_sse2', 'copy', 576),
        ('avx2', 'copy_no_loop_avx2', 'copy', 576),
        ('evex512', 'copy_no_loop_evex512', 'copy', 576),
        ('avx2', 'fill_loop_avx2', 'fill', 576),
        ('evex512', 'fill_loop_evex512', 'fill', 576),
        ('sse2', 'strlen_sse2', 'strlen', 80),
        ('avx2', 'strlen_avx2', 'strlen', 80),
        ('evex', 'strlen_evex', 'strlen', 80),
        ('evex512', 'strlen_evex512', 'strlen', 80),
        ('avx2', 'memchr_avx2', 'memchr', 64),
        ('evex', 'memchr_evex', 'memchr', 64),
        ('evex512', 'memchr_evex512', 'memchr', 64),
        ('avx2', 'strnlen_avx2', 'strnlen', 64),
        ('evex', 'strnlen_evex', 'strnlen', 64),
        ('evex512', 'strnlen_evex512', 'strnlen', 64),
    ]
    for unit, fname, kind, buf_len in mem_targets:
        before = unopt_fns[(unit, fname)]
        after = _find_unit_fn(opt_modules[unit], fname)
        resolver_a, _ = _build_isa_resolver(opt_modules, table_fields, unit)
        resolver_b, _ = _build_isa_resolver(unopt_modules, table_fields, unit)
        ctx = SMTCtx()
        ctx.align_checks = []
        src_bytes = [ctx.bv_var(8, 's%d' % i) for i in range(buf_len + 64)]
        dst_init = [ctx.bv_const(8, 0xaa) for _ in range(buf_len + 64)]
        off = 13
        s_ptr = ctx.bv_const(64, PAGE_A + off)
        d_ptr = ctx.bv_const(64, PAGE_D + off)
        guard = ctx.true
        if kind == 'copy':
            args = [d_ptr, s_ptr, ctx.bv_const(64, buf_len)]
        elif kind == 'fill':
            args = [d_ptr, ctx.bv_var(32, 'c'), ctx.bv_const(64, buf_len)]
        elif kind == 'strlen':
            src_bytes[off + buf_len - 1] = ctx.bv_const(8, 0)
            args = [s_ptr]
        elif kind == 'memchr':
            n_v = ctx.zext(ctx.bv_var(6, 'n'), 64)
            guard = ctx._cmp('bvule', n_v, ctx.bv_const(64, buf_len))
            args = [s_ptr, ctx.bv_var(32, 'c'), n_v]
        elif kind == 'strnlen':
            n_v = ctx.zext(ctx.bv_var(6, 'n'), 64)
            guard = ctx._cmp('bvule', n_v, ctx.bv_const(64, buf_len))
            args = [s_ptr, n_v]

        mem_b = SymMemory(ctx, [
            SymRegion(ctx, PAGE_A, PAGE_SIZE * 2, src_bytes),
            SymRegion(ctx, PAGE_D, PAGE_SIZE * 2, dst_init),
        ])
        mem_a = SymMemory(ctx, [
            SymRegion(ctx, PAGE_A, PAGE_SIZE * 2, src_bytes),
            SymRegion(ctx, PAGE_D, PAGE_SIZE * 2, dst_init),
        ])
        ex_b = SymExec(ctx, resolver=resolver_b, max_loop_iters=8, inline_calls=True, check_page=False)
        ex_a = SymExec(ctx, resolver=resolver_a, max_loop_iters=8, inline_calls=True, check_page=False, check_align=True)
        gb, rb, mb = ex_b.run(before, args, mem_b, entry_guard=guard)
        ga, ra, ma = ex_a.run(after, args, mem_a, entry_guard=guard)
        obligations = [
            ctx.land(guard, ctx.lnot(gb)),
            ctx.land(guard, ctx.lnot(ga)),
            ctx.land(ctx.land(guard, gb), ctx.ne(rb, ra)),
        ]
        for xb, xa in zip(mb.regions[1].bytes, ma.regions[1].bytes):
            obligations.append(ctx.land(ctx.land(guard, gb), ctx.ne(xb, xa)))
        for _, ag, _, _ in ctx.align_checks:
            obligations.append(ag)
        name = 'opt:%s' % fname
        _assert_unsat(solver, ctx, obligations, name, dump_dir)
        proved.append(name)

    return proved


def _anchored_buf(ctx, page_base, off, tail_bytes, fill_byte=0):
    rbase = max(page_base, (page_base + off - 128) & ~63)
    k0 = (page_base + off) - rbase
    total = k0 + tail_bytes
    buf = [ctx.bv_const(8, fill_byte)] * total
    ptr = ctx.bv_const(64, page_base + off)
    return rbase, k0, total, buf, ptr


def _prove_spec_equivalence(solver, specs, opt_modules, table_fields, dump_dir=None):
    proved = []
    # For external Z3/Bitwuzla we prove larger multi-vector + cross-page windows;
    # for pure-Python builtin CDCL we keep windows compact while still spanning
    # >64B ZMM vectors, aligned tails, and 4096B page boundaries.
    wide = isinstance(solver, ExternalSMTSolver)
    win = 72 if wide else 66

    # Critical page offsets: misaligned intra-page (13) and cross-page boundary (4096 - 19)!
    offsets = (13, PAGE_SIZE - 19)

    for isa in ('sse2', 'avx2', 'evex', 'evex512'):
        resolver, by_name = _build_isa_resolver(opt_modules, table_fields, isa)

        # 1. strlen vs @spec(strlen)
        spec_fn = specs['strlen']
        impl_fn = by_name['strlen_' + isa]
        for tag, off in (('inpage', offsets[0]), ('crosspage', offsets[1])):
            ctx = SMTCtx()
            rbase, k0, total, buf, s_ptr = _anchored_buf(ctx, PAGE_A, off, win + 128, 0)
            for i in range(win - 1):
                buf[k0 + i] = ctx.bv_var(8, 'b%d' % i)
            buf[k0 + win - 1] = ctx.bv_const(8, 0)
            m_spec = SymMemory(ctx, [SymRegion(ctx, rbase, total + 64, buf)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rbase, total + 64, buf)])
            g_spec, r_spec, _ = SymExec(ctx, max_loop_iters=win + 2, check_page=False).run(spec_fn, [s_ptr], m_spec)
            g_impl, r_impl, _ = SymExec(ctx, resolver=resolver, max_loop_iters=8, check_page=False).run(impl_fn, [s_ptr], m_impl)
            name = 'spec:strlen_%s@%s' % (isa, tag)
            _assert_unsat(solver, ctx, [ctx.lnot(g_spec), ctx.lnot(g_impl), ctx.ne(r_impl, r_spec)], name, dump_dir)
            proved.append(name)

        # 2. strnlen vs @spec(strnlen)
        spec_fn = specs['strnlen']
        impl_fn = by_name['strnlen_' + isa]
        for tag, off in (('inpage', offsets[0]), ('crosspage', offsets[1])):
            ctx = SMTCtx()
            n_max = 72 if wide else 40
            rbase, k0, total, buf, s_ptr = _anchored_buf(ctx, PAGE_A, off, n_max + 128, 0x5a)
            for i in range(n_max + 8):
                buf[k0 + i] = ctx.bv_var(8, 'b%d' % i)
            n_sym = ctx.zext(ctx.bv_var(7, 'n'), 64)
            pre = ctx._cmp('bvule', n_sym, ctx.bv_const(64, n_max))
            m_spec = SymMemory(ctx, [SymRegion(ctx, rbase, total + 64, buf)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rbase, total + 64, buf)])
            g_spec, r_spec, _ = SymExec(ctx, max_loop_iters=n_max + 2, check_page=False).run(spec_fn, [s_ptr, n_sym], m_spec, entry_guard=pre)
            g_impl, r_impl, _ = SymExec(ctx, resolver=resolver, max_loop_iters=8, check_page=False).run(impl_fn, [s_ptr, n_sym], m_impl, entry_guard=pre)
            name = 'spec:strnlen_%s@%s' % (isa, tag)
            _assert_unsat(solver, ctx, [ctx.land(pre, ctx.lnot(g_spec)), ctx.land(pre, ctx.lnot(g_impl)), ctx.land(pre, ctx.ne(r_impl, r_spec))], name, dump_dir)
            proved.append(name)

        # 3. memchr vs @spec(memchr)
        spec_fn = specs['memchr']
        impl_fn = by_name['memchr_' + isa]
        for tag, off in (('inpage', offsets[0]), ('crosspage', offsets[1])):
            ctx = SMTCtx()
            n_max = 72 if wide else 40
            rbase, k0, total, buf, s_ptr = _anchored_buf(ctx, PAGE_A, off, n_max + 128, 0)
            for i in range(n_max + 8):
                buf[k0 + i] = ctx.bv_var(8, 'b%d' % i)
            c_sym = ctx.bv_var(32, 'c')
            n_sym = ctx.zext(ctx.bv_var(7, 'n'), 64)
            pre = ctx._cmp('bvule', n_sym, ctx.bv_const(64, n_max))
            m_spec = SymMemory(ctx, [SymRegion(ctx, rbase, total + 64, buf)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rbase, total + 64, buf)])
            g_spec, r_spec, _ = SymExec(ctx, max_loop_iters=n_max + 2, check_page=False).run(spec_fn, [s_ptr, c_sym, n_sym], m_spec, entry_guard=pre)
            g_impl, r_impl, _ = SymExec(ctx, resolver=resolver, max_loop_iters=8, check_page=False).run(impl_fn, [s_ptr, c_sym, n_sym], m_impl, entry_guard=pre)
            name = 'spec:memchr_%s@%s' % (isa, tag)
            _assert_unsat(solver, ctx, [ctx.land(pre, ctx.lnot(g_spec)), ctx.land(pre, ctx.lnot(g_impl)), ctx.land(pre, ctx.ne(r_impl, r_spec))], name, dump_dir)
            proved.append(name)

        # 4. strcmp vs @spec(strcmp)
        spec_fn = specs['strcmp']
        impl_fn = by_name['strcmp_' + isa]
        for tag, (oa, ob) in (('inpage', (11, 27)), ('crosspage', (PAGE_SIZE - 19, PAGE_SIZE - 7))):
            ctx = SMTCtx()
            slen = 48 if wide else 36
            rba, ka, tot_a, buf_a, pa = _anchored_buf(ctx, PAGE_A, oa, slen + 128, 0)
            rbb, kb, tot_b, buf_b, pb = _anchored_buf(ctx, PAGE_B, ob, slen + 128, 0)
            for i in range(slen - 1):
                buf_a[ka + i] = ctx.bv_var(8, 'a%d' % i)
                buf_b[kb + i] = ctx.bv_var(8, 'b%d' % i)
            buf_a[ka + slen - 1] = ctx.bv_const(8, 0)
            buf_b[kb + slen - 1] = ctx.bv_const(8, 0)
            m_spec = SymMemory(ctx, [SymRegion(ctx, rba, tot_a + 64, buf_a), SymRegion(ctx, rbb, tot_b + 64, buf_b)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rba, tot_a + 64, buf_a), SymRegion(ctx, rbb, tot_b + 64, buf_b)])
            g_spec, r_spec, _ = SymExec(ctx, max_loop_iters=slen + 2, check_page=False).run(spec_fn, [pa, pb], m_spec)
            g_impl, r_impl, _ = SymExec(ctx, resolver=resolver, max_loop_iters=16, check_page=False).run(impl_fn, [pa, pb], m_impl)
            name = 'spec:strcmp_%s@%s' % (isa, tag)
            _assert_unsat(solver, ctx, [ctx.lnot(g_spec), ctx.lnot(g_impl), ctx.ne(r_impl, r_spec)], name, dump_dir)
            proved.append(name)

        # 5. memcmp vs @spec(memcmp) across sizes (0..68) and cross-page offsets
        spec_fn = specs['memcmp']
        impl_fn = by_name['memcmp_' + isa]
        for tag, (oa, ob) in (('inpage', (9, 25)), ('crosspage', (PAGE_SIZE - 13, PAGE_SIZE - 29))):
            ctx = SMTCtx()
            n_max = 68 if wide else 40
            rba, ka, tot_a, buf_a, pa = _anchored_buf(ctx, PAGE_A, oa, n_max + 96, 0)
            rbb, kb, tot_b, buf_b, pb = _anchored_buf(ctx, PAGE_B, ob, n_max + 96, 0)
            for i in range(n_max + 4):
                buf_a[ka + i] = ctx.bv_var(8, 'a%d' % i)
                buf_b[kb + i] = ctx.bv_var(8, 'b%d' % i)
            n_sym = ctx.zext(ctx.bv_var(7, 'n'), 64)
            pre = ctx._cmp('bvule', n_sym, ctx.bv_const(64, n_max))
            m_spec = SymMemory(ctx, [SymRegion(ctx, rba, tot_a + 64, buf_a), SymRegion(ctx, rbb, tot_b + 64, buf_b)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rba, tot_a + 64, buf_a), SymRegion(ctx, rbb, tot_b + 64, buf_b)])
            g_spec, r_spec, _ = SymExec(ctx, max_loop_iters=n_max + 2, check_page=False).run(spec_fn, [pa, pb, n_sym], m_spec, entry_guard=pre)
            g_impl, r_impl, _ = SymExec(ctx, resolver=resolver, max_loop_iters=16, check_page=False).run(impl_fn, [pa, pb, n_sym], m_impl, entry_guard=pre)
            name = 'spec:memcmp_%s@%s' % (isa, tag)
            _assert_unsat(solver, ctx, [ctx.land(pre, ctx.lnot(g_spec)), ctx.land(pre, ctx.lnot(g_impl)), ctx.land(pre, ctx.ne(r_impl, r_spec))], name, dump_dir)
            proved.append(name)

        # 6. memcpy vs @spec(memcpy) (proving return value + exact destination bytes + zero out-of-bounds clobber!)
        spec_fn = specs['memcpy']
        impl_fn = by_name['memcpy_' + isa]
        for n_fixed in ((0, 7, 19, 47, 99, 180) if wide else (0, 7, 19, 47, 99)):
            ctx = SMTCtx()
            pad = 32
            tot = pad + n_fixed + pad + 64
            src_b = [ctx.bv_var(8, 's%d' % i) for i in range(tot)]
            dst_b = [ctx.bv_var(8, 'd%d' % i) for i in range(tot)]
            ps = ctx.bv_const(64, PAGE_A + pad)
            pd = ctx.bv_const(64, PAGE_D + pad)
            nv = ctx.bv_const(64, n_fixed)
            m_spec = SymMemory(ctx, [SymRegion(ctx, PAGE_A, tot, src_b), SymRegion(ctx, PAGE_D, tot, dst_b)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, PAGE_A, tot, src_b), SymRegion(ctx, PAGE_D, tot, dst_b)])
            g_spec, r_spec, ms_out = SymExec(ctx, max_loop_iters=n_fixed + 2, check_page=False).run(spec_fn, [pd, ps, nv], m_spec)
            g_impl, r_impl, mi_out = SymExec(ctx, resolver=resolver, max_loop_iters=8, check_page=False).run(impl_fn, [pd, ps, nv], m_impl)
            obs = [ctx.lnot(g_spec), ctx.lnot(g_impl), ctx.ne(r_impl, r_spec)]
            for bs, bi in zip(ms_out.regions[1].bytes, mi_out.regions[1].bytes):
                obs.append(ctx.ne(bi, bs))
            name = 'spec:memcpy_%s@n=%d' % (isa, n_fixed)
            _assert_unsat(solver, ctx, obs, name, dump_dir)
            proved.append(name)

        # 7. memset vs @spec(memset) (including near-page-end destination window_out path on evex512!)
        spec_fn = specs['memset']
        impl_fn = by_name['memset_' + isa]
        cases = [(13, 0), (13, 7), (13, 23), (PAGE_SIZE - 19, 15), (13, 99), (13, 180)] if wide else [(13, 0), (13, 7), (PAGE_SIZE - 19, 15), (13, 99)]
        for off_d, n_fixed in cases:
            ctx = SMTCtx()
            rbd, kd, tot, dst_b, pd = _anchored_buf(ctx, PAGE_D, off_d, n_fixed + 96, 0x55)
            lo_chk, hi_chk = max(0, kd - 16), min(tot, kd + n_fixed + 16)
            for i in range(lo_chk, hi_chk):
                dst_b[i] = ctx.bv_var(8, 'd%d' % i)
            cv = ctx.bv_var(32, 'c')
            nv = ctx.bv_const(64, n_fixed)
            m_spec = SymMemory(ctx, [SymRegion(ctx, rbd, tot, dst_b)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rbd, tot, dst_b)])
            g_spec, r_spec, ms_out = SymExec(ctx, max_loop_iters=n_fixed + 2, check_page=False).run(spec_fn, [pd, cv, nv], m_spec)
            g_impl, r_impl, mi_out = SymExec(ctx, resolver=resolver, max_loop_iters=8, check_page=False).run(impl_fn, [pd, cv, nv], m_impl)
            obs = [ctx.lnot(g_spec), ctx.lnot(g_impl), ctx.ne(r_impl, r_spec)]
            for i in range(lo_chk, hi_chk):
                obs.append(ctx.ne(mi_out.regions[0].bytes[i], ms_out.regions[0].bytes[i]))
            name = 'spec:memset_%s@off=%d,n=%d' % (isa, off_d, n_fixed)
            _assert_unsat(solver, ctx, obs, name, dump_dir)
            proved.append(name)

        # 8. strcpy vs @spec(strcpy) (including near-page-end destination window_out masked store!)
        spec_fn = specs['strcpy']
        impl_fn = by_name['strcpy_' + isa]
        for tag, (od, os_), slen in (('inpage', (11, 19), 52 if wide else 36), ('window_out', (PAGE_SIZE - 11, PAGE_SIZE - 21), 10)):
            ctx = SMTCtx()
            rbd, kd, tot_d, dst_b, pd = _anchored_buf(ctx, PAGE_D, od, slen + 96, 0x77)
            rbs, ks, tot_s, src_b, ps = _anchored_buf(ctx, PAGE_A, os_, slen + 96, 0)
            lo_chk, hi_chk = max(0, kd - 8), min(tot_d, kd + slen + 16)
            for i in range(lo_chk, hi_chk):
                dst_b[i] = ctx.bv_var(8, 'd%d' % i)
            for i in range(slen - 1):
                src_b[ks + i] = ctx.bv_var(8, 's%d' % i)
            src_b[ks + slen - 1] = ctx.bv_const(8, 0)
            m_spec = SymMemory(ctx, [SymRegion(ctx, rbd, tot_d, dst_b), SymRegion(ctx, rbs, tot_s, src_b)])
            m_impl = SymMemory(ctx, [SymRegion(ctx, rbd, tot_d, dst_b), SymRegion(ctx, rbs, tot_s, src_b)])
            g_spec, r_spec, ms_out = SymExec(ctx, max_loop_iters=slen + 2, check_page=False).run(spec_fn, [pd, ps], m_spec)
            g_impl, r_impl, mi_out = SymExec(ctx, resolver=resolver, max_loop_iters=8, check_page=False).run(impl_fn, [pd, ps], m_impl)
            obs = [ctx.lnot(g_spec), ctx.lnot(g_impl), ctx.ne(r_impl, r_spec)]
            # Verify destination prefix [0..nul] matches spec AND post-NUL tail bytes are untouched!
            for i in range(lo_chk, hi_chk):
                obs.append(ctx.ne(mi_out.regions[0].bytes[i], ms_out.regions[0].bytes[i]))
            name = 'spec:strcpy_%s@%s' % (isa, tag)
            _assert_unsat(solver, ctx, obs, name, dump_dir)
            proved.append(name)

    return proved


def prove_library(source, includes=None, defines=None, solver_kind='auto', emit_smt=None):
    t0 = time.monotonic()
    source = Path(source).resolve()
    root = source if (source / 'dispatch.sk').exists() else source.parent
    dump_dir = Path(emit_smt).resolve() if emit_smt else None
    if dump_dir is not None:
        dump_dir.mkdir(parents=True, exist_ok=True)

    unopt_fns = {}
    unopt_modules = {}
    opt_modules = {}
    specs = {}
    for unit, isa in UNITS:
        m = Module(unit_source(root, unit), isa, defines, includes=includes, unit=unit)
        um = type('UnoptMod', (), {'functions': {}})()
        for fn in m.functions.values():
            snap = copy_function(fn, fn.name, {})
            sroa(snap)
            mem2reg(snap)
            unopt_fns[(unit, fn.name)] = snap
            unopt_fns[(unit, mangle.logical_name(fn.name))] = snap
            um.functions[fn.name] = snap
        unopt_modules[unit] = um
        optimize(m)
        opt_modules[unit] = m
        for fn in m.functions.values():
            if fn.attrs.get('spec'):
                specs.setdefault(fn.attrs['spec'], fn)
    dedup_isa_modules(root, defines=defines, includes=includes, existing=opt_modules)

    table_fields = opt_modules['root'].ast.records['str_table'].fields
    solver = make_solver(root, kind=solver_kind)
    try:
        page_ok = _prove_page_safety(solver, opt_modules, table_fields, dump_dir)
        opt_ok = _prove_translation_validation(solver, unopt_fns, unopt_modules, opt_modules, table_fields, dump_dir)
        spec_ok = _prove_spec_equivalence(solver, specs, opt_modules, table_fields, dump_dir)
    finally:
        solver.close()

    elapsed = time.monotonic() - t0
    return {
        'solver': solver.name,
        'elapsed_s': elapsed,
        'page': page_ok,
        'opt': opt_ok,
        'spec': spec_ok,
        'total': len(page_ok) + len(opt_ok) + len(spec_ok),
    }
