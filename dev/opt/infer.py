"""Constraint-based Hindley-Milner type inference and unification for .sk v2.

Provides union-find unification over type variables with domain flavors:
  - 'any'  : unrestricted HM type variable (must unify to a concrete type)
  - 'int'  : polymorphic integer variable (unifies with integer peers, defaults to i32)
  - 'vec'  : polymorphic SIMD vector (unifies with v16/v32/v64, defaults to active_vec)
  - 'simd' : polymorphic vector or pack (unifies with v*/pack, defaults to active_vec)
  - 'load' : polymorphic load target (unifies with vec/pack/int/ptr, defaults to active_vec)
  - 'null' : polymorphic null-pointer element (defaults to void)

Also supports bidirectional `mask_of(vec_tvar)` constraints and deferred method
constraints (`mask_bits`, `vec_kmask`, `index_elem`) resolved to a fixpoint.
"""
from dataclasses import replace

from . import ctype as T


def is_tvar(ty):
    return ty is not None and ty.kind == 'tvar'


def is_mask_of(ty):
    return ty is not None and ty.kind == 'mask_of'


def is_option_type(ty):
    return (
        ty is not None
        and ty.kind == 'tuple'
        and len(ty.params) == 2
        and ty.params[0].is_bool
        and 'option' in ty.qualifiers
    )


def option_type(inner):
    return T.tuple_type([T.BOOL, inner.plain]).qualify('option')


def decay_ty(ty):
    if ty is None:
        return None
    if ty.kind == 'array':
        return T.pointer(ty.base)
    if ty.kind == 'function':
        return T.pointer(ty)
    return ty


def has_tvar(ty):
    if ty is None:
        return False
    if ty.kind in ('tvar', 'mask_of'):
        return True
    if ty.kind in ('ptr', 'array', 'pack'):
        return has_tvar(ty.base)
    if ty.kind in ('tuple', 'function'):
        return has_tvar(ty.base) or any(has_tvar(p) for p in ty.params)
    return False


class InferContext:
    """Per-function Hindley-Milner unification & constraint-solving context."""

    def __init__(self, active_vec, active_evex=False):
        self.active_vec = active_vec
        self.active_evex = active_evex
        self._next_id = 1
        self.parent = {}      # vid -> parent vid
        self.flavor = {}      # root vid -> 'any'|'int'|'vec'|'simd'|'load'|'null'
        self.bound = {}       # root vid -> resolved Type (concrete or compound)
        self.soft_int = {}    # root vid -> soft arithmetic peer Type (non-pinned int only)
        self.pinned = set()   # root vids pinned strictly (e.g. via &x or direct assign)
        self.default_ty = {}  # root vid -> fallback Type if unconstrained at end
        self.origin = {}      # vid -> (Token, desc)
        self.decl_vars = {}   # site_key -> Type
        self.site_vars = {}   # site_key -> Type
        self.deferred = []    # list of (kind, *args)

    def _fresh(self, flavor, tok, desc='', default_ty=None):
        vid = self._next_id
        self._next_id += 1
        self.parent[vid] = vid
        self.flavor[vid] = flavor
        self.origin[vid] = (tok, desc)
        if default_ty is not None:
            self.default_ty[vid] = default_ty
        return T.Type('tvar', bits=vid, base=flavor)

    def fresh_any(self, tok, desc='variable'):
        return self._fresh('any', tok, desc)

    def fresh_int(self, tok, default_ty=None, desc='integer'):
        return self._fresh('int', tok, desc, default_ty=default_ty or T.INT)

    def fresh_vec(self, tok, desc='vector'):
        return self._fresh('vec', tok, desc, default_ty=self.active_vec)

    def fresh_simd(self, tok, desc='vector/pack'):
        return self._fresh('simd', tok, desc, default_ty=self.active_vec)

    def fresh_load(self, tok, desc='load'):
        return self._fresh('load', tok, desc, default_ty=self.active_vec)

    def fresh_null(self, tok):
        inner = self._fresh('null', tok, 'null', default_ty=T.VOID)
        return T.pointer(inner)

    def mask_of(self, vec_ty):
        v = self.resolve(vec_ty)
        if v.kind == 'vector':
            return T.mask_type(v.size, self.active_evex or v == T.V512)
        if is_tvar(v):
            return T.Type('mask_of', bits=self.find(v.bits))
        return T.mask_type(self.active_vec.size, self.active_evex)

    def bind_decl(self, key, ty):
        self.decl_vars[key] = ty

    def bind_site(self, key, ty):
        self.site_vars[key] = ty

    def add_deferred(self, kind, *args):
        self.deferred.append((kind, *args))

    def find(self, vid):
        r = vid
        while self.parent[r] != r:
            r = self.parent[r]
        while self.parent[vid] != r:
            nxt = self.parent[vid]
            self.parent[vid] = r
            vid = nxt
        return r

    def resolve(self, ty):
        """Follow union-find chains shallowly for top-level inspection."""
        if ty is None:
            return None
        if ty.kind == 'tvar':
            r = self.find(ty.bits)
            if r in self.bound:
                b = self.resolve(self.bound[r])
                if ty.qualifiers and b is not None:
                    b = b.qualify(*ty.qualifiers)
                return b
            return T.Type('tvar', bits=r, base=self.flavor[r], qualifiers=ty.qualifiers)
        if ty.kind == 'mask_of':
            r = self.find(ty.bits)
            if r in self.bound:
                v = self.resolve(self.bound[r])
                if v.kind == 'vector':
                    return T.mask_type(v.size, self.active_evex or v == T.V512)
            return T.Type('mask_of', bits=r)
        return ty

    def zonk(self, ty):
        """Deeply replace all solved type variables inside compound types."""
        if ty is None:
            return None
        ty = self.resolve(ty)
        if ty.kind == 'ptr':
            nb = self.zonk(ty.base)
            return replace(ty, base=nb) if nb is not ty.base else ty
        if ty.kind == 'array':
            nb = self.zonk(ty.base)
            return replace(ty, base=nb) if nb is not ty.base else ty
        if ty.kind == 'pack':
            nb = self.zonk(ty.base)
            return T.pack_type(nb, ty.count) if nb is not ty.base else ty
        if ty.kind == 'tuple':
            nps = tuple(self.zonk(p) for p in ty.params)
            return replace(ty, params=nps) if nps != ty.params else ty
        if ty.kind == 'function':
            nb = self.zonk(ty.base)
            nps = tuple(self.zonk(p) for p in ty.params)
            return replace(ty, base=nb, params=nps) if (nb is not ty.base or nps != ty.params) else ty
        return ty

    def _occurs(self, vid, ty):
        ty = self.resolve(ty)
        if ty is None:
            return False
        if ty.kind in ('tvar', 'mask_of'):
            return self.find(ty.bits) == vid
        if ty.kind in ('ptr', 'array', 'pack'):
            return self._occurs(vid, ty.base)
        if ty.kind in ('tuple', 'function'):
            return self._occurs(vid, ty.base) or any(self._occurs(vid, p) for p in ty.params)
        return False

    def _check_flavor(self, vid, target, tok):
        fl = self.flavor[vid]
        t = target.plain
        if fl == 'any' or fl == 'null':
            return
        if fl == 'int':
            if t.kind != 'int':
                tok.error('type mismatch: expected integer type, got %s' % t)
            return
        if fl == 'vec':
            if t.kind != 'vector':
                tok.error('type mismatch: expected vector type, got %s' % t)
            return
        if fl == 'simd':
            if t.kind not in ('vector', 'pack'):
                tok.error('type mismatch: expected vector or pack type, got %s' % t)
            return
        if fl == 'load':
            if t.kind not in ('vector', 'pack', 'int', 'ptr'):
                tok.error('type mismatch: cannot load type %s' % t)
            return

    def _merge_flavors(self, f1, f2, tok):
        if f1 == f2:
            return f1
        if f1 == 'any':
            return f2
        if f2 == 'any':
            return f1
        if f1 == 'null':
            return f2
        if f2 == 'null':
            return f1
        # Narrower domain wins when domains overlap.
        order = {
            ('vec', 'simd'): 'vec', ('simd', 'vec'): 'vec',
            ('vec', 'load'): 'vec', ('load', 'vec'): 'vec',
            ('simd', 'load'): 'simd', ('load', 'simd'): 'simd',
            ('int', 'load'): 'int', ('load', 'int'): 'int',
        }
        if (f1, f2) in order:
            return order[(f1, f2)]
        tok.error('type mismatch: cannot unify %s with %s' % (f1, f2))

    def _bind_var(self, vid, ty, tok, pin=True):
        vid = self.find(vid)
        ty = self.resolve(ty)
        if is_tvar(ty) and self.find(ty.bits) == vid:
            return ty
        if self._occurs(vid, ty):
            tok.error('infinite recursive type during type inference')
        if is_tvar(ty):
            r2 = self.find(ty.bits)
            if vid == r2:
                return T.Type('tvar', bits=vid, base=self.flavor[vid])
            merged_fl = self._merge_flavors(self.flavor[vid], self.flavor[r2], tok)
            self.parent[r2] = vid
            self.flavor[vid] = merged_fl
            if r2 in self.pinned or pin and merged_fl != 'int':
                self.pinned.add(vid)
            if r2 in self.soft_int:
                s2 = self.soft_int.pop(r2)
                if vid in self.soft_int:
                    self.soft_int[vid] = T.arithmetic(self.soft_int[vid], s2)
                else:
                    self.soft_int[vid] = s2
            if r2 in self.default_ty and vid not in self.default_ty:
                self.default_ty[vid] = self.default_ty[r2]
            elif merged_fl == 'int' and vid in self.default_ty and r2 in self.default_ty:
                # Prefer larger default literal type if one didn't fit in i32.
                if self.default_ty[r2].rank > self.default_ty[vid].rank:
                    self.default_ty[vid] = self.default_ty[r2]
            return T.Type('tvar', bits=vid, base=merged_fl)
        self._check_flavor(vid, ty, tok)
        self.bound[vid] = ty.plain
        self.soft_int.pop(vid, None)
        if pin:
            self.pinned.add(vid)
        return ty.plain

    def constrain_vec(self, ty, tok):
        """Constrain ty to be a SIMD vector (v16/v32/v64)."""
        ty = self.resolve(ty)
        if is_tvar(ty):
            r = self.find(ty.bits)
            self.flavor[r] = self._merge_flavors(self.flavor[r], 'vec', tok)
            self.default_ty.setdefault(r, self.active_vec)
            return T.Type('tvar', bits=r, base=self.flavor[r])
        if ty.plain.kind != 'vector':
            tok.error('expected vector type, got %s' % ty)
        return ty.plain

    def constrain_int(self, ty, tok):
        """Constrain ty to be an integer type."""
        ty = self.resolve(ty)
        if is_tvar(ty):
            r = self.find(ty.bits)
            self.flavor[r] = self._merge_flavors(self.flavor[r], 'int', tok)
            self.default_ty.setdefault(r, T.INT)
            return T.Type('tvar', bits=r, base=self.flavor[r])
        if ty.plain.kind != 'int':
            tok.error('expected integer type, got %s' % ty)
        return ty.plain

    def unify(self, a, b, tok, pin=True, allow_int_conv=False, allow_void_ptr=False):
        """Unify two HM types a and b, raising Token.error on mismatch."""
        a = self.resolve(a)
        b = self.resolve(b)
        if a == b:
            return a
        # MaskOf(vec_tvar) <-> concrete mask<N> inverse unification!
        if is_mask_of(a) and b.plain.kind == 'mask':
            vty = {16: T.V128, 32: T.V256, 64: T.V512}.get(b.plain.bits)
            if vty is not None:
                self._bind_var(a.bits, vty, tok, pin=True)
            return b.plain
        if is_mask_of(b) and a.plain.kind == 'mask':
            vty = {16: T.V128, 32: T.V256, 64: T.V512}.get(a.plain.bits)
            if vty is not None:
                self._bind_var(b.bits, vty, tok, pin=True)
            return a.plain
        if is_mask_of(a) and is_mask_of(b):
            self._bind_var(a.bits, T.Type('tvar', bits=b.bits, base=self.flavor[self.find(b.bits)]), tok, pin=True)
            return self.resolve(a)
        if is_mask_of(a) and is_tvar(b):
            return self._bind_var(b.bits, a, tok, pin=pin)
        if is_mask_of(b) and is_tvar(a):
            return self._bind_var(a.bits, b, tok, pin=pin)

        # TVar bindings.
        if is_tvar(a) and is_tvar(b):
            return self._bind_var(a.bits, b, tok, pin=pin)
        if is_tvar(a):
            if b.plain.kind == 'mask' and self.flavor[self.find(a.bits)] == 'int':
                return self._bind_var(a.bits, b.plain.mask_repr, tok, pin=pin)
            return self._bind_var(a.bits, b, tok, pin=pin)
        if is_tvar(b):
            if a.plain.kind == 'mask' and self.flavor[self.find(b.bits)] == 'int':
                return self._bind_var(b.bits, a.plain.mask_repr, tok, pin=pin)
            return self._bind_var(b.bits, a, tok, pin=pin)

        ap, bp = a.plain, b.plain
        if ap == bp:
            return ap
        # Mask <-> integer bitmask repr compatibility.
        if (ap.kind == 'mask' and bp.kind == 'int') or (ap.kind == 'int' and bp.kind == 'mask'):
            return ap
        # Concrete integer compatibility when C conversions are allowed.
        if ap.kind == 'int' and bp.kind == 'int':
            if allow_int_conv:
                return ap
            if ap.is_bool and bp.is_bool:
                return T.BOOL
            tok.error('type mismatch: cannot unify %s with %s' % (ap, bp))
        # Pointer unification (invariant on inner type, merging const qualifiers).
        if ap.kind == 'ptr' and bp.kind == 'ptr':
            ab = self.resolve(ap.base)
            bb = self.resolve(bp.base)
            # Null-pointer fresh inner tvar adopts peer pointer's element & qualifiers.
            if is_tvar(ab) and self.flavor[self.find(ab.bits)] == 'null':
                self._bind_var(ab.bits, bb, tok, pin=True)
                return bp
            if is_tvar(bb) and self.flavor[self.find(bb.bits)] == 'null':
                self._bind_var(bb.bits, ab, tok, pin=True)
                return ap
            if allow_void_ptr and (ab.plain.kind == 'void' or bb.plain.kind == 'void'):
                return ap if bb.plain.kind == 'void' else bp
            # Concrete or compound pointee: invariant on base type, merge const.
            inner = self.unify(ab.plain, bb.plain, tok, pin=True, allow_int_conv=False, allow_void_ptr=False)
            if 'const' in ab.qualifiers or 'const' in bb.qualifiers:
                inner = inner.qualify('const')
            return T.pointer(inner)
        if ap.kind == 'pack' and bp.kind == 'pack' and ap.count == bp.count:
            ib = self.unify(ap.base, bp.base, tok, pin=True)
            return T.pack_type(ib, ap.count)
        if ap.kind == 'tuple' and bp.kind == 'tuple' and len(ap.params) == len(bp.params):
            ps = [self.unify(x, y, tok, pin=pin, allow_int_conv=allow_int_conv, allow_void_ptr=allow_void_ptr)
                  for x, y in zip(ap.params, bp.params)]
            res = T.tuple_type(ps)
            if 'option' in ap.qualifiers or 'option' in bp.qualifiers:
                res = res.qualify('option')
            return res
        if ap.kind == 'function' and bp.kind == 'function' and len(ap.params) == len(bp.params):
            rb = self.unify(ap.base, bp.base, tok, pin=True)
            ps = [self.unify(x, y, tok, pin=True) for x, y in zip(ap.params, bp.params)]
            return T.function(rb, ps)
        if ap.kind == 'array' and bp.kind == 'array' and (ap.count is None or bp.count is None or ap.count == bp.count):
            ib = self.unify(ap.base, bp.base, tok, pin=True)
            return T.array(ib, ap.count if ap.count is not None else bp.count)
        tok.error('type mismatch: cannot unify %s with %s' % (ap, bp))

    def constrain_assign(self, dst, src, tok):
        """Constrain `dst = src` (supports option auto-wrap, void*, mask<->int, int conv)."""
        dst = self.resolve(dst)
        src = self.resolve(src)
        if is_option_type(dst) and not is_option_type(src):
            return self.unify(dst.params[1], src, tok, pin=True, allow_int_conv=True, allow_void_ptr=True)
        if is_tvar(dst) and is_tvar(src):
            return self._bind_var(dst.bits, src, tok, pin=False)
        if is_tvar(dst):
            r = self.find(dst.bits)
            if self.flavor[r] == 'int' and src.plain.kind == 'int' and r not in self.pinned:
                # Reassignment of polymorphic int local from concrete int pins it to that type (or widens soft hint).
                return self._bind_var(r, src, tok, pin=True)
            return self.unify(dst, src, tok, pin=True, allow_int_conv=True, allow_void_ptr=True)
        if is_tvar(src):
            return self.unify(dst, src, tok, pin=True, allow_int_conv=True, allow_void_ptr=True)
        return self.unify(dst, src, tok, pin=True, allow_int_conv=True, allow_void_ptr=True)

    def constrain_arg(self, arg_ty, param_ty, tok):
        """Constrain call argument against parameter type."""
        arg_ty = self.resolve(decay_ty(arg_ty))
        param_ty = self.resolve(decay_ty(param_ty))
        if is_option_type(param_ty) and not is_option_type(arg_ty):
            return self.constrain_arg(arg_ty, param_ty.params[1], tok)
        if arg_ty.plain.kind == 'ptr' and param_ty.plain.kind == 'ptr':
            ab = self.resolve(arg_ty.plain.base)
            pb = self.resolve(param_ty.plain.base)
            if is_tvar(ab) and self.flavor[self.find(ab.bits)] == 'null':
                self._bind_var(ab.bits, pb, tok, pin=True)
                return param_ty
            if pb.plain.kind == 'void' or ab.plain.kind == 'void':
                return param_ty
            if 'const' not in pb.qualifiers and 'const' in ab.qualifiers:
                tok.error('cannot pass read-only pointer %s to mutable parameter %s' % (arg_ty, param_ty))
            self.unify(ab.plain, pb.plain, tok, pin=True, allow_int_conv=False, allow_void_ptr=False)
            return param_ty
        if is_tvar(arg_ty) or is_tvar(param_ty) or has_tvar(arg_ty) or has_tvar(param_ty):
            return self.unify(param_ty, arg_ty, tok, pin=True, allow_int_conv=True, allow_void_ptr=True)
        # Both concrete: allow C-compatible scalar / ptr conversions (checked strictly in pass 2).
        return param_ty

    def constrain_int_peer(self, a, b, tok):
        """Constrain two integer operands in an arithmetic/comparison binary op."""
        a = self.resolve(a)
        b = self.resolve(b)
        if is_tvar(a) and is_tvar(b):
            r = self._bind_var(a.bits, b, tok, pin=False)
            return r
        if is_tvar(a):
            r = self.find(a.bits)
            bp = b.plain
            if bp.kind == 'mask':
                bp = bp.mask_repr
            if bp.kind != 'int':
                tok.error('expected integer operand, got %s' % bp)
            if bp.is_bool:
                bp = T.INT
            if self.flavor[r] == 'any':
                self.flavor[r] = 'int'
                self.default_ty.setdefault(r, T.INT)
            elif self.flavor[r] != 'int':
                self._check_flavor(r, bp, tok)
            if r in self.pinned:
                return self._bind_var(r, bp, tok, pin=True)
            # Soft arithmetic peer hint: unify with peer; if multiple different peers, promote via T.arithmetic.
            if r in self.soft_int:
                self.soft_int[r] = T.arithmetic(self.soft_int[r], bp)
            else:
                self.soft_int[r] = bp
            return self.soft_int[r]
        if is_tvar(b):
            return self.constrain_int_peer(b, a, tok)
        ap, bp = a.plain, b.plain
        if ap.kind == 'mask':
            ap = ap.mask_repr
        if bp.kind == 'mask':
            bp = bp.mask_repr
        if ap.kind == 'int' and bp.kind == 'int':
            return T.arithmetic(ap, bp)
        tok.error('expected integer operands, got %s and %s' % (ap, bp))

    def _propagate_deferred(self):
        changed = False
        remaining = []
        for item in self.deferred:
            kind = item[0]
            if kind == 'mask_bits':
                _, src, dst, tok = item
                rs = self.resolve(src)
                if rs.plain.kind == 'mask':
                    self.unify(dst, rs.plain.mask_repr, tok, pin=True, allow_int_conv=True)
                    changed = True
                    continue
                if rs.plain.kind == 'int':
                    self.unify(dst, rs.plain, tok, pin=True, allow_int_conv=True)
                    changed = True
                    continue
                remaining.append(item)
            elif kind == 'vec_kmask':
                _, src, dst, tok = item
                rs = self.resolve(src)
                if rs.plain.kind == 'vector':
                    mr = {16: T.USHORT, 32: T.UINT, 64: T.ULLONG}[rs.plain.size]
                    self.unify(dst, mr, tok, pin=True, allow_int_conv=True)
                    changed = True
                    continue
                remaining.append(item)
            elif kind == 'index_elem':
                _, base, elem, tok = item
                rb = self.resolve(base)
                if rb.plain.kind in ('ptr', 'array', 'pack'):
                    self.unify(elem, rb.plain.base.plain, tok, pin=True)
                    changed = True
                    continue
                remaining.append(item)
            elif kind == 'pack_reduce':
                _, src, dst, tok = item
                rs = self.resolve(src)
                if rs.plain.kind == 'pack':
                    self.unify(dst, rs.plain.base, tok, pin=True)
                    changed = True
                    continue
                remaining.append(item)
            else:
                remaining.append(item)
        self.deferred = remaining
        return changed

    def solve(self):
        """Solve all constraints to fixpoint, default free domain tvars, and return zonked map."""
        # 1. Propagate all already-determinable deferred links.
        while self._propagate_deferred():
            pass

        # 2. Commit soft arithmetic integer hints on still-free int tvars.
        for vid in list(self.parent):
            r = self.find(vid)
            if r not in self.bound and r in self.soft_int:
                self.bound[r] = self.soft_int.pop(r)
        while self._propagate_deferred():
            pass

        # 3. Default remaining free domain tvars: vec/simd/load -> active_vec, null -> void, int -> default_ty.
        for phase in (('vec', 'simd', 'load'), ('null',), ('int',)):
            any_bound = False
            for vid in list(self.parent):
                r = self.find(vid)
                if r not in self.bound and self.flavor[r] in phase:
                    dty = self.default_ty.get(r)
                    if dty is not None:
                        self.bound[r] = dty
                        any_bound = True
            if any_bound:
                while self._propagate_deferred():
                    pass
                for vid in list(self.parent):
                    r = self.find(vid)
                    if r not in self.bound and r in self.soft_int:
                        self.bound[r] = self.soft_int.pop(r)
                while self._propagate_deferred():
                    pass

        # 4. Verify no unconstrained 'any' type variables remain for declarations or sites.
        solved = {}
        for table in (self.decl_vars, self.site_vars):
            for key, raw_ty in table.items():
                z = self.zonk(raw_ty)
                if has_tvar(z):
                    # Find the unresolved tvar to report a clear source error.
                    bad = self._find_unresolved(z)
                    tok, desc = self.origin.get(bad, (None, 'expression'))
                    msg = 'cannot infer type of %s (add an explicit type annotation)' % desc
                    if tok is not None:
                        tok.error(msg)
                    raise ValueError(msg)
                solved[key] = z
        return solved

    def _find_unresolved(self, ty):
        if ty is None:
            return None
        if ty.kind in ('tvar', 'mask_of'):
            return self.find(ty.bits)
        if ty.kind in ('ptr', 'array', 'pack'):
            return self._find_unresolved(ty.base)
        if ty.kind in ('tuple', 'function'):
            r = self._find_unresolved(ty.base)
            if r is not None:
                return r
            for p in ty.params:
                r = self._find_unresolved(p)
                if r is not None:
                    return r
        return None
