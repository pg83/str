"""Flow-sensitive pointer capability & linear refinement checker for .sk v2.

Enforces static memory-safety invariants before IR lowering (zero runtime cost):
  - Read-only (*T / cstr) vs mutable (*mut T) pointer writes
  - Nullable (?*T) dereference / load / store guard
  - Alignment (aligned(A)) for load_aligned / store_aligned / stream
  - Page-safety (in_page(W) / aligned(W) / span(W)) for unaligned vector loads
  - Buffer span bounds (*T[n]) via difference-logic linear solver
  - C-string liveness (cstr / cstr[..n]) across NUL-check masks
  - Step-loop induction-variable immutability and post-loop alignment narrowing
"""
from dataclasses import dataclass, field, replace

from .ast import Expr, Stmt, const


def _gcd_pow2(a, b):
    if b == 0:
        return a
    b_abs = abs(int(b))
    b_p2 = b_abs & -b_abs
    return min(a, b_p2)


@dataclass(frozen=True)
class LinExpr:
    """Linear form: const + sum(coeff * var_name)."""
    c: int = 0
    terms: tuple = ()  # sorted tuple of (name, coeff) with coeff != 0

    @staticmethod
    def const(v):
        return LinExpr(int(v), ())

    @staticmethod
    def var(name, coeff=1):
        return LinExpr(0, ((name, coeff),)) if coeff else LinExpr(0, ())

    def _dict(self):
        return dict(self.terms)

    def __add__(self, other):
        if isinstance(other, int):
            return LinExpr(self.c + other, self.terms)
        d = self._dict()
        for k, v in other.terms:
            nv = d.get(k, 0) + v
            if nv:
                d[k] = nv
            else:
                d.pop(k, None)
        return LinExpr(self.c + other.c, tuple(sorted(d.items())))

    def __sub__(self, other):
        if isinstance(other, int):
            return LinExpr(self.c - other, self.terms)
        return self + (other * -1)

    def __mul__(self, k):
        if k == 0:
            return LinExpr(0, ())
        return LinExpr(self.c * k, tuple((n, v * k) for n, v in self.terms))

    @property
    def is_const(self):
        return not self.terms

    def single_var(self):
        if len(self.terms) == 1 and self.terms[0][1] == 1:
            return self.terms[0][0], self.c
        return None


class DiffGraph:
    """Difference-logic constraint store: edges (u, v) -> c meaning u - v <= c.

    Special node '0' represents zero:
      x >= k  <=>  '0' - x <= -k
      x <= k  <=>  x - '0' <= k
      a >= b  <=>  b - a <= 0
    """

    def __init__(self, edges=None):
        self.edges = dict(edges) if edges is not None else {}

    def copy(self):
        return DiffGraph(self.edges)

    def add_le(self, u, v, c):
        """Assert u - v <= c."""
        if u == v:
            return
        cur = self.edges.get((u, v))
        if cur is None or c < cur:
            self.edges[(u, v)] = int(c)

    def add_eq(self, u, v, c=0):
        """Assert u - v == c."""
        self.add_le(u, v, c)
        self.add_le(v, u, -c)

    def add_ge_const(self, u, k):
        self.add_le('0', u, -int(k))

    def add_le_const(self, u, k):
        self.add_le(u, '0', int(k))

    def invalidate(self, var):
        """Remove all difference constraints touching var."""
        self.edges = {k: v for k, v in self.edges.items() if k[0] != var and k[1] != var}

    def query_diff_le(self, u, v):
        """Return tightest proven upper bound c on (u - v), or None."""
        if u == v:
            return 0
        # Bellman-Ford shortest path from u to v where edge (a, b, w) means a - b <= w.
        # Along path u = x0 -> x1 -> ... -> xk = v: u - v <= sum(w).
        nodes = {u, v}
        for a, b in self.edges:
            nodes.add(a)
            nodes.add(b)
        dist = {u: 0}
        for _ in range(min(len(nodes), 16)):
            changed = False
            for (a, b), w in self.edges.items():
                da = dist.get(a)
                if da is not None:
                    nd = da + w
                    if nd < dist.get(b, 1 << 60):
                        dist[b] = nd
                        changed = True
            if not changed:
                break
        return dist.get(v)

    def prove_nonneg(self, lin: LinExpr):
        """Return True if lin >= 0 is provable."""
        if lin.is_const:
            return lin.c >= 0
        if len(lin.terms) == 1:
            (v, k), = lin.terms
            if k == 1:
                # v + c >= 0  <=>  0 - v <= c
                ub = self.query_diff_le('0', v)
                return ub is not None and ub <= lin.c
            if k == -1:
                # -v + c >= 0 <=> v - 0 <= c
                ub = self.query_diff_le(v, '0')
                return ub is not None and ub <= lin.c
        if len(lin.terms) == 2:
            (u, ku), (v, kv) = lin.terms
            if ku == 1 and kv == -1:
                # u - v + c >= 0 <=> v - u <= c
                ub = self.query_diff_le(v, u)
                return ub is not None and ub <= lin.c
            if ku == -1 and kv == 1:
                # v - u + c >= 0 <=> u - v <= c
                ub = self.query_diff_le(u, v)
                return ub is not None and ub <= lin.c
        # General sound interval lower bound over individual variables:
        # c + sum(k_i * v_i) >= 0 if every term has a proven lower bound and the sum >= 0.
        total = lin.c
        for v, k in lin.terms:
            if k > 0:
                ub0 = self.query_diff_le('0', v)  # 0 - v <= ub0 => v >= -ub0
                if ub0 is None:
                    return False
                total += k * (-ub0)
            else:
                ub = self.query_diff_le(v, '0')   # v - 0 <= ub => k * v >= k * ub
                if ub is None:
                    return False
                total += k * ub
        return total >= 0

    def prove_le(self, a: LinExpr, b: LinExpr):
        """Return True if a <= b is provable."""
        return self.prove_nonneg(b - a)

    def join(self, other):
        """Intersection of facts common to both branches."""
        out = DiffGraph()
        keys = set(self.edges) & set(other.edges)
        for k in keys:
            out.edges[k] = max(self.edges[k], other.edges[k])
        return out


@dataclass(frozen=True)
class PtrFact:
    kind: str = 'raw'           # 'raw', 'ptr', 'span', 'cstr', 'bounded'
    base: str | None = None
    off: LinExpr | None = None
    limit: LinExpr | None = None  # byte length of base object if known
    align: int = 1                # proven power-of-two byte alignment
    page: int = 0                 # proven safe unaligned load width within page
    writable: bool = False
    nullable: bool = False
    cstr_live: bool = False       # proven p <= first NUL of base
    same_page_base: str | None = None  # align_down(p, A) shares 4K page with base

    def join(self, other):
        if self == other:
            return self
        same_base = (self.base == other.base and self.base is not None)
        same_off = same_base and (self.off == other.off)
        lim = self.limit if (same_base and self.limit == other.limit) else None
        kind = self.kind if self.kind == other.kind else 'raw'
        return PtrFact(
            kind=kind,
            base=self.base if same_base else None,
            off=self.off if same_off else None,
            limit=lim,
            align=min(self.align, other.align),
            page=min(self.page, other.page),
            writable=self.writable and other.writable,
            nullable=self.nullable or other.nullable,
            cstr_live=self.cstr_live and other.cstr_live,
            same_page_base=self.same_page_base if self.same_page_base == other.same_page_base else None,
        )


@dataclass
class FactEnv:
    ptrs: dict = field(default_factory=dict)          # decl_name -> PtrFact
    scalars: dict = field(default_factory=dict)       # decl_name -> LinExpr (symbolic value)
    diffs: DiffGraph = field(default_factory=DiffGraph)
    cstr_past: dict = field(default_factory=dict)     # base -> set of proven safe LinExpr offsets / symbols
    cstr_aligned_next: set = field(default_factory=set)  # bases where align_down(base, W) + W is proven live
    cstr_min_len: dict = field(default_factory=dict)  # base -> int lower bound on strlen(base)
    mask_covers: dict = field(default_factory=dict)   # mask decl_name -> ('cstr_page_next', base, W) | ('cstr_range', base, off, width)
    page_left_vars: dict = field(default_factory=dict)  # scalar -> frozenset(ptr var names)
    align_skews: dict = field(default_factory=dict)     # scalar -> (ptr var name, align_pow2)
    page_limits: dict = field(default_factory=dict)     # ptr var -> (base ptr name, safe_bytes)
    expr_pages: dict = field(default_factory=dict)      # (base, off) -> safe_bytes
    expr_aligns: dict = field(default_factory=dict)     # (base, off) -> align_bytes
    scalar_steps: dict = field(default_factory=dict)    # scalar var -> positive step multiple
    frozen: frozenset = field(default_factory=frozenset)
    reachable: bool = True

    def copy(self):
        return FactEnv(
            ptrs=dict(self.ptrs),
            scalars=dict(self.scalars),
            diffs=self.diffs.copy(),
            cstr_past={k: set(v) for k, v in self.cstr_past.items()},
            cstr_aligned_next=set(self.cstr_aligned_next),
            cstr_min_len=dict(self.cstr_min_len),
            mask_covers=dict(self.mask_covers),
            page_left_vars=dict(self.page_left_vars),
            align_skews=dict(self.align_skews),
            page_limits=dict(self.page_limits),
            expr_pages=dict(self.expr_pages),
            expr_aligns=dict(self.expr_aligns),
            scalar_steps=dict(self.scalar_steps),
            frozen=self.frozen,
            reachable=self.reachable,
        )

    def join(self, other):
        if not self.reachable:
            return other.copy()
        if not other.reachable:
            return self.copy()
        ptrs = {}
        for k in set(self.ptrs) & set(other.ptrs):
            ptrs[k] = self.ptrs[k].join(other.ptrs[k])
        scalars = {}
        for k in set(self.scalars) & set(other.scalars):
            if self.scalars[k] == other.scalars[k]:
                scalars[k] = self.scalars[k]
        cstr_past = {}
        for k in set(self.cstr_past) & set(other.cstr_past):
            inter = self.cstr_past[k] & other.cstr_past[k]
            if inter:
                cstr_past[k] = inter
        cstr_min = {}
        for k in set(self.cstr_min_len) & set(other.cstr_min_len):
            cstr_min[k] = min(self.cstr_min_len[k], other.cstr_min_len[k])
        plv = {k: self.page_left_vars[k] for k in set(self.page_left_vars) & set(other.page_left_vars)
               if self.page_left_vars[k] == other.page_left_vars[k]}
        ask = {k: self.align_skews[k] for k in set(self.align_skews) & set(other.align_skews)
               if self.align_skews[k] == other.align_skews[k]}
        plim = {k: self.page_limits[k] for k in set(self.page_limits) & set(other.page_limits)
                if self.page_limits[k] == other.page_limits[k]}
        ep = {k: min(self.expr_pages[k], other.expr_pages[k])
              for k in set(self.expr_pages) & set(other.expr_pages)}
        ea = {k: min(self.expr_aligns[k], other.expr_aligns[k])
              for k in set(self.expr_aligns) & set(other.expr_aligns)}
        mc = {k: self.mask_covers[k] for k in set(self.mask_covers) & set(other.mask_covers)
              if self.mask_covers[k] == other.mask_covers[k]}
        return FactEnv(
            ptrs=ptrs,
            scalars=scalars,
            diffs=self.diffs.join(other.diffs),
            cstr_past=cstr_past,
            cstr_aligned_next=self.cstr_aligned_next & other.cstr_aligned_next,
            cstr_min_len=cstr_min,
            mask_covers=mc,
            page_left_vars=plv,
            align_skews=ask,
            page_limits=plim,
            expr_pages=ep,
            expr_aligns=ea,
            frozen=self.frozen,
            reachable=True,
        )


class CapabilityChecker:
    """Flow-sensitive capability & refinement checker over a parsed v2 function AST."""

    def __init__(self, fn_decl, active_w=16, strict=True):
        self.fn = fn_decl
        self.w = active_w
        self.strict = strict
        self._block_exits = {}
        self._where_stack = []

    def check(self):
        if self.fn.body is None or self.fn.attrs.get('spec'):
            return
        env = self._init_env()
        self._check_stmt(self.fn.body, env)

    def _init_env(self):
        env = FactEnv()
        param_names = {p.name for p in self.fn.params}
        # Unsigned scalar parameters are >= 0.
        for p in self.fn.params:
            if p.type.kind == 'int':
                env.scalars[p.name] = LinExpr.var(p.name)
                if not p.type.signed:
                    env.diffs.add_ge_const(p.name, 0)
        # @kernel(fam, lo..hi): length parameter (param 2) > (1 << lo).
        kmeta = self.fn.attrs.get('kernel')
        if kmeta is not None:
            _, lo, _ = kmeta
            if len(self.fn.params) >= 3 and self.fn.params[2].type.plain.kind == 'int':
                env.diffs.add_ge_const(self.fn.params[2].name, (1 << int(lo)) + 1)

        # Pointer capabilities from parameter declarations.
        for p in self.fn.params:
            ty = p.type.plain
            if ty.kind != 'ptr':
                continue
            writable = 'const' not in ty.base.qualifiers
            elem_sz = ty.base.size if ty.base.kind not in ('void', 'function') else 1
            base_align = max(p.attrs.get('aligned', 1), ty.base.alignment if ty.base.kind not in ('void', 'function', 'int') or (ty.base.kind == 'int' and ty.base.bits > 8) else 1)
            cap = p.cap or {}
            ckind = cap.get('kind', 'ptr')
            nullable = bool(cap.get('nullable', False))
            if ckind == 'cstr':
                env.ptrs[p.name] = PtrFact(
                    kind='cstr', base=p.name, off=LinExpr.const(0), limit=None,
                    align=base_align, page=base_align if base_align <= 4096 and base_align >= 16 else 0,
                    writable=writable, nullable=nullable, cstr_live=True, same_page_base=p.name,
                )
            elif ckind == 'bounded':
                lim = self._cap_len_lin(cap.get('len'), elem_sz, env)
                env.ptrs[p.name] = PtrFact(
                    kind='bounded', base=p.name, off=LinExpr.const(0), limit=lim,
                    align=base_align, writable=writable, nullable=nullable,
                    cstr_live=False, same_page_base=p.name,
                )
            elif ckind == 'span':
                lim = self._cap_len_lin(cap.get('len'), elem_sz, env)
                env.ptrs[p.name] = PtrFact(
                    kind='span', base=p.name, off=LinExpr.const(0), limit=lim,
                    align=base_align, writable=writable, nullable=nullable,
                    cstr_live=True, same_page_base=p.name,
                )
            else:
                lim = LinExpr.const(elem_sz) if ty.base.kind != 'void' else None
                env.ptrs[p.name] = PtrFact(
                    kind='ptr' if lim is not None else 'raw',
                    base=p.name, off=LinExpr.const(0), limit=lim,
                    align=base_align, writable=writable, nullable=nullable,
                    cstr_live=True, same_page_base=p.name,
                )

        # Incorporate `where` / `@requires` predicates.
        for req in self.fn.attrs.get('requires', ()):
            self._apply_cond(env, req, True)
        for cap_req in self.fn.attrs.get('cap_requires', ()):
            self._apply_cap_fact(env, cap_req)
        return env

    def _cap_len_lin(self, len_info, elem_sz, env):
        if len_info is None:
            return None
        if isinstance(len_info, int):
            return LinExpr.const(len_info * elem_sz)
        if isinstance(len_info, str):
            return LinExpr.var(len_info, elem_sz)
        if isinstance(len_info, Expr):
            le = self._lin_expr(len_info, env)
            return (le * elem_sz) if le is not None else None
        return None

    def _lin_expr(self, e, env):
        if e is None:
            return None
        c = const(e)
        if c is not None:
            return LinExpr.const(c)
        if e.kind == 'cast':
            return self._lin_expr(e.args[0], env)
        if e.kind == 'var':
            name = e.value.name
            if name in env.scalars:
                return env.scalars[name]
            if name in env.ptrs and env.ptrs[name].off is not None:
                return env.ptrs[name].off
            return LinExpr.var(name)
        if e.kind == 'binary':
            a, b = self._lin_expr(e.args[0], env), self._lin_expr(e.args[1], env)
            if e.value == '+' and a is not None and b is not None:
                return a + b
            if e.value == '-' and a is not None and b is not None:
                return a - b
            if e.value == '*':
                if a is not None and b is not None and b.is_const:
                    return a * b.c
                if a is not None and b is not None and a.is_const:
                    return b * a.c
        return None

    def _ptr_fact(self, e, env):
        """Derive PtrFact for any pointer expression e under env."""
        if e is None:
            return PtrFact()
        if e.kind in ('cast', 'decay', 'pin'):
            sub = self._ptr_fact(e.args[0], env)
            if e.type.kind == 'ptr':
                w = sub.writable and ('const' not in e.type.base.qualifiers)
                return replace(sub, writable=w)
            return sub
        if e.kind == 'int' and const(e) == 0:
            return PtrFact(kind='raw', nullable=True)
        if e.kind == 'var':
            d = e.value
            if d.name in env.ptrs:
                return env.ptrs[d.name]
            ty = d.type
            if ty.kind == 'array':
                w = 'const' not in ty.base.qualifiers
                lim = LinExpr.const(ty.size) if ty.count is not None else None
                al = max(d.attrs.get('aligned', 1), ty.alignment)
                return PtrFact(
                    kind='span', base='arr:' + d.name, off=LinExpr.const(0), limit=lim,
                    align=al, page=min(al, 4096) if al >= 16 else 0, writable=w, nullable=False, cstr_live=True,
                )
            if ty.kind == 'ptr':
                w = 'const' not in ty.base.qualifiers
                return PtrFact(kind='raw', base=d.name, off=LinExpr.const(0), writable=w, nullable=False)
            return PtrFact()
        if e.kind == 'deref':
            return self._ptr_fact(e.args[0], env)
        if e.kind == 'member':
            pf = self._ptr_fact(e.args[0], env)
            w = pf.writable and ('const' not in e.type.qualifiers)
            if e.type.kind == 'array':
                w = w and ('const' not in e.type.base.qualifiers)
            return PtrFact(kind='raw', writable=w, nullable=False)
        if e.kind == 'address':
            inner = e.args[0]
            if inner.kind == 'var':
                d = inner.value
                w = 'const' not in d.type.qualifiers
                al = max(d.attrs.get('aligned', 1), d.type.alignment if d.type.kind != 'void' else 1)
                lim = LinExpr.const(d.type.size) if d.type.kind not in ('void', 'function') and (d.type.kind != 'array' or d.type.count is not None) else None
                return PtrFact(
                    kind='span' if lim is not None else 'raw',
                    base='addr:' + d.name, off=LinExpr.const(0), limit=lim,
                    align=al, page=min(al, 4096) if al >= 16 else 0, writable=w, nullable=False, cstr_live=True,
                )
            if inner.kind == 'index':
                pf = self._ptr_fact(inner.args[0], env)
                idx_lin = self._lin_expr(inner.args[1], env)
                esz = inner.type.size if inner.type.kind != 'void' else 1
                delta = (idx_lin * esz) if idx_lin is not None else None
                return self._shift_ptr(pf, delta, '+', env)
            if inner.kind == 'member':
                pf = self._ptr_fact(inner.args[0], env)
                moff = inner.value[2]
                return self._shift_ptr(pf, LinExpr.const(moff), '+', env)
            return PtrFact(writable='const' not in inner.type.qualifiers)
        if e.kind == 'binary' and e.value in ('+', '-'):
            a, b = e.args
            if a.type.decay().kind == 'ptr' and b.type.decay().kind == 'int':
                pf = self._ptr_fact(a, env)
                esz = a.type.decay().base.size if a.type.decay().base.kind not in ('void', 'function') else 1
                dl = self._lin_expr(b, env)
                delta = (dl * esz) if dl is not None else None
                res = self._shift_ptr(pf, delta, e.value, env)
                if e.value == '+' and esz == 1:
                    ua, ub = self._unwrap_var(a), self._unwrap_var(b)
                    if ua.kind == 'var':
                        pname = ua.value.name
                        # p + page_left(p) lands on exact next 4096B page boundary!
                        pl = self._page_left_ptrs(b, env)
                        if pl == frozenset({pname}):
                            return replace(res, align=max(res.align, 4096), page=max(res.page, 4096), cstr_live=True)
                        # p + skew where skew = K - (usize(p) & (A - 1)) is A-byte aligned!
                        sk = self._align_skew_of(b, env)
                        if sk is not None and sk[0] == pname:
                            al = sk[1]
                            return replace(res, align=max(res.align, al), page=max(res.page, min(al, 4096)))
                    # p + strlen/strnlen/strspn/strcspn(p, ...) always stays <= NUL terminator!
                    if pf.kind == 'cstr' and pf.base is not None and self._is_cstr_prefix_len(b, pf.base, env):
                        return replace(res, cstr_live=True)
                    # p + ctz(m) where m includes zero-check on p stays <= NUL terminator!
                    if pf.kind == 'cstr' and pf.base is not None and self._is_cstr_ctz_hit(b, pf.base, env):
                        return replace(res, cstr_live=True)
                return res
            if e.value == '+' and b.type.decay().kind == 'ptr' and a.type.decay().kind == 'int':
                pf = self._ptr_fact(b, env)
                esz = b.type.decay().base.size if b.type.decay().base.kind not in ('void', 'function') else 1
                dl = self._lin_expr(a, env)
                delta = (dl * esz) if dl is not None else None
                return self._shift_ptr(pf, delta, '+', env)
        if e.kind == 'cap_align_down':
            p_expr, al = e.args[0], e.value
            pf = self._ptr_fact(p_expr, env)
            # align_down(p, A) stays in the exact same 4K page as p!
            al_off = LinExpr.var('align:%s:%d' % (pf.base, al)) if pf.base is not None else None
            return PtrFact(
                kind=pf.kind, base=pf.base, off=al_off, limit=pf.limit,
                align=max(pf.align, al), page=max(pf.page, min(al, 4096)),
                writable=pf.writable, nullable=pf.nullable,
                cstr_live=pf.cstr_live, same_page_base=pf.base,
            )
        if e.kind == 'select':
            pa = self._ptr_fact(e.args[1], env)
            pb = self._ptr_fact(e.args[2], env)
            return pa.join(pb)
        if e.kind == 'call':
            # Check known pointer-returning builtins like align_down(p, A).
            callee = e.args[0]
            if callee.kind == 'decay':
                callee = callee.args[0]
            if callee.kind == 'var':
                lname = callee.value.name
                if lname == 'align_down' or 'align_down' in lname:
                    if len(e.args) >= 3:
                        al = const(e.args[2])
                        if al is not None and al > 0 and (al & (al - 1)) == 0:
                            arg_p = e.args[1]
                            if arg_p.kind == 'cast' and arg_p.args[0].type.decay().kind == 'ptr':
                                arg_p = arg_p.args[0]
                            pf = self._ptr_fact(arg_p, env)
                            al_name = 'align:%s:%d' % (pf.base, al) if pf.base is not None else None
                            al_off = LinExpr.var(al_name) if al_name is not None else None
                            if al_off is not None and pf.off is not None:
                                self._add_lin_cmp(env, al_off, pf.off, '<=')
                                self._add_lin_cmp(env, pf.off - (al - 1), al_off, '<=')
                            return PtrFact(
                                kind=pf.kind, base=pf.base, off=al_off, limit=pf.limit,
                                align=max(pf.align, al), page=max(pf.page, min(al, 4096)),
                                writable=pf.writable, nullable=pf.nullable,
                                cstr_live=pf.cstr_live, same_page_base=pf.base,
                            )
                # Returning nullable pointer (e.g. memchr / strstr)?
                ret_cap = callee.value.attrs.get('ret_cap')
                if ret_cap is not None:
                    return PtrFact(
                        kind=ret_cap.get('kind', 'raw'),
                        writable=bool(ret_cap.get('writable', False)),
                        nullable=bool(ret_cap.get('nullable', False)),
                    )
            if e.type.kind == 'ptr':
                return PtrFact(kind='raw', writable='const' not in e.type.base.qualifiers, nullable=False)
        return PtrFact()

    def _shift_ptr(self, pf: PtrFact, delta: LinExpr | None, op: str, env: FactEnv):
        if delta is not None and op == '-':
            delta = delta * -1
        new_off = (pf.off + delta) if (pf.off is not None and delta is not None) else None
        if delta is not None and delta.is_const:
            new_align = _gcd_pow2(pf.align, delta.c)
        else:
            new_align = 1
        # Page safety survives only if we stay aligned or shift inside known span.
        new_page = min(new_align, 4096) if new_align >= 16 else 0
        if pf.page > 0 and delta is not None and delta.is_const and delta.c >= 0 and pf.page > delta.c:
            new_page = max(new_page, pf.page - delta.c)
        cstr_live = pf.cstr_live
        if pf.kind == 'cstr':
            if delta is not None and delta.is_const and delta.c == 0:
                cstr_live = pf.cstr_live
            elif pf.base is not None:
                cstr_live = False
                # Check if advancing from align_down(base, W) + W after page_zero(base) miss.
                if pf.same_page_base in env.cstr_aligned_next and delta is not None and delta.is_const and delta.c == self.w:
                    cstr_live = True
                # Check if new_off is covered by proven non-NUL prefix.
                if new_off is not None:
                    if new_off.is_const and new_off.c <= env.cstr_min_len.get(pf.base, 0):
                        cstr_live = True
                    elif pf.base in env.cstr_past and new_off in env.cstr_past[pf.base]:
                        cstr_live = True
                    else:
                        # Check if diff graph proves new_off <= len_<base>.
                        len_var = 'len:' + pf.base
                        if env.diffs.prove_le(new_off, LinExpr.var(len_var)):
                            cstr_live = True
        return PtrFact(
            kind=pf.kind, base=pf.base, off=new_off, limit=pf.limit,
            align=new_align, page=new_page, writable=pf.writable,
            nullable=pf.nullable,
            cstr_live=cstr_live,
            same_page_base=pf.same_page_base if (delta is not None and delta.is_const and delta.c == 0) else None,
        )

    def _prove_span(self, pf: PtrFact, nbytes: int, env: FactEnv):
        if pf.limit is None or pf.off is None:
            return False
        return env.diffs.prove_nonneg(pf.off) and env.diffs.prove_le(pf.off + nbytes, pf.limit)

    def _check_load(self, p_expr, nbytes, aligned_req, is_pack, tok, env):
        if not self.strict or not env.reachable:
            return
        pf = self._ptr_fact(p_expr, env)
        if pf.nullable:
            tok.error('cannot load through nullable pointer without null check')
        if aligned_req > 1:
            eff_align = pf.align
            if pf.base is not None:
                eff_align = max(eff_align, env.expr_aligns.get((pf.base, pf.off), 1))
            if eff_align < aligned_req:
                tok.error('load_aligned requires %d-byte alignment, pointer has %d-byte alignment' % (aligned_req, eff_align))
            if pf.kind == 'cstr' and not pf.cstr_live and pf.same_page_base is None:
                tok.error('load_aligned on cstr requires proven live position (check NUL before advancing)')
            if is_pack and pf.kind in ('cstr', 'bounded') and pf.align < nbytes and not self._prove_span(pf, nbytes, env):
                tok.error('aligned pack load of %d bytes on string requires %d-byte alignment or proven span' % (nbytes, nbytes))
            return
        # Unaligned load of nbytes:
        if pf.kind == 'raw' or (pf.kind == 'ptr' and pf.limit is None):
            return
        if self._prove_span(pf, nbytes, env):
            return
        if nbytes == 1:
            if pf.kind == 'cstr' and (pf.cstr_live or pf.same_page_base is not None):
                return
            if pf.kind == 'bounded' and pf.off is not None and pf.limit is not None and env.diffs.prove_le(pf.off + 1, pf.limit):
                return
            if pf.kind in ('ptr', 'raw'):
                return
        if pf.page >= nbytes or (pf.align >= nbytes and nbytes <= 4096):
            if pf.kind == 'cstr' and not pf.cstr_live and pf.same_page_base is None:
                tok.error('load on cstr requires proven live position (check NUL before advancing)')
            return
        if pf.base is not None and env.expr_pages.get((pf.base, pf.off), 0) >= nbytes:
            return
        if pf.kind == 'cstr' and pf.base is not None and env.cstr_min_len.get(pf.base, 0) >= nbytes:
            return
        if nbytes >= 16:
            tok.error('unaligned load of %d bytes requires in_page(%d), aligned(%d), or proven span(%d)' % (
                nbytes, nbytes, nbytes, nbytes,
            ))

    def _check_store(self, p_expr, nbytes, aligned_req, tok, env):
        if not self.strict or not env.reachable:
            return
        pf = self._ptr_fact(p_expr, env)
        if pf.nullable:
            tok.error('cannot write through nullable pointer without null check')
        if not pf.writable:
            tok.error('cannot write through read-only pointer (declare as *mut ...)')
        if aligned_req > 1 and pf.align < aligned_req:
            tok.error('aligned/stream store requires %d-byte alignment, pointer has %d-byte alignment' % (aligned_req, pf.align))
        if pf.kind == 'span' and pf.limit is not None and pf.off is not None:
            if not self._prove_span(pf, nbytes, env):
                tok.error('write of %d bytes not proven within buffer span (add bounds check or where block)' % nbytes)

    def _apply_cap_fact(self, env, fact):
        kind = fact[0]
        if kind == 'aligned':
            name, al = fact[1], fact[2]
            if name in env.ptrs:
                pf = env.ptrs[name]
                env.ptrs[name] = replace(pf, align=max(pf.align, al), page=max(pf.page, min(al, 4096)))
        elif kind == 'in_page':
            name, w = fact[1], fact[2]
            if name in env.ptrs:
                pf = env.ptrs[name]
                env.ptrs[name] = replace(pf, page=max(pf.page, w))
        elif kind == 'in_page_expr':
            raw_e, w = fact[1], fact[2]
            arg = self._unwrap_var(raw_e)
            if arg.kind == 'var' and arg.value.name in env.ptrs:
                pf = env.ptrs[arg.value.name]
                env.ptrs[arg.value.name] = replace(pf, page=max(pf.page, w))
            else:
                pf = self._ptr_fact(raw_e, env)
                if pf.base is not None:
                    env.expr_pages[(pf.base, pf.off)] = max(env.expr_pages.get((pf.base, pf.off), 0), w)
        elif kind == 'both_in_page_expr':
            a_e, b_e, w = fact[1], fact[2], fact[3]
            for raw_e in (a_e, b_e):
                arg = self._unwrap_var(raw_e)
                if arg.kind == 'var' and arg.value.name in env.ptrs:
                    pf = env.ptrs[arg.value.name]
                    env.ptrs[arg.value.name] = replace(pf, page=max(pf.page, w))
                else:
                    pf = self._ptr_fact(raw_e, env)
                    if pf.base is not None:
                        env.expr_pages[(pf.base, pf.off)] = max(env.expr_pages.get((pf.base, pf.off), 0), w)
        elif kind == 'aligned_expr':
            raw_e, al = fact[1], fact[2]
            pf = self._ptr_fact(raw_e, env)
            if pf.base is not None:
                env.expr_aligns[(pf.base, pf.off)] = max(env.expr_aligns.get((pf.base, pf.off), 1), al)
                env.expr_pages[(pf.base, pf.off)] = max(env.expr_pages.get((pf.base, pf.off), 0), min(al, 4096))
        elif kind == 'both_in_page':
            a, b, w = fact[1], fact[2], fact[3]
            for name in (a, b):
                if name in env.ptrs:
                    pf = env.ptrs[name]
                    env.ptrs[name] = replace(pf, page=max(pf.page, w))
        elif kind == 'span':
            name, lim_expr = fact[1], fact[2]
            lim = self._lin_expr(lim_expr, env) if isinstance(lim_expr, Expr) else LinExpr.const(lim_expr)
            if name in env.ptrs and lim is not None:
                pf = env.ptrs[name]
                env.ptrs[name] = replace(pf, kind='span', limit=lim, off=LinExpr.const(0))
        elif kind == 'cstr_live':
            name = fact[1]
            if name in env.ptrs:
                pf = env.ptrs[name]
                env.ptrs[name] = replace(pf, cstr_live=True)
        elif kind == 'len_ge':
            base, bound = fact[1], fact[2]
            if isinstance(bound, int):
                env.cstr_min_len[base] = max(env.cstr_min_len.get(base, 0), bound)
                env.diffs.add_ge_const('len:' + base, bound)
            elif isinstance(bound, str):
                env.diffs.add_le(bound, 'len:' + base, 0)

    @staticmethod
    def _unwrap_var(e):
        while e is not None and e.kind in ('cast', 'decay', 'pin'):
            e = e.args[0]
        return e

    def _page_left_ptrs(self, e, env):
        """Return frozenset of ptr var names whose page_left is bounded by e."""
        e = self._unwrap_var(e)
        if e is None:
            return frozenset()
        if e.kind == 'var' and e.value.name in env.page_left_vars:
            return env.page_left_vars[e.value.name]
        if e.kind == 'call':
            callee = self._unwrap_var(e.args[0])
            if callee.kind == 'var' and 'page_left' in callee.value.name and len(e.args) == 2:
                arg = self._unwrap_var(e.args[1])
                if arg.kind == 'var':
                    return frozenset({arg.value.name})
        if e.kind == 'minmax' and e.value == 'min':
            return self._page_left_ptrs(e.args[0], env) | self._page_left_ptrs(e.args[1], env)
        return frozenset()

    def _align_skew_of(self, e, env):
        """Recognize K - (usize(p) & (A - 1)) where K % A == 0 -> (p, A)."""
        e = self._unwrap_var(e)
        if e is None:
            return None
        if e.kind == 'var' and e.value.name in env.align_skews:
            return env.align_skews[e.value.name]
        if e.kind == 'binary' and e.value == '-':
            kc = const(e.args[0])
            rhs = self._unwrap_var(e.args[1])
            if kc is not None and rhs.kind == 'binary' and rhs.value == '&':
                p = self._unwrap_var(rhs.args[0])
                mc = const(rhs.args[1])
                if p.kind == 'var' and mc is not None and mc > 0 and ((mc + 1) & mc) == 0:
                    al = mc + 1
                    if kc % al == 0:
                        return (p.value.name, al)
        return None

    def _is_cstr_prefix_len(self, e, base, env):
        """Recognize calls returning an offset guaranteed <= strlen(base)."""
        e = self._unwrap_var(e)
        if e is not None and e.kind == 'call' and len(e.args) >= 2:
            callee = self._unwrap_var(e.args[0])
            if callee.kind == 'var':
                cname = callee.value.name
                if any(k in cname for k in ('strlen', 'strnlen', 'strspn', 'strcspn')):
                    arg0 = self._ptr_fact(e.args[1], env)
                    if arg0.base == base:
                        return True
        return False

    def _is_cstr_ctz_hit(self, e, base, env):
        """Recognize ctz(m) / tzcnt(m) where m is a zero-including mask on base."""
        e = self._unwrap_var(e)
        if e is not None and e.kind == 'call' and e.value is not None:
            bname = e.value.name
            if ('ctz' in bname or 'tzcnt' in bname) and len(e.args) >= 2:
                cov = self._extract_mask_cover(e.args[1], env)
                if cov is not None and cov[1] == base:
                    return True
        return False

    def _page_limit_of(self, e, env):
        """Recognize (*u8)((usize(p) | 4095) - K) -> (p, K + 2) for strict p < limit."""
        e = self._unwrap_var(e)
        if e is None:
            return None
        if e.kind == 'binary' and e.value == '-':
            lhs = self._unwrap_var(e.args[0])
            kc = const(e.args[1])
            if kc is not None and kc >= 0 and lhs.kind == 'binary' and lhs.value == '|':
                p = self._unwrap_var(lhs.args[0])
                mc = const(lhs.args[1])
                if p.kind == 'var' and mc == 4095:
                    return (p.value.name, kc + 2)
        return None

    def _apply_cond(self, env, cond, truth):
        if cond is None:
            return
        if cond.kind == 'unary' and cond.value == '!':
            self._apply_cond(env, cond.args[0], not truth)
            return
        if cond.kind == 'binary' and cond.value == '&&' and truth:
            self._apply_cond(env, cond.args[0], True)
            self._apply_cond(env, cond.args[1], True)
            return
        if cond.kind == 'binary' and cond.value == '||' and not truth:
            self._apply_cond(env, cond.args[0], False)
            self._apply_cond(env, cond.args[1], False)
            return
        if cond.kind == 'domain_aligned' and truth:
            p, al = self._unwrap_var(cond.args[0]), cond.value
            if p.kind == 'var' and p.value.name in env.ptrs:
                pf = env.ptrs[p.value.name]
                env.ptrs[p.value.name] = replace(pf, align=max(pf.align, al), page=max(pf.page, min(al, 4096)))
            return
        # Recognize in_page(p, W) and both_in_page(a, b, W).
        if cond.kind == 'call' and truth:
            callee = cond.args[0]
            if callee.kind == 'decay':
                callee = callee.args[0]
            if callee.kind == 'var':
                cname = callee.value.name
                if 'both_in_page' in cname and len(cond.args) == 4:
                    w = const(cond.args[3])
                    if w is not None:
                        for raw_arg in (cond.args[1], cond.args[2]):
                            arg = self._unwrap_var(raw_arg)
                            if arg.kind == 'var' and arg.value.name in env.ptrs:
                                pf = env.ptrs[arg.value.name]
                                env.ptrs[arg.value.name] = replace(pf, page=max(pf.page, w))
                            else:
                                pf = self._ptr_fact(raw_arg, env)
                                if pf.base is not None:
                                    env.expr_pages[(pf.base, pf.off)] = max(env.expr_pages.get((pf.base, pf.off), 0), w)
                    return
                if 'in_page' in cname and len(cond.args) == 3:
                    w = const(cond.args[2])
                    raw_arg = cond.args[1]
                    arg = self._unwrap_var(raw_arg)
                    if w is not None:
                        if arg.kind == 'var' and arg.value.name in env.ptrs:
                            pf = env.ptrs[arg.value.name]
                            env.ptrs[arg.value.name] = replace(pf, page=max(pf.page, w))
                        else:
                            pf = self._ptr_fact(raw_arg, env)
                            if pf.base is not None:
                                env.expr_pages[(pf.base, pf.off)] = max(env.expr_pages.get((pf.base, pf.off), 0), w)
                    return
        # Null check: p (as bool), p != null, p == null; or unsigned int truthiness `if n:`.
        ucond = self._unwrap_var(cond)
        if ucond.kind == 'var' and ucond.value.name in env.ptrs:
            if truth:
                pf = env.ptrs[ucond.value.name]
                env.ptrs[ucond.value.name] = replace(pf, nullable=False)
            return
        if ucond.kind == 'var' and ucond.value.type.plain.kind == 'int' and not ucond.value.type.plain.signed:
            if truth:
                env.diffs.add_ge_const(ucond.value.name, 1)
            else:
                env.diffs.add_eq(ucond.value.name, '0', 0)
                if ucond.value.name in env.mask_covers:
                    self._apply_mask_miss(env, ucond)
            return
        if cond.kind == 'binary' and cond.value in ('==', '!=', '<', '<=', '>', '>='):
            a, b = cond.args
            ua, ub = self._unwrap_var(a), self._unwrap_var(b)
            op = cond.value
            if not truth:
                op = {'==': '!=', '!=': '==', '<': '>=', '<=': '>', '>': '<=', '>=': '<'}[op]
            # Nullable pointer check.
            if op == '!=' and ua.kind == 'var' and ua.value.name in env.ptrs and const(b) == 0:
                env.ptrs[ua.value.name] = replace(env.ptrs[ua.value.name], nullable=False)
                return
            if op == '!=' and ub.kind == 'var' and ub.value.name in env.ptrs and const(a) == 0:
                env.ptrs[ub.value.name] = replace(env.ptrs[ub.value.name], nullable=False)
                return
            # Mask-zero check (m == 0 after `if m.any(): return ...` advances cstr!).
            if op == '==' and const(b) == 0:
                self._apply_mask_miss(env, a)
            elif op == '==' and const(a) == 0:
                self._apply_mask_miss(env, b)
            # page_left(p) >= K / left >= K / left > K-1 -> grant in_page(K)!
            if op in ('>=', '>'):
                kc = const(b)
                if kc is not None:
                    req = kc if op == '>=' else kc + 1
                    for pname in self._page_left_ptrs(a, env):
                        if pname in env.ptrs:
                            pf = env.ptrs[pname]
                            env.ptrs[pname] = replace(pf, page=max(pf.page, req))
            elif op in ('<=', '<'):
                kc = const(a)
                if kc is not None:
                    req = kc if op == '<=' else kc + 1
                    for pname in self._page_left_ptrs(b, env):
                        if pname in env.ptrs:
                            pf = env.ptrs[pname]
                            env.ptrs[pname] = replace(pf, page=max(pf.page, req))
            # h < limit32 where limit32 = (*u8)((usize(h) | 4095) - K) -> in_page(K + 1)!
            if op == '<' and ua.kind == 'var' and ub.kind == 'var' and ub.value.name in env.page_limits:
                base_p, safe_b = env.page_limits[ub.value.name]
                if ua.value.name == base_p and base_p in env.ptrs:
                    pf = env.ptrs[base_p]
                    env.ptrs[base_p] = replace(pf, page=max(pf.page, safe_b))
            # Check `(usize(p) & (A - 1)) == 0` -> aligned(p, A)!
            if op == '==' and const(b) == 0 and ua.kind == 'binary' and ua.value == '&':
                p = self._unwrap_var(ua.args[0])
                mc = const(ua.args[1])
                if p.kind == 'var' and p.value.name in env.ptrs and mc is not None and mc > 0 and ((mc + 1) & mc) == 0:
                    al = mc + 1
                    pf = env.ptrs[p.value.name]
                    env.ptrs[p.value.name] = replace(pf, align=max(pf.align, al), page=max(pf.page, min(al, 4096)))
            # Linear comparison between scalars or same-base pointers.
            la, lb = self._lin_expr(a, env), self._lin_expr(b, env)
            if la is not None and lb is not None:
                if op == '<' and ua.kind == 'var' and const(b) is not None:
                    st = env.scalar_steps.get(ua.value.name)
                    kb = const(b)
                    if st and st > 1 and kb % st == 0:
                        env.diffs.add_le_const(ua.value.name, kb - st)
                self._add_lin_cmp(env, la, lb, op)

    def _add_lin_cmp(self, env, la: LinExpr, lb: LinExpr, op: str):
        diff = la - lb
        if op == '==':
            self._add_lin_le(env, diff, 0)
            self._add_lin_le(env, diff * -1, 0)
        elif op == '<=':
            self._add_lin_le(env, diff, 0)
        elif op == '<':
            self._add_lin_le(env, diff, -1)
        elif op == '>=':
            self._add_lin_le(env, diff * -1, 0)
        elif op == '>':
            self._add_lin_le(env, diff * -1, -1)

    def _add_lin_le(self, env, diff: LinExpr, rhs: int):
        # Assert diff <= rhs, i.e., sum(terms) <= rhs - diff.c
        bound = rhs - diff.c
        if len(diff.terms) == 1:
            (v, k), = diff.terms
            if k == 1:
                env.diffs.add_le_const(v, bound)
            elif k == -1:
                env.diffs.add_ge_const(v, -bound)
        elif len(diff.terms) == 2:
            (u, ku), (v, kv) = diff.terms
            if ku == 1 and kv == -1:
                env.diffs.add_le(u, v, bound)
            elif ku == -1 and kv == 1:
                env.diffs.add_le(v, u, bound)
            elif ku == 1 and kv == 1:
                # u + v <= bound: if v >= lb_v then u <= bound - lb_v (and vice versa).
                ub0_v = env.diffs.query_diff_le('0', v)
                if ub0_v is not None:
                    env.diffs.add_le_const(u, bound + ub0_v)
                ub0_u = env.diffs.query_diff_le('0', u)
                if ub0_u is not None:
                    env.diffs.add_le_const(v, bound + ub0_u)

    def _apply_mask_miss(self, env, expr):
        """When a zero-check mask is 0 (no NUL found), advance proven cstr bounds."""
        cov = self._extract_mask_cover(expr, env)
        if cov is not None:
            self._record_cstr_cover(env, cov)

    def _record_cstr_cover(self, env, cov):
        ckind = cov[0]
        if ckind == 'cstr_page_next':
            _, base = cov
            env.cstr_aligned_next.add(base)
        elif ckind == 'cstr_range':
            _, base, off, width = cov
            if off is not None:
                end_off = off + width
                env.cstr_past.setdefault(base, set()).add(end_off)
                if end_off.is_const:
                    env.cstr_min_len[base] = max(env.cstr_min_len.get(base, 0), end_off.c)
                    env.diffs.add_ge_const('len:' + base, end_off.c)
                    if end_off.c >= self.w:
                        env.cstr_aligned_next.add(base)

    def _extract_mask_cover(self, expr, env):
        """Recognize zero-search mask expressions over a cstr pointer."""
        if expr is None:
            return None
        if expr.kind in ('cast', 'mask_val', 'bmask', 'pack_reduce'):
            return self._extract_mask_cover(expr.args[0], env)
        if expr.kind == 'var' and expr.value.name in env.mask_covers:
            return env.mask_covers[expr.value.name]
        # Builtin movemask / cmpeq_epi8 / testn_epi8 / or_si*
        if expr.kind == 'call' and expr.value is not None:
            bname = expr.value.name
            if 'movemask' in bname and len(expr.args) >= 2:
                return self._extract_mask_cover(expr.args[1], env)
            if ('cmpeq_epi8' in bname or 'testn_epi8' in bname) and len(expr.args) >= 3:
                return self._extract_mask_cover(expr.args[1], env)
            if '_or_si' in bname and len(expr.args) >= 3:
                return self._extract_mask_cover(expr.args[1], env) or self._extract_mask_cover(expr.args[2], env)
        if expr.kind == 'binary' and expr.value == '|':
            return self._extract_mask_cover(expr.args[0], env) or self._extract_mask_cover(expr.args[1], env)
        # page_zero(s) call
        if expr.kind == 'call':
            callee = expr.args[0]
            if callee.kind == 'decay':
                callee = callee.args[0]
            if callee.kind == 'var' and 'page_zero' in callee.value.name and len(expr.args) == 2:
                pf = self._ptr_fact(expr.args[1], env)
                if pf.base is not None:
                    return ('cstr_page_next', pf.base)
        # Direct memload / pack_load
        if expr.kind in ('memload', 'pack_load'):
            pf = self._ptr_fact(expr.args[0], env)
            if pf.base is not None:
                if pf.off is not None:
                    return ('cstr_range', pf.base, pf.off, expr.type.size)
                if pf.same_page_base is not None:
                    return ('cstr_page_next', pf.same_page_base)
            return None
        # (vec == 0) / kmask / vmask over memload or pack_load
        if expr.kind in ('kmask', 'vmask'):
            return self._extract_mask_cover(expr.args[0], env)
        # Shifted mask: (load_aligned(p0) == 0) >> (a - p0)
        if expr.kind == 'binary' and expr.value == '>>':
            return self._extract_mask_cover(expr.args[0], env)
        return None

    def _check_expr(self, e, env):
        if e is None or not env.reachable:
            return
        k = e.kind
        if k == 'memload':
            self._check_expr(e.args[0], env)
            self._check_load(e.args[0], e.type.size, e.value, False, e.token, env)
            return
        if k == 'pack_load':
            self._check_expr(e.args[0], env)
            self._check_load(e.args[0], e.type.size, e.value, True, e.token, env)
            return
        if k == 'memstore':
            self._check_expr(e.args[0], env)
            self._check_expr(e.args[1], env)
            self._check_store(e.args[0], e.args[1].type.size, e.value, e.token, env)
            return
        if k == 'pack_store':
            self._check_expr(e.args[0], env)
            self._check_expr(e.args[1], env)
            al = e.args[1].type.base.size if e.value in ('aligned', 'stream') else 1
            self._check_store(e.args[0], e.args[1].type.size, al, e.token, env)
            return
        if k == 'deref':
            self._check_expr(e.args[0], env)
            if e.type.kind != 'struct':
                self._check_load(e.args[0], e.type.size if e.type.kind != 'void' else 1, 1, False, e.token, env)
            return
        if k == 'index':
            self._check_expr(e.args[0], env)
            self._check_expr(e.args[1], env)
            pf = self._ptr_fact(e.args[0], env)
            if pf.nullable:
                e.token.error('cannot index nullable pointer without null check')
            return
        if k in ('assign', 'compound_assign'):
            lhs, rhs = e.args
            self._check_expr(rhs, env)
            if lhs.kind == 'var':
                vname = lhs.value.name
                if vname in env.frozen:
                    e.token.error('step variable %r cannot be modified inside step body' % vname)
                if lhs.type.plain.kind == 'ptr':
                    env.ptrs[vname] = self._ptr_fact(rhs, env)
                    plim = self._page_limit_of(rhs, env)
                    if plim is not None:
                        env.page_limits[vname] = plim
                    else:
                        env.page_limits.pop(vname, None)
                elif lhs.type.plain.kind == 'int':
                    le = self._lin_expr(rhs, env)
                    if le is not None:
                        env.scalars[vname] = le
                    else:
                        env.scalars.pop(vname, None)
                    pl = self._page_left_ptrs(rhs, env)
                    if pl:
                        env.page_left_vars[vname] = pl
                    else:
                        env.page_left_vars.pop(vname, None)
                    sk = self._align_skew_of(rhs, env)
                    if sk is not None:
                        env.align_skews[vname] = sk
                    else:
                        env.align_skews.pop(vname, None)
                    cov = self._extract_mask_cover(rhs, env)
                    if cov is not None:
                        env.mask_covers[vname] = cov
                    else:
                        env.mask_covers.pop(vname, None)
                elif lhs.type.plain.kind == 'mask':
                    cov = self._extract_mask_cover(rhs, env)
                    if cov is not None:
                        env.mask_covers[vname] = cov
                    else:
                        env.mask_covers.pop(vname, None)
            elif lhs.kind == 'deref':
                self._check_expr(lhs.args[0], env)
                self._check_store(lhs.args[0], lhs.type.size if lhs.type.kind != 'void' else 1, 1, e.token, env)
            elif lhs.kind == 'index':
                self._check_expr(lhs.args[0], env)
                self._check_expr(lhs.args[1], env)
                esz = lhs.type.size if lhs.type.kind != 'void' else 1
                idx_lin = self._lin_expr(lhs.args[1], env)
                pf = self._shift_ptr(self._ptr_fact(lhs.args[0], env), (idx_lin * esz) if idx_lin is not None else None, '+', env)
                if pf.nullable:
                    e.token.error('cannot write through nullable pointer without null check')
                if not pf.writable:
                    e.token.error('cannot write through read-only pointer (declare as *mut ...)')
                if pf.kind == 'span' and pf.limit is not None and pf.off is not None:
                    if not self._prove_span(pf, esz, env):
                        e.token.error('indexed write not proven within buffer span (add bounds check or where block)')
            elif lhs.kind == 'member':
                self._check_expr(lhs.args[0], env)
            return
        if k == 'tuple_assign':
            lhs_tup, rhs = e.args
            self._check_expr(rhs, env)
            rhs_items = rhs.args if rhs.kind == 'tuple' and len(rhs.args) == len(lhs_tup.args) else [None] * len(lhs_tup.args)
            new_ptrs, new_scalars = {}, {}
            for item, ritem in zip(lhs_tup.args, rhs_items):
                if item.kind != 'var':
                    continue
                vname = item.value.name
                if vname in env.frozen:
                    e.token.error('step variable %r cannot be modified inside step body' % vname)
                if item.type.plain.kind == 'ptr':
                    new_ptrs[vname] = self._ptr_fact(ritem, env) if ritem is not None else PtrFact(writable='const' not in item.type.base.qualifiers)
                elif item.type.plain.kind == 'int':
                    new_scalars[vname] = self._lin_expr(ritem, env) if ritem is not None else None
            for vname, pf in new_ptrs.items():
                env.ptrs[vname] = pf
                env.page_limits.pop(vname, None)
            for vname, le in new_scalars.items():
                if le is not None:
                    env.scalars[vname] = le
                else:
                    env.scalars.pop(vname, None)
                env.page_left_vars.pop(vname, None)
                env.align_skews.pop(vname, None)
                env.mask_covers.pop(vname, None)
            return
        if k == 'call':
            callee = e.args[0]
            for a in e.args[1:]:
                self._check_expr(a, env)
            # Check builtin stream / mstore / mload!
            if e.value is not None:
                bname = e.value.name
                if 'stream_si' in bname and len(e.args) == 3:
                    vty = e.args[2].type.plain
                    self._check_store(e.args[1], vty.size, vty.size, e.token, env)
                elif 'mask_storeu' in bname and len(e.args) == 4:
                    vty = e.args[3].type.plain
                    pf = self._ptr_fact(e.args[1], env)
                    if pf.nullable:
                        e.token.error('cannot mstore through nullable pointer')
                    if not pf.writable:
                        e.token.error('cannot mstore through read-only pointer')
                return
            self._check_expr(callee, env)
            return
        for a in e.args:
            self._check_expr(a, env)

    def _enter_step_vars(self, body_env, step_vars):
        frozen = set(body_env.frozen)
        # Compute alignment invariants & pairwise sync for step IVs.
        by_delta = {}
        for decl, op_str, delta_e in step_vars:
            frozen.add(decl.name)
            dc = const(delta_e)
            if decl.name in body_env.ptrs:
                pf = body_env.ptrs[decl.name]
                step_al = _gcd_pow2(pf.align, dc) if dc is not None else 1
                step_pg = min(step_al, 4096) if step_al >= 16 else 0
                sym_off = LinExpr.var('iv:' + decl.name)
                body_env.ptrs[decl.name] = replace(
                    pf, off=sym_off, align=step_al, page=step_pg,
                    cstr_live=pf.cstr_live,
                )
                if pf.off is not None and dc is not None:
                    sign_d = dc if op_str == '+=' else -dc
                    if sign_d > 0:
                        self._add_lin_cmp(body_env, pf.off, sym_off, '<=')
                    elif sign_d < 0:
                        self._add_lin_cmp(body_env, sym_off, pf.off, '<=')
                    by_delta.setdefault(sign_d, []).append((decl.name, pf))
            elif decl.name in body_env.scalars:
                lo_le = body_env.scalars[decl.name]
                sym_v = LinExpr.var(decl.name)
                body_env.scalars[decl.name] = sym_v
                if dc is not None:
                    sign_d = dc if op_str == '+=' else -dc
                    if sign_d > 0:
                        self._add_lin_cmp(body_env, lo_le, sym_v, '<=')
                        if lo_le.is_const and lo_le.c % sign_d == 0:
                            body_env.scalar_steps[decl.name] = sign_d
                    elif sign_d < 0:
                        self._add_lin_cmp(body_env, sym_v, lo_le, '<=')
        # Link synchronized pointer IVs moving by the same step (e.g. dp, sp in memcpy).
        for _, group in by_delta.items():
            if len(group) >= 2:
                n0, pf0 = group[0]
                for n1, pf1 in group[1:]:
                    if pf0.off is not None and pf1.off is not None and (pf1.off - pf0.off).is_const:
                        body_env.diffs.add_eq('iv:' + n1, 'iv:' + n0, (pf1.off - pf0.off).c)
        body_env.frozen = frozenset(frozen)

    def _check_stmt(self, s, env):
        if s is None or not env.reachable:
            return
        k = s.kind
        if k == 'block':
            for child in s.args:
                if not env.reachable:
                    break
                self._check_stmt(child, env)
        elif k == 'decl':
            for d in s.value:
                if d.init is not None and d.init.expr is not None:
                    self._check_expr(d.init.expr, env)
                    if d.type.plain.kind == 'ptr':
                        pf = self._ptr_fact(d.init.expr, env)
                        if pf.base is None:
                            pf = replace(pf, base=d.name, off=LinExpr.const(0))
                        env.ptrs[d.name] = pf
                        plim = self._page_limit_of(d.init.expr, env)
                        if plim is not None:
                            env.page_limits[d.name] = plim
                    elif d.type.plain.kind == 'int':
                        if not d.type.plain.signed:
                            env.diffs.add_ge_const(d.name, 0)
                        le = self._lin_expr(d.init.expr, env)
                        if le is not None:
                            env.scalars[d.name] = le
                        else:
                            env.scalars[d.name] = LinExpr.var(d.name)
                        if d.init.expr.kind == 'minmax' and d.init.expr.value == 'min':
                            env.scalars[d.name] = LinExpr.var(d.name)
                            a0 = self._lin_expr(d.init.expr.args[0], env)
                            a1 = self._lin_expr(d.init.expr.args[1], env)
                            if a0 is not None:
                                self._add_lin_cmp(env, LinExpr.var(d.name), a0, '<=')
                            if a1 is not None:
                                self._add_lin_cmp(env, LinExpr.var(d.name), a1, '<=')
                            # Lower bound propagation: min(a, K) >= min(lb(a), K)
                            k1 = const(d.init.expr.args[1])
                            ua0 = self._unwrap_var(d.init.expr.args[0])
                            if k1 is not None and ua0.kind == 'var':
                                ub0 = env.diffs.query_diff_le('0', ua0.value.name)
                                if ub0 is not None:
                                    env.diffs.add_ge_const(d.name, min(-ub0, k1))
                        pl = self._page_left_ptrs(d.init.expr, env)
                        if pl:
                            env.page_left_vars[d.name] = pl
                        sk = self._align_skew_of(d.init.expr, env)
                        if sk is not None:
                            env.align_skews[d.name] = sk
                        cov = self._extract_mask_cover(d.init.expr, env)
                        if cov is not None:
                            env.mask_covers[d.name] = cov
                    elif d.type.plain.kind == 'mask':
                        cov = self._extract_mask_cover(d.init.expr, env)
                        if cov is not None:
                            env.mask_covers[d.name] = cov
                    elif d.type.plain.kind in ('vector', 'pack') and d.init.expr.kind in ('memload', 'pack_load'):
                        pf = self._ptr_fact(d.init.expr.args[0], env)
                        if pf.base is not None:
                            env.mask_covers[d.name] = ('cstr_range', pf.base, pf.off, d.type.size)
                elif d.type.kind == 'array':
                    lim = LinExpr.const(d.type.size) if d.type.count is not None else None
                    al = max(d.attrs.get('aligned', 1), d.type.alignment)
                    env.ptrs[d.name] = PtrFact(
                        kind='span', base='arr:' + d.name, off=LinExpr.const(0), limit=lim,
                        align=al, page=min(al, 4096) if al >= 16 else 0, writable=True, nullable=False, cstr_live=True,
                    )
        elif k == 'tuple_decl':
            self._check_expr(s.args[0], env)
            for d in s.value:
                if d is not None and d.type.plain.kind == 'ptr':
                    env.ptrs[d.name] = PtrFact(writable='const' not in d.type.base.qualifiers)
        elif k == 'expr':
            self._check_expr(s.args[0], env)
            if s.value is not None:
                # tail call does not return to caller body.
                env.reachable = False
        elif k == 'return':
            self._check_expr(s.args[0], env)
            env.reachable = False
        elif k == 'assume':
            self._apply_cond(env, s.args[0], True)
            if isinstance(s.value, tuple):
                self._apply_cap_fact(env, s.value)
        elif k == 'where':
            pre_stmts, body = s.args
            outer_snap = env.copy()
            inner_env = env.copy()
            self._where_stack.append((outer_snap, body))
            try:
                self._check_stmt(pre_stmts, inner_env)
                self._check_stmt(body, inner_env)
            finally:
                self._where_stack.pop()
            if not inner_env.reachable:
                env.reachable = False
            else:
                modified = self._assigned_vars(body)
                self._invalidate_modified(env, modified, inner_env=inner_env)
        elif k == 'if':
            cond, yes, no = s.args
            self._check_expr(cond, env)
            yes_env = env.copy()
            no_env = env.copy()
            self._apply_cond(yes_env, cond, True)
            self._apply_cond(no_env, cond, False)
            self._check_stmt(yes, yes_env)
            if no is not None:
                self._check_stmt(no, no_env)
            merged = yes_env.join(no_env)
            env.ptrs = merged.ptrs
            env.scalars = merged.scalars
            env.diffs = merged.diffs
            env.cstr_past = merged.cstr_past
            env.cstr_aligned_next = merged.cstr_aligned_next
            env.cstr_min_len = merged.cstr_min_len
            env.reachable = merged.reachable
        elif k == 'for':
            init, cond, step, body = s.args
            if init is not None:
                self._check_stmt(init, env)
            meta = s.value if isinstance(s.value, dict) else {}
            step_vars = meta.get('step_vars', ())
            step_names = {d.name for d, _, _ in step_vars}
            init_names = {d.name for d in init.value} if (init is not None and init.kind == 'decl') else set()
            loop_strides = self._assigned_var_strides(body)
            if step is not None:
                self._merge_strides(loop_strides, self._assigned_var_strides(step))
            non_step_mod = set(loop_strides) - step_names - init_names
            body_env = env.copy()
            self._invalidate_modified(body_env, non_step_mod, strides=loop_strides)
            # For standard `for i in lo..hi:` loops, `i` varies from `lo` upward.
            if not step_vars and init is not None and init.kind == 'decl':
                for d in init.value:
                    if d.type.plain.kind == 'int':
                        lo_le = env.scalars.get(d.name)
                        body_env.scalars[d.name] = LinExpr.var(d.name)
                        if lo_le is not None:
                            self._add_lin_cmp(body_env, lo_le, LinExpr.var(d.name), '<=')
                        elif not d.type.plain.signed:
                            body_env.diffs.add_ge_const(d.name, 0)
            if step_vars:
                self._enter_step_vars(body_env, step_vars)
            if cond is not None:
                self._check_expr(cond, body_env)
                self._apply_cond(body_env, cond, True)
            self._check_stmt(body, body_env)
            # Post-loop facts:
            if cond is None:
                env.reachable = False
            else:
                self._invalidate_modified(env, non_step_mod, strides=loop_strides)
                if step_vars:
                    self._enter_step_vars(env, step_vars)
                    env.frozen = env.frozen - step_names
                # Apply negation of loop condition on exit.
                self._apply_cond(env, cond, False)
                if 'until_aligned' in meta and meta['until_aligned'] is not None:
                    pname, al = meta['until_aligned']
                    if pname in env.ptrs:
                        pf = env.ptrs[pname]
                        env.ptrs[pname] = replace(pf, align=max(pf.align, al), page=max(pf.page, min(al, 4096)))
        elif k == 'while':
            cond, body = s.args
            loop_strides = self._assigned_var_strides(body)
            loop_mod = set(loop_strides)
            body_env = env.copy()
            self._invalidate_modified(body_env, loop_mod, strides=loop_strides)
            if cond is not None:
                self._check_expr(cond, body_env)
                self._apply_cond(body_env, cond, True)
            self._check_stmt(body, body_env)
            if cond is None:
                env.reachable = False
            else:
                self._invalidate_modified(env, loop_mod, strides=loop_strides)
                self._apply_cond(env, cond, False)
        elif k == 'do':
            body, cond, *_ = s.args
            meta = s.value if isinstance(s.value, dict) else {}
            step_vars = meta.get('step_vars', ())
            step_names = {d.name for d, _, _ in step_vars}
            loop_strides = self._assigned_var_strides(body)
            loop_mod = set(loop_strides) - step_names
            body_env = env.copy()
            self._invalidate_modified(body_env, loop_mod, strides=loop_strides)
            if step_vars:
                self._enter_step_vars(body_env, step_vars)
            self._check_stmt(body, body_env)
            self._check_expr(cond, body_env)
            self._invalidate_modified(env, loop_mod, strides=loop_strides)
            if step_vars:
                self._enter_step_vars(env, step_vars)
                env.frozen = env.frozen - step_names
            self._apply_cond(env, cond, False)
        elif k == 'named_block':
            name = s.value[0]
            exits = []
            self._block_exits[name] = (exits, len(self._where_stack))
            try:
                self._check_stmt(s.args[0], env)
            finally:
                self._block_exits.pop(name, None)
            if env.reachable:
                exits.append(env.copy())
            if not exits:
                env.reachable = False
            else:
                merged = exits[0]
                for ex in exits[1:]:
                    merged = merged.join(ex)
                env.ptrs = merged.ptrs
                env.scalars = merged.scalars
                env.diffs = merged.diffs
                env.cstr_past = merged.cstr_past
                env.cstr_aligned_next = merged.cstr_aligned_next
                env.cstr_min_len = merged.cstr_min_len
                env.mask_covers = merged.mask_covers
                env.page_left_vars = merged.page_left_vars
                env.align_skews = merged.align_skews
                env.page_limits = merged.page_limits
                env.expr_pages = merged.expr_pages
                env.expr_aligns = merged.expr_aligns
                env.reachable = merged.reachable
        elif k == 'break':
            if s.value is not None and s.value in self._block_exits:
                exits, target_depth = self._block_exits[s.value]
                if len(self._where_stack) > target_depth:
                    rolled = self._where_stack[target_depth][0].copy()
                    modified = set()
                    for _, wbody in self._where_stack[target_depth:]:
                        modified |= self._assigned_vars(wbody)
                    self._invalidate_modified(rolled, modified, inner_env=env)
                    exits.append(rolled)
                else:
                    exits.append(env.copy())
            env.reachable = False
        elif k == 'continue':
            env.reachable = False

    @staticmethod
    def _merge_strides(dst, src):
        for name, st in src.items():
            if name not in dst:
                dst[name] = st
            elif dst[name] is None or st is None:
                dst[name] = None
            else:
                dst[name] = _gcd_pow2(dst[name], st)

    @staticmethod
    def _invalidate_modified(env, modified, inner_env=None, strides=None):
        """Widen/invalidate facts for outer variables modified inside a block or loop."""
        if not modified:
            return
        for name in modified:
            if name in env.ptrs:
                pf = env.ptrs[name]
                ipf = inner_env.ptrs.get(name) if inner_env is not None else None
                st = strides.get(name) if strides is not None else None
                new_align = _gcd_pow2(pf.align, st) if (st is not None and st > 0) else 1
                new_page = min(new_align, 4096) if new_align >= 16 else 0
                env.ptrs[name] = PtrFact(
                    kind=pf.kind,
                    limit=LinExpr.const(1) if pf.kind == 'ptr' else None,
                    align=new_align,
                    page=new_page,
                    writable=pf.writable,
                    nullable=ipf.nullable if ipf is not None else pf.nullable,
                )
            elif inner_env is not None and name in inner_env.ptrs:
                ipf = inner_env.ptrs[name]
                env.ptrs[name] = PtrFact(
                    kind=ipf.kind,
                    limit=LinExpr.const(1) if ipf.kind == 'ptr' else None,
                    writable=ipf.writable,
                    nullable=ipf.nullable,
                )
            env.scalars.pop(name, None)
            env.diffs.invalidate(name)
            env.page_left_vars.pop(name, None)
            env.align_skews.pop(name, None)
            env.page_limits.pop(name, None)
            env.mask_covers.pop(name, None)
        env.scalars = {
            k2: v2 for k2, v2 in env.scalars.items()
            if not any(t in modified for t, _ in v2.terms)
        }
        env.ptrs = {
            k2: replace(
                pf,
                off=None if (pf.off is not None and any(t in modified for t, _ in pf.off.terms)) else pf.off,
                limit=None if (pf.limit is not None and any(t in modified for t, _ in pf.limit.terms)) else pf.limit,
            )
            for k2, pf in env.ptrs.items()
        }
        env.expr_pages = {
            (b, o): v2 for (b, o), v2 in env.expr_pages.items()
            if b not in modified and not (o is not None and any(t in modified for t, _ in o.terms))
        }
        env.expr_aligns = {
            (b, o): v2 for (b, o), v2 in env.expr_aligns.items()
            if b not in modified and not (o is not None and any(t in modified for t, _ in o.terms))
        }

    @classmethod
    def _assigned_vars(cls, root):
        """Return names of outer variables modified or address-taken inside root."""
        return set(cls._assigned_var_strides(root))

    @staticmethod
    def _assigned_var_strides(root):
        """Return {name: pow2_stride_gcd | None} for outer variables modified inside root.

        If every modification to `name` is `name += C` or `name -= C` with constant C,
        its value is the power-of-2 stride preserved (e.g. 16 for `a += 16`); otherwise None.
        """
        local_decls = set()
        strides = {}

        def record(name, stride):
            if name not in strides:
                strides[name] = stride
            elif strides[name] is None or stride is None:
                strides[name] = None
            else:
                strides[name] = _gcd_pow2(strides[name], stride)

        def walk_expr(e):
            if e is None:
                return
            if e.kind in ('assign', 'compound_assign'):
                lhs, rhs = e.args
                if lhs.kind == 'var' and lhs.value not in local_decls:
                    st = None
                    r = rhs
                    while r is not None and r.kind in ('cast', 'decay', 'pin'):
                        r = r.args[0]
                    if r is not None and r.kind == 'binary' and r.value in ('+', '-'):
                        ra, rb = r.args
                        while ra is not None and ra.kind in ('cast', 'decay', 'pin'):
                            ra = ra.args[0]
                        dc = const(rb)
                        if ra is not None and ra.kind == 'var' and ra.value == lhs.value and dc is not None:
                            esz = lhs.type.base.size if (lhs.type.plain.kind == 'ptr' and lhs.type.base.kind not in ('void', 'function')) else 1
                            step = abs(dc) * esz
                            st = 4096 if step == 0 else (step & -step)
                    record(lhs.value.name, st)
            elif e.kind == 'tuple_assign':
                for item in e.args[0].args:
                    if item.kind == 'var' and item.value not in local_decls:
                        record(item.value.name, None)
            elif e.kind == 'address':
                arg = e.args[0]
                if arg.kind == 'var' and arg.value not in local_decls:
                    record(arg.value.name, None)
            for a in e.args:
                if isinstance(a, Expr):
                    walk_expr(a)

        def walk_stmt(s):
            if s is None:
                return
            if s.kind == 'decl':
                for d in s.value:
                    local_decls.add(d)
                    if d.init is not None and d.init.expr is not None:
                        walk_expr(d.init.expr)
                return
            if s.kind == 'tuple_decl':
                walk_expr(s.args[0])
                for d in s.value:
                    if d is not None:
                        local_decls.add(d)
                return
            for a in s.args:
                if isinstance(a, Stmt):
                    walk_stmt(a)
                elif isinstance(a, Expr):
                    walk_expr(a)

        walk_stmt(root)
        return strides
