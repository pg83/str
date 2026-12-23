import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import x86
import smt as S
from smt import const, var

GPR = {}
for _i in range(16):
    GPR[x86.R64[_i]] = (x86.R64[_i], 64, 0)
    GPR[x86.R32[_i]] = (x86.R64[_i], 32, 0)
    GPR[x86.R16[_i]] = (x86.R64[_i], 16, 0)
    GPR[x86.R8[_i]] = (x86.R64[_i], 8, 0)
for _i, _n in enumerate(('ah', 'ch', 'dh', 'bh')):
    GPR[_n] = (x86.R64[_i], 8, 8)

RET_MARK = 0xdead0000beef0000
RSP0 = S.concat(var('rsp0_hi', 61), const(3, 0))
CALLEE_SAVED = ('rbx', 'rbp', 'r12', 'r13', 'r14', 'r15')


class Unsupported(Exception):
    pass


class Fault(Exception):
    pass


class State:
    def __init__(self):
        self.rip = 0
        self.gpr = {}
        self.vec = {}
        self.k = {}
        self.flags = {}
        self.mem = None
        self.pc = []
        self.loads = []
        self.aligned = []
        self.requires = []
        self.stores = []
        self.stack = {}
        self.regions = []
        self.cmem = None
        self.steps = 0
        self.done = False
        self.trace = []
        self.fresh = 'init_'
        self.snaps = {}
        self.gen = None
        self.front_lo = None
        self.front_bytes = []
        self.cover = []
        self.win = {}
        self.aliases = []
        self.fork = 0
        self.free = False
        self.global_mem = False
        self.slots = None

    def copy(self):
        s = State.__new__(State)
        s.rip, s.mem, s.steps, s.done = self.rip, self.mem, self.steps, self.done
        s.gpr, s.vec, s.k, s.flags, s.stack = dict(self.gpr), dict(self.vec), dict(self.k), dict(self.flags), dict(self.stack)
        s.regions = list(self.regions)
        s.cmem = None if self.cmem is None else (self.cmem[0], bytearray(self.cmem[1]))
        s.fresh, s.snaps, s.gen = self.fresh, dict(self.snaps), self.gen
        s.front_lo, s.front_bytes = self.front_lo, list(self.front_bytes)
        s.cover = list(self.cover)
        s.win = self.win
        s.aliases = self.aliases
        s.pc, s.loads, s.aligned, s.stores, s.trace = list(self.pc), list(self.loads), list(self.aligned), list(self.stores), list(self.trace)
        s.requires = list(self.requires)
        s.fork, s.free = self.fork, self.free
        s.global_mem = self.global_mem
        s.slots = None if self.slots is None else {k: dict(v) for k, v in self.slots.items()}
        for k, v in self.__dict__.items():
            if k not in s.__dict__:
                s.__dict__[k] = v
        return s


def fresh_state(entry, args, regions=(), aliases=()):
    st = State()
    st.rip = entry
    for r in x86.R64:
        st.gpr[r] = var('init_' + r, 64)
    for r, t in zip(('rdi', 'rsi', 'rdx', 'rcx', 'r8', 'r9'), args):
        st.gpr[r] = t
    st.gpr['rsp'] = RSP0
    st.stack = {i: const(8, RET_MARK >> 8 * i & 0xff) for i in range(8)}
    st.mem = S.mem_var('M')
    stack = S.mem_var('stack')
    for i in range(8):
        stack = S.store(stack, const(64, i), const(8, RET_MARK >> 8 * i & 0xff))
    st.regions = list(regions) + [(RSP0, stack)]
    st.aliases = list(aliases)
    return st


def on_stack(st, addr):
    if not st.regions or st.regions[-1][0] is not RSP0:
        return False
    r = region_of(st, addr)
    return r is not None and r[0] == len(st.regions) - 1


def push64(st, v):
    rsp = S.sub(st.gpr['rsp'], const(64, 8))
    if st.cmem is not None:
        off = stack_offset(st, rsp)
        if off is None:
            raise Unsupported('push with an unknown stack')
        for i in range(8):
            st.stack[off + i] = S.extract(v, 8 * i + 7, 8 * i)
    else:
        if not on_stack(st, rsp):
            raise Unsupported('push off the stack')
        st.requires.append((S.sle(const(64, 0), S.sub(S.add(rsp, const(64, 7)), RSP0)), 'a push at or past the return address', st.rip))
        for i in range(8):
            write_byte(st, S.add(rsp, const(64, i)), S.extract(v, 8 * i + 7, 8 * i))
    st.gpr['rsp'] = rsp


def pop64(st):
    rsp = st.gpr['rsp']
    if st.cmem is not None:
        off = stack_offset(st, rsp)
        if off is None or any(off + i not in st.stack for i in range(8)):
            raise Unsupported('pop of an unknown stack slot')
        v = to_bv([st.stack[off + i] for i in range(8)])
    else:
        if not on_stack(st, rsp):
            raise Unsupported('pop off the stack')
        v = to_bv([byte(st, S.add(rsp, const(64, i))) for i in range(8)])
    st.gpr['rsp'] = S.add(rsp, const(64, 8))
    return v


def vec_index(name):
    for p, n in (('xmm', 16), ('ymm', 32), ('zmm', 64)):
        if name.startswith(p):
            return int(name[3:]), n
    return None


def read_reg(st, name):
    if name in GPR:
        full, w, lo = GPR[name]
        return S.extract(st.gpr[full], lo + w - 1, lo)
    if name.startswith('k') and name[1:].isdigit():
        if name not in st.k:
            st.k[name] = var(st.fresh + name, 64)
        return st.k[name]
    raise Unsupported('register %s' % name)


def write_reg(st, name, v):
    full, w, lo = GPR[name]
    assert v.w == w, (name, v)
    if w == 64:
        st.gpr[full] = v
    elif w == 32:
        st.gpr[full] = S.zext(v, 64)
    else:
        old = st.gpr[full]
        parts = []
        if lo + w < 64:
            parts.append(S.extract(old, 63, lo + w))
        parts.append(v)
        if lo:
            parts.append(S.extract(old, lo - 1, 0))
        st.gpr[full] = S.concat(*parts)


def read_vec(st, name):
    n, width = vec_index(name)
    lanes = st.vec.get(n)
    if lanes is None:
        lanes = [var('%szmm%d_%d' % (st.fresh, n, i), 8) for i in range(64)]
        st.vec[n] = lanes
    return lanes[:width]


def write_vec(st, name, lanes, legacy=False):
    n, width = vec_index(name)
    assert len(lanes) == width
    if legacy:
        old = read_vec(st, 'zmm%d' % n)
        st.vec[n] = list(lanes) + old[width:]
    else:
        st.vec[n] = list(lanes) + [const(8, 0)] * (64 - width)


def write_k(st, name, v, width):
    st.k[name] = S.zext(v, 64) if v.w < 64 else v


def to_bv(lanes):
    return S.concat(*reversed(lanes))


def bits(bools):
    return S.concat(*[S.bit(b) for b in reversed(bools)])


class Image:

    def __init__(self, path):
        import elf
        from opt import mangle
        e = elf.read(path, executable=True)
        self.sections = [s for s in e.sections if s.addr and s.type in ('SHT_PROGBITS', 'SHT_NOBITS')]
        self.symbols = {}
        self.sizes = {}
        self.object_sizes = {}
        self.names = {}
        for s in e.symbols:
            if not s.name:
                continue
            lname = mangle.logical_name(s.name)
            if s.type in ('STT_FUNC', 'STT_OBJECT', 'STT_NOTYPE'):
                self.symbols[s.name] = s.value
                self.symbols.setdefault(lname, s.value)
            if s.type == 'STT_FUNC':
                self.sizes[s.name] = s.size
                self.sizes.setdefault(lname, s.size)
            if s.type == 'STT_OBJECT':
                self.object_sizes[s.name] = s.size
                self.object_sizes.setdefault(lname, s.size)
            if s.type in ('STT_FUNC', 'STT_NOTYPE') and s.value:
                self.names.setdefault(s.value, lname)
        self.text = next(s for s in self.sections if s.name == '.text')
        self.cache = {}
        self.overrides = {}

    def section_at(self, a):
        for s in self.sections:
            if s.addr <= a < s.addr + s.size:
                return s
        return None

    def byte(self, a):
        if a in self.overrides:
            return self.overrides[a]
        s = self.section_at(a)
        return 0 if s.type == 'SHT_NOBITS' else s.data[a - s.addr]

    def decode(self, a):
        j = self.cache.get(a)
        if j is None:
            t = self.text
            if not t.addr <= a < t.addr + t.size:
                raise Unsupported('jump outside .text: %#x' % a)
            j = x86.decode_one(t.data, t.addr, a - t.addr)
            self.cache[a] = j
        return j


def addends(t):
    if t.op == 'add':
        return addends(t.args[0]) + addends(t.args[1])
    return [t]


def offset_from(addr, base):
    terms = addends(addr)
    if base not in terms:
        return None
    terms.remove(base)
    off = const(64, 0)
    for x in terms:
        off = S.add(off, x)
    return off


def rounded(addr):
    f, c = S.linear(addr)
    out = []
    for x, k in f.items():
        if k == 1 and x.op == 'and' and S.is_const(x.args[1]):
            out.append((x.args[0], S.from_linear(addr.w, {y: v for y, v in f.items() if y is not x}, c)))
    return out


def region_of(st, addr):
    for k, (base, arr) in enumerate(st.regions):
        off = offset_from(addr, base)
        if off is not None:
            return k, off
    for p, k, poff in st.aliases:
        off = offset_from(addr, p)
        if off is not None:
            return k, S.add(poff, off)
    for x, rest in rounded(addr):
        r = region_of(st, x)
        if r is not None and not any(offset_from(rest, b) is not None for k, (b, _) in enumerate(st.regions) if k != r[0]):
            return r[0], S.sub(addr, st.regions[r[0]][0])
    vs = S.variables(addr)
    hits = [k for k, (base, arr) in enumerate(st.regions) if S.variables(base) & vs]
    if len(hits) == 1:
        k = hits[0]
        return k, S.sub(addr, st.regions[k][0])
    if hits or (st.regions and not S.is_const(addr) and st.cmem is None and not getattr(st, 'global_mem', False)):
        raise Unsupported('an address of no single region: %r' % addr)
    return None


def _const_cases(t, budget=8):
    """Expand a small pure-ite/arithmetic term into [(cond, const_val), ...], or None."""
    if budget <= 0:
        return None
    if S.is_const(t):
        return [(S.TRUE, t)]
    if t.op == 'ite':
        a = _const_cases(t.args[1], budget // 2)
        b = _const_cases(t.args[2], budget // 2)
        if a is None or b is None:
            return None
        c = t.args[0]
        return [(S.and_(c, ca), va) for ca, va in a] + [(S.and_(S.not_(c), cb), vb) for cb, vb in b]
    if t.op in ('zext', 'sext'):
        sub = _const_cases(t.args[0], budget)
        if sub is None:
            return None
        fn = S.zext if t.op == 'zext' else S.sext
        return [(c, fn(v, t.w)) for c, v in sub]
    if t.op == 'extract':
        sub = _const_cases(t.args[0], budget)
        if sub is None:
            return None
        return [(c, S.extract(v, t.args[1], t.args[2])) for c, v in sub]
    if t.op in ('add', 'sub', 'mul', 'shl', 'lshr', 'and', 'or', 'xor'):
        a = _const_cases(t.args[0], budget)
        b = _const_cases(t.args[1], budget)
        if a is None or b is None or len(a) * len(b) > budget:
            return None
        fn = {'add': S.add, 'sub': S.sub, 'mul': S.mul, 'shl': S.shl, 'lshr': S.lshr,
              'and': S.band, 'or': S.bor, 'xor': S.bxor}[t.op]
        out = []
        for ca, va in a:
            for cb, vb in b:
                cond = S.and_(ca, cb)
                if cond is not S.FALSE:
                    out.append((cond, fn(va, vb)))
        return out
    return None


def _group_cases(cases):
    grouped = {}
    for c, v in cases:
        if c is S.FALSE:
            continue
        grouped[v] = S.or_(grouped[v], c) if v in grouped else c
    return list(grouped.items())


def flush_slots(st, key=None):
    """Materialize pending O(1) constant-offset writes in st.slots back into SMT arrays."""
    if not getattr(st, 'slots', None):
        return
    keys = list(st.slots) if key is None else ([key] if key in st.slots else [])
    for k in keys:
        d = st.slots.pop(k, None)
        if not d:
            continue
        if k == 'mem':
            arr = st.mem
            for off, bv in sorted(d.items()):
                arr = S.store(arr, const(64, off), bv)
            st.mem = arr
        else:
            base, arr = st.regions[k]
            for off, bv in sorted(d.items()):
                arr = S.store(arr, const(64, off), bv)
            st.regions[k] = (base, arr)


def _slot_get(st, key, arr, off):
    if st.slots is not None:
        d = st.slots.get(key)
        if d is not None and off.val in d:
            return d[off.val]
    return S.select(arr, off)


def _slot_set(st, key, off, v):
    if st.slots is None:
        st.slots = {}
    d = st.slots.get(key)
    if d is None:
        d = {}
        st.slots[key] = d
    d[off.val] = v


def byte(st, addr):
    gmem = getattr(st, 'global_mem', False)
    r = region_of(st, addr)
    if r is not None:
        k, off = r
        arr = st.regions[k][1]
        if gmem:
            if S.is_const(off):
                return _slot_get(st, k, arr, off)
            cases = _const_cases(off)
            if cases is not None:
                grouped = _group_cases(cases)
                acc = _slot_get(st, k, arr, grouped[-1][0])
                for coff, cond in reversed(grouped[:-1]):
                    acc = S.ite(cond, _slot_get(st, k, arr, coff), acc)
                return acc
            flush_slots(st, k)
            arr = st.regions[k][1]
        return S.select(arr, off)
    if gmem:
        if S.is_const(addr):
            return _slot_get(st, 'mem', st.mem, addr)
        flush_slots(st, 'mem')
    return S.select(st.mem, addr)


def write_byte(st, addr, v):
    gmem = getattr(st, 'global_mem', False)
    r = region_of(st, addr)
    if r is not None:
        k, off = r
        arr = st.regions[k][1]
        if gmem:
            if S.is_const(off):
                _slot_set(st, k, off, v)
                return
            cases = _const_cases(off)
            if cases is not None:
                grouped = _group_cases(cases)
                olds = [(_slot_get(st, k, arr, coff), coff, cond) for coff, cond in grouped]
                for old, coff, cond in olds:
                    _slot_set(st, k, coff, S.ite(cond, v, old))
                return
            flush_slots(st, k)
            arr = st.regions[k][1]
        st.regions[k] = (st.regions[k][0], S.store(arr, off, v))
    else:
        if gmem:
            if S.is_const(addr):
                _slot_set(st, 'mem', addr, v)
                return
            flush_slots(st, 'mem')
        st.mem = S.store(st.mem, addr, v)


def call_return(st, rax, prefix, preserved=()):
    st.fresh = prefix
    for r in ('rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9', 'r10', 'r11'):
        if r not in preserved:
            st.gpr[r] = var(prefix + r, 64)
    st.gpr['rax'] = rax
    st.vec, st.k, st.flags = {}, {}, {}
    target = pop64(st)
    if not S.is_const(target):
        raise Unsupported('a contract\'s return to a computed address')
    st.rip = target.val


def slot_guess(st, addr):
    out = []
    for i in range(8):
        r = region_of(st, S.add(addr, const(64, i)))
        if r is None:
            return None
        arr, off, v = st.regions[r[0]][1], r[1], None
        while arr.op in ('store', 'win', 'fill'):
            if arr.op == 'store' and arr.args[1] is off:
                v = arr.args[2]
                break
            arr = arr.args[0]
        if v is None or not S.is_const(v):
            return None
        out.append(v)
    return to_bv(out)


def stack_offset(st, addr):
    if getattr(st, 'crsp0', None) is not None and S.is_const(addr):
        d = S.signed(S.sub(addr, st.crsp0))
        return d if -65536 <= d < 65536 else None
    off = offset_from(addr, RSP0)
    return S.signed(off) if off is not None and S.is_const(off) else None


def _ro_load(img, addr, n, budget=64):
    if budget <= 0:
        return None
    if S.is_const(addr):
        sec = img.section_at(addr.val)
        if sec is not None and (not sec.flags & 1 or sec.name == '.data.rel.ro') and addr.val + n <= sec.addr + sec.size:
            return [const(8, img.byte(addr.val + i)) for i in range(n)]
        return None
    if addr.op == 'ite':
        a = _ro_load(img, addr.args[1], n, budget // 2)
        b = _ro_load(img, addr.args[2], n, budget // 2)
        if a is not None and b is not None:
            return [S.ite(addr.args[0], x, y) for x, y in zip(a, b)]
        return None
    if addr.op == 'add':
        for i, arg in enumerate(addr.args):
            if arg.op == 'ite':
                other = addr.args[1 - i]
                return _ro_load(img, S.ite(arg.args[0], S.add(arg.args[1], other), S.add(arg.args[2], other)), n, budget)
            if arg.op == 'mul' and arg.args[0].op == 'ite':
                it = arg.args[0]
                other = addr.args[1 - i]
                k = arg.args[1]
                return _ro_load(img, S.ite(it.args[0], S.add(S.mul(it.args[1], k), other), S.add(S.mul(it.args[2], k), other)), n, budget)
            if arg.op == 'zext' and arg.args[0].op == 'ite':
                it = arg.args[0]
                other = addr.args[1 - i]
                return _ro_load(img, S.ite(it.args[0], S.add(S.zext(it.args[1], arg.w), other), S.add(S.zext(it.args[2], arg.w), other)), n, budget)
            if arg.op == 'mul' and arg.args[0].op == 'zext' and arg.args[0].args[0].op == 'ite':
                it = arg.args[0].args[0]
                other = addr.args[1 - i]
                k = arg.args[1]
                w = arg.args[0].w
                return _ro_load(img, S.ite(it.args[0], S.add(S.mul(S.zext(it.args[1], w), k), other), S.add(S.mul(S.zext(it.args[2], w), k), other)), n, budget)
    return None


def load(m, st, addr, n, rip, conds=None):
    if st.cmem is not None and conds is not None:
        # A masked byte outside the mapped pages is never accessed. The
        # instruction applies zeroing or merging after reading active bytes.
        if any(c is not S.TRUE and c is not S.FALSE for c in conds):
            raise Fault('a load with an unknown mask at %#x' % rip)
        return [load(m, st, S.add(addr, const(64, i)), 1, rip)[0] if c is S.TRUE else const(8, 0)
                for i, c in enumerate(conds)]
    off = stack_offset(st, addr) if st.cmem is not None else None
    if off is not None:
        if any(off + i not in st.stack for i in range(n)):
            raise Fault('a load of the stack not written at rsp0%+d' % off)
        return [st.stack[off + i] for i in range(n)]
    gmem = getattr(st, 'global_mem', False)
    sec = m.image.section_at(addr.val) if S.is_const(addr) else None
    if sec is not None and (not sec.flags & 1 or (gmem and sec.name == '.data.rel.ro')):
        return [const(8, m.image.byte(addr.val + i)) for i in range(n)]
    if gmem and not S.is_const(addr):
        ro = _ro_load(m.image, addr, n)
        if ro is not None:
            return ro
    if sec is not None and not gmem:
        for dsym in ('str_table', 'memmem_fn', 'strstr_fn', 'bcmp_fn'):
            if dsym in m.image.symbols:
                tb = m.image.symbols[dsym]
                if tb <= addr.val and addr.val + n <= tb + m.image.object_sizes.get(dsym, 0):
                    if st.cmem is not None:
                        return [const(8, m.image.byte(addr.val + i)) for i in range(n)]
                    # Startup-populated dispatch table/pointers: model each byte as a
                    # read-only symbolic constant disjoint from caller buffers.
                    return [var('%s_%x' % (dsym, addr.val + i - tb), 8) for i in range(n)]
    if st.cmem is not None:
        base, buf = st.cmem
        if not S.is_const(addr) or not base <= addr.val <= addr.val + n <= base + len(buf):
            raise Fault('load of %d bytes at %r from %#x' % (n, addr, rip))
        o = addr.val - base
        return [const(8, b) for b in buf[o:o + n]]
    if on_stack(st, addr):
        return [byte(st, S.add(addr, const(64, i))) for i in range(n)]
    if conds is None:
        st.loads.append((addr, n, rip, S.TRUE))
    else:
        st.loads.extend((S.add(addr, const(64, i)), 1, rip, c) for i, c in enumerate(conds) if c is not S.FALSE)
    if st.win or any(st.regions[k][1].op == 'store' for k in range(len(st.regions) - 1)):
        lanes = window_load(m, st, addr, n)
        if lanes is not None:
            return lanes
    return [byte(st, S.add(addr, const(64, i))) for i in range(n)]


def within(x, o, n):
    return S.ult(S.sub(x, o), n if isinstance(n, S.T) else const(64, n))


def window_load(m, st, addr, n):
    r = region_of(st, addr)
    if r is None or m.decide is None:
        return None
    k, off = r
    b = st.regions[k][0]
    j = var('jw', 64)
    x = S.add(off, j)
    # Shift offsets back to absolute addresses only when doing so cancels -b
    # (e.g. backward memmove where lo = dp - d and off = s + dp - 2*d); for
    # forward loops where lo does not contain -b, shifting adds b back in.
    def has_neg_b(t):
        if t.op == 'neg':
            return t.args[0] is b
        return t.op == 'add' and any(has_neg_b(a) for a in t.args)

    use_abs = k in st.win and has_neg_b(st.win[k][0])
    ax = S.add(S.add(b, off), j) if use_abs else x

    def in_range(lo, hi):
        if not use_abs:
            return S.and_(S.ule(lo, x), S.ult(x, hi))
        alo, ahi = S.add(b, lo), S.add(b, hi)
        return S.and_(S.ult(lo, hi), S.or_(S.ult(alo, b), S.ult(ahi, alo), S.and_(S.ule(alo, ax), S.ult(ax, ahi))))

    if k in st.win:
        lo, hi, arr = st.win[k]
        hit = [in_range(lo, hi)]
    else:
        arr = st.regions[k][1]
        while arr.op == 'store':
            arr = arr.args[0]
        if arr is st.regions[k][1]:
            return None
        hit = []
    for a, nb, _, c, _ in st.stores:
        rs = region_of(st, a)
        if rs is not None and rs[0] == k:
            hit.append(S.and_(c, within(ax, S.add(b, rs[1]) if use_abs else rs[1], nb)))
    ways, deep, more = [(arr, hit)], arr, list(hit)
    while deep.op in ('store', 'win', 'fill'):
        if deep.op == 'store':
            more.append(S.eq(S.add(b, deep.args[1]) if use_abs else deep.args[1], ax))
        else:
            more.append(in_range(deep.args[1], deep.args[2]))
        deep = deep.args[0]
    if deep is not arr:
        ways.insert(0, (deep, more))
    for arr, hit in ways:
        if m.decide(st, S.and_(S.ult(j, const(64, n)), S.or_(*hit))):
            return [S.select(arr, S.add(off, const(64, i))) for i in range(n)]
    return None


def store_bytes(m, st, addr, lanes, rip, conds=None):
    off = stack_offset(st, addr) if st.cmem is not None else None
    if off is not None:
        for i, b in enumerate(lanes):
            if conds is None or conds[i] is S.TRUE:
                st.stack[off + i] = b
            elif conds[i] is not S.FALSE:
                raise Fault('a masked store to the stack with an unknown mask')
        return
    if st.cmem is not None:
        base, buf = st.cmem
        for i, b in enumerate(lanes):
            c = S.TRUE if conds is None else conds[i]
            if c is S.FALSE:
                continue
            a = S.add(addr, const(64, i))
            if c is not S.TRUE or not S.is_const(b) or not S.is_const(a):
                raise Fault('a store of an unknown byte or mask or address at %#x' % rip)
            if not base <= a.val < base + len(buf):
                raise Fault('store at %#x from %#x' % (a.val, rip))
            buf[a.val - base] = b.val
        return
    if on_stack(st, addr):
        last = S.sub(S.add(addr, const(64, len(lanes) - 1)), RSP0)
        st.requires.append((S.sle(const(64, 0), last), 'a store to the stack at or past the return address', rip))
        for i, b in enumerate(lanes):
            a = S.add(addr, const(64, i))
            c = S.TRUE if conds is None else conds[i]
            if c is not S.FALSE:
                write_byte(st, a, b if c is S.TRUE else S.ite(c, b, byte(st, a)))
        return
    if conds is None:
        st.stores.append((addr, len(lanes), rip, S.TRUE, list(lanes)))
        for i, b in enumerate(lanes):
            write_byte(st, S.add(addr, const(64, i)), b)
        return
    for i, (b, c) in enumerate(zip(lanes, conds)):
        if c is S.FALSE:
            continue
        a = S.add(addr, const(64, i))
        st.stores.append((a, 1, rip, c, [b]))
        write_byte(st, a, S.ite(c, b, byte(st, a)))


def copy_bytes(m, st, dst, src, count, rip):
    if st.cmem is not None:
        base, buf = st.cmem
        if not all(S.is_const(x) for x in (dst, src, count)):
            raise Fault('rep movs with unknown operands at %#x' % rip)
        for i in range(count.val):
            s, d = src.val + i, dst.val + i
            if not (base <= s < base + len(buf) and base <= d < base + len(buf)):
                raise Fault('rep movs out of the pages at %#x' % rip)
            buf[d - base] = buf[s - base]
        return
    rd, rs = region_of(st, dst), region_of(st, src)
    if rd is None or rs is None:
        if getattr(st, 'global_mem', False) and S.is_const(count) and count.val <= 4096:
            if count.val:
                st.requires.append((S.and_(S.ult(src, dst), S.ult(dst, S.add(src, count))), 'rep movs with its destination inside its source', rip))
                lanes = load(m, st, src, count.val, rip)
                store_bytes(m, st, dst, lanes, rip)
            return
        raise Unsupported('rep movs outside the regions at %#x' % rip)
    if rd[0] == rs[0]:
        st.requires.append((S.and_(S.not_(S.is_zero(count)), S.ult(src, dst), S.ult(dst, S.add(src, count))), 'rep movs with its destination inside its source', rip))
    (kd, dlo), (ks, slo) = rd, rs
    old, srcarr = st.regions[kd][1], st.regions[ks][1]
    st.loads.append((src, count, rip, S.TRUE))
    st.stores.append((dst, count, rip, S.TRUE, ('movs', src, srcarr, slo)))
    x = var('xm%d' % len(st.stores), 64)
    body = S.ite(S.and_(S.ule(dlo, x), S.ult(x, S.add(dlo, count))), S.select(srcarr, S.add(S.sub(x, dlo), slo)), S.select(old, x))
    st.regions[kd] = (st.regions[kd][0], S.lam(x, body))


def fill_bytes(m, st, addr, count, v, rip):
    if st.cmem is not None:
        base, buf = st.cmem
        if not (S.is_const(addr) and S.is_const(count) and S.is_const(v)) or not base <= addr.val <= addr.val + count.val <= base + len(buf):
            raise Fault('rep stos out of the pages or unknown at %#x' % rip)
        buf[addr.val - base:addr.val - base + count.val] = bytes([v.val]) * count.val
        return
    st.stores.append((addr, count, rip, S.TRUE, [v]))
    r = region_of(st, addr)
    if r is None:
        raise Unsupported('rep stos outside a region at %#x' % rip)
    k, off = r
    st.regions[k] = (st.regions[k][0], S.fill(st.regions[k][1], off, S.add(off, count), v))


def mem_addr(st, j, mem):
    if mem['rip_rel']:
        return const(64, j['offset'] + j['len'] + mem['disp'])
    a = const(64, mem['disp'])
    if mem['base'] not in (None, 'none'):
        a = S.add(read_reg(st, mem['base']), a)
    if mem['index'] not in (None, 'none'):
        a = S.add(a, S.mul(read_reg(st, mem['index']), const(64, mem['scale'])))
    return a


def opw(o):
    if o['kind'] == 'Memory':
        return o['mem']['size'] * 8
    return o['size']


def op_value(m, st, j, o, w):
    if o['kind'] == 'Register':
        return read_reg(st, o['reg'])
    if o['kind'] == 'Immediate':
        v = const(o['size'], o['imm'])
        return S.sext(v, w) if o.get('signed') else S.zext(v, w)
    if o['kind'] == 'Memory':
        return to_bv(load(m, st, mem_addr(st, j, o['mem']), w // 8, j['offset']))
    raise Unsupported(o['kind'])


def op_store(m, st, j, o, v):
    if o['kind'] == 'Register':
        write_reg(st, o['reg'], v)
    elif o['kind'] == 'Memory':
        store_bytes(m, st, mem_addr(st, j, o['mem']), [S.extract(v, 8 * i + 7, 8 * i) for i in range(v.w // 8)], j['offset'])
    else:
        raise Unsupported(o['kind'])


def vec_operand(m, st, j, o, nbytes, aligned=False, conds=None):
    if o['kind'] == 'Register':
        if o['reg'] in GPR:
            raise Unsupported('gpr as vector')
        return read_vec(st, o['reg'])[:nbytes]
    addr = mem_addr(st, j, o['mem'])
    if aligned:
        st.aligned.append((addr, nbytes, j['offset']))
    return load(m, st, addr, nbytes, j['offset'], conds)


def flags_logic(st, r):
    st.flags = {'CF': S.FALSE, 'OF': S.FALSE, 'ZF': S.is_zero(r), 'SF': S.msb(r), 'PF': None}


def flags_add(st, a, b, r):
    st.flags = {'CF': S.ult(r, a), 'ZF': S.is_zero(r), 'SF': S.msb(r), 'OF': S.and_(S.eq(S.msb(a), S.msb(b)), S.not_(S.eq(S.msb(r), S.msb(a)))),
                'PF': None}


def flags_sub(st, a, b, r):
    st.flags = {'CF': S.ult(a, b), 'ZF': S.eq(a, b), 'SF': S.msb(r), 'OF': S.and_(S.not_(S.eq(S.msb(a), S.msb(b))), S.not_(S.eq(S.msb(r), S.msb(a)))),
                'PF': None}


def flag(st, name):
    f = st.flags.get(name)
    if f is None:
        raise Unsupported('flag %s undefined here' % name)
    return f


def _unsigned_cmp(st):
    cf, zf = flag(st, 'CF'), flag(st, 'ZF')
    if cf.op == 'ult' and zf.op == 'eq' and (
        (cf.args[0] is zf.args[0] and cf.args[1] is zf.args[1])
        or (cf.args[0] is zf.args[1] and cf.args[1] is zf.args[0])
    ):
        return cf.args
    return None


def condition(st, cc):
    f = lambda n: flag(st, n)
    if cc == 'be':
        ab = _unsigned_cmp(st)
        return S.ule(*ab) if ab is not None else S.or_(f('CF'), f('ZF'))
    if cc == 'a':
        ab = _unsigned_cmp(st)
        return S.ult(ab[1], ab[0]) if ab is not None else S.and_(S.not_(f('CF')), S.not_(f('ZF')))
    return {
        'o': lambda: f('OF'), 'no': lambda: S.not_(f('OF')), 'b': lambda: f('CF'), 'ae': lambda: S.not_(f('CF')), 'e': lambda: f('ZF'),
        'ne': lambda: S.not_(f('ZF')),
        's': lambda: f('SF'), 'ns': lambda: S.not_(f('SF')), 'l': lambda: S.not_(S.eq(S.bit(f('SF')), S.bit(f('OF')))),
        'ge': lambda: S.eq(S.bit(f('SF')), S.bit(f('OF'))),
        'le': lambda: S.or_(f('ZF'), S.not_(S.eq(S.bit(f('SF')), S.bit(f('OF'))))),
        'g': lambda: S.and_(S.not_(f('ZF')), S.eq(S.bit(f('SF')), S.bit(f('OF')))),
    }[cc]()


def tzcnt(x):
    r = const(x.w, x.w)
    for i in reversed(range(x.w)):
        r = S.ite(S.eq(S.extract(x, i, i), const(1, 1)), const(x.w, i), r)
    return r


CC = set(x86.CC)
MASK_BYTES = {
    'vmovdqu8': 1, 'vmovdqu16': 2, 'vmovdqu32': 4, 'vmovdqu64': 8, 'vmovdqa32': 4, 'vmovdqa64': 8,
    'vpcmpb': 1, 'vpcmpub': 1, 'vpcmpeqb': 1, 'vptestnmb': 1, 'vptestmb': 1,
}


def consecutive(lanes):
    x = lanes[0]
    if x.op != 'select':
        return None
    arr, off = x.args
    for c, y in enumerate(lanes[1:], 1):
        if y.op != 'select' or y.args[0] is not arr or S.sub(y.args[1], off) is not const(64, c):
            return None
    return arr, off


def shuffle_index(x):
    if x.op == 'or':
        for a, m in (x.args, x.args[::-1]):
            if m.op == 'ite' and m.args[1] is const(8, 0xff) and m.args[2] is const(8, 0) and m.args[0].op == 'slt' and \
                    m.args[0].args[0] is const(8, 15) and m.args[0].args[1] is a:
                return S.ult(const(8, 15), a), a
    return S.msb(x), S.band(x, const(8, 15))


def low_of(t):
    if t.op == 'and' and S.is_const(t.args[1]):
        m = t.args[1].val
        j = m.bit_length()
        if j and m == S.mask(j):
            y = t.args[0]
            while y.op == 'extract' and y.args[2] == 0 and y.args[1] + 1 >= j:
                y = y.args[0]
            return y, j
    if t.op == 'extract' and t.args[2] == 0:
        r = low_of(t.args[0])
        if r is not None and r[1] <= t.w:
            return r
    return None


def index64(k):
    f, c = S.linear(k)
    if len(f) == 1:
        (x, v), = f.items()
        r = low_of(x)
        if v == 1 and r is not None and r[1] <= 4 and c + S.mask(r[1]) <= S.mask(k.w):
            p, n = r
            p64 = p if p.w == 64 else S.zext(p, 64) if p.w < 64 else S.extract(p, 63, 0)
            return S.add(S.band(p64, const(64, S.mask(n))), const(64, c))
    return S.zext(k, 64)


def merge_masks(t):
    f, c = S.linear(t)
    groups = {}
    for x, v in f.items():
        if x.op == 'and' and S.is_const(x.args[1]):
            groups.setdefault((x.args[0].id, v), []).append(x)
    f, changed = dict(f), False
    for (_, v), xs in groups.items():
        masks = [x.args[1].val for x in xs]
        if len(xs) < 2 or any(masks[i] & masks[j] for i in range(len(xs)) for j in range(i)):
            continue
        union = 0
        for m in masks:
            union |= m
        p = xs[0].args[0]
        for x in xs:
            del f[x]
        y = p if union == S.mask(t.w) else S.band(p, const(t.w, union))
        f[y] = (f.get(y, 0) + v) & S.mask(t.w)
        if not f[y]:
            del f[y]
        changed = True
    return S.from_linear(t.w, f, c) if changed else t


def zero_or(t):
    if t.op == 'ite' and t.args[1] is const(t.w, 0):
        return t.args[0], t.args[2]
    return S.FALSE, t


def lane_conds(st, j, n):
    k = j.get('op_mask')
    if k in (None, 'none'):
        return None
    km = read_reg(st, k)
    width = MASK_BYTES[j['mnemonic']]
    active = [S.eq(S.extract(km, i, i), const(1, 1)) for i in range(n // width)]
    return [c for c in active for _ in range(width)]


def backward_targets(image, entry):
    spans = sorted((a, a + image.sizes.get(n, 0)) for n, a in image.symbols.items() if image.sizes.get(n))
    def inside(a):
        lo = max((s for s in spans if s[0] <= a), default=None)
        return lo if lo is not None and a < lo[1] else None
    out, seen, todo = set(), set(), [entry]
    while todo:
        a = todo.pop()
        while a not in seen:
            seen.add(a)
            j = image.decode(a)
            if j['mnemonic'] == 'int3':
                break
            t = j.get('branch_target')
            if t is not None:
                todo.append(t)
                f = inside(a)
                if t <= a and f is not None and f[0] <= t:
                    out.add(t)
            if j['mnemonic'] in ('ret', 'jmp'):
                break
            a += j['len']
    return out


def branch_targets(image):
    out = set()
    t = image.text
    for name, start in image.symbols.items():
        size = image.sizes.get(name, 0)
        if not (t.addr <= start < t.addr + t.size) or not size:
            continue
        a = start
        while a < start + size:
            try:
                j = image.decode(a)
            except Exception:
                a += 1
                continue
            if j.get('branch_target') is not None:
                out.add(j['branch_target'])
            a += j['len']
    return out


class Machine:
    def __init__(self, image, bmi=True):
        self.image = image
        self.bmi = bmi
        self.fresh_n = 0
        self.decide = None
        self.cpuid_hook = None
        self.xgetbv_hook = None
        self.rdpid_hook = None

    def step(self, st):
        j = self.image.decode(st.rip)
        st.steps += 1
        mn = j['mnemonic']
        ops = j['ops']
        nxt = j['offset'] + j['len']
        if j.get('op_mask') not in (None, 'none') and mn not in MASK_BYTES:
            raise Unsupported('%s with a mask at %#x' % (mn, st.rip))
        if mn.startswith('nop') or mn in ('endbr64', 'sfence', 'prefetch', 'prefetchnta', 'prefetcht0', 'prefetcht1', 'prefetcht2'):
            st.rip = nxt
            return [(st, S.TRUE)]
        if mn == 'ret':
            target = pop64(st)
            if S.is_const(target) and target.val == RET_MARK:
                st.done = True
                return [(st, S.TRUE)]
            if not S.is_const(target) and self.decide is not None:
                guess = slot_guess(st, S.sub(st.gpr['rsp'], const(64, 8)))
                if guess is not None and self.decide(st, S.not_(S.eq(target, guess))):
                    target = guess
            if not S.is_const(target):
                raise Unsupported('ret to a computed address')
            if target.val == RET_MARK:
                st.done = True
                return [(st, S.TRUE)]
            st.rip = target.val
            return [(st, S.TRUE)]
        if mn == 'jmp':
            o = ops[0]
            if o['kind'] == 'NearBranch':
                st.rip = j['branch_target']
                return [(st, S.TRUE)]
            t = op_value(self, st, j, o, 64)
            if not S.is_const(t):
                raise Unsupported('indirect jump to a computed address at %#x' % st.rip)
            st.rip = t.val
            return [(st, S.TRUE)]
        if mn == 'call':
            o = ops[0]
            target = j['branch_target'] if o['kind'] == 'NearBranch' else None
            if target is None:
                t = op_value(self, st, j, o, 64)
                if not S.is_const(t):
                    raise Unsupported('indirect call to a computed address')
                target = t.val
            push64(st, const(64, nxt))
            st.rip = target
            return [(st, S.TRUE)]
        if mn.startswith('j') and mn[1:] in CC:
            c = condition(st, mn[1:])
            taken, fall = st, st.copy()
            taken.rip, fall.rip = j['branch_target'], nxt
            return [(taken, c), (fall, S.not_(c))]
        f = getattr(self, 'i_' + mn, None)
        if f is None:
            raise Unsupported('%s (%s) at %#x' % (mn, j['gas'], st.rip))
        f(st, j, ops)
        st.rip = nxt
        return [(st, S.TRUE)]

    def i_mov(self, st, j, ops):
        w = ops[0]['size'] if ops[0]['kind'] == 'Register' else ops[0]['mem']['size'] * 8
        op_store(self, st, j, ops[0], op_value(self, st, j, ops[1], w))

    def i_inc(self, st, j, ops):
        w = opw(ops[0])
        a = op_value(self, st, j, ops[0], w)
        r = S.add(a, const(w, 1))
        cf = st.flags.get('CF')
        flags_add(st, a, const(w, 1), r)
        st.flags['CF'] = cf
        op_store(self, st, j, ops[0], r)

    def i_dec(self, st, j, ops):
        w = opw(ops[0])
        a = op_value(self, st, j, ops[0], w)
        r = S.sub(a, const(w, 1))
        cf = st.flags.get('CF')
        flags_sub(st, a, const(w, 1), r)
        st.flags['CF'] = cf
        op_store(self, st, j, ops[0], r)

    def i_bzhi(self, st, j, ops):
        w = opw(ops[0])
        x = op_value(self, st, j, ops[1], w)
        idx = S.zext(S.extract(op_value(self, st, j, ops[2], w), 7, 0), w)
        big = S.ule(const(w, w), idx)
        r = S.ite(big, x, S.band(x, S.sub(S.shl(const(w, 1), idx), const(w, 1))))
        st.flags = {'ZF': S.is_zero(r), 'SF': S.msb(r), 'CF': S.ult(const(w, w - 1), idx), 'OF': S.FALSE, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def _bt(self, st, j, ops, fn):
        if ops[0]['kind'] != 'Register':
            raise Unsupported('%s on memory at %#x' % (j['mnemonic'], st.rip))
        w = opw(ops[0])
        x = op_value(self, st, j, ops[0], w)
        idx = S.band(op_value(self, st, j, ops[1], w) if ops[1]['kind'] != 'Immediate' else const(w, ops[1]['imm']), const(w, w - 1))
        bit = S.shl(const(w, 1), idx)
        st.flags = dict(st.flags, CF=S.not_(S.is_zero(S.band(x, bit))))
        if fn is not None:
            write_reg(st, ops[0]['reg'], fn(x, bit))

    def i_bt(self, st, j, ops):
        self._bt(st, j, ops, None)

    def i_bts(self, st, j, ops):
        self._bt(st, j, ops, S.bor)

    def i_btr(self, st, j, ops):
        self._bt(st, j, ops, lambda x, b: S.band(x, S.bnot(b)))

    def i_btc(self, st, j, ops):
        self._bt(st, j, ops, S.bxor)

    def i_push(self, st, j, ops):
        push64(st, op_value(self, st, j, ops[0], 64))

    def i_pop(self, st, j, ops):
        write_reg(st, ops[0]['reg'], pop64(st))

    def i_andn(self, st, j, ops):
        w = opw(ops[0])
        r = S.band(S.bnot(op_value(self, st, j, ops[1], w)), op_value(self, st, j, ops[2], w))
        st.flags = {'ZF': S.is_zero(r), 'SF': S.msb(r), 'CF': S.FALSE, 'OF': S.FALSE, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def _bls(self, st, j, ops, fn, cf):
        w = opw(ops[0])
        x = op_value(self, st, j, ops[1], w)
        r = fn(x, S.sub(x, const(w, 1)))
        st.flags = {'ZF': S.is_zero(r), 'SF': S.msb(r), 'CF': cf(x), 'OF': S.FALSE, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def i_blsr(self, st, j, ops):
        self._bls(st, j, ops, S.band, S.is_zero)

    def i_blsmsk(self, st, j, ops):
        self._bls(st, j, ops, S.bxor, S.is_zero)

    def i_blsi(self, st, j, ops):
        self._bls(st, j, ops, lambda x, xm1: S.band(x, S.neg(x)), lambda x: S.not_(S.is_zero(x)))

    def _movs(self, st, j, ops, elem=1):
        if j.get('rep') != 'rep':
            raise Unsupported('%s without rep at %#x' % (j['mnemonic'], st.rip))
        rdi, rsi, rcx = st.gpr['rdi'], st.gpr['rsi'], st.gpr['rcx']
        nbytes = rcx if elem == 1 else S.mul(rcx, const(64, elem))
        copy_bytes(self, st, rdi, rsi, nbytes, st.rip)
        st.gpr['rdi'] = S.add(rdi, nbytes)
        st.gpr['rsi'] = S.add(rsi, nbytes)
        st.gpr['rcx'] = const(64, 0)

    def i_movsq(self, st, j, ops):
        self._movs(st, j, ops, 8)

    def i_stosb(self, st, j, ops):
        if j.get('rep') != 'rep':
            raise Unsupported('stosb without rep at %#x' % st.rip)
        rdi, rcx = st.gpr['rdi'], st.gpr['rcx']
        fill_bytes(self, st, rdi, rcx, S.extract(st.gpr['rax'], 7, 0), st.rip)
        st.gpr['rdi'] = S.add(rdi, rcx)
        st.gpr['rcx'] = const(64, 0)

    def i_neg(self, st, j, ops):
        w = opw(ops[0])
        a = op_value(self, st, j, ops[0], w)
        r = S.neg(a)
        st.flags = {'CF': S.not_(S.is_zero(a)), 'ZF': S.is_zero(r), 'SF': S.msb(r), 'OF': S.eq(a, const(w, 1 << (w - 1))), 'PF': None}
        op_store(self, st, j, ops[0], r)

    def i_not(self, st, j, ops):
        w = opw(ops[0])
        op_store(self, st, j, ops[0], S.bnot(op_value(self, st, j, ops[0], w)))

    def _cmov(self, st, j, ops, cc):
        w = opw(ops[0])
        src = op_value(self, st, j, ops[1], w)
        old = read_reg(st, ops[0]['reg'])
        write_reg(st, ops[0]['reg'], S.ite(condition(st, cc), src, old))

    def i_movzx(self, st, j, ops):
        w = opw(ops[0])
        src = op_value(self, st, j, ops[1], opw(ops[1]))
        write_reg(st, ops[0]['reg'], S.zext(src, w))

    def i_movsx(self, st, j, ops):
        w = opw(ops[0])
        write_reg(st, ops[0]['reg'], S.sext(op_value(self, st, j, ops[1], opw(ops[1])), w))

    i_movabs = i_mov
    i_movsxd = i_movslq = i_movsx
    i_movzb = i_movzw = i_movzbl = i_movzwl = i_movzx
    i_movsw = i_movsx

    def i_movsb(self, st, j, ops):
        (self.i_movsx if ops else self._movs)(st, j, ops)

    def _alu(self, st, j, ops, fn, flags, store=True):
        w = opw(ops[0])
        a = op_value(self, st, j, ops[0], w)
        b = op_value(self, st, j, ops[1], w)
        r = fn(a, b)
        flags(st, a, b, r)
        if store:
            op_store(self, st, j, ops[0], r)

    def i_add(self, st, j, ops):
        self._alu(st, j, ops, S.add, flags_add)

    def i_sub(self, st, j, ops):
        self._alu(st, j, ops, S.sub, flags_sub)

    def i_cmp(self, st, j, ops):
        self._alu(st, j, ops, S.sub, flags_sub, store=False)

    def i_and(self, st, j, ops):
        self._alu(st, j, ops, S.band, lambda st, a, b, r: flags_logic(st, r))

    def i_or(self, st, j, ops):
        self._alu(st, j, ops, S.bor, lambda st, a, b, r: flags_logic(st, r))

    def i_xor(self, st, j, ops):
        self._alu(st, j, ops, S.bxor, lambda st, a, b, r: flags_logic(st, r))

    def i_test(self, st, j, ops):
        self._alu(st, j, ops, S.band, lambda st, a, b, r: flags_logic(st, r), store=False)

    def i_imul(self, st, j, ops):
        if len(ops) not in (2, 3):
            raise Unsupported('1-operand imul at %#x' % st.rip)
        w = opw(ops[0])
        a = op_value(self, st, j, ops[0 if len(ops) == 2 else 1], w)
        b = op_value(self, st, j, ops[1 if len(ops) == 2 else 2], w)
        prod = S.mul(S.sext(a, 2 * w), S.sext(b, 2 * w))
        r = S.extract(prod, w - 1, 0)
        ov = S.not_(S.eq(prod, S.sext(r, 2 * w)))
        st.flags = {'CF': ov, 'OF': ov, 'ZF': None, 'SF': None, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def i_div(self, st, j, ops):
        w = opw(ops[0])
        if w not in (32, 64):
            raise Unsupported('%d-bit div at %#x' % (w, st.rip))
        d = op_value(self, st, j, ops[0], w)
        hi = read_reg(st, 'edx' if w == 32 else 'rdx')
        lo = read_reg(st, 'eax' if w == 32 else 'rax')
        st.requires.append((S.is_zero(d), 'division by zero', st.rip))
        st.requires.append((S.ule(d, hi), 'division quotient overflow', st.rip))
        if hi is const(w, 0):
            q, r = S.udiv(lo, d), S.urem(lo, d)
        else:
            num, den = S.concat(hi, lo), S.zext(d, 2 * w)
            q = S.extract(S.udiv(num, den), w - 1, 0)
            r = S.extract(S.urem(num, den), w - 1, 0)
        write_reg(st, 'eax' if w == 32 else 'rax', q)
        write_reg(st, 'edx' if w == 32 else 'rdx', r)
        st.flags = {'CF': None, 'OF': None, 'SF': None, 'ZF': None, 'PF': None}

    def i_cpuid(self, st, j, ops):
        if self.cpuid_hook is None:
            raise Unsupported('cpuid at %#x' % st.rip)
        self.cpuid_hook(st, j)

    def i_xgetbv(self, st, j, ops):
        if self.xgetbv_hook is None:
            raise Unsupported('xgetbv at %#x' % st.rip)
        self.xgetbv_hook(st, j)

    def i_rdpid(self, st, j, ops):
        if self.rdpid_hook is None:
            raise Unsupported('rdpid at %#x' % st.rip)
        write_reg(st, ops[0]['reg'], self.rdpid_hook(st, j))

    def i_lea(self, st, j, ops):
        a = mem_addr(st, j, ops[1]['mem'])
        w = opw(ops[0])
        write_reg(st, ops[0]['reg'], S.extract(a, w - 1, 0))

    def i_tzcnt(self, st, j, ops):
        if not self.bmi:
            return self.i_bsf(st, j, ops)
        w = opw(ops[0])
        x = op_value(self, st, j, ops[1], w)
        r = tzcnt(x)
        st.flags = {'CF': S.is_zero(x), 'ZF': S.is_zero(r), 'SF': None, 'OF': None, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def i_bsf(self, st, j, ops):
        w = opw(ops[0])
        x = op_value(self, st, j, ops[1], w)
        self.fresh_n += 1
        r = S.ite(S.is_zero(x), var('%sbsf%d' % (st.fresh, self.fresh_n), w), tzcnt(x))
        st.flags = {'ZF': S.is_zero(x), 'CF': None, 'SF': None, 'OF': None, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def i_bsr(self, st, j, ops):
        w = opw(ops[0])
        x = op_value(self, st, j, ops[1], w)
        self.fresh_n += 1
        r = var('%sbsr%d' % (st.fresh, self.fresh_n), w)
        for i in range(w):
            r = S.ite(S.is_zero(S.extract(x, i, i)), r, S.const(w, i))
        st.flags = {'ZF': S.is_zero(x), 'CF': None, 'SF': None, 'OF': None, 'PF': None}
        write_reg(st, ops[0]['reg'], r)

    def _shift(self, st, j, ops, fn, out_bit):
        w = opw(ops[0])
        a = op_value(self, st, j, ops[0], w)
        cnt = ops[1] if len(ops) > 1 else {'kind': 'Immediate', 'imm': 1, 'size': 8}
        if cnt['kind'] == 'Immediate':
            n = cnt['imm'] & (63 if w == 64 else 31)
            if n == 0:
                return
            r = fn(a, const(w, n))
            cf = S.eq(S.extract(a, out_bit(w, n), out_bit(w, n)), const(1, 1))
            st.flags = {'CF': cf, 'ZF': S.is_zero(r), 'SF': S.msb(r), 'OF': None, 'PF': None}
        else:
            n = S.band(S.zext(read_reg(st, cnt['reg']), w), const(w, 63 if w == 64 else 31))
            r = fn(a, n)
            st.flags = {'CF': None, 'ZF': None, 'SF': None, 'OF': None, 'PF': None}
        op_store(self, st, j, ops[0], r)

    def i_shr(self, st, j, ops):
        self._shift(st, j, ops, S.lshr, lambda w, n: n - 1)

    def i_shl(self, st, j, ops):
        self._shift(st, j, ops, S.shl, lambda w, n: w - n)

    def i_sar(self, st, j, ops):
        self._shift(st, j, ops, S.ashr, lambda w, n: n - 1)

    def _shiftx(self, st, j, ops, fn):
        w = opw(ops[0])
        x = op_value(self, st, j, ops[1], w)
        n = S.band(op_value(self, st, j, ops[2], w), const(w, w - 1))
        write_reg(st, ops[0]['reg'], fn(x, n))

    def i_shrx(self, st, j, ops):
        self._shiftx(st, j, ops, S.lshr)

    def i_shlx(self, st, j, ops):
        self._shiftx(st, j, ops, S.shl)

    def i_sarx(self, st, j, ops):
        self._shiftx(st, j, ops, S.ashr)

    def _kmov(self, st, j, ops, width):
        d, s = ops
        if s['kind'] == 'Register' and s['reg'].startswith('k') and s['reg'][1:].isdigit():
            v = S.extract(read_reg(st, s['reg']), width - 1, 0)
        else:
            v = S.extract(op_value(self, st, j, s, opw(s)), width - 1, 0)
        if d['kind'] == 'Register' and d['reg'] in GPR:
            write_reg(st, d['reg'], S.zext(v, d['size']))
        elif d['kind'] == 'Register':
            write_k(st, d['reg'], v, width)
        else:
            op_store(self, st, j, d, v)

    def i_kmovq(self, st, j, ops):
        self._kmov(st, j, ops, 64)

    def i_kmovd(self, st, j, ops):
        self._kmov(st, j, ops, 32)

    def i_kmovw(self, st, j, ops):
        self._kmov(st, j, ops, 16)

    def i_kmovb(self, st, j, ops):
        self._kmov(st, j, ops, 8)

    def _kortest(self, st, j, ops, width):
        r = S.extract(S.bor(read_reg(st, ops[0]['reg']), read_reg(st, ops[1]['reg'])), width - 1, 0)
        st.flags = {'ZF': S.is_zero(r), 'CF': S.eq(r, const(width, -1)), 'SF': S.FALSE, 'OF': S.FALSE, 'PF': S.FALSE}

    def i_kortestq(self, st, j, ops):
        self._kortest(st, j, ops, 64)

    def i_kortestd(self, st, j, ops):
        self._kortest(st, j, ops, 32)

    def i_kortestw(self, st, j, ops):
        self._kortest(st, j, ops, 16)

    def _kbin(self, st, ops, fn, width):
        d, a, b = ops
        v = fn(S.extract(read_reg(st, a['reg']), width - 1, 0), S.extract(read_reg(st, b['reg']), width - 1, 0))
        write_reg(st, d['reg'], S.zext(v, 64))

    def i_korq(self, st, j, ops):
        self._kbin(st, ops, S.bor, 64)

    def i_kord(self, st, j, ops):
        self._kbin(st, ops, S.bor, 32)

    def i_korw(self, st, j, ops):
        self._kbin(st, ops, S.bor, 16)

    def i_kandq(self, st, j, ops):
        self._kbin(st, ops, S.band, 64)

    def i_kandd(self, st, j, ops):
        self._kbin(st, ops, S.band, 32)

    def i_kandw(self, st, j, ops):
        self._kbin(st, ops, S.band, 16)

    def i_kxorq(self, st, j, ops):
        self._kbin(st, ops, S.bxor, 64)

    def i_kxord(self, st, j, ops):
        self._kbin(st, ops, S.bxor, 32)

    def i_kxorw(self, st, j, ops):
        self._kbin(st, ops, S.bxor, 16)

    def _knot(self, st, ops, width):
        d, s = ops
        v = S.bnot(S.extract(read_reg(st, s['reg']), width - 1, 0))
        write_reg(st, d['reg'], S.zext(v, 64))

    def i_knotq(self, st, j, ops):
        self._knot(st, ops, 64)

    def i_knotd(self, st, j, ops):
        self._knot(st, ops, 32)

    def i_knotw(self, st, j, ops):
        self._knot(st, ops, 16)

    def _width(self, ops):
        for o in ops:
            if o['kind'] == 'Register' and vec_index(o['reg']):
                return vec_index(o['reg'])[1]
        raise Unsupported('no vector operand')

    def _vmov(self, st, j, ops, aligned):
        d, s = ops
        n = self._width(ops)
        legacy = j.get('encoding') == 'Legacy'
        conds = lane_conds(st, j, n)
        if d['kind'] == 'Register':
            src = vec_operand(self, st, j, s, n, aligned, conds)
            if conds is None:
                write_vec(st, d['reg'], src, legacy)
                return
            old = read_vec(st, d['reg'])[:n]
            zero = const(8, 0)
            write_vec(st, d['reg'], [S.ite(c, x, zero if j.get('zeroing') else o) for c, x, o in zip(conds, src, old)])
        else:
            lanes = read_vec(st, s['reg'])[:n]
            addr = mem_addr(st, j, d['mem'])
            if aligned:
                st.aligned.append((addr, n, j['offset']))
            store_bytes(self, st, addr, lanes, j['offset'], conds)

    def i_vmovdqu64(self, st, j, ops):
        self._vmov(st, j, ops, False)

    i_vmovdqu32 = i_vmovdqu8 = i_vmovdqu16 = i_vmovdqu = i_vmovups = i_movdqu = i_movups = i_vmovdqu64

    def i_vmovdqa64(self, st, j, ops):
        self._vmov(st, j, ops, True)

    i_vmovdqa32 = i_vmovdqa = i_vmovaps = i_movdqa = i_movaps = i_vmovdqa64

    def i_vmovntdq(self, st, j, ops):
        self._vmov(st, j, ops, True)

    i_movntdq = i_vmovntdq

    def _vtestnm(self, st, j, ops, want_zero):
        def test(x, y):
            zero = S.is_zero(S.band(x, y))
            return zero if want_zero else S.not_(zero)
        self._vpcmp_k(st, j, ops, test)

    def _vpcmp_k(self, st, j, ops, pred):
        n = self._width(ops)
        conds = lane_conds(st, j, n)
        a = vec_operand(self, st, j, ops[1], n)
        b = vec_operand(self, st, j, ops[2], n, conds=conds)
        bs = [pred(x, y) for x, y in zip(a, b)]
        if conds is not None:
            bs = [S.and_(c, x) for c, x in zip(conds, bs)]
        write_k(st, ops[0]['reg'], bits(bs), n)

    def _vpcmp_pred(self, st, j, ops, signed):
        lt, le = (S.slt, S.sle) if signed else (S.ult, S.ule)
        p = ops[3]['imm'] & 7
        f = {0: S.eq, 1: lt, 2: le, 3: lambda x, y: S.FALSE, 4: lambda x, y: S.not_(S.eq(x, y)), 5: lambda x, y: S.not_(lt(x, y)),
             6: lambda x, y: S.not_(le(x, y)), 7: lambda x, y: S.TRUE}[p]
        self._vpcmp_k(st, j, ops[:3], f)

    def i_vpcmpb(self, st, j, ops):
        self._vpcmp_pred(st, j, ops, True)

    def i_vpcmpub(self, st, j, ops):
        self._vpcmp_pred(st, j, ops, False)

    def i_vptestnmb(self, st, j, ops):
        self._vtestnm(st, j, ops, True)

    def i_vptestmb(self, st, j, ops):
        self._vtestnm(st, j, ops, False)

    def _lanewise(self, st, j, ops, fn):
        n = self._width(ops)
        if len(ops) == 3:
            a = vec_operand(self, st, j, ops[1], n)
            b = vec_operand(self, st, j, ops[2], n)
            legacy = False
        else:
            a = vec_operand(self, st, j, ops[0], n)
            b = vec_operand(self, st, j, ops[1], n, aligned=True)
            legacy = True
        write_vec(st, ops[0]['reg'], [fn(x, y) for x, y in zip(a, b)], legacy)

    def i_vpminub(self, st, j, ops):
        self._lanewise(st, j, ops, lambda x, y: S.ite(S.ult(x, y), x, y))

    i_pminub = i_vpminub

    def i_movd(self, st, j, ops):
        d, s = ops
        if d['kind'] == 'Register' and vec_index(d['reg']):
            w = s['size'] if s['kind'] == 'Register' else 32 if j['mnemonic'].endswith('d') else 64
            v = op_value(self, st, j, s, w)
            n = vec_index(d['reg'])[1]
            lanes = [S.extract(v, 8 * i + 7, 8 * i) for i in range(w // 8)] + [const(8, 0)] * (16 - w // 8)
            if j.get('encoding') == 'Legacy':
                write_vec(st, 'xmm%d' % vec_index(d['reg'])[0], lanes, legacy=True)
            else:
                write_vec(st, 'xmm%d' % vec_index(d['reg'])[0], lanes)
        else:
            lanes = read_vec(st, s['reg'])
            w = d['size'] if d['kind'] == 'Register' else 32 if j['mnemonic'].endswith('d') else 64
            op_store(self, st, j, d, to_bv(lanes[:w // 8]))

    i_vmovd = i_movq = i_vmovq = i_movd

    def i_punpcklbw(self, st, j, ops):
        n = self._width(ops)
        legacy = len(ops) == 2
        a = vec_operand(self, st, j, ops[0 if legacy else 1], n)
        b = vec_operand(self, st, j, ops[1 if legacy else 2], n, aligned=legacy)
        out = []
        for lane in range(0, n, 16):
            for i in range(8):
                out += [a[lane + i], b[lane + i]]
        write_vec(st, ops[0]['reg'], out, legacy)

    i_vpunpcklbw = i_punpcklbw

    def i_pshuflw(self, st, j, ops):
        n = self._width(ops)
        legacy = j.get('encoding') == 'Legacy'
        src = vec_operand(self, st, j, ops[1], n, aligned=legacy)
        imm = ops[2]['imm']
        out = []
        for lane in range(0, n, 16):
            words = [src[lane + 2 * w:lane + 2 * w + 2] for w in range(8)]
            lo = [words[(imm >> (2 * k)) & 3] for k in range(4)]
            out += [b for w in lo + words[4:] for b in w]
        write_vec(st, ops[0]['reg'], out, legacy)

    def i_pshufd(self, st, j, ops):
        n = self._width(ops)
        legacy = j.get('encoding') == 'Legacy'
        src = vec_operand(self, st, j, ops[1], n, aligned=legacy)
        imm = ops[2]['imm']
        out = []
        for lane in range(0, n, 16):
            dw = [src[lane + 4 * w:lane + 4 * w + 4] for w in range(4)]
            out += [b for k in range(4) for b in dw[(imm >> (2 * k)) & 3]]
        write_vec(st, ops[0]['reg'], out, legacy)

    i_vpshufd = i_pshufd

    def i_vpbroadcastb(self, st, j, ops):
        n = self._width(ops[:1])
        s = ops[1]
        if s['kind'] == 'Register' and s['reg'] in GPR:
            b = S.extract(read_reg(st, s['reg']), 7, 0)
        elif s['kind'] == 'Register':
            b = read_vec(st, s['reg'])[0]
        else:
            b = load(self, st, mem_addr(st, j, s['mem']), 1, j['offset'])[0]
        write_vec(st, ops[0]['reg'], [b] * n)

    def i_paddb(self, st, j, ops):
        self._lanewise(st, j, ops, S.add)

    def i_psubb(self, st, j, ops):
        self._lanewise(st, j, ops, S.sub)

    def i_pcmpgtb(self, st, j, ops):
        self._lanewise(st, j, ops, lambda x, y: S.ite(S.slt(y, x), const(8, 0xff), const(8, 0)))

    i_vpaddb, i_vpsubb, i_vpcmpgtb = i_paddb, i_psubb, i_pcmpgtb

    def i_pblendvb(self, st, j, ops):
        n = self._width(ops)
        if len(ops) == 4:
            a, b, m, legacy = vec_operand(self, st, j, ops[1], n), vec_operand(self, st, j, ops[2], n), vec_operand(self, st, j, ops[3], n), False
        else:
            a, b, m, legacy = vec_operand(self, st, j, ops[0], n), vec_operand(self, st, j, ops[1], n, aligned=True), read_vec(st, 'xmm0'), True
        write_vec(st, ops[0]['reg'], [S.ite(S.msb(c), y, x) for x, y, c in zip(a, b, m)], legacy)

    i_vpblendvb = i_pblendvb

    def i_pshufb(self, st, j, ops):
        n = self._width(ops)
        legacy = len(ops) == 2
        a = vec_operand(self, st, j, ops[0 if legacy else 1], n)
        idx = vec_operand(self, st, j, ops[1 if legacy else 2], n, aligned=legacy)
        out = []
        for i, x in enumerate(idx):
            half = a[i // 16 * 16:i // 16 * 16 + 16]
            zero, k = shuffle_index(x)
            run = None if S.is_const(k) else consecutive(half)
            if run is not None:
                v = S.select(run[0], merge_masks(S.add(run[1], index64(k))))
            else:
                v = half[15]
                for c in range(14, -1, -1):
                    v = S.ite(S.eq(k, const(8, c)), half[c], v)
            out.append(S.ite(zero, const(8, 0), v))
        write_vec(st, ops[0]['reg'], out, legacy)

    i_vpshufb = i_pshufb

    def i_psrlw(self, st, j, ops):
        n = self._width(ops)
        legacy = len(ops) == 2
        a = vec_operand(self, st, j, ops[0 if legacy else 1], n)
        c = ops[-1]
        if c['kind'] != 'Immediate':
            raise Unsupported('psrlw by a register at %#x' % st.rip)
        out = []
        for i in range(0, n, 2):
            w = S.lshr(S.concat(a[i + 1], a[i]), const(16, min(c['imm'], 16))) if c['imm'] < 16 else const(16, 0)
            out += [S.extract(w, 7, 0), S.extract(w, 15, 8)]
        write_vec(st, ops[0]['reg'], out, legacy)

    i_vpsrlw = i_psrlw

    def i_vbroadcasti128(self, st, j, ops):
        x = vec_operand(self, st, j, ops[1], 16)
        write_vec(st, ops[0]['reg'], x + x)

    i_vbroadcasti32x4 = i_vbroadcasti128

    def i_vextracti128(self, st, j, ops):
        if ops[0]['kind'] != 'Register':
            raise Unsupported('vextracti128 to memory at %#x' % st.rip)
        x = read_vec(st, ops[1]['reg'])[:32]
        h = ops[2]['imm'] & 1
        write_vec(st, ops[0]['reg'], x[16 * h:16 * h + 16])

    def i_vinserti128(self, st, j, ops):
        a = list(read_vec(st, ops[1]['reg'])[:32])
        b = vec_operand(self, st, j, ops[2], 16)
        h = ops[3]['imm'] & 1
        a[16 * h:16 * h + 16] = b
        write_vec(st, ops[0]['reg'], a)

    def i_vinserti32x4(self, st, j, ops):
        n = self._width(ops[:1])
        a = list(read_vec(st, ops[1]['reg'])[:n])
        b = vec_operand(self, st, j, ops[2], 16)
        h = ops[3]['imm'] & ((n // 16) - 1)
        a[16 * h:16 * h + 16] = b
        write_vec(st, ops[0]['reg'], a)

    def _vpbroadcast(self, st, j, ops, e):
        n = self._width(ops[:1])
        s = ops[1]
        x = read_vec(st, s['reg'])[:e] if s['kind'] == 'Register' else load(self, st, mem_addr(st, j, s['mem']), e, j['offset'])
        write_vec(st, ops[0]['reg'], list(x) * (n // e))

    def i_vpbroadcastd(self, st, j, ops):
        self._vpbroadcast(st, j, ops, 4)

    def i_vpbroadcastq(self, st, j, ops):
        self._vpbroadcast(st, j, ops, 8)

    def i_vpinsrq(self, st, j, ops):
        a = list(read_vec(st, ops[1]['reg'])[:16])
        v = op_value(self, st, j, ops[2], 64)
        q = ops[3]['imm'] & 1
        a[8 * q:8 * q + 8] = [S.extract(v, 8 * i + 7, 8 * i) for i in range(8)]
        write_vec(st, ops[0]['reg'], a)

    def _pcmpistr(self, st, j, ops):
        imm = ops[2]['imm']
        if imm & 3 or imm >> 2 & 3:
            raise Unsupported('pcmpistr mode %#x at %#x' % (imm, st.rip))
        a = read_vec(st, ops[0]['reg'])[:16]
        b = vec_operand(self, st, j, ops[1], 16)
        nul_before = lambda xs, i: S.or_(*[S.is_zero(x) for x in xs[:i]])
        va = [S.not_(nul_before(a, i + 1)) for i in range(16)]
        gb = [zero_or(x) for x in b]
        zb = [S.or_(g, S.is_zero(y)) for g, y in gb]
        vb = [S.not_(S.or_(*zb[:i + 1])) for i in range(16)]
        r1 = [S.and_(vb[i], S.not_(g), S.or_(*[S.and_(va[k], S.eq(a[k], y)) for k in range(16)])) for i, (g, y) in enumerate(gb)]
        pol = imm >> 4 & 3
        r2 = [S.not_(x) for x in r1] if pol == 1 else [S.ite(vb[i], S.not_(r1[i]), r1[i]) for i in range(16)] if pol == 3 else r1
        st.flags = {'CF': S.or_(*r2), 'ZF': S.not_(vb[15]), 'SF': S.not_(va[15]), 'OF': r2[0], 'PF': S.FALSE}
        return r2, imm

    def i_pcmpistri(self, st, j, ops):
        r2, imm = self._pcmpistr(st, j, ops)
        order = range(15, -1, -1) if imm & 0x40 else range(16)
        idx = const(32, 16)
        for i in reversed(list(order)):
            idx = S.ite(r2[i], const(32, i), idx)
        write_reg(st, 'ecx', idx)

    def i_pcmpistrm(self, st, j, ops):
        r2, imm = self._pcmpistr(st, j, ops)
        if imm & 0x40:
            lanes = [S.ite(x, const(8, 0xff), const(8, 0)) for x in r2]
        else:
            m = bits(r2)
            lanes = [S.extract(m, 7, 0), S.extract(m, 15, 8)] + [const(8, 0)] * 14
        write_vec(st, 'xmm0', lanes, j.get('encoding') == 'Legacy')

    i_vpcmpistri, i_vpcmpistrm = i_pcmpistri, i_pcmpistrm

    def i_pcmpeqb(self, st, j, ops):
        self._lanewise(st, j, ops, lambda x, y: S.ite(S.eq(x, y), const(8, 0xff), const(8, 0)))

    def i_vpcmpeqb(self, st, j, ops):
        if ops[0]['kind'] == 'Register' and ops[0]['reg'].startswith('k'):
            self._vpcmp_k(st, j, ops, S.eq)
        else:
            self.i_pcmpeqb(st, j, ops)

    def _pcmpeq_wide(self, st, j, ops, e):
        if ops[0]['kind'] == 'Register' and ops[0]['reg'].startswith('k'):
            raise Unsupported('%s into a mask register' % j['mnemonic'])
        n = self._width(ops)
        legacy = len(ops) == 2
        a = vec_operand(self, st, j, ops[0] if legacy else ops[1], n)
        b = vec_operand(self, st, j, ops[1] if legacy else ops[2], n, aligned=legacy and j.get('encoding') == 'Legacy')
        out = []
        for g in range(0, n, e):
            c = S.and_(*[S.eq(x, y) for x, y in zip(a[g:g + e], b[g:g + e])])
            out += [S.ite(c, const(8, 0xff), const(8, 0))] * e
        write_vec(st, ops[0]['reg'], out, legacy)

    def i_pcmpeqw(self, st, j, ops):
        self._pcmpeq_wide(st, j, ops, 2)

    def i_pcmpeqd(self, st, j, ops):
        self._pcmpeq_wide(st, j, ops, 4)

    def i_pcmpeqq(self, st, j, ops):
        self._pcmpeq_wide(st, j, ops, 8)

    i_vpcmpeqw, i_vpcmpeqd, i_vpcmpeqq = i_pcmpeqw, i_pcmpeqd, i_pcmpeqq

    def i_vpternlogd(self, st, j, ops):
        if j.get('op_mask') not in (None, 'none'):
            raise Unsupported('vpternlog with a mask at %#x' % st.rip)
        n = self._width(ops)
        a = read_vec(st, ops[0]['reg'])[:n]
        b = vec_operand(self, st, j, ops[1], n)
        c = vec_operand(self, st, j, ops[2], n)
        imm = ops[3]['imm'] & 0xff
        out = []
        for x, y, z in zip(a, b, c):
            terms = []
            for i in range(8):
                if imm >> i & 1:
                    terms.append(S.band(S.band(x if i & 4 else S.bnot(x), y if i & 2 else S.bnot(y)), z if i & 1 else S.bnot(z)))
            r = const(8, 0)
            for tm in terms:
                r = S.bor(r, tm)
            out.append(r)
        write_vec(st, ops[0]['reg'], out)

    i_vpternlogq = i_vpternlogd

    def i_pxor(self, st, j, ops):
        self._lanewise(st, j, ops, S.bxor)

    i_vpxor = i_vpxord = i_vpxorq = i_xorps = i_vxorps = i_pxor

    def i_por(self, st, j, ops):
        self._lanewise(st, j, ops, S.bor)

    i_vpor = i_vpord = i_vporq = i_por

    def i_pand(self, st, j, ops):
        self._lanewise(st, j, ops, S.band)

    i_vpand = i_vpandd = i_vpandq = i_pand

    def i_pandn(self, st, j, ops):
        self._lanewise(st, j, ops, lambda x, y: S.band(S.bnot(x), y))

    i_vpandn = i_vpandnd = i_vpandnq = i_pandn

    def i_ptest(self, st, j, ops):
        n = self._width(ops)
        legacy = j.get('encoding') == 'Legacy'
        a = vec_operand(self, st, j, ops[0], n)
        b = vec_operand(self, st, j, ops[1], n, aligned=legacy)
        st.flags = {'ZF': S.and_(*[S.is_zero(S.band(x, y)) for x, y in zip(a, b)]),
                    'CF': S.and_(*[S.is_zero(S.band(S.bnot(x), y)) for x, y in zip(a, b)]),
                    'OF': S.FALSE, 'SF': S.FALSE, 'PF': S.FALSE}

    i_vptest = i_ptest

    def i_pmovmskb(self, st, j, ops):
        n = self._width(ops)
        lanes = vec_operand(self, st, j, ops[1], n)
        m = bits([S.msb(x) for x in lanes])
        write_reg(st, ops[0]['reg'], S.zext(m, ops[0]['size']) if m.w < ops[0]['size'] else S.extract(m, ops[0]['size'] - 1, 0))

    i_vpmovmskb = i_pmovmskb

    def i_vzeroupper(self, st, j, ops):
        for n in range(16):
            lanes = read_vec(st, 'zmm%d' % n)
            st.vec[n] = lanes[:16] + [const(8, 0)] * 48


for _cc in x86.CC:
    setattr(Machine, 'i_cmov' + _cc, (lambda cc: lambda self, st, j, ops: self._cmov(st, j, ops, cc))(_cc))
    setattr(Machine, 'i_set' + _cc, (lambda cc: lambda self, st, j, ops: op_store(self, st, j, ops[0], S.zext(S.bit(condition(st, cc)), 8)))(_cc))
