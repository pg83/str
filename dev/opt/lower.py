from . import ctype as C
from .ast import const
from .ir import Function, Ty, I1, I8, I16, I32, I64, PTR, VOID, int_ty

LIKELY = (2000, 1)
UNLIKELY = (1, 2000)


def ir_ty(t):
    t = t.decay() if t.kind in ('array', 'function') else t
    if t.kind == 'mask':
        return ir_ty(t.mask_repr)
    if t.kind == 'int':
        return int_ty(t.bits)
    if t.kind == 'ptr':
        return PTR
    if t.kind == 'vector':
        return Ty('v', t.bits)
    if t.kind == 'void':
        return VOID
    raise ValueError('no IR type for ' + str(t))


def strip_casts(e):
    while e.kind == 'cast' and e.type.kind in ('int', 'ptr', 'mask') and e.args[0].type.decay().kind in ('int', 'ptr', 'mask') \
            and (e.type.is_bool or e.type.kind == 'ptr' and e.args[0].type.decay().kind == 'ptr' or ir_ty(e.type).bits >= ir_ty(e.args[0].type.decay()).bits):
        e = e.args[0]
    return e


class Lower:
    def __init__(self, module, decl):
        self.module, self.decl = module, decl
        attrs = dict(decl.attrs)
        req_exprs = attrs.pop('requires', None)
        attrs['static'] = 'static' in decl.storage
        attrs['inline'] = 'inline' in decl.storage or '__inline__' in decl.storage
        ret_base = decl.type.base
        self.tuple_ret = ret_base.kind in ('tuple', 'pack')
        self.ret_ftys = (ret_base.params if ret_base.kind == 'tuple' else [ret_base.base] * ret_base.count) if self.tuple_ret else ()
        param_ir_tys = [ir_ty(p.type) for p in decl.params]
        if self.tuple_ret:
            fn_ret_ty = ir_ty(self.ret_ftys[0])
            param_ir_tys += [PTR] * (len(self.ret_ftys) - 1)
        else:
            fn_ret_ty = ir_ty(ret_base)
        if 'kernel' in attrs:
            fam, lo, hi = attrs['kernel']
            if fam == 'copy_no':
                attrs['disjoint'] = list(attrs.get('disjoint', ())) + [(0, 1)]
        self.fn = Function(decl.name, param_ir_tys, fn_ret_ty, attrs)
        self.tuple_outs = self.fn.params[len(decl.params):] if self.tuple_ret else []
        self.block = self.fn.entry
        self.locals, self.multi_locals, self.named_blocks, self.loops, self.saved = {}, {}, {}, [], {}
        self.no_unroll = False
        self.separate_ivs = False
        for idx, (p, v) in enumerate(zip(decl.params, self.fn.params)):
            if p.attrs.get('noalias'):
                v.op.attrs['noalias'] = True
            if p.attrs.get('aligned', 1) > 1:
                v.op.attrs['align'] = p.attrs['aligned']
            self.store(self.local(p), v, p.type)
        if 'kernel' in attrs and len(self.fn.params) >= 3 and self.fn.params[2].ty.kind == 'i':
            _, lo, hi = attrs['kernel']
            lo_n = (1 << lo) + 1
            hi_n = (1 << (hi + 1)) if hi < 63 else 0xffffffffffffffff
            self.fn.params[2].op.attrs['range'] = (lo_n, hi_n)
        if req_exprs:
            for req in req_exprs:
                c = self.cond_bit(req)
                self.fn.entry.append(self.fn.new('assume', [c]))


    def emit(self, kind, args=(), ty=None, **attrs):
        op = self.fn.new(kind, args, ty, attrs)
        self.block.append(op)
        return op.result

    def const(self, ty, value):
        return self.fn.const(ty, value)

    def alloc_slot(self, size, align, name=''):
        op = self.fn.new('alloca', (), PTR, {'size': size, 'align': align, 'name': name})
        entry = self.fn.entry
        at = next((i for i, o in enumerate(entry.ops) if o.kind != 'alloca'), len(entry.ops))
        entry.insert(at, op)
        return op.result

    def multi_local(self, d):
        slots = self.multi_locals.get(d)
        if slots is None:
            ty = d.type.plain
            ftys = ty.params if ty.kind == 'tuple' else [ty.base] * ty.count
            slots = [self.alloc_slot(fty.size, fty.alignment, '%s_%d' % (d.name, i)) for i, fty in enumerate(ftys)]
            self.multi_locals[d] = slots
        return slots

    def local(self, d):
        v = self.locals.get(d)
        if v is None:
            v = self.locals[d] = self.alloc_slot(d.type.size, max(d.type.alignment, d.attrs.get('aligned', 1)), d.name)
        return v

    def jump(self, target):
        if self.block.term is None:
            self.block.set_term(self.fn.new('jmp'))
            self.block.term.targets = [target]

    def branch(self, cond, yes, no, weights=None, unpredictable=False):
        if yes is no:
            self.jump(yes)
            return
        op = self.fn.new('br', [cond])
        op.targets = [yes, no]
        if weights:
            op.attrs['weights'] = weights
        if unpredictable:
            op.attrs['unpredictable'] = True
        self.block.set_term(op)

    def new_block(self, name):
        return self.fn.block(name)

    def load(self, address, ctype, volatile=False):
        if ctype.kind in ('array', 'struct', 'function'):
            return address
        return self.emit('load', [address], ir_ty(ctype), align=ctype.alignment, volatile=volatile)

    def store(self, address, value, ctype, volatile=False):
        if ctype.kind == 'struct':
            self.emit('memcpy', [address, value, self.const(I64, ctype.size)], align=ctype.alignment)
        else:
            self.emit('store', [address, value], align=ctype.alignment, volatile=volatile)

    def convert(self, v, source, target):
        source, target = source.decay(), target.decay() if target.kind != 'void' else target
        if source.kind == 'mask':
            source = source.mask_repr
        if target.kind == 'mask':
            target = target.mask_repr
        if target.kind == 'void':
            return None
        a, b = ir_ty(source), ir_ty(target)
        if target.is_bool:
            if source.is_bool:
                return v
            c = self.emit('icmp', [v, self.const(a, 0)], I1, pred='ne')
            return self.emit('zext', [c], b)
        if a is b:
            return v
        if a.is_int and b.is_int:
            if b.bits < a.bits:
                return self.emit('trunc', [v], b)
            return self.emit('sext' if source.signed else 'zext', [v], b)
        if a.is_ptr and b.is_int:
            v = self.emit('p2i', [v], I64)
            return v if b.bits == 64 else self.emit('trunc', [v], b)
        if a.is_int and b.is_ptr:
            if a.bits < 64:
                v = self.emit('sext' if source.signed else 'zext', [v], I64)
            return self.emit('i2p', [v], PTR)
        if a.kind == b.kind == 'v' and a.bits == b.bits:
            return v
        raise ValueError('%s: cannot convert %s to %s' % (self.fn.name, source, target))

    def bool_value(self, cond):
        return self.emit('zext', [cond], I32)

    def ptradd(self, base, offset):
        if offset.const == 0:
            return base
        return self.emit('ptradd', [base, offset], PTR)

    def offset(self, base, n):
        return base if n == 0 else self.ptradd(base, self.const(I64, n))


    def address(self, e):
        k = e.kind
        if k == 'var':
            d = e.value
            if d in self.locals:
                return self.locals[d]
            if d.type.kind == 'function' or getattr(d, 'global_', False) or 'extern' in d.storage:
                return self.fn.sym(d.name)
            return self.local(d)
        if k == 'deref':
            return self.expr(e.args[0])
        if k == 'index':
            base = self.expr(e.args[0])
            index = self.convert(self.expr(e.args[1]), e.args[1].type, C.LONG)
            size = e.args[0].type.base.size
            if size != 1:
                index = self.emit('mul', [index, self.const(I64, size)], I64)
            return self.ptradd(base, index)
        if k == 'member':
            return self.offset(self.address(e.args[0]), e.value[2])
        if k == 'string':
            return self.fn.sym(self.module.string(e.value))
        e.token.error('cannot take the address of ' + k)


    def expr(self, e):
        if e is None:
            return None
        if id(e) in self.saved:
            return self.saved[id(e)]
        k = e.kind
        if e.type.kind in ('int', 'ptr'):
            c = const(e)
            if c is not None:
                return self.const(ir_ty(e.type), c)
        if k in ('var', 'deref', 'index', 'member'):
            if k == 'var' and 'enum' in e.value.storage:
                return self.const(I32, e.value.init)
            return self.load(self.address(e), e.type, 'volatile' in e.type.qualifiers)
        if k == 'string':
            return self.address(e)
        if k == 'address':
            return self.address(e.args[0])
        if k == 'decay':
            return self.address(e.args[0])
        if k == 'cast':
            inner = e.args[0]
            v = self.expr(inner)
            return self.convert(v, inner.type, e.type) if e.type.kind != 'void' else None
        if k == 'assign':
            lhs = e.args[0]
            if lhs.type.plain.kind in ('tuple', 'pack'):
                vals = self.multi_values(e.args[1])
                if lhs.kind != 'var':
                    lhs.token.error('expected variable on LHS of multi-value assignment')
                ty = lhs.type.plain
                ftys = ty.params if ty.kind == 'tuple' else [ty.base] * ty.count
                for slot, v, fty in zip(self.multi_local(lhs.value), vals, ftys):
                    self.store(slot, v, fty)
                return vals[0] if vals else None
            address, value = self.address(lhs), self.expr(e.args[1])
            self.store(address, value, lhs.type, 'volatile' in lhs.type.qualifiers)
            return value
        if k == 'tuple_assign':
            lhs_tup, rhs = e.args
            vals = self.multi_values(rhs)
            for item, val in zip(lhs_tup.args, vals):
                addr = self.address(item)
                self.store(addr, self.convert(val, item.type, item.type), item.type)
            return vals[0] if vals else None
        if k in ('tuple', 'pack_load', 'pack_splat', 'pack_make', 'pack_op'):
            vals = self.multi_values(e)
            return vals[0] if vals else None
        if k in ('tuple_get', 'pack_get'):
            return self.multi_values(e.args[0])[e.value]
        if k == 'pack_store':
            dst_ptr = self.expr(e.args[0])
            vals = self.multi_values(e.args[1])
            vty = e.args[1].type.plain.base
            w = vty.size
            mode = e.value
            for idx, val in enumerate(vals):
                addr = self.offset(dst_ptr, idx * w)
                if mode == 'stream':
                    self.emit('vop', [addr, val], None, name='stream', memory='write', effects=True, width=w)
                else:
                    al = w if mode == 'aligned' else 1
                    self.emit('store', [addr, val], align=al, explicit_align=al)
            return None
        if k == 'pack_reduce':
            return self.lower_pack_reduce(self.multi_values(e.args[0]), e.value, ir_ty(e.type))
        if k == 'pack_first':
            nonzero, evex = e.value
            return self.lower_pack_first(self.multi_values(e.args[0]), nonzero, evex)
        if k in ('kmask', 'mask_val'):
            return self.expr(e.args[0])
        if k == 'bmask':
            return self.convert(self.expr(e.args[0]), e.args[0].type, e.type.mask_repr)
        if k == 'vmask':
            v = self.expr(e.args[0])
            m = self.emit('vop', [v], I32, name='movemask8')
            if e.value:
                return self.emit('xor', [m, self.const(I32, (1 << e.type.bits) - 1)], I32)
            return m
        if k == 'domain_aligned':
            return self.expr(e.args[1])
        if k == 'domain_disjoint':
            return self.const(I32, 1)
        if k == 'compound_assign':
            lhs = e.args[0]
            address = self.address(lhs)
            self.saved[id(lhs)] = self.load(address, lhs.type, 'volatile' in lhs.type.qualifiers)
            value = self.expr(e.args[1])
            del self.saved[id(lhs)]
            self.store(address, value, lhs.type, 'volatile' in lhs.type.qualifiers)
            return value
        if k in ('preinc', 'postinc'):
            lhs = e.args[0]
            address = self.address(lhs)
            old = self.load(address, e.type)
            if e.type.kind == 'ptr':
                new = self.offset(old, e.value * e.type.base.size)
            else:
                new = self.emit('add', [old, self.const(ir_ty(e.type), e.value)], ir_ty(e.type))
            self.store(address, new, e.type)
            return old if k == 'postinc' else new
        if k == 'unary':
            op = e.value
            if op == '!':
                return self.bool_value(self.test(e.args[0], zero=True))
            v = self.expr(e.args[0])
            t = ir_ty(e.type)
            if op == '+':
                return v
            if op == '-':
                return self.emit('sub', [self.const(t, 0), v], t)
            return self.emit('xor', [v, self.const(t, -1)], t)
        if k == 'binary':
            return self.binary(e)
        if k == 'conditional':
            return self.conditional(e)
        if k == 'minmax':
            a, b = e.args
            va, vb = self.expr(a), self.expr(b)
            t = e.type.decay()
            signed_ = t.kind == 'int' and t.signed
            pred = ('s' if signed_ else 'u') + ('lt' if e.value == 'min' else 'gt')
            vc = self.emit('icmp', [va, vb], I1, pred=pred)
            return self.emit('select', [vc, va, vb], ir_ty(e.type))
        if k == 'select':
            c, a, b = e.args
            vc = self.cond_bit(c)
            va, vb = self.expr(a), self.expr(b)
            return self.emit('select', [vc, va, vb], ir_ty(e.type))
        if k == 'pin':
            v = self.expr(e.args[0])
            c = '+x' if v.ty.is_vec else '+r'
            op = self.fn.new('asm', [v], tys=[v.ty], attrs={
                'code': '', 'volatile': False, 'outputs': [c], 'inputs': [], 'clobbers': [], 'memory': False})
            self.block.append(op)
            return op.results[0]
        if k == 'memload':
            return self.emit('load', [self.expr(e.args[0])], ir_ty(e.type), align=e.value, explicit_align=e.value)
        if k == 'memstore':
            self.emit('store', [self.expr(e.args[0]), self.expr(e.args[1])], align=e.value, explicit_align=e.value)
            return None
        if k == 'mach':
            return self.mach(e)
        if k == 'call':
            return self.call(e)
        e.token.error('cannot lower ' + k)

    def cond_bit(self, e):
        e = strip_casts(e)
        if e.kind == 'binary' and e.value in ('==', '!=', '<', '>', '<=', '>='):
            return self.compare(e)
        if e.kind == 'unary' and e.value == '!':
            return self.test(e.args[0], zero=True)
        return self.test(e)

    def mach(self, e):
        code = e.value
        if code == 'rep movsb':
            d, s, n = (self.expr(a) for a in e.args)
            op = self.fn.new('asm', [d, s, n], tys=[PTR, PTR, I64], attrs={
                'code': 'rep movsb', 'volatile': True, 'outputs': ['+D', '+S', '+c'], 'inputs': [], 'clobbers': ['memory'], 'memory': True})
            self.block.append(op)
            return None
        if code == 'rep stosb':
            d, c, n = (self.expr(a) for a in e.args)
            op = self.fn.new('asm', [d, n, c], tys=[PTR, I64], attrs={
                'code': 'rep stosb', 'volatile': True, 'outputs': ['+D', '+c'], 'inputs': ['a'], 'clobbers': ['memory'], 'memory': True})
            self.block.append(op)
            return None
        if code in ('sfence', 'mfence', 'lfence'):
            op = self.fn.new('asm', [], tys=[], attrs={
                'code': code, 'volatile': True, 'outputs': [], 'inputs': [], 'clobbers': ['memory'], 'memory': True})
            self.block.append(op)
            return None
        if code == 'prefetcht0':
            p = self.expr(e.args[0])
            op = self.fn.new('asm', [p], tys=[], attrs={
                'code': 'prefetcht0', 'volatile': True, 'outputs': [], 'inputs': ['m'], 'clobbers': [], 'memory': False})
            self.block.append(op)
            return None
        if code == 'rdtsc':
            op = self.fn.new('asm', [], tys=[I32, I32], attrs={
                'code': 'rdtsc', 'volatile': True, 'outputs': ['=a', '=d'], 'inputs': [], 'clobbers': ['memory'], 'memory': True})
            self.block.append(op)
            lo = self.emit('zext', [op.results[0]], I64)
            hi = self.emit('zext', [op.results[1]], I64)
            return self.emit('or', [self.emit('shl', [hi, self.const(I64, 32)], I64), lo], I64)
        if code == 'rdpid':
            op = self.fn.new('asm', [], tys=[I64], attrs={
                'code': 'rdpid', 'volatile': True, 'outputs': ['=r'], 'inputs': [], 'clobbers': [], 'memory': False})
            self.block.append(op)
            return op.results[0]
        if code == 'xgetbv':
            c = self.expr(e.args[0])
            op = self.fn.new('asm', [c], tys=[I32, I32], attrs={
                'code': 'xgetbv', 'volatile': True, 'outputs': ['=a', '=d'], 'inputs': ['c'], 'clobbers': [], 'memory': False})
            self.block.append(op)
            return op.results[0]
        if code == 'cpuid':
            leaf, sub, rptr = (self.expr(a) for a in e.args)
            op = self.fn.new('asm', [leaf, sub], tys=[I32, I32, I32, I32], attrs={
                'code': 'cpuid', 'volatile': True, 'outputs': ['=a', '=b', '=c', '=d'], 'inputs': ['a', 'c'], 'clobbers': [], 'memory': False})
            self.block.append(op)
            for idx, r in enumerate(op.results):
                self.store(self.offset(rptr, idx * 4), r, C.UINT)
            return None
        e.token.error('unsupported machine op ' + code)

    def test(self, e, zero=False):
        v = self.expr(e)
        t = e.type.decay()
        return self.emit('icmp', [v, self.const(ir_ty(t), 0)], I1, pred='eq' if zero else 'ne')

    def compare(self, e):
        a, b = e.args
        va, vb = self.expr(a), self.expr(b)
        t = a.type.decay()
        signed_ = t.kind == 'int' and t.signed
        pred = {'==': 'eq', '!=': 'ne'}.get(e.value)
        if pred is None:
            pred = ('s' if signed_ else 'u') + {'<': 'lt', '>': 'gt', '<=': 'le', '>=': 'ge'}[e.value]
        return self.emit('icmp', [va, vb], I1, pred=pred)

    def binary(self, e):
        op = e.value
        if op == ',':
            self.expr(e.args[0])
            return self.expr(e.args[1])
        if op in ('&&', '||', '==', '!=', '<', '>', '<=', '>='):
            if op in ('&&', '||'):
                yes, no, done = self.new_block('logic.true'), self.new_block('logic.false'), self.new_block('logic.end')
                self.cond(e, yes, no)
                phi = self.fn.phi(I1)
                for b, value in ((yes, 1), (no, 0)):
                    self.block = b
                    self.jump(done)
                    phi.add_incoming(b, self.const(I1, value))
                self.block = done
                done.append(phi)
                return self.bool_value(phi.result)
            return self.bool_value(self.compare(e))
        a, b = e.args
        ta, tb = a.type.decay(), b.type.decay()
        if op in ('+', '-') and (ta.kind == 'ptr' or tb.kind == 'ptr'):
            va, vb = self.expr(a), self.expr(b)
            if ta.kind == 'ptr' and tb.kind == 'ptr':
                d = self.emit('sub', [self.emit('p2i', [va], I64), self.emit('p2i', [vb], I64)], I64)
                size = ta.base.size
                return d if size == 1 else self.emit('sdiv', [d, self.const(I64, size)], I64, exact=True)
            base, base_t, offset, offset_t = (va, ta, vb, tb) if ta.kind == 'ptr' else (vb, tb, va, ta)
            offset = self.convert(offset, offset_t, C.LONG)
            size = base_t.base.size
            if op == '-':
                offset = self.emit('sub', [self.const(I64, 0), offset], I64)
            if size != 1:
                offset = self.emit('mul', [offset, self.const(I64, size)], I64)
            return self.ptradd(base, offset)
        t = ir_ty(e.type)
        va, vb = self.expr(a), self.expr(b)
        if op in ('<<', '>>'):
            vb = self.convert(vb, tb, e.type)
            kind = 'shl' if op == '<<' else ('ashr' if e.type.signed else 'lshr')
            return self.emit(kind, [va, vb], t)
        if op in ('/', '%'):
            kind = ('s' if e.type.signed else 'u') + ('div' if op == '/' else 'rem')
            return self.emit(kind, [va, vb], t)
        kind = {'+': 'add', '-': 'sub', '*': 'mul', '&': 'and', '|': 'or', '^': 'xor'}[op]
        return self.emit(kind, [va, vb], t)

    def conditional(self, e):
        yes, no, done = self.new_block('sel.true'), self.new_block('sel.false'), self.new_block('sel.end')
        self.cond(e.args[0], yes, no)
        values = []
        for b, arm in ((yes, e.args[1]), (no, e.args[2])):
            self.block = b
            v = self.expr(arm)
            values.append((self.block, v))
            self.jump(done)
        self.block = done
        if e.type.kind == 'void':
            return None
        phi = self.fn.phi(ir_ty(e.type))
        for b, v in values:
            phi.add_incoming(b, v)
        done.append(phi)
        return phi.result


    def cond(self, e, yes, no, weights=None, unpredictable=False):
        e0 = e
        e = strip_casts(e)
        k = e.kind
        if k == 'binary' and e.value == '&&':
            mid = self.new_block('and.rhs')
            self.cond(e.args[0], mid, no, weights=LIKELY if weights == LIKELY else None, unpredictable=unpredictable)
            self.block = mid
            self.cond(e.args[1], yes, no, weights, unpredictable)
            return
        if k == 'binary' and e.value == '||':
            mid = self.new_block('or.rhs')
            self.cond(e.args[0], yes, mid, weights=UNLIKELY if weights == UNLIKELY else None, unpredictable=unpredictable)
            self.block = mid
            self.cond(e.args[1], yes, no, weights, unpredictable)
            return
        if k == 'unary' and e.value == '!':
            inner = strip_casts(e.args[0])
            if inner.type.kind in ('int', 'ptr'):
                c = const(e.args[0])
                if c is not None:
                    self.jump(no if c else yes)
                    return
            is_logic = (inner.kind == 'unary' and inner.value == '!'
                        or inner.kind == 'binary' and inner.value in ('&&', '||', '==', '!=', '<', '>', '<=', '>=', ',')
                        or inner.kind == 'conditional'
                        or inner.kind == 'call' and inner.value is not None and inner.value.op in ('expect', 'unpredictable'))
            if is_logic:
                self.cond(e.args[0], no, yes, weights[::-1] if weights else None, unpredictable)
            else:
                self.branch(self.test(e.args[0], zero=True), yes, no, weights, unpredictable)
            return
        if k == 'binary' and e.value == ',':
            self.expr(e.args[0])
            self.cond(e.args[1], yes, no, weights, unpredictable)
            return
        if k == 'call' and e.value is not None and e.value.op in ('expect', 'unpredictable'):
            if e.value.op == 'unpredictable':
                self.cond(e.args[1], yes, no, weights, True)
                return
            expected = const(e.args[2])
            inner = strip_casts(e.args[1])
            if expected is None:
                self.cond(inner, yes, no, weights, unpredictable)
            else:
                self.cond(inner, yes, no, LIKELY if expected else UNLIKELY, unpredictable)
            return
        if k == 'conditional':
            a, b = self.new_block('cond.true'), self.new_block('cond.false')
            self.cond(e.args[0], a, b)
            self.block = a
            self.cond(e.args[1], yes, no, weights, unpredictable)
            self.block = b
            self.cond(e.args[2], yes, no, weights, unpredictable)
            return
        if e.type.kind in ('int', 'ptr'):
            c = const(e0)
            if c is not None:
                self.jump(yes if c else no)
                return
        if k == 'binary' and e.value in ('==', '!=', '<', '>', '<=', '>='):
            self.branch(self.compare(e), yes, no, weights, unpredictable)
            return
        self.branch(self.test(e0), yes, no, weights, unpredictable)


    def multi_values(self, e):
        k = e.kind
        ty = e.type.plain
        if k == 'tuple':
            return [self.expr(x) for x in e.args]
        if k == 'var':
            ftys = ty.params if ty.kind == 'tuple' else [ty.base] * ty.count
            return [self.load(slot, fty) for slot, fty in zip(self.multi_local(e.value), ftys)]
        if k == 'call' and ty.kind in ('tuple', 'pack'):
            return self.call_tuple(e)
        if k == 'select':
            vc = self.cond_bit(e.args[0])
            va = self.multi_values(e.args[1])
            vb = self.multi_values(e.args[2])
            ftys = ty.params if ty.kind == 'tuple' else [ty.base] * ty.count
            return [self.emit('select', [vc, x, y], ir_ty(fty)) for x, y, fty in zip(va, vb, ftys)]
        if k == 'pack_load':
            ptr = self.expr(e.args[0])
            v_ir = ir_ty(ty.base)
            w = ty.base.size
            al = e.value
            return [self.emit('load', [self.offset(ptr, i * w)], v_ir, align=al, explicit_align=al) for i in range(ty.count)]
        if k == 'pack_splat':
            v = self.expr(e.args[0])
            return [v] * ty.count
        if k == 'pack_make':
            return [self.expr(a) for a in e.args]
        if k == 'pack_op':
            lhs_vals = self.multi_values(e.args[0])
            rhs = e.args[1]
            rhs_vals = self.multi_values(rhs) if rhs.type.plain.kind == 'pack' else [self.expr(rhs)] * ty.count
            v_ir = ir_ty(ty.base)
            if e.value == 'eq':
                return [self.emit('vop', [x, y], v_ir, name='cmpeq_epi8') for x, y in zip(lhs_vals, rhs_vals)]
            op_kind = {'&': 'and', '|': 'or', '^': 'xor'}[e.value]
            return [self.emit(op_kind, [x, y], v_ir) for x, y in zip(lhs_vals, rhs_vals)]
        e.token.error('cannot unpack multi-value expression ' + k)

    def lower_pack_reduce(self, vals, mode, v_ir):
        cur = list(vals)
        while len(cur) > 1:
            nxt = []
            for i in range(0, len(cur), 2):
                if i + 1 < len(cur):
                    if mode == 'min_reduce':
                        nxt.append(self.emit('vop', [cur[i], cur[i + 1]], v_ir, name='min_epu8'))
                    elif mode == 'and_reduce':
                        nxt.append(self.emit('and', [cur[i], cur[i + 1]], v_ir))
                    else:
                        nxt.append(self.emit('or', [cur[i], cur[i + 1]], v_ir))
                else:
                    nxt.append(cur[i])
            cur = nxt
        return cur[0]

    def _lane_mask(self, v, nonzero, evex):
        lanes = v.ty.size
        m_ty = int_ty(lanes) if evex else I32
        if evex:
            if nonzero:
                return self.emit('vop', [v, v], m_ty, name='test_epi8_mask')
            z = self.const(v.ty, bytes(lanes))
            return self.emit('vop', [v, z], m_ty, name='cmpeq_epi8_mask')
        z = self.const(v.ty, bytes(lanes))
        eq_v = self.emit('vop', [v, z], v.ty, name='cmpeq_epi8')
        mm = self.emit('vop', [eq_v], I32, name='movemask8')
        if nonzero:
            return self.emit('xor', [mm, self.const(I32, (1 << lanes) - 1)], I32)
        return mm

    def _ctz_usize(self, m):
        tz = self.emit('cttz', [m], m.ty if m.ty.bits >= 32 else I32, zero_undef=True) if m.ty.bits >= 32 else \
            self.emit('cttz', [self.emit('zext', [m], I32)], I32, zero_undef=True)
        return tz if tz.ty is I64 else self.emit('zext', [tz], I64)

    def lower_pack_first(self, vals, nonzero, evex):
        w = vals[0].ty.size
        done = self.new_block('pack.done')
        phi = self.fn.phi(I64)
        for idx, v in enumerate(vals[:-1]):
            m = self._lane_mask(v, nonzero, evex)
            hit = self.new_block('pack.hit')
            nxt = self.new_block('pack.next')
            cond = self.emit('icmp', [m, self.const(m.ty, 0)], I1, pred='ne')
            self.branch(cond, hit, nxt)
            self.block = hit
            pos = self._ctz_usize(m)
            if idx > 0:
                pos = self.emit('add', [pos, self.const(I64, idx * w)], I64)
            phi.add_incoming(self.block, pos)
            self.jump(done)
            self.block = nxt
        last_m = self._lane_mask(vals[-1], nonzero, evex)
        last_pos = self._ctz_usize(last_m)
        if len(vals) > 1:
            last_pos = self.emit('add', [last_pos, self.const(I64, (len(vals) - 1) * w)], I64)
        phi.add_incoming(self.block, last_pos)
        self.jump(done)
        done.append(phi)
        self.block = done
        return phi.result

    def call_tuple(self, e):
        callee = self.expr(e.args[0])
        values = [self.expr(a) for a in e.args[1:]]
        ty = e.type.plain
        ftys = ty.params if ty.kind == 'tuple' else [ty.base] * ty.count
        out_slots = [self.alloc_slot(fty.size, fty.alignment, 'tup_out_%d' % i) for i, fty in enumerate(ftys[1:])]
        v0 = self.emit('call', [callee, *values, *out_slots], ir_ty(ftys[0]))
        rest = [self.load(slot, fty) for slot, fty in zip(out_slots, ftys[1:])]
        return [v0, *rest]

    def call(self, e):
        builtin = e.value
        args = e.args[1:]
        if builtin is None:
            if e.type.plain.kind in ('tuple', 'pack'):
                return self.call_tuple(e)[0]
            callee = self.expr(e.args[0])
            values = [self.expr(a) for a in args]
            t = ir_ty(e.type)
            return self.emit('call', [callee, *values], t if t is not VOID else None)
        return self.intrinsic(builtin, args, e)

    def intrinsic(self, b, args, e):
        op = b.op
        if op in ('expect', 'unpredictable'):
            v = self.expr(args[0])
            for a in args[1:]:
                self.expr(a)
            return v
        if op == 'copy':
            dst, src = self.expr(args[0]), self.expr(args[1])
            n = const(args[2])
            types = {1: I8, 2: I16, 4: I32, 8: I64, 16: Ty('v', 128), 32: Ty('v', 256), 64: Ty('v', 512)}
            if n in types:
                v = self.emit('load', [src], types[n], align=1)
                self.emit('store', [dst, v], align=1)
            else:
                self.emit('memcpy', [dst, src, self.expr(args[2])], align=1)
            return dst
        values = [self.expr(a) for a in args]
        t = ir_ty(e.type)
        if op == 'load':
            return self.emit('load', values, t, align=b.alignment)
        if op == 'store':
            self.emit('store', values, align=b.alignment)
            return None
        if op == 'zero':
            return self.const(t, bytes(t.size))
        if op in ('constant8', 'constant64_reversed') and all(v.const is not None for v in values):
            if op == 'constant8':
                data = bytes(v.const & 0xff for v in values)
            else:
                data = (values[1].const & (1 << 64) - 1).to_bytes(8, 'little') + (values[0].const & (1 << 64) - 1).to_bytes(8, 'little')
            return self.const(t, data)
        if op in ('and', 'or', 'xor'):
            return self.emit(op, values, t)
        if op in ('ctz_nonzero', 'tzcnt'):
            v = self.emit('cttz', values, values[0].ty, zero_undef=op == 'ctz_nonzero')
            return v if t is values[0].ty else self.convert(v, args[0].type, e.type)
        if op == 'clz_nonzero':
            return self.emit('xor', [self.emit('bsr', values, t), self.const(t, 63)], t)
        if op == 'bzhi':
            return self.emit('bzhi', [values[0], self.convert(values[1], args[1].type, args[0].type)], t)
        if op == 'splat8' and values[0].const is not None:
            return self.const(t, bytes([values[0].const & 0xff]) * t.size)
        attrs = {'name': op}
        if b.memory:
            attrs['memory'] = b.memory
            attrs['effects'] = 'write' in b.memory
        if b.width:
            attrs['width'] = b.width
        return self.emit('vop', values, t if t is not VOID else None, **attrs)


    def initialize(self, address, ctype, init):
        if init.expr is not None:
            if ctype.kind == 'array' and init.expr.kind == 'string':
                data = (init.expr.value + b'\0')[:ctype.count]
                for i, byte in enumerate(data):
                    self.store(self.offset(address, i), self.const(I8, byte), C.CHAR)
            else:
                self.store(address, self.expr(init.expr), ctype)
            return
        if ctype.kind not in ('struct', 'array'):
            self.initialize(address, ctype, init.entries[0][1])
            return
        self.emit('memset', [address, self.const(I8, 0), self.const(I64, ctype.size)], align=ctype.alignment)
        cursor = 0
        for path, value in init.entries:
            if not path:
                path = (cursor,) if ctype.kind == 'array' else (ctype.base.fields[cursor][0],)
            target, current = address, ctype
            for designator in path:
                if current.kind == 'array':
                    target, current = self.offset(target, designator * current.base.size), current.base
                else:
                    _, current, off = current.base.member(designator)
                    target = self.offset(target, off)
            self.initialize(target, current, value)
            cursor = path[0] + 1 if ctype.kind == 'array' else next(i for i, f in enumerate(ctype.base.fields) if f[0] == path[0]) + 1

    def stmt(self, s):
        if s is None:
            return
        if self.block.term is not None:
            self.block = self.new_block('dead')
        k = s.kind
        if k == 'block':
            for child in s.args:
                self.stmt(child)
        elif k == 'decl':
            for d in s.value:
                if 'typedef' in d.storage:
                    continue
                if d.type.plain.kind in ('tuple', 'pack'):
                    slots = self.multi_local(d)
                    if d.init is not None and d.init.expr is not None:
                        vals = self.multi_values(d.init.expr)
                        ftys = d.type.plain.params if d.type.plain.kind == 'tuple' else [d.type.plain.base] * d.type.plain.count
                        for slot, v, fty in zip(slots, vals, ftys):
                            self.store(slot, v, fty)
                    continue
                address = self.local(d)
                if d.init is not None:
                    self.initialize(address, d.type, d.init)
        elif k == 'tuple_decl':
            vals = self.multi_values(s.args[0])
            for d, val in zip(s.value, vals):
                if d is not None:
                    self.store(self.local(d), val, d.type)
        elif k == 'assume':
            self.emit('assume', [self.cond_bit(s.args[0])])
        elif k == 'where':
            self.stmt(s.args[0])
            self.stmt(s.args[1])
        elif k == 'expr':
            self.expr(s.args[0])
            if s.value is not None:
                op = self.block.ops[-1] if self.block.ops else None
                if op is None or op.kind != 'call':
                    s.value.error('@tail statement did not lower directly to a call')
                op.attrs['must_tail'] = '%s:%d' % (s.value.path, s.value.line)
        elif k == 'return':
            if self.tuple_ret and s.args[0] is not None:
                if s.value is not None:
                    s.value.error('@tail cannot be used with tuple return')
                vals = self.multi_values(s.args[0])
                for out_ptr, val, fty in zip(self.tuple_outs, vals[1:], self.ret_ftys[1:]):
                    self.store(out_ptr, val, fty)
                self.block.set_term(self.fn.new('ret', [vals[0]]))
            else:
                v = self.expr(s.args[0])
                if s.value is not None:
                    op = self.block.ops[-1] if self.block.ops else None
                    if op is None or op.kind != 'call' or (v is not None and op.result is not v):
                        s.value.error('@tail return did not lower directly to a tail call')
                    op.attrs['must_tail'] = '%s:%d' % (s.value.path, s.value.line)
                op = self.fn.new('ret', [v] if v is not None else [])
                self.block.set_term(op)
        elif k == 'if':
            c, a, b = s.args
            w = LIKELY if s.value == 'likely' else UNLIKELY if s.value == 'unlikely' else None
            yes, done = self.new_block('if.then'), self.new_block('if.end')
            no = self.new_block('if.else') if b is not None else done
            self.cond(c, yes, no, weights=w)
            self.block = yes
            self.stmt(a)
            self.jump(done)
            if b is not None:
                self.block = no
                self.stmt(b)
                self.jump(done)
            self.block = done
        elif k in ('while', 'do', 'for'):
            self.loop(s)
        elif k == 'named_block':
            name = s.value[0]
            done = self.new_block('block.' + name)
            self.named_blocks[name] = done
            try:
                self.stmt(s.args[0])
                self.jump(done)
            finally:
                self.named_blocks.pop(name, None)
            self.block = done
        elif k == 'break':
            target = self.named_blocks[s.value] if s.value is not None else self.loops[-1][0]
            self.jump(target)
        elif k == 'continue':
            self.jump(self.loops[-1][1])
        elif k == 'asm':
            self.asm(s)
        elif k == 'pragma':
            if 'unroll' in s.value:
                self.no_unroll = True
            if 'separate_ivs' in s.value:
                self.separate_ivs = True
        elif k != 'empty':
            s.token.error('unsupported statement ' + k)

    def loop(self, s):
        k = s.kind
        no_unroll, self.no_unroll = self.no_unroll, False
        sep_ivs, self.separate_ivs = self.separate_ivs, False
        if k == 'for':
            init, c, step, body = s.args
            self.stmt(init)
        elif k == 'while':
            c, body = s.args
            step = None
        else:
            body, c, *rest = s.args
            step = rest[0] if rest else None
        loop_body = self.new_block('loop.body')
        head = loop_body if k == 'do' else self.new_block('loop.head')
        latch, done = self.new_block('loop.latch'), self.new_block('loop.end')
        if no_unroll:
            head.attrs['nounroll'] = True
        if sep_ivs:
            head.attrs['separate_ivs'] = True
        self.jump(head)
        if k != 'do':
            self.block = head
            if c is not None:
                self.cond(c, loop_body, done)
            else:
                self.jump(loop_body)
        self.loops.append((done, latch))
        self.block = loop_body
        self.stmt(body)
        self.jump(latch)
        self.loops.pop()
        self.block = latch
        if k == 'do':
            self.expr(step)
            self.cond(c, loop_body, done)
        else:
            self.expr(step)
            self.jump(head)
        self.block = done

    def asm(self, s):
        code, volatile, groups = s.value
        outputs = groups[0] if groups else []
        inputs = groups[1] if len(groups) > 1 else []
        clobbers = [c for c, _ in groups[2]] if len(groups) > 2 else []
        args = [self.expr(e) for c, e in outputs if '+' in c] + [self.expr(e) for _, e in inputs]
        tys = [ir_ty(e.type) for _, e in outputs]
        op = self.fn.new('asm', args, tys=tys, attrs={
            'code': code, 'volatile': volatile, 'outputs': [c for c, _ in outputs], 'inputs': [c for c, _ in inputs],
            'clobbers': clobbers, 'memory': code.startswith('rep ') or 'memory' in clobbers})
        self.block.append(op)
        for (_, e), r in zip(outputs, op.results):
            self.store(self.address(e), r, e.type)

    def run(self):
        self.stmt(self.decl.body)
        if self.block.term is None:
            self.block.set_term(self.fn.new('ret' if self.fn.ret_ty is VOID else 'unreachable'))
        fn = self.fn
        fn.remove_unreachable()
        return fn


def lower_function(module, decl):
    return Lower(module, decl).run()
