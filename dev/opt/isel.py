from . import ir, mir
from .facts import Facts, may_alias_write
from .ir import I1, I64, SWAP
from .mir import (MFunction, Ins, Reg, Imm, Mem, Label, Sym, FLAGS, VEC, MASK, FLAG_WRITERS, ZERO_FLAG)
from .profile import normalize as normalize_profile

CC_OF = {'eq': 'e', 'ne': 'ne', 'ult': 'b', 'ule': 'be', 'ugt': 'a', 'uge': 'ae', 'slt': 'l', 'sle': 'le', 'sgt': 'g', 'sge': 'ge'}
ARITH = {'add': 'add', 'sub': 'sub', 'and': 'and', 'or': 'or', 'xor': 'xor'}
VOP2 = {'cmpeq_epi8': ('pcmpeqb', 'vpcmpeqb'), 'cmpgt_epi8': ('pcmpgtb', 'vpcmpgtb'), 'min_epu8': ('pminub', 'vpminub'),
        'add_epi8': ('paddb', 'vpaddb'), 'sub_epi8': ('psubb', 'vpsubb'), 'shuffle_epi8': ('pshufb', 'vpshufb'),
        'and': ('pand', 'vpand'), 'or': ('por', 'vpor'), 'xor': ('pxor', 'vpxor'), 'andnot': ('pandn', 'vpandn')}
MASK_CMP = {'cmpeq_epi8_mask': ('vpcmpeqb', None), 'cmpneq_epu8_mask': ('vpcmpub', 4), 'test_epi8_mask': ('vptestmb', None),
            'testn_epi8_mask': ('vptestnmb', None)}
KSUFFIX = {8: 'b', 16: 'w', 32: 'd', 64: 'q'}


class Unsupported(Exception):
    pass


def split_critical_edges(fn):
    preds = fn.preds()
    for b in list(fn.blocks):
        if not b.phis() or len(preds[b]) < 2:
            continue
        for p in list(preds[b]):
            if len(p.succs) < 2:
                continue
            mid = fn.block('edge')
            mid.attrs['edge'] = True
            jmp = fn.new('jmp')
            jmp.targets = [b]
            mid.set_term(jmp)
            p.term.targets = [mid if t is b else t for t in p.term.targets]
            for phi in b.phis():
                i = phi.preds.index(p)
                phi.preds[i] = mid


def is_pow2(c):
    return c > 0 and c & (c - 1) == 0


def cold_blocks(fn):
    preds = fn.preds()
    cold = set()
    changed = True
    while changed:
        changed = False
        for b in fn.blocks:
            if b is fn.entry or b in cold or not preds[b]:
                continue
            ways = []
            for p in preds[b]:
                t = p.term
                unlikely = False
                if t.kind == 'br' and 'weights' in t.attrs and t.targets[0] is not t.targets[1]:
                    w, i = t.attrs['weights'], t.targets.index(b)
                    unlikely = w[i] * 10 < w[1 - i]
                ways.append(p in cold or unlikely)
            if all(ways):
                cold.add(b)
                changed = True
    return cold


def permute_ternary(imm, perm):
    out = 0
    for i in range(8):
        bits = [(i >> 2) & 1, (i >> 1) & 1, i & 1]
        old = [0, 0, 0]
        for n in range(3):
            old[perm[n]] = bits[n]
        if imm >> (old[0] << 2 | old[1] << 1 | old[2]) & 1:
            out |= 1 << i
    return out


class ISel:
    def __init__(self, fn, isa, profile=None, call_clobbers=None, table_slots=None):
        self.fn, self.isa = fn, isa
        self.profile = normalize_profile(profile)
        self.call_clobbers = call_clobbers
        self.table_slots = table_slots or {}
        self.vex = isa in ('avx2', 'evex', 'evex512')
        self.evex = isa in ('evex', 'evex512')
        self.bmi = isa in ('avx2', 'evex', 'evex512')
        self.mf = MFunction(fn.name, isa)
        self.mf.attrs = dict(fn.attrs)
        self.mf.ret_ty = fn.ret_ty
        self.vregs = {}
        self.clean32 = set()
        self.kview = {}
        self.kcache = {}
        self.kgpr_here = {}
        self.const_here = {}
        self.zext_ok = set()
        self.narrow_zext_ok = set()
        self.facts = None
        self.pending_late = set()
        self.addr_here = {}
        self.cmp_ins, self.cmp_cc = {}, {}
        self.block_of, self.last_mblock, self.str_key, self.saved_flags = {}, {}, {}, {}
        self.skip = set()
        self.addr_only = set()
        self.constants = {}
        self.block = None
        self.slots = {}
        self.preds = fn.preds()
        self.uses_at = {}


    def emit(self, op, *ops, acc='', **kw):
        ins = Ins(op, ops, acc, **kw)
        self.block.ins.append(ins)
        return ins

    def new(self, cls):
        return self.mf.vreg(cls)

    def gpr(self, bits=64):
        return Reg(self.new('gpr'), bits)

    def vreg(self, v):
        r = self.vregs.get(v)
        if r is not None:
            return r
        op = v.op
        if op.kind == 'const':
            return self.materialize(v)
        elif op.kind == 'undef':
            r = self.new('vec' if v.ty.is_vec else 'gpr')
        elif op.kind == 'sym':
            r = self.addr_here.get((v, self.block))
            if r is None:
                r = self.addr_here[(v, self.block)] = self.new('gpr')
                self.emit('lea', Reg(r, 64), Mem(8, sym=op.attrs['name']), acc='w r')
            return r
        elif v in self.kview:
            r = self.kgpr_here.get((v, self.block))
            if r is not None:
                return r
            r = self.new('gpr')
            k = self.kview[v]
            self.emit('kmov' + KSUFFIX[v.ty.bits], Reg(r, 64 if v.ty.bits > 32 else 32), Reg(k, v.ty.bits), acc='w r', kind='kmov')
            if v.ty.bits <= 32:
                self.clean32.add(r)
                self.zext_ok.add(r)
            if self.fn_block is v.op.block:
                self.vregs[v] = r
            else:
                self.kgpr_here[(v, self.block)] = r
            return r
        elif op in self.skip and op.kind == 'load':
            r = self.select_load(op)
        elif op in self.addr_only:
            r = self.addr_here.get((v, self.block))
            if r is None:
                r = self.addr_here[(v, self.block)] = self.new('gpr')
                self.emit('lea', Reg(r, 64), self.mem_operand(v, 8), acc='w r')
            return r
        elif op in self.pending_late:
            self.pending_late.discard(op)
            self.select(op)
            return self.vregs[v]
        else:
            raise Unsupported('%s: %s has no register (op %s)' % (self.fn.name, v, op.kind))
        self.vregs[v] = r
        return r

    def reg(self, v, bits=None):
        bits = bits or v.ty.bits
        if v.ty.is_vec:
            return Reg(self.vreg(v), bits)
        if v.ty is I1:
            return Reg(self.vreg(v), 8)
        return Reg(self.vreg(v), max(bits, 8))

    def define(self, v, cls=None):
        r = self.new(cls or ('vec' if v.ty.is_vec else 'gpr'))
        self.vregs[v] = r
        if v.ty.kind == 'i' and v.ty.bits == 32:
            self.clean32.add(r)
        return Reg(r, 8 if v.ty is I1 else v.ty.bits)

    def imm_ok(self, v, bits=32):
        c = v.const
        return c is not None and not v.ty.is_vec and (v.ty.bits <= 32 or -(1 << 31) <= ir.signed(c, 64) < (1 << 31))

    def imm(self, v):
        c = v.const
        if v.ty.bits <= 32:
            c = ir.signed(c, v.ty.bits) if v.ty.bits < 32 else ir.signed(c, 32)
        else:
            c = ir.signed(c, 64)
        return Imm(c, min(v.ty.bits, 32) if v.ty.bits >= 8 else 8)

    def materialize(self, v):
        c = v.const
        if v.ty.is_vec:
            r = self.const_reg(v)
            if r is None:
                r = self.const_here.get((v, self.block))
            if r is not None:
                return r
            r = self.const_here[(v, self.block)] = self.new('vec')
            size = v.ty.size
            if c == bytes(size):
                self.emit('vpxor' if self.vex else 'pxor', Reg(r, 128), Reg(r, 128), Reg(r, 128), acc='w r r', kind='zero') if self.vex \
                    else self.emit('pxor', Reg(r, 128), Reg(r, 128), acc='w r', kind='zero')
            elif c == b'\xff' * size:
                if self.vex:
                    self.emit('vpcmpeqd', Reg(r, v.ty.bits), Reg(r, v.ty.bits), Reg(r, v.ty.bits), acc='w r r', kind='ones')
                else:
                    self.emit('pcmpeqd', Reg(r, 128), Reg(r, 128), acc='w r', kind='ones')
            else:
                self.emit(self.vmov_load(v.ty.bits, True), Reg(r, v.ty.bits), self.constant_operand(c), acc='w r')
            return r
        r = self.const_here.get((v, self.block))
        if r is not None:
            return r
        pre = self.const_hoist_target(self.fn_block, c)
        if pre is not None:
            r = self.const_here.get((v, pre))
            if r is None:
                r = self.const_here[(v, pre)] = self.new('gpr')
                ins = Ins('mov', [Reg(r, 32), Imm(c & 0xffffffff, 32)], 'w r') if c < (1 << 32) else \
                    Ins('mov', [Reg(r, 64), Imm(ir.signed(c, 64), 32)], 'w r') if -(1 << 31) <= ir.signed(c, 64) < 0 else \
                    Ins('movabs', [Reg(r, 64), Imm(ir.signed(c, 64), 64)], 'w r')
                if c < (1 << 32):
                    self.clean32.add(r)
                self.insert_before_end(pre, ins)
            return r
        r = self.new('gpr')
        if c == 0:
            self.emit('xor', Reg(r, 32), Reg(r, 32), acc='w r', kind='zero')
            self.clean32.add(r)
        else:
            self.materialize_into(r, v)
        self.const_here[(v, self.block)] = r
        return r

    def const_hoist_target(self, b, c):
        if b in self.cold:
            return None
        is_64 = not (c < (1 << 32) or -(1 << 31) <= ir.signed(c, 64) < 0)
        loop = self.loops.of.get(b)
        pre = None
        while loop is not None:
            parent = self.dom.parent(loop.header)
            if parent is None:
                break
            latches = [p for p in self.preds.get(loop.header, ()) if p in loop.blocks]
            always_exec = latches and all(self.dom.dominates(b, p) for p in latches)
            if not is_64 and not always_exec:
                break
            pre, loop = parent, self.loops.of.get(parent)
        return pre

    def insert_before_end(self, b, ins):
        mb = self.block_of[b]
        at = len(mb.ins)
        while at > 0 and (mb.ins[at - 1].kind in ('jmp', 'jcc', 'cmp', 'copy', 'copy32', 'kmov', 'tail') or mb.ins[at - 1].op in ('set',)):
            at -= 1
        mb.ins.insert(at, ins)

    def constant_operand(self, data):
        label = self.constants.get(data)
        if label is None:
            label = self.constants[data] = '.LCPI%d_%d' % (self.mf.attrs.setdefault('cp_index', 0), len(self.constants))
        return Mem(len(data), sym=label)

    def vmov_load(self, bits, aligned):
        if not self.vex:
            return 'movdqa' if aligned else 'movdqu'
        if bits == 512:
            return 'vmovdqa64' if aligned else 'vmovdqu64'
        return 'vmovdqa' if aligned else 'vmovdqu'


    def analyze(self):
        fn = self.fn
        self.facts = Facts(fn)
        self.dom = ir.Dominators(fn)
        self.loops = ir.find_loops(fn, self.dom)
        self.cold = cold_blocks(fn)
        for b in fn.blocks:
            for i, op in enumerate(b.ops + [b.term]):
                self.uses_at[op] = (b, i)
        changed = True
        candidates = set()
        for b in fn.blocks:
            for op in b.ops:
                if op.kind in ('ptradd', 'i2p', 'p2i') or op.kind == 'add' and op.ty is I64 \
                        or op.kind == 'shl' and op.ty is I64 and op.args[1].const in (1, 2, 3) \
                        or op.kind == 'mul' and op.ty is I64 and op.args[1].const in (2, 4, 8):
                    candidates.add(op)
        addr_only = set(candidates)
        while changed:
            changed = False
            for op in list(addr_only):
                for u in op.result.uses:
                    ok = (u.kind == 'load' and u.args[0] is op.result or u.kind == 'store' and u.args[0] is op.result
                          or u.kind == 'vop' and u.attrs.get('memory') and self.vop_address_index(u) is not None
                          and u.args[self.vop_address_index(u)] is op.result
                          or u.kind == 'asm' and u.attrs.get('code') == 'prefetcht0' and u.args[0] is op.result
                          or u in addr_only and u.kind != 'p2i'
                          or u.kind == 'phi' and op.kind == 'ptradd'
                          or u.kind == 'call' and op.kind == 'ptradd' and u.block is op.block and len(op.result.uses) == 1 and u.args[0] is not op.result)
                    if not ok:
                        addr_only.discard(op)
                        changed = True
                        break
        self.addr_only = addr_only
        self.stack_escapes = self.find_stack_escapes()
        for b in fn.blocks:
            for i, op in enumerate(b.ops):
                if op.kind != 'load' or op.attrs.get('volatile') or len(op.result.uses) != 1:
                    continue
                user = op.result.uses[0]
                ub, ui = self.uses_at.get(user, (None, None))
                if ub is not b or any(may_alias_write(fn, self.facts, op.args[0], x) for x in b.ops[i + 1:ui]):
                    continue
                if self.can_fold_load(op, user):
                    self.skip.add(op)
        self.rmw = {}
        for b in fn.blocks:
            for i, op in enumerate(b.ops):
                if op.kind != 'store':
                    continue
                v = op.args[1]
                o = v.op
                if o.kind not in ('or', 'and', 'xor', 'add', 'sub') or o.block is not b or len(v.uses) != 1 or v.ty.kind != 'i' or v.ty.bits < 8:
                    continue
                which = next((n for n, a in enumerate(o.args) if a.op.kind == 'load' and a.op in self.skip and a.op.args[0] is op.args[0]
                              and len(a.uses) == 1 and not a.op.attrs.get('volatile')), None)
                if which is None or (o.kind == 'sub' and which != 0):
                    continue
                oi = self.uses_at[o][1]
                if any(x.writes_memory or x.kind in ('call', 'asm') for x in b.ops[oi + 1:i]):
                    continue
                self.rmw[op] = (o, o.args[1 - which])
                self.skip.add(o)
        for b in fn.blocks:
            for i, op in enumerate(b.ops):
                if op.kind != 'vop' or op.attrs['name'] != 'masked_load' or len(op.result.uses) != 1:
                    continue
                user = op.result.uses[0]
                ub, ui = self.uses_at.get(user, (None, None))
                if ub is not b or user.kind != 'vop' or not user.attrs['name'].endswith('_masked') or user.args[0] is not op.args[0]:
                    continue
                if any(x.writes_memory or x.kind in ('call', 'asm') for x in b.ops[i + 1:ui]):
                    continue
                if user.args[1] is op.result and user.args[2] is not op.result and not (user.args[2].op.kind == 'vop' and user.args[2].op in self.skip):
                    user.args[1], user.args[2] = user.args[2], user.args[1]
                if user.args[2] is op.result and user.args[1] is not op.result:
                    self.skip.add(op)
        for b in fn.blocks:
            for op in b.ops:
                if op.kind == 'icmp' and op.result.uses and self.can_skip_icmp(op, b):
                    self.skip.add(op)
        for b in fn.blocks:
            if b.term.kind == 'br':
                self.logic_tree(b.term.args[0], b)
        for b in fn.blocks:
            for op in b.ops:
                if op.kind == 'shl' and op.args[0].const == 1 and op.ty.bits >= 32 and len(op.result.uses) == 1:
                    u = op.result.uses[0]
                    if u.kind in ('or', 'xor') and self.uses_at[u][0] is b and u.args[1] is op.result and u.args[0] is not op.result:
                        self.skip.add(op)
                if op.kind == 'and' and op.ty.kind == 'i' and op.ty.bits >= 32:
                    bm = self.bzhi_match(op)
                    if bm is not None:
                        self.skip.add(bm[2])
                        self.skip.add(bm[3])
                    elif len(op.result.uses) == 1:
                        u = op.result.uses[0]
                        if u.kind == 'icmp' and u in self.skip and self.uses_at[u][0] is b \
                                and u.attrs['pred'] in ('eq', 'ne') and u.args[0] is op.result and u.args[1].const == 0 \
                                and not (op.args[0].const is not None and op.args[1].const is not None) \
                                and not any(a.op in self.skip and a.op.kind == 'load' for a in op.args):
                            self.skip.add(op)
                if op.kind == 'vop' and op.attrs['name'] in ('cmpistra', 'cmpistrc', 'cmpistrz', 'cmpflag', 'testz') and op.result.uses and all(
                        u.kind == 'icmp' and self.uses_at[u][0] is b and u.args[1].const is not None and u in self.skip for u in op.result.uses):
                    self.skip.add(op)
                if op.kind == 'vop' and op.attrs['name'] == 'cmpistri' and op.result.uses \
                        and all(u.kind == 'vop' and u.attrs['name'] == 'cmpflag' for u in op.result.uses):
                    self.skip.add(op)

    def bzhi_match(self, op):
        if not self.bmi or op.kind != 'and' or op.ty.kind != 'i' or op.ty.bits not in (32, 64):
            return None
        for m, mask_v in (op.args, op.args[::-1]):
            mo = mask_v.op
            if mo.kind != 'add' or len(mask_v.uses) != 1 or mo.block is not op.block or mo.args[1].const != op.ty.mask:
                continue
            sv = mo.args[0]
            so = sv.op
            if so.kind != 'shl' or len(sv.uses) != 1 or so.block is not op.block or so.args[0].const != 1:
                continue
            n = so.args[1]
            if self.facts.range(n)[1] < op.ty.bits:
                return m, n, mo, so
        return None

    def compute_narrow_zext_ok(self):
        ok = set()
        phis = []
        for b in self.fn.blocks:
            for op in b.ops:
                if op.result is None or op.result.ty.kind != 'i' or op.result.ty.bits not in (8, 16):
                    continue
                if op.kind == 'load':
                    ok.add(op.result)
                elif op.kind == 'vop' and (op.attrs['name'] in MASK_CMP or op.attrs['name'].endswith('_masked')):
                    ok.add(op.result)
                elif op.kind == 'phi':
                    phis.append(op)
        changed = True
        while changed:
            changed = False
            for phi in phis:
                if phi.result in ok:
                    continue
                if all(a is phi.result or a.op.kind == 'undef' or a.const is not None or a in ok for a in phi.args):
                    ok.add(phi.result)
                    changed = True
        self.narrow_zext_ok = ok

    def icmp_remat_ok(self, op):
        a, b = op.args
        if any(x.op in self.skip and x.op.kind == 'load' for x in (a, b)):
            return False
        if a.op.kind == 'vop' and a.op.attrs['name'] in ('cmpistri', 'cmpistra', 'cmpistrc', 'cmpistrz', 'cmpflag', 'testz'):
            return False
        return True

    def can_skip_icmp(self, op, b, extra_ok=()):
        if not op.result.uses:
            return False
        same_block = all(self.uses_at[u][0] is b for u in op.result.uses)
        if same_block:
            return all(u in extra_ok or u.kind in ('br', 'select')
                       or u.kind == 'zext' and len(op.result.uses) == 1 for u in op.result.uses)
        if not self.icmp_remat_ok(op):
            return False
        depth = self.loops.depth(b)
        return all((u in extra_ok or u.kind in ('br', 'select')) and self.loops.depth(self.uses_at[u][0]) <= depth
                   for u in op.result.uses)

    def logic_tree(self, v, b):
        nodes = set()
        if not self.logic_nodes(v, b, nodes):
            return False
        self.skip.update(nodes)
        return True

    def logic_nodes(self, v, b, nodes):
        op = v.op
        alone = len(v.uses) == 1 and self.uses_at.get(op, (None,))[0] is b
        if op.kind in ('and', 'or') and v.ty is I1 and alone:
            inner = all([self.logic_nodes(a, b, nodes) for a in op.args])
            if inner:
                nodes.add(op)
            return inner
        if op.kind == 'xor' and v.ty is I1 and op.args[1].const == 1 and alone:
            inner = self.logic_nodes(op.args[0], b, nodes)
            if inner:
                nodes.add(op)
            return inner
        if op.kind == 'icmp':
            if alone or op in self.skip:
                nodes.add(op)
                return True
            # Allow shared icmp if all its uses are this branch's logic tree or other br/select at <= loop depth.
            ob = self.uses_at.get(op, (None,))[0]
            if ob is not None and self.can_skip_icmp(op, ob, extra_ok={u for u in op.result.uses if self.uses_at[u][0] is b and u.kind in ('and', 'or', 'xor') and u.ty is I1}):
                # Verify all in-block logic users belong to this tree (single chain into b.term).
                others = [u for u in op.result.uses if u.kind in ('and', 'or', 'xor') and u.ty is I1]
                if len(others) == 1:
                    nodes.add(op)
                    return True
            return False
        return True

    def can_fold_load(self, load, user):
        v = load.result
        ty = v.ty
        if ty.is_vec:
            if not self.vex and load.attrs.get('align', 1) < ty.size:
                return False
            if user.kind in ('and', 'or', 'xor'):
                other = user.args[1] if user.args[0] is v else user.args[0]
                if other is v:
                    return False
                if not self.vex and not self.dies_at(other, user):
                    return False
                if user.args[0] is v:
                    user.args.reverse()
                return user.args[1] is v
            if user.kind != 'vop':
                return False
            name, args = user.attrs['name'], user.args
            if name in VOP2:
                if name in ('cmpeq_epi8', 'min_epu8', 'add_epi8', 'and', 'or', 'xor'):
                    other = args[1] if args[0] is v else args[0]
                    if other is v:
                        return False
                    if not self.vex and not self.dies_at(other, user):
                        return False
                    if args[0] is v:
                        args.reverse()
                return args[1] is v and args[0] is not v
            if name in MASK_CMP:
                if args[0] is v and args[1] is not v:
                    args.reverse()
                return args[1] is v and args[0] is not v
            if name.endswith('_masked'):
                if args[1] is v and args[2] is not v:
                    args[1], args[2] = args[2], args[1]
                return args[2] is v and args[1] is not v
            if name == 'ternary32':
                return args[2] is v and args[0] is not v and args[1] is not v
            if name in ('insert128', 'testz'):
                return args[1] is v and args[0] is not v
            return False
        if user.kind == 'vop' and user.attrs['name'] == 'splat8' and self.vex:
            return user.args[0] is v
        if ty.bits < 32 and user.kind not in ('zext', 'sext'):
            if not (ty.bits == 8 and user.kind == 'icmp'):
                return False
        if user.kind in ('add', 'and', 'or', 'xor', 'mul'):
            if user.args[0] is v and user.args[1] is not v:
                user.args.reverse()
            return user.args[1] is v and user.args[0] is not v
        if user.kind in ('sub', 'icmp'):
            return user.args[0] is not v or user.args[1] is not v
        if user.kind in ('cttz', 'bsr', 'zext', 'sext'):
            return True
        if user.kind == 'call':
            return user.args[0] is v and len(v.uses) == 1
        return False

    def vop_address_index(self, op):
        name = op.attrs['name']
        if name in ('masked_load',):
            return 1
        if name in ('masked_store', 'store_low', 'stream'):
            return 0
        return None


    def mem_operand(self, v, size, index_ok=True):
        base = None
        index = None
        scale = 1
        disp = 0
        sym = None
        slot = None

        def add_part(x):
            nonlocal base, index, scale, disp, sym, slot
            op = x.op
            if op.kind == 'const':
                disp += ir.signed(op.attrs['value'], 64)
                return
            if op.kind == 'sym' and sym is None and base is None:
                sym = op.attrs['name']
                return
            if op.kind == 'alloca' and x not in self.vregs and slot is None and base is None:
                slot = self.slot_of(op)
                return
            if op.kind in ('ptradd', 'add') and op.args[1].const is not None and x.ty.bits == 64 and op not in self.skip and x not in self.vregs \
                    and (op in self.addr_only or op.args[0] in self.vregs or op.args[0].op.kind == 'param'):
                add_part(op.args[0])
                add_part(op.args[1])
                return
            if op in self.addr_only or op.kind in ('i2p', 'p2i') and x not in self.vregs:
                if op.kind in ('i2p', 'p2i'):
                    add_part(op.args[0])
                    return
                if op.kind in ('ptradd', 'add'):
                    add_part(op.args[0])
                    add_part(op.args[1])
                    return
                if op.kind == 'shl' and index is None and index_ok:
                    index, scale = self.vreg(op.args[0]), 1 << op.args[1].const
                    return
                if op.kind == 'mul' and index is None and index_ok:
                    index, scale = self.vreg(op.args[0]), op.args[1].const
                    return
            r = self.vreg(x)
            if base is None:
                base = r
            elif index is None and index_ok:
                index = r
            else:
                t = self.new('gpr')
                self.emit('lea', Reg(t, 64), Mem(8, base=base, index=index, scale=scale), acc='w r')
                base, index, scale = t, r, 1

        add_part(v)
        if sym is not None and (base is not None or index is not None):
            t = self.new('gpr')
            self.emit('lea', Reg(t, 64), Mem(8, sym=sym), acc='w r')
            sym = None
            if base is None:
                base = t
            elif index is None:
                index = t
            else:
                t2 = self.new('gpr')
                self.emit('lea', Reg(t2, 64), Mem(8, base=base, index=index, scale=scale), acc='w r')
                base, index, scale = t2, t, 1
        if slot is not None and (index is not None and base is not None):
            t = self.new('gpr')
            self.emit('lea', Reg(t, 64), Mem(8, base=base, index=index, scale=scale), acc='w r')
            base, index, scale = t, None, 1
        if slot is not None and base is not None and index is None:
            index, base = base, None
        if not -(1 << 31) <= disp < (1 << 31):
            t = self.new('gpr')
            self.emit('movabs', Reg(t, 64), Imm(disp, 64), acc='w r')
            if base is None:
                base = t
            elif index is None:
                index = t
            else:
                raise Unsupported('address with a 64-bit displacement and two registers')
            disp = 0
        if base is None and index is None and sym is None and slot is None:
            t = self.new('gpr')
            self.emit('mov', Reg(t, 64), Imm(disp, 32), acc='w r')
            base, disp = t, 0
        return Mem(size, base=base, index=index, scale=scale, disp=disp, sym=sym, slot=slot)

    def slot_of(self, op):
        s = self.slots.get(op)
        if s is None:
            s = self.slots[op] = self.mf.slot(op.attrs['size'], op.attrs.get('align', 1))
        return s

    def operand(self, v, bits=None, allow_imm=True, allow_mem=True):
        if allow_imm and self.imm_ok(v):
            return self.imm(v) if bits is None else Imm(ir.signed(v.const, min(bits, 32)) if bits <= 32 else ir.signed(v.const, 64), 32)
        if allow_mem and v.op in self.skip and v.op.kind == 'load' and v not in self.vregs:
            return self.mem_operand(v.op.args[0], v.ty.size)
        return self.reg(v, bits)


    def run(self):
        fn = self.fn
        split_critical_edges(fn)
        self.preds = fn.preds()
        self.analyze()
        order = fn.rpo()
        for b in order:
            self.block_of[b] = self.mf.block(b.name.replace('.', '_') + '_%d' % b.id, b)
        self.mf.entry = self.block_of[fn.entry]
        loops = self.loops
        for loop in loops.loops:
            self.block_of[loop.header].loop_header = True
        for b in order:
            self.block_of[b].loop_depth = loops.depth(b)
            loop = loops.of.get(b)
            headers = set()
            while loop is not None:
                headers.add(self.block_of[loop.header])
                loop = loop.parent
            self.block_of[b].loops = frozenset(headers)
        for b in order:
            for phi in b.phis():
                self.define(phi.result)
        self.compute_narrow_zext_ok()
        self.select_params()
        self.place_constants()
        for b in order:
            self.block = self.block_of[b]
            self.fn_block = b
            self.block.succs = [self.block_of[s] for s in b.succs]
            for v in self.const_at.get(b, ()):
                self.const_targets.setdefault(v, {})[b] = self.materialize(v)
            ops = [op for op in b.ops if op.kind != 'phi' and op not in self.skip and op not in self.addr_only]
            late = [op for op in ops if op.kind in ir.PURE and op.kind not in ir.DIVISIONS and op.result is not None
                    and op.result.uses and all(u.kind == 'phi' or u in self.addr_only for u in op.result.uses)
                    and any(u.kind == 'phi' for u in op.result.uses)]
            self.pending_late = set(late)
            for op in ops:
                if op not in late:
                    self.select(op)
            for op in late:
                if op in self.pending_late:
                    self.pending_late.discard(op)
                    self.select(op)
            self.phi_copies(b)
            self.terminator(b.term)
            self.last_mblock[b] = self.block
        self.mf.constants = self.constants
        self.mf.vreg_clean32 = self.clean32
        return self.mf

    def foldable_constant_use(self, v, u):
        if u.kind in ('and', 'or', 'xor') and u.ty.is_vec:
            return u.args[1] is v and u.args[0] is not v
        if u.kind != 'vop':
            return False
        name, args = u.attrs['name'], u.args
        if name in VOP2 or name in MASK_CMP or name in ('insert128', 'testz'):
            return args[1] is v and args[0] is not v
        if name == 'broadcast128' and self.vex:
            return args[0] is v
        if name.endswith('_masked') or name == 'ternary32':
            return args[2] is v and v not in args[:2]
        return False

    def dom_lca(self, blocks):
        dom = self.dom
        it = iter(blocks)
        a = next(it)
        for b in it:
            while a is not b:
                if dom.pre[a] > dom.pre[b]:
                    a = dom.parent(a)
                else:
                    b = dom.parent(b)
        return a

    def all_paths_hit(self, start, targets):
        # True iff no path from start reaches a ret/call/trap without hitting targets (ignoring cold exits).
        seen = set()
        todo = [start]
        while todo:
            b = todo.pop()
            if b in targets:
                continue
            if any(op.kind == 'call' for op in b.ops):
                return False
            if b.term.kind in ('ret', 'unreachable'):
                return False
            for s in b.succs:
                if s not in seen:
                    seen.add(s)
                    todo.append(s)
        return True

    def place_constants(self):
        fn = self.fn
        dom = self.dom
        loops = self.loops
        self.const_at = {}
        self.const_targets = {}
        for v in list(fn.consts.values()):
            if v.op.kind != 'const' or not v.ty.is_vec or not v.uses:
                continue
            is_zero = v.const == bytes(v.ty.size)
            idiom = is_zero or v.const == b'\xff' * v.ty.size
            places = []
            for u in v.uses:
                blocks = [p for p, a in zip(u.preds, u.args) if a is v] if u.kind == 'phi' else [u.block] if u.block is not None else []
                for ub in blocks:
                    if ub not in dom.pre:
                        continue
                    if not idiom and (loops.depth(ub) == 0 or ub in self.cold) and self.foldable_constant_use(v, u):
                        continue
                    t = ub
                    while ub not in self.cold:
                        loop = loops.of.get(t)
                        if loop is None or dom.parent(loop.header) is None:
                            break
                        t = dom.parent(loop.header)
                    if t not in places:
                        places.append(t)
            if not places:
                continue
            # Drop places already dominated by another placement of the same constant.
            places = [b for b in places if not any(o is not b and dom.dominates(o, b) for o in places)]
            if self.profile['zero_lca'] and is_zero and len(places) >= 2:
                lca = self.dom_lca(places)
                if lca not in self.cold and self.all_paths_hit(lca, set(places)):
                    places = [lca]
            for t in places:
                at = self.const_at.setdefault(t, [])
                if v not in at:
                    at.append(v)

    def find_stack_escapes(self):
        derive = ('ptradd', 'i2p', 'p2i', 'add', 'sub', 'and', 'or', 'phi', 'select')
        derived = {op.result for b in self.fn.blocks for op in b.ops if op.kind == 'alloca'}
        changed = True
        while changed:
            changed = False
            for b in self.fn.blocks:
                for op in b.ops:
                    if op.kind in derive and op.results and op.result not in derived and any(a in derived for a in op.args):
                        derived.add(op.result)
                        changed = True
        for b in self.fn.blocks:
            for op in b.ops + [b.term]:
                for i, a in enumerate(op.args):
                    if a not in derived or op.kind in derive or op.kind == 'icmp':
                        continue
                    if op.kind in ('load', 'store', 'memset') and i == 0 or op.kind == 'memcpy' and i < 2:
                        continue
                    if op.kind == 'vop' and op.attrs.get('memory') and self.vop_address_index(op) == i:
                        continue
                    return True
        return False

    def const_reg(self, v):
        targets = self.const_targets.get(v)
        if not targets:
            return None
        b = self.fn_block
        while b is not None:
            r = targets.get(b)
            if r is not None:
                return r
            b = self.dom.parent(b)
        return None

    def select_params(self):
        self.block = self.mf.entry
        self.param_reg = {}
        gi = vi = 0
        for p in self.fn.params:
            if p.ty.is_vec:
                r = self.define(p)
                self.emit('vmovdqa' if self.vex else 'movdqa', Reg(r.r, p.ty.bits), Reg('v%d' % vi, p.ty.bits), acc='w r', kind='copy')
                vi += 1
            else:
                r = self.define(p)
                self.param_reg[p] = mir.abi.args[gi]
                if p.ty.bits <= 32:
                    self.emit('mov', Reg(r.r, 32), Reg(mir.abi.args[gi], 32), acc='w r', kind='copy')
                else:
                    self.emit('mov', Reg(r.r, 64), Reg(mir.abi.args[gi], 64), acc='w r', kind='copy')
                gi += 1
        ret_idx = self.fn.attrs.get('returns_param')
        if ret_idx is not None and 0 <= ret_idx < len(self.fn.params):
            rv = self.vregs.get(self.fn.params[ret_idx])
            if rv is not None and not self.fn.params[ret_idx].ty.is_vec:
                self.mf.prefer_gpr = {rv: ['rax']}

    def phi_copies(self, b):
        moves = []
        for s in b.succs:
            for phi in s.phis():
                v = phi.incoming(b)
                dst = self.vregs[phi.result]
                if v.op.kind == 'undef':
                    continue
                if v.const is not None and not v.ty.is_vec:
                    moves.append((dst, ('imm', v), phi.ty))
                else:
                    src = self.vreg(v)
                    if src is not dst:
                        moves.append((dst, ('reg', src), phi.ty))
        if not moves:
            return
        pending = list(moves)
        done = []
        while pending:
            srcs = {s[1] for _, s, _ in pending if s[0] == 'reg'}
            ready = [m for m in pending if m[0] not in srcs]
            if not ready:
                dst, src, ty = pending[0]
                tmp = self.new('vec' if ty.is_vec else 'gpr')
                self.copy(tmp, src, ty)
                pending[0] = (dst, ('reg', tmp), ty)
                continue
            for m in ready:
                self.copy(m[0], m[1], m[2])
                pending.remove(m)

    def copy(self, dst, src, ty):
        if src[0] == 'imm':
            r = self.materialize_into(dst, src[1])
            return
        if ty.is_vec:
            self.emit('vmovdqa' if self.vex else 'movdqa', Reg(dst, ty.bits), Reg(src[1], ty.bits), acc='w r', kind='copy')
        else:
            bits = 64 if ty.bits > 32 else 32
            self.emit('mov', Reg(dst, bits), Reg(src[1], bits), acc='w r', kind='copy')
            if bits == 32:
                self.clean32.add(dst)

    def materialize_into(self, dst, v):
        c, bits = v.const, v.ty.bits
        if bits <= 32 or c < (1 << 32):
            self.emit('mov', Reg(dst, 32), Imm(c & 0xffffffff, 32), acc='w r')
            self.clean32.add(dst)
        elif -(1 << 31) <= ir.signed(c, 64) < 0:
            self.emit('mov', Reg(dst, 64), Imm(ir.signed(c, 64), 32), acc='w r')
        else:
            self.emit('movabs', Reg(dst, 64), Imm(ir.signed(c, 64), 64), acc='w r')


    def terminator(self, t):
        k = t.kind
        if k == 'jmp':
            self.emit('jmp', Label(self.block_of[t.targets[0]]), kind='jmp')
        elif k == 'br':
            yes, no = (self.block_of[x] for x in t.targets)
            self.branch(t.args[0], yes, no, t.attrs.get('weights'))
        elif k == 'ret':
            if getattr(self.block, 'tail', False):
                return
            if t.args:
                v = t.args[0]
                if v.ty.is_vec:
                    self.emit('vmovdqa' if self.vex else 'movdqa', Reg('v0', v.ty.bits), self.reg(v), acc='w r', kind='copy')
                else:
                    bits = 64 if v.ty.bits > 32 else 32
                    if self.imm_ok(v):
                        self.materialize_into('rax', v)
                    else:
                        self.emit('mov', Reg('rax', bits), self.reg(v, bits), acc='w r', kind='copy')
            self.emit('ret', kind='ret')
        elif k == 'unreachable':
            self.emit('ud2', kind='trap')
        else:
            raise Unsupported('terminator ' + k)

    def branch(self, v, yes, no, weights):
        op = v.op
        if op in self.skip and op.kind == 'xor' and v.ty is I1:
            self.branch(op.args[0], no, yes, weights[::-1] if weights else None)
            return
        if op in self.skip and op.kind in ('and', 'or') and v.ty is I1:
            a, b = op.args
            mid = self.mf.block(self.block.name + '.c')
            mid.only_pred = self.block
            if op.kind == 'and':
                self.branch(a, mid, no, weights)
            else:
                self.branch(a, yes, mid, weights)
            self.block = mid
            self.branch(b, yes, no, weights)
            return
        cc = self.condition(v)
        ins = self.emit('j', Label(yes), cc=cc, kind='jcc')
        ins.ops.append(Label(no))
        self.block.succs = [yes, no]
        self.block.weights = weights

    def condition(self, v):
        op = v.op
        if op.kind == 'icmp' and op.args[1].const is not None and op.args[0].op.kind == 'vop' and op.args[0].op in self.skip:
            cc = self.string_flags(op.args[0].op)
            want = op.args[1].const
            if op.attrs['pred'] == 'eq':
                return cc if want == 1 else INVERT_CC[cc]
            return INVERT_CC[cc] if want == 1 else cc
        if op.kind == 'icmp' and op in self.skip:
            if op in self.cmp_ins:
                ins = self.cmp_ins[op]
                for later in reversed(self.block.ins):
                    if later is ins:
                        return self.cmp_cc[op]
                    if later.op in FLAG_WRITERS or FLAGS in later.imp_def or later.kind in ('call', 'cmp'):
                        break
            cc = self.compare(op)
            if self.block.ins and self.block.ins[-1].kind == 'cmp':
                self.cmp_ins[op], self.cmp_cc[op] = self.block.ins[-1], cc
            return cc
        if op.kind == 'icmp' and op.block is self.fn_block and op in self.cmp_ins:
            ins = self.cmp_ins[op]
            for later in reversed(self.block.ins):
                if later is ins:
                    return self.cmp_cc[op]
                if later.op in FLAG_WRITERS or FLAGS in later.imp_def or later.kind in ('call', 'cmp'):
                    break
            return self.compare(op)
        if op.kind == 'vop' and op in self.skip:
            return self.string_flags(op)
        r = self.reg(v, 8)
        self.emit('test', r, r, acc='r r', kind='cmp')
        return 'ne'

    def compare(self, op):
        a, b = op.args
        pred = op.attrs['pred']
        bits = max(a.ty.bits, 8)
        if self.fn.attrs.get('string_flags'):
            if b.const == 16 and pred in ('ult', 'uge', 'ne', 'eq') and a.op.kind == 'vop' and a.op.attrs['name'] == 'cmpistri' and self.flags_of('c', *a.op.args):
                return 'b' if pred in ('ult', 'ne') else 'ae'
        elif a.op.kind == 'vop' and a.op.attrs['name'] == 'cmpistri' and b.const == 16 and pred in ('ult', 'uge') \
                and a.op in self.cmp_ins and a.op.block is self.fn_block:
            ins = self.cmp_ins[a.op]
            for later in reversed(self.block.ins):
                if later is ins:
                    return 'b' if pred == 'ult' else 'ae'
                if later.op in FLAG_WRITERS or FLAGS in later.imp_def or later.kind in ('call', 'cmp'):
                    break
        if a in self.kview and pred in ('eq', 'ne') and b.const == 0 and a in self.vregs:
            r = Reg(self.vregs[a], 64 if a.ty.bits > 32 else 32)
            self.emit('test', r, r, acc='r r', kind='cmp')
            return 'e' if pred == 'eq' else 'ne'
        if a in self.kview and pred in ('eq', 'ne') and b.const in (0, a.ty.mask):
            k = Reg(self.kview[a], a.ty.bits)
            self.emit('kortest' + KSUFFIX[a.ty.bits], k, k, acc='r r', kind='cmp')
            if b.const == 0:
                return 'e' if pred == 'eq' else 'ne'
            return 'b' if pred == 'eq' else 'ae'
        if b.const == 0 and pred in ('eq', 'ne') and self.zero_flag_set(a):
            return 'e' if pred == 'eq' else 'ne'
        if a.op in self.skip and a.op.kind == 'load' and a not in self.vregs and not self.imm_ok(b):
            a, b, pred = b, a, SWAP[pred]
        if pred in ('eq', 'ne') and a.op.kind == 'and' and len(a.uses) == 1 and a.op.block is not None and a.op not in self.skip \
                and b.const is not None and b.const == a.op.args[1].const and self.imm_ok(b) and a.op.args[1].const != 0:
            x = a.op.args[0]
            t = Reg(self.new('gpr'), bits)
            self.emit('mov', t, self.reg(x, bits), acc='w r', kind='copy')
            self.emit('not', t, acc='rw')
            self.emit('test', t, self.imm(b), acc='r r', kind='cmp')
            return 'e' if pred == 'eq' else 'ne'
        if b.const == 0 and pred in ('eq', 'ne'):
            inner = a.op
            if inner.kind == 'and' and len(a.uses) == 1 and inner.block is not None and inner in self.skip:
                x, y = inner.args
                if self.imm_ok(x) and not self.imm_ok(y):
                    x, y = y, x
                if self.imm_ok(y):
                    tbits = 32 if bits == 64 and 0 <= y.const < (1 << 31) else bits
                    self.emit('test', self.operand(x, tbits, allow_imm=False), Imm(y.const, 32) if tbits == 32 else self.imm(y), acc='r r', kind='cmp')
                else:
                    other = self.operand(y, bits, allow_imm=False)
                    if isinstance(other, Mem):
                        self.emit('test', other, self.reg(x, bits), acc='r r', kind='cmp')
                    else:
                        self.emit('test', self.reg(x, bits), other, acc='r r', kind='cmp')
                return 'e' if pred == 'eq' else 'ne'
            if a.op in self.skip and a.op.kind == 'load' and a not in self.vregs:
                self.emit('cmp', self.mem_operand(a.op.args[0], a.ty.size), Imm(0, min(bits, 32)), acc='r r', kind='cmp')
                return 'e' if pred == 'eq' else 'ne'
            r = self.operand(a, bits, allow_imm=False, allow_mem=False)
            self.emit('test', r, r, acc='r r', kind='cmp')
            return 'e' if pred == 'eq' else 'ne'
        if self.imm_ok(b):
            if bits == 64 and 0 <= b.const < (1 << 31) and a in self.vregs and self.vregs[a] in self.clean32 and pred in ('eq', 'ne', 'ult', 'ule', 'ugt', 'uge'):
                bits = 32
            imm = self.imm(b) if bits != 32 else Imm(b.const, 32)
            self.emit('cmp', self.operand(a, bits, allow_imm=False), imm, acc='r r', kind='cmp')
        else:
            self.emit('cmp', self.operand(a, bits, allow_imm=False, allow_mem=False), self.operand(b, bits, allow_imm=False), acc='r r', kind='cmp')
        return CC_OF[pred]

    def zero_flag_set(self, v):
        r = self.vregs.get(v)
        if r is None or v.op.block is not self.fn_block:
            return False
        for ins in reversed(self.block.ins):
            if any(isinstance(o, Reg) and o.r is r and 'w' in a for o, a in zip(ins.ops, ins.acc)):
                return ins.op in ZERO_FLAG and (ins.op not in ('shl', 'shr', 'sar'))
            if ins.op in FLAG_WRITERS or FLAGS in ins.imp_def or ins.kind in ('call', 'cmp'):
                return False
        return False

    def dies_at(self, v, op):
        at = self.uses_at[op]
        return all(u is op or self.uses_at.get(u, (None, 0))[0] is at[0] and self.uses_at[u][1] < at[1] for u in v.uses)

    def only_pred(self, mb):
        if mb.only_pred is not None:
            return mb.only_pred
        b = mb.source
        if b is not None and self.block_of.get(b) is mb and len(self.preds.get(b, ())) == 1:
            return self.last_mblock.get(self.preds[b][0])
        return None

    def string_source(self, flag, a, b, imm, save=True):
        mb, chain, clobbered = self.block, [], False
        cc = {'a': 'a', 'c': 'b', 'z': 'e'}[flag]
        while mb is not None and len(chain) < 8:
            for at in range(len(mb.ins) - 1, -1, -1):
                later = mb.ins[at]
                if later in self.str_key:
                    pa, pb, pimm = self.str_key[later]
                    if flag == 'z' and pb is b and (pimm ^ imm.const) & 1 == 0 or pa is a and pb is b and (pimm ^ imm.const) & 0x3f == 0:
                        if not clobbered:
                            for c in chain:
                                c.flags_out = True
                            return 'live', cc
                        if not save or mb.loop_depth > self.block.loop_depth:
                            return None
                        key = (later, cc)
                        if key not in self.saved_flags:
                            r = Reg(self.new('gpr'), 8)
                            mb.ins.insert(at + 1, Ins('set', [r], 'w', cc=cc, kind='setcc'))
                            self.saved_flags[key] = r
                        return 'saved', self.saved_flags[key]
                    clobbered = True
                elif later.op in FLAG_WRITERS or FLAGS in later.imp_def or later.kind in ('call', 'cmp'):
                    clobbered = True
            mb = self.only_pred(mb)
            chain.append(mb)
        return None

    def flags_of(self, flag, a, b, imm):
        return self.string_source(flag, a, b, imm, save=False) is not None

    def string_flags(self, op):
        name = op.attrs['name']
        if name == 'cmpflag' or name in ('cmpistra', 'cmpistrc', 'cmpistrz') and self.fn.attrs.get('string_flags'):
            flag = op.attrs['flag'] if name == 'cmpflag' else name[-1]
            a, b, imm = op.args[-3:]
            got = self.string_source(flag, a, b, imm)
            if got is None:
                self.pcmpistr(op, 'pcmpistri', [a, b, imm])
                return {'a': 'a', 'c': 'b', 'z': 'e'}[flag]
            if got[0] == 'saved':
                self.emit('test', got[1], got[1], acc='r r', kind='cmp')
                return 'ne'
            return got[1]
        if name == 'testz':
            a, b = op.args
            self.emit('vptest' if self.vex else 'ptest', self.reg(a), self.operand(b, allow_imm=False), acc='r r', kind='cmp')
            return 'e'
        self.pcmpistr(op, 'pcmpistri', op.args)
        return {'cmpistra': 'a', 'cmpistrc': 'b', 'cmpistrz': 'e'}[name]

    def pcmpistr(self, op, mnemonic, args):
        a, b, imm = args
        m = ('v' if self.vex else '') + mnemonic
        ins = self.emit(m, self.reg(a), self.operand(b, allow_imm=False), Imm(imm.const & 0xff, 8), acc='r r r')
        ins.imp_def = {'rcx'} if mnemonic == 'pcmpistri' else {'v0'}
        ins.imp_def.add(FLAGS)
        self.str_key[ins] = (a, b, imm.const)
        return ins


    def select(self, op):
        k = op.kind
        method = getattr(self, 'sel_' + k, None)
        if method is None:
            raise Unsupported('%s: no selection for %s' % (self.fn.name, k))
        method(op)

    def sel_alloca(self, op):
        align = op.attrs.get('align', 1)
        frame = mir.abi.stack_align
        if align > frame:
            slot = self.slots[op] = self.mf.slot(op.attrs['size'] + align - frame, frame)
            t = self.new('gpr')
            self.emit('lea', Reg(t, 64), Mem(8, slot=slot, disp=align - 1), acc='w r')
            self.emit('and', Reg(t, 64), Imm(-align, 32), acc='rw r')
            self.vregs[op.result] = t
            return
        self.slot_of(op)
        self.addr_only.add(op)

    def sel_load(self, op):
        self.vregs[op.result] = self.select_load(op)

    def select_load(self, op):
        v = op.result
        ty = v.ty
        mem = self.mem_operand(op.args[0], ty.size)
        if ty.is_vec:
            r = self.new('vec')
            aligned = op.attrs.get('align', 1) >= ty.size
            self.emit(self.vmov_load(ty.bits, aligned), Reg(r, ty.bits), mem, acc='w r')
            return r
        r = self.new('gpr')
        if ty.bits == 8:
            self.emit('movzb', Reg(r, 32), mem, acc='w r')
            self.clean32.add(r)
            self.zext_ok.add(r)
        elif ty.bits == 16:
            self.emit('movzw', Reg(r, 32), mem, acc='w r')
            self.clean32.add(r)
            self.zext_ok.add(r)
        else:
            self.emit('mov', Reg(r, ty.bits), mem, acc='w r')
            if ty.bits == 32:
                self.clean32.add(r)
        return r

    def sel_store(self, op):
        addr, v = op.args
        ty = v.ty
        mem = self.mem_operand(addr, ty.size)
        if op in self.rmw:
            o, x = self.rmw[op]
            bits = ty.bits
            other = self.imm(x) if self.imm_ok(x) and bits <= 32 or x.const is not None and bits == 64 and self.imm_ok(x) else self.reg(x, bits)
            self.emit(ARITH[o.kind], mem, other, acc='rw r')
            return
        if ty.is_vec:
            aligned = op.attrs.get('align', 1) >= ty.size
            self.emit(self.vmov_load(ty.bits, aligned), mem, self.reg(v), acc='w r')
            return
        bits = max(ty.bits, 8)
        if self.imm_ok(v) and bits <= 64:
            self.emit('mov', mem, Imm(ir.signed(v.const, min(bits, 32)) if bits <= 32 else ir.signed(v.const, 64), min(bits, 32)), acc='w r')
        else:
            self.emit('mov', mem, self.reg(v, bits), acc='w r')

    def sel_memset(self, op):
        addr, value, n = op.args
        if n.const is None or value.const is None:
            raise Unsupported('memset with a variable size or value')
        size, byte = n.const, value.const & 0xff
        done = 0
        width = 32 if self.vex and size >= 32 else 16
        while done < size:
            chunk = min(width, size - done)
            if chunk >= 16:
                chunk = width if size - done >= width else 16
                vbytes = bytes([byte]) * chunk
                vt = ir.Ty('v', chunk * 8)
                r = self.materialize(self.fn.const(vt, vbytes))
                mem = self.mem_operand(addr, chunk)
                mem.disp += done
                self.emit(self.vmov_load(chunk * 8, False), mem, Reg(r, chunk * 8), acc='w r')
            else:
                chunk = 8 if chunk >= 8 else 4 if chunk >= 4 else 2 if chunk >= 2 else 1
                value64 = int.from_bytes(bytes([byte]) * chunk, 'little')
                mem = self.mem_operand(addr, chunk)
                mem.disp += done
                if chunk == 8 and not -(1 << 31) <= ir.signed(value64, 64) < (1 << 31):
                    t = self.new('gpr')
                    self.emit('movabs', Reg(t, 64), Imm(ir.signed(value64, 64), 64), acc='w r')
                    self.emit('mov', mem, Reg(t, 64), acc='w r')
                else:
                    self.emit('mov', mem, Imm(ir.signed(value64, chunk * 8) if chunk < 8 else ir.signed(value64, 64), min(chunk * 8, 32)), acc='w r')
            done += chunk

    def sel_memcpy(self, op):
        dst, src, n = op.args
        if n.const is None:
            raise Unsupported('memcpy with a variable size')
        size, done = n.const, 0
        if size >= 128 and size % 8 == 0:
            self.emit('mov', Reg('rdi', 64), Reg(self.vreg(dst), 64), acc='w r', kind='copy')
            self.emit('mov', Reg('rsi', 64), Reg(self.vreg(src), 64), acc='w r', kind='copy')
            self.emit('mov', Reg('rcx', 32), Imm(size // 8, 32), acc='w r')
            ins = self.emit('movsq', rep='rep')
            ins.imp_use, ins.imp_def = {'rdi', 'rsi', 'rcx'}, {'rdi', 'rsi', 'rcx'}
            ins.kind = 'string'
            return
        while done < size:
            chunk = 32 if self.vex and size - done >= 32 else 16 if size - done >= 16 else 8 if size - done >= 8 else 4 if size - done >= 4 else 2 if size - done >= 2 else 1
            s, d = self.mem_operand(src, chunk), self.mem_operand(dst, chunk)
            s.disp += done
            d.disp += done
            if chunk >= 16:
                r = self.new('vec')
                self.emit(self.vmov_load(chunk * 8, False), Reg(r, chunk * 8), s, acc='w r')
                self.emit(self.vmov_load(chunk * 8, False), d, Reg(r, chunk * 8), acc='w r')
            else:
                r = self.new('gpr')
                bits = chunk * 8
                self.emit('movzb' if bits == 8 else 'movzw' if bits == 16 else 'mov', Reg(r, max(bits, 32)), s, acc='w r')
                self.emit('mov', d, Reg(r, bits), acc='w r')
            done += chunk


    def sel_add(self, op):
        self.arith(op)

    def sel_sub(self, op):
        self.arith(op)

    def sel_and(self, op):
        self.arith(op)

    def sel_or(self, op):
        self.arith(op)

    def sel_xor(self, op):
        self.arith(op)

    def arith(self, op):
        if op.ty.is_vec:
            self.vector_logic(op)
            return
        a, b = op.args
        k = op.kind
        if (k == 'or' and self.evex and op.ty.bits in KSUFFIX
                and a in self.kview and b in self.kview
                and a not in self.vregs and b not in self.vregs):
            kd = self.new('mask')
            self.kview[op.result] = kd
            self.emit('kor' + KSUFFIX[op.ty.bits], Reg(kd, op.ty.bits),
                      Reg(self.kview[a], op.ty.bits), Reg(self.kview[b], op.ty.bits), acc='w r r')
            self._maybe_kmov(op, kd)
            return
        bits = 8 if op.ty is I1 else 64 if op.ty.bits == 64 else 32
        dst = self.define(op.result)
        dst = Reg(dst.r, bits)
        if k == 'sub' and a.const == 0:
            self.emit('mov', dst, self.reg(b, bits), acc='w r', kind='copy')
            self.emit('neg', dst, acc='rw')
            return
        if k == 'xor' and b.const is not None and b.const == op.ty.mask and op.ty.bits >= 8:
            self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
            self.emit('not', dst, acc='rw')
            return
        if k in ('xor', 'and') and self.bmi and bits >= 32:
            for x, sub_v in ((a, b), (b, a)):
                if sub_v.op.kind == 'add' and sub_v.op.args[1].const == op.ty.mask and sub_v.op.args[0] is x and len(sub_v.uses) == 1:
                    self.emit('blsmsk' if k == 'xor' else 'blsr', dst, self.reg(x, bits), acc='w r')
                    if bits == 32:
                        self.clean32.add(dst.r)
                    return
                if k == 'and' and sub_v.op.kind == 'sub' and sub_v.op.args[0].const == 0 and sub_v.op.args[1] is x and len(sub_v.uses) == 1:
                    self.emit('blsi', dst, self.reg(x, bits), acc='w r')
                    if bits == 32:
                        self.clean32.add(dst.r)
                    return
        if k == 'and':
            bm = self.bzhi_match(op)
            if bm is not None:
                m, n, _, _ = bm
                self.emit('bzhi', dst, self.operand(m, bits, allow_imm=False), self.count(n, bits, 255), acc='w r r')
                if bits == 32:
                    self.clean32.add(dst.r)
                return
        if k in ('or', 'xor') and bits == 64 and b.const is not None and is_pow2(b.const) and not self.imm_ok(b):
            self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
            self.emit('bts' if k == 'or' else 'btc', dst, Imm(b.const.bit_length() - 1, 8), acc='rw r')
            return
        if k in ('or', 'xor') and b.op in self.skip and b.op.kind == 'shl':
            self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
            self.emit('bts' if k == 'or' else 'btc', dst, self.count(b.op.args[1], bits), acc='rw r')
            return
        if k == 'and' and bits == 64 and b.const is not None and b.const < (1 << 31):
            dst = Reg(dst.r, 32)
            self.emit('mov', dst, self.reg(a, 32), acc='w r', kind='copy')
            self.emit('and', dst, Imm(b.const, 32), acc='rw r')
            self.clean32.add(dst.r)
            return
        tested = any(u.kind == 'icmp' and u.args[0] is op.result and u.args[1].const == 0 and u.attrs['pred'] in ('eq', 'ne')
                     and self.uses_at[u][0] is op.block for u in op.result.uses)
        if k == 'add' and bits >= 32 and not tested:
            for x, y in ((a, b), (b, a)):
                if y.op.kind == 'shl' and y.op.args[1].const in (1, 2, 3) and len(y.uses) == 1 and y.op.block is op.block and x.const is None:
                    self.emit('lea', dst, Mem(bits // 8, base=self.vreg(x), index=self.vreg(y.op.args[0]), scale=1 << y.op.args[1].const), acc='w r', kind='lea')
                    return
        if k == 'add' and b.const is None and bits >= 32 and not (b.op in self.skip and b.op.kind == 'load'):
            self.emit('lea', dst, Mem(bits // 8, base=self.vreg(a), index=self.vreg(b)), acc='w r', kind='lea')
            return
        if k == 'add' and self.imm_ok(b) and bits >= 32 and b.const != 0 and b.op.kind == 'const' and not tested:
            self.emit('lea', dst, Mem(bits // 8, base=self.vreg(a), disp=ir.signed(b.const, bits)), acc='w r', kind='lea')
            return
        if k in ('add', 'and', 'or', 'xor') and b.const is None and not (b.op in self.skip and b.op.kind == 'load') \
                and self.dies_at(b, op) and not self.dies_at(a, op):
            a, b = b, a
        self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
        self.emit(ARITH[k], dst, self.operand(b, bits), acc='rw r')

    def vector_logic(self, op):
        a, b = op.args
        name = op.kind
        legacy, vex = VOP2[name]
        dst = self.define(op.result)
        if self.vex:
            self.emit(vex, dst, self.reg(a), self.vop_operand(b), acc='w r r')
        else:
            if not (b.op in self.skip and b.op.kind == 'load') and b.const is None and self.dies_at(b, op) and not self.dies_at(a, op):
                a, b = b, a
            self.emit('movdqa', dst, self.reg(a), acc='w r', kind='copy')
            self.emit(legacy, dst, self.vop_operand(b), acc='rw r')

    def sel_mul(self, op):
        a, b = op.args
        bits = 64 if op.ty.bits == 64 else 32
        dst = Reg(self.define(op.result).r, bits)
        if self.imm_ok(b):
            self.emit('imul', dst, self.reg(a, bits), self.imm(b), acc='w r r')
        else:
            self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
            self.emit('imul', dst, self.operand(b, bits, allow_imm=False), acc='rw r')

    def count(self, b, bits, keep=None):
        keep = bits - 1 if keep is None else keep
        v = b
        while v.op.kind in ('trunc', 'zext') and v.ty.bits >= 8 and v.op.args[0].ty.bits >= 8 and not v.op.args[0].ty.is_vec:
            v = v.op.args[0]
        if v.op.kind == 'and' and v.op.args[1].const is not None and v.op.args[1].const & keep == keep:
            v = v.op.args[0]
        if v.op.kind == 'shl' and v.op.args[1].const in (1, 2, 3) and v.op.args[0].op.kind == 'and' and v.op.args[0].op.args[1].const is not None \
                and len(v.uses) == 1 and len(v.op.args[0].uses) == 1:
            k, m = v.op.args[1].const, v.op.args[0].op.args[1].const
            if (m << k) & keep == keep & ~((1 << k) - 1):
                t = self.new('gpr')
                self.emit('lea', Reg(t, bits), Mem(bits // 8, index=self.vreg(v.op.args[0].op.args[0]), scale=1 << k), acc='w r', kind='lea')
                return Reg(t, bits)
        return self.reg(v, bits)

    def shift(self, op, legacy, bmi):
        a, b = op.args
        bits = 64 if op.ty.bits == 64 else 32
        dst = Reg(self.define(op.result).r, bits)
        if b.const is not None:
            self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
            self.emit(legacy, dst, Imm(b.const & (bits - 1), 8), acc='rw r')
            return
        if self.bmi:
            self.emit(bmi, dst, self.operand(a, bits, allow_imm=False), self.count(b, bits), acc='w r r')
            return
        self.emit('mov', Reg('rcx', 32), self.count(b, 32), acc='w r', kind='copy')
        self.emit('mov', dst, self.reg(a, bits), acc='w r', kind='copy')
        ins = self.emit(legacy, dst, Reg('rcx', 8), acc='rw r')

    def sel_shl(self, op):
        self.shift(op, 'shl', 'shlx')

    def sel_lshr(self, op):
        if op.ty.bits < 32:
            a, b = op.args
            t = self.new('gpr')
            self.emit('movzb' if op.ty.bits == 8 else 'movzw', Reg(t, 32), self.reg(a, op.ty.bits), acc='w r')
            self.clean32.add(t)
            dst = Reg(self.define(op.result).r, 32)
            if b.const is not None:
                self.emit('mov', dst, Reg(t, 32), acc='w r', kind='copy')
                self.emit('shr', dst, Imm(b.const & 31, 8), acc='rw r')
            elif self.bmi:
                self.emit('shrx', dst, Reg(t, 32), self.reg(b, 32), acc='w r r')
            else:
                self.emit('mov', Reg('rcx', 32), self.reg(b, 32), acc='w r', kind='copy')
                self.emit('mov', dst, Reg(t, 32), acc='w r', kind='copy')
                self.emit('shr', dst, Reg('rcx', 8), acc='rw r')
            return
        self.shift(op, 'shr', 'shrx')

    def sel_ashr(self, op):
        if op.ty.bits < 32:
            a, b = op.args
            t = self.new('gpr')
            self.emit('movsb' if op.ty.bits == 8 else 'movsw', Reg(t, 32), self.reg(a, op.ty.bits), acc='w r')
            dst = Reg(self.define(op.result).r, 32)
            if b.const is not None:
                self.emit('mov', dst, Reg(t, 32), acc='w r', kind='copy')
                self.emit('sar', dst, Imm(b.const & 31, 8), acc='rw r')
            elif self.bmi:
                self.emit('sarx', dst, Reg(t, 32), self.reg(b, 32), acc='w r r')
            else:
                self.emit('mov', Reg('rcx', 32), self.reg(b, 32), acc='w r', kind='copy')
                self.emit('mov', dst, Reg(t, 32), acc='w r', kind='copy')
                self.emit('sar', dst, Reg('rcx', 8), acc='rw r')
            return
        self.shift(op, 'sar', 'sarx')

    def division(self, op):
        a, b = op.args
        bits = 64 if op.ty.bits == 64 else 32
        signed_ = op.kind in ('sdiv', 'srem')
        self.emit('mov', Reg('rax', bits), self.reg(a, bits), acc='w r', kind='copy')
        if signed_:
            self.emit('cqto' if bits == 64 else 'cltd', imp_def={'rdx'}, imp_use={'rax'})
        else:
            self.emit('xor', Reg('rdx', 32), Reg('rdx', 32), acc='w r', kind='zero')
        d = self.reg(b, bits)
        ins = self.emit('idiv' if signed_ else 'div', d, acc='r')
        ins.imp_use, ins.imp_def = {'rax', 'rdx'}, {'rax', 'rdx', FLAGS}
        dst = Reg(self.define(op.result).r, bits)
        self.emit('mov', dst, Reg('rax' if op.kind in ('udiv', 'sdiv') else 'rdx', bits), acc='w r', kind='copy')

    sel_udiv = sel_sdiv = sel_urem = sel_srem = division

    def sel_icmp(self, op):
        cc = self.compare(op)
        self.cmp_ins[op], self.cmp_cc[op] = self.block.ins[-1], cc
        dst = self.define(op.result)
        self.emit('set', Reg(dst.r, 8), cc=cc, acc='w', kind='setcc')
        self.mf.setcc_defs = getattr(self.mf, 'setcc_defs', set()) | {dst.r}

    def sel_zext(self, op):
        a = op.args[0]
        src_bits, dst_bits = a.ty.bits, op.ty.bits
        if a.ty is I1:
            if a.op.kind == 'icmp' and a.op in self.skip:
                dst = Reg(self.define(op.result).r, 32)
                self.emit('xor', dst, dst, acc='w r', kind='zero')
                cc = self.condition(a)
                self.emit('set', Reg(dst.r, 8), cc=cc, acc='rw', kind='setcc')
                return
            dst = Reg(self.define(op.result).r, 32)
            self.emit('movzb', dst, self.reg(a, 8), acc='w r')
            return
        if a.op in self.skip and a.op.kind == 'load' and a not in self.vregs:
            mem = self.mem_operand(a.op.args[0], a.ty.size)
            dst = self.define(op.result)
            if src_bits == 8:
                self.emit('movzb', Reg(dst.r, 32), mem, acc='w r')
            elif src_bits == 16:
                self.emit('movzw', Reg(dst.r, 32), mem, acc='w r')
            else:
                self.emit('mov', Reg(dst.r, 32), mem, acc='w r')
            self.clean32.add(dst.r)
            return
        src = self.vreg(a)
        if src_bits == 32:
            if src in self.clean32:
                self.vregs[op.result] = src
            else:
                dst = Reg(self.define(op.result).r, 32)
                self.emit('mov', dst, Reg(src, 32), acc='w r', kind='copy32')
            return
        if (src in self.zext_ok and a.op.kind not in ('trunc', 'phi')) or a in self.narrow_zext_ok:
            self.vregs[op.result] = src
            if dst_bits == 32:
                self.clean32.add(src)
            return
        dst = self.define(op.result)
        self.emit('movzb' if src_bits == 8 else 'movzw', Reg(dst.r, 32), Reg(src, src_bits), acc='w r')
        self.clean32.add(dst.r)

    def sel_sext(self, op):
        a = op.args[0]
        src_bits, dst_bits = a.ty.bits, op.ty.bits
        dst = self.define(op.result)
        if a.op in self.skip and a.op.kind == 'load' and a not in self.vregs:
            mem = self.mem_operand(a.op.args[0], a.ty.size)
            m = {8: 'movsb', 16: 'movsw', 32: 'movslq'}[src_bits]
            self.emit(m, Reg(dst.r, dst_bits if dst_bits == 64 else 32), mem, acc='w r')
            return
        m = {8: 'movsb', 16: 'movsw', 32: 'movslq'}[src_bits]
        self.emit(m, Reg(dst.r, dst_bits if dst_bits == 64 else 32), self.reg(a, src_bits), acc='w r')

    def sel_trunc(self, op):
        self.vregs[op.result] = self.vreg(op.args[0])

    def sel_p2i(self, op):
        self.vregs[op.result] = self.vreg(op.args[0])

    def sel_i2p(self, op):
        self.vregs[op.result] = self.vreg(op.args[0])

    def sel_ptradd(self, op):
        dst = self.define(op.result)
        self.emit('lea', dst, self.address_of_ptradd(op), acc='w r', kind='lea')

    def address_of_ptradd(self, op):
        a, b = op.args
        base = self.vreg(a)
        if b.const is not None:
            return Mem(8, base=base, disp=ir.signed(b.const, 64))
        if b.op in self.addr_only and b.op.kind == 'shl':
            return Mem(8, base=base, index=self.vreg(b.op.args[0]), scale=1 << b.op.args[1].const)
        if b.op in self.addr_only and b.op.kind == 'mul':
            return Mem(8, base=base, index=self.vreg(b.op.args[0]), scale=b.op.args[1].const)
        return Mem(8, base=base, index=self.vreg(b))

    def sel_select(self, op):
        c, a, b = op.args
        bits = 64 if op.ty.bits == 64 else 32
        dst = Reg(self.define(op.result).r, bits)
        if self.imm_ok(b):
            self.materialize_into(dst.r, b)
        else:
            self.emit('mov', dst, self.reg(b, bits), acc='w r', kind='copy')
        if self.imm_ok(a):
            t = self.materialize(a)
            true_reg = Reg(t, bits)
        else:
            true_reg = self.reg(a, bits)
        cc = self.condition(c)
        self.emit('cmov', dst, true_reg, cc=cc, acc='rw r')

    def sel_cttz(self, op):
        a = op.args[0]
        bits = 64 if a.ty.bits == 64 else 32
        dst = Reg(self.define(op.result).r, bits)
        src = self.operand(a, bits, allow_imm=False)
        if self.bmi or op.attrs.get('zero_undef'):
            self.emit('tzcnt', dst, src, acc='w r')
        else:
            self.emit('bsf', dst, src, acc='w r')
            if not op.attrs.get('zero_undef'):
                t = self.new('gpr')
                self.emit('mov', Reg(t, 32), Imm(bits, 32), acc='w r')
                self.emit('cmov', dst, Reg(t, bits), cc='e', acc='rw r')
        if bits == 32:
            self.clean32.add(dst.r)

    def sel_bsr(self, op):
        a = op.args[0]
        bits = 64 if a.ty.bits == 64 else 32
        dst = Reg(self.define(op.result).r, bits)
        self.emit('bsr', dst, self.operand(a, bits, allow_imm=False), acc='w r')
        self.clean32.add(dst.r)

    def sel_bzhi(self, op):
        a, n = op.args
        bits = 64 if op.ty.bits == 64 else 32
        dst = Reg(self.define(op.result).r, bits)
        self.emit('bzhi', dst, self.operand(a, bits, allow_imm=False), self.count(n, bits, 255), acc='w r r')
        if bits == 32:
            self.clean32.add(dst.r)

    def call_key_of(self, callee):
        op = callee.op
        if op.kind == 'sym':
            return op.attrs['name']
        if op.kind == 'load' and self.table_slots:
            addr = op.args[0].op
            off = None
            if addr.kind == 'sym' and addr.attrs['name'] == 'str_table':
                off = 0
            elif addr.kind == 'ptradd':
                p, delta = addr.args
                if p.op.kind == 'sym' and p.op.attrs['name'] == 'str_table':
                    if delta.const is not None:
                        off = delta.const
                    elif delta.op.kind == 'add' and delta.op.args[1].const is not None:
                        off = delta.op.args[1].const
                elif p.op.kind == 'ptradd' and p.op.args[0].op.kind == 'sym' \
                        and p.op.args[0].op.attrs['name'] == 'str_table' and p.op.args[1].const is not None:
                    off = p.op.args[1].const
            if off is not None and off in self.table_slots:
                return 'str_table.' + self.table_slots[off]
        return None

    def sel_call(self, op):
        callee = op.args[0]
        args = op.args[1:]
        gi = vi = 0
        moves = []
        for a in args:
            if a.ty.is_vec:
                moves.append(('v%d' % vi, a))
                vi += 1
            else:
                moves.append((mir.abi.args[gi], a))
                gi += 1
        if gi > 6 or vi > 8:
            raise Unsupported('%s: too many arguments in a call' % self.fn.name)
        def arg_param_regs(v):
            regs = set()
            p = self.param_reg.get(v)
            if p is not None:
                regs.add(p)
            if v.op in self.addr_only and v not in self.vregs:
                for x in v.op.args:
                    regs.update(arg_param_regs(x))
            return regs

        ordered, waiting = [], list(moves)
        while waiting:
            step = [m for m in waiting if not any(m[0] in arg_param_regs(m2[1]) and m2 is not m for m2 in waiting)] or waiting[:1]
            for m in step:
                waiting.remove(m)
            ordered.extend(step)
        moves = ordered
        for preg, a in moves:
            if a.ty.is_vec:
                self.emit('vmovdqa' if self.vex else 'movdqa', Reg(preg, a.ty.bits), self.reg(a), acc='w r', kind='copy')
            elif self.imm_ok(a):
                self.materialize_into(preg, a)
            elif a.op in self.addr_only and a.op.kind == 'ptradd' and a not in self.vregs:
                self.emit('lea', Reg(preg, 64), self.address_of_ptradd(a.op), acc='w r', kind='lea')
            else:
                bits = 64 if a.ty.bits > 32 else 32
                self.emit('mov', Reg(preg, bits), self.reg(a, bits), acc='w r', kind='copy')
        term = op.block.term
        body = op.block.ops
        tail = (body[-1] is op and term.kind == 'ret' and (not term.args or term.args[0] is op.result) and not self.stack_escapes)
        if op.attrs.get('must_tail') and not tail:
            reasons = []
            if body[-1] is not op:
                reasons.append('instructions follow call in block')
            if term.kind != 'ret':
                reasons.append('block ends with %s instead of ret' % term.kind)
            elif term.args and term.args[0] is not op.result:
                reasons.append('return value differs from call result')
            if self.stack_escapes:
                reasons.append('function has escaping stack slot')
            raise ValueError('%s: tail call in %s could not be lowered to tail jump (%s)' % (
                op.attrs['must_tail'], self.fn.name, '; '.join(reasons) or 'unknown'))
        if callee.op.kind == 'sym':
            target = Sym(callee.op.attrs['name'])
        elif callee.op.kind == 'load' and callee.op in self.skip and callee not in self.vregs:
            target = self.mem_operand(callee.op.args[0], 8)
        else:
            target = Reg(self.vreg(callee), 64)
        ckey = self.call_key_of(callee)
        ins = self.emit('jmp' if tail else 'call', target, acc='r', kind='tail' if tail else 'call', call_key=ckey)
        ins.imp_use = {preg for preg, _ in moves}
        if tail:
            self.tail_done = True
            self.block.tail = True
            return
        if self.call_clobbers is not None and ckey is not None and ckey in self.call_clobbers:
            gpr_clob = set(self.call_clobbers[ckey])
            if op.result is not None and not op.result.ty.is_vec:
                gpr_clob.add('rax')
        else:
            gpr_clob = set(mir.abi.caller_saved)
        ins.imp_def = gpr_clob | set(VEC) | set(MASK) | {FLAGS}
        if op.result is not None:
            v = op.result
            if v.ty.is_vec:
                dst = self.define(v)
                self.emit('vmovdqa' if self.vex else 'movdqa', dst, Reg('v0', v.ty.bits), acc='w r', kind='copy')
            else:
                bits = 64 if v.ty.bits > 32 else 32
                dst = Reg(self.define(v).r, bits)
                self.emit('mov', dst, Reg('rax', bits), acc='w r', kind='copy')

    def sel_asm(self, op):
        code = op.attrs['code']
        outputs, inputs = op.attrs['outputs'], op.attrs['inputs']
        if code == '':
            n_inout = sum('+' in c for c in outputs)
            for r, (c, a) in zip(op.results, zip(outputs, op.args[:n_inout])):
                self.vregs[r] = self.vreg(a)
            return
        if code == 'prefetcht0':
            self.emit('prefetcht0', self.mem_operand(op.args[0], 1), acc='r')
            return
        if code == 'rdpid':
            dst = Reg(self.define(op.results[0]).r, 64)
            self.emit('rdpid', dst, acc='w')
            return
        fixed = {'a': 'rax', 'b': 'rbx', 'c': 'rcx', 'd': 'rdx', 'D': 'rdi', 'S': 'rsi'}
        inout = [c for c in outputs if '+' in c]
        values = list(op.args)
        regs_in = []
        for c, a in zip(inout + inputs, values):
            preg = fixed[c.strip('+=&')]
            bits = 64 if a.ty.bits > 32 else 32
            if self.imm_ok(a):
                self.materialize_into(preg, a)
            else:
                self.emit('mov', Reg(preg, bits), self.reg(a, bits), acc='w r', kind='copy')
            regs_in.append(preg)
        if code == 'cpuid':
            ins = self.emit('cpuid')
            ins.imp_use, ins.imp_def = {'rax', 'rcx'}, {'rax', 'rbx', 'rcx', 'rdx'}
        elif code == 'xgetbv':
            ins = self.emit('xgetbv')
            ins.imp_use, ins.imp_def = {'rcx'}, {'rax', 'rdx'}
        elif code == 'rdtsc':
            ins = self.emit('rdtsc')
            ins.imp_use, ins.imp_def = set(), {'rax', 'rdx'}
        elif code == 'rep movsb':
            ins = self.emit('movsb', rep='rep')
            ins.imp_use, ins.imp_def = {'rdi', 'rsi', 'rcx'}, {'rdi', 'rsi', 'rcx'}
            ins.kind = 'string'
        elif code == 'rep stosb':
            ins = self.emit('stosb', rep='rep')
            ins.imp_use, ins.imp_def = {'rdi', 'rcx', 'rax'}, {'rdi', 'rcx'}
            ins.kind = 'string'
        elif code in ('sfence', 'mfence', 'lfence'):
            ins = self.emit(code)
            ins.kind = 'string'
        else:
            raise Unsupported('asm ' + code)
        for r, c in zip(op.results, outputs):
            preg = fixed[c.strip('+=&')]
            bits = 64 if r.ty.bits > 32 else 32
            dst = Reg(self.define(r).r, bits)
            self.emit('mov', dst, Reg(preg, bits), acc='w r', kind='copy')


    def vop_operand(self, v):
        if v.op.kind == 'const' and v.ty.is_vec:
            r = self.const_reg(v)
            return Reg(r, v.ty.bits) if r is not None else self.constant_operand(v.const)
        if v.op.kind == 'vop' and v.op in self.skip and v.op.attrs['name'] == 'masked_load' and v not in self.vregs:
            return self.mem_operand(v.op.args[1], v.ty.size)
        return self.operand(v, allow_imm=False)

    def sel_vop(self, op):
        name = op.attrs['name']
        args = op.args
        if name in VOP2:
            legacy, vex = VOP2[name]
            a, b = args
            dst = self.define(op.result)
            if self.vex:
                self.emit(vex, dst, self.reg(a), self.vop_operand(b), acc='w r r')
            else:
                if name in ('cmpeq_epi8', 'min_epu8', 'add_epi8', 'and', 'or', 'xor') and not (b.op in self.skip and b.op.kind == 'load') \
                        and b.const is None and self.dies_at(b, op) and not self.dies_at(a, op):
                    a, b = b, a
                self.emit('movdqa', dst, self.reg(a), acc='w r', kind='copy')
                self.emit(legacy, dst, self.vop_operand(b), acc='rw r')
            return
        if name == 'movemask8':
            dst = Reg(self.define(op.result).r, 32)
            self.emit('vpmovmskb' if self.vex else 'pmovmskb', dst, self.reg(args[0]), acc='w r')
            self.clean32.add(dst.r)
            return
        if name == 'lshr16':
            a, n = args
            dst = self.define(op.result)
            if self.vex:
                self.emit('vpsrlw', dst, self.reg(a), Imm(n.const & 0xff, 8), acc='w r r')
            else:
                self.emit('movdqa', dst, self.reg(a), acc='w r', kind='copy')
                self.emit('psrlw', dst, Imm(n.const & 0xff, 8), acc='rw r')
            return
        if name == 'splat8':
            self.splat(op, args[0])
            return
        if name in MASK_CMP:
            self.mask_compare(op, name, args[0], args[1], None)
            return
        if name.endswith('_masked'):
            base = name[:-len('_masked')] + '_mask'
            self.mask_compare(op, base, args[1], args[2], args[0])
            return
        if name == 'masked_load':
            k, addr = args
            mask = self.mask_reg(k)
            dst = self.define(op.result)
            self.emit('vmovdqu8', dst, self.mem_operand(addr, op.ty.size), acc='w r', mask=mask, zero=True)
            return
        if name == 'masked_store':
            addr, k, v = args
            mask = self.mask_reg(k)
            self.emit('vmovdqu8', self.mem_operand(addr, v.ty.size), self.reg(v), acc='w r', mask=mask)
            return
        if name == 'ternary32':
            a, b, c, imm = args
            imm = imm.const & 0xff
            if not self.dies_at(a, op):
                if b.const is None and self.dies_at(b, op):
                    a, b, imm = b, a, permute_ternary(imm, (1, 0, 2))
                elif c.const is None and not (c.op in self.skip and c.op.kind == 'load') and self.dies_at(c, op):
                    a, c, imm = c, a, permute_ternary(imm, (2, 1, 0))
            dst = self.define(op.result)
            self.emit('vmovdqa', dst, self.reg(a), acc='w r', kind='copy')
            self.emit('vpternlogd', dst, self.reg(b), self.vop_operand(c), Imm(imm, 8), acc='rw r r r')
            return
        if name == 'constant64_reversed':
            hi, lo = args
            dst = self.define(op.result)
            pair = self.adjacent_loads(lo, hi)
            if pair is not None:
                self.emit(self.vmov_load(128, False), Reg(dst.r, 128), pair, acc='w r')
                return
            if self.vex:
                self.emit('vmovq', Reg(dst.r, 128), self.reg(lo, 64), acc='w r')
                self.emit('vpinsrq', Reg(dst.r, 128), Reg(dst.r, 128), self.reg(hi, 64), Imm(1, 8), acc='w r r r')
            else:
                t = self.new('vec')
                self.emit('movq', Reg(dst.r, 128), self.reg(lo, 64), acc='w r')
                self.emit('movq', Reg(t, 128), self.reg(hi, 64), acc='w r')
                self.emit('punpcklqdq', Reg(dst.r, 128), Reg(t, 128), acc='rw r')
            return
        if name == 'insert64':
            v, x, imm = args
            dst = self.define(op.result)
            if self.vex:
                self.emit('vpinsrq', Reg(dst.r, 128), self.reg(v, 128), self.reg(x, 64), Imm(imm.const & 1, 8), acc='w r r r')
            else:
                self.emit('movdqa', Reg(dst.r, 128), self.reg(v, 128), acc='w r', kind='copy')
                self.emit('pinsrq', Reg(dst.r, 128), self.reg(x, 64), Imm(imm.const & 1, 8), acc='rw r r')
            return
        if name == 'extract_low32':
            dst = Reg(self.define(op.result).r, 32)
            self.emit('vmovd' if self.vex else 'movd', dst, self.reg(args[0], 128), acc='w r')
            self.clean32.add(dst.r)
            return
        if name == 'insert_low32':
            dst = self.define(op.result)
            self.emit('vmovd' if self.vex else 'movd', Reg(dst.r, 128), self.reg(args[0], 32), acc='w r')
            return
        if name == 'store_low':
            addr, v = args
            width = op.attrs['width']
            mem = self.mem_operand(addr, width)
            self.emit(('v' if self.vex else '') + ('movq' if width == 8 else 'movd'), mem, self.reg(v, 128), acc='w r')
            return
        if name == 'stream':
            addr, v = args
            self.emit('vmovntdq' if self.vex else 'movntdq', self.mem_operand(addr, v.ty.size), self.reg(v), acc='w r')
            return
        if name == 'cmpflag':
            idx, a, b, imm = args
            got = self.string_source(op.attrs['flag'], a, b, imm)
            dst = Reg(self.define(op.result).r, 32)
            if got is not None and got[0] == 'saved':
                self.emit('movzb', dst, got[1], acc='w r')
            else:
                if got is None:
                    self.pcmpistr(op, 'pcmpistri', [a, b, imm])
                self.emit('set', Reg(dst.r, 8), cc={'a': 'a', 'c': 'b', 'z': 'e'}[op.attrs['flag']], acc='w', kind='setcc')
                self.emit('movzb', dst, Reg(dst.r, 8), acc='w r')
            self.clean32.add(dst.r)
            return
        if name in ('cmpistri', 'cmpistra', 'cmpistrc', 'cmpistrz'):
            ins = self.pcmpistr(op, 'pcmpistri', args)
            if name == 'cmpistri':
                self.cmp_ins[op] = self.block.ins[-1]
                dst = Reg(self.define(op.result).r, 32)
                self.emit('mov', dst, Reg('rcx', 32), acc='w r', kind='copy')
                self.clean32.add(dst.r)
            else:
                dst = Reg(self.define(op.result).r, 32)
                cc = {'cmpistra': 'a', 'cmpistrc': 'b', 'cmpistrz': 'e'}[name]
                self.emit('set', Reg(dst.r, 8), cc=cc, acc='w', kind='setcc')
                self.emit('movzb', dst, Reg(dst.r, 8), acc='w r')
                self.clean32.add(dst.r)
            return
        if name == 'cmpistrm':
            self.pcmpistr(op, 'pcmpistrm', args)
            dst = self.define(op.result)
            self.emit('vmovdqa' if self.vex else 'movdqa', Reg(dst.r, 128), Reg('v0', 128), acc='w r', kind='copy')
            return
        if name == 'broadcast128':
            x = args[0]
            dst = self.define(op.result)
            if x.const is not None and self.const_reg(x) is None:
                self.emit('vbroadcasti128', Reg(dst.r, 256), self.constant_operand(x.const), acc='w r')
                return
            src = self.vreg(x)
            if self.evex:
                self.emit('vmovdqa', Reg(dst.r, 128), Reg(src, 128), acc='w r', kind='copy')
                self.emit('vinserti128', Reg(dst.r, 256), Reg(dst.r, 256), Reg(dst.r, 128), Imm(1, 8), acc='w r r r')
            else:
                self.emit('vinserti128', Reg(dst.r, 256), Reg(src, 256), Reg(src, 128), Imm(1, 8), acc='w r r r')
            return
        if name == 'widen_undef':
            if self.evex:
                dst = self.define(op.result)
                self.emit('vmovdqa', Reg(dst.r, 128), self.reg(args[0], 128), acc='w r', kind='copy')
                return
            self.vregs[op.result] = self.vreg(args[0])
            return
        if name == 'truncate':
            self.vregs[op.result] = self.vreg(args[0])
            return
        if name == 'insert128':
            a, b, imm = args
            dst = self.define(op.result)
            self.emit('vinserti128', Reg(dst.r, 256), self.reg(a, 256), self.vop_operand(b), Imm(imm.const & 1, 8), acc='w r r r')
            return
        if name == 'extract128':
            a, imm = args
            dst = self.define(op.result)
            self.emit('vextracti128', Reg(dst.r, 128), self.reg(a, 256), Imm(imm.const & 1, 8), acc='w r r')
            return
        if name == 'testz':
            a, b = args
            self.emit('vptest' if self.vex else 'ptest', self.reg(a), self.vop_operand(b), acc='r r', kind='cmp')
            dst = Reg(self.define(op.result).r, 32)
            self.emit('set', Reg(dst.r, 8), cc='e', acc='w', kind='setcc')
            self.emit('movzb', dst, Reg(dst.r, 8), acc='w r')
            self.clean32.add(dst.r)
            return
        if name in ('constant8',):
            raise Unsupported('%s: a vector built from variable bytes' % self.fn.name)
        raise Unsupported('%s: vector operation %s' % (self.fn.name, name))

    def adjacent_loads(self, lo, hi):
        a, b = lo.op, hi.op
        if a.kind != 'load' or b.kind != 'load' or a.block is not b.block or lo.ty.bits != 64:
            return None
        if any(u is not lo.op and u.kind != 'vop' for u in lo.uses) or len(lo.uses) != 1 or len(hi.uses) != 1:
            return None
        ma, mb = self.mem_operand(a.args[0], 8), self.mem_operand(b.args[0], 8)
        if (ma.base, ma.index, ma.scale, ma.sym, ma.slot) != (mb.base, mb.index, mb.scale, mb.sym, mb.slot) or mb.disp != ma.disp + 8:
            return None
        ops = a.block.ops
        i, j = sorted((ops.index(a), ops.index(b)))
        if any(x.writes_memory for x in ops[i:j]):
            return None
        return Mem(16, base=ma.base, index=ma.index, scale=ma.scale, disp=ma.disp, sym=ma.sym, slot=ma.slot)

    def splat(self, op, x):
        dst = self.define(op.result)
        bits = op.ty.bits
        if x.const is not None:
            self.vregs[op.result] = self.materialize(self.fn.const(op.ty, bytes([x.const & 0xff]) * op.ty.size))
            return
        if self.vex and x.op in self.skip and x.op.kind == 'load' and x not in self.vregs:
            self.emit('vpbroadcastb', Reg(dst.r, bits), self.mem_operand(x.op.args[0], 1), acc='w r')
            return
        if self.evex:
            self.emit('vpbroadcastb', Reg(dst.r, bits), self.reg(x, 32), acc='w r')
            return
        if self.vex:
            self.emit('vmovd', Reg(dst.r, 128), self.reg(x, 32), acc='w r')
            self.emit('vpbroadcastb', Reg(dst.r, bits), Reg(dst.r, 128), acc='w r')
            return
        if self.isa == 'sse42':
            zero = self.materialize(self.fn.const(op.ty, bytes(16)))
            self.emit('movd', Reg(dst.r, 128), self.reg(x, 32), acc='w r')
            self.emit('pshufb', Reg(dst.r, 128), Reg(zero, 128), acc='rw r')
            return
        self.emit('movd', Reg(dst.r, 128), self.reg(x, 32), acc='w r')
        self.emit('punpcklbw', Reg(dst.r, 128), Reg(dst.r, 128), acc='rw r')
        self.emit('pshuflw', Reg(dst.r, 128), Reg(dst.r, 128), Imm(0, 8), acc='w r r')
        self.emit('pshufd', Reg(dst.r, 128), Reg(dst.r, 128), Imm(0, 8), acc='w r r')

    def mask_reg(self, v):
        k = self.kview.get(v)
        if k is not None:
            return k
        k = self.kcache.get((v, self.block))
        if k is None:
            k = self.new('mask')
            self.emit('kmov' + KSUFFIX[v.ty.bits if v.ty.bits in (8, 16, 32, 64) else 32], Reg(k, v.ty.bits), self.reg(v, 64 if v.ty.bits > 32 else 32), acc='w r', kind='kmov')
            self.kcache[(v, self.block)] = k
        return k

    def mask_compare(self, op, name, a, b, mask):
        mnemonic, pred = MASK_CMP[name]
        write_mask = self.mask_reg(mask) if mask is not None else None
        k = self.new('mask')
        self.kview[op.result] = k
        zero = bytes(a.ty.size)
        if name in ('cmpeq_epi8_mask', 'cmpneq_epu8_mask') and (a.const == zero or b.const == zero):
            x = b if a.const == zero else a
            if not (x.op in self.skip and x.op.kind == 'load' and x not in self.vregs):
                r = self.reg(x)
                self.emit('vptestnmb' if name == 'cmpeq_epi8_mask' else 'vptestmb', Reg(k, op.ty.bits), r, r, acc='w r r', mask=write_mask)
            else:
                z = a if a.const == zero else b
                ops = [Reg(k, op.ty.bits), self.reg(z), self.vop_operand(x)]
                acc = 'w r r'
                if pred is not None:
                    ops.append(Imm(pred, 8))
                    acc += ' r'
                self.emit(mnemonic, *ops, acc=acc, mask=write_mask)
        else:
            ops = [Reg(k, op.ty.bits), self.reg(a), self.vop_operand(b)]
            acc = 'w r r'
            if pred is not None:
                ops.append(Imm(pred, 8))
                acc += ' r'
            self.emit(mnemonic, *ops, acc=acc, mask=write_mask)
        self._maybe_kmov(op, k)

    def _kview_producer(self, v, block):
        op = v.op
        if op.block is not block or v.ty.bits not in KSUFFIX:
            return False
        if op.kind == 'vop' and op.attrs.get('name') in MASK_CMP:
            return True
        if op.kind == 'or':
            return all(self._kview_producer(x, block) for x in op.args)
        return False

    def _mask_has_zero_test(self, v, block):
        for u in v.uses:
            if (u.kind == 'icmp' and u.args[0] is v and u.args[1].const in (0, v.ty.mask)
                    and u.attrs['pred'] in ('eq', 'ne') and u in self.skip and u.block is block):
                return True
            if (self.evex and u.kind == 'or' and u.block is block and u.ty.bits in KSUFFIX
                    and all(self._kview_producer(x, block) for x in u.args)
                    and self._mask_has_zero_test(u.result, block)):
                return True
        return False

    def _maybe_kmov(self, op, k):
        has_zero_test = self._mask_has_zero_test(op.result, op.block)
        gpr_uses = [u for u in op.result.uses if not (
            u.kind == 'icmp' and u.args[1].const in (0, op.ty.mask) and u.attrs['pred'] in ('eq', 'ne') and u in self.skip
            or u.kind == 'vop' and (u.attrs['name'].endswith('_masked') and u.args[0] is op.result
                                    or u.attrs['name'] in ('masked_load',) and u.args[0] is op.result
                                    or u.attrs['name'] == 'masked_store' and u.args[1] is op.result)
            or self.evex and u.kind == 'or' and u.block is op.block and u.ty.bits in KSUFFIX
            and all(self._kview_producer(x, op.block) for x in u.args))]
        if gpr_uses:
            gpr_blocks = set()
            for u in gpr_uses:
                if u.kind == 'phi':
                    gpr_blocks.update(p for p, a in zip(u.preds, u.args) if a is op.result)
                elif u.block is not None:
                    gpr_blocks.add(u.block)
            km = self.profile['kortest']
            if km == 'off':
                defer = False
            elif km == 'all':
                defer = (has_zero_test and op.block not in gpr_blocks and gpr_blocks
                         and all(self.loops.depth(ub) <= self.loops.depth(op.block) for ub in gpr_blocks))
                if defer and op.block.term.kind == 'br' and 'weights' in op.block.term.attrs and len(op.block.term.targets) == 2:
                    w0, w1 = op.block.term.attrs['weights']
                    if w0 != w1:
                        hot = op.block.term.targets[0 if w0 > w1 else 1]
                        if any(self.dom.dominates(hot, ub) for ub in gpr_blocks):
                            defer = False
            else:
                defer = (has_zero_test and op.block not in gpr_blocks and gpr_blocks
                         and self.loops.depth(op.block) > 0
                         and all(self.loops.depth(ub) < self.loops.depth(op.block) for ub in gpr_blocks))
            if not defer:
                r = self.new('gpr')
                bits = op.ty.bits
                self.emit('kmov' + KSUFFIX[bits], Reg(r, 64 if bits > 32 else 32), Reg(k, bits), acc='w r', kind='kmov')
                if bits <= 32:
                    self.clean32.add(r)
                    self.zext_ok.add(r)
                self.vregs[op.result] = r


INVERT_CC = {'e': 'ne', 'ne': 'e', 'b': 'ae', 'ae': 'b', 'a': 'be', 'be': 'a', 'l': 'ge', 'ge': 'l', 'g': 'le', 'le': 'g'}


def select(fn, isa, profile=None, call_clobbers=None, table_slots=None):
    return ISel(fn, isa, profile=profile, call_clobbers=call_clobbers, table_slots=table_slots).run()
