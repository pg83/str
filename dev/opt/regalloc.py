from . import mir
from .mir import Reg, Mem, Imm, Ins, VReg, GPR, VEC, MASK, FLAGS, FLAG_WRITERS, bank


def liveness(mf):
    use_def = {}
    for b in mf.blocks:
        use, de = set(), set()
        for i in b.ins:
            for r in i.uses():
                if r not in de:
                    use.add(r)
            de.update(i.defs())
        use_def[b] = (use, de)
    live_in = {b: set() for b in mf.blocks}
    live_out = {b: set() for b in mf.blocks}
    changed = True
    while changed:
        changed = False
        for b in reversed(mf.blocks):
            out = set()
            for s in b.succs:
                out |= live_in[s]
            use, de = use_def[b]
            inn = use | (out - de)
            if out != live_out[b] or inn != live_in[b]:
                live_out[b], live_in[b] = out, inn
                changed = True
    return live_in, live_out


def is_vreg(r):
    return isinstance(r, VReg)


class Allocator:
    def __init__(self, mf, cls, prefer, aggressive=True):
        self.mf, self.cls, self.aggressive = mf, cls, aggressive
        if cls == 'gpr':
            if mf.attrs.get('cold'):
                # Cold slow-path helpers preserve r9..r11 (using callee-saved GPRs
                # instead) so they never pollute IPA clobber masks of hot callers.
                preserve = frozenset({'r9', 'r10', 'r11'})
                self.pool = [r for r in mir.abi.caller_saved if r not in preserve] + mir.abi.callee_saved
            else:
                self.pool = mir.abi.caller_saved + mir.abi.callee_saved
        elif cls == 'vec':
            self.pool = [v for v in (VEC if mf.isa in ('evex', 'evex512') else VEC[:16]) if v not in mir.abi.reserved]
        else:
            self.pool = MASK
        self.prefer = prefer
        self.K = len(self.pool)

    def build(self):
        mf = self.mf
        live_in, live_out = liveness(mf)
        adj = {}
        moves = []
        self.nodes = set()
        self.forbidden = {}
        self.cost = {}

        def node_of(r):
            if is_vreg(r):
                return r if r.cls == self.cls else None
            return r if bank(r) == self.cls else None

        def link(a, b):
            if a is b or a is None or b is None:
                return
            adj.setdefault(a, set()).add(b)
            adj.setdefault(b, set()).add(a)

        for b in mf.blocks:
            live = {node_of(r) for r in live_out[b]} - {None}
            for i in reversed(b.ins):
                defs = [n for n in (node_of(r) for r in i.defs()) if n is not None]
                uses = [n for n in (node_of(r) for r in i.uses()) if n is not None]
                copy_src = None
                if i.is_copy and isinstance(i.ops[0], Reg) and isinstance(i.ops[1], Reg):
                    d, s = node_of(i.ops[0].r), node_of(i.ops[1].r)
                    if d is not None and s is not None and d is not s:
                        moves.append((b.loop_depth, i, d, s))
                        copy_src = s
                for r in defs + uses:
                    if is_vreg(r):
                        self.cost[r] = self.cost.get(r, 0) + 1 + 4 * b.loop_depth
                for d in defs:
                    if is_vreg(d):
                        self.nodes.add(d)
                    adj.setdefault(d, set())
                    for l in live:
                        if l is not copy_src:
                            link(d, l)
                for d in defs:
                    live.discard(d)
                for u in uses:
                    live.add(u)
                    if is_vreg(u):
                        self.nodes.add(u)
                        adj.setdefault(u, set())
                if i.mask is not None and is_vreg(i.mask) and i.mask.cls == self.cls:
                    self.forbidden.setdefault(i.mask, set()).add('k0')
        if self.cls == 'vec' and mf.isa in ('evex', 'evex512'):
            low = set(VEC[:16])
            for v, bits in widths(mf).items():
                if v in self.nodes and bits >= 256:
                    self.forbidden.setdefault(v, set()).update(low)
        for p in self.pool:
            adj.setdefault(p, set())
        remat = remat_defs(mf)
        for r in self.nodes:
            if r in remat:
                self.cost[r] = max(1, self.cost.get(r, 1) // 4)
        moves.sort(key=lambda m: -m[0])
        self.adj, self.moves = adj, moves

    def coalesce_and_color(self):
        adj = {n: set(ns) for n, ns in self.adj.items()}
        nodes = set(self.nodes)
        alias = {}
        color = {p: p for p in self.pool}
        precolored = set(self.pool)
        forbidden = {n: set(f) for n, f in self.forbidden.items()}

        def find(n):
            while n in alias:
                n = alias[n]
            return n

        def degree(n):
            return len(adj[n])

        progress = True
        while progress:
            progress = False
            for _, i, d0, s0 in self.moves:
                d, s = find(d0), find(s0)
                if d is s or (d in precolored and s in precolored) or s in adj[d]:
                    continue
                if d in precolored:
                    d, s = s, d
                if s in precolored:
                    if s in forbidden.get(d, ()) or s not in self.pool:
                        continue
                    ok = all(degree(t) < self.K or t in precolored or t in adj[s] for t in adj[d])
                else:
                    merged = adj[d] | adj[s]
                    ok = sum(1 for t in merged if degree(t) >= self.K) < self.K
                if not ok and not self.aggressive:
                    continue
                for t in adj[d]:
                    adj[t].discard(d)
                    adj[t].add(s)
                    adj[s].add(t)
                adj[s].discard(s)
                del adj[d]
                alias[d] = s
                nodes.discard(d)
                if d in forbidden:
                    forbidden.setdefault(s, set()).update(forbidden.pop(d))
                progress = True
        stack = []
        work = set(nodes)
        deg = {n: len(adj[n]) for n in work}
        cost = {n: 0 for n in work}
        for m in self.nodes:
            n = find(m)
            if n in cost:
                cost[n] += self.cost.get(m, 0)
        while work:
            low = [n for n in work if deg[n] < self.K]
            n = min(low, key=lambda x: (deg[x], x.id)) if low else max(work, key=lambda x: (deg[x] / (cost[x] or 1), -x.id))
            work.discard(n)
            stack.append(n)
            for t in adj[n]:
                if t in deg and t in work:
                    deg[t] -= 1
        partners = {}
        for _, i, d0, s0 in self.moves:
            d, s = find(d0), find(s0)
            if d is not s:
                partners.setdefault(d, []).append(s)
                partners.setdefault(s, []).append(d)
        spilled = []
        while stack:
            n = stack.pop()
            used = {color[t] for t in adj[n] if t in color}
            bad = forbidden.get(n, set())
            first = [color[p] for p in partners.get(n, ()) if p in color] + list(self.prefer.get(n, ()))
            order = first + [p for p in self.pool if p not in first]
            choice = next((p for p in order if p not in used and p not in bad), None)
            if choice is None:
                spilled.append(n)
            else:
                color[n] = choice
        return alias, color, spilled

    def run(self):
        self.build()
        alias, color, spilled = self.coalesce_and_color()
        if spilled:
            return spilled

        def find(n):
            while n in alias:
                n = alias[n]
            return n

        mapping = {n: color[find(n)] for n in self.nodes}
        cls = self.cls
        for b in self.mf.blocks:
            for i in b.ins:
                i.map(lambda r: mapping.get(r, r) if is_vreg(r) and r.cls == cls else r)
        return []


def spill_bits(mf, cls):
    if cls == 'vec':
        return 512 if mf.isa == 'evex512' else 256 if mf.isa in ('avx2', 'evex') else 128
    return 64


def is_remat_ins(i, v):
    if i.mask is not None or i.imp_use or (i.imp_def - {FLAGS}):
        return False
    if i.op in ('mov', 'movabs') and len(i.ops) == 2 and isinstance(i.ops[0], Reg) and i.ops[0].r is v and isinstance(i.ops[1], Imm):
        return True
    if i.kind == 'zero' and i.op in ('xor', 'pxor', 'vpxor') and i.ops and isinstance(i.ops[0], Reg) and i.ops[0].r is v:
        return True
    if i.kind == 'ones' and i.op in ('pcmpeqd', 'vpcmpeqd') and i.ops and isinstance(i.ops[0], Reg) and i.ops[0].r is v:
        return True
    if i.op in ('lea', 'movdqa', 'movdqu', 'vmovdqa', 'vmovdqu', 'vmovdqa64', 'vmovdqu64') and len(i.ops) == 2 \
            and isinstance(i.ops[0], Reg) and i.ops[0].r is v and isinstance(i.ops[1], Mem) \
            and i.ops[1].sym is not None and i.ops[1].base is None and i.ops[1].index is None and i.ops[1].slot is None:
        return True
    return False


def remat_defs(mf):
    defs = {}
    multi = set()
    use_locs = {}
    for b in mf.blocks:
        for idx, i in enumerate(b.ins):
            for r in i.defs():
                if not is_vreg(r):
                    continue
                if r in defs:
                    multi.add(r)
                else:
                    defs[r] = (b, idx, i)
            for r in i.uses():
                if is_vreg(r) and r not in i.defs():
                    use_locs.setdefault(r, []).append((b, idx))
    out = {}
    for v, (db, didx, ins) in defs.items():
        if v in multi or not is_remat_ins(ins, v):
            continue
        locs = use_locs.get(v, ())
        if not locs:
            continue
        # Only rematerialize if live range spans beyond an immediately adjacent single use.
        if len(locs) == 1 and locs[0][0] is db and locs[0][1] == didx + 1:
            continue
        out[v] = ins
    return out


def clone_remat(ins, t):
    if ins.kind == 'zero' and ins.op == 'xor':
        # Use mov $0 instead of xor so rematerialization never clobbers live FLAGS.
        return Ins('mov', [Reg(t, 32), Imm(0, 32)], 'w r')
    ops = []
    for o in ins.ops:
        if isinstance(o, Reg):
            ops.append(Reg(t, o.bits))
        elif isinstance(o, Mem):
            ops.append(o.copy())
        else:
            ops.append(o)
    return Ins(ins.op, ops, list(ins.acc), cc=ins.cc, kind=ins.kind)


def spill(mf, vregs):
    remat = remat_defs(mf)
    remat_set = {v: remat[v] for v in vregs if v in remat}
    drop = set(remat_set.values())
    slots = {v: mf.slot(spill_bits(mf, v.cls) // 8, spill_bits(mf, v.cls) // 8) for v in vregs if v not in remat_set}
    for b in mf.blocks:
        out = []
        for i in b.ins:
            if i in drop:
                continue
            pre, post, renames = [], [], {}
            for r in dict.fromkeys(i.regs()):
                if r in remat_set:
                    t = mf.vreg(r.cls)
                    renames[r] = t
                    if r in i.uses():
                        pre.append(clone_remat(remat_set[r], t))
                    continue
                if r not in slots:
                    continue
                t = mf.vreg(r.cls)
                renames[r] = t
                bits = spill_bits(mf, r.cls)
                mem = Mem(bits // 8, slot=slots[r])
                if r in i.uses():
                    pre.append(load_ins(mf, Reg(t, bits), mem))
                if r in i.defs():
                    post.append(store_ins(mf, mem, Reg(t, bits)))
            i.map(lambda r: renames.get(r, r))
            out.extend(pre)
            out.append(i)
            out.extend(post)
        b.ins = out


def load_ins(mf, reg, mem):
    if reg.r.cls == 'vec':
        evex = mf.isa in ('evex', 'evex512')
        bits = spill_bits(mf, 'vec')
        return Ins('vmovdqu64' if evex else 'vmovdqu' if mf.isa == 'avx2' else 'movdqu', [Reg(reg.r, bits), mem], 'w r')
    if reg.r.cls == 'mask':
        return Ins('kmovq', [Reg(reg.r, 64), mem], 'w r')
    return Ins('mov', [Reg(reg.r, 64), mem], 'w r')


def store_ins(mf, mem, reg):
    i = load_ins(mf, reg, mem)
    i.ops.reverse()
    return i


def dead_code(mf):
    changed = True
    while changed:
        changed = False
        _, live_out = liveness(mf)
        for b in mf.blocks:
            live = set(live_out[b])
            flags = b.flags_out
            kept = []
            for i in reversed(b.ins):
                defs = i.defs()
                writes_flags = i.op in FLAG_WRITERS or FLAGS in i.imp_def
                removable = (defs and all(is_vreg(r) and r not in live for r in defs)
                             and not any(isinstance(o, Mem) and 'w' in a for o, a in zip(i.ops, i.acc))
                             and i.kind not in ('call', 'tail', 'jmp', 'jcc', 'ret', 'cmp', 'string', 'trap')
                             and not i.imp_def - {'flags'} and not (writes_flags and flags))
                if removable:
                    changed = True
                    continue
                if writes_flags:
                    flags = False
                if i.kind == 'jcc' or i.op in ('cmov', 'set', 'adc', 'sbb') or FLAGS in i.imp_use:
                    flags = True
                live.difference_update(defs)
                live.update(i.uses())
                kept.append(i)
            kept.reverse()
            b.ins = kept


def widths(mf):
    out = {}
    for b in mf.blocks:
        for i in b.ins:
            for o in i.ops:
                if isinstance(o, Reg) and is_vreg(o.r):
                    out[o.r] = max(out.get(o.r, 0), o.bits)
    return out


def allocate(mf):
    dead_code(mf)
    prefer = dict(getattr(mf, 'prefer_gpr', {}))
    if mf.isa in ('evex', 'evex512'):
        for v, bits in widths(mf).items():
            if v.cls == 'vec':
                prefer[v] = VEC[16:] + VEC[:16] if bits >= 256 else VEC[:16] + VEC[16:]
    for cls in ('mask', 'vec', 'gpr'):
        for attempt in range(8):
            spilled = Allocator(mf, cls, prefer).run()
            if spilled:
                spilled = Allocator(mf, cls, prefer, aggressive=False).run()
            if not spilled:
                break
            spill(mf, spilled)
        else:
            raise ValueError('%s: register allocation of the %s class did not converge' % (mf.name, cls))
    mf.used = set()
    for b in mf.blocks:
        b.ins = [i for i in b.ins if not (
            i.kind == 'copy' and isinstance(i.ops[0], Reg) and isinstance(i.ops[1], Reg) and i.ops[0].r == i.ops[1].r
            or i.op == 'lea' and len(i.ops) == 2 and isinstance(i.ops[0], Reg) and isinstance(i.ops[1], Mem)
            and i.ops[0].bits == 64 and i.ops[1].base == i.ops[0].r and i.ops[1].index is None
            and i.ops[1].disp == 0 and i.ops[1].sym is None and i.ops[1].slot is None)]
        for i in b.ins:
            mf.used.update(r for r in i.defs() if isinstance(r, str))
