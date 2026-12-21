from . import mir
from .mir import Reg, Mem, Imm, Ins, Sym, Label

RED_ZONE = 128


def layout_slots(mf):
    slots = sorted(mf.slots, key=lambda s: -s.align)
    offset = 0
    for s in slots:
        offset = (offset + s.align - 1) & -s.align
        s.offset = offset
        offset += s.size
    align = max([s.align for s in slots] + [8])
    return (offset + align - 1) & -align, align


ALIGNED_STACK_OPS = frozenset({
    'movdqa', 'vmovdqa', 'vmovdqa64', 'movaps', 'vmovaps', 'movapd', 'vmovapd', 'movntdq', 'vmovntdq',
})


def frame(mf, align_call=True):
    saved = [r for r in mir.abi.callee_saved if r in mf.used]
    calls = any(i.kind == 'call' for b in mf.blocks for i in b.ins)
    total, align = layout_slots(mf)
    need_slot_align = align > 8 and mir.abi.stack_align > 8
    need_call_align = calls and align_call and mir.abi.stack_align > 8
    rsp_mod16 = (8 - 8 * len(saved) - total) % 16 if (need_slot_align or need_call_align) else 0
    leaf = not calls and total + rsp_mod16 <= RED_ZONE
    if leaf:
        adjust = 0
        if total:
            base_disp = -(rsp_mod16 + total)
        else:
            base_disp = 0
    else:
        adjust = total + rsp_mod16
        base_disp = 0
    for b in mf.blocks:
        for i in b.ins:
            for o in i.ops:
                if isinstance(o, Mem) and o.slot is not None:
                    o.disp += base_disp + o.slot.offset
                    o.slot = None
                    if o.base is None:
                        o.base = 'rsp'
                    elif o.index is None:
                        o.index, o.base = o.base, 'rsp'
                    else:
                        raise ValueError('%s: a stack slot addressed with two registers' % mf.name)
    prologue = [Ins('push', [Reg(r, 64)], 'r', kind='push') for r in saved]
    if adjust:
        prologue.append(Ins('sub', [Reg('rsp', 64), Imm(adjust, 32)], 'rw r'))
    epilogue = []
    if adjust:
        epilogue.append(Ins('add', [Reg('rsp', 64), Imm(adjust, 32)], 'rw r'))
    epilogue.extend(Ins('pop', [Reg(r, 64)], 'w', kind='pop') for r in reversed(saved))
    mf.entry.ins[0:0] = prologue
    for b in mf.blocks:
        out = []
        for i in b.ins:
            if i.kind in ('ret', 'tail'):
                out.extend(Ins(e.op, list(e.ops), list(e.acc), kind=e.kind) for e in epilogue)
            out.append(i)
        b.ins = out
    mf.frame_size = adjust
    mf.saved = saved
    mf.needs_align16 = bool(need_slot_align) or any(
        i.op in ALIGNED_STACK_OPS and any(isinstance(o, Mem) and (o.base == 'rsp' or o.index == 'rsp') for o in i.ops)
        for b in mf.blocks for i in b.ins
    )


def stack_changes(mf):
    body = 8 * len(mf.saved) + mf.frame_size
    below, out = 0, []
    for end, i in mf.ends:
        now = below
        if i is None:
            pass
        elif i.op == 'push':
            now += 8
        elif i.op == 'pop':
            now -= 8
        elif i.op in ('sub', 'add') and isinstance(i.ops[0], Reg) and i.ops[0].r == 'rsp':
            if not isinstance(i.ops[1], Imm):
                raise ValueError('%s: rsp changed by a register' % mf.name)
            now += i.ops[1].value if i.op == 'sub' else -i.ops[1].value
        elif i.kind in ('ret', 'tail'):
            now = body
        elif 'rsp' in i.defs():
            raise ValueError('%s: %s writes rsp' % (mf.name, i))
        if now != below:
            out.append((end, now))
            below = now
    return out


def dirties(i):
    for o, a in zip(i.ops, i.acc):
        if isinstance(o, Reg) and 'w' in a and isinstance(o.r, str) and o.r[0] == 'v' and int(o.r[1:]) < 16 and o.bits >= 256:
            return True
    return False


def always_cleans_ymm(mf):
    if mf.isa not in ('avx2', 'evex', 'evex512'):
        return False
    clean_in = {mf.entry}
    todo = [mf.entry]
    while todo:
        b = todo.pop()
        d = False
        for i in b.ins:
            if i.kind in ('call', 'ret', 'tail'):
                return False
            if dirties(i):
                d = True
                break
        if not d:
            for s in b.succs:
                if s not in clean_in:
                    clean_in.add(s)
                    todo.append(s)
    return True


def vzeroupper(mf, clean_tails=()):
    if mf.isa not in ('avx2', 'evex', 'evex512'):
        return

    def compute_dirty():
        dirty_out = {b: False for b in mf.blocks}
        dirty_in = {b: False for b in mf.blocks}
        preds = {b: [] for b in mf.blocks}
        for b in mf.blocks:
            for s in b.succs:
                preds[s].append(b)
        changed = True
        while changed:
            changed = False
            for b in mf.blocks:
                din = any(dirty_out[p] for p in preds[b])
                d = din
                for i in b.ins:
                    if i.kind in ('call', 'ret', 'tail'):
                        d = False
                    elif dirties(i):
                        d = True
                if d != dirty_out[b] or din != dirty_in[b]:
                    dirty_out[b], dirty_in[b] = d, din
                    changed = True
        return dirty_in, dirty_out, preds

    dirty_in, dirty_out, preds = compute_dirty()
    # Keep clean XMM fast paths free of vzeroupper when a dirty YMM path merges into the same tiny store-free exit block.
    def is_tiny_exit(b):
        if b is mf.entry or b.loop_depth or not b.ins or len(b.ins) > 5:
            return False
        if any(dirties(i) or i.kind == 'call' for i in b.ins):
            return False
        if any(isinstance(o, Mem) and 'w' in a for i in b.ins for o, a in zip(i.ops, i.acc)):
            return False
        return b.ins[-1].kind in ('ret', 'tail')

    for _ in range(1):
        split_any = False
        for b in list(mf.blocks):
            if not is_tiny_exit(b):
                continue
            ps = preds[b]
            if not (any(dirty_out[p] for p in ps) and any(not dirty_out[p] for p in ps)):
                continue
            clone = mir.MBlock(b.name + '_vzu')
            clone.ins = [
                Ins(i.op, [Label(o.block) if isinstance(o, Label) else o for o in i.ops], list(i.acc), cc=i.cc,
                    imp_def=i.imp_def, imp_use=i.imp_use, mask=i.mask, zero=i.zero, kind=i.kind, rep=i.rep, call_key=i.call_key)
                for i in b.ins
            ]
            clone.succs = list(b.succs)
            clone.loop_depth = b.loop_depth
            clone.freq = min(b.freq, sum(p.freq for p in ps if dirty_out[p]))
            mf.blocks.append(clone)
            for p in ps:
                if not dirty_out[p]:
                    continue
                p.succs = [clone if s is b else s for s in p.succs]
                for i in p.ins:
                    for o in i.ops:
                        if isinstance(o, Label) and o.block is b:
                            o.block = clone
            split_any = True
        if not split_any:
            break
        dirty_in, dirty_out, preds = compute_dirty()
    for b in mf.blocks:
        d = dirty_in[b]
        out = []
        for i in b.ins:
            if i.kind in ('call', 'ret', 'tail'):
                skip = (i.kind == 'tail' and i.ops and isinstance(i.ops[0], Sym) and i.ops[0].name in clean_tails)
                if d and not skip:
                    at = len(out)
                    while at and out[at - 1].kind in ('pop',) or at and out[at - 1].op == 'add' and out[at - 1].ops and isinstance(out[at - 1].ops[0], Reg) and out[at - 1].ops[0].r == 'rsp':
                        at -= 1
                    out.insert(at, Ins('vzeroupper', kind='vzeroupper'))
                d = False
            elif dirties(i):
                d = True
            out.append(i)
        b.ins = out
