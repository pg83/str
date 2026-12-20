import encode

from .mir import Reg, Imm, Mem, Label, Sym, FLAGS, name as reg_name

NOPS = {1: '90', 2: '6690', 3: '0f1f00', 4: '0f1f4000', 5: '0f1f440000', 6: '660f1f440000', 7: '0f1f8000000000',
        8: '0f1f840000000000', 9: '660f1f840000000000', 10: '662e0f1f840000000000', 11: '66662e0f1f840000000000',
        12: '6666662e0f1f840000000000', 13: '666666662e0f1f840000000000', 14: '66666666662e0f1f840000000000',
        15: '6666666666662e0f1f840000000000'}
FUSIBLE = {'cmp', 'test', 'add', 'sub', 'and', 'inc', 'dec'}
INVERT = {'e': 'ne', 'ne': 'e', 'b': 'ae', 'ae': 'b', 'a': 'be', 'be': 'a', 'l': 'ge', 'ge': 'l', 'g': 'le', 'le': 'g',
          's': 'ns', 'ns': 's', 'o': 'no', 'no': 'o', 'p': 'np', 'np': 'p'}
EVEX_NAMES = {'vpxor': 'vpxord', 'vpand': 'vpandd', 'vpor': 'vpord', 'vpandn': 'vpandnd', 'vmovdqa': 'vmovdqa64', 'vmovdqu': 'vmovdqu64',
              'vinserti128': 'vinserti32x4', 'vextracti128': 'vextracti32x4', 'vbroadcasti128': 'vbroadcasti32x4'}


def nops(n):
    out = b''
    while n > 15:
        out += bytes.fromhex(NOPS[15])
        n -= 15
    return out + (bytes.fromhex(NOPS[n]) if n else b'')


def order_blocks(mf):
    preds = {b: [] for b in mf.blocks}
    for b in mf.blocks:
        for s in b.succs:
            preds[s].append(b)
    index = {b: n for n, b in enumerate(mf.blocks)}

    def likely(b):
        succs = b.succs
        if len(succs) < 2:
            return list(succs)
        w = getattr(b, 'weights', None)
        if w and w[0] != w[1]:
            return [succs[0], succs[1]] if w[0] > w[1] else [succs[1], succs[0]]
        for s in succs:
            if index[s] <= index[b] or b.loops and b.loops <= s.loops and not all(b.loops <= x.loops for x in succs):
                return [s] + [x for x in succs if x is not s]
        if len(b.ins) >= 2 and b.ins[-1].kind == 'jcc' and b.ins[-1].cc in ('e', 'ne') and b.ins[-2].op == 'test' \
                and len(b.ins[-2].ops) == 2 and all(isinstance(o, Reg) for o in b.ins[-2].ops) and b.ins[-2].ops[0].r == b.ins[-2].ops[1].r:
            return [succs[1], succs[0]] if b.ins[-1].cc == 'e' else list(succs)
        return list(succs)

    cold = set()
    for b in mf.blocks:
        if b.ins and b.ins[-1].kind == 'trap':
            cold.add(b)
    changed = True
    while changed:
        changed = False
        for b in mf.blocks:
            if b in cold or b is mf.entry:
                continue
            ps = preds[b]
            if ps and all(p in cold or (getattr(p, 'weights', None) and p.succs[p.succs.index(b)] is b
                                        and p.weights[p.succs.index(b)] * 10 < p.weights[1 - p.succs.index(b)]) for p in ps):
                cold.add(b)
                changed = True
    rotate = set()
    for h in mf.blocks:
        if not h.loop_header or len(h.succs) != 2 or h is mf.entry:
            continue
        latches = [p for p in preds[h] if h in p.loops]
        if len(latches) != len(preds[h]) - 1 or not latches:
            continue
        if not all(len(p.succs) == 1 and p.ins and p.ins[-1].kind == 'jmp' for p in latches):
            continue
        inside = [s for s in h.succs if h in s.loops]
        if len(inside) == 1 and likely(h)[0] is inside[0]:
            rotate.add(h)
    placed, out = set(), []
    pending = [mf.entry]
    deferred = set()
    while len(out) < len(mf.blocks):
        if not pending:
            rest = [b for b in mf.blocks if b not in placed]
            hot = [b for b in rest if b not in cold]
            pending.append(min(hot or rest, key=lambda b: index[b]))
        b = pending.pop(0)
        if b in placed:
            continue
        prev = None
        while b is not None and b not in placed:
            if b in rotate and b not in deferred and (prev is None or b not in prev.loops):
                deferred.add(b)
                pending.append(b)
                prev, b = b, [s for s in likely(b) if b in s.loops][0]
                continue
            placed.add(b)
            out.append(b)
            nxt = None
            for s in likely(b):
                if s not in placed:
                    if nxt is None and (s not in cold or all(x in cold for x in b.succs)):
                        nxt = s
                    else:
                        pending.append(s)
            prev, b = b, nxt
    mf.blocks = out


class Item:
    __slots__ = ('j', 'target', 'reloc', 'size', 'offset', 'fields', 'kind', 'fused', 'ins')

    def __init__(self, j, target=None, reloc=None, kind=None, ins=None):
        self.j, self.target, self.reloc, self.kind, self.ins = j, target, reloc, kind, ins
        self.size, self.offset, self.fields, self.fused = 0, 0, {}, False


def structured(ins, isa):
    ops, target, reloc = [], None, None
    evex_regs = any(isinstance(o, Reg) and isinstance(o.r, str) and o.r[0] == 'v' and (int(o.r[1:]) >= 16 or o.bits == 512) for o in ins.ops)
    mnemonic = ins.op
    if evex_regs and mnemonic in EVEX_NAMES:
        mnemonic = EVEX_NAMES[mnemonic]
    for o in ins.ops:
        if isinstance(o, Reg):
            ops.append({'kind': 'Register', 'reg': reg_name(o.r, o.bits), 'size': o.bits, 'implicit': False})
        elif isinstance(o, Imm):
            ops.append({'kind': 'Immediate', 'imm': o.value, 'size': o.bits, 'signed': o.value < 0, 'implicit': False})
        elif isinstance(o, Mem):
            if o.slot is not None:
                raise ValueError('a stack slot was not laid out')
            ops.append({'kind': 'Memory', 'mem': {'base': o.base if o.base is not None else 'none', 'index': o.index if o.index is not None else 'none',
                                                  'scale': o.scale, 'disp': 0 if o.sym else o.disp, 'size': o.size,
                                                  'rip_rel': o.sym is not None, 'seg': None}, 'field_pos': None})
            if o.sym is not None:
                reloc = ('disp', 'R_X86_64_PC32', o.sym, o.disp)
        elif isinstance(o, Label):
            ops.append({'kind': 'NearBranch', 'branch': 0, 'size': 32, 'field_pos': None})
            target = o.block
        elif isinstance(o, Sym):
            ops.append({'kind': 'NearBranch', 'branch': 0, 'size': 32, 'field_pos': None})
            reloc = ('branch', 'R_X86_64_PLT32', o.name, 0)
        else:
            raise ValueError('operand %r' % (o,))
    j = {'mnemonic': mnemonic + (ins.cc or ''), 'cc': ins.cc, 'ops': ops, 'form': None, 'offset': 0,
         'op_mask': ins.mask if ins.mask is not None else 'none', 'zeroing': ins.zero, 'bcast': False,
         'rep': ins.rep, 'lock': False, 'notrack': False}
    if isa in ('sse2', 'sse42'):
        j['encoding'] = 'Legacy'
    elif isa == 'avx2':
        j['encoding'] = 'VEX'
    return j, target, reloc


def _hot_chain(mf):
    order = mf.blocks
    idx = {b: i for i, b in enumerate(order)}
    chain, b, seen = [], mf.entry, set()
    while b is not None and b not in seen:
        seen.add(b)
        chain.append(b)
        if not b.ins:
            break
        last = b.ins[-1]
        if last.kind in ('ret', 'tail', 'trap'):
            break
        if last.kind == 'jmp':
            nxt = last.ops[0].block
            if idx[nxt] == idx[b] + 1:
                b = nxt
            else:
                break
        elif last.kind == 'jcc':
            i = idx[b]
            nxt = order[i + 1] if i + 1 < len(order) else None
            yes, no = last.ops[0].block, last.ops[1].block
            w = getattr(b, 'weights', None)
            if w and w[0] != w[1]:
                b = yes if w[0] > w[1] else no
            else:
                b = nxt
        else:
            i = idx[b]
            b = order[i + 1] if i + 1 < len(order) else None
    return set(chain)


def _layout_items(mf, items, headers, phase, jcc_align, loop_align, jcc64, loop_aligns=None):
    short = {id(it): True for kind, it in items if kind == 'ins' and it.target is not None}
    while True:
        labels = {}
        offset = 0
        pads = {}
        offsets = {}
        sizes = {}
        for n, (kind, x) in enumerate(items):
            if kind == 'block':
                pad = 0
                if x is mf.entry:
                    pad = (phase - offset) % 64
                elif x in headers and loop_align:
                    al = loop_aligns.get(x, loop_align) if loop_aligns else loop_align
                    pad = (-offset) % al
                pads[id(x)] = pad
                offset += pad
                labels[x] = offset
                continue
            it = x
            sz = (2 if short[id(it)] else (5 if it.kind == 'jmp' else 6)) if it.target is not None else it.size
            pad = 0
            if jcc_align:
                unit = sz
                fused = False
                if it.j['mnemonic'] in FUSIBLE and n + 1 < len(items) and items[n + 1][0] == 'ins' and items[n + 1][1].kind == 'jcc':
                    nxt = items[n + 1][1]
                    unit += 2 if short[id(nxt)] else 6
                    fused = True
                if it.kind in ('jmp', 'jcc', 'call', 'tail', 'ret') or fused:
                    if unit <= 32 and (offset // 32 != (offset + unit - 1) // 32 or (offset + unit) % 32 == 0):
                        pad = (-offset) % 32
            elif jcc64:
                unit = sz
                fused = False
                if it.j['mnemonic'] in FUSIBLE and n + 1 < len(items) and items[n + 1][0] == 'ins' and items[n + 1][1].kind == 'jcc':
                    nxt = items[n + 1][1]
                    unit += 2 if short[id(nxt)] else 6
                    fused = True
                if fused or it.kind in ('jmp', 'jcc', 'call', 'tail', 'ret'):
                    if unit <= 64 and offset // 64 != (offset + unit - 1) // 64:
                        p = (-offset) % 64
                        if p <= 15:
                            pad = p
            pads[id(it)] = pad
            offset += pad
            offsets[id(it)] = offset
            sizes[id(it)] = sz
            offset += sz
        grown = False
        for kind, it in items:
            if kind == 'ins' and it.target is not None and short[id(it)]:
                rel = labels[it.target] - (offsets[id(it)] + sizes[id(it)])
                if not -128 <= rel <= 127:
                    short[id(it)] = False
                    grown = True
        if not grown:
            return labels, pads, short, offsets, sizes


def _score_layout(items, hot_bs, offsets, sizes):
    hot = []
    cur = None
    for kind, x in items:
        if kind == 'block':
            cur = x
            continue
        if cur in hot_bs:
            s = offsets[id(x)]
            hot.append((s, s + sizes[id(x)], x))
    if not hot:
        return 0
    mops, brs = {}, {}
    fused_cross = 0
    fused_cross32 = 0
    insn_cross = 0
    k = 0
    while k < len(hot):
        s, e, it = hot[k]
        l0, l1 = s // 64, (e - 1) // 64
        if it.j['mnemonic'] in FUSIBLE and k + 1 < len(hot) and hot[k + 1][2].kind == 'jcc' and hot[k + 1][0] == e:
            s2, e2, _ = hot[k + 1]
            l2 = (e2 - 1) // 64
            if s // 32 != (e2 - 1) // 32:
                fused_cross32 += 1
            if l0 != l2:
                fused_cross += 1
                mops[l0] = mops.get(l0, 0) + 1
                mops[s2 // 64] = mops.get(s2 // 64, 0) + 1
            else:
                mops[l0] = mops.get(l0, 0) + 1
            brs[l2] = brs.get(l2, 0) + 1
            if l1 != l0:
                insn_cross += 1
            if (s2 // 64) != l2:
                insn_cross += 1
            k += 2
            continue
        mops[l0] = mops.get(l0, 0) + 1
        if l1 != l0:
            insn_cross += 1
        if it.kind in ('jcc', 'jmp', 'call', 'tail', 'ret'):
            brs[l1] = brs.get(l1, 0) + 1
        k += 1
    n_lines = len(set(mops) | set(brs))
    oc_over = sum(max(0, c - 12) for c in mops.values())
    br_over = sum(max(0, c - 2) for c in brs.values())
    return 20 * n_lines + 12 * oc_over + (6 * br_over if n_lines > 1 else 0) + 5 * fused_cross + 3 * fused_cross32 + 2 * insn_cross


def assemble(mf, phase=0, jcc_align=False, loop_align=16, jcc64=False):
    order = mf.blocks
    position = {b: n for n, b in enumerate(order)}
    headers = set()
    for b in order:
        for s in b.succs:
            if position[s] <= position[b] and s.loops and s.loops & b.loops:
                headers.add(s)
    items = []
    for n, b in enumerate(order):
        following = order[n + 1] if n + 1 < len(order) else None
        items.append(('block', b))
        for i in b.ins:
            if i.kind == 'jmp':
                if i.ops[0].block is following:
                    continue
                j, target, reloc = structured(i, mf.isa)
                items.append(('ins', Item(j, target, reloc, 'jmp', i)))
            elif i.kind == 'jcc':
                yes, no = i.ops[0].block, i.ops[1].block
                if no is following:
                    j, _, _ = structured(i, mf.isa)
                    j['ops'] = j['ops'][:1]
                    items.append(('ins', Item(j, yes, None, 'jcc', i)))
                elif yes is following:
                    j, _, _ = structured(i, mf.isa)
                    j['ops'] = j['ops'][:1]
                    j['cc'] = INVERT[i.cc]
                    j['mnemonic'] = 'j' + j['cc']
                    items.append(('ins', Item(j, no, None, 'jcc', i)))
                else:
                    j, _, _ = structured(i, mf.isa)
                    j['ops'] = j['ops'][:1]
                    w = getattr(b, 'weights', None)
                    stays = lambda s: bool(b.loops) and b.loops <= s.loops
                    if (w and w[1] > w[0]) or (not w and (stays(no) and not stays(yes) or not stays(yes) and position[no] <= n < position[yes])):
                        yes, no = no, yes
                        j['cc'] = INVERT[i.cc]
                        j['mnemonic'] = 'j' + j['cc']
                    items.append(('ins', Item(j, yes, None, 'jcc', i)))
                    jj = {'mnemonic': 'jmp', 'cc': None, 'ops': [{'kind': 'NearBranch', 'branch': 0, 'size': 32, 'field_pos': None}],
                          'form': None, 'offset': 0, 'op_mask': 'none', 'zeroing': False, 'bcast': False, 'rep': None, 'lock': False, 'notrack': False}
                    items.append(('ins', Item(jj, no, None, 'jmp', None)))
            else:
                j, target, reloc = structured(i, mf.isa)
                items.append(('ins', Item(j, target, reloc, i.kind, i)))
    for kind, it in items:
        if kind == 'ins' and it.target is None:
            size = 32 if it.reloc and it.reloc[0] == 'branch' else None
            b, fields = encode.encode(it.j, None, size)
            it.size, it.fields = len(b), fields
    loop_aligns = {}
    if loop_align and headers:
        bsize = {b: 0 for b in order}
        cur_b = None
        for kind, x in items:
            if kind == 'block':
                cur_b = x
            else:
                bsize[cur_b] += x.size if x.target is None else 2
        for h in headers:
            h_pos = position[h]
            latches = [position[b] for b in order if h in b.loops and any(s is h for s in b.succs) and position[b] >= h_pos]
            if latches:
                span = sum(bsize[order[i]] for i in range(h_pos, max(latches) + 1))
                if span <= 128 and loop_align < 64:
                    loop_aligns[h] = 64
    if isinstance(phase, str):
        candidates = (0, 32) if phase == 'auto32' else (0, 16, 32, 48)
        hot_bs = _hot_chain(mf)
        best = None
        for ph in candidates:
            lay = _layout_items(mf, items, headers, ph, jcc_align, loop_align, jcc64, loop_aligns)
            sc = _score_layout(items, hot_bs, lay[3], lay[4])
            if best is None or sc < best[0]:
                best = (sc, ph, lay)
        chosen_phase = best[1]
        labels, pads, short, offsets, sizes = best[2]
    else:
        chosen_phase = int(phase)
        labels, pads, short, offsets, sizes = _layout_items(mf, items, headers, chosen_phase, jcc_align, loop_align, jcc64, loop_aligns)
    mf.chosen_phase = chosen_phase
    for kind, it in items:
        if kind == 'ins':
            it.offset = offsets[id(it)]
            it.size = sizes[id(it)]
    code = bytearray()
    relocs = []
    mf.ends = []
    for kind, x in items:
        pad = pads[id(x)]
        if pad:
            code += nops(pad)
        if kind == 'block':
            continue
        it = x
        assert len(code) == it.offset, (mf.name, len(code), it.offset)
        if it.target is not None:
            rel = labels[it.target] - (it.offset + it.size)
            b, fields = encode.encode(it.j, rel, 8 if short[id(it)] else 32)
        else:
            b, fields = encode.encode(it.j, None, 32 if it.reloc and it.reloc[0] == 'branch' else None)
        assert len(b) == it.size, (mf.name, it.j['mnemonic'], len(b), it.size)
        if it.reloc:
            field, rtype, symbol, addend = it.reloc
            pos, width = fields[field]
            relocs.append((it.offset + pos, rtype, symbol, addend - (len(b) - pos)))
        code += b
        mf.ends.append((len(code), it.ins))
    return bytes(code), relocs, labels
