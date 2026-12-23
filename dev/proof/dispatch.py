#!/usr/bin/env python3
"""Symbolic SMT machine-code proof of dispatch.sk and dev/configs.sk on libstr.elf.

Proves directly on the linked x86-64 ELF (.build/proof/libstr.elf) across ALL
unconstrained symbolic CPUID / XCR0 / RDPID inputs (2^640 hardware states) and
ALL 2^32 feature bitmasks that:
  1. str_dispatch itself executes only baseline x86-64 SSE2 instructions, guards
     every xgetbv with CPUID.01.ECX[27] (OSXSAVE), guards every extended/subleaf
     CPUID with max_leaf / ext_max, never executes rdpid, never divides by zero
     or overflows div (#DE), never runs bsr on 0, and never accesses out of bounds.
  2. ISA flags built by str_dispatch satisfy strict monotonicity
     (ZMM -> AVX512 -> AVX2 -> SSE42) and exact hardware CPUID + XCR0 +
     (translated == 0) soundness (with Skylake-X excluded from ZMM).
  3. Every bundle slot, regime kernel, and memmem/strstr pointer chosen by
     str_dispatch / str_build_table / resolve_*_mode is verified against the
     actual decoded x86-64 machine instructions in .text (and all transitive
     callees): zero foreign-ISA instructions can ever execute (#UD-free), and
     when STR_ZMM == 0 no bundle slot, non-NT regime kernel, or memmem/strstr
     scanner performs cached ZMM stores.
  4. All Tikhonov helpers and the regime DP (tikhonov_mode_feat, tikhonov_dot,
     tikhonov_prefer_evex, tikhonov_best_seg, tikhonov_solve_regimes) stay
     strictly within stack/struct/.rodata weight bounds, only select modes in
     legal_mask, and emit monotonic cuts (cut[0] <= cut[1]).
  5. Hybrid gateways (*_hybrid) are installed ONLY when Intel hybrid + RDPID
     (CPUID.07.EDX[15] & CPUID.07.ECX[22] & max_leaf >= 0x1a) hold, and both
     core_kind_slow and all 6 *_hybrid gateways guard every str_core_kind[id]
     access with id < 256 for arbitrary symbolic rdpid() values.
"""
import argparse
import heapq
import struct
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))

import machine as X
import smt as S
import x86
from opt.lang import parse_file
from smt import const, var

# Feature bit constants (must match dispatch.sk enum).
STR_SSE42 = 1
STR_AVX2 = 2
STR_AVX512 = 4
STR_ZMM = 8
STR_ERMS = 16
STR_AMD = 32
STR_JCC = 64
STR_FSRM = 128
STR_FSRS = 256
STR_FZRM = 512
STR_L3_INCL = 1024
STR_ZEN5 = 2048
STR_HV = 4096
STR_ECORE = 8192
STR_INTEL = 16384

# Synthetic requirement bits used by the independent .text ISA decoder.
REQ_RDPID = 1 << 30
REQ_XGETBV = 1 << 31

FAMILIES = ('copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr')
TIKHONOV_K_HI = 24
TIKHONOV_STRIDE = 24
TIKHONOV_INTEL_F = 38
TIKHONOV_AMD_F = 32
TIKHONOV_HW_F = 11
SIZE_MAX = (1 << 64) - 1

# Fail-closed x86-64 mnemonic classification for .text ISA safety.
_CC = frozenset(x86.CC)
_BASELINE_LEGACY = frozenset({
    'add', 'and', 'bsf', 'bsr', 'bt', 'btc', 'btr', 'bts', 'call', 'cmp', 'cpuid',
    'dec', 'div', 'endbr64', 'imul', 'inc', 'jmp', 'lea', 'mov', 'movabs', 'movd',
    'movdqa', 'movdqu', 'movntdq', 'movq', 'movsb', 'movslq', 'movsq', 'movsw',
    'movsxd', 'movzb', 'movzw', 'neg', 'nop', 'not', 'or', 'paddb', 'pand', 'pandn',
    'pcmpeqb', 'pcmpeqd', 'pcmpeqq', 'pcmpeqw', 'pcmpgtb', 'pminub', 'pmovmskb',
    'pop', 'por', 'prefetch', 'prefetchnta', 'prefetcht0', 'prefetcht1', 'prefetcht2',
    'pshufd', 'pshufhw', 'pshuflw', 'psrlw', 'psubb', 'punpcklbw', 'push', 'pxor',
    'ret', 'sar', 'sfence', 'shl', 'shr', 'stosb', 'sub', 'test', 'tzcnt', 'xor',
})
_SSE42_LEGACY = frozenset({'pcmpistri', 'pcmpistrm', 'pshufb', 'ptest', 'popcnt'})
_AVX512_OPMASK = frozenset({
    'kmovb', 'kmovw', 'kmovd', 'kmovq', 'kortestb', 'kortestw', 'kortestd', 'kortestq',
    'kandb', 'kandw', 'kandd', 'kandq', 'korb', 'korw', 'kord', 'korq',
    'kxorb', 'kxorw', 'kxord', 'kxorq', 'knotb', 'knotw', 'knotd', 'knotq',
})
_CACHED_VEC_STORES = frozenset({
    'vmovdqa', 'vmovdqa32', 'vmovdqa64', 'vmovdqu', 'vmovdqu8', 'vmovdqu16',
    'vmovdqu32', 'vmovdqu64', 'vmovaps', 'vmovups',
})


class ProofError(RuntimeError):
    pass


def kernel_isa(img, entry, cache=None):
    """Return (arch_req_mask, has_cached_zmm_store) by decoding all reachable .text bytes."""
    if cache is not None and entry in cache:
        return cache[entry]
    t = img.text
    if not (t.addr <= entry < t.addr + t.size):
        raise ProofError('kernel target %#x is outside .text' % entry)
    seen, todo = set(), [entry]
    req, zmm_store = 0, False
    while todo:
        pc = todo.pop()
        while pc not in seen:
            seen.add(pc)
            j = img.decode(pc)
            mn, enc = j['mnemonic'], j['encoding']
            if mn == 'int3':
                break
            if enc == 'EVEX':
                req |= STR_AVX512
                if mn in _CACHED_VEC_STORES and j['ops'] and j['ops'][0]['kind'] == 'Memory' and '%zmm' in j['gas']:
                    zmm_store = True
            elif enc == 'VEX':
                req |= STR_AVX512 if mn in _AVX512_OPMASK else STR_AVX2
            elif enc == 'Legacy':
                if (mn in _BASELINE_LEGACY
                        or (mn.startswith('j') and mn[1:] in _CC)
                        or (mn.startswith('cmov') and mn[4:] in _CC)
                        or (mn.startswith('set') and mn[3:] in _CC)):
                    pass
                elif mn in _SSE42_LEGACY:
                    req |= STR_SSE42
                elif mn == 'rdpid':
                    req |= REQ_RDPID
                elif mn == 'xgetbv':
                    req |= REQ_XGETBV
                else:
                    raise ProofError('unclassified instruction in %#x: %s (%s)' % (entry, mn, j['gas']))
            else:
                raise ProofError('unknown encoding %s in %#x: %s' % (enc, entry, j['gas']))
            tgt = j.get('branch_target')
            if tgt is not None:
                todo.append(tgt)
            if mn in ('ret', 'jmp'):
                break
            pc += j['len']
    res = (req, zmm_store)
    if cache is not None:
        cache[entry] = res
    return res


def _read_u32(img, addr):
    return int.from_bytes(bytes(img.byte(addr + i) for i in range(4)), 'little')


def _read_u64(img, addr):
    return int.from_bytes(bytes(img.byte(addr + i) for i in range(8)), 'little')


def _read_i64(img, addr):
    return int.from_bytes(bytes(img.byte(addr + i) for i in range(8)), 'little', signed=True)


def _load_bv(st, addr, nbytes):
    return X.to_bv([X.byte(st, S.add(addr, const(64, i))) for i in range(nbytes)])


def _store_bv(st, addr, v):
    n = v.w // 8
    for i in range(n):
        X.write_byte(st, S.add(addr, const(64, i)), S.extract(v, 8 * i + 7, 8 * i))


def _bit32(word, i):
    return S.eq(S.extract(word, i, i), const(1, 1))


def _has_bit(bits32, mask):
    return S.not_(S.is_zero(S.band(bits32, const(32, mask))))


def _isa_monotonic(bits32):
    """Hardware invariant established by str_host_of/str_facts_of."""
    has = lambda m: _has_bit(bits32, m)
    return S.and_(
        S.or_(S.not_(has(STR_ZMM)), has(STR_AVX512)),
        S.or_(S.not_(has(STR_AVX512)), has(STR_AVX2)),
        S.or_(S.not_(has(STR_AVX2)), has(STR_SSE42)),
    )


def _isa_legal_for(bits32, arch_req, forbid_cached_zmm=False, has_cached_zmm=False, allow_rdpid=S.FALSE):
    """Boolean SMT formula: kernel with (arch_req, has_cached_zmm) is legal under bits32."""
    conds = []
    if arch_req & STR_SSE42:
        conds.append(_has_bit(bits32, STR_SSE42))
    if arch_req & STR_AVX2:
        conds.append(_has_bit(bits32, STR_AVX2))
    if arch_req & STR_AVX512:
        conds.append(_has_bit(bits32, STR_AVX512))
    if arch_req & REQ_RDPID:
        conds.append(allow_rdpid)
    if arch_req & REQ_XGETBV:
        conds.append(S.FALSE)
    if forbid_cached_zmm and has_cached_zmm:
        conds.append(_has_bit(bits32, STR_ZMM))
    return S.and_(*conds) if conds else S.TRUE


def _collect_cfg(img, entry, contract_addrs):
    """Build static CFG of `entry`, stopping at ret, indirect jmp, or contract callees."""
    edges = {}
    todo = [entry]
    while todo:
        pc = todo.pop()
        if pc in edges:
            continue
        j = img.decode(pc)
        mn = j['mnemonic']
        nxt = pc + j['len']
        succs = []
        if mn in ('ret', 'int3'):
            pass
        elif mn == 'jmp':
            tgt = j.get('branch_target')
            if tgt is not None:
                succs.append(tgt)
        elif mn == 'call':
            tgt = j.get('branch_target')
            if tgt is not None and tgt not in contract_addrs:
                raise ProofError('uncontracted direct call to %s (%#x) at %#x' % (img.names.get(tgt, hex(tgt)), tgt, pc))
            succs.append(nxt)
        elif mn.startswith('j') and mn[1:] in _CC:
            succs.append(nxt)
            if j.get('branch_target') is not None:
                succs.append(j['branch_target'])
        else:
            succs.append(nxt)
        edges[pc] = succs
        for s in succs:
            if s not in edges:
                todo.append(s)
    return edges


def _tarjan_sccs(nodes, edges):
    """Return SCCs in topological order (roots first) as a list of sets."""
    index_counter = [0]
    stack, on_stack = [], set()
    indices, lowlink = {}, {}
    sccs = []
    node_set = set(nodes)
    for start in nodes:
        if start in indices:
            continue
        call = [(start, 0)]
        while call:
            v, ei = call[-1]
            if ei == 0:
                indices[v] = lowlink[v] = index_counter[0]
                index_counter[0] += 1
                stack.append(v)
                on_stack.add(v)
            nbrs = [w for w in edges.get(v, ()) if w in node_set]
            if ei < len(nbrs):
                call[-1] = (v, ei + 1)
                w = nbrs[ei]
                if w not in indices:
                    call.append((w, 0))
                elif w in on_stack:
                    lowlink[v] = min(lowlink[v], indices[w])
            else:
                call.pop()
                if call:
                    parent = call[-1][0]
                    lowlink[parent] = min(lowlink[parent], lowlink[v])
                if lowlink[v] == indices[v]:
                    comp = set()
                    while True:
                        w = stack.pop()
                        on_stack.remove(w)
                        comp.add(w)
                        if w == v:
                            break
                    sccs.append(comp)
    sccs.reverse()
    return sccs


def _rpo(entry, edges):
    """Reverse postorder indices for all reachable nodes."""
    visited = set()
    order = []
    stack = [(entry, 0)]
    while stack:
        v, ei = stack[-1]
        if ei == 0:
            if v in visited:
                stack.pop()
                continue
            visited.add(v)
        nbrs = edges.get(v, ())
        if ei < len(nbrs):
            stack[-1] = (v, ei + 1)
            w = nbrs[ei]
            if w not in visited:
                stack.append((w, 0))
        else:
            stack.pop()
            order.append(v)
    order.reverse()
    return {pc: i for i, pc in enumerate(order)}


def _build_loop_hierarchy(entry, edges):
    """Build recursive SCC nesting for each PC so nested loops synchronize per iteration.

    Returns:
      path_of[pc]: tuple of (scc_id, is_loop, header_pc) from outermost to innermost
      rpo_of[pc]: unique reverse-postorder rank
    """
    rpo_of = _rpo(entry, edges)
    nodes = sorted(rpo_of, key=rpo_of.__getitem__)
    path_of = {pc: () for pc in nodes}

    def decompose(sub_nodes, sub_edges, prefix):
        sccs = _tarjan_sccs(sub_nodes, sub_edges)
        for idx, comp in enumerate(sccs):
            is_loop = len(comp) > 1 or any(v in sub_edges.get(v, ()) for v in comp)
            if not is_loop:
                v = next(iter(comp))
                path_of[v] = prefix + ((idx, False, v),)
            else:
                # Header is the node in `comp` with smallest RPO index.
                header = min(comp, key=rpo_of.__getitem__)
                inner_nodes = sorted(comp, key=rpo_of.__getitem__)
                inner_edges = {u: [w for w in sub_edges.get(u, ()) if w in comp and w != header] for u in comp}
                decompose(inner_nodes, inner_edges, prefix + ((idx, True, header),))

    decompose(nodes, edges, ())
    return path_of, rpo_of


def _priority_key(path_of, rpo_of, pc, iters):
    """Build comparable priority key synchronizing inner/outer loop iterations and RPO."""
    p = path_of[pc]
    key = []
    for depth, (scc_id, is_loop, header) in enumerate(p):
        if is_loop:
            key.append((scc_id, iters[depth] if depth < len(iters) else 0))
        else:
            key.append((scc_id, 0))
    return (tuple(key), rpo_of[pc])


def _advance_iters(path_of, src, dst, iters):
    """Update loop iteration counters along edge src -> dst."""
    ps, pd = path_of[src], path_of[dst]
    # Common prefix of enclosing loops.
    common = 0
    while common < len(ps) and common < len(pd) and ps[common] == pd[common] and ps[common][1]:
        common += 1
    out = list(iters[:common])
    # Extend with 0 for newly entered loops.
    while len(out) < len(pd) and pd[len(out)][1]:
        out.append(0)
    # If dst is the header of an enclosing loop (back-edge!), increment its counter.
    for d in range(len(pd)):
        scc_id, is_loop, header = pd[d]
        if is_loop and dst == header and d < len(ps) and ps[d] == pd[d]:
            out[d] += 1
            for inner in range(d + 1, len(out)):
                out[inner] = 0
            break
    return tuple(out)


def _merge_vals(ps, vals):
    first = vals[0]
    if all(v is first for v in vals[1:]):
        return first
    acc = vals[-1]
    for p, v in reversed(list(zip(ps[:-1], vals[:-1]))):
        acc = S.ite(p, v, acc)
    return acc


def _lca_store_merge(ps, arrs):
    """Merge SMT byte arrays slot-by-slot when all writes since LCA are at constant offsets."""
    first = arrs[0]
    if all(a is first for a in arrs[1:]):
        return first
    # Find deepest common ancestor along `store` chains.
    chains = []
    for a in arrs:
        c = []
        cur = a
        while cur.op == 'store':
            c.append(cur)
            cur = cur.args[0]
        c.append(cur)
        chains.append(c)
    common_ids = {n.id for n in chains[0]}
    for c in chains[1:]:
        common_ids &= {n.id for n in c}
    lca = next((n for n in chains[0] if n.id in common_ids), None)
    if lca is None:
        return _merge_vals(ps, arrs)
    offsets = []
    seen_off = set()
    for c in chains:
        for n in c:
            if n.id == lca.id:
                break
            off = n.args[1]
            if not S.is_const(off):
                return _merge_vals(ps, arrs)
            if off.id not in seen_off:
                seen_off.add(off.id)
                offsets.append(off)
    out = lca
    for off in offsets:
        vals = [S.select(a, off) for a in arrs]
        mv = _merge_vals(ps, vals)
        if mv is not S.select(lca, off):
            out = S.store(out, off, mv)
    return out


def _merge_states(states):
    """Soundly merge multiple symbolic states at the exact same PC."""
    if len(states) == 1:
        return states[0]
    ps = [S.and_(*s.pc) for s in states]
    out = states[0].copy()
    out.pc = [S.or_(*ps)]
    for r in x86.R64:
        out.gpr[r] = _merge_vals(ps, [s.gpr[r] for s in states])
    # Merge flags defined on all incoming paths.
    common_flags = set(states[0].flags)
    for s in states[1:]:
        common_flags &= set(s.flags)
    out.flags = {}
    for f in common_flags:
        fvals = [s.flags[f] for s in states]
        if any(v is None for v in fvals):
            out.flags[f] = None
        else:
            out.flags[f] = _merge_vals(ps, fvals)
    # Merge vector & mask registers if any are present.
    all_vecs = set().union(*(s.vec for s in states))
    out.vec = {}
    for vn in all_vecs:
        lanes_list = [X.read_vec(s, 'zmm%d' % vn) for s in states]
        out.vec[vn] = [_merge_vals(ps, [ls[i] for ls in lanes_list]) for i in range(64)]
    all_ks = set().union(*(s.k for s in states))
    out.k = {}
    for kn in all_ks:
        out.k[kn] = _merge_vals(ps, [X.read_reg(s, kn) for s in states])
    # Merge flat global memory and every region array (using O(1) slot dicts when bases agree).
    def _merge_mem_key(key, get_arr, set_arr):
        arrs = [get_arr(s) for s in states]
        if all(a is arrs[0] for a in arrs[1:]):
            base_arr = arrs[0]
            dicts = [(s.slots.get(key) if s.slots else None) or {} for s in states]
            if not any(dicts):
                set_arr(out, base_arr)
                return
            merged_d = dict(dicts[0])
            # Collect only offsets where not all dicts agree identically.
            all_offs = set().union(*dicts)
            for off in all_offs:
                v0 = dicts[0].get(off)
                if v0 is not None and all(d.get(off) is v0 for d in dicts[1:]):
                    continue
                vals = [d[off] if off in d else S.select(base_arr, const(64, off)) for d in dicts]
                mv = _merge_vals(ps, vals)
                if mv is not S.select(base_arr, const(64, off)):
                    merged_d[off] = mv
                else:
                    merged_d.pop(off, None)
            set_arr(out, base_arr)
            if merged_d:
                if out.slots is None:
                    out.slots = {}
                out.slots[key] = merged_d
            elif out.slots:
                out.slots.pop(key, None)
        else:
            flushed = []
            for s in states:
                sc = s.copy()
                X.flush_slots(sc, key)
                flushed.append(get_arr(sc))
            set_arr(out, _lca_store_merge(ps, flushed))
            if out.slots:
                out.slots.pop(key, None)

    out.slots = {}
    _merge_mem_key('mem', lambda s: s.mem, lambda s, a: setattr(s, 'mem', a))
    assert all(len(s.regions) == len(out.regions) for s in states)
    for idx in range(len(out.regions)):
        base = out.regions[idx][0]
        assert all(s.regions[idx][0] is base for s in states)
        _merge_mem_key(idx, lambda s, i=idx: s.regions[i][1], lambda s, a, i=idx, b=base: s.regions.__setitem__(i, (b, a)))
    return out


class RunLog:
    def __init__(self):
        self.loads = []     # (addr, nbytes, rip, cond)
        self.stores = []    # (addr, nbytes, rip, cond)
        self.requires = []  # (bad_cond, msg, rip)
        self.calls = []     # custom contract call records
        self.tail_jmps = [] # custom indirect tail-jump records
        self.steps = 0


def exec_dag(img, entry, init_state, solver, *, assumptions=(), contracts=None,
             cpuid_hook=None, xgetbv_hook=None, rdpid_hook=None,
             indirect_jmp_hook=None, check_bsr_nonzero=True, max_steps=40000):
    """Execute `entry` symbolically with SCC/RPO state merging and full logging.

    Returns (final_state, log) where final_state is the merged return state
    (or None if all exits went through indirect_jmp_hook).
    """
    contracts = contracts or {}
    edges = _collect_cfg(img, entry, set(contracts))
    path_of, rpo_of = _build_loop_hierarchy(entry, edges)

    m = X.Machine(img, bmi=True)
    log = RunLog()
    cur_pc = [S.TRUE]

    if cpuid_hook is not None:
        m.cpuid_hook = lambda st, j: cpuid_hook(st, j, cur_pc[0], log)
    if xgetbv_hook is not None:
        m.xgetbv_hook = lambda st, j: xgetbv_hook(st, j, cur_pc[0], log)
    if rdpid_hook is not None:
        m.rdpid_hook = lambda st, j: rdpid_hook(st, j, cur_pc[0], log)

    init_gpr = dict(init_state.gpr)
    init_state.rip = entry
    init_state.global_mem = True
    init_iters = tuple(0 for _, is_loop, _ in path_of[entry] if is_loop)
    k0 = _priority_key(path_of, rpo_of, entry, init_iters)
    queues = {(k0, entry, init_iters): [init_state]}
    heap = [(k0, entry, init_iters)]
    returned = []

    while heap:
        item = heapq.heappop(heap)
        states = queues.pop(item, None)
        if not states:
            continue
        _, pc_addr, iters = item
        st = _merge_states(states)
        pc_cond = S.and_(*st.pc)
        if pc_cond is S.FALSE:
            continue
        cur_pc[0] = pc_cond
        log.steps += 1
        if log.steps > max_steps:
            raise ProofError('step limit %d exceeded at %#x (iters=%r)' % (max_steps, pc_addr, iters))

        j = img.decode(pc_addr)
        mn = j['mnemonic']
        nxt = pc_addr + j['len']

        # Optional BSR non-zero guard (x86 leaves dest undefined when operand == 0).
        if check_bsr_nonzero and mn == 'bsr':
            w = X.opw(j['ops'][0])
            val = X.op_value(m, st, j, j['ops'][1], w)
            log.requires.append((S.and_(pc_cond, S.is_zero(val)), 'bsr of zero (undefined result)', pc_addr))

        # Direct call to contracted callee.
        if mn == 'call' and j['ops'][0]['kind'] == 'NearBranch' and j['branch_target'] in contracts:
            tgt = j['branch_target']
            contracts[tgt](st, pc_cond, log, pc_addr)
            # Drain any loads/stores/requires produced by contract or operand evaluation.
            _drain_state_log(st, pc_cond, log)
            st.rip = nxt
            nexts = [(st, S.TRUE)]
        elif mn == 'jmp' and j['ops'][0]['kind'] != 'NearBranch' and indirect_jmp_hook is not None:
            indirect_jmp_hook(m, st, j, pc_cond, log)
            _drain_state_log(st, pc_cond, log)
            continue
        else:
            nexts = m.step(st)
            _drain_state_log(st, pc_cond, log)

        for nst, econd in nexts:
            if econd is S.FALSE:
                continue
            npc = S.and_(pc_cond, econd)
            if npc is S.FALSE:
                continue
            nst.pc = [npc]
            if nst.done:
                returned.append(nst)
                continue
            dst = nst.rip
            if dst not in path_of:
                raise ProofError('jumped to unmapped address %#x from %#x' % (dst, pc_addr))
            niters = _advance_iters(path_of, pc_addr, dst, iters)
            # Prune infeasible loop back-edges with the solver so bounded loops terminate cleanly.
            is_back = any(niters[d] > (iters[d] if d < len(iters) else 0) for d in range(len(niters)))
            if is_back and npc is not pc_cond and solver.check(*assumptions, npc) == 'unsat':
                continue
            nkey = _priority_key(path_of, rpo_of, dst, niters)
            qkey = (nkey, dst, niters)
            if qkey not in queues:
                queues[qkey] = [nst]
                heapq.heappush(heap, qkey)
            else:
                queues[qkey].append(nst)

    if not returned:
        return None, log
    res = _merge_states(returned)
    for k in range(len(res.regions) - 1):
        X.flush_slots(res, k)
    res.init_gpr = init_gpr
    return res, log


def _drain_state_log(st, pc_cond, log):
    for addr, n, rip, c in st.loads:
        log.loads.append((addr, n, rip, S.and_(pc_cond, c)))
    for addr, n, rip, c, _ in st.stores:
        log.stores.append((addr, n, rip, S.and_(pc_cond, c)))
    for bad, msg, rip in st.requires:
        log.requires.append((S.and_(pc_cond, bad), msg, rip))
    st.loads.clear()
    st.stores.clear()
    st.requires.clear()
    st.aligned.clear()


def _in_range(addr, n, base, size):
    """Exact wrap-free unsigned range check: base <= addr and addr + n <= base + size."""
    if n <= 0:
        return S.TRUE
    if n > size:
        return S.FALSE
    off = S.sub(addr, base)
    return S.ule(off, const(64, size - n))


def _check_accesses(solver, assumptions, accesses, allowed, kind, label):
    """Verify every memory load or store stays strictly inside one of `allowed` (base, size)."""
    for addr, n, rip, cond in accesses:
        if cond is S.FALSE:
            continue
        if isinstance(n, S.T):
            if not S.is_const(n):
                raise ProofError('%s: symbolic %s length %r at %#x' % (label, kind, n, rip))
            n = n.val
        ok = S.or_(*[_in_range(addr, n, base, size) for base, size in allowed]) if allowed else S.FALSE
        bad = S.and_(cond, S.not_(ok))
        if bad is S.FALSE:
            continue
        r = solver.check(*assumptions, bad)
        if r != 'unsat':
            raise ProofError('%s: %s out of bounds (%d bytes at %#x): %s' % (label, kind, n, rip, r))


def _check_requires(solver, assumptions, requires, label):
    for bad, msg, rip in requires:
        if bad is S.FALSE:
            continue
        r = solver.check(*assumptions, bad)
        if r != 'unsat':
            raise ProofError('%s: fault obligation failed at %#x (%s): %s' % (label, rip, msg, r))


def _abstract_bools_using(term, var_prefix):
    """Soundly over-approximate `ite` guard predicates mentioning `var_prefix` as shared Booleans.

    Identical guard subterms (same .id) map to the same fresh Boolean variable so
    correlated updates (e.g. c0 and c1 updated under the same `tot < best_tot`)
    stay synchronized, while 64-bit cost arithmetic is eliminated. Every concrete
    model remains a model of the abstraction, so UNSAT transfers with 100% soundness.
    """
    memo = {}
    guards = {}

    def abs_guard(c):
        if c.id in guards:
            return guards[c.id]
        if c.op == 'and_b':
            r = S.and_(*[abs_guard(a) for a in c.args])
        elif c.op == 'or_b':
            r = S.or_(*[abs_guard(a) for a in c.args])
        elif c.op == 'not_b':
            r = S.not_(abs_guard(c.args[0]))
        elif any(v.startswith(var_prefix) for v in S.variables(c)):
            r = S._mk('var', S.BOOL, ('_abs_g_%d' % len(guards),))
        else:
            r = go(c)
        guards[c.id] = r
        return r

    def go(t):
        r = memo.get(t.id)
        if r is not None:
            return r
        if t.op == 'ite':
            c = abs_guard(t.args[0])
            a, b = go(t.args[1]), go(t.args[2])
            r = t if (c is t.args[0] and a is t.args[1] and b is t.args[2]) else S.ite(c, a, b)
            memo[t.id] = r
            return r
        if not t.args:
            memo[t.id] = t
            return t
        args = tuple(go(a) if isinstance(a, S.T) else a for a in t.args)
        r = t if all(a is b for a, b in zip(args, t.args)) else S._mk(t.op, t.w, args, t.val)
        memo[t.id] = r
        return r

    return go(term)


def _assert_unsat(solver, assumptions, bad, msg, abstract_prefix=None):
    if bad is S.FALSE:
        return
    if abstract_prefix is not None:
        abs_bad = _abstract_bools_using(bad, abstract_prefix)
        if abs_bad is not bad and solver.check(*assumptions, abs_bad) == 'unsat':
            return
    r = solver.check(*assumptions, bad)
    if r != 'unsat':
        raise ProofError('%s: %s' % (msg, r))


_CALLER_SAVED = frozenset({'rax', 'rcx', 'rdx', 'rsi', 'rdi', 'r8', 'r9', 'r10', 'r11'})


def callee_clobbers(img, entry):
    """Exact caller-saved GPRs written anywhere reachable from `entry`."""
    seen, todo, written = set(), [entry], set()
    while todo:
        pc = todo.pop()
        while pc not in seen:
            seen.add(pc)
            j = img.decode(pc)
            for r in j['regs']:
                if r['access'] in ('Write', 'ReadWrite', 'CondWrite'):
                    written.add(r['full'])
            tgt = j.get('branch_target')
            if tgt is not None:
                todo.append(tgt)
            if j['mnemonic'] in ('ret', 'jmp'):
                break
            pc += j['len']
    return written & _CALLER_SAVED


def _clobber_regs(s, clob, prefix, skip=()):
    for r in sorted(clob):
        if r not in skip:
            s.gpr[r] = var(prefix + r, 64)
    s.flags = {}


def _check_abi_preserved(solver, assumptions, st, label, entry=None, img=None):
    pc = S.and_(*st.pc)
    _assert_unsat(solver, assumptions, S.and_(pc, S.not_(S.eq(st.gpr['rsp'], S.add(X.RSP0, const(64, 8))))),
                  '%s: rsp not restored' % label)
    preserved = list(X.CALLEE_SAVED)
    if entry is not None and img is not None:
        clob = callee_clobbers(img, entry)
        preserved.extend(sorted(_CALLER_SAVED - clob))
    init_gpr = getattr(st, 'init_gpr', None)
    for r in preserved:
        exp = init_gpr[r] if init_gpr is not None else var('init_' + r, 64)
        _assert_unsat(solver, assumptions, S.and_(pc, S.not_(S.eq(st.gpr[r], exp))),
                      '%s: register %s clobbered' % (label, r))


# ---------------------------------------------------------------------------
# Proof 1: read_caches (all 16 subleaves on arbitrary symbolic CPUID)
# ---------------------------------------------------------------------------
def prove_read_caches(img, solver):
    c_base = var('c_base', 64)
    leaf = var('rc_leaf', 32)
    c_mem = S.mem_var('C')
    st = X.fresh_state(img.symbols['read_caches'], [c_base, S.zext(leaf, 64)], regions=[(c_base, c_mem)])
    cnt = [0]

    def cpuid_hook(s, j, pc, log):
        i = cnt[0]
        cnt[0] += 1
        # Check leaf matches argument and subleaf < 16.
        eax = X.read_reg(s, 'eax')
        ecx = X.read_reg(s, 'ecx')
        log.requires.append((S.and_(pc, S.not_(S.eq(eax, leaf))), 'read_caches cpuid leaf mismatch', j['offset']))
        log.requires.append((S.and_(pc, S.ule(const(32, 16), ecx)), 'read_caches subleaf >= 16', j['offset']))
        X.write_reg(s, 'eax', var('rc_eax_%d' % i, 32))
        X.write_reg(s, 'ebx', var('rc_ebx_%d' % i, 32))
        X.write_reg(s, 'ecx', var('rc_ecx_%d' % i, 32))
        X.write_reg(s, 'edx', var('rc_edx_%d' % i, 32))

    final, log = exec_dag(img, img.symbols['read_caches'], st, solver, cpuid_hook=cpuid_hook)
    _check_requires(solver, (), log.requires, 'read_caches')
    # Only cache fields [0x3c..0x50) of str_cpuid may be read or written; [0..0x3c) untouched.
    _check_accesses(solver, (), log.loads, [(S.add(c_base, const(64, 0x3c)), 0x14)], 'load', 'read_caches')
    _check_accesses(solver, (), log.stores, [(S.add(c_base, const(64, 0x3c)), 0x14)], 'store', 'read_caches')
    _check_abi_preserved(solver, (), final, 'read_caches', img.symbols['read_caches'], img)
    # Verify bytes [0..0x3c) of str_cpuid are byte-for-byte identical to initial C.
    idx = var('rc_untouched_i', 64)
    _assert_unsat(
        solver,
        (S.ult(idx, const(64, 0x3c)),),
        S.not_(S.eq(S.select(final.regions[0][1], idx), S.select(c_mem, idx))),
        'read_caches modified str_cpuid[0..0x3c)',
    )
    return {'steps': log.steps, 'cpuid_calls': cnt[0]}


# ---------------------------------------------------------------------------
# Proof 2: Tikhonov helpers (mode_feat, dot, prefer_evex, best_seg)
# ---------------------------------------------------------------------------
def prove_tikhonov_helpers(img, solver):
    stats = {}

    # 2a. tikhonov_mode_feat(f: *str_facts, k: u32, x: *mut i32) -> u32
    f_base, x_base = var('mf_f', 64), var('mf_x', 64)
    k = var('mf_k', 32)
    f_mem, x_mem = S.mem_var('MF_F'), S.mem_var('MF_X')
    st = X.fresh_state(img.symbols['tikhonov_mode_feat'], [f_base, S.zext(k, 64), x_base],
                       regions=[(f_base, f_mem), (x_base, x_mem)])
    final, log = exec_dag(img, img.symbols['tikhonov_mode_feat'], st, solver)
    _check_requires(solver, (), log.requires, 'tikhonov_mode_feat')
    _check_accesses(solver, (), log.loads, [(f_base, 20)], 'load', 'tikhonov_mode_feat')
    _check_accesses(solver, (), log.stores, [(x_base, TIKHONOV_INTEL_F * 4)], 'store', 'tikhonov_mode_feat')
    _check_abi_preserved(solver, (), final, 'tikhonov_mode_feat', img.symbols['tikhonov_mode_feat'], img)
    f_bits = X.to_bv([S.select(f_mem, const(64, i)) for i in range(4)])
    ret32 = S.extract(final.gpr['rax'], 31, 0)
    expected_n = S.ite(_has_bit(f_bits, STR_AMD), const(32, TIKHONOV_AMD_F), const(32, TIKHONOV_INTEL_F))
    _assert_unsat(solver, (), S.not_(S.eq(ret32, expected_n)), 'tikhonov_mode_feat return count mismatch')
    stats['tikhonov_mode_feat'] = log.steps

    # 2b. tikhonov_dot(w: *i16, x: *i32, n: u32) -> i64 for all n in {11, 32, 38}
    dot_steps = 0
    for n in (TIKHONOV_HW_F, TIKHONOV_AMD_F, TIKHONOV_INTEL_F):
        w_base, x_base = var('dot_w_%d' % n, 64), var('dot_x_%d' % n, 64)
        st = X.fresh_state(img.symbols['tikhonov_dot'], [w_base, x_base, const(64, n)],
                           regions=[(w_base, S.mem_var('DW%d' % n)), (x_base, S.mem_var('DX%d' % n))])
        final, log = exec_dag(img, img.symbols['tikhonov_dot'], st, solver)
        _check_requires(solver, (), log.requires, 'tikhonov_dot(n=%d)' % n)
        _check_accesses(solver, (), log.loads, [(w_base, 2 * n), (x_base, 4 * n)], 'load', 'tikhonov_dot(n=%d)' % n)
        _check_accesses(solver, (), log.stores, [], 'store', 'tikhonov_dot(n=%d)' % n)
        _check_abi_preserved(solver, (), final, 'tikhonov_dot(n=%d)' % n, img.symbols['tikhonov_dot'], img)
        dot_steps += log.steps
    stats['tikhonov_dot'] = dot_steps

    # 2c. tikhonov_prefer_evex(f: *str_facts, w: *i16) -> bool
    f_base, w_base = var('pe_f', 64), var('pe_w', 64)
    f_mem = S.mem_var('PE_F')
    st = X.fresh_state(img.symbols['tikhonov_prefer_evex'], [f_base, w_base],
                       regions=[(f_base, f_mem), (w_base, S.mem_var('PE_W'))])

    dot_clob = callee_clobbers(img, img.symbols['tikhonov_dot'])

    def dot_contract_11(s, pc, log, rip):
        log.requires.append((S.and_(pc, S.not_(S.eq(s.gpr['rdi'], w_base))), 'prefer_evex dot w ptr', rip))
        log.requires.append((S.and_(pc, S.not_(S.eq(S.extract(s.gpr['rdx'], 31, 0), const(32, TIKHONOV_HW_F)))),
                             'prefer_evex dot n != 11', rip))
        # Verify stack buffer x[0..11) fits below RSP0.
        xptr = s.gpr['rsi']
        log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(xptr, const(64, 43)), X.RSP0))),
                             'prefer_evex x overflows stack', rip))
        _clobber_regs(s, dot_clob, 'pe_clob_', skip=('rax',))
        s.gpr['rax'] = var('pe_dot_res', 64)

    final, log = exec_dag(img, img.symbols['tikhonov_prefer_evex'], st, solver,
                          contracts={img.symbols['tikhonov_dot']: dot_contract_11})
    _check_requires(solver, (), log.requires, 'tikhonov_prefer_evex')
    _check_accesses(solver, (), log.loads, [(f_base, 20)], 'load', 'tikhonov_prefer_evex')
    _check_accesses(solver, (), log.stores, [], 'store', 'tikhonov_prefer_evex')
    _check_abi_preserved(solver, (), final, 'tikhonov_prefer_evex', img.symbols['tikhonov_prefer_evex'], img)
    f_bits = X.to_bv([S.select(f_mem, const(64, i)) for i in range(4)])
    ret8 = S.extract(final.gpr['rax'], 7, 0)
    # Must return 0 or 1, and MUST return 0 whenever STR_AVX512 is clear.
    _assert_unsat(solver, (), S.ult(const(8, 1), ret8), 'tikhonov_prefer_evex return not bool')
    _assert_unsat(solver, (S.not_(_has_bit(f_bits, STR_AVX512)),), S.not_(S.is_zero(ret8)),
                  'tikhonov_prefer_evex returned true without STR_AVX512')
    stats['tikhonov_prefer_evex'] = log.steps

    # 2d. tikhonov_best_seg(pref: *i64, n_modes: u32, legal_mask: u32, a: u32, b: u32) -> (u32, i64)
    # Multi-return ABI: 1st return (best_m) in eax, 2nd return (best_c) stored via out-ptr in r9.
    bs_steps = 0
    for n_modes in (2, 3, 4, 5):
        p_base = var('bs_p_%d' % n_modes, 64)
        outc_base = var('bs_outc_%d' % n_modes, 64)
        lmask = var('bs_mask_%d' % n_modes, 32)
        a_seg = var('bs_a_%d' % n_modes, 32)
        b_seg = var('bs_b_%d' % n_modes, 32)
        assumptions = (
            S.not_(S.is_zero(S.band(lmask, const(32, (1 << n_modes) - 1)))),
            S.ule(a_seg, b_seg),
            S.ule(b_seg, const(32, 23)),
        )
        st = X.fresh_state(
            img.symbols['tikhonov_best_seg'],
            [p_base, const(64, n_modes), S.zext(lmask, 64), S.zext(a_seg, 64), S.zext(b_seg, 64), outc_base],
            regions=[(p_base, S.mem_var('BSP%d' % n_modes)), (outc_base, S.mem_var('BSOC%d' % n_modes))],
        )
        final, log = exec_dag(img, img.symbols['tikhonov_best_seg'], st, solver, assumptions=assumptions)
        lbl = 'tikhonov_best_seg(n_modes=%d)' % n_modes
        _check_requires(solver, assumptions, log.requires, lbl)
        _check_accesses(solver, assumptions, log.loads, [(p_base, 120 * 8)], 'load', lbl)
        _check_accesses(solver, assumptions, log.stores, [(outc_base, 8)], 'store', lbl)
        _check_abi_preserved(solver, assumptions, final, lbl, img.symbols['tikhonov_best_seg'], img)
        best_m = S.extract(final.gpr['rax'], 31, 0)
        _assert_unsat(solver, assumptions, S.ule(const(32, n_modes), best_m), '%s: best_m >= n_modes' % lbl)
        legal_bit = S.band(S.lshr(lmask, best_m), const(32, 1))
        _assert_unsat(solver, assumptions, S.is_zero(legal_bit), '%s: best_m not in legal_mask' % lbl)
        bs_steps += log.steps
    stats['tikhonov_best_seg'] = bs_steps
    return stats


# ---------------------------------------------------------------------------
# Proof 3: tikhonov_solve_regimes for ALL 6 family specs x AMD / non-AMD
# ---------------------------------------------------------------------------
def _read_spec(img, fam):
    addr = img.symbols['tikhonov_%s_spec' % fam]
    return {
        'addr': addr,
        'gen_lo': _read_u32(img, addr + 0),
        'n_modes': _read_u32(img, addr + 4),
        'nt_mask': _read_u32(img, addr + 8),
        'rep_mask': _read_u32(img, addr + 12),
        'flags': _read_u32(img, addr + 16),
        'w_intel': _read_u64(img, addr + 48),
        'w_amd': _read_u64(img, addr + 56),
        'w_generic': _read_u64(img, addr + 64),
    }


def prove_tikhonov_solve_regimes(img, solver):
    stats = {}
    solve_addr = img.symbols['tikhonov_solve_regimes']
    mf_addr = img.symbols['tikhonov_mode_feat']
    dot_addr = img.symbols['tikhonov_dot']
    bs_addr = img.symbols['tikhonov_best_seg']
    mf_clob = callee_clobbers(img, mf_addr)
    dot_clob = callee_clobbers(img, dot_addr)
    bs_clob = callee_clobbers(img, bs_addr)

    for fam in FAMILIES:
        sp = _read_spec(img, fam)
        n_modes = sp['n_modes']
        gen_lo = sp['gen_lo']
        n_seg = TIKHONOV_K_HI - gen_lo
        assert 1 <= n_modes <= 5 and 2 <= n_seg <= 23
        w_intel_sz = img.object_sizes['tikhonov_%s_intel_w' % fam]
        w_amd_sz = img.object_sizes['tikhonov_%s_amd_w' % fam]
        w_gen_sz = img.object_sizes['tikhonov_%s_generic_w' % fam]
        assert w_intel_sz == 2 * n_modes * TIKHONOV_INTEL_F
        assert w_amd_sz == 2 * n_modes * TIKHONOV_AMD_F
        assert w_gen_sz == 2 * n_modes * TIKHONOV_INTEL_F

        fam_steps = 0
        # Split on AMD vs Intel vs Generic (3 vendor weight models) so weight pointers & n_feat are concrete.
        for vendor in ('amd', 'intel', 'generic'):
            tag = '%s_%s' % (fam, vendor)
            f_base = var('sr_f_' + tag, 64)
            om_base = var('sr_om_' + tag, 64)
            oc_base = var('sr_oc_' + tag, 64)
            lmask = var('sr_lm_' + tag, 32)
            f_mem = S.mem_var('SRF_' + tag)
            om_mem = S.mem_var('SROM_' + tag)
            oc_mem = S.mem_var('SROC_' + tag)
            f_bits = X.to_bv([S.select(f_mem, const(64, i)) for i in range(4)])

            assumptions = [S.not_(S.is_zero(S.band(lmask, const(32, (1 << n_modes) - 1))))]
            if vendor == 'amd':
                assumptions.append(_has_bit(f_bits, STR_AMD))
                exp_w_base, exp_w_sz, exp_nf = sp['w_amd'], w_amd_sz, TIKHONOV_AMD_F
            elif vendor == 'intel':
                assumptions.append(S.not_(_has_bit(f_bits, STR_AMD)))
                assumptions.append(_has_bit(f_bits, STR_INTEL))
                exp_w_base, exp_w_sz, exp_nf = sp['w_intel'], w_intel_sz, TIKHONOV_INTEL_F
            else:
                assumptions.append(S.not_(_has_bit(f_bits, STR_AMD)))
                assumptions.append(S.not_(_has_bit(f_bits, STR_INTEL)))
                exp_w_base, exp_w_sz, exp_nf = sp['w_generic'], w_gen_sz, TIKHONOV_INTEL_F

            extra_assumps = list(assumptions)
            call_seq = [0]

            def mf_contract(s, pc, log, rip, _fb=f_base, _nf=exp_nf, _tag=tag):
                log.requires.append((S.and_(pc, S.not_(S.eq(s.gpr['rdi'], _fb))), 'solve_regimes mode_feat f ptr', rip))
                xptr = s.gpr['rdx']
                log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(xptr, const(64, _nf * 4 - 1)), X.RSP0))),
                                     'solve_regimes feat overflows stack', rip))
                _clobber_regs(s, mf_clob, 'srmf_%s_%d_' % (_tag, call_seq[0]), skip=('rax',))
                s.gpr['rax'] = const(64, _nf)
                call_seq[0] += 1

            def dot_contract(s, pc, log, rip, _wb=exp_w_base, _ws=exp_w_sz, _nf=exp_nf, _tag=tag):
                wptr = s.gpr['rdi']
                xptr = s.gpr['rsi']
                nc = S.extract(s.gpr['rdx'], 31, 0)
                log.requires.append((S.and_(pc, S.not_(S.eq(nc, const(32, _nf)))), 'solve_regimes dot n_feat mismatch', rip))
                log.requires.append((S.and_(pc, S.not_(_in_range(wptr, 2 * _nf, const(64, _wb), _ws))),
                                     'solve_regimes dot weights OOB', rip))
                log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(xptr, const(64, _nf * 4 - 1)), X.RSP0))),
                                     'solve_regimes dot feat OOB', rip))
                cid = call_seq[0]
                call_seq[0] += 1
                _clobber_regs(s, dot_clob, 'srdc_%s_%d_' % (_tag, cid), skip=('rax',))
                s.gpr['rax'] = var('srdot_%s_%d' % (_tag, cid), 64)

            def bs_contract(s, pc, log, rip, _nm=n_modes, _lm=lmask, _nseg=n_seg, _tag=tag):
                pptr = s.gpr['rdi']
                nm = S.extract(s.gpr['rsi'], 31, 0)
                lm = S.extract(s.gpr['rdx'], 31, 0)
                a_s = S.extract(s.gpr['rcx'], 31, 0)
                b_s = S.extract(s.gpr['r8'], 31, 0)
                outc = s.gpr['r9']
                # Verify pref[120] and outc fit below RSP0 and arguments satisfy best_seg precondition!
                log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(pptr, const(64, 120 * 8 - 1)), X.RSP0))),
                                     'solve_regimes pref overflows stack', rip))
                log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(outc, const(64, 7)), X.RSP0))),
                                     'solve_regimes best_seg out_c overflows stack', rip))
                log.requires.append((S.and_(pc, S.not_(S.eq(nm, const(32, _nm)))), 'best_seg n_modes mismatch', rip))
                log.requires.append((S.and_(pc, S.not_(S.eq(lm, _lm))), 'best_seg legal_mask mismatch', rip))
                log.requires.append((S.and_(pc, S.ult(b_s, a_s)), 'best_seg a > b', rip))
                log.requires.append((S.and_(pc, S.ult(const(32, _nseg), b_s)), 'best_seg b > n', rip))
                cid = call_seq[0]
                call_seq[0] += 1
                bm = var('srbs_m_%s_%d' % (_tag, cid), 32)
                bc = var('srbs_c_%s_%d' % (_tag, cid), 64)
                # Postcondition proved in Theorem 2d (tikhonov_best_seg):
                extra_assumps.append(S.ult(bm, const(32, _nm)))
                extra_assumps.append(S.not_(S.is_zero(S.band(S.lshr(_lm, bm), const(32, 1)))))
                _store_bv(s, outc, bc)
                _clobber_regs(s, bs_clob, 'srbc_%s_%d_' % (_tag, cid), skip=('rax',))
                s.gpr['rax'] = S.zext(bm, 64)

            st = X.fresh_state(
                solve_addr,
                [f_base, const(64, sp['addr']), S.zext(lmask, 64), om_base, oc_base],
                regions=[(f_base, f_mem), (om_base, om_mem), (oc_base, oc_mem)],
            )
            final, log = exec_dag(
                img, solve_addr, st, solver,
                assumptions=tuple(extra_assumps),
                contracts={mf_addr: mf_contract, dot_addr: dot_contract, bs_addr: bs_contract},
            )
            lbl = 'tikhonov_solve_regimes(%s)' % tag
            all_assumps = tuple(extra_assumps)
            _check_requires(solver, all_assumps, log.requires, lbl)
            _check_accesses(solver, all_assumps, log.loads, [(f_base, 20)], 'load', lbl)
            _check_accesses(solver, all_assumps, log.stores, [(om_base, 12), (oc_base, 16)], 'store', lbl)
            _check_abi_preserved(solver, all_assumps, final, lbl, solve_addr, img)

            # Verify output modes[0..2] are ALL < n_modes and in legal_mask,
            # and output cuts are monotonic (out_cuts[0] <= out_cuts[1])!
            om_arr = final.regions[1][1]
            oc_arr = final.regions[2][1]
            c0 = X.to_bv([S.select(oc_arr, const(64, b)) for b in range(8)])
            c1 = X.to_bv([S.select(oc_arr, const(64, 8 + b)) for b in range(8)])
            checks = []
            for i in range(3):
                mi = X.to_bv([S.select(om_arr, const(64, 4 * i + b)) for b in range(4)])
                checks.append((S.ule(const(32, n_modes), mi), '%s: out_modes[%d] >= n_modes' % (lbl, i)))
                checks.append((S.is_zero(S.band(S.lshr(lmask, mi), const(32, 1))),
                               '%s: out_modes[%d] illegal' % (lbl, i)))
            checks.append((S.ult(c1, c0), '%s: out_cuts[0] > out_cuts[1]' % lbl))
            checks.append((S.and_(S.eq(c0, const(64, SIZE_MAX)), S.not_(S.eq(c1, const(64, SIZE_MAX)))),
                           '%s: c0 == SIZE_MAX but c1 != SIZE_MAX' % lbl))
            combined_bad = S.or_(*[b for b, _ in checks])
            if solver.check(*all_assumps, _abstract_bools_using(combined_bad, 'srbs_c_')) != 'unsat':
                for bad, msg in checks:
                    _assert_unsat(solver, all_assumps, bad, msg, abstract_prefix='srbs_c_')
            fam_steps += log.steps
        stats[fam] = fam_steps
    return stats


# ---------------------------------------------------------------------------
# Proof 4: All 6 resolve_<fam>_mode(f, mode) with .text ISA verification
# ---------------------------------------------------------------------------
def _family_legal_mask_smt(fam, f_bits):
    """Exact legal_mask formula matching str_build_table in dev/configs.sk."""
    if fam == 'copy_no':
        return const(32, 0x1f)
    if fam == 'copy_of':
        return const(32, 0x07)
    if fam == 'copy_ob':
        return const(32, 0x03)
    if fam == 'fill':
        return const(32, 0x07)
    if fam == 'cmp':
        return const(32, 0x03)
    if fam == 'chr':
        avx512 = _has_bit(f_bits, STR_AVX512)
        return S.ite(avx512, const(32, 1 | 4 | 8), const(32, 2 | 8))
    raise ValueError(fam)


def _collect_const_leaves(t, out):
    if S.is_const(t):
        out.add(t.val)
    elif t.op == 'ite':
        _collect_const_leaves(t.args[1], out)
        _collect_const_leaves(t.args[2], out)
    else:
        raise ProofError('non-constant function pointer term: %r' % (t,))


def _ptr_isa_ok(t, f_bits, isa_cache, img, forbid_cached_zmm=False, allow_rdpid=S.FALSE, extra_allowed=()):
    """SMT formula asserting function pointer `t` (ite tree of consts) is .text-ISA-legal."""
    if S.is_const(t):
        if t.val in extra_allowed:
            return extra_allowed[t.val]
        req, zmm_store = kernel_isa(img, t.val, isa_cache)
        return _isa_legal_for(f_bits, req, forbid_cached_zmm=forbid_cached_zmm,
                              has_cached_zmm=zmm_store, allow_rdpid=allow_rdpid)
    if t.op == 'ite':
        return S.ite(
            t.args[0],
            _ptr_isa_ok(t.args[1], f_bits, isa_cache, img, forbid_cached_zmm, allow_rdpid, extra_allowed),
            _ptr_isa_ok(t.args[2], f_bits, isa_cache, img, forbid_cached_zmm, allow_rdpid, extra_allowed),
        )
    raise ProofError('non-constant function pointer term: %r' % (t,))


def prove_resolvers(img, solver, isa_cache):
    stats = {}
    pe_addr = img.symbols['tikhonov_prefer_evex']
    pe_clob = callee_clobbers(img, pe_addr)
    for fam in FAMILIES:
        sp = _read_spec(img, fam)
        n_modes = sp['n_modes']
        nt_mask = sp['nt_mask']
        fn_name = 'resolve_%s_mode' % fam
        entry = img.symbols[fn_name]
        f_base = var('res_f_' + fam, 64)
        f_mem = S.mem_var('RESF_' + fam)
        f_bits = X.to_bv([S.select(f_mem, const(64, i)) for i in range(4)])
        lmask = _family_legal_mask_smt(fam, f_bits)
        fam_kernels = set()
        fam_steps = 0

        for mode in range(n_modes):
            pe_seq = [0]
            mode_assumps = [
                _isa_monotonic(f_bits),
                S.not_(S.is_zero(S.band(S.lshr(lmask, const(32, mode)), const(32, 1)))),
            ]
            # Abstract tikhonov_prefer_evex by its proved contract (returns arbitrary bool, 0 if !AVX512).
            def pe_contract(s, pc, log, rip, _fb=f_base, _fam=fam, _m=mode, _bits=f_bits):
                log.requires.append((S.and_(pc, S.not_(S.eq(s.gpr['rdi'], _fb))), 'resolve prefer_evex f ptr', rip))
                wptr = s.gpr['rsi']
                if not S.is_const(wptr):
                    raise ProofError('%s: symbolic prefer_evex weight ptr at %#x' % (fn_name, rip))
                sec = img.section_at(wptr.val)
                if sec is None or sec.flags & 1 or wptr.val + TIKHONOV_HW_F * 2 > sec.addr + sec.size:
                    raise ProofError('%s: invalid prefer_evex weight ptr %#x at %#x' % (fn_name, wptr.val, rip))
                cid = pe_seq[0]
                pe_seq[0] += 1
                b = var('res_pe_%s_%d_%d' % (_fam, _m, cid), 1)
                # Proved in 2c: prefer_evex returns 0 when STR_AVX512 == 0.
                ret = S.ite(_has_bit(_bits, STR_AVX512), S.zext(b, 64), const(64, 0))
                _clobber_regs(s, pe_clob, 'res_pec_%s_%d_%d_' % (_fam, _m, cid), skip=('rax',))
                s.gpr['rax'] = ret

            st = X.fresh_state(entry, [f_base, const(64, mode)], regions=[(f_base, f_mem)])
            final, log = exec_dag(img, entry, st, solver, assumptions=tuple(mode_assumps),
                                  contracts={pe_addr: pe_contract})
            lbl = '%s(mode=%d)' % (fn_name, mode)
            _check_requires(solver, tuple(mode_assumps), log.requires, lbl)
            _check_accesses(solver, tuple(mode_assumps), log.loads, [(f_base, 20)], 'load', lbl)
            _check_accesses(solver, tuple(mode_assumps), log.stores, [], 'store', lbl)
            _check_abi_preserved(solver, tuple(mode_assumps), final, lbl, entry, img)

            ret_ptr = final.gpr['rax']
            _collect_const_leaves(ret_ptr, fam_kernels)
            is_nt = bool((nt_mask >> mode) & 1)
            ok = _ptr_isa_ok(ret_ptr, f_bits, isa_cache, img, forbid_cached_zmm=not is_nt)
            _assert_unsat(solver, tuple(mode_assumps), S.not_(ok),
                          '%s: returned kernel violates ISA or cached-ZMM policy' % lbl)
            fam_steps += log.steps
        stats[fam] = {'steps': fam_steps, 'kernels': len(fam_kernels)}
    return stats


# ---------------------------------------------------------------------------
# Proof 5: str_build_table(t, f, b)
# ---------------------------------------------------------------------------
def _bundle_info(img, records, isa_cache):
    brec = records['str_bundle']
    b_addr = img.symbols['str_bundles']
    b_sz = img.object_sizes['str_bundles']
    assert b_sz and b_sz % brec.size == 0
    n_bundles = b_sz // brec.size
    slot_offs = [(name, off) for name, ty, off in brec.fields if ty.kind == 'ptr' and ty.base.kind == 'function']
    bundles = []
    for idx in range(n_bundles):
        base = b_addr + idx * brec.size
        needs = _read_u32(img, base + 8)
        req_union = 0
        any_zmm_store = False
        slots = {}
        for name, off in slot_offs:
            ptr = _read_u64(img, base + off)
            req, zmm_s = kernel_isa(img, ptr, isa_cache)
            req_union |= req
            any_zmm_store |= zmm_s
            slots[name] = ptr
        bundles.append({
            'idx': idx, 'addr': base, 'size': brec.size, 'needs': needs,
            'req': req_union, 'zmm_store': any_zmm_store, 'slots': slots,
        })
    return bundles


def prove_str_build_table(img, solver, records, isa_cache):
    trec = records['str_table']
    bundles = _bundle_info(img, records, isa_cache)
    entry = img.symbols['str_build_table']
    solve_addr = img.symbols['tikhonov_solve_regimes']
    solve_clob = callee_clobbers(img, solve_addr)
    res_addrs = {img.symbols['resolve_%s_mode' % f]: f for f in FAMILIES}
    res_clobs = {a: callee_clobbers(img, a) for a in res_addrs}
    spec_by_addr = {_read_spec(img, f)['addr']: (f, _read_spec(img, f)) for f in FAMILIES}
    toff = {name: off for name, _, off in trec.fields}

    t_base, f_base = var('bt_t', 64), var('bt_f', 64)
    f_mem = S.mem_var('BT_F')
    f_bits = X.to_bv([S.select(f_mem, const(64, i)) for i in range(4)])
    total_steps = 0

    for b in bundles:
        b_idx = b['idx']
        tag = 'b%d' % b_idx
        assumps = [
            _isa_monotonic(f_bits),
            _isa_legal_for(f_bits, b['req'], forbid_cached_zmm=True, has_cached_zmm=b['zmm_store']),
        ]
        # Verify bundle pointer is legal for the exact ISA bits it claims!
        extra_assumps = list(assumps)
        seq = [0]
        seen_fams = []

        def solve_contract(s, pc, log, rip, _fb=f_base, _bits=f_bits, _tag=tag):
            f_arg = s.gpr['rdi']
            sp_arg = s.gpr['rsi']
            lm_arg = S.extract(s.gpr['rdx'], 31, 0)
            om_arg = s.gpr['rcx']
            oc_arg = s.gpr['r8']
            log.requires.append((S.and_(pc, S.not_(S.eq(f_arg, _fb))), 'build_table solve f ptr', rip))
            if not S.is_const(sp_arg) or sp_arg.val not in spec_by_addr:
                raise ProofError('build_table: unknown spec ptr %r at %#x' % (sp_arg, rip))
            fam, sp = spec_by_addr[sp_arg.val]
            seen_fams.append(fam)
            n_modes = sp['n_modes']
            # Discharge Theorem C precondition: legal_mask has at least one bit in [0..n_modes)!
            log.requires.append((S.and_(pc, S.is_zero(S.band(lm_arg, const(32, (1 << n_modes) - 1)))),
                                 'build_table empty legal_mask for %s' % fam, rip))
            # Check exact legal_mask matches Theorem D's proven domain!
            exp_lm = _family_legal_mask_smt(fam, _bits)
            log.requires.append((S.and_(pc, S.not_(S.eq(lm_arg, exp_lm))),
                                 'build_table legal_mask mismatch for %s' % fam, rip))
            # Check stack buffers out_modes[3] and out_cuts[2] fit below RSP0.
            log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(om_arg, const(64, 11)), X.RSP0))),
                                 'build_table out_modes overflows stack', rip))
            log.requires.append((S.and_(pc, S.sle(const(64, 0), S.sub(S.add(oc_arg, const(64, 15)), X.RSP0))),
                                 'build_table out_cuts overflows stack', rip))
            # Apply Theorem C postconditions to out_modes[0..2] and out_cuts[0..1].
            cid = seq[0]
            seq[0] += 1
            for i in range(3):
                mi = var('bt_m_%s_%s_%d_%d' % (_tag, fam, cid, i), 32)
                extra_assumps.append(S.ult(mi, const(32, n_modes)))
                extra_assumps.append(S.not_(S.is_zero(S.band(S.lshr(lm_arg, mi), const(32, 1)))))
                _store_bv(s, S.add(om_arg, const(64, 4 * i)), mi)
            c0 = var('bt_c0_%s_%s_%d' % (_tag, fam, cid), 64)
            c1 = var('bt_c1_%s_%s_%d' % (_tag, fam, cid), 64)
            extra_assumps.append(S.ule(c0, c1))
            extra_assumps.append(S.or_(S.not_(S.eq(c0, const(64, SIZE_MAX))), S.eq(c1, const(64, SIZE_MAX))))
            _store_bv(s, oc_arg, c0)
            _store_bv(s, S.add(oc_arg, const(64, 8)), c1)
            _clobber_regs(s, solve_clob, 'bt_sc_%s_%d_' % (_tag, cid))

        contracts = {solve_addr: solve_contract}
        resolved_tags = {f: [] for f in FAMILIES}

        for raddr, fam in res_addrs.items():
            def make_res_contract(_fam=fam, _fb=f_base, _bits=f_bits, _tag=tag, _clob=res_clobs[raddr]):
                sp = _read_spec(img, _fam)
                exp_lm = _family_legal_mask_smt(_fam, _bits)

                def _rc(s, pc, log, rip):
                    log.requires.append((S.and_(pc, S.not_(S.eq(s.gpr['rdi'], _fb))), 'build_table resolve f ptr', rip))
                    m_arg = S.extract(s.gpr['rsi'], 31, 0)
                    # Discharge Theorem D precondition: mode < n_modes and in legal_mask!
                    log.requires.append((S.and_(pc, S.ule(const(32, sp['n_modes']), m_arg)),
                                         'build_table resolve %s mode >= n_modes' % _fam, rip))
                    log.requires.append((S.and_(pc, S.is_zero(S.band(S.lshr(exp_lm, m_arg), const(32, 1)))),
                                         'build_table resolve %s illegal mode' % _fam, rip))
                    cid = seq[0]
                    seq[0] += 1
                    ptr = var('bt_fn_%s_%s_%d' % (_tag, _fam, cid), 64)
                    resolved_tags[_fam].append(ptr)
                    _clobber_regs(s, _clob, 'bt_rc_%s_%d_' % (_tag, cid), skip=('rax',))
                    s.gpr['rax'] = ptr
                return _rc
            contracts[raddr] = make_res_contract()

        st = X.fresh_state(
            entry, [t_base, f_base, const(64, b['addr'])],
            regions=[(t_base, S.mem_var('BTT_' + tag)), (f_base, f_mem)],
        )
        final, log = exec_dag(img, entry, st, solver, assumptions=tuple(extra_assumps), contracts=contracts)
        lbl = 'str_build_table(bundle=%d)' % b_idx
        all_assumps = tuple(extra_assumps)
        _check_requires(solver, all_assumps, log.requires, lbl)
        _check_accesses(solver, all_assumps, log.loads, [(t_base, trec.size), (f_base, 20)], 'load', lbl)
        _check_accesses(solver, all_assumps, log.stores, [(t_base, trec.size)], 'store', lbl)
        _check_abi_preserved(solver, all_assumps, final, lbl, entry, img)
        assert set(seen_fams) == set(FAMILIES), (lbl, seen_fams)

        # Verify every bundle slot in t equals the bundle's exact ISA-legal pointer.
        t_arr = final.regions[0][1]
        for sname, ptr in b['slots'].items():
            got = X.to_bv([S.select(t_arr, const(64, toff[sname] + i)) for i in range(8)])
            _assert_unsat(solver, all_assumps, S.not_(S.eq(got, const(64, ptr))),
                          '%s: slot %s mismatch' % (lbl, sname))
        # Verify every family's 3 regime pointers come from Theorem D's legal resolved kernels,
        # and cuts are monotonic (cut[0] <= cut[1])!
        for fam in FAMILIES:
            ok_ptrs = resolved_tags[fam]
            assert len(ok_ptrs) == 3
            for i in range(3):
                got = X.to_bv([S.select(t_arr, const(64, toff[fam] + 8 * i + k)) for k in range(8)])
                _assert_unsat(solver, all_assumps, S.not_(S.or_(*[S.eq(got, p) for p in ok_ptrs])),
                              '%s: %s[%d] not a resolved legal kernel' % (lbl, fam, i))
            c0 = X.to_bv([S.select(t_arr, const(64, toff[fam + '_cut'] + k)) for k in range(8)])
            c1 = X.to_bv([S.select(t_arr, const(64, toff[fam + '_cut'] + 8 + k)) for k in range(8)])
            _assert_unsat(solver, all_assumps, S.ult(c1, c0), '%s: %s_cut[0] > %s_cut[1]' % (lbl, fam, fam))
        total_steps += log.steps
    return {'bundles': len(bundles), 'steps': total_steps}


# ---------------------------------------------------------------------------
# Proof 6: core_kind_slow + all 6 *_hybrid gateways
# ---------------------------------------------------------------------------
def prove_hybrid(img, solver, records):
    trec = records['str_table']
    toff = {name: off for name, _, off in trec.fields}
    ck_addr = img.symbols['str_core_kind']
    ck_size = img.object_sizes['str_core_kind']
    assert ck_size == 256
    tp_addr = img.symbols['str_table_p']
    te_addr = img.symbols['str_table_e']

    # 6a. core_kind_slow() -> u8
    cks_entry = img.symbols['core_kind_slow']
    rdpid_seq = [0]

    def rdpid_hook_cks(s, j, pc, log):
        # Distinct fresh symbolic 64-bit value on EACH rdpid call (models mid-call migration!).
        i = rdpid_seq[0]
        rdpid_seq[0] += 1
        return var('cks_rdpid_%d' % i, 64)

    def cpuid_hook_cks(s, j, pc, log):
        eax = X.read_reg(s, 'eax')
        ecx = X.read_reg(s, 'ecx')
        log.requires.append((S.and_(pc, S.not_(S.eq(eax, const(32, 0x1a)))), 'core_kind_slow cpuid leaf != 0x1a', j['offset']))
        log.requires.append((S.and_(pc, S.not_(S.is_zero(ecx))), 'core_kind_slow cpuid subleaf != 0', j['offset']))
        X.write_reg(s, 'eax', var('cks_eax1a', 32))
        X.write_reg(s, 'ebx', var('cks_ebx1a', 32))
        X.write_reg(s, 'ecx', var('cks_ecx1a', 32))
        X.write_reg(s, 'edx', var('cks_edx1a', 32))

    st = X.fresh_state(cks_entry, [])
    final, log = exec_dag(img, cks_entry, st, solver, cpuid_hook=cpuid_hook_cks, rdpid_hook=rdpid_hook_cks)
    _check_requires(solver, (), log.requires, 'core_kind_slow')
    _check_accesses(solver, (), log.loads, [], 'load', 'core_kind_slow')
    _check_accesses(solver, (), log.stores, [(const(64, ck_addr), ck_size)], 'store', 'core_kind_slow')
    _check_abi_preserved(solver, (), final, 'core_kind_slow', cks_entry, img)
    ret8 = S.extract(final.gpr['rax'], 7, 0)
    _assert_unsat(solver, (), S.and_(S.not_(S.eq(ret8, const(8, 1))), S.not_(S.eq(ret8, const(8, 2)))),
                  'core_kind_slow return not in {1, 2}')
    stats = {'core_kind_slow': log.steps}
    cks_clob = callee_clobbers(img, cks_entry)

    # 6b. All 6 *_hybrid gateways
    for fam in FAMILIES:
        name = fam + '_hybrid'
        entry = img.symbols[name]
        arg0, arg1, arg2 = var('hyb_a0_' + fam, 64), var('hyb_a1_' + fam, 64), var('hyb_a2_' + fam, 64)
        st = X.fresh_state(entry, [arg0, arg1, arg2])
        # Populate symbolic str_table_p and str_table_e cuts/ptrs for this family.
        p_fns = [var('hyb_pf_%s_%d' % (fam, i), 64) for i in range(3)]
        e_fns = [var('hyb_ef_%s_%d' % (fam, i), 64) for i in range(3)]
        p_cuts = [var('hyb_pc_%s_%d' % (fam, i), 64) for i in range(2)]
        e_cuts = [var('hyb_ec_%s_%d' % (fam, i), 64) for i in range(2)]
        for i in range(3):
            _store_bv(st, const(64, tp_addr + toff[fam] + 8 * i), p_fns[i])
            _store_bv(st, const(64, te_addr + toff[fam] + 8 * i), e_fns[i])
        for i in range(2):
            _store_bv(st, const(64, tp_addr + toff[fam + '_cut'] + 8 * i), p_cuts[i])
            _store_bv(st, const(64, te_addr + toff[fam + '_cut'] + 8 * i), e_cuts[i])
        assumps = [S.ule(p_cuts[0], p_cuts[1]), S.ule(e_cuts[0], e_cuts[1])]
        cks_ret = var('hyb_cks_ret_' + fam, 8)
        assumps.append(S.or_(S.eq(cks_ret, const(8, 1)), S.eq(cks_ret, const(8, 2))))

        def cks_contract(s, pc, log, rip, _ret=cks_ret, _fam=fam):
            _clobber_regs(s, cks_clob, 'hyb_clob_%s_' % _fam, skip=('rax',))
            s.gpr['rax'] = S.zext(_ret, 64)

        def rdpid_hook_hyb(s, j, pc, log, _fam=fam):
            return var('hyb_rdpid_' + _fam, 64)

        def tail_jmp_hook(m, s, j, pc, log):
            tgt = X.op_value(m, s, j, j['ops'][0], 64)
            log.tail_jmps.append((pc, tgt, s.gpr['rdi'], s.gpr['rsi'], s.gpr['rdx'], s.gpr['rsp'],
                                  {r: s.gpr[r] for r in X.CALLEE_SAVED}, j['offset']))

        final, log = exec_dag(
            img, entry, st, solver,
            assumptions=tuple(assumps),
            contracts={cks_entry: cks_contract},
            rdpid_hook=rdpid_hook_hyb,
            indirect_jmp_hook=tail_jmp_hook,
        )
        assert final is None and log.tail_jmps, '%s did not tail-jump cleanly' % name
        _check_requires(solver, tuple(assumps), log.requires, name)
        _check_accesses(solver, tuple(assumps), log.loads,
                        [(const(64, ck_addr), ck_size), (const(64, tp_addr), trec.size), (const(64, te_addr), trec.size)],
                        'load', name)
        _check_accesses(solver, tuple(assumps), log.stores, [], 'store', name)

        # Verify every tail-jump preserves ABI + (arg0, arg1, arg2) and picks the exact regime!
        p_exp = S.ite(S.ule(arg2, p_cuts[0]), p_fns[0], S.ite(S.ule(arg2, p_cuts[1]), p_fns[1], p_fns[2]))
        e_exp = S.ite(S.ule(arg2, e_cuts[0]), e_fns[0], S.ite(S.ule(arg2, e_cuts[1]), e_fns[1], e_fns[2]))
        all_pc = S.or_(*[pc for pc, *_ in log.tail_jmps])
        _assert_unsat(solver, tuple(assumps), S.not_(all_pc), '%s: incomplete exit coverage' % name)
        for pc, tgt, rdi, rsi, rdx, rsp, cs, rip in log.tail_jmps:
            _assert_unsat(solver, tuple(assumps), S.and_(pc, S.not_(S.eq(rdi, arg0))), '%s: rdi clobbered at %#x' % (name, rip))
            if fam == 'fill':
                rsi_ok = S.eq(S.extract(rsi, 31, 0), S.extract(arg1, 31, 0))
            elif fam == 'chr':
                rsi_ok = S.eq(S.extract(rsi, 7, 0), S.extract(arg1, 7, 0))
            else:
                rsi_ok = S.eq(rsi, arg1)
            _assert_unsat(solver, tuple(assumps), S.and_(pc, S.not_(rsi_ok)), '%s: rsi clobbered at %#x' % (name, rip))
            _assert_unsat(solver, tuple(assumps), S.and_(pc, S.not_(S.eq(rdx, arg2))), '%s: rdx clobbered at %#x' % (name, rip))
            _assert_unsat(solver, tuple(assumps), S.and_(pc, S.not_(S.eq(rsp, X.RSP0))), '%s: rsp misaligned at %#x' % (name, rip))
            for r in X.CALLEE_SAVED:
                _assert_unsat(solver, tuple(assumps), S.and_(pc, S.not_(S.eq(cs[r], var('init_' + r, 64)))),
                              '%s: %s clobbered at %#x' % (name, r, rip))
            ok_tgt = S.or_(S.eq(tgt, p_exp), S.eq(tgt, e_exp))
            _assert_unsat(solver, tuple(assumps), S.and_(pc, S.not_(ok_tgt)), '%s: wrong regime target at %#x' % (name, rip))
        stats[name] = log.steps
    return stats


# ---------------------------------------------------------------------------
# Proof 7: Full end-to-end str_dispatch on unconstrained symbolic CPUID + XCR0
# ---------------------------------------------------------------------------
def prove_str_dispatch(img, solver, records, isa_cache):
    trec = records['str_table']
    crec = records['str_config']
    toff = {name: off for name, _, off in trec.fields}
    bundles = _bundle_info(img, records, isa_cache)
    bundle_by_addr = {b['addr']: b for b in bundles}
    entry = img.symbols['str_dispatch']
    rc_addr = img.symbols['read_caches']
    bt_addr = img.symbols['str_build_table']
    rc_clob = callee_clobbers(img, rc_addr)
    bt_clob = callee_clobbers(img, bt_addr)

    # First check str_dispatch's own .text bytes: MUST be baseline SSE2 + xgetbv only (NO VEX/EVEX/SSE4.2/rdpid)!
    sd_req, sd_zmm = kernel_isa(img, entry, isa_cache)
    if (sd_req & ~REQ_XGETBV) != 0 or sd_zmm:
        raise ProofError('str_dispatch itself uses non-baseline ISA instructions: req=%#x zmm=%s' % (sd_req, sd_zmm))

    # Symbolic hardware CPUID + XCR0 state (all 32-bit registers completely unconstrained!).
    hw = {
        'max_leaf': var('hw_max_leaf', 32),
        'v_ebx': var('hw_v_ebx', 32), 'v_ecx': var('hw_v_ecx', 32), 'v_edx': var('hw_v_edx', 32),
        'eax1': var('hw_eax1', 32), 'ebx1': var('hw_ebx1', 32), 'ecx1': var('hw_ecx1', 32), 'edx1': var('hw_edx1', 32),
        'eax7_0': var('hw_eax7_0', 32), 'ebx7': var('hw_ebx7', 32), 'ecx7': var('hw_ecx7', 32), 'edx7': var('hw_edx7', 32),
        'eax7_1': var('hw_eax7_1', 32), 'ebx7_1': var('hw_ebx7_1', 32), 'ecx7_1': var('hw_ecx7_1', 32), 'edx7_1': var('hw_edx7_1', 32),
        'eax1a': var('hw_eax1a', 32), 'ebx1a': var('hw_ebx1a', 32), 'ecx1a': var('hw_ecx1a', 32), 'edx1a': var('hw_edx1a', 32),
        'ext_max': var('hw_ext_max', 32),
        'eax81': var('hw_eax81', 32), 'ebx81': var('hw_ebx81', 32), 'ecx81': var('hw_ecx81', 32), 'edx81': var('hw_edx81', 32),
        'eax821': var('hw_eax821', 32), 'ebx821': var('hw_ebx821', 32), 'ecx821': var('hw_ecx821', 32), 'edx821': var('hw_edx821', 32),
        'brand0': var('hw_brand0', 32), 'brand1': var('hw_brand1', 32), 'brand2': var('hw_brand2', 32), 'brand3': var('hw_brand3', 32),
        'ecx85': var('hw_ecx85', 32), 'ecx86': var('hw_ecx86', 32), 'edx86': var('hw_edx86', 32), 'ecx88': var('hw_ecx88', 32),
        'xcr0': var('hw_xcr0', 32),
    }

    is_intel = S.and_(S.eq(hw['v_ebx'], const(32, 0x756e6547)),
                      S.eq(hw['v_edx'], const(32, 0x49656e69)),
                      S.eq(hw['v_ecx'], const(32, 0x6c65746e)))
    is_amd = S.and_(S.eq(hw['v_ebx'], const(32, 0x68747541)),
                    S.eq(hw['v_edx'], const(32, 0x69746e65)),
                    S.eq(hw['v_ecx'], const(32, 0x444d4163)))
    translated = S.and_(
        S.ule(const(32, 0x80000004), hw['ext_max']),
        S.eq(hw['brand0'], const(32, 0x74726956)),
        S.eq(hw['brand1'], const(32, 0x416c6175)),
        S.eq(hw['brand2'], const(32, 0x656c7070)),
    )
    hw_sse42 = S.and_(
        S.not_(translated),
        S.ule(const(32, 7), hw['max_leaf']),
        _bit32(hw['ecx1'], 0), _bit32(hw['ecx1'], 9), _bit32(hw['ecx1'], 19),
        _bit32(hw['ecx1'], 20), _bit32(hw['ecx1'], 23), _bit32(hw['ecx1'], 13),
        _bit32(hw['ecx81'], 0),
    )
    hw_avx2 = S.and_(
        hw_sse42,
        _bit32(hw['ecx1'], 27), _bit32(hw['ecx1'], 28), _bit32(hw['ecx1'], 29),
        _bit32(hw['ecx1'], 12), _bit32(hw['ecx1'], 22),
        _bit32(hw['ebx7'], 5), _bit32(hw['ebx7'], 3), _bit32(hw['ebx7'], 8),
        _bit32(hw['ecx81'], 5),
        S.eq(S.band(hw['xcr0'], const(32, 0x06)), const(32, 0x06)),
    )
    hw_avx512 = S.and_(
        hw_avx2,
        _bit32(hw['ebx7'], 16), _bit32(hw['ebx7'], 30), _bit32(hw['ebx7'], 28),
        _bit32(hw['ebx7'], 17), _bit32(hw['ebx7'], 31),
        S.eq(S.band(hw['xcr0'], const(32, 0xe0)), const(32, 0xe0)),
    )
    fam_base = S.band(S.lshr(hw['eax1'], const(32, 8)), const(32, 0xf))
    fam_val = S.ite(S.eq(fam_base, const(32, 0xf)),
                    S.add(fam_base, S.band(S.lshr(hw['eax1'], const(32, 20)), const(32, 0xff))), fam_base)
    model_val = S.bor(S.band(S.lshr(hw['eax1'], const(32, 4)), const(32, 0xf)),
                      S.band(S.lshr(hw['eax1'], const(32, 12)), const(32, 0xf0)))
    is_skx = S.and_(is_intel, S.eq(fam_val, const(32, 6)), S.eq(model_val, const(32, 0x55)))
    hw_zmm = S.and_(hw_avx512, S.not_(is_skx))
    hw_hybrid_rdpid = S.and_(is_intel, S.ule(const(32, 0x1a), hw['max_leaf']),
                             _bit32(hw['edx7'], 15), _bit32(hw['ecx7'], 22))

    cpuid_seq = [0]

    def cpuid_hook(s, j, pc, log):
        eax = X.read_reg(s, 'eax')
        ecx = X.read_reg(s, 'ecx')
        rip = j['offset']
        cid = cpuid_seq[0]
        cpuid_seq[0] += 1

        if S.is_const(eax):
            lv = eax.val
            if lv == 0:
                res = (hw['max_leaf'], hw['v_ebx'], hw['v_ecx'], hw['v_edx'])
            elif lv == 1:
                res = (hw['eax1'], hw['ebx1'], hw['ecx1'], hw['edx1'])
            elif lv == 7:
                log.requires.append((S.and_(pc, S.ult(hw['max_leaf'], const(32, 7))), 'cpuid(7) with max_leaf < 7', rip))
                if S.is_const(ecx) and ecx.val == 0:
                    res = (hw['eax7_0'], hw['ebx7'], hw['ecx7'], hw['edx7'])
                elif S.is_const(ecx) and ecx.val == 1:
                    log.requires.append((S.and_(pc, S.ult(hw['eax7_0'], const(32, 1))), 'cpuid(7,1) with eax7_0 < 1', rip))
                    res = (hw['eax7_1'], hw['ebx7_1'], hw['ecx7_1'], hw['edx7_1'])
                else:
                    raise ProofError('unexpected cpuid(7, %r) at %#x' % (ecx, rip))
            elif lv == 0x1a:
                log.requires.append((S.and_(pc, S.ult(hw['max_leaf'], const(32, 0x1a))), 'cpuid(0x1a) with max_leaf < 0x1a', rip))
                log.requires.append((S.and_(pc, S.not_(_bit32(hw['edx7'], 15))), 'cpuid(0x1a) without hybrid bit', rip))
                res = (hw['eax1a'], hw['ebx1a'], hw['ecx1a'], hw['edx1a'])
            elif lv == 0x80000000:
                res = (hw['ext_max'], var('hw_e0b_%d' % cid, 32), var('hw_e0c_%d' % cid, 32), var('hw_e0d_%d' % cid, 32))
            elif lv == 0x80000001:
                res = (hw['eax81'], hw['ebx81'], hw['ecx81'], hw['edx81'])
            elif lv == 0x80000002:
                res = (hw['brand0'], hw['brand1'], hw['brand2'], hw['brand3'])
            elif lv == 0x80000005:
                log.requires.append((S.and_(pc, S.ult(hw['ext_max'], const(32, 0x80000005))), 'cpuid(0x80000005) unguarded', rip))
                res = (var('hw_85a_%d' % cid, 32), var('hw_85b_%d' % cid, 32), hw['ecx85'], var('hw_85d_%d' % cid, 32))
            elif lv == 0x80000006:
                log.requires.append((S.and_(pc, S.ult(hw['ext_max'], const(32, 0x80000006))), 'cpuid(0x80000006) unguarded', rip))
                res = (var('hw_86a_%d' % cid, 32), var('hw_86b_%d' % cid, 32), hw['ecx86'], hw['edx86'])
            elif lv == 0x80000008:
                log.requires.append((S.and_(pc, S.ult(hw['ext_max'], const(32, 0x80000008))), 'cpuid(0x80000008) unguarded', rip))
                res = (var('hw_88a_%d' % cid, 32), var('hw_88b_%d' % cid, 32), hw['ecx88'], var('hw_88d_%d' % cid, 32))
            elif lv == 0x80000021:
                log.requires.append((S.and_(pc, S.ult(hw['ext_max'], const(32, 0x80000021))), 'cpuid(0x80000021) unguarded', rip))
                res = (hw['eax821'], hw['ebx821'], hw['ecx821'], hw['edx821'])
            elif lv in (0x0b, 0x1f):
                log.requires.append((S.and_(pc, S.ult(hw['max_leaf'], const(32, lv))), 'cpuid(%#x) unguarded' % lv, rip))
                res = tuple(var('hw_topo_%x_%d_%s' % (lv, cid, r), 32) for r in ('a', 'b', 'c', 'd'))
            else:
                raise ProofError('unexpected cpuid(%#x) at %#x' % (lv, rip))
        else:
            # intel_pkg_threads uses leaf = 0x1f or 0x0b (merged via ite).
            is_valid_topo = S.or_(
                S.and_(S.eq(eax, const(32, 0x1f)), S.ule(const(32, 0x1f), hw['max_leaf'])),
                S.and_(S.eq(eax, const(32, 0x0b)), S.ule(const(32, 0x0b), hw['max_leaf'])),
            )
            log.requires.append((S.and_(pc, S.not_(is_valid_topo)), 'symbolic cpuid leaf unguarded', rip))
            res = tuple(var('hw_topo_s_%d_%s' % (cid, r), 32) for r in ('a', 'b', 'c', 'd'))

        for reg, val in zip(('eax', 'ebx', 'ecx', 'edx'), res):
            X.write_reg(s, reg, val)

    def xgetbv_hook(s, j, pc, log):
        rip = j['offset']
        ecx = X.read_reg(s, 'ecx')
        log.requires.append((S.and_(pc, S.not_(_bit32(hw['ecx1'], 27))), 'xgetbv without OSXSAVE (CPUID.01.ECX[27])', rip))
        log.requires.append((S.and_(pc, S.not_(S.is_zero(ecx))), 'xgetbv with ecx != 0', rip))
        X.write_reg(s, 'eax', hw['xcr0'])
        X.write_reg(s, 'edx', var('hw_xcr0_hi', 32))

    # Contract for read_caches (proved in Theorem 1): checks leaf guard, sets cache fields to arbitrary u32.
    rc_seq = [0]

    def read_caches_contract(s, pc, log, rip):
        cptr = s.gpr['rdi']
        leaf = X.read_reg(s, 'esi')
        ok_leaf = S.or_(
            S.and_(S.eq(leaf, const(32, 4)), S.ule(const(32, 4), hw['max_leaf'])),
            S.and_(S.eq(leaf, const(32, 0x8000001d)), is_amd,
                   S.ule(const(32, 0x8000001d), hw['ext_max']), _bit32(hw['ecx81'], 22)),
        )
        log.requires.append((S.and_(pc, S.not_(ok_leaf)), 'read_caches called with unguarded leaf', rip))
        cid = rc_seq[0]
        rc_seq[0] += 1
        for off, nm in ((0x3c, 'l1d'), (0x40, 'l2'), (0x44, 'l3'), (0x48, 'l3s'), (0x4c, 'cf')):
            _store_bv(s, S.add(cptr, const(64, off)), var('rc_out_%d_%s' % (cid, nm), 32))
        _clobber_regs(s, rc_clob, 'rc_clob_%d_' % cid)

    # Contract for str_build_table (proved in Theorem 5): checks hardware ISA soundness,
    # bundle legality, hybrid RDPID guard, and populates symbolic ISA-legal table slots + monotonic cuts!
    bt_seq = [0]
    bt_assumps = []
    # Track symbolic legal kernel pointers generated by str_build_table calls.
    legal_sym_ptrs = {}
    t_str_table = img.symbols['str_table']
    t_str_table_p = img.symbols['str_table_p']
    t_str_table_e = img.symbols['str_table_e']
    t_chosen_cfg = img.symbols['chosen_cfg']
    t_chosen_ready = img.symbols['chosen_ready']
    t_memmem_fn = img.symbols['memmem_fn']
    t_strstr_fn = img.symbols['strstr_fn']
    t_bcmp_fn = img.symbols['bcmp_fn']

    def _bundle_addr_ok(b_term, f_bits):
        return S.or_(*[
            S.and_(
                S.eq(b_term, const(64, b['addr'])),
                _isa_legal_for(f_bits, b['req'], forbid_cached_zmm=True, has_cached_zmm=b['zmm_store']),
            )
            for b in bundles
        ])

    def _facts_sound(f_bits, l1, l2, l3, l3s):
        return S.and_(
            _isa_monotonic(f_bits),
            S.or_(S.not_(_has_bit(f_bits, STR_SSE42)), hw_sse42),
            S.or_(S.not_(_has_bit(f_bits, STR_AVX2)), hw_avx2),
            S.or_(S.not_(_has_bit(f_bits, STR_AVX512)), hw_avx512),
            S.or_(S.not_(_has_bit(f_bits, STR_ZMM)), hw_zmm),
            S.or_(S.not_(translated), S.is_zero(S.band(f_bits, const(32, STR_SSE42 | STR_AVX2 | STR_AVX512 | STR_ZMM)))),
            S.or_(S.not_(_has_bit(f_bits, STR_INTEL)), is_intel),
            S.or_(S.not_(_has_bit(f_bits, STR_AMD)), is_amd),
            # log2_kb_bytes bounds: fallback in {15,18,20,24}, computed in [10, 42].
            S.ule(const(32, 10), l1), S.ule(l1, const(32, 42)),
            S.ule(const(32, 10), l2), S.ule(l2, const(32, 42)),
            S.ule(const(32, 10), l3), S.ule(l3, const(32, 42)),
            S.ule(const(32, 10), l3s), S.ule(l3s, const(32, 42)),
        )

    def build_table_contract(s, pc, log, rip):
        tptr = s.gpr['rdi']
        fptr = s.gpr['rsi']
        bptr = s.gpr['rdx']
        f_bits = _load_bv(s, fptr, 4)
        l1 = _load_bv(s, S.add(fptr, const(64, 4)), 4)
        l2 = _load_bv(s, S.add(fptr, const(64, 8)), 4)
        l3 = _load_bv(s, S.add(fptr, const(64, 12)), 4)
        l3s = _load_bv(s, S.add(fptr, const(64, 16)), 4)
        # 1. Hardware ISA soundness & monotonicity & log2 bounds!
        log.requires.append((S.and_(pc, S.not_(_facts_sound(f_bits, l1, l2, l3, l3s))),
                             'str_build_table called with unsound str_facts', rip))
        # 2. Bundle pointer is one of str_bundles[0..6] and .text-ISA-legal for f_bits!
        log.requires.append((S.and_(pc, S.not_(_bundle_addr_ok(bptr, f_bits))),
                             'str_build_table called with illegal bundle', rip))
        # 3. Target table must be str_table_p, str_table_e (only under hybrid+RDPID!), or chosen_cfg.table!
        is_pe = S.or_(S.eq(tptr, const(64, t_str_table_p)), S.eq(tptr, const(64, t_str_table_e)))
        is_cfg = S.eq(tptr, const(64, t_chosen_cfg + 16))
        log.requires.append((S.and_(pc, S.not_(S.or_(is_pe, is_cfg))), 'str_build_table unknown target table', rip))
        log.requires.append((S.and_(pc, is_pe, S.not_(hw_hybrid_rdpid)),
                             'str_table_p/e populated without Intel hybrid + RDPID', rip))
        # Populate target table with fresh symbolic ISA-legal function pointers and monotonic cuts!
        cid = bt_seq[0]
        bt_seq[0] += 1
        # Store concrete symbolic markers for every slot (representing ISA-legal kernels from Theorem 5).
        for off in range(0, 160, 8):
            pv = var('sd_bslot_%d_%d' % (cid, off), 64)
            legal_sym_ptrs[pv.id] = pv
            _store_bv(s, S.add(tptr, const(64, off)), pv)
        for fam in FAMILIES:
            for i in range(3):
                pv = var('sd_rfn_%d_%s_%d' % (cid, fam, i), 64)
                legal_sym_ptrs[pv.id] = pv
                _store_bv(s, S.add(tptr, const(64, toff[fam] + 8 * i)), pv)
            c0 = var('sd_rc0_%d_%s' % (cid, fam), 64)
            c1 = var('sd_rc1_%d_%s' % (cid, fam), 64)
            bt_assumps.append(S.ule(c0, c1))
            _store_bv(s, S.add(tptr, const(64, toff[fam + '_cut'])), c0)
            _store_bv(s, S.add(tptr, const(64, toff[fam + '_cut'] + 8)), c1)
        _store_bv(s, S.add(tptr, const(64, toff['scan_tables'])), const(64, SIZE_MAX))
        _clobber_regs(s, bt_clob, 'sd_btc_%d_' % cid)
        log.calls.append((rip, pc, tptr, f_bits, bptr))

    st = X.fresh_state(entry, [])
    final, log = exec_dag(
        img, entry, st, solver,
        contracts={rc_addr: read_caches_contract, bt_addr: build_table_contract},
        cpuid_hook=cpuid_hook,
        xgetbv_hook=xgetbv_hook,
        check_bsr_nonzero=True,
    )
    assumps = tuple(bt_assumps)
    _check_requires(solver, assumps, log.requires, 'str_dispatch')
    allowed_rw = [
        (const(64, t_str_table), trec.size),
        (const(64, t_str_table_p), trec.size),
        (const(64, t_str_table_e), trec.size),
        (const(64, t_chosen_cfg), crec.size),
        (const(64, t_chosen_ready), 4),
        (const(64, t_memmem_fn), 8),
        (const(64, t_strstr_fn), 8),
        (const(64, t_bcmp_fn), 8),
    ]
    allowed_ro = allowed_rw + [(const(64, img.symbols['str_bundles']), img.object_sizes['str_bundles'])]
    _check_accesses(solver, assumps, log.loads, allowed_ro, 'load', 'str_dispatch')
    _check_accesses(solver, assumps, log.stores, allowed_rw, 'store', 'str_dispatch')
    _check_abi_preserved(solver, assumps, final, 'str_dispatch')

    # Check chosen_ready == 1 and str_table == chosen_cfg.table.
    ready = _load_bv(final, const(64, t_chosen_ready), 4)
    _assert_unsat(solver, assumps, S.not_(S.eq(ready, const(32, 1))), 'str_dispatch: chosen_ready != 1')
    for off in range(0, trec.size, 8):
        v1 = _load_bv(final, const(64, t_str_table + off), 8)
        v2 = _load_bv(final, const(64, t_chosen_cfg + 16 + off), 8)
        _assert_unsat(solver, assumps, S.not_(S.eq(v1, v2)), 'str_dispatch: str_table != chosen_cfg.table at +%d' % off)

    # Check memmem_fn and strstr_fn are .text-ISA-legal for hardware CPUID + XCR0!
    hw_isa_bits = S.bor(
        S.ite(hw_sse42, const(32, STR_SSE42), const(32, 0)),
        S.bor(S.ite(hw_avx2, const(32, STR_AVX2), const(32, 0)),
              S.bor(S.ite(hw_avx512, const(32, STR_AVX512), const(32, 0)),
                    S.ite(hw_zmm, const(32, STR_ZMM), const(32, 0)))),
    )
    for fn_sym, fn_addr in (('memmem_fn', t_memmem_fn), ('strstr_fn', t_strstr_fn), ('bcmp_fn', t_bcmp_fn)):
        # Also verify the exported C entry `str_<name>` is a single tail-jump through `*<name>_fn(%rip)`.
        pub_sym = 'str_' + fn_sym.removesuffix('_fn')
        pub_j = img.decode(img.symbols[pub_sym])
        if (pub_j['mnemonic'] != 'jmp' or not pub_j['ops'] or pub_j['ops'][0]['kind'] != 'Memory'
                or not pub_j['ops'][0]['mem'].get('rip_rel')
                or pub_j['offset'] + pub_j['len'] + pub_j['ops'][0]['mem']['disp'] != fn_addr):
            raise ProofError('%s is not a direct tail-jump through %s (%s)' % (pub_sym, fn_sym, pub_j['gas']))
        ptr = _load_bv(final, const(64, fn_addr), 8)
        prefix = fn_sym.replace('_fn', '_scan_')
        cands = [img.symbols[prefix + tier] for tier in ('sse2', 'avx2', 'evex', 'evex512')]
        cand_ok = []
        for a in cands:
            req, zmm_s = kernel_isa(img, a, isa_cache)
            cand_ok.append(S.and_(
                S.eq(ptr, const(64, a)),
                _isa_legal_for(hw_isa_bits, req, forbid_cached_zmm=True, has_cached_zmm=zmm_s),
            ))
        _assert_unsat(solver, assumps, S.not_(S.or_(*cand_ok)), 'str_dispatch: %s violates hardware ISA' % fn_sym)
        # Also verify evex512 scanner is only chosen when hw_zmm holds!
        ev512_addr = img.symbols[prefix + 'evex512']
        _assert_unsat(solver, assumps, S.and_(S.eq(ptr, const(64, ev512_addr)), S.not_(hw_zmm)),
                      'str_dispatch: %s chose evex512 without hw_zmm' % fn_sym)

    # Check every regime slot in str_table: MUST be either one of the ISA-legal kernels
    # produced by str_build_table OR (ONLY under hw_hybrid_rdpid!) that family's *_hybrid gateway!
    # And cuts MUST remain monotonic (cut[0] <= cut[1]) after install_hybrid_regimes!
    legal_vars = list(legal_sym_ptrs.values())
    for fam in FAMILIES:
        gw_addr = img.symbols[fam + '_hybrid']
        # Confirm gateway itself ONLY uses baseline SSE2 + rdpid (no VEX/EVEX/SSE4.2).
        gw_req, gw_zmm = kernel_isa(img, gw_addr, isa_cache)
        if gw_req != REQ_RDPID or gw_zmm:
            raise ProofError('%s_hybrid uses unexpected ISA: req=%#x zmm=%s' % (fam, gw_req, gw_zmm))
        for i in range(3):
            slot = _load_bv(final, const(64, t_str_table + toff[fam] + 8 * i), 8)
            is_legal_kernel = S.or_(*[S.eq(slot, lv) for lv in legal_vars])
            is_legal_gw = S.and_(S.eq(slot, const(64, gw_addr)), hw_hybrid_rdpid)
            _assert_unsat(solver, assumps, S.not_(S.or_(is_legal_kernel, is_legal_gw)),
                          'str_dispatch: str_table.%s[%d] illegal or unguarded hybrid gateway' % (fam, i))
        c0 = _load_bv(final, const(64, t_str_table + toff[fam + '_cut']), 8)
        c1 = _load_bv(final, const(64, t_str_table + toff[fam + '_cut'] + 8), 8)
        _assert_unsat(solver, assumps, S.ult(c1, c0),
                      'str_dispatch: str_table.%s_cut[0] > cut[1]' % fam)

    return {'steps': log.steps, 'cpuid_calls': cpuid_seq[0], 'build_table_sites': len(log.calls)}


def prove_str_choose(img, solver):
    """Prove str_choose() calls str_dispatch() iff chosen_ready == 0 and returns &chosen_cfg."""
    entry = img.symbols['str_choose']
    sd_addr = img.symbols['str_dispatch']
    t_ready = img.symbols['chosen_ready']
    t_cfg = img.symbols['chosen_cfg']
    sd_clob = callee_clobbers(img, sd_addr)
    called_conds = []

    def sd_contract(s, pc, log, rip):
        called_conds.append(pc)
        _store_bv(s, const(64, t_ready), const(32, 1))
        _clobber_regs(s, sd_clob, 'ch_sd_')

    st = X.fresh_state(entry, [])
    init_ready = var('ch_init_ready', 32)
    _store_bv(st, const(64, t_ready), init_ready)
    final, log = exec_dag(img, entry, st, solver, contracts={sd_addr: sd_contract})
    _check_requires(solver, (), log.requires, 'str_choose')
    _check_accesses(solver, (), log.loads, [(const(64, t_ready), 4)], 'load', 'str_choose')
    _check_accesses(solver, (), log.stores, [], 'store', 'str_choose')
    _check_abi_preserved(solver, (), final, 'str_choose', entry, img)
    _assert_unsat(solver, (), S.not_(S.eq(final.gpr['rax'], const(64, t_cfg))), 'str_choose did not return &chosen_cfg')
    called = S.or_(*called_conds) if called_conds else S.FALSE
    _assert_unsat(solver, (), S.not_(S.eq(S.bit(called), S.bit(S.is_zero(init_ready)))),
                  'str_choose dispatch guard != (chosen_ready == 0)')
    return {'steps': log.steps}


def _patch_text(img, addr, replacement):
    """Return a shallow clone of Image with `.text` bytes at `addr` replaced by `replacement`."""
    import copy
    clone = copy.copy(img)
    clone.cache = {}
    t = copy.copy(img.text)
    buf = bytearray(t.data)
    off = addr - t.addr
    buf[off:off + len(replacement)] = replacement
    t.data = bytes(buf)
    clone.text = t
    clone.sections = [t if s is img.text else s for s in img.sections]
    return clone


def run_mutant_checks(elf_path):
    """Negative soundness checks: inject real machine-code bugs into ELF copies and assert ProofError."""
    img = X.Image(str(elf_path))
    records = parse_file(ROOT / 'common.sk', isa='sse2').records
    solver = S.Solver()
    checked = 0
    try:
        # Mutant 1: NOP out `jae` after `cmpl $0x100, %esi` in core_kind_slow (removes id < 256 guard).
        a, sz = img.symbols['core_kind_slow'], img.sizes['core_kind_slow']
        p, target_jae = a, None
        prev = None
        while p < a + sz:
            j = img.decode(p)
            if prev and prev['mnemonic'] == 'cmp' and '$0x100,' in prev['gas'] and j['mnemonic'] == 'jae':
                target_jae = (p, j['len'])
                break
            prev = j
            p += j['len']
        assert target_jae is not None, 'could not locate id < 256 guard in core_kind_slow'
        m1 = _patch_text(img, target_jae[0], b'\x90' * target_jae[1])
        try:
            prove_hybrid(m1, solver, records)
        except ProofError as e:
            assert 'out of bounds' in str(e), str(e)
            checked += 1
        else:
            raise AssertionError('mutant 1 (missing id < 256 guard) escaped dispatch proof')

        # Mutant 2: NOP out `je` before `xorl %ecx, %ecx; xgetbv` in str_dispatch (unguarded xgetbv).
        a, sz = img.symbols['str_dispatch'], img.sizes['str_dispatch']
        insns = []
        p = a
        while p < a + sz:
            j = img.decode(p)
            insns.append((p, j))
            p += j['len']
        target_je = None
        for idx, (pc, j) in enumerate(insns):
            if j['mnemonic'] == 'xgetbv' and idx >= 2 and insns[idx - 2][1]['mnemonic'] == 'je':
                target_je = (insns[idx - 2][0], insns[idx - 2][1]['len'])
                break
        assert target_je is not None, 'could not locate OSXSAVE guard before xgetbv'
        m2 = _patch_text(img, target_je[0], b'\x90' * target_je[1])
        try:
            prove_str_dispatch(m2, solver, records, {})
        except ProofError as e:
            assert 'OSXSAVE' in str(e), str(e)
            checked += 1
        else:
            raise AssertionError('mutant 2 (missing OSXSAVE guard) escaped dispatch proof')

        # Mutant 3: NOP out `je` after `movl $0x400000, %eax; andl ...` (RDPID check for hybrid install).
        target_rdpid = None
        for idx, (pc, j) in enumerate(insns):
            if (idx >= 3 and '$0x8000,' in insns[idx - 3][1]['gas']
                    and '$0x400000,' in insns[idx - 2][1]['gas']
                    and j['mnemonic'] == 'je'):
                # Match the sequence: mov $0x8000 -> and -> je -> mov $0x400000 -> and -> je
                pass
            if (idx >= 5 and '$0x8000,' in insns[idx - 5][1]['gas']
                    and '$0x400000,' in insns[idx - 2][1]['gas']
                    and j['mnemonic'] == 'je'):
                target_rdpid = (pc, j['len'])
                break
        assert target_rdpid is not None, 'could not locate RDPID guard before hybrid install'
        m3 = _patch_text(img, target_rdpid[0], b'\x90' * target_rdpid[1])
        try:
            prove_str_dispatch(m3, solver, records, {})
        except ProofError as e:
            assert 'RDPID' in str(e) or 'hybrid' in str(e), str(e)
            checked += 1
        else:
            raise AssertionError('mutant 3 (missing RDPID guard) escaped dispatch proof')

        # Mutant 4: Invert first AVX512 branch in resolve_copy_no_mode (returns EVEX without AVX512).
        a, sz = img.symbols['resolve_copy_no_mode'], img.sizes['resolve_copy_no_mode']
        p, target_br = a, None
        while p < a + sz:
            j = img.decode(p)
            if j['mnemonic'] == 'test' and '$0x4,' in j['gas']:
                nxt_j = img.decode(p + j['len'])
                if nxt_j['mnemonic'] == 'je':
                    target_br = (p + j['len'], nxt_j['len'])
                    break
            p += j['len']
        assert target_br is not None, 'could not locate AVX512 guard in resolve_copy_no_mode'
        m4 = _patch_text(img, target_br[0], b'\x90' * target_br[1])
        try:
            prove_resolvers(m4, solver, {})
        except ProofError as e:
            assert 'ISA' in str(e) or 'ZMM' in str(e), str(e)
            checked += 1
        else:
            raise AssertionError('mutant 4 (missing AVX512 check in resolver) escaped dispatch proof')
    finally:
        solver.close()
    return checked


def prove_all(elf_path):
    t0 = time.time()
    img = X.Image(str(elf_path))
    records = parse_file(ROOT / 'common.sk', isa='sse2').records
    isa_cache = {}
    solver = S.Solver()
    try:
        r1 = prove_read_caches(img, solver)
        r2 = prove_tikhonov_helpers(img, solver)
        r3 = prove_tikhonov_solve_regimes(img, solver)
        r4 = prove_resolvers(img, solver, isa_cache)
        r5 = prove_str_build_table(img, solver, records, isa_cache)
        r6 = prove_hybrid(img, solver, records)
        r7 = prove_str_dispatch(img, solver, records, isa_cache)
        r8 = prove_str_choose(img, solver)
        dt = time.time() - t0
        return {
            'result': 'proved',
            'seconds': round(dt, 2),
            'queries': solver.queries,
            'decoded_kernels': len(isa_cache),
            'read_caches': r1,
            'tikhonov_helpers': r2,
            'tikhonov_solve_regimes': r3,
            'resolvers': r4,
            'str_build_table': r5,
            'hybrid': r6,
            'str_dispatch': r7,
            'str_choose': r8,
        }
    finally:
        solver.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('elf', nargs='?', default=str(ROOT / '.build/proof/libstr.elf'))
    ap.add_argument('--check-mutants', action='store_true', help='also run negative machine-code mutant refutation checks')
    args = ap.parse_args()
    res = prove_all(args.elf)
    mut_s = ''
    if args.check_mutants:
        nmut = run_mutant_checks(args.elf)
        mut_s = ', %d/%d mutants refuted' % (nmut, nmut)
    print(
        'dispatch SMT proof Q.E.D. in %.2fs (%d queries, %d .text kernels ISA-verified%s): '
        'str_dispatch(%d steps, %d cpuid) + str_choose + read_caches + str_build_table(%d bundles) + '
        'tikhonov(6 families x 3 vendors) + 6 resolvers + core_kind_slow + 6 hybrid gateways'
        % (
            res['seconds'], res['queries'], res['decoded_kernels'], mut_s,
            res['str_dispatch']['steps'], res['str_dispatch']['cpuid_calls'],
            res['str_build_table']['bundles'],
        )
    )


if __name__ == '__main__':
    main()
