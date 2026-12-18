#!/usr/bin/env python3
"""Two-stage DP-smoothed, Mode x ISA decomposed dispatch solver for dev/lab/fleet/.

Invoked automatically by ./build to produce .build/configs.sk.

Architecture:
  Stage 1 (Per-machine exact DP smoothing):
    Projects each host's noisy 64-bucket WLS measurements onto orthogonal algorithm
    modes (loop / rep / nt; w256 / w512 for cmp/chr) and partitions each
    curve via exact piecewise-constant dynamic programming (precision-weighted pooled
    LCB + SE-attenuated per-bucket LCB + interior min_len >= 2). Kills 1-bucket noise
    spikes and VM blips while preserving genuine multi-bucket hardware regimes.

  Stage 2 (Decomposed Mode x ISA rule induction):
    - ISA axis (zero penalty for the canonical capability ladder):
      SSE2 -> SSE42 -> AVX2 -> EVEX -> EVEX512 (ZMM required only for cached 512b
      stores; read-only and NT kernels allow EVEX512 on any AVX512 CPU). Downgrading
      ISA or introducing vzeroupper requires strong, reproducible LCB evidence.
    - Mode axis (strictly forbidden from splitting on ISA bits):
      Induces shallow, capability-safe decision trees over physical memory/string
      predicates (ERMS, FSRM, FSRS, FZRM, L3_INCL, AMD, k, L1, L2, L3/thread, L3)
      using the denoised Stage-1 segment-relative regrets. Scales cleanly from
      N = 5 hosts to N = 50+ hosts.

Usage:
    python3 dev/rules.py                     # print configs.sk to stdout
    python3 dev/rules.py .build/configs.sk   # write configs.sk
    python3 dev/rules.py --bootstrap OUT     # emit capability-prior configs.sk without fleet
    python3 dev/rules.py --why               # induced trees, in-sample, LOMO & LOAO-CV regret
    python3 dev/rules.py --raw               # ANSI 1-char-per-bucket map of raw fleet winners
    python3 dev/rules.py --smooth            # Stage-1 DP smoothed runs per host & family
    python3 dev/rules.py --audit             # compare model vs DP oracle & flag scalar anomalies
    python3 dev/rules.py --fleet DIR ...     # use an alternate fleet directory
"""
import argparse
import collections
import math
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'dev'))
sys.path.insert(0, str(ROOT / 'dev/lab'))
import objective  # noqa: E402
from opt.lang import parse_file  # noqa: E402
from opt.library import discover_isa_exports  # noqa: E402

UNITS = {
    'sse2': (),
    'sse42': ('SSE42',),
    'avx2': ('SSE42', 'AVX2'),
    'evex': ('SSE42', 'AVX2', 'AVX512'),
    'evex512': ('SSE42', 'AVX2', 'AVX512'),
}
UNIT_ORDER = ('sse2', 'sse42', 'avx2', 'evex', 'evex512')
FAMILIES = ('copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr')
STR_REGIMES = 3
STR_CUTS = 2
BUNDLE_FIXED_FAMILIES = ('cmp', 'chr')
FAMILY_TYPE = {
    'copy_no': 'copy_fn',
    'copy_of': 'copy_fn',
    'copy_ob': 'copy_fn',
    'fill': 'fill_fn',
    'cmp': 'cmp_fn',
    'chr': 'chr_fn',
}
ROWS = (4, 4, 4, 4, 4)
SETTINGS = {
    'scan_tables': ['0', '256', '512', '1024', '2048', '4096', str(objective.NEVER)],
}
SETTING_DEFAULTS = {'scan_tables': str(objective.NEVER)}

# Capability hierarchy: ISA bits strictly unlock kernel families.
# ZMM guards cached 512-bit store kernels (which downclock on !ZMM CPUs like Skylake-SP).
ISA_BITS = ('SSE42', 'AVX2', 'AVX512', 'ZMM', 'ERMS')
ISA_IMPLIES = {
    'SSE42': frozenset({'SSE42'}),
    'AVX2': frozenset({'SSE42', 'AVX2'}),
    'AVX512': frozenset({'SSE42', 'AVX2', 'AVX512'}),
    'ZMM': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
    'ERMS': frozenset({'ERMS'}),
}
ISA_FORBIDS = {
    'SSE42': frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
    'AVX2': frozenset({'AVX2', 'AVX512', 'ZMM'}),
    'AVX512': frozenset({'AVX512', 'ZMM'}),
    'ZMM': frozenset({'ZMM'}),
    'ERMS': frozenset({'ERMS'}),
}
MODE_HW_BITS = ('ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL', 'AMD')
MODE_FEAT_PENALTY = {
    'ERMS': 0.20,
    'FSRM': 1.05,
    'FSRS': 1.05,
    'FZRM': 1.05,
    'L3_INCL': 1.15,
    'AMD': 1.15,
}
# Cached 512-bit store prefixes guarded by STR_ZMM (read-only and _nt_ kernels are ZMM-free).
ZMM_STORE_PREFIXES = ('memcpy_', 'memmove_', 'memset_', 'strcpy_', 'strcat_', 'copy_', 'fill_loop_')

# Regularization constants (calibrated for N=5, scaled automatically as sqrt(N/5) for N=50+).
BASE_LAM_PARAM = 0.015
BASE_LAM_MODE = 0.065
BASE_LAM_WIDTH = 0.12          # higher bar: splitting cmp/chr forfeits cmp_fixed/chr_fixed devirtualization
DP_SEG_PEN = 0.055
DP_MIN_INTERIOR_LEN = 2
DP_MAX_SEGS = 5
SCALAR_VENDOR_LAM = 0.045
ISA_EVEX_DROP_BAR = 0.015      # evex512 -> evex (same EVEX domain, zero vzeroupper)
ISA_VEX_DROP_BAR = 0.035       # AVX512 -> avx2/sse2 or AVX2 -> sse2

MODE_NEEDS = {
    'loop': frozenset(),
    'rep': frozenset({'ERMS'}),
    'nt': frozenset(),
    'nt2': frozenset({'AVX2'}),
    'w256': frozenset(),
    'w512': frozenset(),
}
MODE_PRIOR_RANK = {'loop': 0, 'w512': 0, 'w256': 1, 'rep': 2, 'nt': 3, 'nt2': 4}

# ANSI colors for --raw / --smooth terminal views (1 char per bucket, no emoji).
ANSI_RESET = '\033[0m'
ANSI_DIM = '\033[2m'
ANSI_COLORS = {
    'sse2': '\033[37m',
    'sse42': '\033[33m',
    'avx2': '\033[34;1m',
    'evex': '\033[32;1m',
    'evex512': '\033[35;1m',
    'rep': '\033[33;1m',
}


def kernel_mode(fam, name):
    """Extract orthogonal algorithm mode from a size-class kernel name."""
    if fam in ('cmp', 'chr'):
        return 'w512' if name.endswith('_evex512') else 'w256'
    if '_rep' in name:
        return 'rep'
    if '_nt2_' in name:
        return 'nt2'
    if '_nt_' in name:
        return 'nt'
    return 'loop'


def isa_of_kernel(name):
    base = name[:-6] if name.endswith('_flags') else name
    for u in reversed(UNIT_ORDER):
        if base.endswith('_' + u):
            return u
    if '_rep' in name:
        return 'rep'
    return 'sse2'


def isa_tier_of(bits):
    """Canonical ISA tier label for a CPUID bitset."""
    if 'AVX512' in bits:
        return 'evex512' if 'ZMM' in bits else 'evex'
    if 'AVX2' in bits:
        return 'avx2'
    if 'SSE42' in bits:
        return 'sse42'
    return 'sse2'


class Sources:
    """Discover all declared slots, candidates, class kernels, and STR_* bits from the .sk package."""

    def __init__(self, root):
        self.root = Path(root)
        disp = (self.root / 'dispatch.sk').read_text()
        self.bits = {k: int(v, 0) for k, v in re.findall(r'STR_(\w+)\s*=\s*(\d+|0x[0-9a-fA-F]+)', disp)}
        common = (self.root / 'common.sk').read_text()
        tbody = re.search(r'struct str_table \{(.*?)\n\}', common, re.S).group(1)
        self.slots = []
        self.params = []
        for line in tbody.splitlines():
            m = re.match(r'\s*(\w+)\s*:\s*fn\((.*?)\)\s*->\s*([^,\n]+)', line)
            if m:
                self.slots.append(m.group(1))
                continue
            m = re.match(r'\s*(\w+)\s*:\s*usize\s*,?', line)
            if m:
                self.params.append(m.group(1))

        self.unit = {}
        self.candidates = {s: [] for s in self.slots}
        self.kernels = {f: [] for f in FAMILIES}
        longest = sorted(self.slots, key=len, reverse=True)
        seen_kernels = set()
        seen_cands = set()

        exports, _ = discover_isa_exports(self.root, defines={'STR_TEST': '1'})
        for unit in UNITS:
            for name, attrs in exports[unit]:
                if 'kernel' in attrs:
                    fam, lo, hi = attrs['kernel']
                    assert fam in FAMILIES, 'unknown kernel family %s for %s' % (fam, name)
                    if (fam, name) not in seen_kernels:
                        seen_kernels.add((fam, name))
                        self.kernels[fam].append((name, int(lo), int(hi)))
                        self.unit[name] = unit
                slot = next((s for s in longest if re.fullmatch(r'%s_(%s|rep)(_[a-z0-9]+)?' % (s, '|'.join(UNITS)), name)), None)
                if slot and not name.endswith('_jcc') and (slot, name) not in seen_cands:
                    seen_cands.add((slot, name))
                    self.candidates[slot].append(name)
                    self.unit[name] = unit

        self.base_needs = {}
        for name, unit in self.unit.items():
            needs = set(UNITS[unit])
            if unit == 'evex512' and name.startswith(ZMM_STORE_PREFIXES) and '_nt_' not in name and '_nt2_' not in name:
                needs.add('ZMM')
            if '_rep' in name:
                needs.add('ERMS')
            self.base_needs[name] = frozenset(needs)

        # Every candidate & kernel also has a _jcc twin (synthesized by compiler & library.py)
        for fns in self.candidates.values():
            for name in list(fns):
                tw = name + '_jcc'
                fns.append(tw)
                self.unit[tw] = self.unit[name]
        for ks in self.kernels.values():
            for name, lo, hi in list(ks):
                tw = name + '_jcc'
                ks.append((tw, lo, hi))
                self.unit[tw] = self.unit[name]

        rank_u = list(UNITS)
        for slot, fns in self.candidates.items():
            assert fns, 'no candidate for slot %s' % slot
            fns.sort(key=lambda fn: (fn.endswith('_jcc'), -rank_u.index(self.unit[fn]), len(fn), fn))

        assert set(self.params) == set(SETTINGS), 'str_table params %s != SETTINGS %s' % (sorted(self.params), sorted(SETTINGS))

        self.class_from = 9
        self.class_to = 23
        self.param_kernels = {}
        bench_c = self.root / 'dev/lab/bench.c'
        if bench_c.exists():
            btext = bench_c.read_text()
            m = re.search(r'CLASS_FROM\s*=\s*(\d+)\s*,\s*CLASS_TO\s*=\s*(\d+)', btext)
            assert m, 'could not parse CLASS_FROM / CLASS_TO from %s' % bench_c
            self.class_from, self.class_to = int(m.group(1)), int(m.group(2))

    def expected_slots(self, host_bits):
        """Exact mapping slot -> set of expected base candidate names for a host CPUID bitset."""
        bits = frozenset(host_bits)
        exp = {}
        for s in self.slots:
            cs = {objective.strip_jcc(c) for c in self.candidates[s] if set(UNITS[self.unit[c]]) <= bits}
            if cs:
                exp[s] = cs
        for p in self.params:
            exp[p] = set(SETTINGS[p])
        for fam in FAMILIES:
            for k in range(0, self.class_to + 1):
                cs = {
                    objective.strip_jcc(name)
                    for name, lo, hi in self.kernels[fam]
                    if lo <= k <= hi and set(UNITS[self.unit[name]]) <= bits
                }
                if cs:
                    exp['%s.%d' % (fam, k)] = cs
        return exp

    def family_structure(self, fam):
        """Split a kernel family into low SSE2-only buckets (k < gen_lo) and full orthogonal range [gen_lo..63]."""
        base_ks = [(name, lo, hi) for name, lo, hi in self.kernels[fam] if not name.endswith('_jcc')]
        min_lo = min(lo for _, lo, _ in base_ks)
        # gen_lo is the first bucket where EVERY non-fixed (hi >= 63) kernel is valid (9 for copy/fill, 7 cmp, 4 chr).
        gen_lo = max(lo for _, lo, hi in base_ks if hi >= 63)
        fixed_ks = list(range(min_lo, gen_lo))
        cand_ranges = {}
        for name, lo, hi in base_ks:
            cand_ranges[name] = (min(cand_ranges[name][0], lo), max(cand_ranges[name][1], hi)) if name in cand_ranges else (lo, hi)
        return fixed_ks, gen_lo, cand_ranges


class Node:
    """Decision tree node returning either a kernel/param/mode string or branching on a predicate."""

    def __init__(self, pred=None, yes=None, no=None, choice=None, loss=0.0,
                 known_isa=frozenset(), forbidden_isa=frozenset(), known_bits=frozenset(), stats=''):
        self.pred = pred
        self.yes = yes
        self.no = no
        self.choice = choice
        self.loss = loss
        self.known_isa = known_isa
        self.forbidden_isa = forbidden_isa
        self.known_bits = known_bits
        self.stats = stats

    def predict(self, host, k=None):
        if self.choice is not None:
            return self.choice
        return self.yes.predict(host, k) if eval_pred(self.pred, host, k) else self.no.predict(host, k)

    def n_leaves(self):
        return 1 if self.choice is not None else self.yes.n_leaves() + self.no.n_leaves()

    def dump_why(self, indent=''):
        if self.choice is not None:
            return '%sreturn %s%s' % (indent, self.choice, ('  # ' + self.stats) if self.stats else '')
        return '\n'.join([
            '%sif %s:' % (indent, fmt_pred_why(self.pred)),
            self.yes.dump_why(indent + '  '),
            '%selse:' % indent,
            self.no.dump_why(indent + '  '),
        ])

    def emit_sk(self, indent, jcc_mode=False, fmt_val=None):
        """Emit clean .sk statements for this decision tree."""
        if self.choice is not None:
            val = fmt_val(self.choice) if fmt_val else self.choice
            if jcc_mode:
                can_jcc = (
                    'AMD' not in self.known_bits
                    and 'ZMM' not in self.known_bits
                    and 'AVX2' not in self.forbidden_isa
                    and 'SSE42' not in self.forbidden_isa
                )
                if can_jcc:
                    return '\n'.join([
                        '%sif f.bits & u32(STR_JCC) {' % indent,
                        '%s    return %s_jcc' % (indent, val),
                        '%s}' % indent,
                        '',
                        '%sreturn %s' % (indent, val),
                    ])
            return '%sreturn %s' % (indent, val)
        return '\n'.join([
            '%sif %s {' % (indent, fmt_pred_sk(self.pred)),
            self.yes.emit_sk(indent + '    ', jcc_mode=jcc_mode, fmt_val=fmt_val),
            '%s} else {' % indent,
            self.no.emit_sk(indent + '    ', jcc_mode=jcc_mode, fmt_val=fmt_val),
            '%s}' % indent,
        ])


def eval_pred(pred, host, k=None):
    kind = pred[0]
    if kind == 'bit':
        return pred[1] in host['bits']
    if kind == 'k_ge':
        return k >= pred[1]
    if kind == 'cache_ge':
        return k >= host[pred[1]] + pred[2]
    raise ValueError(pred)


def fmt_pred_why(pred):
    kind = pred[0]
    if kind == 'bit':
        return pred[1]
    if kind == 'k_ge':
        return 'k >= %d (%dB)' % (pred[1], 1 << pred[1])
    if kind == 'cache_ge':
        return 'k >= %s' % pred[1] if pred[2] == 0 else 'k >= %s%+d' % (pred[1], pred[2])
    return str(pred)


def fmt_pred_sk(pred):
    kind = pred[0]
    if kind == 'bit':
        return 'f.bits & u32(STR_%s)' % pred[1]
    if kind == 'k_ge':
        return 'k >= %du32' % pred[1]
    if kind == 'cache_ge':
        field, off = pred[1], pred[2]
        if off == 0:
            return 'k >= f.%s' % field
        if off > 0:
            return 'k >= f.%s + %du32' % (field, off)
        return 'k + %du32 >= f.%s' % (-off, field)
    raise ValueError(pred)


def simplify_tree(node):
    """Collapse any branch whose yes/no subtrees return identical choices."""
    if node.choice is not None:
        return node
    yes = simplify_tree(node.yes)
    no = simplify_tree(node.no)
    if yes.choice is not None and no.choice is not None and yes.choice == no.choice:
        return Node(
            choice=yes.choice,
            loss=yes.loss + no.loss,
            known_isa=node.known_isa,
            forbidden_isa=node.forbidden_isa,
            known_bits=node.known_bits,
            stats=yes.stats or no.stats,
        )
    return Node(
        pred=node.pred, yes=yes, no=no, loss=node.loss,
        known_isa=node.known_isa, forbidden_isa=node.forbidden_isa, known_bits=node.known_bits,
    )


def legal_cands_for(all_cands, cand_needs, known_isa, forbidden_isa):
    return [
        c for c in all_cands
        if cand_needs.get(c, frozenset()) <= known_isa and not (cand_needs.get(c, frozenset()) & forbidden_isa)
    ]


def canonical_rank(cand, known_bits, is_param=False, param_name=None):
    """Domain canonical preference: highest legal ISA (ZMM-safe), non-flags tie-break, non-nt."""
    if is_param:
        default = SETTING_DEFAULTS.get(param_name, '4096')
        return (cand != default, 0 if cand == str(objective.NEVER) else 1, int(cand))
    u = isa_of_kernel(cand)
    u_ord = {'evex512': 0, 'evex': 1, 'avx2': 2, 'sse42': 3, 'sse2': 4, 'rep': 5}
    if 'ZMM' not in known_bits and cand.startswith(ZMM_STORE_PREFIXES) and '_nt_' not in cand and '_nt2_' not in cand:
        u_ord['evex'] = 0
        u_ord['evex512'] = 1
    is_flags = 1 if cand.endswith('_flags') else 0
    is_nt = 1 if ('_nt_' in cand or '_nt2_' in cand) else 0
    return (is_nt, u_ord.get(u, 6), is_flags, cand)


def prior_capability_tree(all_cands, cand_needs, known_isa=frozenset(), forbidden_isa=frozenset(), known_bits=frozenset()):
    """Canonical ISA ladder with zero penalty for climbing capabilities."""
    for bit in ('AVX512', 'ZMM', 'AVX2', 'SSE42'):
        if bit in known_isa or bit in forbidden_isa:
            continue
        if bit == 'ZMM' and 'AVX512' not in known_isa:
            continue
        if any(bit in cand_needs.get(c, ()) for c in all_cands):
            yn = prior_capability_tree(all_cands, cand_needs, known_isa | ISA_IMPLIES[bit], forbidden_isa, known_bits | {bit})
            nn = prior_capability_tree(all_cands, cand_needs, known_isa, forbidden_isa | ISA_FORBIDS[bit], known_bits)
            if yn.choice is not None and nn.choice is not None and yn.choice == nn.choice:
                return yn
            return Node(pred=('bit', bit), yes=yn, no=nn, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits)
    legal = legal_cands_for(all_cands, cand_needs, known_isa, forbidden_isa) or all_cands
    c = min(legal, key=lambda x: canonical_rank(x, known_bits | known_isa))
    return Node(choice=c, loss=0.0, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits, stats='prior')


# ---------------------------------------------------------------------------
# Scalar & parameter fitting (canonical ISA prior with zero ISA-ladder penalty)
# ---------------------------------------------------------------------------

def _isa_deviation_bar(cand, canon, known_isa):
    """Minimum per-machine LCB regret required to deviate downward from the canonical ISA."""
    if cand == canon:
        return 0.0
    u_c = isa_of_kernel(cand)
    u_k = isa_of_kernel(canon)
    if u_c == u_k:
        # Same ISA variant (e.g. strcspn_avx2 vs strcspn_avx2_flags): free to pick winner on LCB.
        return 0.0
    if u_k == 'evex512' and u_c == 'evex':
        # Staying inside EVEX domain (no vzeroupper): modest bar.
        return ISA_EVEX_DROP_BAR
    if 'AVX512' in known_isa and u_c in ('avx2', 'sse42', 'sse2'):
        # Dropping from EVEX into VEX/legacy (introduces vzeroupper / halves width): high bar.
        return ISA_VEX_DROP_BAR
    if 'AVX2' in known_isa and u_c in ('sse42', 'sse2'):
        return ISA_VEX_DROP_BAR
    return 0.020


def _pick_within_tier(sub, legal, known_isa, known_bits, is_param=False, param_name=None, min_dev_machines=2):
    """Choose best candidate inside one fixed ISA capability tier (canonical ISA has 0 penalty)."""
    if not legal:
        return None, 1e9, 'empty'
    canon = min(legal, key=lambda x: canonical_rank(x, known_bits | known_isa, is_param=is_param, param_name=param_name))
    if not sub:
        return canon, 0.0, 'prior'

    n_m = len({m for m, _, _, _ in sub})
    # Evaluate every legal candidate covering all samples in this tier.
    scored = []
    canon_lcb = None
    for c in legal:
        lcb_sum = 0.0
        raw_sum = 0.0
        w_sum = 0.0
        win_m = set()
        ok = True
        for m, _, w, tbl in sub:
            if c not in tbl:
                ok = False
                break
            d, se, lcb = tbl[c]
            lcb_sum += w * lcb
            raw_sum += w * d
            w_sum += w
            if lcb == 0.0:
                win_m.add(m)
        if not ok:
            continue
        scored.append((c, lcb_sum, raw_sum, w_sum, len(win_m)))
        if c == canon:
            canon_lcb = lcb_sum

    if not scored:
        return canon, 0.0, 'prior'
    if is_param:
        def param_key(item):
            c, lcb_sum, raw_sum, w_sum, _ = item
            se_sq = sum(max(tbl[c][1], 0.005) ** 2 for _, _, _, tbl in sub)
            n_sub = max(1, len(sub))
            pool_se = math.sqrt(se_sq) / n_sub
            pool_lcb = max(0.0, (raw_sum / max(w_sum, 1e-9)) - 2.0 * pool_se)
            return (round(lcb_sum, 4), round(pool_lcb, 4), round(raw_sum, 4), canonical_rank(c, known_bits | known_isa, is_param=True, param_name=param_name))
        best = min(scored, key=param_key)
        return best[0], best[1], 'lcb=%.4f raw=%.4f n=%d' % (best[1], best[2], len(sub))

    # Canonical ISA baseline
    if canon_lcb is None:
        best = min(scored, key=lambda x: (round(x[1], 4), canonical_rank(x[0], known_bits | known_isa)))
        return best[0], best[1], 'lcb=%.4f n=%d' % (best[1], len(sub))

    best_choice = canon
    best_obj = canon_lcb
    best_lcb = canon_lcb
    for c, lcb_sum, raw_sum, w_sum, _ in scored:
        if c == canon:
            continue
        bar = _isa_deviation_bar(c, canon, known_isa)
        u_c, u_k = isa_of_kernel(c), isa_of_kernel(canon)
        # Never downgrade a whole ISA tier to a lower ISA (avx2/sse2) from a single host
        # (prevents 1-machine anomalies like single-run trace noise from breaking an entire tier).
        if u_c != u_k and not (u_k == 'evex512' and u_c == 'evex'):
            if n_m < min_dev_machines:
                continue
        pen = bar * w_sum
        obj = lcb_sum + pen
        if obj + 1e-6 < best_obj or (abs(obj - best_obj) <= 1e-6 and bar == 0.0 and raw_sum + 0.005 * w_sum < next(x[2] for x in scored if x[0] == best_choice)):
            best_choice = c
            best_obj = obj
            best_lcb = lcb_sum
    tag = 'canon' if best_choice == canon else 'dev'
    return best_choice, best_lcb, '%s lcb=%.4f n=%d' % (tag, best_lcb, len(sub))


def fit_scalar_tree(samples, hosts, all_cands, cand_needs, is_param=False, param_name=None,
                    lam_vendor=SCALAR_VENDOR_LAM, min_vendor_machines=1, min_dev_machines=2):
    """Build a canonical-ISA scalar or parameter tree (zero penalty for ISA capability splits)."""
    if is_param:
        return _fit_param_tree(samples, hosts, all_cands, param_name, lam=BASE_LAM_PARAM, min_vendor_machines=min_vendor_machines)

    def build_isa(sub, known_isa, forbidden_isa, known_bits):
        # Always split along the canonical ISA capability ladder at ZERO penalty.
        for bit in ('AVX512', 'ZMM', 'AVX2', 'SSE42'):
            if bit in known_isa or bit in forbidden_isa:
                continue
            if bit == 'ZMM' and 'AVX512' not in known_isa:
                continue
            if any(bit in cand_needs.get(c, ()) for c in all_cands):
                ys = [s for s in sub if bit in hosts[s[0]]['bits']]
                ns = [s for s in sub if bit not in hosts[s[0]]['bits']]
                yn = build_isa(ys, known_isa | ISA_IMPLIES[bit], forbidden_isa, known_bits | {bit})
                nn = build_isa(ns, known_isa, forbidden_isa | ISA_FORBIDS[bit], known_bits)
                return Node(pred=('bit', bit), yes=yn, no=nn, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits)

        legal = legal_cands_for(all_cands, cand_needs, known_isa, forbidden_isa) or all_cands
        choice, base_loss, stats = _pick_within_tier(
            sub, legal, known_isa, known_bits, min_dev_machines=min_dev_machines,
        )
        best = Node(
            choice=choice, loss=base_loss,
            known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits, stats=stats,
        )
        # Within a fixed ISA tier, allow an AMD split only when it saves substantial LCB across enough machines.
        if sub and 'AMD' not in known_bits and not ('AVX512' in known_isa and 'ZMM' not in known_isa):
            ys = [s for s in sub if 'AMD' in hosts[s[0]]['bits']]
            ns = [s for s in sub if 'AMD' not in hosts[s[0]]['bits']]
            ym = len({s[0] for s in ys})
            nm = len({s[0] for s in ns})
            if ym >= min_vendor_machines and nm >= min_vendor_machines:
                yc, yl, yst = _pick_within_tier(ys, legal, known_isa, known_bits | {'AMD'}, min_dev_machines=min_dev_machines)
                nc, nl, nst = _pick_within_tier(ns, legal, known_isa, known_bits, min_dev_machines=min_dev_machines)
                if yc != nc and yl + nl + lam_vendor < base_loss - 1e-6:
                    best = Node(
                        pred=('bit', 'AMD'),
                        yes=Node(choice=yc, loss=yl, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits | {'AMD'}, stats=yst),
                        no=Node(choice=nc, loss=nl, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits, stats=nst),
                        loss=yl + nl + lam_vendor,
                        known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits,
                    )
        return best

    return simplify_tree(build_isa(samples, frozenset(), frozenset(), frozenset()))


def _fit_param_tree(samples, hosts, all_cands, param_name, lam=BASE_LAM_PARAM, min_vendor_machines=1):
    """Shallow regularized tree for scalar numeric parameters (scan_tables)."""
    choice, base_loss, stats = _pick_within_tier(
        samples, all_cands, frozenset(), frozenset(), is_param=True, param_name=param_name,
    )
    best = Node(choice=choice, loss=base_loss, stats=stats)
    for feat in ('AVX512', 'AVX2', 'SSE42', 'AMD'):
        ys = [s for s in samples if feat in hosts[s[0]]['bits']]
        ns = [s for s in samples if feat not in hosts[s[0]]['bits']]
        if not ys or not ns:
            continue
        if feat == 'AMD' and (len({s[0] for s in ys}) < min_vendor_machines or len({s[0] for s in ns}) < min_vendor_machines):
            continue
        yc, yl, yst = _pick_within_tier(ys, all_cands, frozenset(), {feat}, is_param=True, param_name=param_name)
        nc, nl, nst = _pick_within_tier(ns, all_cands, frozenset(), frozenset(), is_param=True, param_name=param_name)
        pen = lam * (1.5 if feat == 'AMD' else 1.0)
        if yc != nc and yl + nl + pen < best.loss - 1e-6:
            best = Node(
                pred=('bit', feat),
                yes=Node(choice=yc, loss=yl, stats=yst),
                no=Node(choice=nc, loss=nl, stats=nst),
                loss=yl + nl + pen,
            )
    return simplify_tree(best)


def fit_scalar_optimal(samples, hosts, all_cands, cand_needs, lam, max_depth=4,
                       is_param=False, param_name=None, min_vendor_machines=1):
    """Backward-compatible single-slot optimal tree (used by regression tests & fixed slots).

    Respects capability safety, counterfactual ISA downgrade, and directional FSRM/ERMS semantics.
    """
    if not samples and not is_param:
        return prior_capability_tree(all_cands, cand_needs)
    if is_param:
        return _fit_param_tree(samples, hosts, all_cands, param_name, lam=lam, min_vendor_machines=min_vendor_machines)

    # Check if candidates include _rep (mixed mode + ISA single-bucket problem, as in unit test).
    has_rep = any('ERMS' in cand_needs.get(c, ()) for c in all_cands)
    if not has_rep:
        return fit_scalar_tree(
            samples, hosts, all_cands, cand_needs,
            lam_vendor=lam, min_vendor_machines=min_vendor_machines, min_dev_machines=1,
        )

    # Mixed REP + vector single-bucket case: decompose into ERMS-gated mode vs ISA.
    def eval_leaf(sub, known_isa, forbidden_isa, known_bits):
        legal = legal_cands_for(all_cands, cand_needs, known_isa, forbidden_isa) or all_cands
        if not sub:
            c = min(legal, key=lambda x: canonical_rank(x, known_bits | known_isa))
            return Node(choice=c, loss=0.0, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits, stats='prior')
        best = None
        for c in legal:
            lcb_s, raw_s, ok = 0.0, 0.0, True
            for _, _, w, tbl in sub:
                if c not in tbl:
                    ok = False
                    break
                lcb_s += w * tbl[c][2]
                raw_s += w * tbl[c][0]
            if not ok:
                continue
            key = (round(lcb_s, 4), canonical_rank(c, known_bits | known_isa), round(raw_s, 6))
            if best is None or key < best[0]:
                best = (key, c, lcb_s)
        if best is None:
            c = min(legal, key=lambda x: canonical_rank(x, known_bits | known_isa))
            return Node(choice=c, loss=1e9, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits, stats='prior')
        return Node(choice=best[1], loss=best[2], known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits)

    def solve(sub, depth, known_isa, forbidden_isa, known_bits, used):
        best = eval_leaf(sub, known_isa, forbidden_isa, known_bits)
        if depth <= 0 or not sub:
            return best
        for feat in ('ERMS', 'AVX512', 'ZMM', 'AVX2', 'SSE42', 'AMD'):
            if feat in used:
                continue
            if feat == 'ZMM' and 'AVX512' not in known_isa:
                continue
            if feat in ISA_BITS and (feat in known_isa or feat in forbidden_isa):
                continue
            ys = [s for s in sub if feat in hosts[s[0]]['bits']]
            ns = [s for s in sub if feat not in hosts[s[0]]['bits']]
            if not ys:
                continue
            if feat == 'AMD' and (not ns or len({s[0] for s in ys}) < min_vendor_machines or len({s[0] for s in ns}) < min_vendor_machines):
                continue
            if feat in ISA_BITS:
                yn = solve(ys, depth - 1, known_isa | ISA_IMPLIES[feat], forbidden_isa, known_bits | {feat}, used | {feat})
                if not any(feat in cand_needs.get(yn.predict(hosts[s[0]]), ()) for s in ys):
                    continue
                # Counterfactual downgrade on unmeasured False branch
                nsub = ns if ns else sub
                nn = solve(nsub, depth - 1, known_isa, forbidden_isa | ISA_FORBIDS[feat], known_bits, used | {feat})
                pen = lam * (0.20 if feat == 'ERMS' else 0.01)
                tot = yn.loss + (nn.loss if ns else 0.0) + pen
            else:
                yn = solve(ys, depth - 1, known_isa, forbidden_isa, known_bits | {feat}, used | {feat})
                nn = solve(ns, depth - 1, known_isa, forbidden_isa, known_bits, used | {feat})
                tot = yn.loss + nn.loss + lam * 1.5
            if tot + 1e-6 < best.loss:
                best = Node(pred=('bit', feat), yes=yn, no=nn, loss=tot,
                            known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits)
        return best

    return simplify_tree(solve(samples, max_depth, frozenset(), frozenset(), frozenset(), frozenset()))


# ---------------------------------------------------------------------------
# Stage 1: Mode -> ISA resolution & Exact DP Per-Machine Curve Smoother
# ---------------------------------------------------------------------------

def _pick_evex_variant(fam, mode, gen_lo, canon, other, rel_machines, wls):
    """Compare evex vs evex512 across rel_machines with equal weight per machine."""
    if not rel_machines:
        return canon
    k_lo = 20 if mode in ('nt', 'nt2') else gen_lo
    mach_means, mach_vars = [], []
    for m in rel_machines:
        wsum, wd = 0.0, 0.0
        for k in range(k_lo, 26):
            row = wls[m].get('%s.%d' % (fam, k), {})
            if canon in row and other in row:
                diff = row[canon][0] - row[other][0]  # >0 means other is faster than canon
                se = math.hypot(max(row[canon][1], 0.005), max(row[other][1], 0.005))
                w = 1.0 / (se * se)
                wsum += w
                wd += w * diff
        if wsum > 0:
            mach_means.append(wd / wsum)
            mach_vars.append(1.0 / wsum)
    if not mach_means:
        return canon
    nm = len(mach_means)
    mean_adv = sum(mach_means) / nm
    pool_se = math.sqrt(sum(mach_vars)) / nm
    lcb_adv = mean_adv - 2.0 * pool_se
    return other if lcb_adv > ISA_EVEX_DROP_BAR else canon


def _tier_key(tier_choice, mode, host):
    tier = isa_tier_of(host['bits'])
    if tier == 'evex512' and 'AMD' in host['bits'] and (mode, 'evex512_amd') in tier_choice:
        return 'evex512_amd'
    return tier


def resolve_mode_isa_map(fam, gcands, cand_needs, hosts, wls, train_machines, gen_lo):
    """Determine the canonical ISA kernel for each (mode, isa_tier) in a size-class family.

    Never mixes VEX (avx2) or SSE2 into an AVX512 tier; on ZMM tiers allows choosing
    evex (256-bit) over evex512 (512-bit) when pooled LCB clearly favors 256-bit
    (e.g. copy_no_loop_evex vs copy_no_loop_evex512 on Zen 4/5).
    """
    by_mode = collections.defaultdict(list)
    for c in gcands:
        by_mode[kernel_mode(fam, c)].append(c)

    # For each mode, build a clean ISA ladder tree (returns concrete kernel name).
    mode_trees = {}
    tier_choice = {}  # (mode, tier) -> concrete kernel name

    tiers_info = [
        ('sse2', frozenset()),
        ('sse42', frozenset({'SSE42'})),
        ('avx2', frozenset({'SSE42', 'AVX2'})),
        ('evex', frozenset({'SSE42', 'AVX2', 'AVX512'})),
        ('evex512', frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'})),
    ]

    for mode, mcands in by_mode.items():
        if mode == 'rep' and len(mcands) == 1:
            # Universal ERMS kernel (ICF-deduped across all ISAs).
            kname = mcands[0]
            mode_trees[mode] = Node(choice=kname, known_isa=frozenset({'ERMS'}), stats='mode=%s' % mode)
            for tname, _ in tiers_info:
                tier_choice[(mode, tname)] = kname
            continue

        if fam in ('cmp', 'chr'):
            # w512 uses evex512 on AVX512; w256 uses evex on AVX512; both fall back cleanly on AVX2/SSE2.
            for tname, tbits in tiers_info:
                legal = [c for c in mcands if cand_needs.get(c, frozenset()) <= tbits]
                if not legal:
                    legal = [c for c in gcands if cand_needs.get(c, frozenset()) <= tbits]
                if 'AVX512' in tbits:
                    want_u = 'evex512' if mode == 'w512' else 'evex'
                    pick = next((c for c in legal if isa_of_kernel(c) == want_u), legal[0])
                else:
                    pick = min(legal, key=lambda x: canonical_rank(x, tbits))
                tier_choice[(mode, tname)] = pick
            mode_trees[mode] = _tree_from_tier_map(tier_choice, mode, cand_needs, gcands)
            continue

        # loop / rep / nt modes: pick canonical ISA per tier; on evex/evex512 tiers allow data-backed
        # choice ONLY within the EVEX domain (evex vs evex512), zero vzeroupper leakage.
        extra_bits = frozenset({'ERMS'}) if mode == 'rep' else frozenset()
        for tname, tbits in tiers_info:
            check_bits = tbits | extra_bits
            legal = [c for c in mcands if cand_needs.get(c, frozenset()) <= check_bits]
            if not legal:
                if mode == 'nt2' and 'nt' in by_mode:
                    legal = [c for c in by_mode['nt'] if cand_needs.get(c, frozenset()) <= check_bits]
                if not legal:
                    legal = [c for c in gcands if cand_needs.get(c, frozenset()) <= check_bits]
            canon = min(legal, key=lambda x: canonical_rank(x, tbits))
            pick = canon
            if 'AVX512' in tbits:
                evex_cands = [c for c in legal if isa_of_kernel(c) in ('evex', 'evex512')]
                if len(evex_cands) >= 2:
                    rel_machines = [
                        m for m in train_machines
                        if isa_tier_of(hosts[m]['bits']) == tname
                    ]
                    if rel_machines:
                        other = next(c for c in evex_cands if c != canon)
                        if tname == 'evex512':
                            amd_ms = [m for m in rel_machines if 'AMD' in hosts[m]['bits']]
                            intel_ms = [m for m in rel_machines if 'AMD' not in hosts[m]['bits']]
                            if amd_ms and intel_ms:
                                pick_intel = _pick_evex_variant(fam, mode, gen_lo, canon, other, intel_ms, wls)
                                pick_amd = _pick_evex_variant(fam, mode, gen_lo, canon, other, amd_ms, wls)
                                pick = pick_intel
                                if pick_amd != pick_intel:
                                    tier_choice[(mode, 'evex512_amd')] = pick_amd
                            else:
                                pick = _pick_evex_variant(fam, mode, gen_lo, canon, other, rel_machines, wls)
                        else:
                            pick = _pick_evex_variant(fam, mode, gen_lo, canon, other, rel_machines, wls)
            tier_choice[(mode, tname)] = pick
        mode_trees[mode] = _tree_from_tier_map(tier_choice, mode, cand_needs, gcands)

    return tier_choice, mode_trees


def _tree_from_tier_map(tier_choice, mode, cand_needs, all_cands):
    """Build exact capability-safe ISA ladder tree from a {tier -> kernel} mapping."""
    pick_zmm = tier_choice[(mode, 'evex512')]
    pick_zmm_amd = tier_choice.get((mode, 'evex512_amd'), pick_zmm)
    need_zmm = (pick_zmm != tier_choice[(mode, 'evex')]) or (pick_zmm_amd != tier_choice[(mode, 'evex')])
    need_avx512 = need_zmm or tier_choice[(mode, 'evex')] != tier_choice[(mode, 'avx2')]
    need_avx2 = need_avx512 or tier_choice[(mode, 'avx2')] != tier_choice[(mode, 'sse42')]
    need_sse42 = tier_choice[(mode, 'sse42')] != tier_choice[(mode, 'sse2')]

    extra_isa = frozenset({'ERMS'}) if mode == 'rep' else frozenset()

    def leaf(tname, known_isa, forbidden_isa, known_bits):
        return Node(
            choice=tier_choice[(mode, tname)],
            known_isa=known_isa | extra_isa, forbidden_isa=forbidden_isa, known_bits=known_bits,
            stats='mode=%s' % mode,
        )

    def build_low(forbidden_isa):
        n_sse2 = leaf('sse2', frozenset(), forbidden_isa | ISA_FORBIDS['SSE42'], frozenset())
        if need_sse42:
            n_s42 = leaf('sse42', ISA_IMPLIES['SSE42'], forbidden_isa | ISA_FORBIDS['AVX2'], frozenset({'SSE42'}))
            n_low = Node(pred=('bit', 'SSE42'), yes=n_s42, no=n_sse2, forbidden_isa=forbidden_isa)
        else:
            n_low = n_sse2
        if need_avx2:
            n_a2 = leaf('avx2', ISA_IMPLIES['AVX2'], forbidden_isa, frozenset({'SSE42', 'AVX2'}))
            return Node(pred=('bit', 'AVX2'), yes=n_a2, no=n_low, forbidden_isa=forbidden_isa)
        return n_low

    if not need_avx512:
        return simplify_tree(build_low(frozenset()))

    n_no512 = build_low(ISA_FORBIDS['AVX512'])
    if need_zmm:
        zmm_bits = frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'})
        if pick_zmm_amd != pick_zmm:
            n_zmm = Node(
                pred=('bit', 'AMD'),
                yes=leaf('evex512_amd', ISA_IMPLIES['ZMM'], frozenset(), zmm_bits | {'AMD'}),
                no=leaf('evex512', ISA_IMPLIES['ZMM'], frozenset(), zmm_bits),
                known_isa=ISA_IMPLIES['ZMM'],
                known_bits=zmm_bits,
            )
        else:
            n_zmm = leaf('evex512', ISA_IMPLIES['ZMM'], frozenset(), zmm_bits)
        n_noz = leaf('evex', ISA_IMPLIES['AVX512'], ISA_FORBIDS['ZMM'], frozenset({'SSE42', 'AVX2', 'AVX512'}))
        n_512 = Node(pred=('bit', 'ZMM'), yes=n_zmm, no=n_noz, known_isa=ISA_IMPLIES['AVX512'], known_bits=frozenset({'SSE42', 'AVX2', 'AVX512'}))
    else:
        n_512 = leaf('evex', ISA_IMPLIES['AVX512'], frozenset(), frozenset({'SSE42', 'AVX2', 'AVX512'}))
    return simplify_tree(Node(pred=('bit', 'AVX512'), yes=n_512, no=n_no512))


def _mode_bucket_stats(wls_m, fam, k, legal_modes, host, tier_choice):
    """Return {mode: (delta_vs_best_mode, se)} for bucket k on one machine."""
    row = wls_m.get('%s.%d' % (fam, k), {})
    raw = {}
    for mode in legal_modes:
        c = tier_choice.get((mode, _tier_key(tier_choice, mode, host)))
        if c and c in row:
            raw[mode] = (row[c][0], max(row[c][1], 0.004))
    if not raw:
        return {}
    best_d = min(d for d, _ in raw.values())
    return {m: (d - best_d, se) for m, (d, se) in raw.items()}


def smooth_family_dp(fam, ks, host, wls_m, legal_modes, tier_choice,
                     seg_pen=DP_SEG_PEN, min_len=DP_MIN_INTERIOR_LEN, max_segs=DP_MAX_SEGS):
    """Stage-1 exact piecewise-constant DP smoother on abstract modes for one (host, family).

    Returns (segments, smoothed_bucket_regrets):
      segments = [(k0, k1, mode), ...]
      smoothed_bucket_regrets[k][mode] = (regret_lcb, raw_diff_vs_dp_mode, se)
    """
    bstats = {}
    valid_ks = []
    for k in ks:
        st = _mode_bucket_stats(wls_m, fam, k, legal_modes, host, tier_choice)
        if st:
            bstats[k] = st
            valid_ks.append(k)
    if not valid_ks:
        return [], {}

    modes_present = sorted({m for st in bstats.values() for m in st}, key=lambda x: MODE_PRIOR_RANK.get(x, 9))
    if len(modes_present) == 1:
        only = modes_present[0]
        return [(valid_ks[0], valid_ks[-1], only)], {k: {only: (0.0, 0.0, 0.004)} for k in valid_ks}

    def seg_cost(seg_ks, mode):
        wsum, wd, blcb_sum = 0.0, 0.0, 0.0
        for k in seg_ks:
            st = bstats[k]
            if mode not in st:
                return None
            d, se = st[mode]
            wsum += se * se
            wd += d
            blcb_sum += max(0.0, d - max(0.01, 2.0 * se))
        L = len(seg_ks)
        mean_d = wd / L
        pool_se = math.sqrt(wsum) / L
        pool_lcb = max(0.0, mean_d - max(0.008, 2.0 * pool_se))
        tie = 0.0008 * MODE_PRIOR_RANK.get(mode, 5) * L
        return max(L * pool_lcb, blcb_sum) + tie

    size_rank = {'loop': 0, 'rep': 1, 'nt': 2, 'nt2': 2}
    n = len(valid_ks)
    dp = [{} for _ in range(n + 1)]
    dp[0][(0, None)] = (0.0, 0, None)

    for i in range(1, n + 1):
        for j in range(0, i):
            L = i - j
            if L < min_len and not (j == 0 or i == n):
                continue
            seg_ks = valid_ks[j:i]
            for m in modes_present:
                sc = seg_cost(seg_ks, m)
                if sc is None:
                    continue
                for (s, pm), (pcost, _, _) in dp[j].items():
                    if s >= max_segs or pm == m:
                        continue
                    if pm is not None and pm in size_rank and m in size_rank and size_rank[m] <= size_rank[pm]:
                        continue
                    pen = 0.0 if s == 0 else seg_pen
                    tot = pcost + sc + pen
                    key = (s + 1, m)
                    if key not in dp[i] or tot < dp[i][key][0]:
                        dp[i][key] = (tot, j, pm)

    best_key = min(dp[n], key=lambda k: dp[n][k][0])
    segs = []
    cur_i = n
    cur_s, cur_m = best_key
    while cur_i > 0:
        _, prev_j, prev_m = dp[cur_i][(cur_s, cur_m)]
        segs.append((valid_ks[prev_j], valid_ks[cur_i - 1], cur_m))
        cur_i = prev_j
        cur_s -= 1
        cur_m = prev_m
    segs.reverse()

    # Build denoised mode regrets directly from per-bucket best-mode deltas with a
    # 3-bucket median filter across valid_ks: preserves every step transition of width >= 2
    # (never erasing genuine multi-bucket regimes below DP_SEG_PEN) while killing isolated
    # 1-bucket spikes. Use a common bucket-level SE scale so high-variance kernels (e.g.
    # 4K-aliasing REP) never earn a bigger LCB discount than cleaner, faster alternatives.
    seg_id = {}
    for sidx, (k0, k1, _) in enumerate(segs):
        for k in valid_ks:
            if k0 <= k <= k1:
                seg_id[k] = sidx

    smoothed = {}
    for idx, k in enumerate(valid_ks):
        st = bstats[k]
        best_m = min(st, key=lambda m: st[m][0])
        se_best = st[best_m][1]
        non_best_ses = [st[m][1] for m in modes_present if m in st and m != best_m]
        se_common = math.hypot(min(non_best_ses) if non_best_ses else se_best, se_best)
        row_out = {}
        for m in modes_present:
            if m not in st:
                continue
            d_k = st[m][0]
            se_k = st[m][1] if m == best_m else se_common
            if 0 < idx < len(valid_ks) - 1:
                kp, kn = valid_ks[idx - 1], valid_ks[idx + 1]
                if seg_id.get(kp) == seg_id.get(k) == seg_id.get(kn) and m in bstats[kp] and m in bstats[kn]:
                    d_k = sorted((bstats[kp][m][0], d_k, bstats[kn][m][0]))[1]
            reg = max(0.0, d_k - max(0.01, 2.0 * se_k))
            row_out[m] = (reg, d_k, se_k)
        smoothed[k] = row_out

    return segs, smoothed


# ---------------------------------------------------------------------------
# Stage 2: Decomposed Mode Tree Induction (NO ISA predicates!)
# ---------------------------------------------------------------------------

def _mode_leaf_best(sub, legal_modes):
    """Choose best legal abstract mode minimizing per-machine pooled LCB regret + tail protection."""
    if not legal_modes:
        return None, 1e9, 'empty'
    if not sub:
        m = min(legal_modes, key=lambda x: MODE_PRIOR_RANK.get(x, 9))
        return m, 0.0, 'prior'

    best = None
    best_loss = 1e9
    for mode in legal_modes:
        raw_sum, ok = 0.0, True
        by_m_reg = {}
        by_m_w = {}
        by_m_wd = {}
        by_m_n = {}
        for mach, _, tbl in sub:
            if mode not in tbl:
                ok = False
                break
            reg, signed_d, se = tbl[mode]
            se_eff = max(se, 0.006)
            raw_sum += max(0.0, signed_d)
            by_m_reg[mach] = by_m_reg.get(mach, 0.0) + reg
            by_m_w[mach] = by_m_w.get(mach, 0.0) + se_eff * se_eff
            by_m_wd[mach] = by_m_wd.get(mach, 0.0) + signed_d
            by_m_n[mach] = by_m_n.get(mach, 0) + 1
        if not ok:
            continue
        by_m = {}
        for mach, n_m in by_m_n.items():
            mean_d = by_m_wd[mach] / n_m
            pool_se = math.sqrt(by_m_w[mach]) / n_m
            pool_lcb = max(0.0, mean_d - max(0.008, 2.0 * pool_se))
            by_m[mach] = max(n_m * pool_lcb, by_m_reg[mach])
        reg_sum = sum(by_m.values())
        max_m = max(by_m.values()) if by_m else 0.0
        eff = reg_sum + 0.25 * max_m
        key = (round(eff, 4), MODE_PRIOR_RANK.get(mode, 9), round(raw_sum, 5))
        if best is None or key < best[0]:
            best = (key, mode, eff, reg_sum)
            best_loss = eff
    if best is None:
        m = min(legal_modes, key=lambda x: MODE_PRIOR_RANK.get(x, 9))
        return m, (0.0 if not sub else 1e9), 'prior'
    return best[1], best_loss, 'reg=%.3f n=%d' % (best[3], len(sub))


def _mode_pred_penalty(pred, lam):
    if pred[0] == 'bit':
        return lam * MODE_FEAT_PENALTY.get(pred[1], 1.1)
    if pred[0] == 'cache_ge':
        if pred[1] == 'l3_share_log2':
            return lam * 0.80
        if pred[1] in ('l2_log2', 'l1_log2'):
            return lam * 0.85
        return lam * 0.92
    return lam


def _mode_preds(sub, hosts, fam, legal_modes, known_erms, forbidden_erms, used_bits, min_hw_machines, allow_erms=True):
    """Enumerate strictly physical (NON-ISA!) candidate predicates for Stage-2 mode induction."""
    preds = []
    has_rep = 'rep' in legal_modes
    # 1. ERMS capability gate (only when ERMS is neither known nor forbidden and rep modes exist).
    if allow_erms and not known_erms and not forbidden_erms and has_rep:
        if any('ERMS' in hosts[mach]['bits'] for mach, _, _ in sub):
            preds.append(('bit', 'ERMS'))

    # 2. Architectural hardware bits (never ISA bits! Fast-REP bits only in REP-capable families).
    hw_bits = ('FSRM', 'FSRS', 'FZRM', 'L3_INCL', 'AMD') if has_rep else ('AMD',)
    for feat in hw_bits:
        if feat in used_bits:
            continue
        if feat in ('FSRM', 'FSRS', 'FZRM') and forbidden_erms:
            continue
        ym = {mach for mach, _, _ in sub if feat in hosts[mach]['bits']}
        nm = {mach for mach, _, _ in sub if feat not in hosts[mach]['bits']}
        if len(ym) >= min_hw_machines and len(nm) >= min_hw_machines:
            preds.append(('bit', feat))

    # 3. Fixed size thresholds k >= T.
    ks = sorted({k for _, k, _ in sub})
    for t in ks[1:]:
        preds.append(('k_ge', t))

    # 4. Cache-relative thresholds k >= cache_log2 + off.
    cache_specs = (
        ('l1_log2', range(-2, 4)),
        ('l2_log2', range(-6, 4)),
        ('l3_share_log2', range(-2, 4)),
        ('l3_log2', range(-1, 3)),
    )
    for field, offs in cache_specs:
        for off in offs:
            p = ('cache_ge', field, off)
            y_cnt = sum(1 for mach, k, _ in sub if eval_pred(p, hosts[mach], k))
            if 0 < y_cnt < len(sub):
                preds.append(p)
    return preds


def fit_mode_tree(fam, samples, hosts, all_modes, lam, max_depth=4, min_hw_machines=1):
    """Stage-2 regularized mode tree with physical monotonicity guards (ZERO ISA splits!)."""
    if len(all_modes) <= 1:
        only = all_modes[0] if all_modes else 'loop'
        return Node(choice=only, loss=0.0, stats='single')
    if not samples:
        only = min(all_modes, key=lambda x: MODE_PRIOR_RANK.get(x, 9))
        return Node(choice=only, loss=0.0, stats='prior')

    def legal_for(known_erms, forbidden_erms):
        return [
            m for m in all_modes
            if ('ERMS' not in MODE_NEEDS[m] or known_erms) and not ('ERMS' in MODE_NEEDS[m] and forbidden_erms)
        ]

    # Fast-REP bits (FSRM/FSRS/FZRM) must never reduce REP usage (prevents using FSRM as a fake AMD proxy).
    def bad_fast_rep_split(feat, yn, nn, ys, ns):
        if feat not in ('FSRM', 'FSRS', 'FZRM'):
            return False
        y_rate = sum(1 for m, k, _ in ys if yn.predict(hosts[m], k) == 'rep') / max(1, len(ys))
        n_rate = sum(1 for m, k, _ in ns if nn.predict(hosts[m], k) == 'rep') / max(1, len(ns))
        return y_rate < n_rate - 1e-6

    # Physical monotonicity in buffer size k: for every combination of hardware bits used inside
    # the subtrees, larger k must never revert backward in loop (0) <= rep (1) <= nt (2).
    # This prevents both nt -> cached reversals and synthetic-CPU oscillations (e.g. AMD+L3_INCL
    # going loop -> rep -> loop -> nt and exceeding STR_REGIMES=3).
    size_rank = {'loop': 0, 'rep': 1, 'nt': 2, 'nt2': 2}

    def tree_hw_bits(node):
        if node.choice is not None:
            return set()
        out = tree_hw_bits(node.yes) | tree_hw_bits(node.no)
        if node.pred[0] == 'bit':
            out.add(node.pred[1])
        return out

    def rank_range(node, bit_assign):
        if node.choice is not None:
            r = size_rank.get(node.choice)
            return (r, r) if r is not None else None
        if node.pred[0] == 'bit':
            return rank_range(node.yes if bit_assign[node.pred[1]] else node.no, bit_assign)
        a = rank_range(node.yes, bit_assign)
        b = rank_range(node.no, bit_assign)
        if a is None:
            return b
        if b is None:
            return a
        return (min(a[0], b[0]), max(a[1], b[1]))

    def bad_size_reversal(pred, yn, nn):
        if pred[0] not in ('k_ge', 'cache_ge'):
            return False
        hbits = sorted(tree_hw_bits(yn) | tree_hw_bits(nn))
        for mask in range(1 << len(hbits)):
            assign = {b: bool(mask & (1 << i)) for i, b in enumerate(hbits)}
            nr = rank_range(nn, assign)
            yr = rank_range(yn, assign)
            if nr is not None and yr is not None and nr[1] > yr[0]:
                return True
        return False

    memo = {}
    leaf_memo = {}

    def eval_leaf(sub_idx, legal):
        lkey = (sub_idx, tuple(legal))
        got = leaf_memo.get(lkey)
        if got is None:
            got = _mode_leaf_best([samples[i] for i in sub_idx], legal)
            leaf_memo[lkey] = got
        return got

    # Precompute sample attributes once to keep inner predicate loops fast.
    s_host = [hosts[m] for m, _, _ in samples]
    s_k = [k for _, k, _ in samples]
    s_bits = [h['bits'] for h in s_host]

    def solve(sub_idx, depth, known_erms, forbidden_erms, used_bits):
        key = (sub_idx, depth, known_erms, forbidden_erms, used_bits)
        if key in memo:
            return memo[key]
        sub = [samples[i] for i in sub_idx]
        legal = legal_for(known_erms, forbidden_erms)
        choice, base_loss, stats = eval_leaf(sub_idx, legal)
        best = Node(choice=choice, loss=base_loss, stats=stats)
        if depth <= 0 or base_loss <= 1e-4 or len(sub) < 2:
            memo[key] = best
            return best

        cands_p = _mode_preds(sub, hosts, fam, all_modes, known_erms, forbidden_erms, used_bits, min_hw_machines)
        # Diverse candidate selection with partition deduplication: predicates producing
        # the exact same (y_idx, n_idx) split only need to be explored once (lowest penalty).
        by_group = collections.defaultdict(list)
        erms_yes_legal = legal_for(True, False)
        erms_no_legal = legal_for(False, True)
        for p in cands_p:
            pen = _mode_pred_penalty(p, lam)
            if pen + 1e-6 >= best.loss:
                continue
            if p == ('bit', 'ERMS'):
                y_idx = tuple(i for i in sub_idx if 'ERMS' in s_bits[i])
                n_idx = tuple(i for i in sub_idx if 'ERMS' not in s_bits[i])
                if not y_idx:
                    continue
                _, yl, _ = eval_leaf(y_idx, erms_yes_legal)
                nl = eval_leaf(n_idx, erms_no_legal)[1] if n_idx else 0.0
                by_group[('bit', p[1])].append((yl + nl + pen, pen, p, y_idx, n_idx))
            else:
                if p[0] == 'bit':
                    feat = p[1]
                    y_idx = tuple(i for i in sub_idx if feat in s_bits[i])
                    n_idx = tuple(i for i in sub_idx if feat not in s_bits[i])
                elif p[0] == 'k_ge':
                    thr = p[1]
                    y_idx = tuple(i for i in sub_idx if s_k[i] >= thr)
                    n_idx = tuple(i for i in sub_idx if s_k[i] < thr)
                else:
                    field, off = p[1], p[2]
                    y_idx = tuple(i for i in sub_idx if s_k[i] >= s_host[i][field] + off)
                    n_idx = tuple(i for i in sub_idx if s_k[i] < s_host[i][field] + off)
                if len(y_idx) < 2 or len(n_idx) < 2:
                    continue
                _, yl, _ = eval_leaf(y_idx, legal)
                _, nl, _ = eval_leaf(n_idx, legal)
                grp = ('bit', p[1]) if p[0] == 'bit' else (p[0], p[1] if p[0] == 'cache_ge' else 'k')
                by_group[grp].append((yl + nl + pen, pen, p, y_idx, n_idx))

        top = []
        per_grp = 1 if depth >= 4 else 2
        for grp, items in by_group.items():
            items.sort(key=lambda x: (x[0], x[1], x[2]))
            top.extend(items[:(1 if grp[0] == 'bit' else per_grp)])
        top.sort(key=lambda x: (x[0], x[1], x[2]))

        seen_splits = set()
        for _, pen, p, y_idx, n_idx in top:
            if pen + 1e-6 >= best.loss:
                continue
            if p == ('bit', 'ERMS'):
                y_depth = depth if not n_idx else depth - 1
                yn = solve(y_idx, y_depth, True, False, used_bits | {'ERMS'})
                if yn.loss + pen + 1e-6 >= best.loss:
                    continue
                uses_rep = any(yn.predict(s_host[i], s_k[i]) == 'rep' for i in y_idx)
                if not uses_rep:
                    continue
                nsub_idx = n_idx if n_idx else sub_idx
                nn = solve(nsub_idx, depth - 1, False, True, used_bits | {'ERMS'})
                tot = yn.loss + (nn.loss if n_idx else 0.0) + pen
            else:
                # Non-ERMS hardware bits and threshold splits with identical (y_idx, n_idx)
                # yield identical subproblems; only distinguish fast-rep monotonicity checks.
                skey = (y_idx, n_idx, p[0] == 'bit' and p[1] in ('FSRM', 'FSRS', 'FZRM'), p[0] in ('k_ge', 'cache_ge'))
                if skey in seen_splits:
                    continue
                seen_splits.add(skey)
                nbits = used_bits | ({p[1]} if p[0] == 'bit' else frozenset())
                yn = solve(y_idx, depth - 1, known_erms, forbidden_erms, nbits)
                if yn.loss + pen + 1e-6 >= best.loss:
                    continue
                nn = solve(n_idx, depth - 1, known_erms, forbidden_erms, nbits)
                if yn.loss + nn.loss + pen + 1e-6 >= best.loss:
                    continue
                if p[0] == 'bit' and bad_fast_rep_split(p[1], yn, nn, [samples[i] for i in y_idx], [samples[i] for i in n_idx]):
                    continue
                if bad_size_reversal(p, yn, nn):
                    continue
                tot = yn.loss + nn.loss + pen
            if tot + 1e-6 < best.loss:
                best = Node(pred=p, yes=yn, no=nn, loss=tot)

        memo[key] = best
        return best

    tree = solve(tuple(range(len(samples))), max_depth, False, False, frozenset())
    return simplify_tree(tree)


def compose_mode_and_isa(mode_node, mode_trees, known_bits=frozenset(), forbidden_bits=frozenset(), known_isa=frozenset(), forbidden_isa=frozenset()):
    """Substitute each abstract mode leaf with its capability-safe ISA ladder subtree."""
    if mode_node.choice is not None:
        sub = mode_trees[mode_node.choice]
        return _stamp_context(sub, known_bits=known_bits, forbidden_bits=forbidden_bits, known_isa=known_isa, forbidden_isa=forbidden_isa)
    p = mode_node.pred
    yk_bits = known_bits | ({p[1]} if p[0] == 'bit' else frozenset())
    nf_bits = forbidden_bits | ({p[1]} if p[0] == 'bit' else frozenset())
    yk_isa = known_isa | (ISA_IMPLIES[p[1]] if p[0] == 'bit' and p[1] in ISA_IMPLIES else frozenset())
    nf_isa = forbidden_isa | (ISA_FORBIDS[p[1]] if p[0] == 'bit' and p[1] in ISA_FORBIDS else frozenset())
    yn = compose_mode_and_isa(mode_node.yes, mode_trees, yk_bits, forbidden_bits, yk_isa, forbidden_isa)
    nn = compose_mode_and_isa(mode_node.no, mode_trees, known_bits, nf_bits, known_isa, nf_isa)
    return simplify_tree(Node(pred=p, yes=yn, no=nn, known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits))


def _stamp_context(node, known_bits=frozenset(), forbidden_bits=frozenset(), known_isa=frozenset(), forbidden_isa=frozenset()):
    """Propagate outer branch facts (AMD, ERMS, etc.) into leaf metadata and prune redundant bit tests."""
    if node.choice is not None:
        return Node(
            choice=node.choice,
            loss=node.loss,
            known_isa=node.known_isa | known_isa,
            forbidden_isa=node.forbidden_isa | forbidden_isa,
            known_bits=node.known_bits | known_bits,
            stats=node.stats,
        )
    p = node.pred
    if p[0] == 'bit':
        if p[1] in known_bits:
            return _stamp_context(node.yes, known_bits, forbidden_bits, known_isa, forbidden_isa)
        if p[1] in forbidden_bits:
            return _stamp_context(node.no, known_bits, forbidden_bits, known_isa, forbidden_isa)
    yk_bits = known_bits | ({p[1]} if p[0] == 'bit' else frozenset())
    nf_bits = forbidden_bits | ({p[1]} if p[0] == 'bit' else frozenset())
    yk_isa = known_isa | (ISA_IMPLIES[p[1]] if p[0] == 'bit' and p[1] in ISA_IMPLIES else frozenset())
    nf_isa = forbidden_isa | (ISA_FORBIDS[p[1]] if p[0] == 'bit' and p[1] in ISA_FORBIDS else frozenset())
    return simplify_tree(Node(
        pred=p,
        yes=_stamp_context(node.yes, yk_bits, forbidden_bits, yk_isa, forbidden_isa),
        no=_stamp_context(node.no, known_bits, nf_bits, known_isa, nf_isa),
        loss=node.loss,
        known_isa=node.known_isa | known_isa,
        forbidden_isa=node.forbidden_isa | forbidden_isa,
        known_bits=node.known_bits | known_bits,
    ))


def fit_model(src, hosts, wls, train_machines):
    """Fit full 2-stage DP + Mode x ISA dispatch model on train_machines."""
    n_m = len(train_machines)
    scale = math.sqrt(max(1, n_m) / 5.0)
    min_hw = 1 if n_m <= 6 else max(2, int(round(0.05 * n_m)))
    min_dev = 2 if n_m >= 2 else 1

    scalar_trees = {}
    for slot in src.slots:
        cands = sorted({objective.strip_jcc(c) for c in src.candidates[slot]})
        samples = [(m, None, 1.0, wls[m][slot]) for m in train_machines if slot in wls[m]]
        scalar_trees[slot] = fit_scalar_tree(
            samples, hosts, cands, src.base_needs,
            lam_vendor=SCALAR_VENDOR_LAM * scale,
            min_vendor_machines=min_hw,
            min_dev_machines=min_dev,
        )

    param_trees = {}
    for p in src.params:
        samples = [(m, None, 1.0, wls[m][p]) for m in train_machines if p in wls[m]]
        param_trees[p] = _fit_param_tree(
            samples, hosts, SETTINGS[p], p, lam=BASE_LAM_PARAM * scale, min_vendor_machines=min_hw,
        )

    fixed_trees = {}
    class_trees = {}
    mode_trees_by_fam = {}
    dp_smooth_by_fam = {}
    family_meta = {}

    for fam in FAMILIES:
        fixed_ks, gen_lo, cand_ranges = src.family_structure(fam)
        family_meta[fam] = (fixed_ks, gen_lo, cand_ranges)
        # Low buckets k < gen_lo are only reachable from pure SSE2 entries: always safe SSE2 prior.
        for kf in fixed_ks:
            kcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= kf <= hi and 'ERMS' not in src.base_needs.get(c, ()))
            if not kcands:
                kcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= kf <= hi)
            fixed_trees[(fam, kf)] = prior_capability_tree(kcands, src.base_needs)

        gcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= gen_lo and hi >= 63)
        all_modes = sorted({kernel_mode(fam, c) for c in gcands}, key=lambda x: MODE_PRIOR_RANK.get(x, 9))
        tier_choice, isa_trees = resolve_mode_isa_map(fam, gcands, src.base_needs, hosts, wls, train_machines, gen_lo)

        # Stage 1: DP smooth every training host's curve for this family.
        dp_info = {}
        stage2_samples = []
        for m in train_machines:
            h = hosts[m]
            if fam in ('cmp', 'chr') and 'AVX512' not in h['bits']:
                # Non-AVX512 hosts cannot distinguish w256 vs w512; keep them out of width tree fitting.
                continue
            ks = [k for k in range(gen_lo, 26) if '%s.%d' % (fam, k) in wls[m]]
            legal_m = [mode for mode in all_modes if MODE_NEEDS[mode] <= h['bits']]
            segs, smoothed = smooth_family_dp(fam, ks, h, wls[m], legal_m, tier_choice)
            dp_info[m] = (segs, smoothed)
            for k, row in smoothed.items():
                stage2_samples.append((m, k, row))
        dp_smooth_by_fam[fam] = dp_info

        # Stage 2: Fit physical mode tree & compose with canonical ISA ladders.
        if fam in ('cmp', 'chr'):
            width_tree = fit_mode_tree(
                fam, stage2_samples, hosts, ['w256', 'w512'],
                lam=BASE_LAM_WIDTH * scale, max_depth=3, min_hw_machines=min_hw,
            )
            mode_trees_by_fam[fam] = width_tree
            # Hoist AVX512 outside the width tree so non-AVX512 CPUs never test k_wide!
            hi_tree = _replace_leaves(width_tree, {'w256': tier_choice[('w256', 'evex')], 'w512': tier_choice[('w512', 'evex512')]},
                                      known_isa=ISA_IMPLIES['AVX512'], known_bits=frozenset({'SSE42', 'AVX2', 'AVX512'}))
            lo_a2 = Node(choice=tier_choice[('w256', 'avx2')], known_isa=ISA_IMPLIES['AVX2'],
                         forbidden_isa=ISA_FORBIDS['AVX512'], known_bits=frozenset({'SSE42', 'AVX2'}), stats='canon')
            lo_s2 = Node(choice=tier_choice[('w256', 'sse2')], known_isa=frozenset(),
                         forbidden_isa=ISA_FORBIDS['AVX2'], known_bits=frozenset(), stats='canon')
            lo_tree = Node(pred=('bit', 'AVX2'), yes=lo_a2, no=lo_s2, forbidden_isa=ISA_FORBIDS['AVX512'])
            class_trees[fam] = simplify_tree(Node(pred=('bit', 'AVX512'), yes=hi_tree, no=lo_tree))
        else:
            mtree = fit_mode_tree(
                fam, stage2_samples, hosts, all_modes,
                lam=BASE_LAM_MODE * scale, max_depth=4, min_hw_machines=min_hw,
            )
            mode_trees_by_fam[fam] = mtree
            class_trees[fam] = compose_mode_and_isa(mtree, isa_trees)

    return {
        'scalar': scalar_trees,
        'param': param_trees,
        'fixed': fixed_trees,
        'class': class_trees,
        'mode_trees': mode_trees_by_fam,
        'dp_smooth': dp_smooth_by_fam,
        'family_meta': family_meta,
    }


def _replace_leaves(node, mapping, known_isa=frozenset(), forbidden_isa=frozenset(), known_bits=frozenset()):
    if node.choice is not None:
        return Node(
            choice=mapping[node.choice], loss=node.loss,
            known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits, stats=node.stats,
        )
    p = node.pred
    yk = known_bits | ({p[1]} if p[0] == 'bit' else frozenset())
    return simplify_tree(Node(
        pred=p,
        yes=_replace_leaves(node.yes, mapping, known_isa, forbidden_isa, yk),
        no=_replace_leaves(node.no, mapping, known_isa, forbidden_isa, known_bits),
        known_isa=known_isa, forbidden_isa=forbidden_isa, known_bits=known_bits,
    ))


# ---------------------------------------------------------------------------
# CPU bitset enumeration, bundle extraction, prediction, strict validation
# ---------------------------------------------------------------------------

def valid_cpu_bitsets():
    """All physically valid x86-64 CPUID feature combinations for bundle/dispatch verification."""
    tiers = [
        frozenset(),
        frozenset({'SSE42'}),
        frozenset({'SSE42', 'AVX2'}),
        frozenset({'SSE42', 'AVX2', 'AVX512'}),
        frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
    ]
    out = []
    for tier in tiers:
        amd_opts = (False,) if ('AVX512' in tier and 'ZMM' not in tier) else (False, True)
        for amd in amd_opts:
            jcc_opts = (False, True) if (not amd and 'AVX2' in tier and 'ZMM' not in tier) else (False,)
            for jcc in jcc_opts:
                for erms in (False, True):
                    fsrm_opts = (False, True) if erms else (False,)
                    for fsrm in fsrm_opts:
                        fsrs_opts = (False, True) if erms else (False,)
                        for fsrs in fsrs_opts:
                            fzrm_opts = (False, True) if erms else (False,)
                            for fzrm in fzrm_opts:
                                for l3_incl in (False, True):
                                    b = set(tier)
                                    if amd:
                                        b.add('AMD')
                                    if jcc:
                                        b.add('JCC')
                                    if erms:
                                        b.add('ERMS')
                                    if fsrm:
                                        b.add('FSRM')
                                    if fsrs:
                                        b.add('FSRS')
                                    if fzrm:
                                        b.add('FZRM')
                                    if l3_incl:
                                        b.add('L3_INCL')
                                    out.append(frozenset(b))
    return out


def bundle_name_of(bits):
    """Canonical architectural bundle name (compact, stable, human-readable)."""
    if 'AVX512' in bits:
        base = 'evex512' if 'ZMM' in bits else 'evex'
    elif 'AVX2' in bits:
        base = 'avx2'
    elif 'SSE42' in bits:
        base = 'sse42'
    else:
        base = 'base'
    if 'JCC' in bits:
        return base + '_jcc'
    return base


def const_for_bits(node, bits):
    """If a decision tree depends only on CPU feature bits under bits (independent of k/caches), return its leaf."""
    if node.choice is not None:
        return node.choice
    if node.pred[0] == 'bit':
        return const_for_bits(node.yes if node.pred[1] in bits else node.no, bits)
    y = const_for_bits(node.yes, bits)
    n = const_for_bits(node.no, bits)
    return y if y is not None and y == n else None


def depends_on_k(node):
    if node.choice is not None:
        return False
    if node.pred[0] in ('k_ge', 'cache_ge'):
        return True
    return depends_on_k(node.yes) or depends_on_k(node.no)


def compress_regimes(tree, host, gen_lo, jcc=False):
    """Compress k in [gen_lo..63] into (fns[STR_REGIMES], cuts[STR_CUTS]) where size_class(n) < k iff n <= (1 << k)."""
    suf = '_jcc' if jcc else ''
    cur = tree.predict(host, gen_lo) + suf
    fns = [cur]
    cuts = []
    for k in range(gen_lo + 1, 64):
        nxt = tree.predict(host, k) + suf
        if nxt != cur:
            cuts.append(1 << k)
            fns.append(nxt)
            cur = nxt
    if len(fns) > STR_REGIMES:
        raise ValueError('exceeded STR_REGIMES=%d (%d regimes: %s, cuts=%s) for %s' % (
            STR_REGIMES, len(fns), fns, cuts, host,
        ))
    while len(fns) < STR_REGIMES:
        fns.append(fns[-1])
    while len(cuts) < STR_CUTS:
        cuts.append((1 << 64) - 1)
    return fns, cuts


def predict_regimes(src, model, host):
    """Return {fam: (fns[STR_REGIMES], cuts[STR_CUTS])} for every size-class family on host."""
    jcc = 'JCC' in host['bits']
    out = {}
    for fam in FAMILIES:
        _, gen_lo, _ = model['family_meta'][fam]
        out[fam] = compress_regimes(model['class'][fam], host, gen_lo, jcc=jcc)
    return out


def extract_bundles(src, model):
    """Enumerate all reachable scalar entry bundles and build an exact minimal selector tree."""
    bundles = []
    by_key = {}
    bit_to_bundle = {}
    all_bitsets = sorted(
        valid_cpu_bitsets(),
        key=lambda b: (
            'AVX512' in b, 'ZMM' in b, 'AVX2' in b, 'SSE42' in b,
            'JCC' in b, 'AMD' in b, 'ERMS' in b, 'FSRM' in b, 'FSRS' in b, 'FZRM' in b, 'L3_INCL' in b,
        ),
    )
    class_trees = model.get('class', {})
    for bits in all_bitsets:
        host = {'bits': bits, 'l1_log2': 15, 'l2_log2': 18, 'l3_log2': 24, 'l3_share_log2': 20}
        jcc = 'JCC' in bits
        fns = tuple(
            model['scalar'][s].predict(host) + ('_jcc' if jcc else '')
            for s in src.slots
        )
        params = tuple(model['param'][p].predict(host) for p in src.params)
        fixed = {}
        for fam in BUNDLE_FIXED_FAMILIES:
            if fam in class_trees:
                c = const_for_bits(class_trees[fam], bits)
                fixed[fam + '_fixed'] = (c + ('_jcc' if jcc else '')) if c is not None else None
        fixed_key = tuple(fixed.get(fam + '_fixed') for fam in BUNDLE_FIXED_FAMILIES)
        key = (fns, params, fixed_key, jcc)
        if key not in by_key:
            bname = bundle_name_of(bits)
            if any(b['name'] == bname for b in bundles):
                suffix = [x.lower() for x in ('AMD', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL') if x in bits]
                bname += '_' + ('_'.join(suffix) or str(len(bundles)))
            needs = set()
            for fn in fns:
                needs |= set(UNITS[src.unit[fn]])
            for fn in fixed.values():
                if fn is not None:
                    needs |= set(UNITS[src.unit[fn]])
            idx = len(bundles)
            by_key[key] = idx
            bundles.append({
                'name': bname,
                'needs': sorted(needs, key=src.bits.get),
                'table': dict(zip(src.slots, fns)),
                'params': dict(zip(src.params, params)),
                'fixed': fixed,
                'jcc': jcc,
            })
        bit_to_bundle[bits] = by_key[key]

    split_order = ('AVX512', 'ZMM', 'AVX2', 'SSE42', 'AMD', 'JCC', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL')

    def build_picker(bsets, used=frozenset()):
        targets = {bit_to_bundle[b] for b in bsets}
        if len(targets) == 1:
            return Node(choice=str(next(iter(targets))))
        best = None
        for feat in split_order:
            if feat in used:
                continue
            ys = [b for b in bsets if feat in b]
            ns = [b for b in bsets if feat not in b]
            if not ys or not ns:
                continue
            if feat == 'ZMM' and 'AVX512' not in used:
                continue
            if feat == 'JCC' and 'AVX2' not in used and 'AVX512' not in used:
                continue
            yt = {bit_to_bundle[b] for b in ys}
            nt = {bit_to_bundle[b] for b in ns}
            if yt == targets and nt == targets:
                continue
            yn = build_picker(ys, used | {feat})
            nn = build_picker(ns, used | {feat})
            node = Node(pred=('bit', feat), yes=yn, no=nn)
            if best is None or node.n_leaves() < best.n_leaves():
                best = node
            if node.n_leaves() == len(targets):
                break
        if best is None:
            return Node(choice=str(min(targets)))
        return best

    picker = build_picker(all_bitsets)
    return bundles, picker


def predict_host(src, model, host):
    """Predict full table + params for any host facts dict."""
    jcc = 'JCC' in host['bits']
    suf = '_jcc' if jcc else ''
    out = {}
    for s in src.slots:
        out[s] = model['scalar'][s].predict(host) + suf
    for p in src.params:
        v = model['param'][p].predict(host)
        out[p] = 'SIZE_MAX' if str(v) == str(objective.NEVER) else str(v)
    for fam in FAMILIES:
        fixed_ks, gen_lo, _ = model['family_meta'][fam]
        for kf in fixed_ks:
            out['%s.%d' % (fam, kf)] = model['fixed'][(fam, kf)].predict(host) + suf
        for k in range(gen_lo, 64):
            out['%s.%d' % (fam, k)] = model['class'][fam].predict(host, k) + suf
    return out


def validate_run(src, run, host_wls=None):
    """Return list of schema/completeness/correctness violations for a single fleet Run."""
    errors = []
    tag = run.path.name
    missing_meta = [k for k in objective.REQUIRED_META if k not in run.meta or run.meta[k] == '']
    if not run.facts:
        errors.append('%s: missing H header / non-zero facts' % tag)
    if missing_meta:
        errors.append('%s: missing required metadata: %s' % (tag, ', '.join(missing_meta)))
    else:
        try:
            l1d, l2, l3 = int(run.meta['l1d_kb']), int(run.meta['l2_kb']), int(run.meta['l3_kb'])
            l3_sh = int(run.meta['l3_sharing'])
            fsrm, fsrs = int(run.meta['fsrm']), int(run.meta['fsrs'])
            fzrm, l3_incl = int(run.meta['fzrm']), int(run.meta['l3_incl'])
            for hkey in ('eax1', 'ecx1', 'ebx7', 'ecx7', 'edx7', 'eax7_1', 'ecx81', 'eax821', 'cache_flags'):
                int(run.meta[hkey], 0)
            if (l1d <= 0 or l2 <= 0 or l3 <= 0 or l3_sh < 0
                    or fsrm not in (0, 1) or fsrs not in (0, 1) or fzrm not in (0, 1) or l3_incl not in (0, 1)):
                errors.append('%s: invalid metadata values l1d=%d l2=%d l3=%d l3_sh=%d fsrm=%d fsrs=%d fzrm=%d l3_incl=%d' % (
                    tag, l1d, l2, l3, l3_sh, fsrm, fsrs, fzrm, l3_incl,
                ))
        except ValueError as exc:
            errors.append('%s: non-integer metadata: %s' % (tag, exc))

    if run.validate_errors:
        errors.append('%s: failed validation line(s): %s' % (tag, '; '.join(run.validate_errors[:3])))
    elif run.validate_done is None:
        errors.append('%s: missing validation summary ("V done bad=0"); run bench with --validate' % tag)

    if not run.facts:
        return errors

    bits = {name for name, val in src.bits.items() if run.facts & val}
    is_jcc = 'JCC' in bits
    exp_map = src.expected_slots(bits)

    if host_wls is None:
        try:
            _, wls_all = objective.machine_wls([run], src.bits)
            host_wls = wls_all.get(run.machine, {})
        except ValueError as exc:
            errors.append('%s: %s' % (tag, exc))
            host_wls = {}

    seen_slots = set(run.cands) | set(run.pairs) | set(run.winners) | set(run.skipped)
    extra_slots = sorted(seen_slots - set(exp_map))
    missing_slots = sorted(set(exp_map) - set(run.cands))
    if extra_slots:
        errors.append('%s: extra/obsolete slot(s) not in current sources (%d): %s' % (
            tag, len(extra_slots), ', '.join(extra_slots[:8]),
        ))
    if missing_slots:
        errors.append('%s: missing new slot(s) from C plan (%d): %s' % (
            tag, len(missing_slots), ', '.join(missing_slots[:8]),
        ))

    extra_cands, missing_cands, bad_jcc, bad_skip, missing_meas, incomplete_wls = [], [], [], [], [], []
    saw_jcc = False
    for slot, exp in sorted(exp_map.items()):
        is_param = slot in src.params
        if slot in run.cands:
            raw_c = run.cands[slot]
            if not is_param:
                if any(c.endswith('_jcc') for c in raw_c):
                    saw_jcc = True
                if not is_jcc:
                    wrong_j = [c for c in raw_c if c.endswith('_jcc')]
                else:
                    raw_set = set(raw_c)
                    wrong_j = [c for c in raw_c if not c.endswith('_jcc') and (c + '_jcc') in raw_set]
                if wrong_j:
                    bad_jcc.append('%s(%s)' % (slot, ','.join(wrong_j[:3])))
            got_c = {objective.strip_jcc(c) for c in raw_c}
            ex = sorted(got_c - exp)
            mi = sorted(exp - got_c)
            if ex:
                extra_cands.append('%s:+[%s]' % (slot, ','.join(ex)))
            if mi:
                missing_cands.append('%s:-[%s]' % (slot, ','.join(mi)))

        if slot in run.winners:
            w = objective.strip_jcc(run.winners[slot])
            if w not in exp:
                extra_cands.append('%s:W=%s' % (slot, w))
        if slot in run.pairs:
            p_extra = sorted({objective.strip_jcc(x) for row in run.pairs[slot] for x in row[:2]} - exp)
            if p_extra:
                extra_cands.append('%s:T+[%s]' % (slot, ','.join(p_extra)))

        if len(exp) < 2:
            continue

        can_skip = False
        if '.' in slot:
            _, ks = slot.split('.', 1)
            can_skip = ks.isdigit() and int(ks) < src.class_from
        elif slot in src.param_kernels:
            kname = src.param_kernels[slot]
            can_skip = not (set(UNITS[src.unit[kname]]) <= bits)

        if slot in run.skipped:
            if not can_skip:
                bad_skip.append(slot)
            if slot in run.winners or slot in run.pairs:
                bad_skip.append('%s(both S and measured)' % slot)
            continue

        if slot not in run.winners or slot not in run.pairs:
            missing_meas.append(slot)
            continue

        swls = host_wls.get(slot, {})
        got_wls = set(swls)
        mi_wls = sorted(exp - got_wls)
        ex_wls = sorted(got_wls - exp)
        if mi_wls or ex_wls:
            parts = []
            if mi_wls:
                parts.append('-[%s]' % ','.join(mi_wls))
            if ex_wls:
                parts.append('+[%s]' % ','.join(ex_wls))
            incomplete_wls.append('%s:%s' % (slot, ''.join(parts)))

    if is_jcc and not saw_jcc:
        bad_jcc.append('no _jcc candidates on JCC host')
    if bad_jcc:
        errors.append('%s: JCC suffix mismatch (%d): %s' % (tag, len(bad_jcc), ', '.join(bad_jcc[:6])))
    if extra_cands:
        errors.append('%s: extra/obsolete candidate(s) (%d): %s' % (tag, len(extra_cands), ', '.join(extra_cands[:6])))
    if missing_cands:
        errors.append('%s: missing new candidate(s) (%d): %s' % (tag, len(missing_cands), ', '.join(missing_cands[:6])))
    if bad_skip:
        errors.append('%s: required slot(s) skipped (%d): %s' % (tag, len(bad_skip), ', '.join(bad_skip[:8])))
    if missing_meas:
        errors.append('%s: unmeasured slot(s) missing W/T (%d): %s' % (tag, len(missing_meas), ', '.join(missing_meas[:8])))
    if incomplete_wls:
        errors.append('%s: disconnected/incomplete T pairs (%d): %s' % (tag, len(incomplete_wls), ', '.join(incomplete_wls[:6])))
    return errors


def validate_fleet(src, runs, hosts, wls, expected_slugs=None):
    """Fail hard if fleet data contains anything extra/stale or misses any new host/slot/candidate."""
    errors = []
    if not runs:
        errors.append('fleet has no runs')
    if expected_slugs is not None:
        exp = set(expected_slugs)
        got = set(hosts)
        extra_h = sorted(got - exp)
        missing_h = sorted(exp - got)
        if extra_h:
            errors.append('extra host file(s) not in expected fleet: %s' % ', '.join(extra_h))
        if missing_h:
            errors.append('missing fleet file(s) for host(s): %s' % ', '.join(missing_h))
    for r in runs:
        errors.extend(validate_run(src, r, wls.get(r.machine)))
    if errors:
        raise ValueError('fleet validation failed:\n  ' + '\n  '.join(errors))


def load_runs(root=ROOT, fleet_dir=None, fleet_files=None):
    """Load fleet Runs from explicit files, explicit directory, manifest (dev/lab/fleet.json), or dev/lab/fleet/."""
    root = Path(root).resolve()
    if fleet_files is not None:
        return objective.load_fleet_files(fleet_files, label='fleet-files')
    if fleet_dir is not None:
        return objective.load_fleet(Path(fleet_dir).resolve())
    manifest = root / 'dev/lab/fleet.json'
    if manifest.exists():
        import fleet as fleet_cli  # noqa: E402
        paths = fleet_cli.ensure_manifest_files(root, manifest_path=manifest)
        return objective.load_fleet_files(paths, label=str(manifest))
    return objective.load_fleet((root / 'dev/lab/fleet').resolve())


def decide(root=ROOT, fleet_dir=None, exclude=(), bootstrap=False, expected_slugs=None, fleet_files=None):
    root = Path(root).resolve()
    src = Sources(root)
    if bootstrap:
        model = fit_model(src, {}, {}, [])
        bundles, picker = extract_bundles(src, model)
        return src, {}, {}, model, bundles, picker
    runs = load_runs(root, fleet_dir=fleet_dir, fleet_files=fleet_files)
    hosts, wls = objective.machine_wls(runs, src.bits)
    validate_fleet(src, runs, hosts, wls, expected_slugs=expected_slugs)
    excl = set(exclude)
    unknown = excl - set(hosts)
    if unknown:
        raise ValueError('unknown --exclude machine(s): %s' % ', '.join(sorted(unknown)))
    train_machines = sorted(m for m in hosts if m not in excl)
    if not train_machines:
        raise ValueError('cannot exclude every machine in fleet')
    model = fit_model(src, hosts, wls, train_machines)
    bundles, picker = extract_bundles(src, model)
    return src, hosts, wls, model, bundles, picker


def diff_predictions(pred_a, pred_b):
    """Compact human-readable list of differing slots between two predict_host() dicts."""
    diffs = []
    for k in pred_a:
        if '.' in k:
            continue
        va, vb = pred_a[k], pred_b.get(k)
        if va != vb:
            diffs.append('%s: %s -> %s' % (k, va, vb))
    for fam in FAMILIES:
        runs = []
        for k in range(64):
            key = '%s.%d' % (fam, k)
            if key not in pred_a and key not in pred_b:
                continue
            va, vb = pred_a.get(key), pred_b.get(key)
            if va != vb:
                if runs and runs[-1][1] + 1 == k and runs[-1][2] == (va, vb):
                    runs[-1][1] = k
                else:
                    runs.append([k, k, (va, vb)])
        for lo, hi, (va, vb) in runs:
            span = '%d' % lo if lo == hi else '%d..%d' % (lo, hi)
            diffs.append('%s[%s]: %s -> %s' % (fam, span, va, vb))
    return diffs


def make(root=ROOT, fleet_dir=None, exclude=(), bootstrap=False, fleet_files=None):
    src, hosts, wls, model, bundles, picker = decide(
        root, fleet_dir, exclude=exclude, bootstrap=bootstrap, fleet_files=fleet_files,
    )
    mask = lambda needs: ' | '.join('STR_' + f for f in needs) if needs else '0'

    # Verify every reachable CPU x cache configuration compresses into <= STR_REGIMES regimes.
    verify_caches = (
        (14, 17, 21, 19),
        (15, 18, 24, 20),
        (15, 19, 23, 20),
        (16, 20, 24, 21),
        (16, 21, 26, 22),
        (15, 22, 27, 23),
    )
    for bset in valid_cpu_bitsets():
        for l1, l2, l3, l3s in verify_caches:
            predict_regimes(src, model, {'bits': bset, 'l1_log2': l1, 'l2_log2': l2, 'l3_log2': l3, 'l3_share_log2': l3s})

    def fmt_param(v):
        return 'SIZE_MAX' if str(v) in (str(objective.NEVER), 'SIZE_MAX', 'never') else str(int(v))

    def fmt_cut(v):
        return 'SIZE_MAX' if v == (1 << 64) - 1 else '%dusize' % v

    def fmt_bundle_fields(bundle, indent):
        fns = ['.%s = %s,' % (slot, bundle['table'][slot]) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for s in src.params:
            out.append(indent + '.%s = %s,' % (s, fmt_param(bundle['params'][s])))
        for fam in BUNDLE_FIXED_FAMILIES:
            fname = fam + '_fixed'
            val = bundle.get('fixed', {}).get(fname)
            out.append(indent + '.%s = %s,' % (fname, val if val is not None else 'null'))
        return '\n'.join(out)

    base_host = {'bits': frozenset(), 'l1_log2': 15, 'l2_log2': 18, 'l3_log2': 24, 'l3_share_log2': 20}
    base_pred = predict_host(src, model, base_host)
    base_regimes = predict_regimes(src, model, base_host)

    def fmt_initial_table(indent):
        fns = ['.%s = %s,' % (slot, base_pred[slot]) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for fam in FAMILIES:
            rfns, _ = base_regimes[fam]
            out.append(indent + '.%s = {%s},' % (fam, ', '.join(rfns)))
        for fam in FAMILIES:
            _, rcuts = base_regimes[fam]
            out.append(indent + '.%s_cut = {%s},' % (fam, ', '.join(fmt_cut(c) for c in rcuts)))
        for s in src.params:
            out.append(indent + '.%s = %s,' % (s, fmt_param(base_pred[s])))
        return '\n'.join(out)

    text = [
        '@export_c(str_table)',
        '@aligned(64)',
        'var str_table: str_table = {',
        fmt_initial_table('    '),
        '}',
        '',
        '@export_c(str_bundles, STR_TEST)',
        'const str_bundles: []str_bundle = {',
    ]
    for b in bundles:
        text += [
            '    {"%s", %s,' % (b['name'], mask(b['needs'])),
            fmt_bundle_fields(b, '        '),
            '    },',
        ]
    text += ['}', '']

    text += [
        '@export_c(str_pick_bundle, STR_TEST)',
        'fn str_pick_bundle(f: *const str_facts) -> u32 {',
        picker.emit_sk('    ', fmt_val=lambda v: '%su32' % v),
        '}',
        '',
    ]

    all_bundle_fixed = {
        fam: (fam in BUNDLE_FIXED_FAMILIES and all(b.get('fixed', {}).get(fam + '_fixed') is not None for b in bundles))
        for fam in FAMILIES
    }

    for fam in FAMILIES:
        if all_bundle_fixed[fam]:
            continue
        fty = FAMILY_TYPE[fam]
        text += [
            '@noinline',
            'fn pick_%s(f: *const str_facts, k: u32) -> %s {' % (fam, fty),
            model['class'][fam].emit_sk('    ', jcc_mode=True),
            '}',
            '',
        ]

    text += [
        '@export_c(str_build_table, STR_TEST)',
        'fn str_build_table(t: *str_table, f: *const str_facts, b: *const str_bundle) {',
    ]
    for slot in src.slots:
        text.append('    t.%s = b.%s' % (slot, slot))
    for s in src.params:
        text.append('    t.%s = b.%s' % (s, s))
    for fam in FAMILIES:
        _, gen_lo, _ = model['family_meta'][fam]
        text.append('')
        if all_bundle_fixed[fam]:
            fname = fam + '_fixed'
            for i in range(STR_REGIMES):
                text.append('    t.%s[%d] = b.%s' % (fam, i, fname))
            for i in range(STR_CUTS):
                text.append('    t.%s_cut[%d] = SIZE_MAX' % (fam, i))
        elif not depends_on_k(model['class'][fam]):
            text += [
                '    {',
                '        let cur = pick_%s(f, %du32)' % (fam, gen_lo),
            ]
            for i in range(STR_REGIMES):
                text.append('        t.%s[%d] = cur' % (fam, i))
            for i in range(STR_CUTS):
                text.append('        t.%s_cut[%d] = SIZE_MAX' % (fam, i))
            text.append('    }')
        else:
            text += [
                '    {',
                '        var cur = pick_%s(f, %du32)' % (fam, gen_lo),
            ]
            for i in range(STR_REGIMES):
                text.append('        t.%s[%d] = cur' % (fam, i))
            for i in range(STR_CUTS):
                text.append('        t.%s_cut[%d] = SIZE_MAX' % (fam, i))
            text += [
                '        var seg: u32 = 0u32',
                '',
                '        for var k: u32 = %du32; k < 64u32; k += 1 {' % (gen_lo + 1),
                '            let nxt = pick_%s(f, k)' % fam,
                '',
                '            if nxt != cur {',
                '                if seg < u32(STR_CUTS) {',
                '                    t.%s_cut[seg] = 1usize << usize(k)' % fam,
                '                    seg += 1',
                '                    cur = nxt',
                '',
                '                    for var j: u32 = seg; j < u32(STR_REGIMES); j += 1 {',
                '                        t.%s[j] = cur' % fam,
                '                    }',
                '                }',
                '            }',
                '        }',
                '    }',
            ]
    text += ['}', '']

    text += [
        'comptime if defined(STR_TEST) {',
        '    @export_c(str_candidates)',
        '    const str_candidates: []str_config = {',
    ]
    for unit, facts in UNITS.items():
        mine = {slot: [fn for fn in fns if src.unit[fn] == unit] for slot, fns in src.candidates.items()}
        for r in range(max(len(fns) for fns in mine.values())):
            row = ['.%s = %s,' % (slot, fns[r]) for slot, fns in mine.items() if len(fns) > r]
            lines = [' '.join(row[i:i + 4]) for i in range(0, len(row), 4)]
            text += ['        {"%s", %s, {' % (unit, mask(facts))] + ['            ' + line for line in lines] + ['        }},']
    text += [
        '    }',
        '',
        '    @export_c(str_ncandidates)',
        '    const str_ncandidates: u32 = u32(len(str_candidates))',
        '',
        '    @export_c(str_kernels)',
        '    const str_kernels: []str_kernel = {',
    ]
    for i, fam in enumerate(FAMILIES):
        for name, lo, hi in src.kernels[fam]:
            fns = ', '.join(name if f == ('copy' if fam.startswith('copy') else fam) else 'null' for f in ('copy', 'fill', 'cmp', 'chr'))
            text.append('        {"%s", %s, %d, %d, %d, %s},' % (name, mask(UNITS[src.unit[name]]), lo, hi, i, fns))
    text += [
        '    }',
        '',
        '    @export_c(str_nkernels)',
        '    const str_nkernels: u32 = u32(len(str_kernels))',
        '}',
    ]
    return '\n'.join(text + [''])


# ---------------------------------------------------------------------------
# Diagnostics, Visualization, Audit & Cross-Validation (--why / --raw / --smooth / --audit)
# ---------------------------------------------------------------------------

def _eval_model_on_host(src, model, host, host_wls):
    s_reg = []
    for s in src.slots:
        if s in host_wls:
            p = model['scalar'][s].predict(host)
            s_reg.append((s, p, host_wls[s][p][0] if p in host_wls[s] else 0.5))
    c_reg = collections.defaultdict(list)
    for fam in FAMILIES:
        fixed_ks, gen_lo, _ = model['family_meta'][fam]
        for kf in fixed_ks:
            slot = '%s.%d' % (fam, kf)
            if slot in host_wls:
                p = model['fixed'][(fam, kf)].predict(host)
                c_reg[fam].append((kf, p, host_wls[slot][p][0] if p in host_wls[slot] else 0.5))
        for k in range(gen_lo, 26):
            slot = '%s.%d' % (fam, k)
            if slot in host_wls:
                p = model['class'][fam].predict(host, k)
                c_reg[fam].append((k, p, host_wls[slot][p][0] if p in host_wls[slot] else 0.5))
    return s_reg, c_reg


def _char_of_kernel(name):
    isa = isa_of_kernel(name)
    if name.endswith('_rep'):
        return 'rep', 'R'
    if '_nt2_' in name:
        return isa, '2'
    if '_nt_' in name:
        return isa, 'N'
    if '_loop_' in name:
        return isa, 'L'
    if '_128_' in name:
        return isa, 'F'
    if name.endswith('_flags'):
        return isa, 'f'
    return isa, {'sse2': 'S', 'sse42': '4', 'avx2': 'A', 'evex': 'E', 'evex512': 'Z'}.get(isa, '?')


def raw_view(root=ROOT, fleet_dir=None, color=True, fleet_files=None):
    """ANSI 1-char-per-bucket map of raw fleet winners (color = ISA, char = mode)."""
    src = Sources(root)
    runs = load_runs(root, fleet_dir=fleet_dir, fleet_files=fleet_files)
    hosts, wls = objective.machine_wls(runs, src.bits)
    by_m = {r.machine: r for r in runs}
    paint = lambda isa, ch: ('%s%s%s' % (ANSI_COLORS[isa], ch, ANSI_RESET)) if color else ch
    dim = lambda ch: ('%s%s%s' % (ANSI_DIM, ch, ANSI_RESET)) if color else ch
    lines = []
    if color:
        lines.append('ISA (color): ' + '  '.join('%s%s%s' % (ANSI_COLORS[u], u, ANSI_RESET) for u in ('sse2', 'sse42', 'avx2', 'evex', 'evex512', 'rep')))
    lines.append('Mode (char): L=loop  R=rep  N=nt  -=skip  .=none')
    lines.append('k (tens):    ' + ''.join(str(k // 10) for k in range(26)))
    lines.append('k (ones):    ' + ''.join(str(k % 10) for k in range(26)))
    for fam in FAMILIES:
        lines.append('\n=== %s ===' % fam)
        for m in sorted(hosts):
            r = by_m[m]
            row = []
            for k in range(26):
                slot = '%s.%d' % (fam, k)
                if slot in wls[m]:
                    best = min(wls[m][slot], key=lambda c: wls[m][slot][c][0])
                    isa, ch = _char_of_kernel(best)
                    row.append(paint(isa, ch))
                elif slot in r.skipped:
                    row.append(dim('-'))
                else:
                    row.append(dim('.'))
            lines.append('%-28s %s' % (m[:28], ''.join(row)))
    return '\n'.join(lines) + '\n'


def smooth_view(root=ROOT, fleet_dir=None, fleet_files=None):
    """Display Stage-1 DP smoothed runs per host & family alongside raw/LCB regret."""
    src, hosts, wls, model, _, _ = decide(root, fleet_dir, fleet_files=fleet_files)
    lines = []
    for fam in FAMILIES:
        lines.append('\n=== %s (Stage-1 DP smoothed) ===' % fam)
        dp_info = model['dp_smooth'][fam]
        for m in sorted(hosts):
            if m not in dp_info:
                lines.append('  %-28s  (canonical non-AVX512)' % m[:28])
                continue
            segs, _ = dp_info[m]
            h = hosts[m]
            _, gen_lo, cand_ranges = src.family_structure(fam)
            gcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= gen_lo and hi >= 63)
            tier_choice, _ = resolve_mode_isa_map(fam, gcands, src.base_needs, hosts, wls, sorted(hosts), gen_lo)
            tier = isa_tier_of(h['bits'])
            tot_raw, tot_lcb, n_k = 0.0, 0.0, 0
            parts = []
            for k0, k1, mode in segs:
                c = tier_choice[(mode, _tier_key(tier_choice, mode, h))]
                parts.append('%d..%d:%s(%s)' % (k0, k1, mode, isa_of_kernel(c)))
                for k in range(k0, k1 + 1):
                    row = wls[m].get('%s.%d' % (fam, k), {})
                    if c in row:
                        tot_raw += row[c][0]
                        tot_lcb += row[c][2]
                        n_k += 1
            lines.append('  %-28s  raw=%4.2f%%  lcb=%4.2f%%  |  %s' % (
                m[:28], 100.0 * tot_raw / max(1, n_k), 100.0 * tot_lcb / max(1, n_k), ' -> '.join(parts),
            ))
    return '\n'.join(lines) + '\n'


def audit_view(root=ROOT, fleet_dir=None, fleet_files=None):
    """Compare induced model vs Stage-1 DP oracle & flag scalar anomalies vs canonical ISA."""
    src, hosts, wls, model, _, _ = decide(root, fleet_dir, fleet_files=fleet_files)
    lines = ['=== CLASS MODEL AUDIT (induced model vs raw WLS LCB) ===']
    for m in sorted(hosts):
        h = hosts[m]
        misses = []
        tot_lcb, n_k = 0.0, 0
        for fam in FAMILIES:
            _, gen_lo, _ = model['family_meta'][fam]
            for k in range(gen_lo, 26):
                slot = '%s.%d' % (fam, k)
                if slot not in wls[m]:
                    continue
                p = model['class'][fam].predict(h, k)
                d, _, lcb = wls[m][slot].get(p, (0.5, 0.0, 0.5))
                tot_lcb += lcb
                n_k += 1
                if lcb >= 0.03:
                    best = min(wls[m][slot], key=lambda c: wls[m][slot][c][0])
                    misses.append('%s.%d(%s +%0.1f%% vs %s)' % (fam, k, p[len(fam) + 1:], 100.0 * lcb, best[len(fam) + 1:]))
        lines.append('  %-28s  mean_lcb=%.2f%%  misses(>=3%%)=%d%s' % (
            m[:28], 100.0 * tot_lcb / max(1, n_k), len(misses),
            ('  [' + ', '.join(misses[:5]) + (' ...' if len(misses) > 5 else '') + ']') if misses else '',
        ))
    lines.append('\n=== SCALAR ANOMALIES (chosen kernel has LCB >= 2% vs best measured) ===')
    any_anom = False
    for m in sorted(hosts):
        h = hosts[m]
        for s in src.slots:
            row = wls[m].get(s, {})
            if not row:
                continue
            p = model['scalar'][s].predict(h)
            if p in row and row[p][2] >= 0.02:
                any_anom = True
                best = min(row, key=lambda c: row[c][0])
                lines.append('  %-28s  %-14s  chosen=%-22s  best=%-22s  delta=+%.1f%% (lcb=+%.1f%%)' % (
                    m[:28], s, p, best, 100.0 * row[p][0], 100.0 * row[p][2],
                ))
    if not any_anom:
        lines.append('  (none)')
    return '\n'.join(lines) + '\n'


def why(root=ROOT, fleet_dir=None, fleet_files=None):
    src, hosts, wls, model, bundles, picker = decide(root, fleet_dir, fleet_files=fleet_files)
    lines = []
    say = lines.append
    say('machines (%d): %s' % (
        len(hosts),
        '; '.join('%s (L1=%dK L2=%dK L3=%dK L3/sh=%dK bits=%s)' % (
            m, h['l1d_kb'], h['l2_kb'], h['l3_kb'], h['l3_share_kb'], ','.join(sorted(h['bits']))
        ) for m, h in hosts.items()),
    ))
    say('reachable entry bundles (%d): %s' % (len(bundles), ', '.join(b['name'] for b in bundles)))
    say('')
    say('=== BUNDLE PICKER ===')
    say(picker.dump_why('  '))
    say('')
    say('=== STAGE-2 MODE TREES (physical predicates only, before ISA composition) ===')
    for fam in FAMILIES:
        say('--- %s mode tree (leaves=%d) ---' % (fam, model['mode_trees'][fam].n_leaves()))
        say(model['mode_trees'][fam].dump_why('  '))
    say('')
    say('=== COMPOSED SIZE-CLASS TREES ===')
    for fam in FAMILIES:
        fixed_ks, gen_lo, _ = model['family_meta'][fam]
        say('--- %s (gen k >= %d, leaves=%d) ---' % (fam, gen_lo, model['class'][fam].n_leaves()))
        for kf in fixed_ks:
            say('  [k == %d] %s' % (kf, model['fixed'][(fam, kf)].dump_why('  ').replace('\n', ' | ')))
        say(model['class'][fam].dump_why('  '))
    say('')
    say('=== SCALAR & PARAM TREES ===')
    for s in src.slots:
        say('  %-15s (%d leaves): %s' % (s, model['scalar'][s].n_leaves(), model['scalar'][s].dump_why('').replace('\n', ' ; ')))
    for p in src.params:
        say('  %-15s (%d leaves): %s' % (p, model['param'][p].n_leaves(), model['param'][p].dump_why('').replace('\n', ' ; ')))
    say('')
    say('=== IN-SAMPLE REGRET (vs per-machine WLS oracle) ===')
    for m, h in hosts.items():
        sr, cr = _eval_model_on_host(src, model, h, wls[m])
        sm = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
        fs = '  '.join('%s=%.2f%%' % (f, 100.0 * sum(r for _, _, r in cr[f]) / max(1, len(cr[f]))) for f in FAMILIES)
        say('  %-30s: scalar=%.2f%% | %s' % (m, sm, fs))
    if len(hosts) >= 2:
        say('')
        say('=== LEAVE-ONE-MACHINE-OUT (LOMO-CV) GENERALIZATION ===')
        all_m = sorted(hosts.keys())
        for test_m in all_m:
            train_m = [m for m in all_m if m != test_m]
            lm = fit_model(src, hosts, wls, train_m)
            sr, cr = _eval_model_on_host(src, lm, hosts[test_m], wls[test_m])
            sm = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
            cm = 100.0 * sum(r for f in FAMILIES for _, _, r in cr[f]) / max(1, sum(len(cr[f]) for f in FAMILIES))
            fs = '  '.join('%s=%.2f%%' % (f, 100.0 * sum(r for _, _, r in cr[f]) / max(1, len(cr[f]))) for f in FAMILIES)
            say('  held out %-26s: scalar=%.2f%%  class=%.2f%%  (%s)' % (test_m, sm, cm, fs))
        # Leave-One-Microarchitecture-Out when multiple machines share (vendor, family, model)
        by_arch = collections.defaultdict(list)
        for m in all_m:
            by_arch[hosts[m]['arch_key']].append(m)
        if len(by_arch) >= 2 and any(len(ms) > 1 for ms in by_arch.values()):
            say('')
            say('=== LEAVE-ONE-ARCH-OUT (LOAO-CV) GENERALIZATION ===')
            for akey, group in sorted(by_arch.items()):
                train_m = [m for m in all_m if m not in group]
                lm = fit_model(src, hosts, wls, train_m)
                for test_m in group:
                    sr, cr = _eval_model_on_host(src, lm, hosts[test_m], wls[test_m])
                    sm = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
                    cm = 100.0 * sum(r for f in FAMILIES for _, _, r in cr[f]) / max(1, sum(len(cr[f]) for f in FAMILIES))
                    say('  held out arch %s (%-22s): scalar=%.2f%%  class=%.2f%%' % (
                        'fam=%x/mod=%x' % (akey[1], akey[2]), test_m[:22], sm, cm,
                    ))
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='?', help='output path (default stdout)')
    ap.add_argument('-o', '--out', dest='out_opt', default='', help='output path (alternative to positional out)')
    ap.add_argument('--why', action='store_true')
    ap.add_argument('--raw', action='store_true', help='ANSI 1-char-per-bucket map of raw fleet winners')
    ap.add_argument('--smooth', action='store_true', help='Stage-1 DP smoothed runs per host & family')
    ap.add_argument('--audit', action='store_true', help='audit model vs DP oracle and flag scalar anomalies')
    ap.add_argument('--no-color', action='store_true', help='disable ANSI color in --raw')
    ap.add_argument('--bootstrap', action='store_true', help='emit capability-prior configs.sk without reading fleet')
    ap.add_argument('--fleet', default='', help='fleet directory (default dev/lab/fleet.json)')
    ap.add_argument('--fleet-files', nargs='+', default=None, help='explicit list of fleet run files')
    ap.add_argument('--exclude', default='', help='comma-separated machine slugs to hold out from training')
    args = ap.parse_args()
    fdir = args.fleet or None
    ffiles = args.fleet_files
    excl = tuple(x.strip() for x in args.exclude.split(',') if x.strip())
    if args.raw:
        sys.stdout.write(raw_view(ROOT, fdir, color=not args.no_color, fleet_files=ffiles))
        return
    if args.smooth:
        sys.stdout.write(smooth_view(ROOT, fdir, fleet_files=ffiles))
        return
    if args.audit:
        sys.stdout.write(audit_view(ROOT, fdir, fleet_files=ffiles))
        return
    if args.why:
        sys.stdout.write(why(ROOT, fdir, fleet_files=ffiles))
        return
    text = make(ROOT, fdir, exclude=excl, bootstrap=args.bootstrap, fleet_files=ffiles)
    out_path = args.out_opt or args.out
    if out_path:
        Path(out_path).write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
