#!/usr/bin/env python3
"""Tikhonov-regularized runtime dispatch solver for the measured CPU fleet (dev/lab/fleet.json).

Invoked automatically by ./build to produce .build/configs.sk.

Architecture:
  Uses weighted Tikhonov regularization (L2-regularized least squares):
      min_beta  sum_i w_i (x_i . beta - y_i)^2 + alpha * ||D beta||^2
  decomposed along the orthogonal Mode x ISA axes:
    - Mode cost model (per family & algorithm mode: loop / rep / nt / nt2):
      Predicts expected regret over physical hardware bits (ERMS, FSRM, FSRS,
      FZRM, L3_INCL, AMD, JCC, ZEN5, HV) and cache-relative size features (L1, L2,
      L3/thread, L3 total) with bit x regime interactions. Quantized to i16
      fixed-point weights in .rodata and evaluated directly at startup by
      tikhonov_solve_regimes() in dispatch.sk (exact globally optimal <=3-regime
      partition over legal modes, with per-family seg_pen tuned via LOAO-CV).
    - EVEX width model (ZMM tier, evex 256-bit vs evex512 512-bit):
      Predicts advantage of 256-bit EVEX over 512-bit EVEX over physical HW bits
      (9 i16 weights per mode) evaluated at startup by tikhonov_prefer_evex().
    - Scalar & parameter models (per ISA tier):
      Predicts advantage over the canonical ISA kernel / default setting over
      physical HW bits (shrinking to the canonical ISA baseline under weak data),
      compiling into minimal str_bundles + str_pick_bundle().
    - Capability safety:
      ISA legality (needs(c) <= host.bits) is enforced structurally by hard
      masks and ISA-tier ladders -- unseen CPUs can never execute illegal ISA.

Usage:
    python3 dev/rules.py                     # print configs.sk to stdout (mode=ours)
    python3 dev/rules.py .build/configs.sk   # write configs.sk
    python3 dev/rules.py --bootstrap OUT     # emit capability-prior configs.sk without fleet
    python3 dev/rules.py --mode all --smooth # inspect solver built on all kernels (ours + glibc)
    python3 dev/rules.py --why               # Tikhonov weights, regimes, in-sample, LOMO & LOAO-CV
    python3 dev/rules.py --raw               # ANSI 1-char-per-bucket map of raw fleet winners
    python3 dev/rules.py --smooth            # predicted 3-regime curves per host & family
    python3 dev/rules.py --audit             # mode agreement (all vs ours), max lag vs glibc & oracle audit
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
# Cached 512-bit store prefixes guarded by STR_ZMM (read-only and _nt_ kernels are ZMM-free).
ZMM_STORE_PREFIXES = ('memcpy_', 'memmove_', 'memset_', 'strcpy_', 'strcat_', 'copy_', 'fill_loop_')

# Physical non-ISA bits used by Tikhonov models (order MUST match dispatch.sk).
TIKHONOV_HW_BITS = ('ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL', 'AMD', 'JCC', 'ZEN5', 'HV', 'ECORE')
TIKHONOV_INTEL_BITS = ('ERMS', 'FSRM', 'FSRS', 'L3_INCL', 'ECORE')
TIKHONOV_AMD_BITS = ('ERMS', 'ZEN5', 'HV')
# Scalar SIMD entry slots never execute rep movsb/stosb, so exclude ERMS/FSRM/FSRS/FZRM
# to prevent spurious splits on synthetic SSE42+FZRM bitsets.
TIKHONOV_SCALAR_HW_BITS = ('ZMM', 'AMD', 'ZEN5', 'JCC', 'HV', 'ECORE', 'L3_INCL')
MODE_HW_BITS = TIKHONOV_HW_BITS  # backward-compatible alias

# Fixed-point Tikhonov runtime parameters (MUST match enum in dispatch.sk).
TIKHONOV_SCALE = 4096          # i16 weight scale (1.0 == 4096, step == 0.024%)
TIKHONOV_FEAT_SCALE = 4        # integer feature scale (1.0 == 4, hinges in 0.25 units)
TIKHONOV_K_HI = 24             # exclusive upper measured size-class k (k >= 24 inherits last regime)
TIKHONOV_INTEL_F = 38          # 1 + 5 bits + 10 cache/size + 4*5 interactions + 2 L1d boundaries (Intel & generic)
TIKHONOV_AMD_F = 32            # 1 + 3 bits + 10 cache/size + 3*5 interactions + 2 L1d + ZEN5*s_l1m1 (AMD)
TIKHONOV_HW_F = 11             # 1 + 10 physical HW bits
TIKHONOV_EVEX_BAR = 82         # 0.005 * SCALE * FEAT_SCALE (RES_BAND tie-break on same EVEX domain)
TIKHONOV_SCALAR_BAR = 246      # 0.015 * SCALE * FEAT_SCALE (canonical ISA prior margin for scalar)
TIKHONOV_PARAM_BAR = 82        # 0.005 * SCALE * FEAT_SCALE (default setting margin for scan_tables)
TIKHONOV_SEG_PEN = 410         # 0.025 * SCALE * FEAT_SCALE (default fallback when <3 architectures)
TIKHONOV_SEG_PEN_GRID = (164, 328, 410, 655)  # 1%, 2%, 2.5%, 4% LOAO-CV grid (bounded so 2*seg_pen never blocks real 3-regime middle segments)
TIKHONOV_SEG_PEN_TIE_EPS = 1e-5  # 0.001% tie-break preferring larger seg_pen (fewer regime switches)
TIKHONOV_FORBID = 1 << 40      # hard structural penalty for physically forbidden (mode, k) cells
TIKHONOV_REP_MIN_NOFSRM = 13   # rep movsb/stosb requires >= 8 KiB when FSRM is absent
TIKHONOV_REP_MIN_NOERMS_FILL = 17  # fill_rep requires >= 128 KiB when ERMS is absent
TIKHONOV_FLAG_FILL = 1
TIKHONOV_FLAG_COPY_REP = 2
TIKHONOV_FLAG_COPY_NO = 4

# Tikhonov regularization strengths alpha (diagonal D = diag(alpha_int, alpha_slope, ...)).
TIKHONOV_ALPHA_MODE = 8.0
TIKHONOV_ALPHA_MODE_TAIL = 2.0  # lighter penalty on sparser L3-tail cache thresholds (k >= l3s+1, k >= l3-2)
TIKHONOV_ALPHA_MODE_NT = 3.0    # lighter penalty on nt/nt2 (~8x fewer legal observations than loop/rep)
TIKHONOV_ALPHA_ZEN5 = 2.0       # lighter penalty on Zen 5 non-NT features (distinct ERMS/L1d curve from Zen 3/4)
TIKHONOV_ALPHA_FREEZE = 1e9     # structural zero-out for non-physical feature/mode pairs (e.g. AMD HV inside L1/L2)
TIKHONOV_WLS_TAU = 0.05         # random-effects between-CPU heterogeneity SD (5%) balancing multi-run VMs vs bare metal
TIKHONOV_REGRET_CAP = 0.20      # Winsorize mode regret so +150% outliers do not distort decision boundaries
TIKHONOV_ALPHA_EVEX = 0.5
TIKHONOV_ALPHA_SCALAR_INT = 2.0
TIKHONOV_ALPHA_SCALAR_SLOPE = 15.0
TIKHONOV_ALPHA_PARAM = 25.0

MODE_NEEDS = {
    'loop': frozenset(),
    'ls': frozenset(),
    'rep': frozenset(),
    'nt': frozenset(),
    'nt2': frozenset(),
    'w_lo': frozenset(),
    'w256': frozenset({'AVX512'}),
    'w512': frozenset({'AVX512'}),
    'scan': frozenset(),
    'glibc': frozenset(),
    'sz': frozenset(),
}
MODE_FORBIDS = {
    'w_lo': frozenset({'AVX512'}),
}
MODE_PRIOR_RANK = {
    'loop': 0, 'w_lo': 0, 'w512': 0, 'w256': 1, 'ls': 2, 'scan': 2,
    'rep': 3, 'nt': 4, 'nt2': 5, 'glibc': 6, 'sz': 7,
}


def mode_is_legal(mode, bits):
    """True when host capability bits satisfy MODE_NEEDS and avoid MODE_FORBIDS."""
    return MODE_NEEDS[mode] <= bits and not (MODE_FORBIDS.get(mode, frozenset()) & bits)
SZ_SCALAR_SLOTS = frozenset({'memcpy', 'memmove', 'memset', 'memcmp', 'memchr'})
SZ_FAMILIES = frozenset(FAMILIES)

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
    'glibc': '\033[31;1m',
    'sz': '\033[36;1m',
}

# Standard synthetic cache grid used for bundle-fixed verification (superset of check_dispatch.py).
VERIFY_CACHES = (
    (14, 17, 21, 19),
    (15, 18, 24, 20),
    (15, 19, 23, 20),
    (16, 20, 24, 21),
    (16, 20, 26, 23),
    (16, 21, 26, 22),
    (16, 21, 28, 25),
    (16, 21, 29, 26),
    (15, 22, 27, 23),
)


def kernel_mode(fam, name):
    """Extract orthogonal algorithm mode from a size-class kernel name."""
    if objective.is_glibc(name):
        return 'glibc'
    if objective.is_sz(name):
        return 'sz'
    if fam == 'cmp':
        return 'scan' if '_scan_' in name else 'loop'
    if fam == 'chr':
        if '_scan_' in name:
            return 'scan'
        if name.endswith('_evex512'):
            return 'w512'
        if name.endswith('_evex'):
            return 'w256'
        return 'w_lo'
    if '_rep' in name:
        return 'rep'
    if '_nt2_' in name:
        return 'nt2'
    if '_nt_' in name:
        return 'nt'
    if '_ls_' in name:
        return 'ls'
    return 'loop'

def isa_of_kernel(name):

    if objective.is_glibc(name):
        return 'glibc'
    base = name[:-6] if name.endswith('_flags') else name
    for u in reversed(UNIT_ORDER):
        if base.endswith('_' + u):
            return u
    if '_rep' in name:
        return 'rep'
    return 'sse2'


def canonical_rank(cand, known_bits=frozenset(), is_param=False, param_name=None):
    """Domain canonical preference: highest legal ISA (base_needs enforces ZMM), non-flags, non-nt, non-glibc."""
    if is_param:
        default = SETTING_DEFAULTS.get(param_name, '4096')
        return (cand != default, 0 if cand == str(objective.NEVER) else 1, int(cand))
    u = isa_of_kernel(cand)
    is_gl = 1 if objective.is_glibc(cand) else 0
    is_rep = 1 if '_rep' in cand else 0
    is_nt = 1 if ('_nt_' in cand or '_nt2_' in cand) else 0
    is_flags = 1 if cand.endswith('_flags') else 0
    order = ('evex512', 'evex', 'avx2', 'sse42', 'sse2', 'rep', 'glibc')
    u_rank = order.index(u) if u in order else 99
    return (is_gl, is_rep, is_nt, u_rank, is_flags, len(cand), cand)


def _with_jcc(name, jcc):
    return (name + '_jcc') if (jcc and not objective.is_glibc(name)) else name


class Sources:
    """Discover all declared slots, candidates, class kernels, and STR_* bits from the .sk package."""

    def __init__(self, root):
        self.root = Path(root)
        disp = (self.root / 'dispatch.sk').read_text()
        self.bits = {k: int(v, 0) for k, v in re.findall(r'STR_(\w+)\s*=\s*(\d+|0x[0-9a-fA-F]+)', disp)}
        common = (self.root / 'common.sk').read_text()
        m_tbl = re.search(r'struct str_table:\n((?:    [^\n]*\n?|\n)*)', common)
        assert m_tbl, 'could not parse struct str_table in common.sk'
        tbody = m_tbl.group(1)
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
        """Exact mapping slot -> set of expected base candidate names (ours + glibc) for a host CPUID bitset."""
        bits = frozenset(host_bits)
        exp = {}
        for s in self.slots:
            cs = {objective.strip_jcc(c) for c in self.candidates[s] if set(UNITS[self.unit[c]]) <= bits}
            if cs:
                cs.add(s + objective.GLIBC_SUFFIX)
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
                    cs.add(fam + objective.GLIBC_SUFFIX)
                    exp['%s.%d' % (fam, k)] = cs
        return exp

    def family_structure(self, fam):
        """Split a kernel family into low SSE2-only buckets (k < gen_lo) and full orthogonal range [gen_lo..63]."""
        base_ks = [(name, lo, hi) for name, lo, hi in self.kernels[fam] if not name.endswith('_jcc')]
        min_lo = min(lo for _, lo, _ in base_ks)
        gen_lo = max(lo for _, lo, hi in base_ks if hi >= 63)
        fixed_ks = list(range(min_lo, gen_lo))
        cand_ranges = {}
        for name, lo, hi in base_ks:
            cand_ranges[name] = (min(cand_ranges[name][0], lo), max(cand_ranges[name][1], hi)) if name in cand_ranges else (lo, hi)
        return fixed_ks, gen_lo, cand_ranges


# ---------------------------------------------------------------------------
# Minimal Decision Tree Node (used for bundle selector & ISA-tier resolvers)
# ---------------------------------------------------------------------------

class Node:
    """Compact decision tree node for str_pick_bundle() and ISA-tier resolution."""

    def __init__(self, pred=None, yes=None, no=None, choice=None,
                 known_isa=frozenset(), forbidden_isa=frozenset(), known_bits=frozenset()):
        self.pred = pred
        self.yes = yes
        self.no = no
        self.choice = choice
        self.known_isa = known_isa
        self.forbidden_isa = forbidden_isa
        self.known_bits = known_bits

    def predict(self, host, k=None):
        if self.choice is not None:
            return self.choice
        return self.yes.predict(host, k) if eval_pred(self.pred, host, k) else self.no.predict(host, k)

    def n_leaves(self):
        return 1 if self.choice is not None else self.yes.n_leaves() + self.no.n_leaves()

    def emit_sk(self, indent, jcc_mode=False, fmt_val=None):
        if self.choice is not None:
            val = fmt_val(self.choice) if fmt_val else self.choice
            if jcc_mode:
                can_jcc = (
                    'AMD' not in self.known_bits
                    and 'ZEN5' not in self.known_bits
                    and 'ZMM' not in self.known_bits
                    and 'AVX2' not in self.forbidden_isa
                    and 'SSE42' not in self.forbidden_isa
                )
                if can_jcc:
                    return '\n'.join([
                        '%sif f.bits & u32(STR_JCC):' % indent,
                        '%s    return %s_jcc' % (indent, val),
                        '%sreturn %s' % (indent, val),
                    ])
            return '%sreturn %s' % (indent, val)
        if self.no.choice is None:
            no_text = self.no.emit_sk(indent, jcc_mode=jcc_mode, fmt_val=fmt_val)
            return '\n'.join([
                '%sif %s:' % (indent, fmt_pred_sk(self.pred)),
                self.yes.emit_sk(indent + '    ', jcc_mode=jcc_mode, fmt_val=fmt_val),
                '%selse %s' % (indent, no_text[len(indent):]),
            ])
        return '\n'.join([
            '%sif %s:' % (indent, fmt_pred_sk(self.pred)),
            self.yes.emit_sk(indent + '    ', jcc_mode=jcc_mode, fmt_val=fmt_val),
            '%selse:' % indent,
            self.no.emit_sk(indent + '    ', jcc_mode=jcc_mode, fmt_val=fmt_val),
        ])


def eval_pred(pred, host, k=None):
    kind = pred[0]
    if kind == 'bit':
        return pred[1] in host['bits']
    raise ValueError(pred)


def fmt_pred_sk(pred):
    kind = pred[0]
    if kind == 'bit':
        return 'f.bits & u32(STR_%s)' % pred[1]
    raise ValueError(pred)


# ---------------------------------------------------------------------------
# Tikhonov Regularization Core (exact fixed-point parity with dispatch.sk)
# ---------------------------------------------------------------------------

def _solve_linear(A, b):
    """Solve dense p x p linear system A x = b via Gauss-Jordan with partial pivoting."""
    n = len(b)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for col in range(n):
        piv = max(range(col, n), key=lambda r: abs(M[r][col]))
        if abs(M[piv][col]) < 1e-12:
            continue
        M[col], M[piv] = M[piv], M[col]
        d = M[col][col]
        row_c = M[col]
        for j in range(col, n + 1):
            row_c[j] /= d
        for r in range(n):
            if r != col and M[r][col] != 0.0:
                f = M[r][col]
                row_r = M[r]
                for j in range(col, n + 1):
                    row_r[j] -= f * row_c[j]
    return [M[i][n] for i in range(n)]


def tikhonov_fit(X, y, w, alpha, penalize_intercept=False, alpha_intercept=None, alpha_diag=None):
    """Weighted Tikhonov regularization: min sum_i w_i (x_i . beta - y_i)^2 + ||D beta||^2."""
    if not X:
        return []
    p = len(X[0])
    A = [[0.0] * p for _ in range(p)]
    b = [0.0] * p
    for xi, yi, wi in zip(X, y, w):
        nz = [j for j, v in enumerate(xi) if v != 0.0]
        for idx_a, j in enumerate(nz):
            wx = wi * xi[j]
            b[j] += wx * yi
            row = A[j]
            for l in nz[idx_a:]:
                row[l] += wx * xi[l]
    a0 = alpha_intercept if alpha_intercept is not None else (alpha if penalize_intercept else 1e-9)
    for j in range(p):
        for l in range(j):
            A[j][l] = A[l][j]
        if alpha_diag is not None:
            A[j][j] += alpha_diag[j]
        else:
            A[j][j] += a0 if j == 0 else alpha
    return _solve_linear(A, b)

def _mode_alpha_diag(vendor, mode):
    """Diagonal Tikhonov penalties for split Intel (38f) / AMD (32f) mode models."""
    a_base = TIKHONOV_ALPHA_MODE_NT if mode in ('nt', 'nt2') else TIKHONOV_ALPHA_MODE
    a_tail = TIKHONOV_ALPHA_MODE_TAIL

    if vendor == 'amd':
        diag = [a_base] * TIKHONOV_AMD_F
        diag[0] = 1e-9
        # L3-tail cache thresholds: s_l3p(8), s_l3p2(9), s_l3t2(10), s_l3t(11), clamp(k-l3s)(13).
        for idx in (8, 9, 10, 11, 13):
            diag[idx] = min(diag[idx], a_tail)
        # L3-tail interactions for ERMS, ZEN5, HV (offsets 3=s_l3p, 4=s_l3t2 in each 5-slot block).
        for bi in range(3):
            base = 14 + bi * 5
            diag[base + 3] = min(diag[base + 3], a_tail)
            diag[base + 4] = min(diag[base + 4], a_tail)
        if mode not in ('nt', 'nt2'):
            # Hypervisor (HV) affects L3-tail contention only, not L1/L2 loop vs rep; keep HV*l3p(27) & HV*l3t2(28).
            for idx in (3, 24, 25, 26):
                diag[idx] = TIKHONOV_ALPHA_FREEZE
            # Lighter shrinkage on Zen 5 main(2), regime interactions(19..23), and L1d boundary ZEN5*s_l1m1(31).
            diag[2] = TIKHONOV_ALPHA_ZEN5
            for idx in (19, 20, 21, 22, 23, 31):
                diag[idx] = min(diag[idx], TIKHONOV_ALPHA_ZEN5)
        return diag
    diag = [a_base] * TIKHONOV_INTEL_F
    diag[0] = 1e-9
    # L3-tail cache thresholds: s_l3p(10), s_l3p2(11), s_l3t2(12), s_l3t(13), clamp(k-l3s)(15).
    for idx in (10, 11, 12, 13, 15):
        diag[idx] = min(diag[idx], a_tail)
    # L3-tail interactions for ERMS, FSRM, L3_INCL, ECORE.
    for bi in range(4):
        base = 16 + bi * 5
        diag[base + 3] = min(diag[base + 3], a_tail)
        diag[base + 4] = min(diag[base + 4], a_tail)
    return diag


def quantize_i16(beta):
    """Quantize floating-point Tikhonov weights to i16 fixed point (scale = TIKHONOV_SCALE)."""
    return [max(-32767, min(32767, int(round(v * TIKHONOV_SCALE)))) for v in beta]


def _clamp_i(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


def tikhonov_hw_feat(host):
    """Integer HW-bit feature vector [4, 4*ERMS, ..., 4*AMD] (exact parity with dispatch.sk)."""
    bits = host['bits']
    S = TIKHONOV_FEAT_SCALE
    return [S] + [(S if name in bits else 0) for name in TIKHONOV_HW_BITS]


def tikhonov_scalar_hw_feat(host):
    """Integer HW-bit feature vector [4, 4*ZMM, 4*ERMS, ..., 4*AMD] for cross-tier scalar Tikhonov."""
    bits = host['bits']
    S = TIKHONOV_FEAT_SCALE
    return [S] + [(S if name in bits else 0) for name in TIKHONOV_SCALAR_HW_BITS]

def tikhonov_vendor(host):
    """Map host CPUID bits to 3-way model branch: 'amd', 'intel', or 'generic' (unknown vendor)."""
    bits = host['bits']

    if 'AMD' in bits:
        return 'amd'

    if 'INTEL' in bits:
        return 'intel'
    return 'generic'

def tikhonov_family_flags(fam):
    flags = 0

    if fam == 'fill':
        flags |= TIKHONOV_FLAG_FILL

    if fam in ('copy_no', 'copy_of'):
        flags |= TIKHONOV_FLAG_COPY_REP
    if fam == 'copy_no':
        flags |= TIKHONOV_FLAG_COPY_NO
    return flags

def tikhonov_mode_feat(host, k):
    """Integer physical feature vector for (host, k) (exact bit-for-bit parity with tikhonov_mode_feat in dispatch.sk)."""
    bits = host['bits']
    S = TIKHONOV_FEAT_SCALE
    l1, l2, l3, l3s = host['l1_log2'], host['l2_log2'], host['l3_log2'], host['l3_share_log2']
    s_small = S if k <= 11 else 0
    s_l1m1 = S if k >= l1 - 1 else 0
    s_l1 = S if k >= l1 else 0
    s_l2m2 = S if k >= l2 - 2 else 0
    s_l2 = S if k >= l2 else 0
    s_l3 = S if k >= l3s else 0
    s_l3p = S if k >= l3s + 1 else 0
    s_l3p2 = S if k >= l3s + 2 else 0
    s_l3t2 = S if k >= l3 - 2 else 0
    s_l3t = S if k >= l3 - 1 else 0
    r = (s_small, S if (k >= 12 and k < l3s) else 0, s_l2m2, s_l3p, s_l3t2)
    cache = [
        s_small, s_l2m2, s_l2, s_l3, s_l3p, s_l3p2, s_l3t2, s_l3t,
        _clamp_i(k - l2, 0, 6),
        _clamp_i(k - l3s, 0, 4),
    ]

    if 'AMD' in bits:
        ba = [1 if name in bits else 0 for name in TIKHONOV_AMD_BITS]
        f = [S] + [v * S for v in ba] + cache

        for bj in ba:
            f.extend(rt if bj else 0 for rt in r)
        f.extend((s_l1m1, s_l1, s_l1m1 if ba[1] else 0))
        return f
    bi = [1 if name in bits else 0 for name in TIKHONOV_INTEL_BITS]
    f = [S] + [v * S for v in bi] + cache

    for bj in (bi[0], bi[1], bi[3], bi[4]):
        f.extend(rt if bj else 0 for rt in r)
    f.extend((s_l1m1, s_l1))
    return f


def tikhonov_dot(w_i16, x_int):
    return sum(w * x for w, x in zip(w_i16, x_int))

def tikhonov_mode_forbidden(fam, mode, host, k):
    """Hard physical guardrails matching tikhonov_solve_regimes in dispatch.sk."""
    bits = host['bits']
    l2 = host['l2_log2']
    l3 = host['l3_log2']
    l3s = host['l3_share_log2']
    is_amd = 'AMD' in bits
    is_intel = 'INTEL' in bits
    is_fill = fam == 'fill'
    is_copy_rep = fam in ('copy_no', 'copy_of')
    is_copy_no = fam == 'copy_no'

    if mode in ('nt', 'nt2'):

        if is_copy_no and is_intel:

            if k < l3s:
                return True
        elif k <= l3s or (is_fill and is_amd and k + 2 <= l3):
            return True

    if mode == 'rep':

        if 'FSRM' not in bits and k < TIKHONOV_REP_MIN_NOFSRM:
            return True

        if 'ERMS' not in bits and is_copy_rep:
            return True

        if 'ERMS' not in bits and is_fill and k < TIKHONOV_REP_MIN_NOERMS_FILL:
            return True

        if not is_amd and 'FSRM' not in bits and l2 >= 20 and ((is_fill and k + 3 <= l2) or (is_copy_no and k + 4 <= l2)):
            return True

        if 'ZEN5' in bits and l3 >= 26 and k >= 22 and k <= l3s:
            return True
    return False

def tikhonov_solve_regimes_int(fam, gen_lo, modes, legal_mask, weights_by_mode, seg_pen, host):
    """Exact <=3-regime solver over [gen_lo..TIKHONOV_K_HI) (bit-for-bit parity with tikhonov_solve_regimes in dispatch.sk)."""
    n_modes = len(modes)
    n = TIKHONOV_K_HI - gen_lo
    pref = [[0] * (n + 1) for _ in range(n_modes)]
    for i in range(n):
        k = gen_lo + i
        feat = tikhonov_mode_feat(host, k)
        for m in range(n_modes):
            if not ((legal_mask >> m) & 1):
                continue

            if tikhonov_mode_forbidden(fam, modes[m], host, k):
                cost = TIKHONOV_FORBID
            else:
                cost = tikhonov_dot(weights_by_mode[m], feat)
            pref[m][i + 1] = pref[m][i] + cost

    def best_seg(a, b):
        best_m, best_c, have = 0, 0, False
        for m in range(n_modes):
            if not ((legal_mask >> m) & 1):
                continue
            c = pref[m][b] - pref[m][a]
            if not have or c < best_c:
                have, best_c, best_m = True, c, m
        return best_m, best_c

    m0, best_tot = best_seg(0, n)
    m1 = m2 = m0
    c0 = c1 = (1 << 64) - 1

    for i in range(1, n):
        ma, ca = best_seg(0, i)
        mb, cb = best_seg(i, n)
        if ma == mb:
            continue
        tot = ca + cb + seg_pen
        if tot < best_tot:
            best_tot = tot
            m0, m1, m2 = ma, mb, mb
            c0, c1 = 1 << (gen_lo + i), (1 << 64) - 1

    for i in range(1, n - 1):
        ma, ca = best_seg(0, i)
        for j in range(i + 1, n):
            mb, cb = best_seg(i, j)
            if mb == ma:
                continue
            mc, cc = best_seg(j, n)
            if mc == mb:
                continue
            tot = ca + cb + cc + 2 * seg_pen
            if tot < best_tot:
                best_tot = tot
                m0, m1, m2 = ma, mb, mc
                c0, c1 = 1 << (gen_lo + i), 1 << (gen_lo + j)

    return [m0, m1, m2], [c0, c1]


def _collapse_regimes(fns, cuts):
    """Collapse any adjacent identical resolved kernels so cuts always mark real kernel changes."""
    out_f = [fns[0]]
    out_c = []
    size_max = (1 << 64) - 1
    for idx in range(1, len(fns)):
        cut = cuts[idx - 1]
        if cut == size_max:
            break
        if fns[idx] != out_f[-1]:
            out_c.append(cut)
            out_f.append(fns[idx])
    while len(out_f) < STR_REGIMES:
        out_f.append(out_f[-1])
    while len(out_c) < STR_CUTS:
        out_c.append(size_max)
    return out_f, out_c


def resolve_mode_kernel(fam, mode, host_bits, gcands, base_needs, prefer_evex=False):
    """Map (fam, mode, host_bits, prefer_evex) to the canonical legal kernel."""
    mcands = [c for c in gcands if kernel_mode(fam, c) == mode and base_needs.get(c, frozenset()) <= host_bits]
    if not mcands:
        if mode == 'nt2':
            mcands = [c for c in gcands if kernel_mode(fam, c) == 'nt' and base_needs.get(c, frozenset()) <= host_bits]
        if not mcands:
            mcands = [c for c in gcands if base_needs.get(c, frozenset()) <= host_bits]
    if mode == 'glibc':
        return mcands[0]
    if prefer_evex:
        ev = [c for c in mcands if isa_of_kernel(c) == 'evex']
        e5 = [c for c in mcands if isa_of_kernel(c) == 'evex512']
        if ev and e5:
            return ev[0]
    return min(mcands, key=lambda c: canonical_rank(c, host_bits))


class TikhonovScalarModel:
    """Cross-tier Tikhonov advantage-over-canonical model for a scalar slot or numeric parameter."""

    def __init__(self, slot, cands, base_needs, weights_by_canon, is_param=False):
        self.slot = slot
        self.cands = list(cands)
        self.base_needs = base_needs
        self.weights_by_canon = weights_by_canon  # {canon: [(cand, w_i16), ...]}
        self.is_param = is_param
        self.bar = TIKHONOV_PARAM_BAR if is_param else TIKHONOV_SCALAR_BAR

    def predict(self, host):
        bits = host['bits']
        leg = self.cands if self.is_param else [c for c in self.cands if self.base_needs.get(c, frozenset()) <= bits]
        canon = min(leg, key=lambda c: canonical_rank(c, bits, is_param=self.is_param, param_name=self.slot))
        best_c, best_adv = canon, self.bar
        fh = [TIKHONOV_FEAT_SCALE] if self.is_param else tikhonov_scalar_hw_feat(host)
        for c, w_i16 in self.weights_by_canon.get(canon, ()):
            if c not in leg:
                continue
            adv = tikhonov_dot(w_i16, fh)
            if adv > best_adv:
                best_adv, best_c = adv, c
        return best_c

class TikhonovFamilyModel:
    """Three-way Intel/AMD/Generic Tikhonov mode-regret + EVEX-width model for one size-class family."""

    def __init__(self, fam, gen_lo, gcands, modes, mode_weights_intel, evex_weights, seg_pen_intel, base_needs,
                 mode_weights_amd=None, seg_pen_amd=None, mode_weights_generic=None, seg_pen_generic=None):
        self.fam = fam
        self.gen_lo = gen_lo
        self.gcands = list(gcands)
        self.modes = list(modes)
        self.mode_weights_intel = list(mode_weights_intel)

        if mode_weights_amd is not None:
            self.mode_weights_amd = list(mode_weights_amd)
        else:
            self.mode_weights_amd = [[w[0]] + [0] * (TIKHONOV_AMD_F - 1) for w in self.mode_weights_intel]

        if mode_weights_generic is not None:
            self.mode_weights_generic = list(mode_weights_generic)
        else:
            self.mode_weights_generic = [list(w) for w in self.mode_weights_intel]
        self.evex_weights = dict(evex_weights)
        self.seg_pen_intel = seg_pen_intel
        self.seg_pen_amd = seg_pen_intel if seg_pen_amd is None else seg_pen_amd
        self.seg_pen_generic = seg_pen_intel if seg_pen_generic is None else seg_pen_generic
        self.base_needs = base_needs

    def legal_mask(self, bits):
        mask = 0
        for idx, md in enumerate(self.modes):
            if mode_is_legal(md, bits):
                mask |= (1 << idx)
        return mask

    def prefer_evex(self, mode, host):
        if 'AVX512' not in host['bits'] or mode not in self.evex_weights:
            return False
        return tikhonov_dot(self.evex_weights[mode], tikhonov_hw_feat(host)) > TIKHONOV_EVEX_BAR

    def resolve_mode(self, mode, host, jcc=False):
        kern = resolve_mode_kernel(
            self.fam, mode, host['bits'], self.gcands, self.base_needs,
            prefer_evex=self.prefer_evex(mode, host),
        )
        return _with_jcc(kern, jcc)

    def predict_regimes(self, host, jcc=False):
        if len(self.modes) == 1:
            fn = self.resolve_mode(self.modes[0], host, jcc=jcc)
            return [fn] * STR_REGIMES, [(1 << 64) - 1] * STR_CUTS
        mask = self.legal_mask(host['bits'])
        vendor = tikhonov_vendor(host)

        if vendor == 'amd':
            weights, seg_pen = self.mode_weights_amd, self.seg_pen_amd
        elif vendor == 'intel':
            weights, seg_pen = self.mode_weights_intel, self.seg_pen_intel
        else:
            weights, seg_pen = self.mode_weights_generic, self.seg_pen_generic
        m_idxs, cuts = tikhonov_solve_regimes_int(
            self.fam, self.gen_lo, self.modes, mask, weights, seg_pen, host,
        )
        fns = [self.resolve_mode(self.modes[mi], host, jcc=jcc) for mi in m_idxs]
        return _collapse_regimes(fns, cuts)

    def predict(self, host, k, jcc=False):
        fns, cuts = self.predict_regimes(host, jcc=jcc)
        n_probe = (1 << k) + 1
        if n_probe <= cuts[0]:
            return fns[0]
        if n_probe <= cuts[1]:
            return fns[1]
        return fns[2]

def _strip_vendor_bits(host):
    """Strip vendor-specific bits so the generic model trains purely on architectural CPUID + cache geometry."""
    return dict(host, bits=host['bits'] - {'INTEL', 'AMD', 'ZEN5', 'HV'})

def _fit_vendor_mode_weights(fam, gcands, modes, ks, hosts, wls, vendor_ms, needs, vendor):
    """Fit i16 mode-regret weights for one model branch ('intel', 'amd', or vendor-blind 'generic')."""
    n_feat = TIKHONOV_AMD_F if vendor == 'amd' else TIKHONOV_INTEL_F
    out = []

    for m_idx, md in enumerate(modes):
        X, y, w = [], [], []

        for m in vendor_ms:
            h = _strip_vendor_bits(hosts[m]) if vendor == 'generic' else hosts[m]
            mbits = h['bits']

            if not mode_is_legal(md, mbits):
                continue

            if sum(1 for x in modes if mode_is_legal(x, mbits)) < 2:
                continue

            for k in ks:

                if tikhonov_mode_forbidden(fam, md, h, k):
                    continue
                row = wls[m].get('%s.%d' % (fam, k), {})
                mcands = [c for c in gcands if kernel_mode(fam, c) == md and c in row and needs.get(c, frozenset()) <= mbits]

                if not mcands:
                    continue
                best_c = min(mcands, key=lambda c: row[c][0])
                leg_vals = [v[0] for c, v in row.items() if needs.get(c, frozenset()) <= mbits]
                b_leg = min(leg_vals) if leg_vals else 0.0
                d = max(0.0, row[best_c][0] - b_leg)
                se = row[best_c][1]
                X.append([v / float(TIKHONOV_FEAT_SCALE) for v in tikhonov_mode_feat(h, k)])
                y.append(min(d, TIKHONOV_REGRET_CAP))
                # Random-effects WLS weight: tau^2 / (se^2 + tau^2) prevents low-SE multi-run VMs from starving bare metal.
                tau2 = TIKHONOV_WLS_TAU * TIKHONOV_WLS_TAU
                w.append(tau2 / (se * se + tau2))

        if X:
            beta = tikhonov_fit(X, y, w, TIKHONOV_ALPHA_MODE, alpha_diag=_mode_alpha_diag(vendor, md))
            out.append(quantize_i16(beta))
        else:
            # Bootstrap / unmeasured mode prior: canonical mode (index 0) = 0, others = +1.0.
            out.append([0 if m_idx == 0 else TIKHONOV_SCALE] + [0] * (n_feat - 1))
    return out

def _fit_class_models(src, hosts, wls, train_machines, needs, seg_pens, include_glibc=False):
    """Fit 3-way Intel/AMD/Generic Tikhonov mode-regret + EVEX-width models for every family."""
    fixed_models = {}
    class_models = {}
    family_meta = {}
    intel_ms = [m for m in train_machines if tikhonov_vendor(hosts[m]) == 'intel']
    amd_ms = [m for m in train_machines if tikhonov_vendor(hosts[m]) == 'amd']

    for fam in FAMILIES:
        fixed_ks, gen_lo, cand_ranges = src.family_structure(fam)
        family_meta[fam] = (fixed_ks, gen_lo, cand_ranges)
        for kf in fixed_ks:
            kcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= kf <= hi and 'ERMS' not in needs.get(c, ()))
            if not kcands:
                kcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= kf <= hi)
            fixed_models[(fam, kf)] = TikhonovScalarModel('%s.%d' % (fam, kf), kcands, needs, {}, is_param=False)

        gcands = sorted(c for c, (lo, hi) in cand_ranges.items() if lo <= gen_lo and hi >= 63)
        if include_glibc:
            gl = fam + objective.GLIBC_SUFFIX
            gcands.append(gl)
            needs[gl] = frozenset()
        modes = sorted({kernel_mode(fam, c) for c in gcands}, key=lambda x: (MODE_PRIOR_RANK.get(x, 9), x))
        ks = list(range(gen_lo, TIKHONOV_K_HI))
        sp_entry = seg_pens.get(fam, (TIKHONOV_SEG_PEN, TIKHONOV_SEG_PEN, TIKHONOV_SEG_PEN))

        if isinstance(sp_entry, tuple):
            sp_intel = sp_entry[0]
            sp_amd = sp_entry[1]
            sp_generic = sp_entry[2] if len(sp_entry) > 2 else sp_entry[0]
        else:
            sp_intel = sp_amd = sp_generic = sp_entry

        w_intel = _fit_vendor_mode_weights(fam, gcands, modes, ks, hosts, wls, intel_ms, needs, 'intel')
        w_amd = _fit_vendor_mode_weights(fam, gcands, modes, ks, hosts, wls, amd_ms, needs, 'amd')
        w_generic = _fit_vendor_mode_weights(fam, gcands, modes, ks, hosts, wls, train_machines, needs, 'generic')
        evex_weights = {}

        for md in modes:
            # EVEX 256-bit vs 512-bit Tikhonov model across all machines where both kernels are legal.
            mcands = [c for c in gcands if kernel_mode(fam, c) == md]
            e256 = [c for c in mcands if isa_of_kernel(c) == 'evex']
            e512 = [c for c in mcands if isa_of_kernel(c) == 'evex512']
            if e256 and e512:
                EX, Ey, Ew = [], [], []
                k_lo = 20 if md in ('nt', 'nt2') else gen_lo
                need_both = needs.get(e256[0], frozenset()) | needs.get(e512[0], frozenset())
                for m in train_machines:
                    if not (need_both <= hosts[m]['bits']):
                        continue
                    wsum = wd = 0.0
                    for k in range(k_lo, TIKHONOV_K_HI):
                        row = wls[m].get('%s.%d' % (fam, k), {})
                        if e256[0] in row and e512[0] in row:
                            diff = row[e512[0]][0] - row[e256[0]][0]
                            se = math.hypot(max(row[e512[0]][1], 0.005), max(row[e256[0]][1], 0.005))
                            wk = 1.0 / (se * se)
                            wsum += wk
                            wd += wk * diff
                    if wsum > 0:
                        EX.append([v / float(TIKHONOV_FEAT_SCALE) for v in tikhonov_hw_feat(hosts[m])])
                        Ey.append(wd / wsum)
                        Ew.append(1.0)
                if EX:
                    ebeta = tikhonov_fit(EX, Ey, Ew, TIKHONOV_ALPHA_EVEX, penalize_intercept=False)
                    evex_weights[md] = quantize_i16(ebeta)
                else:
                    evex_weights[md] = [0] * TIKHONOV_HW_F

        class_models[fam] = TikhonovFamilyModel(
            fam, gen_lo, gcands, modes, w_intel, evex_weights, sp_intel, needs,
            mode_weights_amd=w_amd, seg_pen_amd=sp_amd,
            mode_weights_generic=w_generic, seg_pen_generic=sp_generic,
        )
    return fixed_models, class_models, family_meta

def _select_seg_pens_loao(src, hosts, wls, train_machines, needs, include_glibc=False):
    """Select per-family, per-branch (intel, amd, generic) seg_pen by leave-one-architecture-out CV."""
    by_arch = collections.defaultdict(list)

    for m in train_machines:
        by_arch[hosts[m].get('arch_key', (m,))].append(m)
    if len(by_arch) < 3:
        return {fam: (TIKHONOV_SEG_PEN, TIKHONOV_SEG_PEN, TIKHONOV_SEG_PEN) for fam in FAMILIES}
    default_pens = {fam: (TIKHONOV_SEG_PEN, TIKHONOV_SEG_PEN, TIKHONOV_SEG_PEN) for fam in FAMILIES}
    branches = ('intel', 'amd', 'generic')
    err_sum = {v: {fam: {sp: 0.0 for sp in TIKHONOV_SEG_PEN_GRID} for fam in FAMILIES} for v in branches}
    err_cnt = {v: {fam: {sp: 0 for sp in TIKHONOV_SEG_PEN_GRID} for fam in FAMILIES} for v in branches}

    for _, held_group in sorted(by_arch.items()):
        held_set = set(held_group)
        fold_train = [m for m in train_machines if m not in held_set]
        _, fold_class, fold_meta = _fit_class_models(
            src, hosts, wls, fold_train, dict(needs), default_pens, include_glibc=include_glibc,
        )
        for fam in FAMILIES:
            fm = fold_class[fam]
            _, gen_lo, _ = fold_meta[fam]
            if len(fm.modes) <= 1:
                continue
            for sp in TIKHONOV_SEG_PEN_GRID:
                fm.seg_pen_intel = sp
                fm.seg_pen_amd = sp
                fm.seg_pen_generic = sp

                for m in held_group:
                    h = hosts[m]
                    v = tikhonov_vendor(h)

                    for branch, h_eval in ((v, h), ('generic', _strip_vendor_bits(h))):

                        if branch not in err_sum:
                            continue
                        fns, cuts = fm.predict_regimes(h_eval, jcc=False)
                        tot = 0.0
                        cnt = 0

                        for k in range(gen_lo, TIKHONOV_K_HI):
                            row = wls[m].get('%s.%d' % (fam, k), {})

                            if not row:
                                continue
                            n_probe = (1 << k) + 1
                            pick = fns[0] if n_probe <= cuts[0] else (fns[1] if n_probe <= cuts[1] else fns[2])
                            leg_vals = [v[0] for c, v in row.items() if needs.get(c, frozenset()) <= h['bits']]
                            b_leg = min(leg_vals) if leg_vals else 0.0
                            tot += max(0.0, row[pick][0] - b_leg) if pick in row else 0.5
                            cnt += 1
                        err_sum[branch][fam][sp] += tot
                        err_cnt[branch][fam][sp] += cnt
    chosen = {}
    for fam in FAMILIES:
        triple = []

        for v in branches:

            if all(err_cnt[v][fam][sp] == 0 for sp in TIKHONOV_SEG_PEN_GRID):
                triple.append(TIKHONOV_SEG_PEN)
                continue
            errs = {sp: err_sum[v][fam][sp] / max(1, err_cnt[v][fam][sp]) for sp in TIKHONOV_SEG_PEN_GRID}
            best_err = min(errs.values())
            triple.append(max(sp for sp in TIKHONOV_SEG_PEN_GRID if errs[sp] <= best_err + TIKHONOV_SEG_PEN_TIE_EPS))
        chosen[fam] = tuple(triple)
    return chosen


def fit_model(src, hosts, wls, train_machines, include_glibc=False, seg_pens=None):
    """Fit full Tikhonov-regularized dispatch model on train_machines (ours-only or all=ours+glibc)."""
    needs = dict(src.base_needs)
    scalar_models = {}
    for s in src.slots:
        cands = sorted({objective.strip_jcc(c) for c in src.candidates[s]})
        if include_glibc:
            gl = s + objective.GLIBC_SUFFIX
            cands.append(gl)
            needs[gl] = frozenset()
        by_canon = {}
        for canon in cands:
            entries = []
            for c in cands:
                if c == canon:
                    continue
                X, y, w = [], [], []
                for m in train_machines:
                    if s not in wls[m]:
                        continue
                    mbits = hosts[m]['bits']
                    if not (needs.get(c, frozenset()) <= mbits and needs.get(canon, frozenset()) <= mbits):
                        continue
                    if c in wls[m][s] and canon in wls[m][s]:
                        X.append([v / float(TIKHONOV_FEAT_SCALE) for v in tikhonov_scalar_hw_feat(hosts[m])])
                        y.append(wls[m][s][canon][0] - wls[m][s][c][0])
                        w.append(1.0)
                if X:
                    beta = tikhonov_fit(
                        X, y, w, TIKHONOV_ALPHA_SCALAR_SLOPE, alpha_intercept=TIKHONOV_ALPHA_SCALAR_INT,
                    )
                    entries.append((c, quantize_i16(beta)))
            if entries:
                by_canon[canon] = entries
        scalar_models[s] = TikhonovScalarModel(s, cands, needs, by_canon, is_param=False)

    param_models = {}
    for p in src.params:
        cands = list(SETTINGS[p])
        canon = SETTING_DEFAULTS[p]
        entries = []
        p_ms = [m for m in train_machines if p in wls[m]]
        for c in cands:
            if c == canon:
                continue
            X, y, w = [], [], []
            for m in p_ms:
                if c in wls[m][p] and canon in wls[m][p]:
                    d_can, se_can, _ = wls[m][p][canon]
                    d_c, se_c, _ = wls[m][p][c]
                    se = math.hypot(max(se_can, 0.01), max(se_c, 0.01))
                    X.append([1.0])
                    y.append(d_can - d_c)
                    w.append(1.0 / (se * se))
            if X:
                beta = tikhonov_fit(X, y, w, TIKHONOV_ALPHA_PARAM, penalize_intercept=True)
                entries.append((c, quantize_i16(beta)))
        param_models[p] = TikhonovScalarModel(p, cands, needs, {canon: entries} if entries else {}, is_param=True)

    if seg_pens is None:
        seg_pens = _select_seg_pens_loao(src, hosts, wls, train_machines, needs, include_glibc=include_glibc)
    fixed_models, class_models, family_meta = _fit_class_models(
        src, hosts, wls, train_machines, needs, seg_pens, include_glibc=include_glibc,
    )

    return {
        'scalar': scalar_models,
        'param': param_models,
        'fixed': fixed_models,
        'class': class_models,
        'family_meta': family_meta,
    }


# ---------------------------------------------------------------------------
# CPU bitset enumeration, bundle extraction, prediction, strict validation
# ---------------------------------------------------------------------------

def valid_cpu_bitsets():
    """All physically valid x86-64 CPUID feature combinations (Intel, AMD, and generic unknown vendor)."""
    tiers = [
        frozenset(),
        frozenset({'SSE42'}),
        frozenset({'SSE42', 'AVX2'}),
        frozenset({'SSE42', 'AVX2', 'AVX512'}),
        frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}),
    ]
    out = []
    for tier in tiers:
        vendors = ('intel', 'generic') if ('AVX512' in tier and 'ZMM' not in tier) else ('intel', 'amd', 'generic')

        for vendor in vendors:
            zen5_opts = (False, True) if vendor == 'amd' else (False,)

            for zen5 in zen5_opts:
                jcc_opts = (False, True) if (vendor == 'intel' and 'AVX2' in tier and 'ZMM' not in tier) else (False,)

                for jcc in jcc_opts:
                    for erms in (False, True):
                        fsrm_opts = (False, True) if erms else (False,)
                        for fsrm in fsrm_opts:
                            fsrs_opts = (False, True) if fsrm else (False,)
                            for fsrs in fsrs_opts:
                                fzrm_opts = (False, True) if fsrm else (False,)
                                for fzrm in fzrm_opts:
                                    for l3_incl in (False, True):
                                        for hv in (False, True):
                                            ecore_opts = (False, True) if (vendor == 'intel' and not jcc and 'AVX2' in tier and erms) else (False,)

                                            for ecore in ecore_opts:
                                                b = set(tier)

                                                if vendor == 'intel':
                                                    b.add('INTEL')
                                                elif vendor == 'amd':
                                                    b.add('AMD')
                                                if zen5:
                                                    b.add('ZEN5')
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
                                                if hv:
                                                    b.add('HV')
                                                if ecore:
                                                    b.add('ECORE')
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


def predict_regimes(src, model, host):
    """Return {fam: (fns[STR_REGIMES], cuts[STR_CUTS])} for every size-class family on host."""
    jcc = 'JCC' in host['bits']
    return {fam: model['class'][fam].predict_regimes(host, jcc=jcc) for fam in FAMILIES}


def extract_bundles(src, model):
    """Enumerate all reachable scalar entry bundles and build an exact minimal selector tree."""
    bundles = []
    by_key = {}
    bit_to_bundle = {}
    all_bitsets = sorted(
        valid_cpu_bitsets(),
        key=lambda b: (
            'AVX512' in b, 'ZMM' in b, 'AVX2' in b, 'SSE42' in b,
            'JCC' in b, 'AMD' in b, 'ZEN5' in b, 'HV' in b, 'ECORE' in b, 'ERMS' in b, 'FSRM' in b, 'FSRS' in b, 'FZRM' in b, 'L3_INCL' in b,
        ),
    )
    for bits in all_bitsets:
        host = {'bits': bits, 'l1_log2': 15, 'l2_log2': 18, 'l3_log2': 24, 'l3_share_log2': 20}
        jcc = 'JCC' in bits
        fns = tuple(
            _with_jcc(model['scalar'][s].predict(host), jcc)
            for s in src.slots
        )
        params = tuple(model['param'][p].predict(host) for p in src.params)
        key = (fns, params, jcc)
        if key not in by_key:
            bname = bundle_name_of(bits)
            if any(b['name'] == bname for b in bundles):
                suffix = [x.lower() for x in ('AMD', 'ZEN5', 'HV', 'ECORE', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL') if x in bits]
                bname += '_' + ('_'.join(suffix) or str(len(bundles)))
            needs = set()
            for fn in fns:
                if not objective.is_glibc(fn):
                    needs |= set(UNITS[src.unit[fn]])
            idx = len(bundles)
            by_key[key] = idx
            bundles.append({
                'name': bname,
                'needs': sorted(needs, key=src.bits.get),
                'table': dict(zip(src.slots, fns)),
                'params': dict(zip(src.params, params)),
                'jcc': jcc,
            })
        bit_to_bundle[bits] = by_key[key]

    split_order = ('AVX512', 'ZMM', 'AVX2', 'SSE42', 'AMD', 'ZEN5', 'HV', 'ECORE', 'JCC', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL')

    def build_picker(bsets, used=frozenset()):
        targets = {bit_to_bundle[b] for b in bsets}
        if len(targets) == 1:
            return Node(choice=str(next(iter(targets))))
        for require_shrink in (True, False):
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
                if require_shrink and yt == targets and nt == targets:
                    continue
                yn = build_picker(ys, used | {feat})
                nn = build_picker(ns, used | {feat})
                node = Node(pred=('bit', feat), yes=yn, no=nn)
                if best is None or node.n_leaves() < best.n_leaves():
                    best = node
                if node.n_leaves() == len(targets):
                    break
            if best is not None:
                return best
        return Node(choice=str(min(targets)))

    picker = build_picker(all_bitsets)
    return bundles, picker


def predict_host(src, model, host):
    """Predict full table + params for any host facts dict."""
    jcc = 'JCC' in host['bits']
    out = {}
    for s in src.slots:
        out[s] = _with_jcc(model['scalar'][s].predict(host), jcc)
    for p in src.params:
        v = model['param'][p].predict(host)
        out[p] = 'SIZE_MAX' if str(v) == str(objective.NEVER) else str(v)
    regimes = predict_regimes(src, model, host)
    for fam in FAMILIES:
        fixed_ks, gen_lo, _ = model['family_meta'][fam]
        for kf in fixed_ks:
            out['%s.%d' % (fam, kf)] = _with_jcc(model['fixed'][(fam, kf)].predict(host), jcc)
        fns, cuts = regimes[fam]
        for k in range(gen_lo, 64):
            n_probe = (1 << k) + 1
            fn = fns[0] if n_probe <= cuts[0] else (fns[1] if n_probe <= cuts[1] else fns[2])
            out['%s.%d' % (fam, k)] = fn
    return out


def validate_run(src, run, host_wls=None, expected_sigs=None, sigs_path=None):
    """Return list of schema/completeness/kernel-ASM-hash/correctness violations for a single fleet Run."""
    import sigs as sigs_mod
    errors = []
    tag = run.path.name
    want_sigs = expected_sigs if expected_sigs is not None else objective.load_kernel_sigs(src.root, sigs_path=sigs_path)
    missing_meta = [k for k in objective.REQUIRED_META if k not in run.meta or run.meta[k] == '']
    if not run.facts:
        errors.append('%s: missing H header / non-zero facts' % tag)
    if missing_meta:
        errors.append('%s: missing required metadata: %s' % (tag, ', '.join(missing_meta)))
    else:
        if run.meta['format_ver'] != str(objective.FORMAT_VER):
            errors.append('%s: incompatible format_ver %r (expected %d)' % (
                tag, run.meta['format_ver'], objective.FORMAT_VER,
            ))
        for skey in ('code_sig', 'ours_sig', 'glibc_sig', 'workload_sig'):
            if not re.fullmatch(r'[0-9a-f]{64}', run.meta[skey]):
                errors.append('%s: invalid %s %r (expected 64-hex sha256)' % (tag, skey, run.meta[skey]))
        exp_combined = sigs_mod.combine_code_sig(run.meta['ours_sig'], run.meta['glibc_sig'])
        if run.meta['code_sig'] != exp_combined:
            errors.append('%s: inconsistent code_sig %s (expected combine(ours_sig, glibc_sig)=%s)' % (
                tag, run.meta['code_sig'][:16], exp_combined[:16],
            ))
        # Per-kernel ASM hashes (K lines below) verify every kernel actually measured on this CPU,
        # so edits confined to one ISA (e.g. EVEX) do not invalidate untouched SSE2/AVX2 host runs.
        if want_sigs.get('glibc_sig') and run.meta['glibc_sig'] != want_sigs['glibc_sig']:
            errors.append('%s: stale/mismatched glibc_sig %s (current sysroot is %s)' % (
                tag, run.meta['glibc_sig'][:16], want_sigs['glibc_sig'][:16],
            ))
        try:
            l1d, l2, l3 = int(run.meta['l1d_kb']), int(run.meta['l2_kb']), int(run.meta['l3_kb'])
            l3_sh = int(run.meta['l3_sharing'])
            fsrm, fsrs = int(run.meta['fsrm']), int(run.meta['fsrs'])
            fzrm, l3_incl = int(run.meta['fzrm']), int(run.meta['l3_incl'])
            for hkey in ('eax1', 'ecx1', 'ebx7', 'ecx7', 'edx7', 'eax7_1', 'eax1a', 'ecx81', 'eax821', 'cache_flags'):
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

    # Per-kernel machine-code SHA-256 verification (K lines: CPUID + every used our & glibc kernel).
    missing_ksigs, stale_ksigs = [], []
    for cfn, cinfo in sorted(want_sigs.get('cpuid', {}).items()):
        got = run.kernel_sigs.get(cfn)
        if got is None:
            missing_ksigs.append(cfn)
        elif got[2] != cinfo['sha256']:
            stale_ksigs.append('%s(run=%s!=now=%s)' % (cfn, got[2][:10], cinfo['sha256'][:10]))

    used_cands = set()
    for slot, raw_c in run.cands.items():
        if slot not in src.params:
            used_cands.update(raw_c)
    want_ours = want_sigs.get('ours', {})
    want_glibc = want_sigs.get('glibc', {})
    want_sz = want_sigs.get('sz', {})
    for cand in sorted(used_cands):
        got = run.kernel_sigs.get(cand)
        if got is None:
            missing_ksigs.append(cand)
            continue
        gsym, gsz, gsha = got
        if gsz <= 0 or not re.fullmatch(r'[0-9a-f]{64}', gsha):
            stale_ksigs.append('%s(invalid K size=%d sha=%s)' % (cand, gsz, gsha[:12]))
            continue
        if objective.is_glibc(cand):
            if want_glibc:
                exp_g = want_glibc.get(gsym)
                if exp_g is None:
                    stale_ksigs.append('%s(unknown glibc sym %s)' % (cand, gsym))
                elif gsha != exp_g['sha256']:
                    stale_ksigs.append('%s/%s(run=%s!=now=%s)' % (cand, gsym, gsha[:10], exp_g['sha256'][:10]))
        elif objective.is_sz(cand):
            if want_sz and gsym not in want_sz:
                stale_ksigs.append('%s(unknown sz sym %s)' % (cand, gsym))
        elif objective.is_retired(objective.strip_jcc(cand)):
            continue
        else:
            exp_o = want_ours.get(cand)
            if exp_o is None:
                stale_ksigs.append('%s(not in current libstr)' % cand)
            elif gsha != exp_o['sha256']:
                stale_ksigs.append('%s(run=%s!=now=%s)' % (cand, gsha[:10], exp_o['sha256'][:10]))
    if missing_ksigs:
        errors.append('%s: missing K kernel hash line(s) (%d): %s' % (tag, len(missing_ksigs), ', '.join(missing_ksigs[:8])))
    if stale_ksigs:
        errors.append('%s: stale/mismatched kernel ASM hash(es) (%d): %s' % (tag, len(stale_ksigs), ', '.join(stale_ksigs[:8])))

    bits = {name for name, val in src.bits.items() if run.facts & val}
    is_jcc = 'JCC' in bits
    exp_map = src.expected_slots(bits)
    has_sz = any(objective.is_sz(c) for cs in run.cands.values() for c in cs)
    if has_sz:
        for slot, exp in exp_map.items():
            if slot in SZ_SCALAR_SLOTS:
                exp.add(slot + objective.SZ_SUFFIX)
            elif '.' in slot and slot.split('.', 1)[0] in SZ_FAMILIES:
                exp.add(slot.split('.', 1)[0] + objective.SZ_SUFFIX)

    if host_wls is None:
        try:
            _, wls_all = objective.machine_wls([run], src.bits, include_glibc=True)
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
            got_c = {objective.strip_jcc(c) for c in raw_c if not objective.is_retired(objective.strip_jcc(c))}
            ex = sorted(got_c - exp)
            mi = sorted(exp - got_c)
            if ex:
                extra_cands.append('%s:+[%s]' % (slot, ','.join(ex)))
            if mi:
                missing_cands.append('%s:-[%s]' % (slot, ','.join(mi)))

        if slot in run.winners:
            w = objective.strip_jcc(run.winners[slot])
            if not objective.is_retired(w) and w not in exp:
                extra_cands.append('%s:W=%s' % (slot, w))
        if slot in run.pairs:
            p_extra = sorted({
                objective.strip_jcc(x) for row in run.pairs[slot] for x in row[:2]
                if not objective.is_retired(objective.strip_jcc(x))
            } - exp)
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


def validate_fleet(src, runs, hosts, wls, expected_slugs=None, sigs_path=None):
    """Fail hard if fleet data contains anything extra/stale, mixes kernel/glibc/workload versions, or misses any candidate."""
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
    want_sigs = objective.load_kernel_sigs(src.root, sigs_path=sigs_path)
    wl_sigs = collections.defaultdict(list)
    gl_sigs = collections.defaultdict(list)
    gl_sym_shas = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in runs:
        errors.extend(validate_run(src, r, wls.get(r.machine), expected_sigs=want_sigs))
        ws = r.meta.get('workload_sig', '')
        if ws:
            wl_sigs[ws].append(r.path.name)
        gs = r.meta.get('glibc_sig', '')
        if gs:
            gl_sigs[gs].append(r.path.name)
        for cname, (gsym, _, gsha) in r.kernel_sigs.items():
            if objective.is_glibc(cname):
                gl_sym_shas[gsym][gsha].append(r.path.name)
    if len(wl_sigs) > 1:
        summary = '; '.join('%s (%d: %s)' % (k[:12], len(v), ', '.join(v[:3])) for k, v in sorted(wl_sigs.items()))
        errors.append('conflicting workload_sig across fleet runs: %s' % summary)
    if len(gl_sigs) > 1:
        summary = '; '.join('%s (%d: %s)' % (k[:12], len(v), ', '.join(v[:3])) for k, v in sorted(gl_sigs.items()))
        errors.append('conflicting glibc_sig across fleet runs: %s' % summary)
    for gsym, by_sha in sorted(gl_sym_shas.items()):
        if len(by_sha) > 1:
            summary = '; '.join('%s (%d)' % (k[:12], len(v)) for k, v in sorted(by_sha.items()))
            errors.append('conflicting glibc ASM hash for %s across fleet: %s' % (gsym, summary))
    if errors:
        raise ValueError('fleet validation failed:\n  ' + '\n  '.join(errors))


def load_runs(root=ROOT, fleet_dir=None, fleet_files=None):
    """Load fleet Runs from explicit files, explicit directory, or manifest (dev/lab/fleet.json)."""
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

def decide(root=ROOT, fleet_dir=None, exclude=(), bootstrap=False, expected_slugs=None, fleet_files=None, mode='ours', sigs_path=None):

    if mode not in ('ours', 'all'):
        raise ValueError('invalid solver mode %r (expected ours or all)' % mode)
    root = Path(root).resolve()
    src = Sources(root)
    include_glibc = mode == 'all'
    if bootstrap:
        model = fit_model(src, {}, {}, [], include_glibc=include_glibc)
        bundles, picker = extract_bundles(src, model)
        return src, {}, {}, model, bundles, picker
    runs = load_runs(root, fleet_dir=fleet_dir, fleet_files=fleet_files)
    hosts, wls_ours, wls_all, _ = objective.machine_wls_full(runs, src.bits)
    validate_fleet(src, runs, hosts, wls_all, expected_slugs=expected_slugs, sigs_path=sigs_path)
    excl = set(exclude)
    unknown = excl - set(hosts)
    if unknown:
        raise ValueError('unknown --exclude machine(s): %s' % ', '.join(sorted(unknown)))
    train_machines = sorted(m for m in hosts if m not in excl)
    if not train_machines:
        raise ValueError('cannot exclude every machine in fleet')
    wls = wls_all if include_glibc else wls_ours
    model = fit_model(src, hosts, wls, train_machines, include_glibc=include_glibc)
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


# ---------------------------------------------------------------------------
# Code Generation: Compact Tikhonov Weights + Runtime Resolver in configs.sk
# ---------------------------------------------------------------------------

def _fmt_i16_array(name, vals, cols=12):
    lines = ['const %s: []i16 = [' % name]
    for i in range(0, len(vals), cols):
        row = ', '.join('%d' % v for v in vals[i:i + cols])
        lines.append('    %s,' % row)
    lines.append(']')
    return lines


def _emit_mode_resolver_body(fam, md, fmodel, evex_sym, indent):
    """Emit capability-safe ISA ladder resolving (f.bits, tikhonov_prefer_evex) -> concrete kernel."""
    extra = MODE_NEEDS[md]
    tiers = {
        'sse2': resolve_mode_kernel(fam, md, frozenset() | extra, fmodel.gcands, fmodel.base_needs, False),
        'sse42': resolve_mode_kernel(fam, md, frozenset({'SSE42'}) | extra, fmodel.gcands, fmodel.base_needs, False),
        'avx2': resolve_mode_kernel(fam, md, frozenset({'SSE42', 'AVX2'}) | extra, fmodel.gcands, fmodel.base_needs, False),
        'evex': resolve_mode_kernel(fam, md, frozenset({'SSE42', 'AVX2', 'AVX512'}) | extra, fmodel.gcands, fmodel.base_needs, False),
        'evex_pref': resolve_mode_kernel(fam, md, frozenset({'SSE42', 'AVX2', 'AVX512'}) | extra, fmodel.gcands, fmodel.base_needs, True),
        'evex512': resolve_mode_kernel(fam, md, frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}) | extra, fmodel.gcands, fmodel.base_needs, False),
        'evex512_pref': resolve_mode_kernel(fam, md, frozenset({'SSE42', 'AVX2', 'AVX512', 'ZMM'}) | extra, fmodel.gcands, fmodel.base_needs, True),
    }

    def ret_fn(fn, ind, can_jcc):
        if can_jcc:
            return [
                '%sif f.bits & u32(STR_JCC):' % ind,
                '%s    return %s_jcc' % (ind, fn),
                '%sreturn %s' % (ind, fn),
            ]
        return ['%sreturn %s' % (ind, fn)]

    def ret_evex_branch(pref_fn, base_fn, ind, can_jcc):
        if evex_sym is not None and pref_fn != base_fn:
            return [
                '%sif tikhonov_prefer_evex(f, &%s[0]):' % (ind, evex_sym),
                *ret_fn(pref_fn, ind + '    ', can_jcc=can_jcc),
                *ret_fn(base_fn, ind, can_jcc=can_jcc),
            ]
        return ret_fn(base_fn, ind, can_jcc=can_jcc)

    need_zmm = (tiers['evex512'] != tiers['evex']) or (tiers['evex512_pref'] != tiers['evex_pref'])
    need_avx512 = need_zmm or tiers['evex'] != tiers['avx2'] or tiers['evex_pref'] != tiers['avx2']
    need_avx2 = need_avx512 or tiers['avx2'] != tiers['sse42']
    need_sse42 = tiers['sse42'] != tiers['sse2']

    def build_low(ind, can_jcc_high):
        if not need_avx2 and not need_sse42:
            # Single universal kernel (e.g. fill_rep): reachable from JCC CPUs too!
            return ret_fn(tiers['sse2'], ind, can_jcc=can_jcc_high)
        out = []
        if need_avx2:
            out.append('%sif f.bits & u32(STR_AVX2):' % ind)
            out.extend(ret_fn(tiers['avx2'], ind + '    ', can_jcc=True))
        if need_sse42:
            out.append('%sif f.bits & u32(STR_SSE42):' % ind)
            out.extend(ret_fn(tiers['sse42'], ind + '    ', can_jcc=False))
        out.extend(ret_fn(tiers['sse2'], ind, can_jcc=False))
        return out

    if not need_avx512:
        return build_low(indent, can_jcc_high=True)

    out = ['%sif f.bits & u32(STR_AVX512):' % indent]
    ind1 = indent + '    '
    if need_zmm:
        out.append('%sif f.bits & u32(STR_ZMM):' % ind1)
        out.extend(ret_evex_branch(tiers['evex512_pref'], tiers['evex512'], ind1 + '    ', can_jcc=False))
        out.extend(ret_evex_branch(tiers['evex_pref'], tiers['evex'], ind1, can_jcc=True))
    else:
        out.extend(ret_evex_branch(tiers['evex_pref'], tiers['evex'], ind1, can_jcc=True))
    out.extend(build_low(indent, can_jcc_high=False))
    return out


def make(root=ROOT, fleet_dir=None, exclude=(), bootstrap=False, fleet_files=None, sigs_path=None):
    src, hosts, wls, model, bundles, picker = decide(
        root, fleet_dir, exclude=exclude, bootstrap=bootstrap, fleet_files=fleet_files, sigs_path=sigs_path,
    )
    mask = lambda needs: ' | '.join('STR_' + f for f in needs) if needs else '0'

    # Sanity-check every valid CPU x cache combination.
    for bset in valid_cpu_bitsets():
        for l1, l2, l3, l3s in VERIFY_CACHES:
            predict_regimes(src, model, {'bits': bset, 'l1_log2': l1, 'l2_log2': l2, 'l3_log2': l3, 'l3_share_log2': l3s})

    def fmt_param(v):
        return 'SIZE_MAX' if str(v) in (str(objective.NEVER), 'SIZE_MAX', 'never') else str(int(v))

    def fmt_cut(v):
        return 'SIZE_MAX' if v == (1 << 64) - 1 else '%d' % v

    def fmt_bundle_fields(bundle, indent):
        fns = ['.%s = %s,' % (slot, bundle['table'][slot]) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for s in src.params:
            out.append(indent + '.%s = %s,' % (s, fmt_param(bundle['params'][s])))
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
        'const str_bundles: []str_bundle = [',
    ]
    for b in bundles:
        text += [
            '    {"%s", %s,' % (b['name'], mask(b['needs'])),
            fmt_bundle_fields(b, '        '),
            '    },',
        ]
    text += [']', '']

    text += [
        '@export_c(str_pick_bundle, STR_TEST)',
        'fn str_pick_bundle(f: *str_facts) -> u32:',
        picker.emit_sk('    ', fmt_val=lambda v: '%s' % v),
        '',
    ]

    # Emit Tikhonov i16 weight tables and mode-to-kernel resolvers for every family.
    for fam in FAMILIES:
        fmodel = model['class'][fam]
        fty = FAMILY_TYPE[fam]
        if len(fmodel.modes) > 1:
            flat_intel = [v for row in fmodel.mode_weights_intel for v in row]
            flat_amd = [v for row in fmodel.mode_weights_amd for v in row]
            flat_generic = [v for row in fmodel.mode_weights_generic for v in row]
            nt_mask = sum(1 << idx for idx, md in enumerate(fmodel.modes) if md in ('nt', 'nt2'))
            rep_mask = sum(1 << idx for idx, md in enumerate(fmodel.modes) if md == 'rep')
            flags = tikhonov_family_flags(fam)
            text += _fmt_i16_array('tikhonov_%s_intel_w' % fam, flat_intel) + ['']
            text += _fmt_i16_array('tikhonov_%s_amd_w' % fam, flat_amd) + ['']
            text += _fmt_i16_array('tikhonov_%s_generic_w' % fam, flat_generic) + [
                '',
                'const tikhonov_%s_spec: tikhonov_spec = {%d, %d, %d, %d, %d, %d, %d, %d, &tikhonov_%s_intel_w[0], &tikhonov_%s_amd_w[0], &tikhonov_%s_generic_w[0]}' % (
                    fam, fmodel.gen_lo, len(fmodel.modes), nt_mask, rep_mask, flags,
                    fmodel.seg_pen_intel, fmodel.seg_pen_amd, fmodel.seg_pen_generic, fam, fam, fam,
                ),
                '',
            ]
        evex_syms = {}
        for md in fmodel.modes:
            if md in fmodel.evex_weights:
                sym = 'tikhonov_%s_%s_evex_w' % (fam, md)
                evex_syms[md] = sym
                text += _fmt_i16_array(sym, fmodel.evex_weights[md]) + ['']
        text.append('@noinline')
        if len(fmodel.modes) == 1:
            md = fmodel.modes[0]
            text.append('fn resolve_%s(f: *str_facts) -> %s:' % (fam, fty))
            text += _emit_mode_resolver_body(fam, md, fmodel, evex_syms.get(md), '    ')
            text.append('')
        else:
            text.append('fn resolve_%s_mode(f: *str_facts, mode: u32) -> %s:' % (fam, fty))
            for idx, md in enumerate(fmodel.modes):
                if idx + 1 < len(fmodel.modes):
                    text.append('    if mode == %d:' % idx)
                    text += _emit_mode_resolver_body(fam, md, fmodel, evex_syms.get(md), '        ')
                else:
                    text += _emit_mode_resolver_body(fam, md, fmodel, evex_syms.get(md), '    ')
            text.append('')

    text += [
        '@export_c(str_build_table, STR_TEST)',
        'fn str_build_table(t: *mut str_table, f: *str_facts, b: *str_bundle):',
    ]
    for slot in src.slots:
        text.append('    t.%s = b.%s' % (slot, slot))
    for s in src.params:
        text.append('    t.%s = b.%s' % (s, s))

    has_multi = any(len(model['class'][fam].modes) > 1 for fam in FAMILIES)
    if has_multi:
        text += [
            '    legal_mask: u32 = 0',
            '    modes: [3]u32',
            '    cuts: [2]usize',
            '    seg: u32 = 0',
        ]

    for fam in FAMILIES:
        fmodel = model['class'][fam]
        text.append('')
        if len(fmodel.modes) == 1:
            text.append('    cur_%s = resolve_%s(f)' % (fam, fam))
            for i in range(STR_REGIMES):
                text.append('    t.%s[%d] = cur_%s' % (fam, i, fam))
            for i in range(STR_CUTS):
                text.append('    t.%s_cut[%d] = SIZE_MAX' % (fam, i))
        else:
            text.append('    legal_mask = 0')
            for idx, md in enumerate(fmodel.modes):
                mneeds = sorted(MODE_NEEDS[md], key=src.bits.get)
                mforbids = sorted(MODE_FORBIDS.get(md, frozenset()), key=src.bits.get)
                conds = ['(f.bits & u32(STR_%s)) != 0' % bit for bit in mneeds]
                conds += ['(f.bits & u32(STR_%s)) == 0' % bit for bit in mforbids]
                if not conds:
                    text.append('    legal_mask |= %d' % (1 << idx))
                else:
                    text += [
                        '    if %s:' % ' and '.join(conds),
                        '        legal_mask |= %d' % (1 << idx),
                    ]
            text += [
                '    tikhonov_solve_regimes(f, &tikhonov_%s_spec, legal_mask, &modes[0], &cuts[0])' % fam,
                '    f0_%s = resolve_%s_mode(f, modes[0])' % (fam, fam),
                '    f1_%s = resolve_%s_mode(f, modes[1])' % (fam, fam),
                '    f2_%s = resolve_%s_mode(f, modes[2])' % (fam, fam),
                '    t.%s[0] = f0_%s' % (fam, fam),
                '    t.%s[1] = f0_%s' % (fam, fam),
                '    t.%s[2] = f0_%s' % (fam, fam),
                '    t.%s_cut[0] = SIZE_MAX' % fam,
                '    t.%s_cut[1] = SIZE_MAX' % fam,
                '    seg = 0',
                '    if cuts[0] != SIZE_MAX and f1_%s != f0_%s:' % (fam, fam),
                '        t.%s_cut[0] = cuts[0]' % fam,
                '        t.%s[1] = f1_%s' % (fam, fam),
                '        t.%s[2] = f1_%s' % (fam, fam),
                '        seg = 1',
                '    if cuts[1] != SIZE_MAX and f2_%s != t.%s[seg]:' % (fam, fam),
                '        t.%s_cut[seg] = cuts[1]' % fam,
                '        seg += 1',
                '        t.%s[seg] = f2_%s' % (fam, fam),
                '        if seg < 2:',
                '            t.%s[2] = f2_%s' % (fam, fam),
            ]
    text.append('')

    text += [
        'when defined(STR_TEST):',
        '    @export_c(str_candidates)',
        '    const str_candidates: []str_config = [',
    ]
    for unit, facts in UNITS.items():
        mine = {slot: [fn for fn in fns if src.unit[fn] == unit] for slot, fns in src.candidates.items()}
        for r in range(max(len(fns) for fns in mine.values())):
            row = ['.%s = %s,' % (slot, fns[r]) for slot, fns in mine.items() if len(fns) > r]
            lines = [' '.join(row[i:i + 4]) for i in range(0, len(row), 4)]
            text += ['        {"%s", %s, {' % (unit, mask(facts))] + ['            ' + line for line in lines] + ['        }},']
    text += [
        '    ]',
        '',
        '    @export_c(str_ncandidates)',
        '    const str_ncandidates: u32 = u32(len(str_candidates))',
        '',
        '    @export_c(str_kernels)',
        '    const str_kernels: []str_kernel = [',
    ]
    for i, fam in enumerate(FAMILIES):
        for name, lo, hi in src.kernels[fam]:
            fns = ', '.join(name if f == ('copy' if fam.startswith('copy') else fam) else 'null' for f in ('copy', 'fill', 'cmp', 'chr'))
            text.append('        {"%s", %s, %d, %d, %d, %s},' % (name, mask(UNITS[src.unit[name]]), lo, hi, i, fns))
    text += [
        '    ]',
        '',
        '    @export_c(str_nkernels)',
        '    const str_nkernels: u32 = u32(len(str_kernels))',
    ]
    from style import format_sk
    return format_sk('\n'.join(text + ['']))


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


def _eval_class_breakdown(src, host, host_wls, c_reg):
    """Return (raw_pct, leg_pct, mode_pct, z2_pct, gt30) over class predictions on host."""
    hb = host['bits']
    raw_s = leg_s = mode_s = z2_s = 0.0
    gt30 = cnt = 0
    for fam in FAMILIES:
        for k, p, r_raw in c_reg[fam]:
            slot = '%s.%d' % (fam, k)
            row = host_wls.get(slot, {})
            leg = {c: v for c, v in row.items() if src.base_needs.get(c, frozenset()) <= hb}
            if not leg or p not in leg:
                raw_s += r_raw
                leg_s += r_raw
                mode_s += r_raw
                z2_s += r_raw
                if r_raw > 0.30:
                    gt30 += 1
                cnt += 1
                continue
            b_leg = min(v[0] for v in leg.values())
            bc = min(leg, key=lambda c: leg[c][0])
            dl = max(0.0, leg[p][0] - b_leg)
            pm = kernel_mode(fam, p)
            bm = min(max(0.0, v[0] - b_leg) for c, v in leg.items() if kernel_mode(fam, c) == pm)
            dz = dl if (p != bc and dl > 2.0 * leg[p][1]) else 0.0
            raw_s += r_raw
            leg_s += dl
            mode_s += bm
            z2_s += dz
            if r_raw > 0.30:
                gt30 += 1
            cnt += 1
    d = max(1, cnt)
    return 100.0 * raw_s / d, 100.0 * leg_s / d, 100.0 * mode_s / d, 100.0 * z2_s / d, gt30

def _char_of_kernel(name):

    if objective.is_glibc(name):
        return 'glibc', 'G'
    if objective.is_sz(name):
        return 'sz', 'z'
    isa = isa_of_kernel(name)
    if name.endswith('_rep'):
        return 'rep', 'R'
    if '_ntb_' in name:
        return isa, 'B'
    if '_nt2_' in name:
        return isa, '2'
    if '_nt_' in name:
        return isa, 'N'
    if '_ls_' in name:
        return isa, 's'
    if '_scan_' in name:
        return isa, '1'
    if '_loop_' in name:
        return isa, 'L'
    if '_128_' in name:
        return isa, 'F'
    if name.endswith('_flags'):
        return isa, 'f'
    return isa, {'sse2': 'S', 'sse42': '4', 'avx2': 'A', 'evex': 'E', 'evex512': 'Z'}.get(isa, '?')


def raw_view(root=ROOT, fleet_dir=None, color=True, fleet_files=None, mode='all', sigs_path=None):
    """ANSI 1-char-per-bucket map of raw fleet winners (color = ISA, char = mode)."""
    src = Sources(root)
    runs = load_runs(root, fleet_dir=fleet_dir, fleet_files=fleet_files)
    hosts, wls_ours, wls_all, _ = objective.machine_wls_full(runs, src.bits)
    validate_fleet(src, runs, hosts, wls_all, sigs_path=sigs_path)
    wls = wls_all if mode == 'all' else wls_ours
    by_m = {r.machine: r for r in runs}
    paint = lambda isa, ch: ('%s%s%s' % (ANSI_COLORS[isa], ch, ANSI_RESET)) if color else ch
    dim = (lambda s: ANSI_DIM + s + ANSI_RESET) if color else (lambda s: s)
    lines = ['Legend: L=loop R=rep N=nt 2=nt2 G=glibc  |  white=sse2 yellow=sse42/rep blue=avx2 green=evex magenta=evex512 red=glibc']
    for fam in FAMILIES:
        _, gen_lo, _ = src.family_structure(fam)
        ks = list(range(gen_lo, 24))
        lines.append('\n=== %s (k = %d..%d, mode=%s) ===' % (fam, ks[0], ks[-1], mode))
        lines.append('  %-28s  %s  caches/bits' % ('machine', ''.join('%x' % (k % 16) for k in ks)))
        for m in sorted(hosts):
            h = hosts[m]
            cells = []
            for k in ks:
                slot = '%s.%d' % (fam, k)
                row = wls[m].get(slot, {})
                if not row:
                    cells.append(dim('.'))
                    continue
                best = min(row, key=lambda c: row[c][0])
                isa, ch = _char_of_kernel(best)
                cells.append(paint(isa, ch))
            meta = by_m[m].meta
            info = 'L1=%sK L2=%sK L3=%sK/%s %s' % (
                meta.get('l1d_kb', '?'), meta.get('l2_kb', '?'), meta.get('l3_kb', '?'),
                meta.get('l3_sharing', '?'), ','.join(sorted(h['bits'] - {'SSE42'})),
            )
            lines.append('  %-28s  %s  %s' % (m[:28], ''.join(cells), info))
    return '\n'.join(lines) + '\n'


def smooth_view(root=ROOT, fleet_dir=None, fleet_files=None, mode='ours', sigs_path=None):
    """Per-host Tikhonov 3-regime dispatch summary for every family."""
    src, hosts, wls, model, _, _ = decide(root, fleet_dir, fleet_files=fleet_files, mode=mode, sigs_path=sigs_path)
    lines = []
    for fam in FAMILIES:
        lines.append('=== %s (Tikhonov 3-regime predictions, mode=%s) ===' % (fam, mode))
        _, gen_lo, _ = model['family_meta'][fam]
        for m in sorted(hosts):
            h = hosts[m]
            fns, cuts = model['class'][fam].predict_regimes(h, jcc=False)
            segs = []
            lo = gen_lo
            for idx in range(STR_REGIMES):
                cut = cuts[idx] if idx < STR_CUTS else (1 << 64) - 1
                hi = (cut.bit_length() - 2) if cut != (1 << 64) - 1 else 23
                segs.append('%d..%d:%s' % (lo, hi, fns[idx]))
                if cut == (1 << 64) - 1:
                    break
                lo = hi + 1
            tot_raw = tot_lcb = n_k = 0.0
            for k in range(gen_lo, 24):
                row = wls[m].get('%s.%d' % (fam, k), {})
                c = model['class'][fam].predict(h, k)
                if c in row:
                    tot_raw += row[c][0]
                    tot_lcb += row[c][2]
                    n_k += 1
            lines.append('  %-28s  raw=%4.2f%%  lcb=%4.2f%%  | %s' % (
                m[:28], 100.0 * tot_raw / max(1, n_k), 100.0 * tot_lcb / max(1, n_k), '  '.join(segs),
            ))
        lines.append('')
    return '\n'.join(lines)


def evaluate_fleet_gap(root=ROOT, fleet_dir=None, fleet_files=None, z=2.0, sigs_path=None):
    """Build BOTH solver modes (ours vs all=ours+glibc) and evaluate mode agreement + max lag vs glibc."""
    root = Path(root).resolve()
    src = Sources(root)
    runs = load_runs(root, fleet_dir=fleet_dir, fleet_files=fleet_files)
    hosts, wls_ours, wls_all, vs_glibc = objective.machine_wls_full(runs, src.bits, z=z)
    validate_fleet(src, runs, hosts, wls_all, sigs_path=sigs_path)
    train_machines = sorted(hosts)
    model_ours = fit_model(src, hosts, wls_ours, train_machines, include_glibc=False)
    model_all = fit_model(src, hosts, wls_all, train_machines, include_glibc=True)

    per_host = {}
    all_lag_rows = []
    total_mode_cells = 0
    total_mode_diffs = 0
    total_glibc_picks = 0

    for m in train_machines:
        h = hosts[m]
        p_ours = predict_host(src, model_ours, h)
        p_all = predict_host(src, model_all, h)
        # Compare all scalar slots + all measured class buckets [gen_lo..23]
        keys = list(src.slots) + list(src.params)
        for fam in FAMILIES:
            _, gen_lo, _ = model_ours['family_meta'][fam]
            keys.extend('%s.%d' % (fam, k) for k in range(gen_lo, TIKHONOV_K_HI))
        h_diffs = []
        h_glibc = 0
        for key in keys:
            va, vb = p_ours.get(key), p_all.get(key)
            if va != vb:
                h_diffs.append((key, va, vb))
                if vb and objective.is_glibc(vb):
                    h_glibc += 1
        total_mode_cells += len(keys)
        total_mode_diffs += len(h_diffs)
        total_glibc_picks += h_glibc

        # Per-cell WLS lag vs glibc for our shipped model's pick
        lag_rows = []
        for s in src.slots:
            pick = model_ours['scalar'][s].predict(h)
            g = vs_glibc[m].get(s, {}).get(pick)
            if g is None:
                continue
            delta, se, lcb = g
            raw_pct = 100.0 * math.expm1(delta)
            lcb_pct = 100.0 * math.expm1(lcb)
            orow = wls_ours[m].get(s, {})
            best_ours = min(orow, key=lambda c: orow[c][0]) if orow else pick
            our_lcb = orow[pick][2] if pick in orow else 0.0
            our_d = orow[pick][0] if pick in orow else 0.0
            cause = 'SOLVER' if our_lcb >= 0.01 else 'KERNEL'
            lag_rows.append({
                'host': m, 'cell': s, 'pick': pick, 'all_pick': model_all['scalar'][s].predict(h),
                'lcb': lcb_pct, 'raw': raw_pct, 'se': 100.0 * se, 'slower': lcb > 0.0,
                'cause': cause, 'best_ours': best_ours, 'our_delta': 100.0 * our_d, 'our_lcb': 100.0 * our_lcb,
            })
        for fam in FAMILIES:
            _, gen_lo, _ = model_ours['family_meta'][fam]
            for k in range(gen_lo, TIKHONOV_K_HI):
                slot = '%s.%d' % (fam, k)
                pick = model_ours['class'][fam].predict(h, k)
                g = vs_glibc[m].get(slot, {}).get(pick)
                if g is None:
                    continue
                delta, se, lcb = g
                raw_pct = 100.0 * math.expm1(delta)
                lcb_pct = 100.0 * math.expm1(lcb)
                orow = wls_ours[m].get(slot, {})
                best_ours = min(orow, key=lambda c: orow[c][0]) if orow else pick
                our_lcb = orow[pick][2] if pick in orow else 0.0
                our_d = orow[pick][0] if pick in orow else 0.0
                cause = 'SOLVER' if our_lcb >= 0.01 else 'KERNEL'
                lag_rows.append({
                    'host': m, 'cell': slot, 'pick': pick, 'all_pick': model_all['class'][fam].predict(h, k),
                    'lcb': lcb_pct, 'raw': raw_pct, 'se': 100.0 * se, 'slower': lcb > 0.0,
                    'cause': cause, 'best_ours': best_ours, 'our_delta': 100.0 * our_d, 'our_lcb': 100.0 * our_lcb,
                })
        lag_rows.sort(key=lambda r: (-r['lcb'], -r['raw'], r['cell']))
        all_lag_rows.extend(lag_rows)
        per_host[m] = {
            'mode_total': len(keys),
            'mode_diffs': h_diffs,
            'mode_diff_strs': diff_predictions(
                {k: p_ours[k] for k in keys},
                {k: p_all[k] for k in keys},
            ),
            'glibc_picks': h_glibc,
            'lag_rows': lag_rows,
            'lag_total': len(lag_rows),
            'lag_slower': sum(1 for r in lag_rows if r['slower']),
            'max_lcb': lag_rows[0]['lcb'] if lag_rows else 0.0,
            'max_raw': max((r['raw'] for r in lag_rows), default=0.0),
            'sum_lcb': sum(r['lcb'] for r in lag_rows if r['slower']),
            'worst': lag_rows[0] if lag_rows else None,
        }

    all_lag_rows.sort(key=lambda r: (-r['lcb'], -r['raw'], r['host'], r['cell']))
    worst_lag = all_lag_rows[0] if all_lag_rows else None
    worst_raw = max(all_lag_rows, key=lambda r: (r['raw'], r['host'], r['cell'])) if all_lag_rows else None
    return {
        'src': src, 'hosts': hosts, 'wls_ours': wls_ours, 'wls_all': wls_all, 'vs_glibc': vs_glibc,
        'model_ours': model_ours, 'model_all': model_all,
        'per_host': per_host,
        'mode_total': total_mode_cells,
        'mode_diffs': total_mode_diffs,
        'glibc_picks': total_glibc_picks,
        'lag_rows': all_lag_rows,
        'lag_total': len(all_lag_rows),
        'lag_slower': sum(1 for r in all_lag_rows if r['slower']),
        'max_lcb': worst_lag['lcb'] if worst_lag else 0.0,
        'max_raw': max(0.0, worst_raw['raw']) if worst_raw else 0.0,
        'sum_lcb': sum(r['lcb'] for r in all_lag_rows if r['slower']),
        'worst': worst_lag,
        'worst_raw': worst_raw,
    }


def audit_view(root=ROOT, fleet_dir=None, fleet_files=None, sigs_path=None):
    """Audit mode agreement (all vs ours), max lag vs glibc across all cells, and Tikhonov oracle regret."""
    gap = evaluate_fleet_gap(root, fleet_dir, fleet_files=fleet_files, sigs_path=sigs_path)
    src, hosts, wls = gap['src'], gap['hosts'], gap['wls_ours']
    model = gap['model_ours']

    lines = ['=== TARGET METRIC: SOLVER MODE AGREEMENT (all=ours+glibc vs ours-only) ===']
    for m in sorted(hosts):
        ph = gap['per_host'][m]
        dstr = ('  [' + '; '.join(ph['mode_diff_strs'][:4]) + (' ...' if len(ph['mode_diff_strs']) > 4 else '') + ']') if ph['mode_diff_strs'] else ''
        lines.append('  %-28s  diffs=%3d/%-3d  glibc_picks=%2d%s' % (
            m[:28], len(ph['mode_diffs']), ph['mode_total'], ph['glibc_picks'], dstr,
        ))
    lines.append('  FLEET MODE AGREEMENT: diffs=%d/%d (glibc_picks=%d, target=0)' % (
        gap['mode_diffs'], gap['mode_total'], gap['glibc_picks'],
    ))

    lines.append('')
    lines.append('=== MAX LAG vs GLIBC (ours model pick vs glibc across all cells, z=2.0) ===')
    for m in sorted(hosts, key=lambda x: (-gap['per_host'][x]['max_lcb'], -gap['per_host'][x]['max_raw'], x)):
        ph = gap['per_host'][m]
        w = ph['worst']
        w_str = '%s (%+.2f%% raw ±%.2f%%, %s)' % (w['cell'], w['raw'], w['se'], w['cause']) if w else '-'
        lines.append('  %-28s  slower=%2d/%-3d  max_lcb=%+6.2f%%  max_raw=%+6.2f%%  sum_lcb=%+6.2f%%  | %s' % (
            m[:28], ph['lag_slower'], ph['lag_total'], ph['max_lcb'], max(0.0, ph['max_raw']), ph['sum_lcb'], w_str,
        ))
    fw = ('%s %s' % (gap['worst']['host'], gap['worst']['cell'])) if gap['worst'] else '-'
    fr = ('%s %s' % (gap['worst_raw']['host'], gap['worst_raw']['cell'])) if gap['worst_raw'] else '-'
    lines.append('  FLEET MAX LAG vs GLIBC: max_lcb=%+.2f%% (%s), max_raw=%+.2f%% (%s), slower=%d/%d, sum_lcb=%+.2f%%' % (
        gap['max_lcb'], fw, gap['max_raw'], fr, gap['lag_slower'], gap['lag_total'], gap['sum_lcb'],
    ))
    slower_rows = [r for r in gap['lag_rows'] if r['slower']]
    if slower_rows:
        n_sol = sum(1 for r in slower_rows if r['cause'] == 'SOLVER')
        s_sol = sum(r['lcb'] for r in slower_rows if r['cause'] == 'SOLVER')
        n_ker = len(slower_rows) - n_sol
        s_ker = sum(r['lcb'] for r in slower_rows if r['cause'] == 'KERNEL')
        lines.append('  causes (%d slower): SOLVER=%d (sum_lcb=%+.2f%%), KERNEL=%d (sum_lcb=%+.2f%%)' % (
            len(slower_rows), n_sol, s_sol, n_ker, s_ker,
        ))
        lines.append('  top slower cells:')
        for idx, r in enumerate(slower_rows[:20], 1):
            extra = (' -> best=%s -%.1f%% (lcb %.1f%%)' % (r['best_ours'], r['our_delta'], r['our_lcb'])) if r['cause'] == 'SOLVER' else ''
            all_tag = ' [all->glibc]' if objective.is_glibc(r['all_pick']) else ''
            lines.append('    %2d. %-26s %-14s lcb=%+6.2f%% raw=%+6.2f%% ±%4.2f%%  %-6s %s%s%s' % (
                idx, r['host'][:26], r['cell'], r['lcb'], r['raw'], r['se'], r['cause'], r['pick'], extra, all_tag,
            ))

    lines.append('')
    lines.append('=== TIKHONOV CLASS MODEL AUDIT (ours model vs ours WLS LCB) ===')
    fleet_max_lcb = 0.0
    fleet_worst = None
    fleet_misses = 0
    fleet_tot_lcb = 0.0
    fleet_n_tot = 0
    for m in sorted(hosts):
        h = hosts[m]
        misses = []
        tot_lcb = n_tot = 0.0
        max_lcb = 0.0
        worst_cell = None
        for fam in FAMILIES:
            _, gen_lo, _ = model['family_meta'][fam]
            for k in range(gen_lo, 24):
                row = wls[m].get('%s.%d' % (fam, k), {})
                if not row:
                    continue
                pick = model['class'][fam].predict(h, k)
                if pick not in row:
                    continue
                _, _, lcb = row[pick]
                tot_lcb += lcb
                n_tot += 1
                if lcb > max_lcb:
                    max_lcb = lcb
                    best = min(row, key=lambda c: row[c][0])
                    worst_cell = '%s.%d(%s vs %s)' % (fam, k, pick.replace(fam + '_', ''), best.replace(fam + '_', ''))
                if lcb >= 0.03:
                    best = min(row, key=lambda c: row[c][0])
                    misses.append((lcb, '%s.%d(%s +%.1f%% vs %s)' % (
                        fam, k, pick.replace(fam + '_', ''), 100.0 * lcb, best.replace(fam + '_', ''),
                    )))
        misses.sort(key=lambda x: -x[0])
        miss_strs = [s for _, s in misses]
        fleet_misses += len(misses)
        fleet_tot_lcb += tot_lcb
        fleet_n_tot += n_tot
        if max_lcb > fleet_max_lcb:
            fleet_max_lcb = max_lcb
            fleet_worst = (m, worst_cell)
        lines.append('  %-28s  mean_lcb=%.2f%%  max_lcb=%.2f%%  misses(>=3%%)=%d%s' % (
            m[:28], 100.0 * tot_lcb / max(1, n_tot), 100.0 * max_lcb, len(misses),
            ('  [' + ', '.join(miss_strs[:5]) + (' ...' if len(miss_strs) > 5 else '') + ']') if miss_strs else '',
        ))
    worst_desc = (' (%s %s)' % fleet_worst) if fleet_worst else ''
    lines.append('  FLEET MAX SOLVER REGRET: max_lcb=%.2f%%%s, mean_lcb=%.2f%%, misses(>=3%%)=%d' % (
        100.0 * fleet_max_lcb, worst_desc, 100.0 * fleet_tot_lcb / max(1, fleet_n_tot), fleet_misses,
    ))

    lines.append('')
    lines.append('=== SCALAR ANOMALIES (chosen kernel has LCB >= 2% vs best ours measured) ===')
    any_anom = False
    for m in sorted(hosts):
        h = hosts[m]
        for s in src.slots:
            row = wls[m].get(s, {})
            if not row:
                continue
            pick = model['scalar'][s].predict(h)
            if pick in row and row[pick][2] >= 0.02:
                best = min(row, key=lambda c: row[c][0])
                any_anom = True
                lines.append('  %-28s  %-14s  chosen=%-24s  best=%-24s  delta=+%.1f%% (lcb=+%.1f%%)' % (
                    m[:28], s, pick, best, 100.0 * row[pick][0], 100.0 * row[pick][2],
                ))
    if not any_anom:
        lines.append('  (none)')
    return '\n'.join(lines) + '\n'


def why(root=ROOT, fleet_dir=None, fleet_files=None, mode='ours', sigs_path=None):
    src, hosts, wls, model, bundles, picker = decide(root, fleet_dir, fleet_files=fleet_files, mode=mode, sigs_path=sigs_path)
    include_glibc = mode == 'all'
    lines = []
    say = lines.append
    say('=== TIKHONOV REGULARIZED DISPATCH MODEL (%d machines, %d bundles, mode=%s) ===' % (len(hosts), len(bundles), mode))
    say('  alpha_mode=%.1f  alpha_evex=%.1f  alpha_scalar=(%.1f,%.1f)  alpha_param=%.1f  scale=%d' % (
        TIKHONOV_ALPHA_MODE, TIKHONOV_ALPHA_EVEX, TIKHONOV_ALPHA_SCALAR_INT, TIKHONOV_ALPHA_SCALAR_SLOPE,
        TIKHONOV_ALPHA_PARAM, TIKHONOV_SCALE,
    ))
    sp_str = ' '.join(
        '%s=%d/%d/%d(%.1f%%/%.1f%%/%.1f%%)' % (
            fam,
            model['class'][fam].seg_pen_intel,
            model['class'][fam].seg_pen_amd,
            model['class'][fam].seg_pen_generic,
            100.0 * model['class'][fam].seg_pen_intel / (TIKHONOV_SCALE * TIKHONOV_FEAT_SCALE),
            100.0 * model['class'][fam].seg_pen_amd / (TIKHONOV_SCALE * TIKHONOV_FEAT_SCALE),
            100.0 * model['class'][fam].seg_pen_generic / (TIKHONOV_SCALE * TIKHONOV_FEAT_SCALE),
        )

        for fam in FAMILIES
    )
    say('  seg_pen (LOAO-CV): %s' % sp_str)
    say('  bundles: %s' % ', '.join(b['name'] for b in bundles))
    say('')
    say('=== EVEX 256b vs 512b TIKHONOV WEIGHTS (i16, bar=%d) ===' % TIKHONOV_EVEX_BAR)
    hw_hdr = ' '.join('%7s' % x for x in ('const', *TIKHONOV_HW_BITS))
    say('  %-18s  %s' % ('family/mode', hw_hdr))
    for fam in FAMILIES:
        fm = model['class'][fam]
        for md, w in fm.evex_weights.items():
            say('  %-18s  %s' % ('%s/%s' % (fam, md), ' '.join('%7d' % v for v in w)))
    say('')
    say('=== PREDICTED 3-REGIME TABLES PER FLEET HOST ===')
    say(smooth_view(root, fleet_dir, fleet_files=fleet_files, mode=mode).rstrip())
    say('')
    say('=== IN-SAMPLE REGRET (vs per-machine WLS oracle) ===')
    for m, h in sorted(hosts.items()):
        sr, cr = _eval_model_on_host(src, model, h, wls[m])
        sm = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
        fs = '  '.join('%s=%.2f%%' % (f, 100.0 * sum(r for _, _, r in cr[f]) / max(1, len(cr[f]))) for f in FAMILIES)
        say('  %-30s: scalar=%.2f%% | %s' % (m, sm, fs))
    if len(hosts) >= 2:
        say('')
        say('=== LEAVE-ONE-MACHINE-OUT (LOMO-CV) GENERALIZATION ===')
        all_m = sorted(hosts.keys())
        tot_s = tot_c = 0.0
        for test_m in all_m:
            train_m = [m for m in all_m if m != test_m]
            lm = fit_model(src, hosts, wls, train_m, include_glibc=include_glibc)
            sr, cr = _eval_model_on_host(src, lm, hosts[test_m], wls[test_m])
            sm = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
            cm = 100.0 * sum(r for f in FAMILIES for _, _, r in cr[f]) / max(1, sum(len(cr[f]) for f in FAMILIES))
            tot_s += sm
            tot_c += cm
            fs = '  '.join('%s=%.2f%%' % (f, 100.0 * sum(r for _, _, r in cr[f]) / max(1, len(cr[f]))) for f in FAMILIES)
            say('  held out %-26s: scalar=%.2f%%  class=%.2f%%  (%s)' % (test_m, sm, cm, fs))
        say('  MEAN LOMO (%d hosts): scalar=%.2f%%  class=%.2f%%' % (len(all_m), tot_s / len(all_m), tot_c / len(all_m)))
        by_arch = collections.defaultdict(list)
        for m in all_m:
            by_arch[hosts[m]['arch_key']].append(m)
        if len(by_arch) >= 2 and any(len(ms) > 1 for ms in by_arch.values()):
            say('')
            say('=== LEAVE-ONE-ARCH-OUT (LOAO-CV) GENERALIZATION ===')
            loao_s = loao_c = loao_leg = loao_mode = loao_z2 = loao_gen = 0.0
            max_raw = max_leg = max_mode = max_z2 = (0.0, '')
            tot_gt30 = 0
            for akey, group in sorted(by_arch.items()):
                train_m = [m for m in all_m if m not in group]
                lm = fit_model(src, hosts, wls, train_m, include_glibc=include_glibc)
                for test_m in group:
                    h = hosts[test_m]
                    sr, cr = _eval_model_on_host(src, lm, h, wls[test_m])
                    sm = 100.0 * sum(r for _, _, r in sr) / max(1, len(sr))
                    cm, cl, cmod, cz2, gt30 = _eval_class_breakdown(src, h, wls[test_m], cr)
                    _, cr_g = _eval_model_on_host(src, lm, _strip_vendor_bits(h), wls[test_m])
                    _, cl_g, _, _, _ = _eval_class_breakdown(src, h, wls[test_m], cr_g)
                    loao_s += sm
                    loao_c += cm
                    loao_leg += cl
                    loao_mode += cmod
                    loao_z2 += cz2
                    loao_gen += cl_g
                    tot_gt30 += gt30
                    if cm > max_raw[0]:
                        max_raw = (cm, test_m)
                    if cl > max_leg[0]:
                        max_leg = (cl, test_m)
                    if cmod > max_mode[0]:
                        max_mode = (cmod, test_m)
                    if cz2 > max_z2[0]:
                        max_z2 = (cz2, test_m)
                    say('  held out arch %s (%-22s): scalar=%.2f%%  raw=%.2f%%  leg=%.2f%%  mode=%.2f%%  z>2=%.2f%%' % (
                        'fam=%x/mod=%x' % (akey[1], akey[2]), test_m[:22], sm, cm, cl, cmod, cz2,
                    ))
            n_m = len(all_m)
            say('  MEAN LOAO (%d hosts): scalar=%.2f%%  raw=%.2f%%  leg=%.2f%%  mode=%.2f%%  z>2=%.2f%%  generic=%.2f%%  >30%%=%d' % (
                n_m, loao_s / n_m, loao_c / n_m, loao_leg / n_m, loao_mode / n_m, loao_z2 / n_m, loao_gen / n_m, tot_gt30,
            ))
            say('  MAX  LOAO (%d hosts): raw=%.2f%% (%s)  leg=%.2f%% (%s)  mode=%.2f%% (%s)  z>2=%.2f%% (%s)' % (
                n_m, max_raw[0], max_raw[1], max_leg[0], max_leg[1], max_mode[0], max_mode[1], max_z2[0], max_z2[1],
            ))
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='?', help='output path (default stdout)')
    ap.add_argument('-o', '--out', dest='out_opt', default='', help='output path (alternative to positional out)')
    ap.add_argument('--mode', choices=('ours', 'all'), default='ours',
                    help='solver candidate set: ours (shipping kernels only) or all (ours + glibc)')
    ap.add_argument('--why', action='store_true')
    ap.add_argument('--raw', action='store_true', help='ANSI 1-char-per-bucket map of raw fleet winners')
    ap.add_argument('--smooth', action='store_true', help='Tikhonov 3-regime predictions per host & family')
    ap.add_argument('--audit', action='store_true', help='audit mode agreement (all vs ours), max lag vs glibc & oracle')
    ap.add_argument('--no-color', action='store_true', help='disable ANSI color in --raw')
    ap.add_argument('--bootstrap', action='store_true', help='emit capability-prior configs.sk without reading fleet')
    ap.add_argument('--fleet', default='', help='fleet directory (default dev/lab/fleet.json)')
    ap.add_argument('--fleet-files', nargs='+', default=None, help='explicit list of fleet run files')
    ap.add_argument('--sigs', default='', help='JSON kernel signature manifest from dev/lab/sigs.py')
    ap.add_argument('--exclude', default='', help='comma-separated machine slugs to hold out from training')
    args = ap.parse_args()
    fdir = args.fleet or None
    ffiles = args.fleet_files
    sigs_p = args.sigs or None
    excl = tuple(x.strip() for x in args.exclude.split(',') if x.strip())
    if args.raw:
        sys.stdout.write(raw_view(ROOT, fdir, color=not args.no_color, fleet_files=ffiles, mode=args.mode, sigs_path=sigs_p))
        return
    if args.smooth:
        sys.stdout.write(smooth_view(ROOT, fdir, fleet_files=ffiles, mode=args.mode, sigs_path=sigs_p))
        return
    if args.audit:
        sys.stdout.write(audit_view(ROOT, fdir, fleet_files=ffiles, sigs_path=sigs_p))
        return
    if args.why:
        sys.stdout.write(why(ROOT, fdir, fleet_files=ffiles, mode=args.mode, sigs_path=sigs_p))
        return
    if args.mode != 'ours':
        ap.error('configs.sk codegen only supports --mode ours (use --why, --smooth, --raw, or --audit with --mode all)')
    text = make(ROOT, fdir, exclude=excl, bootstrap=args.bootstrap, fleet_files=ffiles, sigs_path=sigs_p)
    out_path = args.out_opt or args.out
    if out_path:
        Path(out_path).write_text(text)
    else:
        sys.stdout.write(text)


if __name__ == '__main__':
    main()
