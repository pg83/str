#!/usr/bin/env python3
"""The fleet: strbench's outputs, kept in dev/lab/fleet/, and what they decide.

    dev/lab/fleet.py add FILE... [--name NAME]   an output into dev/lab/fleet/: checked, named NAME.CRC.txt.xz, a copy refused
    dev/lab/fleet.py list                        the runs: the machine, its class, the build, the run's own noise
    dev/lab/fleet.py solve [--out DIR]           every run's choices by one rule, the classes', the gaps, what stays open
    dev/lab/fleet.py show NAME PRIM [SLOT]       a run's cells of one function as the rule reads them

An output (dev/lab/strbench.py reads it) is all that is kept: the machine's cpuid and facts,
the table and thresholds that ran, every measurement, the CRC of it all. builds.json beside
them says which commit a build id is (the output has the digests of libstr.a and the lab's
sources only).

A run measures candidates in cells. A cell is a function at a size, an alignment and a
scenario of the matrix (one size again and again, the lines in the caches); a size and a mode
of the sweeps (large copies and fills: warm, cold, the two objects at different offsets); or a
trace (the workload's sizes mixed). A candidate is the table that ran with one slot another
implementation (ours/CONFIG.t+SLOT=FN against ours/CONFIG.t), or the thresholds otherwise.

The run's own noise is measured on code that is the same: on a function's trace the tables
with another function glibc's (hybg/OTHER) run what ours/CONFIG runs, and in the matrix and
the sweeps a table with copy_large or fill_large replaced runs the same code from 8 KiB on,
one with copy_huge or fill_huge replaced the same below 4 KiB. The spread of those is what a
difference has to exceed.

The rule, one for every slot of every run:
  bound    a candidate that at some size of the matrix (the function's cells of that size
           together), or on a trace outside the mix (strspn_long), loses more than X (10%) is
           not taken, whatever it gains;
  gain     it is taken when the traces through its slot, weighted by the mix, by minima and
           by medians both, gain more than their noise in this run (2% at the least), or when
           some size gains more than X and the cells' noise and the traces do not lose;
  work     one that is better somewhere and worse elsewhere, both past the noise (a start
           that wins the short calls with a loop that loses the long ones), is work on the
           code, not a choice;
  else     what ran stays.
copy_huge and fill_huge are chosen with the thresholds, by the sweeps: of the settings the
kernels can express (rep movsb from A, from A' with the objects at different offsets, the stores
around the caches from B) the one that, where the lines stay in the caches (warm, l3, skewed:
the workload's large blocks, its pools being of the caches' size), is nowhere more than X behind
the best method measured there, or as little past X as can be; among those the least behind cold
at its worst; then on the average. (The least worst over warm and cold alike was the rule
first: on a Zen 3 warm at 1..16 MiB the loop copies 1.8x rep movsb's GB/s and cold rep 1.8x the
loop's, that rule took rep, and the machine's memcpy trace runs 1.43x longer with it.)

A class is the machines of one microarchitecture:
  its configuration is the one whose mixed trace is the least behind each run's best at the
  worst run (what most ran, within 2% of it); the slots are judged in the runs that ran it, the
  others' candidates were measured in another table;
  a slot's candidate is taken where a clean run (noise under 3%) takes it and no run loses with
  it past its noise, of two for one slot the better on the traces; it is work on the code where
  a clean run and half the runs say so; the rest is open, listed with its runs;
  the thresholds are the one setting best by the same order over all its runs together, the
  stores around the caches from a size or from a share of the last cache.
An entry's place in its line (dev/phases.json) is its configuration's copy's, shared by every
class that runs it: taken where a clean run gains more than its noise and none loses more than
its own.

What is taken is taken on each function's own evidence; the row whole is then to be confirmed on
the mixed trace (a clock license one function takes slows the others, which only the mix
shows): in the lab, or by the next outputs.
"""
import argparse
import collections
import json
import lzma
import math
import re
import statistics
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
FLEET = HERE / 'fleet'
sys.path.insert(0, str(HERE))
from strbench import MIX, Run  # noqa: E402

BUILDS = json.loads((FLEET / 'builds.json').read_text()) if (FLEET / 'builds.json').exists() else {}
X = 0.10      # the bound: no cell may lose more
TIE = 0.02    # the least gain that counts, where the run's noise is under it
CLEAN = 0.03  # a clean run: its noise on the traces in question under this
MODES = ('warm', 'cold', 'l3', 'warm_skew')
BUCKETS = ((0, 16, '0-16'), (17, 64, '17-64'), (65, 256, '65-256'), (257, 1024, '257-1K'), (1025, 8192, '2-8K'), (8193, 1 << 30, '32K-1M'))

INTEL = {  # family 6: the core by the model
    'core2': (0x0f, 0x16, 0x17, 0x1d), 'nehalem': (0x1a, 0x1e, 0x1f, 0x2e), 'westmere': (0x25, 0x2c, 0x2f),
    'sandybridge': (0x2a, 0x2d), 'ivybridge': (0x3a, 0x3e), 'haswell': (0x3c, 0x3f, 0x45, 0x46), 'broadwell': (0x3d, 0x47, 0x4f, 0x56),
    'skylake': (0x4e, 0x5e, 0x8e, 0x9e, 0xa5, 0xa6), 'skylake-sp': (0x55,), 'icelake': (0x6a, 0x6c, 0x7d, 0x7e), 'tigerlake': (0x8c, 0x8d),
    'rocketlake': (0xa7,), 'sapphirerapids': (0x8f, 0xcf), 'graniterapids': (0xad, 0xae), 'alderlake': (0x97, 0x9a),
    'raptorlake': (0xb7, 0xba, 0xbf), 'alderlake-n': (0xbe,), 'silvermont': (0x37, 0x4a, 0x4d, 0x5a), 'goldmont': (0x5c, 0x5f, 0x7a),
    'tremont': (0x86, 0x96, 0x9c)}


def uarch(vendor, family, model, brand):
    """The class of a machine: its microarchitecture by cpuid, as a rule of dispatch could tell it."""
    if brand.startswith('VirtualApple'):
        return 'rosetta'
    if vendor == 'GenuineIntel' and family == 6:
        for name, models in INTEL.items():
            if model in models:
                return name
    if vendor == 'AuthenticAMD':
        if family == 0x17:
            return 'zen1' if model < 0x30 else 'zen2'
        if family == 0x19:
            return 'zen4' if 0x10 <= model <= 0x1f or 0x60 <= model <= 0x7f or 0xa0 <= model <= 0xaf else 'zen3'
        if family == 0x1a:
            return 'zen5'
    return 'unknown:%s-%x-%x' % (vendor.lower(), family, model)


def spread(values):
    return max(values) / min(values) - 1 if values and min(values) > 0 else float('nan')


def gm(values):
    values = [v for v in values if v > 0]
    return math.exp(sum(math.log(v) for v in values) / len(values)) if values else float('nan')


def size_name(n):
    return 'never' if n == math.inf else '%dM' % (n >> 20) if n >= 1 << 20 else '%dK' % (n >> 10) if n >= 1024 else str(int(n))


class Unit:
    """One CPU of one run: what ran there and every cell measured on it."""

    def __init__(self, name, run, cpu):
        f = run.facts
        self.name, self.run, self.cpu, self.facts = name + ('-second' if cpu == 'second' else ''), run, cpu, f
        self.vendor, self.family, self.model, self.stepping = run.cpu_id()
        self.brand = f.get('brand', '').strip()
        self.core_type = f.get('core_type.second' if cpu == 'second' else 'core_type', '0x0')
        self.uarch = uarch(self.vendor, self.family, self.model, self.brand)
        self.vm = run.hypervisor()
        self.config = f.get('ours.config', '')
        self.table = {k[10:]: v.split('.')[-1] for k, v in f.items() if k.startswith('ours.slot.')}
        self.params = dict(kv.split('=') for kv in f.get('ours.params', '').split(';') if '=' in kv)
        self.llc = int(f.get('sweeps.llc', 0) or 0)
        self.build = run.build or ''
        self.traces, self.lib = {}, {}   # (prim, trace, kernel) -> (min, med); (trace, table) -> (min, med)
        for r in run.rows[cpu]:
            if r['regime'] != 'trace':
                continue
            v = (float(r['min_ns']), float(r['med_ns']))
            if r['prim'] == 'lib':
                self.lib[(r['scenario'][6:], r['kernel'])] = v
            else:
                self.traces[(r['prim'], r['scenario'][6:], r['kernel'])] = v
        self.thr = collections.defaultdict(dict)     # (prim, scenario, n, align) -> {kernel: ns}
        self.sweeps = collections.defaultdict(dict)  # (prim, mode, n) -> {kernel: ns}
        if cpu == 'main':
            for prim, scen, regime, n, align, k, v in run.matrix:
                if regime == 'thr' and v > 0:
                    self.thr[(prim, scen, n, align)][k] = v
            for prim, mode, n, k, v in run.sweeps:
                if v > 0:
                    self.sweeps[(prim, mode, n)][k] = v
        self.base = 'ours/%s.t' % self.config
        build = BUILDS.get(self.build, {})
        self.commit, self.stale = build.get('commit', '?'), set(build.get('changed', []))
        self.noise = self.trace_noise()
        self.cell_noise = self.same_code_noise()

    def trace_noise(self):
        """{trace: the spread of the same code on it}: by minima or by medians, the wider"""
        called = {'strcat': {'strcat', 'strlen', 'strcpy'}, 'strnlen': {'strnlen', 'memchr'}}
        out = {}
        for prim in MIX:
            same = [v for (t, k), v in self.lib.items() if t == prim and k.startswith('hybg/') and k[5:] not in called.get(prim, {prim})]
            if len(same) >= 6:
                out[prim] = max(spread([v[0] for v in same]), spread([v[1] for v in same]))
        return out

    def same_code_noise(self):
        """The spread of the matrix's and the sweeps' cells between tables that run the same code there: its 90th percentile."""
        far = []
        for (prim, scen, n, align), ks in list(self.thr.items()) + [((p, m, n, ''), ks) for (p, m, n), ks in self.sweeps.items()]:
            b = ks.get(self.base)
            if not b:
                continue
            for k, v in ks.items():
                slot = k[len(self.base) + 1:].split('=')[0] if k.startswith(self.base + '+') and k.count('+') == 1 else ''
                if slot in ('copy_large', 'fill_large') and n >= 8192 or slot in ('copy_huge', 'fill_huge') and n < 4096:
                    far.append(abs(v / b - 1))
        far.sort()
        return far[int(len(far) * 0.9)] if len(far) >= 10 else float('nan')

    def describe(self):
        vm = ', under %s' % self.vm if self.vm else ''
        core = {'0x20': ', an E core', '0x40': ', a P core'}.get(self.core_type, '')
        return '%s (%s %#x/%#x%s%s)' % (self.brand, self.vendor, self.family, self.model, core, vm)


def load(only=None):
    units = []
    for path in sorted(FLEET.glob('*.txt.xz')):
        name = path.name.split('.')[0]
        if only and name not in only:
            continue
        run = Run(path)
        units += [Unit(name, run, cpu) for cpu in ('main', 'second') if run.rows[cpu]]
    return units


# ------------------------------------------------------------------ the slots

THRESHOLD_SLOTS = ('copy_huge', 'fill_huge')  # what they hold is chosen with the thresholds, by the sweeps


def family_of(fn):
    return fn[:-4] if fn.endswith('_jcc') else fn


def judge(u, cand, base):
    """A candidate table against the base one on every cell both have: the rule's verdict and its evidence. The matrix's
    cells of one function and size are one group (their geometric mean over the scenarios and alignments), a trace
    outside the mix a group of its own."""
    tr, groups = {}, collections.defaultdict(list)
    for (prim, trace, k), v in u.traces.items():
        if k == cand and (prim, trace, base) in u.traces:
            b = u.traces[(prim, trace, base)]
            if trace == prim:
                tr[trace] = (v[0] / b[0], v[1] / b[1])
            else:
                groups['trace %s' % trace].append(max(v[0] / b[0], v[1] / b[1]))
    slot = cand[len(base) + 1:].split('=')[0] if cand.startswith(base + '+') else ''
    for (prim, scen, n, align), ks in u.thr.items():
        if cand in ks and base in ks and not (slot in ('copy_large', 'fill_large') and n >= 4096):  # past it the same code: the noise's measure
            groups['%s %s' % (prim, size_name(n))].append(ks[cand] / ks[base])
    if not tr and not groups:
        return None
    cells = sorted((gm(v), where) for where, v in groups.items())
    total = sum(MIX[p] for p in tr)
    by_min = sum(MIX[p] * r[0] for p, r in tr.items()) / total if tr else 1.0
    by_med = sum(MIX[p] * r[1] for p, r in tr.items()) / total if tr else 1.0
    known = [u.noise[p] for p in tr if p in u.noise]
    noise = max(known) if known else float('nan')
    need = max(TIE, noise) if known else math.inf  # no measure of the noise: no trace decides
    worst, best = (cells[-1], cells[0]) if cells else ((1.0, '-'), (1.0, '-'))
    cnoise = 0 if math.isnan(u.cell_noise) else u.cell_noise
    gains = max(by_min, by_med) <= 1 - need
    loses = min(by_min, by_med) >= 1 + need
    bounded = worst[0] <= 1 + X
    broken = worst[0] > 1 + X + cnoise
    cell_win = best[0] <= 1 - max(X, cnoise)
    if bounded and (gains or cell_win and max(by_min, by_med) <= 1 + TIE):
        verdict = 'take'
    elif (gains or cell_win) and (broken or loses):
        verdict = 'work'  # better somewhere and worse elsewhere, both past the noise: neither is the whole answer
    else:
        verdict = 'keep'
    return {'verdict': verdict, 'trace_min': by_min, 'trace_med': by_med, 'noise': noise, 'worst': worst, 'best': best, 'cells': len(cells),
            'mean': gm([c[0] for c in cells]) if cells else 1.0, 'gains': gains, 'loses': loses, 'bounded': bounded, 'broken': broken,
            'stale': sorted(u.stale & {family_of(cand.split('=')[-1])})}


def slots(u):
    """{(slot, fn): verdict} for every other implementation of every slot of the table that ran"""
    out = {}
    names = {k for (_, _, k) in u.traces} | {k for ks in u.thr.values() for k in ks}
    pad = '_jcc' if u.config == 'evex' else ''
    for k in sorted(names):
        if not k.startswith(u.base + '+') or k.count('+') != 1:
            continue
        slot, fn = k[len(u.base) + 1:].split('=', 1)
        if slot in THRESHOLD_SLOTS or family_of(fn) == family_of(u.table.get(slot, '')):
            continue  # the same code with the other padding is the noise's measure, not a choice
        if fn != family_of(fn) + pad and u.base + '+%s=%s' % (slot, family_of(fn) + pad) in names:
            continue  # its twin with this configuration's padding is measured too
        j = judge(u, k, u.base)
        if j:
            j['stale'] = sorted(set(j['stale']) | (u.stale & {family_of(u.table.get(slot, ''))}))
            out[(slot, family_of(fn))] = j
    return out


def whole(u):
    """{configuration: (its mixed trace to what ran, by minima, by medians)}, and the mixed trace's noise: its two passes"""
    ran = u.lib.get(('mixed', 'ours/' + u.config))
    if not ran:
        return {}, float('nan')
    out = {k[5:] if k.startswith('ours/') else 'glibc': (v[0] / ran[0], v[1] / ran[1]) for (t, k), v in u.lib.items()
           if t == 'mixed' and (k.startswith('ours/') or k == 'glibc/dispatch') and k != 'ours/' + u.config}
    again = {r['kernel']: float(r['min_ns']) for r in u.run.tuned.get(u.cpu, ['', [], []])[2] if r['scenario'] == 'trace:mixed'}
    twice = [abs(again[k] / u.lib[('mixed', k)][0] - 1) for k in ('ours/' + u.config, 'glibc/dispatch') if k in again and ('mixed', k) in u.lib]
    return out, max(twice) if twice else float('nan')


# ------------------------------------------------------------- the thresholds

NT_FROM = 1 << 20  # the stores around the caches are measured from here on
COPY = {'loop': ['copy_huge=copy_huge_avx2+rep=never+nt=never'], 'rep': ['copy_huge=copy_huge_avx2+rep=4k+nt=never'],
        'nt': ['copy_huge=copy_huge_avx2+rep=never+nt=1m'], 'loop64': ['copy_huge=copy_huge_evex512+rep=never'], 'loop16': ['copy_huge=copy_huge_sse2']}
FILL = {'loop16': ['fill_huge=fill_huge_sse2'], 'rep': ['fill_huge=fill_huge_avx2+nt=never', 'fill_huge=fill_huge_rep'], 'nt': ['fill_huge=fill_huge_avx2+nt=1m']}
# a kernel: its loop, whether it has rep, whether it has the stores around the caches
KERNELS = {'memcpy': {'copy_huge_avx2': ('loop', 1, 1), 'copy_huge_evex512': ('loop64', 1, 0), 'copy_huge_sse2': ('loop16', 0, 0)},
           'memset': {'fill_huge_avx2': ('loop16', 1, 1), 'fill_huge_sse2': ('loop16', 0, 0)}}


class Sweep:
    """A run's large copies or fills: the time of each method (a loop, rep, the stores around the caches) in each cell."""

    def __init__(self, u, prim):
        self.u, self.prim = u, prim
        self.sizes = sorted({n for (p, m, n) in u.sweeps if p == prim})
        self.modes = [m for m in MODES if any((prim, m, n) in u.sweeps for n in self.sizes)]
        self.cells = [(m, n) for m in self.modes for n in self.sizes]
        self.methods = {}
        for method, names in (COPY if prim == 'memcpy' else FILL).items():
            for name in names:
                c = self.curve(u.base + '+' + name)
                if c and method not in self.methods:
                    self.methods[method] = c
        if 'loop16' not in self.methods and u.table.get(THRESHOLD_SLOTS[prim == 'memset'], '').endswith('_sse2'):
            self.methods['loop16'] = self.curve(u.base)  # what ran is that loop
        self.methods = {k: v for k, v in self.methods.items() if v}
        self.best = {c: min(v[c] for k, v in self.methods.items() if k != 'nt' or c[1] >= NT_FROM) for c in self.cells} if self.methods else {}
        self.ok = 'rep' in self.methods and len(self.methods) > 1

    def curve(self, name):
        c = {(m, n): self.u.sweeps[(self.prim, m, n)][name] for m, n in self.cells if name in self.u.sweeps.get((self.prim, m, n), {})}
        return c if c and len(c) == len(self.cells) else None

    def kernels(self):
        return [k for k, (loop, rep, nt) in KERNELS[self.prim].items() if loop in self.methods]

    def regrets(self, kernel, a, nt, skew):
        """[(regret, mode, size)] of the cells a threshold A governs: the skewed ones or the others"""
        loop, has_rep, has_nt = KERNELS[self.prim][kernel]
        nt = nt[1] * self.u.llc if isinstance(nt, tuple) else nt
        out = []
        for m, n in self.cells:
            if (m == 'warm_skew') != skew:
                continue
            method = 'nt' if has_nt and 'nt' in self.methods and n >= max(nt, NT_FROM) else 'rep' if has_rep and n >= a else loop
            out.append((self.methods[method][(m, n)] / self.best[(m, n)], m, n))
        return out

    def ran(self):
        r = [(self.u.sweeps[(self.prim, m, n)][self.u.base] / self.best[(m, n)], m, n) for m, n in self.cells if self.u.base in self.u.sweeps[(self.prim, m, n)]]
        return summary(r) if r else None


def summary(regrets):
    """Of a setting's regrets on a run: the worst where the lines stay in the caches (the workload's large blocks: its
    pools are of the caches' size), the worst cold, the mean"""
    here = [r for r in regrets if r[1] != 'cold'] or [(1.0, '-', 0)]
    cold = [r for r in regrets if r[1] == 'cold'] or [(1.0, '-', 0)]
    w, c = max(here), max(cold)
    return {'worst': w[0], 'where': '%s %s' % (w[1], size_name(w[2])), 'cold': c[0], 'cold_where': size_name(c[2]), 'mean': gm([r[0] for r in regrets])}


def rank(per):
    """A setting's place among the others, by the runs' summaries: past the bound where the lines stay in the caches as
    little as can be (no excess within it: all such are equal there), then the least worst cold, then the least mean."""
    over = max(v['worst'] for v in per) - 1 - X
    return (max(0, math.ceil(over / TIE)), round(max(v['cold'] for v in per) / TIE), round(gm([v['mean'] for v in per]) / 0.005))


def setting(sweeps):
    """The one setting for these runs' copies or fills, the best by rank(); of equals the one with the latest thresholds.
    The stores around the caches from a size or from a share of the last cache."""
    sweeps = [s for s in sweeps if s.ok]
    if not sweeps:
        return None
    prim = sweeps[0].prim
    grid = sorted({n for s in sweeps for n in s.sizes}) + [math.inf]
    found = None
    for kernel in KERNELS[prim]:
        if not all(kernel in s.kernels() for s in sweeps):
            continue
        loop, has_rep, has_nt = KERNELS[prim][kernel]
        nts = [math.inf]
        if has_nt and all('nt' in s.methods for s in sweeps):
            nts += [n for n in reversed(grid) if NT_FROM <= n < math.inf]  # of equals the latest: the first found
            nts += [('llc', f) for f in (2.0, 1.0, 0.75, 0.5, 0.25, 0.125)] if all(s.u.llc for s in sweeps) else []
        for nt in nts:
            picked = []
            for skew in (False, True):
                if skew and not any('warm_skew' in s.modes for s in sweeps):
                    picked.append(None)
                    continue
                options = []
                for i, a in enumerate(grid if has_rep else [math.inf]):
                    per = [summary(r) for r in (s.regrets(kernel, a, nt, skew) for s in sweeps) if r]
                    options.append((rank(per), -i, a))  # of equals the latest
                picked.append(min(options)[2])
            a, a_skew = picked[0], picked[1] if picked[1] is not None else picked[0]
            per = {s.u.name: summary(s.regrets(kernel, a, nt, False) + s.regrets(kernel, a_skew, nt, True)) for s in sweeps}
            key = rank(list(per.values())) + (nt != math.inf, kernel != list(KERNELS[prim])[0])
            if found is None or key < found[0]:
                found = (key, {'kernel': kernel, 'rep': a, 'rep_skew': a_skew if 'warm_skew' in sweeps[0].modes else None, 'nt': nt, 'runs': per})
    return found[1] if found else None


# ------------------------------------------------------------------ the places

def places(u):
    """{prim: {place: (ratio to the shipped one by minima, by medians)}}: an entry's other places in its line, on its trace"""
    out = {}
    for prim in MIX:
        shipped = u.traces.get((prim, prim, 'ours/' + u.config))
        alts = {k.split('/')[1]: v for (p, t, k), v in u.traces.items() if p == prim and t == prim and k.startswith('alt/') and k.endswith('/' + u.config)}
        if shipped and alts and prim in u.noise:
            out[prim] = {place: (v[0] / shipped[0], v[1] / shipped[1]) for place, v in alts.items()}
    return out


# ------------------------------------------------------------------ the gaps

def bucket(n):
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def align_class(align):
    return 'page end' if align.startswith('pe') else 'aligned' if align.split(':')[0] == '0' else 'offset'


def gaps(u):
    """{(prim, bucket, alignment): (regret, who)}: what ran against the best of the others measured on the machine, one
    implementation over the whole bucket (the best of each cell is no one function)"""
    mine = 'ours/' + u.config
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for (prim, scen, n, align), ks in u.thr.items():
        if mine in ks:
            for k, v in ks.items():
                if not k.startswith(('ours/', 'alt/', 'kl/')):
                    groups[(prim, bucket(n), align_class(align))][k].append(ks[mine] / v)
    out = {}
    for key, by in groups.items():
        full = max(len(v) for v in by.values())
        who, r = max(((k, gm(v)) for k, v in by.items() if len(v) == full), key=lambda kv: kv[1])
        out[key] = (r, who.split('/')[-1])
    return out


# ------------------------------------------------------------------ the commands

def cmd_add(args):
    FLEET.mkdir(exist_ok=True)
    have = {p.name.split('.')[1]: p for p in FLEET.glob('*.txt.xz')}
    bad = 0
    for path in args.files:
        run = Run(path)
        problem = run.check()
        data = Path(path).read_bytes()
        data = lzma.decompress(data) if str(path).endswith('.xz') else data
        crc = run.end[2] if run.end and not problem else '%08x' % zlib.crc32(data)
        if crc in have:
            print('%s: already here, %s' % (path, have[crc].name))
            continue
        if not run.facts.get('brand') or not run.rows['main']:
            print('%s: not an output of strbench (no brand, no rows): left out' % path, file=sys.stderr)
            bad += 1
            continue
        name = re.sub(r'[^a-z0-9-]+', '-', (args.name or run.name()).lower()).strip('-')
        out = FLEET / ('%s.%s.txt.xz' % (name, crc))
        out.write_bytes(lzma.compress(data, preset=9))
        have[crc] = out
        print('%s -> %s (%s)' % (path, out.relative_to(ROOT), problem or 'whole'))
    return 1 if bad else 0


def cmd_list(args):
    print('%-34s %-15s %-8s %-8s %7s %7s  %s' % ('run', 'class', 'ran', 'commit', 'traces', 'cells', 'machine'))
    for u in load():
        t = statistics.median(u.noise.values()) if u.noise else float('nan')
        print('%-34s %-15s %-8s %-8s %6.1f%% %6.1f%%  %s' % (u.name, u.uarch, u.config, u.commit, 100 * t, 100 * u.cell_noise, u.describe()))
    return 0


def pct(x):
    return '?' if x != x else '%.1f%%' % (100 * x)


def fmt_verdict(j):
    return '%-8s traces %.3f/%.3f (noise %s), %d cells: worst %.2f at %s, best %.2f at %s%s' % (
        j['verdict'], j['trace_min'], j['trace_med'], pct(j['noise']), j['cells'], j['worst'][0], j['worst'][1], j['best'][0], j['best'][1],
        '; STALE: %s changed since' % ', '.join(j['stale']) if j['stale'] else '')


def fmt_setting(t):
    nt = t['nt']
    return '%srep from %s%s, around the caches from %s' % (
        t['kernel'] + ': ' if t['kernel'].startswith('copy') else '', size_name(t['rep']),
        '' if t['rep_skew'] is None else ' (the objects at different offsets: %s)' % size_name(t['rep_skew']),
        '%g of the last cache' % nt[1] if isinstance(nt, tuple) else size_name(nt))


def from_name(v):
    return v if v == 'never' else size_name(v)


def fmt_regret(v):
    return 'in the caches worst %.2f at %s, cold worst %.2f at %s, mean %.3f' % (v['worst'], v['where'], v['cold'], v['cold_where'], v['mean'])


def class_slots(us, solved):
    """A class's slot choices: taken, work on the code, open; each [(config, slot, fn, {run: verdict})]"""
    choices = collections.defaultdict(dict)
    for u in us:
        for (slot, fn), j in solved[u.name]['slots'].items():
            choices[(u.config, slot, fn)][u.name] = j
    taken, work, open_ = {}, [], []
    for key, by in sorted(choices.items()):
        clean = {n for n, j in by.items() if j['noise'] <= CLEAN or j['noise'] != j['noise']}
        takers = {n for n, j in by.items() if j['verdict'] == 'take'}
        against = {n for n, j in by.items() if j['loses'] or j['broken']}
        workers = {n for n, j in by.items() if j['verdict'] == 'work'}
        if takers & clean and not against:
            taken.setdefault(key[:2], []).append(key + (by,))
        elif workers & clean and len(workers) * 2 >= len(by):
            work.append(key + (by,))
        elif takers or workers:
            open_.append(key + (by,))
    best = []
    for (cfg, slot), cands in taken.items():  # one implementation a slot: the best on the traces, then over the cells
        cands.sort(key=lambda c: (round(statistics.mean(max(j['trace_min'], j['trace_med']) for j in c[3].values()) / 0.01),
                                  statistics.mean(j['mean'] for j in c[3].values())))
        best.append(cands[0])
        open_ += cands[1:]
    return best, work, open_


def class_base(us):
    """The configuration for a class: the one whose mixed trace is the least behind each run's best, at the worst run;
    within TIE of it, what most runs ran."""
    times = []
    for u in us:
        t = {k[5:]: v[0] for (trace, k), v in u.lib.items() if trace == 'mixed' and k.startswith('ours/') and '.' not in k and '-' not in k}
        if t:
            times.append({c: v / min(t.values()) for c, v in t.items()})
    ran = collections.Counter(u.config for u in us).most_common(1)[0][0]
    shared = set.intersection(*(set(t) for t in times)) if times else set()
    if not shared:
        return ran, {}
    score = {c: max(t[c] for t in times) for c in shared}
    best = min(score, key=score.get)
    return (ran if ran in score and score[ran] <= score[best] + TIE else best), score


def cmd_solve(args):
    units = load(args.only)
    lines = []
    say = lines.append
    classes = collections.defaultdict(list)
    solved = {}
    for u in units:
        classes[u.uarch].append(u)
        solved[u.name] = {'slots': slots(u), 'whole': whole(u), 'places': places(u), 'gaps': gaps(u),
                          'copies': Sweep(u, 'memcpy') if u.sweeps else None, 'fills': Sweep(u, 'memset') if u.sweeps else None}
    data = {'bound': X, 'tie': TIE, 'clean': CLEAN, 'classes': {}}
    body = []
    say_b = body.append
    for cls in sorted(classes):
        us = classes[cls]
        row = data['classes'][cls] = {'runs': {u.name: {'machine': u.describe(), 'ran': u.config, 'commit': u.commit, 'noise': u.noise,
                                                        'cell_noise': None if u.cell_noise != u.cell_noise else u.cell_noise} for u in us}}
        say_b('')
        say_b('=' * 110)
        say_b('%s: %d run%s' % (cls, len(us), '' if len(us) == 1 else 's'))
        for u in us:
            t = statistics.median(u.noise.values()) if u.noise else float('nan')
            say_b('   %-32s %s; ran %s; noise: traces %s, cells %s' % (u.name, u.describe(), u.config, pct(t), pct(u.cell_noise)))
        say_b('   -- the configurations whole on the mixed trace, to what ran (by minima/by medians; its noise: the two passes)')
        for u in us:
            w, n = solved[u.name]['whole']
            say_b('      %-32s %s  (noise %s)' % (u.name, '  '.join('%s %.3f/%.3f' % (k, v[0], v[1]) for k, v in sorted(w.items())), pct(n)))
        base, scores = class_base(us)
        row['base'] = base
        say_b('   -- the class\'s configuration by the mixed trace: %s (the worst run\'s time over its best configuration\'s: %s)' % (
            base, ', '.join('%s %.3f' % kv for kv in sorted(scores.items(), key=lambda kv: kv[1]))))
        elsewhere = [u.name for u in us if u.config != base]
        if elsewhere:
            say_b('      measured in another table, their slots not judged: %s' % ', '.join(elsewhere))
        taken, work, open_ = class_slots([u for u in us if u.config == base], solved)
        row['slots'] = {'taken': [k[:3] for k in taken], 'work': [k[:3] for k in work], 'open': [k[:3] for k in open_]}
        for title, group in (('the slots: taken', taken),
                             ('the slots: work on the code (better on the traces or at some sizes, worse at others, both past the noise)', work),
                             ('the slots: open (taken by no clean run, or the runs disagree)', open_)):
            if group:
                say_b('   -- %s' % title)
            for cfg, slot, fn, by in group:
                say_b('      in %s: %s = %s' % (cfg, slot, fn))
                for n, j in sorted(by.items()):
                    say_b('         %-30s %s' % (n, fmt_verdict(j)))
        if not taken and not work and not open_:
            say_b('   -- the slots: what ran stays, no candidate passes')
        for what in ('copies', 'fills'):
            sweeps = [solved[u.name][what] for u in us if solved[u.name][what] and solved[u.name][what].ok]
            if not sweeps:
                continue
            both = setting(sweeps)
            row[what] = None
            if not both:
                continue
            row[what] = {k: (list(v) if isinstance(v, tuple) else 'never' if v == math.inf else v) for k, v in both.items() if k != 'runs'}
            say_b('   -- the %s by the sweeps (%s): %s' % (what, ', '.join(sweeps[0].modes), fmt_setting(both)))
            if what == 'fills':
                say_b("      (below rep the loop is fill_huge_sse2's, 16 bytes a step: fill_large's own past 4 KiB is not in these outputs)")
            for s in sweeps:
                own, ran, here = setting([s]), s.ran(), both['runs'][s.u.name]
                say_b('      %-30s with it: %s' % (s.u.name, fmt_regret(here)))
                if len(sweeps) > 1:
                    say_b('      %-30s its own: %s: %s' % ('', fmt_setting(own), fmt_regret(own['runs'][s.u.name])))
                if ran:
                    mine = ';'.join('%s=%s' % (k, 'never' if int(v) >= 1 << 62 else size_name(int(v))) for k, v in sorted(s.u.params.items())
                                    if k.startswith(('copy_', 'fill_')[what == 'fills']))
                    say_b('      %-30s what ran (%s): %s' % ('', mine, fmt_regret(ran)))
        table = collections.defaultdict(list)
        for u in us:
            for (prim, b, a), (r, who) in solved[u.name]['gaps'].items():
                table[(prim, b, a)].append((r, who))
        if table:
            say_b('   -- what ran over the best other implementation measured there (one size again and again, the lines in the caches;')
            say_b('      the median of the runs; aligned and offset the worse of the two, then the same at a page end where it is 1.5x that)')
            say_b('      %-8s' % '' + ''.join('%-24s' % b[2] for b in BUCKETS))
            row['gaps'] = {}
            for prim in MIX:
                cells, edge = [], []
                for lo, hi, b in BUCKETS:
                    plain = [statistics.median(r for r, _ in table[(prim, b, a)]) for a in ('aligned', 'offset') if table.get((prim, b, a))]
                    if not plain:
                        cells.append('-')
                        continue
                    r = max(plain)
                    who = collections.Counter(w for a in ('aligned', 'offset') for _, w in table.get((prim, b, a), [])).most_common(1)[0][0]
                    cells.append('%.2f %s' % (r, who.replace('__', '')[:17] if r > 1 + X else ''))
                    row['gaps']['%s %s' % (prim, b)] = round(r, 3)
                    pe = statistics.median(x for x, _ in table[(prim, b, 'page end')]) if table.get((prim, b, 'page end')) else 0
                    if pe >= 1.5 * r:
                        edge.append('%s %.2f' % (b, pe))
                        row['gaps']['%s %s page end' % (prim, b)] = round(pe, 3)
                say_b('      %-8s' % prim + ''.join('%-24s' % c for c in cells) + ('   PAGE END: ' + ', '.join(edge) if edge else ''))
    # the places: an entry's copy is a configuration's, shared by the classes that run it
    say_b('')
    say_b('=' * 110)
    say_b("The entries' places in their lines (a configuration's copies are every class's that runs it): to the shipped place's time on")
    say_b("the entry's trace, the weaker of minima and medians; taken where a clean run gains more than its noise and none loses more than its own")
    tree = json.loads((ROOT / 'dev/phases.json').read_text())
    data['places'] = {}
    by_cfg = collections.defaultdict(lambda: collections.defaultdict(dict))
    for u in units:
        for prim, alts in solved[u.name]['places'].items():
            by_cfg[u.config][(prim, family_of(u.table.get(prim, prim)))][u.name] = (alts, u.noise[prim])
    for cfg in sorted(by_cfg):
        for (prim, fn), by in sorted(by_cfg[cfg].items()):
            options = sorted({p for alts, _ in by.values() for p in alts}, key=lambda p: int(p[1:]))
            gainers = {p: [n for n, (alts, noise) in by.items() if p in alts and noise <= CLEAN and max(alts[p]) <= 1 - max(TIE, noise)] for p in options}
            losers = {p: [n for n, (alts, noise) in by.items() if p in alts and min(alts[p]) >= 1 + max(TIE, noise)] for p in options}
            free = [p for p in options if gainers[p] and not losers[p]]
            now = tree.get('%s.%s' % (cfg, fn), 0)
            # the most clean runs gaining; the tree's own place where it is as good; then the best mean over the clean runs
            place = max(free, key=lambda p: (len(gainers[p]), p == 'p%d' % now,
                                             -gm([max(alts[p]) for alts, noise in by.values() if p in alts and noise <= CLEAN]))) if free else None
            if any(gainers.values()):
                say_b('   %s.%s: %s; the tree has %d' % (cfg, fn, '%s (gains on %d of %d runs, loses on none)' % (place, len(gainers[place]), len(by)) if place else
                                                    'none: ' + '; '.join('%s gains on %s, loses on %s' % (p, ', '.join(gainers[p]), ', '.join(losers[p]))
                                                                         for p in options if gainers[p]), now))
                for n, (alts, noise) in sorted(by.items()):
                    say_b('      %-32s %s  (noise %s)' % (n, '  '.join('%s %.3f' % (p, max(alts[p])) for p in options if p in alts), pct(noise)))
            if place:
                data['places']['%s.%s' % (cfg, fn)] = int(place[1:])
    counts = collections.Counter()
    for cls, row in data['classes'].items():
        for k in ('taken', 'work', 'open'):
            counts[k] += len(row['slots'][k])
    say('The fleet by one rule: bound %d%%, the least gain %d%%, a clean run under %d%% (dev/lab/fleet.py)' % (100 * X, 100 * TIE, 100 * CLEAN))
    say('%d runs of %d classes; the slots: %d taken, %d work on the code, %d open' % (len(units), len(classes), counts['taken'], counts['work'], counts['open']))
    for cls in sorted(classes):
        row = data['classes'][cls]
        bits = [row['base']] + ['%s=%s' % (s, f) for _, s, f in row['slots']['taken']]
        for what in ('copies', 'fills'):
            if row.get(what):
                t = row[what]
                bits.append('%s:%s rep %s%s nt %s' % (what, ' ' + t['kernel'] if what == 'copies' else '', from_name(t['rep']),
                                                      '/%s' % from_name(t['rep_skew']) if t['rep_skew'] is not None else '',
                                                      '%gxLLC' % t['nt'][1] if isinstance(t['nt'], list) else from_name(t['nt'])))
        say('   %-16s %s' % (cls, '; '.join(bits) or '-'))
    text = '\n'.join(lines + body) + '\n'
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / 'report.txt').write_text(text)
        (out / 'rows.json').write_text(json.dumps(data, indent=1) + '\n')
        print('%s, %s' % (out / 'report.txt', out / 'rows.json'))
    else:
        sys.stdout.write(text)
    return 0


def cmd_show(args):
    u = next((u for u in load([args.name.replace('-second', '')]) if u.name == args.name), None)
    if not u:
        print('no run %s' % args.name, file=sys.stderr)
        return 1
    print('%s: %s; ran %s' % (u.name, u.describe(), u.config))
    cands = sorted({k for (p, s, n, a), ks in u.thr.items() if p == args.prim for k in ks
                    if k == u.base or k.startswith(u.base + '+') and (not args.slot or k.startswith(u.base + '+' + args.slot + '='))})
    for (prim, trace, k), v in sorted(u.traces.items()):
        if prim == args.prim and k in cands:
            b = u.traces.get((prim, trace, u.base), v)
            print('   trace %-13s %-52s %8.2f %8.2f ns   %.3f %.3f' % (trace, k[5:], v[0], v[1], v[0] / b[0], v[1] / b[1]))
    for (prim, scen, n, align), ks in sorted(u.thr.items(), key=lambda kv: (kv[0][1], kv[0][3], kv[0][2])):
        if prim == args.prim and any(k in ks for k in cands if k != u.base) and u.base in ks:
            row = '  '.join('%s %.2f' % (k[len(u.base) + 1:], ks[k] / ks[u.base]) for k in cands if k in ks and k != u.base)
            print('   %-12s %-6s %8s  %s' % (scen, align, size_name(n), row))
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='what', required=True)
    a = sub.add_parser('add')
    a.add_argument('files', nargs='+')
    a.add_argument('--name')
    sub.add_parser('list')
    s = sub.add_parser('solve')
    s.add_argument('--out')
    s.add_argument('--only', nargs='*')
    w = sub.add_parser('show')
    w.add_argument('name')
    w.add_argument('prim')
    w.add_argument('slot', nargs='?')
    args = ap.parse_args()
    return {'add': cmd_add, 'list': cmd_list, 'solve': cmd_solve, 'show': cmd_show}[args.what](args)


if __name__ == '__main__':
    sys.exit(main())
