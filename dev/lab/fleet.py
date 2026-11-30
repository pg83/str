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
implementation (ours/CONFIG.t+SLOT=FN against ours/CONFIG.t, or against ours/CONFIG where kbench
names no table apart: a JCC configuration's copies are the table's kernels), or the thresholds
otherwise.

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

A class is the machines of one microarchitecture. Only a run that tells a difference from its
own noise decides for it: a gain is solid on a clean run (noise under 3%) or where it is twice
the noise.
  Its configuration is what most of its runs ran, unless another's functions' traces, weighted
  by the mix, gain solidly on a run and lose past the noise on none; the slots are judged in the
  runs that ran that configuration, the others' candidates were measured in another table.
  A slot's candidate is taken where a run takes it solidly, the clean runs together gain, and no
  run loses with it past its noise; of two for one slot the better on the traces. It is work on
  the code where a clean run and half the runs say so. The rest is open, listed with its runs.
  The thresholds are the one setting best by the same order over its runs together, those whose
  same code spreads less than X (the others cannot tell the bound), the stores around the caches
  from a size or from a share of the last cache. Where it costs a run more than X of its own
  best setting the class is too wide for one, and says so. Beside it each run's best method by
  size, whatever the kernels can express: what no kernel does is work on the code too.
An entry's place in its line (dev/phases.json) is its configuration's copy's, shared by every
class that runs it: taken where a clean run gains more than its noise and none loses more than
its own.

What is taken is taken on each function's own evidence; the row whole is then to be confirmed on
the mixed trace (a clock license one function takes slows the others, which only the mix
shows): in the lab, or by the next outputs.

The tables dispatch.c is compiled with are made from the same cells (dev/rules.py, at every
build), a kind of machine at a time: a kind is the machines with the same facts, str_host_of's
bits, which an output has as ours.host. There no table is the base: every candidate of a slot is
put against the best of them on each run (regrets()), and the one whose loss is the least over
the kind's runs is the slot's (choose()), whatever ran. solve's classes by core stay a report.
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
        # the table that ran, called through the table as its candidates are; kbench names it apart from the configuration's
        # own copies only where the two differ (a JCC configuration's copies are the padded twins the table holds too)
        self.base, self.pre = 'ours/%s.t' % self.config, 'ours/%s.t+' % self.config  # the candidates: PRE + SLOT=FN
        if not any(k == self.base for (_, _, k) in self.traces):
            self.base = 'ours/' + self.config
        build = BUILDS.get(self.build, {})
        self.commit, self.stale = build.get('commit', '?'), set(build.get('changed', []))
        # the candidates on the mixed trace (plan 2): each to the table that ran in its batch, net of the empty stand, by
        # minima and by medians; that table is in every batch twice: the spread of them all is the mix's noise here
        self.mix, same = {}, []
        for batch in run.mixed.get(cpu, []):
            stand, ref = batch.get('noop', (0.0, 0.0)), batch.get('ours/%s.t' % self.config)
            if not ref:
                continue
            for k, v in batch.items():
                r = tuple((v[i] - stand[i]) / (ref[i] - stand[i]) for i in (0, 1))
                if k.startswith('ours/%s.t+' % self.config):
                    self.mix[k] = r
                elif k.startswith('ours/%s.t' % self.config):
                    same.append(tuple(v[i] - stand[i] for i in (0, 1)))
        self.mix_noise = max(spread([v[0] for v in same]), spread([v[1] for v in same])) if len(same) > 1 else float('nan')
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
                slot = k[len(self.pre):].split('=')[0] if k.startswith(self.pre) and k.count('+') == 1 else ''
                if slot in ('copy_large', 'fill_large') and n >= 8192 or slot in ('copy_huge', 'fill_huge') and n < 4096:
                    far.append(abs(v / b - 1))
        far.sort()
        return far[int(len(far) * 0.9)] if len(far) >= 10 else float('nan')

    def describe(self):
        vm = ', under %s' % self.vm if self.vm else ''
        core = {'0x20': ', an E core', '0x40': ', a P core'}.get(self.core_type, '')
        return '%s (%s %#x/%#x%s%s)' % (self.brand, self.vendor, self.family, self.model, core, vm)


def load(only=None):
    """The runs, a Unit a CPU of each. A machine's later outputs (the same name, another CRC) are runs of their own, named
    NAME~2 and so on in the builds' order (builds.json's, then the files'): two builds on one machine are two layouts
    of the code, which is what a second run is asked for."""
    age = {build: i for i, build in enumerate(BUILDS)}
    runs = []
    for path in sorted(FLEET.glob('*.txt.xz')):
        name = path.name.split('.')[0]
        if only and name not in {o.split('~')[0] for o in only}:
            continue
        run = Run(path)
        runs.append((age.get(run.build or '', len(age)), path.name, name, run))
    units, seen = [], collections.Counter()
    for _, _, name, run in sorted(runs, key=lambda r: r[:2]):
        seen[name] += 1
        unique = name if seen[name] == 1 else '%s~%d' % (name, seen[name])
        units += [Unit(unique, run, cpu) for cpu in ('main', 'second') if run.rows[cpu]]
    return sorted(units, key=lambda u: u.name)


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
    slot = cand.split('+', 1)[1].split('=')[0] if '+' in cand else ''
    for (prim, scen, n, align), ks in u.thr.items():
        if cand in ks and base in ks and not (slot in ('copy_large', 'fill_large') and n >= 4096):  # past it the same code: the noise's measure
            groups['%s %s' % (prim, size_name(n))].append(ks[cand] / ks[base])
    if not tr and not groups:
        return None
    cells = sorted((gm(v), where) for where, v in groups.items())
    total = sum(MIX[p] for p in tr)
    by_min = sum(MIX[p] * r[0] for p, r in tr.items()) / total if tr else 1.0
    by_med = sum(MIX[p] * r[1] for p, r in tr.items()) / total if tr else 1.0
    known = [p for p in tr if p in u.noise]
    noise = sum(MIX[p] * u.noise[p] for p in known) / sum(MIX[p] for p in known) if known else float('nan')  # weighted as the traces are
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
        if not k.startswith(u.pre) or k.count('+') != 1:
            continue
        slot, fn = k[len(u.pre):].split('=', 1)
        if slot in THRESHOLD_SLOTS or family_of(fn) == family_of(u.table.get(slot, '')):
            continue  # the same code with the other padding is the noise's measure, not a choice
        if fn != family_of(fn) + pad and u.pre + '%s=%s' % (slot, family_of(fn) + pad) in names:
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


# ------------------------------------------------------------------ the kinds

SSE42 = 1  # STR_SSE42 of common.h


def facts_of(u):
    """A run's machine as dispatch.c sees it: str_host_of's bits, which the library printed there (ours.host), SSE42
    dropped under Rosetta as str_select drops it (its pcmpistri is translated: not the machine's)."""
    host = int(u.facts.get('ours.host', '0'), 16)
    return host & ~SSE42 if u.brand.startswith('VirtualApple') else host


def candidates(u, slot, able=None):
    """{implementation: its table in the rows} for a slot of a run: what ran there and every other measured, a padded
    configuration's by their padded twins where kbench measured those; none whose code changed since the run's build,
    none outside able."""
    names = {k for (_, _, k) in u.traces} | {k for ks in u.thr.values() for k in ks}
    pad = '_jcc' if any(v.endswith('_jcc') for v in u.table.values()) else ''
    ran = family_of(u.table.get(slot, ''))
    out = {ran: u.base} if ran else {}
    for k in sorted(names):
        if k.startswith(u.pre + slot + '=') and k.count('+') == 1:
            fn = k[len(u.pre):].split('=', 1)[1]
            if family_of(fn) == ran or fn != family_of(fn) + pad and u.pre + '%s=%s' % (slot, family_of(fn) + pad) in names:
                continue  # the same code with the other padding: the noise's measure, not a choice
            out[family_of(fn)] = k
    return {fn: t for fn, t in out.items() if fn not in u.stale and (able is None or fn in able)}


def regrets(u, slot, able=None, skip=()):
    """{implementation: its evidence on a run}, each candidate of a slot against the best of them there, none preferred:
    'trace', how far its traces (the functions through the slot, weighted by the mix) are behind the best candidate's, by
    minima and by medians both, counted where the run tells it from its noise (solid()); 'mix', the same on the mixed
    trace, the workload whole with that one slot the candidate (the outputs of plan 2 have it: what a candidate costs
    the other functions no trace of its own shows); 'cell', how far past the bound
    its worst cell is behind the best candidate's there, a cell being a function at a size of the matrix (its scenarios
    and alignments together), a trace outside the mix, or for copy_huge and fill_huge a size and a mode of the sweeps
    (with the thresholds that ran: builds.json says where those changed since). skip: cells left out, [(run, cell)]."""
    tables = candidates(u, slot, able)
    if len(tables) < 2:
        return {}
    tr = {fn: {p: v for (p, trace, k), v in u.traces.items() if k == t and trace == p} for fn, t in tables.items()}
    prims = sorted(set.intersection(*[set(v) for v in tr.values()]))
    total = sum(MIX[p] for p in prims)
    ref = tr[min(tr)]  # any one of them: the ratios are to the best
    w = {fn: [sum(MIX[p] * v[p][i] / ref[p][i] for p in prims) / total if prims else 1.0 for i in (0, 1)] for fn, v in tr.items()}
    known = [p for p in prims if p in u.noise]
    noise = sum(MIX[p] * u.noise[p] for p in known) / sum(MIX[p] for p in known) if known else float('nan')
    groups = {fn: collections.defaultdict(list) for fn in tables}
    for (prim, scen, n, align), ks in u.thr.items():
        if all(t in ks for t in tables.values()) and not (slot in ('copy_large', 'fill_large') and n >= 4096):  # past it the same code
            for fn, t in tables.items():
                groups[fn]['%s %s' % (prim, size_name(n))].append(ks[t])
    for (prim, mode, n), ks in u.sweeps.items():  # the large copies and fills: where copy_huge and fill_huge act, no other slot
        if slot in THRESHOLD_SLOTS and all(t in ks for t in tables.values()):
            for fn, t in tables.items():
                groups[fn]['%s %s %s' % (prim, mode, size_name(n))].append(ks[t])
    for (prim, trace, k), v in u.traces.items():
        if trace != prim and all((prim, trace, t) in u.traces for t in tables.values()):
            for fn, t in tables.items():
                if t == k:
                    groups[fn]['trace %s' % trace].append(min(v))
    cells = {fn: {g: gm(v) for g, v in gs.items() if (u.name, g) not in skip} for fn, gs in groups.items()}
    cnoise = 0 if math.isnan(u.cell_noise) else u.cell_noise
    mixed = None  # the mixed trace with each candidate, to the table that ran: where the run has every one of them there
    if u.mix and all(t == u.base or t in u.mix for t in tables.values()):
        mixed = {fn: (1.0, 1.0) if t == u.base else u.mix[t] for fn, t in tables.items()}
    out = {}
    for fn in tables:
        t = min(w[fn][i] / min(v[i] for v in w.values()) - 1 for i in (0, 1))
        m = min(mixed[fn][i] / min(v[i] for v in mixed.values()) - 1 for i in (0, 1)) if mixed else 0.0
        behind = max(((ns / min(cells[d][g] for d in tables) - 1, g) for g, ns in cells[fn].items()), default=(0.0, '-'))
        past = 0.0 if cnoise > X else max(0.0, behind[0] - X - cnoise)  # a run whose same code spreads past the bound cannot tell it
        out[fn] = {'trace': t if solid(t, noise) else 0.0, 'seen': t, 'noise': noise, 'cell': past, 'behind': behind[0], 'where': behind[1],
                   'mix': m if solid(m, u.mix_noise) else 0.0, 'mixed': m if mixed else None, 'build': u.build,
                   'times': cells[fn], 'bound': X + cnoise if cnoise <= X else math.inf, 'ran': fn == family_of(u.table.get(slot, ''))}
    return out


def confirmed(losses):
    """The worst of a candidate's losses that is shown twice, {run: (loss, build)} -> loss. A machine counts once, by
    the least of its runs (NAME, NAME~2); its loss is shown twice where its runs are of two builds (two layouts of the
    code: a loss one of them does not show is the layout's), or where another machine loses as much: the second
    largest of the machines' where three or more measured the candidate (one run alone is its binary's layout as
    likely as the machine), the largest of fewer."""
    machines = collections.defaultdict(list)
    for run, (loss, build) in losses.items():
        machines[run.split('~')[0]].append((loss, build))
    least = sorted((min(v)[0] for v in machines.values()), reverse=True)
    twice = max((min(v)[0] for v in machines.values() if len({build for _, build in v}) > 1), default=0.0)
    return max(twice, least[1] if len(least) >= 3 else least[0])


def choose(runs, slot, order, skip=()):
    """A slot's implementation for the machines of one kind, from their runs and nothing else: of the candidates
    (order: every one the kind executes, the widest unit's first) the one whose confirmed loss is the least. A loss is
    counted in the rule's own thresholds, the traces' and the mixed trace's in steps of TIE and a cell's past the bound
    in steps of X (a gain of TIE on the traces is taken at up to X in a cell: the same exchange), a run's loss the
    largest of them. Whole
    steps are compared: less than a step apart the runs do not tell two candidates, and the first of order is taken,
    as where no run measured them. (The one least behind as measured, the noise and the bound not taken off, was
    taken first: it put memcpy_sse2 and memmove_avx2 into Skylake-SP's table and sse2's memcpy, memmove and memset
    into the AVX2 one, each level or ahead on its own trace, and the mixed trace ran 1.070 of the time on a Xeon Gold
    6148 with the clock held, 1.035 free, and 1.015 on two Broadwells, an A/B in both link orders, 2026-11-29: a
    candidate is measured on its function's trace alone, and what it costs the others the outputs do not have.)
    -> (the choice, {candidate: its record}); a record: 'loss' the confirmed one in steps, 'behind' the mean of what
    the runs saw with no noise or bound taken off, 'runs' {run: regrets()'s evidence, 'loss' with it}. A choice that
    still loses a step is one the kind's machines disagree about, or its sizes: a fact dispatch does not have yet, or
    work on the code."""
    able = set(order)
    per = collections.defaultdict(dict)
    for u in runs:
        for fn, r in regrets(u, slot, able, skip).items():
            per[fn][u.name] = dict(r, loss=max(r['trace'] / TIE, r['mix'] / TIE, r['cell'] / X))
    record = {fn: {'loss': confirmed({run: (r['loss'], r['build']) for run, r in rs.items()}), 'runs': rs,
                   'behind': statistics.mean(max(r['seen'] / TIE, (r['mixed'] or 0) / TIE, r['behind'] / X) for r in rs.values())}
              for fn, rs in per.items()}
    if not record:
        return order[0], record
    return min(record, key=lambda fn: (int(record[fn]['loss']), order.index(fn))), record


def claims(pick, record):
    """{(run, cell): the gain} a choice claims: the cells of the runs that ran another implementation of the slot where
    the choice is ahead of it past the bound"""
    out = {}
    for run, mine in record.get(pick, {'runs': {}})['runs'].items():
        ran = next((r['runs'][run] for fn, r in record.items() if fn != pick and run in r['runs'] and r['runs'][run]['ran']), None)
        if ran:
            for cell, ns in mine['times'].items():
                if cell in ran['times'] and ran['times'][cell] / ns - 1 > mine['bound']:
                    out[(run, cell)] = ran['times'][cell] / ns - 1
    return out


def settle(chosen, again):
    """A kind's slots together. Each was chosen on its own evidence, a candidate measured in the table that ran with
    that one slot replaced: where two slots' choices replace what ran and claim the same cell of the same run (a Zen 4's
    strcat of 512 bytes runs 2.3x faster with strlen_tail_avx2, and 1.7x with strcpy_long_avx2: one stall, measured
    twice), nothing measured the two replacements together. The one that claims the most stays; the other is chosen
    again without the cells it shares (again(slot, cells)), and so on down. chosen: {slot: (choice, record, ...)}, in
    place; -> {slot: the cells it was judged without}."""
    left, taken, out = dict(chosen), {}, {}
    while left:
        mine = {slot: claims(c[0], c[1]) for slot, c in left.items()}
        slot = max(left, key=lambda s: sum(mine[s].values()))  # the first of equals: the table's order
        shared = sorted(set(mine[slot]) & set(taken))
        if shared and slot not in out:
            out[slot] = shared
            chosen[slot] = left[slot] = again(slot, shared)
            continue
        taken.update(mine[slot])
        del left[slot]
    return out


# ------------------------------------------------------------- the thresholds

NT_FROM = 1 << 20  # the stores around the caches are measured from here on
# a method's variants by name, the first measured taken (%s: the kernel as it is or its _jcc twin, a JCC configuration's).
# The fills' loop is fill_large's own (the build of c791c49 had no way to it past 4 KiB: there fill_huge_sse2's, 16 bytes a step)
COPY = {'loop': ['copy_huge=copy_huge_avx2%s+rep=never+nt=never'], 'rep': ['copy_huge=copy_huge_avx2%s+rep=4k+nt=never'],
        'nt': ['copy_huge=copy_huge_avx2%s+rep=never+nt=1m'], 'loop64': ['copy_huge=copy_huge_evex512%s+rep=never'], 'loop16': ['copy_huge=copy_huge_sse2']}
FILL = {'loop': ['fill_huge=fill_huge_avx2%s+rep=never', 'fill_huge=fill_huge_sse2'],
        'rep': ['fill_huge=fill_huge_avx2%s+rep=4k+nt=never', 'fill_huge=fill_huge_avx2%s+nt=never', 'fill_huge=fill_huge_rep%s'],
        'nt': ['fill_huge=fill_huge_avx2%s+rep=4k+nt=1m', 'fill_huge=fill_huge_avx2%s+nt=1m']}
# a kernel: its loop, whether it has rep, whether it has the stores around the caches
KERNELS = {'memcpy': {'copy_huge_avx2': ('loop', 1, 1), 'copy_huge_evex512': ('loop64', 1, 0), 'copy_huge_sse2': ('loop16', 0, 0)},
           'memset': {'fill_huge_avx2': ('loop', 1, 1)}}


class Sweep:
    """A run's large copies or fills: the time of each method (a loop, rep, the stores around the caches) in each cell."""

    def __init__(self, u, prim):
        self.u, self.prim = u, prim
        self.sizes = sorted({n for (p, m, n) in u.sweeps if p == prim})
        self.modes = [m for m in MODES if any((prim, m, n) in u.sweeps for n in self.sizes)]
        self.cells = [(m, n) for m in self.modes for n in self.sizes if (prim, m, n) in u.sweeps]  # l3 stops at a quarter of the cache
        self.methods, self.names = {}, {}
        for method, names in (COPY if prim == 'memcpy' else FILL).items():
            for name in (n % pad if '%s' in n else n for n in names for pad in ('', '_jcc')):
                c = self.curve(u.pre + name)
                if c and method not in self.methods:
                    self.methods[method], self.names[method] = c, name
        own = 'loop16' if prim == 'memcpy' else 'loop'
        if own not in self.methods and u.table.get(THRESHOLD_SLOTS[prim == 'memset'], '').endswith('_sse2'):
            self.methods[own], self.names[own] = self.curve(u.base), 'what ran'  # that loop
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

    def envelope(self, mode):
        """'loop64 4K..512K, nt 1M..' for a mode: the best method measured at each size, in runs of sizes"""
        runs = []
        for n in self.sizes:
            if (mode, n) not in self.best:
                continue
            m = min((v[(mode, n)], k) for k, v in self.methods.items() if k != 'nt' or n >= NT_FROM)[1]
            if runs and runs[-1][0] == m:
                runs[-1][2] = n
            else:
                runs.append([m, n, n])
        return ', '.join('%s %s%s' % (m, size_name(a), '' if a == b else '..' + size_name(b)) for m, a, b in runs)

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
                found = (key, {'kernel': kernel, 'rep': a, 'rep_skew': a_skew if any('warm_skew' in s.modes for s in sweeps) else None, 'nt': nt, 'runs': per})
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
        clean = {n for n, j in by.items() if j['noise'] != j['noise'] or j['noise'] <= CLEAN or
                 j['gains'] and solid(1 - max(j['trace_min'], j['trace_med']), j['noise'])}
        takers = {n for n, j in by.items() if j['verdict'] == 'take'}
        against = {n for n, j in by.items() if j['loses'] or j['broken']}
        workers = {n for n, j in by.items() if j['verdict'] == 'work'}
        quiet = [j for j in by.values() if j['noise'] <= CLEAN]  # the runs that could tell: together they gain too
        together = not quiet or any(j['best'][0] <= 1 - X for j in quiet) or statistics.mean(max(j['trace_min'], j['trace_med']) for j in quiet) <= 1 - TIE
        if takers & clean and not against and together:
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


def solid(gain, noise):
    """Is a gain past a run's noise to be believed: on a clean run, or twice past the noise"""
    return noise == noise and gain >= max(TIE, noise) and (noise <= CLEAN or gain >= 2 * noise)


def class_base(us):
    """The configuration for a class, and {configuration: {run: its verdict against what the run ran}} on the functions'
    traces weighted by the mix: what most runs ran, unless another gains solidly on a run of the class, every run has
    it and none loses with it past its noise (of two such the one with more such runs, then the better mean). The
    slots are judged after, in that configuration's table."""
    ran = collections.Counter(u.config for u in us).most_common(1)[0][0]
    by = collections.defaultdict(dict)
    for u in us:
        for c in {k[5:] for (_, _, k) in u.traces if k.startswith('ours/') and '.' not in k and '+' not in k}:
            j = judge(u, 'ours/' + c, 'ours/' + u.config) if c != u.config else None
            by[c][u.name] = (j['trace_min'], j['trace_med'], j['noise']) if j else (1.0, 1.0, 0.0)
    good = {}
    for c, rs in by.items():
        gainers = [n for n, (a, b, noise) in rs.items() if solid(1 - max(a, b), noise)]
        losers = [n for n, (a, b, noise) in rs.items() if min(a, b) >= 1 + max(TIE, noise)]
        if c != ran and len(rs) == len(us) and gainers and not losers:
            good[c] = (len(gainers), -gm([max(a, b) for a, b, _ in rs.values()]))
    return (max(good, key=good.get) if good else ran), by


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
        say_b('   -- the configurations whole on the mixed trace, to what ran (by minima/by medians; the noise: its two passes)')
        for u in us:
            w, n = solved[u.name]['whole']
            say_b('      %-32s %s  (noise %s)' % (u.name, '  '.join('%s %.3f/%.3f' % (k, v[0], v[1]) for k, v in sorted(w.items())), pct(n)))
        base, by = class_base(us)
        row['base'] = base
        say_b("   -- the class's configuration: %s; the functions' traces weighted by the mix, to what each run ran (by minima/by medians, noise)" % base)
        for u in us:
            say_b('      %-32s %s' % (u.name, '  '.join('%s %.3f/%.3f (%s)' % ((c,) + by[c][u.name][:2] + (pct(by[c][u.name][2]),))
                                                    for c in sorted(by) if u.name in by[c] and c != u.config)))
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
            able = [s for s in sweeps if not s.u.cell_noise > X]  # a run whose same code spreads past the bound cannot tell it
            both = setting(able or sweeps)
            row[what] = None
            if not both:
                continue
            for s in sweeps:  # the others under the same setting
                if s.u.name not in both['runs'] and both['kernel'] in s.kernels():
                    both['runs'][s.u.name] = summary(s.regrets(both['kernel'], both['rep'], both['nt'], False) +
                                                     s.regrets(both['kernel'], both['rep_skew'] or both['rep'], both['nt'], True))
            row[what] = {k: (list(v) if isinstance(v, tuple) else 'never' if v == math.inf else v) for k, v in both.items() if k != 'runs'}
            say_b('   -- the %s by the sweeps (%s): %s%s' % (what, ', '.join(m for m in MODES if any(m in s.modes for s in sweeps)), fmt_setting(both),
                                                         '' if able else '; no run of the class tells the bound from its noise: provisional'))
            if able and len(able) < len(sweeps):
                say_b('      decided by %s; too noisy to: %s' % (', '.join(s.u.name for s in able), ', '.join(s.u.name for s in sweeps if s not in able)))
            proxy = [s.u.name for s in sweeps if 'fill_huge_sse2' in s.names.get('loop', '') or s.names.get('loop') == 'what ran']
            if what == 'fills' and proxy:
                say_b("      (the loop is fill_huge_sse2's, 16 bytes a step, not fill_large's own, which these outputs have not: %s)" % ', '.join(proxy))
            wide = []
            for s in sweeps:
                own, ran, here = setting([s]), s.ran(), both['runs'].get(s.u.name)
                say_b('      %-30s with it: %s' % (s.u.name, fmt_regret(here) if here else 'its kernel not measured here'))
                if len(sweeps) > 1:
                    say_b('      %-30s its own: %s: %s' % ('', fmt_setting(own), fmt_regret(own['runs'][s.u.name])))
                    if s in able and here and here['worst'] > own['runs'][s.u.name]['worst'] + X:
                        wide.append(s.u.name)
                say_b('      %-30s the best method of each size: %s' % ('', '; '.join('%s: %s' % (m, s.envelope(m)) for m in s.modes)))
                if ran:
                    mine = ';'.join('%s=%s' % (k, 'never' if int(v) >= 1 << 62 else size_name(int(v))) for k, v in sorted(s.u.params.items())
                                    if k.startswith(('copy_', 'fill_')[what == 'fills']))
                    say_b('      %-30s what ran (%s): %s' % ('', mine, fmt_regret(ran)))
            if wide:
                say_b('      THE CLASS IS TOO WIDE for one setting: %s lose more than %d%% to their own' % (', '.join(wide), 100 * X))
                row[what]['too_wide'] = wide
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
                    if k == u.base or k.startswith(u.pre) and (not args.slot or k.startswith(u.pre + args.slot + '='))})
    for (prim, trace, k), v in sorted(u.traces.items()):
        if prim == args.prim and k in cands:
            b = u.traces.get((prim, trace, u.base), v)
            print('   trace %-13s %-52s %8.2f %8.2f ns   %.3f %.3f' % (trace, k[5:], v[0], v[1], v[0] / b[0], v[1] / b[1]))
    for (prim, scen, n, align), ks in sorted(u.thr.items(), key=lambda kv: (kv[0][1], kv[0][3], kv[0][2])):
        if prim == args.prim and any(k in ks for k in cands if k != u.base) and u.base in ks:
            row = '  '.join('%s %.2f' % (k[len(u.pre):], ks[k] / ks[u.base]) for k in cands if k in ks and k != u.base)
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
