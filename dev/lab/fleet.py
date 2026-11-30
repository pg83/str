#!/usr/bin/env python3
"""The fleet: strbench's outputs, kept in dev/lab/fleet/, and what they decide.

    dev/lab/fleet.py add FILE... [--name NAME]   an output into dev/lab/fleet/: checked, named NAME.CRC.txt.xz, a copy refused
    dev/lab/fleet.py list                        the runs: the machine, its class, the build, the run's own noise
    dev/lab/fleet.py solve [--out DIR]           every run's choices by one rule, the classes', the gaps, what stays open
    dev/lab/fleet.py show NAME PRIM [SLOT]       a run's cells of one function as the rule reads them

An output (dev/lab/strbench.py reads it) is all that is kept: the machine's cpuid and facts,
the table and thresholds that ran, every measurement, the CRC of it all. builds.json beside
them says which commit a build id is (the output has the digests of libstr.a and the lab's
sources only), which implementations changed since (their rows of that build decide nothing;
'changed_at': changed for one scenario alone, as the set scans for a set of one byte, their
other rows standing), and what a name of that build is today where the code was split otherwise
('then': strspn_avx2_zen was strspn_avx2 with its threshold 1 KiB, a constant of the function
then).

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

A threshold the code reads from str_params and the outputs have at several values is a setting
(SETTINGS: scan_tables). A run has it as the table that ran with only the threshold another
(ours/CONFIG.t+scan_tables=N, the plan's version 3: seven values, the text from 64 bytes to 8
KiB), an older one as the two functions its two values were. Its value is the kind's too, made
before the slots (choose_setting()): of the values every machine of the kind measured, the one
that loses least; the implementations that read it are then judged at that value.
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
        self.twice = collections.defaultdict(lambda: collections.defaultdict(list))  # the same -> {kernel: [each time it was taken]}
        self.sweeps = collections.defaultdict(dict)  # (prim, mode, n) -> {kernel: ns}
        if cpu == 'main':
            for prim, scen, regime, n, align, k, v in run.matrix:
                if regime == 'thr' and v > 0:  # a point taken more than once (the plan's version 4 runs the by-size phases twice): the least
                    at = self.thr[(prim, scen, n, align)]
                    at[k] = min(v, at.get(k, v))
                    self.twice[(prim, scen, n, align)][k].append(v)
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
        self.stale_at = build.get('changed_at', {})  # scenario -> the functions changed since for that scenario alone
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
        # the thresholds' grid on the mixed trace (plan 4), read the same way; its batches' own references its noise
        self.mix_settings, same = {}, []
        for batch in getattr(run, 'mixed_settings', {}).get(cpu, []):
            stand, ref = batch.get('noop', (0.0, 0.0)), batch.get('ours/%s.t' % self.config)
            if not ref:
                continue
            for k, v in batch.items():
                if k.startswith('ours/%s.t+' % self.config):
                    self.mix_settings[k] = tuple((v[i] - stand[i]) / (ref[i] - stand[i]) for i in (0, 1))
                elif k.startswith('ours/%s.t' % self.config):
                    same.append(tuple(v[i] - stand[i] for i in (0, 1)))
        self.mix_settings_noise = max(spread([v[0] for v in same]), spread([v[1] for v in same])) if len(same) > 1 else float('nan')
        # the reach (plan 4): the slots a call got to at a point of the by-size phases, the calls a slot took on a trace
        self.reach, self.trace_reach, self.reach_at = getattr(run, 'reach', {}), getattr(run, 'trace_reach', {}), collections.defaultdict(list)
        for key, slots in self.reach.items():
            self.reach_at[(key[0], key[1], key[3])].append((key, slots))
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
    pad = '_jcc' if any(v.endswith('_jcc') for v in u.table.values()) else ''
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

SSE42, AMD = 1, 32  # STR_SSE42 and STR_AMD of common.h


def facts_of(u):
    """A run's machine as dispatch.c sees it: str_host_of's bits, which the library printed there (ours.host), SSE42
    dropped under Rosetta as str_select drops it (its pcmpistri is translated: not the machine's)."""
    host = int(u.facts.get('ours.host', '0'), 16)
    host |= AMD if u.vendor == 'AuthenticAMD' else 0  # a fact since 2026-11-30: the builds before it do not have the bit
    return host & ~SSE42 if u.brand.startswith('VirtualApple') else host


# a threshold of str_params the build makes with the tables (a setting): the implementations that read it
SETTINGS = {'scan_tables': ('strspn_avx2', 'strcspn_avx2')}
NEVER = 2 ** 64 - 1  # SIZE_MAX: a method from this size on is never


def ident(u, fn):
    """An implementation as a run's candidate: FN, or FN+SETTING=VALUE for one that reads a setting, the value it ran
    with there (ours.params). A build whose code had that value as a constant of the function, two functions for two
    values, says in builds.json what each was ('then': its name -> today's candidate)."""
    then = BUILDS.get(u.build, {}).get('then', {})
    if fn in then:
        return then[fn]
    return fn + ''.join('+%s=%s' % (s, u.params[s]) for s, readers in SETTINGS.items() if fn in readers and s in u.params)


def settings_of(candidate):
    """'strspn_avx2+scan_tables=1024' -> ('strspn_avx2', {'scan_tables': 1024})"""
    fn, *sets = candidate.split('+')
    return fn, {s.split('=')[0]: int(s.split('=')[1]) for s in sets}


def candidates(u, slot, able=None, at=None):
    """{candidate: its table in the rows} for a slot of a run: what ran there and every other measured, a padded
    configuration's by their padded twins where kbench measured those; none whose code changed since the run's build,
    none outside able. A candidate is ident()'s: an implementation, with its setting's value where it reads one; the
    table that ran with only a setting another (PRE + SETTING=VALUE) is what ran at that value. at, {setting: value}:
    of the candidates that read a setting only the ones at this value."""
    names = {k for (_, _, k) in u.traces} | {k for ks in u.thr.values() for k in ks}
    pad = '_jcc' if any(v.endswith('_jcc') for v in u.table.values()) else ''
    ran = family_of(u.table.get(slot, ''))
    out = {ident(u, ran): u.base} if ran else {}
    for k in sorted(names):
        if not k.startswith(u.pre) or k.count('+') != 1:
            continue
        what, value = k[len(u.pre):].split('=', 1)
        value = str(NEVER) if value == 'never' else value
        if what == slot:
            if family_of(value) == ran or value != family_of(value) + pad and u.pre + '%s=%s' % (slot, family_of(value) + pad) in names:
                continue  # the same code with the other padding: the noise's measure, not a choice
            out.setdefault(ident(u, family_of(value)), k)
        elif ran in SETTINGS.get(what, ()):
            out.setdefault('%s+%s=%s' % (ran, what, value), k)  # the same value as what ran: the noise's measure again
    keep = {c: t for c, t in out.items() if settings_of(c)[0] not in u.stale and (able is None or settings_of(c)[0] in able)}
    if at is None:
        return keep
    # at the group's values: an implementation that reads a setting is one candidate, named at that value, its table
    # the one the run measured at it, or at the nearest value the run has (an older output knows two values of
    # scan_tables: the implementation is there all the same, and a slot is a choice of implementations)
    near = {}
    for c, t in keep.items():
        fn, sets = settings_of(c)
        want = {k: at[k] for k in sets if k in at}
        name = fn + ''.join('+%s=%d' % kv for kv in sorted(want.items()))
        off = sum(abs(math.log2((sets[k] + 1) / (v + 1))) for k, v in want.items())  # in octaves; SIZE_MAX is far from all
        if name not in near or (off, t != u.base) < (near[name][0], near[name][1] != u.base):
            near[name] = (off, t)
    return {name: t for name, (off, t) in near.items()}


# ------------------------------------------------------------------ the choice
#
# One aim: the least worst loss. A candidate's loss under a condition is how far its time is behind the best candidate's
# there, past what the same work shows against itself. A condition is anything a run measured the slot's candidates
# under: a function through the slot on its own trace, a trace outside the mix, the mixed trace with the candidate in the
# table, a function at a length and a scenario of the matrix, a size and a mode of the sweeps. A machine's loss under a
# condition is the least of its runs' that measured it (what one build does not show is that build's); its worst loss
# the largest over the conditions; a group's the largest over its machines: no machine of the group loses more, whatever
# a program gives it. The candidate whose worst loss is the least is the choice.
#
# What stands between that and a sensible answer is measurement, and for it there are the solvers below, each a piece
# of hand knowledge of what a number can and cannot mean, to be added to while the top of the losses (dev/rules.py
# --top) shows what is not one.


# the scenarios whose answer is in the first bytes whatever the length: the lengths are one measurement taken again
FIRST_BYTES = {('memcmp', 'diff_first'), ('strcmp', 'diff_first')}
# the functions whose entry does the whole scan: every other entry does a fixed start of the work and passes the rest
# on, so what two entries differ by is a number of ns, the same at every length
WHOLE = ('strspn', 'strcspn')


def run_spread(u):
    """A solver of a run: the most the same work showed against itself at a point of its matrix (same_work()). A point
    without repeats of its own cannot show a loss smaller than that: the run does not tell them apart. And the core's
    clock, which kbench measures at the run's start and at its end: where it moved (a Ryzen AI MAX+ 395's from 1.5 to 5.0
    GHz), two times taken minutes apart differ by that much with the same code, and no loss under it is the code's."""
    if not hasattr(u, '_spread'):
        ranges = [max(v) / min(v) - 1 for v in (same_work(u, prim, scen, n, ks, align) for (prim, scen, n, align), ks in u.thr.items()) if len(v) > 1]
        u._spread = max(ranges) if ranges else 0.0 if math.isnan(u.cell_noise) else u.cell_noise
        try:
            clock = [float(u.facts['clock_ghz.start']), float(u.facts['clock_ghz.end'])]
            u._spread = max(u._spread, max(clock) / min(clock) - 1)
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    return u._spread


def works(u, prim, scen, n, slot, align=None):
    """Does a slot's code do this function's work in this scenario at this length, or is it not in the call's way? Where
    the run counted it (the plan's version 4: R, the slots a call of the table that ran got to at the point, at this
    alignment or at any), that count, for every slot but the function's own entry. Else, and for the entry, a solver's
    knowledge. Copies: the entry and copy_large below 4 KiB, copy_huge from it; but a move onto its own later bytes
    (memmove's ovl_dst+1 and ovl_dst+half) is copy_large's at every length, backwards, and never copy_huge's. Fills:
    the entry and fill_large below the run's str_params.fill_rep (4 KiB in the builds that had no such threshold),
    fill_huge from it. A slot nothing is known of works."""
    if slot != prim and u.reach:
        got = [slots for (p, s, a, size), slots in u.reach_at.get((prim, scen, n), ()) if align in (None, a)]
        if got:
            return any(slot in slots for slots in got)
    if prim in ('memcpy', 'memmove') and slot in (prim, 'copy_large', 'copy_huge'):
        if prim == 'memmove' and scen in ('ovl_dst+1', 'ovl_dst+half'):
            return slot != 'copy_huge'
        return (slot == 'copy_huge') == (n >= 4096)
    if prim == 'memset' and slot in (prim, 'fill_large', 'fill_huge'):
        return (slot == 'fill_huge') == (n >= int(u.params.get('fill_rep', 4096)))
    if (prim, scen) in FIRST_BYTES and slot != prim:
        return False  # the entry's first block has the answer: no kernel is reached
    return True


def same_work(u, prim, scen, n, ks, align=None):
    """The times, of a point's {table: ns}, of the tables that do there the work of what ran: the table itself and those
    with one slot replaced that only passes the call on there (a setting is no slot: its tables are candidates)"""
    return [v for k, v in ks.items() if k == u.base or k.startswith(u.pre) and k.count('+') == 1 and k[len(u.pre):].split('=')[0] not in SETTINGS
            and not works(u, prim, scen, n, k[len(u.pre):].split('=')[0], align)]


def setting_at(u, setting, value, prim, scen, n):
    """A solver's knowledge of a setting: what of it is felt in this scenario at this length; two values that give the
    same are the same work there. scan_tables: only a set of up to 16 bytes is scanned by pcmpistri at all, and a text
    no longer than the value never reaches what is past it (the tables; the compare for a set of one byte), whatever
    the value."""
    if setting == 'scan_tables':
        felt = scen.startswith('set_') and int(scen[4:]) <= 16
        return None if not felt else value if value < n else NEVER
    return value


def point(u, prim, scen, n, ks, slot, tables, align=None):
    """The solver of a point of the matrix (a function, a scenario, a length; ks its {table: ns}): the tables that do
    there the work of what ran, the table itself and those with a slot replaced that only passes the call on, are one
    measurement taken several times: its time the least of them. -> {candidate: ns}, or None where the slot's code
    does no work there (every candidate is one measurement) or a candidate was not measured."""
    if not works(u, prim, scen, n, slot, align) or not all(t in ks for t in tables.values()):
        return None
    if any(settings_of(c)[0] in u.stale_at.get(scen, ()) for c in tables):
        return None  # a candidate's code in this scenario is not what the run's build had (builds.json, 'changed_at')
    same = same_work(u, prim, scen, n, ks, align)
    work = {}  # a candidate -> what of it is felt here: its implementation and its settings as this point feels them
    for c in tables:
        fn, sets = settings_of(c)
        work[c] = (fn,) + tuple(sorted((k, setting_at(u, k, v, prim, scen, n)) for k, v in sets.items()))
    if len(set(work.values())) < 2:
        return None  # one work under several names
    times = {}
    for c, t in tables.items():
        alike = [ks[x] for d, x in tables.items() if work[d] == work[c]]
        if any(tables[d] == u.base for d in tables if work[d] == work[c]):
            alike += same
        times[c] = min(alike)
    return times


def losses(u, slot, able=None, at=None):
    """{candidate: {condition: (loss, spread)}} of a run: each candidate of a slot (candidates()) under every condition
    the run measured them all in, its time to the best one's there less one, less the spread of the same work there
    (the second of the pair: what the loss is uncertain by); times on the traces by minima, net of the empty stand, a
    trace whose net time is within its own spread telling nothing."""
    tables = candidates(u, slot, able, at)
    if len(tables) < 2:
        return {}
    out = {c: {} for c in tables}
    reached = lambda trace: trace not in u.trace_reach or slot in u.trace_reach[trace]  # noqa: E731
    for p, trace in sorted({(p, trace) for (p, trace, k) in u.traces if k in tables.values()}):
        stand, noise = u.lib.get((trace, 'noop')), u.noise.get(p, float('nan'))
        if not stand or math.isnan(noise) or not all((p, trace, t) in u.traces for t in tables.values()):
            continue
        if not reached(trace):
            continue  # counted (the plan's version 4, RT): no call of the trace gets to the slot, the candidates are one code there
        gross = {c: u.traces[(p, trace, t)][0] for c, t in tables.items()}
        best = min(gross.values())
        spread = noise * best  # ns
        if best - stand[0] > spread:
            for c in tables:
                out[c]['trace %s' % trace] = ((gross[c] - best - spread) / (best - stand[0]), spread / (best - stand[0]))
    if u.mix and not math.isnan(u.mix_noise) and all(t == u.base or t in u.mix for t in tables.values()) and reached('mixed'):
        r = {c: 1.0 if t == u.base else u.mix[t][0] for c, t in tables.items()}
        for c in tables:
            out[c]['the mixed trace'] = (r[c] / min(r.values()) - 1 - u.mix_noise, u.mix_noise)
    points = collections.defaultdict(lambda: collections.defaultdict(list))  # (prim, scenario) -> n -> the alignments' {candidate: ns}
    for (prim, scen, n, align), ks in u.thr.items():
        solved = point(u, prim, scen, n, ks, slot, tables, align)
        if solved:
            points[(prim, scen)][n].append(solved)
    spread = run_spread(u)
    for (prim, scen), by in points.items():
        t = {n: {c: gm([times[c] for times in solved]) for c in tables} for n, solved in by.items()}
        if (prim, scen) in FIRST_BYTES:  # one measurement, a length a repeat of it
            least_ = {c: min(t[n][c] for n in t) for c in tables}
            for c in tables:
                out[c]['%s %s' % (prim, scen)] = (least_[c] / min(least_.values()) - 1 - spread, spread)
            continue
        first = min(t)
        for n in sorted(t):
            best = min(t[n].values())
            for c in tables:
                loss = t[n][c] / best - 1
                if slot == prim and prim not in WHOLE and n > first:  # an entry: no more ns behind than at the shortest length
                    loss = min(loss, max(0.0, t[first][c] - min(t[first].values())) / best)
                out[c]['%s %s %s' % (prim, scen, size_name(n))] = (loss - spread, spread)
    for (prim, mode, n), ks in u.sweeps.items():  # the large copies and fills: where copy_huge and fill_huge act, no other slot
        if slot in THRESHOLD_SLOTS and all(t in ks for t in tables.values()):
            for c, t in tables.items():
                out[c]['%s %s %s' % (prim, mode, size_name(n))] = (ks[t] / min(ks[x] for x in tables.values()) - 1 - spread, spread)
    return out


def worst(runs, slot, able, at=None, skip=()):
    """{candidate: its record} over runs: 'per' {machine: (its worst loss, under which condition)}, 'worst' the largest of
    them with 'where' (condition, machine) and 'spread' (what that loss is uncertain by: the spread it was taken past),
    'mean' their mean, 'machines' how many measured it 'of' those that measured the slot at all, 'losses' {machine:
    {condition: loss}}. skip: [(machine, condition)] left out."""
    fields = collections.defaultdict(list)  # machine -> [its runs' losses]
    for u in runs:
        ls = losses(u, slot, able, at)
        if ls:
            fields[u.name.split('~')[0]].append(ls)
    seen = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for m, each in fields.items():
        # a loss is to the best candidate of its run: only the runs that measured the most candidates, and the same ones,
        # are put together (an older build's lacks the code changed since, and what is best there is not best)
        full = max(each, key=len)
        for ls in each:
            if set(ls) == set(full):
                for c, conds in ls.items():
                    for cond, pair in conds.items():
                        seen[c][m][cond].append(pair)
    every = {m for ms in seen.values() for m in ms}
    record = {}
    for c, ms in seen.items():
        both = {m: {cond: min(v) for cond, v in conds.items() if (m, cond) not in skip} for m, conds in ms.items()}
        each = {m: {cond: max(0.0, v[0]) for cond, v in conds.items()} for m, conds in both.items()}
        per = {m: max(((loss, cond) for cond, loss in conds.items()), default=(0.0, '-')) for m, conds in each.items()}
        top = max(per.items(), key=lambda kv: (kv[1][0], kv[0]))
        record[c] = {'per': per, 'worst': top[1][0], 'where': (top[1][1], top[0]), 'spread': both[top[0]].get(top[1][1], (0.0, 0.0))[1],
                     'mean': statistics.mean(v[0] for v in per.values()), 'machines': len(per), 'of': len(every), 'losses': each}
    return record


def least(record, place):
    """The choice of a record: of the candidates every machine measured the least worst loss. Two worst losses are
    two measurements, each uncertain by the spread it was taken past: those no further from the least than the two
    spreads together are not told from it, and of them the least mean of the machines' worst losses is taken, the means
    told apart by the same measure, then the first by place (a Broadwell's memcmp_sse2, worst 12.4% where
    memcmp_avx2's is 13.8% on another machine, was the choice by the bare numbers: its mean 7.0% to 1.6%, and the memcmp
    trace 1.14 of the time on both lab Broadwells; a Skylake-SP's memmove_sse2, 0.7% to memmove_evex512's 1.0%, its
    memmove trace 1.05: an A/B of 2026-11-30). Then a candidate only some machines measured (new
    code, or a value the older outputs have not) takes the choice's place where on those machines its worst loss is
    less than the choice's on the same: what it costs the others nobody knows, and the record says how few it was
    ('machines' of 'of'). None with nothing measured."""
    known = [c for c, r in record.items() if r['machines'] == r['of']]
    pick = None
    if known:
        best = min(known, key=lambda c: (record[c]['worst'], record[c]['mean'], place(c)))
        apart = lambda c, d: record[c].get('spread', 0.0) + record[d].get('spread', 0.0)  # noqa: E731
        near = [c for c in known if record[c]['worst'] - record[best]['worst'] <= apart(c, best)]
        least_mean = min(near, key=lambda c: record[c]['mean'])
        pick = min((c for c in near if record[c]['mean'] - record[least_mean]['mean'] <= apart(c, least_mean)), key=place)
    for c in sorted((c for c in record if c not in known), key=lambda c: (-record[c]['machines'], record[c]['worst'], place(c))):
        mine = record[c]['per']
        if pick is None:
            pick = c
            continue
        theirs = [record[pick]['per'][m][0] for m in mine if m in record[pick]['per']]
        if theirs and (record[c]['worst'], statistics.mean(v[0] for v in mine.values())) < (max(theirs), statistics.mean(theirs)):
            pick = c
    return pick


def choose(runs, slot, order, skip=(), at=None):
    """A slot's implementation for the machines of one group, from their runs: the least worst loss (the aim above).
    order: every candidate the group executes, the widest unit's first; at: the group's settings, an implementation
    that reads one judged at that value alone. -> (the choice, {candidate: worst()'s record}); with nothing measured
    the first of order."""
    record = worst(runs, slot, set(order), at, skip)
    pick = least(record, lambda c: order.index(settings_of(c)[0]))
    return pick or order[0], record


def choose_setting(runs, setting, slots, able):
    """A setting's value for the machines of one group: the values its readers (able: the ones the group executes) were
    measured at are the candidates, a value's loss under a condition the largest over the readers' slots; the least
    worst loss, as a slot's. -> (the value, or None where no two were measured on every machine; {value: record})"""
    merged = {}
    for slot in slots:
        for c, r in worst(runs, slot, set(able)).items():
            value = settings_of(c)[1].get(setting)
            if value is None:
                continue
            into = merged.setdefault(value, {})
            for m, conds in r['losses'].items():
                for cond, loss in conds.items():
                    into.setdefault(m, {})[cond] = max(loss, into.get(m, {}).get(cond, 0.0))
    every = {m for ms in merged.values() for m in ms}
    record = {}
    for value, each in merged.items():
        per = {m: max(((loss, cond) for cond, loss in conds.items()), default=(0.0, '-')) for m, conds in each.items()}
        top = max(per.items(), key=lambda kv: (kv[1][0], kv[0]))
        record[value] = {'per': per, 'worst': top[1][0], 'where': (top[1][1], top[0]), 'mean': statistics.mean(v[0] for v in per.values()),
                         'machines': len(per), 'of': len(every), 'losses': each}
    if len(record) < 2:
        return None, record
    return least(record, lambda v: v), record


def claims(pick, record, ran):
    """{(machine, condition): the loss} a choice takes off what ran: where the candidates that ran on a machine (ran:
    {machine: candidate}) lose under a condition and the choice does not"""
    out = {}
    if pick not in record:
        return out
    for m, was in ran.items():
        if was == pick or was not in record:
            continue
        for cond, loss in record[was]['losses'].get(m, {}).items():
            if loss > 0 and record[pick]['losses'].get(m, {}).get(cond, loss) < loss:
                out[(m, cond)] = loss
    return out


def settle(chosen, ran, again):
    """A solver of a group's slots together. Each was chosen on its own evidence, a candidate measured in the table that
    ran with that one slot replaced: where two slots' choices replace what ran and take the same loss off the same
    machine under the same condition (a Zen 4's strcat of 512 bytes runs 2.3x faster with strlen_tail_avx2, and 1.7x
    with strcpy_long_avx2: one stall, measured twice), nothing measured the two replacements together. The one that
    takes the most stays; the other is chosen again without the conditions it shares (again(slot, [(machine,
    condition)])), and so on down. chosen: {slot: (choice, record, ...)}, in place; ran: {slot: {machine: what ran}};
    -> {slot: what it was judged without}."""
    left, taken, out = dict(chosen), {}, {}
    while left:
        mine = {slot: claims(c[0], c[1], ran.get(slot, {})) for slot, c in left.items()}
        slot = max(left, key=lambda s: sum(mine[s].values()))  # the first of equals: the table's order
        shared = sorted(set(mine[slot]) & set(taken))
        if shared and slot not in out:
            out[slot] = shared
            chosen[slot] = left[slot] = again(slot, shared)
            continue
        taken.update(mine[slot])
        del left[slot]
    # and what a replacement took off is no loss of the slots that kept what ran either: the table that lost is gone
    for slot, c in chosen.items():
        shared = sorted(k for k in taken if slot not in out and c[0] in c[1] and c[1][c[0]]['losses'].get(k[0], {}).get(k[1], 0.0) > 0
                        and k not in claims(c[0], c[1], ran.get(slot, {})))
        if shared:
            out[slot] = shared
            chosen[slot] = again(slot, shared)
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
           'memset': {'fill_huge_avx2': ('loop', 1, 1), 'fill_huge_rep': ('loop', 1, 0)}}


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


def setting_of(u, prim, table):
    """(kernel, rep, rep_skew or None, nt) of a table of the thresholds' grid (ours/CONFIG.t+SLOT=KERNEL+rep=A[+skew=B]+nt=C),
    None for another table. nt: math.inf, or ('llc', share)."""
    slot = 'fill_huge' if prim == 'memset' else 'copy_huge'
    if not table.startswith(u.pre + slot + '=') or '+rep=' not in table:
        return None
    size = lambda t: math.inf if t == 'never' else int(t)  # noqa: E731
    parts = dict(x.split('=', 1) for x in table[len(u.pre):].split('+'))
    nt = math.inf if parts['nt'] == 'never' else ('llc', int(parts['nt'].split('/')[0]) / 256)
    return family_of(parts[slot]), size(parts['rep']), size(parts['skew']) if 'skew' in parts else None, nt


def trace_settings(u, prim):
    """{(kernel, rep, rep_skew or None, nt): {condition: (loss, spread)}} of a run: the thresholds' grid of the plan's
    version 4 on the traces of the functions it moves (memcpy's and memmove's for the copies, memset's for the fills)
    and on the mixed trace, each setting to the best of them there, as losses() takes a trace and the mix."""
    gross = collections.defaultdict(dict)  # trace -> setting -> ns
    for (p, trace, k), v in u.traces.items():
        setting = setting_of(u, prim, k) if trace == p and p in (('memset',) if prim == 'memset' else ('memcpy', 'memmove')) else None
        if setting:
            gross[trace][setting] = v[0]
    out = collections.defaultdict(dict)
    for trace, by in gross.items():
        stand, noise = u.lib.get((trace, 'noop')), u.noise.get(trace, float('nan'))
        if not stand or math.isnan(noise):
            continue
        best = min(by.values())
        spread = noise * best
        if best - stand[0] > spread:
            for setting, ns in by.items():
                out[setting]['trace %s' % trace] = ((ns - best - spread) / (best - stand[0]), spread / (best - stand[0]))
    mix = {setting_of(u, prim, k): r[0] for k, r in u.mix_settings.items() if setting_of(u, prim, k)}
    if mix and not math.isnan(u.mix_settings_noise):
        best = min(mix.values())
        for setting, r in mix.items():
            out[setting]['the mixed trace'] = (r / best - 1 - u.mix_settings_noise, u.mix_settings_noise)
    return out


def lexmin(vectors, order):
    """Of {candidate: [(loss, spread, ...)], the worst first} the one whose losses are the least, the worst first: the
    candidates whose worst loss is not told from the least worst (within the two spreads), of those the ones whose
    next worst is not told from the least of theirs, and so on down; of the ones left at the end the first by order.
    The least worst loss alone does not choose where the worst is one condition the candidates share (a size in a
    state of the caches where they do the same thing): what tells them apart is further down."""
    left = list(vectors)
    for i in range(min(len(v) for v in vectors.values())):
        if len(left) < 2:
            break
        best = min(left, key=lambda c: vectors[c][i][0])
        left = [c for c in left if vectors[c][i][0] - vectors[best][i][0] <= vectors[c][i][1] + vectors[best][i][1]]
    return min(left, key=order)


def choose_thresholds(runs, prim, able):
    """The large copies' (prim 'memcpy') or fills' ('memset') kernel and thresholds for the machines of one group, by the
    slots' aim, the least worst loss. A setting is a kernel of able that has thresholds (KERNELS), the size its rep
    takes over from the loop at (for copies another with the objects at different offsets in their lines), and where
    the stores around the caches take over: never, or a share of the last cache. Its loss in a cell of a run's sweeps
    (a mode and a size) is the time of the method it gives there to the best method's measured there, less one and
    less the run's spread; on a trace and on the mixed trace (the plan's version 4 runs a grid of settings on them:
    trace_settings()) as a slot's candidate's; a machine's the least of its runs'.
    Where a run of these has that grid, the settings are the grid's and the choice is lexmin()'s over all the machines'
    conditions: a sweep's cell is one size in one state of the caches, and the states disagree about a size (a
    Skylake-SP's rep stosb at 8 KiB..1 MiB is 15..24% ahead of its loop with the lines in L3 and 10..30% behind with
    them in no cache), so every setting has its worst there; which state a program's calls come in the traces have.
    Else the settings are the sweeps' sizes, a threshold at a time: the least worst loss, of equal ones the least mean
    of the machines' worst losses. Of equal ones the latest thresholds.
    -> {'kernel', 'rep', 'rep_skew' (None: fills), 'nt' (math.inf, or ('llc', share)), 'worst', 'where' (condition,
    machine), 'mean', 'machines', 'traced' (how many of them have the grid), 'top' (the largest losses: [(loss,
    condition, machine)])}, or None where no run of these measured the methods of such a kernel."""
    sweeps = [s for s in (Sweep(u, prim) for u in runs) if s.ok]
    if prim == 'memset' and 'fill_huge_avx2' in able:
        # a solver's knowledge: the build of c791c49 had no way to fill_large's own loop past 4 KiB, and what its
        # outputs have as the fills' loop there is fill_huge_sse2's, 16 bytes a step, not the loop these kernels
        # leave the sizes below their rep to: such a run says nothing of where rep overtakes the loop
        sweeps = [s for s in sweeps if s.names.get('loop', '').startswith('fill_huge=fill_huge_avx2')]
    kernels = [k for k in KERNELS[prim] if k in able and KERNELS[prim][k][1] and sweeps and all(k in s.kernels() for s in sweeps)]
    if not kernels:
        return None
    grid = sorted({n for s in sweeps for n in s.sizes}) + [math.inf]
    spread = {s.u.name: run_spread(s.u) for s in sweeps}
    skews = any('warm_skew' in s.modes for s in sweeps)
    traced = {s.u.name: t for s, t in ((s, trace_settings(s.u, prim)) for s in sweeps) if t}

    def conditions(kernel, a, a_skew, nt, parts=(False, True)):
        """{machine: {condition: (loss, spread)}} of a setting: a machine's loss the least of its runs'"""
        conds = collections.defaultdict(dict)

        def put(m, cond, loss, sp):
            if cond not in conds[m] or loss < conds[m][cond][0]:
                conds[m][cond] = (max(0.0, loss), sp)

        for s in sweeps:
            for skewed, x in ((False, a), (True, a_skew)):
                if skewed in parts and (skews or not skewed):
                    for ratio, mode, n in s.regrets(kernel, x, nt, skewed):
                        put(s.u.name.split('~')[0], '%s %s %s' % (prim, mode, size_name(n)), ratio - 1 - spread[s.u.name], spread[s.u.name])
        for name, settings in traced.items():
            for cond, (loss, sp) in settings.get((kernel, a, a_skew if prim == 'memcpy' else None, nt), {}).items():
                put(name.split('~')[0], cond, loss, sp)
        return conds

    def judged(kernel, a, a_skew, nt, parts=(False, True)):
        """(the worst loss, where, the mean of the machines' worst, {machine: (worst, condition)}) of a setting"""
        conds = conditions(kernel, a, a_skew, nt, parts)
        per = {m: max(((loss, cond) for cond, (loss, _) in cs.items()), default=(0.0, '-')) for m, cs in conds.items()}
        if not per:
            return 0.0, ('-', '-'), 0.0, {}
        top = max(per.items(), key=lambda kv: (kv[1][0], kv[0]))
        return top[1][0], (top[1][1], top[0]), statistics.mean(v[0] for v in per.values()), per

    def record(kernel, a, a_skew, nt):
        worst_, where, mean, per = judged(kernel, a, a_skew, nt)
        every = sorted(((loss, cond, m) for m, cs in conditions(kernel, a, a_skew, nt).items() for cond, (loss, _) in cs.items()), reverse=True)
        return {'kernel': kernel, 'rep': a, 'rep_skew': a_skew if prim == 'memcpy' and skews else None, 'nt': nt, 'worst': worst_, 'where': where,
                'mean': mean, 'machines': len(per), 'traced': len({n.split('~')[0] for n in traced}), 'top': every[:4]}

    late = lambda x: (kernels.index(x[0]), -x[1], -(x[2] or 0), x[3] != math.inf, -x[3][1] if x[3] != math.inf else 0)  # noqa: E731
    if traced:  # the grid the traces have, on every run that has it
        settings = [x for x in set.intersection(*[set(t) for t in traced.values()]) if x[0] in kernels]
        if settings:
            vectors = {}
            for x in settings:
                conds = conditions(x[0], x[1], x[2] if x[2] is not None else x[1], x[3])
                vectors[x] = sorted(((loss, sp, cond, m) for m, cs in conds.items() for cond, (loss, sp) in cs.items()), key=lambda t: (-t[0], t[3], t[2]))
            pick = lexmin(vectors, late)
            return record(pick[0], pick[1], pick[2] if pick[2] is not None else pick[1], pick[3])
    found = None
    for kernel in kernels:
        loop, has_rep, has_nt = KERNELS[prim][kernel]
        nts = [math.inf]  # then a share of the last cache, the latest first: where the lines stop fitting is the cache's size
        if has_nt and all('nt' in s.methods for s in sweeps) and all(s.u.llc for s in sweeps):
            nts += [('llc', f) for f in (2.0, 1.0, 0.75, 0.5, 0.25, 0.125)]
        for nt in nts:
            a = min(((judged(kernel, a, a, nt, (False,))[::2], -i, a) for i, a in enumerate(grid)))[2]  # of equals the latest
            # a solver's knowledge: rep movsb is no faster with the objects at different offsets in their lines than at
            # one (the sweeps have the first warm only, the second cold and in the L3 too): no earlier than there
            a_skew = min(((judged(kernel, a, x, nt, (True,))[::2], -i, x) for i, x in enumerate(grid) if x >= a))[2] if skews else a
            worst_, where, mean, per = judged(kernel, a, a_skew, nt)
            key = (worst_, mean, nt != math.inf, kernels.index(kernel))
            if found is None or key < found[0]:
                found = (key, (kernel, a, a_skew, nt))
    return record(*found[1]) if found else None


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
        if 'ours.as' in run.facts:
            print('%s: a trial of the plan as another kind of machine (--as %s), no evidence: left out' % (path, run.facts['ours.as']), file=sys.stderr)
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
