#!/usr/bin/env python3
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
from strbench import MIX, Run

BUILDS = json.loads((FLEET / 'builds.json').read_text()) if (FLEET / 'builds.json').exists() else {}
X = 0.10
TIE = 0.02
CLEAN = 0.03
BUCKETS = ((0, 16, '0-16'), (17, 64, '17-64'), (65, 256, '65-256'), (257, 1024, '257-1K'), (1025, 8192, '2-8K'), (8193, 1 << 30, '32K-1M'))

INTEL = {
    'core2': (0x0f, 0x16, 0x17, 0x1d), 'nehalem': (0x1a, 0x1e, 0x1f, 0x2e), 'westmere': (0x25, 0x2c, 0x2f),
    'sandybridge': (0x2a, 0x2d), 'ivybridge': (0x3a, 0x3e), 'haswell': (0x3c, 0x3f, 0x45, 0x46), 'broadwell': (0x3d, 0x47, 0x4f, 0x56),
    'skylake': (0x4e, 0x5e, 0x8e, 0x9e, 0xa5, 0xa6), 'skylake-sp': (0x55,), 'icelake': (0x6a, 0x6c, 0x7d, 0x7e), 'tigerlake': (0x8c, 0x8d),
    'rocketlake': (0xa7,), 'sapphirerapids': (0x8f, 0xcf), 'graniterapids': (0xad, 0xae), 'alderlake': (0x97, 0x9a),
    'raptorlake': (0xb7, 0xba, 0xbf), 'alderlake-n': (0xbe,), 'silvermont': (0x37, 0x4a, 0x4d, 0x5a), 'goldmont': (0x5c, 0x5f, 0x7a),
    'tremont': (0x86, 0x96, 0x9c)}


def uarch(vendor, family, model, brand):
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
        for family in ('copy', 'fill'):
            for fn, span in (part.split(':') for part in f.get('ours.' + family, '').split(';') if ':' in part):
                for k in range(int(span.split('-')[0]), int(span.split('-')[-1]) + 1):
                    self.table['%s.%d' % (family, k)] = fn
        self.params = dict(kv.split('=') for kv in f.get('ours.params', '').split(';') if '=' in kv)
        self.llc = int(f.get('sweeps.llc', 0) or 0)
        self.build = run.build or ''
        self.traces, self.lib = {}, {}
        for r in run.rows[cpu]:
            if r['regime'] != 'trace':
                continue
            v = (float(r['min_ns']), float(r['med_ns']))
            if r['prim'] == 'lib':
                self.lib[(r['scenario'][6:], r['kernel'])] = v
            else:
                self.traces[(r['prim'], r['scenario'][6:], r['kernel'])] = v
        self.thr = collections.defaultdict(dict)
        self.twice = collections.defaultdict(lambda: collections.defaultdict(list))
        self.sweeps = collections.defaultdict(dict)
        self.sweep_twice = collections.defaultdict(lambda: collections.defaultdict(list))
        self.fixed = collections.defaultdict(dict)
        self.varied = max([n for prim, scen, regime, n, align, k, v in run.matrix if regime == 'var'], default=-1) if cpu == 'main' else -1
        if cpu == 'main':
            for prim, scen, regime, n, align, k, v in run.matrix:
                if regime == 'thr' and v > 0:
                    at = self.fixed[(prim, scen, n, align)]
                    at[k] = min(v, at.get(k, v))
                if (regime == 'var' or regime == 'thr' and n > self.varied) and v > 0:
                    at = self.thr[(prim, scen, n, align)]
                    at[k] = min(v, at.get(k, v))
                    self.twice[(prim, scen, n, align)][k].append(v)
            for prim, mode, n, k, v in run.sweeps:
                if v > 0:
                    at = self.sweeps[(prim, mode, n)]
                    at[k] = min(v, at.get(k, v))
                    self.sweep_twice[(prim, mode, n)][k].append(v)
        self.base, self.pre = 'ours/%s.t' % self.config, 'ours/%s.t+' % self.config
        if not any(k == self.base for (_, _, k) in self.traces):
            self.base = 'ours/' + self.config
        build = BUILDS.get(self.build, {})
        self.commit, self.stale = build.get('commit', '?'), set(build.get('changed', []))
        self.stale_at = build.get('changed_at', {})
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
        self.reach, self.trace_reach, self.reach_at = getattr(run, 'reach', {}), getattr(run, 'trace_reach', {}), collections.defaultdict(list)
        for key, slots in self.reach.items():
            self.reach_at[(key[0], key[1], key[3])].append((key, slots))
        self.noise = self.trace_noise()
        self.cell_noise = self.same_code_noise()

    def trace_noise(self):
        called = {'strcat': {'strcat', 'strlen', 'strcpy'}, 'strnlen': {'strnlen', 'memchr'}}
        out = {}
        for prim in MIX:
            same = [v for (t, k), v in self.lib.items() if t == prim and k.startswith('hybg/') and k[5:] not in called.get(prim, {prim})]
            if len(same) >= 6:
                out[prim] = max(spread([v[0] for v in same]), spread([v[1] for v in same]))
        return out

    def same_code_noise(self):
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


def family_of(fn):
    return fn[:-4] if fn.endswith('_jcc') else fn


def judge(u, cand, base):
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
        if cand in ks and base in ks and not (slot in ('copy_large', 'fill_large') and n >= 4096):
            groups['%s %s' % (prim, size_name(n))].append(ks[cand] / ks[base])
    if not tr and not groups:
        return None
    cells = sorted((gm(v), where) for where, v in groups.items())
    total = sum(MIX[p] for p in tr)
    by_min = sum(MIX[p] * r[0] for p, r in tr.items()) / total if tr else 1.0
    by_med = sum(MIX[p] * r[1] for p, r in tr.items()) / total if tr else 1.0
    known = [p for p in tr if p in u.noise]
    noise = sum(MIX[p] * u.noise[p] for p in known) / sum(MIX[p] for p in known) if known else float('nan')
    need = max(TIE, noise) if known else math.inf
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
        verdict = 'work'
    else:
        verdict = 'keep'
    return {'verdict': verdict, 'trace_min': by_min, 'trace_med': by_med, 'noise': noise, 'worst': worst, 'best': best, 'cells': len(cells),
            'mean': gm([c[0] for c in cells]) if cells else 1.0, 'gains': gains, 'loses': loses, 'bounded': bounded, 'broken': broken,
            'stale': sorted(u.stale & {family_of(cand.split('=')[-1])})}


def slots(u):
    out = {}
    names = {k for (_, _, k) in u.traces} | {k for ks in u.thr.values() for k in ks}
    pad = '_jcc' if any(v.endswith('_jcc') for v in u.table.values()) else ''
    for k in sorted(names):
        if not k.startswith(u.pre) or k.count('+') != 1:
            continue
        slot, fn = k[len(u.pre):].split('=', 1)
        if family_of(fn) == family_of(u.table.get(slot, '')):
            continue
        if fn != family_of(fn) + pad and u.pre + '%s=%s' % (slot, family_of(fn) + pad) in names:
            continue
        j = judge(u, k, u.base)
        if j:
            j['stale'] = sorted(set(j['stale']) | (u.stale & {family_of(u.table.get(slot, ''))}))
            out[(slot, family_of(fn))] = j
    return out


def whole(u):
    ran = u.lib.get(('mixed', 'ours/' + u.config))
    if not ran:
        return {}, float('nan')
    out = {k[5:] if k.startswith('ours/') else 'glibc': (v[0] / ran[0], v[1] / ran[1]) for (t, k), v in u.lib.items()
           if t == 'mixed' and (k.startswith('ours/') or k == 'glibc/dispatch') and k != 'ours/' + u.config}
    again = {r['kernel']: float(r['min_ns']) for r in u.run.tuned.get(u.cpu, ['', [], []])[2] if r['scenario'] == 'trace:mixed'}
    twice = [abs(again[k] / u.lib[('mixed', k)][0] - 1) for k in ('ours/' + u.config, 'glibc/dispatch') if k in again and ('mixed', k) in u.lib]
    return out, max(twice) if twice else float('nan')


SSE42, AMD = 1, 32


def facts_of(u):
    host = int(u.facts.get('ours.host', '0'), 16)
    host |= AMD if u.vendor == 'AuthenticAMD' else 0
    return host & ~SSE42 if u.brand.startswith('VirtualApple') else host


SETTINGS = {'scan_tables': ('strspn_avx2', 'strcspn_avx2')}
NEVER = 2 ** 64 - 1


def ident(u, fn):
    then = BUILDS.get(u.build, {}).get('then', {})
    if fn in then:
        return then[fn]
    return fn + ''.join('+%s=%s' % (s, u.params[s]) for s, readers in SETTINGS.items() if fn in readers and s in u.params)


def settings_of(candidate):
    fn, *sets = candidate.split('+')
    return fn, {s.split('=')[0]: int(s.split('=')[1]) for s in sets}


def candidates(u, slot, able=None, at=None):
    names = {k for (_, _, k) in u.traces} | {k for ks in u.thr.values() for k in ks} | {k for ks in u.sweeps.values() for k in ks}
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
                continue
            out.setdefault(ident(u, family_of(value)), k)
        elif ran in SETTINGS.get(what, ()):
            out.setdefault('%s+%s=%s' % (ran, what, value), k)
    keep = {c: t for c, t in out.items() if settings_of(c)[0] not in u.stale and (able is None or settings_of(c)[0] in able)}
    if at is None:
        return keep
    near = {}
    for c, t in keep.items():
        fn, sets = settings_of(c)
        want = {k: at[k] for k in sets if k in at}
        name = fn + ''.join('+%s=%d' % kv for kv in sorted(want.items()))
        off = sum(abs(math.log2((sets[k] + 1) / (v + 1))) for k, v in want.items())
        if name not in near or (off, t != u.base) < (near[name][0], near[name][1] != u.base):
            near[name] = (off, t)
    return {name: t for name, (off, t) in near.items()}


FIRST_BYTES = {('memcmp', 'diff_first'), ('strcmp', 'diff_first')}
WHOLE = ('strspn', 'strcspn')


def run_spread(u):
    if not hasattr(u, '_spread'):
        ranges = [max(v) / min(v) - 1 for v in (same_work(u, prim, scen, n, ks, align) for (prim, scen, n, align), ks in u.thr.items()) if len(v) > 1]
        u._spread = max(ranges) if ranges else 0.0 if math.isnan(u.cell_noise) else u.cell_noise
        try:
            clock = [float(u.facts['clock_ghz.start']), float(u.facts['clock_ghz.end'])]
            u._spread = max(u._spread, max(clock) / min(clock) - 1)
        except (KeyError, ValueError, ZeroDivisionError):
            pass
    return u._spread


def sweep_spread(u):
    if not hasattr(u, '_sweep_spread'):
        ranges = []
        for ks in u.sweeps.values():
            same = [v for k, v in ks.items() if k == u.base or k.startswith(u.pre + 'copy_back=')]
            if len(same) > 1:
                ranges.append(max(same) / min(same) - 1)
        u._sweep_spread = max(ranges) if ranges else run_spread(u)
    return u._sweep_spread


def works(u, prim, scen, n, slot, align=None):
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
        return False
    return True


def same_work(u, prim, scen, n, ks, align=None):
    return [v for k, v in ks.items() if k == u.base or k.startswith(u.pre) and k.count('+') == 1 and k[len(u.pre):].split('=')[0] not in SETTINGS
            and not works(u, prim, scen, n, k[len(u.pre):].split('=')[0], align)]


def setting_at(u, setting, value, prim, scen, n):
    if setting == 'scan_tables':
        felt = scen.startswith('set_') and 3 <= int(scen[4:]) <= 16
        return None if not felt else value if value < n else NEVER
    return value


def point(u, prim, scen, n, ks, slot, tables, align=None):
    if not works(u, prim, scen, n, slot, align) or not all(t in ks for t in tables.values()):
        return None
    if any(settings_of(c)[0] in u.stale_at.get(scen, ()) for c in tables):
        return None
    again = u.twice.get((prim, scen, n, align), {})
    runs = lambda k: again.get(k) or [ks[k]]
    same = [v for k in ks if k == u.base or k.startswith(u.pre) and k.count('+') == 1 and k[len(u.pre):].split('=')[0] not in SETTINGS
            and not works(u, prim, scen, n, k[len(u.pre):].split('=')[0], align) for v in runs(k)]
    work = {}
    for c in tables:
        fn, sets = settings_of(c)
        work[c] = (fn,) + tuple(sorted((k, setting_at(u, k, v, prim, scen, n)) for k, v in sets.items()))
    if len(set(work.values())) < 2:
        return None
    times = {}
    for c, t in tables.items():
        alike = [v for d, x in tables.items() if work[d] == work[c] for v in runs(x)]
        if any(tables[d] == u.base for d in tables if work[d] == work[c]):
            alike += same
        alike.sort()
        times[c] = (alike[0], alike[1] if len(alike) > 1 else None)
    return times


def losses(u, slot, able=None, at=None):
    tables = candidates(u, slot, able, at)
    if len(tables) < 2:
        return {}
    out = {c: {} for c in tables}
    reached = lambda trace: trace not in u.trace_reach or slot in u.trace_reach[trace]
    for p, trace in sorted({(p, trace) for (p, trace, k) in u.traces if k in tables.values()}):
        stand, noise = u.lib.get((trace, 'noop')), u.noise.get(p, float('nan'))
        if not stand or math.isnan(noise) or not all((p, trace, t) in u.traces for t in tables.values()):
            continue
        if not reached(trace):
            continue
        gross = {c: u.traces[(p, trace, t)][0] for c, t in tables.items()}
        best = min(gross.values())
        spread = noise * best
        if best - stand[0] > spread:
            for c in tables:
                out[c]['trace %s' % trace] = ((gross[c] - best - spread) / (best - stand[0]), spread / (best - stand[0]))
    if u.mix and not math.isnan(u.mix_noise) and all(t == u.base or t in u.mix for t in tables.values()) and reached('mixed'):
        r = {c: 1.0 if t == u.base else u.mix[t][0] for c, t in tables.items()}
        for c in tables:
            out[c]['the mixed trace'] = (r[c] / min(r.values()) - 1 - u.mix_noise, u.mix_noise)
    points = collections.defaultdict(lambda: collections.defaultdict(list))
    for (prim, scen, n, align), ks in u.thr.items():
        solved = point(u, prim, scen, n, ks, slot, tables, align)
        if solved:
            points[(prim, scen)][n].append(solved)
    for (prim, scen), by in points.items():
        t = {n: {c: gm([times[c][0] for times in solved]) for c in tables} for n, solved in by.items()}
        gap = {n: {c: max(times[c][1] / times[c][0] - 1 if times[c][1] else float('inf') for times in solved) for c in tables} for n, solved in by.items()}
        spread = lambda n, c: gap[n][c] if max(gap[n].values()) < float('inf') else run_spread(u)
        if (prim, scen) in FIRST_BYTES:
            at = {c: min(t, key=lambda n, c=c: t[n][c]) for c in tables}
            best = min(t[at[c]][c] for c in tables)
            for c in tables:
                out[c]['%s %s' % (prim, scen)] = (t[at[c]][c] / best - 1 - spread(at[c], c), spread(at[c], c))
            continue
        first = min(t)
        for n in sorted(t):
            best = min(t[n].values())
            for c in tables:
                loss = t[n][c] / best - 1
                if slot == prim and prim not in WHOLE and n > first:
                    loss = min(loss, max(0.0, t[first][c] - min(t[first].values())) / best)
                out[c]['%s %s %s%s' % (prim, scen, 'to ' if n <= u.varied else '', size_name(n))] = (loss - spread(n, c), spread(n, c))
    for (prim, mode, n), ks in u.sweeps.items():
        if '.' in slot and all(t in ks for t in tables.values()):
            again = u.sweep_twice[(prim, mode, n)]
            same = sorted(v for k in ks if k == u.base or k.startswith(u.pre + 'copy_back=') for v in again[k])
            runs = {c: same if t == u.base else sorted(again[t]) for c, t in tables.items()}
            best = min(v[0] for v in runs.values())
            twice = all(len(v) > 1 for v in runs.values())
            for c, v in runs.items():
                spread = v[1] / v[0] - 1 if twice else same[-1] / same[0] - 1 if len(same) > 1 else sweep_spread(u)
                out[c]['%s %s %s' % (prim, mode, size_name(n))] = (v[0] / best - 1 - spread, spread)
    return out


def worst(runs, slot, able, at=None, skip=()):
    fields = collections.defaultdict(list)
    for u in runs:
        ls = losses(u, slot, able, at)
        if ls:
            fields[u.name.split('~')[0]].append(ls)
    seen = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(list)))
    for m, each in fields.items():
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
    known = [c for c, r in record.items() if r['machines'] == r['of']]
    pick = None
    if known:
        best = min(known, key=lambda c: (record[c]['worst'], record[c]['mean'], place(c)))
        apart = lambda c, d: record[c].get('spread', 0.0) + record[d].get('spread', 0.0)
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
    record = worst(runs, slot, set(order), at, skip)
    pick = least(record, lambda c: order.index(settings_of(c)[0]))
    return pick or order[0], record


def choose_setting(runs, setting, slots, able):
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
    left, taken, out = dict(chosen), {}, {}
    while left:
        mine = {slot: claims(c[0], c[1], ran.get(slot, {})) for slot, c in left.items()}
        slot = max(left, key=lambda s: sum(mine[s].values()))
        shared = sorted(set(mine[slot]) & set(taken))
        if shared and slot not in out:
            out[slot] = shared
            chosen[slot] = left[slot] = again(slot, shared)
            continue
        taken.update(mine[slot])
        del left[slot]
    for slot, c in chosen.items():
        shared = sorted(k for k in taken if slot not in out and c[0] in c[1] and c[1][c[0]]['losses'].get(k[0], {}).get(k[1], 0.0) > 0
                        and k not in claims(c[0], c[1], ran.get(slot, {})))
        if shared:
            out[slot] = shared
            chosen[slot] = again(slot, shared)
    return out


def places(u):
    out = {}
    for prim in MIX:
        shipped = u.traces.get((prim, prim, 'ours/' + u.config))
        alts = {k.split('/')[1]: v for (p, t, k), v in u.traces.items() if p == prim and t == prim and k.startswith('alt/') and k.endswith('/' + u.config)}
        if shipped and alts and prim in u.noise:
            out[prim] = {place: (v[0] / shipped[0], v[1] / shipped[1]) for place, v in alts.items()}
    return out


def bucket(n):
    return next(name for lo, hi, name in BUCKETS if lo <= n <= hi)


def align_class(align):
    return 'page end' if align.startswith('pe') else 'aligned' if align.split(':')[0] == '0' else 'offset'


def gaps(u):
    mine = 'ours/' + u.config
    groups = collections.defaultdict(lambda: collections.defaultdict(list))
    for (prim, scen, n, align), ks in u.fixed.items():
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


def class_slots(us, solved):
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
        quiet = [j for j in by.values() if j['noise'] <= CLEAN]
        together = not quiet or any(j['best'][0] <= 1 - X for j in quiet) or statistics.mean(max(j['trace_min'], j['trace_med']) for j in quiet) <= 1 - TIE
        if takers & clean and not against and together:
            taken.setdefault(key[:2], []).append(key + (by,))
        elif workers & clean and len(workers) * 2 >= len(by):
            work.append(key + (by,))
        elif takers or workers:
            open_.append(key + (by,))
    best = []
    for (cfg, slot), cands in taken.items():
        cands.sort(key=lambda c: (round(statistics.mean(max(j['trace_min'], j['trace_med']) for j in c[3].values()) / 0.01),
                                  statistics.mean(j['mean'] for j in c[3].values())))
        best.append(cands[0])
        open_ += cands[1:]
    return best, work, open_


def solid(gain, noise):
    return noise == noise and gain >= max(TIE, noise) and (noise <= CLEAN or gain >= 2 * noise)


def class_base(us):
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
        solved[u.name] = {'slots': slots(u), 'whole': whole(u), 'places': places(u), 'gaps': gaps(u)}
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
