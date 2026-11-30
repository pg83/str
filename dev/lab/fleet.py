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
MODES = ('warm', 'cold', 'l3', 'warm_skew')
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
        if cpu == 'main':
            for prim, scen, regime, n, align, k, v in run.matrix:
                if regime == 'thr' and v > 0:
                    at = self.thr[(prim, scen, n, align)]
                    at[k] = min(v, at.get(k, v))
                    self.twice[(prim, scen, n, align)][k].append(v)
            for prim, mode, n, k, v in run.sweeps:
                if v > 0:
                    self.sweeps[(prim, mode, n)][k] = v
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


THRESHOLD_SLOTS = ('copy_huge', 'fill_huge')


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
        if slot in THRESHOLD_SLOTS or family_of(fn) == family_of(u.table.get(slot, '')):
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
        felt = scen.startswith('set_') and int(scen[4:]) <= 16
        return None if not felt else value if value < n else NEVER
    return value


def point(u, prim, scen, n, ks, slot, tables, align=None):
    if not works(u, prim, scen, n, slot, align) or not all(t in ks for t in tables.values()):
        return None
    if any(settings_of(c)[0] in u.stale_at.get(scen, ()) for c in tables):
        return None
    same = same_work(u, prim, scen, n, ks, align)
    work = {}
    for c in tables:
        fn, sets = settings_of(c)
        work[c] = (fn,) + tuple(sorted((k, setting_at(u, k, v, prim, scen, n)) for k, v in sets.items()))
    if len(set(work.values())) < 2:
        return None
    times = {}
    for c, t in tables.items():
        alike = [ks[x] for d, x in tables.items() if work[d] == work[c]]
        if any(tables[d] == u.base for d in tables if work[d] == work[c]):
            alike += same
        times[c] = min(alike)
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
    spread = run_spread(u)
    for (prim, scen), by in points.items():
        t = {n: {c: gm([times[c] for times in solved]) for c in tables} for n, solved in by.items()}
        if (prim, scen) in FIRST_BYTES:
            least_ = {c: min(t[n][c] for n in t) for c in tables}
            for c in tables:
                out[c]['%s %s' % (prim, scen)] = (least_[c] / min(least_.values()) - 1 - spread, spread)
            continue
        first = min(t)
        for n in sorted(t):
            best = min(t[n].values())
            for c in tables:
                loss = t[n][c] / best - 1
                if slot == prim and prim not in WHOLE and n > first:
                    loss = min(loss, max(0.0, t[first][c] - min(t[first].values())) / best)
                out[c]['%s %s %s' % (prim, scen, size_name(n))] = (loss - spread, spread)
    for (prim, mode, n), ks in u.sweeps.items():
        if slot in THRESHOLD_SLOTS and all(t in ks for t in tables.values()):
            for c, t in tables.items():
                out[c]['%s %s %s' % (prim, mode, size_name(n))] = (ks[t] / min(ks[x] for x in tables.values()) - 1 - spread, spread)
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


NT_FROM = 1 << 20
COPY = {'loop': ['copy_huge=copy_huge_avx2%s+rep=never+nt=never'], 'rep': ['copy_huge=copy_huge_avx2%s+rep=4k+nt=never'],
        'nt': ['copy_huge=copy_huge_avx2%s+rep=never+nt=1m'], 'loop64': ['copy_huge=copy_huge_evex512%s+rep=never'], 'loop16': ['copy_huge=copy_huge_sse2']}
FILL = {'loop': ['fill_huge=fill_huge_avx2%s+rep=never', 'fill_huge=fill_huge_sse2'],
        'rep': ['fill_huge=fill_huge_avx2%s+rep=4k+nt=never', 'fill_huge=fill_huge_avx2%s+nt=never', 'fill_huge=fill_huge_rep%s'],
        'nt': ['fill_huge=fill_huge_avx2%s+rep=4k+nt=1m', 'fill_huge=fill_huge_avx2%s+nt=1m']}
KERNELS = {'memcpy': {'copy_huge_avx2': ('loop', 1, 1), 'copy_huge_evex512': ('loop64', 1, 0), 'copy_huge_sse2': ('loop16', 0, 0)},
           'memset': {'fill_huge_avx2': ('loop', 1, 1), 'fill_huge_rep': ('loop', 1, 0)}}


class Sweep:

    def __init__(self, u, prim):
        self.u, self.prim = u, prim
        self.sizes = sorted({n for (p, m, n) in u.sweeps if p == prim})
        self.modes = [m for m in MODES if any((prim, m, n) in u.sweeps for n in self.sizes)]
        self.cells = [(m, n) for m in self.modes for n in self.sizes if (prim, m, n) in u.sweeps]
        self.methods, self.names = {}, {}
        for method, names in (COPY if prim == 'memcpy' else FILL).items():
            for name in (n % pad if '%s' in n else n for n in names for pad in ('', '_jcc')):
                c = self.curve(u.pre + name)
                if c and method not in self.methods:
                    self.methods[method], self.names[method] = c, name
        own = 'loop16' if prim == 'memcpy' else 'loop'
        if own not in self.methods and u.table.get(THRESHOLD_SLOTS[prim == 'memset'], '').endswith('_sse2'):
            self.methods[own], self.names[own] = self.curve(u.base), 'what ran'
        self.methods = {k: v for k, v in self.methods.items() if v}
        self.best = {c: min(v[c] for k, v in self.methods.items() if k != 'nt' or c[1] >= NT_FROM) for c in self.cells} if self.methods else {}
        self.ok = 'rep' in self.methods and len(self.methods) > 1

    def curve(self, name):
        c = {(m, n): self.u.sweeps[(self.prim, m, n)][name] for m, n in self.cells if name in self.u.sweeps.get((self.prim, m, n), {})}
        return c if c and len(c) == len(self.cells) else None

    def kernels(self):
        return [k for k, (loop, rep, nt) in KERNELS[self.prim].items() if loop in self.methods]

    def regrets(self, kernel, a, nt, skew):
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
    here = [r for r in regrets if r[1] != 'cold'] or [(1.0, '-', 0)]
    cold = [r for r in regrets if r[1] == 'cold'] or [(1.0, '-', 0)]
    w, c = max(here), max(cold)
    return {'worst': w[0], 'where': '%s %s' % (w[1], size_name(w[2])), 'cold': c[0], 'cold_where': size_name(c[2]), 'mean': gm([r[0] for r in regrets])}


def rank(per):
    over = max(v['worst'] for v in per) - 1 - X
    return (max(0, math.ceil(over / TIE)), round(max(v['cold'] for v in per) / TIE), round(gm([v['mean'] for v in per]) / 0.005))


def setting(sweeps):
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
            nts += [n for n in reversed(grid) if NT_FROM <= n < math.inf]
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
                    options.append((rank(per), -i, a))
                picked.append(min(options)[2])
            a, a_skew = picked[0], picked[1] if picked[1] is not None else picked[0]
            per = {s.u.name: summary(s.regrets(kernel, a, nt, False) + s.regrets(kernel, a_skew, nt, True)) for s in sweeps}
            key = rank(list(per.values())) + (nt != math.inf, kernel != list(KERNELS[prim])[0])
            if found is None or key < found[0]:
                found = (key, {'kernel': kernel, 'rep': a, 'rep_skew': a_skew if any('warm_skew' in s.modes for s in sweeps) else None, 'nt': nt, 'runs': per})
    return found[1] if found else None


def setting_of(u, prim, table):
    slot = 'fill_huge' if prim == 'memset' else 'copy_huge'
    if not table.startswith(u.pre + slot + '=') or '+rep=' not in table:
        return None
    size = lambda t: math.inf if t == 'never' else int(t)
    parts = dict(x.split('=', 1) for x in table[len(u.pre):].split('+'))
    nt = math.inf if parts['nt'] == 'never' else ('llc', int(parts['nt'].split('/')[0]) / 256)
    return family_of(parts[slot]), size(parts['rep']), size(parts['skew']) if 'skew' in parts else None, nt


def trace_settings(u, prim):
    gross = collections.defaultdict(dict)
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
    left = list(vectors)
    for i in range(min(len(v) for v in vectors.values())):
        if len(left) < 2:
            break
        best = min(left, key=lambda c: vectors[c][i][0])
        left = [c for c in left if vectors[c][i][0] - vectors[best][i][0] <= vectors[c][i][1] + vectors[best][i][1]]
    return min(left, key=order)


def choose_thresholds(runs, prim, able):
    sweeps = [s for s in (Sweep(u, prim) for u in runs) if s.ok]
    if prim == 'memset' and 'fill_huge_avx2' in able:
        sweeps = [s for s in sweeps if s.names.get('loop', '').startswith('fill_huge=fill_huge_avx2')]
    kernels = [k for k in KERNELS[prim] if k in able and KERNELS[prim][k][1] and sweeps and all(k in s.kernels() for s in sweeps)]
    if not kernels:
        return None
    grid = sorted({n for s in sweeps for n in s.sizes}) + [math.inf]
    spread = {s.u.name: run_spread(s.u) for s in sweeps}
    skews = any('warm_skew' in s.modes for s in sweeps)
    traced = {s.u.name: t for s, t in ((s, trace_settings(s.u, prim)) for s in sweeps) if t}

    def conditions(kernel, a, a_skew, nt, parts=(False, True)):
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

    late = lambda x: (kernels.index(x[0]), -x[1], -(x[2] or 0), x[3] != math.inf, -x[3][1] if x[3] != math.inf else 0)
    if traced:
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
        nts = [math.inf]
        if has_nt and all('nt' in s.methods for s in sweeps) and all(s.u.llc for s in sweeps):
            nts += [('llc', f) for f in (2.0, 1.0, 0.75, 0.5, 0.25, 0.125)]
        for nt in nts:
            a = min(((judged(kernel, a, a, nt, (False,))[::2], -i, a) for i, a in enumerate(grid)))[2]
            a_skew = min(((judged(kernel, a, x, nt, (True,))[::2], -i, x) for i, x in enumerate(grid) if x >= a))[2] if skews else a
            worst_, where, mean, per = judged(kernel, a, a_skew, nt)
            key = (worst_, mean, nt != math.inf, kernels.index(kernel))
            if found is None or key < found[0]:
                found = (key, (kernel, a, a_skew, nt))
    return record(*found[1]) if found else None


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
            able = [s for s in sweeps if not s.u.cell_noise > X]
            both = setting(able or sweeps)
            row[what] = None
            if not both:
                continue
            for s in sweeps:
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
