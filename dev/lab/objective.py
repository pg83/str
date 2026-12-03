import collections
import math

import fleet

GRID_FROM = 9


def plain(fn):
    return fn[:-4] if fn.endswith('_jcc') else fn


def setting_value(v):
    return str(fleet.NEVER) if v in ('never', 'SIZE_MAX') else str(v)


def large(slot):
    family, _, k = slot.partition('.')
    return bool(k) and int(k) >= GRID_FROM


class Machine:

    def __init__(self, u):
        self.u = u
        self.ran = {s: plain(v) for s, v in u.table.items()}
        self.ran.update({s: setting_value(v) for s, v in u.params.items() if s in fleet.SETTINGS})
        rows = collections.defaultdict(dict)

        def calls(key, what):
            trace = 'mixed' if key[0] == 'mixed' else key[1]
            return what in fleet.SETTINGS or trace not in u.trace_reach or what in u.trace_reach[trace]

        def put(key, k, delta):
            if not k.startswith(u.pre) or k.count('+') != 1:
                return
            what, value = k[len(u.pre):].split('=', 1)
            if what not in self.ran or value == 'stub' or large(what) or what in fleet.PLACED or not calls(key, what):
                return
            value = setting_value(value) if what in fleet.SETTINGS else plain(value)
            if value != self.ran[what] and math.isfinite(delta) and delta > -1:
                rows[key][(what, value)] = math.log1p(delta)

        if u.trace_paired:
            for (prim, trace, k), (med, half) in u.trace_paired.items():
                key = ('mixed',) if (prim, trace) == ('lib', 'mixed') else None if prim == 'lib' else ('trace', trace)
                if key:
                    put(key, k, med)
        else:
            for (prim, trace, k), v in u.traces.items():
                base = u.traces.get((prim, trace, u.base))
                if base:
                    put(('trace', trace), k, v[0] / base[0] - 1)
            for k, r in u.mix.items():
                put(('mixed',), k, r[1] - 1)
        self.keys = sorted(rows)
        self.deltas = [rows[key] for key in self.keys]
        self.of = collections.defaultdict(list)
        for i, ds in enumerate(self.deltas):
            for s in {s for (s, v) in ds}:
                self.of[s].append(i)
        self.values = {}
        for s, at in self.of.items():
            common = None
            for i in at:
                got = {v for (t, v) in self.deltas[i] if t == s}
                common = got if common is None else common & got
            self.values[s] = common | {self.ran[s]}

    def part(self, i, s, v):
        return 0.0 if v == self.ran.get(s) else self.deltas[i].get((s, v), 0.0)

    def setup(self, t):
        self.t = dict(t)
        self.p = [0.0] * len(self.keys)
        for s, v in t.items():
            for i in self.of.get(s, ()):
                self.p[i] += self.part(i, s, v)

    def change(self, s, v):
        return sum(self.part(i, s, v) - self.part(i, s, self.t[s]) for i in self.of.get(s, ())) / max(1, len(self.keys))

    def mean(self):
        return sum(self.p) / len(self.p) if self.p else 0.0

    def move(self, s, v):
        for i in self.of.get(s, ()):
            self.p[i] += self.part(i, s, v) - self.part(i, s, self.t[s])
        self.t[s] = v

    def worst_row(self):
        return self.keys[max(range(len(self.keys)), key=self.p.__getitem__)] if self.keys else None


class Kind:

    def __init__(self, units, able):
        self.machines = [Machine(u) for u in units]
        self.choices = {}
        for s in sorted({s for m in self.machines for s in m.of}):
            if s not in fleet.SETTINGS and s not in able:
                continue
            vals = None
            for m in self.machines:
                if s in m.of:
                    vals = m.values[s] if vals is None else vals & m.values[s]
            vals = sorted(v for v in vals if s in fleet.SETTINGS or v in able[s])
            if len(vals) > 1:
                self.choices[s] = vals

    def score(self, s, v):
        return sum(m.change(s, v) for m in self.machines if s in m.of) / len(self.machines)

    def optimize(self, start):
        t = {s: start[s] if start.get(s) in vals else vals[0] for s, vals in self.choices.items()}
        for m in self.machines:
            m.setup(t)
        for _ in range(50):
            moved = False
            for s in sorted(self.choices):
                rating = {v: self.score(s, v) for v in self.choices[s] if v != t[s]}
                pick = min(rating, key=rating.get) if rating else None
                if pick is not None and rating[pick] < -1e-12:
                    t[s] = pick
                    for m in self.machines:
                        m.move(s, pick)
                    moved = True
            if not moved:
                break
        return t, sum(m.mean() for m in self.machines) / len(self.machines)

    def report(self):
        return [(m.u.name, math.exp(m.mean()), len(m.keys), m.worst_row()) for m in self.machines]


class Grid:

    def __init__(self, units, able):
        self.points = collections.defaultdict(list)
        for u in units:
            for (fam, cls), ks in u.grid.items():
                slot = '%s.%d' % (fam, cls)
                got = {k: math.log(v) for k, v in ks.items() if v > 0 and plain(k.split('+')[0]) in able.get(slot, ())}
                if got:
                    self.points[slot].append(got)
        self.cands = {}
        for slot, points in self.points.items():
            common = set(points[0])
            for got in points[1:]:
                common &= set(got)
            if len(common) > 1:
                self.cands[slot] = sorted(common)

    def rating(self, slot, cand):
        return sum(got[cand] for got in self.points[slot]) / len(self.points[slot])

    def choose(self):
        picks, settings = {}, {}
        placed = {family: setting for setting, family in fleet.PLACED.items()}
        for family in sorted({s.split('.')[0] for s in self.cands}):
            slots = [s for s in self.cands if s.split('.')[0] == family]
            setting = placed.get(family)
            tagged = lambda c: setting and '+%s=' % setting in c
            values = sorted({int(c.split('=')[-1]) for s in slots for c in self.cands[s] if tagged(c)})
            options = lambda s, v: [c for c in self.cands[s] if not tagged(c) or v is not None and c.endswith('=%d' % v)]
            total = lambda v: sum(min(self.rating(s, c) for c in options(s, v)) for s in slots if options(s, v))
            best = min(values, key=total) if values else None
            for s in slots:
                picks[s] = min(options(s, best) or self.cands[s], key=lambda c: self.rating(s, c))
            if best is not None and any(tagged(picks[s]) for s in slots):
                settings[setting] = best
        return picks, settings
