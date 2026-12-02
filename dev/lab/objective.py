import collections
import math

import fleet


def plain(fn):
    return fn[:-4] if fn.endswith('_jcc') else fn


def setting_value(v):
    return str(fleet.NEVER) if v in ('never', 'SIZE_MAX') else str(v)


class Machine:

    def __init__(self, u):
        self.u = u
        self.ran = {s: plain(v) for s, v in u.table.items()}
        self.ran.update({s: setting_value(v) for s, v in u.params.items() if s in fleet.SETTINGS})
        rows = collections.defaultdict(dict)

        def holders(what):
            family = fleet.PLACED[what]
            return {s for s, fn in u.table.items() if s.startswith(family + '.') and plain(fn) in fleet.SETTINGS[what]}

        def calls(key, what):
            slots = holders(what) if what in fleet.PLACED else {what}
            if key[0] == 'cell':
                prim, scen, n, align = key[1:]
                if what in fleet.SETTINGS and what not in fleet.PLACED:
                    return fleet.setting_at(u, what, 0, prim, scen, n) is not None
                return any(fleet.works(u, prim, scen, n, s, align) for s in slots)
            if key[0] in ('trace', 'mixed'):
                trace = 'mixed' if key[0] == 'mixed' else key[1]
                if what in fleet.SETTINGS and what not in fleet.PLACED:
                    return True
                return trace not in u.trace_reach or any(s in u.trace_reach[trace] for s in slots)
            if key[0] == 'sweep' and what in fleet.PLACED:
                return '%s.%d' % (fleet.PLACED[what], (key[3] - 1).bit_length() - 1) in slots
            return True

        def put(key, k, delta):
            if not k.startswith(u.pre) or k.count('+') != 1:
                return
            what, value = k[len(u.pre):].split('=', 1)
            if what not in self.ran or value == 'stub' or not calls(key, what):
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
        for kind, pairs, mins in (('cell', u.paired, u.thr), ('sweep', u.sweep_paired, u.sweeps)):
            if any(pairs.values()):
                for key, ks in pairs.items():
                    for k, v in ks.items():
                        put((kind,) + key, k, v[0])
            else:
                for key, ks in mins.items():
                    base = ks.get(u.base)
                    for k, v in ks.items():
                        if base:
                            put((kind,) + key, k, v / base - 1)
        self.keys = sorted(rows)
        self.index = {key: i for i, key in enumerate(self.keys)}
        self.deltas = [rows[key] for key in self.keys]
        self.mixed = self.index.get(('mixed',))
        self.traces = [i for i, key in enumerate(self.keys) if key[0] == 'trace']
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

    def setup(self, t, choices):
        self.t = dict(t)
        self.p = [0.0] * len(self.keys)
        for s, v in t.items():
            for i in self.of.get(s, ()):
                self.p[i] += self.part(i, s, v)
        self.best = [0.0] * len(self.keys)
        for i, ds in enumerate(self.deltas):
            gain = collections.defaultdict(float)
            for (s, v), d in ds.items():
                if v in choices.get(s, ()):
                    gain[s] = min(gain[s], d)
            self.best[i] = sum(gain.values())
        self.reorder()

    def reorder(self):
        self.ratio = [self.best[i] - self.p[i] for i in range(len(self.keys))]
        self.order = sorted(range(len(self.keys)), key=self.ratio.__getitem__)
        self.logsum = sum(self.p[i] for i in self.traces)

    def terms(self, s=None, v=None):
        if s is None:
            out = []
            if self.mixed is not None:
                out.append(-self.p[self.mixed])
            if self.traces:
                out.append(-self.logsum / len(self.traces))
            if self.keys:
                out.append(self.ratio[self.order[0]])
            return out
        affected = self.of.get(s, ())
        new = {i: self.p[i] - self.part(i, s, self.t[s]) + self.part(i, s, v) for i in affected}
        out = []
        if self.mixed is not None:
            out.append(-new.get(self.mixed, self.p[self.mixed]))
        if self.traces:
            out.append(-(self.logsum + sum(new[i] - self.p[i] for i in self.traces if i in new)) / len(self.traces))
        if new:
            out.append(min(self.best[i] - q for i, q in new.items()))
        return out

    def move(self, s, v):
        for i in self.of.get(s, ()):
            self.p[i] += self.part(i, s, v) - self.part(i, s, self.t[s])
        self.t[s] = v
        self.reorder()

    def worst_row(self):
        return self.keys[self.order[0]] if self.order else None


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

    def score(self, s=None, v=None):
        total, n = 0.0, 0
        for m in self.machines:
            if s is not None and s not in m.of:
                continue
            ts = m.terms(s, v)
            if ts:
                total += sum(ts) / len(ts)
                n += 1
        return total / n if n else 0.0

    def optimize(self, start):
        t = {s: start[s] if start.get(s) in vals else vals[0] for s, vals in self.choices.items()}
        for m in self.machines:
            m.setup(t, self.choices)
        for _ in range(50):
            moved = False
            for s in sorted(self.choices):
                here = self.score(s, t[s])
                pick, got = t[s], here
                for v in self.choices[s]:
                    if v != t[s]:
                        g = self.score(s, v)
                        if g > got + 1e-12:
                            pick, got = v, g
                if pick != t[s]:
                    t[s] = pick
                    for m in self.machines:
                        m.move(s, pick)
                    moved = True
            if not moved:
                break
        return t, self.score()

    def report(self):
        out = []
        for m in self.machines:
            ts = [math.exp(x) for x in m.terms()]
            out.append((m.u.name, ts, m.worst_row()))
        return out
