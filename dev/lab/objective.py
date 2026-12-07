import collections
import math
import re
import statistics

import fleet

GRID_FROM = 9


def setting_value(v):
    return str(fleet.NEVER) if v in ('never', 'SIZE_MAX') else str(v)


def large(slot):
    family, _, k = slot.partition('.')
    return bool(k) and int(k) >= GRID_FROM


UNITS = ('sse2', 'rep', 'sse42', 'avx2', 'evex', 'evex512')
LOOKS = 5
HYSTERESIS = 0.5


def cand_facts(v):
    base = v.split('+')[0]
    n = v.split('=', 1)[1] if '=' in v else v
    unit = max((i for i, u in enumerate(UNITS) if re.search('_%s(_|$)' % u, base)), default=-1)
    try:
        num = float('inf') if n == 'never' else float(n)
    except ValueError:
        num = 0.0
    return base.endswith('_jcc'), unit, num


def rank(v, facts, order):
    jcc, unit, num = cand_facts(v)
    pref = 6 if unit < 0 else ((5, 4, 3, 2, 1, 0) if 'ZMM' in facts else (5, 4, 3, 2, 0, 1))[unit]
    return jcc != ('JCC' in facts), pref, num, order.index(v)


def solve(names, rows):
    at = {n: i for i, n in enumerate(names[1:])}
    k = len(at)
    a = [[0.0] * k + [float(i == j) for j in range(k)] for i in range(k)]
    b = [0.0] * k
    for ref, ch, d, se in rows:
        w = 1 / max(se, 1e-4) ** 2
        x = collections.Counter()
        x[at.get(ch)] += 1
        x[at.get(ref)] -= 1
        x.pop(None, None)
        for i, xi in x.items():
            b[i] += w * xi * d
            for j, xj in x.items():
                a[i][j] += w * xi * xj
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(a[r][c]))
        if abs(a[p][c]) < 1e-12:
            return None
        a[c], a[p] = a[p], a[c]
        a[c] = [v / a[c][c] for v in a[c]]
        for r in range(k):
            if r != c and a[r][c]:
                a[r] = [u - a[r][c] * v for u, v in zip(a[r], a[c])]
    inv = lambda i, j: a[at[i]][k + at[j]] if i in at and j in at else 0.0
    cost = {n: sum(inv(n, m) * b[at[m]] for m in at) for n in names}
    return cost, lambda i, j: inv(i, i) + inv(j, j) - 2 * inv(i, j)


def reach(order, rows):
    names, edges = [order[0]], collections.defaultdict(set)
    for ref, ch, _, _ in rows:
        edges[ref].add(ch)
        edges[ch].add(ref)
    for n in names:
        names += [m for m in order if m in edges[n] and m not in names]
    got = solve(names, [r for r in rows if r[0] in names]) if len(names) > 1 else None
    if not got:
        return None
    cost, var = got
    best = min(names, key=cost.get)
    return best, {n: (cost[n] - cost[best], math.sqrt(max(var(n, best), 0))) for n in names}


class Tournament:

    def __init__(self, units, able, wins, order, paths, facts, res):
        self.wins = collections.defaultdict(list)
        self.order, self.paths = {}, collections.defaultdict(list)
        self.facts, self.res, self.pooled = facts, res, {}
        for u in sorted(units, key=lambda u: (u.start, u.name)):
            for slot, winner in getattr(u, wins).items():
                if slot in fleet.SETTINGS or winner.split('+')[0] in able.get(slot, ()):
                    self.wins[slot].append(winner)
                    self.order.setdefault(slot, getattr(u, order).get(slot, []))
            for row in getattr(u, paths):
                self.paths[row[0]].append((u.name,) + tuple(row[1:]))
        self.cands = {slot: self.order[slot] for slot in self.wins}

    def estimate(self, order, machines, allowed):
        per = []
        for rows in machines.values():
            names, edges = [order[0]], collections.defaultdict(set)
            for ref, ch, _, _ in rows:
                edges[ref].add(ch)
                edges[ch].add(ref)
            for n in names:
                names += [m for m in order if m in edges[n] and m not in names]
            got = solve(names, [r for r in rows if r[0] in names]) if len(names) > 1 else None
            if got:
                per.append((set(names),) + got)
        names = [n for n in order if n in allowed and per and all(n in s for s, _, _ in per)]
        if not names:
            return None
        cost = {n: sum(c[n] for _, c, _ in per) / len(per) for n in names}
        best = min(names, key=cost.get)
        return best, {n: (cost[n] - cost[best], math.sqrt(max(sum(v(n, best) for _, _, v in per), 0)) / len(per)) for n in names}

    def replay(self, slot, allowed):
        order = self.order[slot]
        runs = collections.defaultdict(list)
        for r in self.paths[slot]:
            if len(r) > 9 and r[1] in order and r[2] in order:
                runs[r[0]].append((r[1], r[2], 100 * math.log1p(r[4] / 100), r[9]))
        z = statistics.NormalDist().inv_cdf(1 - 0.05 / (len(order) - 1) / LOOKS)
        floor = 100 * math.log1p(self.res)
        machines, close, steps, nrows = collections.defaultdict(list), None, [], 0
        for i, (u, rows) in enumerate(runs.items()):
            machines[u.split('~')[0]] += rows
            nrows += len(rows)
            got = self.estimate(order, machines, set(allowed))
            if not got:
                steps.append(None)
                continue
            best, est = got
            h = 0 if close is None else HYSTERESIS
            band = lambda s: max(floor, z * s)
            close = {n: (d, s) for n, (d, s) in est.items() if d <= (1 - h) * band(s) or n in (close or ()) and d <= (1 + h) * band(s)}
            steps.append((min(close, key=lambda n: rank(n, self.facts, order)), best, close, est, nrows, i + 1))
        return steps

    def setting(self, setting, slots, values):
        allow = lambda s, v: [c for c in self.order[s] if '+%s=' % setting not in c or c.endswith('+%s=%d' % (setting, v))]
        full = {s: self.replay(s, self.order[s]) for s in slots}
        by = {v: {s: self.replay(s, allow(s, v)) for s in slots} for v in values}
        z = statistics.NormalDist().inv_cdf(1 - 0.05 / max(len(values) - 1, 1) / LOOKS)
        floor = 100 * math.log1p(self.res)
        close = None
        for k in range(max(len(st) for st in full.values())):
            tot, var = dict.fromkeys(values, 0.0), dict.fromkeys(values, 0.0)
            for v in values:
                for s in slots:
                    a, b = by[v][s], full[s]
                    if k < len(a) and a[k] and k < len(b) and b[k]:
                        d, se = b[k][3].get(a[k][0], (0.0, 0.0))
                        tot[v] += d
                        var[v] += se * se
            vb = min(values, key=lambda v: (tot[v], v))
            h = 0 if close is None else HYSTERESIS
            band = lambda v: max(floor, z * math.sqrt(var[v] + var[vb]))
            close = {v for v in values if tot[v] - tot[vb] <= (1 - h) * band(v) or v in (close or ()) and tot[v] - tot[vb] <= (1 + h) * band(v)}
        return min(close), by

    def choose(self):
        picks, settings, steps = {}, {}, {}
        for setting, family in fleet.PLACED.items():
            slots = [s for s in self.wins if s.split('.')[0] == family]
            values = sorted({int(c.split('=')[-1]) for s in slots for c in self.order[s] if '+%s=' % setting in c})
            if not values:
                continue
            settings[setting], by = self.setting(setting, slots, values)
            steps.update(by[settings[setting]])
        for slot, winners in self.wins.items():
            st = [x for x in (steps[slot] if slot in steps else self.replay(slot, self.order[slot])) if x]
            if st:
                pick, best, close, _, nrows, nruns = st[-1]
                picks[slot] = pick
                self.pooled[slot] = (best, close, nrows, nruns)
            else:
                count = collections.Counter(winners)
                top = max(count.values())
                order = self.order[slot]
                picks[slot] = min((w for w in count if count[w] == top), key=lambda w: order.index(w) if w in order else len(order))
        return picks, settings
