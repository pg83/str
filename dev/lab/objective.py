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


def twin(v):
    base, plus, rest = v.partition('+')
    return base.removesuffix('_jcc') + plus + rest


def tau2(rows):
    got, num, den = {}, 0.0, 0
    for ref, ch, d, se in rows:
        if twin(ref) == twin(ch):
            num, den = num + d * d - se * se, den + 1
        elif (ref, twin(ch)) in got:
            e, s = got[(ref, twin(ch))]
            num, den = num + (d - e) ** 2 - se * se - s * s, den + 2
        got[(ref, twin(ch))] = (d, se)
    return max(num / den, 0.0) if den else 0.0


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
        self.facts, self.res, self.pooled, self.tau = facts, res, {}, {}
        for u in sorted(units, key=lambda u: (u.start, u.name)):
            for slot, winner in getattr(u, wins).items():
                if slot in fleet.SETTINGS or winner.split('+')[0] in able.get(slot, ()):
                    self.wins[slot].append(winner)
                    self.order.setdefault(slot, getattr(u, order).get(slot, []))
            for row in getattr(u, paths):
                self.paths[row[0]].append((u.name,) + tuple(row[1:]))
        self.cands = {slot: self.order[slot] for slot in self.wins}

    def pool(self, slot):
        order = self.order[slot]
        runs = collections.defaultdict(list)
        for r in self.paths[slot]:
            if len(r) > 9 and r[1] in order and r[2] in order:
                runs[r[0]].append((r[1], r[2], 100 * math.log1p(r[4] / 100), r[9]))
        self.tau[slot] = {u: math.sqrt(tau2(rs)) for u, rs in runs.items()}
        z = statistics.NormalDist().inv_cdf(1 - 0.05 / (len(order) - 1) / LOOKS)
        floor = 100 * math.log1p(self.res)
        rows, close, best = [], None, None
        for u, rs in runs.items():
            rows += [(ref, ch, d, math.hypot(se, self.tau[slot][u])) for ref, ch, d, se in rs]
            got = reach(order, rows)
            if not got:
                continue
            best, est = got
            lo, hi = (floor, floor) if close is None else (floor * (1 - HYSTERESIS), floor * (1 + HYSTERESIS))
            close = {n: (d, s) for n, (d, s) in est.items() if d <= max(lo, z * s) or n in (close or ()) and d <= max(hi, z * s)}
        if not close:
            return None
        self.pooled[slot] = (best, close, len(rows), len(runs))
        return min(close, key=lambda n: rank(n, self.facts, order))

    def choose(self):
        picks, settings = {}, {}
        for slot, winners in self.wins.items():
            count = collections.Counter(winners)
            top = max(count.values())
            order = self.order[slot]
            picks[slot] = self.pool(slot) or min((w for w in count if count[w] == top), key=lambda w: order.index(w) if w in order else len(order))
        for setting, family in fleet.PLACED.items():
            values = collections.Counter(int(c.split('=')[-1]) for s, c in picks.items() if s.split('.')[0] == family and '+%s=' % setting in c)
            if values:
                top = max(values.values())
                settings[setting] = min(v for v in values if values[v] == top)
        return picks, settings
