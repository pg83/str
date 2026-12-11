#!/usr/bin/env python3
"""Statistical table solver: pools bench runs by CPU kind using 1/SE^2 weighted
least squares per machine, equal machine weights within a kind, and incremental
hysteresis across runs in start-time order.
"""
import collections
import gzip
import lzma
import math
import re
import statistics
from pathlib import Path

UNITS = ('sse2', 'rep', 'sse42', 'avx2', 'evex', 'evex512')
LOOKS = 2
RES_BAND = 0.004
HYSTERESIS = 0.25
NEVER = (1 << 64) - 1


def norm_cand(name):
    """Normalize ELF JCC symbol names (jcc.foo -> foo_jcc) to C identifiers."""
    if name.startswith('jcc.'):
        return name[4:] + '_jcc'
    return name


def machine_of(run_name):
    """Strip .<hash> suffix from a fleet run filename to get the machine slug."""
    return run_name.rsplit('.', 1)[0] if '.' in run_name else run_name


def read_text(path):
    p = Path(path)
    if p.suffix == '.xz':
        return lzma.decompress(p.read_bytes()).decode('utf-8', 'replace')
    if p.suffix == '.gz':
        return gzip.decompress(p.read_bytes()).decode('utf-8', 'replace')
    return p.read_text(errors='replace')


class Run:
    """One parsed bench output file (.txt / .txt.xz / .txt.gz)."""

    def __init__(self, path):
        self.path = Path(path)
        stem = self.path.name
        for ext in ('.xz', '.gz', '.txt'):
            if stem.endswith(ext):
                stem = stem[:-len(ext)]
        self.name = stem
        self.machine = machine_of(stem)
        self.facts = 0
        self.config = ''
        self.started = 0
        self.cands = {}       # slot -> [cand, ...]
        self.winners = {}     # slot -> winner
        self.where = {}       # slot -> where
        self.pairs = collections.defaultdict(list)  # slot -> [(leader, cand, log_ratio, se, runs, verdict, stage), ...]
        self.accept = {}      # what -> dict

        # Keep only the FINAL look of each (slot, stage, leader, cand) comparison!
        last_t = {}
        for line in read_text(path).splitlines():
            parts = line.split(' ')
            if not parts or len(parts[0]) != 1:
                continue
            kind = parts[0]
            kv = dict(p.split('=', 1) for p in parts[1:] if '=' in p)
            if kind == 'H':
                self.facts = int(kv.get('facts', '0'), 0)
                self.config = kv.get('config', '')
            elif kind == 'F' and kv.get('key') == 'started':
                try:
                    self.started = int(kv.get('value', '0'))
                except ValueError:
                    self.started = 0
            elif kind == 'C':
                slot = kv.get('slot', '')
                cstr = kv.get('cands', '')
                if slot and cstr and cstr != '-':
                    self.cands[slot] = [norm_cand(x) for x in cstr.split(',')]
            elif kind == 'T':
                slot = kv.get('slot', '')
                stage = int(kv.get('stage', '1'))
                leader = norm_cand(kv.get('leader', ''))
                cand = norm_cand(kv.get('cand', ''))
                if not slot or not leader or not cand or leader == cand:
                    continue
                last_t[(slot, stage, leader, cand)] = kv
            elif kind == 'W':
                slot = kv.get('slot', '')
                if slot:
                    self.winners[slot] = norm_cand(kv.get('winner', ''))
                    self.where[slot] = kv.get('where', '')
            elif kind == 'A':
                self.accept[kv.get('what', 'cut')] = kv

        for (slot, stage, leader, cand), kv in last_t.items():
            ratio = int(kv['ratio_ppm']) / 1e6
            se = int(kv['se_ppm']) / 1e6 if 'se_ppm' in kv else 0.01
            runs = int(kv.get('runs', '0'))
            verdict = kv.get('verdict', '-')
            self.pairs[slot].append((leader, cand, ratio, se, runs, verdict, stage))


def load_fleet(fleet_dir):
    p = Path(fleet_dir)
    if not p.exists():
        return []
    files = sorted(list(p.glob('*.txt.xz')) + list(p.glob('*.txt.gz')) + list(p.glob('*.txt')))
    return [Run(f) for f in files]


def cand_facts(v):
    base = v.split('+')[0]
    n = v.split('=', 1)[1] if '=' in v else v
    unit = max((i for i, u in enumerate(UNITS) if re.search('_%s(_|$)' % u, base)), default=-1)
    try:
        num = float('inf') if n in ('never', 'SIZE_MAX', str(NEVER)) else float(n)
    except ValueError:
        num = 0.0
    return base.endswith('_jcc'), unit, num


def rank(v, facts, order):
    jcc, unit, num = cand_facts(v)
    base = v.split('+')[0]
    special = 1 if ('_nt_' in base or '_probe_' in base) else 0
    if unit < 0:
        pref = 6
    else:
        erms = 'ERMS' in facts
        zmm = 'ZMM' in facts
        # Prefer widest ISA; prefer evex512 over evex only with ZMM; prefer rep over sse2 only with ERMS.
        table = (5, 4, 3, 2, 1, 0) if zmm else (5, 4, 3, 2, 0, 1)
        if not erms:
            table = (4, 5) + table[2:]
        pref = table[unit]
    idx = order.index(v) if v in order else len(order)
    return jcc != ('JCC' in facts), special, pref, num, idx


def solve_wls(names, rows):
    """Weighted least squares on log-ratios: cost[ch] - cost[ref] = d, weight 1/SE^2."""
    at = {n: i for i, n in enumerate(names[1:])}
    k = len(at)
    if k == 0:
        return {names[0]: 0.0}, lambda i, j: 0.0
    a = [[0.0] * k + [float(i == j) for j in range(k)] for i in range(k)]
    b = [0.0] * k
    for ref, ch, d, se in rows:
        w = 1.0 / max(se, 1e-4) ** 2
        x = collections.Counter()
        if ch in at:
            x[at[ch]] += 1
        if ref in at:
            x[at[ref]] -= 1
        for i, xi in x.items():
            b[i] += w * xi * d
            for j, xj in x.items():
                a[i][j] += w * xi * xj
    for c in range(k):
        p = max(range(c, k), key=lambda r: abs(a[r][c]))
        if abs(a[p][c]) < 1e-12:
            return None
        a[c], a[p] = a[p], a[c]
        piv = a[c][c]
        a[c] = [v / piv for v in a[c]]
        for r in range(k):
            if r != c and a[r][c]:
                f = a[r][c]
                a[r] = [u - f * v for u, v in zip(a[r], a[c])]
    inv = lambda i, j: a[at[i]][k + at[j]] if i in at and j in at else 0.0
    cost = {n: sum(inv(n, m) * b[at[m]] for m in at) for n in names}
    return cost, lambda i, j: inv(i, i) + inv(j, j) - 2.0 * inv(i, j)


class Solver:
    """Pools all runs of one CPU kind and decides every measured slot."""

    def __init__(self, runs, able, facts, res=RES_BAND):
        self.runs = sorted(runs, key=lambda r: (r.started, r.name))
        self.able = able
        self.facts = facts
        self.res = res
        self.pooled = {}  # slot -> (best, close_dict, nrows, nruns, pick)

    def _estimate(self, order, machines, allowed):
        per = []
        for rows in machines.values():
            names, edges = [order[0]], collections.defaultdict(set)
            for ref, ch, _, _ in rows:
                edges[ref].add(ch)
                edges[ch].add(ref)
            for n in names:
                names += [m for m in order if m in edges[n] and m not in names]
            got = solve_wls(names, [r for r in rows if r[0] in names and r[1] in names]) if len(names) > 1 else None
            if got:
                per.append((set(names),) + got)
        names = [n for n in order if n in allowed and per and all(n in s for s, _, _ in per)]
        if not names:
            return None
        # Equal weight per machine within the kind (9dd894d)
        cost = {n: sum(c[n] for _, c, _ in per) / len(per) for n in names}
        best = min(names, key=cost.get)
        return best, {n: (cost[n] - cost[best], math.sqrt(max(sum(v(n, best) for _, _, v in per), 0.0)) / len(per)) for n in names}

    def pick_slot(self, slot, allowed):
        allowed_set = set(allowed)
        # Build canonical candidate order from runs + allowed
        order = []
        for r in self.runs:
            for c in r.cands.get(slot, ()):
                if c in allowed_set and c not in order:
                    order.append(c)
        for c in allowed:
            if c not in order:
                order.append(c)
        if not order:
            return None
        if len(order) == 1:
            return order[0]

        z = statistics.NormalDist().inv_cdf(1.0 - 0.05 / max(1, len(order) - 1) / LOOKS)
        floor = math.log1p(self.res)
        machines = collections.defaultdict(list)
        close = None
        nrows = 0
        nruns = 0
        best = order[0]
        dist = {}

        for r in self.runs:
            rows = [(ref, ch, d, se) for ref, ch, d, se, _, _, _ in r.pairs.get(slot, ())
                    if ref in allowed_set and ch in allowed_set]
            if not rows:
                continue
            machines[r.machine].extend(rows)
            nrows += len(rows)
            nruns += 1
            got = self._estimate(order, machines, allowed_set)
            if not got:
                continue
            best, dist = got
            if close is None:
                close = {n for n, (d, s) in dist.items() if d <= max(floor, z * s)}
            else:
                nxt = set()
                for n, (d, s) in dist.items():
                    bound = max(floor, z * s)
                    mult = (1.0 + HYSTERESIS) if n in close else (1.0 - HYSTERESIS)
                    if d <= mult * bound:
                        nxt.add(n)
                close = nxt | {best}

        if close is None:
            # Fallback to majority of single-run winners if no T lines matched
            wins = [r.winners[slot] for r in self.runs if r.winners.get(slot) in allowed_set]
            if not wins:
                return None
            return min(set(wins), key=lambda w: (-wins.count(w), rank(w, self.facts, order)))

        pick = min(close, key=lambda n: rank(n, self.facts, order))
        self.pooled[slot] = (best, {n: (dist[n][0] * 100.0, dist[n][1] * 100.0) for n in close if n in dist}, nrows, nruns, pick)
        return pick
