#!/usr/bin/env python3
"""Statistical table solver: pools bench runs by CPU kind using 1/SE^2 weighted
least squares per machine, equal machine weights within a kind, and incremental
hysteresis across runs in start-time order.
"""
import collections
import gzip
import hashlib
import lzma
import math
import re
import statistics
from pathlib import Path

UNITS = ('sse2', 'rep', 'sse42', 'avx2', 'evex', 'evex512')
FORMAT_VER = 3
GLIBC_SUFFIX = '_glibc'
SZ_SUFFIX = '_sz'
# Retired size-class kernels still present in historical fleet probes: kept as
# bridge nodes while solving the paired WLS graph, then excluded from outputs.
RETIRED_PREFIXES = ('copy_no_ntb_', 'copy_ob_ls_')
LOOKS = 2
RES_BAND = 0.004
HYSTERESIS = 0.25
NEVER = (1 << 64) - 1
REQUIRED_META = (
    'format_ver', 'code_sig', 'ours_sig', 'glibc_sig', 'workload_sig',
    'started', 'vendor', 'eax1', 'ecx1', 'ebx7', 'ecx7', 'edx7', 'eax7_1', 'eax1a',
    'ecx81', 'eax821', 'l1d_kb', 'l2_kb', 'l3_kb', 'l3_sharing', 'cache_flags',
    'fsrm', 'fsrs', 'fzrm', 'l3_incl',
)

_SIGS_MEM_CACHE = {}


def is_glibc(name):
    return name.endswith(GLIBC_SUFFIX)


def is_sz(name):
    return name.endswith(SZ_SUFFIX)


def is_external(name):
    return is_glibc(name) or is_sz(name)


def is_retired(name):
    return name.startswith(RETIRED_PREFIXES)


def _compiler_source_fingerprint(root):
    """Fast fingerprint of compiler + .sk sources used ONLY to cache automatic sigs extraction."""
    r = Path(root).resolve()
    h = hashlib.sha256()
    paths = []
    for p in sorted(r.glob('*.sk')):
        if p.name != 'configs.sk' and not p.is_symlink() and p.is_file():
            paths.append(p)
    for rel in ('dev/phases.json', 'dev/profiles.json', 'dev/strcc.py', 'dev/encode.py', 'dev/x86.py', 'dev/elf.py', 'dev/lab/sigs.py'):
        p = r / rel
        if p.is_file():
            paths.append(p)
    for p in sorted((r / 'dev/opt').glob('*.py')):
        if p.is_file():
            paths.append(p)
    for p in paths:
        rel = p.relative_to(r).as_posix().encode()
        data = p.read_bytes()
        h.update(rel)
        h.update(b'\0')
        h.update(str(len(data)).encode())
        h.update(b'\0')
        h.update(data)
    return h.hexdigest()


def load_kernel_sigs(root, sigs_path=None):
    """Return machine-code kernel signature manifest for the current repo.

    When sigs_path is given (e.g. from build.py's our_sigs/lab_sigs node), reads it directly.
    Otherwise builds/caches machine-code hashes from a bootstrap libstr.a (+ sysroot libc.a if present).
    """
    import json
    if sigs_path is not None:
        return json.loads(Path(sigs_path).read_text())
    r = Path(root).resolve()
    libc_p = r / '.build/lab/sysroot/usr/lib/libc.a'
    libc_key = (libc_p.stat().st_size, libc_p.stat().st_mtime_ns) if libc_p.is_file() else None
    libsz_p = r / '.build/lab/libsz.a'
    libsz_key = (libsz_p.stat().st_size, libsz_p.stat().st_mtime_ns) if libsz_p.is_file() else None
    src_fp = _compiler_source_fingerprint(r)
    mkey = (str(r), src_fp, libc_key, libsz_key)
    if mkey in _SIGS_MEM_CACHE:
        return _SIGS_MEM_CACHE[mkey]

    cache_file = r / '.build/sigs_auto_cache.json'
    if cache_file.is_file():
        try:
            cached = json.loads(cache_file.read_text())
            if (cached.get('_src_fp') == src_fp
                    and cached.get('_libc_key') == (list(libc_key) if libc_key else None)
                    and cached.get('_libsz_key') == (list(libsz_key) if libsz_key else None)):
                manifest = cached['manifest']
                _SIGS_MEM_CACHE[mkey] = manifest
                return manifest
        except (OSError, ValueError, KeyError):
            pass

    import subprocess
    import sys as _sys
    import tempfile
    here = Path(__file__).resolve().parent
    if str(here) not in _sys.path:
        _sys.path.insert(0, str(here))
    import sigs as sigs_mod
    with tempfile.TemporaryDirectory() as tmp:
        td = Path(tmp)
        cfg = td / 'configs.sk'
        liba = td / 'libstr.a'
        subprocess.run([_sys.executable, str(r / 'dev/rules.py'), '--bootstrap', '-o', str(cfg)], check=True, stdout=subprocess.DEVNULL)
        subprocess.run([
            _sys.executable, str(r / 'dev/strcc.py'), str(r), '-D', 'STR_TEST',
            '-I', str(cfg), '-o', str(liba), '--out', str(td / 'post'),
        ], check=True, stdout=subprocess.DEVNULL)
        manifest, _, _, _ = sigs_mod.build_manifest(liba, libc_p if libc_key else None, libsz_p if libsz_key else None)
    try:
        cache_file.parent.mkdir(parents=True, exist_ok=True)
        cache_file.write_text(json.dumps({
            '_src_fp': src_fp,
            '_libc_key': list(libc_key) if libc_key else None,
            '_libsz_key': list(libsz_key) if libsz_key else None,
            'manifest': manifest,
        }) + '\n')
    except OSError:
        pass
    _SIGS_MEM_CACHE[mkey] = manifest
    return manifest


def l3_share_kb_of(l2_kb, l3_kb, l3_sharing, ecx1, is_intel=False):
    """Matches l3_share_kb_of() + Intel HV l3_sharing refinement in dispatch.sk bit-for-bit."""
    kb = int(l3_kb)
    if kb:
        if (int(ecx1) >> 31) & 1:
            if kb >= 8192:
                div = max(8, int(l3_sharing)) if (is_intel and int(l3_sharing) > 8) else 8
                kb //= div
        elif int(l3_sharing) > 0:
            kb //= int(l3_sharing)
    if kb < int(l2_kb):
        kb = int(l2_kb)
    return kb


def log2_kb_bytes(kb, fallback):
    """Nearest power-of-two log2(kb * 1024); matches log2_kb_bytes() in dispatch.sk."""
    if not kb or kb <= 0:
        return fallback
    b = int(kb) << 10
    return (b + (b >> 1)).bit_length() - 1


def strip_jcc(name):
    return name[:-4] if name.endswith('_jcc') else name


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
        self.meta = {}
        self.cands = {}       # slot -> [cand, ...]
        self.winners = {}     # slot -> winner
        self.where = {}       # slot -> where
        self.skipped = {}     # slot -> kv
        self.pairs = collections.defaultdict(list)  # slot -> [(leader, cand, log_ratio, se, runs, verdict, stage), ...]
        self.accept = {}      # what -> dict
        self.kernel_sigs = {}  # cand_name -> (sym, size, sha256)
        self.validate_done = None  # int bad count from 'V done bad=N', or None if missing
        self.validate_errors = []  # raw failing V lines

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
            elif kind == 'F' and 'key' in kv and 'value' in kv:
                self.meta[kv['key']] = kv['value']
                if kv['key'] == 'started':
                    try:
                        self.started = int(kv['value'])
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
            elif kind == 'S':
                slot = kv.get('slot', '')
                if slot:
                    self.skipped[slot] = kv
            elif kind == 'V':
                if 'bad' in kv:
                    try:
                        self.validate_done = int(kv['bad'])
                    except ValueError:
                        self.validate_errors.append(line)
                    else:
                        if self.validate_done != 0:
                            self.validate_errors.append(line)
                elif 'WRONG' in parts or 'FAILED' in parts or 'tune_bad' in parts:
                    self.validate_errors.append(line)
            elif kind == 'A':
                self.accept[kv.get('what', 'cut')] = kv
            elif kind == 'K':
                kname = kv.get('name', '')
                ksym = kv.get('sym', '')
                ksha = kv.get('sha', '')
                if kname and ksym and ksha:
                    try:
                        ksz = int(kv.get('size', '0'))
                    except ValueError:
                        ksz = 0
                    self.kernel_sigs[norm_cand(kname)] = (ksym, ksz, ksha)

        for (slot, stage, leader, cand), kv in last_t.items():
            ratio = int(kv['ratio_ppm']) / 1e6
            se = int(kv['se_ppm']) / 1e6 if 'se_ppm' in kv else 0.01
            runs = int(kv.get('runs', '0'))
            verdict = kv.get('verdict', '-')
            self.pairs[slot].append((leader, cand, ratio, se, runs, verdict, stage))


def load_fleet_files(paths, label='fleet'):
    entries = sorted((Path(x) for x in paths), key=lambda x: x.name)
    files = []
    errors = []
    seen_names = {}
    for entry in entries:
        if not entry.is_file():
            errors.append('unexpected non-file entry in fleet: %s' % entry.name)
            continue
        name = entry.name
        if not (name.endswith('.txt.xz') or name.endswith('.txt.gz') or name.endswith('.txt')):
            errors.append('unexpected file in fleet: %s (expected <slug>[.<tag>].txt.xz)' % name)
            continue
        stem = name
        for ext in ('.xz', '.gz', '.txt'):
            if stem.endswith(ext):
                stem = stem[:-len(ext)]
        parts = stem.split('.')
        if len(parts) > 2 or any(not part or not re.match(r'^[A-Za-z0-9_-]+$', part) for part in parts):
            errors.append('invalid fleet filename: %s (expected <slug>[.<tag>].txt.xz)' % name)
            continue
        if stem in seen_names:
            errors.append('duplicate fleet run %s: %s, %s' % (stem, seen_names[stem], name))
            continue
        seen_names[stem] = name
        files.append(entry)
    if errors:
        raise ValueError('fleet directory invalid (%s):\n  %s' % (label, '\n  '.join(errors)))
    if not files:
        raise ValueError('fleet directory is empty: %s' % label)
    return [Run(f) for f in files]


def load_fleet(fleet_dir):
    p = Path(fleet_dir)
    if not p.exists() or not p.is_dir():
        raise ValueError('fleet directory does not exist: %s' % p)
    return load_fleet_files(p.iterdir(), label=str(p))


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
    special = 1 if ('_nt_' in base or '_nt2_' in base or '_ntb_' in base) else 0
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


def solve_wls(names, rows, overdisperse=True):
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
    # Overdispersed WLS (Birge ratio): inflate variance by max(1, chi2 / dof)
    # when multiple runs disagree beyond their within-run SE.
    dof = len(rows) - k
    scale = 1.0
    if overdisperse and dof > 0:
        chi2 = sum((((cost[ch] - cost[ref]) - d) / max(se, 1e-4)) ** 2 for ref, ch, d, se in rows)
        scale = max(1.0, chi2 / dof)
    return cost, lambda i, j: scale * (inv(i, i) + inv(j, j) - 2.0 * inv(i, j))


class Solver:
    """Pools all runs of one CPU kind and decides every measured slot."""

    def __init__(self, runs, able, facts, res=RES_BAND):
        self.runs = sorted(runs, key=lambda r: (r.started, r.name))
        self.able = able
        self.facts = facts
        self.res = res
        self.pooled = {}  # slot -> (best, close_dict, nrows, nruns, pick)

    def _estimate(self, order, machines, allowed, machine_runs=None):
        per = []
        for m, rows in machines.items():
            names, edges = [order[0]], collections.defaultdict(set)
            for ref, ch, _, _ in rows:
                edges[ref].add(ch)
                edges[ch].add(ref)
            for n in names:
                names += [m2 for m2 in order if m2 in edges[n] and m2 not in names]
            over = bool(machine_runs and machine_runs.get(m, 0) > 1)
            got = solve_wls(names, [r for r in rows if r[0] in names and r[1] in names], overdisperse=over) if len(names) > 1 else None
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
        machine_runs = collections.Counter()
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
            machine_runs[r.machine] += 1
            nrows += len(rows)
            nruns += 1
            got = self._estimate(order, machines, allowed_set, machine_runs)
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


def machine_wls_full(runs, bit_map, res=RES_BAND, z=2.0):
    """Pool runs per physical machine via 1/SE^2 WLS on the FULL candidate graph (ours + glibc).

    Solving WLS on the full graph preserves all variance-covariance relations even when
    a *_glibc candidate was the tournament leader. Returns (hosts, wls_ours, wls_all, vs_glibc):
      hosts[m] = {'bits': frozenset[str], 'l1_log2': int, 'l2_log2': int, 'l3_log2': int,
                  'l1d_kb': int, 'l2_kb': int, 'l3_kb': int, 'nruns': int, ...}
      wls_ours[m][slot][cand] = (delta, se, lcb_regret)  # non-glibc candidates vs best non-glibc
      wls_all[m][slot][cand]  = (delta, se, lcb_regret)  # all candidates (ours + glibc) vs best all
      vs_glibc[m][slot][cand] = (delta, se, lcb_lag)     # cost[cand] - cost[glibc], SE, max(0, delta - z*se)
    """
    by_machine = collections.defaultdict(list)
    for r in runs:
        by_machine[r.machine].append(r)

    floor = math.log1p(res)
    hosts = {}
    wls_ours = {}
    wls_all = {}
    vs_glibc = {}
    for m, mruns in sorted(by_machine.items()):
        mruns = sorted(mruns, key=lambda r: (r.started, r.name))
        meta = {}
        raw_bits = 0
        hw_sig = None
        hw_keys = ('vendor', 'eax1', 'eax1a', 'l1d_kb', 'l2_kb', 'l3_kb', 'l3_sharing', 'fsrm', 'fsrs', 'fzrm', 'l3_incl')
        for r in mruns:
            if raw_bits and r.facts != raw_bits:
                raise ValueError('%s: conflicting facts across pooled runs (%#x vs %#x in %s)' % (
                    m, raw_bits, r.facts, r.path.name,
                ))
            raw_bits = r.facts
            sig = tuple(
                (int(r.meta[k], 0) & ~0xf) if (k == 'eax1' and r.meta.get(k)) else r.meta.get(k)
                for k in hw_keys
            )
            if hw_sig is not None and sig != hw_sig:
                raise ValueError('%s: conflicting CPU/cache metadata across pooled runs (%s)' % (m, r.path.name))
            hw_sig = sig
            meta.update(r.meta)
        missing_meta = [k for k in REQUIRED_META if k not in meta or meta[k] == '']
        if not raw_bits or missing_meta:
            raise ValueError('%s: missing required CPUID metadata (%s)' % (
                m, ', '.join((['facts'] if not raw_bits else []) + missing_meta),
            ))
        bits = {name for name, val in bit_map.items() if raw_bits & val}
        l1d_kb = int(meta['l1d_kb'])
        l2_kb = int(meta['l2_kb'])
        l3_kb = int(meta['l3_kb'])
        l3_sharing = int(meta['l3_sharing'])
        ecx1 = int(meta['ecx1'], 0)
        eax1 = int(meta['eax1'], 0)
        cache_flags = int(meta['cache_flags'], 0)
        fsrm = int(meta['fsrm'])
        fsrs = int(meta['fsrs'])
        fzrm = int(meta['fzrm'])
        l3_incl = int(meta['l3_incl'])
        if (l1d_kb <= 0 or l2_kb <= 0 or l3_kb <= 0 or l3_sharing < 0
                or fsrm not in (0, 1) or fsrs not in (0, 1) or fzrm not in (0, 1) or l3_incl not in (0, 1)):
            raise ValueError('%s: invalid metadata l1d_kb=%d l2_kb=%d l3_kb=%d l3_sharing=%d fsrm=%d fsrs=%d fzrm=%d l3_incl=%d' % (
                m, l1d_kb, l2_kb, l3_kb, l3_sharing, fsrm, fsrs, fzrm, l3_incl,
            ))
        if fsrm:
            bits.add('FSRM')
        if fsrs:
            bits.add('FSRS')
        if fzrm:
            bits.add('FZRM')
        if l3_incl:
            bits.add('L3_INCL')
        is_intel = meta.get('vendor') == '0x756e6547:0x49656e69:0x6c65746e'
        if is_intel:
            bits.add('INTEL')
        l3_share_kb = l3_share_kb_of(l2_kb, l3_kb, l3_sharing, ecx1, is_intel=is_intel)
        fam = (eax1 >> 8) & 0xf
        if fam == 0xf:
            fam += (eax1 >> 20) & 0xff
        mod = ((eax1 >> 4) & 0xf) | ((eax1 >> 12) & 0xf0)
        hosts[m] = {
            'bits': frozenset(bits),
            'vendor': meta['vendor'],
            'eax1': eax1,
            'ecx1': ecx1,
            'family': fam,
            'model': mod,
            'arch_key': (meta['vendor'], fam, mod),
            'l1d_kb': l1d_kb,
            'l2_kb': l2_kb,
            'l3_kb': l3_kb,
            'l3_sharing': l3_sharing,
            'l3_share_kb': l3_share_kb,
            'cache_flags': cache_flags,
            'l1_log2': log2_kb_bytes(l1d_kb, 15),
            'l2_log2': log2_kb_bytes(l2_kb, 18),
            'l3_log2': log2_kb_bytes(l3_kb, 24),
            'l3_share_log2': log2_kb_bytes(l3_share_kb, 20),
            'nruns': len(mruns),
        }

        wls_ours[m] = {}
        wls_all[m] = {}
        vs_glibc[m] = {}
        slots = sorted({s for r in mruns for s in r.pairs})
        for slot in slots:
            rows = []
            for r in mruns:
                for ref, ch, d, se, *_ in r.pairs.get(slot, ()):
                    rb, cb = strip_jcc(ref), strip_jcc(ch)
                    if rb != cb:
                        rows.append((rb, cb, d, se))
            if not rows:
                continue
            names = sorted({x for r in rows for x in r[:2]})
            adj = collections.defaultdict(set)
            for a, b, _, _ in rows:
                adj[a].add(b)
                adj[b].add(a)
            # Pick largest connected component
            best_comp = []
            seen = set()
            for start in names:
                if start in seen:
                    continue
                comp = [start]
                seen.add(start)
                for n in comp:
                    for nxt in sorted(adj[n]):
                        if nxt not in seen:
                            seen.add(nxt)
                            comp.append(nxt)
                if len(comp) > len(best_comp):
                    best_comp = comp
            if len(best_comp) < 2:
                continue
            cset = set(best_comp)
            got = solve_wls(best_comp, [r for r in rows if r[0] in cset and r[1] in cset], overdisperse=len(mruns) > 1)
            if not got:
                continue
            cost, var = got
            active_comp = [c for c in best_comp if not is_retired(c)]
            if not active_comp:
                continue
            best_all = min(active_comp, key=cost.get)
            wls_all[m][slot] = {
                c: (
                    max(0.0, cost[c] - cost[best_all]),
                    math.sqrt(max(0.0, var(c, best_all))),
                    max(0.0, (cost[c] - cost[best_all]) - max(floor, z * math.sqrt(max(0.0, var(c, best_all))))),
                )
                for c in active_comp
            }
            ours_cands = [c for c in active_comp if not is_external(c)]
            sz_cands = [c for c in active_comp if is_sz(c)]
            if ours_cands:
                best_ours = min(ours_cands, key=cost.get)
                wls_ours[m][slot] = {
                    c: (
                        max(0.0, cost[c] - cost[best_ours]),
                        math.sqrt(max(0.0, var(c, best_ours))),
                        max(0.0, (cost[c] - cost[best_ours]) - max(floor, z * math.sqrt(max(0.0, var(c, best_ours))))),
                    )
                    for c in ours_cands
                }
            gl_cands = [c for c in active_comp if is_glibc(c)]
            if len(gl_cands) == 1 and (ours_cands or sz_cands):
                g = gl_cands[0]
                vs_glibc[m][slot] = {
                    c: (
                        cost[c] - cost[g],
                        math.sqrt(max(0.0, var(c, g))),
                        max(0.0, (cost[c] - cost[g]) - z * math.sqrt(max(0.0, var(c, g)))),
                    )
                    for c in ours_cands + sz_cands
                }
    return hosts, wls_ours, wls_all, vs_glibc


def machine_wls(runs, bit_map, res=RES_BAND, z=2.0, include_glibc=False):
    """Pool runs per physical machine via 1/SE^2 WLS, stripping orthogonal _jcc suffixes."""
    hosts, wls_ours, wls_all, _ = machine_wls_full(runs, bit_map, res=res, z=z)
    return hosts, (wls_all if include_glibc else wls_ours)
