#!/usr/bin/env python3
"""Generate an interactive ClickBench-style HTML fleet dashboard and optionally upload to view.homelab.cam.

Examples:
    python3 dev/lab/report_html.py --out .build/lab/report
    python3 dev/lab/report_html.py --out .build/lab/report --upload
    python3 dev/lab/report_html.py --fleet-dir .build/lab/fleet --upload
"""
import argparse
import datetime
import hashlib
import http.client
import io
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(ROOT / 'dev'))
sys.path.insert(0, str(HERE))
import fleet as fleet_mod
import objective
import rules

SMALL_SLOTS = (
    'memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy',
    'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen',
)
LONG_SLOTS = (
    'strlen_tail', 'strcmp_tail', 'strcpy_long', 'strnlen_large',
    'strspn_1', 'strspn_2', 'strcspn_1', 'strcspn_2',
)
WORKLOAD_ORDER = (
    'small', 'long', 'copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr',
)
BUCKET_ORDER = (
    '<= 512 B', '513 B-4 KiB', '4-64 KiB', '64 KiB-1 MiB', '1-16 MiB',
)
IMPL_ORDER = (
    'str', 'glibc', 'stringzilla', 'str-oracle',
    'str-evex512', 'str-evex', 'str-avx2', 'str-sse42', 'str-sse2',
    'str-loop', 'str-rep', 'str-nt',
)

def nice_cpu_label(slug):
    core_suffix = ''
    s = re.sub(r'-(?:vast|sb|gha|local|lab1|lab2|kurma)$', '', slug)

    if s.endswith('-p'):
        core_suffix = ' (P-core)'
        s = s[:-2]
    elif s.endswith('-e'):
        core_suffix = ' (E-core)'
        s = s[:-2]
    elif s.endswith('-fsrs'):
        core_suffix = ' (FSRS)'
        s = s[:-5]
    parts = s.split('-')
    out = []
    upper = {'amd', 'epyc', 'hx', 'ai', 'pro', 'wx', 'x3d', 'x6', 'f', 'k', 'h', 'c', 'w'}

    for i, p in enumerate(parts):

        if p in ('with', 'radeon', 'graphics', '780m', '24', '32', '64', 'cores', '0'):
            continue

        if p == 'intel':
            out.append('Intel')
        elif p == 'xeon':
            out.append('Xeon')
        elif p == 'core':
            out.append('Core')
        elif p == 'pentium':
            out.append('Pentium')
        elif p == 'ryzen':
            out.append('Ryzen')
        elif p == 'threadripper':
            out.append('TR')
        elif p == 'phenom':
            out.append('Phenom')
        elif p == 'ii':
            out.append('II')
        elif p in ('v2', 'v3', 'v4'):
            out.append(p)
        elif p in ('gold', 'silver', 'platinum', 'ultra'):
            out.append(p.capitalize())
        elif p == 'w' and i + 1 < len(parts) and parts[i + 1].isdigit():
            out.append('W')
        elif p == 'w':
            continue
        elif p in upper or re.fullmatch(r'[a-z]\d+[a-z0-9]*|\d+[a-z]+', p):
            out.append(p.upper())
        else:
            out.append(p.capitalize())
    label = ' '.join(out)
    label = re.sub(r'\bI([3579]) (\d+)', r'i\1-\2', label)
    label = re.sub(r'\b(E5|W) (\d+)', r'\1-\2', label)
    label = re.sub(r'\b(\d+[A-Z]+) C\b', r'\1-C', label)
    label += core_suffix

    if slug.endswith('-gha'):
        label += ' (VM)'
    elif slug.endswith('-kurma'):
        label += ' (KVM)'
    return label

def isa_tier_of(bits):

    if 'AVX512' in bits:
        return 'EVEX-512' if 'ZMM' in bits else 'EVEX-256'

    if 'AVX2' in bits:
        return 'AVX2'

    if 'SSE42' in bits:
        return 'SSE4.2'
    return 'SSE2'

def env_of(bits):

    if 'ECORE' in bits:
        return 'Hybrid E-core'

    if 'HV' in bits:
        return 'VM (HV)'

    if 'FSRS' in bits and 'AVX512' not in bits:
        return 'Hybrid P-core'
    return 'Bare metal'

def size_bucket_of(slot):

    if '.' not in slot:
        return '<= 512 B'
    k = int(slot.split('.')[1])

    if k <= 11:
        return '513 B-4 KiB'

    if k <= 15:
        return '4-64 KiB'

    if k <= 19:
        return '64 KiB-1 MiB'
    return '1-16 MiB'

def fmt_k_size(k):
    lo = (1 << k) + 1
    hi = 1 << (k + 1)
    def short(n):

        if n >= 1 << 20 and n % (1 << 20) == 0:
            return '%dM' % (n >> 20)

        if n >= 1 << 10 and n % (1 << 10) == 0:
            return '%dK' % (n >> 10)
        return str(n)
    return '%s..%s' % (short(lo - 1), short(hi))

def format_regimes(regimes):
    out = {}

    for fam in rules.FAMILIES:
        fns, cuts = regimes[fam]
        parts = []

        for idx in range(rules.STR_REGIMES):
            fn = objective.strip_jcc(fns[idx])
            short = fn[len(fam) + 1:] if fn.startswith(fam + '_') else fn
            cut = cuts[idx] if idx < rules.STR_CUTS else (1 << 64) - 1

            if cut < (1 << 60):
                k = int(math.log2(cut))
                sz = ('%dM' % (cut >> 20)) if cut >= (1 << 20) else ('%dK' % (cut >> 10))
                parts.append('%s(<=%s/k%d)' % (short, sz, k))
            else:
                parts.append(short)
                break
        out[fam] = ' -> '.join(parts)
    return out

def pick_variant_candidate(slot, row, variant):
    """Pick the best measured candidate in row matching an ISA, mode, or external baseline variant."""

    if not row:
        return None

    if variant == 'stringzilla':
        return next((c for c in row if objective.is_sz(c)), None)

    ours = {c: v for c, v in row.items() if not objective.is_external(c)}
    if not ours:
        return None

    if variant == 'str-oracle':
        return min(ours, key=lambda c: ours[c][0])

    if variant.startswith('str-') and variant[4:] in ('sse2', 'sse42', 'avx2', 'evex', 'evex512'):
        want = variant[4:]
        cands = [c for c in ours if rules.isa_of_kernel(c) == want]
        return min(cands, key=lambda c: ours[c][0]) if cands else None

    if '.' in slot and variant in ('str-loop', 'str-rep', 'str-nt'):
        fam = slot.split('.')[0]
        want = variant[4:]

        if want == 'nt':
            cands = [c for c in ours if rules.kernel_mode(fam, c) in ('nt', 'nt2', 'ntb')]
        elif want == 'loop':
            cands = [c for c in ours if rules.kernel_mode(fam, c) in ('loop', 'ls')]
        else:
            cands = [c for c in ours if rules.kernel_mode(fam, c) == want]
        return min(cands, key=lambda c: ours[c][0]) if cands else None
    return None

def build_dataset(root=ROOT, fleet_dir=None, fleet_files=None, z=2.0):
    src = rules.Sources(root)

    if fleet_files is None:

        if fleet_dir is not None:
            fdir = Path(fleet_dir)
            fleet_files = sorted(p for p in fdir.iterdir() if p.is_file() and fleet_mod.is_bench_file(p))
        else:
            manifest = fleet_mod.load_manifest(root / 'dev/lab/fleet.json')
            fdir = root / '.build/lab/fleet'
            fleet_files = [fdir / name for name in sorted(manifest)]
            missing = [p for p in fleet_files if not p.is_file()]

            if missing:
                fleet_files = fleet_mod.ensure_manifest_files(root)
    runs = rules.load_runs(root, fleet_files=fleet_files)
    hosts, wls_ours, wls_all, vs_glibc = objective.machine_wls_full(runs, src.bits, z=z)
    model = rules.fit_model(src, hosts, wls_ours, sorted(hosts))

    # Canonical ordered query list.
    queries = []
    q_index = {}

    def add_query(slot, workload, fn_name, label, bucket, k=None):
        q_index[slot] = len(queries)
        q = {'slot': slot, 'w': workload, 'fn': fn_name, 'label': label, 'b': bucket}

        if k is not None:
            q['k'] = k
        queries.append(q)

    for s in SMALL_SLOTS:
        add_query(s, 'small', s, s, '<= 512 B')

    for s in LONG_SLOTS:
        add_query(s, 'long', s.split('_')[0], s, '<= 512 B')

    for fam in rules.FAMILIES:

        for k in range(src.class_from, src.class_to + 1):
            slot = '%s.%d' % (fam, k)
            add_query(slot, fam, fam, '%s k=%d (%s)' % (fam, k, fmt_k_size(k)), size_bucket_of(slot), k=k)

    machines = []
    cells = []

    for mi, slug in enumerate(sorted(hosts)):
        h = hosts[slug]
        bits = h['bits']
        vendor = 'AMD' if 'AMD' in bits else 'Intel'
        arch = '%x/%x' % (h['family'], h['model'])
        bundle = rules.bundle_name_of(bits)
        pred = rules.predict_host(src, model, h)
        regimes = rules.predict_regimes(src, model, h)
        hw_bits = [b for b in ('AVX512', 'ZMM', 'AVX2', 'SSE42', 'ERMS', 'FSRM', 'FSRS', 'FZRM', 'L3_INCL', 'JCC', 'ZEN5', 'HV', 'ECORE') if b in bits]
        machines.append({
            'id': slug,
            'label': nice_cpu_label(slug),
            'vendor': vendor,
            'arch': arch,
            'isa': isa_tier_of(bits),
            'env': env_of(bits),
            'bundle': bundle,
            'bits': hw_bits,
            'l1': h['l1d_kb'],
            'l2': h['l2_kb'],
            'l3': h['l3_kb'],
            'l3s': h['l3_share_kb'],
            'nruns': h['nruns'],
            'regimes': format_regimes(regimes),
        })

        # Collect per-implementation cells for this machine.
        # Entry format: [machine_idx, impl_idx, query_idx, ratio_vs_glibc, se, sig, kernel_name]
        # sig: -1 = significant win (<0 at z), 0 = tie, +1 = significant loss (>0 at z)
        impl_to_idx = {name: i for i, name in enumerate(IMPL_ORDER)}

        for qi, q in enumerate(queries):
            slot = q['slot']
            row = vs_glibc[slug].get(slot, {})

            if not row:
                continue
            # glibc reference cell (ratio 1.0, se 0.0, sig 0).
            cells.append([mi, impl_to_idx['glibc'], qi, 1.0, 0.0, 0, 'glibc'])
            # Shipped str pick.
            pick = pred.get(slot)

            if pick:
                p0 = objective.strip_jcc(pick)

                if p0 in row:
                    d, se, lcb = row[p0]
                    sig = 1 if lcb > 0.0 else (-1 if d + z * se < 0.0 else 0)
                    cells.append([mi, impl_to_idx['str'], qi, round(math.exp(d), 5), round(se, 5), sig, pick])
            # Additional variants (StringZilla + oracle + fixed ISA + fixed mode).
            for vname in IMPL_ORDER[2:]:
                cand = pick_variant_candidate(slot, row, vname)

                if cand is not None:
                    d, se, lcb = row[cand]
                    sig = 1 if lcb > 0.0 else (-1 if d + z * se < 0.0 else 0)
                    cells.append([mi, impl_to_idx[vname], qi, round(math.exp(d), 5), round(se, 5), sig, cand])

    archs = len({(m['vendor'], m['arch']) for m in machines})
    return {
        'generated': datetime.datetime.now(datetime.timezone.utc).strftime('%Y-%m-%d %H:%M UTC'),
        'z': z,
        'runs': len(runs),
        'archs': archs,
        'impls': list(IMPL_ORDER),
        'workloads': list(WORKLOAD_ORDER),
        'buckets': list(BUCKET_ORDER),
        'machines': machines,
        'queries': queries,
        'cells': cells,
    }

HTML_TEMPLATE = r"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>str Fleet Benchmark Explorer (vs glibc 2.43)</title>
<style>
:root {
  --fg: #000000; --title: #000000; --bg: #ffffff; --muted: #888888;
  --link: #0088ff; --link-hover: #ff4400;
  --pill-bg: #eeeeee; --pill-fg: #000000; --pill-act-bg: #ffcb80; --pill-act-fg: #000000;
  --pill-pas-bg: #eeddcc; --pill-hov-bg: #ffddbb; --pill-hov-fg: #000000;
  --stripe: #f8f8f8; --hilite: #eeeeee; --border: #dddddd;
  --bar-color1: oklch(calc(0.9 - 0.6) 0.1 calc(90 - 60));
  --bar-color2: oklch(calc(0.9 - 0.4) 0.1 calc(90 - 40));
  --bar-color3: oklch(calc(0.9 - 0.1) 0.1 calc(90 - 20));
  --bar-color4: oklch(0.9 0.1 90);
  --bar-fast: #2b8a3e; --bar-slow: #d9480f; --bar-ref: #888888;
  --tip-bg: #000000; --tip-fg: #ffffff; --card-bg: #f8f8f8;
}

[data-theme="dark"] {
  --fg: #cccccc; --title: #ffffff; --bg: #04293a; --muted: #778899;
  --link: #88ccff; --link-hover: #ffffff;
  --pill-bg: #444444; --pill-fg: #ffffff; --pill-act-bg: #008888; --pill-act-fg: #ffffff;
  --pill-pas-bg: #556666; --pill-hov-bg: #ffffff; --pill-hov-fg: #000000;
  --stripe: #042e41; --hilite: #064663; --border: #0e415a;
  --bar-color1: oklch(calc(0.4 + 0.6) 0.1 calc(250 - 180));
  --bar-color2: oklch(calc(0.4 + 0.4) 0.1 calc(250 - 120));
  --bar-color3: oklch(calc(0.4 + 0.2) 0.1 calc(250 - 60));
  --bar-color4: oklch(0.4 0.1 250);
  --bar-fast: #40c057; --bar-slow: #ff922b; --bar-ref: #778899;
  --tip-bg: #444444; --tip-fg: #ffffff; --card-bg: #042e41;
}

* { box-sizing: border-box; }
html, body { margin: 0; padding: 0; background: var(--bg); color: var(--fg);
  font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif; font-size: 14px; line-height: 1.45; }
body { padding: 18px 28px 40px 28px; }
h1 { margin: 0 0 6px 0; font-size: 24px; color: var(--title); }
h2 { margin: 26px 0 8px 0; font-size: 18px; color: var(--title); }
a { color: var(--link); text-decoration: none; cursor: pointer; }
a:hover { color: var(--link-hover); }
.topbar { display: flex; justify-content: space-between; align-items: flex-start; gap: 16px; flex-wrap: wrap; }
.theme-btn { cursor: pointer; background: var(--pill-bg); color: var(--pill-fg); border: 1px solid var(--border);
  border-radius: 8px; padding: 5px 11px; font-size: 13px; user-select: none; }
.meta { color: var(--muted); font-size: 13px; margin-bottom: 14px; }
.kpis { display: flex; gap: 12px; flex-wrap: wrap; margin: 12px 0 18px 0; }
.kpi { background: var(--card-bg); border: 1px solid var(--border); border-radius: 10px; padding: 10px 14px; min-width: 155px; }
.kpi-val { font-size: 20px; font-weight: 700; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; color: var(--title); }
.kpi-lbl { font-size: 12px; color: var(--muted); margin-top: 2px; }
.fast-txt { color: var(--bar-fast); }
.slow-txt { color: var(--bar-slow); }
.selectors { border-collapse: collapse; margin: 10px 0 18px 0; width: 100%; user-select: none; }
.selectors th { text-align: left; vertical-align: top; white-space: nowrap; padding: 6px 12px 6px 0;
  color: var(--muted); font-weight: 600; font-size: 13px; width: 1%; }
.selectors td { padding: 3px 0; }
.pill { display: inline-block; margin: 2px 4px 2px 0; padding: 3px 8px; border-radius: 6px;
  background: var(--pill-bg); color: var(--pill-fg); cursor: pointer; font-size: 12.5px; }
.pill:hover { background: var(--pill-hov-bg); color: var(--pill-hov-fg); }
.pill-active { background: var(--pill-act-bg); color: var(--pill-act-fg); font-weight: 600; }
.pill-passive { background: var(--pill-pas-bg); color: var(--pill-act-fg); opacity: 0.65; }
.pill-blocked { opacity: 0.35; cursor: not-allowed; }
.hint { color: var(--muted); font-size: 12px; margin-left: 6px; }
.summary-tbl { width: 100%; border-collapse: collapse; margin-top: 8px; }
.summary-tbl th { text-align: left; padding: 6px 8px; border-bottom: 2px solid var(--border); font-size: 12.5px; color: var(--muted); }
.summary-tbl td { padding: 4px 8px; }
.summary-tbl tbody tr:nth-child(odd) { background: var(--stripe); }
.summary-tbl tbody tr:hover { background: var(--hilite); }
.s-name { white-space: nowrap; text-align: right; font-weight: 500; width: 1%; padding-right: 12px !important; }
.s-rm { visibility: hidden; margin-right: 6px; color: var(--muted); cursor: pointer; font-weight: 700; }
tr:hover .s-rm { visibility: visible; }
.s-rm:hover { color: var(--bar-slow); }
.s-bar-cell { width: 52%; min-width: 180px; }
.bar-track { position: relative; height: 16px; background: var(--pill-bg); border-radius: 4px; overflow: hidden; }
.bar-fill { height: 100%; border-radius: 4px; transition: width 0.12s; }
.bar-mid { position: absolute; left: 50%; top: 0; bottom: 0; width: 1px; background: var(--muted); opacity: 0.5; }
.bar-div { position: absolute; top: 0; bottom: 0; border-radius: 3px; }
.s-num { white-space: nowrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; text-align: right; font-weight: 600; width: 1%; }
.s-wtl { white-space: nowrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px; color: var(--muted); width: 1%; }
.s-info { font-size: 12px; color: var(--muted); white-space: nowrap; width: 1%; }
.details-wrap { overflow-x: auto; margin-top: 8px; border: 1px solid var(--border); border-radius: 8px; }
.details-tbl { border-collapse: separate; border-spacing: 1px; width: max-content; min-width: 100%; }
.details-tbl th { position: sticky; top: 0; background: var(--card-bg); color: var(--fg); padding: 6px 8px;
  font-size: 11.5px; white-space: pre; text-align: center; border-bottom: 1px solid var(--border); z-index: 2; }
.details-tbl th.stick-left { left: 0; z-index: 4; text-align: left; }
.details-tbl td { font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 12px;
  text-align: right; padding: 3px 7px; white-space: nowrap; }
.details-tbl td.qname { position: sticky; left: 0; background: var(--bg); color: var(--fg);
  font-family: inherit; text-align: left; font-weight: 500; z-index: 1; border-right: 1px solid var(--border); }
.details-tbl td.cell:hover { outline: 2px solid var(--title); position: relative; z-index: 3; }
.empty { padding: 24px; font-size: 18px; font-weight: 600; color: var(--muted); }
.tip { position: fixed; pointer-events: none; background: var(--tip-bg); color: var(--tip-fg);
  padding: 8px 11px; border-radius: 8px; font-size: 12px; max-width: 420px; z-index: 999;
  box-shadow: 0 6px 20px rgba(0,0,0,0.35); white-space: pre-line; display: none; line-height: 1.4; }
.footer { margin-top: 26px; font-size: 12px; color: var(--muted); }
</style>
</head>
<body>
<div class="topbar">
  <div>
    <h1>str — x86-64 Fleet Benchmark Explorer</h1>
    <div class="meta" id="meta-line"></div>
  </div>
  <div style="display:flex;gap:8px;align-items:center">
    <button class="theme-btn" id="btn-reset">Reset filters</button>
    <button class="theme-btn" id="btn-theme">Dark / Light</button>
  </div>
</div>

<div class="kpis" id="kpis"></div>

<table class="selectors">
  <tr><th>View:</th><td id="sel-view"></td></tr>
  <tr><th>Vendor:</th><td id="sel-vendor"></td></tr>
  <tr><th>ISA tier:</th><td id="sel-isa"></td></tr>
  <tr><th>Environment:</th><td id="sel-env"></td></tr>
  <tr><th>CPU:</th><td id="sel-machine"></td></tr>
  <tr><th>Implementation:</th><td id="sel-impl"></td></tr>
  <tr><th>Workload:</th><td id="sel-workload"></td></tr>
  <tr><th>Size bucket:</th><td id="sel-bucket"></td></tr>
</table>

<h2 id="summary-title">Summary</h2>
<div class="hint" id="summary-hint" style="margin:0 0 6px 0"></div>
<div id="summary-wrap"></div>

<h2>Detailed Comparison</h2>
<div class="hint" id="det-hint" style="margin:0 0 6px 0"></div>
<div class="details-wrap"><table class="details-tbl"><thead id="det-head"></thead><tbody id="det-body"></tbody></table></div>

<div class="footer">
  Generated by <code>dev/lab/report_html.py</code> from validated fleet runs (WLS-aggregated under L3/SMT background load with read-after-write).
  Shift-click any filter pill to isolate it; selection is persisted in the URL hash for sharing.
</div>
<div class="tip" id="tip"></div>

<script src="data.js"></script>
<script>
const D = window.STR_FLEET_DATA;
const WORKLOAD_LABELS = {
  small: 'Small / mixed (<=512B)', long: 'Long / rare paths',
  copy_no: 'copy_no (memcpy)', copy_of: 'copy_of (fwd move)', copy_ob: 'copy_ob (bwd move)',
  fill: 'fill (memset)', cmp: 'cmp (memcmp)', chr: 'chr (memchr)',
};

const IMPL_LABELS = {
  str: 'str (Tikhonov)', glibc: 'glibc 2.43', stringzilla: 'StringZilla 5.3.2', 'str-oracle': 'str (oracle)',
  'str-evex512': 'str EVEX-512', 'str-evex': 'str EVEX-256', 'str-avx2': 'str AVX2',
  'str-sse42': 'str SSE4.2', 'str-sse2': 'str SSE2',
  'str-loop': 'str loop', 'str-rep': 'str rep', 'str-nt': 'str nt/nt2',
};

// Index cells: cellMap[machineIdx][implIdx] = Map(queryIdx -> [ratio, se, sig, kernel])
const cellMap = D.machines.map(() => D.impls.map(() => new Map()));

for (const [mi, ii, qi, ratio, se, sig, kern] of D.cells) {
  cellMap[mi][ii].set(qi, [ratio, se, sig, kern]);
}

const implIdx = Object.fromEntries(D.impls.map((v, i) => [v, i]));
const uniq = arr => [...new Set(arr)];

const groups = {
  view: { el: 'sel-view', single: true, values: [
    ['cpu', 'Per-CPU (str vs glibc)'],
    ['impl', 'By implementation (across selected CPUs)'],
  ]},
  vendor: { el: 'sel-vendor', values: uniq(D.machines.map(m => m.vendor)).sort().map(v => [v, v]) },
  isa: { el: 'sel-isa', values: ['SSE2', 'SSE4.2', 'AVX2', 'EVEX-256', 'EVEX-512'].filter(x => D.machines.some(m => m.isa === x)).map(v => [v, v]) },
  env: { el: 'sel-env', values: ['Bare metal', 'VM (HV)', 'Hybrid P-core', 'Hybrid E-core'].filter(x => D.machines.some(m => m.env === x)).map(v => [v, v]) },
  machine: { el: 'sel-machine', values: D.machines.map(m => [m.id, m.label]) },
  impl: { el: 'sel-impl', values: D.impls.map(v => [v, IMPL_LABELS[v] || v]) },
  workload: { el: 'sel-workload', values: D.workloads.map(w => [w, WORKLOAD_LABELS[w] || w]) },
  bucket: { el: 'sel-bucket', values: D.buckets.map(b => [b, b]) },
};

const sel = {};
function resetDefaults() {
  for (const g in groups) {
    sel[g] = {};

    for (const [v] of groups[g].values) {
        sel[g][v] = true;
    }
  }

  sel.view = { cpu: true, impl: false };
  const hasSz = implIdx['stringzilla'] !== undefined && D.cells.some(c => c[1] === implIdx['stringzilla']);

  for (const [v] of groups.impl.values) {
      sel.impl[v] = (v === 'str' || v === 'glibc' || (hasSz && v === 'stringzilla'));
  }
}

function saveHash() {
  const s = {};

  for (const g in groups) {
      s[g] = Object.keys(sel[g]).filter(k => sel[g][k]);
  }

  const enc = encodeURIComponent(btoa(unescape(encodeURIComponent(JSON.stringify(s)))));

  try {
    history.replaceState(null, '', location.pathname + location.search + '#s=' + enc);
  } catch (e) {
    try { location.hash = 's=' + enc; } catch (e2) {}
  }
}

function loadHash() {
  resetDefaults();
  const m = location.hash.match(/s=([^&]+)/);

  if (!m) {
      return;
  }

  try {
    const s = JSON.parse(decodeURIComponent(escape(atob(decodeURIComponent(m[1])))));

    for (const g in groups) if (Array.isArray(s[g])) {
      for (const k in sel[g]) {
          sel[g][k] = s[g].includes(k);
      }
    }

    if (groups.view.single) {
      const pick = Object.keys(sel.view).find(k => sel.view[k]) || 'cpu';

      for (const k in sel.view) {
          sel.view[k] = (k === pick);
      }
    }
  } catch (e) {}
}

const tip = document.getElementById('tip');
function showTip(ev, text) {
  if (!text) {
      return;
  }

  tip.textContent = text;
  tip.style.display = 'block';
  const x = Math.min(window.innerWidth - tip.offsetWidth - 14, ev.clientX + 14);
  const y = Math.min(window.innerHeight - tip.offsetHeight - 14, ev.clientY + 14);
  tip.style.left = Math.max(8, x) + 'px';
  tip.style.top = Math.max(8, y) + 'px';
}

function hideTip() {
    tip.style.display = 'none';
}

function buildSelectors() {
  for (const g in groups) {
    const td = document.getElementById(groups[g].el);
    td.textContent = '';

    if (!groups[g].single) {
      const all = document.createElement('span');
      all.className = 'pill'; all.textContent = 'All'; all.dataset.g = g; all.dataset.v = '*';
      all.onclick = () => {
        const on = !Object.values(sel[g]).every(Boolean);

        for (const k in sel[g]) {
            sel[g][k] = on;
        }

        render(); saveHash();
      };
      td.appendChild(all);
    }

    for (const [v, lbl] of groups[g].values) {
      const el = document.createElement('span');
      el.className = 'pill'; el.textContent = lbl; el.dataset.g = g; el.dataset.v = v;
      el.onclick = ev => {
        if (el.classList.contains('pill-blocked')) {
            return;
        }

        if (groups[g].single || ev.shiftKey || ev.ctrlKey || ev.metaKey) {
          for (const k in sel[g]) {
              sel[g][k] = (k === v);
          }
        } else {
          sel[g][v] = !sel[g][v];
        }

        render(); saveHash();
      };
      td.appendChild(el);
    }
  }

  const h = document.createElement('span');
  h.className = 'hint';
  h.textContent = '(Shift-click any pill to isolate)';
  document.getElementById('sel-view').appendChild(h);
}

const activeMachines = () => D.machines.map((m, i) => [m, i]).filter(([m]) =>
  sel.vendor[m.vendor] && sel.isa[m.isa] && sel.env[m.env] && sel.machine[m.id]
);
const activeQueries = () => D.queries.map((q, i) => [q, i]).filter(([q]) =>
  sel.workload[q.w] && sel.bucket[q.b]
);

function updatePills() {
  const availMach = new Set(D.machines.filter(m => sel.vendor[m.vendor] && sel.isa[m.isa] && sel.env[m.env]).map(m => m.id));
  document.querySelectorAll('.pill').forEach(el => {
    const g = el.dataset.g, v = el.dataset.v;

    if (v === '*') {
      el.className = 'pill' + (Object.values(sel[g]).every(Boolean) ? ' pill-active' : '');
      return;
    }

    const blocked = (g === 'machine' && !availMach.has(v));
    let cls = 'pill';

    if (sel[g][v]) {
        cls += blocked ? ' pill-passive' : ' pill-active';
    }

    if (blocked) {
        cls += ' pill-blocked';
    }

    el.className = cls;
  });
}

function fmtPct(ratio) {
  const pct = (ratio - 1.0) * 100.0;
  return (pct >= 0 ? '+' : '') + pct.toFixed(2) + '%';
}

function fmtPct1(ratio) {
  const pct = (ratio - 1.0) * 100.0;
  return (pct >= 0 ? '+' : '') + pct.toFixed(1) + '%';
}

function lerpStops(val, stops) {
  if (val <= stops[0][0]) {
    return stops[0][1];
  }

  for (let i = 1; i < stops.length; i++) {
    if (val <= stops[i][0]) {
      const [x0, c0] = stops[i - 1], [x1, c1] = stops[i];
      const t = (val - x0) / (x1 - x0);
      return [
        Math.round(c0[0] + (c1[0] - c0[0]) * t),
        Math.round(c0[1] + (c1[1] - c0[1]) * t),
        Math.round(c0[2] + (c1[2] - c0[2]) * t),
      ];
    }
  }

  return stops[stops.length - 1][1];
}

const CPU_STOPS_LIGHT = [
  [-30, [52, 208, 88]],
  [-12, [138, 234, 152]],
  [-3, [218, 248, 222]],
  [0, [255, 255, 255]],
  [3, [255, 249, 200]],
  [10, [255, 228, 96]],
  [25, [255, 156, 66]],
  [50, [235, 72, 62]],
];

const CPU_STOPS_DARK = [
  [-30, [28, 138, 62]],
  [-12, [18, 96, 56]],
  [-3, [10, 62, 58]],
  [0, [6, 46, 65]],
  [3, [56, 64, 34]],
  [10, [112, 98, 20]],
  [25, [162, 82, 20]],
  [50, [178, 40, 38]],
];

const IMPL_STOPS_LIGHT = [
  [0, [138, 234, 152]],
  [3, [230, 248, 224]],
  [10, [255, 242, 148]],
  [25, [255, 214, 74]],
  [60, [255, 146, 56]],
  [150, [235, 72, 62]],
];

const IMPL_STOPS_DARK = [
  [0, [26, 128, 60]],
  [3, [14, 72, 56]],
  [10, [96, 88, 22]],
  [25, [138, 108, 18]],
  [60, [165, 82, 20]],
  [150, [178, 40, 38]],
];

function cellColor(ratio, mode) {
  const dark = document.documentElement.getAttribute('data-theme') === 'dark';
  const pct = (ratio - 1.0) * 100.0;
  const stops = mode === 'impl'
    ? (dark ? IMPL_STOPS_DARK : IMPL_STOPS_LIGHT)
    : (dark ? CPU_STOPS_DARK : CPU_STOPS_LIGHT);
  const [r, g, b] = lerpStops(pct, stops);
  const redCutoff = mode === 'impl' ? 110 : 38;
  const fg = dark ? '#f1f5f9' : (pct >= redCutoff ? '#ffffff' : '#111111');
  return [`rgb(${r},${g},${b})`, fg];
}

function renderLegend(mode) {
  const el = document.getElementById('det-hint');
  const marks = mode === 'impl'
    ? [[1.0, 'best'], [1.05, '+5%'], [1.15, '+15%'], [1.35, '+35%'], [1.75, '+75%'], [2.5, '+150%']]
    : [[0.75, '-25%'], [0.90, '-10%'], [1.00, '0%'], [1.05, '+5%'], [1.15, '+15%'], [1.30, '+30%'], [1.50, '+50%']];
  const swatches = marks.map(([r, lbl]) => {
    const [bg, fg] = cellColor(r, mode);
    return `<span style="display:inline-block;padding:0 5px;margin:0 1px;border-radius:3px;border:1px solid var(--border);background:${bg};color:${fg};font-family:monospace">${lbl}</span>`;
  }).join('');
  const desc = mode === 'impl'
    ? 'Cells show % vs glibc 2.43; color = relative to row best (bold = best): '
    : 'Cells show % vs glibc 2.43 (negative = faster, bold = significant at z = 2.0): ';
  el.innerHTML = desc + swatches;
}

function machineTooltip(m) {
  const lines = [
    `${m.label} (${m.id})`,
    `Arch: ${m.vendor} ${m.arch} | ISA: ${m.isa} | Bundle: ${m.bundle} | ${m.env}`,
    `Cache: L1=${m.l1}K  L2=${m.l2}K  L3=${m.l3}K  L3sh=${m.l3s}K | Runs: ${m.nruns}`,
    `Bits: ${m.bits.join(', ') || 'none'}`,
  ];

  for (const f of ['copy_no', 'copy_of', 'copy_ob', 'fill']) {
    if (m.regimes[f]) {
        lines.push(`  ${f}: ${m.regimes[f]}`);
    }
  }

  return lines.join('\n');
}

function render() {
  updatePills();
  const machs = activeMachines();
  const qs = activeQueries();
  const viewMode = sel.view.cpu ? 'cpu' : 'impl';
  const activeImpls = D.impls.map((v, i) => [v, i]).filter(([v]) => sel.impl[v]);

  document.getElementById('meta-line').textContent =
    `${D.machines.length} x86-64 CPUs (${D.archs} microarchitectures, ${D.runs} validated runs, z = ${D.z}) · pinned glibc 2.43 · generated ${D.generated}`;

  // Fleet KPIs for str vs glibc over active selection.
  const strI = implIdx['str'];
  let totLog = 0, totN = 0, wins = 0, ties = 0, losses = 0, fasterCpus = 0, cpuCount = 0;
  const cpuStats = [];

  for (const [m, mi] of machs) {
    let ml = 0, mn = 0, mw = 0, mt = 0, mls = 0;
    const mp = cellMap[mi][strI];

    for (const [, qi] of qs) {
      const c = mp.get(qi);

      if (!c) {
          continue;
      }

      ml += Math.log(c[0]); mn++;

      if (c[2] < 0) {
          mw++;
      } else if (c[2] > 0) {
          mls++;
      } else {
          mt++;
      }
    }

    if (mn > 0) {
      const gm = Math.exp(ml / mn);
      cpuStats.push({ m, mi, gm, mn, mw, mt, mls });
      totLog += ml; totN += mn; wins += mw; ties += mt; losses += mls;
      cpuCount++;

      if (gm < 1.0) {
          fasterCpus++;
      }
    }
  }

  const fleetGm = totN ? Math.exp(totLog / totN) : 1.0;
  const wlr = losses ? (wins / losses).toFixed(1) + ':1' : (wins ? 'inf' : '-');
  const kpiHtml = [
    [cpuCount ? `${fasterCpus} / ${cpuCount}` : '0', 'CPUs faster than glibc', fasterCpus === cpuCount && cpuCount ? 'fast-txt' : ''],
    [totN ? fmtPct(fleetGm) : '-', `Fleet geomean (${(1 / fleetGm).toFixed(3)}x)`, fleetGm < 0.99995 ? 'fast-txt' : fleetGm > 1.00005 ? 'slow-txt' : ''],
    [`${wins}W / ${ties}T / ${losses}L`, `Cells at z=${D.z} (W:L ${wlr})`, ''],
    [`${qs.length}`, 'Selected workload slots', ''],
  ].map(([v, l, cls]) => `<div class="kpi"><div class="kpi-val ${cls}">${v}</div><div class="kpi-lbl">${l}</div></div>`).join('');
  document.getElementById('kpis').innerHTML = kpiHtml;

  const wrap = document.getElementById('summary-wrap');
  const detHead = document.getElementById('det-head');
  const detBody = document.getElementById('det-body');
  wrap.textContent = ''; detHead.textContent = ''; detBody.textContent = '';

  if (!machs.length || !qs.length) {
    wrap.innerHTML = '<div class="empty">Nothing selected. Adjust filters or click Reset filters.</div>';
    return;
  }

  if (viewMode === 'cpu') {
    renderLegend('cpu');
    document.getElementById('summary-title').textContent = 'Per-CPU Geomean: str vs glibc 2.43';
    document.getElementById('summary-hint').textContent = 'Negative % (green left bar) = str faster than glibc 2.43. Click a CPU to isolate it in the detail table.';
    cpuStats.sort((a, b) => a.gm - b.gm);
    const maxAbs = Math.max(8, ...cpuStats.map(s => Math.abs((s.gm - 1) * 100)));
    const tbl = document.createElement('table');
    tbl.className = 'summary-tbl';
    tbl.innerHTML = '<thead><tr><th style="text-align:right">CPU</th><th>Geomean vs glibc 2.43</th><th style="text-align:right">Delta</th><th>W / T / L</th><th>ISA / Cache</th></tr></thead>';
    const tb = document.createElement('tbody');

    for (const st of cpuStats) {
      const tr = document.createElement('tr');
      const pct = (st.gm - 1) * 100;
      const tdn = document.createElement('td'); tdn.className = 's-name';
      const rm = document.createElement('span'); rm.className = 's-rm'; rm.textContent = 'x';
      rm.title = 'Hide this CPU';
      rm.onclick = ev => { ev.stopPropagation(); sel.machine[st.m.id] = false; render(); saveHash(); };
      const a = document.createElement('a'); a.textContent = st.m.label;
      a.onclick = () => { for (const k in sel.machine) sel.machine[k] = (k === st.m.id); render(); saveHash(); };
      a.onmousemove = ev => showTip(ev, machineTooltip(st.m));
      a.onmouseleave = hideTip;
      tdn.appendChild(rm); tdn.appendChild(a);

      const tdb = document.createElement('td'); tdb.className = 's-bar-cell';
      const track = document.createElement('div'); track.className = 'bar-track';
      const mid = document.createElement('div'); mid.className = 'bar-mid';
      const bar = document.createElement('div'); bar.className = 'bar-div';
      const w = Math.min(50, Math.abs(pct) / maxAbs * 50);

      if (pct <= 0) {
        bar.style.left = (50 - w) + '%'; bar.style.width = w + '%'; bar.style.background = 'var(--bar-fast)';
      } else {
        bar.style.left = '50%'; bar.style.width = w + '%'; bar.style.background = 'var(--bar-slow)';
      }

      track.appendChild(mid); track.appendChild(bar); tdb.appendChild(track);

      const tdv = document.createElement('td'); tdv.className = 's-num ' + (pct < -0.005 ? 'fast-txt' : pct > 0.005 ? 'slow-txt' : '');
      tdv.textContent = fmtPct(st.gm);
      const tdw = document.createElement('td'); tdw.className = 's-wtl';
      tdw.textContent = `${st.mw} / ${st.mt} / ${st.mls}`;
      const tdi = document.createElement('td'); tdi.className = 's-info';
      tdi.textContent = `${st.m.isa} · L3sh ${st.m.l3s >= 1024 ? (st.m.l3s / 1024).toFixed(1) + 'M' : st.m.l3s + 'K'}`;
      tr.append(tdn, tdb, tdv, tdw, tdi);
      tb.appendChild(tr);
    }

    tbl.appendChild(tb);
    wrap.appendChild(tbl);

    // Detail table: rows = queries, cols = selected CPUs (sorted by geomean).
    const htr = document.createElement('tr');
    const h0 = document.createElement('th'); h0.className = 'stick-left'; h0.textContent = 'Slot / Size Class';
    htr.appendChild(h0);

    for (const st of cpuStats) {
      const th = document.createElement('th');
      th.textContent = `${st.m.label}\n${fmtPct(st.gm)}`;
      th.onmousemove = ev => showTip(ev, machineTooltip(st.m));
      th.onmouseleave = hideTip;
      htr.appendChild(th);
    }

    detHead.appendChild(htr);

    for (const [q, qi] of qs) {
      const tr = document.createElement('tr');
      const tq = document.createElement('td'); tq.className = 'qname'; tq.textContent = q.label;
      tr.appendChild(tq);

      for (const st of cpuStats) {
        const td = document.createElement('td'); td.className = 'cell';
        const c = cellMap[st.mi][strI].get(qi);

        if (c) {
          const [ratio, se, sig, kern] = c;
          td.textContent = fmtPct1(ratio);
          const [bg, fg] = cellColor(ratio, 'cpu');
          td.style.background = bg; td.style.color = fg;

          if (sig !== 0) {
              td.style.fontWeight = '700';
          }

          const tag = sig < 0 ? 'WIN' : sig > 0 ? 'LOSS' : 'tie';
          const szI = implIdx['stringzilla'];
          const szc = szI !== undefined ? cellMap[st.mi][szI].get(qi) : null;
          const szLine = szc ? `\nvs StringZilla: ${fmtPct(ratio / szc[0])} (SZ vs glibc: ${fmtPct(szc[0])})` : '';
          td.onmousemove = ev => showTip(ev,
            `${st.m.label} · ${q.label}\nkernel: ${kern}\nvs glibc: ${fmtPct(ratio)} +- ${(se * 100).toFixed(2)}% (${tag} at z=${D.z})${szLine}`
          );
          td.onmouseleave = hideTip;
        } else {
          td.textContent = '-';
          td.style.color = 'var(--muted)';
        }

        tr.appendChild(td);
      }

      detBody.appendChild(tr);
    }
  } else {
    renderLegend('impl');
    // Implementation comparison across selected CPUs (ClickBench style).
    document.getElementById('summary-title').textContent = 'Implementation Ranking Across Selected CPUs & Workloads';
    document.getElementById('summary-hint').textContent = 'Geometric mean ratio vs glibc 2.43 across all selected (CPU, slot) pairs where the implementation is legal.';
    const rows = [];

    for (const [iname, ii] of activeImpls) {
      let lsum = 0, n = 0, w = 0, t = 0, ls = 0;

      for (const [, mi] of machs) {
        const mp = cellMap[mi][ii];

        for (const [, qi] of qs) {
          const c = mp.get(qi);

          if (!c) {
              continue;
          }

          lsum += Math.log(c[0]); n++;

          if (c[2] < 0) {
              w++;
          } else if (c[2] > 0) {
              ls++;
          } else {
              t++;
          }
        }
      }

      if (n > 0) {
          rows.push({ iname, ii, gm: Math.exp(lsum / n), n, w, t, ls });
      }
    }

    rows.sort((a, b) => a.gm - b.gm);
    const bestGm = rows.length ? rows[0].gm : 1.0;
    const maxRatio = 10000;
    const tbl = document.createElement('table');
    tbl.className = 'summary-tbl';
    tbl.innerHTML = '<thead><tr><th style="text-align:right">Implementation</th><th>Relative time to best (ClickHouse 4-scale log bar, lower is better)</th><th style="text-align:right">vs Best</th><th style="text-align:right">vs glibc</th><th>Coverage</th></tr></thead>';
    const tb = document.createElement('tbody');
    const maxCells = machs.length * qs.length;

    for (const r of rows) {
      const tr = document.createElement('tr');
      const rel = r.gm / bestGm;
      const pct = (rel / maxRatio) * 100;
      const tdn = document.createElement('td'); tdn.className = 's-name';
      tdn.textContent = IMPL_LABELS[r.iname] || r.iname;
      const tdb = document.createElement('td'); tdb.className = 's-bar-cell';
      const bar = document.createElement('div');
      bar.style.height = '16px';
      bar.style.width = '100%';
      bar.style.background = `linear-gradient(to right,
        var(--bar-color1) 0%, var(--bar-color1) ${Math.min(100, pct)}%,
        var(--bar-color2) ${Math.min(100, pct)}%, var(--bar-color2) ${Math.min(100, pct * 10)}%,
        var(--bar-color3) ${Math.min(100, pct * 10)}%, var(--bar-color3) ${Math.min(100, pct * 100)}%,
        var(--bar-color4) ${Math.min(100, pct * 100)}%, var(--bar-color4) ${Math.min(100, pct * 1000)}%,
        transparent ${Math.min(100, pct * 1000)}%, transparent 100%)`;
      tdb.appendChild(bar);
      const tdr = document.createElement('td'); tdr.className = 's-num'; tdr.textContent = '\u00d7' + rel.toFixed(3);
      const gmPct = (r.gm - 1) * 100;
      const tdv = document.createElement('td'); tdv.className = 's-num ' + (gmPct < -0.005 ? 'fast-txt' : gmPct > 0.005 ? 'slow-txt' : '');
      tdv.textContent = fmtPct(r.gm);
      const tdc = document.createElement('td'); tdc.className = 's-wtl';
      tdc.textContent = `${r.n}/${maxCells} (${r.w}W/${r.t}T/${r.ls}L)`;
      tr.append(tdn, tdb, tdr, tdv, tdc);
      tb.appendChild(tr);
    }

    tbl.appendChild(tb);
    wrap.appendChild(tbl);

    // Detail table: rows = queries, cols = selected implementations (geomean over selected CPUs).
    const htr = document.createElement('tr');
    const h0 = document.createElement('th'); h0.className = 'stick-left'; h0.textContent = 'Slot / Size Class';
    htr.appendChild(h0);

    for (const r of rows) {
      const th = document.createElement('th');
      th.textContent = `${IMPL_LABELS[r.iname] || r.iname}\n${fmtPct(r.gm)}`;
      htr.appendChild(th);
    }

    detHead.appendChild(htr);

    for (const [q, qi] of qs) {
      const tr = document.createElement('tr');
      const tq = document.createElement('td'); tq.className = 'qname'; tq.textContent = q.label;
      tr.appendChild(tq);

      const stats = rows.map(r => {
        let lsum = 0, n = 0, w = 0, ls = 0;

        for (const [, mi] of machs) {
          const c = cellMap[mi][r.ii].get(qi);

          if (!c) {
              continue;
          }

          lsum += Math.log(c[0]); n++;

          if (c[2] < 0) {
              w++;
          } else if (c[2] > 0) {
              ls++;
          }
        }

        return n > 0 ? { gm: Math.exp(lsum / n), n, w, ls } : null;
      });
      const rowBest = stats.reduce((acc, s) => (s && s.gm < acc ? s.gm : acc), Infinity);

      for (let ri = 0; ri < rows.length; ri++) {
        const r = rows[ri];
        const s = stats[ri];
        const td = document.createElement('td'); td.className = 'cell';

        if (s) {
          const rel = s.gm / rowBest;
          td.textContent = fmtPct1(s.gm);
          const [bg, fg] = cellColor(rel, 'impl');
          td.style.background = bg; td.style.color = fg;

          if (rel <= 1.00001) {
              td.style.fontWeight = '700';
          }

          td.onmousemove = ev => showTip(ev,
            `${IMPL_LABELS[r.iname] || r.iname} · ${q.label}\nGeomean across ${s.n} CPU(s): ${fmtPct(s.gm)} (\u00d7${rel.toFixed(3)} of row best)\n${s.w} wins / ${s.n - s.w - s.ls} ties / ${s.ls} losses vs glibc`
          );
          td.onmouseleave = hideTip;
        } else {
          td.textContent = '-'; td.style.color = 'var(--muted)';
        }

        tr.appendChild(td);
      }

      detBody.appendChild(tr);
    }
  }
}

function setTheme(t) {
  document.documentElement.setAttribute('data-theme', t);
  try { localStorage.setItem('str-dash-theme', t); } catch (e) {}
  render();
}

document.getElementById('btn-theme').onclick = () => {
  const cur = document.documentElement.getAttribute('data-theme') || 'light';
  setTheme(cur === 'dark' ? 'light' : 'dark');
};

document.getElementById('btn-reset').onclick = () => {
  resetDefaults(); render(); saveHash();
};

loadHash();
buildSelectors();
const initTheme = (() => {
  try { return localStorage.getItem('str-dash-theme'); } catch (e) { return null; }
})() || (window.matchMedia && window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light');

setTheme(initTheme);
</script>
</body>
</html>
"""

def write_site(dataset, out_dir):
    out = Path(out_dir).resolve()
    out.mkdir(parents=True, exist_ok=True)
    data_js = 'window.STR_FLEET_DATA = ' + json.dumps(dataset, separators=(',', ':')) + ';\n'
    (out / 'data.js').write_text(data_js, encoding='utf-8')
    (out / 'index.html').write_text(HTML_TEMPLATE, encoding='utf-8')
    return out / 'index.html', out / 'data.js'

def upload_site(index_path, data_path, upload_url=fleet_mod.DEFAULT_UPLOAD_URL, verify_public=True):
    """Package index.html + data.js into a deterministic ZIP and publish to view.homelab.cam."""
    idx_bytes = Path(index_path).read_bytes()
    dat_bytes = Path(data_path).read_bytes()
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, 'w', compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zi_idx = zipfile.ZipInfo('index.html', date_time=(1980, 1, 1, 0, 0, 0))
        zi_idx.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi_idx, idx_bytes)
        zi_dat = zipfile.ZipInfo('data.js', date_time=(1980, 1, 1, 0, 0, 0))
        zi_dat.compress_type = zipfile.ZIP_DEFLATED
        zf.writestr(zi_dat, dat_bytes)
    zdata = buf.getvalue()

    ctx = ssl._create_unverified_context() if upload_url.startswith('https://') and '.mesh' in upload_url else None

    def _fetch(req, **kw):

        for attempt in range(4):
            try:
                with urllib.request.urlopen(req, timeout=60, **kw) as resp:
                    return resp.read()
            except urllib.error.HTTPError as exc:

                if exc.code not in (429, 500, 502, 503, 504) or attempt == 3:
                    raise
            except (urllib.error.URLError, TimeoutError, http.client.HTTPException, OSError):

                if attempt == 3:
                    raise
            time.sleep(1.5 * (2 ** attempt))

    req = urllib.request.Request(
        upload_url,
        data=zdata,
        headers={
            'X-Artifact-Upload': '1',
            'Content-Type': 'application/zip',
            'Content-Length': str(len(zdata)),
        },
        method='POST',
    )
    info = json.loads(_fetch(req, context=ctx).decode())
    pub_url = info['url'].rstrip('/') + '/'

    if verify_public:
        got = _fetch(urllib.request.Request(pub_url + 'index.html', headers={'User-Agent': 'str-lab/1.0'}))

        if hashlib.sha256(got).hexdigest() != hashlib.sha256(idx_bytes).hexdigest():
            raise RuntimeError('public verify failed for %sindex.html' % pub_url)
    return {'url': pub_url, 'zip_bytes': len(zdata), 'data_bytes': len(dat_bytes)}

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', default=str(ROOT / '.build/lab/report'), help='output directory for index.html and data.js')
    ap.add_argument('--fleet-dir', default='', help='optional local fleet directory instead of dev/lab/fleet.json')
    ap.add_argument('--z', type=float, default=2.0, help='significance threshold z-score (default 2.0)')
    ap.add_argument('--upload', action='store_true', help='publish site ZIP to view.homelab.cam')
    ap.add_argument('--upload-url', default=fleet_mod.DEFAULT_UPLOAD_URL, help='artifact upload endpoint')
    args = ap.parse_args()

    dataset = build_dataset(root=ROOT, fleet_dir=args.fleet_dir or None, z=args.z)
    idx_path, dat_path = write_site(dataset, args.out)
    print(f"wrote {idx_path} and {dat_path} ({len(dataset['machines'])} CPUs, {dataset['archs']} archs, {len(dataset['cells'])} cells, data.js={dat_path.stat().st_size // 1024} KiB)")

    if args.upload:
        res = upload_site(idx_path, dat_path, upload_url=args.upload_url)
        print(f"published: {res['url']} (zip={res['zip_bytes'] // 1024} KiB)")
    return 0

if __name__ == '__main__':
    sys.exit(main())
