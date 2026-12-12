#!/usr/bin/env python3
"""Generate configs.sk from fleet measurement runs in dev/lab/fleet/.

Usage:
    python3 dev/rules.py                     # print configs.sk to stdout
    python3 dev/rules.py configs.sk          # write configs.sk
    python3 dev/rules.py --why               # explain every slot pick across all kinds
    python3 dev/rules.py --fleet DIR ...     # use an alternate fleet directory
"""
import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / 'dev/lab'))
import objective  # noqa: E402

UNITS = {
    'sse2': (),
    'sse42': ('SSE42',),
    'avx2': ('SSE42', 'AVX2'),
    'evex': ('SSE42', 'AVX2', 'AVX512'),
    'evex512': ('SSE42', 'AVX2', 'AVX512'),
}
FAMILIES = {
    'copy_no': ('d: *u8, s: *const u8, n: usize', '*void'),
    'copy_of': ('d: *u8, s: *const u8, n: usize', '*void'),
    'copy_ob': ('d: *u8, s: *const u8, n: usize', '*void'),
    'fill': ('d: *u8, c: i32, n: usize', '*void'),
    'cmp': ('a: *const u8, b: *const u8, n: usize', 'i32'),
    'chr': ('s: *const u8, c: u8, n: usize', '*void'),
}
ROWS = (4, 4, 4, 4, 4)
SETTINGS = {
    'scan_tables': ['0', '256', '512', '1024', '2048', '4096', str(objective.NEVER)],
    'fill_probe': ['2048', '4096', '8192', '16384'],
    'copy_probe': ['2048', '4096', '8192', '16384'],
}
SETTING_DEFAULTS = {'scan_tables': str(objective.NEVER), 'fill_probe': '4096', 'copy_probe': '4096'}
PROBE_DEFAULT = 4096


def signature(params, ret):
    p = re.sub(r'\s+', ' ', params).strip()
    r = re.sub(r'\s+', ' ', ret).strip()
    return p, r


class Sources:
    """Discover all declared slots, candidates, class kernels, and STR_* bits from .sk modules."""

    def __init__(self, root):
        self.root = Path(root)
        disp = (self.root / 'dispatch_types.sk').read_text()
        self.bits = {k: int(v, 0) for k, v in re.findall(r'STR_(\w+)\s*=\s*(\d+|0x[0-9a-fA-F]+)', disp)}
        common = (self.root / 'common.sk').read_text()
        tbody = re.search(r'struct str_table \{(.*?)\n\}', common, re.S).group(1)
        self.slots = []
        self.slot_sig = {}
        self.params = []
        for line in tbody.splitlines():
            m = re.match(r'\s*(\w+)\s*:\s*fn\((.*?)\)\s*->\s*([^,\n]+)', line)
            if m:
                self.slots.append(m.group(1))
                self.slot_sig[m.group(1)] = signature(m.group(2), m.group(3))
                continue
            m = re.match(r'\s*(\w+)\s*:\s*usize\s*,?', line)
            if m:
                self.params.append(m.group(1))

        defined = {}
        for unit in UNITS:
            src = (self.root / (unit + '.sk')).read_text()
            for fn in re.findall(r'^pub fn (\w+)\s*\(', src, re.M):
                defined[fn] = unit

        self.unit = {}
        self.prototype = {}
        self.candidates = {s: [] for s in self.slots}
        self.kernels = {f: [] for f in FAMILIES}
        longest = sorted(self.slots, key=len, reverse=True)

        for fam, lo, hi, name in re.findall(
            r'^@kernel\((\w+),\s*(\d+)\.\.(\d+)\)\s+extern fn (\w+)\(', common, re.M
        ):
            assert fam in FAMILIES, 'unknown kernel family %s for %s' % (fam, name)
            assert name in defined, 'common.sk declares kernel %s, not defined in any unit' % name
            self.kernels[fam].append((name, int(lo), int(hi)))
            self.unit[name] = defined[name]
            self.prototype[name] = FAMILIES[fam]

        for name, params, ret in re.findall(r'^extern fn (\w+)\((.*?)\)\s*->\s*(.+)$', common, re.M):
            slot = next((s for s in longest if re.fullmatch(r'%s_(%s|rep)(_[a-z0-9]+)?' % (s, '|'.join(UNITS)), name)), None)
            if not slot or name.endswith('_jcc'):
                continue
            assert name in defined, 'common.sk declares %s, not defined in any unit' % name
            self.candidates[slot].append(name)
            self.unit[name] = defined[name]
            self.prototype[name] = signature(params, ret)

        # Every candidate & kernel has a _jcc twin (cloned by strcc.py when referenced)
        for fns in self.candidates.values():
            for name in list(fns):
                tw = name + '_jcc'
                fns.append(tw)
                self.unit[tw] = self.unit[name]
                self.prototype[tw] = self.prototype[name]
        for ks in self.kernels.values():
            for name, lo, hi in list(ks):
                tw = name + '_jcc'
                ks.append((tw, lo, hi))
                self.unit[tw] = self.unit[name]
                self.prototype[tw] = self.prototype[name]

        rank_u = list(UNITS)
        for slot, fns in self.candidates.items():
            assert fns, 'no candidate for slot %s' % slot
            fns.sort(key=lambda fn: (fn.endswith('_jcc'), -rank_u.index(self.unit[fn]), len(fn), fn))

    def able(self, slot, facts):
        want_jcc = 'JCC' in facts
        fns = [fn for fn in self.candidates[slot] if set(UNITS[self.unit[fn]]) <= set(facts)]
        if not want_jcc:
            fns = [fn for fn in fns if not fn.endswith('_jcc')]
        else:
            # Keep only JCC twin when available (01ae302)
            jcc_stems = {fn[:-4] for fn in fns if fn.endswith('_jcc')}
            fns = [fn for fn in fns if fn.endswith('_jcc') or fn not in jcc_stems]
        return fns

    def order(self, slot, facts):
        fam, _, k = slot.partition('.')
        if not k:
            return self.able(slot, facts)
        want_jcc = 'JCC' in facts
        rank_u = list(UNITS)
        fns = [name for name, lo, hi in self.kernels[fam] if lo <= int(k) <= hi and set(UNITS[self.unit[name]]) <= set(facts)]
        if not want_jcc:
            fns = [fn for fn in fns if not fn.endswith('_jcc')]
        else:
            jcc_stems = {fn[:-4] for fn in fns if fn.endswith('_jcc')}
            fns = [fn for fn in fns if fn.endswith('_jcc') or fn not in jcc_stems]
        return sorted(fns, key=lambda fn: (objective.rank(fn, facts, fns), -rank_u.index(self.unit[fn])))

    def classes(self, facts):
        return [slot for slot in ('%s.%d' % (fam, k) for fam in FAMILIES for k in range(64)) if self.order(slot, facts)]

    def declaration(self, name):
        params, ret = self.prototype[name]
        return 'extern fn %s(%s) -> %s' % (name, params, ret)


def name_of(facts):
    return '_'.join(f.lower() for f in facts) or 'base'


def decide(root=ROOT, fleet_dir=None):
    root = Path(root).resolve()
    src = Sources(root)
    fdir = Path(fleet_dir) if fleet_dir else (root / 'dev/lab/fleet')
    runs = objective.load_fleet(fdir)
    bit_order = sorted(src.bits, key=src.bits.get)
    all_bits = sorted({0} | {r.facts for r in runs if r.facts}, key=lambda b: (bin(b).count('1'), b))

    kinds = []
    for bits in all_bits:
        facts = tuple(f for f in bit_order if bits & src.bits[f])
        kruns = [r for r in runs if r.facts == bits]
        every = list(src.slots) + src.classes(facts)
        able = {slot: src.order(slot, facts) for slot in every}
        solver = objective.Solver(kruns, able, facts) if kruns else None
        slots = {}
        for slot in every:
            pick = solver.pick_slot(slot, able[slot]) if solver else None
            if pick is not None:
                slots[slot] = (pick, 'measured')
                continue
            # Unmeasured class (dead small class or class > GRID_TO): inherit from class below if legal
            fam, _, k = slot.partition('.')
            if k:
                below = slots.get('%s.%d' % (fam, int(k) - 1))
                if below and below[0] in able[slot]:
                    slots[slot] = (below[0], 'inherited')
                    continue
            # Fallback to CPU-facts preferred order
            best_default = min(able[slot], key=lambda fn: objective.rank(fn, facts, able[slot]))
            slots[slot] = (best_default, 'facts')

        # Hardware ERMS/FSRM rep-string regimes (copy_no / fill) are physically
        # contiguous between their lower startup crossover and upper NT crossover;
        # an isolated rep -> vector_loop -> rep dip in the middle classes is an
        # L2-warm microbenchmark artifact that hurts mixed L1/L2/DRAM workloads.
        for fam in ('copy_no', 'copy_of', 'fill'):
            rep_cls = [k for k in range(64) if '%s.%d' % (fam, k) in slots and '_rep' in slots['%s.%d' % (fam, k)][0]]
            if len(rep_cls) >= 2:
                lo, hi = rep_cls[0], rep_cls[-1]
                rep_fn = slots['%s.%d' % (fam, hi)][0]
                for k in range(lo + 1, hi):
                    sk = '%s.%d' % (fam, k)
                    if sk in slots and rep_fn in able[sk] and '_rep' not in slots[sk][0]:
                        slots[sk] = (rep_fn, 'rep-hull')

        settings = {}
        for s, choices in SETTINGS.items():
            pick = solver.pick_slot(s, choices) if solver else None
            if pick is not None:
                settings[s] = (pick, 'measured')
            else:
                settings[s] = (SETTING_DEFAULTS[s], 'default')

        kinds.append({
            'bits': bits, 'facts': facts, 'name': name_of(facts),
            'runs': kruns, 'solver': solver, 'slots': slots, 'settings': settings,
        })

    configs = []
    for kind in kinds:
        table = {slot: kind['slots'][slot][0] for slot in src.slots}
        classes = {fam: {} for fam in FAMILIES}
        for slot in src.classes(kind['facts']):
            fam, k = slot.split('.')
            classes[fam][int(k)] = kind['slots'][slot][0]
        fns = set(table.values()) | {fn for by in classes.values() for fn in by.values()}
        params = {s: kind['settings'][s][0] for s in src.params}
        made = (table, classes, params)
        same = next((c for c in configs if (c['table'], c['classes'], c['params']) == made), None)
        if same:
            same['kinds'].append(kind)
            continue
        needs = sorted({f for fn in fns for f in UNITS[src.unit[fn]]}, key=bit_order.index)
        configs.append({'name': kind['name'], 'needs': needs, 'kinds': [kind], 'table': table, 'classes': classes, 'params': params})

    assert not configs[0]['needs'], 'base config needs %s' % ' '.join(configs[0]['needs'])
    return src, kinds, configs


def make(root=ROOT, fleet_dir=None):
    src, kinds, configs = decide(root, fleet_dir)
    mask = lambda facts: ' | '.join('STR_' + f for f in facts) or '0'

    def fmt_table(config, indent):
        fns = ['.%s = %s,' % (slot, config['table'][slot]) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for fam, by in config['classes'].items():
            row = [by[k] if k in by else 'null' for k in range(64)]
            out.append(indent + '.%s = {' % fam)
            out += [indent + '    ' + ', '.join(row[i:i + 8]) + ',' for i in range(0, 64, 8)]
            out.append(indent + '},')
        for s in src.params:
            v = config['params'].get(s, SETTING_DEFAULTS.get(s, str(PROBE_DEFAULT)))
            out.append(indent + '.%s = %s,' % (s, 'SIZE_MAX' if str(v) in (str(objective.NEVER), 'SIZE_MAX', 'never') else int(v)))
        return '\n'.join(out)

    text = ['import dispatch_types', '']
    text += [src.declaration(fn) for fn in sorted(name for name in src.prototype if name.endswith('_jcc'))] + ['']
    text += ['pub var str_table: str_table = {', fmt_table(configs[0], '    '), '}', '',
             '@internal', 'const str_configs: []str_config = {']
    for c in configs:
        text += ['    {"%s", %s, {' % (c['name'], mask(c['needs'])), fmt_table(c, '        '), '    }},']
    text += ['}', '', '@internal', 'const str_kinds: []str_kind = {']
    for i, c in enumerate(configs):
        for kind in c['kinds']:
            text.append('    {%s, %d},' % (mask(kind['facts']), i))
    text += ['}', '', '@internal', 'const str_nkinds: u32 = len(str_kinds) as u32', '',
             'when STR_TEST {',
             '    pub const str_nconfigs: u32 = len(str_configs) as u32', '',
             '    pub const str_candidates: []str_config = {']
    for unit, facts in UNITS.items():
        mine = {slot: [fn for fn in fns if src.unit[fn] == unit] for slot, fns in src.candidates.items()}
        for r in range(max(len(fns) for fns in mine.values())):
            row = ['.%s = %s,' % (slot, fns[r]) for slot, fns in mine.items() if len(fns) > r]
            lines = [' '.join(row[i:i + 4]) for i in range(0, len(row), 4)]
            text += ['        {"%s", %s, {' % (unit, mask(facts))] + ['            ' + line for line in lines] + ['        }},']
    text += ['    }', '', '    pub const str_ncandidates: u32 = len(str_candidates) as u32', '',
             '    pub const str_kernels: []str_kernel = {']
    for i, fam in enumerate(FAMILIES):
        for name, lo, hi in src.kernels[fam]:
            fns = ', '.join(name if f == ('copy' if fam.startswith('copy') else fam) else 'null' for f in ('copy', 'fill', 'cmp', 'chr'))
            text.append('        {"%s", %s, %d, %d, %d, %s},' % (name, mask(UNITS[src.unit[name]]), lo, hi, i, fns))
    text += ['    }', '', '    pub const str_nkernels: u32 = len(str_kernels) as u32', '}']
    return '\n'.join(text + [''])


def why(root=ROOT, fleet_dir=None):
    src, kinds, configs = decide(root, fleet_dir)
    lines = []
    say = lines.append
    say('configs: %s' % '; '.join('%s = %s' % (c['name'], ', '.join('{%s}' % ' '.join(k['facts']) for k in c['kinds'])) for c in configs))
    for kind in kinds:
        config = next(c for c in configs if kind in c['kinds'])
        say('=' * 100)
        say('{%s} -> %s (%d runs: %s)' % (' '.join(kind['facts']), config['name'], len(kind['runs']),
                                          ', '.join(r.name for r in kind['runs']) or '-'))
        solver = kind['solver']
        if not solver:
            continue
        for slot, (best, close, nrows, nruns, pick) in sorted(solver.pooled.items(),
                                                              key=lambda kv: (kv[0].split('.')[0], int(kv[0].split('.')[1]) if '.' in kv[0] else 0)):
            close_s = ', '.join('%s %+.2f%% SE=%.2f%%' % (n, d, s) for n, (d, s) in close.items())
            final = kind['slots'].get(slot)
            note = ' [rep-hull -> %s]' % final[0] if final and final[1] == 'rep-hull' else ''
            say('  %-14s -> %-26s (%d runs, %d pairs; best=%s; close: %s)%s' % (slot, pick, nruns, nrows, best, close_s, note))
    return '\n'.join(lines) + '\n'


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('out', nargs='?', help='output path (default stdout)')
    ap.add_argument('--why', action='store_true')
    ap.add_argument('--fleet', default='', help='fleet directory (default dev/lab/fleet)')
    args = ap.parse_args()
    fdir = args.fleet or None
    if args.why:
        sys.stdout.write(why(ROOT, fdir))
    elif args.out:
        Path(args.out).write_text(make(ROOT, fdir))
    else:
        sys.stdout.write(make(ROOT, fdir))
    return 0


if __name__ == '__main__':
    sys.exit(main())
