#!/usr/bin/env python3
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNITS = {'sse2': (), 'sse42': ('SSE42',), 'avx2': ('SSE42', 'AVX2'), 'evex': ('SSE42', 'AVX2', 'AVX512'), 'evex512': ('SSE42', 'AVX2', 'AVX512')}
ROWS = (4, 4, 4, 4, 4)
PROBE = 4096
COPY = ('void *', 'u8 *d, const u8 *s, size_t n')
FAMILIES = {'copy_no': COPY, 'copy_of': COPY, 'copy_ob': COPY, 'fill': ('void *', 'u8 *d, int c, size_t n'), 'cmp': ('int ', 'const u8 *a, const u8 *b, size_t n'),
            'chr': ('void *', 'const u8 *s, u8 c, size_t n')}
TYPES = {'void', 'char', 'int', 'unsigned', 'long', 'size_t', 'u8', 'const'}


def load(root, name, path):
    spec = importlib.util.spec_from_file_location(name, root / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def signature(ret, params):
    out = []
    for p in params.split(','):
        tokens = re.findall(r'\w+|\*', p)
        if len(tokens) > 1 and tokens[-1] not in TYPES and tokens[-1] != '*':
            tokens = tokens[:-1]
        out.append(' '.join(tokens))
    return ' '.join(re.findall(r'\w+|\*', ret)), tuple(out)


class Sources:

    def __init__(self, root):
        text = (root / 'common.h').read_text()
        self.bits = {name: int(value) for name, value in re.findall(r'\bSTR_(\w+) = (\d+)', (root / 'dispatch.h').read_text())}
        body = re.search(r'struct str_table \{(.*?)\n\};', text, re.S).group(1)
        self.params = re.findall(r'^\s*size_t (\w+);', body, re.M)
        field = r'^\s*([\w \*]+?)\(\*(\w+)\)\((.*?)\);'
        self.slots = {m[1]: signature(m[0], m[2]) for m in re.findall(field, body, re.M)}
        entries = set(re.findall(r'\bstr_(\w+)\(', text))
        self.public = [slot for slot in self.slots if slot in entries]
        assert sum(ROWS) == len(self.slots), list(self.slots)
        defined = {}
        for unit in UNITS:
            for name in re.findall(r'^(?!static\b)[\w][\w \*]*?\b(\w+)\([^;{]*\) \{$', (root / (unit + '.c')).read_text(), re.M):
                defined[name] = unit
        self.candidates = {slot: [] for slot in self.slots}
        self.unit, self.prototype = {}, {}
        longest = sorted(self.slots, key=len, reverse=True)
        self.kernels = {family: [] for family in FAMILIES}
        declared = re.findall(r'^([\w \*]+?)\b(\w+)\((.*?)\);', text, re.M)
        for macro, name, lo, hi in re.findall(r'^STR_(COPY_NO|COPY_OF|COPY_OB|FILL|CMP|CHR)\((\w+), (\d+), (\d+)\)$', text, re.M):
            assert name in defined, 'common.h declares the kernel %s, which no unit defines' % name
            self.kernels[macro.lower()].append((name, int(lo), int(hi)))
            self.unit[name], self.prototype[name] = defined[name], FAMILIES[macro.lower()]
            declared.append(FAMILIES[macro.lower()][:1] + (name,) + FAMILIES[macro.lower()][1:])
        for ret, name, params in declared:
            slot = next((s for s in longest if re.fullmatch(r'%s_(%s|rep)(_[a-z0-9]+)?' % (s, '|'.join(UNITS)), name)), None)
            if not slot or name.endswith('_jcc'):
                continue
            assert name in defined, 'common.h declares %s, which no unit defines' % name
            assert signature(ret, params) == self.slots[slot], '%s is not of the type of the slot %s' % (name, slot)
            self.candidates[slot].append(name)
            self.unit[name], self.prototype[name] = defined[name], (ret, params)
        for fns in self.candidates.values():
            for name in list(fns):
                fns.append(name + '_jcc')
                self.unit[name + '_jcc'], self.prototype[name + '_jcc'] = self.unit[name], self.prototype[name]
        for kernels in self.kernels.values():
            for name, lo, hi in list(kernels):
                kernels.append((name + '_jcc', lo, hi))
                self.unit[name + '_jcc'], self.prototype[name + '_jcc'] = self.unit[name], self.prototype[name]
        rank = list(UNITS)
        for slot, fns in self.candidates.items():
            assert fns, 'no implementation of %s' % slot
            fns.sort(key=lambda fn: -rank.index(self.unit[fn]))

    def able(self, slot, facts):
        return [fn for fn in self.candidates[slot] if set(UNITS[self.unit[fn]]) <= set(facts)]

    def order(self, slot, facts):
        family, _, k = slot.partition('.')
        if not k:
            return self.able(slot, facts)
        rank = list(UNITS)
        fns = [name for name, lo, hi in self.kernels[family] if lo <= int(k) <= hi and set(UNITS[self.unit[name]]) <= set(facts)]
        return sorted(fns, key=lambda fn: -rank.index(self.unit[fn]))

    def classes(self, facts):
        return [slot for slot in ('%s.%d' % (family, k) for family in FAMILIES for k in range(64)) if self.order(slot, facts)]

    def declaration(self, name):
        ret, params = self.prototype[name]
        return '%s%s(%s);' % (ret, name, params)


_made = {}


def name_of(facts):
    return '_'.join(f.lower() for f in facts) or 'base'


def decide(root=ROOT):
    root = Path(root).resolve()
    if root in _made:
        return _made[root]
    src = Sources(root)
    load(root, 'strbench', 'dev/lab/strbench.py')
    fleet = load(root, 'str_fleet', 'dev/lab/fleet.py')
    sys.modules['fleet'] = fleet
    objective = load(root, 'str_objective', 'dev/lab/objective.py')
    units = fleet.load()
    res = {k: float(v) for k, v in re.findall(r'^#define RES_(\w+) ([\d.]+)$', (root / 'dev/lab/kbench.c').read_text(), re.M)}
    order = sorted(src.bits, key=src.bits.get)
    newest = sorted(units, key=lambda u: (-int(u.run.version or 0), u.name))
    kinds = []
    for bits in sorted({0} | {fleet.facts_of(u) for u in units}, key=lambda b: (bin(b).count('1'), b)):
        facts = tuple(f for f in order if bits & src.bits[f])
        runs = [u for u in units if fleet.facts_of(u) == bits]
        kind = {'bits': bits, 'facts': facts, 'name': name_of(facts), 'runs': runs, 'slots': {}, 'settings': {}}
        every = list(src.slots) + src.classes(facts)
        able = {slot: src.order(slot, facts) for slot in every}
        for slot in every:
            assert able[slot], 'no implementation of %s for a machine with the facts %s' % (slot, ' '.join(facts) or 'of any x86-64')
        slots = objective.Tournament(runs, able, 'slot_win', 'slot_order', 'slot_ab', facts, res['TRACE']) if runs else None
        grid = objective.Tournament(runs, able, 'grid_win', 'grid_order', 'grid_ab', facts, res['GRID']) if runs else None
        mine = [u for u in newest if u in runs]
        picks, _ = slots.choose() if slots else ({}, {})
        sized, fixed = grid.choose() if grid else ({}, {})
        kind['tournament'], kind['grid'], kind['picks'], kind['sized'] = slots, grid, picks, sized
        for slot in every:
            family, _, k = slot.partition('.')
            below = kind['slots'].get('%s.%d' % (family, int(k) - 1)) if k else None
            below = below[0] if below and below[0] in able[slot] else None
            ran = next((u.table[slot] for u in mine if u.table.get(slot) in able[slot]), None)
            if objective.large(slot):
                pick = sized[slot].split('+')[0] if slot in sized else below or ran
            else:
                pick = picks.get(slot) or ran or below
            kind['slots'][slot] = (pick or able[slot][0], {}, able[slot])
        for setting, readers in fleet.SETTINGS.items():
            fns = [fn for fn in readers if fn in src.unit and set(UNITS[src.unit[fn]]) <= set(facts)]
            if not fns:
                continue
            value = fixed.get(setting) or picks.get(setting) or next((u.params[setting] for u in mine if setting in u.params), None)
            value = value or next((u.params[setting] for u in newest if setting in u.params), None)
            value = int(objective.setting_value(value)) if value is not None else PROBE
            kind['settings'][setting] = (value, {}, fns, setting not in picks and setting not in fixed)
        kinds.append(kind)
    configs = []
    for kind in kinds:
        table = {slot: kind['slots'][slot][0] for slot in src.slots}
        classes = {family: {} for family in FAMILIES}
        for slot in src.classes(kind['facts']):
            classes[slot.split('.')[0]][int(slot.split('.')[1])] = kind['slots'][slot][0]
        fns = set(table.values()) | {fn for by in classes.values() for fn in by.values()}
        params = {s: v[0] for s, v in kind['settings'].items() if fns & set(v[2])}
        params.update({s: params.get(s, PROBE) for s in fleet.PLACED})
        made = (table, classes, params)
        same = next((c for c in configs if (c['table'], c['classes'], c['params']) == made), None)
        if same:
            same['kinds'].append(kind)
            continue
        needs = sorted({f for fn in fns for f in UNITS[src.unit[fn]]}, key=order.index)
        configs.append({'name': kind['name'], 'needs': needs, 'kinds': [kind], 'table': table, 'classes': classes, 'params': params})
    assert not configs[0]['needs'], 'the table before the constructor needs %s' % ' '.join(configs[0]['needs'])
    _made[root] = (src, kinds, configs)
    return _made[root]


def make(root=ROOT):
    src, kinds, configs = decide(root)
    never = sys.modules['str_fleet'].NEVER
    mask = lambda facts: ' | '.join('STR_' + f for f in facts) or '0'

    def table(config, indent):
        fns = ['.%s = %s,' % (slot, config['table'][slot]) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for family, by in config['classes'].items():
            row = [by[k] if k in by else '0' for k in range(64)]
            out.append(indent + '.%s = {' % family)
            out += [indent + '    ' + ', '.join(row[i:i + 8]) + ',' for i in range(0, 64, 8)]
            out.append(indent + '},')
        for s in src.params:
            v = config['params'].get(s)
            out.append(indent + '.%s = %s,' % (s, 'SIZE_MAX' if v is None or v in (never, float('inf')) else int(v)))
        return '\n'.join(out)

    text = []
    text += [src.declaration(fn) for fn in sorted(name for name in src.prototype if name.endswith('_jcc'))] + ['']
    text += ['struct str_table str_table = {', table(configs[0], '    '), '};', '',
             'STR_INTERNAL const struct str_config str_configs[] = {']
    for c in configs:
        text += ['    {"%s", %s, {' % (c['name'], mask(c['needs'])), table(c, '        '), '    }},']
    text += ['};', '', 'STR_INTERNAL const struct str_kind str_kinds[] = {']
    for i, c in enumerate(configs):
        for kind in c['kinds']:
            text.append('    {%s, %d},' % (mask(kind['facts']), i))
    text += ['};', '', 'STR_INTERNAL const unsigned str_nkinds = sizeof str_kinds / sizeof str_kinds[0];', '',
             '#ifdef STR_TEST', 'const unsigned str_nconfigs = sizeof str_configs / sizeof str_configs[0];', '',
             'const struct str_config str_candidates[] = {']
    for unit, facts in UNITS.items():
        mine = {slot: [fn for fn in fns if src.unit[fn] == unit] for slot, fns in src.candidates.items()}
        for r in range(max(len(fns) for fns in mine.values())):
            row = ['.%s = %s,' % (slot, fns[r]) for slot, fns in mine.items() if len(fns) > r]
            lines = [' '.join(row[i:i + 4]) for i in range(0, len(row), 4)]
            text += ['    {"%s", %s, {' % (unit, mask(facts))] + ['        ' + line for line in lines] + ['    }},']
    text += ['};', '', 'const unsigned str_ncandidates = sizeof str_candidates / sizeof str_candidates[0];', '',
             'const struct str_kernel str_kernels[] = {']
    for i, family in enumerate(FAMILIES):
        for name, lo, hi in src.kernels[family]:
            fns = ', '.join(name if f == ('copy' if family.startswith('copy') else family) else '0' for f in ('copy', 'fill', 'cmp', 'chr'))
            text.append('    {"%s", %s, %d, %d, %d, %s},' % (name, mask(UNITS[src.unit[name]]), lo, hi, i, fns))
    text += ['};', '', 'const unsigned str_nkernels = sizeof str_kernels / sizeof str_kernels[0];', '#endif']
    return '\n'.join(text + [''])


def why(root=ROOT):
    src, kinds, configs = decide(root)
    lines = []
    say = lines.append
    say('the configurations: %s' % '; '.join('%s = %s' % (c['name'], ', '.join('{%s}' % ' '.join(k['facts']) for k in c['kinds'])) for c in configs))
    say('each slot below 513 bytes takes the pick of its tournaments on the mixed trace without its calls above 512 bytes, each slot from 513 '
        'bytes the pick of its tournaments on the grid: each paired comparison of each run an equation, the cost of the challenger less the cost '
        'of the leader its log ratio, of weight 1/SE^2, the costs of each machine by least squares over its runs, the costs of a kind the mean of '
        'its machines\' with equal weight; of the candidates within the resolution or Holm\'s z standard errors of the fastest the first by the '
        'CPU\'s facts (a _jcc twin only with STR_JCC, evex512 before evex only with STR_ZMM, wider before narrower, smaller thresholds), then '
        'the first in the order; the runs added one by one in the order they started, a candidate becomes close within half that bound and stays '
        'close up to one and a half of it; a probe\'s piece one for its family: for each piece each slot\'s pick with the probe at that piece '
        'alone, the sum of those picks\' distances to each slot\'s fastest and its standard error, the smallest piece within the resolution or '
        'z standard errors of the least sum, by the same half and one and a half; of runs without standard errors the pick of most')
    for kind in kinds:
        config = next(c for c in configs if kind in c['kinds'])
        say('=' * 110)
        say('{%s}: the configuration %s' % (' '.join(kind['facts']), config['name']))
        say('   %d runs: %s' % (len(kind['runs']), ', '.join(u.name for u in kind['runs']) or '-'))
        for part, picks in (('tournament', kind['picks']), ('grid', kind['sized'])):
            t = kind[part]
            if not t:
                continue
            for slot in sorted(t.cands, key=lambda s: (s.split('.')[0], int(s.split('.')[1]) if '.' in s else 0)):
                say('   %-13s %-34s the winners %s' % (slot, picks[slot], ', '.join(t.wins[slot])))
                if slot in t.pooled:
                    best, close, nrows, nruns = t.pooled[slot]
                    say('      %d runs, %d comparisons; within reach of %s: %s' % (nruns, nrows, best, ', '.join('%s %+.2f%% SE %.2f' % (n, d, s) for n, (d, s) in close.items())))
                for name, leader, challenger, runs, pct, fast, slow, level, verdict, *_ in t.paths[slot]:
                    if verdict != 'slower':
                        say('      %s: %s against %s, %d runs a side, %+.2f%%, p %.3g/%.3g at %.3g: %s' % (name, challenger, leader, runs, pct, fast, slow, level, verdict))
        for setting, (value, record, readers, unmeasured) in kind['settings'].items():
            if unmeasured:
                say('   %-13s %-22s not measured: what ran' % (setting, value))
    return '\n'.join(lines) + '\n'


def main():
    args = sys.argv[1:]
    if args == ['--why']:
        sys.stdout.write(why())
    elif len(args) == 1:
        Path(args[0]).write_text(make())
    else:
        sys.stdout.write(make())
    return 0


if __name__ == '__main__':
    sys.exit(main())
