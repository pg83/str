#!/usr/bin/env python3
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNITS = {'sse2': (), 'sse42': ('SSE42',), 'avx2': ('SSE42', 'AVX2'), 'evex': ('SSE42', 'AVX2', 'AVX512'), 'evex512': ('SSE42', 'AVX2', 'AVX512')}
ROWS = (4, 4, 4, 3, 3, 1, 4)
PROBE = 4096
FAMILIES = {'copy': ('void *', 'u8 *d, const u8 *s, size_t n'), 'fill': ('void *', 'u8 *d, int c, size_t n')}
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
        for macro, name, lo, hi in re.findall(r'^STR_(COPY|FILL)\((\w+), (\d+), (\d+)\)$', text, re.M):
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

    def twin(self, name):
        ret, params = self.prototype[name]
        return '%s%s_jcc(%s);' % (ret, name, params)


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
    order = sorted(src.bits, key=src.bits.get)
    newest = sorted(units, key=lambda u: (-int(u.run.version or 0), u.name))
    kinds = []
    for bits in sorted({0} | {fleet.facts_of(u) for u in units}, key=lambda b: (bin(b).count('1'), b)):
        facts = tuple(f for f in order if bits & src.bits[f])
        runs = [u for u in units if fleet.facts_of(u) == bits]
        padded = {u.name.split('~')[0]: any(v.endswith('_jcc') for v in u.table.values()) for u in runs}
        kind = {'bits': bits, 'facts': facts, 'name': name_of(facts), 'runs': runs, 'jcc': sum(padded.values()) * 2 > len(padded), 'slots': {}, 'settings': {}}
        every = list(src.slots) + src.classes(facts)
        able = {slot: [objective.plain(fn) for fn in src.order(slot, facts)] for slot in every}
        for slot in every:
            assert able[slot], 'no implementation of %s for a machine with the facts %s' % (slot, ' '.join(facts) or 'of any x86-64')
        model = objective.Kind(runs, able) if runs else None
        mine = [m for u in newest for m in (model.machines if model else []) if m.u is u]
        picks, score = model.optimize(mine[0].ran) if model and model.choices else ({}, 0.0)
        kind['model'], kind['picks'], kind['score'] = model, picks, score
        for slot in every:
            pick = picks.get(slot) or next((m.ran[slot] for m in mine if m.ran.get(slot) in able[slot]), None)
            if pick is None and '.' in slot:
                family, k = slot.split('.')
                below = kind['slots'].get('%s.%d' % (family, int(k) - 1))
                pick = below[0] if below and below[0] in able[slot] else None
            kind['slots'][slot] = (pick or able[slot][0], {}, able[slot])
        for setting, readers in fleet.SETTINGS.items():
            fns = [fn for fn in readers if fn in src.unit and set(UNITS[src.unit[fn]]) <= set(facts)]
            if not fns:
                continue
            value = picks.get(setting) or next((m.ran[setting] for m in mine if setting in m.ran), None)
            value = value or next((u.params[setting] for u in newest if setting in u.params), None)
            value = int(value) if value is not None else PROBE
            kind['settings'][setting] = (value, {}, fns, setting not in picks)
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
        made = (table, classes, params, kind['jcc'])
        same = next((c for c in configs if (c['table'], c['classes'], c['params'], c['jcc']) == made), None)
        if same:
            same['kinds'].append(kind)
            continue
        needs = sorted({f for fn in fns for f in UNITS[src.unit[fn]]}, key=order.index)
        configs.append({'name': kind['name'], 'needs': needs, 'kinds': [kind], 'table': table, 'classes': classes, 'params': params, 'jcc': kind['jcc']})
    assert not configs[0]['needs'], 'the table before the constructor needs %s' % ' '.join(configs[0]['needs'])
    _made[root] = (src, kinds, configs)
    return _made[root]


def make(root=ROOT):
    src, kinds, configs = decide(root)
    never = sys.modules['str_fleet'].NEVER
    mask = lambda facts: ' | '.join('STR_' + f for f in facts) or '0'

    def table(config, indent):
        pad = '_jcc' if config['jcc'] else ''
        fns = ['.%s = %s%s,' % (slot, config['table'][slot], pad) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for family, by in config['classes'].items():
            row = ['%s%s' % (by[k], pad) if k in by else '0' for k in range(64)]
            out.append(indent + '.%s = {' % family)
            out += [indent + '    ' + ', '.join(row[i:i + 8]) + ',' for i in range(0, 64, 8)]
            out.append(indent + '},')
        for s in src.params:
            v = config['params'].get(s)
            out.append(indent + '.%s = %s,' % (s, 'SIZE_MAX' if v is None or v in (never, float('inf')) else int(v)))
        return '\n'.join(out)

    text = []
    twins = sorted({fn for c in configs if c['jcc'] for fn in list(c['table'].values()) + [fn for by in c['classes'].values() for fn in by.values()]})
    text += [src.twin(fn) for fn in twins] + ['']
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
    for family in FAMILIES:
        for name, lo, hi in src.kernels[family]:
            text.append('    {"%s", %s, %d, %d, %s},' % (name, mask(UNITS[src.unit[name]]), lo, hi, '%s, 0' % name if family == 'copy' else '0, %s' % name))
    text += ['};', '', 'const unsigned str_nkernels = sizeof str_kernels / sizeof str_kernels[0];', '#endif']
    return '\n'.join(text + [''])


def why(root=ROOT):
    src, kinds, configs = decide(root)
    import math
    lines = []
    say = lines.append
    say('the configurations: %s' % '; '.join('%s = %s' % (c['name'], ', '.join('{%s}' % ' '.join(k['facts']) for k in c['kinds'])) for c in configs))
    say('the aim: the geometric mean of S1, the mixed trace against the table that ran, S2, the geometric mean of the functions\' traces, and S3, '
        'the worst row (trace, cell or sweep point) against the best any candidate reaches there; a move is judged by the worst of the rows it changes')
    for kind in kinds:
        config = next(c for c in configs if kind in c['kinds'])
        model = kind['model']
        say('=' * 110)
        say('{%s}: the configuration %s%s' % (' '.join(kind['facts']), config['name'], '; laid out for the JCC erratum, as its runs measured it' if kind['jcc'] else ''))
        say('   %d runs: %s' % (len(kind['runs']), ', '.join(u.name for u in kind['runs']) or '-'))
        if not model:
            say('   no run: each slot the first implementation declared')
            continue
        for m in model.machines:
            ts = [math.exp(x) for x in m.terms()]
            names = ['S1', 'S2', 'S3'][3 - len(ts):] if len(ts) < 3 and m.mixed is None else ['S1', 'S2', 'S3'][:len(ts)]
            say('   %-36s %s; worst row %s' % (m.u.name, ', '.join('%s %.4f' % nt for nt in zip(names, ts)), m.worst_row()))
        for slot in sorted(model.choices):
            pick = kind['picks'][slot]
            here = model.score(slot, pick)
            alts = sorted(((here - model.score(slot, v), v) for v in model.choices[slot] if v != pick))
            say('   %-13s %-22s %s' % (slot, pick, '; '.join('%s %+.2f%%' % (v, -100 * d) for d, v in alts)))
        for setting, (value, record, readers, unmeasured) in kind['settings'].items():
            if unmeasured:
                say('   %-13s %-22s not measured at two values here: what ran' % (setting, value))
    return '\n'.join(lines) + '\n'


def top(root=ROOT, count=12):
    src, kinds, configs = decide(root)
    import math
    lines = []
    for kind in kinds:
        model = kind['model']
        for m in (model.machines if model else []):
            lines.append('%s, %s: the worst rows of the chosen table against the best a candidate reaches there' % (kind['name'], m.u.name))
            for i in m.order[:count]:
                lines.append('   %6.2fx  %s' % (math.exp(m.p[i] - m.best[i]), m.keys[i]))
    return '\n'.join(lines) + '\n'


def main():
    args = sys.argv[1:]
    if args == ['--why']:
        sys.stdout.write(why())
    elif args == ['--top']:
        sys.stdout.write(top())
    elif len(args) == 1:
        Path(args[0]).write_text(make())
    else:
        sys.stdout.write(make())
    return 0


if __name__ == '__main__':
    sys.exit(main())
