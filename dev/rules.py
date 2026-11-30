#!/usr/bin/env python3
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
UNITS = {'sse2': (), 'sse42': ('SSE42',), 'avx2': ('SSE42', 'AVX2'), 'evex': ('SSE42', 'AVX2', 'AVX512'), 'evex512': ('SSE42', 'AVX2', 'AVX512')}
ROWS = (4, 4, 4, 3, 3, 1, 4)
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
    units = fleet.load()
    order = sorted(src.bits, key=src.bits.get)
    kinds = []
    for bits in sorted({0} | {fleet.facts_of(u) for u in units}, key=lambda b: (bin(b).count('1'), b)):
        facts = tuple(f for f in order if bits & src.bits[f])
        runs = [u for u in units if fleet.facts_of(u) == bits]
        padded = {u.name.split('~')[0]: any(v.endswith('_jcc') for v in u.table.values()) for u in runs}
        kind = {'bits': bits, 'facts': facts, 'name': name_of(facts), 'runs': runs, 'jcc': sum(padded.values()) * 2 > len(padded), 'slots': {}, 'settings': {}}
        for setting, readers in fleet.SETTINGS.items():
            able = [fn for fn in readers if fn in src.unit and set(UNITS[src.unit[fn]]) <= set(facts)]
            where = sorted({slot for slot, fns in src.candidates.items() for fn in fns if fn in able}, key=list(src.slots).index)
            if able:
                value, record = fleet.choose_setting(runs, setting, where, able)
                everyone = value is None
                if everyone:
                    value = fleet.choose_setting(units, setting, where, able)[0]
                assert value is not None, 'no run measured %s at two values' % setting
                kind['settings'][setting] = (value, record, able, everyone)
        at = {s: v[0] for s, v in kind['settings'].items()}

        def choose(slot, skip=(), facts=facts, runs=runs, at=at):
            order = src.order(slot, facts)
            assert order, 'no implementation of %s for a machine with the facts %s' % (slot, ' '.join(facts) or 'of any x86-64')
            return fleet.choose(runs, slot, order, skip, at) + (order,)

        every = list(src.slots) + src.classes(facts)
        for slot in every:
            kind['slots'][slot] = choose(slot)
        ran = {slot: {} for slot in every}
        for u in sorted(runs, key=lambda u: u.name):
            for slot in every:
                if u.table.get(slot):
                    ran[slot].setdefault(u.name.split('~')[0], fleet.ident(u, fleet.family_of(u.table[slot])))
        kind['without'] = fleet.settle(kind['slots'], ran, choose)
        kind['as'] = {}
        for slot in src.classes(facts):
            family, k = slot.split('.')
            below = '%s.%d' % (family, int(k) - 1)
            pick, record, able = kind['slots'][slot]
            if not record and below in kind['slots'] and (kind['slots'][below][1] or below in kind['as']) and kind['slots'][below][0] in able:
                kind['slots'][slot] = (kind['slots'][below][0], record, able)
                kind['as'][slot] = kind['as'].get(below, below)
        kinds.append(kind)
    configs = []
    for kind in kinds:
        table = {slot: kind['slots'][slot][0].split('+')[0] for slot in src.slots}
        classes = {family: {} for family in FAMILIES}
        for slot in src.classes(kind['facts']):
            classes[slot.split('.')[0]][int(slot.split('.')[1])] = kind['slots'][slot][0]
        fns = set(table.values()) | {fn for by in classes.values() for fn in by.values()}
        params = {s: v[0] for s, v in kind['settings'].items() if fns & set(v[2])}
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
    never = sys.modules['str_fleet'].NEVER
    pct = lambda x: '%.1f%%' % (100 * x)
    lines = []
    say = lines.append

    def rows(record, pick, key, show):
        for c in sorted(record, key=lambda c: (c != pick, record[c]['machines'] != record[c]['of'], key(c))):
            r = record[c]
            some = '' if r['machines'] == r['of'] else ' (on %d of the %d machines)' % (r['machines'], r['of'])
            at = ': %s on %s' % r['where'] if r['worst'] > 0 else ''
            say('      %-34s worst %7s, mean %6s%s%s' % (show(c), pct(r['worst']), pct(r['mean']), some, at))

    say('the configurations: %s' % '; '.join('%s = %s' % (c['name'], ', '.join('{%s}' % ' '.join(k['facts']) for k in c['kinds'])) for c in configs))
    for kind in kinds:
        config = next(c for c in configs if kind in c['kinds'])
        say('=' * 110)
        say('{%s}: the configuration %s%s' % (' '.join(kind['facts']), config['name'], '; laid out for the JCC erratum, as its runs measured it' if kind['jcc'] else ''))
        machines = sorted({u.name.split('~')[0] for u in kind['runs']})
        say('   %d machines, %d runs: %s' % (len(machines), len(kind['runs']), ', '.join(machines) or '-'))
        for setting, (value, record, readers, everyone) in kind['settings'].items():
            show = lambda v: 'never' if v == never else str(v)
            if everyone:
                say('   %-13s %-22s NOT MEASURED at two values on these machines (%s): every kind\'s runs\' together' % (setting, show(value), ', '.join(readers)))
            else:
                say('   %-13s %-22s' % (setting, show(value)))
            rows(record, value, lambda v: (record[v]['worst'], v), show)
        told = None
        for slot, (pick, record, order) in kind['slots'].items():
            if not record and '.' in slot:
                how = 'as %s, the last class measured' % kind['as'][slot] if slot in kind['as'] else 'the only one such a machine executes' if len(order) == 1 \
                    else 'NOT MEASURED against %s: the widest unit\'s' % ', '.join(order[1:])
                if told and told[1:] == (slot.split('.')[0], pick, how):
                    lines[told[0]] = '   %-13s %-22s %s' % ('%s-%s' % (lines[told[0]].split()[0].split('-')[0], slot.split('.')[1]), pick, how)
                else:
                    say('   %-13s %-22s %s' % (slot, pick, how))
                    told = (len(lines) - 1, slot.split('.')[0], pick, how)
                continue
            told = None
            if len(order) == 1:
                say('   %-13s %-22s the only one such a machine executes' % (slot, pick))
                continue
            if not record:
                say('   %-13s %-22s NOT MEASURED against %s: the widest unit\'s' % (slot, pick, ', '.join(order[1:])))
                continue
            place = lambda c: order.index(c.split('+')[0])
            say('   %-13s %-22s%s' % (slot, pick.split('+')[0], ''.join(' at %s' % x for x in pick.split('+')[1:])))
            rows(record, pick, lambda c: (record[c]['worst'], place(c)), lambda c: c)
            unmeasured = [fn for fn in order if fn not in {c.split('+')[0] for c in record}]
            if unmeasured:
                say('      not measured here: %s' % ', '.join(unmeasured))
            if slot in kind['without']:
                say('      judged without %s: another slot\'s choice takes them off' % ', '.join('%s on %s' % (cond, m) for m, cond in kind['without'][slot]))
    return '\n'.join(lines) + '\n'


def top(root=ROOT, count=40):
    src, kinds, configs = decide(root)
    found = []
    for kind in kinds:
        for setting, (value, record, readers, everyone) in kind['settings'].items():
            if value in record:
                found.append((record[value]['worst'], kind['name'], setting, str(value), record, value))
        for slot, (pick, record, order) in kind['slots'].items():
            if pick in record:
                found.append((record[pick]['worst'], kind['name'], slot, pick, record, pick))
    lines = ['%-27s %-13s %-34s %8s  %s' % ('kind', 'slot', 'choice', 'worst', 'under what, on which machine; then the next candidate')]
    for loss, name, slot, shown, record, pick in sorted(found, key=lambda f: (-f[0], f[1], f[2]))[:count]:
        r = record[pick]
        others = sorted((c for c in record if c != pick and record[c]['machines'] == record[c]['of']), key=lambda c: record[c]['worst'])
        nxt = '; next %s %.1f%% (%s on %s)' % ((others[0], 100 * record[others[0]]['worst']) + record[others[0]]['where']) if others else ''
        few = '' if r['machines'] == r['of'] else ' [measured on %d of %d machines]' % (r['machines'], r['of'])
        lines.append('%-27s %-13s %-34s %7.1f%%  %s on %s%s%s' % ((name, slot, shown, 100 * loss) + r['where'] + (few, nxt)))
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
