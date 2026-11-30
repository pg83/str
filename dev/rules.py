#!/usr/bin/env python3
"""The tables of operations, each kind of machine's, made from what the fleet measured.

    dev/rules.py [FILE]    the tables as C, to FILE or the standard output: dispatch.c's configs.inc
    dev/rules.py --why     every slot of every kind: the choice, each candidate's losses and on which runs

Nothing here names an implementation. What there is to choose from is read from the sources:
  the slots         struct str_table's fields (common.h), the public ones and the kernels;
  the candidates    every function common.h declares as SLOT_UNIT or SLOT_UNIT_VARIANT (fill_huge_rep:
                    of the unit that defines it), a candidate for SLOT;
  what one needs    the facts its unit's code is compiled for (UNITS).
A kind of machine is a set of the facts dispatch.c tells (str_host_of's bits, STR_* of common.h): KINDS
names the kinds that have a table; str_choose_for gives a machine the last one whose facts it has.

The choice is the fleet's (dev/lab/fleet.py, choose(); its outputs are in dev/lab/fleet/): the runs
of the machines with exactly a kind's facts, a slot's candidates the ones the kind executes, each
against the best of them on each run, none preferred, and the one that loses least over the runs
taken: a loss on the traces in steps of 2%, in a cell past the 10% bound in steps of 10%, counted
where a second run shows it too. The kernels are judged on every run of the kind's machines; the
entries only on those that ran the kind's own table, an entry's time being its table's kernels'
too. Less than a step apart the runs do not tell two candidates; there, and where nothing measured
them, the widest unit's is taken, the first declared (--why says which slots those are). A choice
that still loses on some runs is printed as what it is: the kind's machines want different things
there, so a fact is missing from dispatch.c, or the code wants work.

Every candidate goes into str_candidates as well, a row a unit's: the tests run them all, the ones
no table took too.

The text is made when dispatch.c is compiled (dev/opt/module.py; dev/coverage.py for gcc) and kept
nowhere: a new output in dev/lab/fleet/ is a new table at the next build.
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# a kind: its table's name, the facts of its machines, and whether its code is laid out for the JCC erratum (the padded
# twins, *_jcc: the kind with AVX-512 whose 512-bit registers lower the clock is Skylake-SP's family, which has it)
KINDS = (('sse2', (), False), ('sse42', ('SSE42',), False), ('avx2', ('SSE42', 'AVX2'), False),
         ('evex', ('SSE42', 'AVX2', 'AVX512'), True), ('evex512', ('SSE42', 'AVX2', 'AVX512', 'ZMM'), False))
# a unit: the facts its code needs to run, as it is compiled (dev/units.py); the widest last
UNITS = {'sse2': (), 'sse42': ('SSE42',), 'avx2': ('SSE42', 'AVX2'), 'evex': ('SSE42', 'AVX2', 'AVX512'), 'evex512': ('SSE42', 'AVX2', 'AVX512')}
ROWS = (4, 4, 4, 3, 3, 2, 2)  # the slots a line of the text
TYPES = {'void', 'char', 'int', 'unsigned', 'long', 'size_t', 'u8', 'const'}


def load(root, name, path):
    spec = importlib.util.spec_from_file_location(name, root / path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def signature(ret, params):
    """A prototype without its parameters' names: 'void *', ('u8 *', 'const u8 *', 'size_t')"""
    out = []
    for p in params.split(','):
        tokens = re.findall(r'\w+|\*', p)
        if len(tokens) > 1 and tokens[-1] not in TYPES and tokens[-1] != '*':
            tokens = tokens[:-1]
        out.append(' '.join(tokens))
    return ' '.join(re.findall(r'\w+|\*', ret)), tuple(out)


class Sources:
    """What common.h and the units say there is to choose from."""

    def __init__(self, root):
        text = (root / 'common.h').read_text()
        self.bits = {name: int(value) for name, value in re.findall(r'\bSTR_(\w+) = (\d+)', text)}
        body = re.search(r'struct str_table \{(.*?)\n\};', text, re.S).group(1)
        public, kernels = body.split('/* kernels', 1)
        field = r'^\s*([\w \*]+?)\(\*(\w+)\)\((.*?)\);'
        self.public = [m[1] for m in re.findall(field, public, re.M)]
        self.slots = {m[1]: signature(m[0], m[2]) for m in re.findall(field, body, re.M)}  # in the structure's order
        assert sum(ROWS) == len(self.slots), list(self.slots)
        defined = {}  # a function -> the unit that defines it
        for unit in UNITS:
            for name in re.findall(r'^(?!static\b)[\w][\w \*]*?\b(\w+)\([^;{]*\) \{$', (root / (unit + '.c')).read_text(), re.M):
                defined[name] = unit
        self.candidates = {slot: [] for slot in self.slots}  # slot -> [implementation], the widest unit's first, then as declared
        self.unit, self.prototype = {}, {}
        longest = sorted(self.slots, key=len, reverse=True)
        for ret, name, params in re.findall(r'^([\w \*]+?)\b(\w+)\((.*?)\);', text, re.M):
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
            fns.sort(key=lambda fn: -rank.index(self.unit[fn]))  # stable: as declared within a unit

    def able(self, slot, facts):
        """A slot's candidates that a machine with these facts executes, the preferred first"""
        return [fn for fn in self.candidates[slot] if set(UNITS[self.unit[fn]]) <= set(facts)]

    def twin(self, name):
        ret, params = self.prototype[name]
        return '%s%s_jcc(%s);' % (ret, name, params)


_made = {}


def decide(root=ROOT):
    """[(kind's name, facts, jcc, runs, {slot: (choice, fleet.choose()'s record, the candidates in order)},
    {slot: the cells it was judged without})]"""
    root = Path(root).resolve()
    if root in _made:
        return _made[root]
    src = Sources(root)
    load(root, 'strbench', 'dev/lab/strbench.py')
    fleet = load(root, 'str_fleet', 'dev/lab/fleet.py')
    units = fleet.load()
    told = 0  # the facts a kind is told by: the others (ERMS) choose no table
    for _, facts, _ in KINDS:
        for f in facts:
            told |= src.bits[f]
    out = []
    for name, facts, jcc in KINDS:
        bits = sum(src.bits[f] for f in facts)
        runs = [u for u in units if fleet.facts_of(u) & told == bits]
        own = [u for u in runs if u.config == name]  # the others ran another kind's table: its entries' context
        slots = {}

        def choose(slot, skip=()):
            order = src.able(slot, facts)
            assert order, 'no implementation of %s for a machine with the facts %s' % (slot, ' '.join(facts) or 'of any x86-64')
            return fleet.choose(own if slot in src.public else runs, slot, order, skip) + (order,)

        for slot in src.slots:
            slots[slot] = choose(slot)
        without = fleet.settle(slots, choose)  # two replacements that claim one cell: one of them
        out.append((name, facts, jcc, (own, [u for u in runs if u not in own]), slots, without))
    kinds = {sum(src.bits[f] for f in facts) for _, facts, _ in KINDS}
    src.strays = [u.name for u in units if fleet.facts_of(u) & told not in kinds]  # machines no kind is: their runs decide nothing
    _made[root] = (src, out)
    return _made[root]


def make(root=ROOT):
    """The C text: the padded twins' prototypes, the initial table (the first kind's, right on any x86-64), str_configs,
    and str_candidates, everything there was to choose from (the tests run it all)."""
    src, kinds = decide(root)

    def table(slots, jcc, indent):
        fns = ['.%s = %s%s,' % (slot, slots[slot][0], '_jcc' if jcc else '') for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        return '\n'.join(out)

    text = ['/* The tables of operations, made by dev/rules.py from what the fleet measured (dev/lab/fleet/): the initial one,\n'
            '   right on any x86-64 before the constructor runs, and each kind of machine\'s. dev/rules.py --why: the reasons. */']
    twins = sorted({slots[slot][0] for _, _, jcc, _, slots, _ in kinds if jcc for slot in src.slots})
    text += [src.twin(fn) for fn in twins] + ['']
    text += ['struct str_table str_table = {', table(kinds[0][4], kinds[0][2], '    '), '};', '', 'const struct str_config str_configs[] = {']
    for name, facts, jcc, _, slots, _ in kinds:
        text += ['    {"%s", %s, {' % (name, ' | '.join('STR_' + f for f in facts) or '0'), table(slots, jcc, '        '), '    }},']
    text += ['};', '', '/* Every implementation there is to choose from, whatever the tables take: a row a unit\'s (its needs the facts its code',
             '   is compiled for), a slot it has nothing for null, its second implementation of a slot in a row more. */',
             'const struct str_config str_candidates[] = {']
    for unit, facts in UNITS.items():
        mine = {slot: [fn for fn in fns if src.unit[fn] == unit] for slot, fns in src.candidates.items()}
        for r in range(max(len(fns) for fns in mine.values())):
            row = ['.%s = %s,' % (slot, fns[r]) for slot, fns in mine.items() if len(fns) > r]
            lines = [' '.join(row[i:i + 4]) for i in range(0, len(row), 4)]
            text += ['    {"%s", %s, {' % (unit, ' | '.join('STR_' + f for f in facts) or '0')] + ['        ' + line for line in lines] + ['    }},']
    text += ['};', '', 'const unsigned str_ncandidates = sizeof str_candidates / sizeof str_candidates[0];']
    return '\n'.join(text + [''])


def why(root=ROOT):
    """The reasons, as text: every kind's runs, every slot's choice and what each candidate loses and where."""
    src, kinds = decide(root)
    fleet_tie, fleet_x = sys.modules['str_fleet'].TIE, sys.modules['str_fleet'].X
    pct = lambda x: '%.1f%%' % (100 * x)  # noqa: E731
    lines = []
    say = lines.append
    for name, facts, jcc, (own, others), slots, without in kinds:
        say('=' * 110)
        say('%s: machines with the facts {%s}%s' % (name, ' '.join(facts), '; laid out for the JCC erratum' if jcc else ''))
        say('   %d runs in its table: %s' % (len(own), ', '.join(u.name for u in own) or '-'))
        if others:
            say('   %d in another kind\'s (the kernels\' evidence only): %s' % (len(others), ', '.join('%s (%s)' % (u.name, u.config) for u in others)))
        for slot, (pick, record, order) in slots.items():
            if len(order) == 1:
                say('   %-13s %-22s the only one such a machine executes' % (slot, pick))
                continue
            if not record:
                say('   %-13s %-22s NOT MEASURED against %s: the widest unit\'s' % (slot, pick, ', '.join(order[1:])))
                continue
            mine = record[pick]
            every = len({run for r in record.values() for run in r['runs']})  # the runs that measured the slot's candidates at all
            equal = [fn for fn in order if fn != pick and fn in record and int(record[fn]['loss']) == int(mine['loss'])]
            state = 'DISAGREE: loses %.1f steps' % mine['loss'] if mine['loss'] >= 1 else 'loses nowhere'
            if equal:
                state += '; less than a step from %s: the widest unit\'s' % ', '.join(equal)
            say('   %-13s %-22s %s' % (slot, pick, state))
            for fn in sorted(record, key=lambda f: (f != pick, order.index(f))):
                r = record[fn]
                worst = sorted(((x['loss'], pct(x['mix']) + ' of the mixed trace' if x['mix'] >= x['trace'] and x['mix'] / fleet_tie >= x['cell'] / fleet_x
                                 and x['mix'] > 0 else pct(x['trace']) + ' of its traces' if x['trace'] / fleet_tie >= x['cell'] / fleet_x else
                                 '%s past the bound at %s' % (pct(x['cell']), x['where']), run) for run, x in r['runs'].items()), reverse=True)
                shown = ['%s on %s' % (where, run) for v, where, run in worst if v > 0][:4 if fn == pick or mine['loss'] >= 1 else 2]
                mixes = sum(1 for x in r['runs'].values() if x['mixed'] is not None)
                say('      %-24s loss %5.1f, behind %5.2f on %2d of %2d runs, the mixed trace on %d%s' % (
                    fn, r['loss'], r['behind'], len(r['runs']), every, mixes, ': ' + '; '.join(shown) if shown else ''))
            unmeasured = [fn for fn in order if fn not in record]
            if unmeasured:
                say('      not measured here: %s' % ', '.join(unmeasured))
            if slot in without:
                say('      judged without %s: another slot\'s choice claims them' % ', '.join('%s on %s' % (cell, run) for run, cell in without[slot]))
    if src.strays:
        say('=' * 110)
        say('runs of machines whose facts are no kind\'s, deciding nothing: %s' % ', '.join(src.strays))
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
