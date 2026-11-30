#!/usr/bin/env python3
"""The tables of operations, each kind of machine's, made from what the fleet measured.

    dev/rules.py [FILE]    the tables as C, to FILE or the standard output: dispatch.c's configs.inc
    dev/rules.py --why     every slot of every kind: the choice, each candidate's worst loss and where
    dev/rules.py --top     the worst losses the choices still have, the largest first: what wants a solver, or a fact

Nothing here names an implementation. What there is to choose from is read from the sources:
  the slots         struct str_table's fields (common.h) that are one pointer: the public ones and the kernels;
  the candidates    every function common.h declares as SLOT_UNIT or SLOT_UNIT_VARIANT, a candidate for SLOT;
  the classes       a copy's and a fill's kernels by the length's class (the table's copy[] and fill[]): common.h's
                    STR_COPY and STR_FILL, each with its unit, its method (the class's vectors, a loop, rep, the
                    stores around the caches) and the classes it may hold;
  what one needs    the facts its unit's code is compiled for (UNITS).
A kind of machine is a set of the facts dispatch.c tells (str_host_of's bits, STR_* of common.h) that some machine
of the fleet has, and the one of no facts; the kinds whose tables came out the same share a configuration, and
str_choose_for gives a machine the kind of its facts (the nearest it executes where the fleet has none of them).

The choice is the fleet's (dev/lab/fleet.py; its outputs are in dev/lab/fleet/), one aim for everything: the least
worst loss. A candidate's loss under a condition a run measured it in (a trace, the mixed trace, a function at a
length, a size in a state of the caches) is its time to the best candidate's there, less one and less what the same
work shows against itself; a machine's the least of its runs', its worst the largest over the conditions, a kind's
the largest over its machines. What stands between that and a sensible answer is measurement, and fleet.py's solvers
are for that. --top prints what the choices still lose: a fact dispatch.c lacks, or code that wants work.

A threshold the code reads from str_params and the fleet measured at several values is a setting (fleet.py's
SETTINGS: scan_tables, how much of the text strspn_avx2 and strcspn_avx2 give pcmpistri before the shuffle scan's
tables). Its value is made with the kind's table, before the slots (choose_setting()); the implementations that
read it are judged at that value, and a kind's row of str_configs has it beside the table.

A copy's and a fill's classes: the fleet's outputs so far are of the builds before the classes, whose copies passed
from one kernel to another at 4 KiB and from a loop to rep and to the stores around the caches at thresholds. What
those outputs choose (the kernel below 4 KiB, the one past it with its thresholds: fleet.choose_thresholds()) is laid
into the classes as each size ran it (Sources.classes()), so the tables do what they did; the classes' own kernels one
against another are what the bench measures from its plan 5 on, and what the classes will be chosen by.

Every candidate goes into str_candidates as well, a row a unit's, and the classes' kernels into str_kernels: the
tests run them all, the ones no table took too.

The text is made when dispatch.c is compiled (dev/opt/module.py; dev/coverage.py for gcc) and kept nowhere: a new
output in dev/lab/fleet/ is a new table at the next build.
"""
import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# a unit: the facts its code needs to run, as it is compiled (dev/units.py); the widest last
UNITS = {'sse2': (), 'sse42': ('SSE42',), 'avx2': ('SSE42', 'AVX2'), 'evex': ('SSE42', 'AVX2', 'AVX512'), 'evex512': ('SSE42', 'AVX2', 'AVX512')}
ROWS = (4, 4, 4, 3, 3, 3)  # the slots a line of the text
FAMILIES = {'copy': ('void *', 'u8 *d, const u8 *s, size_t n'), 'fill': ('void *', 'u8 *d, int c, size_t n')}  # the classes' kernels' types
# the builds before the classes (their outputs are the fleet's evidence until it runs the classes' own): a copy passed
# from the kernel of the slot copy_large to that of copy_huge at this size, and where rep and the stores around the
# caches took over were numbers in str_params, the thresholds fleet.choose_thresholds() still chooses
BEFORE = {'copy': ('copy_large', 'copy_huge', 'memcpy', 4096), 'fill': ('fill_large', 'fill_huge', 'memset', None)}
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
        self.params = re.findall(r'size_t (\w+);', re.search(r'struct str_params \{(.*?)\n\};', text, re.S).group(1))  # the thresholds, in the structure's order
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
        # the classes' kernels (STR_COPY, STR_FILL): family -> [(name, unit, method, from, to)], as declared
        self.kernels = {family: [] for family in FAMILIES}
        declared = re.findall(r'^([\w \*]+?)\b(\w+)\((.*?)\);', text, re.M)
        for macro, unit, name, method, lo, hi in re.findall(r'^STR_(COPY|FILL)\((\w+), (\w+), (\w+), (\d+), (\d+)\)$', text, re.M):
            assert unit in UNITS and name in defined and defined[name] == unit, '%s is not a function of %s' % (name, unit)
            self.kernels[macro.lower()].append((name, unit, method, int(lo), int(hi)))
            self.unit[name], self.prototype[name] = unit, FAMILIES[macro.lower()]
            declared.append(FAMILIES[macro.lower()][:1] + (name,) + FAMILIES[macro.lower()][1:])  # one of them may be a slot's too (copy_nt_avx2)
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
            fns.sort(key=lambda fn: -rank.index(self.unit[fn]))  # stable: as declared within a unit

    def able(self, slot, facts):
        """A slot's candidates that a machine with these facts executes, the preferred first"""
        return [fn for fn in self.candidates[slot] if set(UNITS[self.unit[fn]]) <= set(facts)]

    def classes(self, family, facts, mid, huge, rep):
        """{class: kernel} of a family (copy, fill) for a machine with these facts, as the builds before the classes
        ran each size: below 4 KiB the kernel of the unit mid (the slot copy_large's then), from there that of the
        unit huge (copy_huge's; None: mid's all the way, as a fill), and rep movsb or rep stosb in the classes that
        begin at rep or past it (None: in none). A unit's kernel for a class below 4 KiB is its kernel of every class
        (mid: what the slot copy_large's kernels were) where it has one, else the one of the class's own vectors
        (ends), else its loop; from 4 KiB its loop. A unit that has none for a class (the 64-byte loop below 512
        bytes) leaves it to the next narrower one."""
        rank = list(UNITS)
        able = [k for k in self.kernels[family] if set(UNITS[k[1]]) <= set(facts)]

        def own(unit, k, methods):
            for u in sorted({x[1] for x in able if rank.index(x[1]) <= rank.index(unit)}, key=rank.index, reverse=True):
                for method in methods:
                    for name, ku, m, lo, hi in able:
                        if ku == u and m == method and lo <= k <= hi:
                            return name
            return None

        out = {}
        for k in range(min(lo for _, _, _, lo, _ in able), 64):
            below = huge is None or (1 << k) < BEFORE[family][3]
            out[k] = own(mid if below else huge, k, ('mid', 'ends', 'loop') if below else ('loop', 'ends', 'mid'))
            if rep is not None and (1 << k) >= rep:
                out[k] = own(rank[-1], k, ('rep',)) or out[k]
            assert out[k], 'no kernel of %s for the class %d on a machine with the facts %s' % (family, k, ' '.join(facts))
        return out

    def twin(self, name):
        ret, params = self.prototype[name]
        return '%s%s_jcc(%s);' % (ret, name, params)


_made = {}


def size_text(v):
    """A threshold as text: never, 8K, 0.125 of the L3"""
    if isinstance(v, tuple):
        return '%g of the L3' % v[1]
    return 'never' if v in (None, float('inf')) or v >= sys.modules['str_fleet'].NEVER else sys.modules['str_fleet'].size_name(int(v))


def thresholds_text(prim, th):
    """'copy_huge_avx2: rep movsb never, with the objects at different offsets never, the stores around the caches from 8M'"""
    rep = 'rep movsb' if prim == 'memcpy' else 'rep stosb'
    skew = ', with the objects at different offsets from %s' % size_text(th['rep_skew']) if th['rep_skew'] is not None else ''
    text = '%s: %s from %s%s, the stores around the caches from %s' % (th['kernel'], rep, size_text(th['rep']), skew, size_text(th['nt']))
    return text.replace('from never', 'never')


def unit_of(name):
    """The unit of a function by the end of its name (copy_large_avx2); the baseline's where it has none (fill_huge_rep)"""
    return name.rsplit('_', 1)[-1] if name.rsplit('_', 1)[-1] in UNITS else next(iter(UNITS))


def name_of(facts):
    """A kind's name, of its facts: sse42_avx2_erms; base with none"""
    return '_'.join(f.lower() for f in facts) or 'base'


def decide(root=ROOT):
    """(the sources, the kinds, the configurations). A kind is a set of the facts dispatch tells that some machine of the
    fleet has, and the one of no facts (any x86-64: the table before the constructor): {'bits', 'facts', 'name', 'runs',
    'jcc' (its runs measured the code laid out for the JCC erratum, the padded twins: its table is of them), 'slots' {slot:
    (choice, fleet.choose()'s record, the candidates in order)}, 'without' {slot: what it was judged without}, 'settings'
    {setting: (value, fleet.choose_setting()'s record, its readers there, whether the value is every kind's for want of
    the kind's own)}}; a choice is fleet.candidates()'s: FN or FN+SETTING=VALUE. A configuration is the kinds whose
    tables came out the same: {'name' (its least kind's), 'needs' (the facts its code executes on), 'kinds', 'table'
    {slot: function}, 'params' {setting: value} (those its code reads), 'jcc'}; the first is the kind's of no facts."""
    root = Path(root).resolve()
    if root in _made:
        return _made[root]
    src = Sources(root)
    load(root, 'strbench', 'dev/lab/strbench.py')
    fleet = load(root, 'str_fleet', 'dev/lab/fleet.py')
    units = fleet.load()
    order = sorted(src.bits, key=src.bits.get)  # the facts, the least bit first
    kinds = []
    for bits in sorted({0} | {fleet.facts_of(u) for u in units}, key=lambda b: (bin(b).count('1'), b)):
        facts = tuple(f for f in order if bits & src.bits[f])
        runs = [u for u in units if fleet.facts_of(u) == bits]
        padded = {u.name.split('~')[0]: any(v.endswith('_jcc') for v in u.table.values()) for u in runs}
        kind = {'bits': bits, 'facts': facts, 'name': name_of(facts), 'runs': runs, 'jcc': sum(padded.values()) * 2 > len(padded), 'slots': {}, 'settings': {}}
        for setting, readers in fleet.SETTINGS.items():  # a threshold first: its readers are judged at it
            able = [fn for fn in readers if fn in src.unit and set(UNITS[src.unit[fn]]) <= set(facts)]
            where = sorted({slot for slot, fns in src.candidates.items() for fn in fns if fn in able}, key=list(src.slots).index)
            if able:
                value, record = fleet.choose_setting(runs, setting, where, able)
                everyone = value is None  # no run of the kind's measured two values: the value every kind's runs take together
                if everyone:
                    value = fleet.choose_setting(units, setting, where, able)[0]
                assert value is not None, 'no run measured %s at two values' % setting
                kind['settings'][setting] = (value, record, able, everyone)
        at = {s: v[0] for s, v in kind['settings'].items()}

        def choose(slot, skip=(), facts=facts, runs=runs, at=at):
            order = src.able(slot, facts)
            assert order, 'no implementation of %s for a machine with the facts %s' % (slot, ' '.join(facts) or 'of any x86-64')
            return fleet.choose(runs, slot, order, skip, at) + (order,)

        for slot in src.slots:
            kind['slots'][slot] = choose(slot)
        ran = {slot: {} for slot in src.slots}  # slot -> machine -> the candidate its first run ran
        for u in sorted(runs, key=lambda u: u.name):
            for slot in src.slots:
                if u.table.get(slot):
                    ran[slot].setdefault(u.name.split('~')[0], fleet.ident(u, fleet.family_of(u.table[slot])))
        kind['without'] = fleet.settle(kind['slots'], ran, choose)  # two replacements that take one loss off: one of them
        # the classes of a copy and of a fill. The fleet's outputs are of the builds before the classes: what those
        # chose for a size is what its class gets (Sources.classes()), until the fleet runs the classes' own kernels
        # one against another. From the outputs: the unit of the kernel below 4 KiB (the slot copy_large's or
        # fill_large's then), the kernel past it with its thresholds, one choice (the sweeps' methods)
        kind['thresholds'], kind['classes'], kind['shares'], kind['before'] = {}, {}, {}, {}
        ok = lambda fn, facts=facts: set(UNITS[unit_of(fn)]) <= set(facts)  # noqa: E731

        def before(slot, runs=runs, at=at, ok=ok):
            """(what the outputs of the builds before the classes chose for a slot those had, None where none measured it;
            its candidates then that such a machine executes, the widest unit's first)"""
            names = {fleet.settings_of(c)[0] for u in units for c in fleet.candidates(u, slot)}
            was = sorted((n for n in names if ok(n)), key=lambda n: (-list(UNITS).index(unit_of(n)), n))
            return (fleet.choose(runs, slot, was, (), at)[0].split('+')[0] if was else None), was

        for family, (mid_slot, huge_slot, prim, _) in BEFORE.items():
            mid, huge = before(mid_slot)[0], before(huge_slot)[0]
            able = {fn for fn in fleet.KERNELS[prim] if ok(fn)}
            th = fleet.choose_thresholds(runs, prim, able)
            everyone = th is None  # no run of the kind's measured the methods: the runs of every kind that executes the same kernels
            if everyone:
                alike = [u for u in units if {fn for fn in fleet.KERNELS[prim] if set(UNITS[unit_of(fn)]) <= {f for f in order if fleet.facts_of(u) & src.bits[f]}} == able]
                th = fleet.choose_thresholds(alike, prim, able)
            if th:
                kind['thresholds'][prim] = dict(th, everyone=everyone)
                huge = th['kernel']
            widest = max((x[1] for x in src.kernels[family] if set(UNITS[x[1]]) <= set(facts)), key=list(UNITS).index)
            # a copy's rep had two thresholds then, the later for objects at different offsets in their lines; a class has
            # one kernel, and rep only for objects at one offset measured as no rep at all on the traces (2026-11-30)
            rep = (th['rep_skew'] if th['rep_skew'] is not None else th['rep']) if th else float('inf')
            rep = rep if rep != float('inf') else None
            kind['before'][family] = (mid, huge)
            kind['classes'][family] = src.classes(family, facts, unit_of(mid) if mid else widest,
                                                  (unit_of(huge) if huge else None) if BEFORE[family][3] else None, rep)
            kind['shares'][family] = round(th['nt'][1] * 256) if th and isinstance(th['nt'], tuple) else 0
        kinds.append(kind)
    configs = []
    for kind in kinds:
        table = {slot: kind['slots'][slot][0].split('+')[0] for slot in src.slots}
        params = {s: v[0] for s, v in kind['settings'].items() if set(table.values()) & set(v[2])}  # those its table's code reads
        made = (table, kind['classes'], kind['shares'], params, kind['jcc'])
        same = next((c for c in configs if (c['table'], c['classes'], c['shares'], c['params'], c['jcc']) == made), None)
        if same:
            same['kinds'].append(kind)
            continue
        fns = set(table.values()) | {fn for family in kind['classes'].values() for fn in family.values()}
        needs = sorted({f for fn in fns for f in UNITS[src.unit[fn]]}, key=order.index)
        configs.append({'name': kind['name'], 'needs': needs, 'kinds': [kind], 'table': table, 'classes': kind['classes'], 'shares': kind['shares'],
                        'params': params, 'jcc': kind['jcc']})
    assert not configs[0]['needs'], 'the table before the constructor needs %s' % ' '.join(configs[0]['needs'])
    _made[root] = (src, kinds, configs)
    return _made[root]


def make(root=ROOT):
    """The C text: the padded twins' prototypes, the initial table (the configuration of no facts, right on any x86-64),
    str_configs, str_kinds (every set of facts the fleet has, and its configuration), and str_candidates, everything
    there was to choose from (the tests run it all)."""
    src, kinds, configs = decide(root)
    never = sys.modules['str_fleet'].NEVER
    mask = lambda facts: ' | '.join('STR_' + f for f in facts) or '0'  # noqa: E731

    def table(config, indent):
        pad = '_jcc' if config['jcc'] else ''
        fns = ['.%s = %s%s,' % (slot, config['table'][slot], pad) for slot in src.slots]
        out, at = [], 0
        for n in ROWS:
            out.append(indent + ' '.join(fns[at:at + n]))
            at += n
        for family, by in config['classes'].items():  # a class a slot, from 0: the ones no length has null
            row = ['%s%s' % (by[k], pad) if k in by else '0' for k in range(64)]
            runs = []  # the classes one kernel holds, for the reader
            for k in sorted(by):
                if runs and runs[-1][0] == by[k]:
                    runs[-1][2] = k
                else:
                    runs.append([by[k], k, k])
            out.append(indent + '/* %s: %s */' % (family, ', '.join('%s %s' % (fn, a if a == b else '%d..%d' % (a, b)) for fn, a, b in runs)))
            out.append(indent + '.%s = {' % family)
            out += [indent + '    ' + ', '.join(row[i:i + 8]) + ',' for i in range(0, 64, 8)]
            out.append(indent + '},')
        return '\n'.join(out)

    text = ['/* The tables of operations, made by dev/rules.py from what the fleet measured (dev/lab/fleet/): the initial one,\n'
            '   right on any x86-64 before the constructor runs, each configuration\'s, and which configuration a machine\'s\n'
            '   facts take. dev/rules.py --why: the reasons. */']
    twins = sorted({fn for c in configs if c['jcc'] for fn in list(c['table'].values()) + [fn for by in c['classes'].values() for fn in by.values()]})
    text += [src.twin(fn) for fn in twins] + ['']

    def thresholds(config):
        """({.field = value, ...}, the shares of the L3 after it): a threshold never is SIZE_MAX; the shares are those of the
        host's L3, in 256ths, the stores around the caches start from in a copy and in a fill (str_classes has the L3)"""
        fields = []
        for s in src.params:
            v = config['params'].get(s)
            fields.append('.%s = %s' % (s, 'SIZE_MAX' if v is None or v in (never, float('inf')) else int(v)))
        return '{%s}, %d, %d' % (', '.join(fields), config['shares']['copy'], config['shares']['fill'])

    text += ['struct str_table str_table = {', table(configs[0], '    '), '};', '',
             '/* what the kernels read before the constructor runs: the thresholds of the configuration of no facts */',
             'struct str_params str_params = %s};' % thresholds(configs[0]).rsplit('}', 1)[0], '',
             '/* a configuration: its name, the facts its code executes on, its table (a class of a copy and of a fill a slot), the',
             '   thresholds of str_params made with it (one no code of the table reads, or one that is never, SIZE_MAX), and the shares of',
             '   the L3, in 256ths, from which a copy and a fill take the stores around the caches (0: never) */',
             'const struct str_config str_configs[] = {']
    for c in configs:
        text += ['    {"%s", %s, {' % (c['name'], mask(c['needs'])), table(c, '        '), '    }, %s},' % thresholds(c)]
    text += ['};', '', '/* a kind of machine, the facts dispatch tells of it, and its configuration: every kind the fleet has a machine of */',
             'const struct str_kind str_kinds[] = {']
    for i, c in enumerate(configs):
        for kind in c['kinds']:
            text.append('    {%s, %d}, /* %s: %s */' % (mask(kind['facts']), i, c['name'], '%d machines' % len({u.name.split('~')[0] for u in kind['runs']})))
    text += ['};', '', '/* Every implementation there is to choose from, whatever the tables take: a row a unit\'s (its needs the facts its code',
             '   is compiled for), a slot it has nothing for null, its second implementation of a slot in a row more. */',
             'const struct str_config str_candidates[] = {']
    for unit, facts in UNITS.items():
        mine = {slot: [fn for fn in fns if src.unit[fn] == unit] for slot, fns in src.candidates.items()}
        for r in range(max(len(fns) for fns in mine.values())):
            row = ['.%s = %s,' % (slot, fns[r]) for slot, fns in mine.items() if len(fns) > r]
            lines = [' '.join(row[i:i + 4]) for i in range(0, len(row), 4)]
            text += ['    {"%s", %s, {' % (unit, mask(facts))] + ['        ' + line for line in lines] + ['    }, {0}, 0, 0},']
    text += ['};', '', 'const unsigned str_ncandidates = sizeof str_candidates / sizeof str_candidates[0];', '',
             '/* The classes\' kernels, as common.h declares them: a kernel\'s method, the facts its unit executes on, its classes, the function */',
             'const struct str_kernel str_kernels[] = {']
    for family in FAMILIES:
        for name, unit, method, lo, hi in src.kernels[family]:
            text.append('    {"%s", "%s", %s, %d, %d, %s},' % (name, method, mask(UNITS[unit]), lo, hi, '%s, 0' % name if family == 'copy' else '0, %s' % name))
    text += ['};']
    return '\n'.join(text + [''])


def why(root=ROOT):
    """The reasons, as text: every kind's runs, every setting's and slot's choice, each candidate's worst loss and where."""
    src, kinds, configs = decide(root)
    never = sys.modules['str_fleet'].NEVER
    pct = lambda x: '%.1f%%' % (100 * x)  # noqa: E731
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
            show = lambda v: 'never' if v == never else str(v)  # noqa: E731
            if everyone:
                say('   %-13s %-22s NOT MEASURED at two values on these machines (%s): every kind\'s runs\' together' % (setting, show(value), ', '.join(readers)))
            else:
                say('   %-13s %-22s' % (setting, show(value)))
            rows(record, value, lambda v: (record[v]['worst'], v), show)
        huge = {'copy_huge': 'memcpy', 'fill_huge': 'memset'}
        for slot, (pick, record, order) in kind['slots'].items():
            if huge.get(slot) in kind['thresholds']:  # chosen with its thresholds, by the sweeps' methods
                th = kind['thresholds'][huge[slot]]
                few = ' (NOT MEASURED on these machines: every kind\'s runs\' together)' if th['everyone'] else ''
                say('   %-13s %s%s' % (slot, thresholds_text(huge[slot], th), few))
                say('      worst %7s, mean %6s on %d machines%s' % (pct(th['worst']), pct(th['mean']), th['machines'], ': %s on %s' % th['where'] if th['worst'] > 0 else ''))
                continue
            if len(order) == 1:
                say('   %-13s %-22s the only one such a machine executes' % (slot, pick))
                continue
            if not record:
                say('   %-13s %-22s NOT MEASURED against %s: the widest unit\'s' % (slot, pick, ', '.join(order[1:])))
                continue
            place = lambda c: order.index(c.split('+')[0])  # noqa: E731
            say('   %-13s %-22s%s' % (slot, pick.split('+')[0], ''.join(' at %s' % x for x in pick.split('+')[1:])))
            rows(record, pick, lambda c: (record[c]['worst'], place(c)), lambda c: c)
            unmeasured = [fn for fn in order if fn not in {c.split('+')[0] for c in record}]
            if unmeasured:
                say('      not measured here: %s' % ', '.join(unmeasured))
            if slot in kind['without']:
                say('      judged without %s: another slot\'s choice takes them off' % ', '.join('%s on %s' % (cond, m) for m, cond in kind['without'][slot]))
    return '\n'.join(lines) + '\n'


def top(root=ROOT, count=40):
    """The worst losses left: every kind's choices by what they still lose, the largest first; beside each the next
    candidate's. What is at the top and is not a machine's true loss wants a solver (dev/lab/fleet.py)."""
    src, kinds, configs = decide(root)
    found = []
    for kind in kinds:
        for setting, (value, record, readers, everyone) in kind['settings'].items():
            if value in record:
                found.append((record[value]['worst'], kind['name'], setting, str(value), record, value))
        huge = {'copy_huge': 'memcpy', 'fill_huge': 'memset'}
        for slot, (pick, record, order) in kind['slots'].items():
            if huge.get(slot) in kind['thresholds']:
                th = kind['thresholds'][huge[slot]]
                if not th['everyone']:
                    found.append((th['worst'], kind['name'], slot, thresholds_text(huge[slot], th), None, th))
            elif pick in record:
                found.append((record[pick]['worst'], kind['name'], slot, pick, record, pick))
    lines = ['%-27s %-13s %-34s %8s  %s' % ('kind', 'slot', 'choice', 'worst', 'under what, on which machine; then the next candidate')]
    for loss, name, slot, shown, record, pick in sorted(found, key=lambda f: (-f[0], f[1], f[2]))[:count]:
        if record is None:
            lines.append('%-27s %-13s %7.1f%%  %s on %s; %s' % ((name, slot, 100 * loss) + pick['where'] + (shown,)))
            continue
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
