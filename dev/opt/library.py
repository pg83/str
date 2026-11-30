"""The library: every unit compiled, and every configuration of dispatch.c
given its own copies of the entries it fills its public slots with.

The sources call each other through the table (str_memcpy and the like, in
dispatch.c, jump through str_table). What a host runs is in two tiers. The
entries, the first blocks of the twelve public functions, decide the small
sizes where every byte of the path counts: each configuration has its own
copy of each, <configuration>.<function>, at the place in its line
dev/phases.json measured, with the Skylake JCC padding where the
configuration asks for it, and the copies of one configuration lie together
in the order of their calls' frequency (HOT), as few pages as they fit in;
an entry's calls of another entry (strcat's of strlen and strcpy) are calls
of that configuration's copy. The kernels, past the sizes an entry settles
itself, are reached through the table (the jump is nothing against their
work) and are the plain functions, one of each for every configuration
(a JCC configuration's their padded twins, jcc.<function>): any
configuration may take any kernel. The table a host gets points at its
configuration's entries and at its kernels; the plain entries stay too,
calling through the table.

The archive is one object with one .text: the entry points (str_memcpy and
the rest, the jumps through the table every call takes) first, then the
configurations' entries, the kernels, the rest; every function at its 64-byte
line, its entry at its phase, calls and jumps between them resolved here.
Its API is global (the public slots' entry points, the host's choice,
the table and the configurations, derived.c); every other name local.

Built for wasm2o (abi='wasm2o', mir.WASM2O), the code keeps the registers of
the code wasm2o compiles and the object is one its loader links (pizdos,
bin/wasm2o): the data in one .rodata, no constructor, an .eh_frame with the
stack pointer at every instruction, nothing outside it. The loader does the
constructor's work: it calls str_dispatch once, the data still writable, and
seals it; derived.c's functions call through the table that call filled,
the host's. One copy serves every process there, so derived.c is compiled
STR_SHARED, without strtok, whose pointer would be all of theirs. The loader
calls str_choose and binds the public slots of the table it returns, and
derived.c's functions by their names."""
import json
import struct
from pathlib import Path

from . import mir
from .codegen import compile_function
from .elfout import write_archive, write_object
from .ir import Function
from .module import Module
from .objmodel import Object, Reloc, Section, Symbol
from .pipeline import optimize

UNITS = [('sse2', 'sse2'), ('sse42', 'sse42'), ('avx2', 'avx2'), ('evex', 'evex'), ('evex512', 'evex512'), ('dispatch', 'sse2'), ('derived', 'sse2')]
JCC = '_jcc'
PUBLIC = ('memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen')  # the rest are kernels
# a configuration's entries in the order of their calls' frequency (dev/lab/workload.py MIX): its copies' order
HOT = ('memcpy', 'strlen', 'strcmp', 'memset', 'memcmp', 'strcpy', 'strcspn', 'memmove', 'memchr', 'strspn', 'strcat', 'strnlen')


class Config:
    def __init__(self, name, needs, slots, jcc):
        self.name, self.needs, self.slots, self.jcc = name, needs, slots, jcc

    def __repr__(self):
        return 'Config(%s%s)' % (self.name, ', jcc' if self.jcc else '')


def copy_function(fn, name, rename):
    """An independent copy of fn called name; rename maps symbol names."""
    new = Function(name, [p.ty for p in fn.params], fn.ret_ty, dict(fn.attrs))
    vm = dict(zip(fn.params, new.params))
    order = fn.rpo()              # a definition before its uses, phis apart
    bm = {fn.entry: new.entry}
    for b in order:
        if b is not fn.entry:
            bm[b] = new.block(b.name)
        bm[b].attrs = dict(b.attrs)
    for b in order:
        for op in b.phis():
            nop = new.phi(op.ty)
            bm[b].append(nop)
            vm[op.result] = nop.result

    def value(v):
        m = vm.get(v)
        if m is not None:
            return m
        op = v.op
        if op.kind == 'const':
            m = new.const(v.ty, op.attrs['value'])
        elif op.kind == 'sym':
            m = new.sym(rename.get(op.attrs['name'], op.attrs['name']))
        elif op.kind == 'undef':
            m = new.undef(v.ty)
        else:
            raise ValueError('%s: %s of %s is not defined before its use' % (fn.name, v, op.kind))
        vm[v] = m
        return m

    for b in order:
        nb = bm[b]
        for op in b.ops:
            if op.kind == 'phi':
                continue
            nop = new.new(op.kind, [value(a) for a in op.args], tys=[r.ty for r in op.results], attrs=dict(op.attrs))
            nb.append(nop)
            for r, nr in zip(op.results, nop.results):
                vm[r] = nr
    for b in order:
        for op in b.phis():
            nop = vm[op.result].op
            for p, a in zip(op.preds, op.args):
                nop.add_incoming(bm[p], value(a))
    for b in order:
        t = b.term
        nt = new.new(t.kind, [value(a) for a in t.args], attrs=dict(t.attrs))
        nt.targets = [bm[x] for x in t.targets]
        bm[b].set_term(nt)
    return new


def read_configs(dispatch):
    """The configurations from dispatch.c's str_configs initializer. A slot is a pointer of the table: a field, or an
    element of a field that is an array (a class of a copy or of a fill, copy[12]); one that is null holds nothing."""
    record = dispatch.ast.records['str_table']
    slot_names = []
    for f in record.fields:
        count = f[1].size // 8
        slot_names += [f[0]] if count == 1 else ['%s[%d]' % (f[0], i) for i in range(count)]
    assert 8 * len(slot_names) == record.size, 'str_table is not pointers alone'
    config_record = dispatch.ast.records['str_config']
    table_offset = config_record.member('table')[2]
    size = config_record.size
    section = dispatch.data.sections['.rodata.str_configs']
    relocs = {r.offset: r for r in section.relocs}
    strings = dispatch.data.sections.get('.rodata.str1.1')
    out = []
    for i in range(len(section.data) // size):
        base = i * size
        r = relocs[base]
        data = strings.data if r.symbol_is_section else None
        name = data[r.addend:data.index(b'\0', r.addend)].decode()
        needs = int.from_bytes(section.data[base + 8:base + 12], 'little')
        slots, jcc = {}, False
        for j, slot in enumerate(slot_names):
            if base + table_offset + 8 * j not in relocs:
                continue  # null: a class no length has
            sym = relocs[base + table_offset + 8 * j].symbol
            if sym.endswith(JCC):
                sym, jcc = sym[:-len(JCC)], True
            slots[slot] = sym
        out.append(Config(name, needs, slots, jcc))
    initial = {}
    table = dispatch.data.sections['.data.str_table']
    for r in table.relocs:
        initial[slot_names[r.offset // 8]] = r.symbol
    return out, initial, slot_names


def slot_target(config, slot):
    """What a configuration's slot holds: its own copy of an entry, a kernel itself (a JCC
    configuration's: its padded twin)."""
    if slot in PUBLIC:
        return '%s.%s' % (config.name, config.slots[slot])
    return ('jcc.' if config.jcc else '') + config.slots[slot]


def retarget_tables(dispatch, configs, initial, slot_names):
    """str_configs and the initial str_table point at what the configurations' slots hold."""
    record = dispatch.ast.records['str_config']
    size, table_offset = record.size, record.member('table')[2]
    section = dispatch.data.sections['.rodata.str_configs']
    relocs = {r.offset: r for r in section.relocs}
    for ci, config in enumerate(configs):
        for j, slot in enumerate(slot_names):
            if slot not in config.slots:
                continue
            r = relocs[ci * size + table_offset + 8 * j]
            r.symbol, r.symbol_is_section = slot_target(config, slot), False
    matching = next((c for c in configs if c.slots == initial), None)
    if matching is not None:
        for r in dispatch.data.sections['.data.str_table'].relocs:
            r.symbol, r.symbol_is_section = slot_target(matching, slot_names[r.offset // 8]), False


def statics_of(modules, unit, fn):
    """The functions of fn's unit that fn's code refers to (static ones, for all a copy knows)."""
    return [t for t in referenced(fn) if t in modules[unit].functions and not t.startswith('str_')]


class Places(dict):
    """dev/phases.json's map. A configuration's name is its kinds' facts (sse42_avx2_erms_amd), and the
    configurations change with the fleet: a configuration's function the map has no place for takes the
    place of the configuration measured whose facts are the most of its own (sse42_avx2_erms's)."""

    def get(self, name, default=None):
        if name in self:
            return self[name]
        config, dot, fn = name.partition('.')
        if not dot or config == 'jcc':
            return default
        mine, best = set(config.split('_')), None
        for key in sorted(self):
            other, _, f = key.partition('.')
            theirs = set(other.split('_'))
            if f == fn and theirs <= mine and (best is None or len(theirs) > best[0]):
                best = (len(theirs), self[key])
        return best[1] if best else default


def phase_of(phases, name, configs, jcc):
    """A kernel's place in its line: phases.json's for it by its own name, or the one the
    configurations that take it (with the same padding) agree on as <configuration>.<name>."""
    key = ('jcc.' if jcc else '') + name
    if key in phases:
        return phases[key]
    known = isinstance(phases, Places)  # the places of the configurations measured; strbench's variants place the entries alone
    seen = {phases.get('%s.%s' % (c.name, name)) if known else phases['%s.%s' % (c.name, name)]
            for c in configs if c.jcc == jcc and (known or '%s.%s' % (c.name, name) in phases)} - {None}
    return seen.pop() if len(seen) == 1 else 0


class AllAt(dict):
    """dev/phases.json's map with one phase for every function: strbench's variants of the
    library, each at one place in the line, from which a host's best place per function
    is read."""

    def __init__(self, phase):
        super().__init__()
        self.phase = phase

    def get(self, name, default=None):
        return self.phase


def compile_library(source, archive, out=None, defines=None, phases=None, abi='sysv'):
    mir.use_abi(abi)
    try:
        return build_library(source, archive, out, defines, phases, abi)
    finally:
        mir.use_abi('sysv')


def build_library(source, archive, out, defines, phases, abi):
    units = UNITS
    if abi == 'wasm2o':
        defines = {**(defines or {}), 'STR_SHARED': '1'}
    source, archive = Path(source), Path(archive)
    out = Path(out) if out is not None else archive.parent / 'post'
    out.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if phases is None:
        path = source / 'dev/phases.json'
        phases = Places(json.loads(path.read_text()) if path.exists() else {})
    modules = {}
    for unit, isa in units:
        m = Module(source / (unit + '.c'), isa, defines)
        optimize(m)
        modules[unit] = m
    owner = {}        # function name -> unit
    for unit, m in modules.items():
        for name in m.functions:
            owner.setdefault(name, unit)
    configs, initial, slot_names = read_configs(modules['dispatch'])
    entries = {'str_' + s: s for s in PUBLIC}
    retarget_tables(modules['dispatch'], configs, initial, slot_names)
    report = []
    isa_of = dict(units)
    kernels = [s for s in slot_names if s not in PUBLIC]
    # the entries: each configuration's copies of what it fills its public slots with, its region in HOT's
    # order; their calls of an entry the configuration's copy, of a kernel the table's
    hot, cold = [], []
    for config in configs:
        rename = {'str_' + s: '%s.%s' % (config.name, config.slots[s]) for s in PUBLIC}
        group = 'entries of ' + config.name
        names = list(dict.fromkeys(config.slots[s] for s in HOT))
        copied = set(names)
        todo = [(owner[name], name, True) for name in names]
        while todo:
            unit, name, entry = todo.pop(0)
            fn = modules[unit].functions[name]
            local = {}
            for target in statics_of(modules, unit, fn):
                # a static of the entry's unit (a slow path it keeps apart, the shuffle scan of a long set):
                # its own copy, with the configuration's padding, out of the region, by the far code of the
                # kernels (it runs long once it runs: the region is for the first blocks)
                local[target] = '%s.%s' % (config.name, target)
                if target not in copied:
                    copied.add(target)
                    todo.append((unit, target, False))
            copy = copy_function(fn, '%s.%s' % (config.name, name), {**rename, **local})
            item = (unit, isa_of[unit], copy, phases.get(copy.name, 0), config.jcc, group if entry else None)
            (hot if entry else cold).append(item)
        report.append('%s: %d entries, %d functions of theirs, %s' % (config.name, len(names), len(copied) - len(names),
                                                                        'the JCC padding' if config.jcc else 'no padding'))
    # the kernels: the plain functions, and the padded twins of those a JCC configuration takes (their statics' too)
    taken = {config.slots[s] for config in configs for s in kernels if s in config.slots}
    twins, todo = [], sorted({config.slots[s] for config in configs if config.jcc for s in kernels if s in config.slots})
    done = set()
    while todo:
        name = todo.pop(0)
        if name in done:
            continue
        done.add(name)
        unit = owner[name]
        fn = modules[unit].functions[name]
        local = {t: 'jcc.' + t for t in statics_of(modules, unit, fn)}
        todo += list(local)
        twins.append((unit, isa_of[unit], copy_function(fn, 'jcc.' + name, local), phase_of(phases, name, configs, True), True, None))
    report.append('kernels: %d taken by the configurations, %d padded twins for the JCC ones' % (len(taken), len(twins)))
    # the order: the entry points every call takes, the configurations' entries, the kernels, the rest
    plain = [(unit, isa, fn) for unit, isa in units for fn in modules[unit].emitted()]
    trampolines = [x for x in plain if x[0] == 'dispatch' and x[2].name in entries]
    calls_first = sorted(trampolines, key=lambda x: slot_names.index(entries[x[2].name]))
    first = [(unit, isa, fn, 0, False, 'entry points') for unit, isa, fn in calls_first]
    # each kernel followed by the functions of its unit it calls (its loops apart, copy_huge_avx2's): in the
    # tail of the text they had cost Broadwell's copies of 4 KiB into lines not in the caches 17% (a line of
    # code more to fetch)
    used, near = [], set()
    by_name = {(unit, fn.name): (unit, isa, fn) for unit, isa, fn in plain}
    for unit, isa, fn in plain:
        if fn.name not in taken:
            continue
        used.append((unit, isa, fn, phase_of(phases, fn.name, configs, False), False, None))
        todo = list(statics_of(modules, unit, fn))
        while todo:
            x = by_name.get((unit, todo.pop(0)))
            if x is not None and x[2].name not in taken and x not in near:
                near.add(x)
                used.append((*x, phases.get(x[2].name, 0), False, None))
                todo += statics_of(modules, unit, x[2])
    rest = [(unit, isa, fn, phases.get(fn.name, 0), False, None) for unit, isa, fn in plain
            if fn.name not in taken and (unit, isa, fn) not in trampolines and (unit, isa, fn) not in near]
    functions = first + hot + used + twins + cold + rest
    for unit, _ in units:
        report.append('%s: %d functions' % (unit, sum(1 for f in functions if f[0] == unit)))
    data, exported, groups = build_object(modules, functions, api_names(modules), abi)
    for g, (start, size, pages) in groups.items():
        report.append('%s: %d bytes at %#x, %d pages' % (g, size, start, pages))
    name = 'libstr.o'
    (out / name).write_bytes(data)
    write_archive(archive, [(name, data, exported)])
    report.append('%s: %d functions in one .text, %d names exported' % (name, len(functions), len(exported)))
    (out / 'report.txt').write_text('\n'.join(report) + '\n')
    return {'archive': archive, 'objects': [out / name]}


def referenced(fn):
    """The symbols a function's code refers to."""
    return [v.op.attrs['name'] for (_, *k), v in fn.consts.items() if k and k[0] == 'sym' and v.uses]


def api_names(modules):
    """What the object exports: the public slots' entry points and dispatch.c's other functions (the
    host's choice and its parts), the table and the configurations, derived.c's functions."""
    out = set()
    for unit in ('dispatch', 'derived'):
        m = modules.get(unit)
        if m is None:
            continue
        out |= {f.name for f in m.functions.values() if not f.attrs.get('static')}
        out |= {x.name for x in m.data.symbols if x.type == 'STT_OBJECT' and x.bind == 'STB_GLOBAL'}
    return out


def build_object(modules, functions, api, abi='sysv'):
    """functions [(unit, isa, fn, phase, jcc, group)] in one .text, each at a 64-byte line with the
    pad its code starts with (the entry at its phase) and int3 between them: a function's symbol
    is its entry, the pad never runs. The functions of a group lie together, and a group starts
    at the next page where it would cross more pages from where it is (a configuration's
    entries: as few pages as they fit in). A call or jump of one to another
    is resolved here (the unit's own function first: statics of two units may share a name, the
    later gets its unit's in front, <unit>.c.<name>); the constants pooled by size, the strings,
    the data (dispatch's and derived's, their sections as they are) and what is outside
    relocations. The API global, every other name local. Returns the object, the names
    exported, and each group's start, size and pages."""
    obj = Object()
    for unit, m in modules.items():
        for name, section in m.data.sections.items():
            if name in obj.sections:
                raise ValueError('%s: data section %s in two units' % (unit, name))
            obj.sections[name] = section
        obj.symbols += m.data.symbols
    data_names = {x.name for x in obj.symbols if x.type == 'STT_OBJECT'}
    text = bytearray()
    placed = {}        # (unit, name) -> the entry's offset
    by_name = {}       # name -> [(unit, offset)]
    sites = []         # (offset in .text, type, symbol, addend, unit)
    code_symbols = []
    pools, pool_offsets, pool_symbols = {}, {}, []
    strings = {}       # (unit, label) -> the local symbol of the string
    regions = []       # (entry, size, stack changes from the entry): the unwind tables
    compiled = [(unit, isa, fn, group, *compile_function(fn, isa, phase=phase, jcc_align=jcc)) for unit, isa, fn, phase, jcc, group in functions]
    sizes = {}
    for _, _, _, group, _, code, _ in compiled:
        if group is not None:
            sizes[group] = sizes.get(group, 0) + (len(code) + 63) // 64 * 64
    groups, current = {}, None
    for unit, isa, fn, group, mf, code, relocs in compiled:
        start = -len(text) % 64 + len(text)
        if group is not None and group != current:
            pages = lambda at: (at + sizes[group] - 1) // 4096 - at // 4096 + 1  # noqa: E731
            if pages(-start % 4096 + start) < pages(start):
                start = -start % 4096 + start
            groups[group] = [start, 0, 0]
        current = group
        text += b'\xcc' * (start - len(text)) + code
        if group is not None:
            g = groups[group]
            g[1] = len(text) - g[0]
            g[2] = (len(text) - 1) // 4096 - g[0] // 4096 + 1
        entry = start + mf.entry_offset
        if (unit, fn.name) in placed:
            raise ValueError('%s: %s twice' % (unit, fn.name))
        placed[(unit, fn.name)] = entry
        by_name.setdefault(fn.name, []).append((unit, entry))
        code_symbols.append((unit, fn, entry, len(code) - mf.entry_offset))
        regions.append((entry, len(code) - mf.entry_offset, [(at - mf.entry_offset, below) for at, below in mf.stack]))
        for offset, rtype, symbol, addend in relocs:
            sites.append((start + offset, rtype, symbol, addend, unit, mf))
    relocs = []
    for at, rtype, symbol, addend, unit, mf in sites:
        if symbol in mf.constants.values():
            value = next(d for d, label in mf.constants.items() if label == symbol)
            csec = '.rodata.cst%d' % len(value)
            if csec not in pools:
                pools[csec] = Section(csec, 'SHT_PROGBITS', 0x12, len(value), b'', entsize=len(value))
            key = (csec, value)
            if key not in pool_offsets:
                label = '.LCPI%d' % len(pool_symbols)
                pool_offsets[key] = label
                pool_symbols.append(Symbol(label, len(pools[csec].data), 0, 'STT_NOTYPE', 'STB_LOCAL', csec))
                pools[csec].data += value
            relocs.append(Reloc(at, rtype, pool_offsets[key], addend))
        elif symbol.startswith('.L.str.'):
            if (unit, symbol) not in strings:
                label = '.L.str.%s.%s' % (unit, symbol[len('.L.str.'):])
                strings[(unit, symbol)] = label
                pool_symbols.append(Symbol(label, string_offset(modules[unit], obj, symbol), 0, 'STT_NOTYPE', 'STB_LOCAL', '.rodata.str1.1'))
            relocs.append(Reloc(at, rtype, strings[(unit, symbol)], addend))
        elif symbol in by_name and rtype in ('R_X86_64_PLT32', 'R_X86_64_PC32'):
            target = placed.get((unit, symbol))
            if target is None:
                if len(by_name[symbol]) != 1:
                    raise ValueError('%s: %s is in %s' % (unit, symbol, ', '.join(u for u, _ in by_name[symbol])))
                target = by_name[symbol][0][1]
            d = target + addend - at
            if not -(1 << 31) <= d < (1 << 31):
                raise ValueError('a displacement past 32 bits at %#x' % at)
            text[at:at + 4] = (d & 0xffffffff).to_bytes(4, 'little')
        elif symbol in by_name or symbol in data_names or not any(symbol == f.name for m in modules.values() for f in m.functions.values()):
            relocs.append(Reloc(at, rtype, symbol, addend))  # an address taken, the data, or outside
        else:
            raise ValueError('%s: %s refers to %s, which is not emitted' % (unit, mf.name, symbol))
    # at a page of its own: the pages the groups are laid out in count from its start, and a link puts
    # it where its alignment says (at 64, kbench's builds had it 0x600 into a page, the entries of a
    # configuration on other pages than these, and the A/Bs of two builds moved by it)
    obj.sections = {'.text': Section('.text', 'SHT_PROGBITS', 6, 4096, bytes(text), relocs=relocs), **obj.sections}
    # the data's references to a static function by its old section (the constructor in .init_array)
    for section in obj.sections.values():
        for r in section.relocs:
            if r.symbol_is_section and r.symbol.startswith('.text.'):
                unit, name = next((u, n) for (u, n) in placed if n == r.symbol[len('.text.'):])
                r.symbol, r.addend = '.text', r.addend + placed[(unit, name)]
    for csec, section in pools.items():
        obj.sections[csec] = section
    obj.sections['.note.GNU-stack'] = Section('.note.GNU-stack', 'SHT_PROGBITS', 0, 1, b'')
    names, func_symbols = {}, []
    for unit, fn, entry, size in code_symbols:  # a name a second unit has too: its unit in front
        name = fn.name if fn.name not in names else '%s.c.%s' % (unit, fn.name)
        names[name] = unit
        func_symbols.append(Symbol(name, entry, size, 'STT_FUNC', 'STB_GLOBAL' if name in api else 'STB_LOCAL', '.text'))
    data_locals = [x for x in obj.symbols if x.bind == 'STB_LOCAL']
    data_globals = [x for x in obj.symbols if x.bind != 'STB_LOCAL']
    file_symbol = Symbol('libstr', 0, 0, 'STT_FILE', 'STB_LOCAL', 'ABS')
    obj.symbols = ([file_symbol, Symbol('.text', 0, 0, 'STT_SECTION', 'STB_LOCAL', '.text')] + data_locals + pool_symbols
                   + [x for x in func_symbols if x.bind == 'STB_LOCAL'] + data_globals + [x for x in func_symbols if x.bind != 'STB_LOCAL'])
    if abi == 'wasm2o':
        for_wasm2o(obj, regions)
    return (*write_object(obj), {g: tuple(v) for g, v in groups.items()})


def for_wasm2o(obj, regions):
    """The object as wasm2o's loader takes it: the data in one .rodata, which the loader seals
    once it has called str_dispatch (the table that call writes is all the code ever
    writes there), the constructor and the stack note dropped, and an .eh_frame of the
    regions. Nothing may be outside: the loader resolves no symbol of the library."""
    merged, data, relocs, align = {}, bytearray(), [], 16
    for name, section in obj.sections.items():
        if name in ('.text', '.init_array', '.note.GNU-stack'):
            continue
        at = -len(data) % section.align + len(data)
        data += bytes(at - len(data)) + (section.data if section.type != 'SHT_NOBITS' else bytes(section.nobits_size))
        merged[name] = at
        align = max(align, section.align)
    for name, at in merged.items():
        for r in obj.sections[name].relocs:
            relocs.append(Reloc(r.offset + at, r.type, r.symbol, r.addend, r.symbol_is_section))
    for section in [obj.sections['.text']] + [None]:
        for r in (section.relocs if section is not None else relocs):
            if r.symbol_is_section and r.symbol in merged:
                r.symbol, r.addend = '.rodata', r.addend + merged[r.symbol]
            elif r.symbol_is_section and r.symbol != '.text':
                raise ValueError('a relocation against %s' % r.symbol)
    for x in obj.symbols:
        if x.section in merged:
            x.section, x.value = '.rodata', x.value + merged[x.section]
    defined = {x.name for x in obj.symbols if x.section not in ('UND',)}
    outside = sorted({r.symbol for s in (obj.sections['.text'].relocs, relocs) for r in s if not r.symbol_is_section and r.symbol not in defined})
    if outside:
        raise ValueError('the library for wasm2o refers to %s' % ', '.join(outside))
    text = obj.sections['.text']
    frames, frame_relocs = eh_frame(regions)
    obj.sections = {'.text': text, '.rodata': Section('.rodata', 'SHT_PROGBITS', 2, align, bytes(data), relocs=relocs),
                    '.eh_frame': Section('.eh_frame', 'SHT_PROGBITS', 2, 8, frames, relocs=frame_relocs)}
    obj.symbols = [x for x in obj.symbols if x.section not in ('.init_array', '.note.GNU-stack')
                   and not (x.type == 'STT_SECTION' and x.section not in obj.sections)]


def uleb(x):
    out = bytearray()
    while True:
        b, x = x & 0x7f, x >> 7
        out.append(b | (0x80 if x else 0))
        if not x:
            return bytes(out)


def eh_frame(regions):
    """An .eh_frame for regions [(start in .text, size, [(offset, bytes below the entry's rsp)])]
    and its relocations: a CIE (the CFA rsp + 8 at an entry, the return address under it) and
    an FDE per region, its CFA offset changing where the stack pointer does."""
    def entry(body):
        body += bytes(-(len(body) + 4) % 8)          # DW_CFA_nop to the address size
        return struct.pack('<I', len(body)) + body

    # version 1, augmentation zR, code alignment 1, data alignment -8, return address in r16
    # (rip), FDE addresses pc-relative 4-byte; def_cfa rsp+8, rip at cfa-8
    out = bytearray(entry(struct.pack('<I', 0) + b'\x01zR\x00' + uleb(1) + b'\x78' + uleb(16) + uleb(1) + b'\x1b' + b'\x0c\x07\x08\x90\x01'))
    relocs = []
    for start, size, changes in regions:
        program, loc = bytearray(), 0
        for at, below in changes:
            if at >= size:
                continue
            d = at - loc
            if d < 64:
                program.append(0x40 | d)
            elif d < 256:
                program += bytes([0x02, d])
            elif d < 65536:
                program += b'\x03' + struct.pack('<H', d)
            else:
                program += b'\x04' + struct.pack('<I', d)
            program += b'\x0e' + uleb(8 + below)
            loc = at
        here = len(out)
        body = struct.pack('<I', here + 4) + struct.pack('<iI', 0, size) + uleb(0) + program
        relocs.append(Reloc(here + 8, 'R_X86_64_PC32', '.text', start, True))
        out += entry(body)
    return bytes(out), relocs


def string_offset(module, obj, label):
    """The offset of a string literal the code refers to by label, placed into .rodata.str1.1 on demand."""
    data = next(d for d, name in module.strings.items() if name == label)
    section = obj.sections.get('.rodata.str1.1')
    if section is None:
        section = obj.sections['.rodata.str1.1'] = Section('.rodata.str1.1', 'SHT_PROGBITS', 0x32, 1, b'', entsize=1)
    offsets = getattr(module, 'string_offsets', None)
    if offsets is None:
        offsets = module.string_offsets = {}
    if data not in offsets:
        offsets[data] = len(section.data)
        section.data += data + b'\0'
    return offsets[data]
