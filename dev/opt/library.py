import re
import struct
from pathlib import Path

from . import asm, mangle, mir
from .codegen import prepare_function, finish_function
from .cvp import learn_cond
from .elfout import write_archive, write_object
from .facts import Facts
from .frame import always_cleans_ymm
from .ir import Dominators, Function
from .module import Module
from .objmodel import Object, Reloc, Section, Symbol
from .pipeline import cleanup, optimize
from .profile import Profiles, load_profiles, normalize as normalize_profile
from .simplify import dead_code

UNITS = [('sse2', 'sse2'), ('sse42', 'sse42'), ('avx2', 'avx2'), ('evex', 'evex'), ('evex512', 'evex512'), ('root', 'sse2')]
ISA_UNITS = ('sse2', 'sse42', 'avx2', 'evex', 'evex512')
ISA_RANK = {'sse2': 0, 'sse42': 1, 'avx2': 2, 'evex': 3, 'evex512': 4, 'root': 0}


def unit_source(source, unit):
    return Path(source)


def _find_data_section(mod, logical_name):
    for sym in mod.data.symbols:
        if sym.type == 'STT_OBJECT' and mangle.logical_name(sym.name) == logical_name:
            return mod.data.sections.get(sym.section)
    return None


def _icf_dedup(items, modules, group_isolated=False):
    """Fixed-point Identical Code Folding on (entry_offset, code, normalized_relocs).

    items: list of (key, unit, isa, group, jcc, mf, code, relocs), where key = (unit, fn_name).
    Returns canon: dict[key -> canonical_key], preferring weakest ISA, then non-JCC, then shortest name.
    """
    by_name = {}
    for key, *_ in items:
        by_name.setdefault(key[1], []).append(key)

    pre = {}
    for key, unit, isa, group, jcc, mf, code, relocs in items:
        const_by_label = {label: val for val, label in mf.constants.items()}
        m = modules[unit]
        str_by_label = {label: data for data, label in m.strings.items()}
        norm = []
        for off, rtype, sym, addend in relocs:
            if sym in const_by_label:
                norm.append((off, rtype, ('const', const_by_label[sym]), addend))
            elif sym in str_by_label:
                norm.append((off, rtype, ('str', str_by_label[sym]), addend))
            else:
                norm.append((off, rtype, ('sym', sym), addend))
        pre[key] = (unit, group, jcc, mf.entry_offset, code, norm)

    canon = {key: key for key, *_ in items}

    def resolve_target(unit, sym):
        if (unit, sym) in canon:
            return (unit, sym)
        cands = by_name.get(sym)
        if cands and len(cands) == 1:
            return cands[0]
        return None

    while True:
        groups = {}
        for key, *_ in items:
            unit, group, jcc, eoff, code, norm = pre[key]
            rkey = []
            for off, rtype, tag, addend in norm:
                if tag[0] == 'sym':
                    tgt = resolve_target(unit, tag[1])
                    if tgt == key:
                        rkey.append((off, rtype, ('self',), addend))
                    elif tgt is not None:
                        rkey.append((off, rtype, ('fn', canon[tgt]), addend))
                    else:
                        rkey.append((off, rtype, ('ext', tag[1]), addend))
                else:
                    rkey.append((off, rtype, tag, addend))
            sig = (group if (group_isolated and group is not None) else None, eoff, code, tuple(rkey))
            groups.setdefault(sig, []).append(key)

        changed = False
        for members in groups.values():
            if len(members) <= 1:
                continue
            rep = min(members, key=lambda k: (
                ISA_RANK.get(k[0], 9),
                int(pre[k][2]),
                int(mangle.is_bundle_clone(k[1])),
                int(bool(modules[k[0]].functions.get(k[1]) and modules[k[0]].functions[k[1]].attrs.get('static'))),
                len(k[1]),
                k[1],
            ))
            for k in members:
                if canon[k] != rep:
                    canon[k] = rep
                    changed = True
        if not changed:
            break
    return canon


def _rename_module_fn(m, old_name, new_name):
    fn = m.functions.pop(old_name)
    fn.name = new_name
    m.functions[new_name] = fn
    for f in m.functions.values():
        new_consts = {}
        for ckey, v in f.consts.items():
            if len(ckey) >= 2 and ckey[1] == 'sym' and v.op.attrs.get('name') == old_name:
                v.op.attrs['name'] = new_name
                ckey = (ckey[0], 'sym', new_name)
            new_consts[ckey] = v
        f.consts = new_consts
    for d in m.ast.definitions:
        if d.name == old_name:
            d.name = new_name
    for d in m.ast.declarations:
        if d.name == old_name:
            d.name = new_name


def dedup_isa_modules(source, defines=None, includes=None, existing=None):
    """Compile the 5 ISA units, run fixed-point ICF dedup across ISAs, drop redundant
    higher-ISA clones of the same base function, and unmangle 5-ISA-universal functions
    (e.g. copy_of_rep, fill_rep).
    """
    source = Path(source)
    modules = {}
    for unit in ISA_UNITS:
        if existing and unit in existing:
            modules[unit] = existing[unit]
        else:
            m = Module(unit_source(source, unit), unit, defines, includes=includes, unit=unit)
            optimize(m)
            modules[unit] = m

    # Compile emitted functions once to obtain exact machine code + relocs for ICF.
    prepared = []
    for unit in ISA_UNITS:
        m = modules[unit]
        for fn in m.emitted():
            mf = prepare_function(fn, unit)
            prepared.append((unit, fn, mf))
    clean_tails = {fn.name for _, fn, mf in prepared if always_cleans_ymm(mf)}
    items = []
    for unit, fn, mf in prepared:
        mf, code, relocs = finish_function(mf, jcc_align=False, clean_tails=clean_tails)
        items.append(((unit, fn.name), unit, unit, None, False, mf, code, relocs))

    canon = _icf_dedup(items, modules, group_isolated=False)

    # Track polymorphic @kernel roots across the 5 ISA units.
    base_to_units = {}
    for unit in ISA_UNITS:
        for fn in list(modules[unit].functions.values()):
            if fn.attrs.get('static') or fn.attrs.get('spec'):
                continue
            dm = mangle.demangle(fn.name)
            base = (dm.module, dm.name, dm.raw_params) if dm is not None else fn.name
            base_to_units.setdefault(base, []).append((unit, fn.name))

    dropped = {}
    for base, entries in base_to_units.items():
        by_rep = {}
        for key in entries:
            by_rep.setdefault(canon.get(key, key), []).append(key)
        for members in by_rep.values():
            if len(members) <= 1:
                continue
            keep = min(members, key=lambda k: (ISA_RANK.get(k[0], 9), len(k[1]), k[1]))
            for unit, fname in members:
                if (unit, fname) != keep:
                    dropped[(unit, fname)] = keep
                    modules[unit].functions.pop(fname, None)
                    modules[unit].ast.definitions = [d for d in modules[unit].ast.definitions if d.name != fname]

    # If a kernel existed in all 5 ISA units and all 5 folded to the single sse2 copy,
    # promote it to the ISA-independent universal mangled symbol (e.g. copy_of_rep, fill_rep).
    universal = {}
    for base, entries in base_to_units.items():
        if len(entries) == len(ISA_UNITS):
            reps = {canon.get(e, e) for e in entries}
            if len(reps) == 1:
                sse2_name = next((fname for u, fname in entries if u == 'sse2'), None)
                if sse2_name and mangle.is_mangled(sse2_name):
                    univ = mangle.with_variant(sse2_name, isa=None)
                    if univ != sse2_name and sse2_name in modules['sse2'].functions and univ not in modules['sse2'].functions:
                        _rename_module_fn(modules['sse2'], sse2_name, univ)
                        universal[sse2_name] = univ

    return modules, {'dropped': dropped, 'universal': universal}


_DISCOVER_CACHE = {}


def discover_isa_exports(source, defines=None, includes=None):
    """Cached read-only summary of post-ICF logical kernel names per ISA unit for rules.py."""
    source = Path(source).resolve()
    sk_fp = tuple((p.name, p.stat().st_mtime_ns, p.stat().st_size) for p in sorted(source.glob('*.sk')))
    key = (str(source), tuple(sorted((defines or {}).items())), tuple(str(x) for x in (includes or ())), sk_fp)
    cached = _DISCOVER_CACHE.get(key)
    if cached is not None:
        return cached
    isa_modules, info = dedup_isa_modules(source, defines=defines, includes=includes)
    out = {}
    for unit in ISA_UNITS:
        m = isa_modules[unit]
        entries = []
        for d in m.ast.definitions:
            if d.body is None or 'static' in d.storage or 'extern' in d.storage or d.attrs.get('spec'):
                continue
            if d.name not in m.functions:
                continue
            entries.append((mangle.logical_name(d.name), dict(d.attrs)))
        out[unit] = tuple(entries)
    _DISCOVER_CACHE[key] = (out, info)
    return out, info
JCC = '_jcc'
PUBLIC = ('memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen')
HOT = ('memcpy', 'strlen', 'strcmp', 'memset', 'memcmp', 'strcpy', 'strcspn', 'memmove', 'memchr', 'strspn', 'strcat', 'strnlen')


class Config:
    def __init__(self, name, needs, slots, values=None):
        self.name, self.needs, self.slots, self.values = name, needs, slots, values or {}

    def __repr__(self):
        return 'Config(%s)' % self.name


def unpadded(name):
    if mangle.is_mangled(name):
        return mangle.with_variant(name, jcc=False)
    return name[:-len(JCC)] if name.endswith(JCC) else name


def copy_function(fn, name, rename):
    new = Function(name, [p.ty for p in fn.params], fn.ret_ty, dict(fn.attrs))
    for p, np in zip(fn.params, new.params):
        np.op.attrs.update(p.op.attrs)
    if 'pre_merge_ivs' in fn.attrs:
        new.attrs['pre_merge_ivs'] = copy_function(fn.attrs['pre_merge_ivs'], name, rename)
    vm = dict(zip(fn.params, new.params))
    order = fn.rpo()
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


def read_configs(root):
    record = root.ast.records['str_table']
    slot_names = []
    for f in record.fields:
        count = f[1].size // 8
        slot_names += [f[0]] if count == 1 else ['%s[%d]' % (f[0], i) for i in range(count)]
    assert 8 * len(slot_names) == record.size, 'str_table is not pointers alone'
    bundle_record = root.ast.records['str_bundle']
    size = bundle_record.size
    bundle_fields = [(fname, foff) for fname, _, foff in bundle_record.fields if fname not in ('name', 'needs')]
    section = _find_data_section(root, 'str_bundles')
    relocs = {r.offset: r for r in section.relocs}
    strings = root.data.sections.get('.rodata.str1.1')
    out = []
    for i in range(len(section.data) // size):
        base = i * size
        r = relocs[base]
        data = strings.data if r.symbol_is_section else None
        name = data[r.addend:data.index(b'\0', r.addend)].decode()
        needs = int.from_bytes(section.data[base + 8:base + 12], 'little')
        slots = {}
        values = {}
        for fname, foff in bundle_fields:
            at = base + foff
            if at in relocs:
                slots[fname] = relocs[at].symbol
            else:
                values[fname] = int.from_bytes(section.data[at:at + 8], 'little')
        out.append(Config(name, needs, slots, values))
    initial = {}
    table = _find_data_section(root, 'str_table')
    for r in table.relocs:
        initial[slot_names[r.offset // 8]] = r.symbol
    return out, initial, slot_names


def slot_target(config, slot):
    sym = config.slots[slot]
    if mangle.is_mangled(sym):
        return mangle.with_variant(sym, bundle=config.name) if slot in PUBLIC else sym
    if slot in PUBLIC:
        return '%s.%s' % (config.name, sym)
    return 'jcc.' + unpadded(sym) if sym.endswith(JCC) else sym


def retarget_tables(root, configs, initial, slot_names):
    bundle_record = root.ast.records['str_bundle']
    size = bundle_record.size
    bundle_fields = {fname: foff for fname, _, foff in bundle_record.fields if fname not in ('name', 'needs')}
    section = _find_data_section(root, 'str_bundles')
    relocs = {r.offset: r for r in section.relocs}
    for ci, config in enumerate(configs):
        for fname, foff in bundle_fields.items():
            if fname not in config.slots:
                continue
            r = relocs[ci * size + foff]
            r.symbol, r.symbol_is_section = slot_target(config, fname), False
    matching = next((c for c in configs if all(c.slots.get(s) == initial.get(s) for s in PUBLIC)), None)
    if matching is not None:
        for r in _find_data_section(root, 'str_table').relocs:
            sname = slot_names[r.offset // 8]
            if sname in matching.slots:
                r.symbol, r.symbol_is_section = slot_target(matching, sname), False


def statics_of(modules, unit, fn):
    return [t for t in referenced(fn) if t in modules[unit].functions and mangle.is_mangled(t)]


class Places(dict):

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


def profile_of(profiles, name, configs, jcc):
    lname = mangle.logical_name(mangle.with_variant(name, jcc=jcc) if mangle.is_mangled(name) else (('jcc.' if jcc else '') + name))
    if lname in profiles:
        return normalize_profile(profiles[lname])
    known = isinstance(profiles, (Places, Profiles))
    want = mangle.with_variant(name, jcc=True) if (jcc and mangle.is_mangled(name)) else (name + JCC if jcc else name)
    seen = {}
    for c in configs:
        cname = mangle.logical_name(mangle.with_variant(name, bundle=c.name, jcc=False)) if mangle.is_mangled(name) else '%s.%s' % (c.name, name)
        if want in c.slots.values() and (known or cname in profiles):
            p = profiles.get(cname) if known else profiles[cname]
            if p is not None:
                p = normalize_profile(p)
                seen[tuple(sorted(p.items()))] = p
    return next(iter(seen.values())) if len(seen) == 1 else normalize_profile(None)


def resolve_phase(prof, bundle=''):
    if prof['phase'] == 'auto':
        prof = dict(prof)
        # Shared AVX2 and EVEX512 entries retain the wider AMD phase search.
        wide = bundle in ('avx2', 'evex512') or 'amd' in bundle.split('_')
        prof['phase'] = 'auto64' if wide else 'auto32'
    return prof


class AllAt(dict):

    def __init__(self, phase):
        super().__init__()
        self.phase = phase

    def get(self, name, default=None):
        return normalize_profile(self.phase)


def compile_library(source, archive, out=None, defines=None, phases=None, abi='sysv', variants=None, includes=None):
    mir.use_abi(abi)
    try:
        return build_library(source, archive, out, defines, phases, abi, variants=variants, includes=includes)
    finally:
        mir.use_abi('sysv')


def devirtualize_table(fn, config, table_fields):
    scalar_at = {}
    arr_at = {}
    for fname, fty, foff in table_fields:
        cnt = fty.size // 8
        if cnt == 1:
            if fname in config.slots:
                scalar_at[foff] = ('sym', slot_target(config, fname))
            elif fname in config.values:
                scalar_at[foff] = ('const', config.values[fname])
        else:
            arr_at[foff] = (fname, cnt)

    def table_offset(v):
        op = v.op
        if op.kind == 'sym' and op.attrs['name'] == 'str_table':
            return 0, None
        if op.kind == 'ptradd':
            p, off = op.args
            if p.op.kind == 'sym' and p.op.attrs['name'] == 'str_table':
                if off.const is not None:
                    return off.const, None
                if off.op.kind == 'add' and off.op.args[1].const is not None:
                    return off.op.args[1].const, off.op.args[0]
            if p.op.kind == 'ptradd' and p.op.args[0].op.kind == 'sym' and p.op.args[0].op.attrs['name'] == 'str_table' \
                    and p.op.args[1].const is not None:
                return p.op.args[1].const, off
        return None, None

    dom = Dominators(fn)
    preds = fn.preds()
    changed = False
    stack = [(fn.entry, {}, {})]
    while stack:
        b, assume_in, bits_in = stack.pop()
        assume = dict(assume_in)
        bits = dict(bits_in)
        facts = None
        for op in list(b.ops):
            if op.kind == 'assume':
                if facts is None:
                    facts = Facts(fn, assume, bits)
                learn_cond(op.args[0], True, facts, assume, bits)
                facts = Facts(fn, assume, bits)
                continue
            if op.kind != 'load' or op.attrs.get('volatile'):
                continue
            off, byte_idx = table_offset(op.args[0])
            if off is None:
                continue
            repl = None
            if byte_idx is None and off in scalar_at:
                kind, target = scalar_at[off]
                if kind == 'sym' and op.ty.kind == 'p':
                    repl = fn.sym(target)
                elif kind == 'const' and op.ty.kind == 'i':
                    repl = fn.const(op.ty, target)
            elif byte_idx is not None and off in arr_at and op.ty.kind == 'p':
                fname, cnt = arr_at[off]
                if facts is None:
                    facts = Facts(fn, assume, bits)
                lo_b, hi_b = facts.range(byte_idx)
                lo_i, hi_i = max(0, lo_b // 8), min(cnt - 1, hi_b // 8)
                targets = {slot_target(config, '%s[%d]' % (fname, i))
                           for i in range(lo_i, hi_i + 1) if '%s[%d]' % (fname, i) in config.slots}
                if len(targets) == 1:
                    repl = fn.sym(next(iter(targets)))
            if repl is not None:
                fn.replace_all_uses(op.result, repl)
                op.detach()
                b.remove(op)
                changed = True
        for child in dom.children[b]:
            extra_a, extra_b = dict(assume), dict(bits)
            if preds[child] == [b] and b.term.kind == 'br':
                if facts is None:
                    facts = Facts(fn, assume, bits)
                learn_cond(b.term.args[0], child is b.term.targets[0], facts, extra_a, extra_b)
            stack.append((child, extra_a, extra_b))
    if changed and 'pre_merge_ivs' in fn.attrs:
        devirtualize_table(fn.attrs['pre_merge_ivs'], config, table_fields)
    if changed:
        cleanup(fn)
        dead_code(fn)
    return changed


def collect_slot_targets(dispatch, configs, table_fields, data_names=()):
    """Map str_table byte offsets -> field names and every field -> all possible target symbols."""
    table_slots = {}
    slot_targets = {}
    for fname, fty, foff in table_fields:
        if fname.endswith('_cut'):
            continue
        cnt = fty.size // 8
        for i in range(cnt):
            table_slots[foff + 8 * i] = fname
        slot_targets.setdefault(fname, set())
    for c in configs:
        for fname in c.slots:
            if fname in slot_targets:
                slot_targets[fname].add(slot_target(c, fname))
    table_sec = _find_data_section(dispatch, 'str_table')
    if table_sec is not None:
        for r in table_sec.relocs:
            if not r.symbol_is_section and r.offset in table_slots:
                slot_targets[table_slots[r.offset]].add(r.symbol)
    families = ('copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr')
    for fn in dispatch.functions.values():
        lname = mangle.logical_name(fn.name)
        taken = [sym for sym in address_taken_syms(fn) if sym not in data_names]
        for fam in families:
            if (lname == 'pick_' + fam or lname.startswith('pick_' + fam + '_')
                    or lname == 'resolve_' + fam or lname.startswith('resolve_' + fam + '_')):
                slot_targets[fam].update(taken)
            else:
                for sym in taken:
                    sbase = mangle.logical_name(sym)
                    sbase = sbase[4:] if sbase.startswith('jcc.') else sbase
                    if sbase.startswith(fam + '_'):
                        slot_targets[fam].add(sym)
    cand_sec = _find_data_section(dispatch, 'str_candidates')
    if cand_sec is not None and 'str_config' in dispatch.ast.records:
        cfg_rec = dispatch.ast.records['str_config']
        table_off = next(foff for fn_, _, foff in cfg_rec.fields if fn_ == 'table')
        for r in cand_sec.relocs:
            if not r.symbol_is_section:
                in_cfg = r.offset % cfg_rec.size
                if in_cfg >= table_off and (in_cfg - table_off) in table_slots:
                    slot_targets[table_slots[in_cfg - table_off]].add(r.symbol)
    kern_sec = _find_data_section(dispatch, 'str_kernels')
    if kern_sec is not None and 'str_kernel' in dispatch.ast.records:
        k_rec = dispatch.ast.records['str_kernel']
        fam_off = next(foff for fn_, _, foff in k_rec.fields if fn_ == 'family')
        ptr_offs = {foff for fn_, _, foff in k_rec.fields if fn_ in ('copy', 'fill', 'cmp', 'chr')}
        for r in kern_sec.relocs:
            if not r.symbol_is_section and (r.offset % k_rec.size) in ptr_offs:
                base = r.offset - (r.offset % k_rec.size)
                fam_id = int.from_bytes(kern_sec.data[base + fam_off:base + fam_off + 4], 'little')
                if 0 <= fam_id < len(families):
                    slot_targets[families[fam_id]].add(r.symbol)
    return table_slots, slot_targets


def ir_call_keys(fn, table_slots):
    """Collect call/tail target keys referenced by IR call instructions in fn."""
    keys = set()
    for b in fn.blocks:
        for op in b.ops:
            if op.kind != 'call':
                continue
            c = op.args[0].op
            if c.kind == 'sym':
                keys.add(c.attrs['name'])
            elif c.kind == 'load' and table_slots:
                addr = c.args[0].op
                off = None
                if addr.kind == 'sym' and addr.attrs['name'] == 'str_table':
                    off = 0
                elif addr.kind == 'ptradd':
                    p, delta = addr.args
                    if p.op.kind == 'sym' and p.op.attrs['name'] == 'str_table':
                        if delta.const is not None:
                            off = delta.const
                        elif delta.op.kind == 'add' and delta.op.args[1].const is not None:
                            off = delta.op.args[1].const
                    elif p.op.kind == 'ptradd' and p.op.args[0].op.kind == 'sym' \
                            and p.op.args[0].op.attrs['name'] == 'str_table' and p.op.args[1].const is not None:
                        off = p.op.args[1].const
                if off is not None and off in table_slots:
                    keys.add('str_table.' + table_slots[off])
    return keys


def tarjan_sccs(nodes, edges):
    """Return SCCs in bottom-up topological order (callees before callers)."""
    index = {}
    lowlink = {}
    stack = []
    on_stack = set()
    order = []
    counter = [0]

    def strongconnect(v):
        index[v] = lowlink[v] = counter[0]
        counter[0] += 1
        stack.append(v)
        on_stack.add(v)
        for w in edges.get(v, ()):
            if w not in nodes:
                continue
            if w not in index:
                strongconnect(w)
                if lowlink[w] < lowlink[v]:
                    lowlink[v] = lowlink[w]
            elif w in on_stack and index[w] < lowlink[v]:
                lowlink[v] = index[w]
        if lowlink[v] == index[v]:
            comp = []
            while True:
                w = stack.pop()
                on_stack.remove(w)
                comp.append(w)
                if w == v:
                    break
            order.append(comp)

    for v in nodes:
        if v not in index:
            strongconnect(v)
    return order


def build_library(source, archive, out, defines, phases, abi, variants=None, includes=None):
    units = UNITS
    if abi == 'wasm2o':
        defines = {**(defines or {}), 'STR_SHARED': '1'}
    source, archive = Path(source), Path(archive)
    out = Path(out) if out is not None else archive.parent / 'post'
    out.mkdir(parents=True, exist_ok=True)
    archive.parent.mkdir(parents=True, exist_ok=True)
    if phases is None:
        profiles = load_profiles(source)
    elif isinstance(phases, (Profiles, AllAt)):
        profiles = phases
    else:
        profiles = Profiles(phases)
    modules, isa_icf = dedup_isa_modules(source, defines=defines, includes=includes)
    for unit, isa in units:
        if unit not in modules:
            m = Module(unit_source(source, unit), isa, defines, includes=includes, unit=unit)
            optimize(m)
            modules[unit] = m
    owner = {}
    for unit, m in modules.items():
        for name in m.functions:
            owner.setdefault(name, unit)
    root_mod = modules['root']
    configs, initial, slot_names = read_configs(root_mod)
    table_fields = root_mod.ast.records['str_table'].fields
    devirt = not (defines and 'STR_TEST' in defines)
    entries = {'str_' + s: s for s in PUBLIC}
    retarget_tables(root_mod, configs, initial, slot_names)
    report = []
    isa_of = dict(units)
    kernels = [s for s in slot_names if s not in PUBLIC]
    hot, cold = [], []
    for config in configs:
        rename = {'str_' + s: slot_target(config, s) for s in PUBLIC}
        group = 'entries of ' + config.name
        names = list(dict.fromkeys(config.slots[s] for s in HOT))
        copied = set(names)
        todo = [(owner[unpadded(name)], name, True) for name in names]
        while todo:
            unit, name, entry = todo.pop(0)
            jcc = mangle.is_jcc(name)
            fn = modules[unit].functions[unpadded(name)]
            local = {}
            for target in statics_of(modules, unit, fn):
                mine = mangle.with_variant(target, jcc=True) if jcc else target
                local[target] = mangle.with_variant(mine, bundle=config.name)
                if mine not in copied:
                    copied.add(mine)
                    todo.append((unit, mine, False))
            copy_name = mangle.with_variant(name, bundle=config.name)
            copy = copy_function(fn, copy_name, {**rename, **local})
            if devirt:
                devirtualize_table(copy, config, table_fields)
            prof = resolve_phase(profiles.get(mangle.logical_name(unpadded(copy_name))), config.name)
            item = (unit, isa_of[unit], copy, prof, jcc, group if entry else None)
            (hot if entry else cold).append(item)
        report.append('%s: %d entries, %d of them padded for the JCC erratum, %d functions of theirs' % (
            config.name, len(names), sum(mangle.is_jcc(name) for name in names), len(copied) - len(names)))
    taken = {config.slots[s] for config in configs for s in config.slots if s not in PUBLIC}
    wanted = {unpadded(name) for name in taken if mangle.is_jcc(name)}
    for fn in root_mod.functions.values():
        for ckey, v in fn.consts.items():
            if len(ckey) >= 2 and ckey[1] == 'sym' and v.uses:
                sname = v.op.attrs['name']
                if mangle.is_jcc(sname) and unpadded(sname) in owner:
                    wanted.add(unpadded(sname))
                elif sname in owner and owner[sname] != 'root':
                    taken.add(sname)
    for m in modules.values():
        for section in m.data.sections.values():
            for r in section.relocs:
                if not r.symbol_is_section and mangle.is_jcc(r.symbol) and unpadded(r.symbol) in owner:
                    wanted.add(unpadded(r.symbol))
    taken = {name for name in taken if not mangle.is_jcc(name)}
    twins, todo = [], [(owner[name], name) for name in sorted(wanted)]
    done = set()
    while todo:
        unit, name = todo.pop(0)
        if (unit, name) in done:
            continue
        done.add((unit, name))
        fn = modules[unit].functions[name]
        local = {t: mangle.with_variant(t, jcc=True) for t in statics_of(modules, unit, fn)}
        todo += [(unit, t) for t in local]
        twins.append((unit, isa_of[unit], copy_function(fn, mangle.with_variant(name, jcc=True), local),
                      resolve_phase(profile_of(profiles, name, configs, True)), True, None))
    report.append('kernels: %d taken unpadded by the configurations, %d padded twins' % (len(taken), len(twins)))
    plain = [(unit, isa, fn) for unit, isa in units for fn in modules[unit].emitted()]
    trampolines = [x for x in plain if x[0] == 'root' and x[2].name in entries]
    calls_first = sorted(trampolines, key=lambda x: slot_names.index(entries[x[2].name]))
    first = [(unit, isa, fn, resolve_phase(normalize_profile(0)), True, 'entry points') for unit, isa, fn in calls_first]
    used, near = [], set()
    by_name = {(unit, fn.name): (unit, isa, fn) for unit, isa, fn in plain}
    for unit, isa, fn in plain:
        if fn.name not in taken:
            continue
        used.append((unit, isa, fn, resolve_phase(profile_of(profiles, fn.name, configs, False)), False, None))
        todo = list(statics_of(modules, unit, fn))
        while todo:
            x = by_name.get((unit, todo.pop(0)))
            if x is not None and x[2].name not in taken and x not in near:
                near.add(x)
                used.append((*x, resolve_phase(profiles.get(mangle.logical_name(x[2].name))), False, None))
                todo += statics_of(modules, unit, x[2])
    rest = [(unit, isa, fn, resolve_phase(profiles.get(mangle.logical_name(fn.name))), False, None) for unit, isa, fn in plain
            if fn.name not in taken and (unit, isa, fn) not in trampolines and (unit, isa, fn) not in near]
    functions = first + hot + used + twins + cold + rest
    at = {(f[0], f[2].name): f for f in functions}
    named = {}
    for unit, _, fn, *_ in functions:
        named.setdefault(fn.name, []).append((unit, fn.name))
    roots = api_names(modules) | {f[2].name for f in functions if f[2].attrs.get('constructor')}
    roots |= {r.symbol for m in modules.values() for section in m.data.sections.values() for r in section.relocs if not r.symbol_is_section}
    reached, todo = set(), [key for name in roots for key in named.get(name, ())]
    while todo:
        key = todo.pop()
        if key not in reached:
            reached.add(key)
            for t in referenced(at[key][2]):
                todo += [(key[0], t)] if (key[0], t) in at else named.get(t, [])
    report.append('functions no entry point, table or call reaches: %d, left out' % (len(functions) - len(reached)))
    functions = [f for f in functions if (f[0], f[2].name) in reached]
    for unit, _ in units:
        report.append('%s: %d functions' % (unit, sum(1 for f in functions if f[0] == unit)))
    # STR_TEST lets the bench replace any entry with a C shim or glibc IFUNC.
    # Only a closed table permits narrowing register clobbers and stack alignment.
    table_slots, slot_targets = {}, {}
    if devirt:
        data_names = {x.name for m in modules.values() for x in m.data.symbols if x.type == 'STT_OBJECT'}
        table_slots, slot_targets = collect_slot_targets(root_mod, configs, table_fields, data_names=data_names)
    data, exported, groups, lint, icf_report = build_object(
        modules, functions, api_names(modules), abi, variants=variants,
        table_slots=table_slots, slot_targets=slot_targets,
    )
    if isa_icf['dropped']:
        report.append('isa-icf: pruned %d redundant higher-ISA duplicates (%d universal)' % (
            len(isa_icf['dropped']), len(isa_icf['universal'])))
    report.append(icf_report)
    for g, (start, size, pages) in groups.items():
        report.append('%s: %d bytes at %#x, %d pages' % (g, size, start, pages))
    report.append(lint)
    name = 'libstr.o'
    (out / name).write_bytes(data)
    write_archive(archive, [(name, data, exported)])
    report.append('%s: %d functions in one .text, %d names exported' % (name, len(functions), len(exported)))
    (out / 'report.txt').write_text('\n'.join(report) + '\n')
    return {'archive': archive, 'objects': [out / name]}


def referenced(fn):
    return [v.op.attrs['name'] for (_, *k), v in fn.consts.items() if k and k[0] == 'sym' and v.uses]


def address_taken_syms(fn):
    return [
        v.op.attrs['name']
        for (_, *k), v in fn.consts.items()
        if k and k[0] == 'sym' and any(u.kind != 'call' or u.args[0] is not v for u in v.uses)
    ]


def api_names(modules):
    out = set()
    m = modules.get('root')
    if m is not None:
        out |= {f.name for f in m.functions.values() if not f.attrs.get('static')}
        out |= {x.name for x in m.data.symbols if x.type == 'STT_OBJECT' and x.bind == 'STB_GLOBAL'}
    return out


LOW_YMM_ZMM = re.compile(r'%[yz]mm(?:[0-9]|1[0-5])(?![0-9])')


def verify_codegen(compiled_placed, table_slots=None, slot_targets=None, icf_aliases=None):
    """Hard compile-time machine-code safety lints on every emitted function:
      1. Zero %zmm instructions outside evex512.
      2. Zero vzeroupper in sse2/sse42/evex/evex512; zero low-bank %ymm0..15/%zmm0..15 in evex/evex512.
      3. Zero VEX/EVEX encodings in sse2/sse42; zero EVEX encodings in avx2.
      4. Zero uncovered Intel JCC erratum 32B-boundary crossings in jcc-padded functions.
      5. Every non-tail call's assumed GPR clobber mask covers all caller-saved GPRs written
         transitively by the decoded machine bytes of every reachable callee / str_table candidate.
    """
    import x86
    caller_saved = frozenset(mir.abi.caller_saved)
    table_slots = table_slots or {}
    slot_targets = slot_targets or {}
    icf_aliases = icf_aliases or {}
    items = [entry if len(entry) == 8 else (*entry, None, ()) for entry in compiled_placed]
    fn_nodes = {(unit, fn.name) for unit, _, fn, *_ in items}
    by_name = {}
    for unit, _, fn, *_ in items:
        by_name.setdefault(fn.name, []).append((unit, fn.name))
    for orig, rep in icf_aliases.items():
        if rep in fn_nodes and orig != rep:
            lst = by_name.setdefault(orig[1], [])
            if rep not in lst:
                lst.append(rep)

    def resolve_key(unit, key):
        if key is None:
            return None
        if key.startswith('str_table.'):
            f = key[10:]
            return ('table', f) if f in slot_targets else None
        if (unit, key) in icf_aliases and icf_aliases[(unit, key)] in fn_nodes:
            return icf_aliases[(unit, key)]
        if (unit, key) in fn_nodes:
            return (unit, key)
        cands = by_name.get(key, ())
        return cands[0] if len(cands) == 1 else None

    direct_writes = {}
    direct_align16 = {}
    edges = {}
    unknown_out = set()
    aligned_ops = frozenset({'movdqa', 'vmovdqa', 'vmovdqa64', 'movaps', 'vmovaps', 'movapd', 'vmovapd', 'movntdq', 'vmovntdq'})
    checked = 0
    for unit, isa, fn, jcc, start, code, mf, relocs in items:
        checked += 1
        node = (unit, fn.name)
        writes = set()
        needs_a16 = bool(mf is not None and mir.abi.stack_align > 8 and any(s.align > 8 for s in getattr(mf, 'slots', ())))
        node_edges = set()
        insns = x86.decode(code, start)
        reloc_list = [(start + off, rtype, sym, addend) for off, rtype, sym, addend in relocs]
        lea_table = {}
        for i, ins in enumerate(insns):
            mn = ins['mnemonic']
            enc = ins['encoding']
            gas = ins['gas']
            lo, end = ins['offset'], ins['offset'] + ins['len']
            if isa != 'evex512' and '%zmm' in gas:
                raise ValueError('codegen lint: %s (%s) uses %%zmm at %#x: %s' % (fn.name, isa, lo, gas))
            if isa in ('sse2', 'sse42', 'evex', 'evex512') and mn == 'vzeroupper':
                raise ValueError('codegen lint: %s (%s) emits vzeroupper at %#x' % (fn.name, isa, lo))
            if isa in ('evex', 'evex512') and LOW_YMM_ZMM.search(gas):
                raise ValueError('codegen lint: %s (%s) uses low-bank vector register at %#x: %s' % (fn.name, isa, lo, gas))
            if isa in ('sse2', 'sse42') and enc in ('VEX', 'EVEX'):
                raise ValueError('codegen lint: %s (%s) uses %s encoding at %#x: %s' % (fn.name, isa, enc, lo, gas))
            if isa == 'avx2' and enc == 'EVEX':
                raise ValueError('codegen lint: %s (%s) uses EVEX encoding at %#x: %s' % (fn.name, isa, lo, gas))
            if mn in aligned_ops and any(m['base'] == 'rsp' or m['index'] == 'rsp' for m in ins['mems']):
                needs_a16 = True
            if jcc and ins['flow'] in ('ConditionalBranch', 'UnconditionalBranch', 'Call', 'IndirectCall', 'Return', 'IndirectBranch'):
                jlo = lo
                if ins['flow'] == 'ConditionalBranch' and i and insns[i - 1]['mnemonic'] in asm.FUSIBLE:
                    jlo = insns[i - 1]['offset']
                # Ending exactly on the boundary also triggers the erratum.
                if jlo // 32 != end // 32:
                    raise ValueError('codegen lint: %s has JCC 32B crossing at %#x..%#x (%s)' % (fn.name, jlo, end, gas))
            written = {r['full'] for r in ins['regs'] if r['access'] in ('Write', 'ReadWrite', 'CondWrite')}
            writes.update(written & caller_saved)
            ins_relocs = [r for r in reloc_list if lo <= r[0] < end]
            if mn == 'lea' and ins_relocs and mangle.logical_name(ins_relocs[0][2]) in ('str_table', 'str_table_p', 'str_table_e') and len(written) == 1:
                roff, _, _, addend = ins_relocs[0]
                lea_table[next(iter(written))] = addend + (end - roff)
            else:
                for reg in written:
                    lea_table.pop(reg, None)
            if ins['flow'] in ('Call', 'UnconditionalBranch', 'IndirectCall', 'IndirectBranch'):
                if ins['flow'] == 'UnconditionalBranch' and not ins_relocs:
                    tgt = ins.get('branch_target')
                    if tgt is not None and start <= tgt < start + len(code):
                        lea_table.clear()
                        continue
                resolved = None
                if ins_relocs:
                    roff, _, sym, addend = ins_relocs[0]
                    if mangle.logical_name(sym) in ('str_table', 'str_table_p', 'str_table_e'):
                        disp = addend + (end - roff)
                        field = table_slots.get(disp)
                        resolved = ('table', field) if field in slot_targets else None
                    else:
                        resolved = resolve_key(unit, sym)
                elif ins['flow'] in ('IndirectCall', 'IndirectBranch') and ins['mems']:
                    mem = ins['mems'][0]
                    if mem['base'] in lea_table:
                        disp = lea_table[mem['base']] + mem['disp']
                        field = table_slots.get(disp)
                        resolved = ('table', field) if field in slot_targets else None
                if resolved is None:
                    unknown_out.add(node)
                else:
                    node_edges.add(resolved)
                lea_table.clear()
            elif ins['flow'] != 'Next':
                lea_table.clear()
        direct_writes[node] = writes
        direct_align16[node] = needs_a16
        edges[node] = node_edges

    for field, targets in slot_targets.items():
        tnode = ('table', field)
        direct_writes[tnode] = set()
        direct_align16[tnode] = False
        tedges = set()
        if not targets:
            unknown_out.add(tnode)
        for t in targets:
            rn = resolve_key('root', t)
            if rn is None:
                unknown_out.add(tnode)
            else:
                tedges.add(rn)
        edges[tnode] = tedges

    actual = {n: (set(caller_saved) if n in unknown_out else set(w)) for n, w in direct_writes.items()}
    actual_align16 = {n: (True if n in unknown_out else a) for n, a in direct_align16.items()}
    changed = True
    while changed:
        changed = False
        for n, es in edges.items():
            before = len(actual[n])
            before_a16 = actual_align16[n]
            for e in es:
                actual[n].update(actual.get(e, caller_saved))
                if actual_align16.get(e, True):
                    actual_align16[n] = True
            if len(actual[n]) != before or actual_align16[n] != before_a16:
                changed = True

    calls_checked = 0
    narrowed = 0
    unaligned_calls = 0
    for unit, isa, fn, jcc, start, code, mf, relocs in items:
        if mf is None:
            continue
        aligned_at_call = ((8 + 8 * len(getattr(mf, 'saved', ())) + getattr(mf, 'frame_size', 0)) % 16 == 0)
        for b in mf.blocks:
            for ins in b.ins:
                if ins.kind != 'call':
                    continue
                calls_checked += 1
                assumed = ins.imp_def & caller_saved
                if len(assumed) < len(caller_saved):
                    narrowed += 1
                rn = resolve_key(unit, ins.call_key)
                needed = actual.get(rn, caller_saved) if rn is not None else caller_saved
                if not (needed <= assumed):
                    raise ValueError(
                        'codegen lint: %s calls %s assuming preserved %s, but machine code writes %s' % (
                            fn.name, ins.call_key, sorted(caller_saved - assumed), sorted(needed - assumed),
                        )
                    )
                if not aligned_at_call:
                    unaligned_calls += 1
                    callee_a16 = actual_align16.get(rn, True) if rn is not None else True
                    if callee_a16:
                        raise ValueError(
                            'codegen lint: %s calls %s with unaligned rsp, but callee requires 16B stack alignment' % (
                                fn.name, ins.call_key,
                            )
                        )
    return (
        'lint: OK (%d functions, %d calls/%d IPA-narrowed/%d no-align16: 0 zmm leaks, 0 evex vzeroupper/low-bank, '
        '0 illegal encodings, 0 jcc crossings, 0 clobber/align violations)' % (checked, calls_checked, narrowed, unaligned_calls)
    )


def build_object(modules, functions, api, abi='sysv', variants=None, table_slots=None, slot_targets=None):
    obj = Object()
    for unit, m in modules.items():
        dup_secs = set()
        for name, section in m.data.sections.items():
            if name in obj.sections:
                prev = obj.sections[name]
                if (name.startswith('.rodata.') and prev.type == section.type and prev.flags == section.flags
                        and not prev.relocs and not section.relocs and prev.data == section.data):
                    prev.align = max(prev.align, section.align)
                    dup_secs.add(name)
                    continue
                raise ValueError('%s: data section %s in two units' % (unit, name))
            obj.sections[name] = section
        obj.symbols += [s for s in m.data.symbols if s.section not in dup_secs]
    data_names = {x.name for x in obj.symbols if x.type == 'STT_OBJECT'}
    text = bytearray()
    placed = {}
    by_name = {}
    sites = []
    code_symbols = []
    pools, pool_offsets, pool_symbols = {}, {}, []
    strings = {}
    regions = []
    caller_saved = frozenset(mir.abi.caller_saved)
    table_slots = table_slots or {}
    slot_targets = slot_targets or {}
    fn_by_key = {(unit, fn.name): (unit, isa, fn, prof, jcc, group) for unit, isa, fn, prof, jcc, group in functions}
    fn_names = {}
    for unit, _, fn, *_ in functions:
        fn_names.setdefault(fn.name, []).append((unit, fn.name))

    def resolve_ir_key(unit, key):
        if key.startswith('str_table.'):
            f = key[10:]
            return ('table', f) if f in slot_targets else None
        if (unit, key) in fn_by_key:
            return (unit, key)
        cands = fn_names.get(key, ())
        return cands[0] if len(cands) == 1 else None

    if variants:
        prepared = [(unit, isa, fn, prof, jcc, group, prepare_function(fn, isa, profile=prof, table_slots=table_slots))
                    for unit, isa, fn, prof, jcc, group in functions]
    else:
        nodes = list(fn_by_key.keys()) + [('table', f) for f in slot_targets]
        node_set = set(nodes)
        cg = {}
        for unit, _, fn, prof, *_ in functions:
            key = (unit, fn.name)
            p = normalize_profile(prof)
            tfn = fn.attrs['pre_merge_ivs'] if not p.get('merge_ivs', True) and 'pre_merge_ivs' in fn.attrs else fn
            es = set()
            for ck in ir_call_keys(tfn, table_slots):
                rn = resolve_ir_key(unit, ck)
                if rn is not None:
                    es.add(rn)
            cg[key] = es
        for f, targets in slot_targets.items():
            es = set()
            for t in targets:
                rn = resolve_ir_key('root', t)
                if rn is not None:
                    es.add(rn)
            cg[('table', f)] = es

        node_clobbers = {}
        node_align16 = {}
        mf_of = {}
        for comp in tarjan_sccs(node_set, cg):
            cyclic = len(comp) > 1 or (len(comp) == 1 and comp[0] in cg.get(comp[0], ()))
            if cyclic:
                for n in comp:
                    node_clobbers[n] = set(caller_saved)
                    node_align16[n] = True
            for n in comp:
                if n[0] == 'table':
                    field = n[1]
                    targets = slot_targets.get(field, ())
                    if not targets:
                        node_clobbers[n] = set(caller_saved)
                        node_align16[n] = True
                    else:
                        u = set()
                        a16 = False
                        for t in targets:
                            rn = resolve_ir_key('root', t)
                            u.update(node_clobbers.get(rn, caller_saved) if rn is not None else caller_saved)
                            if rn is None or node_align16.get(rn, True):
                                a16 = True
                        node_clobbers[n] = u
                        node_align16[n] = a16
                    continue
                unit, isa, fn, prof, jcc, group = fn_by_key[n]
                local_clobbers = {'str_table.' + f: node_clobbers[('table', f)]
                                  for f in slot_targets if ('table', f) in node_clobbers}
                local_align16 = {'str_table.' + f: node_align16[('table', f)]
                                 for f in slot_targets if ('table', f) in node_align16}
                for name, cands in fn_names.items():
                    if len(cands) == 1 and cands[0] in node_clobbers:
                        local_clobbers[name] = node_clobbers[cands[0]]
                        local_align16[name] = node_align16[cands[0]]
                for u2, name in fn_by_key:
                    if u2 == unit and (u2, name) in node_clobbers:
                        local_clobbers[name] = node_clobbers[(u2, name)]
                        local_align16[name] = node_align16[(u2, name)]
                mf = prepare_function(
                    fn, isa, profile=prof, call_clobbers=local_clobbers,
                    table_slots=table_slots, call_align16=local_align16,
                )
                mf_of[n] = mf
                if not cyclic:
                    clob = set()
                    a16 = bool(mf.needs_align16)
                    for b in mf.blocks:
                        for ins in b.ins:
                            if ins.kind in ('call', 'tail'):
                                rn = resolve_ir_key(unit, ins.call_key) if ins.call_key else None
                                clob.update(node_clobbers.get(rn, caller_saved) if rn is not None else caller_saved)
                                if rn is None or node_align16.get(rn, True):
                                    a16 = True
                            else:
                                clob.update(r for r in ins.defs() if isinstance(r, str) and r in caller_saved)
                    node_clobbers[n] = clob
                    node_align16[n] = a16
        prepared = [(unit, isa, fn, prof, jcc, group, mf_of[(unit, fn.name)])
                    for unit, isa, fn, prof, jcc, group in functions]
    clean_tails = {fn.name for _, _, fn, _, _, _, mf in prepared if always_cleans_ymm(mf)}
    compiled = [(unit, isa, fn, group, jcc, *finish_function(mf, jcc_align=jcc, clean_tails=clean_tails, profile=prof))
                for unit, isa, fn, prof, jcc, group, mf in prepared]
    if variants:
        extra = []
        for (unit, isa, fn, prof, jcc, group, _), (_, _, _, _, _, _, base_code, base_relocs) in zip(prepared, compiled):
            vlist = variants.get(fn.name) or variants.get(mangle.logical_name(fn.name))
            if not vlist:
                continue
            seen = {(base_code, tuple(base_relocs))}
            dm = mangle.demangle(fn.name)
            bundle = (dm.bundle or '') if dm is not None else fn.name.partition('.')[0]
            for v in vlist:
                vname = mangle.with_variant(fn.name, variant=v['name']) if mangle.is_mangled(fn.name) else '%s__v__%s' % (fn.name, v['name'])
                vprof = resolve_phase(normalize_profile(v), bundle)
                vfn = copy_function(fn, vname, {})
                vmf = prepare_function(vfn, isa, profile=vprof, table_slots=table_slots)
                vmf, vcode, vrelocs = finish_function(vmf, jcc_align=jcc, clean_tails=clean_tails, profile=vprof)
                key = (vcode, tuple(vrelocs))
                if key in seen:
                    continue
                seen.add(key)
                extra.append((unit, isa, vfn, None, jcc, vmf, vcode, vrelocs))
        compiled.extend(extra)
    icf_items = [((unit, fn.name), unit, isa, group, jcc, mf, code, relocs)
                 for unit, isa, fn, group, jcc, mf, code, relocs in compiled]
    icf_canon = _icf_dedup(icf_items, modules, group_isolated=True)
    rep_jcc = {}
    for unit, _, fn, _, jcc, *_ in compiled:
        rep = icf_canon[(unit, fn.name)]
        rep_jcc[rep] = rep_jcc.get(rep, False) or bool(jcc)
    sizes = {}
    for unit, _, fn, group, _, _, code, _ in compiled:
        if group is not None and icf_canon[(unit, fn.name)] == (unit, fn.name):
            sizes[group] = sizes.get(group, 0) + (len(code) + 63) // 64 * 64
    groups, current = {}, None
    compiled_placed = []
    emitted_size = {}
    icf_folded, icf_saved = 0, 0
    for unit, isa, fn, group, jcc, mf, code, relocs in compiled:
        key = (unit, fn.name)
        if icf_canon[key] != key:
            icf_folded += 1
            icf_saved += len(code)
            continue
        start = -len(text) % 64 + len(text)
        if group is not None and group != current:
            pages = lambda at: (at + sizes[group] - 1) // 4096 - at // 4096 + 1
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
        size = len(code) - mf.entry_offset
        emitted_size[key] = size
        compiled_placed.append((unit, isa, fn, rep_jcc.get(key, jcc), start, code, mf, relocs))
        if key in placed:
            raise ValueError('%s: %s twice' % (unit, fn.name))
        placed[key] = entry
        by_name.setdefault(fn.name, []).append((unit, entry))
        code_symbols.append((unit, fn, entry, size))
        regions.append((entry, size, [(at - mf.entry_offset, below) for at, below in mf.stack]))
        for offset, rtype, symbol, addend in relocs:
            sites.append((start + offset, rtype, symbol, addend, unit, mf))
    for unit, isa, fn, group, jcc, mf, code, relocs in compiled:
        key = (unit, fn.name)
        rep = icf_canon[key]
        if rep == key:
            continue
        entry = placed[rep]
        size = emitted_size[rep]
        if key in placed:
            raise ValueError('%s: %s twice' % (unit, fn.name))
        placed[key] = entry
        by_name.setdefault(fn.name, []).append((unit, entry))
        code_symbols.append((unit, fn, entry, size))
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
            relocs.append(Reloc(at, rtype, symbol, addend))
        else:
            raise ValueError('%s: %s refers to %s, which is not emitted' % (unit, mf.name, symbol))
    obj.sections = {'.text': Section('.text', 'SHT_PROGBITS', 6, 4096, bytes(text), relocs=relocs), **obj.sections}
    for section in obj.sections.values():
        for r in section.relocs:
            if r.symbol_is_section and r.symbol.startswith('.text.'):
                unit, name = next((u, n) for (u, n) in placed if n == r.symbol[len('.text.'):])
                r.symbol, r.addend = '.text', r.addend + placed[(unit, name)]
    for csec, section in pools.items():
        obj.sections[csec] = section
    obj.sections['.note.GNU-stack'] = Section('.note.GNU-stack', 'SHT_PROGBITS', 0, 1, b'')
    names, func_symbols = {}, []
    for unit, fn, entry, size in code_symbols:
        name = fn.name
        if name in names:
            raise ValueError('duplicate emitted function symbol %s (%s and %s)' % (name, names[name], unit))
        names[name] = unit
        bind = 'STB_GLOBAL' if name in api else 'STB_LOCAL'
        if bind == 'STB_LOCAL' and (not mangle.is_mangled(name) or mangle.demangle(name) is None):
            raise ValueError('unmangled local function symbol %s' % name)
        if bind == 'STB_GLOBAL' and mangle.is_mangled(name):
            raise ValueError('mangled global function symbol %s' % name)
        func_symbols.append(Symbol(name, entry, size, 'STT_FUNC', bind, '.text'))
    for sym in obj.symbols:
        if sym.type == 'STT_OBJECT':
            if sym.bind == 'STB_LOCAL' and (not mangle.is_mangled(sym.name) or mangle.demangle(sym.name) is None):
                raise ValueError('unmangled local data symbol %s' % sym.name)
            if sym.bind == 'STB_GLOBAL' and mangle.is_mangled(sym.name):
                raise ValueError('mangled global data symbol %s' % sym.name)
    data_locals = [x for x in obj.symbols if x.bind == 'STB_LOCAL']
    data_globals = [x for x in obj.symbols if x.bind != 'STB_LOCAL']
    file_symbol = Symbol('libstr', 0, 0, 'STT_FILE', 'STB_LOCAL', 'ABS')
    obj.symbols = ([file_symbol, Symbol('.text', 0, 0, 'STT_SECTION', 'STB_LOCAL', '.text')] + data_locals + pool_symbols
                   + [x for x in func_symbols if x.bind == 'STB_LOCAL'] + data_globals + [x for x in func_symbols if x.bind != 'STB_LOCAL'])
    if abi == 'wasm2o':
        for_wasm2o(obj, regions)
    lint = verify_codegen(compiled_placed, table_slots=table_slots, slot_targets=slot_targets, icf_aliases=icf_canon)
    icf_report = 'icf: folded %d duplicate functions, saved %d bytes of .text' % (icf_folded, icf_saved)
    return (*write_object(obj), {g: tuple(v) for g, v in groups.items()}, lint, icf_report)


def for_wasm2o(obj, regions):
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
    def entry(body):
        body += bytes(-(len(body) + 4) % 8)
        return struct.pack('<I', len(body)) + body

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
