#!/usr/bin/env python3
"""Check proof symbols and contract dependencies against the linked library."""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import machine
import node
import prove
import targets


def check_dependencies(label, actual, supplied, indirect=False):
    if missing := actual - supplied:
        raise ValueError(f'{label}: missing dependencies {sorted(missing)}')
    # Size-class loops are selected at runtime. All direct contracts,
    # including calls to padded copies, must be visible in the ELF.
    if not indirect and (unused := supplied - actual):
        raise ValueError(f'{label}: unused dependencies {sorted(unused)}')


def check(img):
    for _, func, spec, _ in targets.SMOKE:
        if func not in img.sizes or spec not in prove.SPECS:
            raise ValueError(f'unknown smoke target {spec}:{func}')
    # Size-class arrays are filled at runtime and have no corresponding scalar in str_bundle.
    fields = {name for name, _, _ in node.records()['str_bundle'].fields}
    for slot in sorted(targets.FUNCS.keys() & fields):
        actual = list(node.slot_implementations(img, slot))
        expected = [targets.FUNCS[slot][c] for c in targets.CONFIGS]
        if actual != expected:
            raise ValueError(f'{slot}: expected {expected}, found {actual}')

    count = 0
    for spec in targets.order():
        for config, func in targets.FUNCS[spec].items():
            if func not in img.sizes:
                raise ValueError(f'{spec}/{config}: missing symbol {func}')
            called = prove.contract_callees(spec, img, img.symbols[func])
            supplied = {targets.FUNCS[d][config] for d in targets.deps(spec, config)}
            supplied_by_addr = {}
            for s in supplied:
                if s in img.symbols:
                    supplied_by_addr.setdefault(img.symbols[s], s)
            actual = {supplied_by_addr.get(addr, img.names[addr]) for addr in called}
            indirect = bool(getattr(prove.SPECS[spec], 'table_slots', ()))
            check_dependencies(f'{spec}/{config}', actual, supplied, indirect)
            count += 1
    size_class_syms = set()
    for name, func, spec in targets.SIZE_CLASS:
        if func not in img.sizes or spec not in prove.SPECS:
            raise ValueError(f'unknown size-class target {spec}:{func}')
        if func in size_class_syms:
            raise ValueError(f'duplicate size-class target {func}')
        size_class_syms.add(func)
    prefixes = tuple(f + '_' for f in prove.TABLE_FAMILIES)
    elf_size_class = {
        sym for sym in img.sizes
        if sym.removeprefix('jcc.').startswith(prefixes) and not sym.endswith('_hybrid')
    }
    if missing_sc := elf_size_class - size_class_syms:
        raise ValueError(f'untracked size-class kernels: {sorted(missing_sc)}')

    sub_by_name = {name: (func, spec) for name, func, spec, _ in targets.SUBSTRING}
    for name, func, spec, dep_names in targets.SUBSTRING:
        if func not in img.sizes or spec not in prove.SPECS:
            raise ValueError(f'unknown substring target {spec}:{func}')
        called = prove.contract_callees(spec, img, img.symbols[func])
        supplied_addrs = {img.symbols[sub_by_name[d][0]] for d in dep_names}
        if missing_sub := called - supplied_addrs:
            raise ValueError(f'{name}: missing substring deps {[img.names.get(a, hex(a)) for a in missing_sub]}')
        if unused_sub := supplied_addrs - called:
            raise ValueError(f'{name}: unused substring deps {[img.names.get(a, hex(a)) for a in unused_sub]}')

    for spec, func in targets.DERIVED.items():
        supplied = {(f, d) for d in targets.DERIVED_DEPS[spec] for f in targets.FUNCS[d].values()}
        check_dependencies(spec, set(node.derived_requirements(img, spec, func)), supplied)
    return (f'checked {count} targets, {len(targets.SIZE_CLASS)} size-class kernels, '
            f'{len(targets.SUBSTRING)} substring targets, {len(targets.DERIVED)} derived wrappers '
            f'and {len(targets.SMOKE)} smoke cases')


if __name__ == '__main__':
    print(check(machine.Image(sys.argv[1])))
