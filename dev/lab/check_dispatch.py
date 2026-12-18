#!/usr/bin/env python3
"""Compare the compiled dispatch table to the model without calling foreign ISA kernels."""
import argparse
import shutil
import struct
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'dev'))
import elf
import rules
from opt import mangle
from opt.lang import parse_file
from opt.library import Config, slot_target


def check(obj, probe, table, src, model, bundles, picker):
    caches = (
        (14, 17, 21, 19),
        (15, 18, 24, 20),
        (15, 19, 23, 20),
        (16, 20, 24, 21),
        (16, 20, 26, 23),
        (16, 21, 26, 22),
        (16, 21, 28, 25),
        (16, 21, 29, 26),
        (15, 22, 27, 23),
    )
    hosts = [dict(bits=b, l1_log2=l1, l2_log2=l2, l3_log2=l3, l3_share_log2=l3s)
             for b in rules.valid_cpu_bitsets() for l1, l2, l3, l3s in caches]
    facts = b''.join(
        struct.pack('<5I', sum(src.bits[b] for b in h['bits']), h['l1_log2'], h['l2_log2'], h['l3_log2'], h['l3_share_log2'])
        for h in hosts
    )
    data = subprocess.check_output([probe], input=facts)
    symbols = {}
    for s in elf.read(obj).symbols:
        if s.type == 'STT_FUNC':
            symbols[s.name] = s.value
            symbols.setdefault(mangle.logical_name(s.name), s.value)
    text = struct.unpack_from('<Q', data)[0] - symbols['str_memcpy']
    names = {}
    for name, value in symbols.items():
        if not mangle.is_mangled(name):
            names.setdefault(text + value, []).append(name)
    offsets = {name: off for name, _, off in table.fields}
    rows = struct.iter_unpack(f'<I{table.size // 8}Q', data[8:])
    for host, (idx, *words) in zip(hosts, rows, strict=True):
        if idx != int(picker.predict(host)):
            raise ValueError(f'{host}: unexpected bundle index {idx}')
        pred = rules.predict_host(src, model, host)
        config = Config(bundles[idx]['name'], (), pred)
        for slot in src.slots:
            actual_ptr = words[offsets[slot] // 8]
            expected = slot_target(config, slot)
            if expected not in symbols or actual_ptr != text + symbols[expected]:
                actual = names.get(actual_ptr, hex(actual_ptr))
                raise ValueError(f'{host}: {slot} expected {expected}, found {actual}')
        for param in src.params:
            actual = words[offsets[param] // 8]
            exp = pred[param]
            expected = (1 << 64) - 1 if exp == 'SIZE_MAX' else int(exp)
            if actual != expected:
                raise ValueError(f'{host}: {param} expected {expected}, found {actual}')
        regimes = rules.predict_regimes(src, model, host)
        for fam in rules.FAMILIES:
            exp_fns, exp_cuts = regimes[fam]
            fn_base = offsets[fam] // 8
            cut_base = offsets[fam + '_cut'] // 8
            got_ptrs = [words[fn_base + i] for i in range(rules.STR_REGIMES)]
            got_cuts = [words[cut_base + i] for i in range(rules.STR_CUTS)]
            exp_syms = ['jcc.' + rules.objective.strip_jcc(f) if f.endswith('_jcc') else f for f in exp_fns]
            if any(s not in symbols for s in exp_syms) or got_ptrs != [text + symbols[s] for s in exp_syms] or got_cuts != exp_cuts:
                got_fns = [names.get(p, hex(p)) for p in got_ptrs]
                raise ValueError(f'{host}: {fam} expected fns={exp_syms} cuts={exp_cuts}, found fns={got_fns} cuts={got_cuts}')
            _, gen_lo, _ = model['family_meta'][fam]
            for k in range(gen_lo, 64):
                exp_k = slot_target(config, f'{fam}.{k}')
                hi_n = (1 << 64) - 1 if k == 63 else (1 << (k + 1))
                for n in ((1 << k) + 1, hi_n):
                    got_ptr = got_ptrs[0] if n <= got_cuts[0] else (got_ptrs[1] if n <= got_cuts[1] else got_ptrs[2])
                    if exp_k not in symbols or got_ptr != text + symbols[exp_k]:
                        got = names.get(got_ptr, hex(got_ptr))
                        raise ValueError(f'{host}: {fam} at k={k} n={n} expected {exp_k}, got {got}')
    print(f'checked {len(hosts)} CPU and cache combinations (table={table.size}B, exact boundary dispatch across all k)')


def host_headers():
    cc = shutil.which('cc')
    if not cc:
        return False
    test = subprocess.run([cc, '-fsyntax-only', '-x', 'c', '-'], input=b'#include <stdio.h>\n#include <stdint.h>\n',
                          stderr=subprocess.DEVNULL)
    return test.returncode == 0


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--sysroot', help='use the static lab sysroot instead of the host C compiler and libc')
    args = ap.parse_args()
    deps = ['configs']
    if not args.sysroot and not host_headers():
        deps.append('lab_sysroot')
        args.sysroot = ROOT / '.build/lab/sysroot'
    subprocess.run([ROOT / 'build', *deps], cwd=ROOT, check=True)
    src, _, _, model, bundles, picker = rules.decide(ROOT)
    records = parse_file(ROOT / 'common.sk').records
    flags = ['-DSTR_TEST', f'-DBUNDLE_SIZE={records["str_bundle"].size}', f'-DBUNDLE_COUNT={len(bundles)}']
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        archive, probe = out / 'libstr.a', out / 'probe'
        source = Path(__file__).with_suffix('.c')
        subprocess.run([sys.executable, ROOT / 'dev/strcc.py', ROOT, '-D', 'STR_TEST', '-I', ROOT / '.build/configs.sk',
                        '--out', out, '-o', archive], check=True)
        if args.sysroot:
            import lab
            lab.link_static(lab.resolve_sysroot(args.sysroot), probe, source, archive, flags)
        else:
            subprocess.run(['cc', *flags, source, archive, '-o', probe], check=True)
        check(out / 'libstr.o', probe, records['str_table'], src, model, bundles, picker)


if __name__ == '__main__':
    main()
