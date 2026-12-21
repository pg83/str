#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE.parent))
from lab import lab as lab_mod
from opt import mangle


def find_host_tool(names):
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    raise SystemExit('none of %s found in PATH' % ', '.join(names))


def find_host_cc():
    env_cc = os.environ.get('CC', '').strip()
    if env_cc:
        return env_cc
    return find_host_tool(('cc', 'clang', 'gcc'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--libstr', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--sysroot', default='')
    ap.add_argument('--host', action='store_true', help='link native oracle with the host C compiler and libc')
    ap.add_argument('--link-elf', action='store_true', help='link standalone libstr.elf for symbolic machine-code proofs')
    args = ap.parse_args()
    out_path = Path(args.out).resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if args.link_elf:
        lld = lab_mod.clang_tool('ld.lld')
        subprocess.run([lld, '--whole-archive', args.libstr, '--no-whole-archive', '-e', 'str_dispatch', '-o', str(out_path)], check=True)
        return
    if args.host:
        nm = find_host_tool(('llvm-nm', 'nm'))
        objcopy = find_host_tool(('llvm-objcopy', 'objcopy'))
        cc = find_host_cc()
    else:
        nm = lab_mod.clang_tool('llvm-nm')
        objcopy = lab_mod.clang_tool('llvm-objcopy')
        clang = lab_mod.clang()
        sysroot = lab_mod.resolve_sysroot(args.sysroot)
        extra_hdr = lab_mod.extra_linux_headers(sysroot)
        inc_flags = ['-isystem', lab_mod.clang_includes(), '-isystem', sysroot / 'usr/include']
        if extra_hdr is not None:
            inc_flags += ['-isystem', extra_hdr]
    out = subprocess.run([nm, '--defined-only', args.libstr], capture_output=True, text=True, check=True).stdout
    names = sorted({f[2] for f in (line.split() for line in out.splitlines()) if len(f) == 3 and f[1] in 'Tt'})
    table = ['#include <stddef.h>', 'struct oracle_fn { const char *name; void *fn; };']
    table += ['extern char f%d[] __asm__("%s");' % (i, n) for i, n in enumerate(names)]
    entries = []
    seen = set()
    for i, n in enumerate(names):
        entries.append('    {"%s", f%d},' % (n, i))
        seen.add(n)
    for i, n in enumerate(names):
        lname = mangle.logical_name(n)
        if lname and lname not in seen:
            entries.append('    {"%s", f%d},' % (lname, i))
            seen.add(lname)
    table += ['const struct oracle_fn oracle_fns[] = {'] + entries + ['    {0, 0},', '};']
    with tempfile.TemporaryDirectory(dir=out_path.parent) as d:
        gen = Path(d) / 'table.c'
        gen.write_text('\n'.join(table) + '\n')
        (Path(d) / 'globalize').write_text(''.join(n + '\n' for n in names))
        lib = Path(d) / 'libstr.a'
        subprocess.run([objcopy, '--globalize-symbols=' + str(Path(d) / 'globalize'), args.libstr, lib], check=True)
        if args.host:
            cmd = [cc, '-O1', '-std=gnu11', '-fno-builtin', '-fno-stack-protector',
                   str(HERE / 'oracle.c'), str(gen), str(lib), '-o', str(out_path)]
        else:
            cmd = [str(clang), '-O1', '-std=gnu11', '-fno-builtin', '-fno-stack-protector', '-nostdinc',
                   *[str(x) for x in inc_flags], '-static', '-nostdlib', '-fuse-ld=lld',
                   str(sysroot / 'usr/lib/crt1.o'), str(sysroot / 'usr/lib/crti.o'),
                   str(HERE / 'oracle.c'), str(gen), str(ROOT / 'dev/lab/stubs.c'), str(lib),
                   str(sysroot / 'usr/lib/libc.a'), str(sysroot / 'usr/lib/crtn.o'), '-o', str(out_path)]
        subprocess.run(cmd, check=True)


if __name__ == '__main__':
    main()
