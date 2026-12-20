#!/usr/bin/env python3
"""Build a standalone PIC/RELRO LD_PRELOAD shared library (.build/libstr.so).

Uses only the compiled libstr.a archive, dev/lab/preload.c (freestanding, no
libc headers needed), and any host x86-64 C compiler/linker (cc, clang, or gcc).
"""
import argparse
import os
import shutil
import struct
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LAB = ROOT / 'dev' / 'lab'

EXPORT_SYMS = (
    'memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp',
    'strspn', 'strcspn', 'memchr', 'strnlen',
    'bcmp', 'bcopy', 'bzero', 'explicit_bzero', 'mempcpy', 'strncat', 'strlcpy', 'strlcat',
    'strpbrk', 'strsep', 'strtok_r', 'strtok', 'memmem', 'strstr',
)
FORTIFY_SYMS = ('__memcpy_chk', '__memmove_chk', '__memset_chk', '__mempcpy_chk')


def find_cc(explicit=''):
    if explicit:
        return explicit
    env_cc = os.environ.get('CC', '').strip()
    if env_cc:
        return env_cc
    for cand in ('cc', 'clang', 'gcc'):
        if shutil.which(cand):
            return cand
    raise SystemExit('no host C compiler found (set CC or install cc/clang/gcc)')


def verify_so(path):
    """Verify ELF64 shared object has no DT_TEXTREL and exports every alias accurately."""
    data = Path(path).read_bytes()
    if data[:4] != b'\x7fELF' or data[4] != 2 or data[5] != 1:
        raise RuntimeError(f'{path}: not a 64-bit little-endian ELF')
    e_shoff = struct.unpack_from('<Q', data, 40)[0]
    e_shentsize, e_shnum, e_shstrndx = struct.unpack_from('<HHH', data, 58)
    sections = []
    for i in range(e_shnum):
        off = e_shoff + i * e_shentsize
        sh = struct.unpack_from('<IIQQQQIIQQ', data, off)
        sections.append(sh)
    shstr_off = sections[e_shstrndx][4]

    def read_cstr(base, idx):
        end = data.index(b'\x00', base + idx)
        return data[base + idx:end].decode('ascii', errors='replace')

    by_name = {read_cstr(shstr_off, sh[0]): sh for sh in sections}

    # Check .dynamic for DT_TEXTREL (tag 22) or DF_TEXTREL (bit 2 in DT_FLAGS tag 30).
    dyn_sec = by_name.get('.dynamic')
    if not dyn_sec:
        raise RuntimeError(f'{path}: missing .dynamic section')
    _, _, _, _, d_off, d_size, _, _, _, d_ent = dyn_sec
    step = d_ent or 16
    for pos in range(d_off, d_off + d_size, step):
        tag, val = struct.unpack_from('<qQ', data, pos)
        if tag == 0:
            break
        if tag == 22 or (tag == 30 and (val & 4)):
            raise RuntimeError(f'{path}: unexpectedly contains TEXTREL')

    # Parse .dynsym + .dynstr.
    dsym = by_name.get('.dynsym')
    dstr = by_name.get('.dynstr')
    if not dsym or not dstr:
        raise RuntimeError(f'{path}: missing .dynsym/.dynstr')
    _, _, _, _, s_off, s_size, _, _, _, s_ent = dsym
    str_off = dstr[4]
    sym_step = s_ent or 24
    funcs = {}
    for pos in range(s_off, s_off + s_size, sym_step):
        st_name, st_info, _st_other, st_shndx, st_value, _st_size = struct.unpack_from('<IBBHQQ', data, pos)
        if (st_info & 0xf) == 2 and st_shndx != 0:  # STT_FUNC and defined
            funcs[read_cstr(str_off, st_name)] = st_value

    for name in EXPORT_SYMS:
        target = 'str_' + name
        if name not in funcs or target not in funcs or funcs[name] != funcs[target]:
            raise RuntimeError(f'{path}: symbol {name} does not alias {target}')
    for name in FORTIFY_SYMS:
        if name not in funcs:
            raise RuntimeError(f'{path}: missing fortify wrapper {name}')


def build_so(archive, out_so, cc=''):
    compiler = find_cc(cc)
    out_so = Path(out_so).resolve()
    out_so.parent.mkdir(parents=True, exist_ok=True)
    ld_flag = ['-fuse-ld=lld'] if (shutil.which('ld.lld') and not shutil.which('ld')) else []
    cmd = [
        compiler, '-O2', '-std=gnu11', '-fPIC', '-fno-builtin', '-fno-stack-protector',
        '-DSTR_FREESTANDING', '-I', str(LAB),
        '-shared', '-nostdlib', *ld_flag,
        '-Wl,-Bsymbolic', '-Wl,-z,relro', '-Wl,-z,now', '-Wl,--allow-shlib-undefined',
        *[f'-Wl,--defsym={name}=str_{name}' for name in EXPORT_SYMS],
        str(LAB / 'preload.c'),
        '-Wl,--whole-archive', str(Path(archive).resolve()), '-Wl,--no-whole-archive',
        '-o', str(out_so),
    ]
    subprocess.run(cmd, check=True)
    verify_so(out_so)
    return out_so


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--archive', required=True, help='path to libstr.a')
    ap.add_argument('--out', required=True, help='output path for libstr.so')
    ap.add_argument('--cc', default='', help='host C compiler (default: $CC, cc, clang, or gcc)')
    args = ap.parse_args()
    build_so(args.archive, args.out, cc=args.cc)
    return 0


if __name__ == '__main__':
    sys.exit(main())
