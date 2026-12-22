#!/usr/bin/env python3
"""Pinned StringZilla v5.3.2 fetcher and static multi-ISA archive builder (libsz.a).

Used only by the lab benchmark harness (not by libstr.a / libstr.so / CI).
"""
import argparse
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

SZ_VERSION = '5.3.2'
SZ_TARBALL = 'stringzilla-%s.tar.gz' % SZ_VERSION
SZ_URL = 'https://github.com/ashvardanian/StringZilla/archive/refs/tags/v%s.tar.gz' % SZ_VERSION
SZ_SHA256 = 'c64f6359015205f6a492fecfbc6f092e5ae45b54ce44998c4a96f9e1e91a88ae'

# Concrete multi-ISA backend symbols exported by sz_shim.c inside libsz.a.
SZ_IMPL_SYMS = (
    'sz_b_copy_serial',
    'sz_b_copy_haswell',
    'sz_b_copy_skylake',
    'sz_b_move_serial',
    'sz_b_move_haswell',
    'sz_b_move_skylake',
    'sz_b_fill_serial',
    'sz_b_fill_haswell',
    'sz_b_fill_skylake',
    'sz_b_order_serial',
    'sz_b_order_skylake',
    'sz_b_find_byte_serial',
    'sz_b_find_byte_westmere',
    'sz_b_find_byte_haswell',
    'sz_b_find_byte_skylake',
)


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        while True:
            chunk = f.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def fetch_tarball(out_path):
    out = Path(out_path).resolve()
    if out.is_file() and sha256_file(out) == SZ_SHA256:
        return out
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name('.%s.%d.tmp' % (out.name, os.getpid()))

    local_env = os.environ.get('STR_SZ_TARBALL')
    if local_env and Path(local_env).is_file() and sha256_file(local_env) == SZ_SHA256:
        shutil.copyfile(local_env, tmp)
        os.replace(tmp, out)
        return out

    errors = []
    for attempt in range(3):
        try:
            req = urllib.request.Request(SZ_URL, headers={'User-Agent': 'str-lab/1.0'})
            with urllib.request.urlopen(req, timeout=60) as resp:
                data = resp.read()
            got = hashlib.sha256(data).hexdigest()
            if got != SZ_SHA256:
                errors.append('%s: sha256 %s != %s' % (SZ_URL, got, SZ_SHA256))
            else:
                tmp.write_bytes(data)
                os.replace(tmp, out)
                return out
        except OSError as exc:
            errors.append('%s: %s' % (SZ_URL, exc))
        time.sleep(2 * (attempt + 1))
    tmp.unlink(missing_ok=True)
    raise SystemExit('cannot fetch %s:\n  %s' % (SZ_TARBALL, '\n  '.join(errors)))


def extract_headers(tarball_path, out_dir):
    out = Path(out_dir).resolve()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)
    prefix = 'StringZilla-%s/include/' % SZ_VERSION
    with tarfile.open(tarball_path, 'r:gz') as tf:
        for m in tf.getmembers():
            if not m.isfile() or not m.name.startswith(prefix):
                continue
            rel = m.name[len(prefix):]
            dst = out / 'include' / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            with tf.extractfile(m) as src, open(dst, 'wb') as f:
                shutil.copyfileobj(src, f)
    if not (out / 'include/stringzilla/stringzilla.h').is_file():
        raise SystemExit('%s: missing include/stringzilla/stringzilla.h after extract' % tarball_path)
    # Work around upstream StringZilla v5.3.2 bug in find/westmere.h:
    # target("sse4.2,bmi,lzcnt") lets Clang emit VEX BMI1 `andn` in the inlined
    # SWAR tail, causing SIGILL on Westmere / Sandy Bridge / Ivy Bridge CPUs.
    wm_find = out / 'include/stringzilla/find/westmere.h'
    txt = wm_find.read_text(encoding='utf-8')
    txt = txt.replace('target("sse4.2,bmi,lzcnt")', 'target("sse4.2")')
    txt = txt.replace('target("sse4.2", "bmi", "lzcnt")', 'target("sse4.2")')
    txt = txt.replace('_tzcnt_u32(', '__builtin_ctz((unsigned)')
    txt = txt.replace('_lzcnt_u32(', '__builtin_clz((unsigned)')
    wm_find.write_text(txt, encoding='utf-8')
    return out


def build_archive(sysroot_dir, sz_dir, out_archive):
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import lab

    sysroot = Path(sysroot_dir).resolve()
    sz_inc = Path(sz_dir).resolve() / 'include'
    out = Path(out_archive).resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    obj = out.with_suffix('.o')

    inc_flags = ['-isystem', lab.clang_includes(), '-isystem', sysroot / 'usr/include']
    extra_hdr = lab.extra_linux_headers(sysroot)
    if extra_hdr is not None:
        inc_flags += ['-isystem', extra_hdr]

    cmd = [
        str(lab.clang()), '-O3', '-std=gnu11', '-march=x86-64',
        '-falign-functions=64',
        '-mllvm', '-x86-align-branch-boundary=32',
        '-mllvm', '-x86-align-branch=fused+jcc+jmp+call+ret+indirect',
        '-fno-builtin', '-fno-stack-protector', '-fno-strict-aliasing',
        '-Wall', '-Wextra', '-Wno-unused-parameter', '-Wno-unused-function',
        '-nostdinc', *inc_flags,
        '-I', str(sz_inc),
        '-DSZ_DYNAMIC_DISPATCH=1',
        '-DSZ_AVOID_LIBC=1',
        '-DSZ_DEBUG=0',
        '-DSZ_USE_WESTMERE=1',
        '-DSZ_USE_HASWELL=1',
        '-DSZ_USE_SKYLAKE=1',
        '-DSZ_USE_ICELAKE=0',
        '-c', str(HERE / 'sz_shim.c'),
        '-o', str(obj),
    ]
    subprocess.run(cmd, check=True)
    if out.exists():
        out.unlink()
    subprocess.run([str(lab.clang_tool('llvm-ar')), 'rcs', str(out), str(obj)], check=True)
    obj.unlink(missing_ok=True)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest='cmd', required=True)
    pf = sub.add_parser('fetch', help='fetch pinned StringZilla tarball')
    pf.add_argument('out', help='output .tar.gz path')
    pe = sub.add_parser('extract', help='extract StringZilla C headers')
    pe.add_argument('tarball', help='input .tar.gz path')
    pe.add_argument('--out', required=True, help='output directory')
    pb = sub.add_parser('build', help='compile sz_shim.c into static multi-ISA libsz.a')
    pb.add_argument('--sysroot', required=True, help='lab sysroot directory')
    pb.add_argument('--sz-dir', required=True, help='extracted StringZilla directory')
    pb.add_argument('--out', required=True, help='output libsz.a path')
    args = ap.parse_args()

    if args.cmd == 'fetch':
        fetch_tarball(args.out)
    elif args.cmd == 'extract':
        extract_headers(args.tarball, args.out)
    elif args.cmd == 'build':
        build_archive(args.sysroot, args.sz_dir, args.out)


if __name__ == '__main__':
    main()
