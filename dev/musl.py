#!/usr/bin/env python3
import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
from pathlib import Path

ENV_DROP = ('CFLAGS', 'CPPFLAGS', 'CXXFLAGS', 'LDFLAGS', 'CTRFLAGS', 'LIBS', 'CROSS_COMPILE', 'CPATH', 'C_INCLUDE_PATH', 'LIBRARY_PATH')


def clean_env():
    env = {k: v for k, v in os.environ.items() if k not in ENV_DROP}
    return env


def capture(cmd):
    r = subprocess.run(cmd, capture_output=True, text=True, env=clean_env())
    return r.stdout.strip() if r.returncode == 0 else ''


def builtin_headers(cc):
    candidates = []
    resource = capture([cc, '-print-resource-dir'])
    if resource:
        candidates.append(Path(resource) / 'include')
    path = shutil.which(cc)
    if path:
        candidates.append(Path(path).resolve().parent.parent / 'share/include')
    gcc = capture([cc, '-print-file-name=include'])
    if gcc and gcc != 'include':
        candidates.append(Path(gcc))
    for d in candidates:
        if (d / 'immintrin.h').exists():
            return d
    raise SystemExit('musl.py: no immintrin.h among the headers of %s (%s)' % (cc, ', '.join(map(str, candidates)) or 'none found'))


def runtime(cc):
    name = capture([cc, '-print-libgcc-file-name'])
    return [name] if name and os.path.isabs(name) and os.path.exists(name) else []


def build(args):
    out = args.out.resolve()
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as tmp:
        with tarfile.open(args.tarball) as tar:
            tar.extractall(tmp, filter='data')
        src, = [p for p in Path(tmp).iterdir() if p.is_dir()]
        env = clean_env()
        env['CC'] = args.cc
        env['CFLAGS'] = '-O2'
        for tool, llvm in (('AR', 'llvm-ar'), ('RANLIB', 'llvm-ranlib')):
            if tool not in env and not shutil.which(tool.lower()) and shutil.which(llvm):
                env[tool] = llvm
        jobs = os.environ.get('BUILD_JOBS', str(os.cpu_count() or 1))
        for cmd in (['sh', './configure', '--prefix=/', '--disable-shared', '--disable-wrapper'],
                    ['make', '-j' + jobs],
                    ['make', 'install', 'DESTDIR=' + str(out)]):
            r = subprocess.run(cmd, cwd=src, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            if r.returncode:
                raise SystemExit('musl.py: %s failed:\n%s' % (' '.join(cmd), r.stdout[-6000:]))
    for f in ('include/stdio.h', 'lib/libc.a', 'lib/crt1.o', 'lib/crti.o', 'lib/crtn.o'):
        if not (out / f).exists():
            raise SystemExit('musl.py: the install has no %s' % f)


def cc(args, rest):
    root = args.root.resolve()
    cmd = [args.cc, '-nostdinc', '-isystem', str(root / 'include'), '-isystem', str(builtin_headers(args.cc)), *rest]
    return subprocess.run(cmd, env=clean_env()).returncode


def is_clang(cc):
    return 'clang' in capture([cc, '--version'])


def link(args, rest):
    root = args.root.resolve() / 'lib'
    flags = [] if is_clang(args.cc) else ['-no-pie']
    if not shutil.which('ld') and shutil.which('ld.lld'):
        flags.append('-fuse-ld=lld')
    cmd = [args.cc, '-static', '-nostdlib', *flags, '-Wl,-z,noexecstack', '-o', str(args.output), str(root / 'crt1.o'), str(root / 'crti.o'),
           *rest, str(root / 'libc.a'), *runtime(args.cc), str(root / 'crtn.o')]
    return subprocess.run(cmd, env=clean_env()).returncode


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter, allow_abbrev=False)
    sub = ap.add_subparsers(dest='what', required=True)
    b = sub.add_parser('build', allow_abbrev=False)
    b.add_argument('--tarball', required=True, type=Path)
    b.add_argument('--cc', required=True)
    b.add_argument('--out', required=True, type=Path)
    for name in ('cc', 'link'):
        p = sub.add_parser(name, allow_abbrev=False)
        p.add_argument('--root', required=True, type=Path)
        p.add_argument('--cc', required=True)
        if name == 'link':
            p.add_argument('-o', dest='output', required=True, type=Path)
    args, rest = ap.parse_known_args()
    if args.what == 'build':
        if rest:
            ap.error('unexpected arguments: %s' % ' '.join(rest))
        build(args)
        return 0
    return cc(args, rest) if args.what == 'cc' else link(args, rest)


if __name__ == '__main__':
    sys.exit(main())
