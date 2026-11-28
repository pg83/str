#!/usr/bin/env python3
"""The kernel lab's libraries but ours, each a part the build keeps (build.py's lab_* nodes):
nothing of ours goes into them, so a change of ours rebuilds kbench's own code and the link,
not them. lab.py links them into kbench and strbench and builds itself any it is not given.

    parts.py NAME --deps DIR --out DIR [--musl ROOT]

  freebsd   lib/libc/amd64/string and lib/libc/string, every variant: freebsd.a, its names
            prefixed fbsd_ (on Debian's glibc headers, or with --musl on that musl's: strbench's)
  musl      its string files on its own headers: musl.o, prefixed musl_
  llvm      LLVM libc's string functions for x86-64-v2, -v3 and -v4: llvm-v2.o, ..., prefixed
            llvm_v2_, ...
  island    strbench's glibc: its string functions, IFUNC selectors and cpu-feature init out of
            Debian's libc.a, glibc-raw.o with every name prefixed glibc_, and glibc-shim.c for
            the names they refer to outside it
  kl        dev/lab/kernels/*.c, new kernels (glibc's headers, or --musl's)
  canary    dev/lab/canary/*.c, kernels broken on purpose: validation must reject every one

Each writes DIR/part.json (its objects and what they are) and DIR/logs/. The compiles run
BUILD_JOBS at a time (the build's -j; all cores without it)."""
import argparse
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
PRIMS = ['memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen']
# derived.c's functions in the mix (kl.h's D_*, the same order): every library's own
DERIVED = ['bcmp', 'bcopy', 'bzero', 'mempcpy', 'strncat', 'strlcpy', 'strlcat', 'strpbrk', 'strsep', 'strtok', 'strtok_r', 'memmem', 'strstr']
ISA_FLAGS = {'sse2': ['-march=x86-64'], 'ssse3': ['-march=x86-64', '-mssse3'], 'sse42': ['-march=x86-64-v2'],
             'avx2': ['-march=x86-64-v3'], 'evex': ['-march=x86-64-v4', '-mprefer-vector-width=256'],
             'evex512': ['-march=x86-64-v4', '-mprefer-vector-width=512']}
LLVM_LEVELS = {'v2': ['F_SSE42'], 'v3': ['F_AVX2'], 'v4': ['F_AVX512']}
FREEBSD_UNITS = ['amd64/string/' + n for n in ('memcpy.S', 'memmove.S', 'memset.S', 'memcmp.S', 'strlen.S', 'strcmp.S', 'stpcpy.S', 'strcat.S',
                                               'strcpy.c', 'strspn.S', 'strcspn.S', 'strchrnul.S', 'memchr.S', 'bcmp.S', 'bcopy.c', 'bzero.c',
                                               'strlcat.c', 'strlcpy.S', 'strncat.c', 'strnlen.c', 'strpbrk.c', 'strsep.c', 'memccpy.S')]
FREEBSD_UNITS += ['string/' + n for n in ('memmem.c', 'mempcpy.c', 'strstr.c', 'strtok.c', 'strchr.c')]
FREEBSD_SYMBOLS = ['memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcmp', 'stpcpy', '__stpcpy', 'strcat', 'strcpy', 'strspn', 'strcspn',
                   '__strcspn', 'strchrnul', '__strchrnul', 'memchr', '__memchr', 'bcmp', 'bcopy', 'bzero', 'strlcat', 'strlcpy', '__strlcpy',
                   'strncat', 'strnlen', 'strpbrk', 'strsep', 'memccpy', '__memccpy', 'memmem', 'mempcpy', 'strstr', 'strtok', 'strtok_r',
                   '__strtok_r', 'strchr']
MUSL_UNITS = ['src/string/' + n for n in ('memcmp.c', 'strlen.c', 'strcpy.c', 'stpcpy.c', 'strcat.c', 'strcmp.c', 'strspn.c', 'strcspn.c',
                                          'strchrnul.c', 'memchr.c', 'x86_64/memcpy.s', 'x86_64/memmove.s', 'x86_64/memset.s',
                                          'bcmp.c', 'bcopy.c', 'bzero.c', 'mempcpy.c', 'strnlen.c', 'strncat.c', 'strlcpy.c', 'strlcat.c',
                                          'strpbrk.c', 'strsep.c', 'strtok.c', 'strtok_r.c', 'memmem.c', 'strstr.c', 'strchr.c')]
# LLVM libc's sources: the primitives and the derived functions, bcmp, bcopy and bzero under strings/
LLVM_SOURCES = [('string', f) for f in PRIMS] + [('strings' if d in ('bcmp', 'bcopy', 'bzero') else 'string', d) for d in DERIVED]
BASE = ['clang', '--no-default-config', '-O3', '-fno-builtin', '-fno-lto', '-fno-stack-protector', '-fno-pic', '-fno-pie']
# strbench's glibc: the objects of libc.a that define its string functions (every
# variant, the IFUNC selectors, what they call) by name, plus libc-start.o, whose
# init_cpu_features (static, inlined there for static binaries) reads cpuid into
# _dl_x86_cpu_features and sets the thresholds the variants read (__x86_rep_movsb_threshold
# and the rest), and dl-tunables.o, whose defaults init_cpu_features asks for.
ISLAND_MEMBERS = re.compile(r'^(mem|str|stp|bcopy|bzero|bcmp|varshift|wmem|rawmem|wcs)|^(libc-start|dl-tunables)\.o$')
ISLAND_INIT = 'init_cpu_features.constprop.0'
ISLAND_STORAGE = {'_dl_x86_cpu_features': 4096}  # what init_cpu_features fills (528 bytes in 2.44); other storage 64 bytes
ISLAND_KEEP = ('_GLOBAL_OFFSET_TABLE_',)          # the linker's own: not prefixed


def run(cmd, logs, name):
    r = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (logs / (name + '.log')).write_text(' '.join(str(x) for x in cmd) + '\n' + r.stdout)
    if r.returncode:
        raise SystemExit('lab: %s failed:\n%s' % (name, r.stdout[-4000:]))
    return r.stdout


def run_all(chains, logs):
    """Each chain's commands [(cmd, name), ...] in their order, the chains at once, BUILD_JOBS at a time."""
    def one(chain):
        for cmd, name in chain:
            run(cmd, logs, name)

    with ThreadPoolExecutor(max(1, int(os.environ.get('BUILD_JOBS') or os.cpu_count() or 1))) as pool:
        for f in [pool.submit(one, c) for c in chains]:
            f.result()


def nm(path, *flags):
    out = subprocess.run(['llvm-nm', *flags, str(path)], capture_output=True, text=True, check=True).stdout
    return [f[2] for f in (line.split() for line in out.splitlines()) if len(f) == 3]


def glibc_variant(sym):
    """(primitive, its variant's suffix) when sym is one of glibc's variants of a primitive"""
    m = re.match(r'^__(%s)_(.+)$' % '|'.join(PRIMS), sym)
    if m and not re.search(r'chk|explicit', m.group(2)):  # _rtm too: glibc runs them where the CPU has RTM
        return m.group(1), m.group(2)
    return None


def isolate(objects, prefix, logs, out):
    """Link objects into one relocatable out, prefix every symbol: their calls to each other
    resolve to the prefixed names; nothing may stay undefined."""
    combined = out.with_name(out.stem + '-combined.o')
    run(['clang', '--no-default-config', '-fuse-ld=lld', '-nostdlib', '-no-pie', '-Wl,-r', *objects, '-o', combined], logs, out.stem + '-link')
    run(['llvm-objcopy', '--prefix-symbols=' + prefix, combined, out], logs, out.stem + '-prefix')
    combined.unlink()
    undefined = nm(out, '--undefined-only')
    defined = set(nm(out, '--defined-only'))
    missing = [u for u in undefined if u not in defined]
    assert not missing, '%s needs %s' % (out.name, missing)
    return out


def builtin_headers():
    """clang's own headers (stddef.h, immintrin.h): the resource directory, or share/include
    of the toolchain, where ix keeps them (its clang has no default search path)"""
    resource = subprocess.run(['clang', '-print-resource-dir'], capture_output=True, text=True, check=True).stdout.strip()
    clang_bin = Path(shutil.which('clang')).resolve().parent
    headers = next(d for d in (Path(resource) / 'include', clang_bin.parent / 'share/include') if (d / 'immintrin.h').exists())
    return ['-nostdinc', '-isystem', str(headers)]


def sysroot(deps, into):
    """Debian's glibc and gcc runtime under into: headers, startup objects, libc.a, libgcc.
    Returns (glibc's lib directory, gcc's)."""
    for deb in ('libc6-dev.deb', 'libgcc-dev.deb'):
        members = subprocess.run(['llvm-ar', 't', str(deps / deb)], capture_output=True, text=True, check=True).stdout.split()
        data, = [m for m in members if m.startswith('data.tar')]
        blob = subprocess.run(['llvm-ar', 'p', str(deps / deb), data], capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(into, filter='data')
    return into / 'usr/lib/x86_64-linux-gnu', next((into / 'usr/lib/gcc/x86_64-linux-gnu').iterdir())


def c_includes(builtin, root, musl):
    """The C library the lab's own code is compiled for: glibc's headers, or strbench's musl's"""
    if musl is not None:
        return [*builtin, '-isystem', str(Path(musl).resolve() / 'include')]
    return [*builtin, '-isystem', str(root / 'usr/include'), '-isystem', str(root / 'usr/include/x86_64-linux-gnu')]


def musl_tree(deps, into, logs):
    """musl's sources under into, with the alltypes.h its build makes: (the tree, its flags)"""
    with tarfile.open(deps / 'musl.tar.gz') as tar:
        tar.extractall(into, filter='data')
    msrc = into / 'musl-1.2.5'
    (msrc / 'obj/include/bits').mkdir(parents=True)
    alltypes = run(['sed', '-f', msrc / 'tools/mkalltypes.sed', msrc / 'arch/x86_64/bits/alltypes.h.in', msrc / 'include/alltypes.h.in'], logs, 'musl-alltypes')
    (msrc / 'obj/include/bits/alltypes.h').write_text(alltypes)
    return msrc


def build_freebsd(deps, out, tmp, logs, musl):
    builtin = builtin_headers()
    cinc = c_includes(builtin, tmp / 'sysroot', musl)
    if musl is None:
        sysroot(deps, tmp / 'sysroot')
    fsrc = tmp / 'freebsd'
    with tarfile.open(deps / 'freebsd.tar') as tar:
        tar.extractall(fsrc, filter='data')
    chains, fobjs = [], []
    for unit in FREEBSD_UNITS:
        name = Path(unit).name
        obj = tmp / ('fbsd-' + name + '.o')
        variant = ['-DBENCH_VARIANT=x86_64_v2'] if name in ('strspn.S', 'strcspn.S') else []
        # __weak_reference: FreeBSD's cdefs' weak alias (strtok.c, strchr.c); the plain names are enough here.
        # The C wrappers (bcopy.c, strncat.c, ...) #undef their own name against _FORTIFY_SOURCE, which undoes
        # the rename: the object's symbols get it again.
        chains.append([([*BASE, '-march=x86-64', *cinc, '-I', HERE / 'freebsd', *(['-I', HERE / 'freebsd-musl'] if musl is not None else []),
                         *['-D%s=fbsd_%s' % (s, s) for s in FREEBSD_SYMBOLS], *variant, '-D__weak_reference(sym,alias)=', '-c', fsrc / 'lib/libc' / unit,
                         '-o', obj], 'fbsd-' + name),
                       (['llvm-objcopy', *['--redefine-sym=%s=fbsd_%s' % (s, s) for s in FREEBSD_SYMBOLS], obj], 'fbsd-rename-' + name)])
        fobjs.append(obj)
    run_all(chains, logs)
    run(['llvm-ar', 'rcs', out / 'freebsd.a', *fobjs], logs, 'fbsd-ar')
    return {'inputs': [['freebsd.a', 'freebsd']]}


def build_musl(deps, out, tmp, logs, musl):
    builtin = builtin_headers()
    msrc = musl_tree(deps, tmp, logs)
    minc = [*builtin, '-std=c99', '-ffreestanding', '-D_XOPEN_SOURCE=700', *['-I' + str(msrc / d) for d in ('arch/x86_64', 'arch/generic', 'obj/src/internal',
            'src/include', 'src/internal', 'obj/include', 'include')]]
    chains, objs = [], []
    for unit in MUSL_UNITS:
        obj = tmp / ('musl-' + unit.replace('/', '-') + '.o')
        chains.append([([*BASE, '-march=x86-64', *minc, '-c', msrc / unit, '-o', obj], 'musl-' + Path(unit).name)])
        objs.append(obj)
    run_all(chains, logs)
    isolate(objs, 'musl_', logs, out / 'musl.o')
    return {'inputs': [['musl.o', 'musl']]}


def build_llvm(deps, out, tmp, logs, musl):
    builtin = builtin_headers()
    msrc = musl_tree(deps, tmp, logs)   # the C library's headers LLVM libc's sources take
    lsrc = tmp / 'llvm'
    with tarfile.open(deps / 'llvm-libc.tar') as tar:
        tar.extractall(lsrc, filter='data')
    config = json.loads((lsrc / 'libc/config/config.json').read_text())
    platform = json.loads((lsrc / 'libc/config/linux/config.json').read_text())
    sconf = {k: v['value'] for k, v in config['string'].items()}
    sconf.update({k: v['value'] for k, v in platform['string'].items()})
    lflags = ['clang++', '--no-default-config', '-O3', '-std=c++17', '-fno-builtin', '-fno-lto', '-fno-exceptions', '-fno-rtti',
              '-fno-lax-vector-conversions', '-fno-unwind-tables', '-fno-asynchronous-unwind-tables', '-fno-stack-protector', '-fno-pic', '-fno-pie',
              '-nostdinc++', *builtin, *['-isystem' + str(msrc / d) for d in ('arch/x86_64', 'arch/generic', 'obj/include', 'include')],
              '-I', str(lsrc / 'libc'), '-DLIBC_NAMESPACE=llvm_libc_lab', '-DLIBC_COPT_PUBLIC_PACKAGING',
              '-DLIBC_COPT_STRING_LENGTH_IMPL=' + sconf['LIBC_CONF_STRING_LENGTH_IMPL'],
              '-DLIBC_COPT_FIND_FIRST_CHARACTER_IMPL=' + sconf['LIBC_CONF_FIND_FIRST_CHARACTER_IMPL']]
    for flag in ('MEMCPY_X86_USE_NTA_STORES', 'MEMSET_X86_USE_SOFTWARE_PREFETCHING', 'USE_MEM_BUILTINS'):
        if sconf['LIBC_CONF_' + flag]:
            lflags.append('-DLIBC_COPT_' + flag)
    chains, objs = [], {level: [] for level in LLVM_LEVELS}
    for level in LLVM_LEVELS:
        for d, f in LLVM_SOURCES:
            obj = tmp / ('llvm-%s-%s.o' % (level, f))
            chains.append([([*lflags, '-march=x86-64-' + level, '-c', lsrc / 'libc/src' / d / (f + '.cpp'), '-o', obj], 'llvm-%s-%s' % (level, f))])
            objs[level].append(obj)
    run_all(chains, logs)
    for level in LLVM_LEVELS:
        isolate(objs[level], 'llvm_%s_' % level, logs, out / ('llvm-%s.o' % level))
    return {'inputs': [['llvm-%s.o' % level, 'llvm'] for level in LLVM_LEVELS]}


def build_island(deps, out, tmp, logs, musl):
    """glibc's string functions as one object, every name prefixed glibc_, and its stubs. The
    names they refer to that the chosen objects lack are code that never runs here
    (__libc_start_main's, the _chk variants' failure, the tunables' parser) or storage
    init_cpu_features writes: a stub each, code that reports and aborts if it is ever called,
    or zeroed storage for anything not called."""
    glibc, _ = sysroot(deps, tmp / 'sysroot')
    libc_a = glibc / 'libc.a'
    d = tmp / 'glibc-objs'
    d.mkdir()
    run(['llvm-ar', 'x', '--output', d, libc_a], logs, 'island-ar')
    members = sorted(p.name for p in d.iterdir())
    # one nm of the archive for each listing (one a member, 4474 of them, took 17 of strbench's 31 s)
    owner, undefined = {}, {m: set() for m in members}
    listing = {m: [] for m in members}
    for flags, into in ((['--defined-only', '-g'], listing), (['--undefined-only'], None)):
        out_ = subprocess.run(['llvm-nm', '-A', *flags, str(libc_a)], capture_output=True, text=True, check=True).stdout
        for line in out_.splitlines():
            head, _, rest = line.partition(': ')
            member = head.rpartition(':')[2]
            f = rest.split()
            if into is not None and len(f) == 3:
                into[member].append(f[2])
            elif into is None and f:
                undefined[member].add(f[-1])
    for m in members:
        for sym in listing[m]:
            owner.setdefault(sym, m)
    roots = {m for sym, m in owner.items() if glibc_variant(sym) or sym in PRIMS or sym in DERIVED}
    roots |= {'libc-start.o', 'dl-tunables.o'}
    chosen, todo, stubs = set(roots), sorted(roots), set()
    while todo:
        for sym in sorted(undefined[todo.pop()]):
            o = owner.get(sym)
            if sym in ISLAND_KEEP or o in chosen:
                continue
            if o is None or not ISLAND_MEMBERS.match(o):
                stubs.add(sym)
                continue
            chosen.add(o)
            todo.append(o)
    raw = out / 'glibc-raw.o'
    run(['clang', '--no-default-config', '-fuse-ld=lld', '-nostdlib', '-no-pie', '-Wl,-r', *[d / m for m in sorted(chosen)], '-o', raw], logs, 'island-link')
    # the stubs that are called (a call or a jump to them) are code, the rest storage
    relocs = subprocess.run(['llvm-objdump', '-r', str(raw)], capture_output=True, text=True, check=True).stdout
    called = {m.group(1) for m in re.finditer(r'R_X86_64_PLT32\s+([^\s+-]+)', relocs)}
    shim = ['/* generated by dev/lab/parts.py: what glibc\'s string functions refer to outside the island */',
            'void kl_island_stub(const char *name) __attribute__((noreturn));']
    for sym in sorted(stubs):
        if sym in called:
            shim.append('__attribute__((used)) void glibc_%s(void) { kl_island_stub("%s"); }' % (sym, sym))
        else:
            shim.append('__attribute__((used, aligned(64))) char glibc_%s[%d];' % (sym, ISLAND_STORAGE.get(sym, 64)))
    (out / 'glibc-shim.c').write_text('\n'.join(shim) + '\n')
    run(['llvm-objcopy', '--globalize-symbol=' + ISLAND_INIT, raw], logs, 'island-init')
    run(['llvm-objcopy', '--prefix-symbols=glibc_', raw], logs, 'island-prefix')
    run(['llvm-objcopy', *['--redefine-sym=glibc_%s=%s' % (s, s) for s in ISLAND_KEEP], raw], logs, 'island-keep')
    if 'glibc_' + ISLAND_INIT not in nm(raw, '--defined-only', '-g'):
        raise SystemExit('lab: libc.a has no %s in libc-start.o: the island needs another way to set up glibc' % ISLAND_INIT)
    print('glibc island: %d of %d objects of libc.a, %d names outside it stubbed (%d of them code)' % (
        len(chosen), len(members), len(stubs), len(stubs & called)))
    return {'object': 'glibc-raw.o', 'shim': 'glibc-shim.c', 'stubs': sorted(stubs)}


def build_kernels(sources, deps, out, tmp, logs, musl):
    """The lab's own kernels, each file of one ISA (its name's first word)"""
    builtin = builtin_headers()
    if musl is None:
        sysroot(deps, tmp / 'sysroot')
    cinc = c_includes(builtin, tmp / 'sysroot', musl)
    chains, kernels = [], []
    for src in sources:
        isa = src.name.split('_')[0]
        assert isa in ISA_FLAGS, '%s: the file name starts with the ISA (%s)' % (src.name, ', '.join(ISA_FLAGS))
        obj = out / ('kl-' + src.stem + '.o')
        chains.append([([*BASE, *ISA_FLAGS[isa], *cinc, '-I', ROOT, '-Wall', '-Wextra', '-c', src, '-o', obj], 'kl-' + src.stem)])
        kernels.append([obj.name, isa])
    run_all(chains, logs)
    return {'kernels': kernels}


PARTS = {'freebsd': build_freebsd, 'musl': build_musl, 'llvm': build_llvm, 'island': build_island,
         'kl': lambda *a: build_kernels(sorted((HERE / 'kernels').glob('*.c')), *a),
         'canary': lambda *a: build_kernels(sorted((HERE / 'canary').glob('*.c')), *a)}


def build(name, deps, out, musl=None, sources=None):
    """Part name into out (emptied first): its objects, part.json, logs/. sources: the kernels' own
    list for kl (lab.py --only). Returns part.json's content."""
    shutil.rmtree(out, ignore_errors=True)
    logs = out / 'logs'
    logs.mkdir(parents=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get('TMPDIR')) as t:
        args = (Path(deps).resolve(), out.resolve(), Path(t), logs, musl)
        part = build_kernels(sources, *args) if sources is not None else PARTS[name](*args)
    (out / 'part.json').write_text(json.dumps(part, indent=1) + '\n')
    return part


def load(directory):
    """A part as build left it: part.json's content with its files' paths made whole"""
    d = Path(directory).resolve()
    part = json.loads((d / 'part.json').read_text())
    for key in ('inputs', 'kernels'):
        if key in part:
            part[key] = [[str(d / f), what] for f, what in part[key]]
    for key in ('object', 'shim'):
        if key in part:
            part[key] = str(d / part[key])
    return part


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('name', choices=sorted(PARTS))
    ap.add_argument('--deps', required=True, type=Path)
    ap.add_argument('--out', required=True, type=Path)
    ap.add_argument('--musl', type=Path, help="compile on this musl's headers (dev/musl.py's root): strbench's freebsd and kl")
    args = ap.parse_args()
    build(args.name, args.deps, args.out, args.musl)


if __name__ == '__main__':
    sys.exit(main())
