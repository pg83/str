#!/usr/bin/env python3
"""Build kbench, the kernel lab's binary: ./build lab runs this; and strbench, its portable twin.

    lab.py --deps DIR --libstr libstr.a --work DIR --binary PATH [--canary] [--only GLOBS]
    lab.py --deps DIR --libstr libstr.a --work DIR --binary PATH --musl ROOT    strbench (./build strbench)

One static binary for every host (kernels the host cannot run are skipped at
run time), linked against Debian's static glibc, with:
  glibc     every IFUNC variant of the eleven primitives (libc.a as it is);
  ours      libstr.a as ./build makes it (the post pass's objects);
  freebsd   lib/libc/amd64/string, every variant (scalar, baseline, x86_64_v2);
  musl      its string files (C, x86_64 memcpy/memmove/memset in asm);
  llvm      LLVM libc's string functions, built for x86-64-v2, -v3 and -v4;
  asmlib    Agner Fog's ELF64 archive, its dispatchers and every variant;
  kl        dev/lab/kernels/*.c, new kernels (canary/*.c with --canary);
  base      with --base, the libstr.a of another revision (base.py): an A/B
            of two revisions of ours in one binary, the stand and the rest of
            the layout the same for both.
Every library's symbols get a prefix (fbsd_, musl_, llvm_v3_, asm_, base_), so they
link side by side. kernels-gen.c, the registry kbench reads, is written from
nm of all of it: a symbol is a kernel by the rules in classify().

strbench (--musl, dev/lab/README.md "strbench") is the same binary for
hosts we only hear back from: linked against musl built from its tarball
(dev/musl.py) instead, glibc's variants in it as an island (island(): its
string functions, IFUNC selectors and cpu-feature init out of the same
libc.a, every name prefixed glibc_, resolved at startup by glibc's own
code), without asmlib (GPL, not for a binary given away) and the base
revision; its plan (kbench --auto) the default. Its workload is made in the
binary (workload.c), byte for byte workload.py's.
"""
import argparse
import hashlib
import sys
import io
import json
import re
import shutil
import subprocess
import tarfile
import zipfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
sys.path.insert(0, str(HERE))
from deps import lock as deps_lock  # noqa: E402  the pinned commits, for strbench's notices
PRIMS = ['memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen']
SLOTS = PRIMS + ['copy_large', 'fill_large', 'memcmp_large', 'strlen_tail', 'strcmp_tail', 'strcpy_long', 'copy_huge', 'fill_huge', 'memchr_large', 'strnlen_large']
ISA_FLAGS = {'sse2': ['-march=x86-64'], 'ssse3': ['-march=x86-64', '-mssse3'], 'sse42': ['-march=x86-64-v2'],
             'avx2': ['-march=x86-64-v3'], 'evex': ['-march=x86-64-v4', '-mprefer-vector-width=256'],
             'evex512': ['-march=x86-64-v4', '-mprefer-vector-width=512']}
ISA_NEEDS = {'sse2': [], 'ssse3': ['F_SSSE3'], 'sse42': ['F_SSE42'], 'avx2': ['F_AVX2'], 'evex': ['F_AVX512'], 'evex512': ['F_AVX512'], 'rep': []}
LLVM_LEVELS = {'v2': ['F_SSE42'], 'v3': ['F_AVX2'], 'v4': ['F_AVX512']}
# derived.c's functions in the mix (kl.h's D_*, the same order): every library's own
DERIVED = ['bcmp', 'bcopy', 'bzero', 'mempcpy', 'strncat', 'strlcpy', 'strlcat', 'strpbrk', 'strsep', 'strtok', 'strtok_r', 'memmem', 'strstr']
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


def run(cmd, work, name):
    r = subprocess.run([str(x) for x in cmd], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    (work / (name + '.log')).write_text(' '.join(str(x) for x in cmd) + '\n' + r.stdout)
    if r.returncode:
        raise SystemExit('lab.py: %s failed:\n%s' % (name, r.stdout[-4000:]))
    return r.stdout


def needs_of(variant):
    """Features a variant needs, from the tokens of its name (glibc's and asmlib's conventions)."""
    v = variant.lower()
    out = set()
    if re.search(r'avx512|evex|zmm', v):
        out.add('F_AVX512')
    elif re.search(r'avx2|u256', v):
        out.add('F_AVX2')
    elif 'avx' in v:
        out.add('F_AVX')
    if re.search(r'sse4|sse42|x86_64_v2', v):
        out.add('F_SSE42')
    if 'ssse3' in v:
        out.add('F_SSSE3')
    if 'erms' in v:
        out.add('F_ERMS')
    if 'movbe' in v:
        out.add('F_MOVBE')
    if 'rtm' in v:
        out.add('F_RTM')
    return sorted(out)


def classify(sym, source):
    """(origin, prim, needs) when sym is a kernel; source: which input it comes from."""
    P = '|'.join(PRIMS)
    if source == 'glibc':
        m = re.match(r'^__(%s)_(.+)$' % P, sym)
        if m and not re.search(r'chk|explicit', m.group(2)):  # _rtm too: glibc runs them where the CPU has RTM
            return 'glibc', m.group(1), needs_of(m.group(2))
    elif source == 'asmlib':
        m = re.match(r'^asm_A_(%s)$' % P, sym)
        if m:
            return 'asmlib', m.group(1), []
        m = re.match(r'^asm_(memcpy|memmove|memset|memcmp)(AVX512BW|AVX512F|U256|U|SSE2|SSSE3|AVX2|AVX)$', sym)
        if m:
            return 'asmlib', m.group(1), needs_of(m.group(2))
    elif source == 'freebsd':
        m = re.match(r'^fbsd_(?:__)?(%s)(_baseline|_scalar|_x86_64_v2)?$' % P, sym)
        if m:
            return 'freebsd', m.group(1), needs_of(m.group(2) or '')
    elif source == 'musl':
        m = re.match(r'^musl_(%s)$' % P, sym)
        if m:
            return 'musl', m.group(1), []
    elif source == 'llvm':
        m = re.match(r'^llvm_(v[234])_(%s)$' % P, sym)
        if m:
            return 'llvm', m.group(2), LLVM_LEVELS[m.group(1)]
    return None


def classify_derived(sym, source):
    """(origin, D_ name, needs) when sym is a library's derived function (its plain name:
    FreeBSD's __strlcpy alias, __strtok_r, included)."""
    D = '|'.join(DERIVED)
    patterns = {'freebsd': (r'^fbsd_(?:__)?(%s)$' % D, lambda m: []), 'musl': (r'^musl_(%s)$' % D, lambda m: []),
                'llvm': (r'^llvm_(v[234])_(%s)$' % D, lambda m: LLVM_LEVELS[m.group(1)]), 'ours': (r'^str_(%s)$' % D, lambda m: []),
                'base': (r'^base_str_(%s)$' % D, lambda m: [])}
    if source not in patterns:
        return None
    m = re.match(patterns[source][0], sym)
    if m:
        return source, m.groups()[-1], patterns[source][1](m)
    return None


def slot_of(sym):
    """(slot, needs, spec, name) for one of our implementations: plain names call the kernels
    through str_table, <configuration>.<name> are a configuration's copies of its entries
    (dev/opt/library.py), jcc.<name> the padded twins of the kernels the JCC configurations
    take, as plain as the others, named <name>_jcc here (kbench's through_table looks for
    a JCC configuration's slots by that name)."""
    unit, _, plain = sym.rpartition('.')
    for s in sorted(SLOTS, key=len, reverse=True):
        m = re.match(r'^%s_(sse2|sse42|avx2|evex|evex512|rep)(_zen)?(_jcc)?$' % s, plain)
        if m:
            if unit == 'jcc':
                return s, ISA_NEEDS[m.group(1)], 0, plain + '_jcc'
            return s, ISA_NEEDS[m.group(1)], 1 if unit else 0, sym
    return None


def nm(path, *flags):
    out = subprocess.run(['llvm-nm', *flags, str(path)], capture_output=True, text=True, check=True).stdout
    return [f[2] for f in (line.split() for line in out.splitlines()) if len(f) == 3]


def isolate(objects, prefix, work, name):
    """Link objects into one relocatable, prefix every symbol: their calls to each other
    resolve to the prefixed names; nothing may stay undefined."""
    combined = work / (name + '-combined.o')
    run(['clang', '--no-default-config', '-fuse-ld=lld', '-nostdlib', '-no-pie', '-Wl,-r', *objects, '-o', combined], work, name + '-link')
    out = work / (name + '.o')
    run(['llvm-objcopy', '--prefix-symbols=' + prefix, combined, out], work, name + '-prefix')
    undefined = nm(out, '--undefined-only')
    defined = set(nm(out, '--defined-only'))
    missing = [u for u in undefined if u not in defined]
    assert not missing, '%s needs %s' % (name, missing)
    return out


# strbench's glibc: the objects of libc.a that define its string functions (every
# variant, the IFUNC selectors, what they call) by name, plus libc-start.o, whose
# init_cpu_features (static, inlined there for static binaries) reads cpuid into
# _dl_x86_cpu_features and sets the thresholds the variants read (__x86_rep_movsb_threshold
# and the rest), and dl-tunables.o, whose defaults init_cpu_features asks for.
ISLAND_MEMBERS = re.compile(r'^(mem|str|stp|bcopy|bzero|bcmp|varshift|wmem|rawmem|wcs)|^(libc-start|dl-tunables)\.o$')
ISLAND_INIT = 'init_cpu_features.constprop.0'
ISLAND_STORAGE = {'_dl_x86_cpu_features': 4096}  # what init_cpu_features fills (528 bytes in 2.44); other storage 64 bytes
ISLAND_KEEP = ('_GLOBAL_OFFSET_TABLE_',)          # the linker's own: not prefixed


def island(libc_a, work):
    """glibc's string functions as one object, every name prefixed glibc_: (object, its
    stubs). The names they refer to that the chosen objects lack are code that never
    runs here (__libc_start_main's, the _chk variants' failure, the tunables' parser)
    or storage init_cpu_features writes: a stub each, code that reports and aborts if
    it is ever called, or zeroed storage for anything not called."""
    d = work / 'glibc-objs'
    d.mkdir()
    run(['llvm-ar', 'x', '--output', d, libc_a], work, 'island-ar')
    members = sorted(p.name for p in d.iterdir())
    owner, undefined = {}, {}
    for m in members:
        for sym in nm(d / m, '--defined-only', '-g'):
            owner.setdefault(sym, m)
        out = subprocess.run(['llvm-nm', '--undefined-only', str(d / m)], capture_output=True, text=True, check=True).stdout
        undefined[m] = {line.split()[-1] for line in out.splitlines() if line.strip()}
    roots = {m for sym, m in owner.items() if classify(sym, 'glibc') or sym in PRIMS or sym in DERIVED}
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
    raw = work / 'glibc-raw.o'
    run(['clang', '--no-default-config', '-fuse-ld=lld', '-nostdlib', '-no-pie', '-Wl,-r', *[d / m for m in sorted(chosen)], '-o', raw], work, 'island-link')
    # the stubs that are called (a call or a jump to them) are code, the rest storage
    relocs = subprocess.run(['llvm-objdump', '-r', str(raw)], capture_output=True, text=True, check=True).stdout
    called = {m.group(1) for m in re.finditer(r'R_X86_64_PLT32\s+([^\s+-]+)', relocs)}
    shim = ['/* generated by dev/lab/lab.py: what glibc\'s string functions refer to outside the island */',
            'void kl_island_stub(const char *name) __attribute__((noreturn));']
    for sym in sorted(stubs):
        if sym in called:
            shim.append('__attribute__((used)) void glibc_%s(void) { kl_island_stub("%s"); }' % (sym, sym))
        else:
            shim.append('__attribute__((used, aligned(64))) char glibc_%s[%d];' % (sym, ISLAND_STORAGE.get(sym, 64)))
    (work / 'glibc-shim.c').write_text('\n'.join(shim) + '\n')
    run(['llvm-objcopy', '--globalize-symbol=' + ISLAND_INIT, raw], work, 'island-init')
    run(['llvm-objcopy', '--prefix-symbols=glibc_', raw], work, 'island-prefix')
    run(['llvm-objcopy', *['--redefine-sym=glibc_%s=%s' % (s, s) for s in ISLAND_KEEP], raw], work, 'island-keep')
    if 'glibc_' + ISLAND_INIT not in nm(raw, '--defined-only', '-g'):
        raise SystemExit('lab.py: libc.a has no %s in libc-start.o: the island needs another way to set up glibc' % ISLAND_INIT)
    print('glibc island: %d of %d objects of libc.a, %d names outside it stubbed (%d of them code)' % (
        len(chosen), len(members), len(stubs), len(stubs & called)))
    return raw, sorted(stubs)


GLIBC_FACTS = ('__x86_data_cache_size', '__x86_shared_cache_size', '__x86_shared_non_temporal_threshold', '__x86_memset_non_temporal_threshold',
               '__x86_rep_movsb_threshold', '__x86_rep_stosb_threshold', '__x86_rep_movsb_stop_threshold')


def glibc_gen(portable, stubs):
    """kernels-gen.c's part for glibc: its entries (the C library's own in the lab, the
    island's in strbench), its setup, the sizes and thresholds it chose."""
    p = 'glibc_' if portable else ''
    out = ['extern char kl_g%d[] __asm__("%s%s");' % (i, p, f) for i, f in enumerate(PRIMS + DERIVED)]
    out.append('void *const kl_glibc_entries[%d] = {%s};' % (len(PRIMS + DERIVED), ', '.join('kl_g%d' % i for i in range(len(PRIMS + DERIVED)))))
    out += ['extern long kl_x%d __asm__("%s%s");' % (i, p, f) for i, f in enumerate(GLIBC_FACTS)]
    out.append('int kl_glibc_facts(char *out, size_t cap) {')
    out.append('    return snprintf(out, cap, "%s"%s);' % (', '.join('\\"%s\\": %%ld' % f[len('__x86_'):] for f in GLIBC_FACTS),
                                                           ''.join(', kl_x%d' % i for i in range(len(GLIBC_FACTS)))))
    out.append('}')
    if not portable:
        return out + ['void kl_glibc_init(void) {', '}']
    # strbench: glibc's own init_cpu_features (cpuid into _dl_x86_cpu_features, the
    # thresholds), then the IRELATIVE relocations musl's startup leaves alone, applied as
    # glibc's static startup does (apply_irel): each slot gets what its selector returns
    return out + ['void kl_island_stub(const char *name) {', '    fprintf(stderr, "kbench: glibc called %s, outside its island\\n", name);', '    abort();', '}',
                  'typedef struct { uint64_t offset, info; int64_t addend; } KlRela;',
                  'extern const KlRela __rela_iplt_start[] __attribute__((weak)), __rela_iplt_end[] __attribute__((weak));',
                  'extern void kl_glibc_init_cpu_features(void) __asm__("glibc_%s");' % ISLAND_INIT,
                  'void kl_glibc_init(void) {', '    kl_glibc_init_cpu_features();',
                  '    for (const KlRela *r = __rela_iplt_start; r < __rela_iplt_end; r++) {',
                  '        if ((uint32_t)r->info == 37) { /* R_X86_64_IRELATIVE */',
                  '            *(uint64_t *)r->offset = ((uint64_t (*)(void))r->addend)();', '        }', '    }', '}',
                  'const char *const kl_island_stubs = "%s";' % ' '.join(stubs)]


def c_string(text):
    """text as a C string literal, a line a piece"""
    out = []
    for line in text.encode().splitlines(keepends=True):
        out.append('"%s"' % ''.join(chr(b) if 32 <= b < 127 and b not in b'"\\?' else '\\%03o' % b for b in line))
    return '\n'.join(out) or '""'


def licenses(musl_src, sysroot, fsrc, lock):
    """What strbench carries of others' code and under which terms (strbench --licenses):
    the license texts as they come with the sources, FreeBSD's each file's own."""
    parts = ['strbench is built from these, each under its own terms.', '',
             '== str (github.com/pg83/str): ours, the harness and the lab\'s kernels', (ROOT / 'LICENSE').read_text(),
             '== musl 1.2.5: the C library, and its string functions as kernels', (musl_src / 'COPYRIGHT').read_text(),
             '== GNU C Library 2.44 (Debian libc6-dev 2.44-3): its string functions, their selectors, its cpu-feature setup; '
             'the sources: https://sources.debian.org/src/glibc/2.44-3/, the build that links them: dev/lab/lab.py of str',
             (sysroot / 'usr/share/doc/libc6-dev/copyright').read_text(),
             '== LLVM libc (llvm-project at %s): its string functions; Apache License v2.0 with LLVM Exceptions, '
             'https://llvm.org/LICENSE.txt' % lock('llvm-libc.lock')[0],
             '== libgcc (Debian libgcc-16-dev 16.2.0-4): GPL-3.0-or-later with the GCC Runtime Library Exception 3.1', '',
             '== FreeBSD lib/libc/amd64/string and lib/libc/string (freebsd-src at %s): their files\' notices' % lock('freebsd.lock')[0]]
    seen = set()
    for path in sorted(fsrc.rglob('*')):
        if not path.is_file():
            continue
        m = re.match(r'\s*/\*-?(.*?)\*/', path.read_text(errors='replace'), re.S)
        if not m or 'Copyright' not in m.group(1):
            continue
        notice = '\n'.join(line.strip()[2:] if line.strip().startswith('* ') else line.strip().lstrip('*') for line in m.group(1).splitlines()).strip()
        if notice not in seen:
            seen.add(notice)
            parts += ['-- ' + str(path.relative_to(fsrc)), notice, '']
    return '\n'.join(parts) + '\n'


def build_id(libstr):
    """What the binary is made of, for its output: libstr.a's and the lab's sources' digests."""
    parts = [('libstr', libstr)] + [(f, HERE / f) for f in ('kbench.c', 'kl.h', 'workload.c', 'lab.py')]
    return ' '.join('%s:%s' % (name, hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]) for name, path in parts)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--deps', required=True, type=Path)
    ap.add_argument('--libstr', required=True, type=Path)
    ap.add_argument('--post-report', type=Path, help="the post pass's report: which configurations it lays out with the JCC padding")
    ap.add_argument('--work', required=True, type=Path)
    ap.add_argument('--binary', required=True, type=Path)
    ap.add_argument('--canary', action='store_true', help='add canary/*.c, kernels broken on purpose: validation must reject every one')
    ap.add_argument('--only', help='comma list of globs under kernels/ to compile instead of all')
    ap.add_argument('--base', type=Path, help="another revision's libstr.a (base.py), linked beside ours with its symbols prefixed base_")
    ap.add_argument('--base-rev-file', type=Path, help='a file with its revision, for the meta')
    ap.add_argument('--musl', type=Path, help="strbench: linked against this musl (dev/musl.py's root), glibc an island, no asmlib")
    ap.add_argument('--alt', action='append', default=[], metavar='NAME=ARCHIVE',
                    help="strbench: another build of ours (strcc.py --phase), linked beside with its names prefixed NAME_")
    args = ap.parse_args()
    portable = args.musl is not None
    if portable and (args.base or args.canary):
        ap.error('strbench has no base revision and no canaries')
    work = args.work.resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    # clang's own headers (stddef.h, immintrin.h): the resource directory, or share/include
    # of the toolchain, where ix keeps them (its clang has no default search path)
    resource = subprocess.run(['clang', '-print-resource-dir'], capture_output=True, text=True, check=True).stdout.strip()
    clang_bin = Path(shutil.which('clang')).resolve().parent
    headers = next(d for d in (Path(resource) / 'include', clang_bin.parent / 'share/include') if (d / 'immintrin.h').exists())
    builtin = ['-nostdinc', '-isystem', str(headers)]

    # Debian's glibc and gcc runtime: headers, startup objects, libc.a, libgcc
    sysroot = work / 'sysroot'
    for deb in ('libc6-dev.deb', 'libgcc-dev.deb'):
        members = subprocess.run(['llvm-ar', 't', str(args.deps / deb)], capture_output=True, text=True, check=True).stdout.split()
        data, = [m for m in members if m.startswith('data.tar')]
        blob = subprocess.run(['llvm-ar', 'p', str(args.deps / deb), data], capture_output=True, check=True).stdout
        with tarfile.open(fileobj=io.BytesIO(blob)) as tar:
            tar.extractall(sysroot, filter='data')
    glibc = sysroot / 'usr/lib/x86_64-linux-gnu'
    gcc = next((sysroot / 'usr/lib/gcc/x86_64-linux-gnu').iterdir())
    glibc_inc = [*builtin, '-isystem', str(sysroot / 'usr/include'),
                 '-isystem', str(sysroot / 'usr/include/x86_64-linux-gnu')]
    # the C library the binary's own code is compiled for: glibc's headers, or strbench's musl's
    cinc = [*builtin, '-isystem', str(args.musl.resolve() / 'include')] if portable else glibc_inc
    base = ['clang', '--no-default-config', '-O3', '-fno-builtin', '-fno-lto', '-fno-stack-protector', '-fno-pic', '-fno-pie']
    inputs = {}  # path -> source tag for the registry

    # FreeBSD
    fsrc = work / 'freebsd'
    with tarfile.open(args.deps / 'freebsd.tar') as tar:
        tar.extractall(fsrc, filter='data')
    fobjs = []
    for unit in FREEBSD_UNITS:
        obj = work / ('fbsd-' + Path(unit).name + '.o')
        variant = ['-DBENCH_VARIANT=x86_64_v2'] if Path(unit).name in ('strspn.S', 'strcspn.S') else []
        # __weak_reference: FreeBSD's cdefs' weak alias (strtok.c, strchr.c); the plain names are enough here
        run([*base, '-march=x86-64', *cinc, '-I', HERE / 'freebsd', *(['-I', HERE / 'freebsd-musl'] if portable else []),
             *['-D%s=fbsd_%s' % (s, s) for s in FREEBSD_SYMBOLS], *variant,
             '-D__weak_reference(sym,alias)=', '-c', fsrc / 'lib/libc' / unit, '-o', obj], work, 'fbsd-' + Path(unit).name)
        # the C wrappers (bcopy.c, strncat.c, ...) #undef their own name against _FORTIFY_SOURCE, which
        # undoes the rename above: the object's symbols get it again
        run(['llvm-objcopy', *['--redefine-sym=%s=fbsd_%s' % (s, s) for s in FREEBSD_SYMBOLS], obj], work, 'fbsd-rename-' + Path(unit).name)
        fobjs.append(obj)
    farchive = work / 'freebsd.a'
    run(['llvm-ar', 'rcs', farchive, *fobjs], work, 'fbsd-ar')
    inputs[farchive] = 'freebsd'

    # musl: its string files, against its own headers
    with tarfile.open(args.deps / 'musl.tar.gz') as tar:
        tar.extractall(work, filter='data')
    msrc = work / 'musl-1.2.5'
    (msrc / 'obj/include/bits').mkdir(parents=True)
    alltypes = run(['sed', '-f', msrc / 'tools/mkalltypes.sed', msrc / 'arch/x86_64/bits/alltypes.h.in', msrc / 'include/alltypes.h.in'], work, 'musl-alltypes')
    (msrc / 'obj/include/bits/alltypes.h').write_text(alltypes)
    minc = [*builtin, '-std=c99', '-ffreestanding', '-D_XOPEN_SOURCE=700', *['-I' + str(msrc / d) for d in ('arch/x86_64', 'arch/generic', 'obj/src/internal',
            'src/include', 'src/internal', 'obj/include', 'include')]]
    mobjs = []
    for unit in MUSL_UNITS:
        obj = work / ('musl-' + unit.replace('/', '-') + '.o')
        run([*base, '-march=x86-64', *minc, '-c', msrc / unit, '-o', obj], work, 'musl-' + Path(unit).name)
        mobjs.append(obj)
    inputs[isolate(mobjs, 'musl_', work, 'musl')] = 'musl'

    # LLVM libc, three ISA levels, the Linux string configuration
    lsrc = work / 'llvm'
    with tarfile.open(args.deps / 'llvm-libc.tar') as tar:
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
    for level in LLVM_LEVELS:
        lobjs = []
        for d, f in LLVM_SOURCES:
            obj = work / ('llvm-%s-%s.o' % (level, f))
            run([*lflags, '-march=x86-64-' + level, '-c', lsrc / 'libc/src' / d / (f + '.cpp'), '-o', obj], work, 'llvm-%s-%s' % (level, f))
            lobjs.append(obj)
        inputs[isolate(lobjs, 'llvm_%s_' % level, work, 'llvm-' + level)] = 'llvm'

    # asmlib (not in strbench: GPL, and strbench is a binary given away)
    if not portable:
        with zipfile.ZipFile(args.deps / 'asmlib.zip') as z:
            (work / 'libaelf64.a').write_bytes(z.read('libaelf64.a'))
        run(['llvm-objcopy', '--prefix-symbols=asm_', work / 'libaelf64.a', work / 'asmlib.a'], work, 'asmlib-prefix')
        inputs[work / 'asmlib.a'] = 'asmlib'

    # strbench's glibc: its string functions out of the same libc.a, an island of their own
    island_obj, island_stubs = island(glibc / 'libc.a', work) if portable else (None, [])

    # new kernels
    kl = []
    sources = (sorted({p for g in args.only.split(',') for p in (HERE / 'kernels').glob(g)}) if args.only else sorted((HERE / 'kernels').glob('*.c')))
    for src in sources + (sorted((HERE / 'canary').glob('*.c')) if args.canary else []):
        isa = src.name.split('_')[0]
        assert isa in ISA_FLAGS, '%s: the file name starts with the ISA (%s)' % (src.name, ', '.join(ISA_FLAGS))
        obj = work / ('kl-' + src.stem + '.o')
        run([*base, *ISA_FLAGS[isa], *cinc, '-I', ROOT, '-Wall', '-Wextra', '-c', src, '-o', obj], work, 'kl-' + src.stem)
        kl.append((obj, isa))

    # ours with every function global: the library exports its API only, kbench names the implementations
    ours = work / 'ours.a'
    local = sorted({f[2] for f in (line.split() for line in run(['llvm-nm', '--defined-only', args.libstr], work, 'ours-nm').splitlines())
                    if len(f) == 3 and f[1] == 't'})
    (work / 'ours.globalize').write_text(''.join(n + '\n' for n in local))
    run(['llvm-objcopy', '--globalize-symbols=' + str(work / 'ours.globalize'), args.libstr, ours], work, 'ours-globalize')

    # the baseline: every symbol prefixed base_ but its calls out of the library (memcpy)
    base_lib, base_gen = [], ['const struct str_config *const kl_base_configs = 0;', 'const unsigned kl_base_nconfigs = 0;',
                              'struct str_table *const kl_base_table = 0;', 'const char kl_base_rev[] = "";']
    if args.base:
        a = work / 'base.a'
        run(['llvm-objcopy', '--prefix-symbols=base_', args.base, a], work, 'base-prefix')
        listing = subprocess.run(['llvm-nm', '-S', str(args.base)], capture_output=True, text=True, check=True).stdout.splitlines()
        defined = {f[-1]: f for f in (line.split() for line in listing) if len(f) >= 3 and f[-2] != 'U'}
        external = sorted({f[-1] for f in (line.split() for line in listing) if len(f) == 2 and f[0] == 'U'} - set(defined))
        if external:
            run(['llvm-objcopy', *['--redefine-sym=base_%s=%s' % (s, s) for s in external], a], work, 'base-externals')
        size = {s: int(defined[s][1], 16) for s in ('str_configs', 'str_table')}
        base_lib = [a]
        # the tables must have this revision's layout: kbench reads its configurations as ours
        base_gen = ['extern const struct str_config base_str_configs[];', 'extern struct str_table base_str_table;',
                    '_Static_assert(%d == sizeof(struct str_table), "the base revision\'s struct str_table differs from this one\'s");' % size['str_table'],
                    '_Static_assert(%d %% sizeof(struct str_config) == 0, "the base revision\'s struct str_config differs from this one\'s");'
                    % size['str_configs'],
                    'const struct str_config *const kl_base_configs = base_str_configs;',
                    'const unsigned kl_base_nconfigs = %d / sizeof(struct str_config);' % size['str_configs'],
                    'struct str_table *const kl_base_table = &base_str_table;', 'const char kl_base_rev[] = "%s";' % (args.base_rev_file.read_text().strip() if args.base_rev_file else '')]

    # strbench's variants of ours: each library whole, its names prefixed (nothing of it
    # refers outside: libstr takes no name from outside)
    alt_libs, alt_gen, alt_entries = [], [], []
    for spec in args.alt:
        name, _, path = spec.partition('=')
        a = work / ('alt-%s.a' % name)
        run(['llvm-objcopy', '--prefix-symbols=%s_' % name, path, a], work, 'alt-prefix-' + name)
        listing = subprocess.run(['llvm-nm', '-S', '--defined-only', path], capture_output=True, text=True, check=True).stdout.splitlines()
        size = {f[-1]: int(f[1], 16) for f in (line.split() for line in listing) if len(f) == 4}
        alt_libs.append(a)
        alt_gen += ['extern const struct str_config %s_str_configs[];' % name, 'extern struct str_table %s_str_table;' % name,
                    '_Static_assert(%d == sizeof(struct str_table), "%s: its struct str_table differs from this one\'s");' % (size['str_table'], name),
                    '_Static_assert(%d %% sizeof(struct str_config) == 0, "%s: its struct str_config differs from this one\'s");' % (size['str_configs'], name)]
        alt_entries.append('{"%s", %s_str_configs, %d / sizeof(struct str_config), &%s_str_table}' % (name, name, size['str_configs'], name))
    alt_gen += ['const KlAlt kl_alts[%d] = {%s};' % (max(1, len(alt_entries)), ', '.join(alt_entries) or '{0}'), 'const unsigned kl_nalts = %d;' % len(alt_entries)]

    # the registry
    defs, slots, derived = [], [], []
    for path, source in inputs.items():
        for sym in nm(path, '--defined-only', '-g'):
            c = classify(sym, source)
            if c:
                defs.append((c[0], sym, c[1], c[2]))
            d = classify_derived(sym, source)
            if d:
                derived.append((d[0], sym, d[1], d[2]))
    for sym in sorted(set(nm(ours, '--defined-only', '-g'))):
        d = classify_derived(sym, 'ours')
        if d:
            derived.append((d[0], sym, d[1], d[2]))
    for a in base_lib:
        for sym in sorted(set(nm(a, '--defined-only', '-g'))):
            d = classify_derived(sym, 'base')
            if d:
                derived.append((d[0], sym, d[1], d[2]))
    # glibc's variants: libc.a's own symbols, or the island's, named without its prefix
    glibc_syms = [s[len('glibc_'):] for s in nm(island_obj, '--defined-only', '-g') if s.startswith('glibc_')] if portable else nm(glibc / 'libc.a', '--defined-only', '-g')
    glibc_prefix = 'glibc_' if portable else ''
    variants = sorted({s for s in glibc_syms if classify(s, 'glibc')})
    for sym in variants:
        c = classify(sym, 'glibc')
        defs.append((c[0], glibc_prefix + sym, c[1], c[2]))
    for sym in sorted(set(nm(ours, '--defined-only', '-g'))):
        s = slot_of(sym)
        if s:
            slots.append((s[0], sym, s[1], s[2], s[3]))
    for obj, isa in kl:
        for sym in nm(obj, '--defined-only', '-g'):
            m = re.match(r'^kl_(%s)_(%s)_\w+$' % ('|'.join(PRIMS), '|'.join(ISA_FLAGS)), sym)
            if m:
                assert m.group(2) == isa, '%s in a %s file' % (sym, isa)
                defs.append(('kl', sym, m.group(1), ISA_NEEDS[isa]))
    def shown(d):
        return d[1][len('glibc_'):] if d[0] == 'glibc' and portable else d[1]

    # a variant before its alias: kbench keeps the first name of each address
    defs.sort(key=lambda d: (d[0], PRIMS.index(d[2]), not re.search(r'_(baseline|scalar|x86_64_v2)$', shown(d)), shown(d)))
    gen = ['/* generated by dev/lab/lab.py */', '#include <stdint.h>', '#include <stdio.h>', '#include <stdlib.h>', '#include <string.h>', '#include "common.h"',
           '#include "dev/lab/kl.h"']
    for i, d in enumerate(defs):  # by assembler name: common.h declares some of the C names otherwise
        gen.append('extern char kl_d%d[] __asm__("%s");' % (i, d[1]))
    for i, s in enumerate(slots):
        gen.append('extern char kl_s%d[] __asm__("%s");' % (i, s[1]))
    gen.append('const KlDef kl_defs[] = {')
    gen += ['    {"%s", "%s", P_%s, kl_d%d, %s},' % (d[0], shown(d), d[2].upper(), i, '|'.join(d[3]) or '0') for i, d in enumerate(defs)]
    gen += ['};', 'const unsigned kl_ndefs = %d;' % len(defs), 'const KlSlot kl_slots[] = {']
    gen += ['    {(int)(offsetof(struct str_table, %s) / sizeof(void *)), "%s", kl_s%d, %s, %d},' % (sl, shown_name, i, '|'.join(n) or '0', spec)
            for i, (sl, s, n, spec, shown_name) in enumerate(slots)]
    gen += ['};', 'const unsigned kl_nslots = %d;' % len(slots)]
    for i, d in enumerate(derived):
        gen.append('extern char kl_e%d[] __asm__("%s");' % (i, d[1]))
    gen.append('const KlDerived kl_derived[] = {')
    gen += ['    {"%s", "%s", D_%s, kl_e%d, %s},' % (o, s, f.upper(), i, '|'.join(n) or '0') for i, (o, s, f, n) in enumerate(derived)]
    gen += ['};', 'const unsigned kl_nderived = %d;' % len(derived)]
    # the configurations whose copies the post pass lays out with the JCC padding: their
    # <config>.<name> copies are the code of <name>_jcc, not of <name>
    jcc = re.findall(r'^(\w+): \d+ functions, the JCC padding$', args.post_report.read_text(), re.M) if args.post_report else []
    gen += ['const char *const kl_jcc_configs[] = {%s};' % ', '.join(['"%s"' % c for c in jcc] + ['0'])]
    gen += base_gen
    gen += alt_gen
    # glibc's choice on this host: the IPLT stub of each primitive jumps through the slot IFUNC filled
    gen.append('const char *glibc_variant(void *p) {')
    gen += ['    if (p == (void *)kl_d%d) return "%s";' % (i, shown(d)) for i, d in enumerate(defs) if d[0] == 'glibc']
    gen += ['    return "?";', '}']
    gen.append('void *resolved_glibc(void *entry) {')
    gen += ['    unsigned char *p = entry;', '    int32_t disp;', '    if (p[0] != 0xff || p[1] != 0x25) return entry;',
            '    memcpy(&disp, p + 2, 4);', '    return *(void **)(p + 6 + disp);', '}']
    gen += glibc_gen(portable, island_stubs)
    gen += ['const int kl_portable = %d;' % portable, 'const char kl_build_id[] = "%s";' % build_id(args.libstr)]
    gen += ['const char kl_licenses[] =', c_string(licenses(msrc, sysroot, fsrc, deps_lock) if portable else ''), ';']
    (work / 'kernels-gen.c').write_text('\n'.join(gen) + '\n')
    counts = {}
    for d in defs:
        counts[d[0]] = counts.get(d[0], 0) + 1
    print('registry: %d kernels (%s), %d slot implementations of ours, %d derived functions' % (
        len(defs), ', '.join('%s %d' % kv for kv in sorted(counts.items())), len(slots), len(derived)))

    # kbench. The stand (its loops over a trace) is part of every measurement and
    # must keep one shape wherever it lands: no branch cut by or ending at a
    # 32-byte boundary (Skylake's JCC erratum: such a branch leaves the uop
    # cache; moving the stand by 16 bytes changed its own legacy-decoded uops
    # from 14 to 36 a call on Skylake-SP and ours' strcmp by 25%), and every
    # block (the loop's head, the switch's cases: the first case right after
    # the switch's jump cost the empty stand 5.4 legacy-decoded uops a call
    # of the memcpy trace on Broadwell) at the start of a 64-byte line of its own (Broadwell: the empty
    # stand at 9 or 11 cycles a call by the same 16 bytes; Skylake-SP, the
    # branches clear of the boundaries and the blocks 32-aligned: 8 or 12
    # cycles a call on the strcat trace by the half of the line the loop
    # starts in).
    stand = ['-ffunction-sections', '-mllvm', '-x86-align-branch-boundary=32', '-mllvm', '-x86-align-branch=fused+jcc+jmp+call+ret+indirect', '-mllvm',
             '-align-all-blocks=6', '-mllvm', '-align-all-functions=6']
    objs = []
    sources = [(HERE / 'kbench.c', 'kbench.o'), (work / 'kernels-gen.c', 'kernels-gen.o')] + ([(work / 'glibc-shim.c', 'glibc-shim.o')] if portable else [])
    for src, name in sources:
        run([*base[:2], '-O2', '-march=x86-64', '-fno-pic', '-fno-pie', '-fno-builtin', '-fno-vectorize', '-fno-slp-vectorize', *stand, *cinc,
             '-I', ROOT, '-Wall', '-Wextra', '-c', src, '-o', work / name], work, name)
        objs.append(work / name)
    # the workload as workload.py makes it: Python's floating point, no FMA contraction
    run([*base[:2], '-O2', '-march=x86-64', '-fno-pic', '-fno-pie', '-ffp-contract=off', *cinc, '-I', ROOT, '-Wall', '-Wextra', '-c', HERE / 'workload.c', '-o',
         work / 'workload.o'], work, 'workload.o')
    objs.append(work / 'workload.o')
    # the stand, the empty functions and glibc's variants first in .text, in a fixed
    # order: their addresses then do not move with a change of ours, of the lab's
    # kernels or of the rest of kbench (glibc is not laid out against the JCC
    # erratum, and its time on Skylake-SP follows its place)
    order = work / 'order.txt'
    order.write_text('\n'.join(['trace_run_%d' % k for k in range(4)] + ['mixed_run_%d' % k for k in range(4)] +
                               ['noop_cpy', 'noop_set', 'noop_cmp', 'noop_len', 'noop_scpy', 'noop_scmp', 'noop_spn', 'noop_chr'] +
                               [glibc_prefix + v for v in variants]) + '\n')
    link = ['clang', '--no-default-config', '-fuse-ld=lld', '-nostdlib', '-static', '-no-pie', '-Wl,-z,noexecstack', '-Wl,--symbol-ordering-file=' + str(order),
            '-Wl,--no-warn-symbol-ordering']
    if portable:
        # musl's startup and libc.a; the island's IRELATIVE slots, which kl_glibc_init fills, and
        # glibc's tunables (data.rel.ro) writable as glibc's static startup leaves them before RELRO
        lib = args.musl.resolve() / 'lib'
        run([*link, '-Wl,-z,norelro', lib / 'crt1.o', lib / 'crti.o', *objs, *[o for o, _ in kl], ours, *alt_libs, *inputs, island_obj, '-Wl,--start-group', lib / 'libc.a',
             gcc / 'libgcc.a', '-Wl,--end-group', lib / 'crtn.o', '-o', args.binary], work, 'link')
    else:
        run([*link, glibc / 'crt1.o', glibc / 'crti.o', gcc / 'crtbeginT.o', *objs, *[o for o, _ in kl], ours, *base_lib, *inputs, '-Wl,--start-group',
             glibc / 'libc.a', *sorted(glibc.glob('libm-*.a')), gcc / 'libgcc.a', gcc / 'libgcc_eh.a', '-Wl,--end-group', gcc / 'crtend.o', glibc / 'crtn.o', '-o',
             args.binary], work, 'link')  # libm.a is a script naming /usr/lib's: libm-2.NN.a itself (workload.c's logarithms)
    print(args.binary)


if __name__ == '__main__':
    main()
