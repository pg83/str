#!/usr/bin/env python3
"""Build kbench, the kernel lab's binary: ./build lab runs this; and strbench, its portable twin.

    lab.py --deps DIR --libstr libstr.a --work DIR --binary PATH [--canary] [--only GLOBS] [--part NAME=DIR ...]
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
nm of all of it: a symbol is a kernel by the rules in classify(). The libraries
but ours and asmlib are parts (dev/lab/parts.py), each a node of the build that
keeps it (--part NAME=DIR): nothing of ours goes into them, so a change of ours
or of the lab's code rebuilds this binary's own code and the link only; a part
not given is made here.

strbench (--musl, dev/lab/README.md "strbench") is the same binary for
hosts we only hear back from: linked against musl built from its tarball
(dev/musl.py) instead, glibc's variants in it as an island (parts.py's: its
string functions, IFUNC selectors and cpu-feature init out of the same
libc.a, every name prefixed glibc_, resolved at startup by glibc's own
code), without asmlib (GPL, not for a binary given away) and the base
revision; its plan (kbench --auto) the default. Its workload is made in the
binary (workload.c), byte for byte workload.py's.
"""
import argparse
import hashlib
import sys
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
import parts  # noqa: E402  the other libraries, each a part the build keeps
from parts import DERIVED, ISA_FLAGS, ISLAND_INIT, LLVM_LEVELS, PRIMS, nm, run  # noqa: E402
SLOTS = PRIMS + ['memcmp_large', 'strlen_tail', 'strcmp_tail', 'strcpy_long', 'memchr_large', 'strnlen_large', 'copy_back', 'copy_nt', 'fill_nt']  # the classes' are common.h's list
ISA_NEEDS = {'sse2': [], 'ssse3': ['F_SSSE3'], 'sse42': ['F_SSE42'], 'avx2': ['F_AVX2'], 'evex': ['F_AVX512'], 'evex512': ['F_AVX512'], 'rep': []}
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
        v = parts.glibc_variant(sym)
        if v:
            return 'glibc', v[0], needs_of(v[1])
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
        m = re.match(r'^%s_(sse2|sse42|avx2|evex|evex512|rep)(_jcc)?$' % s, plain)
        if m:
            if unit == 'jcc':
                return s, ISA_NEEDS[m.group(1)], 0, plain + '_jcc'
            return s, ISA_NEEDS[m.group(1)], 1 if unit else 0, sym
    return None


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
    text = ['strbench is built from these, each under its own terms.', '',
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
            text += ['-- ' + str(path.relative_to(fsrc)), notice, '']
    return '\n'.join(text) + '\n'


def build_id(libstr):
    """What the binary is made of, for its output: libstr.a's and the lab's sources' digests."""
    files = [('libstr', libstr)] + [(f, HERE / f) for f in ('kbench.c', 'kl.h', 'workload.c', 'lab.py', 'parts.py')]
    return ' '.join('%s:%s' % (name, hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]) for name, path in files)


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
    ap.add_argument('--base-first', action='store_true',
                    help="link the base revision before ours: an A/B in both orders cancels where in the binary each lies (a library "
                         "against itself read 1.105 on the Zen 5's strspn_long, 0.90 on its strlen)")
    ap.add_argument('--musl', type=Path, help="strbench: linked against this musl (dev/musl.py's root), glibc an island, no asmlib")
    ap.add_argument('--part', action='append', default=[], metavar='NAME=DIR',
                    help="a part dev/lab/parts.py built (build.py's lab_* nodes), taken as it is: freebsd, musl, llvm, island, kl, canary")
    ap.add_argument('--alt', action='append', default=[], metavar='NAME=ARCHIVE',
                    help="strbench: another build of ours (strcc.py --phase), linked beside with its names prefixed NAME_")
    args = ap.parse_args()
    portable = args.musl is not None
    if portable and (args.base or args.canary):
        ap.error('strbench has no base revision and no canaries')
    work = args.work.resolve()
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    builtin = parts.builtin_headers()
    # Debian's glibc and gcc runtime: headers, startup objects, libc.a, libgcc
    root = work / 'sysroot'
    glibc, gcc = parts.sysroot(args.deps, root)
    # the C library the binary's own code is compiled for: glibc's headers, or strbench's musl's
    cinc = parts.c_includes(builtin, root, args.musl)
    base = parts.BASE

    # the other libraries, each a part (dev/lab/parts.py): the build's when it gives one, else made here
    given = dict(p.split('=', 1) for p in args.part)

    def part(name, musl=None, sources=None):
        if name in given and sources is None:
            return parts.load(given[name])
        parts.build(name, args.deps, work / ('part-' + name), musl, sources)
        return parts.load(work / ('part-' + name))

    inputs = {}  # path -> source tag for the registry, in the link's order
    for name, musl in (('freebsd', args.musl), ('musl', None), ('llvm', None)):
        inputs.update((Path(path), source) for path, source in part(name, musl)['inputs'])

    # asmlib (not in strbench: GPL, and strbench is a binary given away)
    if not portable:
        with zipfile.ZipFile(args.deps / 'asmlib.zip') as z:
            (work / 'libaelf64.a').write_bytes(z.read('libaelf64.a'))
        run(['llvm-objcopy', '--prefix-symbols=asm_', work / 'libaelf64.a', work / 'asmlib.a'], work, 'asmlib-prefix')
        inputs[work / 'asmlib.a'] = 'asmlib'

    # strbench's glibc: its string functions out of the same libc.a, an island of their own
    island = part('island') if portable else None
    island_obj, island_stubs = (Path(island['object']), island['stubs']) if portable else (None, [])

    # new kernels (--only: some of them, made here)
    only = sorted({p for g in args.only.split(',') for p in (HERE / 'kernels').glob(g)}) if args.only else None
    kl = [(Path(obj), isa) for obj, isa in part('kl', args.musl, only)['kernels']]
    if args.canary:
        kl += [(Path(obj), isa) for obj, isa in part('canary', args.musl)['kernels']]

    # ours with every function global: the library exports its API only, kbench names the implementations
    ours = work / 'ours.a'
    local = sorted({f[2] for f in (line.split() for line in run(['llvm-nm', '--defined-only', args.libstr], work, 'ours-nm').splitlines())
                    if len(f) == 3 and f[1] == 't'})
    (work / 'ours.globalize').write_text(''.join(n + '\n' for n in local))
    run(['llvm-objcopy', '--globalize-symbols=' + str(work / 'ours.globalize'), args.libstr, ours], work, 'ours-globalize')

    # the baseline: every symbol prefixed base_ but its calls out of the library (memcpy), its .text
    # at a page as ours is (an older revision's at 64 lay wherever the link put it: an A/B of two
    # layouts moved with the binary's, 0.997 and 1.06 of it on the Zen 5's mixed trace)
    base_lib, base_gen = [], ['const struct str_config *const kl_base_configs = 0;', 'const unsigned *const kl_base_count = 0;',
                              'const unsigned kl_base_bytes = 0;', 'void *const kl_base_table = 0;', 'const unsigned kl_base_table_bytes = 0;', 'const char kl_base_rev[] = "";']
    if args.base:
        a = work / 'base.a'
        run(['llvm-objcopy', '--prefix-symbols=base_', '--set-section-alignment', '.text=4096', args.base, a], work, 'base-prefix')
        listing = subprocess.run(['llvm-nm', '-S', str(args.base)], capture_output=True, text=True, check=True).stdout.splitlines()
        defined = {f[-1]: f for f in (line.split() for line in listing) if len(f) >= 3 and f[-2] != 'U'}
        external = sorted({f[-1] for f in (line.split() for line in listing) if len(f) == 2 and f[0] == 'U'} - set(defined))
        if external:
            run(['llvm-objcopy', *['--redefine-sym=base_%s=%s' % (s, s) for s in external], a], work, 'base-externals')
        size = {s: int(defined[s][1], 16) for s in ('str_configs', 'str_table')}
        base_lib = [a]
        # the tables must have this revision's layout: kbench reads its configurations' names, needs and tables as ours;
        # what a configuration has past its table is that revision's (none, or its thresholds): each as long as it is there
        # its struct str_table is its own too (the revisions before the classes had a slot a kernel): its bytes, as long as it is
        base_gen = ['extern const struct str_config base_str_configs[];', 'extern char base_str_table[];',
                    'extern const unsigned base_str_nconfigs;',
                    'const struct str_config *const kl_base_configs = base_str_configs;',
                    'const unsigned *const kl_base_count = &base_str_nconfigs;', 'const unsigned kl_base_bytes = %d;' % size['str_configs'],
                    'void *const kl_base_table = base_str_table;', 'const unsigned kl_base_table_bytes = %d;' % size['str_table'],
                    'const char kl_base_rev[] = "%s";' % (args.base_rev_file.read_text().strip() if args.base_rev_file else '')]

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
    twins = sorted(sym for sym in set(nm(ours, '--defined-only', '-g')) if sym.startswith('jcc.'))  # every padded twin, by its plain name
    gen += ['extern char kl_t%d[] __asm__("%s");' % (i, sym) for i, sym in enumerate(twins)]
    gen += ['const KlTwin kl_twins[%d] = {%s};' % (max(1, len(twins)), ', '.join('{"%s", kl_t%d}' % (sym[len('jcc.'):], i) for i, sym in enumerate(twins)) or '{0}'),
            'const unsigned kl_ntwins = %d;' % len(twins)]
    for i, d in enumerate(derived):
        gen.append('extern char kl_e%d[] __asm__("%s");' % (i, d[1]))
    gen.append('const KlDerived kl_derived[] = {')
    gen += ['    {"%s", "%s", D_%s, kl_e%d, %s},' % (o, s, f.upper(), i, '|'.join(n) or '0') for i, (o, s, f, n) in enumerate(derived)]
    gen += ['};', 'const unsigned kl_nderived = %d;' % len(derived)]
    # the configurations whose copies the post pass lays out with the JCC padding: their
    # <config>.<name> copies are the code of <name>_jcc, not of <name>
    jcc = re.findall(r'^(\w+): [^\n]*, the JCC padding$', args.post_report.read_text(), re.M) if args.post_report else []  # library.py's report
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
    notices = ''
    if portable:  # the notices as the sources carry them
        with tarfile.open(args.deps / 'freebsd.tar') as tar:
            tar.extractall(work / 'freebsd', filter='data')
        with tarfile.open(args.deps / 'musl.tar.gz') as tar:
            tar.extractall(work, filter='data')
        notices = licenses(work / 'musl-1.2.5', root, work / 'freebsd', deps_lock)
    gen += ['const char kl_licenses[] =', c_string(notices), ';']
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
    sources = [(HERE / 'kbench.c', 'kbench.o'), (work / 'kernels-gen.c', 'kernels-gen.o')] + ([(Path(island['shim']), 'glibc-shim.o')] if portable else [])
    chains = [[([*base[:2], '-O2', '-march=x86-64', '-fno-pic', '-fno-pie', '-fno-builtin', '-fno-vectorize', '-fno-slp-vectorize', *stand, *cinc,
                 '-I', ROOT, '-Wall', '-Wextra', '-c', src, '-o', work / name], name)] for src, name in sources]
    # the workload as workload.py makes it: Python's floating point, no FMA contraction
    chains.append([([*base[:2], '-O2', '-march=x86-64', '-fno-pic', '-fno-pie', '-ffp-contract=off', *cinc, '-I', ROOT, '-Wall', '-Wextra', '-c', HERE / 'workload.c',
                     '-o', work / 'workload.o'], 'workload.o')])
    parts.run_all(chains, work)
    objs = [work / name for _, name in sources] + [work / 'workload.o']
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
        run([*link, glibc / 'crt1.o', glibc / 'crti.o', gcc / 'crtbeginT.o', *objs, *[o for o, _ in kl], *([*base_lib, ours] if args.base_first else [ours, *base_lib]), *inputs, '-Wl,--start-group',
             glibc / 'libc.a', *sorted(glibc.glob('libm-*.a')), gcc / 'libgcc.a', gcc / 'libgcc_eh.a', '-Wl,--end-group', gcc / 'crtend.o', glibc / 'crtn.o', '-o',
             args.binary], work, 'link')  # libm.a is a script naming /usr/lib's: libm-2.NN.a itself (workload.c's logarithms)
    print(args.binary)


if __name__ == '__main__':
    main()
