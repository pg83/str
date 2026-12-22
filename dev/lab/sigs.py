#!/usr/bin/env python3
"""Compute normalized machine-code signatures for libstr.a and glibc (libc.a).

Invoked as a build.py node from libstr.a (+ libc.a + workload.bin) to produce:
  - a JSON manifest of per-kernel machine-code SHA-256 hashes + combined code_sig
  - a generated C source (sigs.c) linked into the lab bench so every run emits
    per-kernel K-lines for all measured our kernels and resolved glibc IFUNC impls.
"""
import argparse
import hashlib
import json
import struct
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent

if str(ROOT / 'dev') not in sys.path:
    sys.path.insert(0, str(ROOT / 'dev'))

if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import elf  # noqa: E402
import objective  # noqa: E402
import sz as sz_mod  # noqa: E402
import x86  # noqa: E402
from opt import mangle  # noqa: E402

GLIBC_SLOTS = (
    'memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy',
    'strcat', 'strcmp', 'strspn', 'strcspn', 'memchr', 'strnlen',
)
CPUID_FNS = ('str_cpuid_read', 'str_host_of', 'str_facts_of')
RELOC_WIDTHS = {
    'R_X86_64_64': 8,
    'R_X86_64_PC64': 8,
    'R_X86_64_GOTOFF64': 8,
    'R_X86_64_SIZE64': 8,
    'R_X86_64_16': 2,
    'R_X86_64_PC16': 2,
    'R_X86_64_8': 1,
    'R_X86_64_PC8': 1,
}

class Archive:
    """Minimal GNU ar archive reader with O(1) symbol index lookup."""

    def __init__(self, path):
        self.path = Path(path)
        self.data = self.path.read_bytes()

        if self.data[:8] != b'!<arch>\n':
            raise ValueError('%s: not an ar archive' % path)
        self.strtab = b''
        self.sym_to_off = {}
        self.members = {}  # off -> (name, bytes)
        self._elf_cache = {}

        pos = 8
        n = len(self.data)

        while pos < n:

            if pos & 1:
                pos += 1

            if pos + 60 > n:
                break
            hdr = self.data[pos:pos + 60]
            raw_name = hdr[:16].decode('latin1').rstrip()
            size = int(hdr[48:58].decode('latin1').strip())
            body_off = pos + 60
            body = self.data[body_off:body_off + size]

            if raw_name == '/':
                ns = struct.unpack_from('>I', body, 0)[0]
                offs = struct.unpack_from('>%dI' % ns, body, 4)
                snames = body[4 + 4 * ns:].split(b'\0')[:ns]

                for sn, off in zip(snames, offs):
                    self.sym_to_off.setdefault(sn.decode('latin1'), off)
            elif raw_name == '/SYM64/':
                ns = struct.unpack_from('>Q', body, 0)[0]
                offs = struct.unpack_from('>%dQ' % ns, body, 8)
                snames = body[8 + 8 * ns:].split(b'\0')[:ns]

                for sn, off in zip(snames, offs):
                    self.sym_to_off.setdefault(sn.decode('latin1'), off)
            elif raw_name == '//':
                self.strtab = body

            else:
                if raw_name.startswith('/'):
                    soff = int(raw_name[1:])
                    send = self.strtab.find(b'/\n', soff)

                    if send < 0:
                        send = self.strtab.find(b'\n', soff)
                    mname = self.strtab[soff:send].decode('latin1')
                elif raw_name.endswith('/'):
                    mname = raw_name[:-1]
                else:
                    mname = raw_name
                self.members[pos] = (mname, body)
            pos = body_off + size

    def member_elf(self, off):

        if off not in self._elf_cache:
            mname, body = self.members[off]
            self._elf_cache[off] = elf.parse(body, name='%s(%s)' % (self.path.name, mname))
        return self._elf_cache[off]

    def symbol_elf(self, name):
        off = self.sym_to_off.get(name)

        if off is None:
            return None, None
        return off, self.member_elf(off)

def _rodata_slice(obj, tsec, off, size):

    if size > 0:
        return tsec.data[off:off + size]

    if tsec.name.endswith('.cst16'):
        return tsec.data[off:off + 16]

    if tsec.name.endswith('.cst32'):
        return tsec.data[off:off + 32]

    if tsec.name.endswith('.cst64'):
        return tsec.data[off:off + 64]

    if tsec.name.endswith('.cst8'):
        return tsec.data[off:off + 8]

    if tsec.name.endswith('.cst4'):
        return tsec.data[off:off + 4]
    # Fallback: slice until next symbol in same rodata section or end of section.
    next_off = len(tsec.data)

    for s in obj.symbols:

        if s.shndx == tsec.index and s.value > off and s.value < next_off:
            next_off = s.value
    return tsec.data[off:next_off]

def _obj_sym_index(obj):
    by_name = {}
    by_sec_off = {}

    for s in obj.symbols:

        if s.shndx == 0 or s.shndx >= len(obj.sections):
            continue

        if s.name:
            old = by_name.get(s.name)

            if old is None or (s.size > 0 and old.size == 0) or (s.bind == 'STB_GLOBAL' and old.bind != 'STB_GLOBAL'):
                by_name[s.name] = s

        if s.type == 'STT_FUNC' and s.size > 0:
            by_sec_off.setdefault((s.shndx, s.value), s)
    return by_name, by_sec_off

def _hash_func(obj, sym, obj_key, ar=None, cache=None, visiting=None, obj_indices=None):
    """Normalized SHA-256 of a function's machine code, its rodata constants, and transitive local callees."""

    if cache is None:
        cache = {}

    if visiting is None:
        visiting = set()

    if obj_indices is None:
        obj_indices = {}

    sec = obj.sections[sym.shndx]
    ckey = (obj_key, sec.index, sym.value, sym.size)

    if ckey in cache:
        return cache[ckey]

    if ckey in visiting:
        return 'cycle:%s:%d' % (sym.name or sec.name, sym.size)
    visiting.add(ckey)

    if obj_key not in obj_indices:
        obj_indices[obj_key] = _obj_sym_index(obj)
    by_name, by_sec_off = obj_indices[obj_key]

    lo = sym.value
    hi = lo + sym.size
    raw_code = sec.data[lo:hi]
    buf = bytearray(raw_code)
    rel_descs = []
    rel_covered = set()

    for r in sorted(obj.relocs.get(sec.index, ()), key=lambda x: x.offset):

        if not (lo <= r.offset < hi):
            continue
        rel_off = r.offset - lo
        width = RELOC_WIDTHS.get(r.type, 4)

        for k in range(rel_off, min(len(buf), rel_off + width)):
            buf[k] = 0
            rel_covered.add(k)

        tsym = obj.symbols[r.symbol]

        if tsym.shndx != 0 and tsym.shndx < len(obj.sections):
            tsec = obj.sections[tsym.shndx]

            if tsec.flags & 4:  # SHF_EXECINSTR
                # Intra-object function/code reference.
                target_off = tsym.value if tsym.type != 'STT_SECTION' else max(0, r.addend)
                callee = tsym if (tsym.type == 'STT_FUNC' and tsym.size > 0) else by_sec_off.get((tsec.index, target_off))

                if callee is not None and callee.size > 0:
                    sub = _hash_func(obj, callee, obj_key, ar=ar, cache=cache, visiting=visiting, obj_indices=obj_indices)
                    rel_descs.append(('call_local', rel_off, r.type, sub))
                else:
                    rel_descs.append(('code_sec', rel_off, r.type, tsec.name, tsym.name, r.addend))
            elif (tsec.flags & 1) == 0:  # read-only data (.rodata*)
                # Hash constant contents rather than compiler-assigned .LCPI labels.
                data_off = tsym.value if tsym.type != 'STT_SECTION' else max(0, r.addend)
                raw = _rodata_slice(obj, tsec, data_off, tsym.size)
                rel_descs.append(('rodata', rel_off, r.type, len(raw), hashlib.sha256(raw).hexdigest()))
            else:
                # Writable global (e.g. str_table): normalize by logical symbol name + addend.
                tname = mangle.logical_name(tsym.name) if tsym.name else tsec.name
                rel_descs.append(('data', rel_off, r.type, tname, r.addend))
        else:
            # External symbol reference (possibly defined in another member of the same archive).
            tname = tsym.name

            if ar is not None and tname in ar.sym_to_off and tname not in ('str_table', '_dl_x86_cpu_features'):
                moff, mobj = ar.symbol_elf(tname)

                if moff not in obj_indices:
                    obj_indices[moff] = _obj_sym_index(mobj)
                m_by_name, _ = obj_indices[moff]
                msym = m_by_name.get(tname)

                if msym is not None and msym.type == 'STT_FUNC' and msym.size > 0 and (mobj.sections[msym.shndx].flags & 4):
                    sub = _hash_func(mobj, msym, moff, ar=ar, cache=cache, visiting=visiting, obj_indices=obj_indices)
                    rel_descs.append(('call_ar', rel_off, r.type, sub))
                    continue
            rel_descs.append(('ext', rel_off, r.type, mangle.logical_name(tname) if tname else '', r.addend))

    # Normalize intra-section direct rel32 calls/branches to other functions in the same .text section
    # (no ELF relocation is emitted for resolved intra-section calls in libstr.o, so layout shifts would
    # otherwise change the caller's hash even when its instructions are identical).
    pos = 0
    while pos < len(raw_code):
        try:
            ins = x86.decode_one(raw_code, lo, pos)
        except x86.DecodeError:
            break
        end = pos + ins['len']
        ops = ins['ops']
        if len(ops) == 1 and ops[0]['kind'] == 'NearBranch' and ops[0]['size'] == 32:
            target = ops[0]['branch']
            disp_off = pos + ops[0]['field_pos']
            if not (lo <= target < hi) and disp_off + 4 <= end and not any(k in rel_covered for k in range(disp_off, disp_off + 4)):
                for k in range(disp_off, disp_off + 4):
                    buf[k] = 0
                callee = by_sec_off.get((sec.index, target))
                if callee is not None and callee.size > 0:
                    sub = _hash_func(obj, callee, obj_key, ar=ar, cache=cache, visiting=visiting, obj_indices=obj_indices)
                    rel_descs.append(('call_intra', disp_off, ins['mnemonic'], sub))
                else:
                    rel_descs.append(('code_intra', disp_off, ins['mnemonic'], target - lo))
        pos = end

    rel_descs.sort(key=lambda d: (d[1], d[0]))

    h = hashlib.sha256()
    h.update(b'fn\0')
    h.update(struct.pack('<I', len(buf)))
    h.update(buf)

    for desc in rel_descs:
        h.update(repr(desc).encode('utf-8'))
        h.update(b'\0')
    digest = h.hexdigest()
    visiting.remove(ckey)
    cache[ckey] = digest
    return digest

def _load_libstr_obj(libstr_path):
    p = Path(libstr_path)
    raw = p.read_bytes()

    if raw[:8] == b'!<arch>\n':
        ar = Archive(p)

        if not ar.members:
            raise ValueError('%s: archive has no object members' % p)
        first_off = min(ar.members)
        return ar.member_elf(first_off), ar
    return elf.parse(raw, name=str(p)), None

def _text_symbols_map(obj):
    """Exact parity with lab.text_symbols(): map .text offset -> canonical logical function name."""
    text = next((s.index for s in obj.sections if s.name == '.text'), None)

    if text is None:
        raise ValueError('libstr object has no .text section')
    symbols = {}

    for s in obj.symbols:

        if s.type == 'STT_FUNC' and s.shndx == text and s.name:
            symbols.setdefault(s.value, []).append((s.bind != 'STB_GLOBAL', not s.name.startswith('str_'), s.name))
    sym_key = lambda entry: (entry[0], entry[1], mangle.is_mangled(entry[2]), len(entry[2]), entry[2])
    return {at: mangle.logical_name(min(names, key=sym_key)[2]) for at, names in symbols.items()}

def _relocated_func_syms_in_table(obj, table_sym_name):
    """Collect all STT_FUNC symbols referenced by relocations inside table_sym_name's section slice."""
    tsym = next((s for s in obj.symbols if s.name == table_sym_name and s.shndx != 0), None)

    if tsym is None:
        raise ValueError('libstr object missing %s (was it compiled with -D STR_TEST?)' % table_sym_name)
    lo = tsym.value
    hi = lo + tsym.size if tsym.size > 0 else len(obj.sections[tsym.shndx].data)
    out = []

    for r in obj.relocs.get(tsym.shndx, ()):

        if lo <= r.offset < hi:
            s = obj.symbols[r.symbol]

            if s.shndx != 0 and s.type == 'STT_FUNC' and s.name:
                out.append(s)
    return out

def extract_our_sigs(libstr_path):
    """Extract normalized ASM SHA-256 hashes for all bench-measured our kernels + CPUID dispatch."""
    obj, ar = _load_libstr_obj(libstr_path)
    names_map = _text_symbols_map(obj)
    anchor = next((at for at, name in names_map.items() if name == 'str_memcpy'), None)

    if anchor is None:
        raise ValueError('%s has no str_memcpy to anchor names to' % libstr_path)

    cache = {}
    obj_indices = {}
    by_name, _ = _obj_sym_index(obj)
    obj_indices['libstr'] = (by_name, _obj_sym_index(obj)[1])

    cand_syms = {}

    for tbl in ('str_candidates', 'str_kernels'):

        for s in _relocated_func_syms_in_table(obj, tbl):
            lname = mangle.logical_name(s.name)
            cname = objective.norm_cand(lname)
            cand_syms[cname] = (lname, s)

    ours = {}

    for cname, (lname, s) in sorted(cand_syms.items()):
        sha = _hash_func(obj, s, 'libstr', ar=ar, cache=cache, obj_indices=obj_indices)
        ours[cname] = {'sym': lname, 'at': s.value, 'size': s.size, 'sha256': sha}

    cpuid = {}

    for fn in CPUID_FNS:
        s = by_name.get(fn)

        if s is None or s.size == 0:
            raise ValueError('%s missing CPUID function %s' % (libstr_path, fn))
        sha = _hash_func(obj, s, 'libstr', ar=ar, cache=cache, obj_indices=obj_indices)
        cpuid[fn] = {'sym': fn, 'at': s.value, 'size': s.size, 'sha256': sha}

    h = hashlib.sha256()
    h.update(b'ours_v3\0')

    for k, v in sorted(cpuid.items()):
        h.update(('cpuid:%s:%d:%s\n' % (k, v['size'], v['sha256'])).encode('utf-8'))

    for k, v in sorted(ours.items()):
        h.update(('our:%s:%d:%s\n' % (k, v['size'], v['sha256'])).encode('utf-8'))
    ours_sig = h.hexdigest()

    return {
        'anchor': anchor,
        'names_map': names_map,
        'ours': ours,
        'cpuid': cpuid,
        'ours_sig': ours_sig,
    }

def extract_glibc_sigs(libc_path):
    """Discover all IFUNC target implementations for the 12 string/mem slots in libc.a and hash their ASM."""
    ar = Archive(libc_path)
    impl_names = set()

    for slot in GLIBC_SLOTS:
        moff, mobj = ar.symbol_elf(slot)

        if mobj is None:
            raise ValueError('%s missing glibc symbol %s' % (libc_path, slot))

        for sec in mobj.sections:

            if not (sec.flags & 4):
                continue

            for r in mobj.relocs.get(sec.index, ()):
                tsym = mobj.symbols[r.symbol]

                if tsym.name and not tsym.name.startswith('.') and tsym.name != '_dl_x86_cpu_features' and tsym.name in ar.sym_to_off:
                    impl_names.add(tsym.name)

    cache = {}
    obj_indices = {}
    glibc = {}

    for sym_name in sorted(impl_names):
        moff, mobj = ar.symbol_elf(sym_name)

        if moff not in obj_indices:
            obj_indices[moff] = _obj_sym_index(mobj)
        m_by_name, _ = obj_indices[moff]
        sym = m_by_name.get(sym_name)

        if sym is None or sym.size == 0:
            raise ValueError('%s: glibc impl %s has no sized definition' % (libc_path, sym_name))
        sha = _hash_func(mobj, sym, moff, ar=ar, cache=cache, obj_indices=obj_indices)
        glibc[sym_name] = {'sym': sym_name, 'size': sym.size, 'sha256': sha}

    h = hashlib.sha256()
    h.update(b'glibc_v3\0')

    for k, v in sorted(glibc.items()):
        h.update(('glibc:%s:%d:%s\n' % (k, v['size'], v['sha256'])).encode('utf-8'))
    glibc_sig = h.hexdigest()
    return {'glibc': glibc, 'glibc_sig': glibc_sig}

def extract_sz_sigs(libsz_path):
    """Hash all multi-ISA StringZilla backend functions in libsz.a."""
    ar = Archive(libsz_path)
    cache = {}
    obj_indices = {}
    sz_map = {}

    for sym_name in sz_mod.SZ_IMPL_SYMS:
        moff, mobj = ar.symbol_elf(sym_name)
        if mobj is None:
            raise ValueError('%s missing StringZilla symbol %s' % (libsz_path, sym_name))
        if moff not in obj_indices:
            obj_indices[moff] = _obj_sym_index(mobj)
        m_by_name, _ = obj_indices[moff]
        sym = m_by_name.get(sym_name)
        if sym is None or sym.size == 0:
            raise ValueError('%s: StringZilla impl %s has no sized definition' % (libsz_path, sym_name))
        sha = _hash_func(mobj, sym, moff, ar=ar, cache=cache, obj_indices=obj_indices)
        sz_map[sym_name] = {'sym': sym_name, 'size': sym.size, 'sha256': sha}

    h = hashlib.sha256()
    h.update(b'sz_v1\0')
    for k, v in sorted(sz_map.items()):
        h.update(('sz:%s:%d:%s\n' % (k, v['size'], v['sha256'])).encode('utf-8'))
    return {'sz': sz_map, 'sz_sig': h.hexdigest()}


def combine_code_sig(ours_sig, glibc_sig=''):
    h = hashlib.sha256()
    h.update(b'code_sig_v3\0')
    h.update(ours_sig.encode('ascii'))
    h.update(b'\0')
    h.update(glibc_sig.encode('ascii'))
    return h.hexdigest()

def build_manifest(libstr_path, libc_path=None, libsz_path=None):
    our_info = extract_our_sigs(libstr_path)
    gl_info = extract_glibc_sigs(libc_path) if libc_path else {'glibc': {}, 'glibc_sig': ''}
    sz_info = extract_sz_sigs(libsz_path) if libsz_path else {'sz': {}, 'sz_sig': ''}
    code_sig = combine_code_sig(our_info['ours_sig'], gl_info['glibc_sig'])
    manifest = {
        'format_ver': objective.FORMAT_VER,
        'code_sig': code_sig,
        'ours_sig': our_info['ours_sig'],
        'glibc_sig': gl_info['glibc_sig'],
        'sz_sig': sz_info['sz_sig'],
        'cpuid': {k: {'sym': v['sym'], 'size': v['size'], 'sha256': v['sha256']} for k, v in our_info['cpuid'].items()},
        'ours': {k: {'sym': v['sym'], 'size': v['size'], 'sha256': v['sha256']} for k, v in our_info['ours'].items()},
        'glibc': gl_info['glibc'],
        'sz': sz_info['sz'],
    }

    return manifest, our_info, gl_info, sz_info

def write_sigs_c(path, manifest, our_info, gl_info, workload_sig='', sz_info=None):
    """Emit generated C source (sigs.c) replacing names.c and embedding all kernel ASM signatures."""
    sz_info = sz_info or {'sz': {}, 'sz_sig': ''}
    names_map = our_info['names_map']
    lines = [
        '/* generated by dev/lab/sigs.py from libstr.a, libc.a, and libsz.a; do not edit */',
        '',
        'struct named {',
        '    const char *name;',
        '    unsigned long at;',
        '};',
        '',
        'struct kernel_sig {',
        '    const char *name;',
        '    const char *sym;',
        '    unsigned long at;',
        '    const void *fn;',
        '    unsigned size;',
        '    const char *sha;',
        '};',
        '',
        'const unsigned long names_anchor = %#x;' % our_info['anchor'],
        'const unsigned bench_format_ver = %d;' % objective.FORMAT_VER,
        'const char bench_code_sig[] = "%s";' % manifest['code_sig'],
        'const char bench_ours_sig[] = "%s";' % manifest['ours_sig'],
        'const char bench_glibc_sig[] = "%s";' % manifest['glibc_sig'],
        'const char bench_sz_sig[] = "%s";' % sz_info['sz_sig'],
        'const char bench_workload_sig[] = "%s";' % workload_sig,
        '',
        'const struct named names[] = {',
    ]
    lines += ['    {"%s", %#x},' % (name, at) for at, name in sorted(names_map.items(), key=lambda kv: kv[1])]
    lines += [
        '};',
        '',
        'const unsigned names_count = %d;' % len(names_map),
        '',
        'const struct kernel_sig bench_our_sigs[] = {',
    ]

    for name, info in sorted(our_info['cpuid'].items()):
        lines.append('    {"%s", "%s", %#x, 0, %u, "%s"},' % (name, info['sym'], info['at'], info['size'], info['sha256']))

    for name, info in sorted(our_info['ours'].items()):
        lines.append('    {"%s", "%s", %#x, 0, %u, "%s"},' % (name, info['sym'], info['at'], info['size'], info['sha256']))
    our_total = len(our_info['cpuid']) + len(our_info['ours'])
    lines += [
        '};',
        '',
        'const unsigned bench_our_sigs_count = %d;' % our_total,
        '',
    ]

    for sym in sorted(gl_info['glibc']):
        lines.append('extern void %s(void);' % sym)
    lines += ['', 'const struct kernel_sig bench_glibc_sigs[] = {']

    for sym, info in sorted(gl_info['glibc'].items()):
        lines.append('    {"%s", "%s", 0, (const void *)%s, %u, "%s"},' % (sym, sym, sym, info['size'], info['sha256']))
    lines += [
        '};',
        '',
        'const unsigned bench_glibc_sigs_count = %d;' % len(gl_info['glibc']),
        '',
    ]

    for sym in sorted(sz_info['sz']):
        lines.append('extern void %s(void);' % sym)
    lines += ['', 'const struct kernel_sig bench_sz_sigs[] = {']

    for sym, info in sorted(sz_info['sz'].items()):
        lines.append('    {"%s", "%s", 0, (const void *)%s, %u, "%s"},' % (sym, sym, sym, info['size'], info['sha256']))
    if not sz_info['sz']:
        lines.append('    {0, 0, 0, 0, 0, 0},')
    lines += [
        '};',
        '',
        'const unsigned bench_sz_sigs_count = %d;' % len(sz_info['sz']),
        '',
    ]
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text('\n'.join(lines))

def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--libstr', required=True, help='path to libstr.a (compiled with -D STR_TEST)')
    ap.add_argument('--libc', default='', help='path to sysroot libc.a (optional for our-only manifest)')
    ap.add_argument('--libsz', default='', help='path to StringZilla libsz.a (optional)')
    ap.add_argument('--workload', default='', help='path to workload.bin for bench_workload_sig')
    ap.add_argument('--json', dest='json_out', default='', help='output JSON manifest path')
    ap.add_argument('--c-out', default='', help='output generated C source path (sigs.c)')
    args = ap.parse_args()

    manifest, our_info, gl_info, sz_info = build_manifest(args.libstr, args.libc or None, args.libsz or None)
    workload_sig = hashlib.sha256(Path(args.workload).read_bytes()).hexdigest() if args.workload else ''

    if args.json_out:
        p = Path(args.json_out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')

    if args.c_out:

        if not args.libc:
            ap.error('--c-out requires --libc')
        write_sigs_c(args.c_out, manifest, our_info, gl_info, workload_sig=workload_sig, sz_info=sz_info)
    print('sigs: %d our + %d cpuid + %d glibc + %d sz (ours=%s glibc=%s sz=%s code=%s)' % (
        len(manifest['ours']), len(manifest['cpuid']), len(manifest['glibc']), len(manifest['sz']),
        manifest['ours_sig'][:12], (manifest['glibc_sig'][:12] or '-'),
        (manifest['sz_sig'][:12] or '-'), manifest['code_sig'][:12],
    ))

if __name__ == '__main__':
    main()
