CONFIGS = ('base', 'sse42', 'avx2', 'avx2_jcc', 'evex', 'evex_jcc', 'evex512')
TRUFFLE = ('avx2', 'avx2_jcc', 'evex', 'evex_jcc', 'evex512')


def entries(slot, sse42='sse2', avx2='avx2', evex='evex512', evex512='evex512'):
    """Public entries are specialized per bundle, including the padded twins."""
    tiers = dict(base='sse2', sse42=sse42, avx2=avx2, evex=evex, evex512=evex512)
    out = {}
    for config in CONFIGS:
        arch = config.removesuffix('_jcc')
        suffix = '_jcc' if config != arch else ''
        out[config] = f'{config}.{slot}_{tiers[arch]}{suffix}'
    return out


def kernels(name, sse42='sse2', evex='evex512', evex512='evex512'):
    """Shared kernels use jcc.* symbols for the padded copies."""
    tiers = ('sse2', sse42, 'avx2', 'avx2', evex, evex, evex512)
    return {c: ('jcc.' if c.endswith('_jcc') else '') + name + '_' + t for c, t in zip(CONFIGS, tiers)}


FUNCS = {
    'strlen': entries('strlen'),
    'memchr': entries('memchr', sse42='sse42'),
    'strnlen': entries('strnlen'),
    'memset': entries('memset', sse42='sse42', evex='evex'),
    'memcpy': entries('memcpy', evex='evex'),
    'memmove': entries('memmove', evex='evex'),
    'memcmp': entries('memcmp'),
    'strcmp': entries('strcmp'),
    'strcpy': entries('strcpy', evex='evex'),
    'strcat': entries('strcat', evex='evex'),
    'strspn': entries('strspn', sse42='sse42', evex='evex', evex512='evex'),
    'strcspn': entries('strcspn', sse42='sse42', evex='evex', evex512='evex'),
    'strlen_tail': kernels('strlen_tail'),
    'strnlen_large': kernels('strnlen_large'),
    'strcmp_tail': kernels('strcmp_tail'),
    'strcpy_long': kernels('strcpy_long', evex='evex'),
    # Representative loops. The runtime table also selects other kernels by size.
    'copy_no': kernels('copy_no_loop', evex='avx2', evex512='avx2'),
    'fill_large': kernels('fill_loop', evex='evex', evex512='evex'),
    'memcmp_large': kernels('cmp_loop'),
    'memchr_large': kernels('chr_loop', sse42='sse42'),
}
for spec in ('strspn', 'strcspn'):
    FUNCS[spec + '_long'] = dict(FUNCS[spec])
for spec in ('truffle_scan', 'truffle_scan32'):
    FUNCS[spec] = {c: f'{c}.{spec}' + ('_jcc' if c.endswith('_jcc') else '') for c in TRUFFLE}

SPLIT = {
    **{(s, c): 16 for s in ('strspn', 'strcspn') for c in ('sse42', *TRUFFLE)},
}

# Every runtime-selectable size-class kernel across all ISAs and JCC-padded twins.
# Tuple: (node_name, elf_symbol, spec). Preconditions (n > 512 for copy/fill,
# n > 128 for cmp, large_head for chr) live in each spec's setup().
def _size_class_entries():
    families = (
        ('copy_no', (
            'copy_no_loop_sse2', 'copy_no_loop_avx2', 'jcc.copy_no_loop_avx2',
            'copy_no_loop_evex', 'jcc.copy_no_loop_evex', 'copy_no_loop_evex512',
            'copy_no_ls_sse2', 'copy_no_ls_avx2', 'jcc.copy_no_ls_avx2',
            'copy_no_ls_evex', 'jcc.copy_no_ls_evex', 'copy_no_ls_evex512',
            'copy_no_rep_sse2', 'copy_no_rep_avx2', 'jcc.copy_no_rep_avx2',
            'copy_no_nt_sse2', 'copy_no_nt_avx2', 'jcc.copy_no_nt_avx2',
            'copy_no_nt_evex', 'jcc.copy_no_nt_evex', 'copy_no_nt_evex512', 'jcc.copy_no_nt_evex512',
            'copy_no_nt2_sse2', 'copy_no_nt2_avx2', 'jcc.copy_no_nt2_avx2',
            'copy_no_nt2_evex', 'jcc.copy_no_nt2_evex', 'copy_no_nt2_evex512', 'jcc.copy_no_nt2_evex512',
        )),
        ('copy_of', (
            'copy_of_loop_sse2', 'copy_of_loop_avx2', 'jcc.copy_of_loop_avx2',
            'copy_of_loop_evex', 'jcc.copy_of_loop_evex', 'copy_of_loop_evex512',
            'copy_of_rep_sse2', 'copy_of_rep_avx2', 'jcc.copy_of_rep_avx2',
            'copy_of_rep_evex', 'jcc.copy_of_rep_evex', 'copy_of_rep_evex512',
            'copy_of_nt_sse2', 'copy_of_nt_avx2', 'jcc.copy_of_nt_avx2',
            'copy_of_nt_evex', 'jcc.copy_of_nt_evex', 'copy_of_nt_evex512', 'jcc.copy_of_nt_evex512',
        )),
        ('copy_ob', (
            'copy_ob_loop_sse2', 'copy_ob_loop_avx2', 'jcc.copy_ob_loop_avx2',
            'copy_ob_loop_evex', 'jcc.copy_ob_loop_evex', 'copy_ob_loop_evex512',
            'copy_ob_nt_sse2', 'copy_ob_nt_avx2', 'jcc.copy_ob_nt_avx2',
            'copy_ob_nt_evex', 'jcc.copy_ob_nt_evex', 'copy_ob_nt_evex512', 'jcc.copy_ob_nt_evex512',
        )),
        ('fill_large', (
            'fill_loop_sse2', 'fill_loop_sse42', 'fill_loop_avx2', 'jcc.fill_loop_avx2',
            'fill_loop_evex', 'jcc.fill_loop_evex', 'fill_loop_evex512',
            'fill_rep', 'jcc.fill_rep',
            'fill_nt_sse2', 'fill_nt_sse42', 'fill_nt_avx2', 'jcc.fill_nt_avx2',
            'fill_nt_evex', 'jcc.fill_nt_evex', 'fill_nt_evex512', 'jcc.fill_nt_evex512',
        )),
        ('memcmp_large', (
            'cmp_loop_sse2', 'cmp_loop_avx2', 'jcc.cmp_loop_avx2',
            'cmp_loop_evex', 'jcc.cmp_loop_evex', 'cmp_loop_evex512', 'jcc.cmp_loop_evex512',
            'cmp_scan_sse2', 'cmp_scan_avx2', 'jcc.cmp_scan_avx2',
            'cmp_scan_evex', 'jcc.cmp_scan_evex', 'cmp_scan_evex512', 'jcc.cmp_scan_evex512',
        )),
        ('memchr_large', (
            'chr_loop_sse2', 'chr_loop_sse42', 'chr_loop_avx2', 'jcc.chr_loop_avx2',
            'chr_loop_evex', 'jcc.chr_loop_evex', 'chr_loop_evex512', 'jcc.chr_loop_evex512',
            'chr_scan_sse2', 'chr_scan_sse42', 'chr_scan_avx2', 'jcc.chr_scan_avx2',
            'chr_scan_evex', 'jcc.chr_scan_evex', 'chr_scan_evex512', 'jcc.chr_scan_evex512',
        )),
    )
    return tuple(('sc_' + sym.replace('.', '_'), sym, spec) for spec, syms in families for sym in syms)


SIZE_CLASS = _size_class_entries()

# Unbounded (--classes 1) size-class kernels verified incrementally in CI by K-hash
# certificate cache (89 of 108 kernels: all copy_no/copy_of/copy_ob/fill_large plus
# cmp_scan/chr_scan up through EVEX; cmp_loop/chr_loop and EVEX512 scan are in full
# proof_size_class and representative alignment classes in SMOKE).
_SLOW_CI_SC = frozenset({
    'cmp_loop_sse2', 'cmp_loop_avx2', 'jcc.cmp_loop_avx2',
    'cmp_loop_evex', 'jcc.cmp_loop_evex', 'cmp_loop_evex512', 'jcc.cmp_loop_evex512',
    'cmp_scan_evex512', 'jcc.cmp_scan_evex512',
    'chr_loop_sse2', 'chr_loop_sse42', 'chr_loop_avx2', 'jcc.chr_loop_avx2',
    'chr_loop_evex', 'jcc.chr_loop_evex', 'chr_loop_evex512', 'jcc.chr_loop_evex512',
    'chr_scan_evex512', 'jcc.chr_scan_evex512',
})
SIZE_CLASS_CI = tuple(entry for entry in SIZE_CLASS if entry[1] not in _SLOW_CI_SC)


def _substring_entries():
    # All 24 substring targets across SSE2, AVX2, EVEX, and EVEX512 in topological order.
    # Tuple: (node_name, elf_symbol, spec, dep_node_names).
    tiers = (('sse2', 'IA4sse2'), ('avx2', 'IA4avx2'), ('evex', 'IA4evex'), ('evex512', 'IA7evex512'))
    out = [
        ('sub_strstr_chr', 'strstr_chr', 'strstr_chr', ()),
        ('sub_maximal_suffix', 'maximal_suffix', 'maximal_suffix', ()),
        ('sub_two_way_memmem', 'two_way', 'two_way_memmem', ('sub_maximal_suffix',)),
        ('sub_two_way_strstr', 'two_way', 'two_way_strstr', ('sub_maximal_suffix',)),
    ]
    for tier, tag in tiers:
        out.append((f'sub_strstr_page_scan_{tier}', f'_SKN6strstr16strstr_page_scan{tag}EEPKhPKhmmm', 'strstr_page_scan', ()))
    for tier, tag in tiers:
        out.append((f'sub_memmem_long_{tier}', f'_SKN6strstr11memmem_long{tag}EEPKhmPKhm', 'memmem_long', ('sub_two_way_memmem',)))
    for tier, _ in tiers:
        out.append((f'sub_memmem_scan_{tier}', f'memmem_scan_{tier}', 'memmem_scan', (f'sub_memmem_long_{tier}',)))
    for tier, tag in tiers:
        out.append((
            f'sub_strstr_long_{tier}', f'_SKN6strstr11strstr_long{tag}EEPKhPKh', 'strstr_long',
            ('sub_two_way_strstr', f'sub_strstr_page_scan_{tier}', f'sub_memmem_scan_{tier}'),
        ))
    for tier, _ in tiers:
        out.append((f'sub_strstr_scan_{tier}', f'strstr_scan_{tier}', 'strstr_scan', ('sub_strstr_chr', f'sub_strstr_long_{tier}')))
    return tuple(out)


SUBSTRING = _substring_entries()

KERNEL_LO = {
    'copy_no_loop_sse2': 9,
    'copy_no_loop_avx2': 9,
}

SETMAX = {
    (s, 'base'): 1
    for s in ('strspn', 'strcspn', 'strspn_long', 'strcspn_long')
}

DERIVED = {
    s: 'str_' + s
    for s in (
        'bcopy', 'bzero', 'explicit_bzero', 'mempcpy',
        'strncat', 'strlcpy', 'strlcat', 'strpbrk', 'strsep',
        'strtok_r', 'strtok',
    )
}
DERIVED_DEPS = {
    'bcopy': ('memmove',),
    'bzero': ('memset',),
    'explicit_bzero': ('memset',),
    'mempcpy': ('memcpy',),
    'strncat': ('strlen', 'strnlen', 'memcpy'),
    'strlcpy': ('strlen', 'memcpy'),
    'strlcat': ('strnlen', 'strlen', 'memcpy'),
    'strpbrk': ('strcspn', 'strcspn_long'),
    'strsep': ('strcspn', 'strcspn_long'),
    'strtok_r': ('strspn', 'strspn_long', 'strcspn', 'strcspn_long'),
    'strtok': ('strspn', 'strspn_long', 'strcspn', 'strcspn_long'),
}
DERIVED_CASES = {'strtok_r': 2, 'strtok': 2}
SLOT_SPECS = {
    'strspn': ('strspn', 'strspn_long'),
    'strcspn': ('strcspn', 'strcspn_long'),
}

DEPS = {
    'strcat': ('strlen', 'strcpy'),
    'strcmp': ('strcmp_tail',),
    'strcpy': ('strcpy_long',),
    'truffle_scan32': ('truffle_scan',),
    'strlen': ('strlen_tail',),
    'memchr': ('memchr_large',),
    'strnlen': ('strnlen_large',),
    'memset': ('fill_large',),
    'memcpy': ('copy_no',),
    'memmove': ('copy_no',),
    'memcmp': ('memcmp_large',),
}

SLOW = (
    'strspn', 'strcspn', 'strcpy_long', 'strcmp_tail', 'strcmp', 'strcpy',
    'memchr', 'strnlen', 'memcmp', 'strspn_long', 'strcspn_long', 'strcat',
    'memmove', 'memcpy', 'memset', 'strlen', 'truffle_scan', 'truffle_scan32',
    'memchr_large', 'strnlen_large', 'memcmp_large', 'copy_no',
    'strlen_tail', 'fill_large',
)

# Machine-code smoke checks cover every ISA tier, indirect size-class
# jumps, loop induction, calls to padded helpers and derived wrappers.
SMOKE = (
    ('strlen_sse2', 'base.strlen_sse2', 'strlen', ('--induct', '--classes', '1')),
    ('strlen_avx2', 'avx2.strlen_avx2', 'strlen', ('--induct', '--classes', '1')),
    ('strlen_evex512', 'evex512.strlen_evex512', 'strlen', ('--induct', '--classes', '1')),
    ('strlen_tail_avx2', 'strlen_tail_avx2', 'strlen_tail', ('--induct', '--align', '0')),
    # 63 bytes to the page end plus five full vectors before strnlen_large.
    ('strnlen_evex512', 'evex512.strnlen_evex512', 'strnlen', ('--induct', '--classes', '4096', '--align', '4033')),
    # At the last byte of a page, strcat can call strlen_tail directly.
    ('strcat_avx2', 'avx2.strcat_avx2', 'strcat', ('--induct', '--classes', '4096', '--align', '4095')),
    # The longest and shortest prefixes passed by the four-vector path.
    ('strcpy_evex512', 'evex512.strcpy_evex512', 'strcpy', ('--induct', '--classes', '64', '--align', '0,63')),
    ('memcpy_sse2', 'base.memcpy_sse2', 'memcpy', ('--induct', '--classes', '1')),
    ('memcpy_avx2', 'avx2.memcpy_avx2', 'memcpy', ('--induct', '--classes', '1')),
    ('memcpy_evex_jcc', 'evex_jcc.memcpy_evex_jcc', 'memcpy', ('--induct', '--classes', '1')),
    ('memcpy_evex512', 'evex512.memcpy_evex512', 'memcpy', ('--induct', '--classes', '1')),
    ('memmove_avx2', 'avx2.memmove_avx2', 'memmove', ('--induct', '--classes', '1')),
    ('memset_sse2', 'base.memset_sse2', 'memset', ('--induct', '--classes', '1')),
    ('memset_avx2', 'avx2.memset_avx2', 'memset', ('--induct', '--classes', '1')),
    ('memset_evex_jcc', 'evex_jcc.memset_evex_jcc', 'memset', ('--induct', '--classes', '1')),
    ('memset_evex512', 'evex512.memset_evex512', 'memset', ('--induct', '--classes', '1')),
    ('memcmp_avx2', 'avx2.memcmp_avx2', 'memcmp', ('--induct', '--classes', '1')),
    ('memchr_avx2', 'avx2.memchr_avx2', 'memchr', ('--induct', '--classes', '1')),
    # The alignment loop can test a pointer beyond the end before exiting.
    ('chr_loop_evex512', 'chr_loop_evex512', 'memchr_large', ('--induct', '--classes', '256', '--align', '1')),
    ('chr_scan_evex512', 'chr_scan_evex512', 'memchr_large', ('--induct', '--classes', '64', '--align', '1')),
    ('cmp_scan_evex512', 'cmp_scan_evex512', 'memcmp_large', ('--induct', '--classes', '64', '--align', '1')),
    ('truffle_scan32_avx2_jcc', 'avx2_jcc.truffle_scan32_jcc', 'truffle_scan32', ('--induct', '--classes', '1')),
    ('copy_no_loop_sse2', 'copy_no_loop_sse2', 'copy_no', ('--induct', '--class-lo', '9', '--align', '0')),
    ('copy_no_loop_avx2', 'copy_no_loop_avx2', 'copy_no', ('--induct', '--class-lo', '9', '--align', '0')),
    ('copy_no_ls_evex512', 'copy_no_ls_evex512', 'copy_no', ('--induct', '--classes', '1')),
    ('copy_no_rep_sse2', 'copy_no_rep_sse2', 'copy_no', ('--induct', '--classes', '1')),
    ('copy_no_rep_avx2', 'copy_no_rep_avx2', 'copy_no', ('--induct', '--classes', '1')),
    ('copy_no_nt_avx2', 'copy_no_nt_avx2', 'copy_no', ('--induct', '--classes', '1')),
    ('copy_no_nt2_avx2', 'copy_no_nt2_avx2', 'copy_no', ('--induct', '--classes', '1')),
    ('copy_no_nt2_evex512', 'copy_no_nt2_evex512', 'copy_no', ('--induct', '--classes', '1')),
    ('copy_of_loop_avx2', 'copy_of_loop_avx2', 'copy_of', ('--induct', '--classes', '1')),
    ('copy_of_rep_sse2', 'copy_of_rep_sse2', 'copy_of', ('--induct', '--classes', '1')),
    ('copy_of_nt_avx2', 'copy_of_nt_avx2', 'copy_of', ('--induct', '--classes', '1')),
    ('copy_ob_loop_evex', 'copy_ob_loop_evex', 'copy_ob', ('--induct', '--classes', '1')),
    ('copy_ob_nt_evex512', 'copy_ob_nt_evex512', 'copy_ob', ('--induct', '--classes', '1')),
    ('fill_loop_evex', 'fill_loop_evex', 'fill_large', ('--induct', '--class-lo', '9', '--align', '0')),
    ('fill_rep', 'fill_rep', 'fill_large', ('--induct', '--classes', '1')),
    ('fill_nt_avx2', 'fill_nt_avx2', 'fill_large', ('--induct', '--classes', '1')),
    ('bcmp_scan_sse2', 'bcmp_scan_sse2', 'bcmp_scan', ('--induct', '--classes', '1')),
    ('bcmp_scan_avx2', 'bcmp_scan_avx2', 'bcmp_scan', ('--induct', '--classes', '1')),
    ('bcmp_scan_evex', 'bcmp_scan_evex', 'bcmp_scan', ('--induct', '--classes', '1')),
    ('bcmp_scan_evex512', 'bcmp_scan_evex512', 'bcmp_scan', ('--induct', '--classes', '1')),
    ('derived_mempcpy', 'str_mempcpy', 'mempcpy', ('--induct', '--classes', '1')),
    ('derived_strlcpy', 'str_strlcpy', 'strlcpy', ('--induct', '--classes', '1')),
    ('derived_bzero', 'str_bzero', 'bzero', ('--induct', '--classes', '1')),
    # Substring search (memmem/strstr): SIMD prefilters, page-bounded scanning,
    # maximal_suffix, and two_way (with the Crochemore-Perrin CFT axiom).
    ('strstr_chr', 'strstr_chr', 'strstr_chr', ('--induct', '--classes', '1')),
    ('maximal_suffix', 'maximal_suffix', 'maximal_suffix', ('--induct', '--classes', '1')),
    ('two_way_memmem', 'two_way', 'two_way_memmem', ('--induct', '--classes', '1')),
    ('memmem_scan_sse2', 'memmem_scan_sse2', 'memmem_scan', ('--induct', '--classes', '1')),
    ('memmem_long_sse2', '_SKN6strstr11memmem_longIA4sse2EEPKhmPKhm', 'memmem_long', ('--induct', '--classes', '1')),
    ('strstr_page_scan_sse2', '_SKN6strstr16strstr_page_scanIA4sse2EEPKhPKhmmm', 'strstr_page_scan', ('--induct', '--classes', '1')),
    ('strstr_long_avx2', '_SKN6strstr11strstr_longIA4avx2EEPKhPKh', 'strstr_long', ('--induct', '--classes', '1')),
    ('strstr_scan_sse2', 'strstr_scan_sse2', 'strstr_scan', ('--induct', '--classes', '1')),
)


def deps(spec, config):
    if spec == 'strcat' and config in ('avx2', 'avx2_jcc'):
        return ('strlen_tail', 'strcpy', 'strcpy_long')
    if spec == 'strspn' and config in TRUFFLE:
        return ('truffle_scan32',)
    if spec == 'strcspn' and config in TRUFFLE:
        return ('truffle_scan32', 'strlen')
    return DEPS.get(spec, ())


def order():
    out, todo = [], list(FUNCS)
    while todo:
        spec = next(x for x in todo if all(d in out for c in configs(x) for d in deps(x, c)))
        out.append(spec)
        todo.remove(spec)
    return out


def configs(spec):
    return [c for c in CONFIGS if c in FUNCS[spec]]


def priority(spec, config):
    return 10 * (len(SLOW) - SLOW.index(spec)) + CONFIGS.index(config)


def name(spec, config, k=None):
    return '%s_%s' % (spec, config) if k is None else '%s_%s_%d' % (spec, config, k)
