#!/usr/bin/env python3
"""The lab: build the bench, run it, and read the table out of what it printed.

    dev/lab/lab.py build                      # .build/lab/bench and its workload
    dev/lab/lab.py run --tag t1               # the whole plan, .lab/t1/out.txt
    dev/lab/lab.py run --tag t1 --only validate,trace --slots memcpy,strlen
    dev/lab/lab.py run --tag s1 --only trace --selftest --slots memcpy,chr.5
    dev/lab/lab.py report .lab/t1/out.txt     # the host, the validation, the acceptance
    dev/lab/lab.py solve .lab/t1/out.txt      # compare the decisions with the generated dispatch
    dev/lab/lab.py compare t1 t2              # local tags or multi-host results from run.py
"""
import argparse
import hashlib
import json
import math
import os
import re
import shutil
import statistics
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / '.build/lab'
RUNS = ROOT / '.lab'

# Default CPU on local; workers default to 'auto' (every physical core of the
# same cache/core type plus its SMT sibling).
LOCAL_CPU = 2
LOCAL_WORKERS = 'auto'



def shell(cmd, **kw):
    return subprocess.run([str(x) for x in cmd], check=True, **kw)


def clang():
    """The name as it is in PATH: clang is a link to llvm's multicall binary, and
    that binary takes the name it was called by for the tool to be."""
    path = shutil.which('clang') or shutil.which('cc')

    if not path:
        raise SystemExit('no clang in PATH: the bench needs a C compiler, the library does not')
    return Path(path)


def clang_tool(name):
    return shutil.which(name) or str(Path(os.path.realpath(clang())).parent / name)


def clang_includes():
    res = subprocess.run([str(clang()), '-print-resource-dir'], capture_output=True, text=True)
    cands = []
    if res.returncode == 0 and res.stdout.strip():
        cands.append(Path(res.stdout.strip()) / 'include')
    cands.append(Path(os.path.realpath(clang())).parent.parent / 'share/include')
    for path in cands:
        if (path / 'immintrin.h').exists():
            return path
    raise SystemExit("%s has no immintrin.h: cannot find clang's own headers" % cands[-1])


def resolve_sysroot(explicit=''):
    if explicit:
        path = Path(explicit).resolve()
        if not (path / 'usr/lib/libc.a').exists():
            raise SystemExit('%s has no usr/lib/libc.a' % path)
        return path
    sys.path.insert(0, str(HERE))
    import arch
    return arch.ensure_sysroot(BUILD / 'sysroot', BUILD / 'pkgs')


def resolve_libsz(explicit='', sysroot=None):
    if explicit:
        path = Path(explicit).resolve()
        if not path.is_file():
            raise SystemExit('%s does not exist' % path)
        return path
    sys.path.insert(0, str(HERE))
    import sz as sz_mod
    pkg = sz_mod.fetch_tarball(BUILD / 'pkgs' / sz_mod.SZ_TARBALL)
    sz_dir = BUILD / 'stringzilla'
    if not (sz_dir / 'include/stringzilla/stringzilla.h').is_file():
        sz_mod.extract_headers(pkg, sz_dir)
    out = BUILD / 'libsz.a'
    if not out.is_file():
        sz_mod.build_archive(sysroot or resolve_sysroot(), sz_dir, out)
    return out


def extra_linux_headers(sysroot):
    if (sysroot / 'usr/include/linux/errno.h').exists():
        return None
    named = os.environ.get('STR_LINUX_HEADERS')
    found = [Path(named)] if named else sorted(Path('/ix/store').glob('*-lib-linux-headers/include'))
    for path in found:
        if (path / 'linux/errno.h').exists() and (path / 'asm/errno.h').exists():
            return path
    raise SystemExit("cannot find the kernel's user headers; point STR_LINUX_HEADERS at an include directory")


def text_symbols(obj):
    """Every function of the object by its offset in the one .text the library
    is. The kernels are local symbols: nothing outside names them, so the bench
    cannot link against them, and this is how it has their names."""
    dev_dir = str(ROOT / 'dev')
    if dev_dir not in sys.path:
        sys.path.insert(0, dev_dir)
    from opt import mangle
    out = subprocess.run([clang_tool('llvm-readelf'), '--symbols', str(obj)], capture_output=True, text=True, check=True).stdout
    symbols = {}
    for idx, line in enumerate(out.splitlines()):
        parts = line.split()

        if len(parts) >= 8 and parts[3] == 'FUNC' and parts[6] == '1':
            symbols.setdefault(int(parts[1], 16), []).append((parts[4], idx, parts[7]))

    def sym_key(item):
        bind, idx, n = item
        dm = mangle.demangle(n)
        if dm is not None:
            return (int(bind != 'GLOBAL'), int(not dm.kernel), int(dm.bundle is not None), int(dm.jcc), idx)
        jcc = n.startswith('jcc.') or n.endswith('_jcc')
        dotted = '.' in n
        return (int(bind != 'GLOBAL'), 0, int(dotted), int(jcc), idx)

    return {at: mangle.logical_name(min(names, key=sym_key)[2]) for at, names in symbols.items()}


def read_elf_layout(binary):
    """Return (sections, symbols) from a linked ELF binary via llvm-readelf.

    sections: {name: (vaddr, file_off, size, align, flags)}
    symbols:  {name: (vaddr, size, stype)}
    """
    readelf = clang_tool('llvm-readelf')
    sec_out = subprocess.run([readelf, '--sections', '--wide', str(binary)], capture_output=True, text=True, check=True).stdout
    sections = {}
    for line in sec_out.splitlines():
        m = re.match(r'\s*\[\s*\d+\]\s+(\S+)\s+\S+\s+([0-9a-f]+)\s+([0-9a-f]+)\s+([0-9a-f]+)\s+[0-9a-f]+\s+(\S*)\s+\d+\s+\d+\s+(\d+)', line)
        if m:
            sections[m.group(1)] = (int(m.group(2), 16), int(m.group(3), 16), int(m.group(4), 16), int(m.group(6)), m.group(5))

    sym_out = subprocess.run([readelf, '--symbols', '--wide', str(binary)], capture_output=True, text=True, check=True).stdout
    symbols = {}
    for line in sym_out.splitlines():
        parts = line.split()
        if len(parts) >= 8 and parts[3] in ('FUNC', 'OBJECT') and parts[6] not in ('UND', 'ABS'):
            size = int(parts[2], 16) if parts[2].startswith('0x') else int(parts[2])
            symbols[parts[7]] = (int(parts[1], 16), size, parts[3])
    return sections, symbols


BENCH_HOT_FNS = ('replay', 'class_run_arm_body', 'run_accept_one', 'trace_run_arm_current', 'compare_pair')
BENCH_JCC_FNS = ('replay', 'class_run_arm_body')
GLIBC_HOT_FNS = (
    '__strlen_evex', '__strcmp_evex', '__memmove_evex_unaligned_erms',
    '__memset_evex_unaligned_erms', '__memcmp_evex_movbe', '__strcspn_sse42',
)


def verify_bench_binary(binary):
    """Enforce static section/symbol alignment and JCC-boundary invariants on bench.

    Guarantees glibc (.text.libc) is page-aligned ahead of bench.o and libstr.a,
    hot harness loops are 64B-aligned with zero Skylake 32B branch-boundary
    crossings, libstr .text starts on a 4 KiB page, and str_table is 64B-aligned.
    """
    dev_dir = str(ROOT / 'dev')
    if dev_dir not in sys.path:
        sys.path.insert(0, dev_dir)
    import x86
    from opt import asm

    sections, symbols = read_elf_layout(binary)
    if '.text.libc' not in sections or '.text' not in sections:
        raise ValueError('%s: missing .text.libc or .text section' % binary)
    libc_va, _, libc_sz, libc_al, libc_fl = sections['.text.libc']
    text_va, text_off, text_sz, text_al, text_fl = sections['.text']
    if 'X' not in libc_fl or libc_va % 4096 != 0 or libc_al < 4096:
        raise ValueError('%s: .text.libc not 4K-aligned executable (%#x, align=%d, flags=%s)' % (binary, libc_va, libc_al, libc_fl))
    if 'X' not in text_fl or text_va % 4096 != 0 or text_al < 4096:
        raise ValueError('%s: .text not 4K-aligned executable (%#x, align=%d, flags=%s)' % (binary, text_va, text_al, text_fl))
    if libc_va + libc_sz > text_va:
        raise ValueError('%s: .text.libc (%#x..%#x) does not precede .text (%#x)' % (binary, libc_va, libc_va + libc_sz, text_va))
    if '.text.sz' in sections:
        sz_va, _, sz_sz, sz_al, sz_fl = sections['.text.sz']
        if 'X' not in sz_fl or sz_va % 4096 != 0 or sz_al < 4096:
            raise ValueError('%s: .text.sz not 4K-aligned executable (%#x, align=%d, flags=%s)' % (binary, sz_va, sz_al, sz_fl))
        if sz_va < libc_va + libc_sz or sz_va + sz_sz > text_va:
            raise ValueError('%s: .text.sz (%#x..%#x) not between .text.libc and .text' % (binary, sz_va, sz_va + sz_sz))

    for name in ('str_memcpy', 'str_table', *BENCH_HOT_FNS, *GLIBC_HOT_FNS):
        if name not in symbols:
            raise ValueError('%s: missing expected symbol %s' % (binary, name))

    libstr_va = symbols['str_memcpy'][0]
    table_va = symbols['str_table'][0]
    if libstr_va % 4096 != 0:
        raise ValueError('%s: str_memcpy not 4K-aligned (%#x)' % (binary, libstr_va))
    if table_va % 64 != 0:
        raise ValueError('%s: str_table not 64B-aligned (%#x)' % (binary, table_va))

    for name in GLIBC_HOT_FNS:
        va = symbols[name][0]
        if not (libc_va <= va < libc_va + libc_sz):
            raise ValueError('%s: glibc %s (%#x) outside .text.libc (%#x..%#x)' % (binary, name, va, libc_va, libc_va + libc_sz))
        if va % 64 != 0:
            raise ValueError('%s: glibc %s not 64B-aligned (%#x)' % (binary, name, va))

    for name in BENCH_HOT_FNS:
        va = symbols[name][0]
        if not (text_va <= va < libstr_va):
            raise ValueError('%s: bench %s (%#x) not in bench slice (%#x..%#x)' % (binary, name, va, text_va, libstr_va))
        if va % 64 != 0:
            raise ValueError('%s: bench %s not 64B-aligned (%#x)' % (binary, name, va))

    raw = Path(binary).read_bytes()
    jcc_flows = frozenset({'ConditionalBranch', 'UnconditionalBranch', 'Call', 'IndirectCall', 'Return', 'IndirectBranch'})
    for name in BENCH_JCC_FNS:
        va, sz, _ = symbols[name]
        off = text_off + (va - text_va)
        insns = x86.decode(raw[off:off + sz], va)
        for i, ins in enumerate(insns):
            if ins['flow'] in jcc_flows:
                lo, end = ins['offset'], ins['offset'] + ins['len']
                jlo = insns[i - 1]['offset'] if (ins['flow'] == 'ConditionalBranch' and i and insns[i - 1]['mnemonic'] in asm.FUSIBLE) else lo
                if jlo // 32 != end // 32:
                    raise ValueError('%s: %s has 32B branch-boundary crossing at %#x..%#x (%s)' % (binary, name, jlo, end, ins['gas']))

    return {'sections': sections, 'symbols': symbols}


def link_static(sysroot, binary, source, archive, flags=(), extra_sources=(), extra_archives=()):
    """Link a native bench or dispatch probe with the lab's static libc."""
    inc_flags = ['-isystem', clang_includes(), '-isystem', sysroot / 'usr/include']
    extra_hdr = extra_linux_headers(sysroot)
    if extra_hdr is not None:
        inc_flags += ['-isystem', extra_hdr]
    lib = sysroot / 'usr/lib'
    shell([clang(), '-O2', '-std=gnu11', '-march=x86-64', '-falign-functions=64',
           '-mllvm', '-x86-align-branch-boundary=32',
           '-mllvm', '-x86-align-branch=fused+jcc+jmp+call+ret+indirect',
           '-fno-builtin', '-fno-stack-protector', '-fno-strict-aliasing', '-Wall', '-Wextra',
           '-Wno-unused-parameter', '-Wno-cast-function-type', '-nostdinc', *inc_flags,
           '-I', HERE, *flags, '-static', '-nostdlib', '-fuse-ld=lld',
           '-Wl,-T,%s' % (HERE / 'bench.lds'),
           lib / 'crt1.o', lib / 'crti.o', source, HERE / 'stubs.c',
           lib / 'libc.a', lib / 'libm-2.43.a', *extra_archives, archive, *extra_sources, lib / 'crtn.o', '-o', binary])


def build(args):
    global BUILD
    BUILD = Path(args.out).resolve() if args.out else BUILD
    BUILD.mkdir(parents=True, exist_ok=True)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import sigs as sigs_mod
    sysroot = resolve_sysroot(getattr(args, 'sysroot', ''))
    libsz = resolve_libsz(getattr(args, 'libsz', ''), sysroot=sysroot)
    archive = Path(args.libstr).resolve() if getattr(args, 'libstr', '') else (BUILD / 'libstr.a')
    if not getattr(args, 'libstr', ''):
        print('library: %s' % archive)
        cmd_cc = [sys.executable, ROOT / 'dev/strcc.py', ROOT, '-D', 'STR_TEST', '-o', archive, '--out', BUILD / 'post']
        includes = list(getattr(args, 'includes', ()))
        if not includes and not (ROOT / 'configs.sk').exists():
            cfg_sk = BUILD / 'configs.sk'
            rcmd = [sys.executable, ROOT / 'dev/rules.py']
            if getattr(args, 'bootstrap', False):
                rcmd.append('--bootstrap')
            rcmd.append(cfg_sk)
            shell(rcmd)
            includes.append(str(cfg_sk))
        for inc in includes:
            cmd_cc += ['-I', str(Path(inc).absolute())]
        if args.profiles:
            cmd_cc += ['--profiles', args.profiles]
        if getattr(args, 'variants', ''):
            cmd_cc += ['--variants', str(Path(args.variants).resolve())]
        shell(cmd_cc, stdout=subprocess.DEVNULL)

    workload = BUILD / 'workload.bin'
    workload_in = Path(args.workload_in).resolve() if getattr(args, 'workload_in', '') else None
    if workload_in is not None:
        if workload_in != workload.resolve():
            shutil.copy2(workload_in, workload)
    elif args.workload or not workload.exists():
        shell([sys.executable, HERE / 'workload.py', workload])

    if getattr(args, 'sigs_c', ''):
        sigs_c = Path(args.sigs_c).resolve()
    else:
        sigs_c = BUILD / 'sigs.c'
        manifest, our_info, gl_info, sz_info = sigs_mod.build_manifest(archive, sysroot / 'usr/lib/libc.a', libsz)
        workload_sig = hashlib.sha256(workload.read_bytes()).hexdigest()
        sigs_mod.write_sigs_c(sigs_c, manifest, our_info, gl_info, workload_sig=workload_sig, sz_info=sz_info)
        (BUILD / 'sigs.json').write_text(json.dumps(manifest, indent=2, sort_keys=True) + '\n')
        print('sigs: %d our + %d cpuid + %d glibc + %d sz (code_sig=%s)' % (
            len(manifest['ours']), len(manifest['cpuid']), len(manifest['glibc']), len(manifest['sz']), manifest['code_sig'][:12],
        ))

    binary = BUILD / 'bench'
    link_static(sysroot, binary, HERE / 'bench.c', archive, ['-I', ROOT, '-I', BUILD, '-D', 'STR_TEST'], extra_sources=(sigs_c,), extra_archives=(libsz,))
    verify_bench_binary(binary)
    print('bench: %s' % binary)
    return 0


def run(args):
    binary = BUILD / 'bench'

    if not binary.exists():
        raise SystemExit('%s is not built: run "dev/lab/lab.py build" first' % binary)
    out = RUNS / args.tag
    out.mkdir(parents=True, exist_ok=True)
    phases = ['--' + x for x in args.only.split(',')] if args.only else []
    cmd = [binary, '--workload', BUILD / 'workload.bin', '--cpu', str(args.cpu), '--workers', args.workers,
           '--smt', '1' if args.smt else '0', '--parallel', '1' if args.parallel else '0', *phases]

    if args.slots:
        cmd += ['--slots', args.slots]

    if args.selftest:
        cmd += ['--selftest']

    if args.verbose:
        cmd += ['--verbose']
    started = time.time()
    (out / 'run.json').write_text(json.dumps({
        'commit': subprocess.run(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], capture_output=True, text=True).stdout.strip(),
        'dirty': bool(subprocess.run(['git', '-C', str(ROOT), 'status', '--short'], capture_output=True, text=True).stdout.strip()),
        'bench': hashlib.sha256(binary.read_bytes()).hexdigest(),
        'workload': hashlib.sha256((BUILD / 'workload.bin').read_bytes()).hexdigest(),
        'command': [str(x) for x in cmd],
        'started': time.strftime('%Y-%m-%dT%H:%M:%S%z'),
    }, indent=2) + '\n')
    print(' '.join(str(x) for x in cmd))
    with open(out / 'out.txt', 'w') as sink, open(out / 'err.txt', 'w') as errors:
        code = subprocess.run([str(x) for x in cmd], stdout=sink, stderr=errors).returncode
    print('%s: %d lines in %.0f s, exit %d' % (out / 'out.txt', sum(1 for _ in open(out / 'out.txt')), time.time() - started, code))
    return code


def parse(path):
    """The output is a line a measurement, the kind first and key=value after."""
    import objective
    lines = []
    for line in objective.read_text(path).splitlines():
        parts = line.split(' ')

        if not parts or len(parts[0]) != 1:
            continue
        fields = dict(p.split('=', 1) for p in parts[1:] if '=' in p)
        fields['kind'] = parts[0]
        fields['rest'] = ' '.join(p for p in parts[1:] if '=' not in p)
        lines.append(fields)
    return lines


def pct(fields, key):
    return float(fields[key]) / 1e4


GRID_FAMILIES = frozenset({'copy_no', 'copy_of', 'copy_ob', 'fill', 'cmp', 'chr'})
ROLLUP_METRICS = GRID_FAMILIES | frozenset({'geomean'})


def _cell_kind(what):
    if what in ROLLUP_METRICS:
        return 'rollup'
    if '.' in what:
        fam, tail = what.split('.', 1)
        if fam in GRID_FAMILIES and tail.isdigit():
            return 'grid'
        if fam in ('prim', 'derived'):
            return 'prim'
    return 'trace'


def cell_lag_stats(metrics, z=2.0, kind='all'):
    """Compute minimax (worst single-cell) lag vs glibc across atomic acceptance cells."""
    rows = []
    for what, samples in sorted(metrics.items()):
        ck = _cell_kind(what)
        if ck == 'rollup':
            continue
        if kind != 'all' and ck != kind:
            continue
        net, log_r, se = _summary(samples)
        raw = 100.0 * math.expm1(log_r / 100.0)
        lcb = max(0.0, 100.0 * math.expm1((log_r - z * se) / 100.0))
        rows.append({
            'what': what,
            'kind': ck,
            'lcb': lcb,
            'raw': raw,
            'net': net,
            'log_r': log_r,
            'se': se,
            'slower': lcb > 0.0,
        })
    rows.sort(key=lambda r: (-r['lcb'], -r['raw'], r['what']))
    slower = sum(1 for r in rows if r['slower'])
    sum_lcb = sum(r['lcb'] for r in rows if r['slower'])
    worst = rows[0] if rows else None
    worst_raw = max(rows, key=lambda r: (r['raw'], r['what'])) if rows else None
    return {
        'kind': kind,
        'z': z,
        'total': len(rows),
        'slower': slower,
        'max_lcb': worst['lcb'] if worst else 0.0,
        'max_raw': max(0.0, worst_raw['raw']) if worst_raw else 0.0,
        'sum_lcb': sum_lcb,
        'worst': worst,
        'worst_raw': worst_raw,
        'rows': rows,
    }


def fleet_lag_summary(host_data, z=2.0, kind='all'):
    """Aggregate cell_lag_stats across multiple hosts into per-host and fleet-wide worst-cell lag."""
    per_host = {h: cell_lag_stats(d['metrics'], z=z, kind=kind) for h, d in sorted(host_data.items())}
    all_rows = [dict(r, host=h) for h, st in per_host.items() for r in st['rows']]
    all_rows.sort(key=lambda r: (-r['lcb'], -r['raw'], r['host'], r['what']))
    worst = all_rows[0] if all_rows else None
    worst_raw = max(all_rows, key=lambda r: (r['raw'], r['host'], r['what'])) if all_rows else None
    out = {
        'kind': kind,
        'z': z,
        'per_host': per_host,
        'total': sum(st['total'] for st in per_host.values()),
        'slower': sum(st['slower'] for st in per_host.values()),
        'max_lcb': worst['lcb'] if worst else 0.0,
        'max_raw': max(0.0, worst_raw['raw']) if worst_raw else 0.0,
        'sum_lcb': sum(st['sum_lcb'] for st in per_host.values()),
        'worst': worst,
        'worst_raw': worst_raw,
        'rows': all_rows,
    }
    if kind == 'all':
        out['grid'] = fleet_lag_summary(host_data, z=z, kind='grid')
    return out


def report(args):
    lines = parse(args.out)
    host = next((x for x in lines if x['kind'] == 'H'), None)

    if not host:
        raise SystemExit('%s has no host line' % args.out)
    cbytes = int(host.get('class_bytes', host.get('grid_bytes', 0)))
    print('host: facts %s, configuration %s, %s calls a replay, %s replays a run, class %s MiB a run'
          % (host['facts'], host['config'], host['calls'], host['iters'], cbytes // (1 << 20)))
    print('      %s calls in %s blocks drawn for the classes the mixed trace hardly enters' % (host.get('block_calls', '?'), host.get('blocks', '?')))
    print('      measured on CPU %s, %s phys cores, %s SMT loaders (%s total loaders, parallel=%s)'
          % (host['cpu'], host.get('phys', '?'), host.get('smt', '?'), host['loaders'], host.get('parallel', '?')))
    glibc = next((x for x in lines if x['kind'] == 'G'), None)

    if glibc:
        where = ', '.join('%s %s' % (k, v) for k, v in sorted(glibc.items()) if v.startswith('0x'))
        print('glibc: its own startup dispatched it; the bench reaches it through these stubs: %s' % where)
    bad = [x for x in lines if x['kind'] == 'V' and 'WRONG' in x['rest']]
    done = next((x for x in lines if x['kind'] == 'V' and 'bad' in x), None)

    if done:
        print('validation: %s wrong of everything the host can run' % done['bad'])

    for x in bad:
        print('  WRONG: %s %s' % (x.get('slot', x.get('kernel')), x.get('cand', x.get('class'))))
    accepts = [x for x in lines if x['kind'] == 'A']

    if accepts:
        by_what = {}
        for x in accepts:
            by_what.setdefault(x.get('what', 'cut'), []).append(x)
        print('acceptance (ours vs glibc, net of noop stand, under full A/B load):')
        for what, rows in by_what.items():
            last = rows[-1]
            se_str = ' SE=%.3f%%' % pct(last, 'se_ppm') if 'se_ppm' in last else ''
            print('  %-14s %+7.2f%% net (%+7.2f%% raw%s), %-12s after %3s runs (ours %s, glibc %s, stand %s ns)'
                  % (what, pct(last, 'net_ppm'), 100 * math.expm1(pct(last, 'ratio_ppm') / 100), se_str, last['verdict'], last['runs'],
                     last['ours_ns'], last['glibc_ns'], last['stand_ns']))
        rep_metrics = {
            what: [(pct(rows[-1], 'net_ppm'), pct(rows[-1], 'ratio_ppm'),
                    pct(rows[-1], 'se_ppm') if 'se_ppm' in rows[-1] else 0.0)]
            for what, rows in by_what.items()
        }
        lag_all = cell_lag_stats(rep_metrics, z=2.0)
        if lag_all['total']:
            w = lag_all['worst']
            w_str = '%s (%+.2f%% raw ±%.2f%%)' % (w['what'], w['raw'], w['se']) if w else '-'
            print('max lag vs glibc (z=2.0): max_lcb=%+.2f%%, max_raw=%+.2f%%, slower=%d/%d, sum_lcb=%+.2f%% | worst: %s'
                  % (lag_all['max_lcb'], lag_all['max_raw'], lag_all['slower'], lag_all['total'], lag_all['sum_lcb'], w_str))

    # Print WLS tournament summary vs glibc and vs StringZilla when T-pairs are present.
    dev_dir = str(ROOT / 'dev')
    if dev_dir not in sys.path:
        sys.path.insert(0, dev_dir)
    if str(HERE) not in sys.path:
        sys.path.insert(0, str(HERE))
    import objective
    import rules
    run_obj = objective.Run(Path(args.out))
    if run_obj.pairs:
        src = rules.Sources(ROOT)
        shipped = shipped_for_host(host, lines, args.out)
        hosts_w, _, wls_all, vs_glibc = objective.machine_wls_full([run_obj], src.bits, z=2.0)
        m = next(iter(hosts_w))
        sz_deltas, gl_deltas = [], []
        by_grp_sz, by_grp_gl = {}, {}
        sz_losses = []
        for slot in sorted(run_obj.pairs):
            pick = objective.strip_jcc(shipped.get(slot, ''))
            row_gl = vs_glibc[m].get(slot, {})
            if pick not in row_gl:
                continue
            grp = slot.split('.')[0] if '.' in slot else 'small'
            dg, seg, lcbg = row_gl[pick]
            gl_deltas.append((dg, seg, lcbg))
            by_grp_gl.setdefault(grp, []).append(dg)
            sz_name = next((c for c in row_gl if objective.is_sz(c)), None)
            if sz_name is not None:
                dsz, sesz, _ = row_gl[sz_name]
                # Direct WLS delta str vs StringZilla (cost[pick] - cost[sz]) via pooled pair graph
                # approximated from vs_glibc difference; exact SE comes from WLS variance.
                rel_sz = dg - dsz
                sz_deltas.append((rel_sz, slot, pick, sz_name, dg, dsz))
                by_grp_sz.setdefault(grp, []).append(rel_sz)
                if rel_sz > 0.02:
                    sz_losses.append((rel_sz, slot, pick, dg, dsz))
        if gl_deltas:
            gm_gl = 100.0 * math.expm1(sum(x[0] for x in gl_deltas) / len(gl_deltas))
            w_gl = sum(1 for d, se, _ in gl_deltas if se > 0 and d / se <= -2.0)
            l_gl = sum(1 for _, _, lcb in gl_deltas if lcb > 0.0)
            t_gl = len(gl_deltas) - w_gl - l_gl
            print('tournament vs glibc (%d slots): geomean %+.2f%% (%dW/%dT/%dL)' % (len(gl_deltas), gm_gl, w_gl, t_gl, l_gl))
            print('  by group: ' + '  '.join(
                '%s=%+.2f%%' % (g, 100.0 * math.expm1(sum(xs) / len(xs)))
                for g, xs in sorted(by_grp_gl.items())
            ))
        if sz_deltas:
            gm_sz = 100.0 * math.expm1(sum(x[0] for x in sz_deltas) / len(sz_deltas))
            print('tournament vs StringZilla (%d slots): geomean %+.2f%%' % (len(sz_deltas), gm_sz))
            print('  by group: ' + '  '.join(
                '%s=%+.2f%%' % (g, 100.0 * math.expm1(sum(xs) / len(xs)))
                for g, xs in sorted(by_grp_sz.items())
            ))
            for rel_sz, slot, pick, dg, dsz in sorted(sz_losses, reverse=True)[:8]:
                print('  slower than SZ: %-14s %+6.2f%% (ours=%s %+.1f%% vs glibc, SZ %+.1f%% vs glibc)' % (
                    slot, 100.0 * math.expm1(rel_sz), pick, 100.0 * math.expm1(dg), 100.0 * math.expm1(dsz),
                ))
    return 0


def shipped_for_host(host, lines, path=''):
    """Evaluate the induced if-tree solver for the host described in bench output lines."""
    dev_dir = str(ROOT / 'dev')
    if dev_dir not in sys.path:
        sys.path.insert(0, dev_dir)
    import objective
    import rules
    src, _, _, model, _, _ = rules.decide(ROOT)
    raw_bits = int(host.get('facts', '0'), 0)
    meta = {x['key']: x['value'] for x in lines if x['kind'] == 'F' and 'key' in x and 'value' in x}
    missing = [k for k in objective.REQUIRED_META if k not in meta or meta[k] == '']
    if not raw_bits or missing:
        raise SystemExit('%s: missing required CPUID metadata (%s)' % (
            path or '<bench>', ', '.join((['facts'] if not raw_bits else []) + missing),
        ))
    bits = {name for name, val in src.bits.items() if raw_bits & val}
    if int(meta['fsrm']):
        bits.add('FSRM')
    if int(meta['fsrs']):
        bits.add('FSRS')
    if int(meta['fzrm']):
        bits.add('FZRM')
    if int(meta['l3_incl']):
        bits.add('L3_INCL')
    is_intel = meta.get('vendor') == '0x756e6547:0x49656e69:0x6c65746e'
    if is_intel:
        bits.add('INTEL')
    l3_share_kb = objective.l3_share_kb_of(
        int(meta['l2_kb']), int(meta['l3_kb']), int(meta['l3_sharing']), int(meta['ecx1'], 0),
        is_intel=is_intel,
    )
    h = {
        'bits': frozenset(bits),
        'l1_log2': objective.log2_kb_bytes(int(meta['l1d_kb']), 15),
        'l2_log2': objective.log2_kb_bytes(int(meta['l2_kb']), 18),
        'l3_log2': objective.log2_kb_bytes(int(meta['l3_kb']), 24),
        'l3_share_log2': objective.log2_kb_bytes(l3_share_kb, 20),
    }
    return rules.predict_host(src, model, h)


def solve(args):
    lines = parse(args.out)
    host = next((x for x in lines if x['kind'] == 'H'), None)
    winners = {x['slot']: x for x in lines if x['kind'] == 'W'}
    plan = {x['slot']: x for x in lines if x['kind'] == 'C'}

    if not host:
        raise SystemExit('%s has no host line' % args.out)
    shipped = shipped_for_host(host, lines, args.out)
    skipped = {x['slot']: x for x in lines if x['kind'] == 'S'}
    groups = {'agree': [], 'differ': [], 'undecided': [], 'undecided-differ': [], 'forced': [], 'dead': [], 'left': []}

    for slot in sorted(plan) or sorted(winners):
        cands = plan.get(slot, {}).get('cands', '').split(',')
        was = shipped.get(slot, '-')
        line = winners.get(slot)
        where = (line or plan.get(slot, {})).get('where', '?')

        if line and line.get('decided') == line.get('challengers'):
            groups['agree' if was == line['winner'] else 'differ'].append((slot, was, line['winner'], where))
        elif line:
            part = '%s/%s' % (line.get('decided', '?'), line.get('challengers', '?'))
            groups['undecided' if was == line['winner'] else 'undecided-differ'].append((slot, was, line['winner'], where + ' ' + part))
        elif slot in skipped:
            groups['dead'].append((slot, was, '-', 'entered %s times by the trace, %s by its block'
                                   % (skipped[slot].get('reach', '?'), skipped[slot].get('focus', '?'))))
        elif len(cands) == 1 and cands[0] not in ('', '-'):
            groups['forced'].append((slot, was, cands[0], where))
        else:
            groups['left'].append((slot, was, '-', where))
    tested = sum(len(groups[k]) for k in ('agree', 'differ', 'undecided', 'undecided-differ'))
    where_count = {}
    for name in ('agree', 'differ', 'undecided', 'undecided-differ'):
        for slot, was, winner, where in groups[name]:
            key = where.split(' ')[0]
            where_count[key] = where_count.get(key, 0) + 1
    print('%s, %s: %d slots measured of %d the plan has' % (args.out, host['config'], tested, len(plan)))
    print('  on the mixed trace %d, boosted %d, focus %d, grid %d'
          % (where_count.get('trace', 0), where_count.get('boost', 0), where_count.get('focus', 0), where_count.get('grid', 0)))
    print('  %d the test settled against every challenger, %d of those as the dispatch model predicts'
          % (len(groups['agree']) + len(groups['differ']), len(groups['agree'])))
    print('  %d where some candidates were within what the bench resolves, %d of those differ from the dispatch model'
          % (len(groups['undecided']) + len(groups['undecided-differ']), len(groups['undecided-differ'])))
    print('  %d no call of this configuration enters, so whatever stands there is never called; %d with one candidate, %d the plan has and this run did not reach'
          % (len(groups['dead']), len(groups['forced']), len(groups['left'])))

    for name in ('differ', 'undecided-differ', 'dead') + (('agree', 'undecided') if args.verbose else ()):
        for slot, was, winner, where in groups[name]:
            print('  %-11s %-14s %-26s model predicts %s (%s)' % (name, slot, winner, was, where))
    return 0


def _tag_hosts(tag):
    path = Path(tag)
    if not path.is_dir():
        path = RUNS / tag
    if not path.is_dir():
        raise SystemExit('cannot find tag/dir %s' % tag)
    if (path / 'out.txt').is_file():
        return {'local': path}
    return {p.name: p for p in path.iterdir() if p.is_dir()}


def _load_tag_host(hdir):
    files = sorted(
        hdir.glob('r*/out.txt'),
        key=lambda p: (0, int(p.parent.name[1:])) if p.parent.name[1:].isdigit() else (1, p.parent.name),
    )
    if not files and (hdir / 'out.txt').exists():
        files = [hdir / 'out.txt']
    metrics = {}
    govs, khzs, workloads = set(), [], set()
    for f in files:
        meta = f.with_name('run.json')
        if meta.is_file():
            saved = json.loads(meta.read_text())
            digest = saved.get('workload_sha256') or saved.get('workload')
            if digest:
                workloads.add(digest)
        lines = parse(f)
        last = {}
        for x in lines:
            if x['kind'] == 'V' and ('WRONG' in x['rest'] or int(x.get('bad', '0'))):
                raise SystemExit(f'validation failed in {f}')
            if x['kind'] == 'F' and x.get('key') == 'governor':
                govs.add(x.get('value', '?'))
            elif x['kind'] == 'F' and x.get('key') == 'cur_khz':
                try:
                    khzs.append(int(x.get('value', '0')))
                except ValueError:
                    pass
            elif x['kind'] == 'A':
                last[x.get('what', 'cut')] = x
        for what, kv in last.items():
            metrics.setdefault(what, []).append((
                int(kv['net_ppm']) / 1e4,
                int(kv['ratio_ppm']) / 1e4,
                int(kv.get('se_ppm', '0')) / 1e4,
            ))
    return {'runs': len(files), 'govs': sorted(govs), 'khz': int(sum(khzs) / len(khzs)) if khzs else 0,
            'workloads': workloads, 'metrics': metrics}


def _summary(samples):
    net, log_ratio, errors = zip(*samples)
    n = len(samples)
    within = math.sqrt(sum(x * x for x in errors)) / n
    between = statistics.stdev(log_ratio) / math.sqrt(n) if n > 1 else 0
    return statistics.mean(net), statistics.mean(log_ratio), max(within, between)


def compare(args):
    ha, hb = _tag_hosts(args.a), _tag_hosts(args.b)
    hosts = [h.strip() for h in args.hosts.split(',') if h.strip()] if args.hosts else sorted(ha.keys() & hb.keys())
    if not hosts:
        raise SystemExit('no common hosts between %s and %s' % (args.a, args.b))
    z = getattr(args, 'z', 2.0)
    loaded_a, loaded_b = {}, {}
    for host in hosts:
        if host not in ha or host not in hb:
            raise SystemExit('missing results for host %s' % host)
        a = _load_tag_host(ha[host])
        b = _load_tag_host(hb[host])
        common = [k for k in a['metrics'] if k in b['metrics']]
        if not common:
            raise SystemExit('no common acceptance measurements for %s' % host)
        loaded_a[host] = a
        loaded_b[host] = b
        print('=== %s (%s: %d runs, %s %d MHz  vs  %s: %d runs, %s %d MHz) ===' % (
            host, args.a, a['runs'], '/'.join(a['govs']) or '?', a['khz'] // 1000,
            args.b, b['runs'], '/'.join(b['govs']) or '?', b['khz'] // 1000,
        ))
        if a['govs'] != b['govs'] or (a['khz'] and b['khz'] and abs(a['khz'] - b['khz']) / max(a['khz'], b['khz']) > 0.10):
            print('  WARNING: governor or clock frequency differs between runs!')
        if len(a['workloads'] | b['workloads']) > 1:
            print('  WARNING: workload hashes differ between runs!')
        print('  %-15s | %9s | %9s | %8s | %9s | %9s | %7s | %s' % (
            'what', 'A net', 'B net', 'delta pp', 'A raw', 'B raw', 'SE log', 'note',
        ))
        print('  ' + '-' * 90)
        for what in common:
            an, ar, se_a = _summary(a['metrics'][what])
            bn, br, se_b = _summary(b['metrics'][what])
            se = math.hypot(se_a, se_b)
            dr = br - ar
            flag = 'FASTER' if dr < -max(0.3, 2.5 * se) else ('SLOWER!' if dr > max(0.3, 2.5 * se) else '')
            print('  %-15s | %+8.2f%% | %+8.2f%% | %+8.2f | %+8.2f%% | %+8.2f%% | %6.2f%% | %s' % (
                what, an, bn, bn - an, 100 * math.expm1(ar / 100), 100 * math.expm1(br / 100), se, flag,
            ))
        la = cell_lag_stats(a['metrics'], z=z)
        lb = cell_lag_stats(b['metrics'], z=z)
        if la['total'] and lb['total']:
            wa = la['worst']['what'] if la['worst'] else '-'
            wb = lb['worst']['what'] if lb['worst'] else '-'
            print('  MAX LAG vs glibc (z=%.1f): max_lcb %+.2f%% -> %+.2f%% (%+.2f pp), slower %d/%d -> %d/%d, sum_lcb %+.2f%% -> %+.2f%% | worst: %s -> %s' % (
                z, la['max_lcb'], lb['max_lcb'], lb['max_lcb'] - la['max_lcb'],
                la['slower'], la['total'], lb['slower'], lb['total'],
                la['sum_lcb'], lb['sum_lcb'], wa, wb,
            ))
    if len(hosts) > 1:
        fa = fleet_lag_summary(loaded_a, z=z)
        fb = fleet_lag_summary(loaded_b, z=z)
        if fa['total'] and fb['total']:
            print('')
            print('=== FLEET MAX LAG vs glibc (%d hosts, z=%.1f) ===' % (len(hosts), z))
            for label, sa, sb in (('all ', fa, fb), ('grid', fa['grid'], fb['grid'])):
                if not sa['total'] or not sb['total']:
                    continue
                wa = ('%s %s' % (sa['worst']['host'], sa['worst']['what'])) if sa['worst'] else '-'
                wb = ('%s %s' % (sb['worst']['host'], sb['worst']['what'])) if sb['worst'] else '-'
                print('  %s: max_lcb %+.2f%% -> %+.2f%% (%+.2f pp), slower %d/%d -> %d/%d, sum_lcb %+.2f%% -> %+.2f%% | worst: %s -> %s' % (
                    label, sa['max_lcb'], sb['max_lcb'], sb['max_lcb'] - sa['max_lcb'],
                    sa['slower'], sa['total'], sb['slower'], sb['total'],
                    sa['sum_lcb'], sb['sum_lcb'], wa, wb,
                ))
    return 0


def lag(args):
    """Report worst-case (minimax) lag vs glibc across all cells of a tag or fleet."""
    if args.fleet or not args.tag:
        dev_dir = str(ROOT / 'dev')
        if dev_dir not in sys.path:
            sys.path.insert(0, dev_dir)
        import rules
        sys.stdout.write(rules.audit_view(ROOT, fleet_dir=args.fleet_dir or None))
        return 0
    ht = _tag_hosts(args.tag)
    hosts = [h.strip() for h in args.hosts.split(',') if h.strip()] if args.hosts else sorted(ht)
    if not hosts:
        raise SystemExit('no hosts found in %s' % args.tag)
    data = {}
    for h in hosts:
        if h not in ht:
            raise SystemExit('missing results for host %s' % h)
        data[h] = _load_tag_host(ht[h])
    fl = fleet_lag_summary(data, z=args.z, kind=args.kind)
    print('=== MAX LAG vs glibc (%s, z=%.1f, kind=%s) ===' % (args.tag, args.z, args.kind))
    print('  %-14s | %4s | %8s | %8s | %8s | %8s | %s' % (
        'host', 'runs', 'slower', 'max_lcb', 'max_raw', 'sum_lcb', 'worst cell',
    ))
    print('  ' + '-' * 88)
    for h, st in sorted(fl['per_host'].items(), key=lambda kv: (-kv[1]['max_lcb'], -kv[1]['max_raw'], kv[0])):
        w = st['worst']
        w_str = '%s (raw %+.2f%% ±%.2f%%)' % (w['what'], w['raw'], w['se']) if w else '-'
        print('  %-14s | %4d | %3d/%-4d | %+7.2f%% | %+7.2f%% | %+7.2f%% | %s' % (
            h[:14], data[h]['runs'], st['slower'], st['total'], st['max_lcb'], st['max_raw'], st['sum_lcb'], w_str,
        ))
    print('  ' + '-' * 88)
    fw = ('%s %s' % (fl['worst']['host'], fl['worst']['what'])) if fl['worst'] else '-'
    fr = ('%s %s' % (fl['worst_raw']['host'], fl['worst_raw']['what'])) if fl['worst_raw'] else '-'
    print('  FLEET MAX LAG: max_lcb=%+.2f%% (%s), max_raw=%+.2f%% (%s), slower=%d/%d, sum_lcb=%+.2f%%' % (
        fl['max_lcb'], fw, fl['max_raw'], fr, fl['slower'], fl['total'], fl['sum_lcb'],
    ))
    slower_rows = [r for r in fl['rows'] if r['slower']]
    if slower_rows and args.top > 0:
        print('')
        print('=== TOP SLOWER CELLS (lcb > 0; %d total, showing top %d) ===' % (len(slower_rows), min(args.top, len(slower_rows))))
        print('  %3s | %-10s | %-15s | %8s | %8s | %6s | %8s' % ('#', 'host', 'cell', 'lcb', 'raw', 'se', 'net'))
        print('  ' + '-' * 72)
        for idx, r in enumerate(slower_rows[:args.top], 1):
            print('  %3d | %-10s | %-15s | %+7.2f%% | %+7.2f%% | %5.2f%% | %+7.2f%%' % (
                idx, r['host'][:10], r['what'][:15], r['lcb'], r['raw'], r['se'], r['net'],
            ))
    if args.fail_above is not None and fl['max_lcb'] > args.fail_above:
        return 1
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest='cmd', required=True)
    b = sub.add_parser('build')
    b.add_argument('--out', default='', help='where the bench and its workload go (default .build/lab)')
    b.add_argument('--sysroot', default='', help='unpacked Arch glibc + linux-api-headers sysroot')
    b.add_argument('-I', dest='includes', action='append', default=[], help='extra module search directory or .sk file for strcc.py')
    b.add_argument('--bootstrap', action='store_true', help='generate capability-prior configs.sk without reading fleet')
    b.add_argument('--libstr', default='', help='pre-built libstr.a archive (with -D STR_TEST) from build.py')
    b.add_argument('--libsz', default='', help='pre-built StringZilla libsz.a archive from build.py')
    b.add_argument('--sigs-c', default='', help='pre-generated sigs.c from dev/lab/sigs.py')
    b.add_argument('--workload-in', default='', help='pre-generated workload.bin from build.py')
    b.add_argument('--workload', action='store_true', help='generate the workload again')
    b.add_argument('--variants', default='', help='JSON file with extra compiler-profile variants for --tune')
    b.add_argument('--profiles', help='use a separate profiles.json for this build')
    r = sub.add_parser('run')
    r.add_argument('--tag', required=True)
    r.add_argument('--cpu', type=int, default=LOCAL_CPU)
    r.add_argument('--workers', default=LOCAL_WORKERS)
    r.add_argument('--smt', type=int, default=1, help='load SMT siblings too (1=yes, 0=no)')
    r.add_argument('--parallel', type=int, default=1, help='run slots in parallel across physical cores (1=yes, 0=no)')
    r.add_argument('--only', default='', help='phases: list, validate, aa, trace, accept, accept-prims, accept-derived')
    r.add_argument('--slots', default='')
    r.add_argument('--selftest', action='store_true', help="every tournament of the run becomes the slot's own A/A")
    r.add_argument('--verbose', action='store_true')
    p = sub.add_parser('report')
    p.add_argument('out')
    s = sub.add_parser('solve')
    s.add_argument('out')
    s.add_argument('--verbose', action='store_true')
    c = sub.add_parser('compare')
    c.add_argument('a', help='baseline tag or directory')
    c.add_argument('b', help='candidate tag or directory')
    c.add_argument('--hosts', default='', help='comma-separated host filter')
    c.add_argument('--z', type=float, default=2.0, help='LCB z-score for max-lag summary')
    lg = sub.add_parser('lag')
    lg.add_argument('tag', nargs='?', default='', help='tag or directory (omit or pass --fleet for fleet WLS audit)')
    lg.add_argument('--fleet', action='store_true', help='audit fleet WLS mode agreement and max lag vs glibc')
    lg.add_argument('--fleet-dir', default='', help='alternate fleet directory for --fleet')
    lg.add_argument('--hosts', default='', help='comma-separated host filter')
    lg.add_argument('--z', type=float, default=2.0, help='LCB z-score (default 2.0)')
    lg.add_argument('--top', type=int, default=25, help='max slower cells to print')
    lg.add_argument('--kind', choices=('all', 'grid', 'prim', 'trace'), default='all')
    lg.add_argument('--fail-above', type=float, default=None, help='exit 1 if fleet max_lcb exceeds this percent')
    args = ap.parse_args()
    return {'build': build, 'run': run, 'report': report, 'solve': solve, 'compare': compare, 'lag': lag}[args.cmd](args)


if __name__ == '__main__':
    sys.exit(main())
