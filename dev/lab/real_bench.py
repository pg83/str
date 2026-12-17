#!/usr/bin/env python3
"""Out-of-lab real-program benchmark in a hermetic Arch Linux chroot.

Builds clean release PIC/RELRO libstr.so and libstr_direct.so from libstr.a +
preload.c and runs real dynamically-linked Arch Linux binaries inside the
unprivileged user-namespace chroot ($(B)/lab/arch via $(B)/lab/arch_exec) in
paired, interleaved A/B trials at locked CPU frequency with exact SHA-256
output verification.

Usage:
    ./build lab_real                      # build Arch chroot, shims, corpora, and smoke-check
    dev/lab/real_bench.py                 # build via ./build + run all workloads
    dev/lab/real_bench.py --pairs 20      # more pairs for tighter SE
    dev/lab/real_bench.py --only sqlite3,sort,xmllint
"""
import argparse
import hashlib
import math
import os
import random
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
BUILD = ROOT / '.build' / 'lab'
DEFAULT_CHROOT = BUILD / 'arch'
DEFAULT_EXEC = BUILD / 'arch_exec'
DEFAULT_DATA = BUILD / 'real_data'

sys.path.insert(0, str(HERE))
import lab

EXPORT_SYMS = [
    'memcpy', 'memmove', 'memset', 'memcmp', 'strlen', 'strcpy', 'strcat', 'strcmp',
    'strspn', 'strcspn', 'memchr', 'strnlen',
    'bcmp', 'bcopy', 'bzero', 'explicit_bzero', 'mempcpy', 'strncat', 'strlcpy', 'strlcat',
    'strpbrk', 'strsep', 'strtok_r', 'strtok', 'memmem', 'strstr',
]


def detect_host_config(archive, sysroot):
    """Use the archive's CPUID, XCR0, cache probes and generated bundle picker."""
    with tempfile.TemporaryDirectory() as d:
        probe = Path(d) / 'choose'
        lab.link_static(sysroot, probe, HERE / 'choose.c', archive)
        return subprocess.check_output([probe], text=True).strip()


def build_so(archive=None, out_so=None, direct_cfg=None, sysroot=None, configs_sk=None):
    if not archive:
        targets = ['libstr']
        if direct_cfg and not configs_sk:
            targets.append('configs')
        if not sysroot:
            targets.append('lab_sysroot')
        subprocess.run([ROOT / 'build', *targets], cwd=ROOT, check=True)
        archive = ROOT / '.build' / 'libstr.a'
    archive = Path(archive).resolve()
    if not out_so:
        out_so = BUILD / ('libstr_direct.so' if direct_cfg else 'libstr.so')
    out_so = Path(out_so).absolute()
    out_so.parent.mkdir(parents=True, exist_ok=True)
    sysroot_dir = lab.resolve_sysroot(str(sysroot) if sysroot else '')
    exports = {s: 'str_' + s for s in EXPORT_SYMS}

    if direct_cfg:
        if direct_cfg == 'auto':
            direct_cfg = detect_host_config(archive, sysroot_dir)
        dev_dir = str(ROOT / 'dev')
        if dev_dir not in sys.path:
            sys.path.insert(0, dev_dir)
        from opt.library import PUBLIC, read_configs, slot_target
        from opt.module import Module
        if configs_sk:
            incs = [Path(configs_sk).absolute()]
        elif (ROOT / '.build' / 'configs.sk').exists():
            incs = [ROOT / '.build' / 'configs.sk']
        else:
            incs = ()
        m = Module(ROOT, 'sse2', None, includes=incs, unit='root')
        configs, _, _ = read_configs(m)
        cfg = next((c for c in configs if c.name == direct_cfg), None)
        if cfg is None:
            raise SystemExit('unknown direct config %r (available: %s)' % (direct_cfg, ', '.join(c.name for c in configs)))
        print('direct config: %s' % cfg.name)
        dmap = {slot: slot_target(cfg, slot) for slot in PUBLIC}
        exports.update(dmap, bcmp=dmap['memcmp'])
        work = Path(tempfile.mkdtemp(prefix='.so_work.', dir=str(out_so.parent)))
        try:
            subprocess.run([lab.clang_tool('llvm-ar'), 'x', str(archive)], cwd=work, check=True)
            gobj = work / 'libstr_g.o'
            subprocess.run([
                lab.clang_tool('llvm-objcopy'),
                *[a for s in sorted(set(dmap.values())) for a in ('--globalize-symbol', s)],
                str(work / 'libstr.o'), str(gobj),
            ], check=True)
            chk_c = work / 'preload_direct.c'
            chk_c.write_text(f'''
#include <stddef.h>
#include "str_abi.h"
extern void __chk_fail(void) __attribute__((noreturn));
extern void *real_memcpy(void *, const void *, size_t) __asm__("{dmap['memcpy']}");
extern void *real_memmove(void *, const void *, size_t) __asm__("{dmap['memmove']}");
extern void *real_memset(void *, int, size_t) __asm__("{dmap['memset']}");
void *__memcpy_chk(void *d, const void *s, size_t n, size_t dl) {{ if (__builtin_expect(n > dl, 0)) __chk_fail(); return real_memcpy(d, s, n); }}
void *__memmove_chk(void *d, const void *s, size_t n, size_t dl) {{ if (__builtin_expect(n > dl, 0)) __chk_fail(); return real_memmove(d, s, n); }}
void *__memset_chk(void *d, int c, size_t n, size_t dl) {{ if (__builtin_expect(n > dl, 0)) __chk_fail(); return real_memset(d, c, n); }}
void *__mempcpy_chk(void *d, const void *s, size_t n, size_t dl) {{ if (__builtin_expect(n > dl, 0)) __chk_fail(); return str_mempcpy(d, s, n); }}
''')
            cmd = [
                lab.clang(), '-O2', '-std=gnu11', '-fPIC', '-fno-builtin', '-fno-stack-protector',
                '-Wall', '-Wextra', '-nostdinc',
                '-isystem', str(lab.clang_includes()),
                '-isystem', str(sysroot_dir / 'usr' / 'include'),
                '-I', str(HERE),
                '-shared', '-nostdlib', '-fuse-ld=lld',
                '-Wl,-Bsymbolic', '-Wl,-z,relro', '-Wl,-z,now', '-Wl,--allow-shlib-undefined',
                *[f'-Wl,--defsym={k}={v}' for k, v in exports.items()],
                str(chk_c), str(gobj), '-o', str(out_so),
            ]
            subprocess.run(cmd, check=True)
        finally:
            shutil.rmtree(work, ignore_errors=True)
    else:
        cmd = [
            lab.clang(), '-O2', '-std=gnu11', '-fPIC', '-fno-builtin', '-fno-stack-protector',
            '-Wall', '-Wextra', '-nostdinc',
            '-isystem', str(lab.clang_includes()),
            '-isystem', str(sysroot_dir / 'usr' / 'include'),
            '-I', str(HERE),
            '-shared', '-nostdlib', '-fuse-ld=lld',
            '-Wl,-Bsymbolic', '-Wl,-z,relro', '-Wl,-z,now', '-Wl,--allow-shlib-undefined',
            *[f'-Wl,--defsym={k}={v}' for k, v in exports.items()],
            str(HERE / 'preload.c'),
            '-Wl,--whole-archive', str(archive), '-Wl,--no-whole-archive',
            '-o', str(out_so),
        ]
        subprocess.run(cmd, check=True)

    dyn = subprocess.check_output([lab.clang_tool('llvm-readelf'), '-d', '--dyn-syms', '--wide', str(out_so)], text=True)
    if 'TEXTREL' in dyn:
        raise RuntimeError(f'{out_so} unexpectedly contains TEXTREL!')
    symbols = {p[7]: p[1] for p in map(str.split, dyn.splitlines()) if len(p) >= 8 and p[3] == 'FUNC' and p[6] != 'UND'}
    for name, target in exports.items():
        if name not in symbols or symbols[name] != symbols.get(target):
            raise RuntimeError(f'{out_so}: expected {name} to point at {target}')
    return out_so


def ensure_corpora(data_dir=DEFAULT_DATA, chroot_dir=DEFAULT_CHROOT, arch_exec=DEFAULT_EXEC):
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(20261213)

    sql_path = data_dir / 'bench.sql'
    if not sql_path.exists():
        prefixes = [
            '/api/v2/users/', '/srv/storage/objects/', 'com.example.service.auth.',
            'https://cdn.static.internal/assets/2026/', 'metric.cpu.host.',
            'org/kernel/x86/string/simd/', 'session:prod:eu-west-1:',
        ]
        words = ['alpha', 'beta', 'gamma', 'delta', 'epsilon', 'zeta', 'theta', 'omega',
                 'cache', 'index', 'worker', 'stream', 'packet', 'buffer', 'string', 'search',
                 'config', 'dispatch', 'aligned', 'vector', 'scalar', 'branch', 'kernel', 'table']
        lines = [
            'PRAGMA synchronous = OFF;',
            'PRAGMA journal_mode = MEMORY;',
            'CREATE TABLE items (id INTEGER PRIMARY KEY, k TEXT, tag TEXT, payload TEXT);',
            'BEGIN;',
        ]
        for i in range(60000):
            p = prefixes[i % len(prefixes)]
            w1 = words[rng.randrange(len(words))]
            w2 = words[rng.randrange(len(words))]
            w3 = words[rng.randrange(len(words))]
            k = f'{p}{w1}/{w2}_{i % 997:03d}/{w3}_{rng.randrange(100000):05d}'
            tag = f'{w1}-{w2}'
            n_rep = 1 + (i % 5)
            payload = (f'{w1}:{w2}:{w3}:{i};' * n_rep)
            lines.append(f"INSERT INTO items VALUES({i},'{k}','{tag}','{payload}');")
        lines += [
            'COMMIT;',
            'CREATE INDEX idx_k ON items(k);',
            'CREATE INDEX idx_tag ON items(tag);',
            "SELECT count(*), sum(length(k)), sum(length(replace(payload, 'cache', 'CACHE'))) FROM items WHERE k LIKE '%/buffer_%' OR payload LIKE '%vector%';",
            'SELECT tag, count(*) FROM items GROUP BY tag ORDER BY count(*) DESC, tag ASC LIMIT 10;',
            'SELECT substr(k, 1, 24), count(*) FROM items GROUP BY 1 ORDER BY 2 DESC, 1 ASC LIMIT 10;',
            'SELECT id, k FROM items ORDER BY k DESC LIMIT 5;',
        ]
        sql_path.write_text('\n'.join(lines) + '\n')

    sort_path = data_dir / 'sort.txt'
    if not sort_path.exists():
        dirs = ['src/core/runtime/', 'src/net/http2/frame/', 'usr/lib/python3/site-packages/',
                'var/log/nginx/access/', 'opt/db/shards/eu-central-1/', 'pkg/compiler/opt/pass/']
        exts = ['.c', '.h', '.py', '.sk', '.json', '.log', '.bin', '.txt']
        toks = ['dispatch', 'memory', 'vector', 'table', 'buffer', 'stream', 'parser', 'token',
                'record', 'worker', 'thread', 'socket', 'header', 'config', 'layout', 'branch']
        out = []
        for i in range(220000):
            d = dirs[rng.randrange(len(dirs))]
            t1 = toks[rng.randrange(len(toks))]
            t2 = toks[rng.randrange(len(toks))]
            e = exts[rng.randrange(len(exts))]
            num = rng.randrange(1000000)
            extra = '' if (i & 3) else f'_{toks[rng.randrange(len(toks))]}_{rng.randrange(9999):04d}'
            out.append(f'{d}{t1}/{t2}_{num:06d}{extra}{e}\n')
        sort_path.write_text(''.join(out))

    xml_path = data_dir / 'corpus.xml'
    if not xml_path.exists():
        cats = ['compute', 'storage', 'network', 'security', 'telemetry', 'compiler']
        toks = ['fast', 'aligned', 'branchless', 'vectorized', 'streaming', 'indexed', 'compact', 'robust']
        parts = ['<?xml version="1.0" encoding="UTF-8"?>\n<catalog version="2.4" env="prod">\n']
        for i in range(45000):
            c = cats[i % len(cats)]
            t1 = toks[rng.randrange(len(toks))]
            t2 = toks[rng.randrange(len(toks))]
            parts.append(
                f'  <item id="item-{i:06d}" category="{c}" priority="{i % 5}">\n'
                f'    <name>{c}.{t1}.{t2}.{i % 1024}</name>\n'
                f'    <path>/srv/{c}/{t1}/shard-{i % 64:02d}/entry_{i:06d}.dat</path>\n'
                f'    <desc>Entry {i} with tags {t1} &amp; {t2}, payload=&quot;{t1}-{t2}-{i % 997}&quot;.</desc>\n'
                f'  </item>\n'
            )
        parts.append('</catalog>\n')
        xml_path.write_text(''.join(parts))

    sh_path = data_dir / 'bench.sh'
    if not sh_path.exists():
        sh_path.write_text(r'''
LC_ALL=C
declare -A map
acc=0
base="/srv/storage/eu-west-1/shard_042/objects/alpha_beta_gamma_delta"
for ((i=0; i<18000; i++)); do
    s="${base}/${i}/item_${i}_cache_vector_string.dat"
    dir="${s%/*}"
    leaf="${s##*/}"
    rep="${leaf//_/-}"
    key="k_$((i % 256))"
    map[$key]="$rep"
    case "$leaf" in
        *cache*vector*) ((acc += ${#dir} + ${#rep})) ;;
        *) ((acc += 1)) ;;
    esac
done
printf '%d %d\n' "$acc" "${#map[@]}"
''')

    zstd_src = data_dir / 'corpus.bin'
    zstd_zst = data_dir / 'corpus.bin.zst'
    if not zstd_src.exists():
        zstd_src.write_bytes(xml_path.read_bytes() + sort_path.read_bytes())
    if not zstd_zst.exists():
        subprocess.run([
            str(arch_exec), '--root', str(chroot_dir), '--work', str(data_dir),
            '--', '/usr/bin/zstd', '-1', '-T1', '-q', '-f', '/work/corpus.bin', '-o', '/work/corpus.bin.zst',
        ], check=True)

    j1_path = data_dir / 'join_a.tsv'
    j2_path = data_dir / 'join_b.tsv'
    if not j1_path.exists() or not j2_path.exists():
        a_lines, b_lines = [], []
        for i in range(180000):
            k = f'key_{i:07d}_prefix_segment'
            a_lines.append(f'{k}\tvalA_{i % 997}_{i}\tmeta_{i % 31}\n')
            if i % 3 != 0:
                b_lines.append(f'{k}\tvalB_{i % 503}_{i}\textra_field_{i % 19}\n')
        j1_path.write_text(''.join(a_lines))
        j2_path.write_text(''.join(b_lines))

    return {
        'sql': sql_path, 'sort': sort_path, 'xml': xml_path,
        'sh': sh_path, 'zstd_src': zstd_src, 'zstd_zst': zstd_zst,
        'j1': j1_path, 'j2': j2_path,
    }


def make_workloads(data_dir):
    data_dir = Path(data_dir)
    return [
        ('sqlite3', ['/usr/bin/sqlite3', ':memory:'], data_dir / 'bench.sql', None),
        ('sort', ['/usr/bin/sort', '/work/sort.txt'], None, {'LC_ALL': 'C'}),
        ('xmllint', ['/usr/bin/xmllint', '--noout', '/work/corpus.xml'], None, {'LC_ALL': 'C'}),
        ('xmlwf', ['/usr/bin/xmlwf', '/work/corpus.xml'], None, {'LC_ALL': 'C'}),
        ('bash', ['/usr/bin/bash', '/work/bench.sh'], None, {'LC_ALL': 'C'}),
        ('zstd_c', ['/usr/bin/zstd', '-1', '-T1', '-f', '-c', '/work/corpus.bin'], None, {'LC_ALL': 'C'}),
        ('zstd_d', ['/usr/bin/zstd', '-d', '-T1', '-f', '-c', '/work/corpus.bin.zst'], None, {'LC_ALL': 'C'}),
        ('join', ['/usr/bin/join', '-t', '\t', '/work/join_a.tsv', '/work/join_b.tsv'], None, {'LC_ALL': 'C'}),
    ]


def chroot_cmd(chroot_dir, arch_exec, data_dir, argv, extra_env=None, preload_so=None, cpu=None):
    cmd = [str(arch_exec), '--root', str(chroot_dir), '--work', str(data_dir)]
    if preload_so is not None:
        cmd += ['--preload', str(preload_so)]
    if cpu is not None:
        cmd += ['--cpu', str(cpu)]
    if extra_env:
        for k, v in sorted(extra_env.items()):
            cmd += ['--env', f'{k}={v}']
    cmd += ['--', *argv]
    return cmd


def run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, preload_so, capture_hash=False, cpu=None):
    full_cmd = chroot_cmd(chroot_dir, arch_exec, data_dir, argv, extra_env=extra_env, preload_so=preload_so, cpu=cpu)
    fin = open(stdin_path, 'rb') if stdin_path is not None else subprocess.DEVNULL
    try:
        if capture_hash:
            p = subprocess.run(full_cmd, stdin=fin, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if p.returncode != 0:
                raise RuntimeError(f'cmd failed rc={p.returncode}: {p.stderr.decode(errors="replace")[:400]}')
            return hashlib.sha256(p.stdout).hexdigest(), len(p.stdout)

        t0 = time.perf_counter_ns()
        p = subprocess.Popen(full_cmd, stdin=fin, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        _, status, ru = os.wait4(p.pid, 0)
        t1 = time.perf_counter_ns()
        stderr = p.stderr.read()
        p.stderr.close()
        if not os.WIFEXITED(status) or os.WEXITSTATUS(status) != 0:
            raise RuntimeError(f'cmd failed status={status}: {stderr.decode(errors="replace")[:400]}')
        wall_ns = t1 - t0
        cpu_ns = int(round((ru.ru_utime + ru.ru_stime) * 1e9))
        return wall_ns, cpu_ns
    finally:
        if fin is not subprocess.DEVNULL:
            fin.close()


def smoke_check(chroot_dir, arch_exec, data_dir, so_tramp, so_direct, out_report):
    workloads = list(make_workloads(data_dir))
    # Add a multi-process fork+exec pipeline test inside the Arch chroot
    workloads.append((
        'pipeline',
        ['/usr/bin/bash', '-c', '/usr/bin/sort /work/join_b.tsv | /usr/bin/zstd -1 -T1 -c | /usr/bin/zstd -d -T1 -c | /usr/bin/brotli -q 1 -c | /usr/bin/brotli -d -c | /usr/bin/tail -n 500'],
        None,
        {'LC_ALL': 'C'},
    ))
    lines = []
    for name, argv, stdin_path, extra_env in workloads:
        h_g, n_g = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, None, capture_hash=True)
        h_t, n_t = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, so_tramp, capture_hash=True)
        h_d, n_d = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, so_direct, capture_hash=True)
        if (h_t, n_t) != (h_g, n_g) or (h_d, n_d) != (h_g, n_g):
            raise RuntimeError(
                f'{name}: SHA-256 mismatch! glibc=({n_g},{h_g[:12]}) '
                f'trampoline=({n_t},{h_t[:12]}) direct=({n_d},{h_d[:12]})'
            )
        line = f'{name:10s} bytes={n_g:10d} sha256={h_g} OK'
        print(line)
        lines.append(line)
    out = Path(out_report)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text('\n'.join(lines) + '\n')


def signflip_p(diffs, n_mc=50000):
    n = len(diffs)
    obs = abs(sum(diffs))
    if n <= 16:
        ge = 0
        total = 1 << n
        for mask in range(total):
            s = 0.0
            for i in range(n):
                s += diffs[i] if (mask & (1 << i)) else -diffs[i]
            if abs(s) >= obs - 1e-12:
                ge += 1
        return ge / total
    rng = random.Random(42)
    ge = 0
    for _ in range(n_mc):
        s = sum(d if rng.getrandbits(1) else -d for d in diffs)
        if abs(s) >= obs - 1e-12:
            ge += 1
    return (ge + 1) / (n_mc + 1)


def pick_quiet_cpu():
    return 2


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--build-preload', action='store_true', help='build libstr.so and libstr_direct.so and exit')
    ap.add_argument('--build-corpora', action='store_true', help='generate deterministic real_data corpora and exit')
    ap.add_argument('--smoke-check', action='store_true', help='verify SHA-256 output parity across all chroot apps and exit')
    ap.add_argument('--archive', default='', help='path to libstr.a for --build-preload')
    ap.add_argument('--configs', default='', help='path to configs.sk for --build-preload')
    ap.add_argument('--sysroot', default='', help='path to Arch glibc sysroot for --build-preload')
    ap.add_argument('--out', default='', help='primary output path for build submodes')
    ap.add_argument('--out-direct', default='', help='direct .so output path for --build-preload')
    ap.add_argument('--chroot', default=str(DEFAULT_CHROOT), help='path to Arch chroot rootfs')
    ap.add_argument('--exec', dest='arch_exec', default=str(DEFAULT_EXEC), help='path to arch_exec chroot launcher')
    ap.add_argument('--corpora', default=str(DEFAULT_DATA), help='path to real_data corpora directory')
    ap.add_argument('--so', default='', help='trampoline libstr.so path for --smoke-check')
    ap.add_argument('--direct-so', default='', help='direct libstr_direct.so path for --smoke-check')
    ap.add_argument('--pairs', type=int, default=15, help='paired A/B trials per workload (default 15)')
    ap.add_argument('--only', default='', help='comma-separated subset of workloads')
    ap.add_argument('--cpu', type=int, default=pick_quiet_cpu(), help='CPU core to pin child processes to')
    ap.add_argument('--mode', choices=['direct', 'trampoline'], default='direct',
                    help='direct exports host config kernels directly (parity with glibc IFUNC); trampoline dispatches via str_table')
    ap.add_argument('--config', default='auto', help='config name for --mode direct (default: auto)')
    ap.add_argument('--no-lock', action='store_true', help='do not lock CPU frequency via freq.py')
    ap.add_argument('--no-build', action='store_true', help='reuse existing .build/lab Arch chroot, shims, and corpora')
    args = ap.parse_args()

    if args.build_preload:
        build_so(archive=args.archive, out_so=args.out, direct_cfg=None,
                 sysroot=args.sysroot, configs_sk=args.configs)
        if args.out_direct:
            build_so(archive=args.archive, out_so=args.out_direct, direct_cfg=args.config,
                     sysroot=args.sysroot, configs_sk=args.configs)
        return 0

    if args.build_corpora:
        out_dir = Path(args.out) if args.out else Path(args.corpora)
        ensure_corpora(data_dir=out_dir, chroot_dir=Path(args.chroot), arch_exec=Path(args.arch_exec))
        return 0

    if args.smoke_check:
        so_tramp = Path(args.so) if args.so else (BUILD / 'libstr.so')
        so_direct = Path(args.direct_so) if args.direct_so else (BUILD / 'libstr_direct.so')
        smoke_check(Path(args.chroot), Path(args.arch_exec), Path(args.corpora),
                    so_tramp, so_direct, Path(args.out))
        return 0

    if not args.no_build:
        subprocess.run([str(ROOT / 'build'), 'lab_arch', 'lab_arch_exec', 'lab_preload', 'lab_real_data'],
                       cwd=ROOT, check=True)

    chroot_dir = Path(args.chroot)
    arch_exec = Path(args.arch_exec)
    data_dir = Path(args.corpora)
    if args.config != 'auto' and args.mode == 'direct':
        if args.no_build:
            ap.error('an explicit --config requires building a direct shim')
        # A manual override must never overwrite the cached auto-selected library.
        so = build_so(direct_cfg=args.config, out_so=BUILD / 'libstr_override.so')
    else:
        so = BUILD / ('libstr_direct.so' if args.mode == 'direct' else 'libstr.so')

    workloads = make_workloads(data_dir)
    if args.only:
        want = {x.strip() for x in args.only.split(',') if x.strip()}
        workloads = [w for w in workloads if w[0] in want]

    state_file = ROOT / '.lab' / 'real_freq.state'
    locked = False
    if not args.no_lock:
        state_file.parent.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(['sudo', sys.executable, str(HERE / 'freq.py'), 'fix', '--state', str(state_file)],
                           capture_output=True, text=True)
        locked = (r.returncode == 0)
        if locked:
            print(f'freq: {r.stdout.strip()}')

    try:
        print(f'\n=== Real-world Arch chroot LD_PRELOAD benchmark ({args.mode}: {so.name} vs glibc 2.43, cpu={args.cpu}, pairs={args.pairs}) ===')
        print(f'{"workload":10s} {"glibc_ms":>9s} {"ours_ms":>9s} {"wall_%":>8s} {"se_%":>6s} {"cpu_%":>8s} {"p_val":>7s} {"sha256":>7s}')
        print('-' * 74)
        wall_deltas = []
        cpu_deltas = []
        rng = random.Random(1337)
        for name, argv, stdin_path, extra_env in workloads:
            h_g, n_g = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, None, capture_hash=True)
            h_o, n_o = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, so, capture_hash=True)
            if h_g != h_o or n_g != n_o:
                raise RuntimeError(f'{name}: OUTPUT MISMATCH! glibc=({n_g},{h_g[:12]}) ours=({n_o},{h_o[:12]})')

            run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, None, cpu=args.cpu)
            run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, so, cpu=args.cpu)

            g_wall, o_wall = [], []
            g_cpu, o_cpu = [], []
            w_ratios, c_ratios = [], []
            for _ in range(args.pairs):
                if rng.getrandbits(1):
                    wg, cg = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, None, cpu=args.cpu)
                    wo, co = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, so, cpu=args.cpu)
                else:
                    wo, co = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, so, cpu=args.cpu)
                    wg, cg = run_once(chroot_dir, arch_exec, data_dir, argv, stdin_path, extra_env, None, cpu=args.cpu)
                g_wall.append(wg); o_wall.append(wo)
                g_cpu.append(cg); o_cpu.append(co)
                w_ratios.append((wo - wg) / wg * 100.0)
                c_ratios.append((co - cg) / cg * 100.0 if cg > 0 else 0.0)

            med_g = statistics.median(g_wall) / 1e6
            med_o = statistics.median(o_wall) / 1e6
            mean_w = statistics.mean(w_ratios)
            se_w = statistics.stdev(w_ratios) / math.sqrt(len(w_ratios)) if len(w_ratios) > 1 else 0.0
            mean_c = statistics.mean(c_ratios)
            pv = signflip_p(w_ratios)
            wall_deltas.append(mean_w)
            cpu_deltas.append(mean_c)
            mark = '*' if pv < 0.01 else ('~' if pv < 0.05 else ' ')
            print(f'{name:10s} {med_g:9.1f} {med_o:9.1f} {mean_w:+7.2f}% {se_w:5.2f}% {mean_c:+7.2f}% {pv:6.4f}{mark} {"OK":>6s}', flush=True)

        print('-' * 74)
        print(f'{"MEAN":10s} {"":9s} {"":9s} {statistics.mean(wall_deltas):+7.2f}% {"":6s} {statistics.mean(cpu_deltas):+7.2f}%')
    finally:
        if locked:
            subprocess.run(['sudo', sys.executable, str(HERE / 'freq.py'), 'restore', '--state', str(state_file)], check=False)
    return 0


if __name__ == '__main__':
    sys.exit(main())
