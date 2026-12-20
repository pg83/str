# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A blazingly fast, standalone, MIT-licensed x86-64 string and memory library (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`, `strcat`, `strcmp`, `strspn`, `strcspn`, and 14 derived routines) that is **consistently faster than glibc 2.43 across all 43 tested x86-64 CPUs** — from a 2010 pure-SSE2 Phenom II to AMD Zen 5, Intel Arrow Lake, and Granite Rapids.

- **Single self-contained ELF object (`libstr.a`)**, zero external dependencies, zero `vzeroupper` in EVEX/AVX-512.
- **Custom SIMD DSL (`.sk`) compiled directly to x86-64 ELF in pure Python** — 92 KiB of source instead of a megabyte of hand-written assembly in glibc, with no `cc`, `as`, `ld`, or LLVM needed to build the static library.
- **Formally verified at two layers:** Bitwuzla proves SSA IR safety and `@spec` equivalence; Z3 symbolically executes the linked machine code with loop induction.
- **ML-driven runtime dispatch:** a compact fixed-point Tikhonov model in `.rodata` — trained on 43 CPUs — selects per-CPU kernels at startup from CPUID and cache geometry, with lock-free `rdpid` P/E-core switching on hybrid Intel chips.
- **Drop-in `LD_PRELOAD` shared library (`libstr.so`)** covering all 26 routines plus `_FORTIFY_SOURCE` wrappers (unimplemented routines fall through to glibc).

## Performance vs. glibc 2.43

Geomean delta vs. pinned glibc 2.43 across **43 x86-64 CPUs (27 microarchitectures)** under active L3/SMT background load and read-after-write (negative = `str` faster):

| Workload | Geomean vs glibc | Win / Tie / Loss | CPUs faster |
|---|---:|---:|---:|
| Mixed real-program trace (`<= 512 B`, 12 primitives) | **-0.45%** | 91 / 401 / 24 | 34 / 43 |
| Long-string & rare-path blocks | **-2.55%** | 141 / 183 / 20 | 43 / 43 |
| Large copy (`memcpy`, 513 B – 16 MiB) | **-3.11%** | 204 / 410 / 31 | 35 / 43 |
| Large overlapping move (`memmove`, 513 B – 16 MiB) | **-2.76%** | 360 / 859 / 71 | 37 / 43 |
| Large fill (`memset`, 513 B – 16 MiB) | **-2.87%** | 135 / 486 / 24 | 34 / 43 |
| Large compare (`memcmp`, 513 B – 16 MiB) | **-5.00%** | 334 / 375 / 22 | 39 / 43 |
| Large scan (`memchr`, 513 B – 16 MiB) | **-4.43%** | 325 / 416 / 44 | 39 / 43 |
| **Full corpus geomean** | **-3.17%** | **1,590 / 3,130 / 236** | **43 / 43** |

Across all 4,956 cells, 63.2% are statistical ties at `z = 2.0`; among significant deltas, wins outnumber losses **6.7:1** (`1,590W / 236L`).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/fleet-43cpu-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="doc/fleet-43cpu-light.svg">
  <img alt="str vs. glibc 2.43 across 43 x86-64 CPUs" src="doc/fleet-43cpu-light.svg">
</picture>

## Quick Start

```sh
./build -j8 libstr                              # static library (.build/libstr.a) — Python 3 only
cc your_app.c .build/libstr.a                   # call str_memcpy/str_strlen/... (auto-dispatches via .init_array)

./build -j8 libstr_so                           # drop-in shared library (.build/libstr.so)
LD_PRELOAD="$PWD/.build/libstr.so" sqlite3 ...  # run any dynamic binary on libstr

./build -j8 prove_symbolic                      # Bitwuzla IR + Z3 machine-code smoke proofs
./build -j8 lab && dev/lab/lab.py run --tag t1  # benchmark against glibc 2.43 on your CPU
```

## A Taste of `.sk`

One kernel in [`strlen.sk`](strlen.sk) compiles to SSE2, AVX2, EVEX-256, EVEX-512, and JCC-padded twins, proves page safety in SMT, and is verified against its co-located `spec`:

```mojo
# EVEX allocates only ymm16..31 / zmm16..31, so vzeroupper is never emitted.
inline page_zero(s: cstr) -> mask:
    # Static + SMT page-safety guard before an unaligned W-byte load.
    likely if in_page(s, W):
        # Vector width is inferred from W and the mask return type.
        return load(s) == 0

    return (load_aligned(align_down(s, W)) == 0).after(usize(s) & (W - 1))


kernel strlen(s: cstr) -> usize:
    # Lowers to pmovmskb + tzcnt (SSE2/AVX2) or k-masks (EVEX/EVEX512).
    if i = first(page_zero(s)):
        return i

    a = align_down(s, W) + W

    unroll for _ in 0..3 step a += W:
        if i = first(load_aligned(a) == 0):
            return (a - s) + i

    # Hard zero-frame tail-call contract (compile error if not lowered to jmp).
    tail str_table.strlen_tail(a, s)
```

<details>
<summary>Generated x86-64 machine code for <code>strlen_evex512</code> (zero <code>vzeroupper</code>, zero spills, devirtualized tail jump)</summary>

```asm
strlen_evex512:
    movl     %edi, %eax
    andl     $0xfff, %eax
    cmpl     $0xfc0, %eax
    ja       .Lpage_cross
    # Upper-bank zmm17 only -> no vzeroupper needed on exit.
    vpxord   %xmm17, %xmm17, %xmm17
    vpcmpeqb (%rdi), %zmm17, %k0
    kmovq    %k0, %rax
    testq    %rax, %rax
    je       .Lunroll
.Lret_tzcnt:
    tzcntq   %rax, %rax
    retq
.Lpage_cross:
    vpxord   %xmm17, %xmm17, %xmm17
    movq     %rdi, %rax
    andq     $-0x40, %rax
    vpcmpeqb (%rax), %zmm17, %k0
    kmovq    %k0, %rax
    shrxq    %rdi, %rax, %rax
    testq    %rax, %rax
    jne      .Lret_tzcnt
.Lunroll:
    movq     %rdi, %rax
    andq     $-0x40, %rax
    vpcmpeqb 0x40(%rax), %zmm17, %k0
    kmovq    %k0, %rcx
    testq    %rcx, %rcx
    je       .Lblk2
    addq     $0x40, %rax
.Lfound:
    subq     %rdi, %rax
    tzcntq   %rcx, %rcx
    leaq     (%rax,%rcx), %rax
    retq
.Lblk2:
    vpcmpeqb 0x80(%rax), %zmm17, %k0
    kmovq    %k0, %rcx
    testq    %rcx, %rcx
    je       .Lblk3
    # 4-byte imm8 (-128) instead of 7-byte imm32 (+128).
    subq     $-0x80, %rax
    jmp      .Lfound
.Lblk3:
    vpcmpeqb 0xc0(%rax), %zmm17, %k0
    kmovq    %k0, %rcx
    testq    %rcx, %rcx
    je       .Ltail
    addq     $0xc0, %rax
    jmp      .Lfound
.Ltail:
    movq     %rdi, %rsi
    leaq     0x100(%rax), %rdi
    # Devirtualized direct tail jump through bundle table.
    jmp      strlen_tail_evex512
```

</details>

## Deep Dives

- **[`doc/language.md`](doc/language.md)** — Why a custom DSL (`.sk`) and Python compiler beat C intrinsics and hand-written `.S` for SIMD strings.
- **[`doc/corpus.md`](doc/corpus.md)** — Real-program call traces, the three-layer benchmark corpus, and `LD_PRELOAD` testing on unmodified Linux binaries.
- **[`doc/benchmarking.md`](doc/benchmarking.md)** — How the harness defeats L1, store-buffer, and idle-L3 illusions across 43 CPUs.
- **[`doc/dispatch-ml.md`](doc/dispatch-ml.md)** — A compact Tikhonov model in `.rodata`, the Intel `CPUID.04` cache-sharing bug, lock-free hybrid P/E `rdpid` dispatch, and 27-architecture LOAO-CV.
- **[`dev/proof/README.md`](dev/proof/README.md)** — Two-layer SMT verification (SSA IR + symbolic x86-64 ELF execution with Houdini loop induction).
- **[`dev/lab/README.md`](dev/lab/README.md)** — Running the lab, retraining weights from the 43-CPU fleet, and chroot benchmarks.

## Scope & License

x86-64 System V ELF ABI (Linux, FreeBSD, etc.; zero syscalls; 26 routines; `memmem`/`strstr` are checked by guard-page replay rather than symbolic induction). Licensed under [MIT](LICENSE).
