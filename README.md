# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`str` is a standalone x86-64 string and memory library: 26 libc routines (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`, `strcat`, `strcmp`, `strspn`, `strcspn`, plus 14 derived ones like `memmem` and `strstr`). It builds into a single `libstr.a` with no dependencies and no syscalls, so you can link it on Linux, FreeBSD, or any other x86-64 SysV ELF system, or drop `libstr.so` into existing binaries with `LD_PRELOAD`.

This started because I wanted decent `mem*`/`str*` routines for my own musl builds. Sounds trivial, until you look at a profile: normal programs spend 5 to 10% of their time copying, scanning, and zeroing memory, and a weak implementation can blow that up to 30%+.

I ended up writing a small DSL (`.sk`) and a pure-Python optimizing compiler (`dev/opt/`) that emits ELF machine code directly. Building `libstr.a` only needs Python 3 (no `cc`, `as`, `ld`, or LLVM). All 26 routines fit in ~120 KiB of `.sk` instead of roughly a megabyte of hand-written assembly in glibc. Writing the compiler also lets me drop C's UB and SysV ABI rules on internal calls: it tracks exact register clobbers across functions, keeps AVX-512 in `ymm16..31`/`zmm16..31` so `vzeroupper` never shows up, and turns tail calls into a hard requirement.

Once the kernels got complex, real bugs started showing up, so I brought in SMT solvers (Bitwuzla and Z3). The nice part is that the proofs run on the linked x86-64 machine code, not on the source, and every emitted instruction is diffed against `llvm-objdump` so I am not trusting my own encoder blindly. What is actually proved:

- the size-class loops and substring kernels (`memcpy`, overlapping `memmove`, `memset`, `rep`, non-temporal `nt`/`nt2`, `memcmp`, `memchr`, `memmem`/`strstr`) match their libc specs for arbitrary buffer lengths, never read into an unmapped guard page, and never write past the destination buffer;
- the Critical Factorization Theorem behind two-way `memmem`/`strstr` holds for all byte strings (proved in Lean 4, no `sorry`);
- runtime dispatch cannot hit `#UD`, divide by zero, or read out of bounds for any possible `CPUID`/`XCR0`/`rdpid` input (and the dispatch proof itself is tested by mutating the binary and making sure the solver catches the bugs).

Exact proof coverage is in [`dev/proof/README.md`](dev/proof/README.md).

The other part I like is how runtime dispatch works. Normally you end up maintaining a growing switch statement over CPU model IDs (`if (family == 6 && model == 0x97) ...`), and every new chip is a guess until someone tunes it by hand. Here I benchmark all candidate kernels across a fleet of 58 x86-64 CPUs (31 microarchitectures, from 2010 Westmere to Zen 5 and Granite Rapids), then fit a Tikhonov-regularized linear regression over plain CPUID feature bits and cache sizes (L1, L2, L3, and per-thread L3 share). That compiles down to ~4 KiB of `i16` weights in `.rodata`. At startup, the library evaluates those weights in integer math and runs a tiny DP to pick the regimes and cutoffs (`loop`, `rep`, non-temporal stores) for whatever silicon it landed on. The whole point is generalization to unseen CPUs: when you hold out an entire microarchitecture family from training (leave-one-architecture-out), the predicted kernels still stay within ~1.2% of the per-CPU oracle on mode choice (~1.7% raw). On hybrid Intel chips, startup solves separate tables for P-cores and E-cores, and a small `rdpid` cache switches between them on the fly when the OS moves a thread.

## Benchmarks vs. glibc 2.43

Measured across **58 x86-64 CPUs (31 microarchitectures)** under active L3/SMT background load with mandatory read-after-write: [interactive fleet explorer](https://view.homelab.cam/view/db1f5e17dbf3f813d81e5b31734c4f954e51b0272322082dc06abc632f14c2d2/) and independent [ClickHouse libcBench](https://libcbench.clickhouse.com/) (we are not #1 there because the measurement methodology differs; see [`doc/benchmarking.md`](doc/benchmarking.md)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/fleet-58cpu-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="doc/fleet-58cpu-light.svg">
  <img alt="str vs. glibc 2.43 across 58 x86-64 CPUs" src="doc/fleet-58cpu-light.svg">
</picture>

## Build and try

```sh
./build -j8 libstr                              # .build/libstr.a (Python 3 only)
cc app.c .build/libstr.a                        # str_memcpy/str_strlen/... (auto-init via .init_array)

./build -j8 libstr_so                           # .build/libstr.so (26 routines + _FORTIFY_SOURCE)
LD_PRELOAD="$PWD/.build/libstr.so" sqlite3 ...  # test on unmodified binaries

./build -j8 prove_symbolic                      # Bitwuzla IR + Z3 machine-code smoke proofs
./build -j8 lab && dev/lab/lab.py run --tag t1  # run the harness against glibc 2.43 on your CPU
```

## Example: `strlen.sk`

One kernel in [`strlen.sk`](strlen.sk) instantiates across SSE2, AVX2, EVEX-256, EVEX-512, and JCC-padded twins, proves page safety in SMT, and is checked against its co-located `spec`:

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

    unroll for _ in 0..3 step a += W if i = first(load_aligned(a) == 0):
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

## Docs

- [`doc/language.md`](doc/language.md): the `.sk` language, capability checker, and Python compiler.
- [`doc/corpus.md`](doc/corpus.md): recorded call traces, `workload.bin`, and `LD_PRELOAD` testing.
- [`doc/benchmarking.md`](doc/benchmarking.md): harness design and why idle benchmarks lie about L3 and stores.
- [`doc/dispatch-ml.md`](doc/dispatch-ml.md): Tikhonov runtime dispatch, the Intel `CPUID.04` cache-sharing bug, hybrid P/E `rdpid` switching, and LOAO-CV.
- [`dev/proof/README.md`](dev/proof/README.md): Bitwuzla IR proofs and Z3 symbolic execution of linked machine code.
- [`dev/lab/README.md`](dev/lab/README.md): running the lab, retraining weights from the 58-CPU fleet, interactive HTML fleet explorer, and chroot benchmarks.

## Prior work

In our measurements, the other libraries below were slower than glibc, so we report numerical comparisons here only against glibc.

- [glibc (`sysdeps/x86_64/multiarch`)](https://sourceware.org/git/?p=glibc.git;a=tree;f=sysdeps/x86_64/multiarch): the reference hand-written x86-64 assembly suite with IFUNC dispatch, and our primary benchmark baseline.
- [FreeBSD libc (`lib/libc/amd64/string`)](https://github.com/freebsd/freebsd-src/tree/main/lib/libc/amd64/string): BSD-licensed x86-64 SIMD string implementations using IFUNC dispatch.
- [LLVM libc (`libc/src/string`)](https://github.com/llvm/llvm-project/tree/main/libc/src/string): C++ template-based memory and string primitives (`memory_utils`) built from compiler-lowered blocks instead of hand-written assembly.
- [Agner Fog's `asmlib`](https://www.agner.org/optimize/#asmlib): hand-tuned x86/x86-64 assembly library with CPUID dispatch and microarchitectural tuning across Intel and AMD generations.
- [Go (`internal/bytealg` and `runtime`)](https://github.com/golang/go/tree/master/src/internal/bytealg): assembly implementations of `IndexByte`, `Equal`, `Compare`, and [`memmove_amd64.s`](https://github.com/golang/go/blob/master/src/runtime/memmove_amd64.s) with runtime CPU feature dispatch.
- [BurntSushi/memchr](https://github.com/BurntSushi/memchr): Rust SIMD `memchr`, `memrchr`, and `memmem` implementations using SSE2 and AVX2 intrinsics with runtime feature detection.
- [StringZilla](https://github.com/ashvardanian/StringZilla): C99 header-only SIMD string and memory library (SWAR, AVX2, AVX-512, NEON, SVE) with runtime dispatch; also selectable in our interactive fleet explorer.

## Scope and license

x86-64 System V ELF ABI (Linux, FreeBSD, etc.; zero syscalls). Licensed under [MIT](LICENSE).
