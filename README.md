# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![dependencies: 0](https://img.shields.io/badge/dependencies-0-2ea44f)
![syscalls: 0](https://img.shields.io/badge/syscalls-0-2ea44f)
[![Lean 4: 0 sorry](https://img.shields.io/badge/Lean_4-0_sorry-2ea44f)](dev/proof/cft.lean)

`str` implements [26 libc string and memory functions](dev/lab/str_abi.h#L102-L128) for x86-64, from `memcpy` and `strlen` to `memmem` and `strstr`.

**A few highlights**

- `str` beats the alternatives in the [benchmarks below](#benchmarks-vs-glibc-243).
- The [MIT license](LICENSE) lets you drop it straight into your own project!
- The whole library fits in a single `libstr.a`, has no dependencies and makes no system calls.
- It runs on Linux, FreeBSD and other x86-64 System V ELF targets.
- A [machine learning model](doc/dispatch-ml.md) tunes `str` at startup, even on CPUs it hasn't seen before.
- Parts of `str` have [formal correctness proofs](dev/proof/README.md) using Lean 4, Z3 and Bitwuzla.
- Did I mention it's faster than the alternatives?!

To try it without rebuilding your program, load `libstr.so` with `LD_PRELOAD`.

The project started with a search for faster `mem*` and `str*` routines for musl. It's quite common for a program to spend 5–10% of its CPU time copying, scanning and zeroing memory. With slow implementations that figure can climb past 30%.

You can try musl and `str` together in [ix](https://github.com/pg83/ix), a statically linked Linux distribution by the same author.

glibc was faster than every other library in the initial benchmarks. But its LGPL terms were a poor fit for the statically linked musl builds that started this whole project. And its x86-64 string routines alone take up about a megabyte of handwritten assembly.

The first version of `str` used Clang and C intrinsics. Even with intrinsics, getting Clang to emit exactly the instructions you want is tricky. Just switching Clang versions could make the same code run 10% faster or slower! Sometimes the obvious way to write the code in C had undefined behavior. And some optimizations were impossible to express with intrinsics.

So `str` got its own little SIMD language, [`.sk`](doc/language.md), and an [optimizing compiler](dev/opt/) written in pure Python. All 26 routines fit in about 120 KiB of `.sk`. The compiler emits ELF directly, so Python 3 is all you need to build `libstr.a`.

Here are a few things the `.sk` compiler can do that Clang couldn't.

- When `strcat` calls `strlen`, the compiler knows exactly which registers `strlen` clobbers. That lets `strcat` skip some of the bookkeeping the SysV ABI would normally require.
- Clang likes to insert `vzeroupper` whether you need it or not. The EVEX kernels in `str` stick to `ymm16..31` and `zmm16..31`, so they never need it.
- A [`tail` call](strlen.sk#L56) compiles to a bare `jmp` or doesn't compile at all.
- If an internal function only needs 8-byte stack alignment, its callers can skip the instructions to realign the stack to 16 bytes.

There's plenty more in the [compiler source](dev/opt/)!

A few bugs turned up during development. Passing the tests didn't seem good enough for production, so `str` now comes with proofs of several important properties of the generated code! Since the compiler can have bugs too, Bitwuzla and Z3 check the **linked x86-64 machine code**. CI also checks every instruction the decoder sees against `llvm-objdump`.

- The loops for `memcpy`, `memmove`, `memset`, `memcmp` and `memchr` and the search kernels for `memmem` and `strstr` meet their specifications for arbitrary buffer lengths. They never read into an unmapped page or write outside the destination buffer. This includes overlapping moves, `rep` and non-temporal stores (`nt`, `nt2`).
- The [Lean 4 proof](dev/proof/cft.lean) of the Critical Factorization Theorem behind Two-Way substring search covers all byte strings and uses no `sorry`.
- For any values of `CPUID`, `XCR0` and `rdpid`, the dispatcher can't trigger an invalid opcode exception (`#UD`), divide by zero or read out of bounds.

The library itself is pretty simple. The entry points handle short inputs inline. For larger inputs, each function has a handful of carefully tuned kernels to choose from. The interesting part is deciding which kernel to use and when to switch.

glibc uses handwritten rules to set those thresholds. `str` learns them from benchmarks! The training data comes from 58 x86-64 CPUs spanning 31 microarchitectures, from Westmere to Zen 5 and Granite Rapids.

At startup, the dispatcher uses `CPUID` to find out which instructions are available, how big the L1, L2 and L3 caches are and how much L3 each thread gets. A [linear model with Tikhonov regularization](doc/dispatch-ml.md) uses that information to rank the kernels by buffer size. The dispatcher picks the kernels and the thresholds for that machine. There's no per-CPU tuning table to maintain.

To see how well the model handles an unfamiliar CPU, leave it out of training. How much slower would the library be on that machine than if it always picked the fastest kernel? The training script runs this experiment for every CPU in turn.

On hybrid Intel CPUs, the best kernel can change simply because the scheduler moved your thread. glibc sticks with the implementation it chose at startup. `str` builds separate tables for P-cores and E-cores and uses `rdpid` to pick the right one as the thread moves around. The difference is easiest to see on the E-cores in the chart below.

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
