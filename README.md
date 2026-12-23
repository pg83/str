# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

`str` is a standalone x86-64 string and memory library covering 26 libc routines (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`, `strcat`, `strcmp`, `strspn`, `strcspn`, plus 14 derived functions). It builds into a single ELF object (`libstr.a`) with zero external dependencies and zero syscalls, so it links on Linux, FreeBSD, and other x86-64 System V ELF targets. You can also build a shared `libstr.so` to run unmodified binaries via `LD_PRELOAD`.

This started as an effort to get fast string routines for my own musl-based builds. Ordinary programs spend 5 to 10 percent of their time copying, scanning, and zeroing memory, and glibc's hand-written assembly is hard to match. What began as post-processing clang's output turned into a pure-Python optimizing compiler (`dev/opt/`) and a small indentation-based DSL (`.sk`, "String Kernel"). Owning the language and compiler meant we did not have to fight C's UB rules or obey SysV ABI on internal calls: the compiler computes exact register clobbers across the call graph, keeps 8-byte internal stack alignment, restricts EVEX/AVX-512 to `ymm16..31`/`zmm16..31` so `vzeroupper` is never emitted, and treats `tail` calls as a hard contract. All 26 routines live in 112 KiB of `.sk` source instead of roughly a megabyte of hand-written `.S` in glibc. Building `libstr.a` needs Python 3 only (no `cc`, `as`, `ld`, or LLVM).

Because SIMD edge cases and page boundaries are easy to get wrong, verification is part of the build: Bitwuzla checks 141 SSA IR obligations (page safety, pass validation, and bounded `@spec` equivalence), while the machine-code prover symbolically executes the linked x86-64 ELF with Bitwuzla and Z3 using unbounded loop induction across every kernel family (including `rep`, non-temporal `nt`/`nt2` two-page prefetch loops, overlapping `memmove`, and `memmem`/`strstr`). The single mathematical lemma behind `two_way` (the Crochemore-Perrin Critical Factorization Theorem for `maximal_suffix`) is formally proved in pure Lean 4 core ([`dev/proof/cft.lean`](dev/proof/cft.lean), zero Mathlib, zero `sorry`), and runtime dispatch itself (`dispatch.sk` and `dev/configs.sk`) is symbolically proved in SMT directly on the linked ELF ([`dev/proof/dispatch.py`](dev/proof/dispatch.py)) for all unconstrained CPUID, `XCR0`, and `rdpid` inputs, decoding all 223 reachable `.text` kernels to rule out foreign-ISA `#UD`, division faults, and out-of-bounds table accesses. CI runs all 141 IR checks, the dispatch SMT proof (with 4 live binary mutant checks), Lean 4 CFT verification, full-`.text` differential verification of the custom x86 encoder/decoder against independent `llvm-objdump`, host-ISA hardware replay comparing the symbolic emulator against the runner's CPU, and 163 K-hash-cached inductive machine-code proofs (50 smoke cases, all 24 `memmem`/`strstr` targets, and 89 unbounded size-class kernels, automatically re-proving any changed kernel); the full extended proof graph tracks all 7 bundles, all 108 size-class kernels (including JCC-padded twins), all 24 substring targets, and all 12 derived wrappers. Instead of hand-maintained per-CPU tables, startup dispatch evaluates a 4.3 KiB `i16` Tikhonov-regularized linear model in `.rodata` from CPUID and cache geometry, plus a lock-free `rdpid` cache for P/E-core switching on hybrid Intel chips. The dispatcher is evaluated by leave-one-architecture-out: drop an entire CPU family from the training set and check how close the predicted kernels stay to optimal.

## Benchmarks vs. glibc 2.43

Measured across **56 x86-64 CPUs (32 microarchitectures)** under active L3/SMT background load with mandatory read-after-write ([interactive fleet explorer](https://view.homelab.cam/view/8bbd7417fb6986b14243b78301fba4e4b249a680dfae868c7b598bd07cacebb1/)).

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="doc/fleet-56cpu-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="doc/fleet-56cpu-light.svg">
  <img alt="str vs. glibc 2.43 across 56 x86-64 CPUs" src="doc/fleet-56cpu-light.svg">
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
- [`dev/lab/README.md`](dev/lab/README.md): running the lab, retraining weights from the 56-CPU fleet, interactive HTML fleet explorer, and chroot benchmarks.

## Prior work

TL;DR: we are faster than all of these on our hardware fleet.

- [glibc (`sysdeps/x86_64/multiarch`)](https://sourceware.org/git/?p=glibc.git;a=tree;f=sysdeps/x86_64/multiarch): the reference hand-written x86-64 assembly suite with IFUNC dispatch, and our primary benchmark baseline.
- [FreeBSD libc (`lib/libc/amd64/string`)](https://github.com/freebsd/freebsd-src/tree/main/lib/libc/amd64/string): BSD-licensed x86-64 SIMD string implementations using IFUNC dispatch.
- [LLVM libc (`libc/src/string`)](https://github.com/llvm/llvm-project/tree/main/libc/src/string): C++ template-based memory and string primitives (`memory_utils`) built from compiler-lowered blocks instead of hand-written assembly.
- [Agner Fog's `asmlib`](https://www.agner.org/optimize/#asmlib): hand-tuned x86/x86-64 assembly library with CPUID dispatch and microarchitectural tuning across Intel and AMD generations.
- [Go (`internal/bytealg` and `runtime`)](https://github.com/golang/go/tree/master/src/internal/bytealg): assembly implementations of `IndexByte`, `Equal`, `Compare`, and [`memmove_amd64.s`](https://github.com/golang/go/blob/master/src/runtime/memmove_amd64.s) with runtime CPU feature dispatch.
- [BurntSushi/memchr](https://github.com/BurntSushi/memchr): Rust SIMD `memchr`, `memrchr`, and `memmem` implementations using SSE2 and AVX2 intrinsics with runtime feature detection.

## Scope and license

x86-64 System V ELF ABI (Linux, FreeBSD, etc.; zero syscalls). Licensed under [MIT](LICENSE).
