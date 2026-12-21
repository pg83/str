# Why a Custom DSL (`.sk`) and Python Compiler for x86-64 SIMD Strings

Every C library eventually faces the same choice for `memcpy`, `strlen`, `memchr`, and `strspn`:

1. Write C with `<immintrin.h>` and fight the compiler every time it inserts a `vzeroupper`, spills a mask register, widens a stack frame, breaks macro-fusion, or splits a 48-byte hot loop across two 64-byte cache lines.
2. Drop into thousands of lines of hand-maintained `.S` assembly glued together with C preprocessor macros: one copy each for SSE2, SSE4.2, AVX2, EVEX-256, EVEX-512, plus JCC-erratum padded twins.

`str` takes a third path: **3,724 lines of a domain-specific kernel language (`.sk`) compiled directly to a single 172 KiB x86-64 ELF object (116 KiB `.text`) by a self-contained Python compiler** (`dev/strcc.py` + `dev/opt/`). There is no `cc`, no `as`, no `ld`, and no LLVM in the library build path.

## One Implementation, Five ISAs, Two Formal Specs

Here is the core of [`strlen.sk`](../strlen.sk) (120 lines total for `strlen`, `strnlen`, `strlen_tail`, `strnlen_large`, and both formal `@spec` reference definitions across SSE2, AVX2, EVEX-256, and EVEX-512, plus JCC-padded twins):

```mojo
spec strlen(s: *u8) -> usize:
    i = 0

    while s[i]:
        i += 1

    return i


inline page_zero(s: cstr) -> mask:
    likely if in_page(s, W):
        return load(s) == 0

    return (load_aligned(align_down(s, W)) == 0).after(usize(s) & (W - 1))


kernel strlen(s: cstr) -> usize:
    if i = first(page_zero(s)):
        return i

    a = align_down(s, W) + W

    unroll for _ in 0..3 step a += W:
        if i = first(load_aligned(a) == 0):
            return (a - s) + i

    tail str_table.strlen_tail(a, s)


kernel strlen_tail(a: cstr, s: cstr) -> usize where a >= s:
    start = align_down(a, W)

    if i = first((load_aligned(start) == 0).after(a - start)):
        return (a - s) + i

    p = start + W

    until aligned(p, 4 * W) step p += W:
        if i = first(load_aligned(p) == 0):
            return (p - s) + i

    loop step p += 4 * W:
        g = load_aligned<pack4>(p)

        if i = first(g == 0):
            return (p - s) + i
```

Every construct in those 40 lines exists specifically for SIMD string code:

- **ISA-polymorphic `vec`, `W`, `mask`, and `pack4`:** `kernel` functions are instantiated across `sse2` (`W = 16`), `sse42`, `avx2` (`W = 32`), `evex` (`W = 32` with `k`-masks), and `evex512` (`W = 64`). `first(g == 0)` lowers to `vpminub` + `vpcmpeqb` + `vpmovmskb` + `tzcnt` on AVX2, and to `vpminub` + `vpcmpeqb %k0` + `kortest` / `kmov` + `tzcnt` on EVEX, without `#ifdef` soup or losing instruction-level control.
- **Bidirectional Hindley-Milner inference (`dev/opt/infer.py`):** `load(s) == 0` has no `<v16>`/`<v32>`/`<v64>` annotation; its vector width flows backward from the `mask` return type and forward from `W`.
- **Orthogonal `step` clauses:** `loop step p += 4 * W:` and `unroll for _ in 0..3 step a += W:` keep induction-variable increments separate from exit paths. That makes the code easier to read and hands the compiler frozen induction variables for strength reduction and SMT loop proofs.
- **Hard `tail` calls:** `tail str_table.strlen_tail(a, s)` is a compile-time contract, not an optional hint (`dev/opt/isel.py`). If a `tail` cannot lower to a zero-frame jump, compilation fails.
- **Structured `block` + `break` (no `continue` or loop-level `break`):** All non-return jumps target an explicit `block`. Computing a binding across branches uses a value-yielding `block` and `break` (for example `s = block:` with `if p = src: break p` / `if p = *last: break p` / `return null` in [`strtok.sk`](../strtok.sk), or chained `m = block when isa.EVEX: break ... else: break ...` and `m = block loop: ... break m0`). Every path must `break` with a value or diverge, giving an explicit, type-checked SSA merge without implicit tail expressions. Loops do not capture `break` or `continue`: exiting a loop wraps it in an outer labeled block (`block done for ...:` … `break done`), and skipping to the next iteration wraps the body in an inner labeled block (`for ... block next:` … `break next`).
- **Bitset iteration (`for i in bits(m):`):** Iterates over set bit indices of a SIMD `mask` or `u32`/`u64` integer via `ctz` and `b &= b - 1` (`blsr`), keeping candidate-draining loops in [`strstr.sk`](../strstr.sk) compact and safe under early exits.
- **Co-located `spec` definitions:** The compiler's own `--prove` pass proves IR equivalence directly against the `spec` function sitting five lines above the SIMD kernel (`141 Q.E.D.` with Bitwuzla).

## Static Pointer Capability & Refinement Checking (`dev/opt/caps.py`)

String kernels walk right up to unmapped page boundaries (`4096B`). A single unaligned 32-byte load crossing a page end is a latent SIGSEGV on strings ending near the top of a heap allocation.

`.sk` tracks pointer capabilities statically alongside types:

| Annotation / Predicate | Meaning |
|---|---|
| `*u8`, `*mut u8` | Non-null readable / writable pointer |
| `?*u8`, `?*mut u8` | Nullable pointer; refined to non-null inside `if p = src:` |
| `cstr`, `cstr[..n]` | NUL-terminated string (or bounded by `n`) |
| `*u8[n]` | Pointer valid for at least `n` bytes |
| `in_page(p, W)` | `(usize(p) & 4095) <= 4096 - W`: safe to execute an unaligned `W`-byte vector load without crossing a page boundary |
| `aligned(p, N)` | `(usize(p) & (N - 1)) == 0`: enables `load_aligned` and aligned-load promotion |

In `page_zero` above, `load(s)` is only accepted inside the `if in_page(s, W):` branch; the fallback aligns down to a `W`-byte boundary (which can never cross a 4 KiB page) and masks off leading bytes with `.after(usize(s) & (W - 1))`. Beyond the static checker, the IR prover formally verifies **28 page-safety obligations** in QF_ABV SMT across every vector load.

## What the Compiler Knows About x86-64 Silicon

Writing a small, focused compiler (~20k lines of Python including full x86-64 tables and ELF emission) lets us enforce microarchitectural invariants that general-purpose C compilers either refuse to guarantee or silently undo across versions:

1. **Zero `vzeroupper` in EVEX/AVX-512 code (`dev/opt/regalloc.py`):**
   On EVEX-256 and EVEX-512 units, the register allocator forbids the lower 16 vector registers (`ymm0..15` / `zmm0..15`) and allocates exclusively from `ymm16..31` / `zmm16..31`. Because Intel's SSE-AVX transition penalty only applies to upper halves of `ymm0..15`, EVEX kernels execute with **zero `vzeroupper` instructions** (verified after encoding by the post-linter).
2. **Automatic `vpternlogd` synthesis (`dev/opt/isel.py`):**
   Arbitrary 3-input bitwise vector DAGs (common in `strspn`/`strcspn` and byte-class filters) are matched and lowered to a single `vpternlogd` instruction with the exact permuted 8-bit truth table.
3. **Cross-ISA ICF & bundle devirtualization (`dev/opt/library.py`):**
   Instantiating all 20 `.sk` files across 5 ISAs creates duplicates (e.g., an EVEX kernel that compiles to identical instructions as AVX2, or identical byte sequences across bundles). Fixed-point ISA-level and byte-level Identical Code Folding currently prunes **31 redundant higher-ISA duplicates** and folds **29 identical functions** (saving 5,756 bytes of `.text`). Inside each of the 7 CPU bundles, calls through `str_table` whose targets are fixed for that bundle are devirtualized to direct RIP-relative jumps.
4. **Tarjan SCC interprocedural clobber & stack-alignment narrowing (`dev/opt/library.py`):**
   Standard System V ABI assumes every call clobbers all caller-saved registers and requires 16-byte stack alignment. Because the entire library compiles as one closed module, the compiler computes exact physical register clobber sets and stack-alignment requirements over the call graph's strongly connected components. In the current release build, **54 of 95 internal calls** have narrowed clobber sets and **55 need no 16-byte stack alignment**, letting hot entry points avoid `push`/`pop` prologues altogether.
5. **Layout, entry phase, 64B hot-loop alignment, and JCC erratum padding (`dev/opt/asm.py`):**
   - Each bundle's 12 hot entry points are packed contiguously into **1–2 4 KiB pages** (`3.9–7.5 KiB` per bundle).
   - Compact hot loops (`<= 128B`) are aligned to **64-byte L1I cache-line boundaries** (`chr_loop_avx2` is 48B / 11 fused uops in a single 64B cache line; `chr_loop_sse2` is 64B in a single line).
   - Entry phases are selected with `auto_phase` for decoded stream buffer (DSB) / uop-cache alignment and macro-fusion.
   - For Intel Skylake/Kaby Lake/Coffee Lake/Cascade Lake steppings affected by the JCC erratum, the assembler generates padded twins where no conditional/unconditional jump or fused `cmp+jcc` crosses or ends on a 32-byte boundary.
6. **Self-distrusting post-linter (`verify_codegen` in `dev/opt/library.py`):**
   The compiler does not trust its own backend. After emitting final ELF machine bytes, it decodes every single instruction in the output archive and asserts:
   ```text
   lint: OK (274 functions, 95 calls/54 IPA-narrowed/55 no-align16:
     0 zmm leaks, 0 evex vzeroupper/low-bank, 0 illegal encodings,
     0 jcc crossings, 0 clobber/align violations)
   libstr.o: 303 functions in one .text, 29 names exported
   ```

## Quick Syntax Reference

| Construct | Example | Notes |
|---|---|---|
| Exported C symbol | `@export_c(str_strlen)` `fn str_strlen(s: cstr) -> usize:` | Unmangled ELF symbol; internal symbols use `_SK` mangling |
| ISA-polymorphic kernel | `kernel strlen(s: cstr) -> usize:` | Instantiated per ISA unit (`sse2`..`evex512`) |
| Size-class kernel | `@kernel(fill, 9..24)` `kernel fill_nt(...)` | Registers candidate for Tikhonov dispatch model |
| Formal specification | `spec strlen(s: *u8) -> usize:` | Proved equivalent to kernels by `strcc.py --prove` |
| Compile-time guard | `when isa < evex512:` / `when is_chr:` | Lexically pruned; supports chained headers (`when ... fn ...:`) |
| Orthogonal loop step | `while end - a >= 4 * W step a += 4 * W:` | Step executes on every back-edge, never on early `return` |
| Unrolled loop | `unroll for _ in 0..3 step a += W:` | Compile-time unroll with explicit step |
| Bitset iteration | `for i in bits(m):` | Iterates set bit indices (`usize`) of a SIMD `mask` or integer via `ctz` + `b &= b - 1` |
| Structured `block` + `break` | `x = block:` … `break val` / `block done for ...:` / `for ... block next:` | Explicit SSA value merge and structured loop exit / next-iteration without `continue` or `goto` |
| Guaranteed tail call | `tail str_table.strlen_tail(a, s)` | Compile error if not lowered to a jump |
| Branchless select | `select(i < n, (*mut void)(s + i), null)` | Lowers to `cmov` / masked select |
| Register pin | `pin(x)` | Prevents rematerialization or sinking across loops |
| Alignment & page safety | `align_down(p, W)`, `in_page(p, W)`, `aligned(p, 64)` | Checked by `caps.py` and QF_ABV IR proofs |
| Vector / mask ops | `load(p)`, `load_aligned<pack4>(p)`, `splat(c)`, `first(m)`, `m.after(off)`, `m.keep_low(n)` | Lowered to SSE2/AVX2 `pmovmskb` or EVEX `k`-masks |

For the full grammar and compiler passes, start at [`dev/opt/lang.py`](../dev/opt/lang.py), [`dev/opt/isel.py`](../dev/opt/isel.py), and [`dev/opt/library.py`](../dev/opt/library.py).
