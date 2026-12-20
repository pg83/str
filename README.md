# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A standalone, MIT-licensed x86-64 string and memory library (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`, `strcat`, `strcmp`, `strspn`, `strcspn`, plus 14 derived routines) that is **consistently faster than glibc 2.43 across all 43 tested x86-64 CPUs** — from a 2010 pure-SSE2 Phenom II to 2025 AMD Zen 5, Intel Arrow Lake, and Granite Rapids.

- **Single 125 KiB ELF object (`libstr.a`), zero external dependencies, zero `vzeroupper` in EVEX/AVX-512.**
- **3,686 lines of a custom SIMD DSL (`.sk`)**, compiled directly to x86-64 ELF by a pure-Python compiler — **no `cc`, `as`, `ld`, or LLVM** in the static library build path.
- **Formally verified at two layers:** `Bitwuzla` proves 141 SSA IR obligations (page safety, optimization validation, `@spec` equivalence), and `Z3` symbolically executes the linked x86-64 machine code with Houdini loop induction.
- **3.4 KiB `i16` Tikhonov dispatch model in `.rodata`:** solves exact `<= 3`-regime size-class tables at startup from CPUID and cache geometry (`1.78%` mean leave-one-architecture-out regret across 27 microarchitectures), plus **lock-free `rdpid` P/E-core switching** on hybrid Intel chips.
- **Drop-in `LD_PRELOAD` shared library (`libstr.so`, 157 KiB):** zero-`TEXTREL` override for 26 libc routines + 4 `_FORTIFY_SOURCE` wrappers.

---

## Performance vs. glibc 2.43

Measured across **43 logical x86-64 hosts (27 microarchitectures, 136 validated runs, 4,956 cells, `z = 2.0`)** on recorded call traces from real Linux applications (`sqlite3`, `xmllint`, `sort`, `bash`, `find`, `brotli`, `zstd`) plus 513 B – 16 MiB size classes under active L3/SMT background load and mandatory read-after-write:

- **43 / 43 CPUs faster than glibc 2.43 by geomean** (`-3.17%` fleet geomean, **`1.033×`**).
- **1,590 wins / 3,130 ties / 236 losses** (`32.1%` / `63.2%` / `4.8%` — **`6.7:1` win-to-loss ratio**).

Representative slice of the 43-CPU fleet (negative = `str` faster than glibc 2.43):

| CPU | Microarchitecture / Bundle | Geomean vs glibc | Win / Tie / Loss |
|---|---|---:|---:|
| AMD Phenom II X6 1045T | K10 (`base`, pure SSE2) | **-2.10%** | 24 / 84 / 4 |
| Intel Core i5-2400 | Sandy Bridge (`sse42`, `!ERMS`) | **-2.53%** | 25 / 77 / 10 |
| Intel Xeon E5-2696 v4 | Broadwell-EP (`avx2`) | **-2.01%** | 30 / 83 / 3 |
| Intel Xeon Gold 6148 | Skylake-SP (`evex_jcc`) | **-5.71%** | 49 / 63 / 4 |
| Intel Core i7-11800H | Tiger Lake (`evex512`) | **-6.22%** | 48 / 64 / 4 |
| Intel Core i7-14700K (E / P) | Raptor Lake hybrid (`avx2` + `rdpid`) | **-3.26% / -0.48%** | 45/67/4 · 5/108/3 |
| Intel Core Ultra 5 225F (E / P) | Arrow Lake hybrid (`avx2` + `rdpid`) | **-4.49% / -1.06%** | 60/51/5 · 31/67/18 |
| Intel Xeon Gold 6338 | Ice Lake-SP (`evex512`) | **-6.77%** | 64 / 48 / 4 |
| Intel Xeon Gold 6526Y | Emerald Rapids (`evex512`, `FSRS+FZRM`) | **-5.60%** | 27 / 89 / 0 |
| AMD EPYC 9V45 | Zen 5 cloud VM (`evex512`) | **-5.13%** | 65 / 35 / 16 |
| AMD Ryzen AI 9 HX 370 | Zen 5 desktop/mobile (`evex512`) | **-6.70%** | 69 / 42 / 5 |

On live mixed real-program acceptance (`--accept`, 3 runs, net of harness overhead):

- **Ryzen AI 9 HX 370 (Zen 5):** `-9.24%` overall geomean (`-13.34%` recorded real trace, `-25.13%` long-string paths; faster than glibc on all 12 core primitives).
- **EPYC 9654 (Zen 4 KVM):** `-11.90%` overall geomean (`-19.47%` mixed trace, `-28.99%` long-string paths).
- **Unmodified Arch Linux binaries via `LD_PRELOAD=libstr.so`** (`sqlite3`, `sort`, `xmllint`, `xmlwf`, `bash`, `zstd`, `join`, multi-process `pipeline`): **exact SHA-256 output parity** across all 9 workloads, matching glibc wall time within noise (`+0.14%` mean, all `p > 0.17`).

---

## Quick Start

Release builds use the committed [`dev/configs.sk`](dev/configs.sk) — **100% offline, zero network requests**.

### Static library (Python 3 only, no C compiler needed)

```sh
./build -j8 libstr             # -> .build/libstr.a (125 KiB single .o, 0 undefined symbols)
./build -j8 libstr_wasm2o      # -> .build/wasm2o/libstr.o (pizdos's wasm2o convention)
```

Exported C ABI symbols use the `str_` prefix (`str_memcpy`, `str_strlen`, …) for embedding into a static libc without colliding with the host C library.

### Drop-in `LD_PRELOAD` replacement (`libstr.so`)

Requires any host C compiler (`cc`, `clang`, or `gcc`) to link the freestanding shim — no sysroot download:

```sh
./build -j8 libstr_so          # -> .build/libstr.so (157 KiB, PIC/RELRO, zero TEXTREL)
LD_PRELOAD="$PWD/.build/libstr.so" sqlite3 ...
```

`libstr.so` exports zero-overhead aliases for **26 standard routines** (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`, `strcat`, `strcmp`, `strspn`, `strcspn`, `bcmp`, `bcopy`, `bzero`, `explicit_bzero`, `mempcpy`, `strncat`, `strlcpy`, `strlcat`, `strpbrk`, `strsep`, `strtok`, `strtok_r`, `memmem`, `strstr`) plus **4 `_FORTIFY_SOURCE` wrappers** (`__memcpy_chk`, `__memmove_chk`, `__memset_chk`, `__mempcpy_chk`). Unimplemented libc routines (such as `strchr`, `strncmp`, or `strdup`) fall through transparently to glibc.

### Verification & Benchmarks

```sh
python3 dev/style.py --check
python3 -m unittest discover -s dev
./build -j8 prove_symbolic     # 141 IR proofs (Bitwuzla) + machine-code smoke proofs (Z3)
./build -j8 lab                # static bench binary against pinned glibc 2.43
dev/lab/lab.py run --tag t1    # validate, trace, grid, and acceptance on your CPU
./build -j8 lab_real           # build Arch chroot + SHA-256 smoke-check 9 real apps
```

---

## A Taste of `.sk`

One 15-line kernel in [`strlen.sk`](strlen.sk) compiles to SSE2, AVX2, EVEX-256, EVEX-512, and JCC-padded twins, checks page safety statically and via QF_ABV SMT, and is proved equivalent to the co-located `spec strlen`:

```python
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
```

`load(s) == 0` infers its vector width from `W` and `mask`; `first(...)` lowers to `pmovmskb + tzcnt` on SSE2/AVX2 and to `k`-masks on EVEX; `in_page(s, W)` gates unaligned loads; `tail` is a hard zero-frame contract; and EVEX allocates exclusively from `ymm16..31` / `zmm16..31` so no `vzeroupper` is ever emitted.

---

## Deep Dives

- **[`doc/language.md`](doc/language.md)** — Why a custom DSL (`.sk`) and Python compiler for x86-64 SIMD strings, compiler passes, `verify_codegen`, and syntax reference.
- **[`doc/corpus.md`](doc/corpus.md)** — Real-program call traces (`sqlite3`, `xmllint`, `sort`, `bash`, `find`, `brotli`, `zstd`), three-layer `workload.bin`, validation contracts, and out-of-lab `real_bench.py`.
- **[`doc/benchmarking.md`](doc/benchmarking.md)** — Avoiding L1/store-buffer/idle-L3 illusions, L3+SMT loaders, Holm–Bonferroni + overdispersed WLS, machine-code signatures, and the 43-CPU fleet.
- **[`doc/dispatch-ml.md`](doc/dispatch-ml.md)** — The 3.4 KiB `i16` Tikhonov model in `.rodata`, the Intel `CPUID.04` `l3_sharing` bug, lock-free hybrid P/E `rdpid` dispatch, and 27-architecture LOAO-CV results.
- **[`dev/proof/README.md`](dev/proof/README.md)** — Two-layer SMT verification (SSA IR + symbolic x86-64 ELF execution with Houdini loop induction and mutant refutation).
- **[`dev/lab/README.md`](dev/lab/README.md)** — Harness usage, retraining `dev/configs.sk` from `dev/lab/fleet.json`, and running `real_bench.py`.

---

## Scope & Limitations

- **x86-64 Linux only** (System V ABI, plus optional `wasm2o` ABI). No ARM64 or Windows support.
- **26 routines (+ 4 `_FORTIFY_SOURCE` wrappers):** `strdup`/`strndup` (which require `malloc`) and routines such as `strchr`/`strncmp`/`strncpy` are intentionally out of scope for the static archive; under `LD_PRELOAD=libstr.so` they fall through to glibc.
- **Symbolic proof boundary:** 164 function/bundle targets and 12 derived wrappers are covered by the SMT proof graph; `memmem` and `strstr` (Two-Way algorithm relying on critical factorization) are checked via guard-page native replay rather than symbolic induction.
- **Static binaries and setuid binaries** ignore `LD_PRELOAD` (standard Linux loader behavior); link `libstr.a` statically for those.

---

## License

MIT — see [LICENSE](LICENSE).
