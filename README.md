# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

A standalone, MIT-licensed x86-64 string and memory library (`memcpy`, `memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`, `strcat`, `strcmp`, `strspn`, `strcspn`, and 14 derived routines) that is **consistently faster than glibc 2.43 across all 43 tested x86-64 CPUs** — from a 2010 pure-SSE2 Phenom II to AMD Zen 5, Intel Arrow Lake, and Granite Rapids.

- **Single self-contained ELF object (`libstr.a`)**, zero external dependencies, zero `vzeroupper` in EVEX/AVX-512 code.
- **Custom SIMD DSL (`.sk`) compiled directly to x86-64 ELF in pure Python** — no `cc`, `as`, `ld`, or LLVM in the static build path.
- **Formally verified at two layers:** Bitwuzla proves SSA IR safety and `@spec` equivalence; Z3 symbolically executes the linked x86-64 machine code with loop induction.
- **Data-driven runtime dispatch:** a compact fixed-point Tikhonov model in `.rodata` chooses per-CPU kernels at startup from CPUID and cache geometry, with lock-free `rdpid` P/E-core switching on hybrid Intel chips.
- **Drop-in `LD_PRELOAD` shared library (`libstr.so`)** covering all 26 routines plus `_FORTIFY_SOURCE` wrappers.

## Performance vs. glibc 2.43

Geomean delta vs. pinned glibc 2.43 across **43 x86-64 CPUs (27 microarchitectures)** under active L3/SMT background load and mandatory read-after-write (negative = `str` faster; `z = 2.0`):

| Workload | Geomean vs glibc | Win / Tie / Loss | CPUs faster |
|---|---:|---:|---:|
| Mixed real-program trace (`<= 512 B`, 12 primitives) | **-0.45%** | 91 / 401 / 24 | 34 / 43 |
| Long-string & rare-path blocks (81 targeted blocks) | **-2.55%** | 141 / 183 / 20 | 43 / 43 |
| Large copy (`memcpy`, 513 B – 16 MiB) | **-3.11%** | 204 / 410 / 31 | 35 / 43 |
| Large overlapping move (`memmove`, 513 B – 16 MiB) | **-2.76%** | 360 / 859 / 71 | 37 / 43 |
| Large fill (`memset`, 513 B – 16 MiB) | **-2.87%** | 135 / 486 / 24 | 34 / 43 |
| Large compare (`memcmp`, 513 B – 16 MiB) | **-5.00%** | 334 / 375 / 22 | 39 / 43 |
| Large scan (`memchr`, 513 B – 16 MiB) | **-4.43%** | 325 / 416 / 44 | 39 / 43 |
| **Full corpus geomean** | **-3.17%** | **1,590 / 3,130 / 236** | **43 / 43** |

Mixed trace figures above are raw (including harness loop overhead); net of harness overhead on Zen 4/5 (`--accept`), mixed-trace geomean is `-7%` to `-19%` and long-string paths are `-25%` to `-29%`. On 9 unmodified Arch Linux binaries run via `LD_PRELOAD=libstr.so` (`sqlite3`, `sort`, `xmllint`, `xmlwf`, `bash`, `zstd`, `join`, multi-process pipeline), every workload matches glibc 2.43 bit-for-bit (SHA-256) with wall-clock parity within noise.

## Quick Start

Release builds use the committed [`dev/configs.sk`](dev/configs.sk) — **100% offline, zero network requests**.

### Static library (Python 3 only, no C compiler needed)

```sh
./build -j8 libstr             # -> .build/libstr.a (125 KiB single .o, 0 undefined symbols)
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

## Deep Dives

- **[`doc/language.md`](doc/language.md)** — Why a custom DSL (`.sk`) and Python compiler for x86-64 SIMD strings, compiler passes, `verify_codegen`, and syntax reference.
- **[`doc/corpus.md`](doc/corpus.md)** — Real-program call traces (`sqlite3`, `xmllint`, `sort`, `bash`, `find`, `brotli`, `zstd`), three-layer `workload.bin`, validation contracts, and out-of-lab `real_bench.py`.
- **[`doc/benchmarking.md`](doc/benchmarking.md)** — Avoiding L1/store-buffer/idle-L3 illusions, L3+SMT loaders, Holm–Bonferroni + overdispersed WLS, machine-code signatures, and the 43-CPU fleet.
- **[`doc/dispatch-ml.md`](doc/dispatch-ml.md)** — The 3.4 KiB `i16` Tikhonov model in `.rodata`, the Intel `CPUID.04` `l3_sharing` bug, lock-free hybrid P/E `rdpid` dispatch, and 27-architecture LOAO-CV results.
- **[`dev/proof/README.md`](dev/proof/README.md)** — Two-layer SMT verification (SSA IR + symbolic x86-64 ELF execution with Houdini loop induction and mutant refutation).
- **[`dev/lab/README.md`](dev/lab/README.md)** — Harness usage, retraining `dev/configs.sk` from `dev/lab/fleet.json`, and running `real_bench.py`.

## Scope & Limitations

- **x86-64 Linux only** (System V ABI). No ARM64 or Windows support.
- **26 routines (+ 4 `_FORTIFY_SOURCE` wrappers):** `strdup`/`strndup` (which require `malloc`) and routines such as `strchr`/`strncmp`/`strncpy` are intentionally out of scope for the static archive; under `LD_PRELOAD=libstr.so` they fall through to glibc.
- **Symbolic proof boundary:** 164 function/bundle targets and 12 derived wrappers are covered by the SMT proof graph; `memmem` and `strstr` (Two-Way algorithm relying on critical factorization) are checked via guard-page native replay rather than symbolic induction.
- **Static binaries and setuid binaries** ignore `LD_PRELOAD` (standard Linux loader behavior); link `libstr.a` statically for those.

## License

MIT — see [LICENSE](LICENSE).
