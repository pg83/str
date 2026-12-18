# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Permissively licensed string and memory functions for x86-64: `memcpy`,
`memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`,
`strcat`, `strcmp`, `strspn`, `strcspn`. Written in the project's kernel DSL (`.sk` — indentation-based syntax,
Hindley-Milner type inference, first-class SIMD vectors/masks, static pointer capability & refinement checker for
`*mut`/`cstr`/`*T[n]`/`?*T`/`in_page`/`aligned`, orthogonal `step` and `where` blocks, zero C preprocessor or inline
asm), compiled by the project's Python compiler,
and dispatched once by `cpuid` through one table of primitives. Built on top of
these in their respective family files: `bcmp`, `bcopy`, `bzero`,
`explicit_bzero`, `mempcpy`, `strncat`, `strlcpy`, `strlcat`, `strpbrk`,
`strsep`, `strtok`, `strtok_r`, `memmem`, `strstr`. The archive is one object
and takes no name from outside (`strdup` and `strndup`, which need `malloc`,
are left to the C library); meant to be linked into a static libc in place of
its string routines.

## Build

```sh
./build -j8 libstr             # .build/libstr.a; Python only, no cc in the path
./build -j8 libstr_wasm2o      # .build/wasm2o/libstr.o: the same code in pizdos's wasm2o convention
python3 dev/style.py --check
python3 -m unittest discover -s dev
```

The compiler in `dev/strcc.py` and `dev/opt/` builds all `.sk` files as one
module (default module-wide visibility, no `pub` keyword). Each function file
(`memcpy.sk`, `bcopy.sk`, `mempcpy.sk`, `strlen.sk`, `strlcpy.sk`, `strstr.sk`,
`strtok.sk`, ...) co-locates its exported `@export_c(name)` entry points,
polymorphic `kernel` / `@kernel(...)` implementations, and `spec` formal references. `kernel`
functions are instantiated across the ISA units (`sse2`..`evex512`) with
automatic ISA propagation and fixed-point ICF deduplication; every non-exported
function and object is mangled with the `_SK` prefix (`dev/opt/mangle.py`). The
compiler decodes emitted functions to check ISA restrictions and the 32-byte
branch boundaries in JCC-padded copies. It chooses the entry phase using
`auto_phase` in `dev/opt/asm.py`. Optional settings in `dev/profiles.json`
take precedence over `dev/phases.json`.

`dev/rules.py` fits Tikhonov-regularized dispatch models to the saved measurements indexed in
`dev/lab/fleet.json` (fetched as individual cached nodes from
`view.homelab.cam` by `build.py`) and emits `.build/configs.sk` with compact `i16` fixed-point
weight tables. At startup, `dispatch.sk` uses CPU features to choose one of seven bundles
(sharing functions, parameters and branch padding) and evaluates the Tikhonov model with CPU
and cache facts to solve exact `<= 3`-regime size-class tables. See [the lab](dev/lab/README.md)
for benchmarking and comparing builds.

```sh
./build -j8 lab                # .build/lab/bench and its workload
dev/lab/lab.py run --tag t1    # validation, trace, grid, acceptance
dev/lab/lab.py solve .lab/t1/out.txt
```

## Verification

```sh
python3 dev/lab/check_dispatch.py   # compare compiled decisions with the Python model
./build proof_check_targets         # check proof symbols and dependencies against the ELF
./build -j8 prove_symbolic          # IR and machine-code smoke proofs, no native execution
./build -j8 prove                   # IR proofs, machine-code smoke suite and hardware replay
```

The dispatch check uses the host C compiler and falls back to the lab
toolchain and sysroot when system headers are missing. CI runs the dispatch
check and `prove_symbolic` with `ld.lld`, Z3 and Bitwuzla. The symbolic
proofs can check AVX-512 instructions on a host without AVX-512. See the
[proof guide](dev/proof/README.md) for solver requirements, CPU requirements
and the optional extended proof graph.

## License

MIT, see [LICENSE](LICENSE).
