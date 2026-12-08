# str

[![CI](https://github.com/pg83/str/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/pg83/str/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

Permissively licensed string and memory functions for x86-64: `memcpy`,
`memmove`, `memset`, `memcmp`, `memchr`, `strlen`, `strnlen`, `strcpy`,
`strcat`, `strcmp`, `strspn`, `strcspn`. Written in a small C dialect with
builtin SIMD operations, compiled by the project's Python compiler, and
dispatched once by `cpuid` through one table of primitives. Made of these
(`derived.c`): `bcmp`, `bcopy`, `bzero`, `explicit_bzero`, `mempcpy`,
`strncat`, `strlcpy`, `strlcat`, `strpbrk`, `strsep`, `strtok`, `strtok_r`,
`memmem`, `strstr`. The archive is one object and takes no name from
outside (`strdup` and `strndup`, which need `malloc`, are left to the C
library); meant to be linked into a static libc in place of its string
routines.

## Build

```sh
./build -j8 libstr             # .build/libstr.a; Python only, no cc in the path
./build -j8 libstr_wasm2o      # .build/wasm2o/libstr.o: the same code in pizdos's wasm2o convention
python3 dev/style.py --check   # the formatting gate CI runs
```

The library: `common.h`, `dispatch.c`, `derived.c`, `sse2.c`, `sse42.c`,
`avx2.c`, `evex.c`, `evex512.c`. The compiler: `dev/strcc.py`, `dev/opt/*`,
`dev/x86.py`, `dev/encode.py`. `dev/phases.json` holds each function's
measured entry offset within its 64-byte line.

`configs.inc`, the table `dispatch.c` picks from, is what measurements said.
The bench that takes them is `dev/lab`, which needs a C compiler and a glibc
to be taken against, so CI does not build it; see
[dev/lab/README.md](dev/lab/README.md).

```sh
./build -j8 lab                # .build/lab/bench and its workload
dev/lab/lab.py run --tag t1    # validation, trace, grid, acceptance
dev/lab/lab.py solve .lab/t1/out.txt
```

## License

MIT, see [LICENSE](LICENSE).
