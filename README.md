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

## The tables

`configs.inc`, which `dispatch.c` includes, is not written by hand and is
not code: it is the measurements' answer, one table per kind of machine,
every slot and every size class of it decided on its own. A kind is a set of
the facts `cpuid` tells (`dispatch.h`'s `STR_*`, the JCC erratum among
them). It was read from 32 runs of the bench, eight on each of four
machines (Ryzen AI 9 HX 370, Xeon Gold 6148, Xeon E5-2696 v4, Xeon E5-2690
v4). Those runs, and the bench that made them, are in the history at
`848152a` under `dev/lab/`; the bench is being built again, and until it is
there is no way here to measure a change. How the tables were chosen, which
is what a new bench has to do again:

- A **kernel** is the unit, not a library: every implementation of every
  primitive, each of our slot choices, each glibc IFUNC variant, each of
  FreeBSD's, musl's, LLVM libc's and asmlib's. A slot's candidates are the
  ones `common.h` declares correct there and the CPU executes, widest
  instruction set first, a `_jcc` twin only on a CPU with the erratum.
- **Below 513 bytes** a slot is decided on the workload's mixed trace
  without its calls above 512 bytes: the table that ran against the same
  table with that one slot replaced, so everywhere the call does not reach
  the slot the two are one code measured twice.
- **From 513 bytes** a class is decided on a grid: one sequence of calls per
  class, each length drawn evenly within the class and each object's offset
  in its page evenly, 32 MiB of calls a slot, the kernel called directly.
- **One test** for both: the leader against each challenger in blocks of
  four runs, LRRL or RLLR at random, each block a fresh mapping and one
  unmeasured run of the leader; a one-sided sign-flip test of the blocks'
  log ratios at 30, 46, 70, 106 and 120 runs a side, Holm's 0.05 over the
  challengers split over the five looks; a challenger decided faster takes
  the lead. Of the candidates within the measurement's resolution (0.4% on
  the trace, 2% on the grid: the floor measured by running a table against
  itself) or Holm's z standard errors of the fastest, the first by the CPU's
  facts takes the slot.
- **Under load, always.** A worker on every other core measures its own
  slots the while, and the acceptance and the per-function tournaments load
  the other cores with the same work thrown away. Alone is not the machine a
  library runs on: on the Zen 5 `fill_nt_avx2` in the 8 MiB class was 28.9%
  faster than the leader with three neighbours and 25.7% slower alone, and
  memset against glibc was +0.6%, -7.8% and +3.4% alone on the three Xeons
  and +45.6%, +34.6% and +23.2% with the same A/B on every core.
- **The bench reads back what it wrote**, a byte a line and the last byte,
  right after each call. An ordinary store into a line that is not in the
  cache reads it first; `rep stosb`, `rep movsb` and the non-temporal stores
  do not, so a bench whose destination nobody reads hands those three the
  read for free: non-temporal memset at every size came out 33.72% faster
  than the Skylake-SP's whole table before the read-back and, after it,
  14.44% slower on the Zen 5 than the same kernel with a 1 MiB threshold.
- Every count of a measurement is **fixed before the run**, a figure is
  **net of the stand** (the same loop over the same trace with no call),
  the acceptance runs **a process a run**, and the hosts' **clock is held**
  at the nominal frequency for the length of a run.
- A number means something only from the measurement that **ranks** — the
  tournament with its test, its run count and its verdict. A single timed
  pass is for the counters beside it and ranks nothing.

## The workload

One trace of calls in a program's proportions (`memcpy` 25, `strlen` 20,
`strcmp` 12, `memset` and `memcmp` 10, `strcpy` 8, `strcspn`, `memmove` and
`memchr` 5, `strspn` 3, `strcat` 2, the derived functions 6 together,
`strnlen` and `strstr` 1 each), its sizes, alignments and contents drawn
from measured distributions: strings a median of 8 bytes, memory blocks of
14 to 29, and 1% of the copies and fills on a power-law tail from 4 KiB to
8 MiB. Each function also has a trace of its own, 131 072 calls long: a
short one replayed many times is learned whole by the branch predictor. The
generator took one seed and wrote 65 MB of source and destination with the
calls as offsets into them, so a measurement is the same wherever and after
whatever it runs.

A synthetic trace is not a program: its sizes are drawn call by call, where
a program's come in peaks the branch predictor learns. The two disagreed,
and by a factor of three: `rep stosb` for every size ran the memset trace
0.80x on the Zen 5 and lost 9% in file(1), whose 144-byte memset per magic
entry takes its slow start. So a change was judged on real programs too, by
their whole cycle counts.

## Results

The last measurement of the bench that was removed (at `848152a`), time per
call on that workload relative to glibc on the same host, lower is faster:

| platform | configuration | str | glibc 2.44 | FreeBSD | LLVM libc | musl 1.2.5 |
|---|---|---|---|---|---|---|
| Zen 5 (Ryzen AI 9 HX 370) | evex512 | **0.65** | 1 (22.4 ns) | 1.34 | 1.46 | 2.27 |
| Skylake-SP (Xeon Gold 6148) | evex | **0.81** | 1 (36.2 ns) | 1.17 | 1.30 | 1.73 |
| Broadwell-EP (Xeon E5-2690 v4) | avx2 | **0.96** | 1 (37.1 ns) | 1.13 | 1.30 | 1.55 |

Those three were measured on an idle core, which is the comparison this
project no longer makes. The same tables against glibc on the full mixed
trace, net of the stand, under the load of the same A/B on every other core:
the Zen 5 -29.06%, decided at 30 runs a side; the Skylake-SP +3.64%, the two
Broadwells -3.27% and +0.87%, all three the same at 120 runs a side. The
same table against itself there was -0.06%, every look within 0.1%, so what
those three figures say is that on the Xeons the two libraries are level.

## License

MIT, see [LICENSE](LICENSE).
