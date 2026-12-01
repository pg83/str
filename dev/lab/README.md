# The kernel lab

Every implementation of every primitive (`memcpy memmove memset memcmp strlen
strcpy strcat strcmp strspn strcspn memchr strnlen`) is a *kernel*: validated, then
timed over sizes, alignments and workload traces, on every host we have.
A kernel is the unit, not a library: each glibc IFUNC variant, each of our
configurations and slot choices, each new idea in `kernels/`.

```
ix run lib/c bld/compiler -- ./build lab            # .build/lab/kbench, .build/lab/workload.bin
.build/lab/kbench --list                            # every kernel, what it needs
.build/lab/kbench --validate-only --jobs 12
.build/lab/kbench --cpu 2 --prims strlen --kernels kl/,glibc/__strlen_evex,ours/evex512 --sizes quick --regimes lat
dev/lab/run.py --tag r1 -- --regimes thr,lat        # local, lab2, lab3 in parallel: .lab/r1/<host>/, the lab hosts' clock held
dev/lab/run.py --tag m1 --hosts lab2 --clock free -- --prims none --no-matrix --mixed --table 'old=evex:strlen=strlen_evex_jcc'
dev/lab/report.py r1 --regime lat                   # winners per size bucket, where ours lose
dev/lab/run.py --tag lib-1 -- --prims none --no-matrix --libs   # whole libraries on the workload (repeat: lib-2..5)
dev/lab/libs.py 'lib-*'                             # the platform x library table, glibc = 1
dev/lab/run.py --tag h-1 --hosts lab3 -- --prims none --no-matrix --libs --hybrid --pmu cycles,branch-misses,r0479
                                                    # ours with each function glibc's in the mix; counters per call
ix run lib/c bld/compiler -- python3 dev/lab/base.py HEAD   # .build/lab/kbench-base and kbench-base-first: ours and HEAD's in one binary, in both link orders
dev/lab/run.py --tag ab-1 --binary .build/lab/kbench-base -- --prims none --no-matrix --libs && dev/lab/libs.py 'ab-*'
dev/lab/split.py .build/lab/workload.bin .lab/split.bin --traces memset --edges 0,128,256,512,4096
dev/lab/run.py --tag s-1 --trace .lab/split.bin -- --prims memset --no-matrix   # a trace per size bucket
ix run lib/c bld/compiler -- ./build lab_canary     # kernels broken on purpose: every one must be rejected
dev/lab/fleet.py add ~/res.txt                      # an output of strbench that came back: kept in dev/lab/fleet/ as it is
dev/lab/fleet.py solve --out .lab/fleet             # every machine's choices from the kept outputs, by one rule
```

The libraries but ours and asmlib (FreeBSD, musl, LLVM libc, strbench's glibc
island, the lab's kernels) are parts, dev/lab/parts.py, each a node of the
build (`lab_part_*`) that keeps it: nothing of ours goes into them, so a
change of ours or of kbench rebuilds kbench's own code and the link only, and
their compiles run at once (`BUILD_JOBS`). lab.py takes them by `--part
NAME=DIR` and makes any it is not given itself.

## The kernels

- **glibc 2.44** (Debian's static `libc.a`, also kbench's C runtime): every IFUNC
  variant of the twelve primitives, the `_rtm` ones too (glibc runs them on
  CPUs with RTM, Broadwell among them).
- **ours**: every configuration of `str_configs` as dispatch installs it
  (`ours/evex512`, the post pass's copies with direct calls); the host's
  configuration through the table (`ours/evex512.t`); and that with one slot
  of the primitive replaced by every other implementation of the slot
  (`ours/evex512.t+strcmp_tail=strcmp_tail_avx2`). A primitive's slots are its
  entry and the kernels behind it (`strcmp_tail`, `copy_back`, …). A set
  function's kernels behind the entry are two more slots a function (plan
  9): past its first 16 bytes of the text a set of one byte goes on in
  `strcspn_1` and of two in `strcspn_2` (the SSE2 entry, which has no such
  first block, passes them on at once). A copy's
  and a fill's kernels are the table's classes, one for each power of two of
  the length, and a class is a slot as any other: `ours/CONFIG.t+copy.12=copy_rep`
  is the table that ran with copy_rep in the class of 4097..8192 bytes.
  common.h's STR_COPY and STR_FILL say of a kernel only the classes it is
  correct in; which kernel a class gets is the measurements'.
- **FreeBSD** `lib/libc/amd64/string`: scalar, baseline and x86_64_v2 variants.
- **musl** 1.2.5: its string files (C, and x86_64 `memcpy`/`memmove`/`memset` in asm).
- **LLVM libc**: the string functions in the Linux configuration, built for
  x86-64-v2, -v3 and -v4 (`llvm/llvm_v3_strlen`).
- **asmlib**: Agner Fog's dispatchers and variants (`asm_memcpyAVX512BW`).
- **kl**: `kernels/*.c`, new ones.

What a kernel needs (SSE4.2, AVX2 = x86-64-v3, AVX-512 = x86-64-v4, ERMS, RTM) comes
from its name; a host runs the kernels it can. One binary serves every host.

## A new kernel

`kernels/<isa>_<anything>.c`, `<isa>` one of `sse2 ssse3 sse42 avx2 evex
evex512` (evex: AVX-512 at 256 bits). The file is compiled like our unit of
that level (`-O3 -march=…`, `-I` the repository for `common.h`). Every global
`kl_<prim>_<isa>_<name>` with the libc signature is a kernel; the `<isa>` of
the name is the file's. A kernel may call our primitives through `str_*` (a
hybrid: its own path for small sets, `str_strspn` beyond) and says so in its
name. The rules are the library's: read only the object's bytes and any byte
of the pages it lies in, write only the result's bytes, compare unsigned
bytes, `memmove` takes any overlap, `memchr` matches `(unsigned char)c`.

## Inputs

Nothing from outside is kept here. `deps.py` fetches, by sha256 with a
fallback URL each: Debian's `libc6-dev` 2.44-3 and `libgcc-16-dev`, musl
1.2.5, asmlib's zip, and the files of `freebsd.lock` and `llvm-libc.lock` one
by one at their pinned commits. `freebsd/` holds the three headers that make
FreeBSD's assembly link on Linux with every variant exported. `./build`
caches all of it by content.

## What is measured

- **Validation**, each kernel in a child process of its own (a crash, a hang
  or a wrong answer drops the kernel, not the run): sizes 0..160 and up to 12
  KiB, 20 offsets per pointer, high bytes, every overlap direction, guard
  pages on both sides of every object, strspn sets of 1 to 64 bytes (also at
  a page end).
- **The matrix**: scenarios (memmove disjoint and overlapping by ±1 and ±n/2;
  memset a byte and zero; memcmp/strcmp equal, differing first and last;
  strspn/strcspn sets of 1, 2, 4, 8, 16, 32 and 64 bytes, the powers of two
  over the scans' paths (1..16: pcmpistri, a byte's long scan a compare;
  32: a pair of pcmpistrm; 64: the tables), and of 24 and 40; memchr absent
  and last;
  strnlen with the NUL at n within the limit and with the limit n cutting a
  longer string),
  sizes (`full`: 0..64 each, then to 1 MiB, 115 points; `quick`: 34), offset
  pairs (22 for two pointers, 14 for one; `pe` ends the object at a page end).
  In a cell all kernels of the primitive in a shuffled order per round, a
  batch of about 40 us each, 5 rounds, the minimum and median ns per call of
  thread CPU time. Regimes: `thr`, independent calls; `lat`, each call's
  pointers depend on the previous result (what a caller that uses the result
  sees).
- **Traces** (`workload.py`): every function's trace of the workload and the
  long strspn/strcspn ones, each kernel, 7 passes, checksums against glibc.
  `--mixed`: the whole workload, each call's function drawn by the mix's
  weights (`workload.py MIX`, a float each: memcpy 25, strlen 20, strcmp
  12, memset and memcmp 10, strcpy 8, strcspn, memmove and memchr 5, strspn
  3, strcat 2, and derived.c's functions that allocate nothing a small flow,
  6 together, strnlen and strstr 1 each; explicit_bzero is left out: LLVM
  libc and FreeBSD have none), for whole tables: every configuration of ours, glibc as
  dispatched, and `--table NAME=CONFIG:SLOT=FN,...` (a configuration through
  the table, as `ours/CONFIG.t`, with slots replaced: a kernel slot as well
  as a public one, which takes any kernel of its primitive by symbol;
  `NAME=CONFIG:` replaces nothing and is the reference with the same calls.
  A configuration's own copies call their kernels directly, so a kernel
  replaced in their table would not be reached: until 2026-11-11 it was
  not, and such a table measured the configuration as it was). In the mix each function's branches see the others' in the
  history and the store buffer drains between calls: the per-function trace
  of memset is a benchmark of back-to-back memsets, where the order of the
  stores counts 1.3x, and the mix is not (there the branches on the size
  count). A clock license one function takes slows the others, which only
  the mix shows. The per-function traces are drawn on their own and long
  (131 072 calls): a short one replayed many times is learned by the branch
  predictor. `split.py` cuts a trace into size buckets (short, so the
  predictor learns them: for stores and loads, not for branches).
- **Hybrids** (`--hybrid`): the host's configuration of ours with one public
  function glibc's, for each function: which of ours lose to glibc's in the
  mix, the trace's change divided by the function's share being its cost a
  call there.
- **Two revisions in one binary** (`base.py REV`, `./build lab_base`): the
  libstr.a of REV linked beside this tree's with its symbols prefixed
  `base_`, the kernels `base/<config>`, the library `base` in `libs.py`, and
  with `--hybrid` ours with each function the base's. Two kbench builds
  differ in the place of everything; an A/B across binaries measured the
  stand, not the change.
- **The stand**, the loops over a trace, is in every number: built with
  every branch clear of 32-byte boundaries (Skylake's JCC erratum: a branch
  cut by one leaves the uop cache) and every block a jump lands on and
  every loop's head on a 64-byte line (the switch's first case right after
  its jump cost the empty stand 5.4 legacy-decoded uops a call of the
  memcpy trace on Broadwell; now none on any trace). Before plan 13 every
  block was on a line of its own, the ones fallen into too, and the path
  of a record ran through the padding: 12 of the empty stand's 29
  instructions were NOPs, 13 cycles a record on a Broadwell and 10 on a
  Skylake-SP where it is 8 and 7 now, still with no uop decoded. What is
  left is the loop's own taken branches, the switch's jump, the call, the
  return and the jump back: on a Zen 5 some two cycles each, 8.3 a record
  with strspn_avx2 over a short string and with nothing in its place
  alike, so a function that short the trace does not time there, and a
  time net of the stand is not one. It is linked first in `.text` with
  glibc's variants after it in a fixed order (`order.txt`), so that neither
  moves with a change of ours or of kbench. `--stand 0..3` runs one of four
  copies 16 bytes apart. Before, moving the stand by 16 bytes took its
  legacy-decoded uops from 14 to 36 a call on Skylake-SP and moved ours'
  strcmp by 25% and glibc's memcmp by 7%, in opposite directions; after, the
  four copies (same shape, different addresses) agree on the mixed trace
  within 1-2%, on the short calls' gross times within 4% (ours and glibc
  alike); a net time can move more, as the empty stand's own does (memcmp
  on Skylake-SP: the gross time of ours equal in all four, the stand 5.2
  or 4.9 ns, the net 2.5..2.9).
- **Counters** (`--pmu cycles,instructions,branches,branch-misses,rHEX`):
  perf_event_open for the thread in user mode, one more pass of each trace
  after the timed ones, per call in the column `pmu`; rHEX is a raw event
  (Intel: umask << 8 | event, cmask << 24), more events than counters take
  turns, scaled.
- **Whole libraries** (`--libs`, the workload stand of the old bench.c
  `--workload`): ours as dispatched, glibc as dispatched, FreeBSD, LLVM libc
  at the host's level, musl, asmlib, each with its own function for every
  primitive and for every derived function (ours through the table, as
  derived.c calls them; the others' by name, `parts.py DERIVED`, taken as they
  are: the mixed trace's checksum against glibc is their check; strnlen is a
  primitive since 2026-11-11, validated and in the matrix like memchr), on the
  mixed trace and every function's trace; noop measures the stand's own
  cost per call, which `libs.py` subtracts. A library runs a trace only with
  a valid function for every call in it.
- **The core's clock** of every trace pass from APERF/MPERF where
  `/dev/cpu/N/msr` can be read (root: the lab hosts; here run.py uses sudo):
  turbo and the AVX-512 licenses in numbers (the `ghz` column).

On the lab's hosts the clock is held at the nominal frequency for a run
(`freq.py`: boost or turbo off, the performance governor, or on a host
without cpufreq every core's HWP request pinned at its guaranteed ratio) and
given back after. The workstation's is left as it is: other work runs there,
and a run is one CPU; its boost and governor are whatever they were. kbench
measures the clock at the start and the end with a chain of dependent adds.

`out.csv.gz` has `prim,scenario,regime,n,align,kernel,min_ns,med_ns,iters,ghz,pmu`;
`meta.json` the host, its features, glibc's and our dispatch, every kernel and
its validation; `run.json` the commit, the binary's hash and the options.

## The fleet

The hosts we only hear back from run strbench once; its outputs are the data the
choices of dispatch.c stand on, kept whole in `fleet/` (xz, named by the machine
and the output's CRC-32; `builds.json` says which commit a build id is and which
functions changed since). `fleet.py solve` reads them all and decides by one
rule, stated at its top: each slot's candidates against the table that ran, on
the traces and at every size, past the run's own noise (measured on code that
is the same); the copies' and fills' thresholds from the sweeps' curves; the
entries' places; per class of machines, what its runs agree on; and where what
ran is behind another implementation measured on the same machine.

The tables of dispatch.c (str_configs) are made from these outputs at every
build, by `dev/rules.py`: nothing in them is typed. A kind of machine is a set of
the facts str_host_of tells; a slot's candidates are every implementation
common.h declares for it that the kind executes; `fleet.py`'s `choose()` takes
the one that loses least on the runs of the kind's machines, each candidate
against the best of them on the run, no table preferred. `dev/rules.py --why`
prints every slot's choice with what each candidate loses and on which runs;
DISAGREE there is a slot the kind's machines want differently, so a fact
dispatch.c does not tell yet, or work on the code. A new output in `fleet/`
(`fleet.py add`) is new tables at the next build.

A class of a copy or a fill is such a slot (`copy.12`, `fill.9`): its
candidates are the kernels STR_COPY and STR_FILL declare correct in it, and
the runs have each of them in that one class of the table that ran, on the
traces that reach the class, on the mixed trace, at the sizes of the class
by size and in the large copies and fills. A class no run of the kind
measured takes what the last measured class below it took, if that kernel is
correct there, and a kind with no run of the classes the widest unit's first
kernel. Nothing of a machine is read at start for it: the stores around the
caches are a kernel of a class as the loops and rep movsb are.

A threshold is made the same way where the outputs have it at several values
(a setting; `scan_tables` is the first): one implementation reads it from
str_table, the kind's table has its value, and
`choose_setting()` takes, of the values every machine of the kind measured,
the one that loses least. The outputs before plan 3 have two values of it, 1
and 2 KiB, as the two functions they were then (builds.json's `then`).

## Real programs: pizdos

The workload above draws every call's size on its own from a smooth
distribution; a program's sizes come in peaks at its call sites, and the
branch predictor learns them there. The two disagree: the evex512r
configuration's memset by rep stosb for every size ran the memset trace
0.80x on Zen 5 and lost 9% in file(1)'s decoder, whose 144-byte memset per
magic entry takes rep stosb's slow start from 128 bytes (the configuration
is gone since: see the programs' calls below). So real programs are a measurement of their own,
`pizdos.py`, and a change of a first block or a slot is judged by both:

```
ix run lib/c bld/compiler bin/go/lang/25 bin/zstd -- python3 dev/lab/pizdos.py build head=HEAD new=work
dev/lab/pizdos.py run --tag p-1                   # local, lab2, lab3 in parallel, 5 runs, the clock held
dev/lab/pizdos.py report 'p-*'                    # per host and program: the base's cycles, the others' ratios
dev/lab/pizdos.py build head=HEAD try=HEAD:avx2.fill_huge=fill_huge_sse2     # slots replaced, no commit
```

pizdos (github.com/pizd0s/kernel, pinned in `pizdos.py`) is an OS whose
processes are wasm modules; its loader wasm2o compiles them to x86-64 and
links our library in, built in the convention of the modules' code
(`strcc.py --abi wasm2o`), with the configuration `str_choose` picks for the
host. A module's `memory.copy` and `memory.fill` (but those of a constant
length up to 32 bytes, which the compiler expands) and lib/c's string
functions are calls of ours. The programs:

- **aot**: pizdos's compiler compiling itself, 6.7 G instructions; its
  memmove and memset calls are mostly of 4 to 16 bytes, in peaks;
- **im, pdf, djvu, svg, magic**: the decoders of pizdos's stand (decode
  release 16) over its corpus of 89 files, magic (file(1)) 200 times over;
- **py/NAME**: CPython, pizdos's python.o, on the stand's 14 benchmarks of
  the interpreter.

`build` unpacks pizdos into `.lab/pizdos/src/` and makes these inputs with
pizdos's own `./build` (its cache by content: some two minutes the first
time); then, for every `NAME=SPEC` (a revision, or `work`: the working tree,
optionally `:CONFIG.SLOT=FN,...` replaced in `dispatch.c`), our `libstr.o`
by that tree's own `strcc.py`, checked by its `tst/wasm2o.py` (revisions
from a1c43d5 on), and a wasm2o embedding it. The programs are compiled once,
by the first wasm2o: their code does not depend on our library, only their
calls do. `run` ships the bundle (`.lab/pizdos/bundle/`, 135 MB) to each host
once per content and calls every program with every wasm2o in turns, run
after run, on one core with the clock held as for kbench. A call's figure is
the whole process's cycles in user mode, its startup included (the same for
every wasm2o), by `count.c`: the counters opened for the child before it
execs, as perf stat does; the lab hosts have no perf. The output's digest
must not depend on the wasm2o, and `report` warns when it does. Results:
`.lab/T/<host>/pizdos.jsonl`, a line per call (cycles, instructions, wall,
user and system seconds, the driver's own `time` of its work where it
prints one, the digest); `run.json` with the bundle's id, pizdos's commit,
and every wasm2o's revision, replaced slots and `libstr.o`'s sha256.

A profile's share of a function is not its cost. With avx2's size trees
instead of the masked first blocks on Zen 5, memmove's and memset's samples on
the self-compile fell by half (1.86% of the cycles to 0.92%) and the
program's cycles stayed the same (-0.07% over 13 runs each): the samples
moved into the callers. The total is what this measures.

The programs' calls go into kbench too. `pizdos.py trace` records their
calls of memcpy, memmove and memset with a wasm2o whose GOT entries of them
are wrappers (`wasm2o/trace.go`: the length, both objects' offsets in the
module's memory, the call site) and writes a kbench workload,
`.lab/pizdos/traces.bin`. Each program gets a trace `pz/NAME` of 4 runs of
32768 consecutive calls spread over the program, the addresses compacted
by 4 KiB pages (their order, identity and alignment kept), both objects in
the destination pool as they were in one memory (`memmove_overlap`,
`memcpy_dst`), the pools zeros and not stored (version 2 of the format;
kbench resets only what a trace writes). The string functions are not
recorded: their bytes decide their work.

```
ix run lib/c bld/compiler bin/go/lang/25 bin/zstd -- python3 dev/lab/pizdos.py trace
dev/lab/run.py --tag pt-1 --trace .lab/pizdos/traces.bin -- --prims none --no-matrix --libs
dev/lab/libs.py 'pt-*'                            # the traces pz/NAME after the workload's
```

A program's calls come in its order: the sizes as its call sites make them,
learned by the branch predictor as in the program, and the same addresses
again. file(1)'s are a 144-byte memset and a 128-byte memmove by turns,
each at one address, 65 000 times a pass. Replayed on Zen 5 (4 runs, ns a
call net of the stand): glibc 2.66, rep stosb for every size 10.15, rep
stosb below 128 bytes (1318a0f) 3.35, evex512's masked memset 2.74; the
workload's memset trace ranks them the other way round. Over the 20
programs, the geometric mean of the ratios to glibc (2026-11-10): Zen 5
evex512r with rep stosb for every size 0.77, below 128 bytes 0.53, with
evex512's memset 0.32, so Zen 5 runs evex512 now; Skylake-SP evex 0.59;
Broadwell avx2 1.04, behind glibc on djvu, im, magic, CPython's dicts,
float and raytrace, and svg.

## strbench: hosts we only hear back from

The lab's hosts are ours to ssh into; most machines are not: a host someone
runs a binary on and sends back what it printed, once. strbench is kbench
for those, one static binary with its plan built in:

```
./build strbench                                   # .build/strbench/strbench (and check_workload)
./strbench > strbench.txt                          # there: some 6 to 15 minutes, stdout the results
./strbench --quick > q.txt                         # a short plan, to see that it runs
dev/lab/strbench.py check strbench.txt             # back here: whole? (lines, bytes, CRC-32 of its E line)
dev/lab/strbench.py report strbench.txt            # the host, the libraries on the workload, the tuned table, the large blocks
dev/lab/strbench.py import strbench.txt --tag sb-1 --host epyc-9654   # .lab/sb-1/epyc-9654/, as run.py leaves a run
dev/lab/report.py sb-1 --hosts epyc-9654; dev/lab/tune.py sb-1 --hosts epyc-9654; dev/lab/libs.py sb-1 --hosts epyc-9654
```

What it is made of, so that one binary runs anywhere and its numbers mean
the same as the lab's:

- **musl** 1.2.5 built from its tarball (dev/musl.py, the `musl` node; the
  test binaries link against it too) as its C library, statically: nothing
  of the host's is used, any x86-64 Linux runs it.
- **glibc** 2.44, Debian's libc.a as in kbench, as an island (parts.py
  `build_island()`): the objects that define its string functions, their IFUNC
  selectors and what they call, libc-start.o for its `init_cpu_features` and
  dl-tunables.o for the tunables' defaults, linked into one object with every
  name prefixed `glibc_`; what they name outside those objects is code of
  `__libc_start_main` and of the `_chk` failures, which never runs (a stub that
  aborts), or storage `init_cpu_features` writes. At startup kbench calls that
  init, then applies the IRELATIVE relocations musl's startup leaves alone, as
  glibc's static startup does: every slot gets what glibc's own selector
  picks on the host, the variants read the thresholds glibc computed there.
  On the Zen 5 here the island picks the variants a static glibc binary
  picks and computes the same thresholds (`strbench --facts` against kbench's).
- **ours** (libstr.a as built), **FreeBSD**, **LLVM libc**, **musl**'s string
  files and the lab's **kernels**, as in kbench; not asmlib (GPL: not for a
  binary given away) and no base revision.
- **The workload** made in the binary (workload.c): workload.py's generator
  in C, CPython's Mersenne Twister and the random module's algorithms with
  libm's functions as CPython calls them, so the same 65 MB, byte for byte
  (`check_workload` compares them), and not 65 MB of the binary's 1 MB.
- **ours four more times**, every function's entry at 0, 16, 32 or 48 bytes
  into its line (strcc.py `--phase`, names prefixed p0_ to p48_): the host's
  configuration of each on its primitives' traces, `alt/pN/CONFIG`, from which
  dev/phases.json's places for that host's class are read.

The plan (kbench `--auto`, what strbench runs without arguments; `--cpu N` to
choose the core, `--tty` to print to a terminal):

1. **the host**: cpuid's every leaf and subleaf, xgetbv, uname without the
   host's name, /proc/cpuinfo's model, microcode, flags and bugs of the CPU
   measured, the memory's size, cpufreq's driver, governor and boost, SMT,
   THP, perf_event_paranoid; our dispatch's choice, glibc's choice per
   function and the cache sizes and thresholds it computed;
2. **validation** of every kernel the host can run, in parallel on every CPU
   allowed, each in a child process as kbench validates;
3. on the **idlest CPU** (CPU 0 last; on Intel's hybrids also on the idlest
   small core): every trace of the workload with every kernel of its
   primitive (ours, each configuration whole and through the table with each
   slot replaced, glibc's every variant, the other libraries'), and every
   trace with every whole table (ours, glibc as dispatched, FreeBSD, musl,
   LLVM libc, ours with each function glibc's, the empty stand), 9 passes in a
   shuffled order; with the cycles, instructions and branch misses of a pass
   more where perf_event_open allows it (no clock is held: there is no root).
   Among ours since plan 6: **a class's kernels one against another**. A
   copy and a fill are keyed by the length's class (2^k < n <= 2^(k+1)), a
   kernel a class. For each class the table that ran reaches on a trace, the
   table with that one class another kernel the host executes and
   STR_COPY/STR_FILL declare correct there (`ours/CONFIG.t+copy.12=copy_rep`,
   `+copy.12=copy_nt_avx2`, `+fill.9=fill_rep`), on memcpy's, memmove's and
   memset's traces. Which classes a trace reaches is counted (step 5's
   reach), not known: an entry does the lengths it does itself, and a class
   no call of the trace gets to is the table that ran, measured again. From
   plan 14 each class the trace reaches also runs with a stub that returns
   at once (`+copy.22=stub`, never in a table): the trace's time less the
   stub's is the class's own time there, and a kernel's loss on the trace is
   taken against it, not against the whole trace, where a class of a few
   calls was lost in the time of all the others.
   (Plan 5 had a kernel in every class it may hold, below 4 KiB and from it
   apart, and a grid of a loop, rep from a class and the stores from a share
   of the L3; plan 4 the same as thresholds of the kernels then.) The
   validation runs such a table at its class's sizes, and none for a class
   above its sizes (they end at 12289 bytes): a kernel's larger classes are
   its code in the smaller ones, and the traces compare every table's
   results with glibc's;
4. **the tuned table**: tune.py's rule on those traces (a slot's
   implementation whose time over the primitives through it, weighted by the
   mix, gains 3%), then that table on the mixed trace beside the
   configuration's own and glibc's, 18 passes; then **every candidate on the
   mixed trace** (plan 2; 36 passes since plan 4): the configuration's table
   through the table with one slot another implementation, twelve at a time
   beside the empty stand and that table itself, twice (its two times: the
   mix's noise in the run); a class's kernels are among them, for the classes
   the mixed trace reaches: between a function's large copies the mix has the
   other functions' calls, and what a copy finds in the caches there is not
   what its own trace has. A
   candidate's own trace does not show what it costs the other functions; the
   tables' choice counts this as it counts the traces (`fleet.py`, `regrets()`);
5. **the matrix**: every kernel but the one-slot mixes and the lab's kernels,
   every scenario, the points to 16 KiB below and 64 KiB and 1 MiB, three
   alignments (0:0, 1:33, pe:pe; 0, 17, pe), as a line a cell (MK, M; before
   plan 12 at single lengths, which a library's loop was learnt at as ours
   was); then **every table of ours by size**, the
   one-slot ones too, at those three alignments to 16 KiB and at two, an
   octave a step, from 32 KiB to 1 MiB. To 16 KiB a point is not one length
   (plan 11): it is the lengths from the size before it in the list to its
   own, half an octave (4, 8, 12, 16, 24, 32, 48 ... 16384; regime `var`),
   and each call takes one of up to sixteen of them by a random byte of a
   megabyte of such, a stretch of it no pass has had before and every table
   of the pass has alike. One call again and again is what a branch
   predictor learns whole: a Broadwell ran strspn over 512 bytes with no
   branch mispredicted, 56 cycles, where the traces have 0.7 to 1.6
   mispredicted a call, and now and then did not learn it and took 90, one
   mispredicted exit of the loop a call, so the same code had two times in
   a point, 21.3 and 33.7 ns. With the lengths varied it has one, with 0.8 to
   1.0 mispredicted. A length that is the call's argument varies on the same
   bytes; a string's is in its bytes, so the strings of a point are copies
   apart, as many as 16 KiB hold and two at least. An overlapping move also
   walks (plan 7): on the same bytes it reads what the call before stored a
   few cycles ago, and the time said whether one call's stores line up with
   the next call's loads (a Zen 5: 1.4 ns for 32 bytes moved by 16, 11.5 ns
   for 24 moved by 12; walking, 1.6 ns both), so it goes round places a
   power of two apart, at least the move and 64 bytes to each side, four of
   them or 16 KiB of them; one too long for that stays where it is, and an
   overlapping move has no point at a page's end. A point is measured in
   passes, the tables in a shuffled order in each, until each table's two
   fastest passes agree within a percent, 63 passes at most (plan 10; five
   passes before), and its line is there twice, the fastest and the second:
   a time is its fastest pass, and how far the second is from it says how
   well that is known. With them **the reach** (plan 4; R and RT): the table that
   ran with every slot a stub that counts a call and jumps on to what the slot
   held, a call of it at each point of these phases and a pass of it over each
   trace. An entry does a call up to some length itself and passes a longer
   one on, a kernel passes on to another, and a one-slot table differs from
   the table that ran only where the call gets to that slot: everywhere else
   the two are one code measured twice. Which points those are was hand
   knowledge (`fleet.py`, `works()`: copy_huge from 4 KiB, no kernel where the
   first bytes differ) and wrong at a page's end, where strcmp's entry passes
   strings of 7 bytes on; now it is counted. A class of a copy or a fill is a
   slot there (R: `copy.12` with the sizes of an alignment that get to it;
   RT: `copy.12=625`, the calls of a trace in the class of 4097..8192
   bytes), and from plan 6 a table with one class another kernel runs only
   the points that reach the class (an M line has no number for it
   elsewhere);
   **the set scans' threshold** (plan 3) is the table that ran with
   `str_table.scan_tables` 0, 256, 512, 1024, 2048, 4096 and never
   (`ours/CONFIG.t+scan_tables=N`: how much of the text strspn_avx2 and
   strcspn_avx2 give pcmpistri before the shuffle scan's tables) at those
   points, on the traces and on the mixed trace of steps 3 and 4;
6. **large copies and fills**, 4 KiB to 64 MiB (to half the pool): warm (the
   same bytes again), cold (each call at the next place of a pool four times
   the last level of cache, and before each batch of calls a line in every 64
   bytes of other data, a quarter more than the last level, written, so the
   cache is full of lines to write back whichever kernel ran before: from
   plan 15; before it the state was what the kernel before had left, and on
   a Broadwell one loop of stores filled 256 KiB at 110 or 133 ns a KiB by
   which), clean (to a quarter of the last level: the batch's place and the
   other data stored around the caches before each batch, nothing of them
   cached and nothing to write back) and, for copies, warm with the objects at
   different offsets in their lines, every kernel of memcpy and memset but the
   lab's non-rep ones: where rep movsb and stosb and the non-temporal stores
   start to pay on that host (from plan 6 at each size the table of ours that
   ran and it with each other kernel in the class of that size:
   `+copy.21=copy_loop_avx2`, `+copy.21=copy_rep`, `+copy.21=copy_nt_avx2` at
   4 MiB; an SW line has no number for the other classes' tables). The
   passes go on, to twice their count, until each table's two fastest
   agree within a percent, and the line is there twice as a point's is.

Its output is text, a line each, the kind first (strbench.py's docstring
lists them), a megabyte or a megabyte and a half; the last line has the count of lines
and bytes before it and their CRC-32, so a file cut short or edited shows.
It writes nothing else, sends nothing, needs no privilege; what it reads of
the machine is in the F and C lines, which identify a CPU model, not a
machine or a person.
