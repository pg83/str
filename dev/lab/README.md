# The bench

`dev/rules.py` learns the dispatch decisions from saved measurements indexed in
`dev/lab/fleet.json` (hosted on `view.homelab.cam` and fetched as individual
build nodes by `build.py`). It generates `.build/configs.sk` for `dispatch.sk`. The
bench measures individual functions and size classes and compares the
resulting table with glibc. A local run writes `.lab/TAG/out.txt`.
`run.py` can also send the same binary and workload to the configured SSH
hosts. It records each host's results and hashes under `.lab/TAG/HOST/`,
adding `r0/`, `r1/` and so on for repeated runs.

```sh
./build lab                                 # .build/lab/bench, workload.bin, and Arch glibc sysroot
./build lab_real                            # Arch chroot, arch_exec, libstr.so, corpora, SHA-256 smoke check
./build lab_traces                          # record 7 real dynamic Arch apps via record.so -> real_calls.bin.xz
./build lab_all                             # every lab and Arch chroot target

dev/lab/lab.py run --tag t1                 # validation, trace, grid, acceptance on local
dev/lab/run.py --tag r1 --hosts local,lab1,lab2 --runs 3 --only validate,accept,accept-prims --clock free
dev/lab/lab.py compare r1 r2                # after measuring a second build with --tag r2
dev/lab/real_bench.py --pairs 15            # paired A/B LD_PRELOAD benchmark inside .build/lab/arch chroot
dev/lab/tune.py --tag run1 --hosts local,lab1,lab2 --runs 3 --clock free
dev/lab/invariance.py --hosts local,lab1,lab2 --mode cold
dev/lab/lab.py report .lab/t1/out.txt       # the host, the validation, the acceptance
dev/lab/lab.py solve .lab/t1/out.txt        # the slots it decided, against configs.sk
dev/lab/fleet.py status                     # validate and summarize dev/lab/fleet.json
dev/lab/fleet.py import path/to/probes/     # dry-run import & show dispatch diff (--apply uploads)
dev/lab/fleet.py import-gha latest          # download GitHub Actions fleet.yml probes & dry-run import
```

`run.py` and `tune.py` default to `--clock hold`, which uses `freq.py` and
requires privileges. Choose `--clock free` to leave frequency settings
untouched. `lab.py compare` uses each run's final acceptance line per metric,
reports the change in net time and converts the log ratios to raw relative
times. Negative values favor the library. It flags changes in log time
larger than both 0.3% and 2.5 combined standard errors. Check the governor
and clock warnings before interpreting small differences.

The tuner measures compiler options in stage 1 and entry phases in stage 2.
Each stage keeps its inputs and proposed `winners.json` in `.lab/TAG_s1/` or
`.lab/TAG_s2/`. Hosts sharing an entry must agree on a winner. An entry
that inherits a profile, such as a JCC-padded copy, keeps its old settings
unless it wins its own change. The benchmark variants live in a temporary directory.
Only `--apply` writes `dev/profiles.json`. To test a proposal separately,
pass `--profiles .lab/TAG_s2/winners.json --out .lab/trial` to `lab.py build`.

`real_bench.py --mode direct` links the twelve primitive aliases to the
bundle selected by the library's own `str_choose()`. An explicit
`--config NAME` builds a separate shim for that bundle. Use `--no-lock` to
leave the CPU frequency alone.

`workload.py` draws the mixed trace and a block for each slot the mixed trace
rarely reaches. `bench.c` measures the candidates. `lab.py` builds the binary
and reads its output. `stubs.c` supplies the compiler runtime symbols needed
by glibc's static archive. The bench is a static
glibc binary: glibc is its C library, so the primitives it is taken against
are the ones glibc's own startup dispatched on this CPU, and ours are
`libstr.a` built with `-D STR_TEST`, which keeps every candidate and twin and
names them all in `str_candidates` and `str_kernels`. The kernels are local
symbols, so `sigs.py` writes their names, places in the one `.text`, and
machine-code SHA-256 signatures (plus all glibc IFUNC targets from `libc.a`)
into `sigs.c` and the bench resolves addresses and emits `K` lines through it.

## Fleet probes on Yandex Sandbox

Use an authenticated `ya` for uploads. The Sandbox API reads `SANDBOX_TOKEN`,
`~/.sandbox/token` or `~/.ya_token` in that order. The quota owner defaults to
the current user and can be set with `--owner`.

```sh
dev/lab/sandbox_probe.py platforms
dev/lab/sandbox_probe.py run --tag sb1 --all-cpus --dry-run
dev/lab/sandbox_probe.py run --tag sb1 --all-cpus
dev/lab/fleet.py status --fleet .lab/sb1/probes
./build -DFLEET_DIR=.lab/sb1/probes libstr
```

`--all-cpus` schedules one `RUN_SCRIPT_2` per live CPU tag in the generic
Linux pool. Each task requests four cores and runs the same static
`lab_probe` with `--workers auto --smt 1 --parallel 1 --validate --trace`.
The bench picks its first CPU from the process affinity mask and uses all
eligible cores and their SMT siblings. The mask can be much wider than the
requested CPU quota. Models available only on single-slot hosts get the
`~MULTISLOT` constraint. Sandbox picks the host within each tag.
Targeted runs size the RAM request from the largest logical CPU count
observed for each tag. The `platforms` command shows the estimate in GiB.
Untargeted runs use the task type's default memory request.

```sh
dev/lab/sandbox_probe.py run --tag sb2 --cpu AMD_7713 --cpu INTEL_GOLD_6338 --runs 2 --detach
dev/lab/sandbox_probe.py collect --tag sb2 --wait
dev/lab/sandbox_probe.py run --tag sb3 --runs 20  # no CPU preference
```

The input archive contains only `bench` and `workload.bin` and expires after
seven days. Output resources expire after 30 days. Each fresh tag gets a
local `.lab/TAG/sandbox.json` with task IDs, actual hosts and signatures.
`collect` can resume after interruption. It checks validation, kernel ASM
signatures, workload signature and fleet completeness before installing each
`.txt.xz` under `probes/`. It writes a `summary.tsv` beside `sandbox.json`
with task links, actual CPU counts and slot totals. It exits nonzero while
any result is missing, keeps the valid files and checks their SHA-256 hashes
on subsequent runs. Look in `script_run.out.log` for validation failures.

`-DFLEET_DIR` uses only the supplied directory under the checkout. The default
build reads `dev/lab/fleet.json`. To preview an import into a fresh local fleet,
run `dev/lab/fleet.py import .lab/sb1/probes --fleet .lab/sb1/fleet`.

## What a slot is

A slot is a pointer of `str_table`: a primitive's entry (`memcpy`, `strcspn`),
a kernel behind one (`strcmp_tail`, `strcpy_long`, `strspn_1`), an element of
one of the six arrays of size classes (`copy_no[12]`, the copies of 4097 to
8192 bytes; `chr[9]`, a search's rest of 513 to 1024 bytes), or a threshold
(`scan_tables`, `fill_probe`, `copy_probe`), whose candidates are its values.

A slot's candidates are the implementations declared for that slot in the
`.sk` package that this CPU can execute, widest instruction set first, `rep` before SSE2, and a `_jcc`
twin only on a CPU with the erratum. The order is read off the names, because
the facts a kernel needs do not tell 512-bit EVEX from 256-bit.

## The three measurements

**Below 513 bytes, the trace.** One mixed trace of calls in a program's
proportions, cut at 512 bytes. The mix and the sizes are the measured ones of
the bench that was removed (`memcpy` 25, `strlen` 20, `strcmp` 12, `memset`
and `memcmp` 10, `strcpy` 8, `strcspn`, `memmove` and `memchr` 5, `strspn` 3,
`strcat` 2, the derived functions together 6, `strnlen` and `strstr` 1 each;
strings a median of 8 bytes, memory blocks of 14 to 29). What is not taken
from it is the large tail: that generator drew 1% of the copies and fills from
a power law up to 8 MiB, and such a call walks over the caches between the
small ones, so every small size after it was measured with the caches of a
call it has nothing to do with. Here a call is drawn as it was and the trace
keeps the ones of 512 bytes and below — 259 561 of 262 144, the rest dropped.
On that trace each function's branches see the others' in the history, the
store buffer drains between calls, and a clock licence one function takes
slows the others.

Every call of it is checked against what `bench.c` reads it as. The fields of a
record are a union over the primitives — a length, a limit or a byte, a
destination's prefix, two offsets, each into the pool its primitive takes it
from — so the generator and the bench have to agree on them call by call.
`workload.py` holds every record to what its primitive promises: that the
string handed to `strlen` is as long as the record says, that the two objects
of a compare are both in the source pool, that the set of a `strspn` is a set
and the span of the call is the number in the record, that the token of a
`strsep` is in the destination pool where the bench will write into it. The
first trace this bench drew had the offset of the first object in the field the
bench reads a limit from, so 55% of the calls — every `strlen`, `strcmp`,
`memcmp`, `memchr`, `strspn` and `strcspn` — ran on the first bytes of the
pool instead of their own objects. Both libraries did the same wrong thing, so
the digest the validation compares matched, and the trace measured nothing it
claimed to. That is what the check is for.

**Where the trace is thin, a block of its own.** A slot the mixed trace enters
a dozen times cannot be decided on it, whatever a test says. What the
distribution is short of is not always a length: it hardly draws an overlapping
move of 300 bytes, a compare whose first 64 bytes are equal, a search whose
byte is past the 192 the entry reads itself, a set of one byte with a long run
of it to skip, a string with no end in its first hundred bytes. Each such slot
— a size class of a family, or a kernel behind an entry — has a block drawn for
it: the calls of the one primitive that enters it, in the one shape that does,
through the same entry and over pools of the same character, and about as many
calls in a run as a run of the mixed trace makes. Through the entry, because that is
what keeps a kernel's contract and puts its way out in its time; and the
objects of a block are spread over half a megabyte, because a block whose
objects are a few kilobytes measures the kernels on data in the L1 and says so
without being asked. The compares are pairs of equal objects, three in four
with a byte of their own past the 128 the entry has read; the searches hold the
byte sought at a place of their own, spread out to a third past the longest
call, so a call of length n has both buffers whose byte it reaches and buffers
whose byte is past it.

**From 513 bytes, the grid.** One sequence of calls of one function a class:
each length drawn evenly within the class, each call standing somewhere else
in a pool of 32 MiB a side drawn evenly (which draws its offset in its page
evenly too), an overlapping copy's distance between the two objects evenly in
1..n-1, as many calls as make 32 MiB, and the kernel called itself rather than
through the table. The pool is larger than the L3 on purpose: a call's bytes
are the ones the calls before it pushed out, which is what a program walking
an array it does not hold in the cache does. Over one call's worth of room
instead, every call after the first finds its bytes in L1, `rep movsb` and the
non-temporal stores pay their setup for nothing, and the wide loop wins every
class — which is what this bench said until the pool was made larger than one
call, against the table at a dozen classes. With the pool, `fill[12]` (4 to 8
KiB) gives `fill_rep` 9.0% over the 512-bit loop and `fill[20]` (512 KiB to 1
MiB) gives it 14.4%, which is what the table has. Half the compares meet their
difference and half the searches find their byte, at a place drawn in the
second half of the length, so that a kernel's way out is in its time as its
loop is: the bench before this one gave a compare two equal runs of bytes and
a search bytes without the one sought, and noted of its own grid that the Zen
5's memchr ran 1.13 to 1.27 times as long with the byte at the end of a
kilobyte and 1.6 to 3 times faster with it found early — none of which a grid
without an exit can see, and both of which are in every `chr` and `cmp` class
the table has. The grid runs up to the class of 8 to 16 MiB: a run of 32 MiB is
two or three calls there already, and the classes above it keep what the table
has.

**The acceptance** is the table as it ships against glibc as dispatched, over
the whole cut trace, every primitive and every derived function of the mix,
net of the stand.

## One test, and it is pairwise

Nothing is measured on its own. A candidate is the table that ran with that
one slot another kernel, over the same calls: everywhere a call does not reach
the slot the two are one code measured twice, and what is left of the
difference is the slot's. On the grid it is the same, one kernel against
another over one sequence of calls.

The first candidate leads; every other runs against the leader in turn, in
blocks of four runs, LRRL or RLLR at random, each block one run of the leader
that is not measured and then its four, and the block's value is the mean of
its two pairs' log(challenger / leader). At 30, 46, 70, 106 and 120 runs a
side a one-sided sign-flip permutation test of the blocks' values is taken:
every flip up to 20 blocks, 200 000 drawn ones past them. The level of the
j-th test is Holm's in the order of the tests, 0.05 over the challengers not
yet taken, split over the five looks, so whatever the order, the chance that
the lead passes to a kernel that is not faster stays within 0.05 a slot. A
challenger decided faster takes the lead; slower, or the same at 120, leaves
it.

For tied candidates the bench keeps the first one in the CPU-specific
order. The Tikhonov dispatch model learned from the fleet may pick another candidate.
`lab.py solve` uses the `decided` counts to report those ties separately
from slots with measured differences.

A run is a process of its own. The runs of one process share its memory's
placement, and a destination pool another run has written is not the pool the
generator made: each child maps its own copy of the pool and the trace writes
into that.

## Under load, always

A worker on every other core of the measured core's L3 does the same work the
while, its times thrown away: the mixed trace while the trace or a block is
measured, the class's own sequence of calls while the grid is. Alone is not the machine a library runs on, and
a kernel chosen on an idle machine is chosen for a machine no one uses: the
bench that was removed had `fill_nt_avx2` in the 8 MiB class 28.9% faster than
the leader with three neighbours and 25.7% slower alone, and memset against
glibc at +0.6%, -7.8% and +3.4% alone on three Xeons and +45.6%, +34.6% and
+23.2% with the same A/B on every core.

On the workstation that is CPU 2 measured with workers on 0, 1 and 3, the four
Zen 5 cores that share one 16 MiB L3. The clock there is already held: the
governor is `performance` and the maximum is the nominal 2.0 GHz.

Every tournament ends with a `PB` line: the share of the time the measured
CPU, its SMT sibling and the loaded cores were busy. Our own runs are in the
first of those; the rest is somebody else, and a figure taken while another
process had the core is not the machine's answer. On a workstation that
happens, and the line is there so that a reader can see it did.

## After a write, a read

Every call that writes is read back, a byte of every line and the last byte,
right after the call. An ordinary store into a line that is not in the cache
reads it first; `rep stosb`, `rep movsb` and the non-temporal stores do not,
so a bench whose destination nobody reads hands those three that read for
free. Without it, in the bench that was removed, non-temporal memset at every
size came out 33.72% faster than the Skylake-SP's whole table, and with it
14.44% slower on the Zen 5 than the same kernel with a 1 MiB threshold.

The sum every result and every read-back byte goes into is `volatile`: a run
happens in a child that reports its time and exits, nothing of it is read
after, and a compiler free to drop a dead store would drop the read-back with
it.

## What a candidate must do before it is timed

Every candidate of every slot below 513 bytes runs the whole trace in a table
of its own — the mixed one and every block, 570 883 calls — and the result of
every call and a digest of the destination pool must be what glibc leaves. That
is every call the tournament will make, on the same bytes, and it catches a
byte written where it should not be as well as a wrong answer. A candidate for
a class the mixed trace hardly enters is checked on the block that will decide
it, which is where that candidate is called in earnest. A pointer a call
returns goes into the digest as an offset, because the pools sit at another
address in every process.

A class kernel is also checked against glibc on planted data, in the smallest
classes it declares and once in a large one, where the non-temporal and the
`rep` kernels take their other path; the whole of both buffers is compared, so
a byte written outside the destination is caught. A class above that is the
same code with more turns of the loop and is not checked again.

Two contracts of the callers are part of the check, because a kernel is
entitled to them:

- a compare is passed on with its first 64 bytes already equal, and the kernel
  may start past them, so the planted difference goes after them;
- a search is passed on from the SSE2 entry only when `n + (s & 15)` is past
  32 — the entry has read that far itself — and the kernel starts at
  `align_down(s + 32, 32)`, so the planted byte goes after that and the
  shortest call a class can be given is bound to the pointer, not to the class
  alone.

A run whose validation fails is not run: the bench exits.

## Which instrument decided a slot, and the slots nothing reaches

A slot the calls hardly enter cannot be decided on them, whatever the test says
about it: a call of 512 bytes or less is a hundred nanoseconds or so, and the
run it is part of is some 20 ms. Before the trace phase the bench counts, with
a shim of the slot's own signature that counts the call and passes it on, how
many calls of the mixed trace and how many of the slot's own block enter it,
and prints both beside the plan. A thousand a pass is the bar: above it on the
mixed trace, the mixed trace decides the slot; below it, the block does, if the
block reaches it; and if neither does, the slot is one no call of this
configuration can enter at all. Every line of a tournament says which of the
two it ran on (`where=trace`, `where=focus`, `where=grid`), and `lab.py solve`
groups the slots by it.

The count is why there are blocks at all. Six of the twenty scalar slots are
under the bar on the mixed trace, and not one of them for want of length:
`strspn_1` and `strspn_2` are entered 0 times, because they are reached by a
set of one or two bytes and a run of them past the first 16 the entry reads
itself, and the trace's `strspn` skips one or two spaces; `strnlen_large` 9
times, `strcmp_tail` 156, `strcpy_long` 403, `strcspn_2` 940. The run before
this one had no count for a scalar slot and no block for one, and it reported
`strspn_2` as a settled disagreement with the dispatch table — the SSE2 kernel
3.8% faster than the AVX2 one — from zero calls. Their blocks enter them 6124
to 6144 times of 6144 calls.

On the workstation, of the 128 slots of the plan eight are of the third kind,
and the reason is in the entries this configuration dispatches to. `memcpy` and
`memmove` answer a copy of 256 bytes or less themselves, so `copy_no[6]`,
`copy_no[7]`, `copy_of[6]`, `copy_of[7]`, `copy_ob[6]` and `copy_ob[7]` — the
classes of 65 to 256 bytes — are never entered; `memset` does the same, so
`fill[7]` is not; and `memchr` hands a search on only after it has read past
the next 192 bytes, with what is left of the length, which the loop it does
that in leaves above 32, so `chr[4]` is not either. Whatever stands in those
eight slots is never called, by any call of any program, on this kind of
machine. The table still needs a value there even though no measurement
can choose it. The bench prints an `S` line
with both counts and says so, and `solve` counts them apart from a
disagreement.

The eight class slots the mixed trace is too thin for and a block decides are
`copy_of[8]` and `copy_ob[8]` (28 and 29 calls on the trace, 6144 in the
block), `cmp[7]` and `cmp[8]` (164 and 8), and `chr[5]` to `chr[8]` (46, 19, 23
and 2, against 1975 to 4833 of the block's calls that land in the class --
a search's length is the call's less the 97 to 160 bytes the entry read, so a
block drawn for one class reaches into its neighbours and the bench counts what
landed). The first run of this bench had no blocks and ran the tournaments
anyway: `chr[8]` came out of it with `chr_loop_sse2` 6.19% faster than the
512-bit loop at p = 0.0003, from sixteen calls that can account for a
thousandth of that.

A block is drawn for the four `strspn` and `strcspn` set kernels, for
`strcpy_long`, `strnlen_large`, `strcmp_tail` and `strlen_tail`, and for every
class from 4 to 8 of all six families, whether the trace turns out to need it
or not: which slots are thin is a property of the machine's entries, which the
generator does not know, and a block nothing needs costs its records in the
file and nothing in a measurement.

A threshold is measured where it acts, for the same reason. `scan_tables` is
read by every `strspn` and `strcspn`, so the mixed trace decides it. The other
two belong to one kernel each: `fill_probe_avx2` and `copy_no_probe_avx2` race
`rep stosb` and `rep movsb` against their own loop over a run of `part` bytes
at a time, and they do not race at all until a call is twice that — 4 KiB at
the smallest value of the threshold, 32 KiB at the largest. The trace, cut at
512 bytes, cannot tell those values apart, and the run before this one ran that
tournament anyway. They are measured on the grid instead, in the class of 64 to
128 KiB, with that kernel in the slot and the values as the candidates. On this
machine neither probe kernel is in the table that ships, so what the threshold
is worth is what it is worth to a kernel the table does not use; the bench says
the number and the class it got it in, and nothing more.

## What it can resolve

`--selftest` makes every tournament of a run a slot's own A/A: the slot's
candidate list becomes two candidates that are one kernel, so the difference
the test is shown is nothing, and a verdict is this slot's share of the bench's
own bias. On the workstation, with another process on the measured core's SMT
sibling a third of the time, five slots came out undecided at every look and
their means drifted by: `memcpy` 0.8% and `copy_no.8` 0.9% on the mixed trace,
`cmp.7` 1.2% and `strspn_1` 3.1% at 30 runs and 0.6% at 120 on their blocks,
and `chr.5` 6.0% at 30 runs and 2.3% at 120. `chr.5` is the worst of them for a
reason the bench prints: 1975 calls of its block's 6144 land in that class, so
the slot's share of a run is the smallest of the five and its floor the
highest.

`--only aa` is the shipped table against itself: two candidates that are one
function, so the two sides are the same code measured twice. It must come out
undecided, and the spread of its blocks is what a figure of this bench can
resolve. On the workstation the A/A's mean was +1.4% at 46 and 70 runs a side
and -0.5% at 120, decided at none of the five looks: at the early looks, where
the level is tightest, this machine resolves percents, not tenths of one. A
slot whose kernels are a few percent apart is a slot this bench leaves to the
order, and says so.

Every count of a measurement is fixed before the run, in `bench.c`: a run of
the cut trace is two replays of it, some 10 ms here; a run of the grid is 32
MiB of calls; a tournament is at most 60 blocks. Each measurement seeds its
inputs and its order from its own name, so it is the same wherever and after
whatever it runs.

## Historical workstation measurement

One run of the whole plan, 1584 lines in 30 minutes, CPU 2 under workers on 0,
1 and 3, the machine busy with other work the while (the measured core's SMT
sibling a third of the time):

- validation: nothing wrong of everything the host can run;
- acceptance: the table as it ships is 18.25% faster than glibc as its startup
  dispatched it over the whole cut trace, net of the stand (18.91% of it raw),
  decided at the first look of 30 runs a side, with the same A/B running on the
  other three cores. The figure is this machine's and this hour's, not the
  library's: the bench before the trace's records were checked said 15.40% of a
  trace that was not calling what it said it was, and an earlier run of that
  one, on a busier hour, said 9.71%;
- of the 131 slots of the plan, 123 were measured — 17 on the mixed trace, 14
  on a block drawn for the slot, 92 on the grid — and 8 are the slots no call
  of this configuration enters;
- 51 the test settled against every challenger, and 41 of those are what
  the dispatch table has for this kind of machine: `cmp` 9 to 14, `chr` 6 to 10, 13
  to 16, 18, 19 and 23, `copy_ob` 9 to 12, 16, 18 and 19, `copy_of` 8, 9, 13,
  17 and 23, `copy_no` 19, `fill` 15 and 16, `memcpy`, `memset`, `fill_probe`,
  and the five kernels a block decided — `strspn_1`, `strspn_2`, `strcspn_2`,
  `strcpy_long` and `strnlen_large`;
- ten it settled elsewhere. Two are an island in the table: `chr[11]` and
  `chr[12]` have the 256-bit loop where every other `chr` class from 4 to 23
  has the 512-bit one, and the 512-bit one came out 31.0% and 31.9% faster.
  Three are the 512-bit copy loop against what the table has below 2 KiB:
  `copy_no[9]` over `copy_no_loop_sse2` by 19.0%, `copy_no[10]` and
  `copy_no[11]` over `copy_no_loop_avx2` by 7.3% and 6.5%. Two are the compare
  of 129 to 512 bytes, which is a block's verdict: `cmp[7]` and `cmp[8]` have
  the 512-bit loop and the 256-bit EVEX one came out 20.0% and 22.2% faster,
  with the AVX2 one another 14.4% over that in `cmp[7]` — a compare that meets
  its difference in the middle is work the wide kernel has already done. The
  rest are narrower: `copy_ob[8]` (a block, the AVX2 loop 4.5 to 8.8% over the
  table's 512-byte kernel, the same way in three repeats), `copy_ob[13]` (3.8%),
  `copy_of[12]` (the AVX2 loop 7.1% over `copy_of_rep`), and `copy_no[12]`,
  where `copy_no_rep` took the lead from the 512-bit loop that the table's AVX2
  loop is itself 1.6% faster than — a chain of small differences and not a gap;
- 72 the test left within its resolution, 16 of them with the order's answer
  elsewhere than the table has it: `copy_no` 13, 17 and 18, `copy_of` 14, 19, 21
  and 22, `copy_ob` 14 and 22, `fill` 9 to 11, 19 and 22, `cmp[8]`, and
  `strcspn`, where two runs of the same binary put the lead on different sides
  of 3.7% with one comparison of four settled. These are the classes where `rep
  movsb`, the wide loop and the non-temporal stores are a few percent apart,
  which is this machine's floor.

`lab.py solve` prints exactly this, split the same way; `--verbose` adds the
slots that agree.

## Scope

The current benchmark compares the library with glibc. The older bench at
`848152a` also measured FreeBSD, musl, LLVM libc and asmlib. Use
`lab.py solve` to compare a run with the current model. To contribute new
training data, measurements are stored as `<slug>.txt.xz` (single clean run)
or `<slug>.<tag>.txt.xz` (multiple raw runs of the same hardware, pooled
automatically by `dev/lab/objective.py` via overdispersed WLS with
hardware-metadata checks), hosted on `view.homelab.cam`, and indexed in
`dev/lab/fleet.json` (fetched as individual cached nodes in `build.py`). Use
`dev/lab/run.py --save-fleet` (supports `--runs 1` or `--runs N`),
`dev/lab/fleet.py import`, or `dev/lab/fleet.py import-gha` to validate,
preview the dispatch diff, upload to `view.homelab.cam`, and update
`dev/lab/fleet.json`. The next build regenerates `.build/configs.sk`.

The trace's records are 32 bytes and there are 259 561 of them, 8.3 MB that
every replay streams through a 16 MiB L3 beside the calls' own data and beside
the workers'. The bench that was removed had 6.3 MB of them. It is part of
what the trace measures, in both; a block's records are 200 KB and are part of
what a block measures, the same way for both sides of a comparison.
