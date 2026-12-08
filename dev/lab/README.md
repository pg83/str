# The bench

`configs.inc`, which `dispatch.c` includes, is not written by hand: it is the
measurements' answer, one table per kind of machine, every slot and every size
class of it decided on its own. The bench that decided it was removed at
`f692c5c`; this is a new one, written to decide the same table again. It runs
on one machine, the workstation, and nothing else yet: no ssh, no fleet, no
other libraries beside glibc.

```sh
dev/lab/lab.py build                        # .build/lab/bench and its workload
dev/lab/lab.py run --tag t1                 # validation, trace, grid, acceptance
dev/lab/lab.py run --tag q --only trace --slots memcpy,strlen,copy_no.8
dev/lab/lab.py run --tag aa --only aa       # the table against itself
dev/lab/lab.py report .lab/t1/out.txt       # the host, the validation, the acceptance
dev/lab/lab.py solve .lab/t1/out.txt        # the slots it decided, against configs.inc
```

What it is made of: `workload.py` draws the calls, `bench.c` measures and
decides, `lab.py` builds both and reads the output, `stubs.c` names what
glibc's static archive wants of a compiler runtime. The bench is a static
glibc binary: glibc is its C library, so the primitives it is taken against
are the ones glibc's own startup dispatched on this CPU, and ours are
`libstr.a` built with `-D STR_TEST`, which keeps every candidate and twin and
names them all in `str_candidates` and `str_kernels`. The kernels are local
symbols, so `lab.py` writes their names and their places in the one `.text`
into `names.inc` and the bench resolves an address through it.

## What a slot is

A slot is a pointer of `str_table`: a primitive's entry (`memcpy`, `strcspn`),
a kernel behind one (`strcmp_tail`, `strcpy_long`, `strspn_1`), an element of
one of the six arrays of size classes (`copy_no[12]`, the copies of 4097 to
8192 bytes; `chr[9]`, a search's rest of 513 to 1024 bytes), or a threshold
(`scan_tables`, `fill_probe`, `copy_probe`), whose candidates are its values.

A slot's candidates are the ones `common.h` declares correct there and this
CPU executes, widest instruction set first, `rep` before SSE2, and a `_jcc`
twin only on a CPU with the erratum. The order is read off the names, because
the facts a kernel needs do not tell 512-bit EVEX from 256-bit.

## The two measurements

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
keeps the ones of 512 bytes and below — 259 540 of 262 144, the rest dropped.
On that trace each function's branches see the others' in the history, the
store buffer drains between calls, and a clock licence one function takes
slows the others.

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
MiB) gives it 14.4%, which is what the table has. A compare is given two equal runs of bytes, so the kernel
reads them whole; a search is given bytes without the one sought, so a
kernel's exit is not in its time — which also means the grid does not say what
finding the byte early costs. The grid runs up to the class of 8 to 16 MiB: a
run of 32 MiB is two or three calls there already, and the classes above it
keep what the table has.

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

Of the candidates the test cannot tell apart, the first by the CPU's facts
keeps the slot, which is the rule the table that ships was written under. The
line a slot ends with says which of the two happened — `decided=k
challengers=n` — because a slot where the test settled none of its comparisons
is the order's answer and not a measurement's, and `lab.py solve` counts the
two apart.

A run is a process of its own. The runs of one process share its memory's
placement, and a destination pool another run has written is not the pool the
generator made: each child maps its own copy of the pool and the trace writes
into that.

## Under load, always

A worker on every other core of the measured core's L3 does the same work the
while, its times thrown away. Alone is not the machine a library runs on, and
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

Every candidate of every slot below 513 bytes runs the whole cut trace in a
table of its own, and the result of every call and a digest of the destination
pool must be what glibc leaves. That is every call the tournament will make,
on the same bytes, and it catches a byte written where it should not be as
well as a wrong answer. A pointer a call returns goes into the digest as an
offset, because the pools sit at another address in every process.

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

## What the trace does not reach

A slot the calls hardly enter cannot be decided on the trace, whatever the
test says about it: a call of 512 bytes or less is a hundred nanoseconds or
so, and the run it is part of is some 17 ms. Before the trace phase the bench
counts, with a shim in the slot that passes the call on, how many of the
trace's calls enter each class slot, and prints it beside the plan. Two slots
are reached in earnest — `copy_no[8]` by 4070 calls and `fill[8]` by 2386 —
and the rest are reached by a handful or by none at all, because the entries
answer those sizes themselves: `copy_no[6]`, `copy_no[7]`, `cmp[8]` and
`chr[4]` are never entered, `chr[8]` sixteen times. Under a thousand calls the
bench does not run the tournament; it prints an `S` line with the count and
leaves the slot to the order.

The first run of this bench did run them, and `chr[8]` came out of it with
`chr_loop_sse2` 6.19% faster than the 512-bit loop at p = 0.0003, from sixteen
calls that can account for a thousandth of that. Deciding those slots needs a
trace of the one function, which the bench that was removed had and this one
does not.

## What it can resolve

`--selftest` makes every tournament of a run a slot's own A/A: the slot's
candidate list becomes two candidates that are one kernel, so the difference
the test is shown is nothing, and a verdict is this slot's share of the
bench's own bias. On the workstation `chr.8` and `memcpy` both came out
undecided at every look, drifting within a percent.

`--only aa` is the shipped table against itself: two candidates that are one
function, so the two sides are the same code measured twice. It must come out
undecided, and the spread of its blocks is what a figure of this bench can
resolve. On the workstation with another process on the measured core's SMT
sibling half the time, the A/A's mean was +4.5% at 30 runs a side and +0.16%
at 120, decided at none of the five looks: at the early looks, where the level
is tightest, this machine resolves percents, not tenths of one.

Every count of a measurement is fixed before the run, in `bench.c`: a run of
the cut trace is two replays of it, some 10 ms here; a run of the grid is 32
MiB of calls; a tournament is at most 60 blocks. Each measurement seeds its
inputs and its order from its own name, so it is the same wherever and after
whatever it runs.

## What it said on the workstation

One run of the whole plan, 1539 lines in 29 minutes, CPU 2 under workers on 0,
1 and 3, the machine busy with other work the while:

- validation: nothing wrong of everything the host can run;
- acceptance: the table as it ships is 15.40% faster than glibc as its startup
  dispatched it over the whole cut trace, net of the stand, decided at the
  first look of 30 runs a side, with the same A/B running on the other three
  cores. An earlier run of the same binary, on a busier hour, said 9.71%: the
  figure is this machine's, not the library's;
- of 128 slots of the plan, 16 were left alone as too thin on the trace, and
  of the 41 the test settled against every challenger 36 are what
  `configs.inc` has for this kind of machine — every `cmp` class from 9 to 15,
  `chr` 9, 10 and 13 to 17, `copy_ob` 9 to 12, 14, 16 and 19, `copy_of` 9 to
  11, 13, 14 and 17, `copy_no` 14, 15, 20 and 21, `fill` 14 to 16, `memcpy`
  and `strcat`;
- five it settled elsewhere, by margins far outside what it resolves: `chr[11]`
  and `chr[12]`, where the table has the 256-bit loop and the 512-bit one came
  out 26 to 39% faster; `copy_no[9]` and `copy_no[10]`, where the table has the
  SSE2 and the AVX2 loop and the 512-bit one came out 6 to 28% faster; and
  `strspn_2`, where the table has the AVX2 kernel and the SSE2 one came out
  3.8% faster on the trace;
- fourteen more the test left within its resolution and the order then took
  elsewhere than the table has them, mostly `copy_no` 11 to 13, `copy_of` 12,
  18 to 20 and 22, and `fill` 9 to 11, 20 and 21, which are the classes where
  `rep movsb`, the wide loop and the non-temporal stores are a few percent
  apart.

`lab.py solve` prints exactly this, split the same way; `--verbose` adds the
slots that agree.

## What this one does not do

The bench that was removed is at `848152a` and did much that this one does
not: the other libraries (FreeBSD, musl, LLVM libc, asmlib) as kernels, a
trace for every function beside the mixed one, the hosts that only run a
binary and send back what it printed, the fleet of their outputs and the rule
that solves all of them into `configs.inc`, real programs (`pizdos.py`) beside
the synthetic trace, the entry phases of `dev/phases.json`, and the proofs
under `dev/proof`. `lab.py solve` prints what a run decided beside what
`configs.inc` has for this kind of machine; it does not write `configs.inc`,
which needs the kinds of machines this bench cannot reach.

The trace's records are 32 bytes and there are 259 540 of them, 8.3 MB that
every replay streams through a 16 MiB L3 beside the calls' own data and beside
the workers'. The bench that was removed had 6.3 MB of them. It is part of
what the trace measures, in both.
