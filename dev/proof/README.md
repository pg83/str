# SMT verification of the SSA IR and linked x86-64 code

```sh
./build -j8 prove            # both layers and full AVX-512 hardware replay
./build -j8 prove_symbolic   # IR + x86 diff + dispatch SMT + smoke proofs (CI)
./build -j8 proof_dispatch   # symbolic SMT machine-code proof of dispatch.sk (+ 4 mutants)
./build proof_cft            # Lean 4 proof of Crochemore-Perrin CFT (dev/proof/cft.lean)
./build -j8 proof_ci_incremental  # K-hash cached 24 substring + 89 size-class proofs (CI)
./build -j8 proof_replay_host  # host-ISA hardware replay using host cc (CI)
./build -j8 prove_ir         # compiler proofs
./build proof_check_x86      # differential check of dev/x86.py vs llvm-objdump
./build proof_check_targets  # check symbols and contract dependencies
./build -j8 prove_asm        # machine-code smoke suite and replay
./build -j8 proof_mempcpy    # a single extended graph with all its dependencies
./build -j8 proof            # all extended graphs, potentially very slow
python3 dev/proof/report.py --check-smoke  # require all smoke alignments
python3 dev/proof/report.py --summary --check-ci  # verify smoke + CI incremental suite
python3 dev/proof/report.py --summary
```

`prove_ir` runs the compiler's page-boundary checks, validates transformations
including the promotion of aligned loads, and checks `@spec` equivalence.
The current package has 141 checks across SSE2, AVX2, EVEX and EVEX512.
Install Bitwuzla or Z3 for these checks. To choose the solver explicitly,
use `python3 dev/strcc.py . -I dev/configs.sk --prove --solver z3`.

`prove_symbolic` runs `prove_ir`, links the release archive with `ld.lld`,
differentially checks every emitted instruction in `.build/proof/libstr.elf`
and `.build/wasm2o/libstr.o` against independent `llvm-objdump`
(`proof_check_x86`), checks the proof targets, proves runtime dispatch in SMT
directly on `.build/proof/libstr.elf` (`proof_dispatch`, with 4 live binary
mutant checks), and runs all 50 cases in `targets.SMOKE` through the x86-64
emulator. It also checks the SMT rewrites on 3,000 random expressions against
Z3. A difference or an undecided query fails that check. CI additionally runs
`proof_cft` (Lean 4.16.0 verification of `dev/proof/cft.lean`),
`proof_ci_incremental` (all 24 `memmem`/`strstr` targets plus 89 unbounded
size-class kernels, cached across runs by K-hash certificates in
`STR_PROOF_CERT_CACHE`), `check_x86.py` on `.build/libstr.so`, and
`proof_replay_host`, which compiles `oracle.c` with the host C compiler and
replays `machine.py` against the runner's CPU across every ISA tier the runner
supports.
The machine-code prover requires Z3 and can also use Bitwuzla. The smoke
cases include bounded checks, individual alignments and unbounded proofs
by induction. See `targets.py` for the precise scope of each case.

`proof_dispatch` (`dev/proof/dispatch.py`) symbolically executes the linked
`dispatch.sk` and `dev/configs.sk` machine code (`str_dispatch`, `str_choose`,
`read_caches`, `str_build_table`, `tikhonov_mode_feat`, `tikhonov_dot`,
`tikhonov_prefer_evex`, `tikhonov_best_seg`, `tikhonov_solve_regimes`, all 6
`resolve_*_mode` functions, `core_kind_slow`, and all 6 `*_hybrid` gateways)
using SCC/RPO DAG state merging over unconstrained symbolic CPUID, `XCR0`, and
`rdpid` inputs. It proves absence of `#UD` (baseline-only instructions in
`str_dispatch`, `xgetbv` strictly guarded by `CPUID.01.ECX[27]`, extended CPUID
leaves guarded by `max_leaf`/`ext_max`, `*_hybrid` gateways installed only when
Intel hybrid + `RDPID` hold, and independent `.text` decoding of all 223
reachable kernels), absence of `#DE` division faults and `bsr(0)`, strict ISA
monotonicity (`ZMM -> AVX512 -> AVX2 -> SSE42`), Skylake-X cached-ZMM policy,
strict `id < 256` bounds on `str_core_kind[id]`, monotonic cuts
(`cut[0] <= cut[1]`), and exact interprocedural register preservation.

`proof_cft` (`dev/proof/cft.lean`, checked by `dev/proof/check_cft.py`) formally
proves the Crochemore-Perrin (1991) Critical Factorization Theorem in pure Lean
4 core with zero Mathlib dependencies and zero `sorry` (`maximalSuffix_spec`,
`cft_right`, `cft_periodic_ms_le_p`, `cft_left`, and byte-alphabet
`cft_u8_complete`, verified against the standard axiom allowlist
`['Classical.choice', 'Quot.sound', 'propext']`). This closes the sole
mathematical axiom previously assumed at the `maximal_suffix` boundary in
`dev/proof/search.py`.

`prove_asm` runs the machine-code checks and compares the emulator with
the native oracle. `prove` adds `prove_ir` to that suite. Both targets need
the lab toolchain, the sysroot and a host that can execute the selected
kernels, including AVX-512.
The native replay places `strcat` sources against guard pages and checks
the return value and the entire writable buffer. Masked loads only access
enabled elements, even when the vector extends into a guard page.
For `memmem` and `strstr` replay also checks the first match against
Python's `bytes.find` and verifies that the input buffer stays unchanged.
Cases include embedded zeros in binary data, periodic inputs that reach
the two-way search, and needles or haystacks ending at a guard page.

`proof_check_targets` verifies the symbols, bundle pointers, size-class kernel
coverage, substring targets, and contract dependencies against
`.build/proof/libstr.elf` before the extended proofs run. It rejects missing
and unused direct dependencies, including those of the JCC-padded functions and
the per-ISA substring call graph, and fails if any runtime-selectable
size-class kernel in the ELF is omitted from `targets.SIZE_CLASS`. It does not
invoke a solver. The extended graph has 164 bundle function/configuration pairs,
all 108 runtime-selectable size-class kernels (`loop`, `ls`, `rep`, `nt`, `nt2`,
`scan`, `copy_of`, `copy_ob`, `fill`, `cmp`, `chr` across every ISA tier and
JCC-padded twin, runnable standalone via `./build -j8 proof_size_class`), all
24 substring targets (`proof_substring`, covering SSE2, AVX2, EVEX, and EVEX-512
for `strstr_chr`, `maximal_suffix`, `two_way_{memmem,strstr}`, `memmem_scan`,
`memmem_long`, `strstr_page_scan`, `strstr_long`, and `strstr_scan`), and 12
derived wrappers. Setting `STR_PROOF_CERT_CACHE=dir` enables K-hash certificate
caching in `node.py`: each certificate is keyed by the SHA-256 of the function's
position-independent, NOP-invariant semantic machine-code fingerprint
(`run.proof_key`), proof parameters, callee certificate keys, prover/spec/decoder
sources, and solver versions, so JCC-padded twins share certificates immediately
and CI re-proves only modified kernels while checking all 163 CI targets (50
smoke + 24 substring + 89 unbounded size-class kernels).

Choose an individual target with `./build proof_SPEC_CONFIG` or
`./build proof_WRAPPER`. For example, `proof_mempcpy` depends on the
`memcpy` proof in every bundle. `node.py` reads each wrapper's jumps through
`str_table`, decodes the implementations from `str_bundles`, and checks their
proof results. Split cases must cover every class exactly once.
`report.py` reads the outputs materialized in `.build/proof/`. An intermediate
result kept only in the build cache will be absent from that report.

The extended targets accept `STR_PROOF_WORKERS`, `STR_PROOF_TIMEOUT`,
`STR_PROOF_MEMORY` and `STR_PROOF_NODE_TIMEOUT`. Progress goes to
`~/proof-status/`. For a standalone proof, replay or distributed run, build
`proof_elf` and `proof_oracle` first. The distributed runner packages the
ELF, Python sources and solver binaries for its workers. Use portable static
solver executables for remote hosts.

```sh
python3 dev/proof/prove.py --elf .build/proof/libstr.elf \
    --func avx2.memchr_avx2 --spec memchr --induct --classes 64 --align 0,19
python3 dev/proof/replay.py --func avx2.strspn_sse42 --spec strspn --n 500
python3 dev/proof/run.py --hosts local --z3 "$(command -v z3)" \
    --func evex512.memcpy_evex512 --spec memcpy --induct --one-only
```

## How

`machine.py` executes the code symbolically: registers, vector lanes, mask
registers and flags are terms (`smt.py`), memory is arrays of bytes, one per
object (a region: the object's base and the memory around it), the stack one
more. A pointer the spec classes is an unknown base aligned to 64 (or to
what the code rounds to) plus its low bits, one alignment class per run:
the page position is then symbolic, every place in a page at once. The
classes are a case split, any number of them covers every pointer; one
class, the low bits symbolic too, is every pointer in one proof: `run.py`
tries that first (strlen sse2 in 8 s, strcmp avx2 in 1102 s, strspn
avx2's long sets in 1079 s), for three hours at most, the classes queued
behind every such try (the slots the tries leave take them; those still
queued when the try proves are dropped). At each
branch z3 decides which ways are feasible; every feasible path is followed.

Loops (`--induct`): the second time a path reaches a loop's head, the
registers that moved become their first value plus K (any multiple of the
step; any number for a loop whose pointers moved by what an inner loop
did), the rest unknown; the base case is proved at the first arrival, and
every way round from the general state either leaves (and is followed to
the return) or comes back to the head in the same form with K + D, the
invariant kept. Invariant candidates (bounds on the frontier, the bytes
checked ahead of it, relations of the registers the loop compares) are
kept or dropped Houdini's way; what another way round changes is widened.
Loops that run down (memmove backwards), loops in a row and nested loops
are handled; a writer's coverage is tracked from its stores. A loop is
generalized once per first arrival: another path that comes round to its
head from the same arrival is in that general state, whose every way round
and every way out are explored (strcmp sse2: 323 s to 24 s).

A loop that builds a table on the stack from strspn's set (a side loop:
its frontier in the set, not in s) has the table's invariant as a
candidate read off its first iteration's stores: for every byte x, its
entry (a byte table's v or 0, a bit table's bit) says whether x is one of
the set's bytes before the frontier. That one has a quantifier; its step is
proved without one (for any x and any truth p for "x one of the first n",
the entry after the iteration says p or x the n-th byte). A byte of the set
is a bit of M, 256 bits defined by one axiom; past the loop (the first load
of s) the invariant, its count L, is the table holding M, written out as 256
facts without a quantifier: the scan's queries go to bitwuzla.

strspn's and strcspn's sets of up to 32 bytes: a byte in the set when it
equals one of them, written as pcmpistri computes it, so that those paths'
terms and the spec's are the same. Past 2048 bytes the avx2 and evex code
tests bytes through truffle tables (a nibble's lane, the high nibble's
bit), terms the spec's are not: every byte matched again, 466 s an
obligation, unknown under load. A one-bit term of the path that reads one
byte b of s and no other, c(b), is taken at a free byte x and proved, once,
to say x in the set (or not) for every x; each such c(b) = member(b) then
goes with the path's checks, instances of that lemma. strspn avx2's first
178 obligations: 3591 s to 581 s, none over 46 s. A mutant whose truffle
table is wrong (one byte of its xor constant 0) is refuted in the loop's
step: the lemma does not hold for it, so no fact is added. A set of 17 to
32 bytes the avx2 code tests with pcmpistrm on its two halves of 16, each a
one-bit term of b ("equals a valid byte of this half") that is not the set
alone: their disjunction is, proved the same way; a mutant that ors the
halves' "not in it" masks where the code ands them is refuted there (the
answer not a match). The term layer
also keeps psrlw's bytes their own: (w >> 4) & 15 of a word's low byte no
longer reads its high byte.

The lemma is asked once per term: a term that reads anything besides the
byte and the set (a lane of a block shuffled by s & 15) gets none, and the
retry under the path's conditions on the set takes those alone (it took
every condition that did not read s, a new key on every path: 6000 lemma
queries in sse42 strspn's first ten minutes, 200 now). A lane's term with
a lemma is also what a check's first try replaces by the uninterpreted
predicate (member_of, as the spec's member(b) is): the 16 x 16 byte
compares of a pcmpistri block are not bit-blasted where the facts settle
them. strcspn's stop, member(b) or the NUL, keeps member(b) a term of its
own for that (or_ flattened its disjuncts into the stop's, and no
abstraction applied: strcspn ran two to three times strspn's time).

The page-safe head load (load16_from: pshufb of the aligned block by
iota + (p & 15), the lanes past 15 made negative) is read as what it is:
lane i is 0 where i + (p & 15) > 15, else the byte at p + i (the index
a | (a > 15 ? 0xff : 0) gives the guard and the byte; the block's address
plus p's low bits folds to p), and pcmpistri takes a lane ite(g, 0, y) as
the NUL where g and y's tests elsewhere, so the lane lemma applies to y.
With every pointer in one class those lanes were the bytes at the block's
address plus a symbolic index, matched against the spec's offsets by the
solver: "no match before the answer" 41 to 74 s on the head paths, now 3.
Both rewrites are checked against the plain forms by the solver for any p.
The blocks after a shuffled head start at 16 - (s & 15), with every pointer
in one class an offset the solver still matches against the spec's (strspn
avx2: more than an hour); targets.SPLIT proves strspn and strcspn of sets up
to 32 bytes in 16 classes in sse42 and the avx2 family, the offsets
constants there: a class of strcspn avx2, 525 paths in 1292 s with six
checking threads, 82% of it the walk's branch queries (a two-way branch
whose one way is dead takes the other with no query).

The AVX2 `strcspn` implementation can pass the remaining text to
`truffle_scan32` after the initial block comparisons. For sets of 17 to 32
bytes it tries four aligned blocks after the head. For shorter sets it
uses special cases or the bundle's `scan_tables` threshold. The AVX2 and
EVEX bundles use the SSE4.2 implementation of `strspn`, which has no such
dependency. The separate proofs avoid exploring the scan loop for every
set length at every call site.

1. `truffle_scan` works for arbitrary tables and both values of `members`.
   The proof takes membership from the corresponding table bit and proves
   the scan loop by induction.
2. `truffle_scan32` proves that its two tables encode the first `count`
   input bytes, including the NUL when `members` is set. It checks all 33
   possible counts, the arguments of the tail call and the return address.
3. At the jump to `truffle_scan32`, the caller proves that its registers
   and count describe the set, that it selected the right stopping rule,
   and that there was no earlier stop. It also checks the callee-saved
   registers and the stack pointer.

strcmp likewise: its first blocks hand the rest to strcmp_tail, whose
contract (any pointers) is strcmp's own; walked as part of strcmp it was
explored again from each way the first blocks leave (strcmp evex: 6.4
hours, evex512's more than 13). Proved apart with the strcmp spec: avx2's
in 72 s, evex's in 102; the first blocks then check at the jump that b
moved as far as a, that no stop lies before, the callee-saved registers
and rsp (avx2: 6.7 s). Mutants that move b another way, skip 16 bytes or
round the next block wrong are refuted there.

The other kernels likewise, each under its contract's precondition, the
first blocks checking it at the jump: strlen_tail (a 16-aligned, s < a, no
NUL in [s, a); the table said s <= a, no caller passes a = s, and the
loop's frontier past s is what the proof has), memchr_large (no match in
[s, A), n > A - s, A s's 16-byte block plus 32: what sse2's first blocks
give, from 18 bytes on; the table said n > 32 and 32 bytes, which they do
not), fill_large (n > 512), copy_large/copy_no/copy_of/copy_ob (n > 512),
memcmp_large (n > 128, the first 64
bytes equal). The first blocks are then one class of seconds to minutes
(memchr avx2: 64 classes of an hour each, now 202 s), the kernels one of
seconds to minutes. Mutants: a size test moved (memset 112, memmove 48,
memcmp 112), strlen's a off its 16-byte boundary, memchr's n not less
what it scanned.

The alignment loop of `chr_loop_evex512` advances one vector at a time.
Its pointer can pass the end of the buffer before the next loop guard.
The prover unrolls the short single-vector loops and proves the four-vector
loop by induction. Every executed load still has to stay in accessible pages.

At a jump to `strnlen_large(s, from, n)`, the caller proves that
`from >= s`, that the prefix length `A - s` with
`A = align_down(from, 16) + 32` fits without wrapping and is less than
`n`, and that no NUL occurs in `[s, A)`. With 63 bytes left in the page
the EVEX512 path can scan those bytes and five more full vectors, a total
of 383 bytes. The kernel proof starts at `A - 16` and keeps the final 16
nonzero bytes explicit because the 32-byte alignment can revisit them.

AVX2 `strcat` finds the end of the destination inline and can call
`strlen_tail(a, dst)` directly. It proves the same alignment, start pointer
and NUL-free prefix conditions as `strlen`. The other bundles call
`strlen(dst)` on the long path.

`strcpy` hands the rest of the string to `strcpy_long` at a pointer `a`.
The ordinary contract allows 1 through 128 known nonzero bytes before `a`.
The pointer is 16-byte aligned, and must be 32-byte aligned when the prefix
exceeds 16 bytes. The EVEX512 kernel also accepts
`a = align_down(s, 64) + 256` when the caller has already copied all
193 through 256 bytes of that prefix. At the jump the prover checks the
arguments, the absence of a NUL and the values of the stores. For the
four-vector path it also checks that the stores cover every prefix byte.
Only that path supplies initial coverage to the kernel proof. The smoke
case checks both ends of this range. Skipping the last vector store fails
the coverage check.

The prover's Python is under 1% of a proof's time, the solvers the rest,
and about 80% of it goes to checks that do not steer the walk: a return's
obligations, an access's bounds, a loop's base and step cases. With
`--workers N` (PROVE_WORKERS) those go to N threads, each with solver
processes of its own, on a copy of the path's state, while the walk goes
on with its branch queries; the first failure stops the proof as before.
8 workers: strcmp sse2 21 to 9.5 s, strlen avx2 355 to 116 s, strcmp avx2
859 to 316 s, strcpy_long sse2 84 to 48 s.

An unrolled loop's exit at its k-th block leaves a span of 16 k + r bytes,
r the index in the block: written as the 16 k offsets with no bound to
compare and r's at most 16 (or 32, 64), not 128 offsets each against a
symbolic length; a long disjunction in an obligation goes to the solver in
parts of 32 disjuncts (strcspn avx2's exit past its x8 loop: 268 s whole,
48 in parts). A loop's pointer and its copy (the exits read r9 = rax) are
one frontier: the generalization took the block counter's step, 8, and a
frontier that lagged the bytes the loop had tested (strcspn avx2's
counterexample in both triage runs, refuted natively on 91800 cases).

A shift by a register that takes a few values on the path (at most four,
the solver asked for each) splits the path by them, the shift then by a
constant: strlen_tail evex512's first block, its NUL mask shifted by a & 63
(0, 16, 32 or 48), each bit then a byte at a constant offset from a, not
one of 64 a symbolic shift may bring (killed at an hour on 4 paths; 140
paths in 961 s with four threads). Where no loop lies ahead (no backward
branch's target reachable) the split takes an interval of up to 32 values
the path bounds the count to: memchr_large's last block, its mask shifted by
32 - (end - a). Before a loop each value would be a subtree of that loop:
truffle_scan's first block past strspn_long's table loop, shifted by s & 31,
made 32 of them (a chain run's long-set proofs past four hours).

strspn and strcspn split the sets at a length, --setmax N (32): the short
spec takes those of up to N bytes, the long one longer ones, both proved
at the same N, so together every set. sse2's code is one table scan for
every set from 2 bytes on: at N = 32 the short spec ran its table loop
out once per length, 31 scan loops of hours; at N = 1 (targets.SETMAX) the
short spec is the 0- and 1-byte paths (6 and 15 s) and the long one the
table scan once, by its table invariant (332 and 479 s).

PROVE_PROFILE=file writes a line per solver query (seconds, answer, the
obligation, [abstract] for a first try, the prover's frames that asked):
where a proof's time goes, before guessing. PROVE_SLOW=s with PROVE_DUMP=dir
writes a query slower than s seconds as a script of its own, and
PROVE_DUMP_ABSTRACT=dir a first try that came out sat (what the
abstraction lost: its model says which byte's predicate was free).

`--prefix 0110` splits one proof by its paths: at a path's first two-way
branches (before it meets a loop's head or a contract) the run takes the
ways the prefix says, 0 the taken one, 1 the other, and a path that meets
a loop, a contract or its end before the prefix is used up goes on only
where the rest of it is zeros. The 2^k prefixes of a length k are a
partition of the paths, so their runs together are the proof (memcmp avx2:
14 paths and 61 obligations whole, the sum of its eight prefixes').

PROVE_CACHE=dir keeps the solvers' answers across runs, dir/answers.txt, by
the query's structure (ids aside, the conditions in any order, the
assumptions among them): a proof cut off by a lost connection, or run again
after a change to the prover that leaves its queries as they were, asks
only what was not asked (truffle_scan again: 146 s to 0.3). `./build`'s
nodes keep them in ~/proof-cache on the host; STR_PROOF_CACHE=0 asks every
query, for the last word on a chain.

PROVE_STATUS=dir has a proof write a line a minute to
dir/<func>-<spec>-<classes>-<align>[-p<prefix>].txt: its time, the paths closed, the
obligations, the loops generalized, the ways each walk under way has
still to take, where it is, the checking threads' backlog.

`run.py` proves a configuration's copy of a function once: the same
instructions, branch targets, callees' names and constants read (and the
same tzcnt) are the same machine to the prover. It hands the jobs out as
the hosts' slots free up, the longest specs first.

A load's or a store's bounds are asked first on what the path says of the
addresses alone, its conditions that read memory (the bytes compared
before) left out: fewer hypotheses, so unsat holds for the whole path; the
whole path only when that is not unsat (strcmp avx2 1213 s to 1102 s). A
masked load whose lanes all lie in lane 0's page (a mask up to the page's
end) has lane 0's bounds, one address; else its lanes go all at once, one
at a time when that does not settle in 20 s (strcmp evex past three loops:
a query of 431 s, of 30 minutes on a loaded host, is 0.8 and 1.1 s so).

At a return the spec's obligations are proved for every input the path
admits, quantifier-free: the stop of a scan is a free variable z ("any
stop"), so a property for all stops is one query. "No match in [lo, hi)"
is written out over offsets from lo when the path bounds the span; past a
loop whose blocks start at an address rounded down those are not the
terms of the bytes it loaded, and the solver matched 960 of them against
the path's (strcmp evex: 554 s, unknown under load). Its last way is by
the loads: a match at one of the path's loaded bytes, as their own terms,
or at an offset outside them all (two queries, together the span; 20 s
there); a way that did not do in 130 s gets the full timeout after it.
A load whose bound needs the bytes compared before (a byte at a mask's
first set bit past strcmp evex's loops: 870 s, unknown under load) has
first a lemma proved the same ways: no stop below the page of its last
byte; the bound then follows from the addresses. strcpy's last store, its
end at the NUL a mask found, likewise: no NUL below its last byte. Both
when the full path has not settled the bound in 60 s. The prover tries
both the bounded span and the range described by the loads, splitting
large disjunctions into groups of 32. Every group in one formulation must
be unsatisfiable before the lemma can be used.

For loads in strcpy_long, strnlen_large and memchr_large, a loop may
already have tested one block in the current iteration. The prover tries
one step, or half a step when the loop tests two blocks. At the loop head
it just restates the frontier bound on offsets as a bound on addresses.
For a nonempty block it asks if a stop beyond the block would settle the
load's bound, allowing for a stop before the block, address wraparound and
the bounded scan's no-match case `z == n`. A final load whose address comes
from a byte mask also uses the tests on that mask. To use the bound, the current
iteration's tests must rule out a match at every byte in the block, in
groups of 32. A possible match or an undecided query leaves the original
path check in place.

strspn's set near its page end is loaded shuffled by set & 15; at a loop's
first arrival a register the path proves holds the set's bytes up to its
NUL becomes those bytes there and unknown ones past it (pcmpistri reads a
set up to its NUL), so the loop and its exits meet the spec's terms; with
16 classes of s (its head's shuffle by s & 15 then a constant) a class of
strspn avx2 went from 57 paths in 240 s to 91, the one-class tries having
failed on exactly those exits. A shuffle of a loaded block by a computed
index is one select at the block's offset plus the index. The window from
16 (the set's second half) is taken only where the path proves the set
reaches it: a 1-byte set's needle, its byte 16 times, is "the set's bytes
from 16" for every shorter set, and the needle's lanes became unknown (sse2
strspn refuted "no match in the iteration" on that).

## The specs

| spec | what is proved |
|------|----------------|
| `strlen` | the answer is the offset of the first NUL; every load in the pages of `[s, s + len]` (C11: the string may end at its NUL next to an unmapped page) |
| `memchr` | the first `(u8)c` in `[s, s + n)` or null; loads within the pages up to the match (C11 lets the object end at it) or of the n bytes; nothing read for n = 0 |
| `strnlen` | the offset of the first NUL in `[s, s + n)` or n, the same load restrictions as `memchr`, and the prefix contract above for the tail call to `strnlen_large` |
| `memset` | every byte of `[d, d + n)` written with `(u8)c`, nothing else written, the answer `d` |
| `memcpy` | every byte of `d` the corresponding byte of `s`, nothing else written, loads in the pages of `[s, s + n)`; the objects apart |
| `memmove` | the same with the objects overlapping in any way: one memory, every byte written the source's as it was before the call |
| `memcmp` | the sign (in fact the value) of the first differing byte pair, 0 without one; loads in the pages of both objects |
| `strcmp` | the difference of the first pair that differs or ends; loads of each string in its pages up to that byte; strcmp_tail by its contract |
| `strcmp_tail` | strcmp's, for the kernel (any pointers) |
| `strlen_tail`, `memchr_large`, `fill_large`, `copy_large`, `memcmp_large` | strlen's, memchr's, memset's, memmove's and memcmp's under the kernel's precondition (str_table's, as above) |
| `strcpy` | the string with its NUL at `d`, nothing else written, the source read up to its NUL's page; the objects apart; strcpy_long by its contract |
| `strcpy_long` | finishes the copy under the ordinary or pre-copied EVEX512 prefix contract above, with no NUL in `[s, a)` |
| `strcat` | `d`'s bytes before its NUL kept, `s` with its NUL copied from there; the callees by their contracts |
| `strspn`, `strcspn` | length of the prefix accepted by the set or avoiding the set, respectively, up to 32 set bytes (one in the base bundle). AVX2 `strcspn` uses the contracts of `truffle_scan32` and, for an empty set, `strlen` |
| `strspn_long`, `strcspn_long` | the same for any set longer than the short case allows |
| `truffle_scan` | for any two 16-byte tables and members 0 or 1, from any pointer, any stop past it: the answer `from - s` plus the offset of the first byte the tables say yes of (members) or no of; loads from from's page up to that byte's; nothing written |
| `truffle_scan32` | count at most 32: the tables say of every byte whether it is one of the first count lanes of the two registers (or the NUL, for members), truffle_scan is handed them and from, s, members; its answer returned; nothing read but the frame |
| `bcmp`, `bcopy`, `bzero`, `explicit_bzero` | a jump to memcmp, memmove, memset with the arguments of the definition |
| `mempcpy`, `strncat`, `strlcpy`, `strlcat` | the answer and every object's bytes the definition's, from the answers of the slots called (strlen's, strnlen's); nothing else written; the function's own loads and stores inside its objects |
| `strpbrk`, `strsep`, `strtok_r`, `strtok` | the same past strspn's and strcspn's answers: the token, its end's NUL, the saved pointer; strtok_r and strtok in two classes (s a string; s null and the saved string, or none) |

Every function and configuration is also checked for: aligned accesses
(`movaps`, `movdqa`, legacy SSE memory operands) aligned; callee-saved
registers and `rsp` restored; rep movs with no backward overlap; every
store to the stack and every push below the return address (the caller's
frame is not the function's to write: a frame that reached it was
refuted there).

The derived `str_*` wrappers across the function files call the entry points through the table. A call is taken by its slot's
contract, the slot's spec, which every configuration's implementation there
is proved by: node.py checks that the entry is the jump through its slot and
that each bundle in `str_bundles` points to a proved implementation (before the constructor runs the table is the plain sse2
functions, which no proof covers). The answer is a fresh term with what the
spec says of it instanced at the objects' stops: strlen's a NUL at or
before any NUL of its string, memchr's at or before the bounded object's
stop, or none and the stop at n (two ways), strspn's and strcspn's at or
before the NUL with the byte there out of the set (in it, or the NUL), the
set a predicate of its 256 bytes; memcpy's bytes the destination's from
then on, the objects apart and the ranges inside what each allows. A jump
to an entry (bzero, bcmp) is checked for its arguments.
`memmem` and `strstr` are proved separately by `dev/proof/search.py` (all 24
targets across SSE2, AVX2, EVEX, and EVEX-512, with the Crochemore-Perrin
Critical Factorization Theorem formally proved in Lean 4 in `dev/proof/cft.lean`).
Mutants (strlcpy's k to n,
strnlen's answer + 1, strsep without its NUL, strncat's NUL a byte late, strtok_r's token a byte late, bzero with ones,
strlcat's answer + 1) are refuted in a second each.

A load from a writable section of the image is memory like any other
(strtok's state), not the image's bytes; a callee's entry is taken by its
contract before a loop's head is looked for (a second call of one callee is
no loop).

## What the proofs rest on

- the solvers, bitwuzla for every query it reads and z3 for those with an
  array written as a lambda (each query's `unsat`; `unknown` is a failure,
  never a pass); bitwuzla is what makes the slow proofs go (6 to 50 times
  faster than z3 on their queries);
- the x86-64 encoding/decoding tables (`dev/x86.py`), shared by `encode.py`,
  the linter, and `machine.py`: to avoid a single point of failure,
  `check_x86.py` (`proof_check_x86`, run in `prove_symbolic` and CI)
  differentially verifies every instruction's address, raw bytes, prefixes,
  mnemonic, EVEX opmask/zeroing/broadcast, registers, memory expressions and
  sizes, immediates, and branch targets across all executable sections against
  independent `llvm-objdump`;
- the instruction semantics in `machine.py`, checked against real hardware by
  `replay.py` (random inputs with guard pages run natively by the oracle and
  through the machine, return value and full writable buffer compared;
  `proof_replay_host` runs all host-supported ISA tiers in CI, and
  `proof_replay` covers AVX-512 locally);
- the term layer's rewrites (`smt.py`). For each generated expression
  `check_smt.py` compares each folded operation with the raw operation on
  its checked children. It first tries an unrestricted base address.
  If that proof fails, it retries with the original alignment. It sends
  interval bounds to Z3 as raw comparisons so the interval optimizer
  cannot discard its own check;
- the specs as written in `prove.py`;
- mutants of the code (patched instructions) are refuted with
  counterexamples: a proof that cannot fail proves nothing.

Limits: lengths are unbounded up to the 2^47 bytes of user space; strspn's
and strcspn's sets any length (up to 32 bytes written out byte by byte,
longer through the mask M and its axiom).
