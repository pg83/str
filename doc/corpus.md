# The Corpus: Real Call Traces, Not Microbenchmarks in L1

Most string-library benchmarks look like this:

```c
for (int i = 0; i < 1000000; i++)
    sink += strlen(buf);
```

That measures almost nothing relevant to real programs:

- `buf` stays pinned in L1d.
- Every call has the exact same length and page offset, so the branch predictor hits 100%.
- No other string routine pollutes the branch history, the uop cache, or the AVX-512 clock license.
- Store buffers drain peacefully between identical calls instead of colliding with surrounding reads.

In `str`, every dispatch decision and every performance claim is grounded in **recorded call traces from real Linux applications**, split into a three-layer workload (`workload.bin`) and cross-checked out-of-lab on unmodified dynamically linked binaries.

---

## Layer 0: Recording Real Applications (`pack_real.py` + `record.so`)

Inside a hermetic Arch Linux chroot (pinned package hashes in [`dev/lab/arch.py`](../dev/lab/arch.py), executed via an unprivileged user-namespace runner `arch_exec`), [`dev/lab/pack_real.py`](../dev/lab/pack_real.py) runs **7 real dynamically linked programs** under `LD_PRELOAD=record.so`:

| Program | Workload Recorded | Dominant String / Memory Patterns |
|---|---|---|
| `sqlite3` | 12k inserts, B-tree indexes, `LIKE`, `JOIN`, `ORDER BY` | Short `memcpy`/`memcmp`/`strlen`, pointer-chasing page offsets |
| `xmllint` | 8k structured XML records | `strspn`/`strcspn` delimiter scans, `memchr`, `strcmp` |
| `sort` | 30k file paths (`LC_ALL=C`) | `strcmp`/`memcmp` with shared prefixes, `memcpy` buffer moves |
| `bash` | 8k shell string-substitution & associative-array loop | Short `strlen`/`strcpy`/`strchr`/`memmove` bursts |
| `find` | `/usr` tree traversal matching `*.so*` | Path `strlen`/`memcpy`/`strcmp`/`memchr` |
| `brotli` | Compress (`-q 3`) and decompress | Medium/large `memcpy`, overlapping `memmove` |
| `zstd` | Compress (`-1`) and decompress | `memcpy`/`memset`, short/medium buffer bursts |

`record.c` intercepts all 26 functions and records not just lengths, but **call ordering and bursts**, **exact 4 KiB page offsets (`addr & 4095`)**, **virtual page identity** (compacted to dense IDs so page-level locality is preserved), **exact `memmove` overlap deltas (`dst - src`)**, **match/mismatch positions**, and **actual delimiter byte samples** for `strspn`/`strcspn`/`strstr`.

The packed trace is checked into the repo at [`dev/lab/real_calls.bin.xz`](../dev/lab/real_calls.bin.xz) (488 KiB).

---

## The Three-Layer `workload.bin` (`dev/lab/workload.py`)

[`dev/lab/workload.py`](../dev/lab/workload.py) deterministically builds `workload.bin` (~141 MB) with three distinct measurement layers so small-call realism and large-buffer bandwidth never contaminate each other:

### 1. Mixed Real-Program Trace (`<= 512` bytes)
- **259,561 calls** replayed in recorded order (2,583 calls above 512 bytes are dropped here so a single 4 MiB copy does not flush L1/L2 caches for the next hundred 16-byte `strlen` calls).
- Realistic size distribution: **median 10 bytes, p90 66 bytes, p99 298 bytes, max 512 bytes**.
- Call mix across all 26 functions: `memcpy` (57,491), `strlen` (47,293), `strcmp` (28,362), `memcmp` (23,427), `memset` (22,617), `strcpy` (18,662), `strcspn` (11,727), `memchr` (11,641), `strspn` (7,149), `memmove` (6,173), `memmove_overlap` (5,567), `strcat` (4,686), `strstr` (2,384), `strnlen` (2,234), `memmem` (1,221), `strlcpy` (1,147), `strpbrk` (1,140), `mempcpy` (1,133), plus `strncat`, `strtok_r`, `bcmp`, `strtok`, `strlcat`, `strsep`, `bzero`, `bcopy`.
- Because all 26 functions run interleaved in one replay, branch history sees neighboring calls, store buffers interact across calls, and any AVX-512 frequency transition triggered by one function slows the next.

### 2. Targeted Stress Blocks (`81` blocks, `2,776,671` calls)
A rare path that fires 12 times in the mixed trace cannot be tuned reliably there — for example, a 300-byte overlapping `memmove`, a `memcmp` whose first 128 bytes match, a `memchr` whose match lies beyond the 192-byte entry prologue, a 1-byte `strspn` skipping hundreds of bytes, or a `strlen` longer than 128 bytes.

For each such slot, `workload.py` emits a dedicated block (~34k calls per block) **called through the public entry point** over a 512 KiB working pool (large enough to spill L1d), exercising that exact path with realistic match/mismatch/delimiter offsets.

### 3. Large-Buffer Size-Class Grid (`k = 9..23`, `513 B` to `16 MiB`)
Six memory-bandwidth families (`copy_no`, `copy_of`, `copy_ob`, `fill`, `cmp`, `chr`) are measured independently at every power-of-two size class `2^k + 1 .. 2^(k+1)` from `k = 9` (513–1,024 B) up to `k = 23` (8–16 MiB):

- Lengths are drawn uniformly inside each class; offsets are drawn uniformly across a **32 MiB pool per side** (intentionally larger than L3 on desktop/workstation CPUs so consecutive calls evict prior cache lines rather than hitting warm L1/L2).
- Overlapping `copy_of` / `copy_ob` draw overlap distances uniformly in `1 .. n-1`.
- Each trial processes 16 MiB of total payload per class, so large-buffer throughput is measured honestly across L1 → L2 → L3 → DRAM transitions.

---

## Why `workload.py` Validates Every Single Call Record

Early in development, a struct-field mismatch between `workload.py` and `bench.c` put the first object's pool offset in the field `bench.c` read as `n` (limit). As a result, **55% of all calls** — every `strlen`, `strcmp`, `memcmp`, `memchr`, `strspn`, and `strcspn` — silently operated on offset 0 of the pool instead of their own objects. Because both `libstr` and `glibc` computed the exact same answer on those wrong inputs, the output-digest validation passed with zero errors.

To make that class of bug impossible, `workload.py` now validates every generated record call-by-call against its primitive's semantic contract before writing `workload.bin` (verifying string NUL termination at the recorded length, buffer containment inside source/destination pools, `strspn` span parity, `strsep` writable targets, and overlap invariants).

---

## Out-of-Lab Verification on Unmodified Binaries (`real_bench.py`)

Synthetic and trace-replay harnesses can still hide dynamic-linking artifacts (`PLT`, `_FORTIFY_SOURCE` `__memcpy_chk`, fork/exec initialization). To guard against that, `./build -j8 lab_real` runs **9 unmodified Arch Linux binaries** inside the hermetic chroot under `LD_PRELOAD=libstr.so` (and `libstr_direct.so`), comparing **exact SHA-256 stdout digests** against stock glibc 2.43:

- `sqlite3` (60k-row database creation, two indexes, `LIKE`, `GROUP BY`, `ORDER BY`)
- `sort` (220k path strings, 11.0 MB output)
- `xmllint` & `xmlwf` (45k-item XML corpus)
- `bash` (18k-iteration string-manipulation & associative-array script)
- `zstd -1` & `zstd -d` (compression and decompression of 23.9 MB corpus)
- `join` (180k-row TSV relational join, 9.5 MB output)
- `pipeline` (multi-process `sort | zstd | zstd -d | brotli | brotli -d | tail` exercising `fork` + `exec` + `LD_PRELOAD` inheritance)

Every workload matches glibc 2.43 bit-for-bit (`sha256 OK`). On full end-to-end wall time, `real_bench.py` on Ryzen AI 9 HX 370 measures **parity within measurement noise** (`+0.14%` mean across the 8 timed apps, all `p > 0.17`), which is what you expect when libc string calls represent ~5–15% of total application wall time alongside parsing, syscalls, and allocation — and confirms zero `LD_PRELOAD` or dispatch regression in real software.
