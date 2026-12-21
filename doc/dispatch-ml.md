# A 4 KB Linear Model in `.rodata`: Tikhonov Dispatch Across 29 Microarchitectures

Writing fast SIMD kernels is only half the problem. Picking the **right** kernel on a given x86-64 CPU is where naive `if (has_avx512)` libraries quietly lose 20–50% of their performance:

- **512-bit vs 256-bit EVEX:** On Intel Skylake-SP / Cascade Lake (`Gold 6148`, `Gold 6230`), 512-bit loops trigger frequency downclocking, so 256-bit EVEX wins for short/medium copies while 512-bit NT stores win past L3. On AMD Zen 4/5 and Intel Ice Lake / Granite Rapids, 512-bit has no frequency cliff, yet 256-bit EVEX still beats 512-bit on several `copy_ob` and `chr` classes.
- **`rep movsb` / `rep stosb`:** Fast on Intel P-cores with `ERMS`/`FSRM` (`12..21` size classes), catastrophic on E-cores of the **exact same hybrid Intel chip**, mediocre on Zen 2/3/4, and suddenly competitive again on Zen 5 (`ZEN5=1`).
- **Non-temporal (`vmovntdq`) thresholds:** Switching to NT stores 1–2 power-of-two classes too early (while the working set still fits in L3) costs up to +40%; switching too late leaves +30% on the table.
- **Virtualization (`HV=1`):** Cloud VMs (Azure, KVM) expose different L3 topology and memory-controller behavior than bare metal.

Instead of maintaining a brittle tree of hand-tuned `if (family == 6 && model == 0x97)` special cases, `str` learns a **compact `i16` Tikhonov-regularized linear model** from our 46-CPU fleet, embeds **~3.4 KiB of integer weights in `.rodata`**, and solves the exact dispatch table at process startup in microseconds with zero floating-point arithmetic.

## Hardware Features and the Intel `CPUID.04` `l3_sharing` Bug

At startup (`str_dispatch` in [`dispatch.sk`](../dispatch.sk)), we read only architectural CPUID leaves, with **no model-number lookup tables** (only microarchitectural facts and the architectural JCC-erratum stepping table):

- **11 boolean hardware bits:** `ERMS`, `FSRM`, `FSRS`, `FZRM`, `L3_INCL`, `AMD`, `JCC`, `ZEN5`, `HV`, `ECORE` (plus ISA availability `SSE42`, `AVX2`, `AVX512`, `ZMM`).
- **4 log2 cache geometry numbers:** `l1_log2`, `l2_log2`, `l3_log2`, and `l3_share_log2` (per-thread L3 share = `max(L2, L3 / l3_sharing)`).

### Case Study: How `CPUID.04` Lied About L3 Sharing by 4×–12×

In `v7`, our worst solver errors across Intel machines were all **1–2 classes early entry into NT stores** on `E5-2660 v4`, `E5-2650 v2`, `E5-2660`, `Pentium Gold G6400`, and `Core i5-4590`.

The culprit was hardware-level: Intel's `CPUID.04.EAX[25:14] + 1` does **not** report the actual number of logical threads sharing L3. Instead, it reports the **power-of-two maximum addressable APIC ID window** for the package:

| CPU | Actual Threads Sharing L3 | Raw `CPUID.04` Window | Real `L3sh` vs Raw |
|---|---:|---:|---|
| Core i5-4590 / Pentium G6400 | 4 | 16 (4× too high) | 1,536K / 1,024K vs 384K / 256K |
| Xeon E5645 | 12 | 32 (2.7× too high) | 1,024K vs 384K |
| Xeon E5-2650 v2 / E5-2660 | 16 | 32 (2× too high) | 1,280K vs 640K |
| Xeon E5-2660 v4 | 28 | 64 (2.3× too high) | 1,280K vs 560K |
| Xeon E5-2696 v4 (`lab1`) | 44 | 64 (1.5× too high) | 1,280K vs 880K |
| Core Ultra 5 225F | 10 | 128 (12.8× too high!) | 2,048K vs 160K |
| Core i7-14700K | 28 | 128 (4.6× too high!) | 1,207K vs 264K |

Capping `l3_sharing` via `CPUID.1F` / `CPUID.0B` (`intel_pkg_threads()` in [`dispatch.sk`](../dispatch.sk), plus a `CPUID.80000008` fallback for pre-TopoExt AMD CPUs like Phenom II) fixed every single one of those hosts without touching the model structure:

- `E5-2660-v4`: `sum_lcb` vs glibc dropped **`+52.0% → +3.10%`** (`max_lcb +1.01%`)
- `E5-2650-v2`: `sum_lcb` dropped **`+37.5% → +3.91%`** (`max_lcb +3.18%`)
- `Pentium G6400`: `sum_lcb` dropped **`+20.5% → +8.88%`** (`max_lcb +5.62%`)
- `lab1` (`E5-2696-v4`): `max_lcb +0.43%`, `sum_lcb +0.90%`

## How the Tikhonov Model Works (`dev/rules.py` → `dispatch.sk`)

For each of the 6 large-buffer families (`copy_no`, `copy_of`, `copy_ob`, `fill`, `cmp`, `chr`), the library maintains a **3-regime table** in `str_table`: three kernel pointers `fns[0..2]` and two byte-length cutoffs `cuts[0..1]` (`n <= cuts[0]`, `n <= cuts[1]`, `n > cuts[1]`).

### Training Time (`dev/rules.py`)
1. From the 46-CPU fleet WLS estimates, we form relative log-time cost targets for every legal mode (`loop`, `rep`, `nt`, `nt2`) at every size class `k = 9..23`.
2. We fit a **Tikhonov-regularized linear model** (`L2` ridge penalty `alpha_mode = 10.0`) over **103 engineered features** (hardware bits, size-class indicators `k`, cache-relative distances `k - l2_log2` / `k - l3_share_log2`, and pairwise interactions), plus a separate **11-feature EVEX 256b vs 512b width selector** (`alpha_evex = 0.5`).
3. To avoid noisy thrashing between modes at adjacent size classes, each regime transition pays a complexity penalty `seg_pen`, **automatically chosen per family by leave-one-architecture-out cross-validation (LOAO-CV)** (`copy_no=4.0%`, `copy_of=1.0%`, `copy_ob=1.0%`, `fill=1.0%`, `cmp=4.0%`, `chr=4.0%`).
4. Mode regressions are trained only on physically legal `(mode, k)` cells: non-temporal modes (`nt`, `nt2`) exclude `k <= l3_share_log2`, and `rep` excludes `k < 13` (`< 8 KiB`) when `FSRM` is absent.
5. All weights are quantized to signed 16-bit integers (`i16`, fixed-point scale `4096`) and emitted into [`dev/configs.sk`](../dev/configs.sk) (~46 KiB of `.sk` source -> **~3.4 KiB of `.rodata`** in the final ELF).

### Runtime (`dispatch.sk`, Once at Startup)
1. `str_pick_bundle()` selects one of 7 ISA bundles (`base`, `sse42`, `avx2`, `avx2_jcc`, `evex`, `evex_jcc`, `evex512`).
2. For each family, `tikhonov_solve_regimes()` evaluates `dot(w_i16, feat)` in pure integer math for `k = gen_lo..23`, enforces two hard physical guardrails structurally (a `1 << 40` penalty forbids `nt`/`nt2` at `k <= l3_share_log2` so unseen CPUs can never enter non-temporal stores while the buffer fits in per-thread L3, and forbids `rep` at `k < 13` when `FSRM` is absent), builds prefix sums, and runs exact `O(n^2)` dynamic programming (`n <= 15`) to pick the globally optimal `<= 3`-regime partition `(m0, m1, m2, c0, c1)`.
3. Total dispatch table size: **408 bytes** (`str_table`).
4. **Exact bit-for-bit parity check:** `dev/lab/check_dispatch.py` compiles the actual machine-code `str_dispatch` and tests it against the Python reference model across **3,780 synthetic CPU + cache combinations**, asserting identical pointers and exact boundary cutoffs at every `k = 9..63`.

## Lock-Free Hybrid P/E-Core Dispatch (`rdpid`)

Modern Intel hybrid CPUs (Alder Lake `i5-12600K`, Raptor Lake `i7-14700K`, Arrow Lake `Core Ultra 5 225F`) expose **identical ISA flags** on P-cores and E-cores, yet `rep movsb`/`rep stosb` wins on P-cores while vector `loop` wins on E-cores. Because the OS scheduler freely migrates threads between P- and E-cores at runtime, a one-shot startup `cpuid` cannot know which core a future call will execute on.

When `CPUID.07.EDX[15]` (Hybrid) and `CPUID.07.ECX[22]` (`RDPID`) are present, [`dispatch.sk`](../dispatch.sk#L622-L736) solves **both** tables at startup (`str_table_p` with `ECORE=0` and `str_table_e` with `ECORE=1`):

- For any size regime where P-cores and E-cores agree (including all small calls `< 4096B`), `str_table` points directly to the kernel with **zero overhead**.
- Only where `str_table_p` and `str_table_e` actually disagree (typically `n >= 4096`), `install_hybrid_regimes` installs a zero-frame gateway (`copy_no_hybrid`, `fill_hybrid`, …):

```mojo
@noinline
@cold
fn core_kind_slow() -> u8:
    id = rdpid() & 0xfff
    r: [4]u32
    cpuid(0x1a, 0, r)
    t = u8(select(((r[0] >> 24) & 0xff) == 0x20, u32(2), u32(1)))

    if id < 256 and (rdpid() & 0xfff) == id:
        str_core_kind[id] = t

    return t


inline is_ecore_now() -> bool:
    id = rdpid() & 0xfff
    k = u8(0)

    likely if id < 256:
        k = str_core_kind[id]

    unlikely if k == 0:
        k = core_kind_slow()

    return k == 2
```

- **Zero syscalls, works on every OS:** `rdpid` reads the logical CPU ID from `IA32_TSC_AUX` in user space.
- **Lock-free & migration-safe:** `str_core_kind[256]` is a lazily populated byte cache (`0 = unknown`, `1 = P-core`, `2 = E-core`). `core_kind_slow()` re-checks `rdpid()` after `cpuid(0x1a)` so a thread migrated mid-probe never poisons another core's slot, and a benign concurrent store writes the exact same immutable hardware constant.
- **Fast path:** **12 instructions, 0 `push`/`pop`**, amortized over `>= 4 KiB` buffers (~0.1% overhead).

## Generalization Proof: Leave-One-Architecture-Out CV (46 CPUs / 29 Archs)

To prove the model is not memorizing our fleet, we hold out **every machine sharing the same `(vendor, family, model)` microarchitecture** from training, refit the entire Tikhonov model from scratch, and evaluate regret against the held-out machine's WLS oracle:

**Overall LOAO-CV across 46 hosts / 29 microarchitectures:**
- **Scalar slots (`<= 512B` + derived):** mean regret **`0.57%`**
- **Large size classes (`k = 9..23`):** mean regret **`1.64%`** (`max = 4.90%` on `EPYC 9654` KVM when all `19/11` Zen 4 VMs are held out; `Gold 6148` dropped from `5.94%` to `3.32%` with the physical `nt`/`rep` guardrails)

Selected unseen architectures held completely out of training:

| Held-out Microarchitecture | Representative CPU | Scalar Regret | Class Regret |
|---|---|---:|---:|
| AMD Zen 3 VM (`19/1`) | EPYC 7763 | 0.03% | **0.04%** |
| Intel Granite Rapids (`6/ad`) | Xeon 6975P-C | 0.22% | **0.17%** |
| Intel Coffee Lake (`6/9e`) | Core i7-8700 | 0.55% | **0.21%** |
| AMD Zen 2 (`17/71`) | Ryzen 5 3600 | 0.72% | **0.35%** |
| Intel Raptor Lake P-core (`6/b7`) | Core i7-14700-p | 1.00% | **0.36%** |
| Intel Haswell (`6/3c`) | Core i5-4590 | 0.16% | **0.44%** |
| Intel Ice Lake VM (`6/6a`) | Xeon Platinum 8370C | 0.29% | **0.56%** |
| Intel Alder Lake (`6/97`) | Core i5-12400F | 0.64% | **0.58%** |
| Intel Arrow Lake E-core (`6/c6`) | Core Ultra 5 225F-e | 0.12% | **0.58%** |
| Intel Sandy Bridge (`6/2a`) | Core i5-2400 | 0.32% | **0.65%** |
| AMD K10 pure SSE2 (`10/a`) | Phenom II X6 1045T | 0.00% | **0.74%** |
| Intel Ivy Bridge (`6/3a`) | Core i5-3470 | 0.01% | **0.79%** |
| Intel Broadwell-EP (`6/4f`) | Xeon E5-2696 v4 | 0.74% | **0.95%** |
| AMD Zen+ (`17/8`) | Ryzen 5 1600 | 1.50% | **1.38%** |
| Intel Rocket Lake (`6/a7`) | Core i7-11700K | 1.55% | **1.39%** |
| Intel Arrow Lake P-core (`6/c6`) | Core Ultra 5 225F-p | 0.14% | **1.77%** |
| Intel Tiger Lake (`6/8d`) | Core i7-11800H | 1.90% | **1.82%** |
| AMD Zen 5 desktop (`1a/44`) | Ryzen 7 9700X | 0.70% | **2.39%** |

Even 15-year-old pure-SSE2 K10 (`0.71%`), Sandy Bridge (`0.35%`), Ivy Bridge (`0.51%`), and recent Arrow Lake / Granite Rapids / Zen 5 generalize directly from hardware facts, without a single hardcoded CPU model check.
