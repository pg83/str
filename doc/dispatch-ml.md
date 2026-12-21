# A 4 KB Linear Model in `.rodata`: Tikhonov Dispatch Across 38 Microarchitectures

Writing fast SIMD kernels is only half the problem. Picking the **right** kernel on a given x86-64 CPU is where naive `if (has_avx512)` libraries quietly lose 20–50% of their performance:

- **512-bit vs 256-bit EVEX:** On Intel Skylake-SP / Cascade Lake (`Gold 6148`, `Gold 6230`), 512-bit loops trigger frequency downclocking, so 256-bit EVEX wins for short/medium copies while 512-bit NT stores win past L3. On AMD Zen 4/5 and Intel Ice Lake / Granite Rapids, 512-bit has no frequency cliff, yet 256-bit EVEX still beats 512-bit on several `copy_ob` and `chr` classes.
- **`rep movsb` / `rep stosb`:** Fast on Intel P-cores with `ERMS`/`FSRM` (`12..21` size classes), catastrophic on E-cores of the **exact same hybrid Intel chip**, mediocre on Zen 2/3/4, and suddenly competitive again on Zen 5 (`ZEN5=1`).
- **Non-temporal (`vmovntdq`) thresholds:** Switching to NT stores 1–2 power-of-two classes too early (while the working set still fits in L3) costs up to +40%; switching too late leaves +30% on the table.
- **Virtualization (`HV=1`):** Cloud VMs (Azure, KVM) expose different L3 topology and memory-controller behavior than bare metal.

Instead of maintaining a brittle tree of hand-tuned `if (family == 6 && model == 0x97)` special cases, `str` learns a **compact `i16` Tikhonov-regularized linear model** from our 61-CPU fleet, embeds **~3.4 KiB of integer weights in `.rodata`**, and solves the exact dispatch table at process startup in microseconds with zero floating-point arithmetic.

## Hardware Features and the Intel `CPUID.04` `l3_sharing` Bug

At startup (`str_dispatch` in [`dispatch.sk`](../dispatch.sk)), we read only architectural CPUID leaves, with **no model-number lookup tables** (only microarchitectural facts and the architectural JCC-erratum stepping table):

- **12 boolean hardware bits:** `ERMS`, `FSRM`, `FSRS`, `FZRM`, `L3_INCL`, `AMD`, `INTEL`, `JCC`, `ZEN5`, `HV`, `ECORE` (plus ISA availability `SSE42`, `AVX2`, `AVX512`, `ZMM`). `STR_INTEL` is populated in `str_dispatch` so unrecognized x86-64 vendors leave both `AMD` and `INTEL` unset and route to the vendor-blind generic model.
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
1. From the 61-CPU fleet WLS estimates, we form relative log-time cost targets (capped at `+20%` per cell) for every legal mode (`loop`, `rep`, `nt`, `nt2`) at every size class `k = 9..23`.
2. Rather than fitting one over-parameterized model across both vendors (where shared features like `HV` leak AMD VM `fill_nt` penalties onto Intel VMs), we fit **three compact Tikhonov-regularized linear models** per mode:
   - **Intel (`36` features):** intercept + 5 Intel bits (`ERMS`, `FSRM`, `FSRS`, `L3_INCL`, `ECORE`) + 10 cache/size regime features (`k <= 11`, `l2`, `l3_share`, total `l3` thresholds, and clamped distances `k - l2`, `k - l3_share`) + 20 bit-by-regime interactions.
   - **AMD (`29` features):** intercept + 3 AMD bits (`ERMS`, `ZEN5`, `HV`) + the same 10 cache/size features + 15 bit-by-regime interactions.
   - **Generic (`36` features):** vendor-blind fallback trained on all 61 CPUs with `AMD`/`INTEL`/`ZEN5` stripped, used at runtime if an unknown future x86-64 vendor appears.
   A separate **11-feature EVEX 256b vs 512b width selector** (`alpha_evex = 0.5`) picks `evex` vs `evex512`. Ridge regularization uses `alpha_mode = 8.0` on base features, `2.0` on L3-tail features, and `3.0` on `nt`.
3. To avoid noisy thrashing between modes at adjacent size classes, each regime transition pays a complexity penalty `seg_pen`, **automatically chosen per `(family, vendor)` branch by leave-one-architecture-out cross-validation (LOAO-CV)**.
4. Mode regressions are trained only on physically legal `(mode, k)` cells, matching the exact runtime guardrails:
   - `nt` / `nt2` exclude `k <= l3_share_log2`, plus AMD `fill` excludes `k <= l3_log2 - 2` (1x working set fits inside victim L3).
   - `rep` excludes `k < 13` (`< 8 KiB`) without `FSRM`, all `copy_no`/`copy_of` without `ERMS`, `fill` with `k < 17` without `ERMS`, and Zen 5 3D V-Cache (`l3_log2 >= 26`, `22 <= k <= l3_share_log2`, where microcode switches `rep` to internal NT stores inside L3).
5. All weights across all three models plus EVEX are quantized to signed 16-bit integers (`i16`, fixed-point scale `4096`) and emitted into [`dev/configs.sk`](../dev/configs.sk) (~47 KiB of `.sk` source -> **3.37 KiB of `.rodata`** in the final ELF, smaller than the previous single 103-feature model).

### Runtime (`dispatch.sk`, Once at Startup)
1. `str_pick_bundle()` selects one of 7 ISA bundles (`base`, `sse42`, `avx2`, `avx2_jcc`, `evex`, `evex_jcc`, `evex512`).
2. For each family, `tikhonov_solve_regimes()` selects the vendor weight table (`AMD`, `Intel`, or vendor-blind `Generic`), evaluates `dot(w_i16, feat)` in pure integer math for `k = gen_lo..23`, enforces the physical `nt` and `rep` guardrails structurally with a `1 << 40` penalty, builds prefix sums, and runs exact `O(n^2)` dynamic programming (`n <= 15`) to pick the globally optimal `<= 3`-regime partition `(m0, m1, m2, c0, c1)`.
3. Total dispatch table size: **408 bytes** (`str_table`).
4. **Exact bit-for-bit parity check:** `dev/lab/check_dispatch.py` compiles the actual machine-code `str_dispatch` and tests it against the Python reference model across **4,860 synthetic CPU + cache combinations** (Intel, AMD, and unknown-vendor Generic), asserting identical pointers and exact boundary cutoffs at every `k = 9..63`.

## Lock-Free Hybrid P/E-Core Dispatch (`rdpid`)

Modern Intel hybrid CPUs (Alder Lake `i5-12600K`, Raptor Lake `i7-14700K`, Arrow Lake `Core Ultra 5 225F`) expose **identical ISA flags** on P-cores and E-cores, yet `rep movsb`/`rep stosb` wins on P-cores while vector `loop` wins on E-cores. Because the OS scheduler freely migrates threads between P- and E-cores at runtime, a one-shot startup `cpuid` cannot know which core a future call will execute on.

When `CPUID.07.EDX[15]` (Hybrid) and `CPUID.07.ECX[22]` (`RDPID`) are present, [`dispatch.sk`](../dispatch.sk#L701-L791) solves **both** tables at startup (`str_table_p` with `ECORE=0` and `str_table_e` with `ECORE=1`):

- For any size regime where P-cores and E-cores agree (including all small calls `< 4096B`), `str_table` points directly to the kernel with **zero overhead**.
- Only where `str_table_p` and `str_table_e` actually disagree (typically `n >= 4096`), `install_hybrid_regimes` installs a zero-frame gateway (`copy_no_hybrid`, `fill_hybrid`, ...):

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

    k = block:
        likely if id < 256:
            v = str_core_kind[id]

            likely if v != 0:
                break v

        break core_kind_slow()

    return k == 2
```

- **Zero syscalls, works on every OS:** `rdpid` reads the logical CPU ID from `IA32_TSC_AUX` in user space.
- **Lock-free & migration-safe:** `str_core_kind[256]` is a lazily populated byte cache (`0 = unknown`, `1 = P-core`, `2 = E-core`). `core_kind_slow()` re-checks `rdpid()` after `cpuid(0x1a)` so a thread migrated mid-probe never poisons another core's slot, and a benign concurrent store writes the exact same immutable hardware constant.
- **Fast path:** **12 instructions, 0 `push`/`pop`**, amortized over `>= 4 KiB` buffers (~0.1% overhead).

## Generalization Proof: Leave-One-Architecture-Out CV (61 CPUs / 38 Archs)

To prove the model is not memorizing our fleet, we hold out **every machine sharing the same `(vendor, family, model)` microarchitecture** from training, refit the entire Tikhonov model from scratch, and evaluate regret against the held-out machine's WLS oracle:

**Overall LOAO-CV across 61 hosts / 38 microarchitectures:**
- **Scalar slots (`<= 512B` + derived):** mean regret **`0.69%`**
- **Large size classes (`k = 9..23`):** mean regret **`1.31%`** (`Intel 1.11%`, `AMD 1.65%`), max **`4.15%`**, and only **`18`** held-out cells `> 30%` (down from `1.56%` mean, `4.99%` max, and `35` cells `> 30%` under the previous single 103-feature model; `EPYC 9654` KVM dropped from `3.96%` to `1.75%`, `EPYC 9754` dropped from `4.86%` to `2.92%`, `9950X3D` dropped from `3.69%` to `2.49%`, and fleet vs-glibc tail `max_lcb` dropped from `+159.7%` to `+85.2%`).
- **Unknown-vendor fallback (`Generic`):** mean LOAO regret **`2.31%`** across all 61 hosts (`3.50%` on AMD vs `6.33%` if an unrecognized vendor fell back directly to the Intel weights).

Selected unseen architectures held completely out of training:

| Held-out Microarchitecture | Representative CPU | Scalar Regret | Class Regret |
|---|---|---:|---:|
| Intel Granite Rapids VM (`6/ad`) | Xeon 6975P-C | 0.22% | **0.17%** |
| Intel Skylake (`6/5e`) | Core i7-6700 | 0.55% | **0.26%** |
| Intel Haswell-EP (`6/3f`) | Xeon E5-2673 v3 | 1.27% | **0.35%** |
| Intel Granite Rapids bare-metal (`6/ad`) | Xeon 6952P | 1.33% | **0.47%** |
| Intel Sapphire Rapids (`6/8f`) | Xeon Gold 6430 | 1.01% | **0.51%** |
| Intel Emerald Rapids bare-metal (`6/cf`) | Xeon Platinum 8558 | 1.22% | **0.54%** |
| AMD Zen 3 mobile (`19/50`) | Ryzen 7 5800H | 0.55% | **0.88%** |
| AMD Zen 4 Genoa bare-metal (`19/11`) | EPYC 9354P | 1.21% | **0.90%** |
| AMD Zen 4 Threadripper (`19/18`) | Threadripper 7980X | 0.51% | **1.23%** |
| AMD Zen 3 Threadripper (`19/08`) | Threadripper PRO 5975WX | 1.00% | **1.48%** |
| AMD Zen 5 Turin bare-metal (`1a/02`) | EPYC 9115 | 0.77% | **1.50%** |
| AMD Zen 4 KVM (`19/11`) | EPYC 9654 | 0.43% | **1.75%** |
| AMD Zen 4 3D V-Cache (`19/61`) | Ryzen 7 7800X3D | 1.40% | **1.76%** |
| AMD Zen 4 mobile (`19/75`) | Ryzen 9 8945H | 2.11% | **2.00%** |
| AMD Zen 5 Threadripper (`1a/08`) | Threadripper 9960X | 0.70% | **2.38%** |
| AMD Zen 5 3D V-Cache (`1a/44`) | Ryzen 9 9950X3D | 1.08% | **2.49%** |
| AMD Zen 4c Bergamo (`19/a0`) | EPYC 9754 | 1.15% | **2.92%** |
| Intel Skylake-SP (`6/55`) | Xeon Gold 6148 | 0.59% | **3.36%** |
| Intel Cascade Lake VM (`6/55`) | Xeon Silver 4214 | 0.17% | **4.15%** |

Even 15-year-old pure-SSE2 K10, Sandy Bridge, Ivy Bridge, and recent Sapphire/Emerald/Granite Rapids, Arrow Lake, and Zen 4c/Zen 5 generalize directly from hardware facts, without a single hardcoded CPU model check.
