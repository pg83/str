# A 4 KB Linear Model in `.rodata`: Tikhonov Dispatch Across 31 Microarchitectures

Writing fast SIMD kernels is only half the problem. Picking the **right** kernel on a given x86-64 CPU is where naive `if (has_avx512)` libraries quietly lose 20–50% of their performance:

- **512-bit vs 256-bit EVEX:** On Intel Skylake-SP / Cascade Lake (`Gold 6148`, `Gold 6230`), 512-bit loops trigger frequency downclocking, so 256-bit EVEX wins for short/medium copies while 512-bit NT stores win past L3. On AMD Zen 4/5 and Intel Ice Lake / Granite Rapids, 512-bit has no frequency cliff, yet 256-bit EVEX still beats 512-bit on several `copy_ob` and `chr` classes.
- **`rep movsb` / `rep stosb`:** Fast on Intel P-cores with `ERMS`/`FSRM` (`12..21` size classes), catastrophic on E-cores of the **exact same hybrid Intel chip**, mediocre on Zen 2/3/4, and suddenly competitive again on Zen 5 (`ZEN5=1`).
- **Non-temporal (`vmovntdq`) thresholds:** Switching to NT stores 1–2 power-of-two classes too early (while the working set still fits in L3) costs up to +40%; switching too late leaves +30% on the table.
- **Virtualization (`HV=1`):** Cloud VMs (Azure, KVM) expose different L3 topology and memory-controller behavior than bare metal.

Instead of maintaining a brittle tree of hand-tuned `if (family == 6 && model == 0x97)` special cases, `str` learns a **compact `i16` Tikhonov-regularized linear model** from our 58-CPU fleet, embeds **~4.3 KiB of integer weights in `.rodata`**, and solves the exact dispatch table at process startup in microseconds with zero floating-point arithmetic.

## Hardware Features and the Intel `CPUID.04` `l3_sharing` Bug

At startup (`str_dispatch` in [`dispatch.sk`](../dispatch.sk)), we read only architectural CPUID leaves, with **no model-number lookup tables** (only microarchitectural facts and the architectural JCC-erratum stepping table):

- **12 boolean hardware bits:** `ERMS`, `FSRM`, `FSRS`, `FZRM`, `L3_INCL`, `AMD`, `INTEL`, `JCC`, `ZEN5`, `HV`, `ECORE` (plus ISA availability `SSE42`, `AVX2`, `AVX512`, `ZMM`). `STR_INTEL` is populated in `str_dispatch` so unrecognized x86-64 vendors leave both `AMD` and `INTEL` unset and route to the vendor-blind generic model.
- **4 log2 cache geometry numbers:** `l1_log2`, `l2_log2`, `l3_log2`, and `l3_share_log2` (per-thread L3 share = `max(L2, L3 / l3_sharing)`, with Intel `HV=1` hosts using `max(8, l3_sharing)` in `str_dispatch` so high-core virtualized Xeons do not overestimate per-thread L3).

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
1. From the 58-CPU fleet WLS estimates, we form legal-only relative log-time cost targets (re-zeroed over ISA-legal kernels per host and capped at `+20%` per cell) for every legal mode (`loop`, `ls`, `rep`, `nt`, `nt2`, `scan`, and AVX-512-gated `w512`/`w256` vs non-AVX-512 `w_lo` for `chr`) at every size class `k = 9..23`. Observations use random-effects WLS weights `w = tau^2 / (se^2 + tau^2)` (`tau = 0.05`) so low-SE multi-run VMs do not outweigh bare-metal desktop and workstation CPUs.
2. Rather than fitting one over-parameterized model across both vendors (where shared features like `HV` leak AMD VM `fill_nt` penalties onto Intel VMs), we fit **three compact Tikhonov-regularized linear models** per mode:
   - **Intel (`38` features):** intercept + 5 Intel bits (`ERMS`, `FSRM`, `FSRS`, `L3_INCL`, `ECORE`) + 10 L2/L3 cache/size regime features (`k <= 11`, `l2`, `l3_share`, total `l3` thresholds, and clamped distances `k - l2`, `k - l3_share`) + 20 bit-by-regime interactions + 2 L1d cache boundary features (`k >= l1 - 1`, `k >= l1`).
   - **AMD (`32` features):** intercept + 3 AMD bits (`ERMS`, `ZEN5`, `HV`) + the same 10 L2/L3 cache/size features + 15 bit-by-regime interactions + 2 L1d boundary features + `ZEN5 * (k >= l1 - 1)`. On non-NT modes, `HV` main and L1/L2 interactions are structurally frozen to zero (keeping `HV` active only on `nt`/`nt2` and L3-tail terms), and `ZEN5` non-NT features use lighter regularization (`alpha = 2.0`) so Zen 5 does not shrink toward Zen 3/4.
   - **Generic (`38` features):** vendor-blind fallback trained on all 58 CPUs with `AMD`/`INTEL`/`ZEN5`/`HV` stripped, used at runtime if an unknown future x86-64 vendor appears.
   A separate **11-feature EVEX 256b vs 512b width selector** (`alpha_evex = 0.5`) picks `evex` vs `evex512`. Ridge regularization uses `alpha_mode = 8.0` on base features, `2.0` on L3-tail and Zen 5 non-NT features, and `3.0` on `nt`/`nt2`.
3. To avoid noisy thrashing between modes at adjacent size classes, each regime transition pays a complexity penalty `seg_pen`, **automatically chosen per `(family, vendor)` branch by leave-one-architecture-out cross-validation (LOAO-CV)**.
4. Mode regressions are trained only on physically legal `(mode, k)` cells, matching the exact runtime guardrails:
   - `nt` / `nt2` exclude `k < l3_share_log2` on Intel `copy_no` (where two non-overlapping buffers exceed `l3_share`), and exclude `k <= l3_share_log2` everywhere else, plus AMD `fill` excludes `k <= l3_log2 - 2` (1x working set fits inside victim L3).
   - `rep` excludes `k < 13` (`< 8 KiB`) without `FSRM`, all `copy_no`/`copy_of` without `ERMS`, `fill` with `k < 17` without `ERMS`, Intel non-FSRM `l2 >= 1 MiB` interior classes (`fill` with `k + 3 <= l2`, `copy_no` with `k + 4 <= l2`), and Zen 5 3D V-Cache (`l3_log2 >= 26`, `22 <= k <= l3_share_log2`, where microcode switches `rep` to internal NT stores inside L3).
5. All weights across all three models plus EVEX are quantized to signed 16-bit integers (`i16`, fixed-point scale `4096`) and emitted into [`dev/configs.sk`](../dev/configs.sk) (~53 KiB of `.sk` source -> **4.31 KiB of `.rodata`** in the final ELF).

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

## Generalization Proof: Leave-One-Architecture-Out CV (58 CPUs / 31 Archs)

To prove the model is not memorizing our fleet, we hold out **every machine sharing the same `(vendor, family, model)` microarchitecture** from training, refit the entire Tikhonov model from scratch, and evaluate regret against the held-out machine's WLS oracle:

**Overall LOAO-CV across 58 hosts / 31 microarchitectures (131 validated runs, 5-mode `copy_no`, 2-mode `copy_ob`, 2-mode `cmp`, and 4-mode `chr`):**
- **Scalar slots (`<= 512B` + derived):** mean regret **`0.67%`**
- **Large size classes (`k = 9..23`):** mean raw regret **`1.68%`** (`Intel 1.37%`, `AMD 2.30%`), mean legal-only regret **`1.62%`**, mean mode-selection regret **`1.17%`** (`Intel 1.02%`, `AMD 1.48%`), and mean `z > 2` significant regret **`1.24%`**, with **`26`** held-out cells `> 30%` across 5,220 cells. The worst held-out host is `AMD EPYC 9v45 (VM)` (`raw 5.07%`, `mode 4.14%`), the sole virtualized Zen 5 (`ZEN5 + HV`) architecture in the fleet; across all 39 Intel hosts, max mode regret is **`2.21%`** (`Core i9-11900K`) and max raw regret is **`3.08%`** (`Xeon W-2123`).
- **Unknown-vendor fallback (`Generic`):** mean LOAO regret **`2.14%`** across all 58 hosts.

Even 15-year-old Westmere/Sandy Bridge/Ivy Bridge and recent Emerald/Granite Rapids, Arrow Lake, and Zen 4/Zen 5 generalize directly from hardware facts, without a single hardcoded CPU model check.
