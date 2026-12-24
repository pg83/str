# The Harness: Measuring Nanoseconds Without Fooling Yourself

Measuring a 20-nanosecond `strlen` or a 4 MiB `memset` accurately across 58 CPUs (laptops, dual-socket Xeons, hybrid P/E desktops, and cloud VMs) is harder than writing the SIMD loops themselves. Almost every classic microbenchmarking mistake actively **favors the wrong kernel**.

[`dev/lab/bench.c`](../dev/lab/bench.c) and [`dev/lab/objective.py`](../dev/lab/objective.py) were built to systematically close each of those traps.

## Trap 1: Benchmarking on an Idle Machine Lies About L3, `rep movsb`, and NT Stores

On an idle 16-core machine running a single-threaded benchmark:

- Your single thread owns **100% of the shared L3 cache** (32–480 MiB) instead of its realistic per-thread share (~1–4 MiB under load).
- Your thread gets the entire memory controller and ring/mesh bandwidth to itself, making non-temporal (`vmovntdq`) stores look worse than cached stores at 4 MiB and making `rep movsb` look artificially good.
- Your SMT sibling is asleep, giving you double the store buffer, reorder buffer, and L1/L2 capacity.

**How `bench.c` fixes it (`--workers auto --smt 1`):**
Before timing starts, `bench.c` pins the measured thread to one CPU and spawns **background loader threads on all other cores sharing the socket plus the SMT sibling**. The loaders run realistic cache- and memory-pressure loops, putting the measured thread into a genuine multi-tenant L3 and memory-bandwidth regime. Every run logs exact loader health:

```text
PB phase=all cpu=0 measured_ppm=974005 sibling_ppm=926397 loaders_ppm=925938 stolen_ppm=999779
```

- `measured_ppm`: fraction of wall time the measured thread actually held the CPU.
- `sibling_ppm` / `loaders_ppm`: CPU utilization of the SMT sibling and L3 loaders.
- `stolen_ppm`: host scheduling cleanliness (`1 - stolen` on cloud/shared hosts).

Any remote probe with `mean_stolen > 0.30` is automatically rejected before it can enter the fleet. On Vast.ai we exclusively rent `--full-only` (`>= 90%` of host cores) dedicated instances, where `mean_stolen` sits at `0.04–0.09`.

## Trap 2: Store-Buffer Cheating on `memset` / `memcpy`

A naive benchmark timing `memset(dst, c, n)` in a loop measures how fast the core can stuff writes into the store buffer / line-fill buffers, not when the bytes actually become visible in L2/L3/DRAM. On modern Intel and AMD cores, `rep stosb` and non-temporal stores can look 20–40% faster than they really are if nobody ever reads the written buffer back.

**How `bench.c` fixes it:**
After writing to `dst`, the harness performs a **mandatory read-after-write consumption pass** over the destination lines (with a data dependency into an unoptimized sink) and subtracts the exact measured stand/overhead cost (`stand_ns`, the identical loop running a `noop` stub) when computing net ratios for small calls.

## Trap 3: Comparing Against the Wrong Baseline or Stale Binaries

When you collect measurements across 58 heterogeneous machines over weeks, it is dangerously easy to mix runs from slightly different compiler outputs or compare against different glibc versions on different distros.

**How `str` fixes it:**

1. **Pinned glibc 2.43 everywhere:** The probe binary (`.build/lab_probe/bench`) is statically linked against a **single pinned Arch Linux glibc 2.43 sysroot** ([`dev/lab/arch.py`](../dev/lab/arch.py)). Whether the probe runs on a 2010 Phenom II, an Ubuntu 22.04 GHA runner, or a bare-metal Xeon, glibc's own IFUNC startup runs on that CPU and dispatches the exact glibc 2.43 kernel for that silicon.
2. **Machine-code SHA-256 signatures (`dev/lab/sigs.py`):** Every probe binary embeds SHA-256 hashes of the actual emitted x86-64 machine bytes of every kernel, CPUID/dispatch function, and glibc IFUNC target extracted from `libstr.a` and `libc.a` (`K` lines per measured kernel plus aggregate `ours_sig`, `glibc_sig`, `code_sig`), along with `workload_sig`. `dev/rules.py` refuses to train on any file whose per-kernel `K`-line hashes, `glibc_sig`, or `workload_sig` do not match the current build.
3. **Zero-tolerance correctness gate (`--validate`):** Before any timing runs, the probe executes every candidate kernel the host CPU can run across the entire validation suite and compares the full output digest against glibc (`V done bad=0`). Any nonzero `bad` aborts the run.

## Trap 4: False Positives Across 120+ Slots

Testing 5–12 candidate kernels across ~120 slots on 58 machines means **thousands of pairwise comparisons**. A naive `p < 0.05` t-test produces hundreds of bogus "wins" purely from noise and thermal drift.

**How `bench.c` + `objective.py` fix it:**

- **Interleaved A/B trials:** Candidates are paired and interleaved within every run, canceling low-frequency thermal and frequency drift.
- **Adaptive sequential testing:** Every comparison runs in stages (`30 → 46 → 70 → 106 → 120` paired trials), stopping early only when a candidate crosses a **Holm–Bonferroni family-wise error-rate threshold** (`alpha_ppm`), and otherwise spending extra trials on tight races.
- **Overdispersed WLS across repeated runs (`dev/lab/objective.py`):** Independent runs on the same machine (`2–5` runs on 57 of 58 hosts) are pooled in log-time space using weighted least squares with between-run overdispersion (`tau^2`), so run-to-run microarchitectural jitter (address randomization, page coloring, turbo state) widens the standard error honestly instead of being averaged away.
- **Conservative Lower Confidence Bounds (`z = 2.0`):** Both our audit (`max_lcb`, `sum_lcb`) and our `Win / Tie / Loss` counts require a full `2σ` margin before calling a slot faster or slower than glibc.

## The 58-CPU Fleet (`dev/lab/fleet.json`)

To train a dispatch model that generalizes to CPUs it has never seen, we collected **131 validated runs across 58 logical hosts and 31 distinct x86-64 microarchitectures** spanning 15 years of silicon and every measured ISA tier (`sse42`, `avx2`, `avx2_jcc`, `evex`, `evex_jcc`, `evex512`, plus `base` verified in `check_dispatch.py`):

| Era / Family | Representative Fleet CPUs | ISA Bundle |
|---|---|---|
| 2010–2011 Westmere / Sandy Bridge | Intel Xeon E5645, Core i7-2600, Xeon E5-2660 | `sse42` |
| 2012–2016 Ivy Bridge / Haswell / Broadwell | Xeon E5-2650 v2, E5-2667 v2, Core i5-4690K, Pentium G3258, Xeon E5-2673 v3, Core i7-6850K, Xeon E5-2660 v4, E5-2690 v4, E5-2696 v4 | `sse42`, `avx2` |
| 2017–2020 Skylake / Kaby / Coffee / Comet / Cascade | Core i7-6700, i7-7700, i7-8700, i5-10600K, Pentium Gold G6400, Xeon W-2123, W-2223, Gold 6148, Gold 6230 | `sse42`, `avx2`, `avx2_jcc`, `evex_jcc` |
| 2021–2025 Ice / Tiger / Rocket / Alder / Raptor / Arrow / Emerald / Granite | Core i7-11800H, i9-11900K, i5-12400F, **i5-12600K (P+E)**, **i7-14700KF (P+E)**, **Core Ultra 5 225F (P+E)**, **Core Ultra 7 265F (P+E)**, Xeon Gold 6338, Platinum 8352V, Gold 6526Y, Platinum 8573C (`fsrs=0/1`), Xeon 6973P-C, 6975P-C | `avx2`, `evex512` |
| 2018–2025 AMD Zen+ through Zen 5 | Ryzen 5 2600 (Zen+), Ryzen 5 3600 & EPYC 7702 (Zen 2), Ryzen 5 5600X, Ryzen 7 5700G, Ryzen 9 5950X & EPYC 7713 / 7763 (Zen 3), Ryzen 9 7900X, 7800X3D, Threadripper 7960X, EPYC 9654 / 9V74 (Zen 4), Ryzen AI 9 HX 370, Ryzen 7 9700X, 9800X3D, Ryzen 9 9950X, 9950X3D & EPYC 9V45 (Zen 5) | `avx2`, `evex512` |

Every bare-metal hybrid Intel chip (`i5-12600K`, `i7-14700KF`, `Core Ultra 5 225F`, `Core Ultra 7 265F`) is measured **twice as two first-class hosts**: once pinned strictly to P-cores (`ECORE=0`) and once pinned strictly to E-cores (`ECORE=1`), because their optimal kernels diverge drastically on the exact same die.

See [`doc/dispatch-ml.md`](dispatch-ml.md) for how a 4.3 KiB linear model turns these 131 runs into exact runtime dispatch decisions, and [`dev/lab/README.md`](../dev/lab/README.md) for the exact CLI commands to reproduce any benchmark locally or generate the interactive HTML fleet dashboard (`dev/lab/report_html.py`).
