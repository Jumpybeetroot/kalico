# AWD Simulation, Feedforward & Smoother Reference Notes

Detailed findings from `scripts/sim_awd_corexy.py`, measurement tools, and multi-mode smoother analyses. Extracted from `AGENTS.md` so the core hardware/firmware invariants stay compact while preserving every quantitative finding here.

---

## 1. Simulator Suites (`scripts/sim_awd_corexy.py`)

- **Base 25 kHz coupled 3-DOF/4-motor 2D AWD CoreXY physics + compiled C (`integrate.c` + `tmc4671_sync.c`)** A/B & fault-injection simulator.
- `--damping`: 1D belt-mode ringdown, observer damping-injection, and rotor recoil-cancellation study.
- `--machines`: compares machines read from PrintSim specs (2WD/AWD, open-loop stepper/FOC, single-motor feedforward) by usable accel at a corner-error limit.
- `--stretch`: runs the same machines with the `smooth_flatness` form at shorter smoothing windows, swept over belt-frequency error, with firmware feedforward and simulator-only exact two-mass feedforward.
- `--feedforward`: decomposes feedforward (tick rate, past targets vs one tick ahead, one-mass vs two-mass) and plays a simulated host table through the firmware's real table queue.
- `--chain`: runs the whole chain (position-varying belt frequency, mapped smoother, map-following feedforward) against the calibrator's toolhead-side recommendation.
- `--paths`: runs whole 2D fine-detail paths (short segments, zigzag, staircase, notch, small circle) planned identically to `klippy/toolhead.py`, through the kernel and one belt mode with an ideal motor, against the same recommendation.
- `--second-mode SHARE`: adds a second mode behind the belt (default 1.4× its frequency) and a kernel with a zero pair on each mode.

---

## 2. Belt-Mode Damping, Corner Error & Feedforward Findings (Simulator Only, Not Hardware-Verified)

- **Belt-mode damping (`--damping`, 1D):** The `BIQUAD_T` notch roughly halves belt-mode damping (zeta ~0.13 → ~0.07) and lowers the ringing mode ~7%, placing the coupled mode ~11% below the locked-rotor frequency the smoothers target. A torque offset proportional to estimated belt-deflection *rate* removes damping at 1, 2, and 4 kHz and must not be implemented. A torque offset proportional to estimated belt *force deviation from plan* roughly doubles damping at 2–4 kHz but barely changes post-move error. The suite's `ring` metric is mostly servo settling, not belt ringing.
- **Corner error cancellation (`--machines`, ideal-motor check):** Kernel rounding makes the toolhead fall short of a corner; belt stretch throws it long. A conventional smoother keeps the stretch, so the two partly cancel; an inverse-model smoother removes it and keeps its full rounding. With a well-tracking motor `smooth_mzv` misses a reversal by less than `smooth_flatness_zvd`, which in turn rings about a quarter as much across the bed. Simulator smoother rankings by corner error flip with assumed FOC position-loop bandwidth (`--pos-bw`: `smooth_flatness_zvd` wins at 25 Hz, `smooth_mzv` at 100 Hz) — never quote a ranking without naming the bandwidth, and treat "pre-lead raises usable acceleration" as unproven.
- **Short-window stretch compensation (`--stretch`):** With `K × acceleration` pre-lead present, the smoothing window need not be a full belt period long; shortening it removes most corner rounding. Residual ringing is ~`2 × belt-frequency error × stretch` regardless of window, so gain depends on how well local belt frequency is known (several× `smooth_mzv`'s usable accel at a few percent error; ~1.2–1.9× with one global frequency). With the in-ISR firmware feedforward (1 kHz past-position differences, one-mass model), compensating kernels perform worse than `smooth_mzv`; the gain appears only with open-loop steppers or exact two-mass feedforward. Never claim an accel gain from a shorter window on FOC without naming the feedforward used.
- **Feedforward lag & two-mass model (`--feedforward`):** The 1 kHz tick is not the limit. The in-ISR step differences past position targets (velocity ½ tick old, accel 1 full tick old, held 1 tick) and sends one-mass torque. Taking velocity and acceleration one tick ahead and sending rotor inertia torque plus planned two-mass belt force cuts follow error from ~250 µm to ~20 µm at 50,000 mm/s² (within ~10–20% of exact feedforward). Neither improvement helps much alone. A lagging feedforward throws the toolhead long and can flatter the corner metric — judge feedforward by **motor follow error**, not corner error.

---

## 3. Bed Spread, Whole-Chain, Fine-Detail & Second-Mode Findings (Simulator Only)

- **Bed spread (PrintSim belt-branch model; no measured bed map exists):** Belt stiffness is lowest at bed center and up to 25% stiffer near corners on a 300 mm AWD (10% on 2WD), accounting for ~2/3 of axis compliance. Resulting axis frequency variation: ~±3.5% on AWD with open-loop steppers, ~±4.4% with held rotor (FOC), ~±5.5% belt-only, and ~±2% on 2WD. Defaults (`shaper_defs.DEFAULT_INVERSE_MODEL_FREQ_SPREAD`, `usable_accel.DEFAULT_BED_SPREAD`, simulator `SIM_BED_SPREAD` / `--freq-spread`) are all **±5%** (keep equal; 1D/2D/`--damping` benchmarks still use fixed ±12.3% corners). Always state the bed spread when quoting usable acceleration: a narrower bed raises the unmapped baseline and reduces marginal map gain because it helps the anchor too.
- **Whole-chain check (`--chain`):**
  - ±5% bed (Y axis, 2WD & AWD, FOC host table & steppers): holds predicted gain or slightly better vs `smooth_mzv` at stock accel — **1.4–1.6×** unmapped, **1.7–1.9×** with ±3% map, **2.0–2.2×** at ±2%.
  - ±12.3% bed: holds 75–100% of predicted gain — **1.15–1.3×** unmapped, **~1.7×** at ±5%, **1.9–2.6×** at ±3%, **2.3–2.7×** at ±2%.
  - Quote the simulated figure (not the calibrator estimate) as expectation; post-move ring depends on acceleration phase vs belt period, so compare worst cases across several corner speeds and bed positions, never single runs.
- **Fine detail (`--paths`, ideal motor):** Short segments repeat at rates approaching the belt frequency, where kernels must attenuate motion in proportion to tolerated frequency error.
  - ±5% bed (Y, 150–500 mm/s): **~1.25×** unmapped, **1.4–1.6×** at ±3% map, **1.9–2.0×** at ±2%.
  - ±12.3% bed: **< 1×** unmapped (worse than anchor on fine detail), **1.4–1.5×** at ±5%, **2.1×** at ±3%, **2.5–3.0×** at ±2%; on a ±3% bed: **1.4–1.5×** unmapped.
  - Always quote the smaller of `--chain` and `--paths` (±5% bed: ~1.25× / 1.4–1.6× / 1.9–2.0×), and never judge a kernel on corners/reversals alone. (An out-of-repo per-machine kernel optimization got 2.2–2.9× on corners unmapped on a ±3% bed via 1.5–2 period windows, but zero gain over `smooth_flatness` on the 0.5 mm staircase.) Keep `path_plan_moves()` identical to `klippy/toolhead.py` (`calc_junction`, look-ahead `flush`, `minimum_cruise_ratio`).
- **Second mode near 1.4× belt frequency (`--paths --second-mode SHARE`, ideal motor):**
  - Stiff-machine graphs commonly show a second peak (community data: 114 & ~158 Hz; 87.8 & 125.5 Hz; 92 & 127 Hz), typically toolhead-on-mount rocking.
  - Modeled as `G1(s) · ((1 − share) + share · G2(s))`: 15% share barely changes fine-detail figures; 30% leaves ~1.1–1.4× on a ±5% bed (1.5–1.9× on ±12.3%) with little room for a tighter map; 50% leaves ≤1.1×. The `smooth_mzv` anchor actually improves with a second mode (extra stretch cancels rounding), so never quote a one-mode gain for a machine with a visible second peak.
  - `L1(D)·L2(D)` (`get_flatness_dual_smoother`, `smooth_flatness_ei`) cancels both resonances but leaves `1 + (1 − share)·(L2(D) − 1)` at the toolhead (an over-lead by the second mode's full stretch): holds only 0.6–0.9× (0.6–1.1× on ±12.3%) and is not a fix for a partial-share mode. Share is a hardware property (toolhead mount stiffness & balance).
- **Reading second-mode share from a resonance PSD (`ring_analysis.second_mode_share`, `scripts/analyze_awd_resonances.py`; simulated sweeps only):**
  - Sweep PSD scales as `f² × |response|²` (`accel_per_hz × f`, constant sweep rate). `SHAPER_CALIBRATE` / `calibrate_shaper.py` divide by `f` (`normalize_to_frequencies`, `psd_power=1`); `TEST_RESONANCES OUTPUT=resonances` does not (`psd_power=2`) — never mix them.
  - At `zeta = 0.05`, a second peak 10% (`psd_power=1`) or 14% (`psd_power=2`) as tall as the main peak corresponds to a **30% share**; shares `< ~0.17` show no separate peak (`< ~0.5` at `zeta = 0.08`) — never read a small or absent second peak as a small share.
  - Peak height scales with `(zeta1 / zeta2)²`, so fit the second peak's damping near the peak top only (wider bands run to bounds on real files). Share scales with distance from the rocking axis, so accelerometer readings differ from nozzle share unless mounted at nozzle height or corrected with `--accel-arm` / `--nozzle-arm`.
- **Calibrator scoring detail (`shaper_calibrate.py`):** Smoothing / `max_accel` are scored on the **motor-side** kernel for every shaper: the toolhead-side second moment equals motor-side minus `2/ω_b²` for both conventional and inverse-model kernels, so scoring only inverse-model smoothers toolhead-side biases them by that exact term (ideal-motor check: ~44 µm reversal miss for `smooth_mzv` vs ~96 µm for `smooth_flatness_zvd` at 25,000 mm/s², 100 Hz, worst over 150–450 mm/s corners).
