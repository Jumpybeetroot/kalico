# AWD Closed-Loop FOC Architecture Handoff & Review Brief

**Branch:** `feat/awd-equalizer-and-flatness` (branched from `bleeding-edge-v2` @ `33dfa875`)
**Baseline Commits Ready for Review:**
- `d863c96d` — `feat(awd): Add position_equalizer sync mode and slosh damping`
- `deaedb0c` — `feat(shaper): Add C4 snap-limited differential-flatness smoother (smooth_flatness)`
- `3d810936` — `docs(awd): Document position_equalizer mode and smooth_flatness smoother`

---

## 1. Hardware Baseline

- **Controllers:** 2× Isik's Tech Ouroboros (each = 1× STM32H723 + 2× TMC4671 on isolated 8 MHz `spi2`, 48 V supply, onboard brake resistors).
  - Board #1: CoreXY Loop A (`A1` Leader + `A2` Follower)
  - Board #2: CoreXY Loop B (`B1` Leader + `B2` Follower)
- **Motors:** 4× Isik's Tech NEMA 17 50-pole-pair hybrid steppers with 1000 PPR (4000 CPR) ABN encoders (`0.55 N·m` @ 2.5 A rated, `3.5 A` FOC burst, `1.2 Ω`, `1.6 mH`, `82 g·cm²` rotor inertia, `1.272 mA/LSB` current scale).
- **Mechanics:** 300×300 mm Monolith-style AWD CoreXY, 9–10 mm Gates 2GT EPDM (fiberglass) belts, 20T or 24T pulleys.
  - **48 V Voltage Ceiling Note:** On 50-pole-pair `1.6 mH` motors, 20T pulleys hit `47.5 V` (bus saturation) at `800 mm/s @ 3.5 A` due to $\omega_e L i_q = 35.2\text{ V}$ cross-coupling + `27.6 V` back-EMF. **24T pulleys** extend the 3.5 A full-torque ceiling to `960 mm/s` (`201.6 N/loop`).

---

## 2. Control-Loop Topology

```text
[Host: Kalico Planner + trapq]
  ├─ Toolhead XY ──► smooth_flatness (klippy/extras/shaper_defs.py → chelper/integrate.c)
  │                    W_flat = (1 + (2ζ/ω_b)·D + (1/ω_b²)·D²) · W0_sextic,  t_sm = 0.70 / f_b
  └─ Extruder E  ──► [Planned fix: smooth onto pure W0_sextic, not W_flat]
          │
          ▼  (STEP/DIR to Leader only; Follower trapq unlinked via kalico_follower_stepper)
[MCU: STM32H723 — TIM6_DAC_IRQHandler @ 1–2 kHz, 8 MHz spi2 w/ 500 ns split-read pause]
  ├─ Read Leader:   0x68 (PID_POSITION_TARGET), 0x64 (PID_TORQUE_FLUX_TARGET), 0x63 (MODE_MOTION, read 2nd)
  ├─ Read Follower: 0x64 (PID_TORQUE_FLUX_TARGET)
  ├─ Gate:          if valid_mode_ticks >= 2 (two consecutive MODE_MOTION == 3 ticks):
  │    ├─ Equalizer: slow clamped integrator trims delta_p (±0.30 mm) until tau_L == tau_F
  │    ├─ Lead:      first-order half-tick ZOH extrapolation (+0.5·Δleader_target, reset across drops)
  │    ├─ Write Follower 0xE8 = (uint32_t)leader_target + (uint32_t)lead + (uint32_t)pos_offset + (uint32_t)delta_p
  │    └─ Decimated E-stop: |leader_err| > 16384 || |follower_err| > 16384 → try_shutdown()
  └─ [Planned] Symmetric analytical FF → 0x67 (PID_VELOCITY_OFFSET) & 0x65 (PID_TORQUE_FLUX_OFFSET)
          │
          ▼  (25 kHz PWM, MODE_PID_SMPL = 0, Classic Q4.12 MODE_PID_TYPE = 0)
[Silicon: 2× TMC4671 per Loop — Both in Collocated Position Mode (MODE_MOTION = 3)]
  Pos P (I=0) ─► BIQUAD_V (350–400 Hz LPF) ─► [+0x67] ─► Vel P (I=0) ─► BIQUAD_T (static depth-limited notch)
                                                                                 │
                                          [+0x65] ◄──────────────────────────────┘
                                             └─► Torque PI (1.2–1.5 kHz BW, ±3.5 A) ─► SVPWM ─► Motor + Belt
```

---

## 3. Implemented & Verified Scope

1. **Dual-Position + Slow Torque-Equalizer (`src/tmc4671_sync.c`, `klippy/extras/tmc4671_sync.py`):**
   - Keeps both Leader and Follower in collocated Position Mode (`MODE_MOTION = 3`) so both belt ends remain actively damped at 50–300 Hz and SPI/belt faults cannot trigger a torque-mode runaway.
   - `SYNC_START` unlinks Follower trapq, syncs Follower `PID_POSITION_TARGET = PID_POSITION_ACTUAL`, saves/zeroes Follower `PID_POSITION_I` and `PID_VELOCITY_I` (restored on `SYNC_STOP` / disconnect), and latches `pos_offset = wrap_signed_32(follower_actual - leader_target)`.
   - Preserves original `sync_mode: torque_mirror` (default) plus optional Q8.8 differential velocity slosh damper (`slosh_damp_gain` via `0x6A` `PID_VELOCITY_ACTUAL`).
   - Hardened with mode-second gating (`valid_mode_ticks >= 2`), unsigned 32-bit wraparound arithmetic, symmetric `> 16384 || < -16384` E-stop checks (eliminating `INT32_MIN` negation UB), and host/MCU integer clamping.
2. **Differential-Flatness Smoother (`klippy/extras/shaper_defs.py`, `klippy/extras/extruder_smoother.py`):**
   - Registered `smooth_flatness` in `INPUT_SMOOTHERS` and `EXTURDER_SMOOTHERS`.
   - Verified in `test/test_smooth_flatness.py`: exact DC unity gain, exact first/second moments, exact frequency-domain pole-zero cancellation `G(jω_n)·W_flat(jω_n) == W0(jω_n)`, and host-compiled `klippy/chelper/integrate.c` parabola pre-lead.
3. **Host-Compiled C Verification Suite (17/17 tests passing):**
   - `test/test_tmc4671_sync_config.py`: config validation, equalizer convergence & hard clamp, slosh saturation, and `test_c_isr_position_equalizer_mode_gate_and_wraparound` (compiles `TIM6_DAC_IRQHandler` with `CONFIG_MACH_STM32H7` stubs under `-Wall -Wextra -Werror`).
   - `test/test_smooth_flatness.py`: physics + `klippy/chelper/integrate.c` C test.

---

## 4. Engineering Findings Guiding Next PRs

### A. From Deep Research Report 1 (`TMC4671 Biquads & AWD Equalizer`)
1. **Equalizer vs. 1×/rev Pulley Runout (P0 Hardening):**
   - At `1 kHz` + 1-sample SPI delay, `position_equalizer` is belt-slosh stable up to `127–159 Hz` (so `8 Hz` is dynamically stable).
   - **However**, 1×/rev eccentricity on 20T/24T pulleys sweeps `6.25–25.0 Hz` across `300–1000 mm/s`, and `0.05 mm` anti-phase TIR produces `45.7 mA` differential torque ripple (> `40 mA` deadband), causing an `8 Hz` equalizer to chase runout at `38°–72°` lag.
   - **Required hardening:** lower default `equalizer_bandwidth_hz` to **`2.0 Hz`** (`1.5–2.5 Hz`), insert a **2–3 Hz 1st-order LPF upstream of the deadband**, and **freeze integration (hold `delta_p`, never leak to zero)** above velocity/accel thresholds (computable inside `TIM6` from `leader_target` deltas with zero extra SPI reads).
2. **TMC4671 Q3.29 Biquad Notch (`klippy/extras/tmc4671.py` — P1):**
   - `BIQUAD_V` filters velocity *target*, not feedback—only **`BIQUAD_T`** stabilizes the belt loop.
   - Existing `biquad_notch()` is infinite-depth (`-89.8°` phase lag right below $f_0$, unstable when bed resonance shifts `80–160 Hz`). Replace/extend with a **static, depth-limited (`-10` to `-15 dB`), moderate-Q (`1.5–2.5`) pre-warped bilinear notch** (caps lag at `-31.3°` to `-44.3°`).
   - Add the **5-point post-quantization Q3.29 validator** (S32 bounds, integer Jury test, `r_max <= 0.999`, `P(1)` & DC error `<= 0.1%`, `|1/A|_inf <= 10,000`).
   - Call `toolhead.wait_moves()` **before** `_setup_filter()` in `cmd_SET_TMC_BIQUAD_FILTER` (silicon zero-resets biquad states on write).
3. **Current Loop & Software Feedforward (P1):**
   - Baseline 48 V NEMA 17 current loop: `1200–1500 Hz` BW (`PID_TORQUE_P ≈ 2682–3352` Q8.8, Classic `MODE_PID_TYPE = 0`, `PID_TORQUE_FLUX_LIMITS = 2750` for `3.5 A`, `PIDOUT_UQ_UD_LIMITS = 30000–31500`).
   - Abandon Q2.30 hardware feedforward (Datasheet §4.8.3 lacks amplification); inject symmetric analytical velocity/accel FF via `0x67` and `0x65`.

### B. From `smooth_flatness` Numerical Audit & `dderg/serval` Review
1. **`smooth_flatness` caveats:**
   - Exact match (`120 Hz, ζ=0.05, 50k mm/s²`): `0.05 µm` residual vs `7.93 µm` (`smooth_mzv`), ~37% less corner rounding (`48.5 µm` vs `77.5 µm`).
   - **ZV-class frequency sensitivity:** at `-10%` error (`108 Hz`), residual rises to `13.8%` (comparable to `smooth_zv`).
   - **Damping ratio sensitivity:** `klippy/extras/input_shaper.py:320` does not pass `damping_ratio` to smoothers (`smooth_flatness` stays hardcoded at `0.05`); expose `damping_ratio` in config.
   - **High-frequency pass-through & accel ceiling:** `|W_flat(j·2·f_n)| = 0.895` (vs `0.338` for `smooth_mzv`) and `L1 = 1.169` (up to `1.17×` accel on rapid short zig-zags).
2. **Portable ideas from `dderg/serval`:**
   - Tune `smooth_flatness` to **locked-rotor** $f_b$, not coupled servo+belt ringdown peak.
   - Split extruder smoothing onto pure bell $W_0$ (no belt-stretch pre-lead, since the nozzle does not execute the belt-stretch overshoot).
   - **`pin_rotor` recoil cancellation:** 2-state damped belt-deflection oscillator inside `TIM6` injecting phase-led torque into `0x65` to cancel belt recoil on the rotor—shifts plant toward stiffer locked-rotor $f_b$ with zero extra IMU hardware (companion or alternative to Stage 4 `ICM-42688-P`).
   - Mode-space CoreXY FF + AWD `direction_split` (`|w| < 0.5`) for pulling vs pushing belt-span asymmetry.

---

## 5. Reviewer Checklist (What to Scrutinize)

1. **`src/tmc4671_sync.c`:**
   - Verify ISR timing budget at 8 MHz `spi2` (`position_equalizer` does 5 SPI transfers/tick + 2 decimated `0x6B` reads; confirm headroom at 1–2 kHz).
   - Audit `TIM6_DAC_IRQHandler` state transitions (`paused`, `kalico_spi_active`, `valid_mode_ticks`, `pos_offset` wraparound, dual-motor E-stop).
   - Check `command_tmc4671_sync_start` / `stop` atomicity with `TIM6` enable/disable.
2. **`klippy/extras/tmc4671_sync.py`:**
   - Audit `SYNC_START` / `SYNC_STOP` / `handle_disconnect` rollback paths if SPI fails mid-sequence (ensuring `PID_POSITION_I`/`PID_VELOCITY_I`, wrappers, and `follower_stepper` trapq are always restored cleanly).
   - Confirm protocol strings match `src/tmc4671_sync.c` exactly and all integer bounds fit MCU wire types.
3. **`klippy/extras/shaper_defs.py` & `klippy/extras/extruder_smoother.py`:**
   - Confirm `get_flatness_smoother()` polynomial signs match `klippy/chelper/integrate.c` convolution convention (`x_sm(T) = ∫ x(T-u) w(u) du`) and `t_offs` shift in `kin_shaper.c`.
   - Review whether `EXTURDER_SMOOTHERS["smooth_flatness"]` should be decoupled to pure $W_0$ in the next PR.
4. **Next-PR Sequencing:**
   - ~~P0: Equalizer hardening (`2.0 Hz`, pre-deadband LPF, velocity/accel freeze)~~ — **Implemented** with per-knob toggles & `SYNC_TUNE_<NAME>` presets (`baseline`, `hardened`, `mirror_only`, `config`).
   - ~~P1: `tmc4671.py` depth-limited `BIQUAD_T` notch + 5-point Q3.29 validator + `wait_moves()`~~ — **Implemented** in `tmc4671_biquad.py` & `tmc4671.py` (with `DEPTH_DB` & `biquad_strict_validation`).
   - ~~P1: `smooth_flatness` `damping_ratio` exposure + pure-$W_0$ extruder split~~ — **Implemented** (`input_shaper.py` forwards `damping_ratio`, `extruder_smoother.py` returns pure sextic $W_0$ via `get_flatness_bell_smoother()`).
   - P1 (next): LPV 3×3 workspace map for `smooth_flatness` (pending Deep Research Report 2).
   - P2: Symmetric `0x67`/`0x65` software FF + `pin_rotor` vs Stage 4 `ICM-42688-P` active damping (pending Report 2).
