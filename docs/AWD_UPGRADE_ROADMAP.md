# Hardware-Agnostic AWD CoreXY Software Upgrade Roadmap

A staged guide for upgrading any All-Wheel Drive (AWD) CoreXY 3D printer (e.g., an AWD Voron) using the motion-control, servo-tuning, and synchronization features developed on this branch—regardless of which specific controller board, servo drive, or motor hardware you run.

Each stage lists **what the software feature does**, **what hardware capabilities it requires**, and the **mechanical/dynamic prerequisites you must meet before enabling it**.

---

## At-a-Glance Upgrade Matrix

| Stage | Software Feature | Hardware Capability Needed | Biggest Mechanical / Dynamic Prerequisite |
|---|---|---|---|
| **0** | Baseline & 3×3 map | Any printer + accelerometer | Stiff frame, squared gantry, matched belt tension, low-runout pulleys |
| **1** | Differential-flatness smoothing (`smooth_flatness` / `smooth_flatness_zvd`) + quality-box & curve-JD planning | Any printer (open-loop or closed-loop) | **Single sharp resonance peak**, measured damping $\zeta$, ~15–20% accel headroom |
| **2** | Workspace-scheduled smoothing (LPV 3×3 bed map — optional) | Any printer (open-loop or closed-loop) | Only needed if wanting `0.70/f_b` sharpness over `smooth_flatness_zvd` across >10% shift |
| **3** | Closed-loop servo stiffening (in-loop notch + FF) | Closed-loop drives (FOC steppers / BLDC / AC servos) | Validated shallow static notch (idle writes only) + `I = 0` outer loops |
| **4** | Real-time AWD torque equalization (`position_equalizer`) | Paired closed-loop drives + ≥1 kHz cyclic link | Anti-runout filtering/freeze + valid-mode gate + dual-motor E-stop |
| **5** | Active vibration & recoil damping (`5A` / `5B`) | Closed-loop drives w/ cyclic torque offset (+ fast IMU bus for `5B`) | Stages 0–4 dialed + strict latency/phase margin & hard torque clamps |

---

## Stage 0 — Mechanical & Measurement Baseline *(Every Printer)*

> **Goal:** Establish a clean, predictable mechanical plant before layering advanced control software. Software can cancel a clean belt spring, **not** a sloppy frame, loose bolts, or wobbling pulleys.

### What You Do
- Square the frame and gantry, eliminate linear-rail and toolhead-mount play, and equalize belt tensions across all AWD belt spans.
- Verify pulley concentricity (avoid cheap grub-screw pulleys with excessive runout).
- Run a **3×3 bed-grid accelerometer resonance sweep** and print a **baseline ringing tower** with a standard shaper (e.g., `mzv` / `smooth_mzv`).

### Requirements to Unlock Stage 1
- Frame, gantry, and toolhead mount are mechanically rigid (no loose joints or flexing brackets).
- Belt tensions are matched across paired loops with clean tracking (no flange rubbing).
- Saved 3×3 frequency plots showing your primary resonance frequency, damping ratio, and how much the peak shifts between center and corners.

---

## Stage 1 — Differential-Flatness Input Smoothing (`smooth_flatness`) *(Open-Loop or Closed-Loop)*

> **Goal:** Instead of blurring corners with a heavy low-pass shaper (`mzv` / `ei`), the planner computes how much the belts stretch under acceleration and pre-leads the motors by that exact amount—yielding **~35–40% less corner rounding** for the same ringing suppression.

### What You Enable
- Switch from a conventional input shaper to **`smooth_flatness`** ($t_{\text{sm}} = 0.70/f_b$, sharpest corners) or **`smooth_flatness_zvd`** ($t_{\text{sm}} = 1.18/f_b$, degree-10 double-zero $L(D)^2 w_0$ that holds PRV `< 3%` across `±12.3%` of belt frequency, well beyond the about `±2–5.5%` a belt-length model gives across a bed), tuned to your measured **locked-rotor** belt frequency $f_b$ and real damping ratio $\zeta$.
- Smooth the extruder against the exact physical nozzle kernel ($W_0$ for `smooth_flatness`; $L(D) w_{0,10}$ for `smooth_flatness_zvd`) rather than the motor-side belt-stretch pre-lead.

### Requirements to Use Stage 1
- **Stiff frame & a single sharp resonance peak:** Your accelerometer sweep must show one clean, dominant belt resonance peak with weak secondary modes—especially around `1.5–2.5×` the main frequency. Because flatness shaping attenuates high frequencies less aggressively than `smooth_mzv`, a noisy multi-peak frame lets secondary structural modes pass straight through.
- **Measured damping ratio ($\zeta$):** Do not leave damping as an unverified guess; mismatching $\zeta$ noticeably degrades cancellation even at the exact right frequency.
- **Bed frequency uniformity:** `smooth_flatness` works best within ~±5–7% corner-to-center. If your 300×300 mm bed shifts **±10–15%** corner-to-center (typical even on AWD CoreXY), start directly with **`smooth_flatness_zvd`**—it absorbs the full bed shift in a single static kernel.
- **~15–20% torque/acceleration headroom:** Rapid tight zig-zags can briefly demand up to `~1.17×` (`smooth_flatness`) or `~1.13×` (`smooth_flatness_zvd`) commanded acceleration. Easy on closed-loop servos with burst headroom; on open-loop steppers, keep sufficient margin below skip limits.

---

## Stage 2 — Workspace-Scheduled Smoothing (LPV 3×3 Bed Map) *(Optional — Open-Loop or Closed-Loop)*

> **Goal:** Only if `smooth_flatness_zvd` (`1.18/f_b`) softens corners more than you want on a bed with >10% spatial shift, smoothly blend a fixed 3–4 kernel bank of `smooth_flatness` (`0.70/f_b`) across `(x, y)` using $C^2$ quintic smoothstep interpolation (never discrete per-move switching, which excites 80–160 Hz belt resonance).

### What You Enable
- Feed your measured 3×3 bed resonance map into a $C^2$-continuous convex-blended bank of fixed smoothers evaluated on unshaped `(x, y)` coordinates.

### Requirements to Use Stage 2
- Every point in your 3×3 sweep exhibits a **clean, repeatable primary peak** that shifts smoothly in frequency with `(x, y)` (not chaotic frame/gantry modes appearing and disappearing).
- **Worth enabling only when** you already tested `smooth_flatness_zvd` and specifically need the shorter `0.70/f_b` window in both center and corners.

---

## Stage 3 — Closed-Loop Servo Stiffening (In-Loop Notch + Zero-Lag Feedforward) *(Requires Closed-Loop Drives)*

> **Goal:** Make the motors act as stiff, zero-lag anchors at belt frequencies—raising and sharpening the mechanical resonance so Stages 1 and 2 perform even better.

### What You Enable
1. **Static, depth-limited in-loop notch filter:** Place a shallow notch (`-10` to `-12 dB`, moderate `Q ≈ 1.5–2.0`) **inside the closed velocity/torque feedback loop** centered on the dominant belt peak.
   - *Never* use an infinite-depth notch on a position-varying CoreXY belt—an infinite notch injects `-90°` phase lag immediately below the notch and can destabilize shifted bed modes.
2. **Zero (or minimal) outer integrators:** Set position and velocity integrators (`I = 0`) on paired AWD axes so two closed-loop motors on the same belt do not wind up against each other.
3. **Symmetric or span-weighted velocity & acceleration feedforward + velocity-scheduled field weakening:** Inject analytical velocity and acceleration feedforward into paired drives (`0x67`/`0x65`), using dual-table (`ft[0]`/`ft[1]`) playback in `position_equalizer` mode when `awd_span_weighting` or per-motor cogging LUTs are enabled, and optionally pack negative $i_d$ field weakening into `0x65[15:0]` above high-speed knees to lift the 48 V bus ceiling under vector burst-current limits.

### Requirements to Use Stage 3
- **Closed-loop motor drives with encoders** (FOC steppers, BLDC servos, or industrial servos) exposing an in-loop torque/velocity filter and feedforward offset inputs.
- **Post-quantization filter validation & idle-only updates:** Fixed-point biquad coefficients must pass stability, pole-radius, DC-gain, and internal-gain checks before being written, and coefficients must only be updated while motion is idle (never live mid-move if the drive resets filter state on writes).
- **Sufficient bus voltage & torque margin** at top print speed (accounting for back-EMF plus inductive cross-coupling voltage on high-pole-count motors) so drives do not saturate and lose tracking symmetry.

---

## Stage 4 — Real-Time AWD Torque Equalization (`position_equalizer`) *(Requires Paired Closed-Loop Drives + Fast Cyclic Link)*

> **Goal:** Eliminate steady-state motor fighting and wasted heat between paired AWD motors while keeping **both** ends of every belt actively damped and safe.

### What You Enable
- Keep both Leader and Follower motors in collocated **Position Mode** (preventing belt-snap torque-mode runaways and maintaining symmetric damping at both belt ends).
- Run a deterministic real-time controller (≥1 kHz MCU/fieldbus cyclic loop) that mirrors the Leader's live target position + latched startup offset to the Follower, while a **slow (~1.5–2.5 Hz) clamped torque equalizer** trims the Follower's target (e.g., `±0.30 mm` hard cap) until both motors share DC torque 50/50 (`0.00 A` fighting).

### Requirements to Use Stage 4
- **Deterministic real-time link (≥1 kHz)** between each motor pair (local MCU bus, CAN-FD, or EtherCAT—not high-jitter host OS polling) able to read live motor torque targets and write Follower position targets.
- **Jump-free engagement & safety interlocks:**
  - Unlink host step pulses to the Follower before arming, sync target to actual position, and latch the exact starting offset.
  - Gate target mirroring behind a valid-mode check (hold position if the Leader leaves Position Mode).
  - Run dual-motor following-error E-stops using wrap-safe modular arithmetic.
- **Anti-runout hardening:**
  - Keep equalizer bandwidth low (`~1.5–2.5 Hz`) and place a low-pass filter upstream of the torque deadband so 1×/rev pulley runout does not rectify into drift.
  - **Freeze integration (hold current trim; never add an unconditional leak-to-zero)** above velocity and acceleration thresholds so the equalizer cancels true DC mismatch without chasing pulley eccentricity or corner belt stretch.

---

## Stage 5 — Active Vibration & Recoil Damping *(Advanced Closed-Loop Only)*

> **Goal:** Actively inject real-time counter-torques into the motors to suppress belt recoil or toolhead ringing—an optional final step only after Stages 0–4 are completely dialed.

### Two Paths
- **Option 5A — Software-Only Rotor Recoil Cancellation (No Extra Sensors):** Run a lightweight 2-state belt-deflection oscillator inside the cyclic servo loop and inject phase-led reaction torque to cancel belt pull-back on the rotors, effectively stiffening the machine up toward its true locked-rotor frequency.
- **Option 5B — Live Toolhead IMU Active Damping (Extra Sensor + Fast Bus):** Stream live toolhead accelerometer samples straight into the real-time motor controller(s) (bypassing the host OS) to actively damp toolhead oscillation via torque offsets.

### Requirements to Use Stage 5
- **Stages 0–4 already rock-solid and repeatable:** Never use active damping to mask a loose gantry, noisy encoder, or poorly tuned servo loops.
- **Direct real-time torque-offset injection** at ≥1–2 kHz with hard torque-clamp ceilings.
- **For Option 5A:** Accurately identified locked-rotor belt frequency, damping ratio, and calibrated loop phase-lead.
- **For Option 5B:** Verified ultra-low deterministic end-to-end latency from toolhead accelerometer → motor torque (**`< 0.78 ms` total for ≥45° phase margin at 160 Hz**, which requires a **4 kHz** loop over dedicated CAN-FD 5 Mbps or RS-485 3–5 Mbps; 1 kHz is strictly unstable at 160 Hz) plus hard `±15–20%` torque clamps, 2-frame CRC watchdog decay, 15–25 Hz HPF, `±16 g` clip guard, and >200 Hz spillover auto-disarm. **Defer Option 5B unless post-Stage-4 prints still show >0.5 m/s² external disturbance ringing.**

---

## Completed Software Workstreams & Hardware Bring-Up Backlog

All software motion-planning and closed-loop control workstreams are complete and SIL-verified:
- **Workstreams 1–3:** Curvature-aware junction planning (`curve_junction_deviation`), CoreXY `accel_envelope: box`, sagitta-bounded arcs (`arc_tolerance`), zero-stop $C^2$ quintic input-smoother crossfading (`blend_time`), lagged-hotend MPC `filament_lookahead_time`, and Arachne width-change & volumetric flow caps (`max_extrude_flow`).
- **Workstream 4A:** Dual-table `ft[0]`/`ft[1]` playback in `position_equalizer` + zero-extra-SPI velocity-scheduled negative $i_d$ field weakening in `0x65[15:0]` under vector burst-current clamping.
- **Workstream 4B:** Opt-in blended retraction/unretraction (`retract_blend_dist`, `unretract_blend_dist`) and sloped `ramp` / bed-bounds-safe tangent `spiral` Z-hop in `klippy/extras/firmware_retraction.py` (with `extruder.py` unretract-blend guard so strict 0.4 mm nozzle `max_extrude_cross_section` / `max_extrude_flow` checks remain intact; PrintSim 25 kHz SIL confirmed `-11.8%` elapsed time on multi-island seam jobs with zero stationary seam dwell).
- **Workstream 4C (Benchmarked — No-Go for `kin_shaper.c`):** Added reproducible `--kv-bench` suite in `scripts/sim_awd_corexy.py`. Across all 8 fine-detail paths at `±5%` spread, a position-side 1-pole Kelvin–Voigt inverse yielded **0.00× usable-accel gain** at typical belt damping (`ζ = 0.05–0.08`) and **regressed single-mode usable accel by 15–21%** at high damping (`ζ = 0.18`, `1.75–1.88×` vs `2.12–2.38×`), so `kin_shaper.c` intentionally retains its finite-support polynomial inverse (see `docs/AWD_SIMULATION_AND_SMOOTHER_NOTES.md`).
- **Workstream 4D:** Asymmetric accel-vs-braking limits (`decel_accel_ratio`, `max_decel`, per-feature `<feature>_decel_accel_ratio`) backed by `trapq_append_asymmetric` + conservative motor-speed-scaled piecewise velocity-tapered acceleration (`accel_taper_*`) across `toolhead.py`, kinematics, `extruder.py`, `manual_stepper.py`, and `[feature_accel]`.
- **Track 5A (Benchmarked — GO & Ported):** Opt-in post-shaper corner deviation planning (`shaped_corner_deviation`, `shaped_corner_min_accel_ratio`, `shaped_corner_motor_accel_ratio`) in `toolhead.py`, `input_shaper.py`, `shaper_defs.py`, and `[feature_accel]`, plus reproducible `--shaped-corner-bench` in `scripts/sim_awd_corexy.py`. Sizes planar XY junctions (and optional local corner accel/decel + continuous-curvature circle shrinkage $0.5 \mu_2 v^2 / R$) directly against active X/Y motor-side `CornerMoments` (`< 0.5 µm` parity with real compiled C `kin_shaper.c`), beating Kalico's prior Pareto frontier across coupled 25 kHz FOC (`-2.9%` to `-5.1%` time with `-7.5%` to `-30.7%` lower worst-case error) and open-loop stepper plants (`-12.3%` AWD error; `-55%` low-freq 2WD circle shrinkage) with zero missed steps and zero ringing inflation (`0.0` default = stock-identical).
- **Track 5C (Benchmarked — Split Verdict: Half 1 GO & Ported, Half 2 NO-GO):** Added reproducible `--track5c-bench` suite in `scripts/sim_awd_corexy.py`.
  - **Half 1 — Post-shaper G2/G3 Arc/Circle Pre-Expansion (GO & Ported):** Opt-in `shaper_pre_expand` (+ `SET_ARC_PRE_EXPAND`) in `klippy/extras/gcode_arcs.py` backed by `InputShaper.get_radial_shrinkage_coeffs()` in `klippy/extras/input_shaper.py`. Expands planar XY arc radii per axis by the exact net physical toolhead shrinkage $k_{\text{th}} v_{\text{eff}}^2 / R$ where $k_{\text{th}} = \max(0, \frac{1}{2}\mu_2 - (1 - 2\zeta^2)/\omega_n^2)$ (avoiding naive motor-only overshoot), with a smooth $C^1$ cosine endpoint ramp and exact nominal extrusion (`E`) conservation. Cuts small-hole (`R = 1.5–5.0 mm`) radial error by `35%–57%` across `smooth_flatness` and `smooth_mzv` (`±5%` spread) at `~2×` the speed of slowdown-only (`False` default = stock-identical).
  - **Half 2 — 2D A/B Belt-Space Shaping (NO-GO):** On real CoreXY plants (`m_y >> m_x`), physical eigenmodes are Cartesian X/Y (`0°` at center; `3.9°–15.7°` even at `±15%` $k_A/k_B$ corner, far from `45°` A/B). Every Belt A/B shaping variant regressed worst-case path error `1.6×–8.4×` vs. Cartesian X/Y across AWD Trident (`222/125 Hz`), AWD Ouroboros (`181/115 Hz`), and 2WD Voron (`56/39 Hz`); `kin_shaper.c` stays Cartesian X/Y.
- **Extruder Nonlinear `power_law` PA & Dynamic Melt-Chamber Flow Cap:** Added $C^1$-smooth regularized shear-thinning pressure advance (`pressure_advance_model: power_law` in `klippy/chelper/kin_extruder.c` + `klippy/kinematics/extruder.py`) and dynamic melt-zone reservoir flow limiting (`melt_zone_steady_flow`, `melt_zone_peak_flow`, `melt_zone_capacity_mm3`) coupled to `ControlMPC.get_thermal_margin()` in `klippy/extras/control_mpc.py`.
- **Chamber-Temperature Belt-Frequency Compensation (`f_b(T_chamber)`):** Added live chamber-temperature belt-frequency scaling (`chamber_sensor`, `reference_temp`, `freq_temp_coeff_x/y`, `max_temp_shift_pct`, `min_update_delta_c`, `BELT_FREQUENCY_MAP UPDATE_TEMP=1`) in `klippy/extras/belt_frequency_map.py` and two-point cold/hot calibration (`BELT_TEMP_CALIBRATE`) in `klippy/extras/belt_frequency_check.py`.
- **Guided Dual-Ouroboros Commissioning (`[awd_commission]`):** Added `klippy/extras/awd_commission.py` (`AWD_COMMISSION_CHECK/COGGING/FIT/REPORT`) and offline `scripts/awd_commission_fit.py` (with 5-minute verification print coupon generator `--coupon`); see [`docs/AWD_COMMISSIONING.md`](AWD_COMMISSIONING.md).
- **Semantic G-code Post-Processor:** Added stdlib-only `scripts/kalico_gcode_postprocess.py` bridging OrcaSlicer/Bambu/PrusaSlicer/Cura `;TYPE:` comments to `SET_PRINT_FEATURE` / `SET_VELOCITY_LIMIT`, exact-`E` `G2`/`G3` arc fitting for Track 5C, and CPAP overhang/bridge `M106` pre-spool lookahead; see [`docs/KALICO_POSTPROCESSOR.md`](KALICO_POSTPROCESSOR.md).

### Pre-Production Hardware Bring-Up & Verification Backlog
1. **Ouroboros STM32H723 Flash & Real-Bus Verification:**
   - Cross-compile `klipper.bin` with `arm-none-eabi-gcc` (`CONFIG_MACH_STM32H723=y`) and confirm real `DUMP_SYNC` ISR duration (`max_isr_us`) on hardware at `1000/500 Hz` and `2000/1000 Hz` with dual-table `ff_source: host_table` + field weakening enabled.
   - Run thermal soak and high-speed (`800–1200 mm/s`) bus-voltage / ADC-clipping bench sweeps for `ff_field_weakening_*` on 20T and 24T pulleys before making field weakening non-zero in any default profile.
2. **Physical 3×3 Bed Resonance & Belt-Stretch Mapping:**
   - Measure actual 3×3 locked-rotor frequency shift and `BELT_STRETCH_CALIBRATE` scaling on the physical 300×300 mm AWD frame to validate the `±5%` spread assumption and tune `[belt_frequency_map]` + `awd_span_weighting` on hardware.
3. **Host-to-MCU PrintSim SIL Maintenance:**
   - Keep PrintSim's `klippy_batch.py`, `stm32_build_check.py`, and `tmc_wire_replay.py` synchronized whenever new MCU commands or `struct tmc4671_sync_s` fields are added, and commit PrintSim SIL suite updates independently in the `printsim` repo once its separate `fea/` damping work is finalized.
