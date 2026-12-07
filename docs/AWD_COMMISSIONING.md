# Guided Dual-Ouroboros AWD Commissioning Suite (`[awd_commission]`)

Safe, repeatable, end-to-end commissioning for Dual-Ouroboros STM32H723 + TMC4671 AWD CoreXY printers on Kalico.

The suite consists of two synchronized tools sharing the exact same pure-Python fitters:

1. **Host Extra (`[awd_commission]` — `klippy/extras/awd_commission.py`):** Four staged G-code commands (`AWD_COMMISSION_CHECK` → `AWD_COMMISSION_COGGING` → `AWD_COMMISSION_FIT` → `AWD_COMMISSION_REPORT`) that verify hardware readiness, fit friction/cogging/dynamics, synthesize a validated `BIQUAD_T` notch, recommend the optimal differential-flatness smoother, and emit a ready-to-paste `awd_calibrated.cfg`.
2. **Offline CLI & Verification Coupon Generator (`scripts/awd_commission_fit.py`):** Runs the identical fitters on saved CSV/JSON logs and generates a **5-minute verification print coupon** (`--coupon`).

> **Safety Philosophy:** `[awd_commission]` never mutates TMC4671 registers directly during checks or fitting, strictly enforces the **3.5 A vector stator burst-current invariant** and **5-point Q3.29 biquad stability check**, and writes calibrated settings to a separate `awd_calibrated.cfg` so you can review them first and roll back to stock anytime with `AWD_STAGE_0_BASELINE`.

---

## Prerequisites

Complete Gates 0–2 of [AWD_BRINGUP_CHECKLIST.md](AWD_BRINGUP_CHECKLIST.md) first:

1. Both Ouroboros boards (`ouroboros_a` Loop A `stepper_x`/`stepper_x1`, `ouroboros_b` Loop B `stepper_y`/`stepper_y1`) flashed and booting cleanly to `Ready`.
2. Individual FOC encoder alignment (`ABN_DECODER_PHI_E_PHI_M_OFFSET`) verified with belts loose, and matching motor direction confirmed on each loop.
3. `SPI_TEST_AWD_A_LOOP COUNT=5000` and `SPI_TEST_AWD_B_LOOP COUNT=5000` passing with strictly `0 errors`.
4. Add `[awd_commission]` alongside your existing `[tmc4671_sync]`, `[tmc4671_iq_logger]`, and `[belt_ring_test]` sections in `printer.cfg`:

```ini
[awd_commission]
# Optional: leave blank to auto-discover all [tmc4671_sync] objects
#sync_objects: tmc4671_sync awd_a_loop, tmc4671_sync awd_b_loop
output_dir: /tmp
output_cfg_name: awd_calibrated.cfg
rotation_distance: 40.0        # 40 for 20T pulley, 48 for 24T pulley
kt_nm_per_a: 0.1556            # 0.220 Nm/Arms -> 0.1556 Nm/Apeak
run_current: 2.5               # Rated RMS (A)
motor_burst_current_ma: 3500.0 # Hard ceiling: <= 3500 mA
current_scale_ma_lsb: 1.272
motors_per_belt: 2
mass_x_kg: 0.204
mass_y_kg: 0.717
rotor_inertia_kg_m2: 0.0000082 # 82 g*cm^2 = 8.2e-6 kg*m^2
kinematics: corexy
notch_q: 2.0                   # Safe range: 1.5 - 2.5
notch_depth_db: -12.0          # Safe range: -15.0 to -10.0 dB
pwm_freq_hz: 25000.0           # Keep 25 kHz for Q3.29 biquad headroom
```

---

## Staged Host Commissioning Workflow

Run each stage in order. Do not advance past a `FAIL` item until resolved.

### Stage 1 — Hardware Readiness & ISR Headroom (`AWD_COMMISSION_CHECK`)

Engage Stage 2 equalizer (`AWD_STAGE_2_EQUALIZER`), then run:

```gcode
AWD_COMMISSION_CHECK
# Optional bench-only flag when running without live TMC chips:
# AWD_COMMISSION_CHECK CHIP_CHECK=0
```

What is verified for every `[tmc4671_sync]` loop:

| Check | Pass Criterion | Warn / Fail Condition |
| :--- | :--- | :--- |
| `drivers_bound` | Leader & Follower bound | `FAIL` if either driver is missing |
| `chip_identity` | Both drivers read `CHIPINFO_SI_TYPE == 0x34363731` (`'4671'`) and matching `MOTOR_TYPE_N_POLE_PAIRS` | `FAIL` on SPI corruption, power-on reset (`0x00000001`), or leader/follower mismatch |
| `encoder_and_mode` | `PID_POSITION_ACTUAL` & `MODE_RAMP_MODE_MOTION` readable; `pwm_freq_target == 25000`, `PID_POSITION_I == 0`, `PID_VELOCITY_I == 0` | `WARN` on non-recommended PWM/PID settings; `FAIL` on unreadable encoder or invalid mode |
| `burst_headroom` | `motor_burst_current_ma <= 3500 mA` and positive torque FF headroom | `FAIL` if `> 3500 mA`; `WARN` if `0 mA` headroom remains |
| `isr_overruns` | `Overruns == 0` | `FAIL` if `Overruns > 0` |
| `isr_headroom` | `max_isr_us / budget_us <= 50%` (e.g. `<= 500 us` at `sync_rate: 1000`; typical Dual-Ouroboros is `72–111 us`) | `WARN` at `50–75%`; `FAIL` at `> 75%` |
| `equalizer_trim` | `|trim_counts| < 85%` of clamp | `WARN` if pegged near clamp (check belt tension/polarity) |

---

### Stage 2 — Friction & Cogging Harmonic Identification (`AWD_COMMISSION_COGGING`)

Identifies **Coulomb + viscous rail friction** and per-motor **`CoggingHarmonicLUT`** spatial harmonics at **`2f, 4f, 50f, 100f, 200f`** per motor revolution.

Option A — Run a live slow multi-speed bidirectional sweep (`20 mm/s` and `60 mm/s` across X and Y):

```gcode
G28
AWD_COMMISSION_COGGING SWEEP=1 TRAVEL=160
```

Option B — Consume an existing `[tmc4671_iq_logger]` ring buffer or saved CSV file:

```gcode
AWD_COMMISSION_COGGING
# or from disk:
AWD_COMMISSION_COGGING CSV=/tmp/cogging_sweep.csv
```

Notes on spatial Nyquist resolution:
- Resolving the `200f` harmonic on a `40 mm/rev` (20T) pulley requires spatial sampling finer than `40 / (2 * 200) = 0.10 mm/sample` (e.g. `<= 20 mm/s` at `>= 200 Hz` sample rate).
- Any harmonic above `0.95 * nyquist_h` is automatically flagged `aliased=True` and excluded from `cogging_lut_harmonics` so aliased noise is never fed back into `0x65`.
- DC bias, Coulomb (`tanh(v/v0)`), and viscous (`v`) trends are subtracted prior to simultaneous multi-harmonic least-squares fitting so direction reversals do not leak into harmonic amplitudes.

---

### Stage 3 — Dynamics RLS Fit, 3×3 Belt Map, `BIQUAD_T` Notch & Config Generation (`AWD_COMMISSION_FIT`)

First collect your 3×3 bed belt calibration (`BELT_STRETCH_CALIBRATE MAP=1`) and/or dynamic `tmc4671_iq_logger` acceleration sweep (`IQ_LOGGER_START RATE=200` → dynamic print/accel moves → `IQ_LOGGER_STOP SAVE=1`). Then run:

```gcode
AWD_COMMISSION_FIT IQ_CSV=/tmp/iq_dynamic.csv RING_JSON=/tmp/belt_3x3.json OUT_CFG=/tmp/awd_calibrated.cfg
# Also supports saved resonance CSVs directly:
# AWD_COMMISSION_FIT IQ_CSV=/tmp/iq_dynamic.csv RESONANCES_X=/tmp/resonances_x_center.csv RESONANCES_Y=/tmp/resonances_y_center.csv
```

What `AWD_COMMISSION_FIT` performs automatically:

1. **6-Parameter Dynamics RLS Fit (`I_q` vs planned accel/vel):**
   - Drives `tmc4671_ff_table.PlannedLoad` two-mass belt-reaction oscillators at the measured `(f_x, zeta_x)` and `(f_y, zeta_y)` to separate **rotor inertia (`ff_table_rotor_ma_per_m_s2`)** from **belt-reaction load (`ff_table_load_x/y_ma_per_m_s2`, `ff_table_recoil_gain`)** plus Coulomb/viscous friction and DC bias.
   - If the log's sample rate is too low to separate rotor lag from belt recoil (collinear regressors), it preserves exact total inertial gain and splits rotor inertia via `tmc4671_ff_table.calc_table_gains()` (`82 g·cm²` physical prior).
2. **Strict 3.5 A Vector Burst-Current Headroom Invariant:**
   - Because the TMC4671 adds `PID_TORQUE_FLUX_OFFSET` (`0x65`) **after** `PID_TORQUE_FLUX_LIMITS` (`0x5E`), `awd_commission` computes exact LSB headroom via `tmc4671_sync.calc_fw_flux_headroom_lsb()` and `calc_ff_torque_headroom_lsb()`:
     $$\sqrt{(I_{\text{lim}} + |I_{q,\text{ff}}|)^2 + |I_{d,\text{fw}}|^2} \le I_{\text{burst}} \le 3500\text{ mA}$$
   - Clamps `ff_max_torque_ma` to integer LSB headroom, computes non-clipping acceleration coverage (accounting for smoother L1 norm $\times \sqrt{2}$ on CoreXY diagonals and static friction + cogging LUT peaks), and **refuses/zeroes torque FF** if headroom is `0 mA`.
3. **3×3 `BELT_STRETCH_CALIBRATE` + `ring_analysis.second_mode_share` Shaper Recommendation:**
   - Computes `f_min`, `f_max`, `f_geo = sqrt(f_min * f_max)`, `±%` bed shift, median measured `damping_ratio`, and secondary mode share via `ring_analysis.second_mode_share(...)` (respecting `psd_power=1` for `calibration_data_*` vs `2` for `resonances_*`).
   - Decision policy:
     - **3×3 map available AND `second_mode_share < 0.20`:** recommends **`smooth_flatness` + `[belt_frequency_map]`** (shortest `0.70 / f_b` corners with local `1/f²` stretch tracking across the bed).
     - **`second_mode_share >= 0.20`** (toolhead rocking / gantry racking that single-mode stretch cannot cancel) OR **unmapped bed shift in `6%..13.5%`**: recommends **`smooth_flatness_zvd`** with measured `damping_ratio`.
     - **Unmapped bed shift `> 13.5%`**: recommends **`smooth_flatness_ei`**.
4. **Validated Depth-Limited `BIQUAD_T` Notch (`tmc4671_biquad.py`):**
   - Synthesizes a pre-warped bilinear depth-limited notch on **`BIQUAD_T`** (torque forward path only — never `BIQUAD_V`), restricted to `Q in [1.5, 2.5]` and `depth_db in [-15, -10] dB` at `f_PWM = 25 kHz`.
   - Runs `tmc4671_biquad.validate_tmc_biquad_q29()` (5-point post-quantization check: signed 32-bit bounds, exact integer Jury stability, `r_max <= 0.999`, `P(1) >= 10000` & `dc_err <= 0.1%`, `|1/A|_inf <= 10000`). If validation fails, falls back to safe `1200 Hz` LPF and marks `FAIL`.
5. **Writes `awd_calibrated.cfg`:**
   - Atomically writes `[tmc4671 ...]`, `[tmc4671_sync ...]`, `[belt_frequency_map]` (when grid data present), and `[input_shaper]` sections ready for `[include awd_calibrated.cfg]`.

---

### Stage 4 — Engineering Summary & Verification (`AWD_COMMISSION_REPORT`)

Print the consolidated report and pass/warn/fail checklist anytime:

```gcode
AWD_COMMISSION_REPORT
```

Review `/tmp/awd_calibrated.cfg`, copy it into your printer config directory, add `[include awd_calibrated.cfg]` at the bottom of `printer.cfg`, and `FIRMWARE_RESTART`. To revert immediately at any time without restarting, run:

```gcode
AWD_STAGE_0_BASELINE
```

---

## Offline CLI & 5-Minute Verification Coupon (`scripts/awd_commission_fit.py`)

Run the full commissioning pipeline offline on a workstation or Raspberry Pi:

```bash
python3 scripts/awd_commission_fit.py \
    --cogging-log /tmp/cogging_sweep.csv \
    --iq-log /tmp/iq_dynamic.csv \
    --ring-json /tmp/belt_3x3.json \
    --resonances-x /tmp/resonances_x_center.csv \
    --resonances-y /tmp/resonances_y_center.csv \
    --run-current 2.5 \
    --burst-current-ma 3500 \
    --out-cfg /tmp/awd_calibrated.cfg \
    --out-json /tmp/awd_report.json \
    --coupon /tmp/awd_verify_coupon.gcode
```

### Accepted `--ring-json` Formats

Either a 3×3 grid object:

```json
{
  "x_points": [30, 150, 270],
  "y_points": [30, 150, 270],
  "freq_x": [131.0, 128.0, 131.2, 126.1, 122.4, 126.0, 130.8, 127.9, 131.1],
  "freq_y": [101.5, 104.0, 101.3,  96.2,  98.7,  96.0, 101.4, 103.8, 101.6],
  "zeta_x": 0.048,
  "zeta_y": 0.055,
  "second_mode": {
    "y": {"peak_ratio": 0.25, "f1": 99.0, "zeta1": 0.055, "f2_peak": 148.0, "psd_power": 1.0}
  }
}
```

Or a list of point dicts exported directly from `BeltRingTest.last_calibration`:

```json
[
  {"axis": "x", "x": 30, "y": 30, "freq": 131.0, "zeta": 0.048},
  {"axis": "y", "x": 30, "y": 30, "freq": 101.5, "zeta": 0.055}
]
```

---

## 5-Minute Verification Print Coupon (`--coupon`)

Generate the standalone PLA verification coupon (defaults: 300×300 mm bed center, 210 °C nozzle / 60 °C bed, 0.20 mm layers, ~4–5 minutes print time):

```bash
python3 scripts/awd_commission_fit.py --coupon /tmp/awd_verify_coupon.gcode \
    --bed-x 300 --bed-y 300 --nozzle-temp 210 --bed-temp 60 \
    --coupon-speed 180 --coupon-accel 20000
```

### Coupon Inspection Checklist

| Coupon Feature | Geometry | What to Inspect |
| :--- | :--- | :--- |
| **1. Sharp 90° Corner L-Wall** | `28 × 14.5 mm`, `Z = 2.2..10.0 mm`, stepped accel bands (`10k → 30k mm/s²`) | Ghosting decay after crisp 90° corners, corner overshoot/bulge (check `ff_table` rotor/recoil gains & smoother `damping_ratio`) |
| **2. Precision `G2`/`G3` Holes** | Three bores in the `2.0 mm` base plate: **`R = 1.5 mm` (`G3`)**, **`R = 2.5 mm` (`G2`)**, **`R = 5.0 mm` (`G3`)** | Circularity (no diagonal ovality from A/B loop fight) and true diameter (verifies `[gcode_arcs] shaper_pre_expand` with `ff_source: host_table`) |
| **3. Seam-Blend Tower** | `R = 6.0 mm` cylinder, `Z = 2.2..14.0 mm`, aligned `-Y` seam + retraction + inward wipe | Smooth seam closure without blobs/gaps, absence of periodic `50f`/`100f` cogging VFA on curved walls |
| **4. Overhang Bridge** | Two piers supporting a **`20.0 mm` free air span** (`Z = 7.2..8.2 mm`, `M106 S255`) | Underside strand tautness, clean acceleration transition onto unsupported bridge spans, cooling adequacy |

---

## Troubleshooting Quick Reference

| Symptom | Diagnosis | Fix |
| :--- | :--- | :--- |
| `chip_identity: FAIL` | TMC4671 reset (`0x00000001`) or bad SPI read | Run `FIRMWARE_RESTART`; verify `spi_speed: 8000000` and SPI2 wiring |
| `isr_headroom: WARN/FAIL` or `Overruns > 0` | `TIM6` ISR competing with host SPI polling or `sync_rate` too high | Keep `sync_rate: 1000`, `trajectory_rate: 500`; stop periodic `DUMP_TMC` during prints |
| `vector_3p5a_headroom: FAIL` | `run_current` leaves `0 mA` under 3500 mA burst ceiling | Lower `run_current` (e.g. `2.5 A` leaves `1000 mA` q-axis FF headroom) or reduce field weakening |
| `200f` harmonic marked `aliased` | Sweep speed too high or logger rate too low | Slow sweep to `15–20 mm/s` with `IQ_LOGGER_START RATE=250` (`<= 0.08 mm/sample`) |
| `q29_5point_validation: FAIL` | Requested notch frequency too low for 25 kHz Q3.29, or `Q`/`depth_db` outside safe envelope | Keep `f_notch >= 60 Hz`, `Q in [1.5, 2.5]`, `depth_db in [-15, -10] dB`, `pwm_freq_target: 25000` |
| `smooth_flatness_zvd` recommended despite 3×3 map | `second_mode_share >= 0.20` (gantry racking or toolhead rocking) | Keep `smooth_flatness_zvd` or stiffen the toolhead mount / gantry joints and re-measure |
