# Day-1 AWD CoreXY Hardware Bring-Up Runbook

A printable, gate-by-gate checklist for bringing up a dual-Ouroboros AWD CoreXY printer on `feat/awd-equalizer-and-flatness` with **zero-fighting, A/B-toggleable stages**. Do **not** skip a gate until every pass criterion is green.

---

## Gate 0 — Pre-Power Wiring & Firmware Build

- [ ] **Isolated SPI2:** Verify each Ouroboros board drives exactly 2× TMC4671 on `spi2` with no SD cards or displays sharing `spi2`.
- [ ] **Board Assignment:**
  - Board #1 (`[mcu ouroboros_a]`): CoreXY Loop A (`stepper_x` Leader `A1`, `stepper_x1` Follower `A2`).
  - Board #2 (`[mcu ouroboros_b]`): CoreXY Loop B (`stepper_y` Leader `B1`, `stepper_y1` Follower `B2`).
- [ ] **48 V Bus & Pulleys:** Confirm `rotation_distance` matches across all 4 motors (`40` for 20T, `48` for 24T). *(At 3.5 A, 20T crosses the 46 V usable bus limit near 775 mm/s; 24T near 930 mm/s.)*
- [ ] **Build & Flash STM32H723 Firmware:**
  ```bash
  make menuconfig   # STM32 -> STM32H723, SPI enabled
  make clean && make
  ```
- [ ] **Adapt Config:** Copy [example-awd-ouroboros.cfg](../config/example-awd-ouroboros.cfg), fill in your exact `<PLACEHOLDER>` pins and MCU serials/CAN UUIDs, and verify Klipper boots cleanly to `Ready` with **sync OFF** (`AWD_STAGE_0_BASELINE` state).

---

## Gate 1 — Uncoupled Motor & Encoder Alignment (Belts Loose or Off!)

> **CRITICAL:** `tmc4671_sync` mirrors targets, **not** commutation angle. Each of the 4 motors MUST have its own calibrated `ABN_DECODER_PHI_E_PHI_M_OFFSET` and matching direction before engaging AWD sync.

- [ ] With belts removed/loose, run FOC encoder alignment (`TMC_TUNE` / `ABN_DECODER_PHI_E_PHI_M_OFFSET`) on all 4 motors individually: `stepper_x`, `stepper_x1`, `stepper_y`, `stepper_y1`.
- [ ] Verify `foc_MODE_PID_TYPE: 0`, `foc_MODE_PID_SMPL: 0`, `pwm_freq_target: 25000`, `foc_PID_POSITION_I: 0`, `foc_PID_VELOCITY_I: 0` on all 4 drivers.
- [ ] Jog each motor gently and confirm `stepper_x` + `stepper_x1` pull Loop A in the **same belt direction** (and `stepper_y` + `stepper_y1` pull Loop B in the **same belt direction**). Fix motor/encoder polarity now—never mask reversed polarity with sync!
- [ ] Re-install and equalize belt tensions across all 4 spans; verify pulley concentricity and smooth hand-movement across the entire 300×300 mm bed.

---

## Gate 2 — SPI Bus Integrity Check (4.0625 MHz)

Run both integrity tests (verifies the mandatory 500 ns split-read pause at the real bus rate: `spi_speed: 8000000` gives 4.0625 MHz on the Ouroboros, and reads above 2 MHz need the pause). If a scope is at hand, confirm about 4.06 MHz on SCK (PB13) during the test:
```gcode
SPI_TEST_AWD_A_LOOP COUNT=5000
SPI_TEST_AWD_B_LOOP COUNT=5000
```
- [ ] **Pass criteria:** Strictly **`0 errors`** on all 4 drivers (`CHIPINFO_SI_TYPE == 0x34363731`). If any errors appear, check SPI wiring/grounding or verify `spi_speed: 8000000` firmware build before continuing.

---

## Gate 3 — Step-by-Step Sync & Equalizer Bring-Up

Run these stages one by one, checking `AWD_DUMP_STATS` after each stage:

1. **Stage 0 — Stock Baseline (No Sync):**
   ```gcode
   AWD_STAGE_0_BASELINE
   ```
   - [ ] Home axes (`G28`), jog slowly around bed, confirm clean motion and baseline motor temperatures.
2. **Stage 1 — Pure Dual-Position Mirror (Trim OFF, ZOH OFF):**
   ```gcode
   AWD_STAGE_1_MIRROR
   AWD_DUMP_STATS
   ```
   - [ ] Confirm **zero jump** on `SYNC_START` (latched `pos_offset`), `Overruns: 0`, `ISR duration: max` no more than half of `budget=1000.0us` and close to the computed 72 µs worst `position_equalizer` fire (bus time at 4.0625 MHz, a lower bound; see the `README_AWD.md` per-fire table). Record the measured value.
   - [ ] Note baseline steady-state `Torque Target diff` (fighting current before equalization).
3. **Stage 2 — Hardened 2 Hz Torque Equalizer + Runout LPF + Vel/Accel Freeze + ZOH Lead:**
   ```gcode
   AWD_STAGE_2_EQUALIZER PRESET=hardened
   AWD_DUMP_STATS
   ```
   - [ ] After 1–2 seconds idle, verify `Torque Target diff` collapses into the `±40 mA` (`±31 LSB`) deadband and `Equalizer Trim` settles smoothly well inside `±0.30 mm`.
   - [ ] Run `AWD_STRESS DIST=20 FEED=18000 COUNT=200` → then `AWD_DUMP_STATS`:
     - [ ] `Overruns: 0`
     - [ ] `Frozen frames > 0` (confirms high-speed/accel runout freeze is active)
     - [ ] `ISR duration max` no more than half of `budget` and close to the Stage 1 value (computed lower bound 72 µs)
     - [ ] Zero false E-stops (both 10 mm Following-Error and 1800 mA / 250 ms Torque-Divergence guards stay quiet).

---

## Gate 4 — 3×3 Bed Resonance Sweep & Auto-Analysis

Run `TEST_RESONANCES` at **at least 3 points** (bed center + near-front-left + far-back-right; full 3×3 grid is ideal) with **Stage 2 active**:
```gcode
TEST_RESONANCES AXIS=X POINT=150,150,20 NAME=x_center
TEST_RESONANCES AXIS=X POINT=40,40,20   NAME=x_fl
TEST_RESONANCES AXIS=X POINT=260,260,20 NAME=x_br
TEST_RESONANCES AXIS=Y POINT=150,150,20 NAME=y_center
TEST_RESONANCES AXIS=Y POINT=40,40,20   NAME=y_fl
TEST_RESONANCES AXIS=Y POINT=260,260,20 NAME=y_br
```
Run the zero-dependency auto-analyzer on the saved `/tmp/resonances_*.csv` files:
```bash
python3 scripts/analyze_awd_resonances.py --x /tmp/resonances_x_*.csv --y /tmp/resonances_y_*.csv
```
- [ ] Record measured `f_geo`, `±%` bed shift, `-3 dB` damping ratio `zeta`, and any secondary Y-axis gantry-racking peak.
- [ ] Cross-check with the tuning advisor (`scripts/sim_awd_corexy.py --recommend --pulley <20|24> --freq-x <fx> --freq-y <fy>`).

---

## Gate 5 — Layering Stages 3, 4, and 5 (A/B Ringing Tower Comparison)

Print identical ringing towers at each stage so you can visually verify every gain (and roll back to `AWD_STAGE_0_BASELINE` anytime without restarting Klipper):

1. **Stage 3 — Depth-Limited `BIQUAD_T` Notch (Q3.29 Validated):**
   ```gcode
   AWD_STAGE_3_BIQUAD_NOTCH FREQ=<f_notch> Q=1.8 DEPTH_DB=-12.0
   ```
   - [ ] Confirm silent, smooth idle (no high-frequency motor hiss or instability; never use infinite depth or Q > 3 on position-varying CoreXY belts).
2. **Stage 4 — Differential-Flatness Smoother (pick from Gate 4 analyzer output):**
   - Tight bed (`±<=6%` shift, single peak): `AWD_STAGE_4_FLATNESS FREQ_X=<fx> FREQ_Y=<fy> ZETA_X=<zx> ZETA_Y=<zy>`
   - Typical AWD CoreXY (`±6–13.5%` shift): `AWD_STAGE_4_FLATNESS_ZVD FREQ_X=<fx> FREQ_Y=<fy> ZETA_X=<zx> ZETA_Y=<zy>`
   - Wide shift (`>13.5%`) or secondary Y racking peak: `AWD_STAGE_4_FLATNESS_EI FREQ_X=<fx> FREQ_Y=<fy> ZETA_X=<zx> ZETA_Y=<zy>`
3. **Stage 5 — Symmetric `0x67` / `0x65` MCU Software Feedforward:**
   - Start conservative with velocity FF only (`VEL_FF=0.8 ACCEL_FF=0`), verify smooth motion and `DUMP_SYNC` `Feedforward:` telemetry + `ISR duration max` no more than half of `budget` (computed lower bound 92 µs with velocity FF, 111 µs with both terms).
   - Step up to `VEL_FF=1.0 ACCEL_FF=<recommended_from_advisor> FF_LPF_HZ=150 FF_MAX_MA=1000` (with `run_current: 2.5`, 1000 mA is all the torque-FF room left under the 3.5 A burst rating; a larger value is trimmed, and with no room left the command is refused):
     ```gcode
     AWD_STAGE_5_FEEDFORWARD VEL_FF=1.0 ACCEL_FF=13.0 FF_LPF_HZ=150 FF_MAX_MA=1000
     ```
   - [ ] Compare 20 mm circle roundness and 90° corner sharpness against Stage 0 baseline!

---

## Telemetry Troubleshooting Quick Reference (`AWD_DUMP_STATS`)

| Symptom | Likely Cause | Immediate Fix |
|---|---|---|
| `Overruns > 0` climbing steadily | Host polling (`DUMP_TMC` / aggressive status reads) colliding with `TIM6` | Stop periodic host TMC polling during prints; verify `spi_speed: 8000000`. |
| `Paused frames` climbing during prints | Host reading/writing multiplexed sub-registers mid-print | Only change biquads while idle (`wait_moves`); avoid `DUMP_TMC` during motion. |
| `Equalizer Trim` pegged at `±max_trim` (`±0.30 mm`) | Reversed motor/encoder polarity, large mechanical bind, or skipped tooth | Run `AWD_STAGE_0_BASELINE`, check belt & encoder alignment (Gate 1). |
| `AWD Following Error E-Stop Triggered` | Encoder fault, loose coupler, stalled motor, or wrong `rotation_distance` | Check encoder wiring, coupler grub screws, and `rotation_distance` parity. |
| `AWD Torque Divergence E-Stop Triggered` | Pulley slip, partial belt strip, broken phase wire, or threshold too tight | Inspect pulleys/phase wires; if tripping briefly on extreme 50k+ corners, raise `DIV_MA` (e.g. `2200`) or `DIV_MS` (`350`). |
| `ISR duration max` approaching `budget` | `sync_rate` set too high for SPI2 transfers at 4.0625 MHz | Keep `sync_rate: 1000`, `trajectory_rate: 500` (`budget = 1000 us`; computed worst fire 72–111 µs, see the `README_AWD.md` per-fire table). |
| Corner ringing worse in corners than center | Using degree-6 `smooth_flatness` across >8% bed shift | Switch to `AWD_STAGE_4_FLATNESS_ZVD` (or `AWD_STAGE_4_FLATNESS_EI`). |
