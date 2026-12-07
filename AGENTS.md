# AGENTS.md — Kalico AWD Closed-Loop FOC Guide

Engineering rules, silicon invariants, and verification commands for the AWD closed-loop FOC extension (`feat/awd-equalizer-and-flatness`). Read before modifying any TMC4671, SPI, AWD sync, or input-smoother code.

For detailed simulator studies, trade-off tables, and multi-mode smoother analyses, see `docs/AWD_SIMULATION_AND_SMOOTHER_NOTES.md`. For architecture, review findings, and bring-up, see `docs/AWD_ARCHITECTURE_HANDOFF.md`, `docs/AWD_REVIEW_FINDINGS.md`, `docs/AWD_UPGRADE_ROADMAP.md`, and `README_AWD.md`.

---

## 1. System Overview & Target Hardware

- **Goal:** Deterministic, zero-fighting closed-loop AWD CoreXY motion control via hardware STM32H723 + TMC4671 sync and differential-flatness trajectory smoothing.
- **Controllers:** 2× Isik's Tech Ouroboros (each: STM32H723 + 2× TMC4671 on isolated `spi2`, 48 V, onboard brake resistors; Board #1 = Loop A `A1+A2`, Board #2 = Loop B `B1+B2`). `spi_speed: 8000000` yields **4.0625 MHz** real SPI clock (130 MHz / 32; H7 divider is power-of-two; shared H7 clock code deliberately unchanged — `AWD_REVIEW_FINDINGS.md` #10).
- **Motors:** 4× NEMA 17 50-pole-pair hybrid steppers with 1000 PPR (4000 CPR) ABN encoders (`0.55 N·m` @ 2.5 A rated, `3.5 A` FOC burst, `1.2 Ω`, `1.6 mH`, `82 g·cm²` rotor inertia).
- **Mechanics:** 300×300 mm Monolith-style AWD CoreXY, 9–10 mm Gates 2GT EPDM fiberglass belts, 20T or 24T pulleys (24T lifts 48 V / 3.5 A cross-coupling voltage ceiling from ~775 to ~930 mm/s).

---

## 2. Repository Map (Core Files)

| File(s) | Responsibility |
| :--- | :--- |
| `src/tmc4671_sync.c` | STM32H723 `TIM6_DAC_IRQHandler`: `position_equalizer`, `torque_mirror` (+ slosh damper), `feedforward` (2 independent motors), mode-second gate, dual E-stop, telemetry, in-ISR & host-table feedforward (`tmc4671_sync_queue_ff`, off by default). |
| `src/spicmds.c`, `src/stepper.c` | `spidev_transfer_tmc4671_read()` (500 ns post-address pause), `kalico_spi_active` collision counter, `awd_absolute_target_position_ptr`. |
| `klippy/extras/tmc4671_sync.py`, `tmc4671_ff_table.py`, `kalico_follower_stepper.py` | Host `[tmc4671_sync]`, Follower trapq unlink/relink, SPI pause/resume wrappers, host feedforward table generator (`PlannedLoad`, `FFTableGenerator`, `FFTableSender`), `SYNC_START`/`STOP`/`TUNE`/`DUMP_SYNC`/`SPI_TEST`. |
| `klippy/extras/tmc4671*.py`, `foc_motor.py` | Modular TMC4671 FOC driver (`andrewmcgr/tmc-4671` `8f2953e7`) with AWD `get_spi_oid()`, zero-SPI `get_status()`, named-register biquad writes, and `wait_moves()`. |
| `klippy/chelper/{itersolve.c,kin_shaper.c,kin_extruder.c,trapq.c}` | `itersolve_sample_positions()`, map-scaled belt-stretch smoother & zero-stop $C^2$ shaper crossfade, $C^1$ regularized `power_law` PA kernel, and `trapq_append_asymmetric()` for asymmetric accel/decel & velocity-tapered ramps. |
| `klippy/extras/{shaper_defs,shaper_calibrate,usable_accel,extruder_smoother}.py` | `smooth_flatness{,_zvd,_ei}`, `INPUT_SMOOTHERS`, `INVERSE_MODEL_SMOOTHERS`, `freq_spread` worst-case scoring, `USABLE_ACCEL=1` report, exact physical nozzle kernels. |
| `klippy/extras/{belt_frequency_map,belt_frequency_check,belt_ring_test,ring_analysis}.py` | Bilinear `1/f²` bed belt-frequency map + chamber-temperature compensation (`f_b(T_chamber)`, `BELT_TEMP_CALIBRATE`), pre-print drift check, `CORNER_RING_TEST`, `BELT_STRETCH_CALIBRATE`, ring fitting, mode split, `second_mode_share`. |
| `klippy/extras/awd_commission.py`, `scripts/{awd_commission_fit,kalico_gcode_postprocess}.py` | Guided Dual-Ouroboros commissioning (`AWD_COMMISSION_CHECK/COGGING/FIT/REPORT` + 5-min verification coupon) and stdlib-only semantic G-code post-processor (`;TYPE:` → `SET_PRINT_FEATURE`, `G2`/`G3` arc fitting, CPAP `M106` pre-spool). |
| `scripts/{sim_awd_corexy,analyze_awd_resonances,analyze_belt_modes}.py` | 25 kHz coupled AWD physics + compiled C simulator (`--damping/--machines/--stretch/--feedforward/--chain/--paths/--second-mode/--kv-bench/--shaped-corner-bench/--track5c-bench`), `TEST_RESONANCES` CSV & dual-accelerometer mode analyzers. |
| `config/example-awd-ouroboros.cfg`, `test/test_*.py` | Dual-Ouroboros template config; host Python + `-Wall -Wextra -Werror` C-compiled ISR/chelper test suites (`test_track5c_arc_pre_expand`, `test_shaped_corner`, `test_asymmetric_taper_planner`, `test_tmc4671_*`, `test_smooth_flatness`, `test_awd_host_boot`, `test_awd_commission`, `test_belt_*`, `test_kalico_gcode_postprocess`, `test_nonlinear_pa_and_thermal_flow`, `test_pa_loadcell_and_kin_extruder`, `test_usable_accel`, `test_ring_analysis`, `test_sim_*`). |

---

## 3. Non-Negotiable Hardware & Firmware Invariants

### A. TMC4671 High-Speed SPI Read Timing (500 ns Rule)
- SPI reads `> 2 MHz` (up to 8 MHz; Ouroboros runs 4.0625 MHz) **strictly require a ≥500 ns pause after the 8-bit address byte** (Datasheet 19-101065 Rev 1, pp. 17–18).
- All ISR reads MUST use `spidev_transfer_tmc4671_read()` in `src/spicmds.c`. Never remove or shorten the 500 ns `timer_read_time()` delay.

### B. Pipelined Sub-Register Serialization (`pause` / `resume`)
- Multiplexed sub-registers (`0x01`/`0x00`, `0x4E`/`0x4D`) take two host SPI transactions; an interleaved `TIM6` SPI read corrupts TMC4671's fetch state machine.
- `tmc4671_sync.py` wraps Leader/Follower `get_register`/`set_register`/`set_register_once` and `FieldProxy._read_raw`/`_write_raw` in `tmc4671_sync_pause`/`resume` **for multiplexed sub-registers only** (`addr is not None`). Direct single-frame registers rely on `kalico_spi_active`. MCU `TIM6` enforces a ~50 ms auto-resume timeout (`paused_count`).
- Write biquad registers only via `mcu_tmc.set_register` with explicit names (never raw `reg_write` or contiguous offset math, which skips reserved offset-3 and bypasses pause). Keep `tmc4671.py:get_status()` **zero-SPI**.

### C. Mode-Second Safety Gate, Timer Clocking & Lifecycle
- In `TIM6_DAC_IRQHandler`, always read `MODE_RAMP_MODE_MOTION` (`0x63`) **after** target registers (`0x68`/`0x64`), and require `valid_mode_ticks >= 2`:
  - `torque_mirror`: force Follower `0xE4 = 0` while `valid_mode_ticks < 2`; decimated E-stop checks `0x68` vs `0x6B`.
  - `position_equalizer`: skip equalizer update, `0xE8` write, and E-stop; reset `has_prev_leader_target` while `valid_mode_ticks < 2`.
- On STM32H7 (`D2PPRE1 = /2`, `TIMPRE = 0`), `TIM6` kernel clock is **2× APB PCLK** when `CONFIG_CLOCK_FREQ / pclk > 1`. Latch `PSC`/`ARR` with `TIM6->EGR = TIM_EGR_UG`, clear `SR`, zero `CNT` before enabling IRQ.
- Lifecycle: `DECL_SHUTDOWN(tmc4671_sync_shutdown)` stops `TIM6`; `on_restart=True` sends `tmc4671_sync_stop`; `command_tmc4671_sync_start` stops the engine before mutating state; `SYNC_START`/`STOP` call `toolhead.wait_moves()` first; motor disable auto-stops sync; max one `[tmc4671_sync]` per MCU.
- `_verify_driver_identity()` runs at `SYNC_START` **before any state change**: verifies `CHIPINFO_SI_TYPE` and `MOTOR_TYPE_N_POLE_PAIRS` (power-on `0x00000001` = chip reset; ignore top byte) on both drivers against host config and each other (`CHIP_CHECK=0` only for no-chip benches).
- `STATUS_MASK` is shared between homing and optional `status_interlock`: homing must restore `TMCVirtualPinHelper.running_status_mask` (never hardcoded `0`), updated only via `set_running_status_mask()`. Running fault mask is bit 26 `ADC_I_CLIPPED` only (Datasheet §5, Table 30).

### D. Wrap-Safe 32-Bit Modular Arithmetic & E-Stop Bounds
- `PID_POSITION_TARGET` (`0x68`) and `PID_POSITION_ACTUAL` (`0x6B`) wrap at 32 bits (65,536 counts/rev). Do all add/sub in `uint32_t` before casting deltas to `int32_t`.
- Never negate signed `int32_t` error before comparing (`-INT32_MIN` UB bypasses E-stop). Always check `err > 16384 || err < -16384`.

### E. Telemetry Sterilization & Host Clamping
- `command_tmc4671_sync_start` MUST zero all counters, accumulators, `valid_mode_ticks`, `trim_accum_q16`, `trim_counts`, and `max_isr_cycles` before starting `TIM6`.
- Strictly validate/clamp every protocol numeric (`%c`, `%hu`, `%u`, `%i`) in `tmc4671_sync.py` and defensively in `src/tmc4671_sync.c`. Protocol format strings (`DECL_COMMAND`/`sendf`) must match host `add_config_cmd`/`lookup_*command` byte-for-byte.

### F. Jump-Free Engagement & Equalizer Rules
- On `SYNC_START` (`position_equalizer`): unlink Follower trapq first, copy `PID_POSITION_ACTUAL` → `PID_POSITION_TARGET` before `MODE_MOTION = 3`, save & zero Follower `PID_POSITION_I`/`PID_VELOCITY_I` (restore on `SYNC_STOP`/disconnect), latch `pos_offset = wrap_signed_32(follower_actual - leader_target)`.
- Never add an unconditional leak-to-zero term to `trim_accum_q16` (fights latched `pos_offset` and injects DC current); hold `delta_p` during freeze conditions.

### G. Biquad, Feedforward & Host-Table Silicon Rules (Datasheet 19-101065 Rev 1)
- Keep `f_PWM = 25 kHz`, `MODE_PID_SMPL = 0`, `MODE_PID_TYPE = 0`.
- **Biquad placement (§4.8.1, Fig 36):** `BIQUAD_T` filters torque target (forward path); `BIQUAD_V` filters *measured* velocity (feedback path — never a command smoother; keep off or high-cutoff low-pass). Put the 80–160 Hz belt notch in **`BIQUAD_T`** (depth-limited `-10` to `-15 dB`, moderate Q `1.5–2.5`, pre-warped bilinear).
- **Biquad writes:** Recursive `a1, a2` use **positive** feedback signs in S32 Q3.29 (`2^29`) — negate standard DSP `a1, a2` before quantizing. TMC4671 has zero stability checks and zero-resets filter state on every write: call `toolhead.wait_moves()` before writes (never mid-move) and validate post-quantization S32 bounds, integer Jury stability, `r_max <= 0.999`, DC error `<= 0.1%`, and `|1/A|_inf <= 10,000`.
- **Offsets bypass input limiters (§4.7.5, Fig 32):** `PID_TORQUE_FLUX_OFFSET` (`0x65`) adds *after* `PID_TORQUE_FLUX_LIMITS` (`0x5E`). Always enforce vector stator burst safety $\sqrt{(I_{\text{lim}} + |I_{q,\text{ff}}|)^2 + |I_{d,\text{fw}}|^2} \le I_{\text{burst}}$ (default/max `3500 mA`) across the worse of Leader/Follower (`calc_fw_flux_headroom_lsb()` + `calc_ff_torque_headroom_lsb()`) before every `tmc4671_sync_config_ff`/`tmc4671_sync_config_fw` send; read live limit at `SYNC_START` before state changes; re-trim before raising `0x5E` during sync; refuse requested torque FF or field weakening when headroom is 0 (`_ff_torque_blocked_reason()`, counting host-table torque gains in `_ff_torque_requested()`).
- **Software FF, in-ISR recoil oscillator & zero-SPI field weakening (§4.8.3):** Do NOT use Q2.30 hardware FF registers. Use MCU software FF via `0x67`/`0x65` (`tmc4671_sync_config_ff`, default OFF / zero extra SPI), optional zero-extra-SPI in-ISR 2-mass planned rotor recoil oscillator for `ff_source: internal` (`tmc4671_sync_config_recoil`, default OFF / zero ISR overhead; closed-loop DOB rejected on 1,000-line encoders due to idle quantization buzz; `ff_pin_rotor_load_ma_per_m_s2` is included in `_ff_torque_requested()` burst headroom), and optional velocity-scheduled negative $i_d$ field weakening in the lower 16 bits of `0x65` (`tmc4671_sync_config_fw`, default OFF / zero extra SPI, hard-clamped `<= 1179` LSB ≈ `1.5 A`, strictly `<= 0` regardless of spin direction, auto-zeroed on `valid_mode_ticks < 2` and `SYNC_STOP`).
- **`sync_mode: feedforward` (MCU mode 2, 2WD independent motors) & dual-table `position_equalizer` (MCU mode 1):** Motor 0 & 1 each own independent `ft[m]` (queue, polarity, guard, offsets, `valid_mode_ticks` in mode 2). In mode 2, per-motor target-before-mode gate and decimated `±16384` E-stop write only `0xE7`/`0xE5` (never position/torque targets); host `_arm_follower()`/`_disarm_follower()` must be no-ops and refuse `follower_stepper` and two drivers on one belt. In mode 1 (`position_equalizer`), single-table `ft[0]` mirrors symmetrically until `motor=1` is queued (`dual_table_seen=1`), after which `ft[0]` drives Leader and `ft[1]` drives Follower independently (enabling `awd_span_weighting` and per-motor cogging LUTs). Reject `motor=1` in `torque_mirror` (mode 0) and reject `motor > 1` in all modes.
- **Host FF table (`ff_source: host_table`, default OFF):**
  - ISR interpolates at tick midpoint (`isr_start_t + rest_time / 2`) under the same `ff_max_vel`/`ff_max_torque_lsb` clamps; missing tick zeroes live offsets (lone entry held 1 tick max); drop queue on gate close/`SYNC_START`/`SYNC_STOP`; full/out-of-order entries drop & count (never shutdown); ISR owns `ffq_head`, command owns `ffq_tail`, task touches `ffq_head` only via single-byte store. Any new `#include` in `src/tmc4671_sync.c` needs matching stubs in all host C harnesses.
  - Table values are signed along planned motion; learn `ff_table_polarity` when `auto`, never play before polarity is known, and keep the sign-disagreement `guard_ticks` drop guard.
  - Host: flush callback must never raise or pause (self-stop on error); send entries on their own command queue (`minclock` stalls a queue); run `_resolve_ff_table_setup()` before `SYNC_START` mutates state; keep `tmc4671_sync.py` importable by path (lazy `load_ff_table_module()`). `PlannedLoad` integrates belt deflection driven by motor accel (not position), scales planned belt reaction via `ff_table_recoil_gain` (default `1.0`), optionally couples X/Y via CoreXY mode-space `mode_space_ff` (`CoreXYModeSpaceCoupling`, default OFF), and treats jumps `> max_speed` (homing/`SET_KINEMATIC_POSITION`) as zero+resync.

### H. `smooth_flatness*`, Map & Measurement Invariants
- All three (`smooth_flatness`: sextic `0.70/f_b`; `smooth_flatness_zvd`: deg-10 `1.18/f_b`, 11 coeffs in `c0[12]`; `smooth_flatness_ei`: split `f_b/1.16` & `f_b*1.16` over `1.18/f_b`) target the **locked-rotor** belt frequency `f_b`. Forward `damping_ratio_x/y` in `TypedInputSmootherParams.get_smoother()`.
- Keep `shaper_defs.INVERSE_MODEL_SMOOTHERS` and `SMOOTHER_ROBUST_BAND` keyed identically; keep `DEFAULT_INVERSE_MODEL_FREQ_SPREAD`, `usable_accel.DEFAULT_BED_SPREAD`, and simulator `SIM_BED_SPREAD` equal (**±5%**).
- `shaper_calibrate.py` scores inverse-model vibrations on worst-case `freq_spread` (never peak alone; `0` for stock shapers) and scores smoothing/`max_accel` on motor-side kernels for every shaper.
- `usable_accel.py` (`USABLE_ACCEL=1`) never alters stock fits; anchor `smooth_mzv` at stock `max_accel` unmapped = `1.0×` on equal toolhead rounding & ringing. Only map-following stretch kernels score against `mapped_spread`.
- `[belt_frequency_map]` + `kin_shaper.c`: stretch kernel is unnormalized (`init_smoother_raw`), shares smoother window & time offset, clears when smoother changes, interpolates `1/f²` identically to the map, and costs zero when unset. Optional CoreXY off-diagonal cross-coupling (`corexy_cross_coupling_gain` / `input_shaper_set_cross_map`, default `0.0` = OFF) injects $\sigma(x,y)\,(1+g_b)\,\text{st}_b(t)$ into the orthogonal axis in `shaper_xy_calc_position` (zero extra work when `!has_cross`). `smooth_flatness` `window_alpha` must match its toolhead-side bell.
- `extruder_smoother.get_extruder_smoother(..., pure_bell=True)` returns the physical nozzle kernel without motor pre-lead (`W_0` for `smooth_flatness`; `L(D) w_{0,10}` for `_zvd`/`_ei`). Motor accel scales by kernel L1 norm (`get_motor_accel_factor()`) × `sqrt(2)` on CoreXY diagonals (`_ff_accel_coverage_msg()` warns at `SYNC_START`/`SYNC_TUNE`).
- Measurement tools (`ring_analysis.py`, `belt_ring_test.py`): nulling fits linear in `1/f²` at constant smoothing window, fits any second mode alongside (`find_other_ring`), warns on likely misconfigured `axes_map` (`check_ring_axes` when across or Z settling RMS exceeds `1.5×` the tested axis), disables `[belt_frequency_map]` during measurement, restores configured shaper on every exit path, and refuses non-improving fits (`improved`). Keep `psd_power=1` for `SHAPER_CALIBRATE` vs `2` for `TEST_RESONANCES`.
- Step-compression hook (`klippy/stepper.py`): `MCU_stepper.set_max_error(seconds=None)` exposes per-stepper step-compression tolerance updates (preserving `queue_step` vs `queue_step_hp` tags; `None` restores `MAX_STEPCOMPRESS_ERROR = 25 µs`) so host plugins do not reach into `_syncemitter` internals.

---

## 4. Verification, PrintDB & Commits

```bash
# 1. Host Python + C-compiled ISR, chelper & randomized planner fuzz tests (.venv has PrintDB installed)
.venv/bin/pytest --noconftest test/test_track5c_arc_pre_expand.py \
    test/test_track3_pin_rotor_and_mode_space.py \
    test/test_shaped_corner.py \
    test/test_asymmetric_taper_planner.py \
    test/test_firmware_retraction_blend.py test/test_curve_planner.py \
    test/test_shaper_blend_and_thermal.py test/test_planner_invariants_fuzz.py \
    test/test_feature_accel.py test/test_tmc4671_*.py test/test_smooth_flatness.py \
    test/test_awd_host_boot.py test/test_belt_*.py test/test_usable_accel.py \
    test/test_ring_analysis.py test/test_sim_*.py test/test_convex_smoother.py \
    test/test_cpap_lookahead.py test/test_pa_loadcell_and_kin_extruder.py \
    test/test_awd_commission.py test/test_kalico_gcode_postprocess.py \
    test/test_nonlinear_pa_and_thermal_flow.py -v

# 2. Pre-hardware PrintSim SIL/FIL + real-klippy Motion-Planner A/B Pareto Gate (requires ../printsim)
python3 scripts/run_printsim_sil_gate.py --fleet --html /tmp/kalico_planner_ab.html

# 3. Syntax & whitespace check on touched Python files
.venv/bin/python -m py_compile klippy/toolhead.py klippy/kinematics/limited_corexy.py \
    klippy/kinematics/extruder.py klippy/extras/tmc4671*.py klippy/extras/shaper_*.py \
    klippy/extras/extruder_smoother.py klippy/extras/usable_accel.py \
    klippy/extras/belt_*.py klippy/extras/ring_analysis.py klippy/extras/input_shaper.py \
    klippy/extras/feature_accel.py klippy/extras/firmware_retraction.py \
    klippy/extras/gcode_arcs.py klippy/extras/control_mpc.py \
    klippy/extras/pa_loadcell_calibrate.py klippy/extras/awd_commission.py \
    klippy/extras/heaters.py scripts/sim_awd_corexy.py scripts/analyze_*.py \
    scripts/awd_commission_fit.py scripts/kalico_gcode_postprocess.py \
    scripts/run_printsim_sil_gate.py
git diff --check
```

- **PrintDB:** `tmc4671_profiles.py`, `shaper_defs.py`, and `scripts/sim_awd_corexy.py` hydrate motor/belt/shaper constants from `printdb` when installed, with offline fallbacks for embedded hosts.
- **Commits:** Conventional scoped commits (`feat(awd):`, `feat(shaper):`, `fix(awd):`, `docs(awd):`).
