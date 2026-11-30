# AGENTS.md — Kalico AWD Closed-Loop FOC Guide

Engineering rules, silicon invariants, and verification commands for the AWD closed-loop FOC extension on this Kalico fork (`feat/awd-equalizer-and-flatness`). Read this before modifying any TMC4671, SPI, AWD sync, or input-smoother code.

---

## 1. System Overview & Target Hardware

- **Goal:** Deterministic, zero-fighting closed-loop All-Wheel Drive (AWD) CoreXY motion control using hardware-level STM32H723 + TMC4671 synchronization and differential-flatness trajectory smoothing.
- **Controllers:** 2× Isik's Tech Ouroboros boards (each = 1× STM32H723 + 2× TMC4671 on an isolated `spi2` bus, 48 V supply, onboard brake resistors). Board #1 drives CoreXY Loop A (`A1` + `A2`); Board #2 drives Loop B (`B1` + `B2`). `spi_speed: 8000000` gives a real **4.0625 MHz** bus (130 MHz / 32; the H7 SPI divider is a power of two), so the ISR budget and `sync_rate` ceilings in `README_AWD.md` are computed at 4.0625 MHz. The shared H7 clock code is deliberately unchanged (`docs/AWD_REVIEW_FINDINGS.md` finding 10).
- **Motors:** 4× NEMA 17 50-pole-pair hybrid steppers with 1000 PPR (4000 CPR) ABN optical encoders (`0.55 N·m` @ 2.5 A rated, `3.5 A` FOC burst, `1.2 Ω`, `1.6 mH`, `82 g·cm²` rotor inertia).
- **Mechanics:** 300×300 mm Monolith-style AWD CoreXY, 9–10 mm Gates 2GT EPDM (fiberglass) belts, 20T or 24T pulleys (24T extends the 48 V / 3.5 A cross-coupling voltage ceiling from about 775 to about 930 mm/s; `scripts/sim_awd_corexy.py --bus`).

---

## 2. Repository Map (AWD / FOC / Flatness Files)

| File | Responsibility |
|---|---|
| `src/tmc4671_sync.c` | STM32H723 `TIM6_DAC_IRQHandler` ISR: `position_equalizer` and `torque_mirror` (+ slosh damper) loops, mode-second gate, dual-motor E-stop, cycle/ISR timing telemetry, in-ISR software feedforward and the optional host-computed feedforward table (`tmc4671_sync_queue_ff`, off by default). |
| `src/spicmds.c` | `spidev_transfer_tmc4671_read()` (mandatory 500 ns post-address pause for >2 MHz SPI reads) and `kalico_spi_active` collision counter. |
| `src/stepper.c` | `awd_absolute_target_position_ptr` and `command_stepper_zero_awd_position` (used by `torque_mirror` trajectory loop). |
| `klippy/extras/tmc4671_sync.py` | Host `[tmc4671_sync <name>]` module: config parsing/clamping, `SYNC_START`/`SYNC_STOP`/`DUMP_SYNC`/`SPI_TEST`, Follower arming/disarming, SPI pause/resume wrappers. |
| `klippy/extras/tmc4671_ff_table.py` | Host generator for the feedforward table (`ff_source: host_table`): `calc_table_gains`, `PlannedLoad` (two-mass load model on belt deflection), `FFTableGenerator` (planned positions to per-tick speed and torque entries, CoreXY/Cartesian), `FFTableSender` (minclock pacing). No hardware access. |
| `klippy/chelper/itersolve.c` | Stock step solver plus `itersolve_sample_positions()`, which samples a stepper's planned (smoothed) position at regular times for the table generator. |
| `klippy/extras/kalico_follower_stepper.py` | Optional `[kalico_follower_stepper <name>]` wrapper allowing `tmc4671_sync.py` to unlink/relink the Follower trapq around active sync. |
| `klippy/extras/tmc4671.py` (+ `tmc4671_{regs,biquad,profiles,board,temperature_sensor}.py`, `foc_motor.py`) | Modular TMC4671 FOC driver synced from `andrewmcgr/tmc-4671` (`8f2953e7`), with AWD `get_spi_oid()`, `kalico_follower_stepper` fallback, `allow_no_motor_current`, zero-SPI `get_status()`, named-register `set_register` biquad writes, and `wait_moves()`. |
| `klippy/extras/shaper_defs.py` | `get_flatness_smoother()`, `get_flatness_zvd_smoother()`, `get_flatness_ei_smoother()`, `get_flatness_dual_smoother()`, and `INPUT_SMOOTHERS` registration. |
| `klippy/extras/shaper_calibrate.py` | Shaper auto-tuning; scores `smooth_flatness*` vibrations on the worst case over a belt-frequency spread (`freq_spread`, `SHAPER_CALIBRATE SHAPERS=... FREQ_SPREAD=...`). |
| `klippy/extras/usable_accel.py` | Toolhead-side acceleration recommendation (`SHAPER_CALIBRATE USABLE_ACCEL=1`): rounding and ringing as the toolhead sees them, anchored to `smooth_mzv` at its stock `max_accel` on an unmapped bed; picks the `smooth_flatness` window. |
| `klippy/extras/belt_frequency_map.py` | `[belt_frequency_map]` / `BELT_FREQUENCY_MAP`: measured belt frequency per axis by bed position (bilinear in `1/f²`), served to the smoother's stretch term, the feedforward table and the calibrator. |
| `klippy/chelper/kin_shaper.c` | Stock shaper/smoother kinematics plus the map-scaled belt-stretch term (`input_shaper_set_stretch_params`, `input_shaper_set_stretch_map`). |
| `klippy/extras/belt_frequency_check.py` | `[belt_frequency_check]` / `BELT_FREQUENCY_CHECK`: pre-print drift check of the measured belt peak against a stored reference and the active smoother's robust band. |
| `klippy/extras/extruder_smoother.py` | `EXTURDER_SMOOTHERS` entries and exact physical-nozzle kernels for `smooth_flatness`, `smooth_flatness_zvd`, and `smooth_flatness_ei`. |
| `config/example-awd-ouroboros.cfg` | Ready-to-adapt dual-Ouroboros AWD CoreXY config template with `AWD_STAGE_*` A/B toggle macros. |
| `scripts/sim_awd_corexy.py` | 25 kHz coupled 3-DOF/4-motor 2D AWD CoreXY physics + compiled C (`integrate.c` + `tmc4671_sync.c`) A/B & fault-injection simulator. `--damping` adds the belt-mode ringdown, observer damping-injection and rotor recoil-cancellation study (1D only). `--machines` compares machines read from PrintSim specs (2WD/AWD, open-loop stepper/FOC, single-motor feedforward simulated) by usable accel at a corner-error limit. `--stretch` runs the same machines with the `smooth_flatness` form at shorter smoothing windows, swept over belt-frequency error, with the firmware feedforward and with a simulator-only exact two-mass feedforward. `--feedforward` takes that feedforward apart (tick rate, past targets or one tick ahead, one-mass or two-mass) and plays a simulated host's table through the firmware's real table queue. |
| `scripts/analyze_awd_resonances.py` | Pure-stdlib `TEST_RESONANCES` CSV auto-analyzer (3×3 grid shift, `-3 dB` damping, racking peak detection, Q3.29 notch validation). |
| `test/test_tmc4671_sync_config.py` | Unit tests + host-compiled C tests for equalizer/slosh math and STM32H7-stubbed `TIM6_DAC_IRQHandler` (`-Wall -Wextra -Werror`). |
| `test/test_tmc4671_ff_table.py` | Host-compiled ISR tests of the host-computed feedforward table in `src/tmc4671_sync.c` (controllable clock): off by default with zero SPI, mid-tick interpolation across clock wrap and tick phase, clamps, run-dry zeroing, gaps, rejected entries, polarity learning and the sign guard, mode gate, `SYNC_STOP`. |
| `test/test_tmc4671_ff_table_host.py` | Tests of the table generator: gains and load model, entries on analytic trajectories, a run on the real `klippy/chelper` kinematics and smoother code (small library built in the test), and `SYNC_START` / flush / `SYNC_STOP` wiring with test doubles. |
| `test/test_tmc4671_sync_safety.py` | Host-only tests with fake drivers for the torque-feedforward trim and refusal (finding 13), the `SYNC_START` chip-reset check, and the opt-in STATUS-pin interlock with the real `TMCVirtualPinHelper` mask switching (finding 14). |
| `test/test_sim_machines.py` | Tests for the simulator's `--machines` suite: PrintSim spec handling (canned evaluation, PrintSim not run), inert-by-default machine config, 2WD and open-loop plant branches, usable-accel search. |
| `test/test_sim_stretch.py` | Tests for the simulator's `--stretch` and `--feedforward` suites: the short-window kernel equals `smooth_flatness` at the stock window, the simulator feedforward block reproduces the firmware step when set up like it and is inert unless requested, look-ahead cuts the follow error, suites complete. |
| `test/test_sim_belt_damping.py` | Sanity tests for the simulator's `--damping` suite (gain 0 reproduces the baseline, ring-fit helper, suite completes). |
| `test/test_usable_accel.py` | Tests for the toolhead-side recommendation: the anchor scores its stock accel, the two limits, the map buying acceleration, the motor limit, stock results unchanged. |
| `test/test_belt_frequency_map.py` | Tests for the map, the map-scaled stretch term on the real `klippy/chelper` kinematics and smoother code (position matches a smoother tuned to the local frequency; no map or gain 0 changes nothing), the `smoother_window` option, and the feedforward load model following the map. |
| `test/test_belt_stretch_tools.py` | Tests for the calibrator's frequency-spread sweep, feedforward acceleration coverage, and `BELT_FREQUENCY_CHECK`. |
| `test/test_smooth_flatness.py` | Frequency-domain pole-zero cancellation tests + host-compiled `klippy/chelper/integrate.c` parabola pre-lead verification. |
| `docs/AWD_ARCHITECTURE_HANDOFF.md` | Full architecture handoff, research findings, caveats, and review checklist. |
| `docs/AWD_UPGRADE_ROADMAP.md` | Hardware-agnostic staged upgrade roadmap (Stages 0–5) and prerequisites for each software feature. |
| `README_AWD.md` | Operator setup, telemetry interpretation, and stress-testing guide. |

---

## 3. Non-Negotiable Hardware & Firmware Invariants

### A. TMC4671 High-Speed SPI Read Timing (500 ns Rule)
- TMC4671-LA supports SPI writes up to 8 MHz unconditionally, but **SPI reads above 2 MHz (up to 8 MHz) strictly require a ≥500 ns pause immediately after the 8-bit address byte** (otherwise reads are limited to 2 MHz and suffer MSB corruption; Datasheet 19-101065 Rev 1, pp. 17–18). The Ouroboros bus runs at 4.0625 MHz, so the pause is required there.
- All ISR reads MUST go through `spidev_transfer_tmc4671_read()` in `src/spicmds.c`. Never remove or shorten the 500 ns `timer_read_time()` delay.

### B. Pipelined Sub-Register Serialization (`pause` / `resume`)
- TMC4671 uses multiplexed sub-registers (write address to `0x01`/`0x4E`, then access data on `0x00`/`0x4D`). Klipper host executes these as two separate SPI transactions.
- Interleaving a `TIM6` SPI read between those two transactions corrupts the TMC4671's internal read-fetch state machine.
- `tmc4671_sync.py` wraps Leader and Follower `get_register` / `set_register` / `set_register_once` and `FieldProxy`'s `_read_raw` / `_write_raw` in `tmc4671_sync_pause` / `tmc4671_sync_resume` while sync is active **for multiplexed sub-registers only** (`addr is not None`); single-frame direct registers (such as periodic `STATUS_FLAGS` and `ADC_IWY_IUX`/`ADC_IV`) are bus-serialized by `kalico_spi_active` without incurring a host round-trip pause. MCU `TIM6` enforces a ~50 ms auto-resume timeout and counts `paused_count`.
- Always write biquad registers via `mcu_tmc.set_register` using explicit register names (never raw `tmc_spi.reg_write` or contiguous offset arithmetic, which skips the reserved offset-3 gap and bypasses pause wrappers), and keep `tmc4671.py:get_status()` **zero-SPI**.

### C. Mode-Second Safety Gate, Timer Clocking & Lifecycle
- In `TIM6_DAC_IRQHandler`, ALWAYS read `MODE_RAMP_MODE_MOTION` (`0x63`) **after** reading target registers (`0x68` / `0x64`), and require `valid_mode_ticks >= 2` before acting:
  - In `torque_mirror`: force Follower torque/flux target (`0xE4`) to `0` if `valid_mode_ticks < 2`; hardware STEP/DIR owns Leader `0x68`, and decimated E-stop checks `0x68` vs `0x6B`.
  - In `position_equalizer`: skip equalizer update, skip Follower `0xE8` write, reset `has_prev_leader_target`, and skip following-error E-stop if `valid_mode_ticks < 2` (Follower holds its last safe position).
- On STM32H7 (`D2PPRE1 = /2`, `TIMPRE = 0`), `TIM6` kernel clock is **2× APB PCLK** when `CONFIG_CLOCK_FREQ / pclk > 1`. Latch `PSC`/`ARR` with `TIM6->EGR = TIM_EGR_UG`, clear `SR`, and zero `CNT` before enabling IRQ.
- `DECL_SHUTDOWN(tmc4671_sync_shutdown)` stops `TIM6` on MCU shutdown; `on_restart=True` sends `tmc4671_sync_stop` on soft host `RESTART`; `command_tmc4671_sync_start` calls `stop_awd_hardware_engine()` before mutating state; `cmd_SYNC_START`/`cmd_SYNC_STOP` call `toolhead.wait_moves()` first; motor disable auto-stops active sync; only one `[tmc4671_sync]` instance is allowed per MCU.
- `cmd_SYNC_START` then runs the one chip-reset check, `_verify_driver_identity()`: it reads `CHIPINFO_SI_TYPE` and `MOTOR_TYPE_N_POLE_PAIRS` on both drivers before changing any state (before unlinking the Follower trapq or arming) and refuses on a wrong chip ID, a mismatch with the host-configured value (power-on value `0x00000001` = chip reset; the undefined top byte is ignored), an unknown configured value, or a Leader/Follower mismatch. `CHIP_CHECK=0` skips it for benches with no TMC4671 only.
- `STATUS_MASK` is shared between homing and the optional `status_interlock`. Homing code must restore `TMCVirtualPinHelper.running_status_mask`, never a hard-coded 0; set masks only through `set_running_status_mask()`. The running fault mask is bit 26 `ADC_I_CLIPPED` only (Datasheet §5 and Table 30, pp. 69–71).

### D. Wrap-Safe 32-Bit Modular Arithmetic & E-Stop Bounds
- TMC4671 `PID_POSITION_TARGET` (`0x68`) and `PID_POSITION_ACTUAL` (`0x6B`) are 32-bit wrapping counters (65,536 counts/rev).
- ALWAYS perform position addition/subtraction in `uint32_t` before casting deltas to `int32_t` (avoiding C signed-overflow UB).
- NEVER negate a signed `int32_t` error before threshold comparison (`-INT32_MIN` overflows and silently bypasses E-stop). Always check `err > 16384 || err < -16384`.

### E. Telemetry Sterilization & Host Integer Clamping
- `command_tmc4671_sync_start` MUST zero all counters, accumulators, `valid_mode_ticks`, `trim_accum_q16`, `trim_counts`, and `max_isr_cycles` before starting `TIM6`.
- Every numeric parameter sent over the MCU protocol (`%c`, `%hu`, `%u`, `%i`) MUST be validated and strictly clamped in `klippy/extras/tmc4671_sync.py` (and defensive-clamped in `src/tmc4671_sync.c`) to prevent silent wraparound.
- Protocol strings in `DECL_COMMAND` / `sendf` (`src/tmc4671_sync.c`) MUST match `add_config_cmd` / `lookup_command` / `lookup_query_command` (`klippy/extras/tmc4671_sync.py`) byte-for-byte.

### F. Jump-Free Engagement & Equalizer Rules
- On `SYNC_START` in `position_equalizer` mode: unlink Follower trapq first, copy `PID_POSITION_ACTUAL` → `PID_POSITION_TARGET` before writing `MODE_MOTION = 3`, save and zero Follower `PID_POSITION_I` and `PID_VELOCITY_I` (restored on `SYNC_STOP` / disconnect), and latch `pos_offset = wrap_signed_32(follower_actual - leader_target)`.
- NEVER add an unconditional leak-to-zero term to `trim_accum_q16`—it fights legitimate latched static `pos_offset` and re-injects circulating DC motor current. Hold `delta_p` during any freeze condition.

### G. TMC4671 Biquad & Feedforward Silicon Rules (Datasheet 19-101065 Rev 1, 02/24)
- `BIQUAD_F`, `BIQUAD_T`, and `BIQUAD_V` are clocked at `f_PWM` (keep `f_PWM = 25 kHz` and `MODE_PID_SMPL = 0`, Classic `MODE_PID_TYPE = 0`).
- **Biquad placement** (Datasheet §4.8.1 and Figure 36, pp. 63–64): `BIQUAD_X` filters the position target, `BIQUAD_F` the flux target, `BIQUAD_T` the torque target (the velocity-PI output in velocity and position mode), and **`BIQUAD_V` the measured (actual) velocity, NOT the velocity command.**
- Both `BIQUAD_T` (forward path) and `BIQUAD_V` (feedback path) therefore sit inside the closed velocity loop, so phase lag from either counts against velocity-loop margin. Put the 80–160 Hz belt notch in **`BIQUAD_T`**: in the forward path it removes the resonance from both the loop gain and the command-to-torque path, whereas a `BIQUAD_V` notch would only remove it from the loop gain. Never use `BIQUAD_V` as a command smoother: keep it disabled or a mild low-pass well above the velocity bandwidth, and count its lag (a 400 Hz Q = 0.707 low-pass costs about 32° at 150 Hz).
- Offsets are added **after** the target input limiters (Datasheet §4.7.5 p. 57 and Figure 32 p. 58): `PID_TORQUE_FLUX_OFFSET` (`0x65`) is not limited by `PID_TORQUE_FLUX_LIMITS` (`0x5E`) and `PID_VELOCITY_OFFSET` (`0x67`) is not limited by `PID_VELOCITY_LIMIT` (`0x60`), so the worst-case torque-current target is the limit plus the torque offset. `tmc4671_sync.py` trims the torque feedforward clamp to `motor_burst_current_ma` (the one ceiling setting, default and maximum 3500 mA) − limit, using the worse of Leader and Follower (`calc_ff_torque_headroom_lsb()`), and `SYNC_START` / `SYNC_TUNE` refuse requested torque feedforward when the trim leaves 0 (`_ff_torque_blocked_reason()`) instead of running with it silently off. Keep that trim in front of every `tmc4671_sync_config_ff` send, read the live limit at `SYNC_START` before any state change, and re-trim before any `PID_TORQUE_FLUX_LIMITS` raise during sync.
- TMC4671 recursive coefficients `a1, a2` carry **positive** feedback signs (`y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] + a1*y[n-1] + a2*y[n-2]`) in S32 Q3.29 (`2^29`)—negate standard DSP `a1, a2` before quantizing.
- TMC4671 performs **zero hardware stability checks** and **zero-resets internal biquad state on every coefficient write**:
  - Never live-schedule `BIQUAD_T` mid-move; call `toolhead.wait_moves()` before modifying biquad registers.
  - Validate post-quantization integers before any SPI write (S32 bounds, integer Jury stability, `r_max <= 0.999`, DC error `<= 0.1%`, and `|1/A|_inf <= 10,000`).
  - Use depth-limited (`-10` to `-15 dB`), moderate-Q (`1.5–2.5`) pre-warped bilinear notches in `BIQUAD_T`—never infinite-depth notches on position-varying CoreXY belts.
- **Simulator findings on belt-mode damping (`scripts/sim_awd_corexy.py --damping`, single axis, not hardware-verified):** the `BIQUAD_T` notch roughly halves belt-mode damping (zeta about 0.13 to 0.07) and lowers the ringing mode about 7%, so the coupled mode sits about 11% below the locked-rotor frequency the smoothers are tuned to. A torque offset proportional to the estimated belt-deflection *rate* removes damping at 1, 2 and 4 kHz and must not be implemented. A torque offset proportional to the estimated belt *force deviation from plan* about doubles damping at 2-4 kHz but barely changes post-move error. The suite's `ring` metric is mostly servo settling, not belt ringing.
- **Corner error is a net of cancelling terms (`scripts/sim_awd_corexy.py --machines`, ideal-motor check; not hardware-verified):** kernel rounding makes the toolhead fall short of a corner, belt stretch throws it long. A conventional smoother keeps the stretch, so the two partly cancel; an inverse-model smoother removes it and keeps its full rounding. With a well-tracking motor `smooth_mzv` misses a reversal by less than `smooth_flatness_zvd`, which in turn rings about a quarter as much across the bed. Simulator rankings of smoothers by corner error flip with the assumed FOC position-loop bandwidth (`--pos-bw`: `smooth_flatness_zvd` wins at 25 Hz, `smooth_mzv` at 100 Hz), so never quote one without the bandwidth, and treat "pre-lead raises usable acceleration" as unproven.
- **Short-window stretch compensation (`scripts/sim_awd_corexy.py --stretch`; simulator only, not hardware-verified):** with the `K × acceleration` pre-lead present the smoothing window need not be a belt period long, and shortening it removes most corner rounding. Residual ringing is then about `2 × belt-frequency error × stretch` whatever the window, so the gain depends on how well the belt frequency is known at the toolhead's position (several times `smooth_mzv`'s usable accel at a few percent error, about 1.2-1.9× with one frequency for the whole bed). With the firmware feedforward as it is (1 kHz tick from position differences, one-mass model) the compensating kernels do worse than `smooth_mzv`; the gain appears only with open-loop steppers or the simulator's exact two-mass feedforward. Do not claim an acceleration gain from a shorter window on FOC without naming the feedforward used.
- **Feedforward for stretch compensation (`scripts/sim_awd_corexy.py --feedforward`; simulator only):** the 1 kHz tick is not the limit. The firmware step differences past position targets (speed half a tick old, acceleration a full tick old, then held a tick) and sends one-mass torque; taking speed and acceleration one tick ahead and sending rotor inertia torque plus the belt force of a planned two-mass load cuts the follow error from about 250 µm to about 20 µm at 50,000 mm/s² and lands within about 10-20% of the exact feedforward. Neither part helps much alone. A lagging feedforward throws the toolhead long and can make the corner metric read better than exact, so judge a feedforward by motor follow error, not by corner error. The sync ISR has no future targets today.
- **Do NOT use TMC4671 Q2.30 hardware feedforward registers** (Datasheet §4.8.3, p. 65: software feedforward through the offset registers is recommended because the hardware path has no amplification). Use MCU software feedforward via `0x67` (`PID_VELOCITY_OFFSET`) and `0x65` (`PID_TORQUE_FLUX_OFFSET`), implemented symmetrically for Leader+Follower in `src/tmc4671_sync.c` (`tmc4671_sync_config_ff`, default OFF / zero extra SPI, auto-zeroed on `valid_mode_ticks < 2` and `SYNC_STOP`).
- **Host-computed feedforward table (`ff_source: host_table`; `tmc4671_sync_config_ff_table`, `tmc4671_sync_queue_ff`; default OFF, not hardware-verified):** it is a second *source* for the same two offsets, so every rule above still holds. Keep these: the ISR evaluates the table at the **middle of the tick** (`isr_start_t + rest_time / 2`) by interpolating between two entries; table values go through the same `ff_max_vel` / `ff_max_torque_lsb` clamps, so the burst-current trim must stay in front of every `tmc4671_sync_config_ff` send whichever source is active; a tick with no table value zeroes live offsets (never hold a stale one) and a lone entry is held for one tick only; the queue is discarded when the mode gate closes, on `SYNC_STOP` and on `SYNC_START` (which also zeroes its counters); a full queue or an out-of-order entry is dropped and counted, never a shutdown; the ISR owns `ffq_head`, the queue command owns `ffq_tail`, and task code may only touch `ffq_head` with a single-byte store. Do not add includes to `src/tmc4671_sync.c` without adding the stubs to every host-compiled harness. Table values are signed along the planned direction: the ISR maps them to the drive's count direction (`ff_table_polarity`, learned from the measured target delta when `auto`) and a guard drops the table after `guard_ticks` moving ticks whose sign disagrees; never play a table value before the polarity is known, and never remove the guard. On the host: the generator's flush callback must never raise or pause (it runs inside motion flushing; on failure it stops itself and the MCU table runs dry); entries go on their own command queue because `minclock` pacing stalls a queue; `_resolve_ff_table_setup()` must run before `SYNC_START` changes any state; `_ff_torque_requested()` must count table torque gains so the burst-current refusal covers them; keep `tmc4671_sync.py` importable by path with no sibling imports at module level (`load_ff_table_module()` imports the generator on first use). `PlannedLoad` integrates belt deflection driven by motor acceleration: do not go back to a position-driven form, whose damping term is biased by the sample timing. The generator must keep treating a planned-position change faster than `max_speed` as a jump (zero entry, resync), never as motion: homing and `SET_KINEMATIC_POSITION` move the planned position by millimetres in one sample.

### H. `smooth_flatness`, `smooth_flatness_zvd`, & `smooth_flatness_ei` Smoother Rules
- `smooth_flatness` in `klippy/extras/shaper_defs.py` applies $(1 + \frac{2\zeta}{\omega_b}D + \frac{1}{\omega_b^2}D^2)$ to the sextic bell $w_0(\tau) = \frac{35}{16}(1-4\tau^2)^3$ over $t_{\text{sm}} = 0.70/f_b$.
- `smooth_flatness_zvd` applies $L(D)^2$ to the degree-10 bell $w_0(\tau) = \frac{693}{256}(1-4\tau^2)^5$ over $t_{\text{sm}} = 1.18/f_b$ (11 coefficients, fitting natively in `integrate.h`'s `c0[12]`) to absorb the ±12.3% AWD CoreXY corner-to-center frequency shift (<3% PRV) without LPV.
- `smooth_flatness_ei` splits the two zero pairs to `f_b / 1.16` and `f_b * 1.16` (via `get_flatness_dual_smoother`) over the same `1.18/f_b` window (`L1 = 1.09`), holding PRV `< 4.5%` across a full `±20%` span (ideal for wide bed shifts or Y-axis + gantry racking split peaks).
- All three must be tuned to the **locked-rotor** belt frequency $f_b$ (not the lower coupled servo+belt ringdown peak).
- `TypedInputSmootherParams.get_smoother()` in `klippy/extras/input_shaper.py` forwards `damping_ratio_x/y` (and `SET_INPUT_SHAPER DAMPING_RATIO_X/Y=...`) into smoothers.
- `shaper_defs.INVERSE_MODEL_SMOOTHERS` is the single map from each inverse-model smoother to its toolhead-side kernel; `extruder_smoother.py` and `shaper_calibrate.py` both use it. Keep `SMOOTHER_ROBUST_BAND` keyed identically.
- **Toolhead-side recommendation and the map (not hardware-verified):** `usable_accel.py` is an additional report (`USABLE_ACCEL=1`), never a change to the stock fit: keep `smooth_mzv` at its stock `max_accel` on an unmapped bed as the anchor, so it scores exactly 1.0×, and keep both limits (equal toolhead-side rounding and equal ringing in microns). Only a kernel whose stretch term follows the map may be scored against `mapped_spread`; fixed kernels see the whole bed. With `[belt_frequency_map]`, `kin_shaper.c` adds `gain(x, y) ×` (stretch kernel `*` position) to a `smooth_flatness` axis, `gain = (f_ref / f_local)² − 1`: the stretch kernel must not be area-normalised (`init_smoother_raw`), must share the smoother's window and time offset, is cleared whenever the axis' smoother is set, and costs nothing while no map is set. The map and the step generator both interpolate `1/f²`; keep them the same. `smooth_flatness` takes `window_alpha` (`smoother_window_x/y`); the toolhead-side bell must be built with the same window.
- `shaper_calibrate.py` scores these smoothers' vibrations on the worst case over `freq_spread` (default `DEFAULT_INVERSE_MODEL_FREQ_SPREAD = 0.123` for them, `0` for every other shaper so stock results are unchanged). Never score them at the measured peak alone. Smoothing / `max_accel` are scored on the kernel sent to the motor for **every** shaper: the toolhead-side second moment is the motor-side one minus `2/ω_b²` for conventional and inverse-model kernels alike, so scoring only the inverse-model ones on their toolhead-side kernel favours them by exactly that amount (an ideal-motor check gives a reversal miss of about 44 µm for `smooth_mzv` against about 96 µm for `smooth_flatness_zvd` at 25,000 mm/s² and 100 Hz, worst over 150-450 mm/s corners).
- Motor acceleration exceeds the commanded toolhead acceleration by the kernel's L1 norm (`get_smoother_l1_norm`, `AxisInputSmoother.get_motor_accel_factor()`), and by `sqrt(2)` on CoreXY diagonals. `tmc4671_sync.py` (`calc_ff_accel_coverage_mm_s2`, `_ff_accel_coverage_msg()`) warns at `SYNC_START` / `SYNC_TUNE` when `max_accel` exceeds what the torque-feedforward clamp covers.
- `extruder_smoother.get_extruder_smoother(..., pure_bell=True)` returns the exact physical nozzle kernel without motor-side belt-stretch pre-lead: pure sextic $W_0$ (`get_flatness_bell_smoother`) for `smooth_flatness`, and strictly non-negative $L(D) w_{0,10}$ (`get_flatness_zvd_nozzle_smoother`) for `smooth_flatness_zvd` / `smooth_flatness_ei`.

---

## 4. Verification Commands

Run these before committing any change to AWD sync, TMC4671, or smoothers:

```bash
# 1. Host unit + C-compiled ISR & chelper/integrate.c verification tests (via .venv with PrintDB installed)
.venv/bin/pytest --noconftest test/test_tmc4671_sync_config.py test/test_smooth_flatness.py test/test_awd_host_boot.py \
    test/test_tmc4671_sync_safety.py test/test_tmc4671_ff_table.py test/test_tmc4671_ff_table_host.py \
    test/test_belt_stretch_tools.py test/test_usable_accel.py test/test_belt_frequency_map.py \
    test/test_sim_belt_damping.py test/test_sim_machines.py test/test_sim_stretch.py -v

# 2. Python syntax & whitespace sanity
.venv/bin/python -m py_compile klippy/extras/tmc4671_sync.py klippy/extras/tmc4671_ff_table.py \
    klippy/extras/tmc4671.py \
    klippy/extras/tmc4671_profiles.py klippy/extras/shaper_defs.py klippy/extras/extruder_smoother.py \
    klippy/extras/shaper_calibrate.py klippy/extras/usable_accel.py klippy/extras/belt_frequency_map.py \
    klippy/extras/belt_frequency_check.py klippy/extras/input_shaper.py test/test_belt_stretch_tools.py \
    test/test_usable_accel.py test/test_belt_frequency_map.py \
    test/test_sim_belt_damping.py test/test_sim_machines.py test/test_sim_stretch.py \
    scripts/sim_awd_corexy.py test/test_tmc4671_sync_config.py test/test_smooth_flatness.py \
    test/test_tmc4671_sync_safety.py test/test_tmc4671_ff_table.py test/test_tmc4671_ff_table_host.py
git diff --check
```

### Hardware Specs & Physics Constants (`PrintDB`)
- `klippy/extras/tmc4671_profiles.py`, `klippy/extras/shaper_defs.py`, and `scripts/sim_awd_corexy.py` load motor/belt hardware specs and input-shaping physics constants from `printdb` (`uv pip install -e /Users/jumpybeetroot/Projects/PrintDB` in `.venv`) when available, with graceful offline fallbacks for embedded Klipper hosts.

### Commit Style
Use conventional scoped commits matching recent history (`feat(awd): ...`, `feat(shaper): ...`, `fix(awd): ...`, `docs(awd): ...`) and keep firmware, host, and doc changes cleanly scoped.
