# Kalico TMC4671 AWD Synchronization

## Overview
The **Kalico TMC4671 AWD Synchronization** module is a high-performance, hardware-level extension for Klipper/Kalico, designed specifically for Ouroboros boards driving All-Wheel Drive (AWD) CoreXY and Cartesian 3D printers.

In traditional AWD setups, the host software (Klipper) must calculate and send identical step/torque commands to two separate motor drivers across a USB/CAN bus. Due to micro-timing differences, bus latency, and independent driver clock drifts, mechanical fighting between the two motors is inevitable. This results in resonance, loss of torque, and increased heat.

The **Kalico AWD Sync** module solves this by moving the synchronization off the host and down to the lowest possible level: a dedicated MCU hardware timer interrupt (`TIM6_DAC_IRQHandler`) that drives the SPI bus directly. An April 2026 build of the `torque_mirror` loop ran under live step load at a configured **10 kHz** (3.5 M+ ISR fires, zero overruns) on STM32H723. That build predates the TIM6 clock fix, so the real rate is uncertain, and the current ISR does more SPI work per fire; see [`sync_rate` and `trajectory_rate`](#sync_rate-and-trajectory_rate) for the computed limits at the real 4.0625 MHz SPI clock.

## How It Works: Rigid-Coupling Synchronization
Instead of treating the AWD motors as two independent entities, this architecture establishes a strict **Leader-Follower (Master-Slave)** relationship directly on the MCU.

1. **Host Configuration:** The Python host module (`tmc4671_sync.py`) links the two drivers together during initialization. In `torque_mirror` mode it commands the Follower into closed-loop Torque mode (`MODE_MOTION = 1`); in `position_equalizer` mode both motors remain in collocated Position mode (`MODE_MOTION = 3`).
2. **Hardware Timer ISR:** A dedicated STM32 hardware timer (`TIM6`) drives an interrupt service routine (`TIM6_DAC_IRQHandler` in `src/tmc4671_sync.c`) at the configured `sync_rate`.
3. **Two control loops share one ISR:**
   * **Sync loop** runs *every* TIM6 fire. In `torque_mirror` mode it reads `PID_TORQUE_FLUX_TARGET` (`0x64`) from the Leader and mirrors it (with optional velocity slosh damping) to the Follower; in `position_equalizer` mode it mirrors Leader `PID_POSITION_TARGET` (`0x68`) + half-tick ZOH lead + `pos_offset` + slow torque-equalizer trim `delta_p` to the Follower (`0xE8`). Both modes read `MODE_RAMP_MODE_MOTION` (`0x63`) second for the safety gate below.
   * **Decimated safety check** runs every Nth TIM6 fire (decimation factor `N = sync_rate / trajectory_rate`). Hardware STEP/DIR drives the Leader's `PID_POSITION_TARGET` (`0x68`); the ISR compares target vs. `PID_POSITION_ACTUAL` (`0x6B`) (Leader in `torque_mirror`; both Leader and Follower in `position_equalizer`) and triggers an E-stop if following error exceeds `±16 384` counts (`0.25` rev).

By mirroring the exact target commands across the SPI bus on every cycle, the Follower acts as a direct current amplifier. Both motors are commanded to exert identical force simultaneously. While this eliminates the dominant source of mechanical fighting (two independent position loops chasing the same point), tiny residual mismatches from physical motor variance or FOC phase alignment quality will still exist and are typically absorbed by belt compliance.

**⚠️ Critical FOC Requirement:** The sync module *only* mirrors the torque magnitude. It does not mirror the commutation angle. Therefore, the Follower must have its own independent encoder (or Hall sensors) wired up, and its `[tmc4671]` config block must be fully calibrated (`PHI_E_SELECTION`, `ABN_DECODER_PHI_E_PHI_M_OFFSET`, etc.) just like the Leader. If the Follower's FOC doesn't know its own rotor angle, commanding torque will produce wrong-direction current.

## Configuration

Minimum config block:

```ini
[kalico_follower_stepper stepper_x1]
step_pin = PC12
dir_pin = PC11
enable_pin = !PD1
microsteps = 16
rotation_distance = 40
kinematics = cartesian
axis = x

[tmc4671_sync awd_x_axis]
leader = stepper_x
follower = stepper_x1
follower_stepper = stepper_x1
sync_rate = 5000           # torque mirror rate (Hz). Default 2000.
trajectory_rate = 2500     # position setpoint refresh rate (Hz). Defaults to sync_rate.
```

### `sync_rate` and `trajectory_rate`

These are the two knobs that control CPU load. The torque mirror runs at `sync_rate`; the trajectory loop runs at `trajectory_rate`. Klipper validates that `trajectory_rate` divides `sync_rate` exactly and passes the decimation factor (`sync_rate / trajectory_rate`) to the MCU.

#### Real SPI clock: 4.0625 MHz, not 8 MHz

On the Ouroboros (STM32H723 at 520 MHz) the SPI1/2/3 kernel clock is `pll1_q_ck` = 130 MHz, and the H7 SPI driver can only divide it by a power of two, picking the fastest rate that does not exceed `spi_speed`. 130 MHz / 16 = 8.125 MHz is just over 8 MHz, so `spi_speed: 8000000` gives **130 MHz / 32 = 4.0625 MHz**. No setting lands between 4.0625 and 8.125 MHz. Keep `spi_speed: 8000000`: any value from 4062500 to 8124999 gives the same 4.0625 MHz, while `spi_speed: 4000000` drops to 2.03 MHz. A true 8 MHz bus would need PLL2 as the SPI kernel clock, which changes clock code shared by every H7 board and is not done (see `docs/AWD_REVIEW_FINDINGS.md`, finding 10).

#### Per-fire ISR cost (computed, not measured)

The figures below are **computed SPI bus time** at 4.0625 MHz, not measurements. Each byte takes 1.97 µs, so a 5-byte write frame takes 9.85 µs and a read frame takes 10.35 µs (the same 40 clocks plus the 500 ns post-address pause). They are a lower bound: driver overhead per frame (CS toggling, `spi_prepare`, FIFO and end-of-transfer polling) and ISR arithmetic come on top and have not been measured. The `ISR duration` line of `DUMP_SYNC` is the real number; use it to replace these once a board has run.

| Mode | Fire type | Reads + writes | Bus time |
|---|---|---|---|
| `torque_mirror` | Every fire | 2 + 1 | 30.5 µs |
| `torque_mirror` | + slosh damper (`slosh_damp_gain` > 0) | +2 reads | +20.7 µs |
| `position_equalizer` | Every fire (gate open) | 4 + 1 | 51.2 µs |
| `position_equalizer` | + velocity and torque feedforward on | +4 writes | +39.4 µs |
| Both | + decimated following-error check (every `sync_rate / trajectory_rate` fires) | +2 reads | +20.7 µs |

So the worst single fire is 51.2 µs for plain `torque_mirror`, 71.9 µs for `torque_mirror` with the slosh damper or for `position_equalizer`, and 111.3 µs for `position_equalizer` with both feedforward terms on. The old "~28 µs torque-only fire" figure in earlier versions of this README is below the 30.5 µs the bus needs for that fire at 4.0625 MHz, so it did not describe the current ISR at the real bus rate.

The ISR runs at priority 3, above all task-context code, so its average bus time is also CPU taken from Klipper's main loop:

| `sync_rate` / `trajectory_rate` | Period | `torque_mirror` avg / worst | + slosh damper avg / worst | `position_equalizer` avg / worst | + both feedforward terms avg / worst |
|---|---|---|---|---|---|
| 1000 / 500 | 1000 µs | 4% / 5% | 6% / 7% | 6% / 7% | 10% / 11% |
| 2000 / 1000 | 500 µs | 8% / 10% | 12% / 14% | 12% / 14% | 20% / 22% |
| 5000 / 1000 | 200 µs | 17% / 26% | 28% / 36% | 28% / 36% | 47% / 56% |
| 5000 / 2500 | 200 µs | 20% / 26% | 31% / 36% | 31% / 36% | 51% / 56% |
| 10000 / 5000 | 100 µs | 41% / 51% | 62% / 72% | 62% / 72% | **101% / 111%: does not fit** |

"Avg" is average bus time as a share of the period; "worst" is the longest single fire as a share of the period. Both are lower bounds.

**Recommended values** (based on industry CNC and servo-drive practice for matched-motor master/slave torque sharing):

| Profile | `sync_rate` | `trajectory_rate` | Computed avg bus load | Notes |
|---|---|---|---|---|
| `position_equalizer` default | 1000 | 500 | 6% (10% with feedforward) | The equalizer only needs 1000–2000 Hz. Used by `config/example-awd-ouroboros.cfg`. |
| Conservative / efficient | 5000 | 1000 | 17–47% | Position-loop rate matches typical industrial CNC. |
| **Balanced (`torque_mirror`)** | **5000** | **2500** | **20–31%** | First production profile for `torque_mirror` after the 2026-04-28 safety-clamp cleanup. In `position_equalizer` with both feedforward terms on this is already 51%. |
| **Ceiling** | 5000 | 2500 | up to 51% | Do not go above 5000 Hz until `DUMP_SYNC` on a real STM32H723 shows headroom. |

The host still accepts `sync_rate` up to 10000. At 10 kHz the computed bus time takes 41–62% of the CPU with feedforward off, and `position_equalizer` with both feedforward terms needs more than the whole 100 µs period, so the ISR would run back to back and starve the main loop. The April 2026 "validated to 10 kHz" result predates the TIM6 clock fix (finding 1 in `docs/AWD_REVIEW_FINDINGS.md`), so the rate it really ran at is uncertain, and it predates `position_equalizer`, the slosh damper and feedforward.

Why these numbers? The TMC4671 already runs a complete cascaded current/velocity/position controller internally on the chip at 25–100 kHz (PWM rate). Our two "loops" are *outer* setpoint refreshes feeding those internal controllers. Industrial CNC position loops sit at 1–4 kHz; master/slave torque-sharing rates sit at 1–4 kHz; both are well above the mechanical resonance bandwidth of any reasonable gantry. There is no benefit to pushing the configured rates higher than the recommended profile, and significant cost in CPU headroom.

## Key Technical Features

### 1. SPI Split-Transfer Read Timing
The TMC4671 datasheet enforces a strict hardware requirement: above 2 MHz (the chip supports up to 8 MHz), any SPI read operation requires a mandatory 500 ns pause *immediately after* the 1-byte address is transmitted. The Ouroboros bus runs at 4.0625 MHz, so the pause is required there too.

To satisfy this without stalling the rest of the MCU or slowing down generic SPI devices, Kalico implements a custom `spidev_transfer_tmc4671_read()` C function. It splits the transfer, injects a precise 500 ns `timer_read_time()` delay after the address byte, and safely retrieves the remaining 4 bytes of telemetry.

*(Note: Klipper's default SPI speed for the TMC4671 is 1 MHz, which the H7 driver rounds down to about 0.5 MHz on the Ouroboros. At that rate the natural inter-byte gap fulfills the 500 ns requirement without this delay. To minimize sync latency, set `spi_speed: 8000000` in both your Leader and Follower `[tmc4671]` config blocks. On the Ouroboros that gives 4.0625 MHz, not 8 MHz; see [Real SPI clock](#real-spi-clock-40625-mhz-not-8-mhz).)*

### 2. Mode-Second Safety Clamp
Because the sync loop runs continuously, there is a risk of mirroring glitched data if the Leader undergoes a state transition (e.g., during homing, configuration, or emergency stops).

The firmware closes this race by reading the Leader's `MODE_RAMP_MODE_MOTION` (`0x63`) register sequentially *after* fetching the target torque. By reading the mode second, the firmware guarantees that the mode was valid at the exact moment the target was captured. If the Leader is **not** actively in a closed-loop motion mode (Torque, Velocity, or Position), the C-loop forces the Follower's target torque and flux to exactly `0`, safely cutting all power. Two consecutive valid-mode samples are required before the Follower is rearmed, eliminating single-sample chatter.

### 3. Following-Error E-Stop
The trajectory loop computes `error = abs(commanded_position - actual_position)` from the Leader's encoder on every fire. If the error exceeds **16 384 encoder ticks**, the MCU triggers a shutdown:

```
shutdown ... static_string_id=AWD Following Error E-Stop Triggered
```

This protects against catastrophic loss of tracking — e.g., a phase wire disconnect, encoder fault, motor stall, or a coupler slip that would otherwise let the Leader's PID ramp torque indefinitely.

For the user's typical config (`rotation_distance = 40`), TMC4671 internal position registers (`0x68` / `0x6B`) scale at **65,536 counts per revolution**, so `16 384` counts corresponds to **0.25 rev (10 mm on 20T / 40 mm/rev pulleys, or 12 mm on 24T / 48 mm/rev pulleys)** of unmatched commanded travel. This is loose enough not to false-trigger during normal acceleration ramps but tight enough to catch real mechanical faults within a single move.

*In `position_equalizer` mode, an optional **zero-SPI persistent torque-divergence E-stop guard** (`torque_divergence_ma` / `torque_divergence_ms`, toggleable via `SYNC_TUNE_<NAME> DIV_MA=... DIV_MS=...`) also monitors `|tau_leader - tau_follower|` every `TIM6` tick and trips `AWD Torque Divergence E-Stop Triggered` if a pulley slip, partial belt strip, or single-motor phase loss sustains excessive fighting before following error reaches 10 mm.*

### 4. SPI Bus Concurrency & Isolation
The hardware implementation relies on Klipper's per-transaction SPI locking. The register transfers per cycle are individually atomic, but the full ISR sequence is not bus-locked.

* **Hardware Requirement**: The TMC4671 Leader and Follower drivers **must** be on an isolated SPI bus with no bandwidth-heavy peripherals (e.g., SD cards, LCDs). The Ouroboros hardware natively guarantees this.
* **Host Polling**: Host accesses to **multiplexed sub-registers** (e.g., `0x4E/0x4D` biquads, `0x01/0x00` chipinfo, `0x6E/0x6F` interim regs) are wrapped in `tmc4671_sync_pause` / `resume` MCU commands so the two-transaction address+data dance cannot be interleaved by `TIM6`. Each paused sub-register access spans a host USB round trip (~1 ms, bounded by a 50 ms MCU auto-resume timeout and reported in `Paused frames`). Single-frame direct registers (such as periodic `STATUS_FLAGS` checks) do **not** pause `TIM6` and are serialized by `kalico_spi_active` (dropping at most a single ISR frame). Avoid aggressive host `DUMP_TMC` polling during high-speed prints.

### 5. Chip-Reset Check and STATUS-Pin Fault Interlock

**Chip-reset check (on by default).** Before `SYNC_START` changes anything (no trapq unlink, no follower arming, no feedforward config), it reads `CHIPINFO_SI_TYPE` and `MOTOR_TYPE_N_POLE_PAIRS` on both drivers. It refuses to arm, with an error naming the driver (Leader or Follower) and the values, if:
- a chip does not read `0x34363731` ("4671"): it is unpowered, held in reset, or SPI reads are failing;
- its `MOTOR_TYPE_N_POLE_PAIRS` differs from what the host configured (`0x00020032` for a 50-pole-pair stepper), or the configured value is not known. The power-on value `0x00000001` is reported as a chip reset, for example after a brownout. The register's undefined top byte is ignored;
- the leader and follower report different motor types or pole pairs.

A reset chip has also lost its encoder alignment, so the fix is `FIRMWARE_RESTART`, not just `SYNC_START` again. `SYNC_START_<NAME> CHIP_CHECK=0` skips the check, and says so, for a bench or simulator with no TMC4671 attached; never use it with motors powered. The check runs only at start: a reset *during* active sync is still not detected.

**STATUS-pin fault interlock (`status_interlock: True`, off by default).** The TMC4671 STATUS output asserts when `STATUS_FLAGS & STATUS_MASK` is non-zero. It is the same pin as the homing `diag_pin`, so the interlock needs `diag_pin` set in both `[tmc4671]` sections.
- While sync is active, `STATUS_MASK` holds only bit 26, `ADC_I_CLIPPED`. Datasheet 19-101065 Rev 1 §5 and Table 30 (pp. 69–71) calls the limiter and PWM flags "usual operation" and ADC clipping "a good indicator of wrong or faulty behavior". `aenc_clipped` is left out because the Ouroboros uses an ABN encoder.
- Homing moves still switch to the homing mask. The homing helper now restores the running mask afterwards instead of writing 0. Pin edges during homing, and for 50 ms after, are not treated as faults, and a pin still asserted after that window trips.
- `SYNC_STOP` restores `STATUS_MASK = 0`.
- When the pin asserts during sync, the host shuts the printer down, which stops TIM6 and drops the enable pins. The pin is watched with Klipper's standard `buttons` polling. That polls every 2 ms with a two-sample debounce, so the expected reaction is roughly 5–20 ms including USB and host scheduling. This is an estimate, not a measurement, and much slower than FOCI's microsecond EXTI path.
- `SYNC_START` refuses to arm if the pin already reads asserted once the fault mask is set, because that means either a fault is present or `diag_pin` has the wrong polarity, in which case the interlock could never fire.
- Before enabling it, check on the bench that `diag_pin` polarity is right: homing with the virtual endstop must trigger correctly. Also check that a forced ADC clip trips it, and that normal fast moves do not.

### 6. Telemetry & Diagnostics
The synchronization loop exposes full diagnostic telemetry to the Kalico host without blocking the real-time C loop. Run `DUMP_SYNC_<NAME>` (or the `AWD_DUMP_STATS` macro) at any time. The example below is illustrative, not a measurement; its ISR figures sit just above the computed 4.0625 MHz bus time for this configuration (`position_equalizer` with both feedforward terms on).

```
TMC4671 Sync 'awd_a_loop' Stats (mode=position_equalizer):
Cycles: 3512019
Overruns: 0
Paused frames: 0
Frozen frames: 412
Torque Target: leader=124 LSB (158 mA) follower=120 LSB (153 mA) diff=4 LSB
Equalizer Trim: -18 counts (-11.0 um / clamp +/-492)
Equalizer Config: bw=2.00Hz lpf=2.50Hz freeze_v=100.0mm/s freeze_a=2000mm/s^2 zoh_lead=on
Feedforward: vel_gain=1.00 (last=0 RPM) accel=13.1mA/(m/s^2) (last=0 LSB / 0 mA, lpf=150Hz, clamp=+/-1000mA of 1000mA requested, burst headroom 1000mA)
Rates: sync=1000 Hz trajectory=500 Hz (decim=2)
ISR duration: last=102.0us max=112.5us / budget=1000.0us
```

Field-by-field:

| Field | Meaning |
|---|---|
| `Cycles` | Count of TIM6 ISR fires since `SYNC_START`. 32-bit; wraps after ~119 hours at 10 kHz (~49 days at 1 kHz). |
| `Overruns` | Frames dropped because Klipper or host-side code was already using the SPI bus when TIM6 fired. |
| `Paused frames` | Frames skipped while host code held `tmc4671_sync_pause` for a multiplexed sub-register access (auto-resumes after 50 ms if host stalls). |
| `Torque Target` | Latest signed 16-bit torque targets (`PID_TORQUE_FLUX_TARGET` upper half) for Leader and Follower in LSB and mA, plus differential `leader - follower`. |
| `Equalizer Trim` | Current `position_equalizer` trim `delta_p` in TMC4671 counts and micrometers vs. the hard symmetric safety clamp (`±max_trim`). |
| `Rates: sync=... trajectory=... (decim=N)` | Confirms the active MCU TIM6 rate and decimated trajectory/E-stop rate. *(Note: earlier firmware builds omitted the STM32H7 2× APB timer clock factor and ran at 2× configured `sync_rate`; re-measure headroom after updating.)* |
| `ISR duration: last / max / budget` | Per-fire ISR work in microseconds vs. the per-fire time window. **This is the canonical CPU-load metric — if `max` approaches `budget`, you are running too aggressive a `sync_rate`.** |

`SYNC_STOP_<NAME>` and `SYNC_START_<NAME>` give you dynamic G-code control to pause and resume the hardware sync — useful for complex homing maneuvers, sensorless probing, or tuning sessions.

The chip-reset check that `SYNC_START_<NAME>` runs first is described under [Chip-Reset Check and STATUS-Pin Fault Interlock](#5-chip-reset-check-and-status-pin-fault-interlock).

## Stress Testing

A simple oscillation macro suitable for stress-testing the AWD path:

Note: the active Kalico driver now runs the TMC4671 alignment/tuning path by default. If you intentionally test with no motors physically attached, set `allow_no_motor_current: True` in each bench-only `[tmc4671 ...]` section. Do not use that option as a normal printer default; it bypasses a wiring/current sanity check.

```ini
[gcode_macro AWD_STRESS]
description: Bidirectional X stress test for AWD sync. Stays inside ±DIST mm.
gcode:
    {% set dist  = params.DIST|default(20)|float %}
    {% set feed  = params.FEED|default(18000)|int %}
    {% set count = params.COUNT|default(500)|int %}
    {% if dist > 100 %}
        { action_raise_error("DIST=%s exceeds 100mm safety cap" % dist) }
    {% endif %}
    SET_KINEMATIC_POSITION X=0
    RESPOND TYPE=echo MSG="AWD_STRESS: {count} cycles, ±{dist}mm @ {feed}mm/min"
    {% for i in range(count|int) %}
        G1 X{dist} F{feed}
        G1 X0 F{feed}
    {% endfor %}
    RESPOND TYPE=echo MSG="AWD_STRESS: complete"
```

Without a motor connected, the encoder will not track commanded motion, so the following-error guard will trigger if commanded distance exceeds **0.25 rev** (~10 mm at `rotation_distance = 40`). On motor-attached runs the macro caps `DIST` at 100 mm and oscillates cleanly back to zero.

Suggested invocations:

```
AWD_STRESS                                # defaults: DIST=20, FEED=18000, COUNT=500
AWD_STRESS COUNT=2000                     # longer run
AWD_STRESS DIST=50 FEED=24000             # bigger, faster swings
AWD_STRESS DIST=10 FEED=36000 COUNT=5000  # short fast oscillations
```

While `AWD_STRESS` is running, watch `klippy.log` for retransmits, scheduler complaints, or AWD E-stops, and run `AWD_DUMP_STATS` after the run for the post-stress numbers. Pass criteria: zero overruns, `max` ISR duration no more than half of `budget` and close to the computed worst fire for your mode in the [per-fire table](#per-fire-isr-cost-computed-not-measured) (51–112 µs at 4.0625 MHz; the old 60 µs limit assumed an 8 MHz bus), `mcu_awake` near zero, no `Rescheduled timer in the past`. If `max` is far above the computed figure, the per-frame driver overhead is larger than assumed; record it.

## Dual-Position + Slow Torque-Equalizer Mode (`sync_mode: position_equalizer`)

While `torque_mirror` (the original mode) prevents steady-state motor fighting, putting the Follower in pure torque mode (`MODE_MOTION = 1`) leaves the Follower rotor without local position/velocity damping, which can cause asymmetric corner stiffness (lower resonance near the Follower corner, and lightly-damped or negative-damped slosh near the Leader corner).

`sync_mode: position_equalizer` solves both:
1. **Both motors stay in collocated Position Mode (`MODE_MOTION = 3`)** so both ends of the belt are actively anchored and damped at belt-resonance frequencies (50–300 Hz), and a snapped belt or SPI glitch can never cause a torque-mode runaway.
2. On `SYNC_START`, the host zeroes the Follower's internal `PID_POSITION_I` and `PID_VELOCITY_I` (restored on `SYNC_STOP`) and latches `pos_offset = follower_actual - leader_target` for zero-jump engagement at any bed position.
3. Inside `TIM6_DAC_IRQHandler` (only needs **1000–2000 Hz**), the MCU mirrors Leader `PID_POSITION_TARGET` (`0x68`) + `pos_offset` + `delta_p` to the Follower (`0xE8`), while a slow (~8 Hz) clamped integrator trims `delta_p` until `tau_leader == tau_follower` (**0.00 A DC fighting**).

```ini
[tmc4671_sync awd_a_loop]
leader: stepper_x
follower: stepper_x1
follower_stepper: stepper_x1
sync_mode: position_equalizer
sync_rate: 1000
trajectory_rate: 500
equalizer_bandwidth_hz: 2.0            # 0.0 disables trim (pure dual-position mirror)
equalizer_lpf_hz: 2.5                  # 0.0 bypasses pre-deadband LPF
equalizer_freeze_velocity_mm_s: 100.0  # 0.0 disables velocity freeze
equalizer_freeze_accel_mm_s2: 2000.0   # 0.0 disables accel freeze
equalizer_zoh_lead: True               # False disables half-tick ZOH extrapolation
equalizer_max_trim_mm: 0.30
equalizer_deadband_ma: 40.0
current_scale_ma_lsb: 1.272
```

### Step-by-Step A/B Testing & Instant Rollback

Every new feature can be turned on **one at a time** at runtime (after `toolhead.wait_moves()`) and reverted to stock/baseline behavior without restarting Klipper:

```gcode
# 1. Start from stock baseline (no sync, standard LPF, standard shaper)
SYNC_STOP_AWD_A_LOOP
SET_TMC_BIQUAD_FILTER STEPPER=stepper_x FILTER=torque TYPE=lpf FREQUENCY=1200
SET_INPUT_SHAPER SHAPER_TYPE_X=smooth_mzv SMOOTHER_FREQ_X=120

# 2. Engage pure dual-position mirroring (equalizer trim OFF, no ZOH lead)
SYNC_START_AWD_A_LOOP
SYNC_TUNE_AWD_A_LOOP PRESET=mirror_only

# 3. Turn on equalizer features one by one (compare DUMP_SYNC_AWD_A_LOOP each step)
SYNC_TUNE_AWD_A_LOOP ZOH_LEAD=1                 # + half-tick ZOH lag cancellation
SYNC_TUNE_AWD_A_LOOP BANDWIDTH=2.0              # + 2 Hz slow DC torque equalizer
SYNC_TUNE_AWD_A_LOOP LPF_HZ=2.5                 # + 2.5 Hz pre-deadband runout LPF
SYNC_TUNE_AWD_A_LOOP FREEZE_VEL=100 FREEZE_ACCEL=2000  # + high-speed/accel freeze
# (Or jump directly between presets: PRESET=baseline / PRESET=hardened / PRESET=config)

# 4. Enable depth-limited BIQUAD_T notch (5-point Q3.29 validated before SPI write)
SET_TMC_BIQUAD_FILTER STEPPER=stepper_x FILTER=torque TYPE=notch FREQUENCY=120 SLOPE=2.0 DEPTH_DB=-12.0
# Rollback torque biquad to stock 1200 Hz LPF (or FREQUENCY=0 to disable):
SET_TMC_BIQUAD_FILTER STEPPER=stepper_x FILTER=torque TYPE=lpf FREQUENCY=1200

# 5. Toggle differential-flatness smoothers vs smooth_mzv (including live damping_ratio)
SET_INPUT_SHAPER SHAPER_TYPE_X=smooth_flatness SMOOTHER_FREQ_X=123.5 DAMPING_RATIO_X=0.05
# Or use the degree-10 double-zero smoother (robust to +/-12.3% of belt frequency):
SET_INPUT_SHAPER SHAPER_TYPE_X=smooth_flatness_zvd SMOOTHER_FREQ_X=123.5 DAMPING_RATIO_X=0.05
# Rollback to smooth_mzv anytime:
SET_INPUT_SHAPER SHAPER_TYPE_X=smooth_mzv SMOOTHER_FREQ_X=120

# 6. Enable symmetric MCU software feedforward into 0x67 (vel) & 0x65 (accel)
#    (Eliminates I=0 outer-loop following lag symmetrically on both motors; 0 = off)
#    The TMC4671 adds the 0x65 torque offset AFTER its torque limiter, so the host trims
#    FF_MAX_MA to motor_burst_current_ma (3500) - torque limit: at most 1000 with run_current 2.5 A.
#    If the trim leaves 0 (run_current >= 3.5 A), the command is refused; set ACCEL_FF=0.
SYNC_TUNE_AWD_A_LOOP VEL_FF=1.0 ACCEL_FF=10.0 FF_LPF_HZ=150 FF_MAX_MA=1000
# Rollback FF to off anytime (zeros 0x67 & 0x65 on both motors):
SYNC_TUNE_AWD_A_LOOP VEL_FF=0 ACCEL_FF=0
```

**Torque feedforward headroom: trim, and refuse if trimmed to 0.** The TMC4671 adds the `0x65` torque offset *after* it clips the torque target to `PID_TORQUE_FLUX_LIMITS` (Datasheet 19-101065 Rev 1, §4.7.5 p. 57 and Figure 32 p. 58), so the worst-case current target is the limit plus the offset. The host therefore trims the torque feedforward clamp to `min(ff_max_torque_ma, motor_burst_current_ma − PID_TORQUE_FLUX_LIMITS)`, using the worse of the two drivers:
- `motor_burst_current_ma` is the one ceiling setting. It defaults to 3500 (the motors' 3.5 A FOC burst rating) and cannot be set higher.
- The limit comes from each driver's `run_current` and `homing_current` (whichever is larger). `SYNC_START` also re-reads the live register before it changes anything.
- With the default `run_current: 2.5` that leaves about 1000 mA, which is why the example config sets `ff_max_torque_ma: 1000`. A larger `FF_MAX_MA` is trimmed to 1000 mA, and `SYNC_START` / `SYNC_TUNE` say so. `DUMP_SYNC` shows the applied clamp next to the requested one.
- If the trim leaves no room (a limit at or above the burst rating, for example `run_current: 3.5`, or a limit that cannot be read), `SYNC_START` and `SYNC_TUNE` **refuse** while torque feedforward is requested, with an error naming the driver. Nothing is changed or sent. Lower `run_current`, or turn torque feedforward off with `ACCEL_FF=0`. Velocity feedforward (`0x67`) is not affected.
- While sync is active, any write to `PID_TORQUE_FLUX_LIMITS`, for example `SET_TMC_CURRENT`, re-applies the trim. A raise is trimmed on the MCU before the new limit is written; a drop only widens the clamp after the write is read back. If a raise leaves no room, the write still goes through, torque feedforward is switched off, and the console says so; the next `SYNC_TUNE` or `SYNC_START` then refuses until `ACCEL_FF=0`.
- **Optional zero-extra-SPI velocity-scheduled field weakening (`0x65[15:0]`):** Configure `ff_field_weakening_vel_mm_s`, `ff_field_weakening_full_vel_mm_s`, and `ff_field_weakening_max_ma` (default `0.0` = off; hard-capped at `1500 mA` / `1179 LSB`; live-tunable via `SYNC_TUNE FW_VEL=... FW_FULL_VEL=... FW_MAX_MA=...`). Above the knee speed, the ISR packs strictly negative `PID_FLUX_OFFSET` ($i_d \le 0$) into the unused lower 16 bits of `0x65` at zero extra SPI transfers, opposing permanent-magnet back-EMF ($\omega_e(\psi_f + L i_d)$) to raise the 48 V speed/torque ceiling (e.g., lifting available $i_q$ at 1100 mm/s on 20T pulleys by >80%). The host enforces exact vector burst-current headroom $\sqrt{(I_{\text{lim}} + |I_{q,\text{ff}}|)^2 + |I_{d,\text{fw}}|^2} \le I_{\text{burst}}$ (trimming flux and torque clamps together, refusing at zero headroom, and re-trimming before runtime `PID_TORQUE_FLUX_LIMITS` raises). When field weakening is off (`0 mA`), `0x65[15:0]` remains 0.
- **Optional zero-extra-SPI in-ISR rotor recoil cancellation (`pin_rotor_ff` for `ff_source: internal`, simulated only):** Configure `ff_pin_rotor_freq_hz`, `ff_pin_rotor_damping_ratio` (default `0.05`), and `ff_pin_rotor_load_ma_per_m_s2` (default `0.0` = off; live-tunable via `SYNC_TUNE RECOIL_FREQ=... RECOIL_DAMP=... RECOIL_LOAD_FF=...`, MCU command `tmc4671_sync_config_recoil`). Runs a 4-substep Q16.16 2-mass planned belt oscillator driven solely by `leader_target` (`0x68`) already read in `TIM6` (zero extra SPI, zero idle encoder quantization buzz; closed-loop DOB was rejected on 1,000-line encoders due to idle buzz). In 25 kHz coupled simulation this cuts `ff_source: internal` load error by 12.7%–20.2% vs one-mass internal FF (`host_table` still outperforms internal by 3.3×–4.2×). Enforces the same vector burst-current headroom clamp as `ff_accel_ma_per_m_s2`.

See [config/example-awd-ouroboros.cfg](config/example-awd-ouroboros.cfg) for a ready-to-adapt dual-Ouroboros AWD CoreXY template with one-click `AWD_STAGE_*` A/B testing macros, and run the 25 kHz coupled C-in-the-loop simulator before flashing hardware:

```bash
python3 scripts/sim_awd_corexy.py                           # Full 5-suite run (1D, 4-motor 2D CoreXY, 48V bus, faults, advisor)
python3 scripts/sim_awd_corexy.py --faults                  # 5 mandatory C-ISR fault-injection & wraparound checks
python3 scripts/sim_awd_corexy.py --damping                 # Belt-mode ringdown of the cascade, observer damping injection, rotor recoil cancellation (~9 s, not in the default run)
python3 scripts/sim_awd_corexy.py --machines                # Usable accel per machine and drive configuration, machines read from PrintSim specs (not in the default run)
python3 scripts/sim_awd_corexy.py --stretch                 # Belt-stretch compensation with a shortened smoothing window, swept over belt-frequency error (not in the default run)
python3 scripts/sim_awd_corexy.py --feedforward             # What the FOC feedforward needs for stretch compensation: tick rate, look-ahead, two-mass model (not in the default run)
python3 scripts/sim_awd_corexy.py --chain                   # Whole chain on a belt whose frequency changes along the axis, against the toolhead-side recommendation (not in the default run)
python3 scripts/sim_awd_corexy.py --paths                   # Fine detail: whole 2D paths (short segments, zigzag, staircase, notch, small circle) against the toolhead-side recommendation (~3 min, not in the default run)
python3 scripts/sim_awd_corexy.py --paths --second-mode 0.3 # The same with a second mode at 1.4x the belt frequency carrying 30% of the toolhead's motion, plus a two-mode kernel (~15 min)
python3 scripts/sim_awd_corexy.py --recommend --pulley 24 --freq-x 128 --freq-y 98
python3 scripts/analyze_awd_resonances.py --x resonances_x_*.csv --y resonances_y_*.csv
```

*(If you still prefer `sync_mode: torque_mirror`, you can now also set `slosh_damp_gain: 0.25` to add differential `(v_leader - v_follower)` velocity damping inside `TIM6` and stabilize the Leader corner.)*

## $C^4$ Snap-Limited & Robust Differential-Flatness Smoothers (`smooth_flatness` / `smooth_flatness_zvd` / `smooth_flatness_ei`)

`klippy/extras/shaper_defs.py` registers three differential-flatness smoothers directly in Kalico's built-in `INPUT_SMOOTHERS` (and `extruder_smoother.py`):
- **`smooth_flatness`** (degree 6, $t_{\text{sm}} = 0.70 / f_b$): applies $(1 + \frac{2\zeta}{\omega_b}\frac{d}{dt} + \frac{1}{\omega_b^2}\frac{d^2}{dt^2})$ to a $C^2$-smooth sextic bell for maximum corner sharpness (~34% less nozzle corner rounding than `smooth_mzv`, `1.17×` worst-case L1 peak).
- **`smooth_flatness_zvd`** (degree 10, $t_{\text{sm}} = 1.18 / f_b$): applies $L(D)^2$ to the degree-10 bell $\frac{693}{256}(1 - 4\tau^2)^5$ for a ZVD-equivalent double zero—holding residual vibration `< 3.0%` across `±12.3%` of belt frequency (`1.13×` L1 peak). That is far more than a bed needs by the belt-length model (about `±2–5.5%`, see "Usable acceleration" below), and it pays for it in corner rounding.
- **`smooth_flatness_ei`** (degree 10, $t_{\text{sm}} = 1.18 / f_b$): splits the two zero pairs to `f_b / 1.16` and `f_b * 1.16` (`1.09×` L1 peak)—holding residual vibration `< 4.5%` across a full `±20%` span (ideal for wide bed shifts or Y-axis primary + off-center gantry racking split peaks).

```ini
[input_shaper]
shaper_type_x: smooth_flatness_zvd
smoother_freq_x: 123.5
damping_ratio_x: 0.05
shaper_type_y: smooth_flatness_zvd
smoother_freq_y: 105.0
damping_ratio_y: 0.05
```

### Comparing machines (`--machines`)

`scripts/sim_awd_corexy.py --machines` reads machines from PrintSim YAML specs and runs each one as open-loop steppers and as TMC4671 FOC, with and without feedforward, with several smoothers. PrintSim supplies the moving masses, the per-axis stiffness breakdown, the pulley and the motor; the simulator supplies the servo, the firmware sync code and the belt. It reports the highest acceleration at which the toolhead misses a 300 mm/s reversal point by no more than a limit (`--corner-limit`, 100 µm by default) on X and Y, at bed centre and with the belt frequency shifted by `--freq-spread` (±5% by default; ±12.3% before, which lowers every figure).

```
python3 scripts/sim_awd_corexy.py --machines \
    --machine "My 2WD=examples/my_build.yaml" \
    --machine "Same as AWD=examples/my_build.yaml,gantry.drive_mode=awd" \
    --pos-bw 25 --detail
```

- `--machine LABEL=SPEC[,key=value,...]` is repeatable. `SPEC` is absolute or relative to the PrintSim checkout (`--printsim-dir`, `$PRINTSIM_DIR`, default `../printsim`); `key=value` pairs are dotted-path overrides applied to the spec before PrintSim evaluates it. PrintSim results are cached in the system temp folder.
- `--pos-bw` sets the FOC position-loop bandwidth. **The FOC rows depend strongly on it**: at 25 Hz the servo's own lag dominates corner error, at 100 Hz the smoother does. Measure it on the machine before trusting a ranking.
- `--detail` prints the worst corner error and ring at every grid acceleration.

How to read it:

- Corner error is a net figure. Kernel rounding makes the toolhead fall short of a corner; belt (and stepper magnetic-spring) stretch throws it long; the two partly cancel for a conventional smoother. An inverse-model smoother removes the stretch and so keeps its full kernel rounding. With a motor that tracks well, `smooth_mzv` therefore misses a reversal by less than `smooth_flatness_zvd` (about 44 µm against 96 µm at 25,000 mm/s² and 100 Hz with an ideal motor, worst over 150-450 mm/s corners), while `smooth_flatness_zvd` leaves about a quarter of the ringing across the bed.
- The open-loop stepper is ideal (no mid-band resonance, detent torque or microstep error), so its rows are optimistic.
- 2WD FOC feedforward is simulated only: the firmware feedforward step is run per motor inside the simulator, which the firmware cannot do yet.
- One axis at a time; diagonal moves, racking and the second axis are not simulated.
- A single-motor loop is run with no pulley runout. A motor pair keeps the 50 µm opposite-phase runout of the other suites, where it mostly cancels at the toolhead; on one motor it would add a fixed position error unrelated to acceleration.

### Belt-stretch compensation with a short window (`--stretch`)

`smooth_flatness` sends the motor "smoothed path + K × acceleration" with `K = 1 / (2π f)²`, which puts the belt stretch back. With that term present the smoothing window no longer has to be about one belt period long. `--stretch` shortens the window (0.70, 0.55, 0.45, 0.35 belt periods; 0.70 is `smooth_flatness` itself) and reports usable acceleration against `smooth_mzv` on the same machines as `--machines`, for three drives: open-loop steppers, FOC with the firmware feedforward, and FOC with an exact feedforward that exists in the simulator only.

```
python3 scripts/sim_awd_corexy.py --stretch --machine "My 2WD=examples/my_build.yaml" \
    --corner-limit 100 --ring-limit 50 --speed 300 --pos-bw 25
```

- Usable acceleration is the highest one with corner error within `--corner-limit` and ring within `--ring-limit` on X and Y, with the belt frequency off by the column's error in both directions. The error columns stand for how well K is known where the toolhead is: 5% is about one K for the whole bed of an AWD CoreXY (a belt-length model gives 2–5.5%), the smaller ones need K mapped by position, and 12.3% is the wider spread assumed before.
- The "motor accel" column is the kernel's L1 norm: worst-case motor acceleration as a multiple of the toolhead's, reached on back-to-back short moves.
- "Exact feedforward" is a two-mass feedforward at the PWM rate with no tick delay. The firmware feedforward runs at the 1 kHz sync tick from position differences and treats motor and toolhead as one mass.

What it shows on the two default machines (simulator only, not hardware-verified):

- With open-loop steppers or with the exact feedforward, shortening the window raises usable acceleration by several times while the belt frequency is known to a few percent, and by roughly 1.2-1.9× with one frequency for the whole bed. The limit moves from corner rounding to the ringing left by the frequency error.
- With the firmware feedforward as it is, the compensating kernels are worse than `smooth_mzv` (about 0.7-0.9×) at both 25 Hz and 100 Hz position-loop bandwidth: the servo does not follow the sharper motor command. The feedforward, not the kernel, is the gate on FOC.
- Above roughly 100,000 mm/s² a 300 mm/s reversal has acceleration phases shorter than the smoothing window, so the top of the table is not a sustained acceleration; `--speed 500` lowers those figures.
- One belt mode per axis, an ideal open-loop stepper, a linear belt. None of that is settled until it is measured on a machine.

### What the FOC feedforward needs (`--feedforward`)

`--feedforward` takes the "exact feedforward" of `--stretch` apart on the same machines. Each row is one kind of feedforward; the columns are usable acceleration for `smooth_mzv` and for the stretch-compensating kernel at two windows, with the belt frequency 2% and 5% off, plus the peak motor-to-command follow error at 50,000 mm/s².

- **Past targets / one tick ahead.** The firmware differences the sampled position target, so its speed is half a tick old and its acceleration a full tick old before the offset is held for another tick. "One tick ahead" takes speed and acceleration at the middle of the coming tick from planned targets up to one tick ahead.
- **One mass / two-mass.** The firmware sends `(rotor + load) × motor acceleration`. With a pre-lead kernel the motor accelerates much harder than the load, so the right torque is the rotor's own inertia torque plus the belt force of a planned load, which a two-state model at the tuned belt frequency supplies.
- The rows between the first (the real firmware step) and the host table are a simulator-side block with the offsets rounded to the register LSBs.
- **Host table.** A simulated host computes the two-mass feedforward ahead of time and queues it through the firmware's real table code (next section), which the sync tick interpolates at mid-tick. It lands on the "1 kHz, one tick ahead, two-mass" row: about 20 µm follow error on the 2WD stand-in against about 250 µm today. The simulated host is C code inside the simulator, not the Python generator; the generator is tested separately against Kalico's kinematics and smoother code.

What it shows (simulator only, not hardware-verified):

- The 1 kHz tick is not the limit. One tick of look-ahead cuts the follow error on the 2WD stand-in from about 250 µm to about 40 µm, and adding the two-mass model brings it to about 20 µm against 14 µm for the exact feedforward. Usable acceleration with look-ahead and the two-mass model at 1 kHz is within about 10-20% of exact.
- The two-mass model without look-ahead changes nothing, and look-ahead with one mass gets only part of the way (the compensating kernels are then stopped by ringing).
- Read the follow-error column with the usable figures. A feedforward that lags throws the toolhead long, which cancels kernel rounding in the corner metric, so the "past targets" rows at 2-4 kHz can read higher than exact without being better.
- Look-ahead inside the MCU would need planned targets one tick in the future, which the sync ISR does not have: it reads the position target back from the TMC4671. The host does have them, so the feedforward is computed on the host and played back by the MCU (next section).

### Host-computed feedforward table (`ff_source: host_table`, off by default)

The look-ahead, two-mass feedforward above is computed on the host and played back by the MCU. **It has not run on a board, and the firmware has only been compiled for the host test builds.** Treat it as experimental and bring it up with the steps at the end of this section.

```
[tmc4671_sync awd_a_loop]
sync_mode: position_equalizer
ff_source: host_table                # default: internal (the feedforward built into the MCU)
ff_velocity_gain: 1.0                # share of the planned speed sent to 0x67
ff_max_torque_ma: 1000.0             # clamp, trimmed against burst current as before
ff_table_rotor_ma_per_m_s2: 5.9      # rotor inertia: mA per m/s^2 of motor (belt) acceleration
ff_table_load_x_ma_per_m_s2: 2.7     # this motor's share of the X load: mA per m/s^2 of X
ff_table_load_y_ma_per_m_s2: 6.9     # ... and of the Y load
ff_table_belt_freq_x: 128.0          # belt frequency the input smoother is tuned to on X (Hz);
ff_table_belt_freq_y: 98.0           # optional with a [belt_frequency_map], which is then followed
#ff_table_damping_ratio_x: 0.05
#ff_table_damping_ratio_y: 0.05
#ff_table_polarity: auto             # auto | same | opposite, see below
#ff_table_entry_ticks: 1             # sync ticks between entries (1-8)
#ff_table_time_offset: 0.0           # seconds added to every entry time (+/- 5 ms)
#ff_table_recoil_gain: 1.0           # planned two-mass rotor-pinning belt reaction gain (0.0 = rotor-only A/B)
#mode_space_ff: False                # CoreXY mode-space belt-branch decoupling (pair with [belt_frequency_map] corexy_cross_coupling_gain)
#mode_space_belt_share: 0.70         # belt compliance share [-1.0..1.0]; negative flips sign if A/B routing mirrored
```

**What the host does** (`klippy/extras/tmc4671_ff_table.py`). On every motion flush it samples the planned positions of this pair's motor and of the two primary steppers (four samples per sync tick, the same kinematics and input smoother the step generator uses). From those it makes one entry per tick:

- speed offset = planned motor speed × `ff_velocity_gain`, in the `0x67` unit;
- torque offset = `rotor` gain × planned motor acceleration + `load_x` gain × planned X load acceleration ± `load_y` gain × planned Y load acceleration, clamped to the burst-trimmed `ff_max_torque_ma`. On CoreXY the Y term is added for the `stepper_x` belt (x+y) and subtracted for the `stepper_y` belt (x−y); on a Cartesian machine a motor only gets its own axis.
- The planned load accelerations come from a two-mass model per axis (toolhead on the belt spring at `ff_table_belt_freq_*`) driven by the planned motor-side motion. With an inverse-model smoother tuned to the same frequency the planned load does not ring.

Entries are sent on their own command queue, paced so at most about 20 are queued on the MCU. Idle time is not streamed: a stream ends on one zero entry. A planned position that changes faster than three times `max_velocity` is treated as a position jump (homing or `SET_KINEMATIC_POSITION`), not motion: the stream is closed with a zero entry and picked up again behind it. If the generator ever fails it stops itself, the MCU table runs dry and zeroes the offsets, and `DUMP_SYNC` says so; it never raises into motion.

**Gains.** `tmc4671_ff_table.calc_table_gains(mass_x, mass_y, motors_per_belt, rotation_distance, kt, rotor_inertia)` gives the three gains from masses. `rotor + load_x` equals the one-mass `ff_accel_ma_per_m_s2` for a pure X move, so an existing calibration of that value can be split in the ratio of rotor mass (`J / r²`) to load share.

**What the MCU does** (`src/tmc4671_sync.c`).

- `tmc4671_sync_queue_ff oid motor clock vel torque` queues one entry: the planned `0x67` and `0x65` values at MCU clock `clock`. `motor` is 0 for the leader (or symmetric pair in `position_equalizer` when `motor=1` is unused) and 1 for the follower in both `position_equalizer` (dual-table asymmetric `awd_span_weighting` / per-motor cogging LUTs) and `feedforward` modes; `motor=1` is rejected in `torque_mirror` and `motor > 1` is rejected in all modes. Each table holds 31 entries. An entry that is not after the newest queued one, or that finds the queue full, is dropped and counted; it never stops the print.
- `tmc4671_sync_config_fw oid vel_knee slope_q16 max_flux_lsb` configures optional velocity-scheduled negative $i_d$ field weakening into `0x65[15:0]` (default all 0 = off, hard-clamped `<= 1179 LSB`).
- `tmc4671_sync_config_recoil oid w2_q16 damp_q16 gain_q16` configures the optional zero-extra-SPI in-ISR 2-mass planned rotor recoil oscillator for `ff_source: internal` (default all 0 = off, zero ISR overhead).
- `tmc4671_sync_config_ff_table oid enable max_gap_ticks polarity guard_ticks min_delta` selects the source (0 = in-ISR differences, the default), empties the queue and resets the polarity logic.
- Each sync tick in `position_equalizer` mode interpolates linearly between the two entries around the **middle of the tick** (the offset is held for a tick, so mid-tick is the value with no average delay) and writes both motors only when the value changed. The result does not depend on the phase between the entry clocks and the tick, and entries may be up to `max_gap_ticks` (default 16, at most 64) ticks apart.
- **Polarity and the sign guard.** Table values are signed along the planned direction; the drive counts in its own direction. With `ff_table_polarity: auto` the ISR compares the sign of the table speed with the sign of the target delta it measures each tick, plays nothing until four moving ticks agree, then keeps that mapping. Whatever the setting, eight consecutive moving ticks that disagree trip a guard: the offsets are zeroed and the table is ignored until the next `SYNC_START`. `DUMP_SYNC` shows `polarity=` and `GUARD TRIPPED`. `auto` costs the feedforward for the first few ticks of the first move after `SYNC_START`; set `same` or `opposite` (as `DUMP_SYNC` reported) to avoid that.
- The existing clamps still apply to table values: `ff_max_velocity_rpm`, and the torque clamp that the host trims against burst current before every `tmc4671_sync_config_ff` send. `SYNC_START` refuses table torque feedforward when the trim leaves 0, as it does for the built-in one.
- When the table has nothing for a tick (empty, not started, or a gap longer than `max_gap_ticks`), live offsets are written to zero once and no further SPI is used. If the offsets were non-zero at that moment it counts as an underrun. A last entry is held for one tick.
- Offsets are also zeroed and the queue discarded when the mode gate closes (`valid_mode_ticks < 2`) and on `SYNC_STOP`; `SYNC_START` clears the queue and its counters. With the table off, nothing is queued, read or written: zero extra SPI.
- `DUMP_SYNC` prints `Feedforward table:` with queued, applied, underrun and rejected counts, the polarity, and the number of entries the host has sent.
- Bus cost when playing is the same four writes per tick as the built-in feedforward (39.4 µs computed), or fewer when a value repeats. The interpolation adds one 64-bit division per tick, not yet measured on a board.

**Limits.**

- CoreXY and Cartesian only; `SYNC_START` refuses anything else before it changes any state. The Leader must be a `stepper_x*` or `stepper_y*` driver.
- Without a `[belt_frequency_map]` the load models use one belt frequency per axis, although it changes across the bed (about ±12% corner to centre on an AWD CoreXY). With a map they follow it.
- A 2WD machine uses `sync_mode: feedforward` (below); a single motor on a board of its own is not supported.
- About 1000 entries per second per board are sent from Python. That host load, the USB message rate and the alignment of entry clocks with the step stream are unmeasured. `ff_table_entry_ticks: 2` halves the rate.

**2WD: two independent motors (`sync_mode: feedforward`).** On a 2WD CoreXY one board drives the A and the B motor, each under its own STEP/DIR position loop. There is nothing to mirror or equalize, but the feedforward table still needs the sync tick. `sync_mode: feedforward` runs only that:

```
[tmc4671_sync xy]
leader: stepper_x                    # the x+y belt motor
follower: stepper_y                  # the x-y belt motor; "leader" and "follower" are just motor 0 and 1
sync_mode: feedforward
ff_source: host_table                # required in this mode
ff_velocity_gain: 1.0
# ff_table_* options as above; calc_table_gains(..., motors_per_belt=1)
```

- Each motor has its own table, its own learned polarity and sign guard, its own mode gate (`valid_mode_ticks`, target read first and mode second as in the other modes) and its own decimated following-error E-stop (same ±16384-count limit).
- The MCU writes nothing to either drive except its two offsets. The host never changes the second motor's mode, targets or integrators, and `follower_stepper` is refused: both motors keep their own step generation.
- `SYNC_START` refuses two drivers on the same belt (that is a pair: use `position_equalizer`), and keeps the chip-identity check and the burst-current refusal. `DUMP_SYNC` prints one `Feedforward table` line per motor.
- In the simulator the 2WD "host table" row runs through this mode's real ISR.

**First run on hardware, in this order:** (1) build and flash, and check `DUMP_SYNC` ISR duration with `ff_source: internal`; (2) `ff_source: host_table` with `ff_velocity_gain: 0` and all three torque gains 0: the table plays zeros, check `applied` counts up during moves and `underruns` / `rejected` stay 0; (3) `ff_velocity_gain: 1.0` at low speed and low acceleration: check `polarity=` settles and the guard does not trip, and compare motor following error with the built-in feedforward; (4) add the torque gains.

### Scoring the inverse-model smoothers (`SHAPER_CALIBRATE`)

The three `smooth_flatness*` smoothers place exact zeros on the belt resonance, and an exact zero is only as good as the frequency it sits at. `SHAPER_CALIBRATE` and `scripts/calibrate_shaper.py` account for that:

- **Smoothing and suggested `max_accel` are scored on the kernel sent to the motor, as for every other shaper.** The toolhead follows a narrower kernel than the motor for *every* shaper, by the same amount (the belt takes `2/ω_b²` off the second moment), so the motor-side kernels are the like-for-like comparison.
- **Their vibration score is the worst case over a belt-frequency spread**, `±5%` by default (`DEFAULT_INVERSE_MODEL_FREQ_SPREAD`). An exact zero is only as good as the frequency it sits at. At `±5%` single-zero `smooth_flatness` still fits at the peak with a small residual (1.6% on a clean 100 Hz resonance); over `±12.3%` it cannot cover the spread and is rejected.
- **The log reports the motor acceleration overhead** (the kernel's L1 norm, `1.09–1.17×`).

These smoothers are not auto-tuned by default. Name them, and optionally set the spread for every candidate so the comparison is at equal robustness:

```
SHAPER_CALIBRATE AXIS=X SHAPERS=smooth_mzv,smooth_ei,smooth_flatness_zvd,smooth_flatness_ei FREQ_SPREAD=0.05
```

`FREQ_SPREAD` is the `±` fraction the belt frequency varies across the bed (from the 3×3 map). Left unset, it is `0.05` for the `smooth_flatness*` smoothers and `0` for all others, which keeps stock results unchanged.

### Usable acceleration on the toolhead side (`SHAPER_CALIBRATE USABLE_ACCEL=1`)

Stock calibration suggests `max_accel` from the kernel sent to the motor. That cannot reward a kernel that puts the belt stretch back: the stretch term adds `2/ω²` to the motor-side second moment although the belt takes exactly that away again before the toolhead. `USABLE_ACCEL=1` adds a second, toolhead-side recommendation (`klippy/extras/usable_accel.py`). Stock results are not changed by it.

```
SHAPER_CALIBRATE AXIS=Y USABLE_ACCEL=1 [MAPPED_SPREAD=0.03] [BED_SPREAD=0.05] [MAX_MOTOR_ACCEL=2.0]
python3 scripts/calibrate_shaper.py resonances_y.csv --usable_accel --mapped_spread 0.03
```

**The anchor.** `smooth_mzv`, as stock calibration fits it, at its stock `max_accel`, on a bed whose belt frequency is not mapped (`BED_SPREAD`, default ±5%). It scores exactly its stock number; everything else is relative to it.

**How much the belt frequency varies across a bed.** The default of ±5% is a round figure above what a belt-length model gives for a 300 mm CoreXY (PrintSim's belt branches, with the motors and the frame in series): the belt is softest with the toolhead at bed centre and up to 25% stiffer toward the corners on AWD (10% on 2WD), and it is about two thirds of the axis compliance, so the frequency moves by about ±3.5% on AWD with open-loop steppers, ±4.4% with the rotor held (FOC), ±5.5% if the belt were the only thing that gives, and about ±2% on 2WD. Earlier versions assumed ±12.3%, from a belt-only estimate with shorter fixed runs. No measured bed map backs either figure, so measure it (`BELT_STRETCH_CALIBRATE MAP=1`, or resonance sweeps at several positions) and pass `BED_SPREAD` / `FREQ_SPREAD` where it matters.

**The rule.** The usable acceleration of a kernel is the highest one at which it

- rounds a corner no more than the anchor does at its stock recommendation (toolhead-side second moment: the motor-side one minus `2/ω²`, worst case over the frequency error), and
- rings no more, in microns, than the anchor does there (residual vibration × belt stretch, worst case over the frequency error and ±0.02 of damping ratio).

A fixed kernel sees the whole bed spread. `smooth_flatness` sees `MAPPED_SPREAD`, the error a [belt-frequency map](#belt-frequency-map-belt_frequency_map) leaves, because its stretch term follows the map; without a map it sees the whole bed too. Its smoothing window is then chosen for the highest usable acceleration, within `MAX_MOTOR_ACCEL` (the motor acceleration a window may ask for as a multiple of the commanded one, default 2.0).

**What it says on a clean 100 Hz resonance** (synthetic data, damping ratio 0.05; anchor 31,000 mm/s²; bed ±5%):

| Belt frequency known to | Best window (belt periods) | Usable accel | Limited by |
|---|---|---|---|
| ±5% (no map) | 0.75 | 47,300 (1.5×) | ringing |
| ±3% | 0.65 | 60,900 (2.0×) | ringing |
| ±2% | 0.60 | 75,200 (2.4×) | ringing |
| ±1% | 0.60 | 89,900 (2.9×) | rounding (window held by `MAX_MOTOR_ACCEL`) |

On a ±5% bed the stretch-compensating kernel is already ahead of `smooth_mzv` without a map, and a map adds to it. The fixed kernels score below the anchor (`smooth_zv` 0.84×, `smooth_ei` 0.83×, the double-zero `smooth_flatness_zvd` 0.58× because it rounds more). A narrower bed helps the anchor too, so a map buys less than on a wide one: with `BED_SPREAD=0.123` the same rows read 1.1× with no map and 2.9× and 3.2× at ±3% and ±2%. Apply a recommendation with `smoother_window_x` / `smoother_window_y` (below).

These figures assume one belt mode per axis, a linear belt, and a drive that follows its command (see the feedforward sections). They are not measured on a machine. The rule scores corners and reversals; fine detail holds somewhat less and a second resonance can take most of it away (see "Checked on fine detail" and "With a second mode" below).

**Checked against the whole chain in the simulator (`--chain`).** `scripts/sim_awd_corexy.py --chain` takes the recommended window and acceleration and runs them on a belt whose frequency changes by `--freq-spread` (default ±5%) along the axis, with the mapped smoother, the map-following feedforward (through the firmware's real table code on FOC) and the servo. The map is wrong by the stated error in either direction, and each figure is the worst over four bed positions and three corner speeds. "Holds" is the highest acceleration at which corner error and ring are both within 10% + 3 µm of `smooth_mzv` at its stock recommendation on the same belt.

| Y axis, map good to | Predicted | 2WD stand-in, FOC | 2WD stand-in, steppers | AWD preset, FOC | AWD preset, steppers |
|---|---|---|---|---|---|
| no map | 1.26-1.30× | 1.42× | over 1.57× | 1.47× | over 1.63× |
| ±3% | 1.70-1.72× | 1.70× | 1.70× | 1.94× | 1.94× |
| ±2% | 1.98-1.99× | 1.98× | 1.98× | 2.24× | 2.24× |

On these two machines the full simulation holds the predicted gain or a little more. On a ±12.3% bed (`--freq-spread 0.123`) it held 75-100% of it (1.15-1.3× with no map, about 1.7× at ±5%, 1.9-2.6× at ±3%, 2.3-2.7× at ±2%), and a different test machine held only half on its worst axis, limited by a few microns of ring: the prediction is for a drive that follows its command exactly, and the servo and the motor's own compliance add error that grows with acceleration. Read the calibrator's figure as an upper estimate.

**Checked on fine detail (`--paths`).** The rule and `--chain` both test corners and reversals whose acceleration phases are at least as long as the kernel. `scripts/sim_awd_corexy.py --paths` runs whole 2D paths instead: a 20 mm square (the plain corner), a 45° corner, a 2 mm square, a 1 mm zigzag, a staircase of 0.5 mm steps, a 1 mm notch in a wall, a 3 mm circle and a walk of random 0.3-2 mm segments. They are planned the way the host plans them (`square_corner_velocity` 5 mm/s, look-ahead, `minimum_cruise_ratio` 0.5), and both axes go through the kernel and the belt of the axis under test with an ideal motor. The error of a path is the larger of how far the toolhead strays from it and how far any part of it is from where the toolhead went, so a feature that is smoothed away counts. "Holds" is the highest acceleration, in steps of an eighth of the anchor's, before the error first exceeds that of `smooth_mzv` at its stock recommendation on the same path by more than 2% + 1 µm.

| Y axis, map good to | Calibrator | Plain corner | Fine detail, 2WD stand-in | Fine detail, AWD preset | Worst path |
|---|---|---|---|---|---|
| no map | 1.26-1.30× | 1.25-1.38× | 1.25× | 1.12-1.25× | zigzag, 45° corner, random segments |
| ±3% | 1.70-1.72× | 1.75-2.12× | 1.38-1.50× | 1.50-1.62× | notch, staircase |
| ±2% | 1.98-1.99× | 2.12-2.62× | 1.88× | 1.88-2.00× | staircase, random segments |

The ranges cover 150, 300 and 500 mm/s at the default ±5% bed; X gives the same picture (1.12-1.25×, 1.50-1.62×, 1.88-2.00×).

- **Fine detail is the harder test.** Short segments repeat at a rate that rises with acceleration and approaches the belt frequency. A kernel that tolerates a belt-frequency error has to remove motion there in proportion to that error, so the detail is smoothed away. The plain corner holds the calibrator's figure; fine detail holds less.
- **Without a map there is a modest gain**, about 1.25×, close to what the calibrator predicts.
- **A map adds to it, by less than the calibrator says at ±3%.** About 1.4-1.6× at ±3% (the calibrator says 1.7×) and 1.9-2.0× at ±2%.
- **The width of the bed spread decides how much rests on the map.** On a ±12.3% bed (`--freq-spread 0.123`) the unmapped recommendation is worse than `smooth_mzv` on fine detail (0.88×) and the map buys more: 1.4-1.5× at ±5%, 2.1× at ±3%, 2.5-3.0× at ±2%. On a ±3% bed the unmapped recommendation holds 1.4-1.5× and a ±2% map 1.6-1.75×.

Take the smaller of the `--chain` and `--paths` figures as the expectation: about 1.25× without a map, 1.4-1.6× with a map good to ±3% and 1.9-2.0× at ±2%. In absolute terms on Y: the 2WD stand-in goes from 16,000 to about 20,000 with no map, 24,000 (±3%) or 30,000 (±2%); the AWD preset from 28,000 to about 35,000, 42,000 or 53,000. `--paths` has an ideal motor and one belt mode; the drive and a non-linear belt can only lower these.

**With a second mode (`--paths --second-mode SHARE`).** Resonance graphs of stiff machines often show a second peak at about 1.4× the main one (a Monolith AWD testbed at 114 and about 158 Hz, another AWD build at 87.8 and 125.5 Hz, an Annex K3 at 92 and 127 Hz), usually put down to the toolhead rocking on its mount. `--second-mode` puts such a mode behind the belt, at `--second-mode-ratio` (default 1.4) times the belt frequency: the given share of the toolhead's motion reaches it through a second oscillator, the rest directly, for the anchor and the candidates alike. Fine detail, Y axis, ±5% bed, 300 mm/s:

| Map good to | No second mode | 15% share | 30% share | 50% share |
|---|---|---|---|---|
| no map | 1.25× | 1.12-1.25× | 1.12× | 0.88-1.00× |
| ±3% | 1.50× | 1.50× | 1.25-1.38× | 1.00-1.12× |
| ±2% | 1.88× | 1.88× | 1.25-1.75× | 1.00-1.12× |

- **A weak second mode costs little; a strong one becomes the limit.** At a 15% share the figures barely move. At 30% the gain is about 1.1-1.4× and a better map stops paying on the AWD preset. At 50% nothing holds more than 1.1×: the belt-frequency map no longer matters. (On a ±12.3% bed the same shares give about 1.5-1.9× at 30% and 1.1× at 50%.)
- **The anchor gets better, not worse.** The second mode adds stretch that cancels part of `smooth_mzv`'s rounding (its path errors on the AWD preset fall from 30-59 µm to 27-50 µm at a 30% share), so every candidate is measured against a higher bar.
- **A zero pair on each mode is not the answer.** The suite also runs `L1(D)·L2(D)` on the degree-10 bell (the `get_flatness_dual_smoother` form, at its best window): it holds 0.6-0.9×, below the single-mode kernel in every row. It cancels both resonances exactly, but it leads the toolhead by the second mode's whole stretch although only a share of the motion goes through it, which leaves about 40 µm of overshoot at the anchor's acceleration even with both frequencies exact.
- **So measure the second peak before expecting the figures above**, and treat a stiff, balanced toolhead mount as part of the method: the share is set by the hardware.

**Reading the share off a resonance graph.** `scripts/analyze_awd_resonances.py` prints it for each file, from `klippy/extras/ring_analysis.py` (`second_mode_share`):

```
python3 scripts/analyze_awd_resonances.py --y resonances_y_*.csv [--accel-arm 20 --nozzle-arm 55] [--psd-power 1]
```

- **What the graph shows.** The test commands a square-wave acceleration of amplitude `accel_per_hz × f`, so the recorded PSD goes as `f² × |response|²`. `SHAPER_CALIBRATE` and `calibrate_shaper.py` divide it by `f` before fitting, plotting and saving; `TEST_RESONANCES OUTPUT=resonances` does not. The script takes the exponent from the CSV header (shaper columns mean divided) or from `--psd-power`. A simulated sweep through the calibrator's own PSD code reproduces both forms to about 2%.
- **Height against share**, second mode at 1.4× the main one, as a percentage of the main peak:

| Share | Damping 0.03, divided / not | Damping 0.05, divided / not | Damping 0.08, divided / not |
|---|---|---|---|
| 0.15 | 3% / 5% | shoulder only | shoulder only |
| 0.30 | 9% / 12% | 10% / 14% | shoulder only |
| 0.50 | 17% / 24% | 18% / 25% | shoulder / 30% |
| 1.00 | 37% / 52% | 38% / 53% | 42% / 56% |

- **A second peak a tenth as tall as the main one already means a 30% share**, the level at which the better maps stop paying. And no visible second peak proves little: at a damping ratio of 0.05 a share under about 0.17 leaves only a shoulder, and at 0.08 one under about 0.5 does.
- **The height goes with the square of the ratio of the two damping ratios**, so the script fits the second peak's damping from the shape of its top. A 20% error in it moves the share by about 30%. On model data the script lands within about 10% for shares up to 0.6 and reads larger ones about 20% low.
- **Where the accelerometer sits decides what it reads.** For a toolhead rocking as one body the share is proportional to the distance from the rocking axis (for Y, roughly the X rail): zero on the axis, opposite in sign above and below it. The simulator's share is the nozzle's, so either mount the accelerometer at nozzle height or pass both distances (`--accel-arm`, `--nozzle-arm`, signed, same units). An accelerometer on the far side of the axis from the nozzle shows a much taller second peak for the same share.
- **A cross-check.** The model predicts a dip at the second mode's frequency divided by `sqrt(1 − share)`, above the second peak for a share between 0 and 1; the script prints where. A dip there supports the reading.
- **Limits.** The model is the one `--paths --second-mode` uses: the rocking part does not push back on the belt mode, and the toolhead rocks as one body. Read off stored files: an Annex K3 X sweep (92 and 127 Hz, second peak 47% of the main) gives a share above 1 at its accelerometer, and its Y sweep shows no separate peak. On a well-damped Voron Trident (damping ratio above 0.1) the second peaks are only 5-7% of the main one and the reading moves between about 0.1 and 0.4 with small changes to the fit: too weak to read. Neither set of files says where the accelerometer was.

### Belt-frequency map (`[belt_frequency_map]`)

On a CoreXY the free belt lengths change with the toolhead position, so the belt frequency of an axis is not one number. `[belt_frequency_map]` holds a measured grid (up to 8×8; a 3×3 from `TEST_RESONANCES` at nine bed positions is the usual start, and `scripts/analyze_awd_resonances.py` reads such a set):

```
[belt_frequency_map]
x_points: 30, 150, 270
y_points: 30, 150, 270
freq_x: 131.0, 128.0, 131.2,     # first row: y = 30, x ascending
        126.1, 122.4, 126.0,
        130.8, 127.9, 131.1
freq_y: 101.5, 104.0, 101.3,
         96.2,  98.7,  96.0,
        101.4, 103.8, 101.6
#residual_spread: 0.03           # belt frequency error the map leaves (+/- fraction)
```

Between grid points the map interpolates belt compliance (`1/f²`), which is what grows with free belt length. `BELT_FREQUENCY_MAP [X=] [Y=]` reports the mapped frequencies at a position (default: the toolhead). Three things use the map:

- **The smoother.** With `shaper_type: smooth_flatness` the step generator scales the belt-stretch term by `(shaper_freq / f_local)²` at the toolhead position (`klippy/chelper/kin_shaper.c`). The smoothing window and the damping term keep their configured values; the bell the toolhead follows is unchanged, so extruder synchronisation is unaffected. Other smoothers, including `smooth_flatness_zvd` and `smooth_flatness_ei`, do not use the map. Without a map nothing changes and nothing extra is computed.
- **The host feedforward table.** Its load models follow the local frequency, and `ff_table_belt_freq_x/y` become optional.
- **`SHAPER_CALIBRATE USABLE_ACCEL=1`**, which takes `MAPPED_SPREAD` from `residual_spread` and `BED_SPREAD` from the spread of the grid unless they are given.

`residual_spread` is your estimate of what the map leaves: measurement resolution, interpolation between points, and drift with temperature and belt tension. The [pre-print belt-frequency check](#pre-print-belt-frequency-check-belt_frequency_check) catches drift at one position.

**Chamber-temperature compensation (`f_b(T_chamber)`).** Enclosed chambers soften EPDM/fiberglass belts as temperature rises (typically `-0.10` to `-0.25%/°C`, or `-4%` to `-10%` from 25 °C to 65 °C). `[belt_frequency_map]` optionally scales the active grid uniformly per axis via `f_b(x, y, T) = f_b(x, y, T_ref) * clamp(1 + alpha_T * (T - T_ref), 1 - s_max, 1 + s_max)` using `chamber_sensor`, `reference_temp` (default `25.0 °C`), `freq_temp_coeff_x/y` (default `0.0` = off), `max_temp_shift_pct` (default `15.0%`), and `min_update_delta_c` (default `2.0 °C`). Run `BELT_TEMP_CALIBRATE STAGE=COLD` at ambient and `BELT_TEMP_CALIBRATE STAGE=HOT APPLY=1 SAVE=1` after heat-soaking (minimum `10 °C` delta) to fit `freq_temp_coeff_x/y` automatically, and call `BELT_FREQUENCY_MAP UPDATE_TEMP=1` in your print-start macro after chamber soak.

**Smoothing window.** `smooth_flatness` takes its window as an option, in belt periods (default 0.70, range 0.30 to 1.50):

```
[input_shaper]
shaper_type_y: smooth_flatness
shaper_freq_y: 98.7
smoother_window_y: 0.60
```

`SET_INPUT_SHAPER SMOOTHER_WINDOW_Y=0.60` changes it at run time. A shorter window rounds corners less, lets more of a frequency error through as ringing, and raises the motor acceleration (kernel L1 norm: 1.17× at 0.70, 1.64× at 0.60, 2.0× at 0.55, 3.2× at 0.45).

Not hardware-verified. The step generator code was compiled and tested as a small library built from the `klippy/chelper` sources; the full helper library does not build on the development machine, so it has not run inside a live Klipper.

### Measuring on the machine: modes, ringing, and calibration by nulling

Three tools turn the open questions about a machine into measurements. None of them needs new firmware. They were tested against a simulated belt and accelerometer, not on hardware.

**1. Is the Y resonance one mode or two? (`scripts/analyze_belt_modes.py`)** Mount an accelerometer on each end of the X beam, keep the one on the toolhead, and record one sweep with all of them:

```
TEST_RESONANCES AXIS=Y OUTPUT=raw_data CHIPS=beam_left,beam_right,toolhead NAME=modes
python3 scripts/analyze_belt_modes.py /tmp/raw_data_y_beam_left_modes.csv \
    /tmp/raw_data_y_beam_right_modes.csv --toolhead /tmp/raw_data_y_toolhead_modes.csv
```

What the two beam ends share is the gantry translating on the belts (the belt mode); where they differ is the gantry racking; what the toolhead does beyond the beam under it is the toolhead on its carriage (`--toolhead-fraction` says where along the beam it sat). The script lists the peaks of each and gives a verdict. A sensor mounted the other way round is detected from the low end of the sweep, where the gantry is rigid, and flipped. One stretch term cancels one mode, so racking that is both strong (over 15% of the belt mode) and close (within 35%) is the case to know about before relying on compensation for that axis.

**2. How much does a move ring? (`CORNER_RING_TEST`)** With a `[belt_ring_test]` section (and `[resonance_tester]` for the accelerometer):

```
CORNER_RING_TEST AXIS=Y ACCEL=20000,40000,60000
```

runs an accelerate / cruise / stop move per acceleration with the input shaper as configured, and reports the ringing left after the stop in microns, with its frequency and damping. Run it with `smooth_mzv` and with `smooth_flatness` to see on the machine what acceleration is usable. The test speed is chosen so the stop lasts an odd number of half belt periods, where the ringing from the start and the end of the deceleration add instead of cancelling (`SPEED=` overrides).

**3. Calibrate the stretch term by nulling (`BELT_STRETCH_CALIBRATE`).** The ringing a stretch-compensating smoother leaves is proportional to the error of its stretch term and flips sign through zero. A few moves at different settings therefore locate the right one far more sharply than a resonance peak does:

```
BELT_STRETCH_CALIBRATE AXIS=Y ACCEL=20000 [FREQ=98] [SPAN=0.06] [APPLY=1]
BELT_STRETCH_CALIBRATE MAP=1 ACCEL=20000
```

- It sets the axis to `smooth_flatness`, runs the test move at five belt frequencies around the start value (window held constant in time, so only the stretch term changes), fits the null in `1/f²`, then does the same for the damping ratio, and makes one more move at the result to confirm what is left. The configured shaper is restored afterwards unless `APPLY=1`; a result that did not reduce the ringing is never applied.
- On the simulated belt it finds the frequency to about 0.5% and the damping ratio to about ±0.01 from a start 3-5% off, and a second run from its own result lands within about 0.3%.
- A second mode in the record is fitted alongside so it does not pull the null, and is reported: `Another mode keeps ringing: ... um at ... Hz`.
- `MAP=1` repeats the calibration on a grid of bed positions (`x_points` / `y_points` of `[belt_ring_test]`, or those of an existing `[belt_frequency_map]`) and prints a ready-to-paste `[belt_frequency_map]`. A map present during calibration is switched off for the measurement and back on after.

Suggested order on a machine: the mode check first (it says whether Y is worth compensating as it is), then `BELT_STRETCH_CALIBRATE MAP=1` cold, again hot and again after retensioning (how much the map moves is its `residual_spread`), then `CORNER_RING_TEST` across accelerations with each shaper.

### Feedforward acceleration coverage

Torque feedforward is clamped (`ff_max_torque_ma`), so it only covers accelerations up to `clamp / ff_accel_ma_per_m_s2`, divided by two factors: the input smoother's motor acceleration overhead, and `√2` on CoreXY, where a diagonal move puts the whole acceleration on one motor pair. `SYNC_START` and `SYNC_TUNE` warn when `max_accel` is above that figure, and `DUMP_SYNC` prints it as `Feedforward accel coverage`. Above it the feedforward is clipped and the servo following error returns. It is a warning only; `max_accel` is not changed for you.

### Pre-print belt-frequency check (`[belt_frequency_check]`)

Belt tension and temperature move the belt frequency between prints. `BELT_FREQUENCY_CHECK` runs a short sweep (about 12 s per axis) around a stored reference peak and compares the drift with what the active smoother can absorb. It needs `[resonance_tester]` and a toolhead accelerometer.

```ini
[belt_frequency_check]
bed_frequency_spread: 0.05    # +/- fraction the frequency varies across the bed (3x3 map)
#on_fail: error               # or warn
#reference_freq_x / reference_freq_y are written by SAVE=1 + SAVE_CONFIG
```

1. On the tuned machine, at printing temperature: `BELT_FREQUENCY_CHECK SAVE=1`, then `SAVE_CONFIG`.
2. In the print-start macro: `BELT_FREQUENCY_CHECK`.

The allowed drift is the smoother's robust band (`±5%` single-zero, `±12.3%` double-zero, `±20%` split-zero; `±5%` for other shapers) minus `bed_frequency_spread`, never less than `min_allowed_drift` (`2%`). With a `±5%` bed spread, single-zero `smooth_flatness` has only the minimum left for drift, `smooth_flatness_zvd` has `±7.3%` and `smooth_flatness_ei` `±15%`. A drift beyond the allowed value aborts with an error (or only reports with `ON_FAIL=WARN`); beyond half of it, it warns.

The reference is the peak this sweep measured, not the configured smoother frequency: on a closed-loop drive the measured peak is the coupled servo+belt mode, which reads lower than the locked-rotor frequency the smoothers are tuned to. Re-run `SAVE=1` after changing servo gains, belts or tension.

### Guided Commissioning, Semantic Post-Processing & Melt-Zone Extrusion

- **Guided Dual-Ouroboros Commissioning (`[awd_commission]` & `scripts/awd_commission_fit.py`):** Four staged G-code commands (`AWD_COMMISSION_CHECK` → `AWD_COMMISSION_COGGING` → `AWD_COMMISSION_FIT` → `AWD_COMMISSION_REPORT`) verify hardware/SPI/ISR headroom, fit Coulomb+viscous friction, `2f/4f/50f/100f/200f` cogging harmonics, and 6-parameter `PlannedLoad` dynamics, synthesize a 5-point Q3.29-validated `BIQUAD_T` notch under the strict 3.5 A vector burst-current invariant, and write `awd_calibrated.cfg` + a 5-minute verification print coupon (`--coupon`). See [`docs/AWD_COMMISSIONING.md`](docs/AWD_COMMISSIONING.md).
- **Semantic G-code Post-Processor (`scripts/kalico_gcode_postprocess.py`):** Standard-library-only slicer post-processor for OrcaSlicer, Bambu Studio, PrusaSlicer, SuperSlicer, and Cura that maps `;TYPE:` comments to transition-only `SET_PRINT_FEATURE` (or `SET_VELOCITY_LIMIT`) corner-deviation profiles, fits coplanar `G2`/`G3` arcs with exact `< 1e-9 mm` extrusion conservation for Track 5C `shaper_pre_expand`, and injects CPAP `M106` pre-spool lookahead before overhangs and bridges. See [`docs/KALICO_POSTPROCESSOR.md`](docs/KALICO_POSTPROCESSOR.md).
- **Nonlinear `power_law` Pressure Advance & Dynamic Melt-Chamber Flow Cap (`[extruder]` + `[control_mpc]`):** Set `pressure_advance_model: power_law` (`power_law_exponent` in `(0.2, 1.0]`, `linearization_velocity` default `5.0 mm/s`) for $C^1$-smooth shear-thinning PA (`E_pa(v) = k_0 v ((v^2 + v_ε^2)/(v_ref^2 + v_ε^2))^{(n-1)/2}`, exact linear limit at `n = 1.0`). Pair with `melt_zone_steady_flow`, `melt_zone_peak_flow`, and `melt_zone_capacity_mm3` (and runtime `SET_EXTRUDER_FLOW_LIMIT`) to allow short high-flow bursts from the melt-chamber thermal reservoir while smoothly capping sustained extrusion against `[control_mpc]` thermal margin (`get_thermal_margin()`).

## Project Structure
* **`klippy/extras/awd_commission.py`** / **`scripts/awd_commission_fit.py`** — Staged Dual-Ouroboros commissioning suite, offline fitter, and 5-minute verification coupon generator ([`docs/AWD_COMMISSIONING.md`](docs/AWD_COMMISSIONING.md)).
* **`scripts/kalico_gcode_postprocess.py`** — Zero-dependency slicer post-processor for `;TYPE:` feature profiles, `G2`/`G3` arc fitting, and CPAP pre-spool lookahead ([`docs/KALICO_POSTPROCESSOR.md`](docs/KALICO_POSTPROCESSOR.md)).
* **`klippy/extras/belt_frequency_check.py`** — `BELT_FREQUENCY_CHECK` & `BELT_TEMP_CALIBRATE`: pre-print belt-frequency drift check and two-point chamber-temperature coefficient calibration.
* **`klippy/extras/tmc4671_sync.py`** — Klipper Python module. Parses the `[tmc4671_sync ...]` config, validates OIDs, computes the trajectory decimation, and dispatches the C-level sync configuration / start / stop / pause / resume commands.
* **`klippy/extras/kalico_follower_stepper.py`** — Optional follower stepper wrapper. Registers the follower MCU stepper under its normal name while allowing `tmc4671_sync.py` to unlink its trapq during active sync.
* **`src/tmc4671_sync.c`** — MCU C-module. Owns `TIM6_DAC_IRQHandler` (the hardware-timer ISR), the torque mirror, the decimated trajectory loop, the mode-second safety clamp, the following-error E-stop, and the per-fire `timer_read_time()` instrumentation used by `DUMP_SYNC`.
* **`src/spicmds.c`** / **`spicmds.h`** — Modified Klipper hardware SPI drivers containing the 500 ns split-transfer implementation for TMC4671 reads, plus the global `kalico_spi_active` lock that prevents host-vs-ISR bus collisions.
* **`klippy/extras/tmc4671.py`** — Core TMC4671 host driver and source of truth for the AWD build. Supplies SPI accessors used by `tmc4671_sync.py`, keeps `get_status()` zero-SPI, and exposes live current reads only for explicit tuning/alignment paths.
* **`klippy/extras/shaper_defs.py`** / **`klippy/extras/extruder_smoother.py`** — Registers the $C^4$ snap-limited differential-flatness smoother (`smooth_flatness`) in Kalico's built-in `INPUT_SMOOTHERS`.
* **`test/test_tmc4671_sync_config.py`** / **`test/test_smooth_flatness.py`** — Host-compiled C unit tests exercising `src/tmc4671_sync.c` (equalizer math + STM32H7-stubbed `TIM6_DAC_IRQHandler`) and `klippy/chelper/integrate.c` (`smooth_flatness`).
* **`AGENTS.md`** — Architectural rules, TMC4671 silicon invariants, and verification commands. **Read this before modifying anything in this module.**
* **`docs/AWD_ARCHITECTURE_HANDOFF.md`** — Full architecture handoff, research findings, open caveats, and code-review checklist.
* **`docs/AWD_UPGRADE_ROADMAP.md`** — Hardware-agnostic staged upgrade roadmap (Stages 0–5) with mechanical, dynamic, and capability prerequisites for each feature.
