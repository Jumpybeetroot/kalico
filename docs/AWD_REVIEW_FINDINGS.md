# AWD Closed-Loop FOC — Code Review Findings

**Reviewed at:** `feat/awd-equalizer-and-flatness` @ `a82e29d9` (2026-11-24). Line numbers in findings 1–9 refer to that commit.
**Findings 10–15 added:** 2026-11-29, from a read-only comparison with the FOCI firmware and the APEX driver. Their Kalico line numbers refer to `6aad0444` plus the uncommitted edits in the working tree that day. Several of findings 1–9 have since been fixed; see `AGENTS.md` §3 for the current rules.
**Audience:** an agent picking up fixes. Read `AGENTS.md` first; its invariants still apply to every change below.

## How to use this document

- Each finding is self-contained: location, what goes wrong, evidence, confidence, how to confirm, suggested fix.
- **Nothing here was verified on hardware.** Every finding comes from reading the code. Confidence levels say how sure the reading is, not that the fault was observed.
- Findings marked **Owner decision** change documented behaviour or a bench-validated path. Do not implement those without asking the repo owner.
- Findings 1 and 2 are independent of each other and of everything else. Findings 3–5 all touch `klippy/extras/tmc4671_sync.py` and should land one at a time.

## What was checked and what was not

| Item | Result |
|---|---|
| `test/test_tmc4671_sync_config.py`, `test/test_smooth_flatness.py` | 17 passed |
| `py_compile` on the six files listed in `AGENTS.md` §4 | OK |
| `git diff --check` against `bleeding-edge-v2` | Clean |
| Firmware build for STM32H723 | Not run |
| Any behaviour on real hardware | Not run |
| FOCI source, 7 repos (findings 10–15) | Read only; nothing built, flashed or run |
| TMC4671 datasheet (findings 11, 13, 14, 15) | Read 2026-11-29: Analog Devices `TMC4671 Data Sheet`, IC Version V1.3, document 19-101065 Rev 1 (02/24), 153 pages. Figures 32 and 36 were viewed as images, not only as text. kalico#1's notes also cite a Trinamic "Rev 2.08" (2022-07-26); no copy of that revision was found on the review machine, so every page and figure number cited in this document is ADI Rev 1 (Rev 2.08 numbers appear only where kalico#1's history is described). |

`pytest` is not installed in the system Python on the review machine. The tests were run with:

```bash
uv run --no-project --with pytest python -m pytest --noconftest test/test_tmc4671_sync_config.py test/test_smooth_flatness.py -q
```

**Reconciliation check (2026-11-29).** After merging kalico#1 into `feat/awd-equalizer-and-flatness`, the AWD tests were run both ways:
- With the project venv, which has PrintDB installed (`AGENTS.md` §4): `test/test_tmc4671_sync_config.py`, `test/test_smooth_flatness.py`, `test/test_awd_host_boot.py` and `test/test_tmc4671_sync_safety.py` all pass.
- With the `uv` command above (no PrintDB): the same files pass except `test_printdb_hardware_specs_and_physics_constants`, which imports `printdb` and fails without it.
- The full `test/` suite was not run: klippy's chelper needs `sys/prctl.h`, which macOS does not have. Nothing was built for, flashed to or run on hardware.

## Summary

| # | Finding | Severity | Confidence | Owner decision |
|---|---|---|---|---|
| 1 | TIM6 fires at 2× the configured `sync_rate` | High | High | No |
| 2 | Biquad coefficients written to wrong sub-addresses | High | High | No |
| 3 | `SYNC_START` / `SYNC_STOP` do not wait for motion to finish | High | Medium-high | No |
| 4 | Host `RESTART` leaves the TIM6 loop running | Medium | Medium-high | No |
| 5 | Motor disable/enable during active sync is unhandled | Medium | Medium | Yes (choice of policy) |
| 6 | `torque_mirror` start seeds the leader target from zero | High if real | Medium | Yes |
| 7 | Pause windows last a host round trip, three per second per driver | Medium | High | Yes |
| 8 | Equalizer follower target lags by speed × half a sync period | Medium | Medium | Yes |
| 9 | Smaller items (single sync per MCU, no shutdown handler, hardcoded stiffness, docs, tests) | Low | High | No |
| 10 | SPI runs at 4.06 MHz, not the configured 8 MHz | Medium | High | Yes (fix touches shared H7 clock code) |
| 11 | BIQUAD_V filters *measured* velocity; `AGENTS.md` §3.G says the opposite. BIQUAD_T placement is as we assumed. | Medium | High (datasheet Figure 36) | Yes (changes `AGENTS.md` §3.G) |
| 12 | Ouroboros enable pins may be active-high; our configs invert them | High if real | Medium | No |
| 13 | Torque feedforward clamp ignores the torque limit; the chip adds the offset after the limiter | Medium | High (datasheet Figure 32) | Yes (choice of headroom policy) |
| 14 | No runtime hardware fault path or chip-reset check during sync | Medium | High | Yes (STATUS pin is shared with homing) |
| 15 | Smaller items from the FOCI comparison (PI type, PWM, brake, don't-copy list) | Low | High | No |

---

## 1. TIM6 fires at twice the configured `sync_rate`

**Location:** `src/tmc4671_sync.c:398`

```c
TIM6->PSC = (get_pclock_frequency((uint32_t)TIM6) / 1000000) - 1; // 1MHz tick
```

**What goes wrong:** the prescaler is computed from the APB1 peripheral clock, but TIM6 is clocked at twice that. The timer ticks at 2 MHz, not 1 MHz, so the ISR runs at 2× `sync_rate`.

**Evidence:**
- `src/stm32/stm32h7.c:21` defines `FREQ_PERIPH` as `CONFIG_CLOCK_FREQ / 4`, and `get_pclock_frequency()` (line 71) returns it unconditionally.
- `clock_setup()` in the same file sets `HPRE` to /2 and `D2PPRE1` to /2 (lines ~180–184). `RCC_CFGR.TIMPRE` is never written, so it stays 0.
- With `TIMPRE = 0` and an APB prescaler of /2, STM32H7 timer kernel clocks run at 2× PCLK.
- `src/stm32/hard_pwm.c:322-324` already compensates for exactly this: `if (pclock_div > 1) pclock_div /= 2; // Timers run at twice the normal pclock frequency`.

**Consequences:**
- Equalizer bandwidth is double the configured `equalizer_bandwidth_hz`, because `calc_equalizer_params()` assumes `sync_rate` ticks per second.
- `DUMP_SYNC` reports `budget = 1e6 / sync_rate` µs, which is twice the real period.
- The README's "validated to 10 kHz" figure would really be 20 kHz, and the host's `sync_rate` ceiling of 10000 allows a 50 µs period.

**How to confirm:** start sync, wait a timed 10 s with no host register access, run `DUMP_SYNC_<NAME>`. `Cycles` should be about `sync_rate × 10`; this finding predicts about `sync_rate × 20`.

**Suggested fix:**
- Compute the timer clock the way `hard_pwm.c` does: double the pclock when `CONFIG_CLOCK_FREQ / pclk > 1`.
- `PSC` is a buffered register. Either generate an update event (`TIM6->EGR = TIM_EGR_UG`) and clear `SR` before enabling the interrupt, or accept one short first period. Also reset `TIM6->CNT` on start.
- Extend the ISR test: the mock at `test/test_tmc4671_sync_config.py:215` returns a pclock but nothing asserts on `mock_tim6.PSC` / `ARR`. Add an assertion for a known `rest_ticks`.
- After the fix, existing configs run at half their previous real rate. Update the rate tables and ISR-cost numbers in `README_AWD.md` and say so in the commit message.

---

## 2. Biquad coefficients are written to the wrong sub-addresses

**Location:** `klippy/extras/tmc4671.py:1725-1731` (`enable_biquad`)

```python
for o,i in enumerate(biquad):
    self.mcu_tmc.tmc_spi.reg_write(reg+1, addr-6+o)
    self.mcu_tmc.tmc_spi.reg_write(reg, i)
```

**What goes wrong:** `addr` is the ENABLE sub-address. `addr-6+o` for `o = 0..4` yields offsets 1, 2, 3, 4, 5 relative to the block. The file's own register map (lines 196–219) puts the coefficients at 1, 2, 4, 5, 6: there is a gap at 3.

`biquad_tmc()` (line 967) returns `(a1, a2, b0, b1, b2)`, so:

| Value | Written to | Should be |
|---|---|---|
| `a1` | A_1 | A_1 |
| `a2` | A_2 | A_2 |
| `b0` | reserved sub-address 3 | B_0 |
| `b1` | B_0 | B_1 |
| `b2` | B_1 | B_2 |
| — | B_2 never written | — |

**Consequences:** every filter configured through `_setup_filter()` or `SET_TMC_BIQUAD_FILTER` has the wrong numerator. This applies to all four biquads (X, V, T, F) and blocks the planned depth-limited `BIQUAD_T` notch.

**Provenance:** the line arrived with the driver import (`0cf85ddc`), not with this branch.

**How to confirm:** configure any filter, then read back the five coefficient fields with `DUMP_TMC` (the `filters` dump group, line 869) and compare to `biquad_tmc()` output.

**Suggested fix:**
- Write each coefficient by explicit offset (`addr-6, addr-5, addr-3, addr-2, addr-1`), or better, by register name (`CONFIG_BIQUAD_T_A_1`, …) through `self.mcu_tmc.set_register`.
- Using `set_register` also fixes a second problem: `enable_biquad` and `disable_biquad` (line 1733) call `tmc_spi.reg_write` directly, bypassing both the driver mutex and the `tmc4671_sync` pause wrappers. That violates `AGENTS.md` §3.B during active sync, on exactly the multiplexed `0x4E`/`0x4D` sequence the rule exists for.
- `cmd_SET_TMC_BIQUAD_FILTER` (line 2460) calls `toolhead.dwell(0.2)` after the write. `AGENTS.md` §3.G requires `toolhead.wait_moves()` before it. Add that in the same change.
- Add a unit test that feeds a known coefficient tuple and asserts the (sub-address, value) pairs written.
- The post-quantization validator described in `AGENTS.md` §3.G and the handoff doc does not exist yet. That is separate, already-planned work.

---

## 3. `SYNC_START` / `SYNC_STOP` do not wait for motion to finish

**Location:** `klippy/extras/tmc4671_sync.py:469-533` (`cmd_SYNC_START`), `:443-467` (`cmd_SYNC_STOP`); `klippy/extras/kalico_follower_stepper.py:78`

**What goes wrong:** the only motion-related call on either path is `toolhead.flush_step_generation()` inside `set_sync_engaged()`. That flushes lookahead and generates steps; it does not wait for queued steps to execute on the MCU. Both commands then act immediately.

**On start (`position_equalizer`):**
- `pos_offset` is latched from two separate host reads (leader `PID_POSITION_TARGET`, then follower `PID_POSITION_ACTUAL`, lines 506–508), each a USB round trip.
- If the axis is still moving, the two reads are milliseconds apart. At 300 mm/s, 5 ms is 1.5 mm of baked-in offset.
- The trim clamp is ±0.30 mm by default, so the equalizer cannot remove it. The result is a permanent position fight between the two motors.
- `AGENTS.md` §3.F says the latch happens while stationary; nothing enforces it.

**On stop:**
- `tmc4671_sync_stop` is sent immediately, which disables TIM6.
- Queued leader steps keep executing. In `position_equalizer` the follower holds its last target while the leader moves away.
- The following-error E-stop lives in the TIM6 ISR, so it is off at that point.

**How to confirm:** read the two functions; there is no `wait_moves()` call. On a bench, run `G1 X100 F18000` followed immediately by `SYNC_START_<NAME>` in one macro and compare `pos_offset` across runs.

**Suggested fix:** call `self.printer.lookup_object('toolhead').wait_moves()` at the top of both commands, before `set_sync_engaged()` and before any register access. Consider also refusing to start if leader and follower velocity are not near zero.

---

## 4. Host `RESTART` leaves the TIM6 loop running

**Location:** `klippy/extras/tmc4671_sync.py:383-399` (`handle_disconnect`)

**What goes wrong:**
- `handle_disconnect` tries to send `tmc4671_sync_stop` and disarm the follower.
- The MCU object registers its own `klippy:disconnect` handler earlier (`klippy/mcu.py:843`), and handlers run in registration order, so the serial link is already closed. The send fails and the `except Exception: pass` hides it.
- A plain `RESTART` does not reset the MCU when the config CRC is unchanged. The MCU stays configured and TIM6 keeps firing.
- The new host session starts with `_is_sync_active = False` and no wrappers installed.

**Consequences:**
- `tmc4671.py` `_init_registers()` runs its full register dump with no pause wrappers while the ISR is live, breaking `AGENTS.md` §3.B.
- The follower is left in whatever state sync put it in (torque mode in `torque_mirror`; zeroed integrators in `position_equalizer`, with the saved values lost).
- A second `SYNC_START` calls `command_tmc4671_sync_start`, which resets counters and accumulators while TIM6 is still enabled.

The same applies when the host process dies or is killed.

**How to confirm:** read `mcu.py` `_connect` / `_send_config` to verify the already-configured path; then on a bench start sync, issue `RESTART`, and run `DUMP_SYNC` twice to see whether `Cycles` is still advancing.

**Suggested fix:**
- In `handle_mcu_identify`, register a restart-time stop: `mcu.add_config_cmd("tmc4671_sync_stop oid=%d" % self.sync_oid, on_restart=True)`. Check that this fork's `add_config_cmd` supports `on_restart`.
- In `command_tmc4671_sync_start` (`src/tmc4671_sync.c:88`), call `stop_awd_hardware_engine()` before zeroing state so a start is always atomic with respect to the ISR. This is the "start/stop atomicity" item on the handoff doc's reviewer checklist.
- On reconnect in `position_equalizer`, the follower's `PID_POSITION_I` / `PID_VELOCITY_I` come back from config via `_init_registers()`, so no extra restore is needed there.

---

## 5. Motor disable/enable during active sync is unhandled

**Location:** `klippy/extras/tmc4671.py:1738-1757` (`_do_enable`, `_do_disable`); no corresponding handler in `klippy/extras/tmc4671_sync.py`

**What goes wrong:** every `[tmc4671]` object registers a stepper-enable callback. `tmc4671_sync` does not listen for enable changes, so `M84` or an idle timeout during active sync produces states the sync module does not know about.

- **On disable:** both drivers go to `MODE_MOTION = stopped`. The mode gate closes, which is safe.
- **On re-enable of the follower:** `_do_enable` writes `PID_POSITION_TARGET = PID_POSITION_ACTUAL` and `MODE_MOTION = position`. In `torque_mirror` that silently takes the follower out of torque mode. Its trapq is still unlinked, so it holds position while the leader moves, and the ISR's `0xE4` writes are ignored.
- **If the follower is not re-enabled:** its trapq is unlinked, so it generates no steps. If enabling is driven by step activity in this fork, the follower stays disabled and the axis runs on one motor with no warning.

**Confidence note:** the `_do_enable` behaviour is certain. Which of the two re-enable outcomes happens depends on how this fork's `stepper_enable` treats a stepper with no trapq; that was not traced.

**How to confirm:** start sync, `M84`, move the axis, then `DUMP_TMC` the follower's `MODE_MOTION` and check its enable pin.

**Suggested fix (owner decision on policy):**
- Either run the `SYNC_STOP` sequence automatically when the leader or follower is disabled (register a state callback on both enable lines, or handle `stepper_enable:motor_off`), and require an explicit `SYNC_START` afterwards;
- or make `SYNC_START` re-arm on enable. The first option is simpler and safer.

---

## 6. `torque_mirror` start seeds the leader target from zero — Owner decision

**Location:** `src/stepper.c:505-514`, `src/tmc4671_sync.c:347-368`, `klippy/extras/tmc4671_sync.py:495-500`

**What goes wrong:**
- `SYNC_START` sends `stepper_zero_awd_position`, which sets `absolute_target_position = 0`.
- On each trajectory tick the ISR writes that raw step counter to the leader's `PID_POSITION_TARGET` (`0xE8`).
- Before sync, the leader's target was encoder-based: `_do_enable` sets it to `PID_POSITION_ACTUAL` (`tmc4671.py:1742`), and hardware STEP/DIR has been incrementing it since.
- So the first ISR write replaces the target with a value near zero. If the leader is not at position ≈0, that is either a jump of up to 16384 counts or an immediate following-error E-stop.

`PID_POSITION_ACTUAL` is zeroed only during alignment (`tmc4671.py:1941-1942`, `2018-2019`), so this would be invisible if sync is started straight after alignment, or on a bench without motors.

**Second issue on the same path:** the ISR writes step counts unscaled, while hardware STEP pulses add `STEP_WIDTH` counts each (`StepHelper`, `tmc4671.py:1183-1204`). The two agree only when `full_steps_per_rotation × microsteps = 65536` (`STEP_WIDTH = 1`). Nothing validates that.

**Confidence note:** medium. `torque_mirror` is described as bench-validated, so there may be a start procedure that makes this safe. Ask the owner how `SYNC_START` is used in `torque_mirror` before changing anything.

**How to confirm:** home, move away from zero, `DUMP_TMC` the leader's `PID_POSITION_TARGET`, then `SYNC_START` in `torque_mirror` and watch for a jump or shutdown.

**Possible fixes:**
- Pass the leader's current `PID_POSITION_TARGET` to the MCU at start and have the ISR write `offset + steps × step_width`; or
- stop writing `0xE8` in `torque_mirror` altogether, let hardware STEP/DIR own the leader target, and read `0x68` for the error check as `position_equalizer` already does.

---

## 7. Pause windows last a host round trip — Owner decision

**Location:** `klippy/extras/tmc4671_sync.py:291-343` (wrappers), `klippy/extras/tmc4671.py:1255-1290` (`TMCErrorCheck`), `src/tmc4671_sync.c:134-146` and `:202`

**What goes wrong:**
- Each wrapped register access sends `tmc4671_sync_pause`, performs a query, waits for the reply, then sends `tmc4671_sync_resume`. The ISR drops every frame in between. That is a full USB round trip plus host scheduling, typically around a millisecond and occasionally much more.
- `TMCErrorCheck._do_periodic_check` runs every second while a driver is enabled and makes three accesses to `STATUS_FLAGS`. With two drivers per pair that is six pauses per second during every print.
- In `torque_mirror` the ISR is the only writer of the leader's position target, so the leader's target freezes for each pause and then steps forward.
- In `position_equalizer` the follower's target freezes instead.
- There is no timeout. If the host hangs or dies between pause and resume, sync stays paused indefinitely.

`README_AWD.md:98` says the wrappers add "a few microseconds of latency per host transaction". That is not accurate.

**How to confirm:** add a `paused_count` counter in the ISR's paused branch and report it in `DUMP_SYNC`; compare against `Cycles` during a print.

**Options (each changes `AGENTS.md` §3.B, so ask first):**
- Pause only for multiplexed sub-register accesses (`name_to_reg[reg_name][1] is not None`). Single-transaction accesses such as `STATUS_FLAGS` are already protected by `kalico_spi_active`, at the cost of one dropped frame.
- Add an MCU command that performs the address write and data access back to back inside one command, so no host round trip sits inside the critical section and pause/resume is unnecessary.
- Add an MCU-side auto-resume after N paused ticks.
- At minimum, add the `paused_count` telemetry and correct the README.

---

## 8. Equalizer follower target lags the leader — Owner decision

**Location:** `src/tmc4671_sync.c:223-268`

**What goes wrong:** in `position_equalizer` the follower's target is a sampled copy of the leader's target, refreshed once per TIM6 tick. On average the follower's target is behind by speed × (half a tick + SPI latency).

- At 300 mm/s and a true 1 kHz rate that is about 0.15 mm, plus a sawtooth of the same size.
- The follower's position and velocity integrators are zeroed during sync, so a steady position error becomes a steady torque.
- The equalizer sees that as torque mismatch and trims it out, then has the wrong trim when the axis decelerates. It chases this on every speed change.
- At roughly 600 mm/s the lag reaches the default ±0.30 mm clamp.

Finding 1 means current builds run at twice the configured rate, which halves these numbers until that is fixed.

**Confidence note:** the lag follows directly from the structure. The size of the torque effect depends on the real position-loop stiffness and was not measured.

**How to confirm:** log `Equalizer Trim` from `DUMP_SYNC` during constant-speed moves at several speeds; this predicts trim proportional to speed, with sign following direction.

**Possible fixes:** velocity feedforward to the follower via `0x67` (already planned as P2 in the handoff doc), or first-order extrapolation of the leader target inside the ISR from its per-tick delta. The handoff doc's planned "freeze integration above a velocity threshold" would hide the symptom in the trim but not remove the torque fight.

---

## 9. Smaller items

**Single sync instance per MCU.** `sync_global` (`src/tmc4671_sync.c:55`) is one pointer, overwritten by each `config_tmc4671_sync`. `command_tmc4671_sync_start` sets `rest_time` on the looked-up instance, but `configure_awd_hardware_engine()` and the ISR use `sync_global`. Two `[tmc4671_sync]` sections on one MCU therefore start the wrong instance, possibly with `rest_time = 0` (clamped to a 10 µs period). The host should reject a second section on the same MCU. The target hardware has one pair per MCU, so this only bites on misconfiguration.

**No shutdown handler.** `src/tmc4671_sync.c` has no `DECL_SHUTDOWN`. After an MCU shutdown, TIM6 keeps running SPI traffic and safety depends on the enable pins dropping. Add a shutdown handler that stops TIM6. This also sidesteps `kalico_spi_active` being left non-zero when a shutdown unwinds out of an SPI transfer.

**Hardcoded loop stiffness.** `calc_equalizer_params()` uses `position_stiffness_lsb_per_count = 6.25` (`tmc4671_sync.py:51`) with no config option. `equalizer_bandwidth_hz` is only accurate for the one PID tune that matches. Derive it from the follower's configured `PID_POSITION_P` × `PID_VELOCITY_P`, or expose it.

**Duplicated `rotation_distance`.** `[tmc4671_sync]` has its own `rotation_distance` defaulting to 40. A 24T-pulley machine that omits it gets a trim clamp 20% off. Read it from the follower stepper instead.

**Documentation mismatches:**
- `README_AWD.md:90` and `:151` say the 16384-count E-stop threshold is about 163 mm, assuming 4000 counts/rev. Position registers are 65536 counts/rev (`AGENTS.md` §3.D), so it is 0.25 rev, or 10 mm at `rotation_distance = 40`.
- `README_AWD.md:192` and the `get_flatness_smoother` docstring claim peak motor acceleration ≤ 1.0×. `docs/AWD_ARCHITECTURE_HANDOFF.md:87` measures an L1 norm of 1.169.
- `(1 - 4τ²)³` is a degree-6 polynomial; "septic" should be "sextic" throughout.
- `README_AWD.md:13` says the follower "permanently" enters torque mode; that is true only for `torque_mirror`.
- `README_AWD.md:98` — see finding 7.

**Test gaps:**
- TIM6 prescaler and period are never asserted (finding 1).
- The `torque_mirror` ISR branch, including the slosh-damper reads and the trajectory write, has no ISR-level test.
- Host `SYNC_START` / `SYNC_STOP` / disconnect sequences and their rollback paths are untested; a fake `mcu_tmc` would cover them.
- `test_smooth_flatness_compiles_and_integrates_in_chelper_c` uses a parabola with the `t_offs` shift applied, so its expected value depends only on even moments. It cannot detect a flipped sign on the damping term. A velocity-step input across two moves would.

---

## Findings 10–15: FOCI and APEX comparison (added 2026-11-29)

**Sources:**
- **FOCI** ([foci.rs](https://foci.rs), [github.com/foci-rs](https://github.com/foci-rs)): open-source (MIT/Apache-2.0) Rust/RTIC firmware that replaces the MCU firmware on TMC4671 boards. It has a port for the Ouroboros (STM32H723, two channels), so it is a second implementation on our exact board. It is alpha software. Paths below are `<repo>/<path>` at these commits: `foci-tmc4671@fc73bab`, `foci-firmware@f76f8a6`, `ouroboros-fw@1c19dcf`, `foci-tune@6077d45`, `klipper-foci@5fa7ff6`, `foci@5d756f9` (site docs).
- **APEX** (Hatchett Systems, sold by Excit3D, closed source): a single-motor FOC driver. There is no code to read; the information comes from the Monolith Discord thread and the shop page, saved in the PrintSim Discord KB under the topics `apex-foc-driver-specs`, `apex-foc-architecture`, `apex-foc-bed-test` and `foc-bandwidth-honk`.

**What neither project has:** any AWD, gantry, leader/follower or torque-sharing logic. FOCI's two channels run independently. FOCI also cannot coexist with our `TIM6` ISR, because it replaces the whole MCU firmware. So everything below is a cross-check or an idea, not code to port.

---

## 10. SPI runs at 4.06 MHz, not the configured 8 MHz

**Location:** `src/stm32/stm32h7.c:21`, `:71-73`, `:129`, `:179`; `src/stm32/stm32h7_spi.c:69-72`

**What goes wrong:**
- The SPI1/2/3 kernel clock is `pll1_q_ck`. Line 179 writes `RCC->D2CCIP1R` whole (for FDCAN), which leaves `SPI123SEL = 0`, i.e. `pll1_q_ck`. Line 129 sets PLL1Q to `FREQ_PERIPH` = 520 MHz / 4 = 130 MHz.
- `spi_setup()` only divides by powers of two, and picks the largest divider whose rate does not exceed the request. 130 MHz / 16 = 8.125 MHz is just over 8 MHz, so it falls to /32 = **4.0625 MHz**.
- No power-of-two divider of 130 MHz lands on 8 MHz or anything between 4.06 and 8.

**Consequences:**
- Every SPI frame in the `TIM6` ISR takes about twice as long as our docs assume. The ISR budget, the `sync_rate` ceilings and the "~28 µs" torque-only fire in `README_AWD.md:49-53` need re-measuring at the real rate.
- `README_AWD.md:74` and the `spi_speed: 8000000` comment in `config/example-awd-ouroboros.cfg:72` describe a speed the bus never reaches.
- The 500 ns read pause (`AGENTS.md` §3.A) is still required at 4 MHz, so nothing breaks; it is a performance and documentation error.

**Evidence from FOCI:** `ouroboros-fw/src/board_init.rs:105-129` documents the same problem ("520 = 8 × 65 with 65 odd, so no DIVQ yields a multiple-of-8 MHz kernel") and fixes it with PLL2: 25 MHz HSE / 5 × 96 / 15 = 32 MHz on `PLL2_P`, selected by `SPI123SEL`, then /4 = exactly 8 MHz.

**How to confirm:** put a scope or logic analyser on SCK (PB13) during `SPI_TEST`. This finding predicts about 4.06 MHz.

**Suggested fix (owner decision; the clock code is shared by every H7 board):**
- Either configure PLL2 for a 32 MHz SPI kernel as FOCI does: set `SPI123SEL` to `PLL2_P` alongside `FDCANSEL` instead of overwriting `D2CCIP1R` at line 179, and make `get_pclock_frequency()` return 32 MHz for SPI1/2/3. FOCI's dividers assume a 25 MHz crystal (`CONFIG_CLOCK_REF_FREQ`); other crystals need other values.
- Or keep 4.06 MHz and correct the README numbers, the ISR budget and the example config comment.

**Owner decision (2026-11-29):** keep the SPI bus at 4.06 MHz for now and correct the docs: the README speed and ISR timing budget, and the `spi_speed` comment in the example config. Don't change the shared H7 clock code. PLL2 stays available as a later speed-up if the ISR budget gets tight.

**Status (2026-11-29, reconciled): docs corrected, not measured.** Fixed in kalico#1 (`85c046ef`); the merge keeps that version and makes the rest of the docs agree with it.
- `README_AWD.md` states the 4.0625 MHz bus rate and why, and replaces the old "~28 µs" figure with per-fire bus times computed at 4.0625 MHz. These are lower bounds with driver overhead not included: 30.5 µs for a plain `torque_mirror` fire, 51.2 µs for a `position_equalizer` fire, +20.7 µs for the decimated following-error check, and +39.4 µs with both feedforward terms on.
- The documented ceiling drops from 10000 Hz to 5000 Hz: at 10 kHz, `position_equalizer` with both feedforward terms needs 111 µs per 100 µs period. The host still accepts `sync_rate` up to 10000; changing that limit would be a code change and was not made.
- The "≤ 60 µs" stress-test pass criterion is replaced, because `position_equalizer` cannot meet it at 4.0625 MHz. The bring-up checklist's 65 / 80 / 100 µs marks were below the computed bus time for the same reason; they now follow the same rule (at most half the budget, close to the computed per-fire figure).
- The example config's `spi_speed` comment and header give the real rate. `spi_speed: 8000000` is kept: anything from 4062500 to 8124999 gives 4.0625 MHz, while 4000000 would drop to 2.03 MHz.
- `AGENTS.md` §1 and §3.A, `docs/AWD_ARCHITECTURE_HANDOFF.md` and `docs/AWD_BRINGUP_CHECKLIST.md` now say 4.0625 MHz too. Those are the files where the base line's 48 V speed-ceiling commit (`44628743`, about 775 / 930 mm/s on 20T / 24T at 3.5 A) sits next to the bus rate. The two figures are independent (motor voltage versus SPI time), and both are labelled as computed, not measured.
- `src/stm32/stm32h7.c` is unchanged.
- Still to do on hardware: scope SCK (PB13) during `SPI_TEST` to confirm 4.06 MHz, and replace the computed table with `DUMP_SYNC` `ISR duration` readings.

---

## 11. Signal placement of BIQUAD_V / BIQUAD_T

**Status (2026-11-29, reconciled): resolved against the datasheet; docs corrected once. Nothing tested on hardware.** Our `BIQUAD_T` placement was right, our `BIQUAD_V` placement was wrong. The base line (`56252feb`) and kalico#1 (`97e6d907`) reached the same answer independently; the merge keeps one statement in `AGENTS.md` §3.G and the handoff doc.

| Filter | Datasheet (§4.8.1 and Figure 36, pp. 63–64) | Our docs | FOCI's comments |
|---|---|---|---|
| `BIQUAD_X` | Position target value | Position target | "feedback" (wrong) |
| `BIQUAD_F` | Flux target value | — | "feedback" (wrong) |
| `BIQUAD_T` | Torque target value (the velocity-PI output in velocity and position mode; not measured current) | Torque target (right) | "Torque-current feedback" (wrong) |
| `BIQUAD_V` | **Actual velocity** → "filtered actual velocity value" | Velocity command (**wrong**) | "Velocity feedback" (right) |

Section 4.8.1 text agrees with the figure: the velocity biquad "can be used to smoothen the measured velocity", and the torque-target biquad "can be designed to suppress a resonance or anti-resonance", with the "same statements" applying to the velocity biquad. `BIQUAD_T` and `BIQUAD_V` run at the PWM rate; `BIQUAD_X` follows the position controller's down-sampling. The same section confirms the rules we already had: Q3.29 coefficients, no stability check, and state reset on parameter change.

**What changed:**
- `AGENTS.md` §3.G said "`BIQUAD_V` filters velocity command, NOT velocity measurement. Only `BIQUAD_T` sits inside the closed velocity feedback loop." Both halves were wrong. It now says: `BIQUAD_X` filters the position target, `BIQUAD_F` the flux target, `BIQUAD_T` the torque target and `BIQUAD_V` the measured velocity, so both `BIQUAD_T` (forward path) and `BIQUAD_V` (feedback path) are inside the velocity loop. The belt notch stays in `BIQUAD_T`, which removes the resonance from both the loop gain and the command-to-torque path; a `BIQUAD_V` notch would only remove it from the loop gain. `BIQUAD_V` is never a command smoother: keep it disabled or a mild low-pass well above the velocity bandwidth, and count its lag.
- `docs/AWD_ARCHITECTURE_HANDOFF.md`: the control-structure diagram drew `BIQUAD_V (350–400 Hz LPF)` between position P and velocity P, and §4.A.2 repeated the claim. The diagram now shows `BIQUAD_V` in the feedback path and the 0x67/0x65 offsets added after the 0x60/0x5E limits, and §4.A.2 carries the same statement as `AGENTS.md`.
- Phase cost, the same figure in both documents: a 400 Hz Q = 0.707 low-pass costs about 32° at 150 Hz (computed, not measured). The original review computed about 27° at 120 Hz for a 375 Hz Butterworth, which is the same filter shape at a lower frequency. The driver's motion-PID tuning sets the velocity biquad at `bandwidth_filter_ratio × velocity_bandwidth` (default 3 × 450 = 1350 Hz, about 9° at 150 Hz).
- Citations: every reference now points at ADI 19-101065 Rev 1 (02/24). kalico#1 also cited a Trinamic "Rev 2.08" (2022-07-26) with its own numbering (Figure 35 p. 62, Figure 31 p. 57, §5 pp. 67–69) and reported that Rev 2.08's text calls `BIQUAD_V` the "velocity target value biquad", contradicting its own figure, while ADI Rev 1 corrects the text to "velocity actual value". No Rev 2.08 copy was found on the review machine, so those page numbers and that quote are not used or checked here.
- `scripts/sim_awd_corexy.py`: its `BIQUAD_T` sits on the velocity-PI output, which matches the datasheet. It does not model `BIQUAD_V` at all, so it is exact only while `BIQUAD_V` is disabled; a real `BIQUAD_V` low-pass adds lag the simulator does not see (follow-up). It now adds the 0x65 offset after the torque limiter (base line `50767230`, see finding 13).

**Datasheet inconsistencies to check on the bench:**
- The §4.8.1 text (p. 64) says the velocity biquad is a 200 Hz low-pass "by default" at 25 kHz, while the register reset table (p. 120) gives 0 for every `biquad_v_*` coefficient and for `biquad_v_enable`. Read `CONFIG_BIQUAD_V_ENABLE` and the coefficients back after a chip reset before relying on either; the driver writes the filter explicitly.
- The datasheet does not show where the biquads sit relative to the 0x5E/0x60 limiters (the block diagram shows no biquads).

**Still open (owner decision):** what `BIQUAD_V` should be on this machine: disabled, or a low-pass well above the velocity bandwidth.

**Owner decision (2026-11-29):** settle it from the TMC4671 Rev 2.08 datasheet (controller-structure figure and biquad section) before any bench work on the `BIQUAD_T` notch. Update `AGENTS.md` §3.G, the handoff doc and `scripts/sim_awd_corexy.py` only if our placement turns out to be wrong.

The owner named Rev 2.08; it was settled from ADI 19-101065 Rev 1 because no Rev 2.08 copy was available here.

The original write-up of the dispute follows.

**Location:** `AGENTS.md:74`, `docs/AWD_ARCHITECTURE_HANDOFF.md:43`, `:75`

**What the two sides say:**
- Ours: `BIQUAD_V` filters the velocity *command* (the output of position P), and `BIQUAD_T` filters the torque target inside the velocity loop. That is where the planned 80–160 Hz depth-limited notch goes.
- FOCI: `foci-firmware/src/commission_dispatch/filters.rs:10-20` labels all four biquads as *feedback* filters, including "Torque-current feedback" for T and "Velocity feedback" for V. FOCI enables T and F by default as 10 kHz low-pass filters (0.4 · f_PWM, `foci-firmware/src/config.rs:23`, `:88-91`).

**Why it matters:** if `BIQUAD_T` actually filters measured torque current, our belt notch sits inside the current loop, not the velocity loop. Its phase lag and its effect on belt resonance would be different from what the design and the simulator assume. If `BIQUAD_V` filters velocity feedback, it is also inside the loop, which contradicts "only `BIQUAD_T` can stabilize the belt resonance".

**Confidence:** low either way. FOCI's labels are comments, and our claim was not re-checked against the datasheet in this pass.

**How to confirm:** read the controller-structure figure and the biquad section of the TMC4671 datasheet (Rev 2.08) and note which signal each `CONFIG_BIQUAD_{X,V,T,F}` block sits on.

**Suggested fix:** settle this before any bench work on the `BIQUAD_T` notch. If ours is wrong, update `AGENTS.md` §3.G, the handoff doc and `scripts/sim_awd_corexy.py` together.

---

## 12. Ouroboros enable pins may be active-high; our configs invert them

**Location:** `README_AWD.md:31` (`enable_pin = !PD1`); `config/example-awd-ouroboros.cfg:52`, `:63`, `:130`, `:141`

**What goes wrong:** FOCI drives the Ouroboros enable pins as active-high.
- `ouroboros-fw/src/main.rs:240-243` initialises PD6 (channel 0) and PD1 (channel 1) Low at boot as the safe state.
- `ouroboros-fw/src/tmc_diagnostics.rs:49-51` trips the power stage with `set_low()`.

If that is right, our `!` inversion means Klipper drives the pin high when it believes the motor is off. That includes the shutdown state, so the TMC4671 would stay enabled after an MCU shutdown.

**Confidence:** medium. FOCI's README says its pins are "blocked on production-v1 pin verification", while `ouroboros-fw/src/board_config.rs:57-60` says they were validated on a live board. The Ouroboros schematic was not checked.

**How to confirm:** check the schematic for what PD6/PD1 drive (TMC4671 `ENI` or a gate-driver enable, and through what logic). On the bench, meter the pin and the driver output after `M84` and after a forced shutdown.

**Suggested fix:** if active-high is confirmed, drop the `!` from all four enable pins and the README example, and note the polarity in the example config.

**Pin map from FOCI** (same caveat; verify against the schematic): SPI2 SCK/MOSI/MISO PB13/PB15/PB14; CS PD0 (ch0) / PD2 (ch1); STEP PD4 / PC12; DIR PD3 / PC11; EN PD6 / PD1; TMC4671 STATUS PE2 / PA2; MOSFET NTC PC4 / PC5; endstops PD7 / PB3 (`ouroboros-fw/src/main.rs`, `stepper_pins.rs`, `board_config.rs`). The README's PC12/PC11/PD1 match channel 1. These can fill the `<A1_EN_PIN>`-style placeholders in the example config.

---

## 13. Torque feedforward clamp ignores the torque limit

**Status (2026-11-29, reconciled): trim, and refuse if trimmed to 0. Host side done and unit-tested; not run on hardware.**

**Datasheet answer (both lines agree): the offset is added after the limiter, as FOCI assumes.**
- §4.7.5 (p. 57): "The input of the torque and flux controller is limited by register 0x5E PID_TORQUE_FLUX_LIMITS", and the velocity controller's input by 0x60 `PID_VELOCITY_LIMIT`.
- Figure 32 (p. 58), "PI Controllers for Position, Velocity, and Current": the target passes the target input limiter first, and the offset (`X_offset`) is added afterwards at the error summing node, together with the subtracted actual value. Only the controller's output is clipped again (`PIDOUT_UQ_UD_LIMITS`, 0x5D). The figure also taps `pidin_target_torque` after the limiter and before the offset, so `INTERIM_DATA` `PIDIN_TARGET_TORQUE` will not show the feedforward.
- So the worst-case torque-current target is `PID_TORQUE_FLUX_LIMITS` + |`PID_TORQUE_OFFSET`|, and `PID_VELOCITY_OFFSET` (0x67) is likewise not limited by `PID_VELOCITY_LIMIT`.
- §4.8.3 (p. 65) recommends software feedforward through 0x65/0x67, which is what we do.

**What the code does now (`klippy/extras/tmc4671_sync.py`):**
- **Trim.** The torque feedforward clamp is `min(ff_max_torque_ma, motor_burst_current_ma − PID_TORQUE_FLUX_LIMITS)` on the worse of Leader and Follower, each in its own `current_scale_ma_lsb` (`calc_ff_torque_headroom_lsb()`). Rounding is floored, so limit + clamp never rounds above the burst rating. The limit is the larger of each driver's `run_current` and `homing_current`, and `SYNC_START` also re-reads the live register.
- **Refuse if trimmed to 0.** When torque feedforward is requested (`ACCEL_FF` > 0 and `FF_MAX_MA` > 0) and the trim leaves no room (a limit at or above the burst rating, or a limit that cannot be determined), `SYNC_START` refuses before the follower trapq is unlinked or anything is sent, and `SYNC_TUNE` refuses and rolls every tunable back. The error names the driver with no room and says to lower `run_current` or set `ACCEL_FF=0`. A partial trim is applied and reported, not refused. `ACCEL_FF=0` or `FF_MAX_MA=0` is never refused, and velocity feedforward is not affected.
- **During sync.** The register wrappers catch every `PID_TORQUE_FLUX_LIMITS` write (`set_register`, `set_register_once`, and FieldProxy `_write_raw`, which covers `SET_TMC_CURRENT` and the homing current) and re-apply the trim. On a raise the reduced clamp is sent first; a status query then acts as a barrier, and the host waits 3 sync periods so the ISR has rewritten `0x65` before the new limit goes out. On a drop the clamp is widened only after the write is read back. A raise that leaves no room is not refused: torque feedforward is switched off, the console is told once, and the next `SYNC_TUNE` or `SYNC_START` refuses until `ACCEL_FF=0`. This closes the base line's gap "a `run_current` raised while sync is already running is not re-checked".
- **One ceiling setting:** `motor_burst_current_ma`, default and maximum 3500 mA (the motors' 3.5 A FOC burst rating). The base line's `ff_current_ceiling_ma` option and its `_check_ff_current_headroom()` refusal (`50767230`) were dropped in the merge, because the trim makes them a second mechanism for the same limit.
- Feedforward stays off by default. The example config keeps `ff_max_torque_ma: 1000` (from the base line), which is exactly the room `run_current: 2.5` leaves; the bring-up checklist and README examples use `FF_MAX_MA=1000`.
- `scripts/sim_awd_corexy.py` now clips the torque target to the limit and then adds the 0x65 offset, as the chip does (base line `50767230`). Its default suite output did not change.

**Tests:** `test/test_tmc4671_sync_safety.py` covers the headroom math (a limit equal to, just above and far above the burst rating all give 0), a sweep showing limit + clamp ≤ burst, config-time and `SYNC_START` trims, refusals at `SYNC_START` (with no side effects) and `SYNC_TUNE` (with rollback), the worst driver being named, `FF_MAX_MA=0`, and the ordering of runtime limit raises and drops, including a raise to the burst rating. `test/test_tmc4671_sync_config.py`'s lifecycle test checks the refusal and rollback against the live register.

**Not covered:**
- The flux axis. The clamp assumes zero flux current. The ISR's `0x65` writes also zero `PID_FLUX_OFFSET`, which overrides any `flux_current` setting while torque feedforward runs; that is a separate, pre-existing issue.
- The MCU-side 2750 LSB ceiling in `src/tmc4671_sync.c` is unchanged.
- Bench check still to do: low `PID_TORQUE_FLUX_LIMITS`, held rotor, large `ACCEL_FF`; read `PID_TORQUE_ACTUAL` and confirm it never exceeds limit + applied clamp.

**Owner decisions (2026-11-29), in order:**
- kalico#1: clamp the feedforward on the host to (motor burst rating − configured torque limit), so the total can't exceed the burst rating however the chip applies the offset.
- Base line (status of `50767230`): "the owner chose 'validate and refuse'", implemented as a refusal against `ff_current_ceiling_ma`.
- Reconciliation: **trim, and refuse if trimmed to 0**, with one setting for the burst ceiling, feedforward off by default and the example config's clamp safe for its `run_current`. That is what the code above does.

The original write-up follows.

**Location:** `src/tmc4671_sync.c:181-184`; `klippy/extras/tmc4671_sync.py:199-200`, `:234`, `:337-338`

**What goes wrong:** the torque feedforward written to `0x65` (`PID_TORQUE_FLUX_OFFSET`) is clamped to an absolute value: default 1500 mA, at most 2750 LSB (3.5 A). The clamp does not depend on the driver's `PID_TORQUE_FLUX_LIMITS`.

FOCI's design assumes the chip adds the offset *after* the torque limit. `foci-firmware/src/commissioning/current_limit.rs:61-75` reserves `floor(limit / 2)` as offset headroom and cuts the applied limit by the same amount while acceleration feedforward is active, "so the applied limit plus the offset never exceeds the committed limit". If that assumption holds, our worst case is the configured torque limit plus up to 1.5 A (3.5 A if `ff_max_torque_ma` is raised), above the motors' 3.5 A burst rating.

**Scope:** only when torque feedforward is enabled; it defaults to off.

**Confidence:** medium. It depends on where the datasheet puts `PID_TORQUE_FLUX_OFFSET` relative to the limiter, which was not checked.

**How to confirm:** check the datasheet's controller-structure figure. On the bench, set a low `PID_TORQUE_FLUX_LIMITS`, hold the motor, write a large `0x65`, and read the actual torque current.

**Suggested fix (owner decision):** either clamp `ff_max_torque_lsb` to (burst rating − configured torque limit) on the host, or adopt FOCI's split: reserve headroom by lowering the limit while feedforward is armed, and restore it on `SYNC_STOP`.

---

## 14. No runtime hardware fault path or chip-reset check during sync

**Location:** `klippy/extras/tmc4671.py:887-966` (`diag_pin` and `STATUS_MASK`, homing only); `klippy/extras/tmc4671_sync.py:1157-1174` (`SPI_TEST`)

**What we have:**
- `STATUS_MASK` is written only around homing moves and cleared afterwards. The TMC4671 STATUS pin is used only as a virtual endstop.
- Outside homing, faults are seen through 1 s `STATUS_FLAGS` polling over SPI and the ISR's following-error E-stop.
- `CHIPINFO_SI_TYPE` is checked only on demand by `SPI_TEST`.
- If a TMC4671 resets mid-sync (for example a brownout), its registers return to defaults. The mode gate would probably hold the follower safe, but nothing reports the reset or stops sync.

**What FOCI does on the same board:**
- **STATUS interlock:** `STATUS_MASK` is set to bit 26 (`ADC_I_CLIPPED`) at boot (`ouroboros-fw/src/tmc_control/board.rs:43`). STATUS goes to EXTI2 on PE2 (channel 0) and a TIM15 input capture on PA2 (channel 1), because PA2 and PE2 cannot share EXTI line 2 (`ouroboros-fw/src/board_init.rs:196-232`). The handler stops the step timer and drops both enables within microseconds. A 1 s audit cross-checks the pin against `STATUS_FLAGS`.
- **Chip-reset sentinel:** before every arm, FOCI reads back `MOTOR_TYPE_N_POLE_PAIRS` (expects `0x00020032`, two-phase with 50 pole pairs) and its PI-representation register, and refuses to arm on a mismatch (`foci-firmware/src/commission_dispatch/lifecycle.rs`). Its boot sequence also checks `CHIPINFO_SI_TYPE = 0x34363731`.

**Status (2026-11-29, reconciled): (a) one `SYNC_START` reset check, done; (b) STATUS-pin interlock, host side done, opt-in, for owner review. Nothing run on hardware.**

**(a) Chip-reset check, done and unit-tested.** Both lines added one: the base line's `_check_chip_identity()` (`a01dc178`) and kalico#1's `_verify_driver_identity()` (`c4109914`). The merge keeps a single check, kalico#1's function with the base line's extra behaviour ported in:
- `cmd_SYNC_START` runs it after `wait_moves()` and before any state change: no trapq unlink, no follower arming, no feedforward config. TIM6 is stopped at that point, so the multiplexed CHIPINFO read needs no pause.
- It reads `CHIPINFO_SI_TYPE` and `MOTOR_TYPE_N_POLE_PAIRS` on both drivers and refuses, with one error naming each driver by role ("Leader 'stepper_x'", "Follower 'stepper_x1'") and the values, when:
  - `CHIPINFO_SI_TYPE` ≠ `0x34363731` ("4671"): the chip is unpowered, held in reset, or SPI reads are failing;
  - `MOTOR_TYPE_N_POLE_PAIRS` ≠ the value the host configured (from the driver's `FieldHelper.registers`). The power-on value `0x00000001` (reset table, p. 115: MOTOR_TYPE 0, N_POLE_PAIRS 1) is called out as a chip reset;
  - the configured value is not known;
  - Leader and Follower report different values.
- The undefined top byte of `MOTOR_TYPE_N_POLE_PAIRS` (bits 31:24; the register holds N_POLE_PAIRS in 15:0 and MOTOR_TYPE in 23:16, p. 87) is ignored in every comparison.
- The error tells the user to `FIRMWARE_RESTART`, because a reset chip has also lost its encoder alignment.
- `SYNC_START CHIP_CHECK=0` skips the check and says so, for a bench or simulator with no TMC4671 attached; never use it with motors powered.
- Tests: `test/test_tmc4671_sync_safety.py` (each refusal with no side effects, the top byte, `CHIP_CHECK=0`) and the lifecycle test in `test/test_tmc4671_sync_config.py`.
- Still open: the check runs only at start, so a reset *during* active sync is still not detected (after a reset `STATUS_MASK` is 0, so the interlock below cannot see it either). The mode-gate auto-stop idea under "Suggested fix" is not implemented.

**(b) STATUS-pin interlock, host side.**
- New `status_interlock` option, off by default. When on, it needs `diag_pin` in both `[tmc4671]` sections.
- Running fault mask = bit 26 `ADC_I_CLIPPED` only. §5 and Table 30, pp. 69–71: limiter flags (bits 0–18) and `pwm_min`/`pwm_max` (24/25) "usual operation", `ref_sw_*` and `ENC_N` bits are position events, ADC clipping is "a good indicator of wrong or faulty behavior". `aenc_clipped` (27) is left out because the Ouroboros uses an ABN encoder. Bit 19 is left out: ADI Rev 1's Table 30 lists it as reserved (kalico#1's Rev 2.08 notes call it `not_PLL_locked`, undescribed). Our existing 1 s `TMCErrorCheck` already treats `ADC_I_CLIPPED` as its only error bit.
- `klippy/extras/tmc4671.py`: `TMCVirtualPinHelper` is now kept as `driver.virtual_pin_helper`, has `running_status_mask` and `set_running_status_mask()`, and restores the running mask after every homing move instead of writing 0. With the interlock off the running mask is 0, so homing behaves exactly as before.
- `SYNC_START` arms after TIM6 starts: flags cleared, mask set, flags cleared, on both drivers. `SYNC_STOP`, motor-disable auto-stop and the start rollback restore mask 0.
- The pin is watched with Klipper's standard `buttons` module on the same pin (`allow_multi_use_pin`), so no MCU firmware change is needed. An asserted edge while armed and not homing calls `printer.invoke_shutdown()`.
- Edges during homing are ignored. Edges within 50 ms after a homing move are re-checked once the window ends rather than tripped at once.
- `SYNC_START` refuses if a pin reads asserted right after arming: either a fault is present, or `diag_pin` has the wrong polarity and the interlock could never fire.
- Tests in `test/test_tmc4671_sync_safety.py` cover:
  - the mask switching around homing, using the real `TMCVirtualPinHelper` methods;
  - arm and disarm, a trip on assertion, release edges, homing suppression and the grace re-check;
  - a stuck pin or wrong polarity, an edge during arming, and rollback when arming fails midway;
  - a missing `diag_pin`.

**Untested, needs the bench:**
1. Which MCU pins carry STATUS (FOCI says PE2 for channel 0 and PA2 for channel 1; not checked against the schematic), its polarity and drive type, and whether `diag_pin` needs a pull-up.
2. Whether a `buttons` poller and the homing endstop sharing one STM32H723 GPIO work together on the real MCU. Both only configure it as an input, which should be harmless, but it has not been run.
3. Reaction time. The estimate is about 5–20 ms: 2 ms polling with a two-sample debounce, plus USB, host scheduling and the emergency stop. Not measured.
4. False trips: whether `ADC_I_CLIPPED` latches during normal aggressive moves at 3.5 A / 48 V. `TMCErrorCheck` only errors on clipping that persists after a clear; the interlock trips on any latched clip.
5. Whether 50 ms is the right homing grace window.
6. What the shutdown actually does to the power stage. The interlock relies on MCU shutdown dropping the enable pins, which depends on finding 12 (enable polarity) being right.
7. 14a on a real chip after a real reset, i.e. that the register really reads `0x00000001` (the reset table value, p. 115) after a brownout on the Ouroboros.

**Not implemented, for owner review:** a faster MCU-side reaction.
- Option 1, about one sync period (1 ms at 1 kHz): read both STATUS GPIOs in `TIM6_DAC_IRQHandler` each tick and call `try_shutdown()` while an "armed" flag is set. The host would clear the flag around homing through a new `tmc4671_sync_config_status` command.
- Option 2, microseconds: EXTI on PE2 plus TIM15 input capture on PA2, as FOCI does.
- Both change `src/tmc4671_sync.c` and the MCU protocol. The logic could be tested in the host-compiled ISR harness, but pin behaviour and timing could not, so per the brief this stops at the host side.

**Owner decision (2026-11-29):** add both: the `SYNC_START` read-back of `MOTOR_TYPE_N_POLE_PAIRS` and `CHIPINFO_SI_TYPE` (refuse to arm on a mismatch), and a STATUS-pin hardware interlock during sync, with the mask switched between homing and running.

**Original suggested fix:**
- At `SYNC_START`, read `MOTOR_TYPE_N_POLE_PAIRS` (and `CHIPINFO_SI_TYPE`) on both drivers and refuse on mismatch. No owner decision is needed for this part.
- Owner decision: a runtime STATUS-pin interlock during sync. The pin is already wired as `diag_pin` for homing, so the mask would have to be switched between homing and running, or use bits that homing doesn't need.
- Consider counting mode-gate closures in the ISR and auto-stopping sync, with a reported reason, if the gate stays closed for N ticks while sync is active.

---

## 15. Smaller items from the FOCI comparison

**PI type and PWM rate differ (informational).** FOCI on Ouroboros runs Advanced PI (`MODE_RAMP_MODE_MOTION = 0x80000003`, P in Q8.8 and I in Q4.12, `foci-firmware/src/tmc_register_values.rs:67-69`) at f_PWM = 50 kHz (`PWM_MAXCNT = 1999`, `ouroboros-fw/src/board_config.rs:61`; f_PWM = 4 · 25 MHz / (MAXCNT + 1), `foci-firmware/src/config.rs:83-85`). We keep Classic PI at 25 kHz (`AGENTS.md` §3.G). This is not a defect, but no FOCI gain, filter corner or formula carries over without conversion. FOCI's velocity-I "corner in Hz" formula does not depend on P, which only holds for Advanced PI.

**Brake chopper.** FOCI's first bootstrap write sets `ADC_VM_LIMITS = 0xFFFFFFFF`, which effectively disables the TMC4671 BRAKE output (`foci-firmware/src/tmc_control/bootstrap.rs:112-134`). Our default (`brake_enable: False`) does the same (`klippy/extras/tmc4671.py:1676-1679`). Only `brake_enable: True` differs. Before enabling it, check whether the Ouroboros onboard brake resistor is actually switched by the TMC4671 BRAKE pin.

**Writing `PID_POSITION_ACTUAL` also writes `PID_POSITION_TARGET`.** FOCI relies on this datasheet behaviour (`foci-firmware/src/tmc_control/settle.rs:41-44`); the register description of 0x6B (p. 101) confirms it: a write to `PID_POSITION_ACTUAL` "writes same value into PID_POSITION_TARGET to avoid unwanted move". Our host writes `0x6B` only during alignment (`klippy/extras/tmc4671.py:1719`, `:2811`), where that is harmless. Any future `0x6B` write during sync would also move the leader's STEP/DIR-owned target.

**Do not copy:**
- FOCI rewrites biquad coefficients while the motor is enabled, with no stability check (`foci-firmware/src/commission_dispatch/filters.rs:145-177`). That breaks `AGENTS.md` §3.G.
- FOCI's post-move "settle" writes `PID_POSITION_ACTUAL` back and zeroes all four PID error sums once the axis is idle (`settle.rs`). On our follower in `position_equalizer` that would destroy the latched `pos_offset`.
- FOCI re-aligns the encoder on every enable, which moves the rotor about 40 counts. On a shared belt, any alignment must be done with the partner motor de-energized.
- FOCI's docs say to re-run `SHAPER_CALIBRATE` after servo tuning (`foci/site/src/content/docs/getting-started/tuning.md:178-179`). Keep our smoothers on the locked-rotor f_b (`AGENTS.md` §3.H), but re-run `scripts/analyze_awd_resonances.py` after gain changes to watch the coupled servo+belt peak.

---

## Ideas worth borrowing (not defects)

**Confirmation of our architecture.** APEX runs dual drive as a primary position loop plus a secondary torque-only loop over a dedicated link; the maker says two position loops on one belt always fight, belt stretch included. That is our `torque_mirror` mode. FOCI independently matches several of our rules; see "Verified correct" below.

**Honk detection and gain tuning** (`foci-tune/crates/foci-tune-analysis/src/{verdict,standstill,probe,fit,tracking}.rs`):
- Both APEX and Ouroboros users trace the audible "honk" to velocity-loop bandwidth set above what the axis resonance tolerates. It shows at move starts and braking, not mid-move.
- **Standstill jitter gate:** hold at rests offset by fractions of an encoder count (0, 0.007, 0.013, 0.021, 0.034, 0.055, 0.089, 0.144 mm), drop the first 500 samples, and compute the torque-target standard deviation. Reject a gain whose worst rest exceeds 2× the lowest-gain baseline.
- **Damping floor before scoring:** reject gains whose velocity-step damping is below ζ ≈ 0.02–0.05. The gains with the lowest following error sit next to instability.
- **Per-edge damping:** fit each step response separately and take the median ζ over at least 12 fits; reject the run if the ring frequencies scatter by more than 3 Hz (scaled MAD). Averaging edges first inflates ζ. This applies to our ringdown analysis too.
- **Step probe with no new firmware path:** toggle the velocity feedforward gain between 1.0 and 1.3 during cruise, at least 100 ms apart. Each toggle is a step disturbance into the velocity loop through `0x67`.
- **Scoring:** a gain's score is its worst speed's median p99 following error. Ties within 2σ of the pooled spread go to the lower gain.

**Commissioning recipes that fit our 50-pole-pair motors** (`foci-firmware/src/commissioning/`):
- Encoder sanity: a half-electrical-turn sweep should move (CPR / pole pairs) / 2 ± 25%, i.e. **40 ± 10 counts** at 4000 CPR.
- R from a least-squares fit of a DC voltage ladder at 0° and 90°; L from a locked rotor in a 1 kHz rotating field.
- Current loop (Advanced PI): P = 2π · f_bw · L and Ti = 8 · τe, at 600, 1000 or 1600 Hz bandwidth.

**Validation:**
- On CoreXY each diagonal is driven by one belt loop, so diagonal moves isolate one Ouroboros pair (A1 + A2 or B1 + B2). Add them to the `README_AWD.md` stress tests and the simulator (`foci/site/src/content/docs/getting-started/tuning.md:142-145`).
- Pair samples from both boards and split the error into along-path and cross-path parts (x = (A + B)/2, y = (A − B)/2) to tell lag from contour error.
- Count samples with the voltage output at ≥ 98% of its limit and the torque target at ≥ 80% of its limit. That directly tests our 48 V cross-coupling voltage ceiling.

**Sensorless homing from following error** (`klipper-foci`, `foci/site/src/content/docs/getting-started/sensorless-homing.md`): trip on either a fixed ceiling or a margin above the axis's learned normal following error, persisting for N ticks, at reduced current. FOCI caps the ceiling at a quarter revolution, the same as our ±16384 bound. Our ISR already reads `0x68` and `0x6B`.

**Host-module hygiene** (`klipper-foci`):
- A commissioning gate: refuse to enable until setup has succeeded, and set an "inhibited" state after a failed setup. The same pattern would suit `SYNC_START`.
- A per-driver operation lock, so setup, self-test and homing never overlap.
- Never block in an enable callback that can fire inside Klipper's motion flush; raise a clear error instead. Audit our "motor disable auto-stops sync" path for this.
- Show live-versus-expected gain divergence in the dump command; `DUMP_SYNC` could do the same for gains, biquads and feedforward registers.

**APEX data points (rotor-side following error, one 2804 motor, 48 V, single 6 mm belt):** 1700 mm/s at 20,000 mm/s² on a 1.15 kg bed at 2.42 A gave 0.67 mm peak error; with S-curve and auto-tuning, RMS error at 20k accel reached 0.05 mm. The maker calls S-curve "a must" because FOC at this power shocks the axis. APEX also builds an encoder linearization table from a full-rotor sweep and estimates moving mass and rolling resistance during calibration. zruncho measured about 25 W per motor at the wall with TMC5160s at 2.5 A / 48 V, against 3–8 W with FOC.

---

## Verified correct — no need to re-derive

- **Mode-second gate** (`AGENTS.md` §3.C): `0x63` is read after the targets in both modes; `valid_mode_ticks >= 2` gates the follower write, the equalizer step and the E-stop in `position_equalizer`, and forces zero torque in `torque_mirror`.
- **Wrap-safe arithmetic** (§3.D): all position sums and differences are done in `uint32_t`; E-stop comparisons use `> 16384 || < -16384` with no negation.
- **Start-time reset** (§3.E): `command_tmc4671_sync_start` zeroes every counter and accumulator listed.
- **Protocol strings** (§3.E): the three `DECL_COMMAND` / `sendf` formats match the host's `add_config_cmd`, `lookup_command` and `lookup_query_command` strings.
- **Clamping** (§3.E): every host-side numeric parameter is range-checked to its wire type; `max_trim` is clamped again in C.
- **Equalizer** (§3.F): no leak-to-zero term; the accumulator holds inside the deadband; anti-windup clamp is symmetric.
- **`kalico_spi_active`**: the non-atomic increment in task context is safe because the ISR's own increments and decrements are balanced and the ISR cannot be preempted by task code.
- **500 ns read pause** (§3.A): present in `spidev_transfer_tmc4671_read`, and every ISR read uses it.
- **`smooth_flatness` coefficients**: expanded by hand from `w0 + (2ζ/ω)w0' + (1/ω²)w0''` with `ω·t_sm = 2π·0.70`; all seven match `get_flatness_smoother`. The kernel and its first two derivatives vanish at the window ends.
- **Cross-checked against FOCI's Ouroboros port (2026-11-29):** FOCI independently uses the same 500 ns post-address read pause (`foci-tmc4671/src/spi.rs:57`), negated Q3.29 `a1`/`a2` biquad coefficients, no TMC4671 hardware feedforward (software feedforward into `0x67` and `0x65` instead), wrap-safe position error without negating `INT32_MIN`, and a quarter-revolution bound on position error. Its clock tree gives TIM-class timers 2 × PCLK = 260 MHz at 520 MHz SYSCLK, which matches the 2 × PCLK rule in `AGENTS.md` §3.C. FOCI avoids the sub-register interleave hazard (`AGENTS.md` §3.B) by having one task own the SPI bus and doing no SPI in interrupts, which confirms the hazard is real.
- **Convolution convention**: `integrate_move()` computes `∫ x(T-u) w(u) du`, matching the comment in `shaper_defs.py` and the sign of the damping term. The `t_offs` shift turns the damping lead into a uniform delay of `2ζ/ω` (about 130 µs at 120 Hz), which is harmless.

## Suggested order of work

1. Finding 1 (firmware, one line plus a test assertion, then README numbers).
2. Finding 2 (host driver, self-contained, plus `wait_moves()`).
3. Finding 3 (two `wait_moves()` calls).
4. Finding 4 (restart-time stop and atomic start).
5. Shutdown handler and single-instance guard from finding 9.
6. Ask the owner about findings 5, 6, 7 and 8 before touching them.
7. Documentation corrections last, once the numbers above are settled.

For findings 10–15 (added 2026-11-29; statuses after the kalico#1 reconciliation):

1. Done 2026-11-29: datasheet check for findings 11 and 13, and the `AGENTS.md` §3.G / handoff corrections. Still open: what `BIQUAD_V` should be on this machine (owner decision), and a `BIQUAD_V` model in the simulator.
2. Finding 12 (schematic check of enable polarity) before powering motors on the bench.
3. Done 2026-11-29: finding 14's chip-reset check at `SYNC_START`, and the host side of the opt-in STATUS-pin interlock. Owner review: an MCU-side reaction, and its bench checks.
4. Done 2026-11-29: finding 10, keeping 4.06 MHz and correcting the docs. Still to do: measure the ISR cost on hardware and replace the computed tables.
5. Done 2026-11-29: finding 13's feedforward policy (trim, and refuse if trimmed to 0). Still to do: the bench check under finding 13.

Run the `AGENTS.md` §4 verification commands before each commit, and keep firmware, host and doc changes in separately scoped commits.
