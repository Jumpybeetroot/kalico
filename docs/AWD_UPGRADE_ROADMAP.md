# Hardware-Agnostic AWD CoreXY Software Upgrade Roadmap

A staged guide for upgrading any All-Wheel Drive (AWD) CoreXY 3D printer (e.g., an AWD Voron) using the motion-control, servo-tuning, and synchronization features developed on this branch—regardless of which specific controller board, servo drive, or motor hardware you run.

Each stage lists **what the software feature does**, **what hardware capabilities it requires**, and the **mechanical/dynamic prerequisites you must meet before enabling it**.

---

## At-a-Glance Upgrade Matrix

| Stage | Software Feature | Hardware Capability Needed | Biggest Mechanical / Dynamic Prerequisite |
|---|---|---|---|
| **0** | Baseline & 3×3 map | Any printer + accelerometer | Stiff frame, squared gantry, matched belt tension, low-runout pulleys |
| **1** | Differential-flatness smoothing (`smooth_flatness`) | Any printer (open-loop or closed-loop) | **Single sharp resonance peak**, measured damping $\zeta$, ~15–20% accel headroom |
| **2** | Workspace-scheduled smoothing (LPV 3×3 bed map) | Any printer (open-loop or closed-loop) | Clean shifting peak across the bed (>8–10% corner-to-center shift) |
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
- Switch from a conventional input shaper to `smooth_flatness`, tuned to your measured **locked-rotor** belt frequency $f_b$ and real damping ratio $\zeta$.
- Smooth the extruder against the pure toolhead bell ($W_0$) rather than the belt-stretch pre-lead (since the nozzle does not execute the belt-stretch overshoot).

### Requirements to Use Stage 1
- **Stiff frame & a single sharp resonance peak:** Your accelerometer sweep must show one clean, dominant belt resonance peak with weak secondary modes—especially around `1.5–2.5×` the main frequency. Because flatness shaping attenuates high frequencies less aggressively than `smooth_mzv`, a noisy multi-peak frame lets secondary structural modes pass straight through.
- **Measured damping ratio ($\zeta$):** Do not leave damping as an unverified guess; mismatching $\zeta$ noticeably degrades cancellation even at the exact right frequency.
- **Reasonably uniform frequency across the bed:** Within ~±5–7% corner-to-center. If the peak shifts more than ~8–10% across the bed, pair this with Stage 2.
- **~15–20% torque/acceleration headroom:** Rapid tight zig-zags can briefly demand up to `~1.17×` commanded acceleration. Easy on closed-loop servos with burst headroom; on open-loop steppers, keep sufficient margin below skip limits.

---

## Stage 2 — Workspace-Scheduled Smoothing (LPV 3×3 Bed Map) *(Open-Loop or Closed-Loop)*

> **Goal:** Compensate for belt-span length changes as the toolhead travels between bed center and corners by smoothly adapting the smoother frequency $f_n(x, y)$ across the print area.

### What You Enable
- Feed your measured 3×3 bed resonance map into a continuity-preserving workspace-scheduled smoother so pole-zero cancellation stays accurate everywhere on the bed.

### Requirements to Use Stage 2
- Every point in your 3×3 sweep exhibits a **clean, repeatable primary peak** that shifts smoothly in frequency with `(x, y)` (not chaotic frame/gantry modes appearing and disappearing).
- **Worth enabling when** your corner-to-center frequency shift exceeds **~8–10%**. If your AWD mechanics already keep resonance within ±5% across the entire bed, fixed Stage 1 already captures nearly all the benefit.

---

## Stage 3 — Closed-Loop Servo Stiffening (In-Loop Notch + Zero-Lag Feedforward) *(Requires Closed-Loop Drives)*

> **Goal:** Make the motors act as stiff, zero-lag anchors at belt frequencies—raising and sharpening the mechanical resonance so Stages 1 and 2 perform even better.

### What You Enable
1. **Static, depth-limited in-loop notch filter:** Place a shallow notch (`-10` to `-12 dB`, moderate `Q ≈ 1.5–2.0`) **inside the closed velocity/torque feedback loop** centered on the dominant belt peak.
   - *Never* use an infinite-depth notch on a position-varying CoreXY belt—an infinite notch injects `-90°` phase lag immediately below the notch and can destabilize shifted bed modes.
2. **Zero (or minimal) outer integrators:** Set position and velocity integrators (`I = 0`) on paired AWD axes so two closed-loop motors on the same belt do not wind up against each other.
3. **Symmetric velocity & acceleration feedforward:** Inject analytical velocity and acceleration feedforward equally into all paired drives so following error collapses without needing aggressive outer integrators.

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
- **For Option 5B:** Verified ultra-low deterministic end-to-end latency from toolhead accelerometer → motor torque (excess delay at 100–160 Hz turns damping into self-excited instability) plus strict sensor-saturation and disconnect failsafes.
