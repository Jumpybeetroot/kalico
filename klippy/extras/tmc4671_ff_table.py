# Host-side generator for the TMC4671 sync feedforward table
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""Host-computed feedforward for ``[tmc4671_sync]`` (``ff_source: host_table``).

The MCU feedforward built into ``src/tmc4671_sync.c`` differences the position
target it reads back from the drive, so its speed is half a sync tick old and
its acceleration a full tick old, and it treats motor and toolhead as one rigid
mass. The host knows the planned trajectory ahead of time, so here it computes,
for every sync tick:

* the planned motor speed, for ``PID_VELOCITY_OFFSET`` (0x67), and
* the motor torque current, for ``PID_TORQUE_FLUX_OFFSET`` (0x65): the rotor's
  own inertia times the planned motor acceleration, plus the belt force of the
  planned load. The load is a two-mass model per Cartesian axis (the toolhead on
  the belt spring, at the belt frequency the smoother is tuned to), driven by the
  planned motor-side position.

The entries are time-stamped; the MCU interpolates them at the middle of each
tick (``tmc4671_sync_queue_ff``). Nothing in this module talks to hardware: it
turns sampled planned positions into table entries, and paces their sending.
"""

import collections
import math

SAMPLES_PER_TICK = 4       # planned positions sampled per sync tick
LOAD_SUBSTEPS = 2          # load-model integration steps per sample
FLOW_DEPTH = 20            # entries allowed in flight; the MCU queue holds 31
MAX_SPEED_MM_S = 2000.0    # a faster change of planned position is a jump, not motion
SUPPORTED_KINEMATICS = ("corexy", "cartesian")
BELT_INVERSE_MODES = ("ground_damped", "kelvin_voigt", "off")
AWD_MOTOR_ENDS = ("rear", "front")
DEFAULT_RAIL_FRICTION_V0_MM_S = 5.0
DEFAULT_AWD_SPAN_FIXED_MM = 31.0
DEFAULT_COGGING_ROTATION_DISTANCE_MM = 40.0
DEFAULT_MODE_SPACE_BELT_SHARE = 0.70
MAX_MODE_SPACE_SIGMA = 0.90


def parse_cogging_harmonics(text):
    """Parse a cogging/BEMF harmonic config string into ``((h, cos_ma, sin_ma), ...)``.

    Format: comma-separated ``harmonic:cos_ma:sin_ma`` entries, e.g.
    ``"50:120.0:0.0, 4:15.0:-5.0"``. Empty/whitespace strings return ``()``.
    """
    if text is None:
        return ()
    if not isinstance(text, str):
        raise ValueError("cogging harmonics must be a string")
    stripped = text.strip()
    if not stripped:
        return ()
    parsed = []
    for raw_item in stripped.split(","):
        item = raw_item.strip()
        if not item:
            raise ValueError(
                "empty harmonic entry in cogging_lut_harmonics %r" % (text,))
        parts = [p.strip() for p in item.split(":")]
        if len(parts) != 3:
            raise ValueError(
                "cogging harmonic entry %r must have format "
                "'harmonic:cos_ma:sin_ma'" % (item,))
        try:
            harmonic = int(parts[0])
        except ValueError:
            raise ValueError(
                "cogging harmonic order %r must be a positive integer"
                % (parts[0],))
        if harmonic < 1:
            raise ValueError(
                "cogging harmonic order %d must be >= 1" % (harmonic,))
        try:
            cos_ma = float(parts[1])
            sin_ma = float(parts[2])
        except ValueError:
            raise ValueError(
                "cogging harmonic amplitudes in %r must be numeric" % (item,))
        if not (math.isfinite(cos_ma) and math.isfinite(sin_ma)):
            raise ValueError(
                "cogging harmonic amplitudes in %r must be finite" % (item,))
        parsed.append((harmonic, cos_ma, sin_ma))
    return tuple(parsed)


class CoggingHarmonicLUT:
    """Per-motor magnetic cogging & BEMF harmonic feedforward LUT (Phase 4C).

    Pure-Python callable mapping motor position ``pos_mm`` to additive torque
    feedforward current in ``mA`` for ``PID_TORQUE_FLUX_OFFSET`` (0x65):

        sum_h (cos_ma * cos(2*pi*h*pos_mm/rot_mm)
               + sin_ma * sin(2*pi*h*pos_mm/rot_mm)) * gain
    """

    def __init__(self, harmonics=(), rotation_distance_mm=DEFAULT_COGGING_ROTATION_DISTANCE_MM,
                 gain=1.0):
        rot = float(rotation_distance_mm)
        if not math.isfinite(rot) or rot <= 0.0:
            raise ValueError("rotation_distance_mm must be finite and positive")
        g = float(gain)
        if not math.isfinite(g) or g < 0.0:
            raise ValueError("cogging LUT gain must be finite and non-negative")
        normalized = []
        for entry in harmonics:
            if len(entry) != 3:
                raise ValueError(
                    "each cogging harmonic must be (harmonic, cos_ma, sin_ma)")
            h_raw, c_raw, s_raw = entry
            if isinstance(h_raw, bool) or int(h_raw) != h_raw or int(h_raw) < 1:
                raise ValueError(
                    "cogging harmonic order %r must be a positive integer"
                    % (h_raw,))
            h = int(h_raw)
            cos_ma = float(c_raw)
            sin_ma = float(s_raw)
            if not (math.isfinite(cos_ma) and math.isfinite(sin_ma)):
                raise ValueError("cogging harmonic amplitudes must be finite")
            normalized.append((h, cos_ma, sin_ma))
        self.harmonics = tuple(normalized)
        self.rotation_distance_mm = rot
        self.gain = g
        self._two_pi_over_rot = (2.0 * math.pi) / rot

    @classmethod
    def from_harmonics(cls, harmonics,
                       rotation_distance_mm=DEFAULT_COGGING_ROTATION_DISTANCE_MM,
                       gain=1.0):
        """Construct a ``CoggingHarmonicLUT`` from tuples, dicts, iq_logger output,
        or a config string.

        Accepted ``harmonics`` forms:
        * Config string: ``"50:120.0:0.0, 4:15.0:-5.0"``
        * Iterable of ``(harmonic, cos_ma, sin_ma)`` tuples
        * Iterable of ``{"harmonic": h, "cos_ma": c, "sin_ma": s}`` dicts
        * Iterable or mapping of ``tmc4671_iq_logger.analyze_cogging_harmonics``
          entries ``{"harmonic": h, "amplitude_ma": a, "phase_rad": phi}`` (or a
          per-motor dict containing ``"harmonics": {...}``)
        """
        if harmonics is None:
            return cls((), rotation_distance_mm=rotation_distance_mm, gain=gain)
        if isinstance(harmonics, str):
            parsed = parse_cogging_harmonics(harmonics)
            return cls(parsed, rotation_distance_mm=rotation_distance_mm, gain=gain)
        if isinstance(harmonics, dict):
            if "harmonics" in harmonics and isinstance(harmonics["harmonics"], dict):
                items = harmonics["harmonics"].values()
            elif "harmonic" in harmonics:
                items = (harmonics,)
            else:
                items = harmonics.values()
        else:
            items = harmonics
        normalized = []
        for entry in items:
            if isinstance(entry, dict):
                if "harmonic" not in entry:
                    raise ValueError("cogging harmonic dict missing 'harmonic' key")
                h = entry["harmonic"]
                if "cos_ma" in entry or "sin_ma" in entry:
                    cos_ma = float(entry.get("cos_ma", 0.0))
                    sin_ma = float(entry.get("sin_ma", 0.0))
                elif "amplitude_ma" in entry:
                    amp = float(entry["amplitude_ma"])
                    phase = float(entry.get("phase_rad", 0.0))
                    cos_ma = amp * math.cos(phase)
                    sin_ma = amp * math.sin(phase)
                else:
                    raise ValueError(
                        "cogging harmonic dict must provide 'cos_ma'/'sin_ma' "
                        "or 'amplitude_ma'")
                normalized.append((h, cos_ma, sin_ma))
            else:
                normalized.append(entry)
        return cls(normalized, rotation_distance_mm=rotation_distance_mm, gain=gain)

    @property
    def active(self):
        return self.gain > 0.0 and any(
            c != 0.0 or s != 0.0 for _, c, s in self.harmonics)

    def __call__(self, pos_mm):
        """Return additive cogging feedforward current in ``mA`` at ``pos_mm``."""
        if self.gain == 0.0 or not self.harmonics:
            return 0.0
        theta = self._two_pi_over_rot * float(pos_mm)
        total = 0.0
        for h, cos_ma, sin_ma in self.harmonics:
            ang = h * theta
            total += cos_ma * math.cos(ang) + sin_ma * math.sin(ang)
        return total * self.gain


def calc_friction_gain(motors_per_belt, rotation_distance_mm,
                       torque_constant_nm_per_a, kinematics="corexy"):
    """Per-motor rail friction torque gain in mA per Newton of Cartesian axis force.

    On CoreXY each Cartesian axis force is shared by both belts (and all motors
    on each belt); on Cartesian an axis force is carried by its own motor(s).
    """
    if kinematics not in SUPPORTED_KINEMATICS:
        raise ValueError("kinematics must be one of %s" % (SUPPORTED_KINEMATICS,))
    if (rotation_distance_mm <= 0.0 or torque_constant_nm_per_a <= 0.0
            or motors_per_belt < 1):
        raise ValueError("rotation distance, torque constant and motor count "
                         "must be positive")
    r_p = rotation_distance_mm * 1e-3 / (2.0 * math.pi)
    belts = 2.0 if kinematics == "corexy" else 1.0
    per_newton_ma = r_p / torque_constant_nm_per_a * 1000.0
    return per_newton_ma / (belts * motors_per_belt)


def calc_rail_friction_force(vel_mm_s, friction_n, v0_mm_s=DEFAULT_RAIL_FRICTION_V0_MM_S):
    """Smooth Coulomb rail friction force ``F_fric * tanh(v / v0)`` in Newtons."""
    if friction_n == 0.0:
        return 0.0
    if friction_n < 0.0:
        raise ValueError("friction_n must not be negative")
    if v0_mm_s <= 0.0:
        raise ValueError("v0_mm_s must be positive")
    return friction_n * math.tanh(vel_mm_s / v0_mm_s)


def calc_awd_span_weights(x_mm, y_mm, x_min, x_max, y_min, y_max,
                          fixed_span_mm=DEFAULT_AWD_SPAN_FIXED_MM,
                          kinematics="corexy", belt_axis=0):
    """(w_rear, w_front) AWD belt span stiffness weights summing to 1.0.

    Belt axial stiffness scales inversely with span length (``k_i = EA / L_i``),
    so the shorter span carries the larger share of load torque:
    ``w_rear = L_front / (L_rear + L_front)``,
    ``w_front = L_rear / (L_rear + L_front)``.

    For CoreXY:
    * ``belt_axis == 0`` (Belt A, ``x + y``): front motor sits at the min-(x+y)
      end, rear motor at the max-(x+y) end.
    * ``belt_axis == 1`` (Belt B, ``x - y``): front motor sits at the
      (x_max, y_min) end, rear motor at the (x_min, y_max) end.

    For Cartesian:
    * ``belt_axis == 0`` weights along X; ``belt_axis == 1`` weights along Y.
    """
    if kinematics not in SUPPORTED_KINEMATICS:
        raise ValueError("kinematics must be one of %s" % (SUPPORTED_KINEMATICS,))
    if fixed_span_mm <= 0.0:
        raise ValueError("fixed_span_mm must be positive")
    if x_max < x_min or y_max < y_min:
        raise ValueError("axis max must be >= axis min")
    xc = min(max(x_mm, x_min), x_max)
    yc = min(max(y_mm, y_min), y_max)
    if kinematics == "corexy":
        if belt_axis == 0:
            l_front = fixed_span_mm + (xc - x_min) + (yc - y_min)
            l_rear = fixed_span_mm + (x_max - xc) + (y_max - yc)
        else:
            l_front = fixed_span_mm + (x_max - xc) + (yc - y_min)
            l_rear = fixed_span_mm + (xc - x_min) + (y_max - yc)
    else:
        if belt_axis == 0:
            l_front = fixed_span_mm + (xc - x_min)
            l_rear = fixed_span_mm + (x_max - xc)
        else:
            l_front = fixed_span_mm + (yc - y_min)
            l_rear = fixed_span_mm + (y_max - yc)
    total = l_front + l_rear
    w_rear = l_front / total
    w_front = l_rear / total
    return w_rear, w_front


class AWDSpanWeighting:
    """Callable returning the per-motor load-torque scale ``2 * w_i(x, y)``.

    Because ``calc_table_gains()`` already divides axis load by ``motors_per_belt``
    (giving 50/50 equal sharing = 1.0x at bed center), multiplying by
    ``2 * w_i(x, y)`` preserves total belt load torque (``2*w_rear + 2*w_front = 2``)
    while shifting load torque toward the shorter, stiffer span near bed edges.
    """

    def __init__(self, x_min, x_max, y_min, y_max, belt_axis=0,
                 motor_end="rear", fixed_span_mm=DEFAULT_AWD_SPAN_FIXED_MM,
                 kinematics="corexy"):
        if motor_end not in AWD_MOTOR_ENDS:
            raise ValueError("motor_end must be one of %s" % (AWD_MOTOR_ENDS,))
        if kinematics not in SUPPORTED_KINEMATICS:
            raise ValueError("kinematics must be one of %s" % (SUPPORTED_KINEMATICS,))
        if fixed_span_mm <= 0.0:
            raise ValueError("fixed_span_mm must be positive")
        if x_max < x_min or y_max < y_min:
            raise ValueError("axis max must be >= axis min")
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.belt_axis = int(belt_axis)
        self.motor_end = motor_end
        self.fixed_span_mm = float(fixed_span_mm)
        self.kinematics = kinematics

    def weight(self, x_mm, y_mm):
        """Fraction ``w_i(x, y)`` in (0, 1) of this belt's load carried by this motor."""
        w_rear, w_front = calc_awd_span_weights(
            x_mm, y_mm, self.x_min, self.x_max, self.y_min, self.y_max,
            fixed_span_mm=self.fixed_span_mm, kinematics=self.kinematics,
            belt_axis=self.belt_axis)
        return w_rear if self.motor_end == "rear" else w_front

    def __call__(self, x_mm, y_mm):
        """Relative load-torque multiplier ``2 * w_i(x, y)`` (1.0 at bed center)."""
        return 2.0 * self.weight(x_mm, y_mm)


def calc_corexy_branch_asymmetry(x_mm, y_mm, x_min, x_max, y_min, y_max,
                                 fixed_span_mm=DEFAULT_AWD_SPAN_FIXED_MM):
    """CoreXY off-diagonal / diagonal belt compliance ratio ``sigma_raw(x, y)``.

    Matches ``calc_awd_span_weights`` and ``belt_frequency_map.py`` geometry:
    * Belt p (``stepper_x``, ``x + y``): motors at ``(x_min, y_min)`` and
      ``(x_max, y_max)``.
    * Belt m (``stepper_y``, ``x - y``): motors at ``(x_max, y_min)`` and
      ``(x_min, y_max)``.

    Returns ``(k_(x-y) - k_(x+y)) / (k_(x-y) + k_(x+y))`` in ``(-1, 1)``:
    zero along the bed centerlines, negative at FL/RR, and positive at FR/RL.
    """
    if fixed_span_mm <= 0.0:
        raise ValueError("fixed_span_mm must be positive")
    if x_max < x_min or y_max < y_min:
        raise ValueError("axis max must be >= axis min")
    if x_max == x_min or y_max == y_min:
        return 0.0
    xc = min(max(float(x_mm), float(x_min)), float(x_max))
    yc = min(max(float(y_mm), float(y_min)), float(y_max))
    f = float(fixed_span_mm)
    lp_front = f + (xc - x_min) + (yc - y_min)
    lp_rear = f + (x_max - xc) + (y_max - yc)
    lm_front = f + (x_max - xc) + (yc - y_min)
    lm_rear = f + (xc - x_min) + (y_max - yc)
    kp = (1.0 / lp_front) + (1.0 / lp_rear)
    km = (1.0 / lm_front) + (1.0 / lm_rear)
    return (km - kp) / (km + kp)


class CoreXYModeSpaceCoupling:
    """CoreXY mode-space belt-branch cross-coupling ratio ``sigma(x, y)`` (Track 3B).

    Callable mapping toolhead ``(x_mm, y_mm)`` to the effective off-diagonal
    belt compliance ratio ``belt_share * (k_(x-y) - k_(x+y)) / (k_(x-y) + k_(x+y))``,
    clamped to ``[-0.90, 0.90]``. Returns ``0.0`` for Cartesian kinematics or
    when ``belt_share == 0.0``.
    """

    def __init__(self, x_min, x_max, y_min, y_max,
                 belt_share=DEFAULT_MODE_SPACE_BELT_SHARE,
                 fixed_span_mm=DEFAULT_AWD_SPAN_FIXED_MM,
                 kinematics="corexy"):
        if kinematics not in SUPPORTED_KINEMATICS:
            raise ValueError("kinematics must be one of %s" % (SUPPORTED_KINEMATICS,))
        if fixed_span_mm <= 0.0:
            raise ValueError("fixed_span_mm must be positive")
        if x_max < x_min or y_max < y_min:
            raise ValueError("axis max must be >= axis min")
        share = float(belt_share)
        if not (-1.0 <= share <= 1.0):
            raise ValueError("belt_share must be in [-1.0, 1.0]")
        self.x_min = float(x_min)
        self.x_max = float(x_max)
        self.y_min = float(y_min)
        self.y_max = float(y_max)
        self.belt_share = share
        self.fixed_span_mm = float(fixed_span_mm)
        self.kinematics = kinematics

    def __call__(self, x_mm, y_mm):
        if self.kinematics != "corexy" or self.belt_share == 0.0:
            return 0.0
        raw = calc_corexy_branch_asymmetry(
            x_mm, y_mm, self.x_min, self.x_max, self.y_min, self.y_max,
            fixed_span_mm=self.fixed_span_mm)
        val = self.belt_share * raw
        return max(-MAX_MODE_SPACE_SIGMA, min(MAX_MODE_SPACE_SIGMA, val))


class BeltStretchFilter:
    """Belt inverse stretch filter mapping desired load motion to belt stretch ``u``.

    Supports three modes:
    * ``"kelvin_voigt"``: Exact 1-pole causal Kelvin-Voigt inverse
      ``(2*zeta/omega_n) * u_dot + u = a_L / omega_n^2``, ``x_m = x_L + u``.
      Discretized with exact zero-order-hold exponential integration so it is
      unconditionally stable for any ``dt`` and ``zeta >= 0``. Eliminates the
      ``+2*zeta/omega_n`` steady-state cruise phase advance on real internally
      damped belts.
    * ``"ground_damped"``: Ground-referenced viscous inverse
      ``u = (2*zeta/omega_n) * v_L + a_L / omega_n^2``, ``x_m = x_L + u``.
    * ``"off"``: Rigid (``u = 0``).
    Lengths in mm, velocity in mm/s, acceleration in mm/s^2.
    """

    def __init__(self, freq_hz, damping_ratio, mode="kelvin_voigt"):
        if freq_hz <= 0.0 or damping_ratio < 0.0:
            raise ValueError("belt frequency must be positive and damping non-negative")
        if mode not in BELT_INVERSE_MODES:
            raise ValueError("belt_inverse_mode must be one of %s" % (BELT_INVERSE_MODES,))
        self.omega = 2.0 * math.pi * freq_hz
        self.zeta = float(damping_ratio)
        self.mode = mode
        self.u = 0.0

    def reset(self):
        self.u = 0.0

    def set_freq(self, freq_hz):
        if freq_hz <= 0.0:
            return
        self.omega = 2.0 * math.pi * freq_hz

    @property
    def tau(self):
        return (2.0 * self.zeta) / self.omega

    def advance(self, a_load, dt, v_load=0.0):
        """Advance filter over ``dt`` and return current belt stretch ``u`` (mm)."""
        if self.mode == "off":
            self.u = 0.0
            return 0.0
        w2 = self.omega * self.omega
        if self.mode == "ground_damped":
            self.u = self.tau * v_load + a_load / w2
            return self.u
        # Exact 1-pole causal Kelvin-Voigt stretch filter:
        # tau * u_dot + u = a_load / omega_n^2
        target = a_load / w2
        tau = self.tau
        if tau <= 0.0 or dt <= 0.0:
            self.u = target
        else:
            alpha = 1.0 - math.exp(-dt / tau)
            self.u += alpha * (target - self.u)
        return self.u

    def motor_position(self, x_load, a_load, dt, v_load=0.0):
        """Advance filter and return motor position ``x_m = x_L + u`` (mm)."""
        return x_load + self.advance(a_load, dt, v_load=v_load)


def calc_table_gains(mass_x_kg, mass_y_kg, motors_per_belt, rotation_distance_mm,
                     torque_constant_nm_per_a, rotor_inertia_kg_m2,
                     kinematics="corexy"):
    """(rotor, load_x, load_y) torque gains in mA per m/s^2, for one motor.

    ``rotor`` multiplies the planned acceleration of the motor itself (along the
    belt); ``load_x`` / ``load_y`` multiply the planned acceleration of the load
    along X / Y. On CoreXY each axis load is shared by both belts; on a Cartesian
    machine an axis load is carried by its own motor(s) alone.
    """
    if kinematics not in SUPPORTED_KINEMATICS:
        raise ValueError("kinematics must be one of %s" % (SUPPORTED_KINEMATICS,))
    if (rotation_distance_mm <= 0.0 or torque_constant_nm_per_a <= 0.0
            or motors_per_belt < 1 or rotor_inertia_kg_m2 < 0.0
            or mass_x_kg < 0.0 or mass_y_kg < 0.0):
        raise ValueError("masses and inertia must not be negative; rotation "
                         "distance, torque constant and motor count must be positive")
    r_p = rotation_distance_mm * 1e-3 / (2.0 * math.pi)
    belts = 2.0 if kinematics == "corexy" else 1.0
    per_newton_ma = r_p / torque_constant_nm_per_a * 1000.0
    rotor = rotor_inertia_kg_m2 / (r_p * r_p) * per_newton_ma
    load_x = mass_x_kg / (belts * motors_per_belt) * per_newton_ma
    load_y = mass_y_kg / (belts * motors_per_belt) * per_newton_ma
    return rotor, load_x, load_y


class PlannedLoad:
    """The load behind a belt, driven by the planned motor-side motion.

    Two-mass model in terms of the belt deflection ``d = x_motor - x_load``:
    ``d'' = a_motor - w^2 d - 2 zeta w d'``, with ``w`` the belt frequency the input
    smoother is tuned to. The load acceleration is ``w^2 d + 2 zeta w d'``. Driving
    it with the motor acceleration keeps the state small and makes the steady state
    exact (load acceleration equals motor acceleration) whatever the damping.
    Lengths in mm.
    """

    def __init__(self, freq_hz, damping_ratio):
        if freq_hz <= 0.0 or damping_ratio < 0.0:
            raise ValueError("belt frequency must be positive and damping non-negative")
        self.omega = 2.0 * math.pi * freq_hz
        self.damping = 2.0 * damping_ratio * self.omega
        self.defl = 0.0
        self.defl_rate = 0.0

    def reset(self):
        """Motor and load at rest together."""
        self.defl = 0.0
        self.defl_rate = 0.0

    def set_freq(self, freq_hz):
        """Follow a belt frequency that changes with the toolhead position.

        The damping ratio is kept. The state is the physical belt deflection,
        which does not jump when the stiffness changes, so it is left alone.
        """
        if freq_hz <= 0.0:
            return
        omega = 2.0 * math.pi * freq_hz
        self.damping *= omega / self.omega
        self.omega = omega

    def accel(self):
        """Load acceleration for the present state (mm/s^2)."""
        return self.omega * self.omega * self.defl + self.damping * self.defl_rate

    def advance(self, motor_accel, dt, substeps=LOAD_SUBSTEPS):
        """Step the state over dt with the motor acceleration held at motor_accel."""
        h = dt / substeps
        w2 = self.omega * self.omega
        for _ in range(substeps):
            rate_dot = motor_accel - w2 * self.defl - self.damping * self.defl_rate
            self.defl_rate += rate_dot * h
            self.defl += self.defl_rate * h


class FFTableGenerator:
    """Turns sampled planned positions into feedforward table entries.

    ``tick_time`` is the sync period. ``vel_per_mm_s`` converts planned belt speed
    to the 0x67 register unit. ``rotor_gain`` and ``load_gains`` (x, y) are in mA
    per m/s^2 (see ``calc_table_gains``); ``load_signs`` (x, y) are the signs with
    which the X and Y load forces act on this motor (CoreXY: +1, +1 for the
    ``x+y`` belt and +1, -1 for the ``x-y`` belt). ``loads`` are the two
    ``PlannedLoad`` models. ``clamp_lsb`` is a callable returning the torque clamp
    in LSB (it changes when the host trims it against burst current).
    ``max_speed`` (mm/s) is the fastest change of a planned position still treated
    as motion; anything faster is a position jump and restarts the generator at rest.
    ``belt_freq(axis, x, y)`` returns the belt frequency (Hz) of axis ``"x"`` or
    ``"y"`` at a toolhead position; when given, the load models follow it.
    """

    def __init__(self, tick_time, vel_per_mm_s, vel_gain, rotor_gain, load_gains,
                 load_signs, loads, ma_per_lsb, clamp_lsb, kinematics="corexy",
                 entry_ticks=1, time_offset=0.0, max_speed=MAX_SPEED_MM_S,
                 belt_freq=None, belt_inverse_mode="ground_damped",
                 span_weight=None, rail_friction_ff_n=0.0,
                 rail_friction_ma_per_n=0.0,
                 rail_friction_v0_mm_s=DEFAULT_RAIL_FRICTION_V0_MM_S,
                 cogging_lut=None,
                 recoil_gain=1.0,
                 mode_space_coupling=None):
        if kinematics not in SUPPORTED_KINEMATICS:
            raise ValueError("feedforward table supports %s kinematics only"
                             % (" and ".join(SUPPORTED_KINEMATICS),))
        if tick_time <= 0.0 or ma_per_lsb <= 0.0 or entry_ticks < 1:
            raise ValueError("tick time and current scale must be positive, "
                             "entry_ticks at least 1")
        if belt_inverse_mode not in BELT_INVERSE_MODES:
            raise ValueError("belt_inverse_mode must be one of %s"
                             % (BELT_INVERSE_MODES,))
        if rail_friction_ff_n < 0.0 or rail_friction_ma_per_n < 0.0:
            raise ValueError("rail friction parameters must not be negative")
        if rail_friction_v0_mm_s <= 0.0:
            raise ValueError("rail_friction_v0_mm_s must be positive")
        recoil = float(recoil_gain)
        if not (0.0 <= recoil <= 1.5):
            raise ValueError("recoil_gain must be in [0.0, 1.5]")
        self.h = tick_time / SAMPLES_PER_TICK
        self.entry_every = SAMPLES_PER_TICK * int(entry_ticks)
        self.vel_scale = vel_per_mm_s * vel_gain
        self.rotor_gain = rotor_gain
        self.load_gains = tuple(load_gains)
        self.load_signs = tuple(load_signs)
        self.loads = tuple(loads)
        self.ma_per_lsb = ma_per_lsb
        self.clamp_lsb = clamp_lsb
        self.kinematics = kinematics
        self.time_offset = time_offset
        # belt_freq(axis, x, y) -> Hz: the load models follow a belt-frequency map
        self.belt_freq = belt_freq
        self.belt_inverse_mode = belt_inverse_mode
        self.stretch_filters = None
        if belt_inverse_mode == "kelvin_voigt":
            self.stretch_filters = tuple(
                BeltStretchFilter(
                    load.omega / (2.0 * math.pi),
                    load.damping / (2.0 * load.omega),
                    mode="kelvin_voigt",
                )
                for load in self.loads
            )
        # span_weight(x, y) -> relative load multiplier 2*w_i(x, y) (None = 1.0)
        self.span_weight = span_weight
        self.rail_friction_ff_n = float(rail_friction_ff_n)
        self.rail_friction_ma_per_n = float(rail_friction_ma_per_n)
        self.rail_friction_v0_mm_s = float(rail_friction_v0_mm_s)
        # Phase 4C: per-motor cogging & BEMF harmonic LUT (callable(pos_mm) -> mA)
        self.cogging_lut = cogging_lut
        # Track 3A: planned two-mass belt-reaction rotor recoil cancellation gain
        # (1.0 = exact planned pinning, 0.0 = rotor-only A/B baseline).
        self.recoil_gain = recoil
        # Track 3B: CoreXY off-diagonal belt-branch coupling sigma(x, y) (None = off)
        self.mode_space_coupling = (
            mode_space_coupling if kinematics == "corexy" else None
        )
        # Largest change of a planned position between two samples that is still motion
        self.max_step = max_speed * self.h
        self.jumps = 0
        self.resync = 0
        self.active = False
        self.next_index = 0
        self.last_sent_nonzero = False
        self.entries_made = 0
        self.u_hist = [(0.0, 0.0), (0.0, 0.0)]

    # -- geometry ---------------------------------------------------------
    def _cartesian(self, pos_a, pos_b):
        """Motor-side Cartesian position from the two stepper positions."""
        if self.kinematics == "corexy":
            return 0.5 * (pos_a + pos_b), 0.5 * (pos_a - pos_b)
        return pos_a, pos_b

    # -- lifecycle --------------------------------------------------------
    def start(self, start_time, pos_own, pos_a, pos_b):
        """Begin at ``start_time`` with the machine at rest at the given positions."""
        self.next_index = int(math.ceil(start_time / self.h)) + 1
        self.own = [pos_own, pos_own]            # positions at index-2 and index-1
        cart = self._cartesian(pos_a, pos_b)
        self.cart = [cart, cart]                 # motor-side (x, y) at index-2 and index-1
        self.ab = (pos_a, pos_b)                 # stepper positions at index-1
        for load in self.loads:
            load.reset()                         # load state at index-1
        if self.stretch_filters is not None:
            for sf in self.stretch_filters:
                sf.reset()
        self.u_hist = [(0.0, 0.0), (0.0, 0.0)]
        self.last_sent_nonzero = False
        self.resync = 0
        self.active = True

    def stop(self):
        self.active = False

    # -- generation -------------------------------------------------------
    def generate(self, sample_own, sample_a, sample_b, end_time):
        """Entries for every tick whose data is complete up to ``end_time``.

        ``sample_*(start_time, step_time, count)`` return the planned positions of
        this pair's motor and of the two primary steppers; a short (or empty)
        result means the move queue does not cover those times, i.e. the machine
        is at rest there. Returns a list of ``(time, vel, torque_lsb)`` with
        integer register values.
        """
        if not self.active:
            return []
        h = self.h
        n_end = int(math.floor(end_time / h))
        count = n_end - self.next_index + 1
        if count <= 0:
            return []
        t0 = self.next_index * h
        own = self._fill(sample_own(t0, h, count), count, self.own[1])
        pa = self._fill(sample_a(t0, h, count), count, self.ab[0])
        pb = self._fill(sample_b(t0, h, count), count, self.ab[1])
        clamp = float(self.clamp_lsb())
        out = []
        p2, p1 = self.own
        c2, c1 = self.cart
        u2, u1 = self.u_hist
        load_x, load_y = self.loads
        sf_x, sf_y = (self.stretch_filters
                      if self.stretch_filters is not None else (None, None))
        sx, sy = self.load_signs
        lgx, lgy = self.load_gains
        fric_active = (self.rail_friction_ff_n > 0.0
                       and self.rail_friction_ma_per_n > 0.0)
        cogging_active = (
            self.cogging_lut is not None
            and getattr(self.cogging_lut, "gain", 1.0) != 0.0
            and (not hasattr(self.cogging_lut, "harmonics")
                 or bool(self.cogging_lut.harmonics))
        )
        for i in range(count):
            j = self.next_index + i              # index of the new sample
            p0 = own[i]
            c0 = self._cartesian(pa[i], pb[i])
            # The new sample completes the differences at index j - 1, where the
            # planned-load states stand
            k = j - 1
            if (abs(p0 - p1) > self.max_step or abs(c0[0] - c1[0]) > self.max_step
                    or abs(c0[1] - c1[1]) > self.max_step):
                # The planned position jumped (homing or SET_KINEMATIC_POSITION set
                # it): that is not motion and must not become a speed or a torque.
                # Close the stream if one is open, and form no differences until
                # three samples from after the jump are in hand.
                self.jumps += 1
                if self.last_sent_nonzero:
                    out.append((k * h + self.time_offset, 0, 0))
                    self.entries_made += 1
                    self.last_sent_nonzero = False
                p2 = p1 = p0
                c2 = c1 = c0
                load_x.reset()
                load_y.reset()
                if sf_x is not None:
                    sf_x.reset()
                    sf_y.reset()
                u2 = u1 = (0.0, 0.0)
                self.resync = 1
                continue
            if self.resync:
                # Second sample after a jump: history only
                self.resync -= 1
                p2, p1 = p1, p0
                c2, c1 = c1, c0
                continue
            ax = (c0[0] - 2.0 * c1[0] + c2[0]) / (h * h)
            ay = (c0[1] - 2.0 * c1[1] + c2[1]) / (h * h)
            sigma = (
                max(-MAX_MODE_SPACE_SIGMA,
                    min(MAX_MODE_SPACE_SIGMA,
                        float(self.mode_space_coupling(c1[0], c1[1]))))
                if self.mode_space_coupling is not None
                else 0.0
            )
            if sf_x is not None:
                if self.belt_freq is not None:
                    sf_x.set_freq(self.belt_freq("x", c1[0], c1[1]))
                    sf_y.set_freq(self.belt_freq("y", c1[0], c1[1]))
                u_rx = sf_x.advance(ax, h)
                u_ry = sf_y.advance(ay, h)
                if sigma != 0.0:
                    u0 = (u_rx + sigma * u_ry, u_ry + sigma * u_rx)
                else:
                    u0 = (u_rx, u_ry)
            if k % self.entry_every == 0:
                vel = (p0 - p2) / (2.0 * h)
                acc = (p0 - 2.0 * p1 + p2) / (h * h)
                if sf_x is not None:
                    # Differentiate the 1-pole KV belt stretch on the tick grid
                    # (dt_tick = entry_every * h) rather than the 4x finer h grid
                    # to avoid 4th-order finite-difference amplification at move junctions.
                    dt_tick = self.entry_every * h
                    u_dot_x = (u0[0] - u1[0]) / dt_tick
                    u_dot_y = (u0[1] - u1[1]) / dt_tick
                    u_ddot_x = (u0[0] - 2.0 * u1[0] + u2[0]) / (dt_tick * dt_tick)
                    u_ddot_y = (u0[1] - 2.0 * u1[1] + u2[1]) / (dt_tick * dt_tick)
                    u2, u1 = u1, u0
                    vel += sx * u_dot_x + sy * u_dot_y
                    acc += sx * u_ddot_x + sy * u_ddot_y
                    load_ax, load_ay = ax, ay
                elif self.belt_inverse_mode == "off":
                    load_ax, load_ay = ax, ay
                elif sigma != 0.0:
                    inv_det = 1.0 / (1.0 - sigma * sigma)
                    wx2 = load_x.omega * load_x.omega
                    wy2 = load_y.omega * load_y.omega
                    load_ax = inv_det * (
                        wx2 * (load_x.defl - sigma * load_y.defl)
                        + load_x.damping * (load_x.defl_rate - sigma * load_y.defl_rate)
                    )
                    load_ay = inv_det * (
                        wy2 * (load_y.defl - sigma * load_x.defl)
                        + load_y.damping * (load_y.defl_rate - sigma * load_x.defl_rate)
                    )
                else:
                    load_ax, load_ay = load_x.accel(), load_y.accel()
                span_scale = (self.span_weight(c1[0], c1[1])
                              if self.span_weight is not None else 1.0)
                fric_ma = 0.0
                if fric_active:
                    vx = (c0[0] - c2[0]) / (2.0 * h)
                    vy = (c0[1] - c2[1]) / (2.0 * h)
                    fx = calc_rail_friction_force(
                        vx, self.rail_friction_ff_n, self.rail_friction_v0_mm_s)
                    fy = calc_rail_friction_force(
                        vy, self.rail_friction_ff_n, self.rail_friction_v0_mm_s)
                    fric_ma = self.rail_friction_ma_per_n * (sx * fx + sy * fy)
                torque_ma = 1e-3 * (
                    self.rotor_gain * acc
                    + self.recoil_gain * span_scale
                    * (sx * lgx * load_ax + sy * lgy * load_ay)
                ) + span_scale * fric_ma
                if cogging_active:
                    torque_ma += self.cogging_lut(p1)
                torque = torque_ma / self.ma_per_lsb
                torque = max(-clamp, min(clamp, torque))
                entry = (k * h + self.time_offset,
                         int(round(vel * self.vel_scale)), int(round(torque)))
                nonzero = entry[1] != 0 or entry[2] != 0
                # Idle is not streamed: one closing zero entry ends a stream
                if nonzero or self.last_sent_nonzero:
                    out.append(entry)
                    self.entries_made += 1
                self.last_sent_nonzero = nonzero
            if self.belt_inverse_mode == "ground_damped":
                # Advance the planned loads to index j with the motor-side Cartesian
                # acceleration at index j - 1
                if self.belt_freq is not None:
                    load_x.set_freq(self.belt_freq("x", c1[0], c1[1]))
                    load_y.set_freq(self.belt_freq("y", c1[0], c1[1]))
                if sigma != 0.0:
                    hs = h / LOAD_SUBSTEPS
                    wx2 = load_x.omega * load_x.omega
                    wy2 = load_y.omega * load_y.omega
                    cx, cy = load_x.damping, load_y.damping
                    inv_det = 1.0 / (1.0 - sigma * sigma)
                    for _ in range(LOAD_SUBSTEPS):
                        ax_l = inv_det * (
                            wx2 * (load_x.defl - sigma * load_y.defl)
                            + cx * (load_x.defl_rate - sigma * load_y.defl_rate)
                        )
                        ay_l = inv_det * (
                            wy2 * (load_y.defl - sigma * load_x.defl)
                            + cy * (load_y.defl_rate - sigma * load_x.defl_rate)
                        )
                        load_x.defl_rate += (ax - ax_l) * hs
                        load_y.defl_rate += (ay - ay_l) * hs
                        load_x.defl += load_x.defl_rate * hs
                        load_y.defl += load_y.defl_rate * hs
                else:
                    load_x.advance(ax, h)
                    load_y.advance(ay, h)
            p2, p1 = p1, p0
            c2, c1 = c1, c0
        self.own = [p2, p1]
        self.cart = [c2, c1]
        self.u_hist = [u2, u1]
        self.ab = (pa[-1], pb[-1])
        self.next_index += count
        return out

    @staticmethod
    def _fill(samples, count, last):
        """Pad a short sample list by holding the last known position."""
        samples = list(samples)
        if len(samples) >= count:
            return samples[:count]
        hold = samples[-1] if samples else last
        return samples + [hold] * (count - len(samples))


class FFTableSender:
    """Paces table entries so the MCU queue cannot overflow.

    An entry may not be transmitted before the MCU has reached the clock of the
    entry ``FLOW_DEPTH`` places earlier in the same stream (the ``minclock`` of the
    command), so at most about ``FLOW_DEPTH`` entries are ever queued on the MCU.
    ``send(clock, vel, torque, minclock)`` is the transport; ``time_to_clock``
    converts print time to MCU clock.
    """

    def __init__(self, send, time_to_clock, max_stream_gap_clock, depth=FLOW_DEPTH):
        self.send = send
        self.time_to_clock = time_to_clock
        self.max_gap = max_stream_gap_clock
        self.recent = collections.deque(maxlen=depth)
        self.sent = 0

    def reset(self):
        self.recent.clear()

    def push(self, entries):
        for t, vel, torque in entries:
            clock = int(self.time_to_clock(t))
            if self.recent and clock - self.recent[-1] > self.max_gap:
                # A new stream after a pause: nothing older is still queued
                self.recent.clear()
            minclock = 0
            if len(self.recent) == self.recent.maxlen:
                minclock = self.recent[0]
            self.send(clock, vel, torque, minclock)
            self.recent.append(clock)
            self.sent += 1
