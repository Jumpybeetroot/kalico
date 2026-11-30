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
                 belt_freq=None):
        if kinematics not in SUPPORTED_KINEMATICS:
            raise ValueError("feedforward table supports %s kinematics only"
                             % (" and ".join(SUPPORTED_KINEMATICS),))
        if tick_time <= 0.0 or ma_per_lsb <= 0.0 or entry_ticks < 1:
            raise ValueError("tick time and current scale must be positive, "
                             "entry_ticks at least 1")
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
        # Largest change of a planned position between two samples that is still motion
        self.max_step = max_speed * self.h
        self.jumps = 0
        self.resync = 0
        self.active = False
        self.next_index = 0
        self.last_sent_nonzero = False
        self.entries_made = 0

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
        load_x, load_y = self.loads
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
                self.resync = 1
                continue
            if self.resync:
                # Second sample after a jump: history only
                self.resync -= 1
                p2, p1 = p1, p0
                c2, c1 = c1, c0
                continue
            if k % self.entry_every == 0:
                vel = (p0 - p2) / (2.0 * h)
                acc = (p0 - 2.0 * p1 + p2) / (h * h)
                torque_ma = 1e-3 * (
                    self.rotor_gain * acc
                    + self.load_signs[0] * self.load_gains[0] * load_x.accel()
                    + self.load_signs[1] * self.load_gains[1] * load_y.accel())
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
            # Advance the planned loads to index j with the motor-side Cartesian
            # acceleration at index j - 1
            if self.belt_freq is not None:
                load_x.set_freq(self.belt_freq("x", c1[0], c1[1]))
                load_y.set_freq(self.belt_freq("y", c1[0], c1[1]))
            load_x.advance((c0[0] - 2.0 * c1[0] + c2[0]) / (h * h), h)
            load_y.advance((c0[1] - 2.0 * c1[1] + c2[1]) / (h * h), h)
            p2, p1 = p1, p0
            c2, c1 = c1, c0
        self.own = [p2, p1]
        self.cart = [c2, c1]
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
