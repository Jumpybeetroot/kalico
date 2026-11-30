"""Tests for the host feedforward table generator (klippy/extras/tmc4671_ff_table.py)
and its wiring into [tmc4671_sync] (ff_source: host_table).

Three layers: the generator's own maths on analytic trajectories; the generator on
positions sampled from Kalico's real kinematics and smoother C code (a small library
built from klippy/chelper sources); and SYNC_START / flush / SYNC_STOP with test
doubles. Nothing here runs on hardware.
"""

import ctypes
import importlib.util
import math
import pathlib
import subprocess
import tempfile

import pytest

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"
CHELPER = REPO / "klippy" / "chelper"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fft = _load("tmc4671_ff_table_under_test", EXTRAS / "tmc4671_ff_table.py")
shaper_defs = _load("shaper_defs_ff_table_test", EXTRAS / "shaper_defs.py")
# A private copy of the safety tests' doubles (make_sync, FakeGcmd, ...)
fakes = _load("tmc4671_sync_safety_fakes", REPO / "test" / "test_tmc4671_sync_safety.py")

TICK = 0.001
MA_PER_LSB = 1.272


def _generator(rotor=0.0, load=(0.0, 0.0), signs=(1.0, 1.0), belt=((100.0, 0.05), (100.0, 0.05)),
               clamp=2750, kinematics="corexy", vel_gain=1.0, vel_per_mm_s=1.5, **kwargs):
    # Some tests ramp well past any real speed; the position-jump check has its own test
    kwargs.setdefault("max_speed", 1e9)
    loads = tuple(fft.PlannedLoad(f, z) for f, z in belt)
    return fft.FFTableGenerator(TICK, vel_per_mm_s, vel_gain, rotor, load, signs, loads,
                                MA_PER_LSB, lambda: clamp, kinematics=kinematics, **kwargs)


def _sampler(func):
    return lambda start, step, count: [func(start + i * step) for i in range(count)]


def _ramp(t, t0=1.0, accel=20000.0, t_acc=0.02):
    """Rest, constant acceleration for t_acc, then constant speed (mm)."""
    if t <= t0:
        return 0.0
    if t <= t0 + t_acc:
        return 0.5 * accel * (t - t0) ** 2
    return 0.5 * accel * t_acc ** 2 + accel * t_acc * (t - t0 - t_acc)


# ----------------------------------------------------------------------
# Gains and the planned load
# ----------------------------------------------------------------------


def test_table_gains_split_the_rigid_gain_into_rotor_and_load():
    kt, j, rot = 0.22, 8.2e-6, 40.0
    r_p = rot * 1e-3 / (2.0 * math.pi)
    rotor, load_x, load_y = fft.calc_table_gains(0.378, 0.947, 2, rot, kt, j)
    # Rotor + its share of a pure X load is the rigid one-mass gain of the built-in
    # feedforward: (rotor mass + half the axis mass per belt, per motor) * r / kt
    rigid_x = (j / r_p ** 2 + 0.5 * 0.378 / 2) * r_p / kt * 1000.0
    assert rotor + load_x == pytest.approx(rigid_x)
    assert load_y / load_x == pytest.approx(0.947 / 0.378)
    # One motor per belt carries twice the load share; the rotor term does not change
    rotor1, load_x1, _ = fft.calc_table_gains(0.378, 0.947, 1, rot, kt, j)
    assert rotor1 == pytest.approx(rotor) and load_x1 == pytest.approx(2.0 * load_x)
    # Cartesian: the axis load is not shared between two belts
    _, cart_x, _ = fft.calc_table_gains(0.378, 0.947, 1, rot, kt, j, kinematics="cartesian")
    assert cart_x == pytest.approx(2.0 * load_x1)
    with pytest.raises(ValueError):
        fft.calc_table_gains(0.378, 0.947, 2, rot, kt, j, kinematics="delta")
    with pytest.raises(ValueError):
        fft.calc_table_gains(0.378, 0.947, 0, rot, kt, j)


@pytest.mark.parametrize("zeta", [0.05, 0.6, 1.0])
def test_planned_load_settles_on_the_motor_acceleration_and_belt_stretch(zeta):
    freq, accel, h = 100.0, 20000.0, 0.00025
    load = fft.PlannedLoad(freq, zeta)
    load.reset()
    assert load.accel() == 0.0
    peak = 0.0
    for _ in range(1200):                        # 300 ms of constant motor acceleration
        load.advance(accel, h)
        peak = max(peak, load.accel())
    # Whatever the damping, the load ends up accelerating with the motor, trailing it
    # by the belt stretch a / w^2
    assert load.accel() == pytest.approx(accel, rel=1e-3)
    assert load.defl == pytest.approx(accel / (2.0 * math.pi * freq) ** 2, rel=1e-3)
    # A lightly damped belt overshoots on the way (step response of the two-mass model)
    assert (peak > 1.7 * accel) == (zeta < 0.1)
    with pytest.raises(ValueError):
        fft.PlannedLoad(0.0, 0.05)


def test_planned_load_rings_at_the_belt_frequency():
    freq, h = 80.0, 0.00025
    load = fft.PlannedLoad(freq, 0.0)
    load.reset()
    samples = []
    for _ in range(400):                         # 100 ms after a step in motor acceleration
        load.advance(10000.0, h)
        samples.append(load.accel() - 10000.0)
    crossings = [i for i in range(1, len(samples)) if samples[i - 1] < 0.0 <= samples[i]]
    period = (crossings[-1] - crossings[0]) * h / (len(crossings) - 1)
    assert 1.0 / period == pytest.approx(freq, rel=0.01)


# ----------------------------------------------------------------------
# The generator on analytic trajectories
# ----------------------------------------------------------------------


def test_entries_follow_planned_speed_and_rotor_torque():
    gen = _generator(rotor=6.0)
    gen.start(0.95, 0.0, 0.0, 0.0)
    s = _sampler(_ramp)
    entries = gen.generate(s, s, _sampler(lambda t: 0.0), 1.10)
    by_time = {round(t, 6): (vel, trq) for t, vel, trq in entries}
    # Entries sit on the sync tick grid and only cover motion (plus one closing zero)
    assert all(abs(t / TICK - round(t / TICK)) < 1e-6 for t, _, _ in entries)
    assert min(by_time) >= 1.0 - 1e-9
    # Mid-acceleration: speed a*t in register units, torque = rotor gain * a
    vel, trq = by_time[1.010]
    assert vel == round(20000.0 * 0.010 * 1.5)
    assert trq == round(6.0 * 20.0 / MA_PER_LSB)
    # Cruise: constant speed, no torque
    assert by_time[1.050] == (round(400.0 * 1.5), 0)
    assert gen.entries_made == len(entries)


def test_generation_does_not_depend_on_how_the_time_is_chunked():
    def run(ends):
        gen = _generator(rotor=6.0, load=(4.0, 5.0), belt=((90.0, 0.1), (70.0, 0.1)))
        gen.start(0.95, 0.0, 0.0, 0.0)
        s = _sampler(_ramp)
        out = []
        for end in ends:
            out += gen.generate(s, s, _sampler(lambda t: 0.0), end)
        return out
    whole = run([1.10])
    pieces = run([0.9703, 1.0, 1.00013, 1.0181, 1.05, 1.0502, 1.10])
    assert len(whole) > 90
    assert [(round(t, 9), v, q) for t, v, q in pieces] == [(round(t, 9), v, q) for t, v, q in whole]


def test_load_torque_uses_the_planned_load_not_the_motor():
    # A motor step in acceleration: the rotor term jumps at once, the load term follows
    # the belt model and overshoots a lightly damped load
    gen = _generator(rotor=0.0, load=(10.0, 0.0), belt=((100.0, 0.05), (100.0, 0.05)))
    gen.start(0.95, 0.0, 0.0, 0.0)
    s = _sampler(lambda t: _ramp(t, t_acc=0.08))
    entries = gen.generate(s, s, s, 1.07)
    trq = {round(t, 6): q for t, _, q in entries}
    full = 10.0 * 20.0 / MA_PER_LSB                      # load gain * a
    assert abs(trq[1.001]) < 0.25 * full                 # just after the step: still small
    assert max(trq.values()) > 1.5 * full                # rings past the planned value
    assert trq[1.005] > 1.5 * full                       # half a belt period later: near the peak


def test_corexy_and_cartesian_load_signs():
    # A pure Y move on CoreXY: belt A (x+y) moves +, belt B (x-y) moves -
    y = _sampler(lambda t: _ramp(t, t_acc=0.2))
    neg_y = _sampler(lambda t: -_ramp(t, t_acc=0.2))
    belt = ((100.0, 1.0), (100.0, 1.0))                  # heavily damped: settles fast
    a_motor = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0), belt=belt)
    b_motor = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, -1.0), belt=belt)
    for gen, own in ((a_motor, y), (b_motor, neg_y)):
        gen.start(0.95, 0.0, 0.0, 0.0)
        gen.entries = {round(t, 6): (v, q) for t, v, q in gen.generate(own, y, neg_y, 1.15)}
    want = (3.0 + 5.0) * 20.0 / MA_PER_LSB
    assert a_motor.entries[1.100][1] == pytest.approx(want, abs=1.5)
    assert b_motor.entries[1.100][1] == pytest.approx(-want, abs=1.5)
    assert a_motor.entries[1.100][0] == -b_motor.entries[1.100][0] > 0
    # Cartesian X motor: only the X load, the stepper positions are X and Y themselves
    cart = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 0.0), belt=belt,
                      kinematics="cartesian")
    cart.start(0.95, 0.0, 0.0, 0.0)
    x = _sampler(lambda t: _ramp(t, t_acc=0.2))
    got = {round(t, 6): q for t, _, q in cart.generate(x, x, y, 1.15)}
    assert got[1.100] == pytest.approx((3.0 + 4.0) * 20.0 / MA_PER_LSB, abs=1.5)
    with pytest.raises(ValueError):
        _generator(kinematics="delta")


def test_torque_is_clamped_and_the_clamp_can_change():
    clamp = {"lsb": 40}
    loads = (fft.PlannedLoad(100.0, 0.05), fft.PlannedLoad(100.0, 0.05))
    gen = fft.FFTableGenerator(TICK, 1.5, 1.0, 6.0, (0.0, 0.0), (1.0, 1.0), loads,
                               MA_PER_LSB, lambda: clamp["lsb"])
    gen.start(0.95, 0.0, 0.0, 0.0)
    s = _sampler(_ramp)
    zero = _sampler(lambda t: 0.0)
    first = gen.generate(s, s, zero, 1.010)
    assert max(q for _, _, q in first) == 40              # 94 LSB unclamped
    clamp["lsb"] = 0                                      # host trimmed the clamp to nothing
    later = gen.generate(s, s, zero, 1.019)
    assert later and all(q == 0 for _, _, q in later)
    assert all(v > 0 for _, v, _ in later)                # the speed offset is unaffected


def test_idle_is_not_streamed_and_a_stream_ends_on_one_zero_entry():
    def pulse(t):                                         # move 1.0 -> 1.02, stop, rest
        if t <= 1.0:
            return 0.0
        if t <= 1.01:
            return 0.5 * 20000.0 * (t - 1.0) ** 2
        if t <= 1.02:
            return 2.0 - 0.5 * 20000.0 * (1.02 - t) ** 2
        return 2.0
    gen = _generator(rotor=6.0)
    gen.start(0.5, 0.0, 0.0, 0.0)
    s = _sampler(pulse)
    entries = gen.generate(s, s, _sampler(lambda t: 0.0), 1.5)
    assert len(entries) < 30                              # not one per tick for a second
    assert entries[-1][1:] == (0, 0)
    assert all(e[1:] != (0, 0) for e in entries[:-1])
    assert gen.generate(s, s, _sampler(lambda t: 0.0), 2.5) == []
    gen.stop()
    assert gen.generate(s, s, s, 3.5) == []


def test_times_the_move_queue_does_not_cover_count_as_rest():
    gen = _generator(rotor=6.0)
    gen.start(0.95, 7.0, 7.0, 0.0)
    # The sampler returns nothing: the machine is taken to rest at its start position
    assert gen.generate(lambda *a: [], lambda *a: [], lambda *a: [], 1.2) == []
    # A sampler that stops early: the rest of the span holds the last position
    def short(start, step, count):
        return [7.0 + 0.001 * i for i in range(min(count, 8))]
    entries = gen.generate(short, short, short, 1.3)
    assert entries and entries[-1][1:] == (0, 0)
    assert gen.own == [7.007, 7.007]


def test_a_position_jump_is_not_turned_into_speed_or_torque():
    # Homing or SET_KINEMATIC_POSITION moves the planned position without any motion
    def jumpy(t):
        return _ramp(t) + (150.0 if t > 1.0302 else 0.0)
    gen = _generator(rotor=6.0, load=(4.0, 0.0), max_speed=fft.MAX_SPEED_MM_S)
    gen.start(0.95, 0.0, 0.0, 0.0)
    s = _sampler(jumpy)
    entries = gen.generate(s, s, _sampler(lambda t: 0.0), 1.08)
    assert gen.jumps == 1
    cruise_vel = round(400.0 * 1.5)
    assert max(abs(v) for _, v, _ in entries) == cruise_vel       # not 150 mm in 0.25 ms
    # No torque beyond the plain acceleration ramp before the jump
    assert max(abs(q) for _, _, q in entries) <= round((6.0 + 4.0) * 20.0 / MA_PER_LSB * 2.0)
    # The stream is closed at the jump, then picks the motion up again behind it
    times = [t for t, _, _ in entries]
    assert times == sorted(times) and len(set(times)) == len(times)
    closing = [e for e in entries if e[1:] == (0, 0)]
    assert len(closing) == 1 and 1.030 <= closing[0][0] <= 1.031
    after = [e for e in entries if e[0] > 1.0315]
    assert len(after) > 40 and all(e[1:] == (cruise_vel, 0) for e in after)
    # A jump in the other belt alone resets too (the Cartesian load would see it)
    gen2 = _generator(rotor=6.0, load=(4.0, 5.0), max_speed=fft.MAX_SPEED_MM_S)
    gen2.start(0.95, 0.0, 0.0, 0.0)
    plain = _sampler(_ramp)
    gen2.generate(plain, plain, _sampler(lambda t: 80.0 if t > 1.02 else 0.0), 1.05)
    assert gen2.jumps == 1
    # A lower speed ceiling treats fast motion itself as a jump
    slow = _generator(rotor=6.0, max_speed=100.0)
    slow.start(0.95, 0.0, 0.0, 0.0)
    slow.generate(plain, plain, plain, 1.05)
    assert slow.jumps > 10


def test_entry_spacing_and_time_offset():
    gen = _generator(rotor=6.0, entry_ticks=2, time_offset=-0.0001)
    gen.start(0.95, 0.0, 0.0, 0.0)
    s = _sampler(_ramp)
    times = [t for t, _, _ in gen.generate(s, s, _sampler(lambda t: 0.0), 1.03)]
    assert len(times) >= 10
    assert all(b - a == pytest.approx(0.002) for a, b in zip(times, times[1:]))
    assert all(abs((t + 0.0001) / 0.002 - round((t + 0.0001) / 0.002)) < 1e-6 for t in times)
    with pytest.raises(ValueError):
        _generator(entry_ticks=0)


# ----------------------------------------------------------------------
# Pacing
# ----------------------------------------------------------------------


def test_sender_paces_entries_against_the_mcu_queue():
    sent = []
    sender = fft.FFTableSender(lambda *a: sent.append(a), lambda t: int(round(t * 1e6)),
                               max_stream_gap_clock=16000, depth=20)
    sender.push([(1.0 + 0.001 * i, i, -i) for i in range(50)])
    assert [s[0] for s in sent] == [1000000 + 1000 * i for i in range(50)]
    assert [s[1:3] for s in sent[:3]] == [(0, 0), (1, -1), (2, -2)]
    # The first 20 may go at once; after that each waits for the entry 20 places earlier
    assert all(s[3] == 0 for s in sent[:20])
    assert [s[3] for s in sent[20:]] == [s[0] for s in sent[:30]]
    assert fft.FLOW_DEPTH < 31                            # the MCU queue holds 31 entries
    # A new stream after a pause does not wait on entries the MCU has long since played
    sender.push([(2.0, 5, 5), (2.001, 6, 6)])
    assert sent[-2][3] == 0 and sent[-1][3] == 0
    assert sender.sent == 52
    sender.reset()
    assert not sender.recent


# ----------------------------------------------------------------------
# On Kalico's real kinematics and smoother C code
# ----------------------------------------------------------------------

STUBS = r'''
#include <stdint.h>
struct stepcompress;
int stepcompress_append(struct stepcompress *sc, int sdir, double print_time, double step_time)
{ (void)sc; (void)sdir; (void)print_time; (void)step_time; return 0; }
int stepcompress_commit(struct stepcompress *sc) { (void)sc; return 0; }
int stepcompress_get_step_dir(struct stepcompress *sc) { (void)sc; return 0; }
'''


@pytest.fixture(scope="module")
def clib():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "stubs.c").write_text(STUBS)
        so_path = tmp / "libchelper_ff_test.so"
        sources = [str(CHELPER / name) for name in (
            "itersolve.c", "trapq.c", "kin_corexy.c", "kin_shaper.c", "integrate.c")]
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-w", f"-I{CHELPER}", *sources,
             str(tmp / "stubs.c"), "-lm", "-o", str(so_path)],
            check=True)
        lib = ctypes.CDLL(str(so_path))
        dbl, ptr = ctypes.c_double, ctypes.c_void_p
        lib.trapq_alloc.restype = ptr
        lib.trapq_append.argtypes = [ptr] + [dbl] * 13
        lib.corexy_stepper_alloc.restype = ptr
        lib.corexy_stepper_alloc.argtypes = [ctypes.c_char]
        lib.input_shaper_alloc.restype = ptr
        lib.input_shaper_set_sk.argtypes = [ptr, ptr]
        lib.input_shaper_set_smoother_params.argtypes = [
            ptr, ctypes.c_char, ctypes.c_int, ctypes.POINTER(dbl), dbl]
        lib.itersolve_set_trapq.argtypes = [ptr, ptr, dbl]
        lib.itersolve_sample_positions.argtypes = [
            ptr, dbl, dbl, ctypes.c_int32, ctypes.POINTER(dbl)]
        lib.itersolve_sample_positions.restype = ctypes.c_int32
        yield lib


BELT_HZ, BELT_ZETA, ACCEL, SPEED = 100.0, 0.05, 25000.0, 300.0


def _machine(clib, axis, smoother=True):
    """A CoreXY move queue with one accel / cruise / decel move along X or Y at t = 1 s."""
    tq = clib.trapq_alloc()
    steppers = []
    for kind in (b"+", b"-"):
        sk = clib.corexy_stepper_alloc(kind)
        if smoother:
            coeffs, t_sm = shaper_defs.get_flatness_smoother(
                BELT_HZ, BELT_ZETA, normalize_coeffs=False)
            shaped = clib.input_shaper_alloc()
            assert clib.input_shaper_set_sk(shaped, sk) == 0
            arr = (ctypes.c_double * len(coeffs))(*coeffs)
            for ax in (b"x", b"y"):
                assert clib.input_shaper_set_smoother_params(
                    shaped, ax, len(coeffs), arr, t_sm) == 0
            sk = shaped
        clib.itersolve_set_trapq(sk, tq, 0.0125)
        steppers.append(sk)
    t_acc = SPEED / ACCEL
    rx, ry = (1.0, 0.0) if axis == "x" else (0.0, 1.0)
    clib.trapq_append(tq, 1.0, t_acc, 0.05, t_acc, 10.0, 20.0, 0.0, rx, ry, 0.0,
                      0.0, SPEED, ACCEL)
    dist = SPEED * (t_acc + 0.05)
    # A stationary move so the queue covers the time after the stop
    clib.trapq_append(tq, 1.0 + 2 * t_acc + 0.05, 0.0, 0.3, 0.0,
                      10.0 + rx * dist, 20.0 + ry * dist, 0.0, rx, ry, 0.0, 0.0, 0.0, 0.0)

    def sampler(sk):
        def sample(start, step, count):
            buf = (ctypes.c_double * count)()
            n = clib.itersolve_sample_positions(sk, start, step, count, buf)
            return list(buf[0:n])
        return sample
    return sampler(steppers[0]), sampler(steppers[1]), t_acc


def test_sampler_reports_only_times_the_move_queue_covers(clib):
    sample_a, sample_b, t_acc = _machine(clib, "x", smoother=False)
    # Unsmoothed CoreXY: A = x + y, B = x - y, at rest at (10, 20) before the move
    assert sample_a(1.0, 0.001, 1) == [pytest.approx(30.0)]
    assert sample_b(1.0, 0.001, 1) == [pytest.approx(-10.0)]
    mid = sample_a(1.0 + 0.5 * t_acc, 0.001, 1)[0]
    assert mid == pytest.approx(30.0 + 0.5 * ACCEL * (0.5 * t_acc) ** 2)
    # Before the queued moves there is nothing; past the last move the list is cut short
    assert sample_a(-5.0, 0.001, 4) == []
    end = 1.0 + 2 * t_acc + 0.05 + 0.3
    got = sample_a(end - 0.0105, 0.001, 50)
    assert 10 <= len(got) <= 11
    assert sample_a(0.99, 0.001, 0) == []


@pytest.mark.parametrize("axis", ["x", "y"])
def test_generator_on_real_kinematics_with_a_stretch_compensating_smoother(clib, axis):
    sample_a, sample_b, t_acc = _machine(clib, axis)
    rotor, load_x, load_y = 3.0, 4.0, 5.0
    belt = ((BELT_HZ, BELT_ZETA), (BELT_HZ, BELT_ZETA))
    results = {}
    for name, own, signs in (("a", sample_a, (1.0, 1.0)), ("b", sample_b, (1.0, -1.0))):
        gen = _generator(rotor=rotor, load=(load_x, load_y), signs=signs, belt=belt)
        gen.start(0.95, own(0.95, 0.001, 1)[0], sample_a(0.95, 0.001, 1)[0],
                  sample_b(0.95, 0.001, 1)[0])
        entries = []
        for end in (1.004, 1.0301, 1.07, 1.2):            # several flushes
            entries += gen.generate(own, sample_a, sample_b, end)
        results[name] = {round(t, 6): (v, q) for t, v, q in entries}
    load_gain = load_x if axis == "x" else load_y
    full = (rotor + load_gain) * (ACCEL * 1e-3) / MA_PER_LSB
    # Belt B runs backwards on a Y move (x - y); everything about it flips sign
    b_dir = 1.0 if axis == "x" else -1.0
    a, b = results["a"], results["b"]
    # Middle of the acceleration: the 7 ms kernel sits inside the 12 ms ramp, so motor
    # and planned load both accelerate at the commanded rate
    t_mid = round(1.0 + 0.5 * t_acc, 3)
    assert a[t_mid][1] == pytest.approx(full, abs=2.0)
    assert b[t_mid][1] == pytest.approx(b_dir * full, abs=2.0)
    # Cruise: planned speed, no torque
    t_cruise = round(1.0 + t_acc + 0.025, 3)
    assert a[t_cruise] == (round(SPEED * 1.5), 0)
    assert b[t_cruise] == (round(b_dir * SPEED * 1.5), 0)
    # The smoother puts the belt stretch back, so the planned load does not ring: once
    # the kernel has passed the end of the move the stream stops on a zero entry. With a
    # conventional smoother the load model would keep ringing for tens of milliseconds.
    t_stop = 1.0 + 2 * t_acc + 0.05
    last = max(a)
    assert a[last] == (0, 0)
    assert last < t_stop + 0.0035 + 0.004                 # half the 7 ms window, plus slack
    # Nothing rings on the way either: the torque stays between the two plateaus, give
    # or take the kernel's pre-lead (L1 norm 1.17, so under 10% either side)
    torques = [q for _, q in a.values()]
    assert -1.1 * full < min(torques) and max(torques) < 1.1 * full


def test_a_belt_model_off_the_smoother_frequency_shows_up_as_ringing_torque(clib):
    # Control for the test above: with the load model 20% below the frequency the
    # smoother compensates, the planned load rings on after the stop and so does the
    # torque stream
    sample_a, sample_b, t_acc = _machine(clib, "x")
    t_stop = 1.0 + 2 * t_acc + 0.05
    last = {}
    for name, freq in (("matched", BELT_HZ), ("off", 0.8 * BELT_HZ)):
        gen = _generator(rotor=3.0, load=(4.0, 5.0), belt=((freq, BELT_ZETA), (freq, BELT_ZETA)))
        gen.start(0.95, sample_a(0.95, 0.001, 1)[0], sample_a(0.95, 0.001, 1)[0],
                  sample_b(0.95, 0.001, 1)[0])
        entries = gen.generate(sample_a, sample_a, sample_b, 1.3)
        last[name] = max(t for t, _, q in entries if q != 0)
    assert last["matched"] < t_stop + 0.0075
    assert last["off"] > t_stop + 0.030


# ----------------------------------------------------------------------
# [tmc4671_sync] wiring with test doubles
# ----------------------------------------------------------------------


class _Kin:
    __module__ = "kinematics.corexy"

    def __init__(self, steppers):
        self._steppers = steppers

    def get_steppers(self):
        return self._steppers


class _Stepper:
    def __init__(self, name, pos):
        self.name, self.pos = name, pos

    def get_name(self):
        return self.name

    def get_commanded_position(self):
        return self.pos


class _Toolhead:
    def __init__(self, kin):
        self.kin = kin
        self.max_accel = 20000.0
        self.max_velocity = 500.0

    def wait_moves(self):
        pass

    def get_kinematics(self):
        return self.kin

    def get_last_move_time(self):
        return 0.95


class _MotionQueuing:
    def __init__(self):
        self.callbacks = []

    def register_flush_callback(self, cb, can_add_trapq=False):
        self.callbacks.append(cb)

    def unregister_flush_callback(self, cb):
        self.callbacks.remove(cb)


def _table_sync(extra=None, kin_cls=_Kin, leader="stepper_x", follower=None,
                samplers=None):
    """A position_equalizer sync object with ff_source: host_table and doubles around it."""
    queues = []

    class Mcu(fakes.FakeMcu):
        def alloc_command_queue(self):
            queues.append(object())
            return queues[-1]

        def lookup_command(self, fmt, cq=None):
            cmd = TableCmd(self.log, fmt.split()[0])
            cmd.cq = cq
            return cmd

        def lookup_query_command(self, req, resp, oid=None):
            cmd = super().lookup_query_command(req, resp, oid=oid)
            if req.startswith("tmc4671_sync_ff_table_status"):
                cmd.response = {"motor": 0, "enable": 1, "queued": 3, "polarity": 1,
                                "fault": 0, "applied": 40, "underruns": 0,
                                "rejected": 0}
            return cmd

        def print_time_to_clock(self, print_time):
            return int(round(print_time * 520_000_000))

    class TableCmd(fakes.FakeCmd):
        def send(self, args, minclock=0, reqclock=0):
            self.log.append(("cmd", self.name, list(args), minclock, reqclock))
            return self.response

    cfg = {"ff_source": "host_table", "ff_velocity_gain": 1.0, "ff_accel_ma_per_m_s2": 0.0,
           "ff_table_rotor_ma_per_m_s2": 6.0, "ff_table_load_x_ma_per_m_s2": 4.0,
           "ff_table_load_y_ma_per_m_s2": 5.0, "ff_table_belt_freq_x": 105.0,
           "ff_table_belt_freq_y": 75.0}
    cfg.update(extra or {})
    saved = fakes.FakeMcu
    fakes.FakeMcu = Mcu
    try:
        sync, log, leader_tmc, follower_tmc = fakes.make_sync(extra_cfg=cfg)
    finally:
        fakes.FakeMcu = saved
    steppers = [_Stepper("stepper_x", 30.0), _Stepper("stepper_x1", 30.0),
                _Stepper("stepper_y", -10.0), _Stepper("stepper_y1", -10.0)]
    mq = _MotionQueuing()
    sync.printer.objs["toolhead"] = _Toolhead(kin_cls(steppers))
    sync.printer.objs["motion_queuing"] = mq
    sync.leader_name = leader
    if follower is not None:
        sync.follower_name = follower
    moving = _sampler(lambda t: 30.0 + _ramp(t))
    still = _sampler(lambda t: -10.0)
    samplers = samplers or {"stepper_x": moving, "stepper_y": still}
    sync._ff_table_sampler_factory = lambda stepper: samplers[stepper.get_name()]
    sync.test_follower_tmc = follower_tmc
    return sync, log, mq, queues


def _cmds(log, name):
    return [e for e in log if e[0] == "cmd" and e[1] == name]


def test_host_table_is_off_unless_configured():
    sync, log, _, _ = fakes.make_sync()
    assert sync.ff_source == "internal" and not sync._ff_table_torque_requested()
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert _cmds(log, "tmc4671_sync_config_ff_table") == []
    assert _cmds(log, "tmc4671_sync_queue_ff") == []
    assert sync._ff_table_streams == []
    assert "Feedforward table" not in sync._ff_table_text()


def test_sync_start_streams_the_table_and_sync_stop_ends_it():
    sync, log, mq, queues = _table_sync()
    assert len(queues) == 1 and sync.cmd_sync_queue_ff.cq is queues[0]
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    # The table is switched on after the sync task has started
    names = [e[1] for e in log if e[0] == "cmd"]
    assert names.index("tmc4671_sync_config_ff_table") > names.index("tmc4671_sync_start")
    cfg = _cmds(log, "tmc4671_sync_config_ff_table")[-1][2]
    assert cfg[1:4] == [1, 16, 0]                       # on, 16-tick gap, polarity learned
    assert mq.callbacks == [sync._ff_table_flush]
    # Motion flushes turn into queued entries, in clock order, paced with minclock
    for step_gen_time in (1.004, 1.02, 1.06):
        mq.callbacks[0](step_gen_time - 0.05, step_gen_time)
    sent = _cmds(log, "tmc4671_sync_queue_ff")
    assert len(sent) > 50
    assert all(e[2][1] == 0 for e in sent)              # a pair shares table 0
    clocks = [e[2][2] for e in sent]
    assert clocks == sorted(clocks) and len(set(clocks)) == len(clocks)
    assert all(e[4] == e[2][2] for e in sent)           # reqclock is the entry's own clock
    assert all(e[3] == 0 for e in sent[:20])
    assert [e[3] for e in sent[20:]] == clocks[:len(sent) - 20]
    # Speed in rpm (60 / rotation distance per mm/s) and rotor + X load torque, belt A
    by_clock = {e[2][2]: e[2][3:] for e in sent}
    vel, trq = by_clock[int(round(1.010 * 520_000_000))]
    assert vel == round(20000.0 * 0.010 * 60.0 / 40.0)
    assert 0 < trq <= sync.ff_max_torque_lsb
    cruise = by_clock[int(round(1.050 * 520_000_000))]
    assert cruise[0] == round(400.0 * 60.0 / 40.0)
    # Motion faster than 3x max_velocity would count as a position jump
    assert [m for m, _, _, _ in sync._ff_table_streams] == [0]
    gen = sync._ff_table_streams[0][1]
    assert gen.max_step == pytest.approx(3.0 * 500.0 * 0.00025) and gen.jumps == 0
    dump = sync._ff_table_text()
    assert "queued=3" in dump and "polarity=same" in dump and "sent=%d" % len(sent) in dump
    # SYNC_STOP: no more entries, callback removed, source back to the built-in default
    sync.cmd_SYNC_STOP(fakes.FakeGcmd())
    assert mq.callbacks == [] and sync._ff_table_streams == []
    assert _cmds(log, "tmc4671_sync_config_ff_table")[-1][2][1] == 0
    names = [e[1] for e in log if e[0] == "cmd"]
    assert names.index("tmc4671_sync_stop") < len(names) - 1
    before = len(_cmds(log, "tmc4671_sync_queue_ff"))
    sync._ff_table_flush(1.2, 1.3)
    assert len(_cmds(log, "tmc4671_sync_queue_ff")) == before


def test_table_torque_is_clamped_to_the_burst_trimmed_value():
    sync, log, mq, _ = _table_sync({"ff_table_rotor_ma_per_m_s2": 150.0})
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert sync.ff_max_torque_lsb < 1179                # trimmed below the 1500 mA request
    mq.callbacks[0](0.97, 1.02)
    torques = [e[2][4] for e in _cmds(log, "tmc4671_sync_queue_ff")]
    assert max(torques) == sync.ff_max_torque_lsb       # 2360 LSB unclamped
    # The MCU gets the same trimmed clamp through tmc4671_sync_config_ff
    assert _cmds(log, "tmc4671_sync_config_ff")[-1][2][5] == sync.ff_max_torque_lsb


def test_table_torque_is_refused_when_burst_current_leaves_no_room():
    sync, log, mq, _ = _table_sync()
    # Torque limit already at the burst rating on both drivers
    for driver in (sync.leader, sync.follower):
        driver.mcu_tmc.regs["PID_TORQUE_FLUX_LIMITS"] = fakes.BURST_LSB
    with pytest.raises(Exception) as err:
        sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert "torque feedforward refused" in str(err.value)
    assert _cmds(log, "tmc4671_sync_start") == [] and mq.callbacks == []


@pytest.mark.parametrize("extra,kin_module,leader,needle", [
    ({}, "kinematics.delta", "stepper_x", "not delta"),
    ({}, "kinematics.corexy", "stepper_z", "which belt"),
])
def test_sync_start_refuses_a_machine_the_table_cannot_model(extra, kin_module, leader, needle):
    kin_cls = type("Kin", (_Kin,), {"__module__": kin_module})
    sync, log, mq, _ = _table_sync(extra, kin_cls=kin_cls, leader=leader)
    with pytest.raises(Exception) as err:
        sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert needle in str(err.value)
    # Refused before anything was changed
    assert _cmds(log, "tmc4671_sync_start") == [] and mq.callbacks == []
    assert not sync._is_sync_active


def test_config_rejects_table_settings_that_cannot_work():
    with pytest.raises(Exception) as err:
        _table_sync({"ff_table_belt_freq_y": None})
    assert "ff_table_belt_freq_y" in str(err.value)
    with pytest.raises(Exception) as err:
        _table_sync({"sync_mode": "torque_mirror"})
    assert "position_equalizer or feedforward" in str(err.value)
    # No load gain on an axis: its belt frequency is not needed
    sync, _, _, _ = _table_sync({"ff_table_load_y_ma_per_m_s2": 0.0,
                                 "ff_table_belt_freq_y": None})
    assert sync._resolve_ff_table_setup()["belt"][1][0] == 100.0


def test_a_failing_generator_stops_itself_and_never_raises_into_motion():
    sync, log, mq, _ = _table_sync()
    sync.cmd_SYNC_START(fakes.FakeGcmd())

    def broken(start, step, count):
        raise RuntimeError("sampler broke")
    sync._ff_table_streams = [(m, g, snd, (broken, broken, broken))
                              for m, g, snd, _ in sync._ff_table_streams]
    mq.callbacks[0](0.97, 1.02)                          # must not raise
    assert sync._ff_table_error == "sampler broke"
    assert not sync._ff_table_streams[0][1].active
    assert "HOST GENERATOR STOPPED (sampler broke)" in sync._ff_table_text()
    assert _cmds(log, "tmc4671_sync_queue_ff") == []
    sync.cmd_SYNC_STOP(fakes.FakeGcmd())                 # still stops cleanly


def test_belt_b_motor_gets_the_opposite_y_load_sign():
    sync, _, _, _ = _table_sync(leader="stepper_y")
    setup = sync._resolve_ff_table_setup()
    assert setup["load_signs"] == (1.0, -1.0) and setup["own"].get_name() == "stepper_y"
    assert setup["a"].get_name() == "stepper_x" and setup["b"].get_name() == "stepper_y"
    assert _table_sync()[0]._resolve_ff_table_setup()["load_signs"] == (1.0, 1.0)
    cart = type("Kin", (_Kin,), {"__module__": "kinematics.cartesian"})
    assert _table_sync(kin_cls=cart)[0]._resolve_ff_table_setup()["load_signs"] == (1.0, 0.0)


# ----------------------------------------------------------------------
# sync_mode: feedforward (two independent motors, a 2WD board)
# ----------------------------------------------------------------------

FF_MODE = {"sync_mode": "feedforward"}


def _y_move_samplers():
    # A pure Y move on CoreXY: the x+y belt runs forward, the x-y belt backward
    return {"stepper_x": _sampler(lambda t: 30.0 + _ramp(t)),
            "stepper_y": _sampler(lambda t: -10.0 - _ramp(t))}


def test_feedforward_mode_streams_one_table_per_motor():
    sync, log, mq, _ = _table_sync(FF_MODE, follower="stepper_y",
                                   samplers=_y_move_samplers())
    mcu = sync.leader.mcu_tmc.tmc_spi.spi.get_mcu()
    assert any("sync_mode=2" in c for c in mcu.config_cmds if c.startswith("config_tmc4671_sync"))
    writes_before = [e for e in log if e[0] in ("reg_write", "raw_write")]
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    # Neither motor is re-armed: no mode change, no target or integrator writes
    assert [e for e in log if e[0] in ("reg_write", "raw_write")] == writes_before
    assert sync.test_follower_tmc.fields == {"PID_POSITION_I": 0, "PID_VELOCITY_I": 0,
                                             "MODE_MOTION": 3}
    start = _cmds(log, "tmc4671_sync_start")[-1][2]
    assert start[3] == 0                                 # no position offset latched
    assert [m for m, _, _, _ in sync._ff_table_streams] == [0, 1]
    signs = [gen.load_signs for _, gen, _, _ in sync._ff_table_streams]
    assert signs == [(1.0, 1.0), (1.0, -1.0)]
    for step_gen_time in (1.004, 1.03):
        mq.callbacks[0](step_gen_time - 0.05, step_gen_time)
    sent = _cmds(log, "tmc4671_sync_queue_ff")
    by_motor = {m: [e for e in sent if e[2][1] == m] for m in (0, 1)}
    assert len(by_motor[0]) > 20 and len(by_motor[0]) == len(by_motor[1])
    # Each motor gets the speed of its own belt
    at = int(round(1.010 * 520_000_000))
    v0 = next(e[2][3] for e in by_motor[0] if e[2][2] == at)
    v1 = next(e[2][3] for e in by_motor[1] if e[2][2] == at)
    assert v0 == -v1 == round(20000.0 * 0.010 * 60.0 / 40.0)
    # ...and a torque of its own sign: rotor and Y load both act along the belt
    t0 = next(e[2][4] for e in by_motor[0] if e[2][2] == at)
    t1 = next(e[2][4] for e in by_motor[1] if e[2][2] == at)
    assert t0 > 0 > t1
    # Each stream is paced on its own
    for m in (0, 1):
        clocks = [e[2][2] for e in by_motor[m]]
        assert clocks == sorted(clocks)
        assert all(e[3] == 0 for e in by_motor[m][:20])
    dump = sync._ff_table_text()
    assert "Feedforward table 'stepper_x'" in dump and "Feedforward table 'stepper_y'" in dump
    status = [e for e in log if e[0] == "cmd" and e[1] == "tmc4671_sync_ff_table_status"]
    assert [e[2][1] for e in status[-2:]] == [0, 1]
    sync.cmd_SYNC_STOP(fakes.FakeGcmd())
    assert sync._ff_table_streams == [] and mq.callbacks == []
    assert [e for e in log if e[0] in ("reg_write", "raw_write")] == writes_before
    assert sync.test_follower_tmc.fields["MODE_MOTION"] == 3


def test_feedforward_mode_refuses_what_it_cannot_run():
    with pytest.raises(Exception) as err:
        _table_sync({"sync_mode": "feedforward", "ff_source": "internal"})
    assert "needs ff_source: host_table" in str(err.value)
    with pytest.raises(Exception) as err:
        _table_sync(dict(FF_MODE, follower_stepper="stepper_x1"))
    assert "follower_stepper does not apply" in str(err.value)
    # Both drivers on the same belt: that is a pair, not two independent motors
    sync, log, mq, _ = _table_sync(FF_MODE)
    with pytest.raises(Exception) as err:
        sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert "one motor per belt" in str(err.value)
    assert _cmds(log, "tmc4671_sync_start") == [] and mq.callbacks == []
    # The table still needs position_equalizer or feedforward
    with pytest.raises(Exception) as err:
        _table_sync({"sync_mode": "torque_mirror"})
    assert "position_equalizer or feedforward" in str(err.value)


def test_feedforward_mode_keeps_the_burst_current_refusal():
    sync, log, mq, _ = _table_sync(FF_MODE, follower="stepper_y")
    for driver in (sync.leader, sync.follower):
        driver.mcu_tmc.regs["PID_TORQUE_FLUX_LIMITS"] = fakes.BURST_LSB
    with pytest.raises(Exception) as err:
        sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert "torque feedforward refused" in str(err.value)
    assert _cmds(log, "tmc4671_sync_start") == []
