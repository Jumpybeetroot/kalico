"""Host unit tests for Phase 3A (1-pole causal Kelvin-Voigt stretch filter),
Phase 4A (span-weighted AWD torque FF), Phase 4B (smooth Coulomb rail friction
FF), and their config wiring in [tmc4671_sync].
"""

import importlib.util
import math
import pathlib

import pytest

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fft = _load("tmc4671_ff_table_phases_under_test", EXTRAS / "tmc4671_ff_table.py")
fakes = _load("tmc4671_sync_safety_fakes_phases", REPO / "test" / "test_tmc4671_sync_safety.py")

TICK = 0.001
MA_PER_LSB = 1.272


def _generator(rotor=0.0, load=(0.0, 0.0), signs=(1.0, 1.0),
               belt=((111.21, 0.065), (111.21, 0.065)),
               clamp=2750, kinematics="corexy", vel_gain=1.0,
               vel_per_mm_s=1.5, **kwargs):
    kwargs.setdefault("max_speed", 1e9)
    loads = tuple(fft.PlannedLoad(f, z) for f, z in belt)
    return fft.FFTableGenerator(
        TICK, vel_per_mm_s, vel_gain, rotor, load, signs, loads,
        MA_PER_LSB, lambda: clamp, kinematics=kinematics, **kwargs,
    )


def _sampler(func):
    return lambda start, step, count: [func(start + i * step) for i in range(count)]


def _smooth_s_curve_profile(t, t0=0.01, t_ramp=0.010, t_cruise=0.030, v_max=500.0):
    """C^2 smooth ramp-up, constant-velocity cruise, and ramp-down (mm, mm/s, mm/s^2).

    Uses a raised-cosine acceleration pulse ``a(s) = A_peak * 0.5 * (1 - cos(2*pi*s))``
    so position, velocity, and acceleration are all continuous everywhere.
    """
    t_rel = t - t0
    if t_rel <= 0.0:
        return 0.0, 0.0, 0.0
    # Ramp up: [0, t_ramp]
    # v(s) = v_max * (s - sin(2*pi*s)/(2*pi))
    # x(s) = v_max * t_ramp * (0.5*s^2 + (cos(2*pi*s) - 1)/(4*pi^2))
    x_ramp = 0.5 * v_max * t_ramp
    if t_rel < t_ramp:
        s = t_rel / t_ramp
        x = v_max * t_ramp * (0.5 * s * s + (math.cos(2.0 * math.pi * s) - 1.0) / (4.0 * math.pi * math.pi))
        v = v_max * (s - math.sin(2.0 * math.pi * s) / (2.0 * math.pi))
        a = (v_max / t_ramp) * (1.0 - math.cos(2.0 * math.pi * s))
        return x, v, a
    if t_rel < t_ramp + t_cruise:
        dt = t_rel - t_ramp
        return x_ramp + v_max * dt, v_max, 0.0
    t_dec = t_rel - t_ramp - t_cruise
    if t_dec < t_ramp:
        s = t_dec / t_ramp
        x_end_cruise = x_ramp + v_max * t_cruise
        # Mirror of ramp-up: v = v_max - v_up(s), a = -a_up(s)
        x_up = v_max * t_ramp * (0.5 * s * s + (math.cos(2.0 * math.pi * s) - 1.0) / (4.0 * math.pi * math.pi))
        v_up = v_max * (s - math.sin(2.0 * math.pi * s) / (2.0 * math.pi))
        a_up = (v_max / t_ramp) * (1.0 - math.cos(2.0 * math.pi * s))
        return x_end_cruise + v_max * t_dec - x_up, v_max - v_up, -a_up
    return 2.0 * x_ramp + v_max * t_cruise, 0.0, 0.0


def _simulate_real_kv_belt(freq_hz, zeta, inverse_mode, dt=5e-6):
    """Simulate a real internally damped Kelvin-Voigt belt plant G_B(s)
    driven by BeltStretchFilter(mode=inverse_mode) on a 500 mm/s smooth move.

    Plant ODE: x_L'' = w^2 * (x_m - x_L) + 2*zeta*w * (v_m - v_L).
    Returns (cruise_shift_um, post_move_ring_um).
    """
    omega = 2.0 * math.pi * freq_hz
    w2 = omega * omega
    c = 2.0 * zeta * omega
    sf = fft.BeltStretchFilter(freq_hz, zeta, mode=inverse_mode)

    x_load = 0.0
    v_load = 0.0
    x_m_prev = 0.0
    t_total = 0.080
    n_steps = int(round(t_total / dt))
    cruise_errs = []
    ring_errs = []

    for i in range(n_steps):
        t = i * dt
        x_ref, v_ref, a_ref = _smooth_s_curve_profile(t)
        err_um = (x_load - x_ref) * 1000.0
        if 0.030 <= t <= 0.045:
            cruise_errs.append(err_um)
        elif t >= 0.062:
            ring_errs.append(abs(err_um))

        x_m = sf.motor_position(x_ref, a_ref, dt, v_load=v_ref)
        v_m = (x_m - x_m_prev) / dt if i > 0 else 0.0
        x_m_prev = x_m

        # Semi-implicit symplectic Euler at 50 kHz (dt = 20 us)
        a_plant = w2 * (x_m - x_load) + c * (v_m - v_load)
        v_load += a_plant * dt
        x_load += v_load * dt

    mean_cruise_um = sum(cruise_errs) / len(cruise_errs)
    max_ring_um = max(ring_errs)
    return mean_cruise_um, max_ring_um


# ----------------------------------------------------------------------
# Phase 3A: 1-pole causal Kelvin-Voigt stretch filter
# ----------------------------------------------------------------------


def test_kv_mode_eliminates_steady_state_cruise_phase_advance():
    """Analytically verify KV mode eliminates the +2*zeta/omega_n cruise shift
    that ground-damped inversion leaves on a real internally damped KV belt."""
    freq_hz = 111.21
    zeta = 0.065
    v_cruise = 500.0
    omega = 2.0 * math.pi * freq_hz
    expected_gd_shift_um = (2.0 * zeta / omega) * v_cruise * 1000.0  # ~93.0 um

    gd_cruise_um, _ = _simulate_real_kv_belt(freq_hz, zeta, "ground_damped")
    kv_cruise_um, kv_ring_um = _simulate_real_kv_belt(freq_hz, zeta, "kelvin_voigt")

    # Ground-damped leaves the exact +2*zeta/omega_n * v_cruise phase advance
    assert gd_cruise_um == pytest.approx(expected_gd_shift_um, abs=1.5)
    # Kelvin-Voigt exact inverse eliminates it (< 0.5 um) and keeps ringing near zero
    assert abs(kv_cruise_um) < 0.5
    assert kv_ring_um < 1.0


def test_belt_stretch_filter_step_response_and_edge_cases():
    freq_hz = 100.0
    zeta = 0.1
    omega = 2.0 * math.pi * freq_hz
    tau = 2.0 * zeta / omega
    a_step = 50000.0
    steady_u = a_step / (omega * omega)

    sf = fft.BeltStretchFilter(freq_hz, zeta, mode="kelvin_voigt")
    assert sf.tau == pytest.approx(tau)
    # Exact ZOH exponential response after one time constant dt = tau
    u_one_tau = sf.advance(a_step, tau)
    assert u_one_tau == pytest.approx(steady_u * (1.0 - math.exp(-1.0)), rel=1e-12)
    # Settles to a_L / omega_n^2 after many time constants
    for _ in range(20):
        sf.advance(a_step, tau)
    assert sf.u == pytest.approx(steady_u, rel=1e-8)
    # Cruise (a_L = 0) decays back to 0 even at high velocity
    for _ in range(25):
        sf.advance(0.0, tau, v_load=800.0)
    assert abs(sf.u) < 1e-9

    # Zero-damping limit (tau == 0) gives instantaneous a_L / omega_n^2
    sf_zero = fft.BeltStretchFilter(freq_hz, 0.0, mode="kelvin_voigt")
    assert sf_zero.advance(a_step, 0.00025) == pytest.approx(steady_u)

    # Off mode always returns 0
    sf_off = fft.BeltStretchFilter(freq_hz, zeta, mode="off")
    assert sf_off.advance(a_step, 0.00025, v_load=500.0) == 0.0

    # set_freq preserves continuous u and updates omega
    sf.advance(a_step, tau)
    u_before = sf.u
    sf.set_freq(120.0)
    assert sf.u == u_before
    assert sf.omega == pytest.approx(2.0 * math.pi * 120.0)


def test_ff_table_generator_kelvin_voigt_vs_ground_damped_and_off():
    """Verify FFTableGenerator in kelvin_voigt mode adds belt wind-up pre-kick,
    matches steady-state accel plateau, and has zero cruise torque."""
    rotor, load_x, load_y = 3.0, 4.0, 5.0
    accel = 20000.0
    t_acc = 0.025

    def move_x(t):
        x, _, _ = _smooth_s_curve_profile(
            t, t0=1.0, t_ramp=t_acc, t_cruise=0.040, v_max=500.0)
        return x

    s_a = _sampler(move_x)
    s_b = _sampler(move_x)  # CoreXY pure X: pos_a = pos_b = x

    gen_kv = _generator(
        rotor=rotor, load=(load_x, load_y), signs=(1.0, 1.0),
        belt=((111.21, 0.065), (111.21, 0.065)),
        belt_inverse_mode="kelvin_voigt",
    )
    gen_off = _generator(
        rotor=rotor, load=(load_x, load_y), signs=(1.0, 1.0),
        belt=((111.21, 0.065), (111.21, 0.065)),
        belt_inverse_mode="off",
    )
    gen_kv.start(0.95, 0.0, 0.0, 0.0)
    gen_off.start(0.95, 0.0, 0.0, 0.0)
    e_kv = {round(t, 6): (v, q) for t, v, q in gen_kv.generate(s_a, s_a, s_b, 1.15)}
    e_off = {round(t, 6): (v, q) for t, v, q in gen_off.generate(s_a, s_a, s_b, 1.15)}

    # During acceleration wind-up (first half of ramp), KV vel_ff leads rigid vel_ff
    # because belt stretch u is increasing (u_dot > 0)
    t_windup = round(1.0 + 0.25 * t_acc, 3)
    assert e_kv[t_windup][0] > e_off[t_windup][0]

    # During steady-state cruise, KV has zero torque and matches exact cruise speed
    t_cruise = round(1.0 + t_acc + 0.020, 3)
    assert e_kv[t_cruise] == (round(500.0 * 1.5), 0)
    assert e_off[t_cruise] == (round(500.0 * 1.5), 0)

    # Invalid mode rejected
    with pytest.raises(ValueError):
        _generator(belt_inverse_mode="bogus")


# ----------------------------------------------------------------------
# Phase 4A: Span-weighted AWD torque FF w_i(x, y)
# ----------------------------------------------------------------------


@pytest.mark.parametrize("kinematics", ["corexy", "cartesian"])
@pytest.mark.parametrize("belt_axis", [0, 1])
def test_awd_span_weights_sum_to_one_and_equal_at_center(kinematics, belt_axis):
    for x in (-20.0, 0.0, 25.0, 150.0, 275.0, 300.0, 340.0):
        for y in (-20.0, 0.0, 15.0, 150.0, 285.0, 300.0, 340.0):
            w_r, w_f = fft.calc_awd_span_weights(
                x, y, 0.0, 300.0, 0.0, 300.0,
                fixed_span_mm=31.0, kinematics=kinematics, belt_axis=belt_axis,
            )
            assert 0.0 < w_r < 1.0
            assert 0.0 < w_f < 1.0
            assert w_r + w_f == pytest.approx(1.0, abs=1e-12)

    # Exact 50/50 at bed center
    w_r_c, w_f_c = fft.calc_awd_span_weights(
        150.0, 150.0, 0.0, 300.0, 0.0, 300.0,
        fixed_span_mm=31.0, kinematics=kinematics, belt_axis=belt_axis,
    )
    assert w_r_c == pytest.approx(0.5, abs=1e-12)
    assert w_f_c == pytest.approx(0.5, abs=1e-12)

    rear = fft.AWDSpanWeighting(0.0, 300.0, 0.0, 300.0, belt_axis=belt_axis,
                                motor_end="rear", fixed_span_mm=31.0,
                                kinematics=kinematics)
    front = fft.AWDSpanWeighting(0.0, 300.0, 0.0, 300.0, belt_axis=belt_axis,
                                 motor_end="front", fixed_span_mm=31.0,
                                 kinematics=kinematics)
    assert rear(150.0, 150.0) == pytest.approx(1.0, abs=1e-12)
    assert front(150.0, 150.0) == pytest.approx(1.0, abs=1e-12)


def test_awd_span_weights_shift_toward_shorter_stiffer_span_at_edges():
    """Verify Dual-Ouroboros 300x300 Monolith AWD geometry:
    Center (150, 150) -> 331/331 mm (50/50);
    Front edge (150, 15) -> 196 mm front / 466 mm rear (~70.4% front, ~29.6% rear);
    Rear edge (150, 285) -> 466 mm front / 196 mm rear (~29.6% front, ~70.4% rear).
    """
    for belt_axis in (0, 1):
        w_r_front_edge, w_f_front_edge = fft.calc_awd_span_weights(
            150.0, 15.0, 0.0, 300.0, 0.0, 300.0,
            fixed_span_mm=31.0, kinematics="corexy", belt_axis=belt_axis,
        )
        assert w_f_front_edge == pytest.approx(466.0 / 662.0, rel=1e-9)
        assert w_r_front_edge == pytest.approx(196.0 / 662.0, rel=1e-9)
        assert w_f_front_edge > w_r_front_edge

        w_r_rear_edge, w_f_rear_edge = fft.calc_awd_span_weights(
            150.0, 285.0, 0.0, 300.0, 0.0, 300.0,
            fixed_span_mm=31.0, kinematics="corexy", belt_axis=belt_axis,
        )
        assert w_r_rear_edge == pytest.approx(466.0 / 662.0, rel=1e-9)
        assert w_f_rear_edge == pytest.approx(196.0 / 662.0, rel=1e-9)
        assert w_r_rear_edge > w_f_rear_edge


def test_ff_table_generator_span_weighting_conserves_total_load_torque():
    """At bed front edge (150, 15), front motor carries more load torque than rear,
    rotor inertia is unchanged, and (rear + front) == 2 * unweighted."""
    rotor, load_x, load_y = 3.0, 0.0, 6.0

    def y_ramp(t, y0):
        # Short +Y accel burst near y0
        if t <= 1.0:
            return y0
        dt = t - 1.0
        if dt <= 0.015:
            return y0 + 0.5 * 10000.0 * dt * dt
        return y0 + 0.5 * 10000.0 * 0.015 ** 2 + 150.0 * (dt - 0.015)

    for y0, expect_front_larger in ((150.0, False), (15.0, True)):
        # CoreXY Belt A: pos_a = x + y, pos_b = x - y (x = 150 constant)
        s_a = _sampler(lambda t, _y0=y0: 150.0 + y_ramp(t, _y0))
        s_b = _sampler(lambda t, _y0=y0: 150.0 - y_ramp(t, _y0))

        w_rear = fft.AWDSpanWeighting(0.0, 300.0, 0.0, 300.0, belt_axis=0, motor_end="rear")
        w_front = fft.AWDSpanWeighting(0.0, 300.0, 0.0, 300.0, belt_axis=0, motor_end="front")

        g_base = _generator(rotor=rotor, load=(load_x, load_y), signs=(1.0, 1.0),
                            belt_inverse_mode="off")
        g_rear = _generator(rotor=rotor, load=(load_x, load_y), signs=(1.0, 1.0),
                            belt_inverse_mode="off", span_weight=w_rear)
        g_front = _generator(rotor=rotor, load=(load_x, load_y), signs=(1.0, 1.0),
                             belt_inverse_mode="off", span_weight=w_front)

        for g in (g_base, g_rear, g_front):
            g.start(0.95, 150.0 + y0, 150.0 + y0, 150.0 - y0)

        e_base = {round(t, 6): q for t, _, q in g_base.generate(s_a, s_a, s_b, 1.03)}
        e_rear = {round(t, 6): q for t, _, q in g_rear.generate(s_a, s_a, s_b, 1.03)}
        e_front = {round(t, 6): q for t, _, q in g_front.generate(s_a, s_a, s_b, 1.03)}

        t_mid = 1.007
        # Total torque conserved (within +/- 1 LSB rounding)
        assert abs((e_rear[t_mid] + e_front[t_mid]) - 2 * e_base[t_mid]) <= 1
        if expect_front_larger:
            assert e_front[t_mid] > e_base[t_mid] > e_rear[t_mid]
        else:
            assert abs(e_front[t_mid] - e_rear[t_mid]) <= 1


# ----------------------------------------------------------------------
# Phase 4B: Smooth Coulomb rail friction FF F_fric * tanh(v / v0)
# ----------------------------------------------------------------------


def test_rail_friction_force_and_gain_properties():
    # Zero when disabled
    for v in (-500.0, -5.0, 0.0, 5.0, 500.0):
        assert fft.calc_rail_friction_force(v, 0.0) == 0.0

    # Smooth odd function across zero velocity
    f_fric = 2.0
    v0 = 5.0
    assert fft.calc_rail_friction_force(0.0, f_fric, v0) == 0.0
    for v in (0.5, 2.0, 5.0, 20.0, 300.0):
        f_pos = fft.calc_rail_friction_force(v, f_fric, v0)
        f_neg = fft.calc_rail_friction_force(-v, f_fric, v0)
        assert f_pos == pytest.approx(-f_neg, rel=1e-12)
        assert 0.0 < f_pos <= f_fric

    # Exact tanh(1) at v == v0 and saturation at cruise speed
    assert fft.calc_rail_friction_force(v0, f_fric, v0) == pytest.approx(
        f_fric * math.tanh(1.0), rel=1e-12)
    assert fft.calc_rail_friction_force(300.0, f_fric, v0) == pytest.approx(f_fric, rel=1e-12)
    assert fft.calc_rail_friction_force(-300.0, f_fric, v0) == pytest.approx(-f_fric, rel=1e-12)

    # Unit conversion: r_p / Kt * 1000 / (belts * motors_per_belt)
    # Dual-Ouroboros 4x AWD: 40 mm rot dist, Kt = 0.1556 N*m/A_peak
    r_p = 40.0e-3 / (2.0 * math.pi)
    expected_awd_ma_per_n = (r_p / 0.1556 * 1000.0) / 4.0
    assert fft.calc_friction_gain(2, 40.0, 0.1556, "corexy") == pytest.approx(
        expected_awd_ma_per_n, rel=1e-12)
    assert fft.calc_friction_gain(1, 40.0, 0.1556, "corexy") == pytest.approx(
        2.0 * expected_awd_ma_per_n, rel=1e-12)
    assert fft.calc_friction_gain(1, 40.0, 0.1556, "cartesian") == pytest.approx(
        4.0 * expected_awd_ma_per_n, rel=1e-12)


def test_ff_table_generator_rail_friction_additive_and_disabled_at_zero():
    """Zero rail_friction_ff_n matches baseline bit-for-bit; nonzero adds exact
    +/- F_fric current at cruise speed and vanishes at rest."""
    ma_per_n = fft.calc_friction_gain(2, 40.0, 0.1556, "corexy")
    f_fric = 2.0
    expected_cruise_ma = f_fric * ma_per_n  # ~20.46 mA
    expected_cruise_lsb = int(round(expected_cruise_ma / MA_PER_LSB))

    def move_y(t):
        x, _, _ = _smooth_s_curve_profile(
            t, t0=1.0, t_ramp=0.015, t_cruise=0.030, v_max=300.0)
        return x

    # CoreXY pure +Y: pos_a = +y, pos_b = -y
    s_a = _sampler(move_y)
    s_b = _sampler(lambda t: -move_y(t))

    g_none = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0))
    g_zero = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
                        rail_friction_ff_n=0.0, rail_friction_ma_per_n=ma_per_n)
    g_a = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
                     rail_friction_ff_n=f_fric, rail_friction_ma_per_n=ma_per_n)
    g_b = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, -1.0),
                     rail_friction_ff_n=f_fric, rail_friction_ma_per_n=ma_per_n)

    for g in (g_none, g_zero, g_a, g_b):
        g.start(0.95, 0.0, 0.0, 0.0)

    out_none = g_none.generate(s_a, s_a, s_b, 1.12)
    out_zero = g_zero.generate(s_a, s_a, s_b, 1.12)
    assert out_zero == out_none  # bit-for-bit identical when rail_friction_ff_n == 0.0

    e_none = {round(t, 6): (v, q) for t, v, q in out_none}
    e_a = {round(t, 6): (v, q) for t, v, q in g_a.generate(s_a, s_a, s_b, 1.12)}
    e_b = {round(t, 6): (v, q) for t, v, q in g_b.generate(s_b, s_a, s_b, 1.12)}

    # Strictly additive on top of ground_damped two-mass torque at cruise
    t_cruise = 1.030
    assert (e_a[t_cruise][1] - e_none[t_cruise][1]) == pytest.approx(expected_cruise_lsb, abs=1)
    assert (e_b[t_cruise][1] + e_none[t_cruise][1]) == pytest.approx(-expected_cruise_lsb, abs=1)

    # In kelvin_voigt mode, cruise load acceleration is zero so torque is purely +/- friction FF
    g_a_kv = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
                        belt_inverse_mode="kelvin_voigt",
                        rail_friction_ff_n=f_fric, rail_friction_ma_per_n=ma_per_n)
    g_b_kv = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, -1.0),
                        belt_inverse_mode="kelvin_voigt",
                        rail_friction_ff_n=f_fric, rail_friction_ma_per_n=ma_per_n)
    g_a_kv.start(0.95, 0.0, 0.0, 0.0)
    g_b_kv.start(0.95, 0.0, 0.0, 0.0)
    e_a_kv = {round(t, 6): (v, q) for t, v, q in g_a_kv.generate(s_a, s_a, s_b, 1.12)}
    e_b_kv = {round(t, 6): (v, q) for t, v, q in g_b_kv.generate(s_b, s_a, s_b, 1.12)}
    assert e_a_kv[t_cruise][1] == pytest.approx(expected_cruise_lsb, abs=1)
    assert e_b_kv[t_cruise][1] == pytest.approx(-expected_cruise_lsb, abs=1)

    # After coming to rest, stream closes cleanly on (0, 0)
    assert e_a_kv[max(e_a_kv)] == (0, 0)
    assert e_b_kv[max(e_b_kv)] == (0, 0)


# ----------------------------------------------------------------------
# [tmc4671_sync] config wiring and end-to-end integration
# ----------------------------------------------------------------------


class _Rail:
    def __init__(self, lo, hi):
        self._range = (lo, hi)

    def get_range(self):
        return self._range


class _Kin:
    __module__ = "kinematics.corexy"

    def __init__(self, steppers, rails=None):
        self._steppers = steppers
        self.rails = rails or [_Rail(0.0, 300.0), _Rail(0.0, 300.0)]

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


def _table_sync(extra=None, leader="stepper_x", follower="stepper_x1",
                samplers=None, pos_a0=165.0, pos_b0=135.0):
    class Mcu(fakes.FakeMcu):
        def alloc_command_queue(self):
            return object()

        def lookup_command(self, fmt, cq=None):
            cmd = TableCmd(self.log, fmt.split()[0])
            cmd.cq = cq
            return cmd

        def lookup_query_command(self, req, resp, oid=None):
            cmd = super().lookup_query_command(req, resp, oid=oid)
            if req.startswith("tmc4671_sync_ff_table_status"):
                cmd.response = {"motor": 0, "enable": 1, "queued": 2, "polarity": 1,
                                "fault": 0, "applied": 20, "underruns": 0,
                                "rejected": 0}
            return cmd

        def print_time_to_clock(self, print_time):
            return int(round(print_time * 520_000_000))

    class TableCmd(fakes.FakeCmd):
        def send(self, args, minclock=0, reqclock=0):
            self.log.append(("cmd", self.name, list(args), minclock, reqclock))
            return self.response

    cfg = {
        "ff_source": "host_table",
        "ff_velocity_gain": 1.0,
        "ff_accel_ma_per_m_s2": 0.0,
        "ff_table_rotor_ma_per_m_s2": 3.0,
        "ff_table_load_x_ma_per_m_s2": 4.0,
        "ff_table_load_y_ma_per_m_s2": 6.0,
        "ff_table_belt_freq_x": 172.5,
        "ff_table_belt_freq_y": 111.21,
        "ff_table_damping_ratio_x": 0.10,
        "ff_table_damping_ratio_y": 0.065,
    }
    cfg.update(extra or {})
    saved = fakes.FakeMcu
    fakes.FakeMcu = Mcu
    try:
        sync, log, _, _ = fakes.make_sync(extra_cfg=cfg)
    finally:
        fakes.FakeMcu = saved

    steppers = [
        _Stepper("stepper_x", pos_a0), _Stepper("stepper_x1", pos_a0),
        _Stepper("stepper_y", pos_b0), _Stepper("stepper_y1", pos_b0),
    ]
    mq = _MotionQueuing()
    sync.printer.objs["toolhead"] = _Toolhead(_Kin(steppers))
    sync.printer.objs["motion_queuing"] = mq
    sync.leader_name = leader
    sync.follower_name = follower
    if samplers is None:
        # Pure +Y smooth move starting near front edge (x=150, y=15)
        def y_fn(t):
            d, _, _ = _smooth_s_curve_profile(
                t, t0=1.0, t_ramp=0.015, t_cruise=0.020, v_max=300.0)
            return d
        samplers = {
            "stepper_x": _sampler(lambda t: pos_a0 + y_fn(t)),
            "stepper_y": _sampler(lambda t: pos_b0 - y_fn(t)),
        }
    sync._ff_table_sampler_factory = lambda stepper: samplers[stepper.get_name()]
    return sync, log, mq


def _cmds(log, name):
    return [e for e in log if e[0] == "cmd" and e[1] == name]


def test_sync_config_defaults_and_validation():
    sync, _, _ = _table_sync()
    assert sync.belt_inverse_mode == "ground_damped"
    assert sync.awd_span_weighting is False
    assert sync.rail_friction_ff_n == 0.0

    # Invalid belt_inverse_mode
    with pytest.raises(Exception):
        _table_sync(extra={"belt_inverse_mode": "invalid"})
    # Invalid span bounds (max < min)
    with pytest.raises(Exception):
        _table_sync(extra={"awd_span_x_min": 200.0, "awd_span_x_max": 100.0})
    # Negative rail friction
    with pytest.raises(Exception):
        _table_sync(extra={"rail_friction_ff_n": -1.0})


def test_sync_wires_kelvin_voigt_mode():
    sync, _, mq = _table_sync(extra={"belt_inverse_mode": "kelvin_voigt"})
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert len(sync._ff_table_streams) == 1
    gen = sync._ff_table_streams[0][1]
    assert gen.belt_inverse_mode == "kelvin_voigt"
    assert gen.stretch_filters is not None
    mq.callbacks[0](0.98, 1.06)
    assert sync._ff_table_error is None


def test_sync_wires_awd_span_weighting_in_position_equalizer_mode():
    """Enabling awd_span_weighting in position_equalizer mode creates two
    complementary streams (motor 0 rear, motor 1 front) and shifts load torque
    toward the front motor near the front edge (x=150, y=15)."""
    sync, log, mq = _table_sync(extra={"awd_span_weighting": True})
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert len(sync._ff_table_streams) == 2
    m0, g0, _, _ = sync._ff_table_streams[0]
    m1, g1, _, _ = sync._ff_table_streams[1]
    assert (m0, m1) == (0, 1)
    assert g0.span_weight.motor_end == "rear"
    assert g1.span_weight.motor_end == "front"
    assert g0.span_weight.weight(150.0, 15.0) + g1.span_weight.weight(150.0, 15.0) == pytest.approx(1.0)

    mq.callbacks[0](0.98, 1.04)
    sent = _cmds(log, "tmc4671_sync_queue_ff")
    m0_by_clk = {e[2][2]: e[2][4] for e in sent if e[2][1] == 0}
    m1_by_clk = {e[2][2]: e[2][4] for e in sent if e[2][1] == 1}
    assert len(m0_by_clk) > 20 and len(m1_by_clk) > 20

    # Peak accel tick (t = 1.007 s): front motor (motor 1) carries more torque than rear (motor 0)
    clk_peak = int(round(1.007 * 520_000_000))
    assert m1_by_clk[clk_peak] > m0_by_clk[clk_peak] > 0


def test_sync_wires_rail_friction_ff_and_requests_torque_headroom():
    """Enabling rail_friction_ff_n alone requests torque headroom and injects
    exact cruise friction current into 0x65."""
    sync, log, mq = _table_sync(extra={
        "ff_table_rotor_ma_per_m_s2": 0.0,
        "ff_table_load_x_ma_per_m_s2": 0.0,
        "ff_table_load_y_ma_per_m_s2": 0.0,
        "rail_friction_ff_n": 2.0,
        "ff_table_torque_constant_nm_per_a": 0.1556,
    })
    assert sync._ff_table_torque_requested() is True
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    mq.callbacks[0](0.98, 1.04)
    sent = _cmds(log, "tmc4671_sync_queue_ff")
    by_clk = {e[2][2]: e[2][4] for e in sent if e[2][1] == 0}

    # At cruise (t = 1.025 s, v_y = 300 mm/s, a = 0), torque equals 2.0 N friction FF
    expected_ma = 2.0 * fft.calc_friction_gain(2, 40.0, 0.1556, "corexy")
    expected_lsb = int(round(expected_ma / MA_PER_LSB))
    clk_cruise = int(round(1.025 * 520_000_000))
    assert by_clk[clk_cruise] == pytest.approx(expected_lsb, abs=1)


def test_kelvin_voigt_tick_grid_diff_avoids_high_freq_torque_spikes():
    """Differentiating the 1-pole KV stretch on dt_tick = entry_every * h
    prevents 4th-order finite-difference torque spikes on realistic 2 kHz moves."""
    rotor, load_x, load_y = fft.calc_table_gains(
        0.2036, 0.7124, 2, 40.0, 0.1556, 8.2e-6, "corexy")

    def move_y(t):
        # 80k-like smooth S-curve ramp with tiny 1e-5 mm interpolation ripple
        x, _, _ = _smooth_s_curve_profile(
            t, t0=1.0, t_ramp=0.006, t_cruise=0.015, v_max=300.0)
        return x + 1e-5 * math.sin(2.0 * math.pi * 2500.0 * t)

    s_a = _sampler(move_y)
    s_b = _sampler(lambda t: -move_y(t))
    gen = fft.FFTableGenerator(
        tick_time=0.0005,
        vel_per_mm_s=1000.0,
        vel_gain=1.0,
        rotor_gain=rotor,
        load_gains=(load_x, load_y),
        load_signs=(1.0, 1.0),
        loads=(fft.PlannedLoad(180.63, 0.1042), fft.PlannedLoad(114.59, 0.0657)),
        ma_per_lsb=1.0,
        clamp_lsb=lambda: 3540.0,
        kinematics="corexy",
        belt_inverse_mode="kelvin_voigt",
    )
    gen.start(0.98, 0.0, 0.0, 0.0)
    entries = gen.generate(s_a, s_a, s_b, 1.06)
    peak_ma = max(abs(q) for _, _, q in entries)
    # Without tick-grid differentiation, 1e-4 mm ripple at 2.5 kHz blows up to >3 A
    assert peak_ma < 1800.0, f"KV torque spike too large: {peak_ma} mA"
