"""Host unit tests for Phase 4C (Per-Motor Cogging & BEMF Harmonic LUT) in
klippy/extras/tmc4671_ff_table.py and klippy/extras/tmc4671_sync.py.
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


fft = _load("tmc4671_ff_table_cogging_under_test", EXTRAS / "tmc4671_ff_table.py")
iq_logger = _load("tmc4671_iq_logger_for_cogging_test", EXTRAS / "tmc4671_iq_logger.py")
phases = _load("tmc4671_ff_table_phases_helpers", REPO / "test" / "test_tmc4671_ff_table_phases.py")
fakes = phases.fakes

TICK = 0.001
MA_PER_LSB = 1.272


def _generator(**kwargs):
    return phases._generator(**kwargs)


def _sampler(func):
    return phases._sampler(func)


# ----------------------------------------------------------------------
# parse_cogging_harmonics validation & error handling
# ----------------------------------------------------------------------


def test_parse_cogging_harmonics_valid_inputs():
    assert fft.parse_cogging_harmonics("") == ()
    assert fft.parse_cogging_harmonics("   \t\n  ") == ()
    assert fft.parse_cogging_harmonics(None) == ()

    single = fft.parse_cogging_harmonics("50:120.0:0.0")
    assert single == ((50, 120.0, 0.0),)

    multi = fft.parse_cogging_harmonics(" 50 : 120.0 : -12.5 , 4:15.0:-5.0 , 1:-3.25:7.5 ")
    assert multi == (
        (50, 120.0, -12.5),
        (4, 15.0, -5.0),
        (1, -3.25, 7.5),
    )


@pytest.mark.parametrize(
    "bad_text",
    [
        "50:120.0",             # missing sin_ma
        "50:120.0:0.0:1.0",     # too many fields
        "0:10.0:0.0",           # harmonic must be >= 1
        "-4:10.0:0.0",          # negative harmonic
        "4.5:10.0:0.0",         # non-integer harmonic
        "abc:10.0:0.0",         # non-numeric harmonic
        "50:bad:0.0",           # non-numeric cos_ma
        "50:0.0:bad",           # non-numeric sin_ma
        "50:nan:0.0",           # non-finite cos_ma
        "50:0.0:inf",           # non-finite sin_ma
        "50:10.0:0.0,",         # trailing empty entry
        "50:10.0:0.0,,4:1:2",   # empty middle entry
        123,                    # not a string
    ],
)
def test_parse_cogging_harmonics_rejects_invalid_inputs(bad_text):
    with pytest.raises(ValueError):
        fft.parse_cogging_harmonics(bad_text)


# ----------------------------------------------------------------------
# CoggingHarmonicLUT math, periodicity, and format compatibility
# ----------------------------------------------------------------------


def test_cogging_lut_exact_periodic_cancellation_1x_2x_4x_50x():
    """Verify exact evaluation, periodicity, and cancellation of 1x/2x/4x/50x
    harmonics across arbitrary positions and rotation distances."""
    harmonics = (
        (1, 18.0, -9.0),
        (2, -12.5, 6.25),
        (4, 15.0, -5.0),
        (50, 120.0, 35.0),
    )
    for rot_mm in (40.0, 32.0):
        lut = fft.CoggingHarmonicLUT(harmonics, rotation_distance_mm=rot_mm, gain=1.0)
        assert lut.active is True

        for pos_mm in (-17.3, 0.0, 0.2, 0.4, 3.7, 10.0, 19.95, rot_mm, 2.5 * rot_mm + 1.23):
            theta = 2.0 * math.pi * pos_mm / rot_mm
            expected = sum(
                c * math.cos(h * theta) + s * math.sin(h * theta)
                for h, c, s in harmonics
            )
            val = lut(pos_mm)
            assert val == pytest.approx(expected, abs=1e-11)
            # Exact periodicity over one full motor revolution
            assert lut(pos_mm + rot_mm) == pytest.approx(val, abs=1e-10)
            assert lut(pos_mm - 3.0 * rot_mm) == pytest.approx(val, abs=1e-10)
            # Residual after feedforward subtraction is identically zero
            assert (expected - val) == pytest.approx(0.0, abs=1e-11)

        # Gain scales output linearly; gain=0.0 disables
        lut_half = fft.CoggingHarmonicLUT(harmonics, rotation_distance_mm=rot_mm, gain=0.5)
        lut_zero = fft.CoggingHarmonicLUT(harmonics, rotation_distance_mm=rot_mm, gain=0.0)
        assert lut_half(7.25) == pytest.approx(0.5 * lut(7.25), abs=1e-11)
        assert lut_zero(7.25) == 0.0
        assert lut_zero.active is False


def test_cogging_lut_from_harmonics_accepts_tuples_dicts_strings_and_iq_logger():
    """from_harmonics accepts (h, cos, sin) tuples, cos/sin dicts, config strings,
    and direct output from tmc4671_iq_logger.analyze_cogging_harmonics."""
    tuples_in = [(50, 120.0, -30.0), (4, 15.0, 5.0)]
    dicts_in = [
        {"harmonic": 50, "cos_ma": 120.0, "sin_ma": -30.0},
        {"harmonic": 4, "cos_ma": 15.0, "sin_ma": 5.0},
    ]
    str_in = "50:120.0:-30.0, 4:15.0:5.0"

    lut_t = fft.CoggingHarmonicLUT.from_harmonics(tuples_in, rotation_distance_mm=40.0)
    lut_d = fft.CoggingHarmonicLUT.from_harmonics(dicts_in, rotation_distance_mm=40.0)
    lut_s = fft.CoggingHarmonicLUT.from_harmonics(str_in, rotation_distance_mm=40.0)

    for pos in (0.0, 0.15, 2.3, 17.8, 39.9):
        assert lut_d(pos) == pytest.approx(lut_t(pos), abs=1e-12)
        assert lut_s(pos) == pytest.approx(lut_t(pos), abs=1e-12)

    # Round-trip directly from tmc4671_iq_logger.analyze_cogging_harmonics
    rot_mm = 40.0
    truth = ((1, 14.0, -8.0), (2, -10.0, 12.0), (4, 22.0, -6.0), (50, 110.0, -40.0))
    samples = []
    # 2 full revolutions (80 mm) at 0.05 mm spacing -> Nyquist = 400x >> 50x
    for i in range(1600):
        x = i * 0.05
        th = 2.0 * math.pi * x / rot_mm
        iq_cog = sum(c * math.cos(h * th) + s * math.sin(h * th) for h, c, s in truth)
        samples.append(
            iq_logger.IqSample(
                t=i * 0.001, x=x, y=0.0, vx=50.0, vy=0.0,
                iq_meas_ma=iq_cog, iq_ff_ma=0.0, iq_resid_ma=iq_cog,
                motor_id="stepper_x:leader",
            )
        )
    analysis = iq_logger.analyze_cogging_harmonics(samples, rotation_distance=rot_mm)
    assert analysis["verdict"] == "GO"

    # Accepts either per_motor[mid] or per_motor[mid]["harmonics"]
    lut_from_motor = fft.CoggingHarmonicLUT.from_harmonics(
        analysis["per_motor"]["stepper_x:leader"], rotation_distance_mm=rot_mm
    )
    lut_from_map = fft.CoggingHarmonicLUT.from_harmonics(
        analysis["per_motor"]["stepper_x:leader"]["harmonics"],
        rotation_distance_mm=rot_mm,
    )
    lut_truth = fft.CoggingHarmonicLUT(truth, rotation_distance_mm=rot_mm)
    for pos in (0.0, 0.25, 1.37, 9.8, 27.4, 38.6):
        assert lut_from_motor(pos) == pytest.approx(lut_truth(pos), abs=0.2)
        assert lut_from_map(pos) == pytest.approx(lut_from_motor(pos), abs=1e-12)


def test_cogging_lut_validation_errors():
    with pytest.raises(ValueError):
        fft.CoggingHarmonicLUT(((50, 10.0, 0.0),), rotation_distance_mm=0.0)
    with pytest.raises(ValueError):
        fft.CoggingHarmonicLUT(((50, 10.0, 0.0),), gain=-0.1)
    with pytest.raises(ValueError):
        fft.CoggingHarmonicLUT(((0, 10.0, 0.0),))
    with pytest.raises(ValueError):
        fft.CoggingHarmonicLUT.from_harmonics([{"cos_ma": 10.0}])
    with pytest.raises(ValueError):
        fft.CoggingHarmonicLUT.from_harmonics([{"harmonic": 50}])


# ----------------------------------------------------------------------
# FFTableGenerator integration: bit-for-bit baseline & additive injection
# ----------------------------------------------------------------------


def test_ff_table_generator_disabled_cogging_is_bit_for_bit_identical():
    """cogging_lut=None, gain=0.0, or empty harmonics produces bit-for-bit
    identical table entries to baseline."""
    def move_y(t):
        x, _, _ = phases._smooth_s_curve_profile(
            t, t0=1.0, t_ramp=0.015, t_cruise=0.030, v_max=300.0)
        return x

    s_a = _sampler(move_y)
    s_b = _sampler(lambda t: -move_y(t))

    lut_zero_gain = fft.CoggingHarmonicLUT(((50, 120.0, -30.0),), gain=0.0)
    lut_empty = fft.CoggingHarmonicLUT((), gain=1.0)

    g_base = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0))
    g_zero = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
                        cogging_lut=lut_zero_gain)
    g_empty = _generator(rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
                         cogging_lut=lut_empty)

    for g in (g_base, g_zero, g_empty):
        g.start(0.95, 0.0, 0.0, 0.0)

    out_base = g_base.generate(s_a, s_a, s_b, 1.12)
    out_zero = g_zero.generate(s_a, s_a, s_b, 1.12)
    out_empty = g_empty.generate(s_a, s_a, s_b, 1.12)

    assert len(out_base) > 30
    assert out_zero == out_base
    assert out_empty == out_base


def test_ff_table_generator_cogging_is_strictly_additive_and_per_motor():
    """Active cogging LUT adds exact cogging_lut(pos_mm) to 0x65 torque_ma
    independently of belt span weighting and cancels synthetic cogging ripple."""
    rot_mm = 40.0
    lut = fft.CoggingHarmonicLUT.from_harmonics(
        "50:120.0:-40.0, 4:25.0:10.0, 1:12.0:-6.0",
        rotation_distance_mm=rot_mm,
        gain=1.0,
    )

    # Constant-velocity cruise on CoreXY +X (pos_a = pos_b = x(t))
    # Choose v = 20 mm/s so 50x harmonic (period 0.8 mm) is densely sampled at 1 kHz
    v_cruise = 20.0
    def cruise_x(t):
        return 0.0 if t <= 1.0 else v_cruise * (t - 1.0)

    s_a = _sampler(cruise_x)
    s_b = _sampler(cruise_x)

    # With rotor=load=0 and belt_inverse_mode="off", torque is purely cogging_lut(p1)
    g_cog = _generator(
        rotor=0.0, load=(0.0, 0.0), signs=(1.0, 1.0),
        belt_inverse_mode="off", cogging_lut=lut,
    )
    g_cog.start(0.99, 0.0, 0.0, 0.0)
    entries = {round(t, 6): (v, q) for t, v, q in g_cog.generate(s_a, s_a, s_b, 1.06)}

    # Check 40 consecutive ticks across a full 50x cogging cycle
    for ms in range(1005, 1045):
        t = round(ms * 1e-3, 6)
        pos_mm = cruise_x(t)
        expected_lsb = int(round(lut(pos_mm) / MA_PER_LSB))
        assert entries[t][1] == expected_lsb

    # Also verify strictly additive on top of inertia + load + span_weight
    span_w = fft.AWDSpanWeighting(0.0, 300.0, 0.0, 300.0, belt_axis=0, motor_end="rear")
    g_base = _generator(
        rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
        belt_inverse_mode="off", span_weight=span_w,
    )
    g_both = _generator(
        rotor=3.0, load=(4.0, 5.0), signs=(1.0, 1.0),
        belt_inverse_mode="off", span_weight=span_w, cogging_lut=lut,
    )
    g_base.start(0.99, 0.0, 0.0, 0.0)
    g_both.start(0.99, 0.0, 0.0, 0.0)
    e_base = {round(t, 6): q for t, _, q in g_base.generate(s_a, s_a, s_b, 1.05)}
    e_both = {round(t, 6): q for t, _, q in g_both.generate(s_a, s_a, s_b, 1.05)}
    for ms in range(1005, 1040):
        t = round(ms * 1e-3, 6)
        # Cogging is per-motor, NOT scaled by span_weight
        expected_delta_lsb = int(round(lut(cruise_x(t)) / MA_PER_LSB))
        assert (e_both[t] - e_base[t]) == pytest.approx(expected_delta_lsb, abs=1)


# ----------------------------------------------------------------------
# [tmc4671_sync] config wiring & _ff_table_torque_requested()
# ----------------------------------------------------------------------


def test_sync_cogging_config_defaults_and_validation():
    sync, _, _ = phases._table_sync()
    assert sync.cogging_lut_enable is False
    assert sync.cogging_lut_gain == 1.0
    assert sync.cogging_lut_harmonics == ()
    assert sync.cogging_lut_follower_harmonics is None

    # Invalid harmonics strings rejected at config parse time
    with pytest.raises(Exception):
        phases._table_sync(extra={"cogging_lut_harmonics": "50:bad:0.0"})
    with pytest.raises(Exception):
        phases._table_sync(extra={"cogging_lut_follower_harmonics": "0:10.0:0.0"})
    with pytest.raises(Exception):
        phases._table_sync(extra={"cogging_lut_gain": -0.5})


def test_sync_ff_table_torque_requested_with_cogging_lut():
    base_zero = {
        "ff_table_rotor_ma_per_m_s2": 0.0,
        "ff_table_load_x_ma_per_m_s2": 0.0,
        "ff_table_load_y_ma_per_m_s2": 0.0,
        "rail_friction_ff_n": 0.0,
    }
    # Disabled by default
    s_off, _, _ = phases._table_sync(extra={
        **base_zero,
        "cogging_lut_enable": False,
        "cogging_lut_harmonics": "50:120.0:0.0",
    })
    assert s_off._ff_table_torque_requested() is False

    # Enabled with gain == 0.0 -> disabled
    s_zero_gain, _, _ = phases._table_sync(extra={
        **base_zero,
        "cogging_lut_enable": True,
        "cogging_lut_gain": 0.0,
        "cogging_lut_harmonics": "50:120.0:0.0",
    })
    assert s_zero_gain._ff_table_torque_requested() is False

    # Enabled with empty harmonics -> disabled
    s_empty, _, _ = phases._table_sync(extra={
        **base_zero,
        "cogging_lut_enable": True,
        "cogging_lut_gain": 1.0,
        "cogging_lut_harmonics": "",
    })
    assert s_empty._ff_table_torque_requested() is False

    # Enabled with nonzero gain and harmonics -> requests torque headroom
    s_on, _, _ = phases._table_sync(extra={
        **base_zero,
        "cogging_lut_enable": True,
        "cogging_lut_gain": 1.0,
        "cogging_lut_harmonics": "50:120.0:0.0",
    })
    assert s_on._ff_table_torque_requested() is True

    # Follower-only harmonics also requests torque headroom
    s_follower_only, _, _ = phases._table_sync(extra={
        **base_zero,
        "cogging_lut_enable": True,
        "cogging_lut_gain": 0.8,
        "cogging_lut_harmonics": "",
        "cogging_lut_follower_harmonics": "50:90.0:-10.0",
    })
    assert s_follower_only._ff_table_torque_requested() is True


def test_sync_wires_per_motor_cogging_lut_and_follower_override():
    """Config wiring injects leader and follower cogging LUTs independently
    into FFTableGenerator streams, and gain=0.0 matches disabled bit-for-bit."""
    v_cruise = 20.0
    pos_a0 = 165.0
    pos_b0 = 135.0

    def move_a(t):
        return pos_a0 if t <= 1.0 else pos_a0 + v_cruise * (t - 1.0)

    def move_b(t):
        return pos_b0 if t <= 1.0 else pos_b0 - v_cruise * (t - 1.0)

    samplers = {
        "stepper_x": _sampler(move_a),
        "stepper_y": _sampler(move_b),
    }
    base_zero = {
        "ff_table_rotor_ma_per_m_s2": 0.0,
        "ff_table_load_x_ma_per_m_s2": 0.0,
        "ff_table_load_y_ma_per_m_s2": 0.0,
        "rail_friction_ff_n": 0.0,
        "belt_inverse_mode": "off",
        "rotation_distance": 40.0,
    }

    # 1) Disabled vs gain=0.0 -> bit-for-bit identical queued entries
    s_dis, log_dis, mq_dis = phases._table_sync(
        extra={**base_zero, "cogging_lut_enable": False, "cogging_lut_harmonics": "50:120.0:0.0"},
        samplers=samplers, pos_a0=pos_a0, pos_b0=pos_b0,
    )
    s_g0, log_g0, mq_g0 = phases._table_sync(
        extra={**base_zero, "cogging_lut_enable": True, "cogging_lut_gain": 0.0,
               "cogging_lut_harmonics": "50:120.0:0.0"},
        samplers=samplers, pos_a0=pos_a0, pos_b0=pos_b0,
    )
    s_dis.cmd_SYNC_START(fakes.FakeGcmd())
    s_g0.cmd_SYNC_START(fakes.FakeGcmd())
    mq_dis.callbacks[0](0.98, 1.04)
    mq_g0.callbacks[0](0.98, 1.04)
    assert phases._cmds(log_g0, "tmc4671_sync_queue_ff") == phases._cmds(
        log_dis, "tmc4671_sync_queue_ff"
    )

    # 2) Distinct leader & follower harmonics -> creates 2 streams (motor 0 & 1)
    leader_str = "50:120.0:0.0, 4:20.0:0.0"
    follower_str = "50:-90.0:30.0, 2:15.0:-10.0"
    sync, log, mq = phases._table_sync(
        extra={
            **base_zero,
            "cogging_lut_enable": True,
            "cogging_lut_gain": 0.75,
            "cogging_lut_harmonics": leader_str,
            "cogging_lut_follower_harmonics": follower_str,
        },
        samplers=samplers, pos_a0=pos_a0, pos_b0=pos_b0,
    )
    sync.cmd_SYNC_START(fakes.FakeGcmd())
    assert len(sync._ff_table_streams) == 2
    m0, g0, _, _ = sync._ff_table_streams[0]
    m1, g1, _, _ = sync._ff_table_streams[1]
    assert (m0, m1) == (0, 1)
    assert g0.cogging_lut is not None
    assert g1.cogging_lut is not None

    mq.callbacks[0](0.98, 1.04)
    sent = phases._cmds(log, "tmc4671_sync_queue_ff")
    m0_by_clk = {e[2][2]: e[2][4] for e in sent if e[2][1] == 0}
    m1_by_clk = {e[2][2]: e[2][4] for e in sent if e[2][1] == 1}

    lut_l = fft.CoggingHarmonicLUT.from_harmonics(leader_str, rotation_distance_mm=40.0, gain=0.75)
    lut_f = fft.CoggingHarmonicLUT.from_harmonics(follower_str, rotation_distance_mm=40.0, gain=0.75)
    t_check = 1.020
    clk_check = int(round(t_check * 520_000_000))
    pos_check = move_a(t_check)
    assert m0_by_clk[clk_check] == int(round(lut_l(pos_check) / MA_PER_LSB))
    assert m1_by_clk[clk_check] == int(round(lut_f(pos_check) / MA_PER_LSB))
    assert m0_by_clk[clk_check] != m1_by_clk[clk_check]
