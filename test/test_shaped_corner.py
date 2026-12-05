"""Unit, real C chelper, fuzz, and integration tests for Track 5A:
post-shaper corner deviation planning (`shaped_corner`).
"""

import ctypes
import math
import pathlib
import random
import sys
import types

import numpy as np
import pytest

from klippy import chelper
from klippy.extras import feature_accel, input_shaper, shaper_calibrate, shaper_defs
from klippy.toolhead import LookAheadQueue, Move, ToolHead, ToolHeadCommandHelper

REPO = pathlib.Path(__file__).parents[1]


# ---------------------------------------------------------------------------
# Lightweight test doubles
# ---------------------------------------------------------------------------


class FakeError(Exception):
    pass


class FakeGCodeCmd:
    def __init__(self, params=None, commandline=""):
        self._params = dict(params or {})
        self._commandline = commandline
        self.responses = []

    def get(self, name, default=None):
        return self._params.get(name, default)

    def get_float(
        self,
        name,
        default=None,
        above=None,
        below=None,
        minval=None,
        maxval=None,
    ):
        if name not in self._params or self._params[name] is None:
            return default
        val = float(self._params[name])
        if above is not None and not (val > above):
            raise FakeError(f"{name} must be > {above}")
        if below is not None and not (val < below):
            raise FakeError(f"{name} must be < {below}")
        if minval is not None and val < minval:
            raise FakeError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise FakeError(f"{name} must be <= {maxval}")
        return val

    def get_int(self, name, default=None, minval=None, maxval=None):
        if name not in self._params or self._params[name] is None:
            return default
        val = int(self._params[name])
        if minval is not None and val < minval:
            raise FakeError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise FakeError(f"{name} must be <= {maxval}")
        return val

    def get_command_parameters(self):
        return dict(self._params)

    def get_commandline(self):
        return self._commandline

    def respond_info(self, msg, log=True):
        self.responses.append(msg)

    def error(self, msg):
        return FakeError(msg)


class FakeGCode:
    def __init__(self):
        self.commands = {}
        self.scripts = []

    def register_command(self, name, func, when_not_ready=False, desc=None):
        self.commands[name] = func

    def create_gcode_command(self, command, commandline, params):
        return FakeGCodeCmd(params=params, commandline=commandline)

    def run_script_from_command(self, script):
        self.scripts.append(script)


class FakeConfig:
    def __init__(self, printer, values=None, name="printer"):
        self._printer = printer
        self._values = dict(values or {})
        self._name = name

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def get(self, name, default=None):
        return self._values.get(name, default)

    def getfloat(
        self,
        name,
        default=None,
        above=None,
        below=None,
        minval=None,
        maxval=None,
    ):
        val = self._values.get(name, default)
        if val is None:
            return None
        val = float(val)
        if above is not None and not (val > above):
            raise FakeError(f"{name} must be > {above}")
        if below is not None and not (val < below):
            raise FakeError(f"{name} must be < {below}")
        if minval is not None and val < minval:
            raise FakeError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise FakeError(f"{name} must be <= {maxval}")
        return val

    def getboolean(self, name, default=None):
        val = self._values.get(name, default)
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("true", "1", "yes")

    def getlist(self, name, default=None):
        val = self._values.get(name, default)
        if val is None:
            return []
        if isinstance(val, (list, tuple)):
            return list(val)
        return [s.strip() for s in str(val).split(",") if s.strip()]

    def error(self, msg):
        return FakeError(msg)


class DummyKin:
    def __init__(self, max_x_accel=None, max_y_accel=None):
        self.max_x_accel = max_x_accel
        self.max_y_accel = max_y_accel

    def calc_directional_accel(self, rx, ry, rz=0.0):
        ax = self.max_x_accel or 50000.0
        ay = self.max_y_accel or 50000.0
        a = float("inf")
        if abs(rx) > 1e-12:
            a = min(a, ax / abs(rx))
        if abs(ry) > 1e-12:
            a = min(a, ay / abs(ry))
        return a if math.isfinite(a) else min(ax, ay)


class DummyToolHead:
    def __init__(
        self,
        max_velocity=500.0,
        max_accel=40000.0,
        scv=5.0,
        min_cruise_ratio=0.5,
        curve_jd=0.0,
        curve_accel_ratio=0.5,
        curve_max_angle=45.0,
        decel_accel_ratio=1.0,
        max_decel=None,
        shaped_corner_deviation=0.0,
        shaped_corner_min_accel_ratio=1.0,
        shaped_corner_motor_accel_ratio=0.6,
        moments=(None, None),
        kin=None,
    ):
        self.max_velocity = max_velocity
        self.max_accel = max_accel
        self.square_corner_velocity = scv
        self.min_cruise_ratio = min_cruise_ratio
        self.junction_deviation = (
            scv * scv * (math.sqrt(2.0) - 1.0) / max_accel
        )
        self.max_accel_to_decel = max_accel * (1.0 - min_cruise_ratio)
        self.curve_junction_deviation = curve_jd
        self.curve_accel_ratio = curve_accel_ratio
        self.curve_max_angle = curve_max_angle
        self.curve_max_angle_rad = math.radians(curve_max_angle)
        self.decel_accel_ratio = decel_accel_ratio
        self.max_decel = max_decel
        self.shaped_corner_deviation = shaped_corner_deviation
        self.shaped_corner_min_accel_ratio = shaped_corner_min_accel_ratio
        self.shaped_corner_motor_accel_ratio = shaped_corner_motor_accel_ratio
        self._shaper_corner_moments = moments
        self._taper_bands = None
        self.accel_taper_min_ratio = 1.0
        self.kin = kin
        self.extra_axes = []
        self.printer = types.SimpleNamespace(command_error=FakeError)

    def get_max_velocity(self):
        return self.max_velocity, self.max_accel

    def get_kinematics(self):
        return self.kin


def _plan_polyline(th, pts, speed=300.0):
    laq = LookAheadQueue()
    for p0, p1 in zip(pts[:-1], pts[1:]):
        s = tuple(p0) + (0.0,) * (4 - len(p0))
        e = tuple(p1) + (0.0,) * (4 - len(p1))
        mv = Move(th, s, e, speed)
        laq.add_move(mv)
    return laq.flush(lazy=False)


# ---------------------------------------------------------------------------
# 1. Exact Corner Moments Math Tests (shaper_defs.py)
# ---------------------------------------------------------------------------


def test_smoother_corner_moments_normalized_vs_unnormalized_and_quadrature():
    """Exact polynomial integration matches both normalizations and fine quadrature."""
    for cfg in shaper_defs.INPUT_SMOOTHERS:
        c_norm, t_sm = cfg.init_func(95.0, 0.08, normalize_coeffs=True)
        c_raw, t_sm_raw = cfg.init_func(95.0, 0.08, normalize_coeffs=False)
        assert math.isclose(t_sm, t_sm_raw, rel_tol=1e-12)

        m_norm = shaper_defs.calc_smoother_corner_moments(
            c_norm, t_sm, normalized=True
        )
        m_raw = shaper_defs.calc_smoother_corner_moments(
            c_raw, t_sm_raw, normalized=False
        )
        for a, b in zip(m_norm, m_raw):
            assert math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12)

        # Cross-check against 4001-point numerical quadrature
        hst = 0.5 * t_sm
        u = np.linspace(-hst, hst, 4001)
        w = np.zeros_like(u)
        for c in reversed(c_norm):
            w = w * u + c
        du = u[1] - u[0]
        area = float(np.trapezoid(w, dx=du))
        w /= area
        u0 = float(np.trapezoid(u * w, dx=du))
        tau = u - u0
        pos = tau >= 0.0
        neg = tau <= 0.0
        h1_num = float(np.trapezoid(tau[pos] * w[pos], dx=du))
        h2p_num = 0.5 * float(np.trapezoid((tau[pos] ** 2) * w[pos], dx=du))
        h2n_num = 0.5 * float(np.trapezoid((tau[neg] ** 2) * w[neg], dx=du))
        wmax_num = float(np.max(np.abs(w)))

        assert math.isclose(m_norm.h1, h1_num, rel_tol=1e-3, abs_tol=1e-9)
        assert math.isclose(m_norm.h2_pos, h2p_num, rel_tol=1e-3, abs_tol=1e-11)
        assert math.isclose(m_norm.h2_neg, h2n_num, rel_tol=1e-3, abs_tol=1e-11)
        assert math.isclose(
            m_norm.mu2, max(0.0, 2.0 * (m_norm.h2_pos + m_norm.h2_neg)), rel_tol=1e-12
        )
        assert math.isclose(m_norm.w_max, wmax_num, rel_tol=5e-3)
        assert m_norm.max_impulse_weight == 0.0

    # Disabled smoother -> ZERO_CORNER_MOMENTS
    assert (
        shaper_defs.calc_smoother_corner_moments([1.0], 0.0)
        == shaper_defs.ZERO_CORNER_MOMENTS
    )


def test_discrete_shaper_corner_moments_and_calibrate_consistency():
    """Discrete shaper moments match shaper_calibrate 90/180 smoothing formulas."""
    cal = shaper_calibrate.ShaperCalibrate(printer=None)
    for cfg in shaper_defs.INPUT_SHAPERS:
        A, T = cfg.init_func(80.0, 0.1)
        m = shaper_defs.calc_shaper_corner_moments(A, T)
        assert m.h1 > 0.0
        assert m.mu2 > 0.0
        assert m.w_max == 0.0
        assert 0.0 < m.max_impulse_weight <= 1.0

        # Check 180-deg reversal offset: 0.5 * a * mu2
        a_test = 10000.0
        scv_test = 5.0
        # Exact offset_90 components using half-moments:
        off_x = scv_test * m.h1 + a_test * m.h2_pos
        off_y = scv_test * m.h1 + a_test * m.h2_neg
        off_90 = math.hypot(off_x, off_y)
        off_180 = 0.5 * a_test * m.mu2
        cal_sm = cal._get_shaper_smoothing((A, T), accel=a_test, scv=scv_test)
        assert math.isclose(max(off_90, off_180), cal_sm, rel_tol=1e-9)

    assert (
        shaper_defs.calc_shaper_corner_moments([], [])
        == shaper_defs.ZERO_CORNER_MOMENTS
    )


# ---------------------------------------------------------------------------
# 2. Real Compiled-C `chelper` (`kin_shaper.c` + `trapq.c`) Ground-Truth Parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "kind,shaper_name",
    [
        ("smoother", "smooth_mzv"),
        ("smoother", "smooth_flatness"),
        ("smoother", "smooth_flatness_zvd"),
        ("smoother", "smooth_convex_kv_signed"),
        ("shaper", "mzv"),
        ("shaper", "ei"),
    ],
)
def test_real_c_kin_shaper_matches_corner_moment_prediction(kind, shaper_name):
    """Our analytical (h1, h2_pos, h2_neg) formula matches real compiled C
    `kin_shaper.c` on an asymmetric-braking (decel != accel) 90° corner to <0.5 um!
    """
    ffi_main, ffi_lib = chelper.get_ffi()
    tq = ffi_main.gc(ffi_lib.trapq_alloc(), ffi_lib.trapq_free)
    cart_x = ffi_main.gc(ffi_lib.cartesian_stepper_alloc(b"x"), ffi_lib.free)
    cart_y = ffi_main.gc(ffi_lib.cartesian_stepper_alloc(b"y"), ffi_lib.free)
    is_x = ffi_main.gc(ffi_lib.input_shaper_alloc(), ffi_lib.free)
    is_y = ffi_main.gc(ffi_lib.input_shaper_alloc(), ffi_lib.free)
    assert ffi_lib.input_shaper_set_sk(is_x, cart_x) == 0
    assert ffi_lib.input_shaper_set_sk(is_y, cart_y) == 0

    freq_x, freq_y = 120.0, 85.0
    zeta = 0.08
    if kind == "smoother":
        fn = {s.name: s.init_func for s in shaper_defs.INPUT_SMOOTHERS}[
            shaper_name
        ]
        cx, tx = fn(freq_x, zeta, normalize_coeffs=False)
        cy, ty = fn(freq_y, zeta, normalize_coeffs=False)
        assert (
            ffi_lib.input_shaper_set_smoother_params(is_x, b"x", len(cx), cx, tx)
            == 0
        )
        assert (
            ffi_lib.input_shaper_set_smoother_params(is_y, b"y", len(cy), cy, ty)
            == 0
        )
        mx = shaper_defs.calc_smoother_corner_moments(cx, tx, normalized=False)
        my = shaper_defs.calc_smoother_corner_moments(cy, ty, normalized=False)
    else:
        fn = {s.name: s.init_func for s in shaper_defs.INPUT_SHAPERS}[
            shaper_name
        ]
        Ax, Tx = fn(freq_x, zeta)
        Ay, Ty = fn(freq_y, zeta)
        assert (
            ffi_lib.input_shaper_set_shaper_params(is_x, b"x", len(Ax), Ax, Tx)
            == 0
        )
        assert (
            ffi_lib.input_shaper_set_shaper_params(is_y, b"y", len(Ay), Ay, Ty)
            == 0
        )
        mx = shaper_defs.calc_shaper_corner_moments(Ax, Tx)
        my = shaper_defs.calc_shaper_corner_moments(Ay, Ty)

    # Build a 90° corner at (0, 0) with asymmetric decel != accel so h2_pos vs h2_neg
    # sign convention is tested rigorously!
    v_j = 12.0
    decel_1 = 26000.0
    accel_2 = 16000.0
    t_ramp = 0.030  # > full shaper half-window so ramp stays purely quadratic across kernel
    v_top_1 = v_j + decel_1 * t_ramp
    d1 = 0.5 * (v_top_1 + v_j) * t_ramp
    v_top_2 = v_j + accel_2 * t_ramp
    d2 = 0.5 * (v_j + v_top_2) * t_ramp

    t_corner = 1.0
    # Pre-standstill, then incoming +X move decelerating into (0, 0) at t_corner,
    # then outgoing +Y move accelerating from (0, 0), then post-standstill.
    ffi_lib.trapq_append(
        tq, 0.0, 0.0, t_corner - t_ramp, 0.0, -d1, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
    )
    ffi_lib.trapq_append_asymmetric(
        tq,
        t_corner - t_ramp,
        0.0,
        0.0,
        t_ramp,
        -d1,
        0.0,
        0.0,
        1.0,
        0.0,
        0.0,
        v_top_1,
        v_top_1,
        decel_1,
        decel_1,
    )
    ffi_lib.trapq_append_asymmetric(
        tq,
        t_corner,
        t_ramp,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        0.0,
        1.0,
        0.0,
        v_j,
        v_top_2,
        accel_2,
        accel_2,
    )
    ffi_lib.trapq_append(
        tq, t_corner + t_ramp, 0.0, 0.5, 0.0, 0.0, d2, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0
    )

    ffi_lib.itersolve_set_trapq(is_x, tq, 0.0)
    ffi_lib.itersolve_set_trapq(is_y, tq, 0.0)

    c_x = ffi_lib.itersolve_calc_position_from_coord(is_x, 0.0, 0.0, 0.0)
    # Sample directly at t_corner via itersolve_sample_positions
    out_x = ffi_main.new("double[1]")
    out_y = ffi_main.new("double[1]")
    assert ffi_lib.itersolve_sample_positions(is_x, t_corner, 0.001, 1, out_x) == 1
    assert ffi_lib.itersolve_sample_positions(is_y, t_corner, 0.001, 1, out_y) == 1
    del c_x

    # Analytical prediction at t_corner:
    # u1 = (1, 0), u2 = (0, 1) ->
    #   dx = -v_j * h1x - decel_1 * h2_pos_x
    #   dy = +v_j * h1y + accel_2 * h2_neg_y
    pred_x = -(v_j * mx.h1 + decel_1 * mx.h2_pos)
    pred_y = +(v_j * my.h1 + accel_2 * my.h2_neg)

    assert abs(out_x[0] - pred_x) < 5e-4, (
        f"{shaper_name} X mismatch: C={out_x[0]:.6f} vs pred={pred_x:.6f}"
    )
    assert abs(out_y[0] - pred_y) < 5e-4, (
        f"{shaper_name} Y mismatch: C={out_y[0]:.6f} vs pred={pred_y:.6f}"
    )


# ---------------------------------------------------------------------------
# 3. ToolHead / Move Opt-In & Physics Invariants
# ---------------------------------------------------------------------------


def test_stock_identical_when_shaped_corner_disabled():
    """shaped_corner_deviation=0.0 is bit-for-bit identical to stock planning."""
    sm = shaper_defs.get_mzv_smoother(100.0, 0.08, normalize_coeffs=False)
    mom = shaper_defs.calc_smoother_corner_moments(sm[0], sm[1], normalized=False)
    pts = [(0, 0), (20, 0), (20, 20), (10, 15), (0, 20), (0, 0)]

    th_stock = DummyToolHead(
        max_accel=30000.0, curve_jd=0.025, decel_accel_ratio=1.3
    )
    th_with_mom = DummyToolHead(
        max_accel=30000.0,
        curve_jd=0.025,
        decel_accel_ratio=1.3,
        shaped_corner_deviation=0.0,
        moments=(mom, mom),
    )
    m_a = _plan_polyline(th_stock, pts)
    m_b = _plan_polyline(th_with_mom, pts)
    assert len(m_a) == len(m_b)
    for ma, mb in zip(m_a, m_b):
        assert ma.start_v == mb.start_v
        assert ma.cruise_v == mb.cruise_v
        assert ma.end_v == mb.end_v
        assert ma.accel == mb.accel
        assert ma.decel == mb.decel
        assert ma.accel_t == mb.accel_t
        assert ma.cruise_t == mb.cruise_t
        assert ma.decel_t == mb.decel_t


def test_shaped_corner_monotonicity_and_anisotropic_axis_awareness():
    """Higher corner deviation budget raises junction speed monotonically, and
    anisotropic X (180 Hz) vs Y (60 Hz) shapers allow faster X-axis corners."""
    sm_fast = shaper_defs.get_mzv_smoother(180.0, 0.08, normalize_coeffs=False)
    sm_slow = shaper_defs.get_mzv_smoother(60.0, 0.08, normalize_coeffs=False)
    mx = shaper_defs.calc_smoother_corner_moments(
        sm_fast[0], sm_fast[1], normalized=False
    )
    my = shaper_defs.calc_smoother_corner_moments(
        sm_slow[0], sm_slow[1], normalized=False
    )

    # Monotonicity on 90° corner
    v_prev = -1.0
    for dev in (0.020, 0.040, 0.070, 0.120, 0.250):
        th = DummyToolHead(
            max_accel=20000.0,
            shaped_corner_deviation=dev,
            moments=(mx, my),
        )
        mvs = _plan_polyline(th, [(0, 0), (20, 0), (20, 20)])
        v_corner = mvs[1].start_v
        assert v_corner >= v_prev - 1e-12
        v_prev = v_corner
    assert v_prev > 15.0

    # Anisotropy: 60° turn mostly changing X vs 60° turn mostly changing Y
    # Turn A: along (+0.866, +0.5) -> (-0.866, +0.5)  (du purely along X!)
    # Turn B: along (+0.5, +0.866) -> (+0.5, -0.866)  (du purely along Y!)
    th = DummyToolHead(
        max_accel=15000.0,
        shaped_corner_deviation=0.060,
        moments=(mx, my),
    )
    c60, s60 = math.cos(math.radians(30)), math.sin(math.radians(30))
    m_xturn = _plan_polyline(
        th, [(0, 0), (20 * c60, 20 * s60), (0, 40 * s60)]
    )
    m_yturn = _plan_polyline(
        th, [(0, 0), (20 * s60, 20 * c60), (40 * s60, 0)]
    )
    assert m_xturn[1].start_v > m_yturn[1].start_v * 1.5


def test_slow_shaper_circle_shrinkage_protection():
    """On a slow 38.8 Hz shaper, shaped_corner throttles small-circle speed
    below shaper-blind curve_junction_deviation to protect post-shaper radius."""
    sm_x = shaper_defs.get_mzv_smoother(55.7, 0.08, normalize_coeffs=False)
    sm_y = shaper_defs.get_mzv_smoother(38.8, 0.08, normalize_coeffs=False)
    mx = shaper_defs.calc_smoother_corner_moments(
        sm_x[0], sm_x[1], normalized=False
    )
    my = shaper_defs.calc_smoother_corner_moments(
        sm_y[0], sm_y[1], normalized=False
    )

    r = 1.5
    nseg = 94
    circle = [
        (r * math.sin(2.0 * math.pi * i / nseg), -r * math.cos(2.0 * math.pi * i / nseg))
        for i in range(nseg + 1)
    ]

    th_blind = DummyToolHead(
        max_accel=10000.0, curve_jd=0.025, shaped_corner_deviation=0.0
    )
    th_shaped = DummyToolHead(
        max_accel=10000.0,
        curve_jd=0.025,
        shaped_corner_deviation=0.075,
        moments=(mx, my),
    )
    m_blind = _plan_polyline(th_blind, circle)
    m_shaped = _plan_polyline(th_shaped, circle)
    mid_blind = m_blind[nseg // 2].cruise_v
    mid_shaped = m_shaped[nseg // 2].cruise_v
    assert mid_shaped < mid_blind * 0.75


def test_single_axis_unshaped_discrete_impulse_and_z_safety():
    """Verify safety caps for single-axis unshaped, discrete shapers, and Z moves."""
    # 1. Single-axis unshaped: X unshaped, Y shaped -> X velocity jump capped by SCV
    sm_y = shaper_defs.get_mzv_smoother(100.0, 0.08, normalize_coeffs=False)
    my = shaper_defs.calc_smoother_corner_moments(
        sm_y[0], sm_y[1], normalized=False
    )
    th_1ax = DummyToolHead(
        max_accel=30000.0,
        scv=5.0,
        shaped_corner_deviation=0.200,
        moments=(shaper_defs.ZERO_CORNER_MOMENTS, my),
    )
    mvs = _plan_polyline(th_1ax, [(0, 0), (20, 0), (20, 20)])
    # At 90° corner, |dux| = 1.0 -> unshaped X must cap v_corner <= SCV (5.0)
    assert mvs[1].start_v <= 5.0 + 1e-9

    # 2. Discrete shaper: each impulse velocity step <= SCV
    A, T = shaper_defs.get_mzv_shaper(100.0, 0.08)
    m_disc = shaper_defs.calc_shaper_corner_moments(A, T)
    th_disc = DummyToolHead(
        max_accel=30000.0,
        scv=5.0,
        shaped_corner_deviation=0.500,
        moments=(m_disc, m_disc),
    )
    mvs_d = _plan_polyline(th_disc, [(0, 0), (20, 0), (20, 20)])
    assert mvs_d[1].start_v * m_disc.max_impulse_weight <= 5.0 + 1e-9

    # 3. Steep Z move (>0.05 slope): falls back to stock geom_v2
    th_z_off = DummyToolHead(max_accel=20000.0, shaped_corner_deviation=0.0)
    th_z_on = DummyToolHead(
        max_accel=20000.0,
        shaped_corner_deviation=0.200,
        moments=(my, my),
    )
    pts_z = [(0, 0, 0), (10, 0, 2), (10, 10, 4)]
    mz_off = _plan_polyline(th_z_off, pts_z)
    mz_on = _plan_polyline(th_z_on, pts_z)
    assert math.isclose(mz_off[1].start_v, mz_on[1].start_v, rel_tol=1e-12)

    # 4. Zero moments (shaper disabled): falls back to stock geom_v2
    th_zero = DummyToolHead(
        max_accel=20000.0,
        shaped_corner_deviation=0.200,
        moments=(
            shaper_defs.ZERO_CORNER_MOMENTS,
            shaper_defs.ZERO_CORNER_MOMENTS,
        ),
    )
    m_ref = _plan_polyline(th_z_off, [(0, 0), (20, 0), (20, 20)])
    m_zero = _plan_polyline(th_zero, [(0, 0), (20, 0), (20, 20)])
    assert math.isclose(m_ref[1].start_v, m_zero[1].start_v, rel_tol=1e-12)


def test_sc_va_local_corner_accel_scaling_preserves_straight_moves():
    """With shaped_corner_min_accel_ratio < 1.0, sharp corners whose accel term
    exceeds budget scale down prev.decel & cur.accel, while collinear moves keep 100%."""
    sm = shaper_defs.get_mzv_smoother(80.0, 0.08, normalize_coeffs=False)
    mom = shaper_defs.calc_smoother_corner_moments(sm[0], sm[1], normalized=False)

    th = DummyToolHead(
        max_accel=40000.0,
        decel_accel_ratio=1.25,
        shaped_corner_deviation=0.030,
        shaped_corner_min_accel_ratio=0.35,
        moments=(mom, mom),
    )
    # Collinear straight moves -> no corner scaling
    m_col = _plan_polyline(th, [(0, 0), (10, 0), (20, 0)])
    assert math.isclose(m_col[0].decel, 50000.0, rel_tol=1e-9)
    assert math.isclose(m_col[1].accel, 40000.0, rel_tol=1e-9)

    # Sharp 90° corner -> prev.decel and cur.accel scaled down, bounded >= 0.35x
    m_sq = _plan_polyline(th, [(0, 0), (20, 0), (20, 20)])
    assert 0.35 * 50000.0 - 1e-6 <= m_sq[0].decel < 50000.0
    assert 0.35 * 40000.0 - 1e-6 <= m_sq[1].accel < 40000.0
    assert m_sq[1].start_v == 0.0


# ---------------------------------------------------------------------------
# 4. InputShaper Moment Publication + ToolHead G-Code + FeatureAccel Integration
# ---------------------------------------------------------------------------


def test_input_shaper_publishes_moments_and_toolhead_gcode_roundtrip(
    monkeypatch,
):
    """AxisInputShaper/AxisInputSmoother expose exact moments and
    SET_VELOCITY_LIMIT / RESET_VELOCITY_LIMIT round-trip shaped_corner params."""
    import klippy.toolhead as th_mod

    monkeypatch.setattr(
        th_mod,
        "get_danger_options",
        lambda: types.SimpleNamespace(log_velocity_limit_changes=False),
    )
    # Verify AxisInputSmoother and AxisInputShaper get_corner_moments
    cfg_sm = FakeConfig(
        None,
        {
            "shaper_type_x": "smooth_flatness",
            "shaper_freq_x": 140.0,
            "damping_ratio_x": 0.07,
            "shaper_type_y": "mzv",
            "shaper_freq_y": 95.0,
            "damping_ratio_y": 0.08,
        },
    )
    factory = input_shaper.ShaperFactory()
    sx = factory.create_shaper("x", cfg_sm)
    sy = factory.create_shaper("y", cfg_sm)
    mx = sx.get_corner_moments()
    my = sy.get_corner_moments()
    assert mx.h1 > 0.0 and mx.w_max > 0.0 and mx.max_impulse_weight == 0.0
    assert my.h1 > 0.0 and my.w_max == 0.0 and my.max_impulse_weight > 0.0

    # Disable & re-enable
    sx.disable_shaping()
    assert sx.get_corner_moments() == shaper_defs.ZERO_CORNER_MOMENTS
    sx.enable_shaping()
    assert sx.get_corner_moments() == mx

    # ToolHeadCommandHelper SET_VELOCITY_LIMIT / RESET_VELOCITY_LIMIT roundtrip
    gcode = FakeGCode()

    class StubTH:
        def __init__(self):
            self.max_velocity = 400.0
            self.max_accel = 30000.0
            self.square_corner_velocity = 5.0
            self.min_cruise_ratio = 0.5
            self.curve_junction_deviation = 0.0
            self.curve_accel_ratio = 0.5
            self.curve_max_angle = 45.0
            self.curve_max_angle_rad = math.radians(45.0)
            self.decel_accel_ratio = 1.0
            self.max_decel = None
            self.accel_taper_start_velocity = 0.0
            self.accel_taper_end_velocity = 0.0
            self.accel_taper_min_ratio = 1.0
            self.accel_taper_segments = 4
            self.shaped_corner_deviation = 0.0
            self.shaped_corner_min_accel_ratio = 1.0
            self.shaped_corner_motor_accel_ratio = 0.6
            self.orig_cfg = {
                "max_velocity": 400.0,
                "max_accel": 30000.0,
                "square_corner_velocity": 5.0,
                "min_cruise_ratio": 0.5,
                "shaped_corner_deviation": 0.0,
                "shaped_corner_min_accel_ratio": 1.0,
                "shaped_corner_motor_accel_ratio": 0.6,
            }
            self.kin = types.SimpleNamespace()

        def get_kinematics(self):
            return self.kin

        def _calc_junction_deviation(self):
            pass

        set_max_velocities = ToolHead.set_max_velocities

    th = StubTH()

    class StubPrinter:
        def lookup_object(self, name, default=None):
            return {"toolhead": th, "gcode": gcode}.get(name, default)

        def set_rollover_info(self, *args):
            pass

    helper = ToolHeadCommandHelper(FakeConfig(StubPrinter()))
    cmd_set = FakeGCodeCmd(
        {
            "SHAPED_CORNER_DEVIATION": 0.065,
            "SHAPED_CORNER_MIN_ACCEL_RATIO": 0.5,
            "SHAPED_CORNER_MOTOR_ACCEL_RATIO": 0.8,
        }
    )
    helper.cmd_SET_VELOCITY_LIMIT(cmd_set)
    assert math.isclose(th.shaped_corner_deviation, 0.065)
    assert math.isclose(th.shaped_corner_min_accel_ratio, 0.5)
    assert math.isclose(th.shaped_corner_motor_accel_ratio, 0.8)

    cmd_reset = FakeGCodeCmd({})
    helper.cmd_RESET_VELOCITY_LIMIT(cmd_reset)
    assert th.shaped_corner_deviation == 0.0
    assert th.shaped_corner_min_accel_ratio == 1.0
    assert math.isclose(th.shaped_corner_motor_accel_ratio, 0.6)


def test_feature_accel_shaped_corner_overrides_and_clamping():
    """[feature_accel] applies, clamps, suppresses, and restores shaped_corner params."""
    gcode = FakeGCode()
    th = DummyToolHead(
        max_accel=50000.0,
        scv=5.0,
        shaped_corner_deviation=0.050,
        shaped_corner_min_accel_ratio=1.0,
        kin=DummyKin(max_x_accel=100000.0, max_y_accel=50000.0),
    )
    th.orig_cfg = {
        "max_accel": 50000.0,
        "max_x_accel": 100000.0,
        "max_y_accel": 50000.0,
        "square_corner_velocity": 5.0,
        "min_cruise_ratio": 0.5,
        "shaped_corner_deviation": 0.050,
        "shaped_corner_min_accel_ratio": 1.0,
    }
    handlers = {}

    class StubPrinter:
        def lookup_object(self, name, default=None):
            return {"toolhead": th, "gcode": gcode}.get(name, default)

        def register_event_handler(self, ev, fn):
            handlers[ev] = fn

    cfg = FakeConfig(
        StubPrinter(),
        {
            "max_shaped_corner_deviation": 0.120,
            "outer_wall_shaped_corner_deviation": 0.035,
            "outer_wall_shaped_corner_min_accel_ratio": 0.5,
            "sparse_infill_shaped_corner_deviation": 0.250,  # exceeds 0.120 ceiling
            "travel_shaped_corner_deviation": 0.0,
        },
        name="feature_accel",
    )
    fa = feature_accel.FeatureAccel(cfg)
    handlers["klippy:connect"]()

    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "outer_wall"}))
    assert "SHAPED_CORNER_DEVIATION=0.035000" in gcode.scripts[-1]
    assert "SHAPED_CORNER_MIN_ACCEL_RATIO=0.5000" in gcode.scripts[-1]

    # Ceiling clamp check on sparse_infill
    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "sparse_infill"}))
    assert "SHAPED_CORNER_DEVIATION=0.120000" in gcode.scripts[-1]
    assert fa.get_status()["clamped_count"] >= 1

    # Travel turns shaped_corner off (0.0)
    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "travel"}))
    assert "SHAPED_CORNER_DEVIATION=0.000000" in gcode.scripts[-1]

    # Disable restores baseline 0.050 / 1.0
    fa.cmd_FEATURE_ACCEL_DISABLE(FakeGCodeCmd({}))
    assert "SHAPED_CORNER_DEVIATION=0.050000" in gcode.scripts[-1]
    assert "SHAPED_CORNER_MIN_ACCEL_RATIO=1.0000" in gcode.scripts[-1]


# ---------------------------------------------------------------------------
# 5. Randomized LookAheadQueue Fuzz Test (with 4D Asymmetric + Taper + SC-v/va)
# ---------------------------------------------------------------------------


def test_shaped_corner_randomized_lookahead_invariants_fuzz():
    """Fuzz 200 random 2D/3D polylines combining shaped_corner (SC-v & SC-va),
    curve_junction_deviation, asymmetric braking, and velocity taper."""
    rng = random.Random(20261205)
    sm_x = shaper_defs.get_flatness_smoother(160.0, 0.08, normalize_coeffs=False)
    sm_y = shaper_defs.get_mzv_smoother(95.0, 0.08, normalize_coeffs=False)
    mx = shaper_defs.calc_smoother_corner_moments(
        sm_x[0], sm_x[1], normalized=False
    )
    my = shaper_defs.calc_smoother_corner_moments(
        sm_y[0], sm_y[1], normalized=False
    )
    A_d, T_d = shaper_defs.get_mzv_shaper(80.0, 0.1)
    m_disc = shaper_defs.calc_shaper_corner_moments(A_d, T_d)

    for trial in range(200):
        moments = (mx, my) if (trial % 3 != 0) else (m_disc, m_disc)
        min_a_ratio = 1.0 if (trial % 2 == 0) else rng.uniform(0.3, 0.9)
        decel_ratio = rng.choice([1.0, 1.25, 1.5])
        sc_dev = rng.uniform(0.015, 0.150)
        cjd = rng.choice([0.0, 0.025])
        max_v = rng.uniform(150.0, 500.0)
        max_a = rng.uniform(10000.0, 60000.0)

        th = DummyToolHead(
            max_velocity=max_v,
            max_accel=max_a,
            scv=rng.uniform(2.0, 10.0),
            min_cruise_ratio=rng.choice([0.0, 0.25, 0.5]),
            curve_jd=cjd,
            decel_accel_ratio=decel_ratio,
            shaped_corner_deviation=sc_dev,
            shaped_corner_min_accel_ratio=min_a_ratio,
            shaped_corner_motor_accel_ratio=rng.choice([0.0, 0.6, 1.0]),
            moments=moments,
            kin=DummyKin(max_x_accel=max_a * 1.5, max_y_accel=max_a),
        )
        if trial % 4 == 0:
            from klippy.toolhead import build_accel_taper_bands

            th._taper_bands = build_accel_taper_bands(
                100.0, max_v, 0.5, segments=4
            )
            th.accel_taper_min_ratio = 0.5

        n_pts = rng.randint(4, 18)
        x = y = z = 0.0
        pts = [(x, y, z)]
        heading = rng.uniform(-math.pi, math.pi)
        for _ in range(n_pts - 1):
            heading += rng.uniform(-math.pi, math.pi)
            seg = rng.uniform(0.08, 25.0)
            dz = rng.uniform(-0.5, 0.5) if (rng.random() < 0.15) else 0.0
            x += seg * math.cos(heading)
            y += seg * math.sin(heading)
            z += dz
            pts.append((x, y, z))

        mvs = _plan_polyline(th, pts, speed=max_v)
        assert len(mvs) >= 1
        for idx, mv in enumerate(mvs):
            assert math.isfinite(mv.start_v) and mv.start_v >= 0.0
            assert math.isfinite(mv.cruise_v) and mv.cruise_v >= 0.0
            assert math.isfinite(mv.end_v) and mv.end_v >= 0.0
            assert mv.start_v <= mv.cruise_v + 1e-7
            assert mv.end_v <= mv.cruise_v + 1e-7
            assert mv.cruise_v <= max_v + 1e-7
            assert mv.accel_t >= -1e-12
            assert mv.cruise_t >= -1e-12
            assert mv.decel_t >= -1e-12
            if mv.accel_stages:
                acc_d = sum(
                    (v0 + 0.5 * a_k * dt) * dt for dt, v0, a_k in mv.accel_stages
                )
            else:
                acc_d = max(
                    0.0, (mv.cruise_v**2 - mv.start_v**2) * (0.5 / mv.accel)
                )
            dec_d = max(0.0, (mv.cruise_v**2 - mv.end_v**2) * (0.5 / mv.decel))
            cru_d = mv.cruise_v * mv.cruise_t
            assert math.isclose(
                acc_d + cru_d + dec_d, mv.move_d, rel_tol=1e-5, abs_tol=1e-6
            )
            if idx > 0:
                assert math.isclose(
                    mvs[idx - 1].end_v, mv.start_v, rel_tol=1e-6, abs_tol=1e-7
                )


# ---------------------------------------------------------------------------
# 6. CLI Benchmark Suite Smoke Test (`sim_awd_corexy.py`)
# ---------------------------------------------------------------------------


def test_sim_shaped_corner_bench_smoke():
    """Reproducible --shaped-corner-bench suite runs cleanly and SC_va reduces error."""
    sys.path.insert(0, str(REPO / "scripts"))
    import sim_awd_corexy as sim

    subset = sim.path_features()[:3]
    rows = sim.run_suite_shaped_corner_bench(
        shaper_defs, features=subset, stride=4, verbose=False
    )
    assert len(rows) == 8
    by_key = {(r["scenario"], r["label"]): r for r in rows}
    for sc in ("Sym100_MZV_25k", "Aniso_Flatness_100k50k"):
        base = by_key[(sc, "Kalico_Full(SCV=5)")]
        va = by_key[(sc, "SC_va(55um,0.4x)")]
        assert base["time_ms"] > 0.0 and base["worst_um"] > 0.0
        assert va["worst_um"] < base["worst_um"]
