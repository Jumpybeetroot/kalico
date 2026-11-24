"""Physics & C-engine verification for smooth_flatness differential-flatness smoother."""

import ctypes
import importlib.util
import math
import pathlib
import subprocess
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).parents[1]
SHAPER_DEFS_PATH = REPO_ROOT / "klippy" / "extras" / "shaper_defs.py"
spec = importlib.util.spec_from_file_location("shaper_defs_under_test", SHAPER_DEFS_PATH)
shaper_defs = importlib.util.module_from_spec(spec)
spec.loader.exec_module(shaper_defs)


def test_smooth_flatness_registered_and_unity_norm():
    names = [s.name for s in shaper_defs.INPUT_SMOOTHERS]
    assert "smooth_flatness" in names

    freq_hz = 120.0
    coeffs, t_sm = shaper_defs.get_flatness_smoother(
        freq_hz, damping_ratio=0.05, normalize_coeffs=True
    )
    assert t_sm == pytest.approx(0.70 / freq_hz)

    # Numerically integrate polynomial w_flat(u) on [-t_sm/2, +t_sm/2]
    n_pts = 4001
    h = 0.5 * t_sm
    du = t_sm / (n_pts - 1)
    area = 0.0
    m1 = 0.0
    m2 = 0.0
    for i in range(n_pts):
        u = -h + i * du
        w = sum(c * (u ** p) for p, c in enumerate(coeffs))
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        area += wt * w * du
        m1 += wt * u * w * du
        m2 += wt * (u * u) * w * du

    omega_n = 2.0 * math.pi * freq_hz
    # Exact unity DC gain
    assert area == pytest.approx(1.0, abs=1e-6)
    # Exact damping moment: int u * w_flat(u) du = -(2*zeta/omega_n)
    assert m1 == pytest.approx(-2.0 * 0.05 / omega_n, rel=1e-4)
    # Exact second moment: int u^2 * w_flat(u) du = int u^2 w0(u) du + 2/omega_n^2
    # For sextic bell w0 on [-h, h]: int u^2 w0(u) du = h^2 / 9
    expected_m2 = (h * h) / 9.0 + 2.0 / (omega_n * omega_n)
    assert m2 == pytest.approx(expected_m2, rel=1e-4)


def test_smooth_flatness_cancels_belt_pole_in_frequency_domain():
    """Verify G(jw) * W_flat(jw) == W_0(jw) (exact pole-zero cancellation at f_n)."""
    f_n = 123.5
    zeta = 0.05
    omega_n = 2.0 * math.pi * f_n
    coeffs, t_sm = shaper_defs.get_flatness_smoother(
        f_n, damping_ratio=zeta, normalize_coeffs=True
    )
    h = 0.5 * t_sm
    n_pts = 4001
    du = t_sm / (n_pts - 1)

    # Evaluate W_flat(j * omega_n) directly from Fourier integral int w_flat(u) e^{-j w u} du
    re = 0.0
    im = 0.0
    for i in range(n_pts):
        u = -h + i * du
        w = sum(c * (u ** p) for p, c in enumerate(coeffs))
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        re += wt * w * math.cos(omega_n * u) * du
        im -= wt * w * math.sin(omega_n * u) * du
    W_at_fn = complex(re, im)

    # Belt plant transfer function at omega = omega_n: G(j*wn) = wn^2 / (j*2*zeta*wn^2) = 1 / (j*2*zeta)
    G_at_fn = 1.0 / complex(0.0, 2.0 * zeta)
    closed_at_fn = G_at_fn * W_at_fn

    # Compare to pure sextic bell W_0(j*omega_n) (strictly real, no resonant peak!)
    re0 = 0.0
    for i in range(n_pts):
        u = -h + i * du
        tau = u / t_sm
        w0 = (35.0 / 16.0) * ((1.0 - 4.0 * tau * tau) ** 3) / t_sm
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        re0 += wt * w0 * math.cos(omega_n * u) * du

    assert abs(closed_at_fn.real - re0) < 1e-4
    assert abs(closed_at_fn.imag) < 1e-4
    # No resonant amplification (|G * W_flat| < 1.0, vs |G| = 10.0 unshaped!)
    assert abs(closed_at_fn) < 0.8


def test_smooth_flatness_compiles_and_integrates_in_chelper_c():
    """Compile Kalico's real chelper/integrate.c and verify init_smoother + integrate_move."""
    c_src = r"""
    #include <math.h>
    #include "integrate.h"
    #include "trapq.h"

    double test_eval_parabola(int n, const double *a, double t_sm, double accel, double t_eval) {
        struct smoother sm;
        if (init_smoother(n, a, t_sm, &sm) != 0)
            return NAN;
        struct move m;
        m.print_time = 0.0;
        m.move_t = 1.0;
        m.start_v = 0.0;
        m.half_accel = 0.5 * accel;
        m.start_pos.x = 0.0;
        m.start_pos.y = 0.0;
        m.start_pos.z = 0.0;
        m.axes_r.x = 1.0;
        m.axes_r.y = 0.0;
        m.axes_r.z = 0.0;
        // Shift evaluation time by sm.t_offs exactly like kin_shaper.c:range_integrate
        double t0 = t_eval + sm.t_offs;
        return integrate_move(&m, 'x', 0.0, t0, &sm.pm_diff);
    }
    """
    chelper_dir = REPO_ROOT / "klippy" / "chelper"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        harness = tmp / "harness.c"
        so_path = tmp / "libtest_flatness.so"
        harness.write_text(c_src)
        cmd = [
            "gcc",
            "-shared",
            "-fPIC",
            "-O2",
            f"-I{chelper_dir}",
            str(chelper_dir / "integrate.c"),
            str(harness),
            "-lm",
            "-o",
            str(so_path),
        ]
        subprocess.run(cmd, check=True)

        lib = ctypes.CDLL(str(so_path))
        lib.test_eval_parabola.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.test_eval_parabola.restype = ctypes.c_double

        f_n = 120.0
        a_val = 50000.0  # mm/s^2
        t_eval = 0.25  # well inside [0, 1] move
        C_unnorm, t_sm = shaper_defs.get_flatness_smoother(
            f_n, damping_ratio=0.05, normalize_coeffs=False
        )
        arr = (ctypes.c_double * len(C_unnorm))(*C_unnorm)
        x_flat = lib.test_eval_parabola(len(C_unnorm), arr, t_sm, a_val, t_eval)

        # True parabola at t_eval: x(t) = 0.5 * a * t^2
        # Flatness command must pre-lead by +(a / omega_n^2) + bell curvature offset (+0.5*a*(h^2/9))
        x_true = 0.5 * a_val * t_eval * t_eval
        omega_n = 2.0 * math.pi * f_n
        lead_mm = x_flat - x_true
        expected_belt_stretch_mm = a_val / (omega_n * omega_n)
        # Motor command strictly leads the parabola by at least the exact belt stretch (a / omega_n^2)!
        assert lead_mm > expected_belt_stretch_mm
        assert lead_mm == pytest.approx(
            expected_belt_stretch_mm + 0.5 * a_val * ((0.5 * t_sm) ** 2) / 9.0
            - 0.5 * a_val * ((2.0 * 0.05 / omega_n) ** 2),
            rel=1e-3,
        )


def test_smooth_flatness_damping_sign_on_velocity_step_in_chelper_c():
    """Verify the odd damping term has the exact expected lead sign on a 2-move velocity step (no t_offs masking)."""
    c_src = r"""
    #include <math.h>
    #include "integrate.h"
    #include "trapq.h"

    // Evaluate x_sm(t_eval) WITHOUT shifting by t_offs across a velocity step at t=0:
    //   m0: x(t) = 0 for t in [-1, 0],  m1: x(t) = v * t for t in [0, 1]
    double test_vel_step_at_zero(int n, const double *a, double t_sm, double v) {
        struct smoother sm;
        if (init_smoother(n, a, t_sm, &sm) != 0)
            return NAN;
        struct move m1;
        m1.print_time = 0.0;
        m1.move_t = 1.0;
        m1.start_v = v;
        m1.half_accel = 0.0;
        m1.start_pos.x = 0.0;
        m1.start_pos.y = 0.0;
        m1.start_pos.z = 0.0;
        m1.axes_r.x = 1.0;
        m1.axes_r.y = 0.0;
        m1.axes_r.z = 0.0;
        // At t0 = 0, u = t0 - t = -t, so t in [0, h] corresponds to u in [-h, 0].
        // integrate_move integrates over [u1, u2] = [-h, 0] -> diff(m_hst, zero).
        smoother_antiderivatives z = calc_antiderivatives(&sm, 0.0);
        smoother_antiderivatives d = diff_antiderivatives(&sm.m_hst, &z);
        return integrate_move(&m1, 'x', 0.0, 0.0, &d);
    }
    """
    chelper_dir = REPO_ROOT / "klippy" / "chelper"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        harness = tmp / "harness_step.c"
        so_path = tmp / "libtest_flatness_step.so"
        harness.write_text(c_src)
        subprocess.run(
            [
                "gcc", "-shared", "-fPIC", "-O2",
                f"-I{chelper_dir}",
                str(chelper_dir / "integrate.c"),
                str(harness), "-lm", "-o", str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.test_vel_step_at_zero.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double, ctypes.c_double
        ]
        lib.test_vel_step_at_zero.restype = ctypes.c_double

        f_n = 120.0
        v_val = 100.0
        C0, t_sm = shaper_defs.get_flatness_smoother(f_n, damping_ratio=0.0, normalize_coeffs=False)
        Cd, _ = shaper_defs.get_flatness_smoother(f_n, damping_ratio=0.2, normalize_coeffs=False)
        x0 = lib.test_vel_step_at_zero(len(C0), (ctypes.c_double * len(C0))(*C0), t_sm, v_val)
        xd = lib.test_vel_step_at_zero(len(Cd), (ctypes.c_double * len(Cd))(*Cd), t_sm, v_val)
        # Positive damping (2*zeta/omega_n)*D leads the velocity step, so x_sm(0) must increase:
        # delta = v * int_{-h}^{0} (-u) * (2*zeta/omega_n) * w0'(u) du
        #       = v * (2*zeta/omega_n) * int_{-h}^{0} w0(u) du = v * (zeta / omega_n)
        omega_n = 2.0 * math.pi * f_n
        expected_delta = v_val * (0.2 / omega_n)
        assert (xd - x0) == pytest.approx(expected_delta, rel=1e-4)


def test_typed_smoother_passes_damping_ratio_and_extruder_uses_pure_w0():
    """Verify TypedInputSmootherParams forwards damping_ratio and extruder_smoother returns pure W0."""
    import importlib
    import sys
    import types

    extras_dir = str(REPO_ROOT / "klippy" / "extras")
    saved = {k: sys.modules.get(k) for k in (
        "klippy", "klippy.chelper",
        "extras", "extras.shaper_defs", "extras.shaper_calibrate",
        "extras.extruder_smoother", "extras.input_shaper",
    )}
    klippy_pkg = types.ModuleType("klippy")
    klippy_pkg.chelper = types.ModuleType("klippy.chelper")
    extras_pkg = types.ModuleType("extras")
    extras_pkg.__path__ = [extras_dir]
    sys.modules["klippy"] = klippy_pkg
    sys.modules["klippy.chelper"] = klippy_pkg.chelper
    sys.modules["extras"] = extras_pkg
    sys.modules["extras.shaper_calibrate"] = types.ModuleType("extras.shaper_calibrate")
    for k in ("extras.shaper_defs", "extras.extruder_smoother", "extras.input_shaper"):
        sys.modules.pop(k, None)
    try:
        sd = importlib.import_module("extras.shaper_defs")
        es = importlib.import_module("extras.extruder_smoother")
        ish = importlib.import_module("extras.input_shaper")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    class FakeConfig:
        class error(Exception):
            pass

        def __init__(self, vals):
            self._vals = vals

        def getfloat(self, key, default=None, minval=None, maxval=None):
            return self._vals.get(key, default)

    # Verify damping_ratio_x is forwarded into get_flatness_smoother
    p_low = ish.TypedInputSmootherParams(
        "x", "smooth_flatness", FakeConfig({"smoother_freq_x": 120.0, "damping_ratio_x": 0.03})
    )
    p_high = ish.TypedInputSmootherParams(
        "x", "smooth_flatness", FakeConfig({"smoother_freq_x": 120.0, "damping_ratio_x": 0.12})
    )
    _, C_low, t_sm = p_low.get_smoother()
    _, C_high, _ = p_high.get_smoother()
    # Odd coefficients (tau^1, tau^3, tau^5) scale strictly linearly with damping_ratio
    assert C_high[1] == pytest.approx(4.0 * C_low[1], rel=1e-9)
    assert C_high[3] == pytest.approx(4.0 * C_low[3], rel=1e-9)
    assert C_high[5] == pytest.approx(4.0 * C_low[5], rel=1e-9)
    # Existing smoothers remain unaffected by forwarding damping_ratio
    p_mzv = ish.TypedInputSmootherParams(
        "x", "smooth_mzv", FakeConfig({"smoother_freq_x": 120.0, "damping_ratio_x": 0.12})
    )
    n_mzv, C_mzv, t_mzv = p_mzv.get_smoother()
    assert n_mzv == 7 and t_mzv == pytest.approx(0.95625 / 120.0)

    # Extruder smoother for smooth_flatness returns exact symmetric pure sextic bell W0
    # (zero odd coefficients, strictly non-negative, unity integral, no numpy required!)
    C_e, t_e = es.get_extruder_smoother("smooth_flatness", t_sm, 0.05, normalize_coeffs=False)
    C_bell, t_bell = sd.get_flatness_bell_smoother(120.0, normalize_coeffs=False)
    assert t_e == pytest.approx(t_sm)
    assert t_e == pytest.approx(t_bell)
    assert C_e == C_bell
    assert C_e[1] == 0.0 and C_e[3] == 0.0 and C_e[5] == 0.0
    # Non-negative everywhere on [-0.5, 0.5] and unity area
    n_pts = 1001
    area = 0.0
    for i in range(n_pts):
        tau = -0.5 + i / (n_pts - 1)
        w = sum(c * (tau ** p) for p, c in enumerate(C_e))
        assert w >= -1e-12
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        area += wt * w / (n_pts - 1)
    assert area == pytest.approx(1.0, abs=1e-6)

    # Also verify smooth_flatness_zvd forwards damping_ratio and uses exact nozzle kernel
    p_zvd = ish.TypedInputSmootherParams(
        "x",
        "smooth_flatness_zvd",
        FakeConfig({"smoother_freq_x": 120.0, "damping_ratio_x": 0.08}),
    )
    n_zvd, C_zvd, t_zvd = p_zvd.get_smoother()
    assert n_zvd == 11
    assert t_zvd == pytest.approx(sd.FLATNESS_ZVD_WINDOW_ALPHA / 120.0)
    C_ez, t_ez = es.get_extruder_smoother(
        "smooth_flatness_zvd", t_zvd, 0.08, normalize_coeffs=False
    )
    C_nz, t_nz = sd.get_flatness_zvd_nozzle_smoother(
        120.0, damping_ratio=0.08, normalize_coeffs=False
    )
    assert t_ez == pytest.approx(t_zvd)
    assert t_ez == pytest.approx(t_nz)
    assert C_ez == C_nz
    area_z = 0.0
    for i in range(n_pts):
        tau = -0.5 + i / (n_pts - 1)
        w = sum(c * (tau ** p) for p, c in enumerate(C_ez))
        assert w >= -1e-12
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        area_z += wt * w / (n_pts - 1)
    assert area_z == pytest.approx(1.0, abs=1e-6)


def test_smooth_flatness_zvd_moments_and_bed_shift_robustness():
    """Verify degree-10 smooth_flatness_zvd double-zero robustness across +/-12.3% AWD bed shift."""
    names = [s.name for s in shaper_defs.INPUT_SMOOTHERS]
    assert "smooth_flatness_zvd" in names

    f_n = 120.0
    zeta = 0.05
    omega_n = 2.0 * math.pi * f_n
    coeffs, t_sm = shaper_defs.get_flatness_zvd_smoother(
        f_n, damping_ratio=zeta, normalize_coeffs=True
    )
    assert len(coeffs) == 11
    assert t_sm == pytest.approx(shaper_defs.FLATNESS_ZVD_WINDOW_ALPHA / f_n)

    # Endpoints vanish (C0 kernel -> C2 acceleration)
    h = 0.5 * t_sm
    w_left = sum(c * ((-h) ** p) for p, c in enumerate(coeffs))
    w_right = sum(c * ((h) ** p) for p, c in enumerate(coeffs))
    assert abs(w_left) < 1e-6
    assert abs(w_right) < 1e-6

    n_pts = 4001
    du = t_sm / (n_pts - 1)
    area = 0.0
    l1 = 0.0
    m1 = 0.0
    for i in range(n_pts):
        u = -h + i * du
        w = sum(c * (u ** p) for p, c in enumerate(coeffs))
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        area += wt * w * du
        l1 += wt * abs(w) * du
        m1 += wt * u * w * du

    # Exact analytical unity DC gain (machine precision) + numerical sanity check
    exact_area = sum(
        2.0 * c * (h ** (p + 1)) / (p + 1)
        for p, c in enumerate(coeffs)
        if p % 2 == 0
    )
    assert exact_area == pytest.approx(1.0, abs=1e-12)
    assert area == pytest.approx(1.0, abs=1e-5)
    assert l1 < 1.15
    assert m1 == pytest.approx(-4.0 * zeta / omega_n, rel=1e-4)

    # Verify exact pole-zero cancellation G(j*wn) * W_zvd(j*wn) == W_nozzle(j*wn)
    nozzle_coeffs, _ = shaper_defs.get_flatness_zvd_nozzle_smoother(
        f_n, damping_ratio=zeta, normalize_coeffs=True
    )
    re_z = im_z = re_n = im_n = 0.0
    for i in range(n_pts):
        u = -h + i * du
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        wz = sum(c * (u ** p) for p, c in enumerate(coeffs))
        wnz = sum(c * (u ** p) for p, c in enumerate(nozzle_coeffs))
        c_ang = math.cos(omega_n * u)
        s_ang = math.sin(omega_n * u)
        re_z += wt * wz * c_ang * du
        im_z -= wt * wz * s_ang * du
        re_n += wt * wnz * c_ang * du
        im_n -= wt * wnz * s_ang * du
    G_at_fn = 1.0 / complex(0.0, 2.0 * zeta)
    closed = G_at_fn * complex(re_z, im_z)
    nozzle_tf = complex(re_n, im_n)
    assert abs(closed - nozzle_tf) < 1e-4

    # Verify PRV across +/-12.3% AWD CoreXY bed shift and +/-15% worst case
    def calc_prv(freq_ratio):
        wa = omega_n * freq_ratio
        wd = wa * math.sqrt(1.0 - zeta * zeta)
        sig = zeta * wa
        re = im = 0.0
        for i in range(n_pts):
            u = -h + i * du
            w = sum(c * (u ** p) for p, c in enumerate(coeffs))
            wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
            e = math.exp(sig * u)
            re += wt * w * e * math.cos(wd * u) * du
            im -= wt * w * e * math.sin(wd * u) * du
        return math.hypot(re, im) * math.exp(-sig * h)

    assert calc_prv(1.0) < 1e-4
    assert max(calc_prv(0.90), calc_prv(1.10)) < 0.025
    assert max(calc_prv(0.877), calc_prv(1.123)) < 0.035
    assert max(calc_prv(0.85), calc_prv(1.15)) < 0.050


def test_smooth_flatness_zvd_compiles_and_integrates_in_chelper_c():
    """Verify degree-10 (n=11) smooth_flatness_zvd fits chelper/integrate.c natively."""
    c_src = r"""
    #include <math.h>
    #include "integrate.h"
    #include "trapq.h"

    double test_eval_zvd_parabola(int n, const double *a, double t_sm, double accel, double t_eval) {
        struct smoother sm;
        if (init_smoother(n, a, t_sm, &sm) != 0)
            return NAN;
        struct move m;
        m.print_time = 0.0;
        m.move_t = 1.0;
        m.start_v = 0.0;
        m.half_accel = 0.5 * accel;
        m.start_pos.x = 0.0;
        m.start_pos.y = 0.0;
        m.start_pos.z = 0.0;
        m.axes_r.x = 1.0;
        m.axes_r.y = 0.0;
        m.axes_r.z = 0.0;
        double t0 = t_eval + sm.t_offs;
        return integrate_move(&m, 'x', 0.0, t0, &sm.pm_diff);
    }
    """
    chelper_dir = REPO_ROOT / "klippy" / "chelper"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        harness = tmp / "harness_zvd.c"
        so_path = tmp / "libtest_flatness_zvd.so"
        harness.write_text(c_src)
        subprocess.run(
            [
                "gcc", "-shared", "-fPIC", "-O2",
                f"-I{chelper_dir}",
                str(chelper_dir / "integrate.c"),
                str(harness), "-lm", "-o", str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.test_eval_zvd_parabola.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double),
            ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ]
        lib.test_eval_zvd_parabola.restype = ctypes.c_double

        f_n = 120.0
        zeta = 0.05
        a_val = 50000.0
        t_eval = 0.25
        C_unnorm, t_sm = shaper_defs.get_flatness_zvd_smoother(
            f_n, damping_ratio=zeta, normalize_coeffs=False
        )
        assert len(C_unnorm) == 11
        arr = (ctypes.c_double * len(C_unnorm))(*C_unnorm)
        x_zvd = lib.test_eval_zvd_parabola(len(C_unnorm), arr, t_sm, a_val, t_eval)

        # Analytical second moment for L(D)^2 * w0_10(u) on [-h, h]:
        #   int u^2 w_zvd(u) du = h^2/13 + 2*(c1^2 + 2*c2)*t_sm^2
        #   where t_offs = -4*zeta/omega_n
        #   integrate_move(t_eval + t_offs) = 0.5*a*(t_eval^2 + m2 - t_offs^2)
        omega_n = 2.0 * math.pi * f_n
        h = 0.5 * t_sm
        m2 = (
            (h * h) / 13.0
            + 4.0 / (omega_n * omega_n)
            + 2.0 * ((2.0 * zeta / omega_n) ** 2)
        )
        t_offs = -4.0 * zeta / omega_n
        x_true = 0.5 * a_val * t_eval * t_eval
        expected_lead = 0.5 * a_val * (m2 - t_offs * t_offs)
        assert (x_zvd - x_true) == pytest.approx(expected_lead, rel=1e-4)


def test_smooth_flatness_ei_and_dual_mode_wideband_cancellation():
    """Verify smooth_flatness_ei (<4.5% PRV across +/-20%) and dual-mode exact cancellation."""
    names = [s.name for s in shaper_defs.INPUT_SMOOTHERS]
    assert "smooth_flatness_ei" in names

    f_center = 110.0
    zeta = 0.05
    coeffs, t_sm = shaper_defs.get_flatness_ei_smoother(
        f_center, damping_ratio=zeta, normalize_coeffs=True
    )
    assert len(coeffs) == 11
    assert t_sm == pytest.approx(shaper_defs.FLATNESS_ZVD_WINDOW_ALPHA / f_center)

    h = 0.5 * t_sm
    n_pts = 4001
    du = t_sm / (n_pts - 1)
    exact_area = sum(
        2.0 * c * (h ** (p + 1)) / (p + 1)
        for p, c in enumerate(coeffs)
        if p % 2 == 0
    )
    assert exact_area == pytest.approx(1.0, abs=1e-12)

    l1 = 0.0
    for i in range(n_pts):
        u = -h + i * du
        wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
        l1 += wt * abs(sum(c * (u ** p) for p, c in enumerate(coeffs))) * du
    assert l1 < 1.12

    def calc_prv(c_poly, win_t, f_test):
        hh = 0.5 * win_t
        d_u = win_t / (n_pts - 1)
        wa = 2.0 * math.pi * f_test
        wd = wa * math.sqrt(1.0 - zeta * zeta)
        sig = zeta * wa
        re = im = 0.0
        for i in range(n_pts):
            u = -hh + i * d_u
            w = sum(c * (u ** p) for p, c in enumerate(c_poly))
            wt = 0.5 if (i == 0 or i == n_pts - 1) else 1.0
            e = math.exp(sig * u)
            re += wt * w * e * math.cos(wd * u) * d_u
            im -= wt * w * e * math.sin(wd * u) * d_u
        return math.hypot(re, im) * math.exp(-sig * hh)

    # Full +/-20% frequency span (88 Hz .. 132 Hz around 110 Hz) stays < 4.5% PRV!
    for f_probe in (88.0, 95.0, 110.0, 125.0, 132.0):
        assert calc_prv(coeffs, t_sm, f_probe) < 0.045

    # Explicit dual-mode (95 Hz primary + 125 Hz gantry racking) hits exact 0% PRV at BOTH modes
    c_dual, t_dual = shaper_defs.get_flatness_dual_smoother(
        95.0, 125.0, damping_ratio1=zeta, damping_ratio2=zeta, normalize_coeffs=True
    )
    assert calc_prv(c_dual, t_dual, 95.0) < 1e-4
    assert calc_prv(c_dual, t_dual, 125.0) < 1e-4


def test_resonance_csv_auto_analyzer():
    """Verify scripts/analyze_awd_resonances.py synthetic PSD + raw time-series extraction."""
    analyzer_path = REPO_ROOT / "scripts" / "analyze_awd_resonances.py"
    spec_a = importlib.util.spec_from_file_location("analyze_awd_resonances_test", analyzer_path)
    mod_a = importlib.util.module_from_spec(spec_a)
    spec_a.loader.exec_module(mod_a)
    assert mod_a.run_self_test() is True
