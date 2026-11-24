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
