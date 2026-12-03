"""Unit tests for Phase 2B Convex High-Damping Asymmetric Smoother."""

import ctypes
import json
import math
import pathlib
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from klippy.extras import convex_smoother as cs
from klippy.extras import input_shaper, shaper_defs


class _FakeConfig:
    """Minimal Kalico config stub for ShaperFactory / CustomInputSmootherParams."""

    class error(Exception):
        pass

    def __init__(self, values):
        self._values = dict(values)

    def get(self, option, default=None):
        if option in self._values:
            return str(self._values[option])
        if default is not None:
            return default
        raise self.error("Missing option %s" % (option,))

    def getfloat(self, option, default=None, minval=None, maxval=None):
        if option in self._values:
            val = float(self._values[option])
        else:
            val = default
        if val is not None:
            if minval is not None and val < minval:
                raise self.error("%s below minval" % (option,))
            if maxval is not None and val > maxval:
                raise self.error("%s above maxval" % (option,))
        return val

    def getfloatlist(self, option, default=None):
        if option not in self._values:
            return default
        raw = self._values[option]
        if isinstance(raw, (list, tuple)):
            return [float(x) for x in raw]
        return [float(x.strip()) for x in str(raw).split(",") if x.strip()]


def _eval_poly_asc(coeffs_asc, tau):
    val = 0.0
    for c in reversed(coeffs_asc):
        val = val * tau + c
    return val


def _deriv_asc(coeffs_asc):
    return [coeffs_asc[i] * i for i in range(1, len(coeffs_asc))]


def _numerical_moments_and_vib(
    coeffs_asc, t_sm, freq_hz, damping_ratio, df_lo=-0.06, df_hi=0.03
):
    n_pts = 2001
    dtau = 1.0 / (n_pts - 1)
    taus = [-0.5 + i * dtau for i in range(n_pts)]
    ws = [_eval_poly_asc(coeffs_asc, tau) for tau in taus]
    weights = [0.5 if i in (0, n_pts - 1) else 1.0 for i in range(n_pts)]

    area = sum(wt * w for wt, w in zip(weights, ws)) * dtau
    mean_tau = sum(wt * tau * w for wt, tau, w in zip(weights, taus, ws)) * dtau / area
    mu2_tau = (
        sum(
            wt * ((tau - mean_tau) ** 2) * w
            for wt, tau, w in zip(weights, taus, ws)
        )
        * dtau
        / area
    )
    mu2_ms2 = mu2_tau * (t_sm * 1e3) ** 2
    l1 = sum(wt * abs(w) for wt, w in zip(weights, ws)) * dtau / abs(area)

    wd_fac = math.sqrt(max(1e-12, 1.0 - damping_ratio * damping_ratio))
    alpha = t_sm * freq_hz
    max_v_raw = 0.0
    max_v_kv = 0.0
    n_f = 31
    for j in range(n_f):
        r = (1.0 + df_lo) + (df_hi - df_lo) * (j / float(n_f - 1))
        w_dim = 2.0 * math.pi * r * alpha
        wd_dim = w_dim * wd_fac
        vc = 0.0
        vs = 0.0
        for wt, tau, w in zip(weights, taus, ws):
            ts = 0.5 - tau
            dec = math.exp(-damping_ratio * w_dim * ts)
            vc += wt * dec * math.cos(wd_dim * ts) * w
            vs += wt * dec * math.sin(wd_dim * ts) * w
        vr = math.hypot(vc * dtau / area, vs * dtau / area)
        max_v_raw = max(max_v_raw, vr)
        g_kv = cs._kv_mismatch_gain(r, damping_ratio)
        max_v_kv = max(max_v_kv, g_kv * vr)

    return {
        "area": area,
        "mean_tau": mean_tau,
        "mu2_ms2": mu2_ms2,
        "l1": l1,
        "min_w": min(ws),
        "max_v_raw": max_v_raw,
        "max_v_kv": max_v_kv,
    }


def test_pure_python_runtime_imports_have_no_scipy_or_numpy():
    """Runtime imports stay pure-Python (scipy/numpy only loaded lazily in solver)."""
    code = (
        "import importlib.util, sys; "
        f"spec = importlib.util.spec_from_file_location('cs_mod', {str(REPO_ROOT / 'klippy/extras/convex_smoother.py')!r}); "
        "mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod); "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported by convex_smoother'; "
        "assert 'numpy' not in sys.modules, 'numpy eagerly imported by convex_smoother'; "
        f"sys.path.insert(0, {str(REPO_ROOT)!r}); "
        "from klippy.extras import shaper_defs; "
        "assert 'scipy' not in sys.modules, 'scipy eagerly imported by shaper_defs'; "
        "c, t = shaper_defs.get_convex_smoother(114.59); "
        "assert len(c) == 11 and t > 0"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(
    "builder,expected_alpha,expected_signed",
    [
        (cs.design_host_only_smoother, 0.90, False),
        (cs.design_kv_nn_smoother, 0.55, False),
        (cs.design_kv_signed_smoother, 0.65, True),
    ],
)
def test_unit_area_c2_boundaries_and_l1_bounds(
    builder, expected_alpha, expected_signed
):
    freq_hz = 114.59
    res = builder(freq_hz)
    assert res.window_alpha == pytest.approx(expected_alpha)
    assert res.smooth_time == pytest.approx(expected_alpha / freq_hz)
    assert res.signed is expected_signed
    assert len(res.coeffs_asc) == 11  # degree 10 <= 11 (chelper limit 12)
    assert res.coeffs_desc == list(reversed(res.coeffs_asc))

    # Unit area to machine precision
    assert res.area == pytest.approx(1.0, abs=1e-12)
    # Exact C^2 boundary conditions w(+-1/2) = w'(+-1/2) = w''(+-1/2) = 0
    assert res.endpoint_max_val < 1e-10
    assert res.endpoint_max_d1 < 1e-10
    assert res.endpoint_max_d2 < 1e-9

    # Independent numerical check + shaper_defs L1 agreement
    m = _numerical_moments_and_vib(
        res.coeffs_asc, res.smooth_time, freq_hz, damping_ratio=0.18
    )
    assert m["area"] == pytest.approx(1.0, abs=1e-6)
    l1_defs = shaper_defs.get_smoother_l1_norm(
        res.coeffs_asc, res.smooth_time, normalized=False
    )
    assert l1_defs == pytest.approx(res.l1_norm, abs=1e-3)
    if not expected_signed:
        assert res.l1_norm == pytest.approx(1.0, abs=1e-4)
        assert m["min_w"] >= -1e-5
    else:
        assert 1.0 <= res.l1_norm <= res.spec.max_l1 + 2e-3
        assert res.mu2_ms2 > 0.0  # No corner overshoot


def test_host_only_beats_smooth_mzv_on_asymmetric_band_and_mu2():
    """Host-only 0.90T NN beats smooth_mzv on both mu_2 and [-6%, +3%] vib at zeta=0.18."""
    f_n = 114.59
    res = cs.design_host_only_smoother(f_n, damping_ratio=0.18)
    mzv_c, mzv_t = shaper_defs.get_mzv_smoother(f_n, normalize_coeffs=False)
    mzv_m = _numerical_moments_and_vib(mzv_c, mzv_t, f_n, damping_ratio=0.18)

    # < 4.5% residual vibration across [-6%, +3%] (smooth_mzv is ~5.6%)
    assert res.max_vib_raw < 0.045
    assert res.max_vib_raw < mzv_m["max_v_raw"]
    # Lower 2nd moment mu_2 than smooth_mzv (~5.1 vs ~6.4 ms^2)
    assert res.mu2_ms2 < mzv_m["mu2_ms2"] * 0.85


def test_kv_paired_modes_shrink_mu2_vs_baseline_sextic():
    """KV-paired 0.55T NN and 0.65T signed cut mu_2 substantially vs baseline sextic."""
    f_n = 114.59
    # Baseline sextic bell at 0.60 T and 0.65 T
    base60_c, base60_t = shaper_defs.get_flatness_bell_smoother(
        f_n, normalize_coeffs=False, window_alpha=0.60
    )
    base65_c, base65_t = shaper_defs.get_flatness_bell_smoother(
        f_n, normalize_coeffs=False, window_alpha=0.65
    )
    base60_m = _numerical_moments_and_vib(base60_c, base60_t, f_n, 0.18)
    base65_m = _numerical_moments_and_vib(base65_c, base65_t, f_n, 0.18)

    kv_nn = cs.design_kv_nn_smoother(f_n, damping_ratio=0.18)
    kv_sg = cs.design_kv_signed_smoother(f_n, damping_ratio=0.18)

    # Both strictly positive mu_2 and significantly lower than sextic baseline
    assert 0.15 < kv_nn.mu2_ms2 < base60_m["mu2_ms2"] * 0.65
    assert 0.15 < kv_sg.mu2_ms2 < base60_m["mu2_ms2"] * 0.50
    assert kv_sg.mu2_ms2 < base65_m["mu2_ms2"] * 0.45
    # KV-paired residual vibration stays bounded across [-6%, +3%]
    assert kv_nn.max_vib_eff < 0.08
    assert kv_sg.max_vib_eff < 0.075


def test_no_default_216hz_notch_and_opt_in_notch_inflates_mu2():
    """Per §6.1 finding #2, no hard 216 Hz notch by default; opt-in notch inflates mu_2."""
    f_n = 114.59
    default_res = cs.design_kv_signed_smoother(f_n, damping_ratio=0.18)
    assert default_res.spec.notch_freqs_hz == ()

    notched_res = cs.design_kv_signed_smoother(
        f_n,
        damping_ratio=0.18,
        notch_freqs_hz=(216.0,),
        notch_max_vib=0.01,
    )
    assert notched_res.mu2_ms2 > default_res.mu2_ms2 * 1.5


def test_custom_damping_and_asymmetric_band_and_l1_cap():
    """Generator supports custom zeta, asymmetric bands, and tighter L1 caps."""
    r1 = cs.design_host_only_smoother(
        100.0, damping_ratio=0.20, band_low=-0.08, band_high=0.02
    )
    assert r1.area == pytest.approx(1.0, abs=1e-12)
    assert r1.max_vib_raw < 0.055

    r2 = cs.design_kv_signed_smoother(
        114.59, damping_ratio=0.18, max_l1=1.15
    )
    assert r2.l1_norm <= 1.155
    assert r2.area == pytest.approx(1.0, abs=1e-12)


def test_optional_adxl_frf_csv_input(tmp_path):
    """Load synthetic Klipper resonances_y.csv and synthesize FRF-weighted kernel."""
    csv_path = tmp_path / "resonances_y.csv"
    lines = ["freq,psd_x,psd_y,psd_z,psd_xyz"]
    f_peak = 114.6
    zeta = 0.18
    for i in range(40, 220):
        f = float(i)
        r = f / f_peak
        mag2 = 1.0 / ((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2)
        lines.append(f"{f:.2f},0.01,{mag2:.6f},0.01,{mag2:.6f}")
    csv_path.write_text("\n".join(lines) + "\n")

    freqs, psd, detected_peak = cs.load_adxl_frf_csv(str(csv_path), axis="y")
    expected_damped_peak = f_peak * math.sqrt(1.0 - 2.0 * zeta * zeta)
    assert detected_peak == pytest.approx(expected_damped_peak, abs=1.5)

    res = cs.design_host_only_smoother(
        detected_peak,
        damping_ratio=0.18,
        frf_freqs_hz=freqs,
        frf_psd=psd,
    )
    assert res.area == pytest.approx(1.0, abs=1e-12)
    assert res.endpoint_max_val < 1e-10
    assert res.max_vib_raw < 0.045


@pytest.mark.parametrize(
    "name,builder",
    [
        ("smooth_convex", cs.design_host_only_smoother),
        ("smooth_convex_kv", cs.design_kv_nn_smoother),
        ("smooth_convex_kv_signed", cs.design_kv_signed_smoother),
    ],
)
def test_registered_presets_match_generator_and_load_via_shaper_factory(
    name, builder
):
    """Pre-baked shaper_defs presets match offline generator and 1-line config swap."""
    names = [s.name for s in shaper_defs.INPUT_SMOOTHERS]
    assert name in names

    freq_hz = 114.59
    generated = builder(freq_hz)

    cfg = _FakeConfig(
        {
            "shaper_type_y": name,
            "shaper_freq_y": freq_hz,
        }
    )
    factory = input_shaper.ShaperFactory()
    shaper = factory.create_shaper("y", cfg)
    assert isinstance(shaper, input_shaper.AxisInputSmoother)
    assert shaper.get_type() == name
    assert shaper.smooth_time == pytest.approx(generated.smooth_time, rel=1e-9)
    assert shaper.n == len(generated.coeffs_asc)
    assert shaper.coeffs == pytest.approx(generated.coeffs_asc, rel=1e-7, abs=1e-7)

    # 1-line revert to smooth_mzv works cleanly
    revert_cfg = _FakeConfig(
        {
            "shaper_type_y": "smooth_mzv",
            "shaper_freq_y": freq_hz,
        }
    )
    reverted = factory.create_shaper("y", revert_cfg)
    assert reverted.get_type() == "smooth_mzv"


def test_format_kalico_config_round_trips_custom_smoother():
    """Generated printer.cfg snippet loads identically through CustomInputSmootherParams."""
    res = cs.design_kv_signed_smoother(114.59, damping_ratio=0.18)
    snippet = cs.format_kalico_config(res, axis="y")
    assert "shaper_type_y: smoother" in snippet
    assert "smooth_mzv" in snippet  # 1-line revert note

    parsed = {}
    for line in snippet.splitlines():
        line = line.strip()
        if not line or line.startswith("#") or line.startswith("["):
            continue
        key, val = line.split(":", 1)
        parsed[key.strip()] = val.strip()

    factory = input_shaper.ShaperFactory()
    shaper = factory.create_shaper("y", _FakeConfig(parsed))
    assert isinstance(shaper, input_shaper.AxisInputSmoother)
    assert shaper.get_type() == "smoother"
    assert shaper.smooth_time == pytest.approx(res.smooth_time, rel=1e-7)
    assert shaper.coeffs == pytest.approx(res.coeffs_asc, rel=1e-7, abs=1e-7)
    assert shaper.t_offs == pytest.approx(res.t_offs, abs=1e-8)


def test_chelper_c_integrate_accepts_all_convex_smoothers():
    """Compile Kalico's real chelper/integrate.c and verify init_smoother + parabola."""
    c_src = r"""
    #include <math.h>
    #include "integrate.h"
    #include "trapq.h"

    double test_parabola(int n, const double *a, double t_sm, double accel, double t_eval) {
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
        m.axes_r.x = 0.0;
        m.axes_r.y = 1.0;
        m.axes_r.z = 0.0;
        double t0 = t_eval + sm.t_offs;
        return integrate_move(&m, 'y', 0.0, t0, &sm.pm_diff);
    }
    """
    chelper_dir = REPO_ROOT / "klippy" / "chelper"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        harness = tmp / "harness.c"
        so_path = tmp / "libtest_convex.so"
        harness.write_text(c_src)
        subprocess.run(
            [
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
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.test_parabola.argtypes = [
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.test_parabola.restype = ctypes.c_double

        f_n = 114.59
        accel = 60000.0
        t_eval = 0.25
        for fn in (
            shaper_defs.get_convex_smoother,
            shaper_defs.get_convex_kv_smoother,
            shaper_defs.get_convex_kv_signed_smoother,
        ):
            c_asc, t_sm = fn(f_n, normalize_coeffs=False)
            arr = (ctypes.c_double * len(c_asc))(*c_asc)
            y_sm = lib.test_parabola(len(c_asc), arr, t_sm, accel, t_eval)
            assert math.isfinite(y_sm)
            # For x(t) = 0.5*a*t^2 convolved with centered kernel:
            # x_sm(t) = 0.5*a*t^2 + 0.5*a*mu2
            _, mean_tau, m2_raw = cs._exact_poly_moments_asc(c_asc)
            mu2_s2 = (m2_raw - mean_tau * mean_tau) * (t_sm * t_sm)
            expected = 0.5 * accel * (t_eval * t_eval + mu2_s2)
            assert y_sm == pytest.approx(expected, rel=1e-7, abs=1e-7)


def test_cli_json_and_config_output(capsys):
    """CLI entry point produces valid JSON and Kalico config snippets."""
    rc = cs.main(["--mode", "kv_signed", "--freq", "114.59", "--json"])
    assert rc == 0
    out = json.loads(capsys.readouterr().out)
    assert out["mode"] == "kv_paired"
    assert out["signed"] is True
    assert out["area"] == pytest.approx(1.0, abs=1e-12)
    assert len(out["coeffs_desc"]) == 11

    rc2 = cs.main(["--mode", "host_only", "--freq", "114.59", "--axis", "y"])
    assert rc2 == 0
    cfg_out = capsys.readouterr().out
    assert "shaper_type_y: smoother" in cfg_out
    assert "coeffs_y:" in cfg_out
