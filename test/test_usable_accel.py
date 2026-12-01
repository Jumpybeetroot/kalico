"""Tests for the toolhead-side acceleration recommendation
(klippy/extras/usable_accel.py and ShaperCalibrate.find_usable_accel).

The recommendation is anchored: smooth_mzv scores exactly its stock max_accel,
and everything else is relative to it. These tests check that anchor, the two
limits, and the direction of each dependence. They do not assert that a machine
reaches the figures: nothing here is measured.
"""

import importlib
import math
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")

REPO_ROOT = pathlib.Path(__file__).parents[1]
KLIPPY_DIR = str(REPO_ROOT / "klippy")


def _import_extras(name):
    if KLIPPY_DIR not in sys.path:
        sys.path.insert(0, KLIPPY_DIR)
    return importlib.import_module("extras." + name)


ua = _import_extras("usable_accel")
sd = _import_extras("shaper_defs")
sc = _import_extras("shaper_calibrate")

FREQ, ZETA = 100.0, 0.05
W2 = (2.0 * math.pi * FREQ) ** 2


def _comp(freq, zeta, window):
    return sd.get_flatness_smoother(freq, zeta, window_alpha=window)


def _recommend(mapped_spread=None, **kwargs):
    reference = sd.get_mzv_smoother(FREQ, ZETA)
    return ua.recommend(np, sc.estimate_smoother, _comp, FREQ, ZETA, reference, 30000.0,
                        mapped_spread=mapped_spread, **kwargs)


def _synthetic(freq=FREQ, zeta=ZETA):
    freqs = np.arange(0.0, 200.0, 0.5)
    r = freqs / freq
    psd = 1.0 / ((1 - r ** 2) ** 2 + (2 * zeta * r) ** 2) + 0.02
    data = sc.CalibrationData(freqs, psd, psd.copy(), np.zeros_like(psd), np.zeros_like(psd))
    data.set_numpy(np)
    return data


# ----------------------------------------------------------------------
# Building blocks
# ----------------------------------------------------------------------


def test_window_parameter_of_smooth_flatness():
    assert sd.get_flatness_smoother(FREQ, ZETA) == _comp(FREQ, ZETA, sd.FLATNESS_WINDOW_ALPHA)
    assert sd.flatness_window_alpha(None) == 0.70
    coeffs, t_sm = _comp(FREQ, ZETA, 0.45)
    assert t_sm == pytest.approx(0.45 / FREQ)
    # The toolhead-side bell uses the same window
    assert sd.get_flatness_bell_smoother(FREQ, window_alpha=0.45)[1] == pytest.approx(t_sm)
    for bad in (0.1, 2.0):
        with pytest.raises(ValueError):
            sd.get_flatness_smoother(FREQ, ZETA, window_alpha=bad)


def test_belt_takes_two_over_omega_squared_off_any_kernel():
    # Motor-side second moment of the stretch-compensating kernel is the bell's plus
    # 2 / w^2 (less a damping term of (2 zeta / w)^2, about 1% of it); the toolhead
    # gets the bell back
    for window in (0.45, 0.70, 1.0):
        motor, l1 = ua.kernel_moments(np, _comp(FREQ, ZETA, window))
        bell, bell_l1 = ua.kernel_moments(np, sd.get_flatness_bell_smoother(
            FREQ, window_alpha=window))
        assert motor == pytest.approx(bell + 2.0 / W2 - (2.0 * ZETA) ** 2 / W2, rel=1e-3)
        assert ua.toolhead_rounding(motor, FREQ, 0.0) == pytest.approx(
            bell, abs=1.5 * (2.0 * ZETA) ** 2 / W2)
        assert bell_l1 == pytest.approx(1.0, abs=1e-6) and l1 >= 1.0
    # A conventional kernel is sharpened by the same amount
    mzv, _ = ua.kernel_moments(np, sd.get_mzv_smoother(FREQ, ZETA))
    assert ua.toolhead_rounding(mzv, FREQ, 0.0) == pytest.approx(mzv - 2.0 / W2)
    # A frequency error leaves part of the stretch, in either direction
    motor, _ = ua.kernel_moments(np, _comp(FREQ, ZETA, 0.70))
    assert ua.toolhead_rounding(motor, FREQ, 0.05) > ua.toolhead_rounding(motor, FREQ, 0.0)


def test_spread_shifts_are_symmetric():
    assert ua.spread_shifts(0.0) == [0.0]
    shifts = ua.spread_shifts(0.123)
    assert len(shifts) == ua.SPREAD_POINTS and shifts[0] == -0.123 and shifts[-1] == 0.123
    assert 0.0 in shifts


def test_residual_grows_with_frequency_and_damping_error():
    comp = _comp(FREQ, ZETA, 0.70)
    exact = ua.worst_residual(np, sc.estimate_smoother, comp, FREQ, ZETA, 0.0, 0.0)
    off = ua.worst_residual(np, sc.estimate_smoother, comp, FREQ, ZETA, 0.05, 0.0)
    wide = ua.worst_residual(np, sc.estimate_smoother, comp, FREQ, ZETA, 0.123, 0.0)
    damped = ua.worst_residual(np, sc.estimate_smoother, comp, FREQ, ZETA, 0.0, 0.03)
    assert exact < 0.01 < off < wide
    assert damped > exact + 0.02
    # About 2 x frequency error, times what the bell lets through at the belt frequency
    assert off == pytest.approx(2 * 0.05 * 0.76, rel=0.25)


def test_estimate_resonance_finds_peak_and_damping():
    for freq, zeta in ((100.0, 0.05), (74.3, 0.08)):
        data = _synthetic(freq, zeta)
        got_f, got_z = ua.estimate_resonance(np, data.freq_bins, data.psd_sum)
        assert got_f == pytest.approx(freq, abs=0.5)
        assert got_z == pytest.approx(zeta, rel=0.2)
    flat = np.zeros(400)
    assert ua.estimate_resonance(np, np.arange(0.0, 200.0, 0.5), flat) == (None, None)
    assert ua.estimate_resonance(np, [10.0, 20.0], [1.0, 2.0]) == (None, None)


# ----------------------------------------------------------------------
# The anchored recommendation
# ----------------------------------------------------------------------


def test_reference_scores_exactly_its_stock_accel():
    reference = sd.get_mzv_smoother(FREQ, ZETA)
    ref = ua.evaluate(np, sc.estimate_smoother, reference, FREQ, ZETA, ua.DEFAULT_BED_SPREAD)
    same = ua.usable_accel(ref, 30000.0, ref)
    assert same["accel"] == pytest.approx(30000.0)
    assert same["gain"] == pytest.approx(1.0)
    result = _recommend()
    assert result["reference_accel"] == 30000.0
    assert result["ring_allowance_um"] == pytest.approx(
        max(ref["residual"], ua.RESIDUAL_FLOOR) * 30000.0 / W2 * 1e3)


def test_usable_accel_is_the_smaller_of_the_two_limits():
    ref = {"rounding": 2.0, "residual": 0.10}
    rounding_bound = ua.usable_accel(ref, 1000.0, {"rounding": 1.0, "residual": 0.01})
    assert rounding_bound["limit"] == "rounding" and rounding_bound["accel"] == pytest.approx(2000.0)
    ring_bound = ua.usable_accel(ref, 1000.0, {"rounding": 0.1, "residual": 0.20})
    assert ring_bound["limit"] == "ringing" and ring_bound["accel"] == pytest.approx(500.0)
    # A reference that barely rings still grants the stock 5% design tolerance
    quiet = ua.usable_accel({"rounding": 2.0, "residual": 0.001}, 1000.0,
                            {"rounding": 0.1, "residual": 0.10})
    assert quiet["ring_accel"] == pytest.approx(1000.0 * ua.RESIDUAL_FLOOR / 0.10)


WIDE_BED = 0.123        # the bed spread assumed before; these tests are about a wide bed


def test_default_bed_spread_is_the_simulated_one():
    assert ua.DEFAULT_BED_SPREAD == sd.DEFAULT_INVERSE_MODEL_FREQ_SPREAD == 0.05
    default = _recommend()
    assert default["bed_spread"] == 0.05
    wide = _recommend(bed_spread=WIDE_BED)
    # A narrower bed helps the unmapped stretch-compensating kernel ...
    assert default["best"]["gain"] > wide["best"]["gain"] + 0.1
    # ... and the anchor too, so a map buys less than on a wide bed
    assert (_recommend(mapped_spread=0.02)["best"]["gain"]
            < _recommend(mapped_spread=0.02, bed_spread=WIDE_BED)["best"]["gain"])
    assert _recommend(mapped_spread=0.02)["best"]["gain"] > default["best"]["gain"]


def test_a_frequency_map_is_what_buys_acceleration():
    gains = {}
    for spread in (None, 0.05, 0.03, 0.02, 0.01):
        best = _recommend(mapped_spread=spread, bed_spread=WIDE_BED)["best"]
        gains[spread] = 0.0 if best is None else best["gain"]
    # Without a map the stretch-compensating kernel is no better than the anchor
    assert gains[None] < 1.25
    # With one, the gain grows as the map gets better
    assert 1.5 < gains[0.05] < gains[0.03] <= gains[0.02] <= gains[0.01]
    assert gains[0.02] > 2.5
    # ...and the best window gets shorter
    windows = [_recommend(mapped_spread=s, bed_spread=WIDE_BED)["best"]["window"]
               for s in (0.05, 0.02)]
    assert windows[1] <= windows[0] < 0.9


def test_motor_acceleration_limit_bounds_the_window():
    loose = _recommend(mapped_spread=0.01, max_motor_accel_factor=6.0,
                       bed_spread=WIDE_BED)["best"]
    tight = _recommend(mapped_spread=0.01, max_motor_accel_factor=1.2,
                       bed_spread=WIDE_BED)["best"]
    assert loose["motor_accel_factor"] > 1.2 and loose["window"] < 0.7
    assert tight["motor_accel_factor"] <= 1.2 and tight["window"] > loose["window"]
    assert tight["accel"] < loose["accel"]
    rows = _recommend(mapped_spread=0.01, max_motor_accel_factor=1.2,
                      bed_spread=WIDE_BED)["windows"]
    assert any(not r["within_motor_limit"] for r in rows)
    assert all(r["within_motor_limit"] == (r["motor_accel_factor"] <= 1.2 + 1e-9) for r in rows)


def test_fixed_kernels_see_the_whole_bed():
    fitted = [("smooth_zv", sd.get_zv_smoother(FREQ, ZETA)),
              ("smooth_flatness_zvd", sd.get_flatness_zvd_smoother(FREQ, ZETA))]
    result = _recommend(mapped_spread=0.02, fitted=fitted)
    rows = {r["name"]: r for r in result["fixed"]}
    assert all(r["spread"] == ua.DEFAULT_BED_SPREAD for r in rows.values())
    # The double-zero kernel barely rings but rounds more than the anchor
    assert rows["smooth_flatness_zvd"]["limit"] == "rounding"
    assert rows["smooth_flatness_zvd"]["gain"] < 0.7
    assert rows["smooth_zv"]["gain"] < 1.0
    assert all(r["spread"] == 0.02 for r in result["windows"])
    with pytest.raises(ValueError):
        ua.recommend(np, sc.estimate_smoother, _comp, 0.0, ZETA, fitted[0][1], 30000.0)


# ----------------------------------------------------------------------
# Through the calibrator
# ----------------------------------------------------------------------


def test_calibrator_recommendation_and_unchanged_stock_results():
    helper = sc.ShaperCalibrate(printer=None)
    data = _synthetic()
    names = ["smooth_zv", "smooth_mzv", "smooth_ei"]
    best, fitted = helper.find_best_shaper(data, shapers=names, scv=5.0)
    stock = [(r.name, r.freq, r.max_accel, r.vibrs, r.smoothing) for r in fitted]
    lines = []
    result = helper.find_usable_accel(data, fitted, scv=5.0, mapped_spread=0.03,
                                      bed_spread=WIDE_BED, logger=lines.append, axis="y")
    # Stock results are untouched
    assert [(r.name, r.freq, r.max_accel, r.vibrs, r.smoothing) for r in fitted] == stock
    mzv = next(r for r in fitted if r.name == "smooth_mzv")
    assert result["reference_name"] == "smooth_mzv"
    assert result["reference_accel"] == mzv.max_accel
    assert result["plant_freq"] == pytest.approx(FREQ, abs=0.5)
    assert result["damping_ratio"] == pytest.approx(ZETA, rel=0.2)
    assert {r["name"] for r in result["fixed"]} == {"smooth_zv", "smooth_ei"}
    assert result["best"]["gain"] > 2.0
    text = "\n".join(lines)
    assert "Toolhead-side recommendation for axis y" in text
    assert "belt-frequency map good to +/-3.0%" in text
    assert "not measured on the machine" in text
    # Without the anchor among the fitted shapers it is fitted on the spot
    only_zv = [r for r in fitted if r.name == "smooth_zv"]
    again = helper.find_usable_accel(data, only_zv, scv=5.0, mapped_spread=0.03,
                                     bed_spread=WIDE_BED)
    assert again["reference_accel"] == pytest.approx(mzv.max_accel)
    assert again["best"]["accel"] == pytest.approx(result["best"]["accel"])
    # No map: reported as such
    lines.clear()
    helper.find_usable_accel(data, fitted, scv=5.0, logger=lines.append)
    assert any("no belt-frequency map" in ln or "no window beats" in ln for ln in lines)


def test_calibrator_skips_data_without_a_peak():
    helper = sc.ShaperCalibrate(printer=None)
    freqs = np.arange(0.0, 200.0, 0.5)
    flat = np.zeros_like(freqs)
    data = sc.CalibrationData(freqs, flat, flat.copy(), flat.copy(), flat.copy())
    data.set_numpy(np)
    lines = []
    assert helper.find_usable_accel(data, [], scv=5.0, logger=lines.append) is None
    assert "no resonance peak" in lines[0]


def test_report_names_the_limit_and_the_window():
    lines = ua.format_report(_recommend(mapped_spread=0.02), axis="x")
    assert lines[0].startswith("Toolhead-side recommendation for axis x")
    joined = "\n".join(lines)
    assert "best window" in joined and "limited by" in joined
    assert "smooth_mzv at its stock max_accel of 30000" in joined
    none = ua.format_report(_recommend(mapped_spread=None, max_motor_accel_factor=1.0,
                                       windows=(0.40,)))
    assert any("no window beats the anchor" in ln for ln in none)
