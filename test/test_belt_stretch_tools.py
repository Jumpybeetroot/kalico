"""Tests for the belt-stretch tooling around the inverse-model smoothers.

Covers:
  - the belt-frequency-spread sweep in ``klippy/extras/shaper_calibrate.py``
    (and that every kernel is still scored as sent to the motor)
  - the kernel L1-norm / robust-band tables in ``klippy/extras/shaper_defs.py``
  - the torque-feedforward acceleration coverage in
    ``klippy/extras/tmc4671_sync.py``
  - the pre-print drift check in ``klippy/extras/belt_frequency_check.py``
"""

import importlib
import importlib.util
import math
import pathlib
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).parents[1]
KLIPPY_DIR = str(REPO_ROOT / "klippy")


def _import_extras(name):
    if KLIPPY_DIR not in sys.path:
        sys.path.insert(0, KLIPPY_DIR)
    return importlib.import_module("extras." + name)


def _import_input_shaper():
    """Import extras.input_shaper with klippy.chelper stubbed out (it needs
    the compiled C helper), leaving sys.modules as it was."""
    names = ("klippy", "klippy.chelper", "extras.input_shaper")
    saved = {k: sys.modules.get(k) for k in names}
    klippy_pkg = types.ModuleType("klippy")
    klippy_pkg.chelper = types.ModuleType("klippy.chelper")
    sys.modules["klippy"] = klippy_pkg
    sys.modules["klippy.chelper"] = klippy_pkg.chelper
    sys.modules.pop("extras.input_shaper", None)
    try:
        return _import_extras("input_shaper")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


def _load_sync_module():
    path = REPO_ROOT / "klippy" / "extras" / "tmc4671_sync.py"
    spec = importlib.util.spec_from_file_location(
        "tmc4671_sync_belt_tools_under_test", path
    )
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# ----------------------------------------------------------------------
# shaper_defs: toolhead-side kernels, L1 norm, robust bands
# ----------------------------------------------------------------------


def test_inverse_model_tables_and_l1_norm():
    sd = _import_extras("shaper_defs")
    assert set(sd.INVERSE_MODEL_SMOOTHERS) == set(sd.SMOOTHER_ROBUST_BAND)
    assert set(sd.INVERSE_MODEL_SMOOTHERS) == {
        "smooth_flatness",
        "smooth_flatness_zvd",
        "smooth_flatness_ei",
    }
    registered = {cfg.name for cfg in sd.INPUT_SMOOTHERS}
    assert set(sd.INVERSE_MODEL_SMOOTHERS) <= registered

    # Motor-side kernels carry a belt-stretch pre-lead (negative lobes): the
    # L1 norm is the documented motor acceleration overhead
    expected = {
        "smooth_flatness": (sd.get_flatness_smoother, 1.169),
        "smooth_flatness_zvd": (sd.get_flatness_zvd_smoother, 1.127),
        "smooth_flatness_ei": (sd.get_flatness_ei_smoother, 1.087),
    }
    for name, (func, l1) in expected.items():
        for normalize in (True, False):
            C, t_sm = func(120.0, 0.05, normalize_coeffs=normalize)
            got = sd.get_smoother_l1_norm(C, t_sm, normalized=normalize)
            assert got == pytest.approx(l1, abs=2e-3), (name, normalize)
        # The toolhead-side kernel is non-negative and spans the same window
        nozzle = sd.get_nozzle_smoother(name, 120.0, 0.05)
        assert nozzle is not None
        assert nozzle[1] == pytest.approx(t_sm)
        assert sd.get_smoother_l1_norm(*nozzle) == pytest.approx(1.0, abs=1e-6)

    # Conventional smoothers have no separate toolhead-side kernel
    assert sd.get_nozzle_smoother("smooth_mzv", 120.0, 0.05) is None
    C, t_sm = sd.get_mzv_smoother(120.0)
    assert sd.get_smoother_l1_norm(C, t_sm) == pytest.approx(1.0, abs=1e-6)
    assert sd.get_smoother_l1_norm([], 0.0) == 1.0


def test_axis_smoother_reports_motor_accel_factor():
    ish = _import_input_shaper()
    for name, expected in (("smooth_flatness_zvd", 1.127), ("smooth_mzv", 1.0)):
        params = ish.TypedInputSmootherParams("x", name, None)
        params.smoother_freq = 110.0
        params.damping_ratio = 0.05
        smoother = ish.AxisInputSmoother(params)
        assert smoother.get_motor_accel_factor() == pytest.approx(
            expected, abs=2e-3
        )
    # A disabled smoother (no frequency configured) adds no overhead
    params = ish.TypedInputSmootherParams("x", "smooth_flatness_zvd", None)
    assert ish.AxisInputSmoother(params).get_motor_accel_factor() == 1.0


# ----------------------------------------------------------------------
# shaper_calibrate: frequency-spread sweep, motor-side scoring for all
# ----------------------------------------------------------------------


def _synthetic_calibration(sc, np, f0=100.0, zeta=0.05):
    freqs = np.arange(0.0, 200.0, 0.5)
    r = freqs / f0
    psd = 1.0 / ((1.0 - r**2) ** 2 + (2.0 * zeta * r) ** 2) + 0.02
    data = sc.CalibrationData(
        freqs, psd, psd.copy(), np.zeros_like(psd), np.zeros_like(psd)
    )
    data.set_numpy(np)
    return data


def test_freq_spread_shifts():
    sc = _import_extras("shaper_calibrate")
    assert sc.get_freq_spread_shifts(0.0) == [0.0]
    assert sc.get_freq_spread_shifts(None) == [0.0]
    shifts = sc.get_freq_spread_shifts(0.12)
    assert shifts == pytest.approx([-0.12, -0.06, 0.0, 0.06, 0.12])
    # Conventional results keep their meaning: no overhead, no spread
    res = sc.CalibrationResult("mzv", 100.0, None, 0.0, 0.1, 1.0, 5000.0)
    assert res.motor_accel_factor == 1.0 and res.freq_spread == 0.0


def test_calibrator_scores_inverse_kernels_over_the_frequency_spread():
    np = pytest.importorskip("numpy")
    sc = _import_extras("shaper_calibrate")
    sd = _import_extras("shaper_defs")
    helper = sc.ShaperCalibrate(printer=None)
    names = [
        "smooth_mzv",
        "smooth_flatness",
        "smooth_flatness_zvd",
        "smooth_flatness_ei",
    ]

    def fit(freq_spread):
        _, results = helper.find_best_shaper(
            _synthetic_calibration(sc, np),
            shapers=names,
            scv=5.0,
            freq_spread=freq_spread,
        )
        return {r.name: r for r in results}

    # Default: only the inverse-model kernels are scored over the default
    # belt-frequency spread; conventional smoothers are unchanged
    assert sd.DEFAULT_INVERSE_MODEL_FREQ_SPREAD == 0.05
    res = fit(None)
    assert res["smooth_mzv"].freq_spread == 0.0
    assert res["smooth_mzv"].motor_accel_factor == 1.0
    for name in sd.INVERSE_MODEL_SMOOTHERS:
        assert res[name].freq_spread == pytest.approx(
            sd.DEFAULT_INVERSE_MODEL_FREQ_SPREAD
        )
        assert res[name].motor_accel_factor > 1.05
    # Over a wide spread (the +/-12.3% assumed before) the single zero pair
    # cannot cover it: the calibrator has to retreat to a far lower frequency
    # and a far lower max_accel than the double-zero kernel, which holds near
    # the measured peak
    wide = fit(0.123)
    assert 90.0 < wide["smooth_flatness_zvd"].freq < 125.0
    assert (
        wide["smooth_flatness"].max_accel
        < 0.5 * wide["smooth_flatness_zvd"].max_accel
    )
    # Over the default spread it has to retreat less
    assert res["smooth_flatness"].max_accel > wide["smooth_flatness"].max_accel

    # With no spread the exact single zero fits right at the peak and looks
    # better than smooth_mzv - which is why the spread sweep is the default
    # for these kernels
    exact = fit(0.0)
    assert exact["smooth_flatness"].freq == pytest.approx(100.0, abs=3.0)
    assert exact["smooth_flatness"].max_accel > exact["smooth_mzv"].max_accel

    # max_accel comes from the kernel sent to the motor, as for every other
    # shaper. The toolhead-side kernel is narrower by the belt's 2/omega^2,
    # which every conventional kernel gains as well, so scoring it only for
    # the inverse-model smoothers would favour them.
    zvd = exact["smooth_flatness_zvd"]
    motor_kernel = sd.get_flatness_zvd_smoother(zvd.freq, sd.DEFAULT_DAMPING_RATIO)
    nozzle_kernel = sd.get_nozzle_smoother(
        "smooth_flatness_zvd", zvd.freq, sd.DEFAULT_DAMPING_RATIO
    )
    motor_accel = helper.find_max_accel(
        motor_kernel, 5.0, helper._get_smoother_smoothing
    )
    nozzle_accel = helper.find_max_accel(
        nozzle_kernel, 5.0, helper._get_smoother_smoothing
    )
    assert zvd.max_accel == pytest.approx(motor_accel, rel=1e-6)
    assert nozzle_accel > 1.3 * motor_accel

    # An explicit spread applies to every candidate, so equal-robustness
    # comparisons are possible: it can only lower a conventional result
    spread = fit(0.123)
    assert spread["smooth_mzv"].freq_spread == pytest.approx(0.123)
    assert spread["smooth_mzv"].max_accel <= res["smooth_mzv"].max_accel
    # ... and for the inverse-model kernels the default spread, given
    # explicitly, is the default result
    same = fit(sd.DEFAULT_INVERSE_MODEL_FREQ_SPREAD)
    assert same["smooth_flatness_zvd"].max_accel == pytest.approx(
        res["smooth_flatness_zvd"].max_accel
    )


# ----------------------------------------------------------------------
# tmc4671_sync: torque-feedforward acceleration coverage
# ----------------------------------------------------------------------


def test_ff_accel_coverage_function():
    ts = _load_sync_module()
    # 1500 mA clamp at 13.1 mA/(m/s^2) covers 114.5 m/s^2 of motor accel
    assert ts.calc_ff_accel_coverage_mm_s2(1500.0, 13.1) == pytest.approx(
        114503.8, rel=1e-4
    )
    # Smoother pre-lead and CoreXY diagonals both ask the motor for more
    both = 1.127 * math.sqrt(2.0)
    assert ts.calc_ff_accel_coverage_mm_s2(1500.0, 13.1, both) == pytest.approx(
        114503.8 / both, rel=1e-4
    )
    # A factor below 1 never raises the coverage
    assert ts.calc_ff_accel_coverage_mm_s2(1500.0, 13.1, 0.5) == pytest.approx(
        114503.8, rel=1e-4
    )
    # Torque feedforward off, or fully trimmed away
    assert ts.calc_ff_accel_coverage_mm_s2(1500.0, 0.0) is None
    assert ts.calc_ff_accel_coverage_mm_s2(0.0, 13.1) is None


def _fake_sync(ts, max_accel, smoother_factor, kin_module):
    class FakeSmoother:
        def get_motor_accel_factor(self):
            return smoother_factor

    class FakeShaperNoFactor:
        pass

    kin_cls = type("Kin", (), {})
    kin_cls.__module__ = kin_module
    toolhead = types.SimpleNamespace(
        max_accel=max_accel, get_kinematics=lambda: kin_cls()
    )
    input_shaper = types.SimpleNamespace(
        get_shapers=lambda: [FakeShaperNoFactor(), FakeSmoother()]
    )
    objects = {"toolhead": toolhead, "input_shaper": input_shaper}
    sync = object.__new__(ts.TMC4671Sync)
    sync.printer = types.SimpleNamespace(
        lookup_object=lambda name, default=None: objects.get(name, default)
    )
    sync.name = "loop_a"
    sync.ff_accel_ma_per_m_s2 = 13.1
    sync.ff_accel_gain_q16 = 1234
    sync.ff_max_torque_lsb = 1179
    sync.equalizer_current_scale_ma_lsb = 1.272
    return sync


def test_ff_accel_coverage_warning():
    ts = _load_sync_module()
    clamp_ma = 1179 * 1.272
    base = 1000.0 * clamp_ma / 13.1

    # CoreXY + inverse-model smoother: coverage shrinks by 1.127 * sqrt(2)
    sync = _fake_sync(ts, 100000.0, 1.127, "kinematics.corexy")
    coverage, smoother, kin = sync._ff_accel_coverage()
    assert smoother == pytest.approx(1.127)
    assert kin == pytest.approx(math.sqrt(2.0))
    assert coverage == pytest.approx(base / (1.127 * math.sqrt(2.0)))
    msg = sync._ff_accel_coverage_msg()
    assert msg is not None
    assert "saturates above %.0f mm/s^2" % (coverage,) in msg
    assert "max_accel is 100000" in msg
    assert "%.0f mm/s^2" % (coverage,) in sync._ff_accel_coverage_text()

    # max_accel within coverage: no warning
    sync = _fake_sync(ts, 40000.0, 1.127, "kinematics.corexy")
    assert sync._ff_accel_coverage_msg() is None

    # Cartesian + conventional smoother: no extra factors
    sync = _fake_sync(ts, 100000.0, 1.0, "kinematics.cartesian")
    coverage, smoother, kin = sync._ff_accel_coverage()
    assert (smoother, kin) == (1.0, 1.0)
    assert coverage == pytest.approx(base)
    assert sync._ff_accel_coverage_msg() is None

    # Torque feedforward trimmed to zero by the burst headroom: nothing to say
    sync = _fake_sync(ts, 100000.0, 1.127, "kinematics.corexy")
    sync.ff_accel_gain_q16 = 0
    assert sync._ff_accel_coverage()[0] is None
    assert sync._ff_accel_coverage_msg() is None
    assert "off" in sync._ff_accel_coverage_text()

    # No input_shaper / toolhead objects at all
    sync = _fake_sync(ts, 100000.0, 1.127, "kinematics.corexy")
    sync.printer = types.SimpleNamespace(
        lookup_object=lambda name, default=None: default
    )
    coverage, smoother, kin = sync._ff_accel_coverage()
    assert (smoother, kin) == (1.0, 1.0)
    assert sync._ff_accel_coverage_msg() is None


# ----------------------------------------------------------------------
# belt_frequency_check: peak detection, drift verdicts, command flow
# ----------------------------------------------------------------------


def _lorentzian(f0, zeta, step=1.5625, f_max=200.0):
    freqs, psd = [], []
    f = 0.0
    while f <= f_max:
        r = f / f0
        freqs.append(f)
        psd.append(1.0 / ((1.0 - r * r) ** 2 + (2.0 * zeta * r) ** 2))
        f += step
    return freqs, psd


def test_peak_interpolation_and_drift_verdicts():
    bfc = _import_extras("belt_frequency_check")

    # A lightly damped peak is resolved to well under one 1.56 Hz bin
    for f0 in (80.0, 97.3, 110.9, 128.4):
        freqs, psd = _lorentzian(f0, 0.05)
        peak = bfc.interpolate_peak(freqs, psd, 0.75 * f0, 1.25 * f0)
        assert peak == pytest.approx(f0, abs=0.5), f0

    # The resonance is outside the sweep: the maximum sits on a band edge
    freqs, psd = _lorentzian(150.0, 0.05)
    assert bfc.interpolate_peak(freqs, psd, 75.0, 125.0) is None
    # Too few bins inside the band
    assert bfc.interpolate_peak(freqs, psd, 100.0, 101.0) is None

    # The robust band first has to cover the spread across the bed
    assert bfc.calc_allowed_drift(0.20, 0.123, 0.02) == pytest.approx(0.077)
    assert bfc.calc_allowed_drift(0.123, 0.123, 0.02) == pytest.approx(0.02)
    assert bfc.calc_allowed_drift(0.05, 0.123, 0.02) == pytest.approx(0.02)

    drift, verdict = bfc.judge_drift(101.0, 100.0, 0.077, 0.5)
    assert drift == pytest.approx(0.01) and verdict == "ok"
    drift, verdict = bfc.judge_drift(95.0, 100.0, 0.077, 0.5)
    assert drift == pytest.approx(-0.05) and verdict == "warn"
    drift, verdict = bfc.judge_drift(90.0, 100.0, 0.077, 0.5)
    assert drift == pytest.approx(-0.10) and verdict == "fail"


class _FakeGcmdError(Exception):
    pass


class _FakeGcmd:
    error = _FakeGcmdError

    def __init__(self, **params):
        self.params = {k.upper(): v for k, v in params.items()}
        self.messages = []

    def get(self, name, default=None):
        return self.params.get(name, default)

    def get_int(self, name, default=None, minval=None, maxval=None):
        return int(self.params.get(name, default))

    def get_float(self, name, default=None, above=None):
        val = self.params.get(name, default)
        return None if val is None else float(val)

    def respond_info(self, msg):
        self.messages.append(msg)


def _fake_check(bfc, shaper_type, shaper_freq, peaks, spread=0.0):
    class FakeShaper:
        params = types.SimpleNamespace(
            get_status=lambda: {
                "shaper_type": shaper_type,
                "smoother_freq": "%.3f" % (shaper_freq,),
            }
        )

        def get_axis(self):
            return "x"

        def get_type(self):
            return shaper_type

    saved = {}
    configfile = types.SimpleNamespace(
        set=lambda section, option, value: saved.__setitem__(
            (section, option), value
        )
    )
    objects = {
        "input_shaper": types.SimpleNamespace(get_shapers=lambda: [FakeShaper()]),
        "configfile": configfile,
    }
    check = object.__new__(bfc.BeltFrequencyCheck)
    check.printer = types.SimpleNamespace(
        lookup_object=lambda name, default=None: objects.get(name, default)
    )
    check.name = "belt_frequency_check"
    check.reference = {"x": None, "y": None}
    check.allowed_drift_cfg = {"x": None, "y": None}
    check.bed_frequency_spread = spread
    check.min_allowed_drift = 0.02
    check.warn_fraction = 0.5
    check.sweep_span = 0.25
    check.on_fail = "error"
    check.last_result = {"x": None, "y": None}
    sweeps = []
    peaks = list(peaks)

    def measure(gcmd, axis, f_lo, f_hi):
        sweeps.append((axis.get_name(), f_lo, f_hi))
        return peaks.pop(0)

    check._measure_peak = measure
    return check, saved, sweeps


def test_belt_frequency_check_command_flow():
    bfc = _import_extras("belt_frequency_check")

    # No reference yet: the check refuses and says how to create one
    check, saved, sweeps = _fake_check(bfc, "smooth_flatness_ei", 110.0, [])
    with pytest.raises(_FakeGcmdError, match="SAVE=1"):
        check.cmd_BELT_FREQUENCY_CHECK(_FakeGcmd(axis="X"))
    assert not sweeps

    # SAVE=1 searches a wide band around the shaper frequency and stores
    # the measured (coupled) peak as the reference
    check, saved, sweeps = _fake_check(
        bfc, "smooth_flatness_ei", 110.0, [97.4, 96.0, 104.0, 88.0, None],
        spread=0.123,
    )
    gcmd = _FakeGcmd(axis="X", save=1)
    check.cmd_BELT_FREQUENCY_CHECK(gcmd)
    assert sweeps[-1] == ("x", pytest.approx(66.0), pytest.approx(154.0))
    assert check.reference["x"] == pytest.approx(97.4)
    assert saved[("belt_frequency_check", "reference_freq_x")] == "97.4"
    assert any("SAVE_CONFIG" in m for m in gcmd.messages)

    # Later checks sweep +/-25% around the reference. smooth_flatness_ei
    # absorbs +/-20%; a +/-12.3% bed spread leaves +/-7.7% for drift.
    gcmd = _FakeGcmd(axis="X")
    check.cmd_BELT_FREQUENCY_CHECK(gcmd)  # 96.0 Hz: -1.4%
    assert sweeps[-1] == (
        "x", pytest.approx(97.4 * 0.75), pytest.approx(97.4 * 1.25)
    )
    status = check.get_status(0.0)
    assert status["x"]["verdict"] == "ok"
    assert status["x"]["allowed_drift"] == pytest.approx(0.077)
    assert status["reference_freq_x"] == pytest.approx(97.4)

    gcmd = _FakeGcmd(axis="X")
    check.cmd_BELT_FREQUENCY_CHECK(gcmd)  # 104.0 Hz: +6.8% -> warn
    assert check.get_status(0.0)["x"]["verdict"] == "warn"
    assert "WARN" in gcmd.messages[-1]

    # 88.0 Hz: -9.7% is outside the band and aborts the print start
    with pytest.raises(_FakeGcmdError, match="outside what the input shaper"):
        check.cmd_BELT_FREQUENCY_CHECK(_FakeGcmd(axis="X"))
    assert check.get_status(0.0)["x"]["verdict"] == "fail"

    # No peak inside the sweep is a failure too, but ON_FAIL=WARN only reports
    gcmd = _FakeGcmd(axis="X", on_fail="warn")
    check.cmd_BELT_FREQUENCY_CHECK(gcmd)
    assert check.get_status(0.0)["x"]["verdict"] == "fail"
    assert any("no resonance peak" in m for m in gcmd.messages)

    # A user-set allowed drift overrides the kernel table
    check, saved, sweeps = _fake_check(bfc, "smooth_mzv", 100.0, [103.0])
    check.reference["x"] = 100.0
    check.allowed_drift_cfg["x"] = 0.02
    with pytest.raises(_FakeGcmdError):
        check.cmd_BELT_FREQUENCY_CHECK(_FakeGcmd(axis="X"))

    with pytest.raises(_FakeGcmdError, match="Unsupported axis"):
        check.cmd_BELT_FREQUENCY_CHECK(_FakeGcmd(axis="Z"))
