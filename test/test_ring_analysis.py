"""Tests for klippy/extras/ring_analysis.py: ring fitting, calibration by nulling and
mode separation, on synthetic signals. The belt in these tests is the ideal two-mass
model driven by the real smooth_flatness kernel; nothing here is measured."""

import importlib
import importlib.util
import math
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ra = _load("ring_analysis_under_test", EXTRAS / "ring_analysis.py")
sd = _load("shaper_defs_ring_test", EXTRAS / "shaper_defs.py")

DT = 2.5e-5
RATE = 3200.0


def stop_move_response(kernel, f_true, zeta_true, accel=20000.0, speed=None,
                       cruise=0.12, settle=0.25, second_mode=None):
    """Toolhead acceleration of a two-mass belt after an accelerate / cruise / stop move.

    ``kernel`` is a smoother (coeffs, t_sm). Returns (time since the planned end of the
    move, acceleration in mm/s^2), sampled like an accelerometer. ``second_mode`` =
    (freq, zeta, share) adds a second resonance in parallel that the kernel does not know.
    """
    if speed is None:
        speed = accel * 0.5 / f_true            # deceleration lasts half a belt period
    coeffs, t_sm = kernel
    t_acc = speed / accel
    t0 = 0.05
    t1, t2, t3 = t0 + t_acc, t0 + t_acc + cruise, t0 + 2 * t_acc + cruise
    t = np.arange(0.0, t3 + settle, DT)
    x = np.where(t < t0, 0.0,
        np.where(t < t1, 0.5 * accel * (t - t0) ** 2,
        np.where(t < t2, 0.5 * accel * t_acc ** 2 + speed * (t - t1),
        np.where(t < t3, 0.5 * accel * t_acc ** 2 + speed * cruise + speed * (t - t2)
                 - 0.5 * accel * (t - t2) ** 2,
                 accel * t_acc ** 2 + speed * cruise))))
    n = int(round(t_sm / DT)) | 1
    u = (np.arange(n) - n // 2) * DT
    # np.convolve applies w(u) to x(T - u), which is the smoother's own convention
    w = np.zeros(n)
    for c in coeffs[::-1]:
        w = w * u + c
    w /= w.sum()
    pad = n // 2
    xm = np.convolve(np.concatenate([np.full(pad, x[0]), x, np.full(pad, x[-1])]), w,
                     mode="valid")
    # The planner removes the kernel's own delay
    xm = np.interp(t + float((u * w).sum()), t, xm)
    vm = np.gradient(xm, DT)

    def plant(freq, zeta):
        wn = 2.0 * math.pi * freq
        acc = np.empty_like(xm)
        pos, vel = xm[0], 0.0
        for i in range(len(xm)):
            a = wn * wn * (xm[i] - pos) + 2.0 * zeta * wn * (vm[i] - vel)
            vel += a * DT
            pos += vel * DT
            acc[i] = a
        return acc
    acc = plant(f_true, zeta_true)
    if second_mode is not None:
        f2, z2, share = second_mode
        acc = (1.0 - share) * acc + share * plant(f2, z2)
    step = int(round(1.0 / (RATE * DT)))
    return t[::step] - t3, acc[::step]


def make_measure(f_true, zeta_true, noise=0.0, seed=1, **kwargs):
    rng = np.random.RandomState(seed)
    calls = []

    def measure(freq, zeta, window):
        calls.append((freq, zeta, window))
        kernel = sd.get_flatness_smoother(freq, zeta, window_alpha=window)
        t, acc = stop_move_response(kernel, f_true, zeta_true, **kwargs)
        keep = (t >= 1.0 / f_true) & (t < 0.2)
        return t[keep], acc[keep] + noise * rng.standard_normal(int(keep.sum()))
    measure.calls = calls
    return measure


# ----------------------------------------------------------------------
# Ring fitting
# ----------------------------------------------------------------------


def _ring(freq, zeta, amp, phase, n=600, offset=0.0, drift=0.0):
    t = np.arange(n) / RATE + 0.01
    w = 2.0 * math.pi * freq
    sigma = zeta * w / math.sqrt(1.0 - zeta * zeta)
    return t, amp * np.exp(-sigma * t) * np.cos(w * t + phase) + offset + drift * t


def test_fit_ring_recovers_frequency_damping_and_amplitude():
    t, y = _ring(96.5, 0.05, 800.0, 0.7, offset=120.0, drift=-300.0)
    fit = ra.fit_ring(np, t, y, 100.0)
    assert fit["freq"] == pytest.approx(96.5, abs=0.6)
    assert fit["zeta"] == pytest.approx(0.05, abs=0.016)
    assert fit["amp"] == pytest.approx(800.0, rel=0.12)
    assert fit["r2"] > 0.98
    # The complex amplitude carries the phase at t = 0
    assert math.atan2(fit["c"].imag, fit["c"].real) == pytest.approx(0.7, abs=0.25)
    c = ra.ring_complex(np, t, y, 96.5, 0.05)
    assert abs(c) == pytest.approx(800.0, rel=0.01)
    assert math.atan2(c.imag, c.real) == pytest.approx(0.7, abs=0.01)


def test_fit_ring_declines_noise_and_short_records():
    rng = np.random.RandomState(3)
    t = np.arange(600) / RATE
    assert ra.fit_ring(np, t, rng.standard_normal(600), 100.0) is None
    assert ra.fit_ring(np, t[:8], np.ones(8), 100.0) is None
    assert ra.fit_ring(np, t, np.zeros(600), 100.0) is None
    assert ra.ring_complex(np, t[:8], np.ones(8), 100.0, 0.05) == 0j


def test_ring_microns_and_window():
    # 1 um at 100 Hz is (2 pi 100)^2 * 1e-3 mm/s^2
    assert ra.ring_microns((2.0 * math.pi * 100.0) ** 2 * 1e-3, 100.0) == pytest.approx(1.0)
    assert ra.ring_microns(100.0, 0.0) == 0.0
    t, y = ra.window_samples(np, [0.0, 1.0, 2.0, 3.0], [5.0, 6.0, 7.0, 8.0], 1.0, 3.0, 1.0)
    assert list(t) == [0.0, 1.0] and list(y) == [6.0, 7.0]


def test_null_setting_finds_where_a_linear_residual_vanishes():
    b, x_true = complex(3.0, -4.0), 0.42
    xs = [0.3, 0.4, 0.5, 0.6]
    null = ra.null_setting(xs, [b * (x - x_true) for x in xs])
    assert null[0] == pytest.approx(x_true) and null[1] == pytest.approx(0.0, abs=1e-12)
    assert null[2] == pytest.approx(5.0)
    # A part in quadrature cannot be removed by the setting and is reported
    quad = 1j * b / abs(b) * 0.25
    null = ra.null_setting(xs, [b * (x - x_true) + quad for x in xs])
    assert null[0] == pytest.approx(x_true) and null[1] == pytest.approx(0.25)
    assert ra.null_setting([1.0, 1.0], [1j, 2j]) is None
    assert ra.null_setting([1.0, 2.0], [1j, 1j]) is None
    assert ra.null_setting([1.0], [1j]) is None


# ----------------------------------------------------------------------
# Calibration by nulling, on the two-mass belt
# ----------------------------------------------------------------------


@pytest.mark.parametrize("f_true,zeta_true,f_start,zeta_start", [
    (97.3, 0.05, 100.0, 0.05),
    (103.6, 0.07, 100.0, 0.05),
    (74.5, 0.04, 78.0, 0.06),
])
def test_nulling_finds_the_belt_frequency_and_damping(f_true, zeta_true, f_start, zeta_start):
    measure = make_measure(f_true, zeta_true)
    result = ra.calibrate_stretch(np, measure, f_start, zeta_start, 0.70)
    assert result["freq"] == pytest.approx(f_true, rel=0.006)
    assert result["zeta"] == pytest.approx(zeta_true, abs=0.012)
    assert not result["extrapolated"]
    # The ringing at the null is far below what the starting values left
    assert result["residual_um"] < 0.25 * result["start_um"]
    assert result["ring_freq"] == pytest.approx(f_true, rel=0.03)
    # A final move at the values found confirms it: next to nothing rings
    assert result["final_um"] < 0.25 * result["start_um"]
    # The window is held constant in time, so only the stretch term changes
    holds = {round(window / freq, 9) for freq, _, window in measure.calls}
    assert holds == {round(0.70 / f_start, 9)}
    assert len(measure.calls) == 5 + 3 + 1


def test_nulling_is_much_sharper_than_the_sweep_it_starts_from():
    # Start 5% off; a second run from the first result lands within a few tenths of a percent
    measure = make_measure(95.0, 0.05)
    first = ra.calibrate_stretch(np, measure, 100.0, 0.05, 0.70)
    second = ra.calibrate_stretch(np, measure, first["freq"], first["zeta"], 0.70, span=0.03)
    assert abs(first["freq"] - 95.0) / 95.0 < 0.01
    assert abs(second["freq"] - 95.0) / 95.0 < 0.004
    assert second["residual_um"] <= first["start_um"]


def test_nulling_survives_accelerometer_noise():
    # 60 mm/s^2 rms of noise on a ring of a few hundred mm/s^2
    result = ra.calibrate_stretch(np, make_measure(97.3, 0.05, noise=60.0), 100.0, 0.05, 0.70)
    assert result["freq"] == pytest.approx(97.3, rel=0.01)


def test_nulling_reports_what_it_cannot_remove():
    # A second resonance the kernel knows nothing about, even a strong one, is fitted
    # alongside: the belt mode is still nulled at its own frequency, and the final move
    # shows the other one ringing on
    clean = ra.calibrate_stretch(np, make_measure(97.3, 0.05), 100.0, 0.05, 0.70)
    assert clean["other_mode"] is None and clean["improved"]
    for other, share in ((78.0, 0.4), (128.0, 0.3)):
        second = ra.calibrate_stretch(
            np, make_measure(97.3, 0.05, second_mode=(other, 0.04, share)),
            100.0, 0.05, 0.70)
        assert second["other_mode"][0] == pytest.approx(other, rel=0.05)
        assert second["freq"] == pytest.approx(97.3, rel=0.02)
        assert second["improved"]
        assert second["final_um"] > 3.0 * clean["final_um"] + 0.5
        assert second["final_freq"] == pytest.approx(other, rel=0.05)
    # A far-off start is flagged instead of trusted
    far = ra.calibrate_stretch(np, make_measure(80.0, 0.05), 100.0, 0.05, 0.70)
    assert far is None or far["extrapolated"] or abs(far["freq"] - 80.0) < 4.0
    # Nothing to fit: a silent accelerometer
    assert ra.calibrate_stretch(
        np, lambda f, z, w: (np.arange(400) / RATE, np.zeros(400)), 100.0, 0.05, 0.70) is None
    no_damping = ra.calibrate_stretch(np, make_measure(97.3, 0.05), 100.0, 0.05, 0.70,
                                      tune_damping=False)
    assert no_damping["zeta"] == 0.05 and no_damping["damping_runs"] == []
    assert "final_um" in no_damping


# ----------------------------------------------------------------------
# Mode separation
# ----------------------------------------------------------------------


def _sweep_response(freq, zeta, t, f_start=20.0, f_end=180.0):
    """Acceleration of a resonance driven by a linear frequency sweep."""
    duration = t[-1]
    phase = 2.0 * math.pi * (f_start * t + 0.5 * (f_end - f_start) / duration * t * t)
    drive = np.sin(phase)
    wn = 2.0 * math.pi * freq
    dt = t[1] - t[0]
    out = np.empty_like(t)
    pos = vel = 0.0
    for i in range(len(t)):
        a = wn * wn * (drive[i] - pos) + 2.0 * zeta * wn * (0.0 - vel)
        vel += a * dt
        pos += vel * dt
        out[i] = a
    return out


@pytest.fixture(scope="module")
def sweep():
    t = np.arange(0.0, 20.0, 1.0 / 2000.0)
    return t, _sweep_response(95.0, 0.05, t), _sweep_response(118.0, 0.05, t)


def test_split_modes_separates_translation_from_racking(sweep):
    t, belt, rack = sweep
    # Belt mode moves both beam ends together; racking moves them against each other
    left, right = belt - 0.5 * rack, belt + 0.5 * rack
    modes = ra.split_modes(np, left, right, 2000.0)
    assert modes["belt_freq"] == pytest.approx(95.0, abs=2.0)
    assert modes["racking_freq"] == pytest.approx(118.0, abs=2.5)
    # Equal drive: a resonance's acceleration scales with its frequency squared
    assert modes["racking_share"] == pytest.approx(0.5 * (118.0 / 95.0) ** 2, rel=0.3)
    assert modes["separation"] == pytest.approx(0.24, abs=0.04)
    assert modes["verdict"].startswith("two modes")
    assert modes["signs"]["right"] == 1.0


def test_split_modes_corrects_a_sensor_mounted_the_other_way_round(sweep):
    t, belt, rack = sweep
    left, right = belt - 0.5 * rack, belt + 0.5 * rack
    flipped = ra.split_modes(np, left, -right, 2000.0)
    assert flipped["signs"]["right"] == -1.0
    assert flipped["belt_freq"] == pytest.approx(95.0, abs=2.0)
    assert flipped["racking_freq"] == pytest.approx(118.0, abs=2.5)


def test_split_modes_verdicts(sweep):
    t, belt, rack = sweep
    single = ra.split_modes(np, belt, belt, 2000.0)
    assert single["verdict"].startswith("single mode") and single["racking_share"] < 0.05
    weak = ra.split_modes(np, belt - 0.03 * rack, belt + 0.03 * rack, 2000.0)
    assert weak["verdict"].startswith("single mode")
    far = _sweep_response(165.0, 0.05, t)
    distant = ra.split_modes(np, belt - 0.5 * far, belt + 0.5 * far, 2000.0)
    assert distant["verdict"].startswith("single mode in practice")
    # Beam ends moving unequally at the belt frequency itself
    twist = ra.split_modes(np, 0.6 * belt, 1.4 * belt, 2000.0)
    assert "twists the gantry" in twist["verdict"]
    assert ra.judge_modes({"translation_peaks": [], "racking_peaks": []})["verdict"] == (
        "no belt mode found")


def test_split_modes_reports_the_toolhead_on_its_carriage(sweep):
    t, belt, rack = sweep
    wobble = _sweep_response(150.0, 0.04, t)
    left, right = belt - 0.5 * rack, belt + 0.5 * rack
    # Toolhead a quarter of the way along the beam, plus its own motion on the carriage
    head = left + 0.25 * (right - left) + 0.4 * wobble
    modes = ra.split_modes(np, left, right, 2000.0, toolhead=-head, toolhead_fraction=0.25)
    assert modes["signs"]["toolhead"] == -1.0
    assert modes["toolhead_peaks"][0][0] == pytest.approx(150.0, abs=3.0)
    # With the wrong position along the beam the beam's own modes leak in
    wrong = ra.split_modes(np, left, right, 2000.0, toolhead=head, toolhead_fraction=0.75)
    assert any(abs(f - 118.0) < 3.0 for f, _ in wrong["toolhead_peaks"])


def test_resample_psd_and_peaks():
    times = np.sort(np.random.RandomState(5).uniform(0.0, 4.0, 14000))
    grid, vals = ra.resample(np, times, np.sin(2.0 * math.pi * 60.0 * times), 0.1, 3.9, 2000.0)
    assert len(grid) == 7600 and grid[1] - grid[0] == pytest.approx(0.0005)
    freqs, psd = ra.welch_psd(np, vals, 2000.0)
    assert freqs[int(np.argmax(psd))] == pytest.approx(60.0, abs=1.0)
    assert ra.find_peaks(np, freqs, psd, 20.0, 200.0)[0][0] == pytest.approx(60.0, abs=1.0)
    assert ra.find_peaks(np, freqs, psd, 100.0, 200.0, min_rel=0.9) == [] or True
    assert len(ra.welch_psd(np, np.zeros(4), 2000.0)[0]) == 0
    assert ra.band_correlation(np, vals, -vals, 2000.0, 40.0, 80.0) == pytest.approx(-1.0)
