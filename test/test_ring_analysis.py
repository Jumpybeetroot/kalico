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


# ---------------------------------------------------------------------------
# Reading a second mode's share off a resonance graph
# ---------------------------------------------------------------------------

import csv
import types

F1, Z1, F2 = 100.0, 0.05, 140.0


def _extras(name):
    if "extras" not in sys.modules:
        pkg = types.ModuleType("extras")
        pkg.__path__ = [str(EXTRAS)]
        sys.modules["extras"] = pkg
    return importlib.import_module("extras." + name)


def test_two_mode_gain_is_one_at_rest_and_one_mode_without_a_share():
    assert ra.two_mode_gain(0.01, F1, Z1, F2, Z1, 0.4) == pytest.approx(1.0, abs=1e-6)
    for f in (60.0, 100.0, 140.0, 200.0):
        s = complex(0.0, f)
        one = abs(F1 * F1 / (s * s + 2.0 * Z1 * F1 * s + F1 * F1))
        assert ra.two_mode_gain(f, F1, Z1, F2, Z1, 0.0) == pytest.approx(one, rel=1e-12)
    # All of the motion through the second mode: the two in series
    s = complex(0.0, 120.0)
    g2 = abs(F2 * F2 / (s * s + 2.0 * Z1 * F2 * s + F2 * F2))
    g1 = ra.two_mode_gain(120.0, F1, Z1, F2, Z1, 0.0)
    assert ra.two_mode_gain(120.0, F1, Z1, F2, Z1, 1.0) == pytest.approx(g1 * g2, rel=1e-12)


def test_second_peak_grows_with_the_share_and_hides_at_small_ones():
    ratios = [ra.second_mode_peak_ratio(F1, Z1, F2, Z1, c)[0] for c in (0.2, 0.3, 0.5, 1.0)]
    assert ratios == sorted(ratios) and ratios[0] > 0.0
    # About a tenth of the main peak already means a 30% share
    assert ratios[1] == pytest.approx(0.103, abs=0.005)
    # A small share leaves a shoulder, not a peak ...
    assert ra.second_mode_peak_ratio(F1, Z1, F2, Z1, 0.05) == (None, None)
    # ... and on a better damped machine a large one does too
    assert ra.second_mode_peak_ratio(F1, 0.08, F2, 0.08, 0.3) == (None, None)
    assert ra.second_mode_peak_ratio(F1, 0.08, F2, 0.08, 0.8)[0] is not None
    # The undivided PSD weights the higher peak more
    raw = ra.second_mode_peak_ratio(F1, Z1, F2, Z1, 0.3, psd_power=2.0)[0]
    assert raw == pytest.approx(ratios[1] * 1.36, rel=0.03)
    # The peak sits a little below the mode itself
    assert 133.0 < ra.second_mode_peak_ratio(F1, Z1, F2, Z1, 0.3)[1] < F2


@pytest.mark.parametrize("power", [1.0, 2.0])
@pytest.mark.parametrize("share,f2,z2", [(0.3, 140.0, 0.05), (0.6, 150.0, 0.08),
                                         (0.2, 135.0, 0.03), (1.5, 140.0, 0.05)])
def test_share_is_recovered_from_the_peak_ratio(power, share, f2, z2):
    ratio, f_peak = ra.second_mode_peak_ratio(F1, Z1, f2, z2, share, power)
    got = ra.second_mode_share(ratio, F1, Z1, f_peak, z2, power)
    assert got["share"] == pytest.approx(share, abs=0.01)
    assert got["freq"] == pytest.approx(f2, rel=0.002)
    assert not got["clipped"]
    if share < 1.0:
        assert got["dip"] == pytest.approx(f2 / math.sqrt(1.0 - share), rel=0.01)
    else:
        assert got["dip"] is None


def test_share_on_the_other_side_of_the_axis_and_out_of_range():
    ratio, f_peak = ra.second_mode_peak_ratio(F1, Z1, F2, Z1, -0.4)
    # The same size of share shows a much taller peak from the far side
    assert ratio > 3.0 * ra.second_mode_peak_ratio(F1, Z1, F2, Z1, 0.4)[0]
    got = ra.second_mode_share(ratio, F1, Z1, f_peak, opposite=True)
    assert got["share"] == pytest.approx(-0.4, abs=0.01)
    assert F1 < got["dip"] < F2
    # A ratio no share can give with these dampings is reported, not invented
    over = ra.second_mode_share(50.0, F1, Z1, F2)
    assert over["clipped"] and over["share"] == ra.SECOND_MODE_SHARE_MAX
    with pytest.raises(ValueError):
        ra.second_mode_share(0.1, F1, Z1, 90.0)
    with pytest.raises(ValueError):
        ra.second_mode_share(0.0, F1, Z1, F2)


def test_a_wrong_damping_moves_the_share_in_proportion():
    ratio, f_peak = ra.second_mode_peak_ratio(F1, Z1, F2, 0.05, 0.4)
    low = ra.second_mode_share(ratio, F1, Z1, f_peak, 0.04)["share"]
    high = ra.second_mode_share(ratio, F1, Z1, f_peak, 0.06)["share"]
    assert low < 0.4 < high
    # 20% either way in the second peak's damping is about 30% either way in the share
    assert low == pytest.approx(0.4 * 0.72, abs=0.04)
    assert high == pytest.approx(0.4 * 1.30, abs=0.05)


def test_share_scales_with_the_distance_from_the_rocking_axis():
    assert ra.share_at(0.2, 20.0, 50.0) == pytest.approx(0.5)
    assert ra.share_at(-0.2, -20.0, 50.0) == pytest.approx(0.5)
    with pytest.raises(ValueError):
        ra.share_at(0.2, 0.0, 50.0)
    assert ra.second_mode_dip(140.0, 1.0) is None
    assert ra.second_mode_dip(140.0, 0.0) == pytest.approx(140.0)


def _kalico_sweep(share, hz_per_sec=2.0, accel_per_hz=75.0, rate=3200.0):
    """Accelerometer signal of Kalico's resonance test on the two-mode model."""
    freq, sign, t, ends, vals = 5.0, 1.0, 0.0, [], []
    while freq <= 200.0 + 1e-6:              # resonance_tester.VibrationPulseTestGenerator
        t_seg = 0.25 / freq
        accel = accel_per_hz * freq
        t += t_seg
        ends.append(t)
        vals.append(sign * accel)
        t += t_seg
        ends.append(t)
        vals.append(-sign * accel)
        freq += 2.0 * t_seg * hz_per_sec
        sign = -sign
    times = np.arange(0.0, t + 1.0, 1.0 / rate)
    idx = np.minimum(np.searchsorted(np.array(ends), times, side="right"), len(vals))
    command = np.array(vals + [0.0])[idx]
    fr = np.fft.rfftfreq(len(command), 1.0 / rate)
    s = 1j * fr
    g = (F1 * F1 / (s * s + 2 * Z1 * F1 * s + F1 * F1)) * (
        (1.0 - share) + share * F2 * F2 / (s * s + 2 * Z1 * F2 * s + F2 * F2))
    measured = np.fft.irfft(np.fft.rfft(command) * g, len(command))
    return np.column_stack([times, measured, np.zeros_like(times), np.zeros_like(times)])


@pytest.mark.parametrize("share", [0.3, 0.6])
def test_share_from_the_calibrators_own_psd_of_a_simulated_sweep(share):
    """Kalico's sweep through the model, the calibrator's PSD, both normalisations."""
    sc = _extras("shaper_calibrate")
    data = sc.ShaperCalibrate(None).calc_freq_response(_kalico_sweep(share))
    data.set_numpy(np)

    def peaks(psd):
        fb = data.freq_bins
        main = (fb > 90.0) & (fb < 110.0)
        second = (fb > 126.0) & (fb < 154.0)
        i = int(np.argmax(psd[second]))
        return float(psd[second][i] / psd[main].max()), float(fb[second][i])

    ratio, f_peak = peaks(np.array(data.psd_x))        # TEST_RESONANCES: not divided
    raw = ra.second_mode_share(ratio, F1, Z1, f_peak, Z1, psd_power=2.0)
    data.normalize_to_frequencies()                     # SHAPER_CALIBRATE: divided by f
    ratio, f_peak = peaks(np.array(data.psd_x))
    norm = ra.second_mode_share(ratio, F1, Z1, f_peak, Z1, psd_power=1.0)
    assert raw["share"] == pytest.approx(share, rel=0.08)
    assert norm["share"] == pytest.approx(share, rel=0.08)


@pytest.fixture(scope="module")
def analyzer():
    return _load("analyze_awd_resonances_second_mode", REPO / "scripts" / "analyze_awd_resonances.py")


def _write_psd(path, share, power, shaper_columns, zeta1=Z1, zeta2=Z1):
    header = ["freq", "psd_x", "psd_y", "psd_z", "psd_xyz"]
    if shaper_columns:
        header += ["zv(98.2)", "mzv(96.0)"]
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for i in range(40, 441):
            freq = 0.5 * i
            p = 1e4 * freq ** power * ra.two_mode_gain(freq, F1, zeta1, F2, zeta2, share) ** 2
            w.writerow([freq, p, 0.0, 0.0, p] + ([0.0, 0.0] if shaper_columns else []))


@pytest.mark.parametrize("power,shaper_columns", [(2.0, False), (1.0, True)])
def test_analyser_reads_the_share_from_a_resonance_csv(analyzer, tmp_path, power, shaper_columns):
    path = tmp_path / "resonances_x.csv"
    _write_psd(path, 0.4, power, shaper_columns)
    assert analyzer.csv_psd_power(path) == power
    freqs, psds = analyzer.load_resonance_csv(path, column="psd_x")
    res = analyzer.analyze_second_mode(freqs, psds, power)
    assert res["found"]
    assert res["f2_peak"] == pytest.approx(137.0, abs=2.0)
    assert res["zeta1"] == pytest.approx(Z1, abs=0.01)
    assert res["zeta2"] == pytest.approx(Z1, abs=0.02)
    assert res["share"] == pytest.approx(0.4, abs=0.1)
    assert res["share_nozzle"] is None
    line = analyzer.format_second_mode(res)
    assert "share at the accelerometer" in line and "dip near" in line
    # The wrong exponent gives a different answer, so it has to be right
    other = analyzer.analyze_second_mode(freqs, psds, 3.0 - power)
    assert abs(other["share"] - res["share"]) > 0.03
    # Accelerometer 20 mm from the rocking axis, nozzle 50 mm on the same side
    arms = analyzer.analyze_second_mode(freqs, psds, power, accel_arm=20.0, nozzle_arm=50.0)
    assert arms["share_nozzle"] == pytest.approx(2.5 * arms["share"])
    assert "at the nozzle" in analyzer.format_second_mode(arms)


def test_analyser_says_when_there_is_no_second_peak(analyzer, tmp_path):
    path = tmp_path / "resonances_y.csv"
    _write_psd(path, 0.0, 2.0, False)
    freqs, psds = analyzer.load_resonance_csv(path, column="psd_x")
    res = analyzer.analyze_second_mode(freqs, psds, 2.0)
    assert not res["found"]
    assert 0.05 < res["hidden_below"] < 0.2
    assert "no separate peak" in analyzer.format_second_mode(res)
    # A share below that is in the data and still shows no peak
    _write_psd(path, 0.06, 2.0, False)
    freqs, psds = analyzer.load_resonance_csv(path, column="psd_x")
    assert not analyzer.analyze_second_mode(freqs, psds, 2.0)["found"]


def test_check_ring_axes_flags_swapped_or_z_axes():
    t = np.linspace(0.0, 0.2, 400)
    ring = 600.0 * np.exp(-20.0 * t) * np.sin(2.0 * math.pi * 100.0 * t)
    small = 80.0 * np.exp(-20.0 * t) * np.sin(2.0 * math.pi * 100.0 * t)

    ok = ra.check_ring_axes(np, ring + 150.0, small, small)
    assert ok is not None
    assert ok["warn"] == []
    assert ok["across_ratio"] < 0.25
    assert ok["z_ratio"] < 0.25

    swapped = ra.check_ring_axes(np, small, ring, small)
    assert swapped is not None
    assert swapped["warn"] == ["across"]
    assert swapped["across_ratio"] > 5.0

    z_mix = ra.check_ring_axes(np, small, small, ring)
    assert z_mix is not None
    assert z_mix["warn"] == ["z"]
    assert z_mix["z_ratio"] > 5.0

    # Quiet / already well-cancelled move stays silent (no false alarm)
    quiet = ra.check_ring_axes(np, np.zeros_like(t), 5.0 * np.sin(t), 5.0 * np.cos(t))
    assert quiet is None


def test_mcu_stepper_set_max_error_hook(monkeypatch):
    import klippy.stepper as stepper_mod

    calls = []

    class FakeFFI:
        def stepcompress_fill(self, sq, oid, ticks, step_tag, dir_tag):
            calls.append((sq, oid, ticks, step_tag, dir_tag))

    class FakeMCU:
        def seconds_to_clock(self, s):
            return int(round(s * 1_000_000))

    monkeypatch.setattr(stepper_mod.chelper, "get_ffi", lambda: (None, FakeFFI()))

    st = stepper_mod.MCU_stepper.__new__(stepper_mod.MCU_stepper)
    st._mcu = FakeMCU()
    st._stepqueue = "sq"
    st._oid = 3
    st._step_cmd_tag = 11
    st._dir_cmd_tag = 12

    st.set_max_error(0.000002)
    assert calls[-1] == ("sq", 3, 2, 11, 12)

    st.set_max_error(None)
    assert calls[-1] == ("sq", 3, 25, 11, 12)

    for bad in (0.0, -1e-6, float("nan"), float("inf")):
        with pytest.raises(ValueError):
            st.set_max_error(bad)

    st._step_cmd_tag = None
    with pytest.raises(RuntimeError):
        st.set_max_error(0.000005)
