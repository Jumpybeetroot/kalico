# Analysis of measured belt ringing and of multi-accelerometer sweeps
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""Measurement helpers for belt-stretch compensation.

Pure functions (``np`` is passed in, as in shaper_calibrate.py) behind three
tools:

* the corner-ringing test: fit the ringing an accelerometer records after a
  move has ended, and report it in microns (``fit_ring``, ``ring_microns``);
* calibration by nulling: the ringing a stretch-compensating smoother leaves
  is proportional to the error of its stretch term, and flips sign through
  zero, so a few moves at different settings locate the right one far more
  sharply than a resonance peak does (``ring_complex``, ``null_setting``,
  ``calibrate_stretch``);
* mode separation: with an accelerometer on each end of the X beam, the
  common part of their motion is the belt mode and the differential part is
  gantry racking (``split_modes``).

Accelerations are in mm/s^2 and times in seconds, as Klipper's accelerometer
clients deliver them.
"""

import math

RING_FREQ_BAND = 0.25          # search +/- this fraction around the frequency guess
RING_ZETAS = (0.01, 0.02, 0.035, 0.05, 0.075, 0.10, 0.15, 0.20)
RING_MIN_R2 = 0.5              # below this a fit is noise, not a ring
MIN_RING_SAMPLES = 16


def window_samples(np, times, values, t_start, t_end, t_zero=0.0):
    """Samples with ``t_start <= t < t_end`` as arrays, times relative to ``t_zero``."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    keep = (times >= t_start) & (times < t_end)
    return times[keep] - t_zero, values[keep]


def _ring_basis(np, t, freq, zeta):
    omega = 2.0 * math.pi * freq
    sigma = zeta * omega / math.sqrt(max(1e-12, 1.0 - zeta * zeta))
    env = np.exp(-sigma * t)
    return np.column_stack(
        [env * np.cos(omega * t), env * np.sin(omega * t), np.ones_like(t), t])


def ring_complex(np, t, y, freq, zeta, others=()):
    """Complex amplitude of a decaying oscillation of known frequency and damping.

    Least-squares fit of ``Re(c * exp((-sigma + j w) t)) + offset + drift * t``;
    ``c`` is the oscillation at ``t = 0`` (amplitude ``abs(c)``, in the units of
    ``y``). ``freq`` is the ringing (damped) frequency. ``others`` lists
    ``(freq, zeta)`` of further oscillations fitted alongside, so that a second
    mode ringing in the same record is not mistaken for part of this one.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < MIN_RING_SAMPLES:
        return 0j
    basis = _ring_basis(np, t, freq, zeta)
    for o_freq, o_zeta in others:
        basis = np.column_stack([basis, _ring_basis(np, t, o_freq, o_zeta)[:, :2]])
    coef = np.linalg.lstsq(basis, y, rcond=None)[0]
    return complex(coef[0], -coef[1])


def _remove_ring(np, t, y, freq, zeta):
    """``y`` without its oscillation at (freq, zeta); offset and drift are kept."""
    basis = _ring_basis(np, t, freq, zeta)
    coef = np.linalg.lstsq(basis, y, rcond=None)[0]
    return y - basis[:, :2].dot(coef[:2])


def fit_ring_near(np, t, y, freq0, band):
    """Fit the oscillation near ``freq0`` even when another one is louder.

    Returns ``(fit, other)``: the ``fit_ring`` result within ``band`` of
    ``freq0`` and ``(freq, zeta)`` of a louder oscillation that had to be
    removed first, or None for either.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    fit = fit_ring(np, t, y, freq0, band=band)
    if fit is not None:
        return fit, None
    loud = None
    for guess, wide in ((0.70 * freq0, 0.28), (1.35 * freq0, 0.18)):
        cand = fit_ring(np, t, y, guess, band=wide)
        if cand is not None and (loud is None or cand["amp"] > loud["amp"]):
            loud = cand
    if loud is None:
        return None, None
    rest = _remove_ring(np, t, y, loud["freq"], loud["zeta"])
    fit = fit_ring(np, t, rest, freq0, band=band)
    if fit is None:
        return None, None
    return fit, (loud["freq"], loud["zeta"])


def find_other_ring(np, t, y, freq, zeta, min_share=0.2):
    """A second oscillation in a record besides the one at ``freq``, or None.

    Removes the known oscillation, then looks below and above it (more than 10%
    away). Returns ``(freq, zeta)`` of the stronger one found, if it is at
    least ``min_share`` of the known oscillation's amplitude.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < MIN_RING_SAMPLES:
        return None
    basis = _ring_basis(np, t, freq, zeta)
    coef = np.linalg.lstsq(basis, y, rcond=None)[0]
    main_amp = math.hypot(coef[0], coef[1])
    rest = y - basis.dot(coef)
    best = None
    for guess, band in ((0.70 * freq, 0.28), (1.35 * freq, 0.18)):
        fit = fit_ring(np, t, rest, guess, band=band)
        if fit is not None and (best is None or fit["amp"] > best["amp"]):
            best = fit
    if best is None or best["amp"] < min_share * main_amp:
        return None
    return best["freq"], best["zeta"]


def fit_ring(np, t, y, freq_guess, band=RING_FREQ_BAND, zetas=RING_ZETAS):
    """Fit a decaying oscillation near ``freq_guess``; None when there is none.

    Returns ``{"freq", "zeta", "amp", "c", "r2"}``: ringing frequency (Hz),
    damping ratio, amplitude at ``t = 0`` in the units of ``y``, the complex
    amplitude, and the share of the detrended signal the oscillation explains.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)
    if len(t) < MIN_RING_SAMPLES or freq_guess <= 0.0:
        return None
    trend = np.column_stack([np.ones_like(t), t])
    resid0 = y - trend.dot(np.linalg.lstsq(trend, y, rcond=None)[0])
    sst = float(resid0.dot(resid0))
    if sst <= 0.0:
        return None
    freqs = np.linspace(freq_guess * (1.0 - band), freq_guess * (1.0 + band), 51)
    best = None
    for zeta in zetas:
        for freq in freqs:
            basis = _ring_basis(np, t, freq, zeta)
            coef = np.linalg.lstsq(basis, y, rcond=None)[0]
            err = y - basis.dot(coef)
            sse = float(err.dot(err))
            if best is None or sse < best[0]:
                best = (sse, float(freq), zeta, coef)
    sse, freq, zeta, coef = best
    r2 = 1.0 - sse / sst
    if r2 < RING_MIN_R2:
        return None
    c = complex(coef[0], -coef[1])
    return {"freq": freq, "zeta": zeta, "amp": abs(c), "c": c, "r2": r2}


def ring_microns(accel_amp, freq):
    """Displacement amplitude (um) of an oscillation of acceleration amplitude
    ``accel_amp`` (mm/s^2) at ``freq`` (Hz)."""
    if freq <= 0.0:
        return 0.0
    return accel_amp / (2.0 * math.pi * freq) ** 2 * 1e3


def null_setting(settings, amplitudes):
    """Setting at which a complex residual that is linear in it is smallest.

    Fits ``c = a + b * x`` (complex ``a``, ``b``) through the measured residuals
    and returns ``(x_null, abs residual left at x_null, abs(b))``. The residual
    left is what the setting cannot remove: another mode, or an error in a
    second parameter, which shows up in quadrature. Returns ``None`` when the
    residual does not depend on the setting.
    """
    xs = [float(x) for x in settings]
    cs = [complex(c) for c in amplitudes]
    n = len(xs)
    if n < 2 or n != len(cs):
        return None
    x_mean = sum(xs) / n
    c_mean = sum(cs) / n
    sxx = sum((x - x_mean) ** 2 for x in xs)
    if sxx <= 0.0:
        return None
    b = sum((x - x_mean) * (c - c_mean) for x, c in zip(xs, cs)) / sxx
    a = c_mean - b * x_mean
    if abs(b) <= 1e-30:
        return None
    x_null = -(a * b.conjugate()).real / (abs(b) ** 2)
    return x_null, abs(a + b * x_null), abs(b)


def calibrate_stretch(np, measure, freq0, zeta0, window0, span=0.06, points=5,
                      damping_step=0.03, tune_damping=True):
    """Find the belt frequency and damping that null the ringing after a move.

    ``measure(freq, zeta, window)`` runs one test move with ``smooth_flatness``
    set to those values and returns ``(t, accel)``: time since the planned end
    of the move and the acceleration along the axis. The smoothing window is
    held constant in time (``window0 / freq0``) so that only the stretch term
    changes between runs. The residual is linear in ``1 / freq^2``, the stretch
    term itself, so that is what the null is fitted in.

    Returns a dict with ``freq``, ``zeta``, the ringing of the nulled mode the
    fit expects to be left (``residual_um``), the ringing at the starting values
    (``start_um``), the belt mode's ringing frequency and damping as measured
    (``ring_freq``, ``ring_zeta``), a second mode found in the record
    (``other_mode``), what a final move at the values found shows
    (``final_main_um`` of the belt mode, ``improved``, and the largest ringing
    of any mode ``final_um`` at ``final_freq``), and the runs; or ``None`` when
    no ringing could be measured.
    """
    half = points // 2
    freqs = [freq0 * (1.0 + span * (i - half) / max(1, half)) for i in range(points)]
    hold = window0 / freq0                         # window length in seconds
    runs = []
    for freq in freqs:
        t, y = measure(freq, zeta0, hold * freq)
        runs.append({"freq": freq, "zeta": zeta0, "t": t, "y": y})
    # The belt mode's own ringing frequency and damping, from the loudest run. Only
    # near the starting frequency: a stronger mode elsewhere is not the one being nulled.
    loudest = max(runs, key=lambda r: float(np.std(r["y"])) if len(r["y"]) else 0.0)
    fit, other = fit_ring_near(np, loudest["t"], loudest["y"], freq0,
                               max(2.0 * span, 0.12))
    if fit is None:
        return None
    ring_freq, ring_zeta = fit["freq"], fit["zeta"]
    # A second mode in the record is fitted alongside, so it does not pull the null
    if other is None:
        other = find_other_ring(np, loudest["t"], loudest["y"], ring_freq, ring_zeta)
    others = (other,) if other is not None else ()
    for run in runs:
        run["c"] = ring_complex(np, run["t"], run["y"], ring_freq, ring_zeta, others)
    null = null_setting([1.0 / (r["freq"] ** 2) for r in runs], [r["c"] for r in runs])
    if null is None or null[0] <= 0.0:
        return None
    freq_null = 1.0 / math.sqrt(null[0])
    # Do not trust a null far outside what was measured
    lo, hi = freqs[0] * (1.0 - span), freqs[-1] * (1.0 + span)
    extrapolated = not (lo <= freq_null <= hi)
    freq_null = min(max(freq_null, lo), hi)
    start = min(runs, key=lambda r: abs(r["freq"] - freq0))
    result = {
        "freq": freq_null, "zeta": zeta0, "extrapolated": extrapolated,
        "ring_freq": ring_freq, "ring_zeta": ring_zeta,
        "start_um": ring_microns(abs(start["c"]), ring_freq),
        "residual_um": ring_microns(null[1], ring_freq),
        "runs": runs, "damping_runs": [], "other_mode": other,
    }
    if not tune_damping:
        return _verify_null(np, measure, result, hold)
    # Second stage: what the frequency could not remove is mostly a damping error,
    # and is linear in the smoother's damping ratio
    zetas = sorted({max(0.005, zeta0 - damping_step), zeta0, zeta0 + damping_step})
    d_runs = []
    for zeta in zetas:
        t, y = measure(freq_null, zeta, hold * freq_null)
        d_runs.append({"freq": freq_null, "zeta": zeta, "t": t, "y": y,
                       "c": ring_complex(np, t, y, ring_freq, ring_zeta, others)})
    result["damping_runs"] = d_runs
    d_null = null_setting([r["zeta"] for r in d_runs], [r["c"] for r in d_runs])
    if d_null is not None:
        zeta_null = min(max(d_null[0], 0.005), 0.3)
        if abs(zeta_null - zeta0) <= 3.0 * damping_step:
            result["zeta"] = zeta_null
            result["residual_um"] = ring_microns(d_null[1], ring_freq)
    return _verify_null(np, measure, result, hold)


def _verify_null(np, measure, result, hold):
    """One more move at the values found: what actually still rings, and where.

    ``final_main_um`` is what is left of the belt mode; ``improved`` says whether
    that is less than before. A second mode the stretch term cannot reach keeps
    ringing at its own frequency: ``final_um`` at ``final_freq`` is the largest
    ringing found anywhere near.
    """
    t, y = measure(result["freq"], result["zeta"], hold * result["freq"])
    others = (result["other_mode"],) if result["other_mode"] is not None else ()
    main = ring_complex(np, t, y, result["ring_freq"], result["ring_zeta"], others)
    result["final_main_um"] = ring_microns(abs(main), result["ring_freq"])
    result["improved"] = result["final_main_um"] < 0.8 * result["start_um"]
    best = None
    for guess, band in ((result["ring_freq"], 0.10), (0.70 * result["ring_freq"], 0.28),
                        (1.35 * result["ring_freq"], 0.18)):
        fit = fit_ring(np, t, y, guess, band=band)
        if fit is None:
            continue
        um = ring_microns(fit["amp"], fit["freq"])
        if best is None or um > best[0]:
            best = (um, fit["freq"])
    result["final_um"], result["final_freq"] = best if best is not None else (0.0, None)
    return result


# ----------------------------------------------------------------------
# Mode separation from several accelerometers
# ----------------------------------------------------------------------


def resample(np, times, values, t_start, t_end, rate):
    """Linear resampling of an unevenly timed signal onto a uniform grid."""
    n = int(math.floor((t_end - t_start) * rate))
    grid = t_start + np.arange(n) / float(rate)
    return grid, np.interp(grid, np.asarray(times, dtype=float),
                           np.asarray(values, dtype=float))


def welch_psd(np, x, rate, seg_seconds=1.0):
    """(freqs, PSD) by Welch's method: Hann windows, half overlap."""
    x = np.asarray(x, dtype=float)
    nseg = int(min(len(x), max(64, round(seg_seconds * rate))))
    if nseg < 16:
        return np.zeros(0), np.zeros(0)
    step = max(1, nseg // 2)
    win = np.hanning(nseg)
    scale = 1.0 / (rate * float((win * win).sum()))
    acc = None
    count = 0
    for start in range(0, len(x) - nseg + 1, step):
        seg = x[start:start + nseg]
        spec = np.fft.rfft((seg - seg.mean()) * win)
        power = (spec.real ** 2 + spec.imag ** 2) * scale
        acc = power if acc is None else acc + power
        count += 1
    freqs = np.fft.rfftfreq(nseg, 1.0 / rate)
    return freqs, acc / max(1, count)


def band_correlation(np, a, b, rate, f_lo, f_hi):
    """Correlation (-1..1) of two signals within a frequency band."""
    n = min(len(a), len(b))
    fa = np.fft.rfft(np.asarray(a[:n], dtype=float))
    fb = np.fft.rfft(np.asarray(b[:n], dtype=float))
    freqs = np.fft.rfftfreq(n, 1.0 / rate)
    band = (freqs >= f_lo) & (freqs <= f_hi)
    cross = float((fa[band] * np.conj(fb[band])).real.sum())
    pa = float((abs(fa[band]) ** 2).sum())
    pb = float((abs(fb[band]) ** 2).sum())
    if pa <= 0.0 or pb <= 0.0:
        return 0.0
    return cross / math.sqrt(pa * pb)


def find_peaks(np, freqs, psd, f_lo, f_hi, min_rel=0.10, min_sep=0.06):
    """Local maxima of a PSD within a band, strongest first.

    A peak must reach ``min_rel`` of the strongest one and sit at least
    ``min_sep`` (as a fraction of its frequency) from a stronger one. Returns
    ``[(freq, psd), ...]``.
    """
    freqs = np.asarray(freqs, dtype=float)
    psd = np.asarray(psd, dtype=float)
    idx = [i for i in range(1, len(psd) - 1)
           if f_lo <= freqs[i] <= f_hi and psd[i] > psd[i - 1] and psd[i] >= psd[i + 1]]
    idx.sort(key=lambda i: -psd[i])
    peaks = []
    for i in idx:
        if peaks and psd[i] < min_rel * peaks[0][1]:
            break
        if any(abs(freqs[i] - f) < min_sep * f for f, _ in peaks):
            continue
        peaks.append((float(freqs[i]), float(psd[i])))
    return peaks


def split_modes(np, left, right, rate, f_lo=20.0, f_hi=200.0, toolhead=None,
                toolhead_fraction=0.5, seg_seconds=1.0):
    """Belt mode and gantry racking from an accelerometer on each beam end.

    ``left`` and ``right`` are the accelerations along the swept axis at the two
    ends of the X beam, on a common time grid; ``toolhead`` optionally the same
    at the toolhead, which sits ``toolhead_fraction`` of the way from left to
    right. The common part ``(L + R) / 2`` is the gantry translating on the
    belts; the differential part ``(R - L) / 2`` is the gantry racking; what the
    toolhead does beyond the beam under it is the toolhead on its carriage.

    A sensor mounted the other way round would swap the two, so each signal is
    first given the sign that makes it move with ``left`` at the low end of the
    band, where the gantry is rigid.

    Returns a dict with the PSDs, their peaks and a verdict.
    """
    left = np.asarray(left, dtype=float)
    right = np.asarray(right, dtype=float)
    n = min(len(left), len(right)) if toolhead is None else min(
        len(left), len(right), len(toolhead))
    left, right = left[:n], right[:n]
    rigid_hi = f_lo + 0.25 * (f_hi - f_lo)
    signs = {"right": 1.0, "toolhead": 1.0}
    if band_correlation(np, left, right, rate, f_lo, rigid_hi) < 0.0:
        right = -right
        signs["right"] = -1.0
    translation = 0.5 * (left + right)
    racking = 0.5 * (right - left)
    freqs, psd_t = welch_psd(np, translation, rate, seg_seconds)
    _, psd_r = welch_psd(np, racking, rate, seg_seconds)
    result = {
        "freqs": freqs, "translation": psd_t, "racking": psd_r, "signs": signs,
        "translation_peaks": find_peaks(np, freqs, psd_t, f_lo, f_hi),
        "racking_peaks": find_peaks(np, freqs, psd_r, f_lo, f_hi),
        "toolhead_peaks": [],
    }
    if toolhead is not None:
        head = np.asarray(toolhead, dtype=float)[:n]
        if band_correlation(np, left, head, rate, f_lo, rigid_hi) < 0.0:
            head = -head
            signs["toolhead"] = -1.0
        under = left + (right - left) * toolhead_fraction
        _, psd_h = welch_psd(np, head - under, rate, seg_seconds)
        result["toolhead_relative"] = psd_h
        result["toolhead_peaks"] = find_peaks(np, freqs, psd_h, f_lo, f_hi)
    result.update(judge_modes(result))
    return result


def judge_modes(modes, near=0.35, share_limit=0.15):
    """Verdict on a ``split_modes`` result.

    ``belt_freq`` is the strongest translation peak, ``racking_freq`` the
    strongest racking peak, ``racking_share`` the racking amplitude at its peak
    as a fraction of the belt mode's. Racking matters when it is both strong
    (``share_limit``) and close to the belt mode (within ``near``): one
    stretch term can only cancel one of them.
    """
    t_peaks, r_peaks = modes["translation_peaks"], modes["racking_peaks"]
    out = {"belt_freq": None, "racking_freq": None, "racking_share": 0.0,
           "separation": None, "verdict": "no belt mode found"}
    if not t_peaks:
        return out
    belt_freq, belt_psd = t_peaks[0]
    out["belt_freq"] = belt_freq
    if not r_peaks or belt_psd <= 0.0:
        out["verdict"] = "single mode: no gantry racking in the band"
        return out
    rack_freq, rack_psd = r_peaks[0]
    share = math.sqrt(rack_psd / belt_psd)
    sep = abs(rack_freq - belt_freq) / belt_freq
    out.update({"racking_freq": rack_freq, "racking_share": share, "separation": sep})
    if share < share_limit:
        out["verdict"] = ("single mode: racking is %.0f%% of the belt mode's "
                          "amplitude" % (share * 100.0,))
    elif sep < 0.03:
        out["verdict"] = ("the beam ends do not move alike at the belt frequency "
                          "(%.0f%% differential): the belt mode itself twists the "
                          "gantry" % (share * 100.0,))
    elif sep <= near:
        out["verdict"] = ("two modes: gantry racking at %.1f Hz, %.0f%% of the belt "
                          "mode's amplitude and %.0f%% away from it"
                          % (rack_freq, share * 100.0, sep * 100.0))
    else:
        out["verdict"] = ("single mode in practice: racking at %.1f Hz is %.0f%% "
                          "away from the belt mode" % (rack_freq, sep * 100.0))
    return out


# ---------------------------------------------------------------------------
# Reading a second mode's share off a resonance graph
# ---------------------------------------------------------------------------
# A toolhead that rocks on its mount adds a second peak above the belt mode.
# With the belt mode G1 and the rocking mode G2 (both w^2 / (s^2 + 2 z w s +
# w^2)), a point at distance h from the rocking axis moves as
#
#     command * G1(s) * ((1 - c) + c * G2(s)),     c = m * h_cg * h / I
#
# (m, h_cg, I: mass, centre-of-mass distance and moment of inertia of the
# rocking body about its axis). The share c is proportional to h: zero on the
# axis, opposite in sign on its two sides, and what scripts/sim_awd_corexy.py
# --paths --second-mode takes is its value at the nozzle.
#
# The resonance test commands a square-wave acceleration of amplitude
# accel_per_hz * f while f rises at a constant rate, so the power spectral
# density an accelerometer records goes as f^2 * |G|^2. SHAPER_CALIBRATE and
# calibrate_shaper.py divide it by f before fitting, plotting and saving
# (CalibrationData.normalize_to_frequencies): f * |G|^2. TEST_RESONANCES
# OUTPUT=resonances saves it undivided. ``psd_power`` is that exponent.
# These functions need no numpy.

SECOND_MODE_SHARE_MAX = 4.0        # largest share searched on the nozzle's side of the axis
SECOND_MODE_OPPOSITE_MAX = 0.9     # ... and on the other side (the main peak vanishes near 1)


def two_mode_gain(freq, f1, zeta1, f2, zeta2, share):
    """|response / command| at ``freq`` of ``G1 * ((1 - share) + share * G2)``."""
    s = complex(0.0, freq)
    g1 = f1 * f1 / (s * s + 2.0 * zeta1 * f1 * s + f1 * f1)
    g2 = f2 * f2 / (s * s + 2.0 * zeta2 * f2 * s + f2 * f2)
    return abs(g1 * ((1.0 - share) + share * g2))


def second_mode_peak_ratio(f1, zeta1, f2, zeta2, share, psd_power=1.0, points=400):
    """(height of the second peak / height of the main one, second peak frequency).

    Heights are of ``f^psd_power * |G|^2``. Returns ``(None, None)`` when the
    second mode leaves no separate maximum, only a shoulder on the main peak.
    """
    def height(f):
        return f ** psd_power * two_mode_gain(f, f1, zeta1, f2, zeta2, share) ** 2

    lo, hi = f1 * (1.0 - 4.0 * zeta1 - 0.05), f1 * (1.0 + 4.0 * zeta1 + 0.05)
    main = max(height(lo + (hi - lo) * i / 200.0) for i in range(201))
    # The peak sits just below the mode (just above it for a negative share).
    # Stop short of the dip that follows, beyond which the response rises again
    lo, hi = f1 * 1.05, f2 * 1.04
    vals = [height(lo + (hi - lo) * i / points) for i in range(points + 1)]
    best = None
    for i in range(1, points):
        if vals[i] > vals[i - 1] and vals[i] >= vals[i + 1]:
            if best is None or vals[i] > vals[best]:
                best = i
    if best is None:
        return None, None
    # Parabolic refinement of the maximum
    y0, y1, y2 = vals[best - 1], vals[best], vals[best + 1]
    denom = y0 - 2.0 * y1 + y2
    off = 0.5 * (y0 - y2) / denom if denom < 0.0 else 0.0
    return (y1 - 0.25 * (y0 - y2) * off) / main, lo + (hi - lo) * (best + off) / points


def second_mode_share(peak_ratio, f1, zeta1, f2_peak, zeta2=None, psd_power=1.0,
                      opposite=False):
    """Share of the motion at the accelerometer that goes through the second mode.

    ``peak_ratio`` is the second peak's height over the main peak's in a
    resonance PSD, ``f1`` and ``f2_peak`` the two peak frequencies, ``zeta1``
    and ``zeta2`` the damping ratios of the two peaks (``zeta2`` defaults to
    ``zeta1``). ``opposite`` is for an accelerometer on the other side of the
    rocking axis from the nozzle; the share returned is then negative.

    Returns a dict: ``share``, ``freq`` (the second mode's own frequency, a
    little above its peak), ``dip`` (frequency of the dip the model predicts
    above the second peak, or None) and ``clipped`` (True when the ratio is
    outside what the model can give with these damping ratios, in which case
    ``share`` is the nearest end of the range). The ratio scales with
    ``(zeta1 / zeta2)^2``, so the share is only as good as the two dampings.
    """
    if peak_ratio <= 0.0 or f1 <= 0.0 or f2_peak <= f1:
        raise ValueError("need a positive ratio and a second peak above the main one")
    zeta2 = zeta1 if zeta2 is None else zeta2
    sign = -1.0 if opposite else 1.0
    c_max = SECOND_MODE_OPPOSITE_MAX if opposite else SECOND_MODE_SHARE_MAX

    def ratio(mag, f2):
        r, f_pk = second_mode_peak_ratio(f1, zeta1, f2, zeta2, sign * mag, psd_power)
        return (-1.0 if r is None else r), f_pk

    f2, mag, clipped = f2_peak, 0.0, False
    for _ in range(4):
        lo, hi = 0.0, c_max
        r_hi, _ = ratio(hi, f2)
        if r_hi <= peak_ratio:
            mag, clipped = hi, True
        else:
            clipped = False
            for _ in range(40):
                mid = 0.5 * (lo + hi)
                if ratio(mid, f2)[0] < peak_ratio:
                    lo = mid
                else:
                    hi = mid
            mag = 0.5 * (lo + hi)
        # The peak sits a little below the mode: move the mode until it lines up
        _, f_pk = ratio(mag, f2)
        if f_pk is None:
            break
        f2 *= f2_peak / f_pk
    share = sign * mag
    return {"share": share, "freq": f2, "dip": second_mode_dip(f2, share),
            "clipped": clipped}


def second_mode_dip(f2, share):
    """Frequency of the dip of ``(1 - share) + share * G2``, or None if it has none.

    Between the main peak and the second for a negative share, above the
    second peak for a share between 0 and 1, absent at 1 and beyond. A dip in
    the graph at the predicted place is an independent check on the share.
    """
    if share >= 1.0:
        return None
    return f2 / math.sqrt(1.0 - share)


def share_at(share, arm_measured, arm_wanted):
    """The share at another distance from the rocking axis (signed, same units).

    The share is proportional to the distance from the axis the toolhead
    rocks about, so an accelerometer at ``arm_measured`` that reads ``share``
    means ``share * arm_wanted / arm_measured`` at the nozzle.
    """
    if arm_measured == 0.0:
        raise ValueError("an accelerometer on the rocking axis does not see the second mode")
    return share * arm_wanted / arm_measured


AXES_RATIO_WARN = 1.5
AXES_MIN_SIGNAL_RMS = 50.0  # mm/s^2; below this the settling window is mostly quiet/noise


def check_ring_axes(np, along, across, z, ratio_warn=AXES_RATIO_WARN,
                    min_rms=AXES_MIN_SIGNAL_RMS):
    """Check whether post-move ringing appears primarily along the tested axis.

    Compares mean-removed RMS acceleration in the settling window along the
    commanded axis vs. orthogonal XY (``across``) and ``z``. Returns ``None``
    when the window is too short or quieter than ``min_rms`` (e.g. an already
    well-cancelled move), else a dict with RMS values, ratios, and ``warn``
    listing any off-axis direction exceeding ``ratio_warn`` times ``along``.
    """
    a_along = np.asarray(along, dtype=float)
    a_across = np.asarray(across, dtype=float)
    a_z = np.asarray(z, dtype=float)
    if len(a_along) < MIN_RING_SAMPLES:
        return None

    def _rms(arr):
        if len(arr) != len(a_along):
            return 0.0
        centered = arr - float(np.mean(arr))
        return float(np.sqrt(np.mean(centered * centered)))

    along_rms = _rms(a_along)
    across_rms = _rms(a_across)
    z_rms = _rms(a_z)
    if max(along_rms, across_rms, z_rms) < float(min_rms):
        return None
    denom = max(along_rms, 1e-9)
    r_across = across_rms / denom
    r_z = z_rms / denom
    warn = []
    if r_across > ratio_warn:
        warn.append("across")
    if r_z > ratio_warn:
        warn.append("z")
    return {
        "along_rms": along_rms,
        "across_rms": across_rms,
        "z_rms": z_rms,
        "across_ratio": r_across,
        "z_ratio": r_z,
        "warn": warn,
    }
