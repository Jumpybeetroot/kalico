# Usable acceleration scored on what the toolhead does
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""Toolhead-side acceleration recommendation for input smoothers.

Stock calibration scores a smoother on the kernel sent to the *motor*: the
suggested ``max_accel`` is the acceleration at which that kernel smooths a
corner by 0.12 mm. A belt changes what reaches the toolhead in two ways that
score ignores:

* **Rounding.** The belt stretches under acceleration and throws the toolhead
  long, which takes ``2 / w^2`` off the second moment of whatever kernel the
  motor received (``w`` = belt resonance, rad/s). A kernel that already
  contains that stretch (``smooth_flatness``) is charged for it on the motor
  side although the toolhead never sees it.
* **Ringing.** A resonance the kernel does not quite cancel is left ringing at
  ``residual * a / w^2``, which grows with acceleration whatever the rounding.

This module scores both on the toolhead side and ties them to one anchor: a
*reference* smoother (``smooth_mzv`` as stock calibration fitted it) at its
stock ``max_accel``, on a bed whose belt frequency is not mapped. The usable
acceleration of a candidate is the highest one at which it

* rounds a corner no more than the reference does at its stock recommendation,
* and rings no more (in microns) than the reference does there,

each taken at its worst over the belt-frequency error that applies to it: the
whole bed for a fixed kernel, the residual of a belt-frequency map for a kernel
whose stretch term follows the map. The reference therefore scores exactly its
stock ``max_accel``; everything else is relative to it.

Nothing here is measured on a machine. One belt mode per axis is assumed.

The rule scores corners and reversals. Fine detail is a harder test: short
segments repeat at a rate that rises with acceleration and approaches the belt
frequency, where a kernel has to remove motion in proportion to the frequency
error it tolerates. ``scripts/sim_awd_corexy.py --paths`` runs whole paths: on
the default +/-5% bed it finds the figures here about right without a map
(about 1.25x) and at +/-2% (1.9-2.0x), and high by about a tenth at +/-3%
(1.4-1.6x against 1.7x). On a +/-12.3% bed the unmapped figure is not reached
at all. A second resonance that carries 30% or more of the nozzle's motion
(--paths --second-mode) takes most of the gain away whatever the map.
"""

import math

# Belt-frequency error of an unmapped bed: what a belt-length model gives for
# a 300 mm CoreXY, rounded up (shaper_defs.DEFAULT_INVERSE_MODEL_FREQ_SPREAD,
# where the figures behind it are)
DEFAULT_BED_SPREAD = 0.05
# The reference is granted at least the residual stock shapers are designed for
RESIDUAL_FLOOR = 0.05
# Uncertainty of the belt damping ratio (absolute), applied to every kernel
DEFAULT_DAMPING_SPREAD = 0.02
# Largest motor acceleration, as a multiple of the toolhead's, a window may ask
DEFAULT_MAX_MOTOR_ACCEL_FACTOR = 2.0
SPREAD_POINTS = 9
WINDOWS = tuple(round(0.35 + 0.05 * i, 2) for i in range(20))  # 0.35 .. 1.30


def spread_shifts(spread):
    """Symmetric fractional frequency shifts covering +/-spread."""
    spread = abs(float(spread))
    if spread <= 0.0:
        return [0.0]
    half = SPREAD_POINTS // 2
    return [spread * (i - half) / half for i in range(SPREAD_POINTS)]


def kernel_moments(np, smoother, points=2001):
    """(second central moment in s^2, L1 norm) of a polynomial smoother kernel."""
    C, t_sm = smoother
    hst = 0.5 * t_sm
    t = np.linspace(-hst, hst, points)
    w = np.zeros(shape=t.shape)
    for c in C[::-1]:
        w = w * (-t) + c
    dt = t[1] - t[0]
    area = np.trapz(w, dx=dt)
    w = w / area
    mean = np.trapz(t * w, dx=dt)
    second = np.trapz((t - mean) ** 2 * w, dx=dt)
    return float(second), float(np.trapz(np.abs(w), dx=dt))


def toolhead_rounding(second_moment, plant_freq, spread):
    """Worst toolhead-side second moment (s^2) over the frequency error.

    The belt takes ``2 / w^2`` off the motor-side second moment; a kernel whose
    own stretch term is off leaves the difference, in either direction.
    """
    worst = 0.0
    for shift in spread_shifts(spread):
        omega = 2.0 * math.pi * plant_freq * (1.0 + shift)
        worst = max(worst, abs(second_moment - 2.0 / (omega * omega)))
    return worst


def worst_residual(np, estimate, smoother, plant_freq, damping_ratio, spread,
                   damping_spread=DEFAULT_DAMPING_SPREAD):
    """Worst residual vibration (fraction of the belt stretch) over the errors.

    ``estimate(np, smoother, damping_ratio, freqs)`` is the calibrator's
    residual-vibration estimate (shaper_calibrate.estimate_smoother).
    """
    freqs = np.array([plant_freq * (1.0 + s) for s in spread_shifts(spread)])
    worst = 0.0
    dampings = {max(0.005, damping_ratio - damping_spread), damping_ratio,
                damping_ratio + damping_spread}
    for zeta in sorted(dampings):
        worst = max(worst, float(np.max(estimate(np, smoother, zeta, freqs))))
    return worst


def evaluate(np, estimate, smoother, plant_freq, damping_ratio, spread,
             damping_spread=DEFAULT_DAMPING_SPREAD):
    """Toolhead-side figures of one kernel against a belt at ``plant_freq``."""
    second, l1 = kernel_moments(np, smoother)
    return {
        "rounding": toolhead_rounding(second, plant_freq, spread),
        "residual": worst_residual(np, estimate, smoother, plant_freq,
                                   damping_ratio, spread, damping_spread),
        "motor_accel_factor": max(1.0, l1),
        "spread": spread,
    }


def usable_accel(reference, reference_accel, candidate):
    """Usable acceleration of ``candidate`` relative to the anchored reference.

    Both arguments are ``evaluate()`` results. Returns a dict with the usable
    acceleration, the two limits it is the smaller of, and which one binds.
    """
    allowance = max(reference["residual"], RESIDUAL_FLOOR)
    rounding_accel = reference_accel * reference["rounding"] / max(
        candidate["rounding"], 1e-12)
    ring_accel = reference_accel * allowance / max(candidate["residual"], 1e-4)
    accel = min(rounding_accel, ring_accel)
    return {
        "accel": accel,
        "rounding_accel": rounding_accel,
        "ring_accel": ring_accel,
        "limit": "rounding" if rounding_accel <= ring_accel else "ringing",
        "gain": accel / reference_accel if reference_accel > 0.0 else 0.0,
    }


def recommend(np, estimate, make_stretch_comp, plant_freq, damping_ratio,
              reference_smoother, reference_accel, fitted=(),
              bed_spread=DEFAULT_BED_SPREAD, mapped_spread=None,
              damping_spread=DEFAULT_DAMPING_SPREAD,
              max_motor_accel_factor=DEFAULT_MAX_MOTOR_ACCEL_FACTOR,
              windows=WINDOWS):
    """Usable acceleration of fixed kernels and of the best stretch-comp window.

    ``make_stretch_comp(freq, damping_ratio, window)`` builds the
    stretch-compensating kernel (``smooth_flatness`` with that window).
    ``fitted`` is a list of ``(name, smoother)`` as stock calibration fitted
    them; they are fixed kernels and see the whole bed. The stretch-compensating
    kernel is tuned to ``plant_freq`` and sees ``mapped_spread`` (the residual of
    a belt-frequency map), or the whole bed when that is ``None``.

    Returns ``{"reference": ..., "fixed": [...], "windows": [...], "best": ...}``.
    ``best`` is the stretch-compensating window with the highest usable
    acceleration within the motor acceleration limit, or ``None`` when no
    window beats the reference.
    """
    if plant_freq <= 0.0 or reference_accel <= 0.0:
        raise ValueError("plant frequency and reference accel must be positive")
    comp_spread = bed_spread if mapped_spread is None else mapped_spread
    ref = evaluate(np, estimate, reference_smoother, plant_freq, damping_ratio,
                   bed_spread, damping_spread)
    result = {
        "plant_freq": plant_freq, "damping_ratio": damping_ratio,
        "bed_spread": bed_spread, "mapped_spread": mapped_spread,
        "reference_accel": reference_accel, "reference": ref,
        # Ringing the anchor allows, as microns at the reference acceleration
        "ring_allowance_um": (max(ref["residual"], RESIDUAL_FLOOR) * reference_accel
                              / (2.0 * math.pi * plant_freq) ** 2 * 1e3),
        "fixed": [], "windows": [], "best": None,
    }
    for name, smoother in fitted:
        ev = evaluate(np, estimate, smoother, plant_freq, damping_ratio,
                      bed_spread, damping_spread)
        row = dict(ev, name=name)
        row.update(usable_accel(ref, reference_accel, ev))
        result["fixed"].append(row)
    for window in windows:
        smoother = make_stretch_comp(plant_freq, damping_ratio, window)
        ev = evaluate(np, estimate, smoother, plant_freq, damping_ratio,
                      comp_spread, damping_spread)
        row = dict(ev, window=window)
        row.update(usable_accel(ref, reference_accel, ev))
        row["within_motor_limit"] = (
            ev["motor_accel_factor"] <= max_motor_accel_factor + 1e-9)
        result["windows"].append(row)
        if row["within_motor_limit"] and row["gain"] > 1.0 and (
                result["best"] is None or row["accel"] > result["best"]["accel"]):
            result["best"] = row
    return result


def estimate_resonance(np, freq_bins, psd, min_freq=5.0, max_freq=200.0):
    """(frequency, damping ratio) of the strongest resonance in a PSD.

    Parabolic interpolation of the peak, and the half-power (-3 dB) width for
    the damping ratio. Returns ``(None, None)`` when there is no usable peak;
    the damping ratio alone is ``None`` when the half-power points fall outside
    the data.
    """
    freq_bins = np.asarray(freq_bins, dtype=float)
    psd = np.asarray(psd, dtype=float)
    idx = np.nonzero((freq_bins >= min_freq) & (freq_bins <= max_freq))[0]
    if len(idx) < 3:
        return None, None
    k = int(idx[int(np.argmax(psd[idx]))])
    peak = float(psd[k])
    if peak <= 0.0:
        return None, None
    freq = float(freq_bins[k])
    if 0 < k < len(psd) - 1:
        y0, y1, y2 = float(psd[k - 1]), peak, float(psd[k + 1])
        denom = y0 - 2.0 * y1 + y2
        if denom < 0.0:
            offset = 0.5 * (y0 - y2) / denom
            freq += offset * float(freq_bins[k + 1] - freq_bins[k])
            peak = y1 - 0.25 * (y0 - y2) * offset
    half = 0.5 * peak

    def crossing(step):
        i = k
        while 0 <= i + step < len(psd) and min_freq <= freq_bins[i + step] <= max_freq:
            if psd[i + step] <= half:
                f0, f1 = float(freq_bins[i]), float(freq_bins[i + step])
                p0, p1 = float(psd[i]), float(psd[i + step])
                return f0 + (f1 - f0) * (p0 - half) / (p0 - p1) if p0 != p1 else f1
            i += step
        return None
    lo, hi = crossing(-1), crossing(1)
    if lo is None or hi is None or freq <= 0.0:
        return freq, None
    return freq, max(0.0, (hi - lo) / (2.0 * freq))


def format_report(result, axis=None):
    """Human-readable lines for a ``recommend()`` result."""
    ref = result["reference"]
    lines = []
    where = " for axis %s" % (axis,) if axis else ""
    lines.append(
        "Toolhead-side recommendation%s: belt resonance %.1f Hz, damping ratio "
        "%.3f. Anchor: smooth_mzv at its stock max_accel of %.0f mm/sec^2 on an "
        "unmapped bed (+/-%.1f%% belt frequency), which leaves up to %.1f um "
        "of ringing."
        % (where, result["plant_freq"], result["damping_ratio"],
           round(result["reference_accel"] / 100.0) * 100.0,
           result["bed_spread"] * 100.0, result["ring_allowance_um"]))
    for row in result["fixed"]:
        lines.append(
            "  '%s' as fitted: usable accel <= %.0f mm/sec^2 (%.2fx, limited by %s)"
            % (row["name"], round(row["accel"] / 100.0) * 100.0, row["gain"],
               row["limit"]))
    spread = result["mapped_spread"]
    spread_txt = ("no belt-frequency map (+/-%.1f%%)" % (result["bed_spread"] * 100.0)
                  if spread is None else
                  "a belt-frequency map good to +/-%.1f%%" % (spread * 100.0))
    best = result["best"]
    if best is None:
        lines.append(
            "  smooth_flatness with %s: no window beats the anchor. The stretch "
            "term is only as good as the belt frequency it is given."
            % (spread_txt,))
    else:
        lines.append(
            "  smooth_flatness with %s: best window %.2f belt periods, usable "
            "accel <= %.0f mm/sec^2 (%.2fx, limited by %s; motors accelerate up "
            "to %.2fx the commanded value)"
            % (spread_txt, best["window"], round(best["accel"] / 100.0) * 100.0,
               best["gain"], best["limit"], best["motor_accel_factor"]))
    lines.append(
        "  These figures assume one belt mode per axis and are not measured on "
        "the machine. They score corners and reversals: fine detail (short "
        "segments) holds somewhat less, and a second resonance peak can take "
        "most of the gain away (README_AWD.md, --paths). Confirm with a print "
        "before relying on them.")
    return lines
