#!/usr/bin/env python3
"""Klipper/Kalico TEST_RESONANCES CSV Auto-Analyzer for AWD CoreXY Bring-Up.

Parses real Klipper/Kalico resonance CSV files (both processed ``freq,psd_*``
files from ``SHAPER_CALIBRATE``/``TEST_RESONANCES`` and raw time-series
``time,accel_x,accel_y,accel_z`` files from ``ACCELEROMETER_MEASURE``) using
pure Python stdlib (no numpy/scipy required).

For a single sweep OR a 3x3 multi-point bed grid per axis, it:
  1. Extracts dominant resonant frequency ``f_0`` (with parabolic peak interpolation)
  2. Estimates true half-power (-3 dB) damping ratio ``zeta = df / (2 * f_0)``
  3. Detects secondary resonant peaks (e.g., off-center Y gantry racking)
  4. Computes bed-wide corner-to-center frequency shift (``+/-%``)
  5. Recommends the exact optimal smoother (``smooth_flatness``,
     ``smooth_flatness_zvd``, or ``smooth_flatness_ei``)
  6. Designs and 5-point Q3.29-validates a safe depth-limited ``BIQUAD_T`` notch
  7. Prints ready-to-paste ``AWD_STAGE_*`` macros and ``[input_shaper]`` config

Usage:
    python3 scripts/analyze_awd_resonances.py --x resonances_x_*.csv --y resonances_y_*.csv
    python3 scripts/analyze_awd_resonances.py --self-test
"""

import argparse
import csv
import importlib
import math
import pathlib
import sys
import tempfile
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_biquad_module():
    extras_dir = str(REPO_ROOT / "klippy" / "extras")
    if "extras" not in sys.modules:
        extras_pkg = types.ModuleType("extras")
        extras_pkg.__path__ = [extras_dir]
        sys.modules["extras"] = extras_pkg
    return importlib.import_module("extras.tmc4671_biquad")


def _load_ring_module():
    extras_dir = str(REPO_ROOT / "klippy" / "extras")
    if "extras" not in sys.modules:
        extras_pkg = types.ModuleType("extras")
        extras_pkg.__path__ = [extras_dir]
        sys.modules["extras"] = extras_pkg
    return importlib.import_module("extras.ring_analysis")


def csv_psd_power(path):
    """Exponent n of a resonance CSV whose PSD goes as f^n * |response|^2.

    SHAPER_CALIBRATE and calibrate_shaper.py divide the PSD by frequency before
    saving it and add one column per fitted shaper, named like ``mzv(52.4)``:
    n = 1. TEST_RESONANCES OUTPUT=resonances and raw accelerometer data are not
    divided: n = 2.
    """
    with pathlib.Path(path).open("r", encoding="utf-8", errors="ignore") as f:
        for row in csv.reader(f):
            if not row or not row[0].strip() or row[0].strip().startswith("#"):
                continue
            return 1.0 if any("(" in c for c in row) else 2.0
    return 2.0


def _radix2_fft(buf):
    """Iterative Cooley-Tukey radix-2 FFT on a power-of-2 list of complex numbers."""
    n = len(buf)
    j = 0
    for i in range(1, n):
        bit = n >> 1
        while j & bit:
            j ^= bit
            bit >>= 1
        j ^= bit
        if i < j:
            buf[i], buf[j] = buf[j], buf[i]
    length = 2
    while length <= n:
        ang = -2.0 * math.pi / length
        wlen = complex(math.cos(ang), math.sin(ang))
        half = length >> 1
        for i in range(0, n, length):
            w = 1.0 + 0.0j
            for k in range(half):
                u = buf[i + k]
                v = buf[i + k + half] * w
                buf[i + k] = u + v
                buf[i + k + half] = u - v
                w *= wlen
        length <<= 1
    return buf


def _welch_psd_from_timeseries(times, samples, f_min=15.0, f_max=220.0):
    """Compute Welch one-sided PSD from raw accelerometer time-series using Hann windows."""
    n = len(times)
    if n < 64:
        raise ValueError("Time series too short (< 64 samples)")
    dt = (times[-1] - times[0]) / float(n - 1)
    if dt <= 0.0:
        raise ValueError("Non-monotonic timestamps in CSV")
    fs = 1.0 / dt
    # Target ~0.5 s window rounded to nearest power of 2
    nfft = 1
    while nfft < int(fs * 0.5) and (nfft << 1) <= n:
        nfft <<= 1
    if nfft > n:
        nfft >>= 1
    if nfft < 64:
        raise ValueError("Insufficient samples for Welch FFT window")

    hann = [0.5 - 0.5 * math.cos(2.0 * math.pi * i / (nfft - 1)) for i in range(nfft)]
    win_norm = sum(w * w for w in hann)
    step = nfft // 2
    n_bins = nfft // 2 + 1
    psd_acc = [0.0] * n_bins
    n_win = 0

    for start in range(0, n - nfft + 1, step):
        seg = samples[start : start + nfft]
        mean = sum(seg) / float(nfft)
        buf = [complex((seg[i] - mean) * hann[i], 0.0) for i in range(nfft)]
        _radix2_fft(buf)
        for k in range(n_bins):
            mag2 = buf[k].real * buf[k].real + buf[k].imag * buf[k].imag
            scale = 2.0 if (0 < k < n_bins - 1) else 1.0
            psd_acc[k] += scale * mag2 / (fs * win_norm)
        n_win += 1

    if n_win == 0:
        raise ValueError("No complete FFT windows available")
    freqs = []
    psds = []
    for k in range(n_bins):
        f = k * fs / float(nfft)
        if f_min <= f <= f_max:
            freqs.append(f)
            psds.append(psd_acc[k] / float(n_win))
    return freqs, psds


def load_resonance_csv(path, f_min=15.0, f_max=220.0, column=None):
    """Load either a Klipper processed PSD CSV or raw accelerometer time-series CSV.

    Returns ``(freqs, psd_total)`` restricted to ``[f_min, f_max]``. ``column``
    (``psd_x``, ``psd_y`` or ``psd_z``) picks one axis of a processed PSD CSV
    that has it, in place of the total.
    """
    path = pathlib.Path(path)
    rows = []
    header = None
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        reader = csv.reader(f)
        for row in reader:
            if not row:
                continue
            first = row[0].strip()
            if not first or first.startswith("#"):
                continue
            if header is None:
                try:
                    float(first)
                    # Headerless numeric CSV -> assume freq, psd_x, psd_y, psd_z, psd_xyz
                    header = []
                    rows.append([float(c) for c in row[:5]])
                except ValueError:
                    header = [c.strip().lower() for c in row]
                continue
            try:
                rows.append([float(c) for c in row])
            except ValueError:
                continue

    if not rows:
        raise ValueError(f"No numeric rows found in {path}")

    # Detect processed PSD CSV vs. raw time-series CSV
    is_psd = False
    if header and any("freq" in h for h in header):
        is_psd = True
    elif not header and rows[-1][0] > 30.0 and len(rows) <= 2000:
        is_psd = True

    if is_psd:
        freq_idx = 0
        psd_idx = None
        if header:
            for i, h in enumerate(header):
                if "freq" in h:
                    freq_idx = i
                if h in ("psd_xyz", "psd_sum", "psd"):
                    psd_idx = i
            if column and column in header:
                psd_idx = header.index(column)
        freqs = []
        psds = []
        for r in rows:
            f = r[freq_idx]
            if not (f_min <= f <= f_max):
                continue
            if psd_idx is not None and psd_idx < len(r):
                p = r[psd_idx]
            elif len(r) >= 5:
                p = r[4]
            else:
                p = sum(r[1:])
            freqs.append(f)
            psds.append(max(p, 0.0))
        if len(freqs) < 5:
            raise ValueError(f"Too few PSD bins in [{f_min}, {f_max}] Hz in {path}")
        return freqs, psds

    # Raw time-series CSV: time, accel_x, accel_y, accel_z
    times = [r[0] for r in rows]
    # Combine orthogonal axes via vector PSD sum: PSD_x + PSD_y + PSD_z
    f_out = None
    p_sum = None
    n_axes = min(3, len(rows[0]) - 1)
    for ax in range(1, 1 + n_axes):
        fx, px = _welch_psd_from_timeseries(times, [r[ax] for r in rows], f_min, f_max)
        if f_out is None:
            f_out = fx
            p_sum = list(px)
        else:
            for i in range(len(p_sum)):
                p_sum[i] += px[i]
    return f_out, p_sum


def analyze_single_psd(freqs, psds):
    """Extract dominant peak freq, -3 dB damping ratio zeta, and secondary modes."""
    if len(freqs) < 5:
        raise ValueError("Need at least 5 frequency bins")
    idx_max = max(range(len(psds)), key=lambda i: psds[i])
    p_max = psds[idx_max]
    if p_max <= 0.0:
        raise ValueError("PSD is all zero")

    # Parabolic interpolation around peak bin for sub-bin frequency accuracy
    f_peak = freqs[idx_max]
    if 0 < idx_max < len(psds) - 1:
        y0, y1, y2 = psds[idx_max - 1], psds[idx_max], psds[idx_max + 1]
        denom = (y0 - 2.0 * y1 + y2)
        if denom < -1e-18:
            delta = 0.5 * (y0 - y2) / denom
            delta = max(-0.5, min(0.5, delta))
            df_bin = 0.5 * (freqs[idx_max + 1] - freqs[idx_max - 1])
            f_peak = freqs[idx_max] + delta * df_bin

    # Half-power (-3 dB = 0.5 * p_max) bandwidth for damping ratio: zeta = (f_hi - f_lo) / (2 * f_peak)
    half_p = 0.5 * p_max
    f_lo = freqs[0]
    for i in range(idx_max, 0, -1):
        if psds[i - 1] <= half_p <= psds[i]:
            frac = (half_p - psds[i - 1]) / max(psds[i] - psds[i - 1], 1e-18)
            f_lo = freqs[i - 1] + frac * (freqs[i] - freqs[i - 1])
            break
    f_hi = freqs[-1]
    for i in range(idx_max, len(psds) - 1):
        if psds[i] >= half_p >= psds[i + 1]:
            frac = (psds[i] - half_p) / max(psds[i] - psds[i + 1], 1e-18)
            f_hi = freqs[i] + frac * (freqs[i + 1] - freqs[i])
            break
    bw = max(f_hi - f_lo, 0.0)
    zeta_raw = bw / (2.0 * f_peak) if f_peak > 0.0 else 0.05
    zeta = max(0.015, min(0.25, zeta_raw))

    # Secondary peak detection: distinct local maxima > 20% of p_max and >= 12% away from f_peak
    secondary_peaks = []
    for i in range(2, len(psds) - 2):
        if psds[i] > psds[i - 1] and psds[i] >= psds[i + 1]:
            if psds[i] >= 0.20 * p_max and abs(freqs[i] - f_peak) >= 0.12 * f_peak:
                # Ensure it's a genuine trough-separated peak (valley drops below 70% of secondary peak)
                lo_i, hi_i = (min(i, idx_max), max(i, idx_max))
                valley = min(psds[lo_i : hi_i + 1])
                if valley < 0.70 * psds[i]:
                    secondary_peaks.append((freqs[i], psds[i] / p_max))
    secondary_peaks.sort(key=lambda t: t[1], reverse=True)

    return {
        "f_peak": f_peak,
        "zeta": zeta,
        "p_max": p_max,
        "secondary_peaks": secondary_peaks[:3],
    }


SECOND_MODE_ZETAS = (0.015, 0.02, 0.027, 0.036, 0.048, 0.064, 0.085, 0.113, 0.15, 0.2)


def _second_peak(freqs, psds, f1, z1, psd_power):
    """Index of the highest separate peak above the main one, or None.

    A peak counts when it lies between 1.12 and 2.2 times the main frequency
    and stands clear of the tail the main mode alone would leave there.
    """
    ra = _load_ring_module()
    p1 = max(psds)
    g_main = ra.two_mode_gain(f1, f1, z1, f1, z1, 0.0)
    best = None
    for i in range(2, len(psds) - 2):
        f = freqs[i]
        if not 1.12 * f1 <= f <= 2.2 * f1:
            continue
        if psds[i] > psds[i - 1] and psds[i] >= psds[i + 1]:
            g = ra.two_mode_gain(f, f1, z1, f1, z1, 0.0) / g_main
            tail = p1 * (f / f1) ** psd_power * g * g
            if psds[i] >= 1.5 * tail and psds[i] >= 0.01 * p1:
                if best is None or psds[i] > psds[best]:
                    best = i
    return best


def analyze_second_mode(freqs, psds, psd_power=1.0, accel_arm=None, nozzle_arm=None):
    """Read a second mode's share of the motion off one resonance PSD.

    Looks for the highest separate peak between 1.12 and 2.2 times the main
    one that stands clear of the main mode's own tail. For each trial damping
    ratio of the second mode, ring_analysis.second_mode_share() gives the
    share that reproduces the peak's height; the damping whose model PSD
    follows the data best over the top of the peak (in the logarithm, down to
    half its height on either side) is kept. ``accel_arm`` and ``nozzle_arm`` are the signed
    distances of the accelerometer and the nozzle from the axis the toolhead
    rocks about (same units, opposite signs on opposite sides); with both, the
    share at the nozzle is returned too.

    Returns a dict with ``found``; when no separate peak is found it carries
    ``hidden_below``, the smallest share that would show as one at this damping
    for a mode at 1.4 times the main frequency.
    """
    ra = _load_ring_module()
    base = analyze_single_psd(freqs, psds)
    f1, z1, p1 = base["f_peak"], base["zeta"], base["p_max"]
    out = {"found": False, "f1": f1, "zeta1": z1, "psd_power": psd_power}
    best = _second_peak(freqs, psds, f1, z1, psd_power)
    if best is None:
        hidden = None
        for step in range(1, 301):
            if ra.second_mode_peak_ratio(f1, z1, 1.4 * f1, z1, step / 100.0, psd_power)[0]:
                hidden = step / 100.0
                break
        out["hidden_below"] = hidden
        return out
    f2 = freqs[best]
    ratio = psds[best] / p1
    opposite = (accel_arm is not None and nozzle_arm is not None
                and accel_arm * nozzle_arm < 0.0)
    # Only the top of the peak, where the second mode dominates: real graphs
    # carry other content between and beyond the peaks that this model has not
    lo_i = hi_i = best
    while lo_i > 1 and psds[lo_i] >= 0.5 * psds[best] and psds[lo_i - 1] <= psds[lo_i]:
        lo_i -= 1
    while hi_i < len(psds) - 2 and psds[hi_i] >= 0.5 * psds[best] and psds[hi_i + 1] <= psds[hi_i]:
        hi_i += 1
    band = [i for i in range(lo_i, hi_i + 1) if psds[i] > 0.0]
    main_model = max(f ** psd_power * ra.two_mode_gain(f, f1, z1, f1, z1, 0.0) ** 2
                     for f in (f1 * (0.9 + 0.002 * k) for k in range(101)))

    def misfit(z2):
        res = ra.second_mode_share(ratio, f1, z1, f2, z2, psd_power, opposite=opposite)
        # Heights relative to the main peak, as the ratio is
        scale = None
        total = 0.0
        for i in band:
            f = freqs[i]
            model = f ** psd_power * ra.two_mode_gain(f, f1, z1, res["freq"], z2,
                                                      res["share"]) ** 2
            if scale is None:
                r_model, _ = ra.second_mode_peak_ratio(f1, z1, res["freq"], z2, res["share"],
                                                       psd_power)
                scale = main_model if r_model is None else None
                if scale is None:
                    # Height of the model's own main peak, from its second-peak ratio
                    peak_model = max(
                        g ** psd_power * ra.two_mode_gain(g, f1, z1, res["freq"], z2,
                                                          res["share"]) ** 2
                        for g in (f2 * (0.94 + 0.004 * k) for k in range(31)))
                    scale = peak_model / r_model
            d = math.log(max(model / scale, 1e-12)) - math.log(psds[i] / p1)
            total += d * d
        return total, res

    scored = [(misfit(z2), z2) for z2 in SECOND_MODE_ZETAS]
    k = min(range(len(scored)), key=lambda i: scored[i][0][0])
    lo = SECOND_MODE_ZETAS[max(k - 1, 0)]
    hi = SECOND_MODE_ZETAS[min(k + 1, len(SECOND_MODE_ZETAS) - 1)]
    (best_fit, res), z2 = scored[k]
    for _ in range(10):                            # golden-section refinement
        a = lo + 0.382 * (hi - lo)
        b = lo + 0.618 * (hi - lo)
        (fa, ra_res), (fb, rb_res) = misfit(a), misfit(b)
        if fa < fb:
            hi = b
            if fa < best_fit:
                best_fit, res, z2 = fa, ra_res, a
        else:
            lo = a
            if fb < best_fit:
                best_fit, res, z2 = fb, rb_res, b
    out.update({"found": True, "f2_peak": f2, "zeta2": z2, "ratio": ratio,
                "share": res["share"], "f2": res["freq"], "dip": res["dip"],
                "clipped": res["clipped"], "share_nozzle": None})
    if accel_arm is not None and nozzle_arm is not None:
        out["share_nozzle"] = ra.share_at(res["share"], accel_arm, nozzle_arm)
    return out


def format_second_mode(res):
    """One line describing an analyze_second_mode() result."""
    kind = "divided by frequency" if res["psd_power"] == 1.0 else "not divided by frequency"
    if not res["found"]:
        hidden = res.get("hidden_below")
        tail_txt = ("" if hidden is None else
                    f"; a share below about {hidden:.2f} would not show as one even if the "
                    f"second mode were as lightly damped as the main one, and a better damped "
                    f"one hides more")
        return f"second mode: no separate peak above the main one (PSD {kind}){tail_txt}"
    txt = (f"second mode: peak at {res['f2_peak']:.1f} Hz, {res['ratio'] * 100:.0f}% of the main "
           f"peak (PSD {kind}), damping {res['zeta2']:.3f} against {res['zeta1']:.3f} for the "
           f"main peak -> share at the accelerometer {res['share']:.2f}")
    if res["clipped"]:
        txt += " (at the end of the model's range: check the two damping figures)"
    if res["share_nozzle"] is not None:
        txt += f", at the nozzle {res['share_nozzle']:.2f}"
    if res["dip"] is not None:
        txt += f"; the model expects a dip near {res['dip']:.0f} Hz"
    return txt


def analyze_axis_files(paths):
    """Aggregate one or more CSV sweeps (e.g., 3x3 bed grid) for a single axis."""
    per_file = []
    for p in paths:
        freqs, psds = load_resonance_csv(p)
        res = analyze_single_psd(freqs, psds)
        res["path"] = str(p)
        per_file.append(res)

    f_vals = [r["f_peak"] for r in per_file]
    z_vals = [r["zeta"] for r in per_file]
    f_min, f_max = min(f_vals), max(f_vals)
    f_geo = math.sqrt(f_min * f_max)
    shift_pct = (0.5 * (f_max - f_min) / f_geo * 100.0) if f_geo > 0 else 0.0
    zeta_med = sorted(z_vals)[len(z_vals) // 2]

    all_sec = [pk for r in per_file for pk in r["secondary_peaks"]]
    strong_secondary = max(all_sec, key=lambda t: t[1]) if all_sec else None

    # Decision rule grounded in Track 3 deep research:
    #   - shift <= 6% and no strong secondary peak -> smooth_flatness (shortest 0.70/f_b)
    #   - shift <= 13.5% and no strong secondary peak -> smooth_flatness_zvd (double zero, <3% PRV)
    #   - shift > 13.5% OR strong secondary gantry racking peak -> smooth_flatness_ei (+/-20% split-zero)
    if strong_secondary is not None or shift_pct > 13.5:
        rec_shaper = "smooth_flatness_ei"
        if strong_secondary is not None:
            rec_freq = math.sqrt(f_geo * strong_secondary[0])
            reason = (
                f"secondary peak at {strong_secondary[0]:.1f} Hz "
                f"({strong_secondary[1]*100:.0f}% of primary) -> EI split-zero puts a zero pair on "
                f"each mode; this is not a fix when the second mode carries only part of the "
                f"toolhead's motion (see the second-mode line and README_AWD.md)"
            )
        else:
            rec_freq = f_geo
            reason = f"+/-{shift_pct:.1f}% bed shift > 13.5% -> EI split-zero covers +/-20%"
    elif shift_pct > 6.0 or len(per_file) == 1:
        rec_shaper = "smooth_flatness_zvd"
        rec_freq = f_geo
        reason = (
            f"+/-{shift_pct:.1f}% bed shift"
            if len(per_file) > 1
            else "single sweep (using ZVD double-zero to absorb unmeasured corner shift)"
        )
    else:
        rec_shaper = "smooth_flatness"
        rec_freq = f_geo
        reason = f"tight +/-{shift_pct:.1f}% bed shift & single peak -> shortest 0.70/f_b corners"

    return {
        "files": per_file,
        "f_min": f_min,
        "f_max": f_max,
        "f_geo": f_geo,
        "shift_pct": shift_pct,
        "zeta": zeta_med,
        "strong_secondary": strong_secondary,
        "recommended_shaper": rec_shaper,
        "recommended_freq": rec_freq,
        "reason": reason,
    }


def design_validated_biquad_notch(f_center, q=1.8, depth_db=-12.0, fs_pwm=25000.0):
    bq = _load_biquad_module()
    a1, a2, _, b0, b1, b2 = bq.biquad_tmc(*bq.biquad_notch_depth(fs_pwm, f_center, q, depth_db))
    metrics = bq.validate_tmc_biquad_q29(a1, a2, b0, b1, b2)
    return {
        "freq": f_center,
        "q": q,
        "depth_db": depth_db,
        "metrics": metrics,
    }


def run_self_test():
    """Generate synthetic 3x3 single-mode X + dual-mode Y racking CSVs and verify extraction."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = pathlib.Path(tmp)

        def write_psd_csv(path, modes):
            # 2nd-order mechanical FRF |H(f)|^2 = sum_k amp_k / ((1-(f/fk)^2)^2 + (2*zk*f/fk)^2)
            with path.open("w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["freq", "psd_x", "psd_y", "psd_z", "psd_xyz"])
                for i in range(20, 401):
                    freq = i * 0.5
                    p = 0.0
                    for fk, zk, amp in modes:
                        r = freq / fk
                        p += amp / (((1.0 - r * r) ** 2) + ((2.0 * zk * r) ** 2))
                    w.writerow([freq, p, 0.0, 0.0, p])

        # X-axis 3x3 sweep: clean single peak shifting 112 -> 136 Hz (+/-9.7%), zeta = 0.05
        x_files = []
        for idx, fx in enumerate([112.0, 123.5, 136.0]):
            p = tmp / f"resonances_x_{idx}.csv"
            write_psd_csv(p, [(fx, 0.05, 1.0)])
            x_files.append(p)

        # Y-axis sweep: primary belt 95 Hz + secondary off-center gantry racking 126 Hz (55% power)
        y_files = []
        for idx, modes in enumerate([
            [(95.0, 0.055, 1.0)],
            [(95.0, 0.055, 1.0), (126.0, 0.06, 0.55)],
        ]):
            p = tmp / f"resonances_y_{idx}.csv"
            write_psd_csv(p, modes)
            y_files.append(p)

        # Also verify raw time-series CSV Welch PSD extraction (pure 120 Hz damped tone)
        ts_path = tmp / "raw_accel_120hz.csv"
        fs = 3200.0
        with ts_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["time", "accel_x", "accel_y", "accel_z"])
            for k in range(3200):
                t = k / fs
                ax = math.sin(2.0 * math.pi * 120.0 * t)
                w.writerow([t, ax, 0.0, 0.0])

        rx = analyze_axis_files(x_files)
        ry = analyze_axis_files(y_files)
        rts = analyze_axis_files([ts_path])

        assert abs(rx["f_geo"] - math.sqrt(112.0 * 136.0)) < 0.5
        assert abs(rx["zeta"] - 0.05) < 0.01
        assert rx["recommended_shaper"] == "smooth_flatness_zvd"

        assert ry["strong_secondary"] is not None
        assert abs(ry["strong_secondary"][0] - 126.0) < 1.5
        assert ry["recommended_shaper"] == "smooth_flatness_ei"

        assert abs(rts["f_geo"] - 120.0) < 1.5

        notch = design_validated_biquad_notch(0.5 * (rx["f_geo"] + ry["f_geo"]))
        assert notch["metrics"]["r_max"] < 0.999

        print("SELF-TEST PASS:")
        print(f"  X 3x3: f_geo={rx['f_geo']:.1f} Hz (+/-{rx['shift_pct']:.1f}%), zeta={rx['zeta']:.3f} -> {rx['recommended_shaper']}")
        print(f"  Y 2pt: f_geo={ry['f_geo']:.1f} Hz, secondary={ry['strong_secondary'][0]:.1f} Hz -> {ry['recommended_shaper']} @ {ry['recommended_freq']:.1f} Hz")
        print(f"  Raw TS: f_peak={rts['f_geo']:.1f} Hz")
        print(f"  BIQUAD_T notch @ {notch['freq']:.1f} Hz: Q3.29 VALID (|1/A|_inf={notch['metrics']['pole_gain_inf']:.0f})")
        return True


def main():
    p = argparse.ArgumentParser(description="AWD CoreXY TEST_RESONANCES CSV Auto-Analyzer")
    p.add_argument("--x", nargs="+", default=[], help="One or more X-axis resonance CSV files")
    p.add_argument("--y", nargs="+", default=[], help="One or more Y-axis resonance CSV files")
    p.add_argument("--self-test", action="store_true", help="Run built-in synthetic CSV self-test")
    p.add_argument("--accel-arm", type=float, default=None,
                   help="Signed distance (mm) of the accelerometer from the axis the toolhead "
                        "rocks about, usually the X rail; below it positive, above it negative")
    p.add_argument("--nozzle-arm", type=float, default=None,
                   help="Signed distance (mm) of the nozzle tip from the same axis")
    p.add_argument("--psd-power", type=float, default=None,
                   help="1 if the PSD in the CSV was divided by frequency (SHAPER_CALIBRATE, "
                        "calibrate_shaper.py), 2 if not (TEST_RESONANCES); default: from the header")
    args = p.parse_args()

    if args.self_test or (not args.x and not args.y):
        run_self_test()
        return

    res_x = analyze_axis_files(args.x) if args.x else None
    res_y = analyze_axis_files(args.y) if args.y else None

    for axis, res in (("X", res_x), ("Y", res_y)):
        if res is None:
            continue
        print(f"\n=== AXIS {axis} ({len(res['files'])} sweep(s)) ===")
        for f in res["files"]:
            sec_str = ", ".join(f"{sf:.1f}Hz({sp*100:.0f}%)" for sf, sp in f["secondary_peaks"]) or "none"
            print(f"  {pathlib.Path(f['path']).name}: f0={f['f_peak']:.1f} Hz, zeta={f['zeta']:.3f}, secondary={sec_str}")
            power = args.psd_power if args.psd_power is not None else csv_psd_power(f["path"])
            try:
                fr, ps = load_resonance_csv(f["path"], column="psd_" + axis.lower())
                second = analyze_second_mode(fr, ps, power, args.accel_arm, args.nozzle_arm)
                print("    " + format_second_mode(second))
            except ValueError as e:
                print(f"    second mode: not analysed ({e})")
        print(f"  Range: {res['f_min']:.1f} - {res['f_max']:.1f} Hz (f_geo={res['f_geo']:.1f} Hz, shift=+/-{res['shift_pct']:.1f}%)")
        print(f"  Recommended: {res['recommended_shaper']} @ {res['recommended_freq']:.1f} Hz, zeta={res['zeta']:.3f} ({res['reason']})")

    f_list = [r["f_geo"] for r in (res_x, res_y) if r is not None]
    f_notch = round(sum(f_list) / len(f_list), 1)
    notch = design_validated_biquad_notch(f_notch)
    print(f"\n=== VALIDATED BIQUAD_T NOTCH & READY-TO-PASTE MACROS ===")
    print(f"  BIQUAD_T ({f_notch} Hz, Q={notch['q']}, {notch['depth_db']} dB): "
          f"r_max={notch['metrics']['r_max']:.6f}, |1/A|_inf={notch['metrics']['pole_gain_inf']:.0f}")
    print(f"  AWD_STAGE_3_BIQUAD_NOTCH FREQ={f_notch} Q={notch['q']} DEPTH_DB={notch['depth_db']}")
    if res_x and res_y:
        print(
            f"  SET_INPUT_SHAPER SHAPER_TYPE_X={res_x['recommended_shaper']} "
            f"SMOOTHER_FREQ_X={res_x['recommended_freq']:.1f} DAMPING_RATIO_X={res_x['zeta']:.3f} "
            f"SHAPER_TYPE_Y={res_y['recommended_shaper']} "
            f"SMOOTHER_FREQ_Y={res_y['recommended_freq']:.1f} DAMPING_RATIO_Y={res_y['zeta']:.3f}"
        )


if __name__ == "__main__":
    main()
