# Automated Load-Cell Pressure Advance Calibration for Kalico
#
# Copyright (C) 2026  Kalico contributors
#
# Inspired by PIRO-EDGE / PIRO-AREA / PIRO-FALL (VcikeyTheCoder/piro-air-pa-calibrator),
# OznLab sensor (ozancs/oznlab-sensor), and KAPAT (vzagranichnyy/KAPAT), all GPLv3.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
#
# Measures hotend push-force pulses on a Kalico [load_cell] or [load_cell_probe]
# during alternating fast/slow extrusion segments, cancels linear baseline drift,
# and solves for optimal pressure advance via three scoring rules:
#   - fall (PIRO-FALL, default): zero-crossing of post-deceleration force error integral
#   - area (PIRO-AREA):          zero-crossing of balanced rise + fall integral
#   - edge (PIRO-EDGE):          highest PA before post-deceleration 40 ms dip exceeds noise
# Also reports separate rise (push) vs fall (pull) PA, push/pull asymmetry %, and
# estimated sensor/melt transport delay (t10) for Kalico's pressure_advance_time_offset.

from __future__ import annotations

import bisect
import logging
import math
import random
import time

DEFAULT_FILAMENT_AREA_MM2 = math.pi * (1.75 * 0.5) ** 2
AREA_WINDOW_S = 0.15
DIP_WINDOW_S = 0.04
AREA_NEAR_S = 0.015
AREA_MIN_GAP_S = 0.003
SE_FLOOR = 0.008
SLOPE_PRIOR = 10.0
PUSH_TINY_PA_S = 1e-6
PUSH_PIECE_MAX_S = 0.001
PUSH_TEMP_E_ACCEL = 1e7
PUSH_TEMP_E_VEL = 1e4
BOOT_SAMPLES = 300
MAX_TIME_OFFSET_S = 0.050

AREA_OFFSETS = (0.004, 0.010, 0.007, 0.013, 0.015)
AREA_OFFSETS_2ND = (0.010, 0.013, 0.007, 0.004, 0.015)

CHI99 = {
    1: 6.63,
    2: 9.21,
    3: 11.34,
    4: 13.28,
    5: 15.09,
    6: 16.81,
    7: 18.48,
    8: 20.09,
    9: 21.67,
    10: 23.21,
    11: 24.72,
    12: 26.22,
}

VALID_MODES = ("fall", "area", "edge")
VALID_METHODS = ("push", "line")
VALID_PA_MODELS = ("auto", "linear", "power_law")
PA_POWER_LAW_EPS_FRAC = 0.05
PA_POWER_LAW_MIN_EXP = 0.21
PA_POWER_LAW_MAX_EXP = 1.0


######################################################################
# Pure signal-processing & adaptive-search functions (no Klipper deps)
######################################################################

def _interp(ts, fs, x):
    i = bisect.bisect_left(ts, x)
    if i <= 0:
        return fs[0]
    if i >= len(ts):
        return fs[-1]
    t0, t1 = ts[i - 1], ts[i]
    if t1 == t0:
        return fs[i]
    return fs[i - 1] + (fs[i] - fs[i - 1]) * (x - t0) / (t1 - t0)


def _median(vals):
    s = sorted(vals)
    m = len(s) // 2
    return s[m] if (len(s) & 1) else 0.5 * (s[m - 1] + s[m])


def _mean_between(ts, fs, a, b):
    lo = bisect.bisect_left(ts, a)
    hi = bisect.bisect_right(ts, b)
    if hi - lo < 3:
        return None
    return sum(fs[lo:hi]) / (hi - lo)


def _median_between(ts, fs, a, b):
    lo = bisect.bisect_left(ts, a)
    hi = bisect.bisect_right(ts, b)
    if hi - lo < 3:
        return None
    return _median(fs[lo:hi])


def _detrended_sigma(ts, fs, a, b):
    lo = bisect.bisect_left(ts, a)
    hi = bisect.bisect_right(ts, b)
    n = hi - lo
    if n < 12:
        return None
    xs = ts[lo:hi]
    ys = fs[lo:hi]
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 0.0:
        return None
    slope = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    sse = sum((y - my - slope * (x - mx)) ** 2 for x, y in zip(xs, ys))
    return math.sqrt(max(sse, 0.0) / (n - 2))


def _trapezoid_integral(ts, fs, a, b):
    """Exact integral of piecewise-linear samples between arbitrary bounds [a, b]."""
    if b <= a or not ts:
        return 0.0
    i = bisect.bisect_right(ts, a)
    j = bisect.bisect_left(ts, b)
    if i < 1 or j >= len(ts) or j < i:
        return 0.5 * (_interp(ts, fs, a) + _interp(ts, fs, b)) * (b - a)
    xs = [a] + list(ts[i:j]) + [b]
    ys = [_interp(ts, fs, a)] + list(fs[i:j]) + [_interp(ts, fs, b)]
    return sum(
        0.5 * (ys[k] + ys[k + 1]) * (xs[k + 1] - xs[k])
        for k in range(len(xs) - 1)
    )


def _moving_mean_extremum(curve, n_win, fn):
    if len(curve) < n_win or n_win < 1:
        return None
    acc = [0.0]
    for v in curve:
        acc.append(acc[-1] + v)
    return fn((acc[k + n_win] - acc[k]) / n_win for k in range(len(curve) - n_win + 1))


def _se(vals):
    n = len(vals)
    if n < 2:
        return None
    m = sum(vals) / n
    return math.sqrt(sum((v - m) ** 2 for v in vals) / (n - 1) / n)


def _weighted_line(xs, ys, ws):
    """Weighted OLS y = a + b*x -> (a, b, var_a, var_b, cov_ab, chi2) or None."""
    s_w = sum(ws)
    s_x = sum(w * x for w, x in zip(ws, xs))
    s_y = sum(w * y for w, y in zip(ws, ys))
    s_xx = sum(w * x * x for w, x in zip(ws, xs))
    s_xy = sum(w * x * y for w, x, y in zip(ws, xs, ys))
    det = s_w * s_xx - s_x * s_x
    if det <= 1e-18:
        return None
    a = (s_y * s_xx - s_x * s_xy) / det
    b = (s_w * s_xy - s_x * s_y) / det
    chi2 = sum(w * (y - a - b * x) ** 2 for w, x, y in zip(ws, xs, ys))
    return a, b, s_xx / det, s_w / det, -s_x / det, chi2


def _zero_crossing_ols(xs, ys):
    """Unweighted OLS y = a + b*x -> (x_zero, slope, intercept) for b > 0, else None."""
    n = len(xs)
    if n < 2:
        return None
    mx = sum(xs) / n
    my = sum(ys) / n
    sxx = sum((x - mx) ** 2 for x in xs)
    if sxx <= 1e-15:
        return None
    b = sum((x - mx) * (y - my) for x, y in zip(xs, ys)) / sxx
    if b <= 0.0:
        return None
    a = my - b * mx
    return -a / b, b, a


def build_push_ramp_segments(v_start, v_end, duration, pa_k, piece_max_s=PUSH_PIECE_MAX_S):
    """Discretize an unsmoothed linear-PA ramp x(t) + pa_k * v(t) into extrude-only pieces.

    Returns a list of ``(dt_s, de_mm)`` pairs covering ``duration`` seconds.
    Exact filament conservation holds across the ramp:
        sum(de_mm) == 0.5 * (v_start + v_end) * duration + pa_k * (v_end - v_start)

    When executed with Kalico's PA smoothing active (at a tiny PA such as 1e-6 s) and
    no XY motion, Kalico's smoother convolves these pieces into the exact same smoothed
    extruder velocity waveform produced on a real XY print line, without gantry vibration
    corrupting the load cell.
    """
    if duration <= 0.0:
        de = pa_k * (v_end - v_start)
        return [(piece_max_s, de)] if abs(de) > 1e-12 else []
    n = max(1, int(math.ceil(duration / max(piece_max_s, 1e-4))))
    dt = duration / n
    accel = (v_end - v_start) / duration
    out = []
    for i in range(n):
        t0 = i * dt
        t1 = (i + 1) * dt
        v0 = v_start + accel * t0
        v1 = v_start + accel * t1
        de_nom = 0.5 * (v0 + v1) * dt
        de_pa = pa_k * (v1 - v0)
        out.append((dt, de_nom + de_pa))
    return out


def _estimate_t10(ts, fs, t_edge, base, target, post_w):
    """Find first crossing of 10% of the step after t_edge - 0.03 s."""
    span = target - base
    if abs(span) < 1e-9:
        return None
    lo = bisect.bisect_left(ts, t_edge - 0.03)
    hi = bisect.bisect_right(ts, t_edge + post_w)
    if hi - lo < 3:
        return None
    prev_t = ts[lo]
    prev_y = (fs[lo] - base) / span
    for k in range(lo + 1, hi):
        cur_t = ts[k]
        cur_y = (fs[k] - base) / span
        if cur_y >= 0.1 > prev_y:
            frac = (0.1 - prev_y) / max(cur_y - prev_y, 1e-12)
            return prev_t + (cur_t - prev_t) * frac - t_edge
        prev_t, prev_y = cur_t, cur_y
    return None


def compute_pulse_score(
    times,
    forces,
    markers,
    smooth_time=0.04,
    skip_first=True,
    area_window=AREA_WINDOW_S,
    dip_window=DIP_WINDOW_S,
):
    """Score one PA segment's load-cell trace across alternating slow/fast pulses.

    ``markers`` is a list of dicts ``{'name': 'slow'|'fast', 't0': float, 't1': float}``
    where ``t0`` and ``t1`` are the ramp midpoints of each leg.
    Returns a summary dict or None if insufficient usable pulses exist.
    """
    if len(times) < 50 or len(times) != len(forces):
        return None
    h = min(max(smooth_time or 0.04, 0.01), 0.1) * 0.5
    fasts = sorted(
        (m for m in markers if m.get("name") == "fast"),
        key=lambda m: m["t0"],
    )
    slows = sorted(
        (m for m in markers if m.get("name") == "slow"),
        key=lambda m: m["t0"],
    )
    if skip_first and len(fasts) > 1:
        fasts = fasts[1:]
    sps = (len(times) - 1) / (times[-1] - times[0]) if times[-1] > times[0] else 320.0
    n_win = max(4, int(round(dip_window * sps)))

    fall_curves = []
    rise_curves = []
    amps = []
    sigmas = []
    drifts = []
    area_pulses = []
    t10_rises = []
    t10_falls = []

    for m in fasts:
        tu, td = m["t0"], m["t1"]
        prev_slows = [x for x in slows if x["t0"] < tu - 0.05]
        next_slows = [x for x in slows if x["t0"] >= td - 0.02]
        if not prev_slows or not next_slows:
            continue
        ps, ns = prev_slows[-1], next_slows[0]
        t_fast = td - tu
        t_prev = ps["t1"] - ps["t0"]
        t_slow = ns["t1"] - ns["t0"]
        if t_slow < 0.15 or t_fast < 0.10:
            continue

        pre_a = tu - min(0.30, 0.30 * t_prev + 0.03)
        pre_b = tu - 0.03
        pre = _mean_between(times, forces, pre_a, pre_b)
        late_u = _mean_between(
            times, forces, tu + max(h + 0.10, 0.58 * t_fast), td - h - 0.02
        )
        ld_a = td + 0.50 * t_slow
        ld_b = td + t_slow - h - 0.05
        late_d = _mean_between(times, forces, ld_a, ld_b)
        if None in (pre, late_u, late_d):
            continue

        amp = late_u - late_d
        sg = _detrended_sigma(times, forces, ld_a, ld_b)
        if abs(amp) < 1e-9 or (sg is not None and abs(amp) < 5.0 * sg):
            continue

        tp = 0.5 * (pre_a + pre_b)
        ta = 0.5 * (ld_a + ld_b)
        denom_t = max(ta - tp, 1e-9)

        def baseline(t_val, _pre=pre, _ld=late_d, _tp=tp, _dt=denom_t):
            return _pre + (_ld - _pre) * (t_val - _tp) / _dt

        # Post-deceleration normalized curve for PIRO-EDGE dip
        fa = td + h + 0.005
        fb = td + h + min(0.30, t_slow - h - 0.06)
        flo, fhi = bisect.bisect_left(times, fa), bisect.bisect_right(times, fb)
        fall_curves.append([(forces[i] - baseline(times[i])) / amp for i in range(flo, fhi)])

        # Post-acceleration normalized curve for rise overshoot
        ra = tu + h + 0.005
        rb = tu + h + min(0.30, t_fast - h - 0.03)
        rlo, rhi = bisect.bisect_left(times, ra), bisect.bisect_right(times, rb)
        rise_curves.append([(forces[i] - late_u) / amp for i in range(rlo, rhi)])

        amps.append(amp)
        drifts.append((late_d - pre) / amp)
        if sg is not None:
            sigmas.append(sg)

        # PIRO-AREA / PIRO-FALL normalized integrals (ms of full step)
        wu = min(area_window, 0.60 * t_fast)
        wd = min(area_window, 0.60 * t_slow)
        hi_med = _median_between(times, forces, td - min(0.20, 0.35 * t_fast), td - 0.02)
        lo_p = _median_between(times, forces, tu - min(0.25, 0.30 * t_prev), tu - 0.02)
        lo_n = _median_between(times, forces, ns["t1"] - min(0.25, 0.30 * t_slow), ns["t1"] - 0.02)
        if min(wu, wd) >= 0.05 and None not in (hi_med, lo_p, lo_n):
            step = hi_med - 0.5 * (lo_p + lo_n)
            if abs(step) > 1e-9:
                area_up = _trapezoid_integral(times, forces, tu, tu + wu) - hi_med * wu
                # Integrate post-deceleration error against the drift-corrected linear
                # slow baseline (cancelling linear thermal/load-cell drift).
                base_dn_avg = 0.5 * (baseline(td) + baseline(td + wd))
                area_dn = _trapezoid_integral(times, forces, td, td + wd) - base_dn_avg * wd
                rise_ms = 1000.0 * area_up / step
                fall_ms = -1000.0 * area_dn / step
                area_pulses.append((rise_ms, fall_ms))
                t10_r = _estimate_t10(times, forces, tu, lo_p, hi_med, wu)
                t10_f = _estimate_t10(times, forces, td, hi_med, lo_n, wd)
                if t10_r is not None:
                    t10_rises.append(t10_r)
                if t10_f is not None:
                    t10_falls.append(t10_f)

    if not amps or min(len(c) for c in fall_curves) < n_win + 2:
        return None
    rise_ok = bool(rise_curves) and min(len(c) for c in rise_curves) >= n_win + 2

    def _med_curve(curves):
        length = min(len(c) for c in curves)
        return [_median([c[k] for c in curves]) for k in range(length)]

    fc = _med_curve(fall_curves)
    rc = _med_curve(rise_curves) if rise_ok else []
    p_dip = [_moving_mean_extremum(c, n_win, min) for c in fall_curves]
    p_over = [_moving_mean_extremum(c, n_win, max) for c in rise_curves] if rise_ok else []
    amp_m = _median(amps)
    sig_m = _median(sigmas) if sigmas else 0.0
    lim = max(0.03, 4.0 * sig_m / math.sqrt(n_win * len(amps)) / max(abs(amp_m), 1e-9))
    a_abs = [abs(x) for x in amps]

    out = {
        "dip": round(_moving_mean_extremum(fc, n_win, min), 5),
        "dip_se": round(_se(p_dip), 5) if _se(p_dip) is not None else None,
        "limit": round(lim, 5),
        "over": round(_moving_mean_extremum(rc, n_win, max), 5) if rise_ok else None,
        "over_se": round(_se(p_over), 5) if (rise_ok and _se(p_over) is not None) else None,
        "amp": round(amp_m, 4),
        "sigma": round(sig_m, 4),
        "snr": round(abs(amp_m) / sig_m, 1) if sig_m > 0.0 else None,
        "n": len(amps),
        "spread": round(max(a_abs) / max(min(a_abs), 1e-9), 3),
        "drift": round(_median(drifts), 4),
        "t10_rise": round(_median(t10_rises), 5) if t10_rises else None,
        "t10_fall": round(_median(t10_falls), 5) if t10_falls else None,
    }
    if area_pulses:
        n_ap = len(area_pulses)
        out["area"] = {
            "balance": round(sum(r + d for r, d in area_pulses) / n_ap, 4),
            "rise": round(sum(r for r, _ in area_pulses) / n_ap, 4),
            "fall": round(sum(d for _, d in area_pulses) / n_ap, 4),
            "pulses": [(round(r, 4), round(d, 4)) for r, d in area_pulses],
            "n": n_ap,
        }
    return out


def _floor_from_zero(dip0):
    if dip0 is not None and dip0 < 0.0:
        return 1.3 * (-dip0) + 0.01
    return 0.0


def _pool_segments(segments):
    by = {}
    for seg in segments:
        sc = seg.get("score")
        if sc and seg.get("pa") is not None:
            by.setdefault(round(float(seg["pa"]), 6), []).append(sc)
    pts = []
    for pa in sorted(by):
        rows = by[pa]
        n = sum(r["n"] for r in rows)

        def w_avg(key):
            vals = [(r[key], r["n"]) for r in rows if r.get(key) is not None]
            if not vals:
                return None
            return sum(v * w for v, w in vals) / max(1, sum(w for _, w in vals))

        def pooled_se(key):
            if any(r.get(key) is None for r in rows):
                return None
            return math.sqrt(sum(r[key] ** 2 for r in rows)) / len(rows)

        pts.append({
            "pa": pa,
            "n": n,
            "dip": w_avg("dip"),
            "dip_se": pooled_se("dip_se"),
            "limit": max(0.02, w_avg("limit") / math.sqrt(len(rows))),
            "over": w_avg("over"),
            "over_se": pooled_se("over_se"),
            "snr": w_avg("snr"),
            "drift": w_avg("drift") or 0.0,
            "spread": max(r["spread"] for r in rows),
        })
    return pts


def _area_series(segments, part="fall"):
    extract = {
        "both": lambda r, d: r + d,
        "fall": lambda r, d: d,
        "rise": lambda r, d: r,
    }[part]
    by = {}
    stages = {}
    for seg in segments:
        sc = seg.get("score")
        ar = sc.get("area") if sc else None
        if not ar or seg.get("pa") is None:
            continue
        pa = round(float(seg["pa"]), 6)
        by.setdefault(pa, []).extend(extract(r, d) for r, d in ar["pulses"])
        if seg.get("stage"):
            stages.setdefault(pa, set()).add(seg["stage"])
    aims = {pa for pa, st in stages.items() if st and st <= {"reference", "upper"}}
    return by, aims


def _select_area_points(by, aims):
    pas = sorted(by)
    pos = [p for p in pas if p > 0.0]
    base = pos if len(pos) >= 3 else pas
    if not aims or not any(p in aims for p in pas):
        return base
    c = _zero_crossing_ols(base, [sum(by[p]) / len(by[p]) for p in base])
    keep = {p for p in pas if p not in aims}
    if c is not None:
        keep |= {p for p in pas if p in aims and p > 0.0 and abs(p - c[0]) <= AREA_NEAR_S}
    keep_sorted = sorted(keep)
    return keep_sorted if len(keep_sorted) >= 3 else base


def fit_area_crossing(segments, part="fall", boot=BOOT_SAMPLES, seed=1):
    """Solve linear zero-crossing of normalized force-error area (PIRO-FALL/AREA/RISE)."""
    by, aims = _area_series(segments, part=part)
    use = _select_area_points(by, aims)
    out = {"k": None, "se": None, "r2": None, "used": use, "warnings": []}
    if len(use) < 2:
        out["why"] = "Not enough PA values for area fit"
        return out
    ys = [sum(by[p]) / len(by[p]) for p in use]
    c = _zero_crossing_ols(use, ys)
    if c is None:
        out["why"] = "Area error does not increase monotonically with PA"
        return out
    k, slope, intercept = c
    my = sum(ys) / len(ys)
    sst = sum((y - my) ** 2 for y in ys)
    sse = sum((y - intercept - slope * x) ** 2 for x, y in zip(use, ys))
    r2 = 1.0 - sse / sst if sst > 0.0 else 1.0
    out["r2"] = round(r2, 4)
    lo, hi = min(use), max(use)
    margin = max(0.003, 0.05 * abs(k))
    if k <= 0.0 or not (lo - margin <= k <= hi + margin):
        out["why"] = "Area crossing %.4f outside tested bracket [%.4f, %.4f]" % (k, lo, hi)
        return out

    # Uncertainty: max(analytic line SE, bootstrap over pulses, 0.0003 s floor)
    ses = [_se(by[p]) for p in use]
    known = [x for x in ses if x]
    pool_se = math.sqrt(sum(x * x for x in known) / len(known)) if known else 1.0
    ses = [max(x or pool_se, 0.5) for x in ses]
    res = [y - intercept - slope * x for x, y in zip(use, ys)]
    mx = sum(use) / len(use)
    sxx = sum((x - mx) ** 2 for x in use)
    sig = math.sqrt(sum(x * x for x in ses) / len(ses))
    dof = len(use) - 2
    if dof > 0:
        sig = max(sig, math.sqrt(sum(r * r for r in res) / dof))
    fit_se = sig * math.sqrt(1.0 / len(use) + (k - mx) ** 2 / max(sxx, 1e-15)) / abs(slope)
    chi2 = sum((r / e) ** 2 for r, e in zip(res, ses))

    rng = random.Random(seed)
    bs = []
    for _ in range(boot):
        by_s = [
            sum(by[p][rng.randrange(len(by[p]))] for _ in by[p]) / len(by[p])
            for p in use
        ]
        cc = _zero_crossing_ols(use, by_s)
        if cc is not None:
            bs.append(cc[0])
    bsd = None
    if len(bs) >= int(0.8 * boot) and len(bs) > 1:
        mb = sum(bs) / len(bs)
        bsd = math.sqrt(sum((x - mb) ** 2 for x in bs) / (len(bs) - 1))
    se = max(fit_se, bsd or 0.0, 0.0003)

    warnings = out["warnings"]
    if r2 < 0.95 and dof > 0 and chi2 > CHI99.get(dof, 1e9):
        warnings.append("Area curve not linear (R^2=%.2f)" % r2)
    above = sum(1 for p in by if k < p <= k + AREA_NEAR_S)
    below = sum(1 for p in by if k - AREA_NEAR_S <= p < k)
    if len(by) >= 4 and (above < 1 or below < 1):
        warnings.append("Crossing not tightly bracketed on both sides")

    out.update(k=round(k, 5), se=round(se, 5), slope=round(slope, 3), chi2=round(chi2, 2))
    return out


def fit_edge_threshold(segments):
    """PIRO-EDGE: highest PA before post-deceleration 40 ms dip exceeds noise limit."""
    pts = _pool_segments(segments)
    out = {"k": None, "se": None, "warnings": []}
    if len(pts) < 2:
        out["why"] = "Not enough PA values"
        return out
    zero = [p for p in pts if p["pa"] == 0.0]
    floor = _floor_from_zero(zero[0]["dip"]) if zero else 0.0
    ex = [-p["dip"] for p in pts]
    lim = [max(p["limit"], floor) for p in pts]
    bad = [e > l for e, l in zip(ex, lim)]
    first = None
    for i, b in enumerate(bad):
        if b and (i + 1 == len(bad) or bad[i + 1]):
            first = i
            break
    if first is None:
        out["why"] = "No deceleration dip up to PA %.3f" % pts[-1]["pa"]
        return out
    if first == 0:
        out["why"] = "Deceleration dip already present at lowest PA %.3f" % pts[0]["pa"]
        return out
    k_ok, k_bad = pts[first - 1]["pa"], pts[first]["pa"]
    gap = k_bad - k_ok
    reach = k_bad + max(0.012, 2.0 * gap)
    use = [i for i in range(first, len(pts)) if pts[i]["pa"] <= reach][:3]
    if pts[first - 1]["pa"] > 0.0:
        use = [first - 1] + use
    fit = None
    if len(use) >= 2:
        xs = [pts[i]["pa"] for i in use]
        ys = [ex[i] for i in use]
        ws = [1.0 / max(pts[i].get("dip_se") or 0.02, SE_FLOOR) ** 2 for i in use]
        fit = _weighted_line(xs, ys, ws)
        if fit and fit[1] <= 0.0:
            fit = None
    if fit is not None:
        a, b, va, vb, cab, chi2 = fit
        k = -a / b
        var = (va + k * k * vb + 2.0 * k * cab) / (b * b)
        dof = len(use) - 2
        if dof > 0 and chi2 / dof > 1.0:
            var *= chi2 / dof
        se = math.sqrt(max(var, 0.0))
    else:
        e0, e1 = ex[first - 1], ex[first]
        k = k_ok + gap * (-e0 / (e1 - e0)) if e1 > e0 else 0.5 * (k_ok + k_bad)
        se = gap / math.sqrt(12.0)
    lo = max(0.0, k_ok - gap)
    if not (lo <= k <= k_bad):
        k = min(max(k, lo), k_bad)
        se = max(se, gap / math.sqrt(12.0))
    se = max(se, 0.15 * gap, 0.0002)
    out.update(k=round(k, 5), se=round(se, 5), k_ok=k_ok, k_bad=k_bad)
    return out


def estimate_timing_offset(segments):
    """Estimate sensor + melt transport delay (s) from crispest edges' 10% crossings.

    Can be slightly negative when Klipper's PA smoothing initiates extruder motion
    before the nominal speed-change midpoint; clamped to +/- MAX_TIME_OFFSET_S.
    """
    vals = []
    for key in ("t10_rise", "t10_fall"):
        rows = [
            seg["score"][key]
            for seg in segments
            if seg.get("score") and seg["score"].get(key) is not None and seg.get("pa", 0.0) > 0.0
        ]
        if rows:
            rows.sort()
            best = rows[: max(1, len(rows) // 3)]
            vals.append(_median(best))
    if not vals:
        return None
    est = sum(vals) / len(vals)
    return round(min(max(est, -MAX_TIME_OFFSET_S), MAX_TIME_OFFSET_S), 5)


def evaluate_run(segments, mode="fall", boot=BOOT_SAMPLES):
    """Evaluate all calibration rules on collected segments and grade the result."""
    if mode not in VALID_MODES:
        raise ValueError("Unsupported PA calibration mode: %s" % (mode,))
    fall = fit_area_crossing(segments, part="fall", boot=boot)
    rise = fit_area_crossing(segments, part="rise", boot=boot)
    both = fit_area_crossing(segments, part="both", boot=boot)
    edge = fit_edge_threshold(segments)
    time_offset = estimate_timing_offset(segments)

    selected = {"fall": fall, "area": both, "edge": edge}[mode]
    pa = selected.get("k")
    unc = selected.get("se")
    warnings = list(selected.get("warnings", []))

    push_pa = rise.get("k")
    pull_pa = fall.get("k")
    gap_pct = None
    if push_pa and pull_pa and pull_pa > 0.0:
        gap_pct = round(100.0 * (push_pa / pull_pa - 1.0), 2)

    grade = None
    if pa is not None and unc is not None:
        lvl = 0 if unc <= max(0.0015, 0.04 * pa) else (
            1 if unc <= max(0.0030, 0.08 * pa) else 2
        )
        lvl = min(2, lvl + len(warnings))
        grade = ("good", "fair", "poor")[lvl]

    return {
        "mode": mode,
        "pa": round(pa, 5) if pa is not None else None,
        "unc": round(unc, 5) if unc is not None else None,
        "grade": grade,
        "why": selected.get("why"),
        "warnings": warnings,
        "pull_pa": pull_pa,
        "push_pa": push_pa,
        "area_pa": both.get("k"),
        "edge_pa": edge.get("k"),
        "push_pull_gap_pct": gap_pct,
        "timing_offset_s": time_offset,
        "values_tested": len(segments),
    }


def choose_next_pa(
    segments,
    mode="fall",
    pa_max=0.10,
    upper_step=0.02,
    pa_limit=0.20,
    max_values=7,
):
    """Adaptive search planner returning ``(next_pa, stage)`` or ``(None, 'done')``."""
    if len(segments) >= max_values:
        return None, "done"
    tested = [round(float(s["pa"]), 6) for s in segments if s.get("pa") is not None]
    if not tested:
        return 0.0, "reference"

    part = "fall" if mode == "fall" else "both"
    by, _ = _area_series(segments, part=part)

    # Ensure at least one upper point with positive area (overshoot/dip)
    pos_vals = [p for p, vals in by.items() if p > 0.0 and (sum(vals) / len(vals)) > 0.0]
    if not pos_vals:
        hi = max(tested)
        nxt = pa_max if hi < pa_max - 1e-6 else hi + upper_step
        if nxt > pa_limit + 1e-6:
            return None, "limit_reached"
        return round(nxt, 5), "upper"

    # Estimate current crossing and place bracketing points within AREA_NEAR_S
    fit = fit_area_crossing(segments, part=part, boot=60)
    est = fit.get("k")
    if est is None:
        # Linear interpolation between highest negative and lowest positive
        negs = sorted(p for p, vals in by.items() if (sum(vals) / len(vals)) <= 0.0)
        lo_p = negs[-1] if negs else 0.0
        hi_p = min(pos_vals)
        est = 0.5 * (lo_p + hi_p)

    above = sum(1 for p in tested if est < p <= est + AREA_NEAR_S)
    below = sum(1 for p in tested if est - AREA_NEAR_S <= p < est)
    if above >= 2 and below >= 2:
        return None, "done"

    # Prefer the side with fewer points; if tied, test higher side first
    sign = 1.0 if above <= below else -1.0
    offsets = AREA_OFFSETS if (above + below) == 0 else AREA_OFFSETS_2ND
    for sgn in (sign, -sign):
        for off in offsets:
            cand = round(est + sgn * off, 4)
            if cand <= 0.001 or cand > pa_limit:
                continue
            if all(abs(cand - p) >= AREA_MIN_GAP_S for p in tested):
                return cand, "refine"
    return None, "done"


######################################################################
# Multi-flow nonlinear power-law PA fitting (no Klipper deps)
######################################################################

def eval_power_law_pa(
    velocity,
    k0,
    exponent,
    v_ref,
    eps_frac=PA_POWER_LAW_EPS_FRAC,
):
    """Evaluate C^1-smooth regularized power-law PA displacement E_pa(v) [mm].

    Matches pressure_advance_power_law_model_func() in klippy/chelper/kin_extruder.c:
        E_pa(v) = k0 * v * ((v^2 + v_eps^2) / (v_ref^2 + v_eps^2)) ** ((n - 1) / 2)
    with v_eps = eps_frac * v_ref. Exact linear limit k0 * v at n = 1.
    """
    if not k0 or velocity == 0.0:
        return 0.0
    if exponent == 1.0 or v_ref <= 0.0:
        return k0 * velocity
    v_eps = eps_frac * v_ref
    v_eps2 = v_eps * v_eps
    ratio = (velocity * velocity + v_eps2) / (v_ref * v_ref + v_eps2)
    return k0 * velocity * (ratio ** (0.5 * (exponent - 1.0)))


def predict_effective_pa(
    v_fast,
    k0,
    exponent,
    v_ref,
    v_slow=0.0,
    eps_frac=PA_POWER_LAW_EPS_FRAC,
):
    """Predict effective linear PA measured across a step from v_slow to v_fast [s].

    When v_slow == 0, reduces to the point secant E_pa(v_fast) / v_fast.
    When v_slow > 0 (load-cell pulse step between slow_flow and fast_flow),
    equals the exact stored-volume secant (E_pa(v_fast) - E_pa(v_slow)) / (v_fast - v_slow).
    """
    dv = v_fast - v_slow
    if dv <= 1e-12:
        return k0
    e_hi = eval_power_law_pa(v_fast, k0, exponent, v_ref, eps_frac=eps_frac)
    e_lo = (
        eval_power_law_pa(v_slow, k0, exponent, v_ref, eps_frac=eps_frac)
        if v_slow > 0.0
        else 0.0
    )
    return (e_hi - e_lo) / dv


def format_pa_command(
    extruder_name="extruder",
    model="linear",
    advance=0.0,
    exponent=None,
    velocity=None,
    time_offset=None,
):
    """Format a ready-to-paste Kalico SET_PRESSURE_ADVANCE command."""
    if model == "power_law":
        exp_val = 1.0 if exponent is None else float(exponent)
        vel_val = 5.0 if velocity is None else float(velocity)
        cmd = (
            "SET_PRESSURE_ADVANCE EXTRUDER=%s MODEL=power_law"
            " ADVANCE=%.5f EXPONENT=%.4f VELOCITY=%.4f"
            % (extruder_name, float(advance), exp_val, vel_val)
        )
    else:
        cmd = (
            "SET_PRESSURE_ADVANCE EXTRUDER=%s MODEL=linear ADVANCE=%.5f"
            % (extruder_name, float(advance))
        )
    if time_offset is not None:
        cmd += " TIME_OFFSET=%.5f" % (float(time_offset),)
    return cmd


def fit_multi_flow_pa(
    points,
    v_ref=None,
    filament_area=DEFAULT_FILAMENT_AREA_MM2,
    min_exponent=PA_POWER_LAW_MIN_EXP,
    max_exponent=PA_POWER_LAW_MAX_EXP,
    extruder_name="extruder",
    time_offset=None,
    eps_frac=PA_POWER_LAW_EPS_FRAC,
):
    """Fit both linear and C^1 regularized power-law PA models to multi-flow sweeps.

    Each element in ``points`` is a dict containing:
      - ``v_fast`` (filament velocity in mm/s) OR ``fast_flow`` / ``flow_mm3_s`` (mm^3/s)
      - optional ``v_slow`` (mm/s) OR ``slow_flow`` (mm^3/s), default 0.0
      - ``pa`` (measured effective PA in seconds)
      - optional ``se`` or ``unc`` (standard error in seconds)

    Uses variable-projection weighted least squares (exact closed-form k0(n) +
    coarse grid + golden-section search over n in [min_exponent, max_exponent])
    and emits ready-to-paste SET_PRESSURE_ADVANCE commands for both models.
    """
    area = max(float(filament_area), 1e-6)
    parsed = []
    for pt in points:
        pa_val = pt.get("pa")
        if pa_val is None:
            continue
        pa_val = float(pa_val)
        if pa_val <= 0.0:
            continue
        if pt.get("v_fast") is not None:
            v_fast = float(pt["v_fast"])
        elif pt.get("fast_flow") is not None:
            v_fast = float(pt["fast_flow"]) / area
        elif pt.get("flow_mm3_s") is not None:
            v_fast = float(pt["flow_mm3_s"]) / area
        else:
            continue
        if pt.get("v_slow") is not None:
            v_slow = max(0.0, float(pt["v_slow"]))
        elif pt.get("slow_flow") is not None:
            v_slow = max(0.0, float(pt["slow_flow"]) / area)
        else:
            v_slow = 0.0
        if v_fast <= max(v_slow, 0.0):
            continue
        se = pt.get("se")
        if se is None:
            se = pt.get("unc")
        if se is not None and float(se) > 0.0:
            w = 1.0 / max(float(se), 0.0005) ** 2
        else:
            w = 1.0
        parsed.append((v_slow, v_fast, pa_val, w))

    warnings = []
    if not parsed:
        return {
            "n_points": 0,
            "why": "No valid multi-flow PA measurements to fit",
            "linear": None,
            "power_law": None,
            "recommended_model": None,
            "recommended_command": None,
            "warnings": warnings,
        }

    v_fasts = [p[1] for p in parsed]
    pas = [p[2] for p in parsed]
    ws = [p[3] for p in parsed]
    w_sum = sum(ws)

    if v_ref is None:
        v_ref_val = math.exp(sum(math.log(v) for v in v_fasts) / len(v_fasts))
    else:
        v_ref_val = float(v_ref)
        if v_ref_val <= 0.0:
            raise ValueError("v_ref must be positive")

    # 1. Weighted linear fit (constant PA, n = 1.0)
    k_lin = sum(w * pa for w, pa in zip(ws, pas)) / w_sum
    lin_res = [pa - k_lin for pa in pas]
    lin_rmse = math.sqrt(sum(r * r for r in lin_res) / len(parsed))
    lin_max_err = max(abs(r) for r in lin_res)

    # 2. Variable-projection weighted power-law fit over n in [min_exp, max_exp]
    lo_n = max(0.205, float(min_exponent))
    hi_n = min(1.0, float(max_exponent))
    if lo_n > hi_n:
        lo_n = hi_n

    def _eval_n(exp_n):
        phis = [
            predict_effective_pa(v_f, 1.0, exp_n, v_ref_val, v_slow=v_s, eps_frac=eps_frac)
            for v_s, v_f, _, _ in parsed
        ]
        num = sum(w * phi * pa for w, phi, pa in zip(ws, phis, pas))
        den = sum(w * phi * phi for w, phi in zip(ws, phis))
        k0 = max(0.0, num / den) if den > 1e-18 else k_lin
        preds = [k0 * phi for phi in phis]
        wsse = sum(w * (pa - pr) ** 2 for w, pa, pr in zip(ws, pas, preds))
        return wsse, k0, preds

    distinct_v = sorted(set(round(v, 4) for v in v_fasts))
    if len(distinct_v) < 2:
        warnings.append("Need at least 2 distinct flows for power-law exponent fit")
        best_n = 1.0
        _, best_k0, best_preds = _eval_n(1.0)
    else:
        n_grid = 80
        grid = [
            lo_n + (hi_n - lo_n) * i / n_grid for i in range(n_grid + 1)
        ]
        best_idx = 0
        best_wsse = float("inf")
        for idx, cand_n in enumerate(grid):
            wsse, _, _ = _eval_n(cand_n)
            if wsse < best_wsse:
                best_wsse = wsse
                best_idx = idx
        a = grid[max(0, best_idx - 1)]
        b = grid[min(len(grid) - 1, best_idx + 1)]
        inv_phi = 0.5 * (math.sqrt(5.0) - 1.0)
        c = b - inv_phi * (b - a)
        d = a + inv_phi * (b - a)
        fc = _eval_n(c)[0]
        fd = _eval_n(d)[0]
        for _ in range(42):
            if fc < fd:
                b, d, fd = d, c, fc
                c = b - inv_phi * (b - a)
                fc = _eval_n(c)[0]
            else:
                a, c, fc = c, d, fd
                d = a + inv_phi * (b - a)
                fd = _eval_n(d)[0]
        cand_best = 0.5 * (a + b)
        # Check exact endpoints alongside interior optimum
        best_n = cand_best
        best_wsse, best_k0, best_preds = _eval_n(cand_best)
        for edge_n in (lo_n, hi_n):
            wsse_e, k0_e, preds_e = _eval_n(edge_n)
            if wsse_e <= best_wsse:
                best_wsse, best_k0, best_preds = wsse_e, k0_e, preds_e
                best_n = edge_n

    pl_res = [pa - pr for pa, pr in zip(pas, best_preds)]
    pl_rmse = math.sqrt(sum(r * r for r in pl_res) / len(parsed))
    pl_max_err = max(abs(r) for r in pl_res)
    mean_pa = sum(pas) / len(pas)
    sst = sum((pa - mean_pa) ** 2 for pa in pas)
    pl_r2 = (1.0 - sum(r * r for r in pl_res) / sst) if sst > 1e-15 else 1.0
    rmse_red_pct = (
        100.0 * (1.0 - pl_rmse / lin_rmse) if lin_rmse > 1e-12 else 0.0
    )

    flow_ratio = max(v_fasts) / max(min(v_fasts), 1e-9)
    if flow_ratio < 1.5 and len(distinct_v) >= 2:
        warnings.append("Narrow flow sweep range (ratio %.2fx)" % (flow_ratio,))

    use_power_law = (
        len(distinct_v) >= 2
        and flow_ratio >= 1.4
        and best_n < 0.97
        and lin_rmse > 0.0005
        and pl_rmse < 0.75 * lin_rmse
    )
    recommended_model = "power_law" if use_power_law else "linear"

    lin_cmd = format_pa_command(
        extruder_name=extruder_name,
        model="linear",
        advance=k_lin,
        time_offset=time_offset,
    )
    pl_cmd = format_pa_command(
        extruder_name=extruder_name,
        model="power_law",
        advance=best_k0,
        exponent=best_n,
        velocity=v_ref_val,
        time_offset=time_offset,
    )

    linear_fit = {
        "model": "linear",
        "pressure_advance": round(k_lin, 5),
        "rmse": round(lin_rmse, 6),
        "max_err": round(lin_max_err, 6),
        "command": lin_cmd,
    }
    power_law_fit = {
        "model": "power_law",
        "pressure_advance": round(best_k0, 5),
        "power_law_exponent": round(best_n, 4),
        "linearization_velocity": round(v_ref_val, 4),
        "rmse": round(pl_rmse, 6),
        "max_err": round(pl_max_err, 6),
        "r2": round(pl_r2, 4),
        "rmse_reduction_pct": round(rmse_red_pct, 1),
        "command": pl_cmd,
    }
    return {
        "n_points": len(parsed),
        "linear": linear_fit,
        "power_law": power_law_fit,
        "recommended_model": recommended_model,
        "recommended_command": pl_cmd if use_power_law else lin_cmd,
        "warnings": warnings,
    }


######################################################################
# Kalico Host Module
######################################################################

class PALoadCellCalibrate:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.name = config.get_name()
        self.load_cell_name = config.get("load_cell", "load_cell_probe")
        self.extruder_name = config.get("extruder", "extruder")
        self.mode = config.getchoice("mode", {m: m for m in VALID_MODES}, default="fall")
        self.method = config.getchoice("method", {m: m for m in VALID_METHODS}, default="push")
        self.fast_flow = config.getfloat("fast_flow", 12.0, above=0.5, maxval=100.0)
        self.slow_flow = config.getfloat("slow_flow", 1.8, above=0.1, maxval=50.0)
        self.fast_time = config.getfloat("fast_time", 0.6, above=0.15, maxval=5.0)
        self.slow_time = config.getfloat("slow_time", 1.0, above=0.20, maxval=5.0)
        self.cycles = config.getint("cycles", 10, minval=3, maxval=30)
        self.test_accel = config.getfloat("test_accel", 5000.0, above=100.0)
        self.line_length = config.getfloat("line_length", 30.0, above=5.0, maxval=200.0)
        self.line_axis = config.getchoice("line_axis", {"X": "X", "Y": "Y", "x": "X", "y": "Y"}, default="Y")
        self.pa_max = config.getfloat("pa_max", 0.10, above=0.005, maxval=1.0)
        self.upper_step = config.getfloat("upper_step", 0.02, above=0.002, maxval=0.2)
        self.pa_limit = config.getfloat("pa_limit", 0.20, above=0.01, maxval=1.5)
        self.max_values = config.getint("max_values", 7, minval=3, maxval=14)
        self.prime_length = config.getfloat("prime_length", 20.0, minval=0.0, maxval=150.0)
        self.prime_flow = config.getfloat("prime_flow", 12.0, above=0.5, maxval=100.0)
        self.min_temp = config.getfloat("min_temp", 200.0, minval=150.0, maxval=350.0)
        self.fail_pa = config.getfloat("fail_pa", 0.02, minval=0.0, maxval=0.5)
        self.reuse_hours = config.getfloat("reuse_hours", 0.0, minval=0.0, maxval=720.0)
        self.apply_time_offset = config.getboolean("apply_time_offset", False)
        self.area_window = config.getfloat("area_window", AREA_WINDOW_S, above=0.05, maxval=0.5)

        self.last_result = None
        self._cache = {}  # key -> (monotonic_time, result_dict)

        gcode = self.printer.lookup_object("gcode")
        gcode.register_command(
            "PA_LOADCELL_CALIBRATE",
            self.cmd_PA_LOADCELL_CALIBRATE,
            desc=self.cmd_PA_LOADCELL_CALIBRATE_help,
        )
        gcode.register_command(
            "PA_LOADCELL_CACHE_CLEAR",
            self.cmd_PA_LOADCELL_CACHE_CLEAR,
            desc="Clear cached PA_LOADCELL_CALIBRATE results",
        )

    def _resolve_load_cell(self):
        obj = self.printer.lookup_object(self.load_cell_name, None)
        if obj is None:
            for fallback in ("load_cell_probe", "load_cell"):
                obj = self.printer.lookup_object(fallback, None)
                if obj is not None:
                    break
        if obj is None:
            raise self.printer.command_error(
                "pa_loadcell_calibrate: could not find load cell '%s'"
                % (self.load_cell_name,)
            )
        lc = getattr(obj, "_load_cell", obj)
        if not hasattr(lc, "get_collector"):
            raise self.printer.command_error(
                "pa_loadcell_calibrate: object '%s' has no get_collector()"
                % (self.load_cell_name,)
            )
        return lc

    def _get_extruder_and_stepper(self):
        ext = self.printer.lookup_object(self.extruder_name, None)
        if ext is None or getattr(ext, "extruder_stepper", None) is None:
            raise self.printer.command_error(
                "pa_loadcell_calibrate: extruder '%s' not found"
                % (self.extruder_name,)
            )
        return ext, ext.extruder_stepper

    def _cache_key(self, filament, target_temp, fast_flow, mode, method, smooth_time):
        return (
            filament.strip().lower(),
            round(float(target_temp)),
            round(float(fast_flow), 2),
            mode,
            method,
            round(float(smooth_time), 4),
        )

    def _extract_force_series(self, samples):
        # SampleStructure: [time, force_g, counts, tare_counts, ...]
        ts = []
        fs = []
        for s in samples:
            val = s[1] if s[1] is not None else float(s[2])
            ts.append(float(s[0]))
            fs.append(float(val))
        return ts, fs

    def _run_push_segment(
        self,
        toolhead,
        gcode,
        ext,
        load_cell,
        pa_k,
        fast_flow,
        slow_flow,
        fast_time,
        slow_time,
        cycles,
        test_accel,
        line_length,
        smooth_time,
    ):
        area = getattr(ext, "filament_area", DEFAULT_FILAMENT_AREA_MM2)
        v_fast = fast_flow / area
        v_slow = slow_flow / area
        # Match ramp duration of an XY line at test_accel with same filament/mm
        max_xs = getattr(ext, "max_extrude_ratio", 0.25) * area
        e_per_mm = min(max_xs * 0.85, fast_flow / max(line_length, 1.0))
        v_xy_fast = v_fast / max(e_per_mm, 1e-4)
        v_xy_slow = v_slow / max(e_per_mm, 1e-4)
        ramp_t = max(0.005, abs(v_xy_fast - v_xy_slow) / max(test_accel, 100.0))

        # Keep Kalico PA smoothing active while applying PA waveform directly in E moves
        gcode.run_script_from_command(
            "SET_PRESSURE_ADVANCE EXTRUDER=%s MODEL=linear ADVANCE=%.7f SMOOTH_TIME=%.4f"
            % (self.extruder_name, PUSH_TINY_PA_S, smooth_time)
        )
        toolhead.wait_moves()
        t_start = toolhead.get_last_move_time()
        collector = load_cell.get_collector()
        collector.start_collecting(min_time=t_start)

        markers = []
        orig_vel = getattr(ext, "max_e_velocity", None)
        orig_acc = getattr(ext, "max_e_accel", None)
        orig_dist = getattr(ext, "max_e_dist", None)
        orig_mcr = getattr(toolhead, "min_cruise_ratio", None)
        try:
            if orig_vel is not None:
                ext.max_e_velocity = max(orig_vel, PUSH_TEMP_E_VEL)
            if orig_acc is not None:
                ext.max_e_accel = max(orig_acc, PUSH_TEMP_E_ACCEL)
            if orig_dist is not None:
                ext.max_e_dist = max(orig_dist, 1000.0)
            if orig_mcr is not None:
                toolhead.min_cruise_ratio = 0.0

            def _move_e(de, dt):
                if abs(de) <= 1e-9 or dt <= 0.0:
                    return
                pos = list(toolhead.get_position())
                pos[3] += de
                speed = abs(de) / dt
                toolhead.move(pos, speed)

            # Lead-in slow leg
            t0 = toolhead.get_last_move_time()
            _move_e(v_slow * slow_time, slow_time)
            t1 = toolhead.get_last_move_time()
            markers.append({"name": "slow", "t0": t0, "t1": t1})

            for _ in range(cycles):
                # Ramp slow -> fast
                tu_a = toolhead.get_last_move_time()
                for dt, de in build_push_ramp_segments(v_slow, v_fast, ramp_t, pa_k):
                    _move_e(de, dt)
                tu_b = toolhead.get_last_move_time()
                tu_mid = 0.5 * (tu_a + tu_b)

                # Fast cruise
                _move_e(v_fast * fast_time, fast_time)

                # Ramp fast -> slow
                td_a = toolhead.get_last_move_time()
                for dt, de in build_push_ramp_segments(v_fast, v_slow, ramp_t, pa_k):
                    _move_e(de, dt)
                td_b = toolhead.get_last_move_time()
                td_mid = 0.5 * (td_a + td_b)
                markers.append({"name": "fast", "t0": tu_mid, "t1": td_mid})

                # Slow recovery
                _move_e(v_slow * slow_time, slow_time)
                ts_end = toolhead.get_last_move_time()
                markers.append({"name": "slow", "t0": td_mid, "t1": ts_end})

            t_end = toolhead.get_last_move_time()
            toolhead.wait_moves()
            samples, errors = collector.collect_until(t_end + 0.05)
        finally:
            if collector.is_started:
                collector.stop_collecting()
            if orig_vel is not None:
                ext.max_e_velocity = orig_vel
            if orig_acc is not None:
                ext.max_e_accel = orig_acc
            if orig_dist is not None:
                ext.max_e_dist = orig_dist
            if orig_mcr is not None:
                toolhead.min_cruise_ratio = orig_mcr

        if errors:
            logging.warning("pa_loadcell_calibrate: sensor errors=%s", errors)
        ts, fs = self._extract_force_series(samples)
        return compute_pulse_score(
            ts,
            fs,
            markers,
            smooth_time=smooth_time,
            skip_first=True,
            area_window=self.area_window,
        )

    def _run_line_segment(
        self,
        toolhead,
        gcode,
        ext,
        load_cell,
        pa_k,
        fast_flow,
        slow_flow,
        fast_time,
        slow_time,
        cycles,
        test_accel,
        line_length,
        line_axis,
        smooth_time,
    ):
        area = getattr(ext, "filament_area", DEFAULT_FILAMENT_AREA_MM2)
        v_fast = fast_flow / area
        v_slow = slow_flow / area
        max_xs = getattr(ext, "max_extrude_ratio", 0.25) * area
        e_per_mm = min(max_xs * 0.85, (v_fast * fast_time) / max(line_length, 1.0))
        v_xy_fast = v_fast / max(e_per_mm, 1e-4)
        v_xy_slow = v_slow / max(e_per_mm, 1e-4)
        ax_idx = 0 if line_axis == "X" else 1

        gcode.run_script_from_command(
            "SET_PRESSURE_ADVANCE EXTRUDER=%s MODEL=linear ADVANCE=%.5f SMOOTH_TIME=%.4f"
            % (self.extruder_name, pa_k, smooth_time)
        )
        toolhead.wait_moves()
        t_start = toolhead.get_last_move_time()
        collector = load_cell.get_collector()
        collector.start_collecting(min_time=t_start)

        markers = []
        orig_accel = getattr(toolhead, "max_accel", None)
        orig_mcr = getattr(toolhead, "min_cruise_ratio", None)
        start_pos = list(toolhead.get_position())
        direction = 1.0
        try:
            if orig_accel is not None:
                toolhead.max_accel = min(orig_accel, test_accel)
            if orig_mcr is not None:
                toolhead.min_cruise_ratio = 0.0

            def _step_leg(dist_xy, speed_xy):
                pos = list(toolhead.get_position())
                pos[ax_idx] += direction * dist_xy
                pos[3] += abs(dist_xy) * e_per_mm
                toolhead.move(pos, speed_xy)

            # Lead-in slow leg
            d_slow_half = min(line_length * 0.5, v_xy_slow * slow_time * 0.5)
            d_fast = min(line_length, v_xy_fast * fast_time)
            t0 = toolhead.get_last_move_time()
            _step_leg(d_slow_half, v_xy_slow)
            t1 = toolhead.get_last_move_time()
            markers.append({"name": "slow", "t0": t0, "t1": t1})

            for _ in range(cycles):
                direction = -direction
                tu = toolhead.get_last_move_time()
                _step_leg(d_fast, v_xy_fast)
                td = toolhead.get_last_move_time()
                markers.append({"name": "fast", "t0": tu, "t1": td})

                direction = -direction
                _step_leg(d_slow_half, v_xy_slow)
                _step_leg(d_slow_half, v_xy_slow)
                ts_end = toolhead.get_last_move_time()
                markers.append({"name": "slow", "t0": td, "t1": ts_end})

            t_end = toolhead.get_last_move_time()
            # Return XY to starting position
            ret = list(toolhead.get_position())
            ret[ax_idx] = start_pos[ax_idx]
            toolhead.move(ret, v_xy_fast)
            toolhead.wait_moves()
            samples, errors = collector.collect_until(t_end + 0.05)
        finally:
            if collector.is_started:
                collector.stop_collecting()
            if orig_accel is not None:
                toolhead.max_accel = orig_accel
            if orig_mcr is not None:
                toolhead.min_cruise_ratio = orig_mcr

        if errors:
            logging.warning("pa_loadcell_calibrate: sensor errors=%s", errors)
        ts, fs = self._extract_force_series(samples)
        return compute_pulse_score(
            ts,
            fs,
            markers,
            smooth_time=smooth_time,
            skip_first=True,
            area_window=self.area_window,
        )

    def _apply_pa(
        self,
        gcode,
        pa_val,
        time_offset=None,
        apply_offset=False,
        model=None,
        exponent=None,
        velocity=None,
    ):
        if model == "power_law":
            cmd = format_pa_command(
                extruder_name=self.extruder_name,
                model="power_law",
                advance=pa_val,
                exponent=exponent,
                velocity=velocity,
                time_offset=time_offset if apply_offset else None,
            )
        elif model == "linear":
            cmd = format_pa_command(
                extruder_name=self.extruder_name,
                model="linear",
                advance=pa_val,
                time_offset=time_offset if apply_offset else None,
            )
        else:
            cmd = "SET_PRESSURE_ADVANCE EXTRUDER=%s ADVANCE=%.5f" % (
                self.extruder_name,
                pa_val,
            )
            if apply_offset and time_offset is not None:
                cmd += " TIME_OFFSET=%.5f" % (time_offset,)
        gcode.run_script_from_command(cmd)

    def _snapshot_pa_state(self, es):
        pa_model = getattr(es, "pa_model", None)
        model_name = getattr(pa_model, "name", None)
        return {
            "model": model_name,
            "pressure_advance": getattr(pa_model, "pressure_advance", 0.0),
            "power_law_exponent": getattr(pa_model, "power_law_exponent", 1.0),
            "linearization_velocity": getattr(
                pa_model, "linearization_velocity", 5.0
            ),
            "time_offset": getattr(es, "pressure_advance_time_offset", 0.0),
        }

    def _restore_pa_state(self, gcode, snap):
        if snap.get("model") == "power_law":
            self._apply_pa(
                gcode,
                snap["pressure_advance"],
                snap["time_offset"],
                apply_offset=True,
                model="power_law",
                exponent=snap["power_law_exponent"],
                velocity=snap["linearization_velocity"],
            )
        else:
            self._apply_pa(
                gcode,
                snap["pressure_advance"],
                snap["time_offset"],
                apply_offset=True,
            )

    def _run_single_flow_sweep(
        self,
        toolhead,
        gcode,
        ext,
        load_cell,
        mode,
        method,
        fast_flow,
        slow_flow,
        fast_time,
        slow_time,
        cycles,
        test_accel,
        line_length,
        line_axis,
        smooth_time,
        pa_max,
        upper_step,
        pa_limit,
        max_values,
    ):
        segments = []
        while True:
            cand_pa, stage = choose_next_pa(
                segments,
                mode=mode,
                pa_max=pa_max,
                upper_step=upper_step,
                pa_limit=pa_limit,
                max_values=max_values,
            )
            if cand_pa is None:
                break
            if method == "line":
                score = self._run_line_segment(
                    toolhead,
                    gcode,
                    ext,
                    load_cell,
                    cand_pa,
                    fast_flow,
                    slow_flow,
                    fast_time,
                    slow_time,
                    cycles,
                    test_accel,
                    line_length,
                    line_axis,
                    smooth_time,
                )
            else:
                score = self._run_push_segment(
                    toolhead,
                    gcode,
                    ext,
                    load_cell,
                    cand_pa,
                    fast_flow,
                    slow_flow,
                    fast_time,
                    slow_time,
                    cycles,
                    test_accel,
                    line_length,
                    smooth_time,
                )
            segments.append({"pa": cand_pa, "stage": stage, "score": score})
        return evaluate_run(segments, mode=mode)

    def _parse_flows(self, gcmd, slow_flow):
        raw = gcmd.get("FLOWS", None)
        if raw is None or not str(raw).strip():
            return None
        flows = []
        for tok in str(raw).split(","):
            tok = tok.strip()
            if not tok:
                continue
            try:
                val = float(tok)
            except ValueError:
                raise gcmd.error("Invalid FLOWS entry '%s'" % (tok,))
            if val <= slow_flow:
                raise gcmd.error(
                    "Each flow in FLOWS (%.2f) must exceed SLOW_FLOW (%.2f)"
                    % (val, slow_flow)
                )
            flows.append(val)
        if not flows:
            return None
        return sorted(set(round(f, 3) for f in flows))

    cmd_PA_LOADCELL_CALIBRATE_help = (
        "Calibrate pressure advance (linear or nonlinear power_law) using a load cell"
    )

    def cmd_PA_LOADCELL_CALIBRATE(self, gcmd):
        mode = gcmd.get("MODE", self.mode).strip().lower()
        if mode not in VALID_MODES:
            raise gcmd.error("Invalid MODE '%s' (expected %s)" % (mode, VALID_MODES))
        method = gcmd.get("METHOD", self.method).strip().lower()
        if method not in VALID_METHODS:
            raise gcmd.error("Invalid METHOD '%s' (expected %s)" % (method, VALID_METHODS))
        pa_model_pref = gcmd.get("PA_MODEL", "auto").strip().lower()
        if pa_model_pref not in VALID_PA_MODELS:
            raise gcmd.error(
                "Invalid PA_MODEL '%s' (expected %s)"
                % (pa_model_pref, VALID_PA_MODELS)
            )
        fast_flow = gcmd.get_float("FAST_FLOW", self.fast_flow, above=0.5)
        slow_flow = gcmd.get_float("SLOW_FLOW", self.slow_flow, above=0.1)
        flows = self._parse_flows(gcmd, slow_flow)
        if flows is None and slow_flow >= fast_flow:
            raise gcmd.error("SLOW_FLOW must be less than FAST_FLOW")
        if flows is not None and len(flows) == 1:
            fast_flow = flows[0]
            flows = None
        fast_time = gcmd.get_float("FAST_TIME", self.fast_time, above=0.15)
        slow_time = gcmd.get_float("SLOW_TIME", self.slow_time, above=0.20)
        cycles = gcmd.get_int("CYCLES", self.cycles, minval=3, maxval=30)
        test_accel = gcmd.get_float("TEST_ACCEL", self.test_accel, above=100.0)
        line_length = gcmd.get_float("LINE_LENGTH", self.line_length, above=5.0)
        line_axis = gcmd.get("LINE_AXIS", self.line_axis).strip().upper()
        if line_axis not in ("X", "Y"):
            raise gcmd.error("Invalid LINE_AXIS '%s' (expected X or Y)" % (line_axis,))
        pa_max = gcmd.get_float("PA_MAX", self.pa_max, above=0.005)
        upper_step = gcmd.get_float("UPPER_STEP", self.upper_step, above=0.002)
        pa_limit = gcmd.get_float("PA_LIMIT", self.pa_limit, above=pa_max)
        max_values = gcmd.get_int("MAX_VALUES", self.max_values, minval=3, maxval=14)
        filament = gcmd.get("FILAMENT", "").strip()
        reuse_hours = gcmd.get_float("REUSE_HOURS", self.reuse_hours, minval=0.0)
        apply_result = bool(gcmd.get_int("APPLY", 0, minval=0, maxval=1))
        apply_offset = bool(
            gcmd.get_int("APPLY_TIME_OFFSET", int(self.apply_time_offset), minval=0, maxval=1)
        )
        fail_pa = gcmd.get_float("FAIL_PA", self.fail_pa, minval=0.0)

        toolhead = self.printer.lookup_object("toolhead")
        gcode = self.printer.lookup_object("gcode")
        ext, es = self._get_extruder_and_stepper()
        load_cell = self._resolve_load_cell()

        heater = ext.get_heater()
        cur_temp, target_temp = heater.get_temp(self.printer.get_reactor().monotonic())
        if cur_temp < self.min_temp:
            msg = "Nozzle temp %.1fC below min_temp %.1fC" % (cur_temp, self.min_temp)
            if apply_result:
                gcmd.respond_info("PA_LOADCELL_CALIBRATE: %s; applying FAIL_PA=%.4f" % (msg, fail_pa))
                self._apply_pa(gcode, fail_pa)
                return
            raise gcmd.error(msg)

        smooth_time = getattr(es.smoother, "smooth_time", 0.04)
        orig_snap = self._snapshot_pa_state(es)
        area = getattr(ext, "filament_area", DEFAULT_FILAMENT_AREA_MM2)

        # Multi-flow nonlinear power-law calibration path
        if flows is not None:
            self._cmd_multi_flow(
                gcmd=gcmd,
                toolhead=toolhead,
                gcode=gcode,
                ext=ext,
                load_cell=load_cell,
                orig_snap=orig_snap,
                flows=flows,
                area=area,
                mode=mode,
                method=method,
                pa_model_pref=pa_model_pref,
                slow_flow=slow_flow,
                fast_time=fast_time,
                slow_time=slow_time,
                cycles=cycles,
                test_accel=test_accel,
                line_length=line_length,
                line_axis=line_axis,
                smooth_time=smooth_time,
                pa_max=pa_max,
                upper_step=upper_step,
                pa_limit=pa_limit,
                max_values=max_values,
                filament=filament,
                temp_c=round(target_temp or cur_temp, 1),
                apply_result=apply_result,
                apply_offset=apply_offset,
                fail_pa=fail_pa,
            )
            return

        # Check TTL cache for pre-print PA_AUTO workflows
        ckey = self._cache_key(filament, target_temp or cur_temp, fast_flow, mode, method, smooth_time)
        if reuse_hours > 0.0 and filament and ckey in self._cache:
            ts_saved, cached = self._cache[ckey]
            age_h = (time.monotonic() - ts_saved) / 3600.0
            if age_h <= reuse_hours and cached.get("pa") is not None:
                gcmd.respond_info(
                    "PA_LOADCELL_CALIBRATE: reusing cached PA=%.4f for '%s' (age %.1fh)"
                    % (cached["pa"], filament, age_h)
                )
                if apply_result:
                    self._apply_pa(
                        gcode,
                        cached["pa"],
                        cached.get("timing_offset_s"),
                        apply_offset=apply_offset,
                    )
                return

        try:
            # Prime nozzle before reference segment
            if self.prime_length > 0.0:
                prime_v = self.prime_flow / area
                pos = list(toolhead.get_position())
                pos[3] += self.prime_length
                toolhead.move(pos, prime_v)
                toolhead.dwell(0.5)
                toolhead.wait_moves()

            result = self._run_single_flow_sweep(
                toolhead,
                gcode,
                ext,
                load_cell,
                mode,
                method,
                fast_flow,
                slow_flow,
                fast_time,
                slow_time,
                cycles,
                test_accel,
                line_length,
                line_axis,
                smooth_time,
                pa_max,
                upper_step,
                pa_limit,
                max_values,
            )
            result["filament"] = filament
            result["temp_c"] = round(target_temp or cur_temp, 1)
            result["fast_flow_mm3_s"] = round(fast_flow, 2)
            self.last_result = result
        except Exception as exc:
            if apply_result:
                self._apply_pa(gcode, fail_pa)
                logging.exception("PA_LOADCELL_CALIBRATE failed; falling back to FAIL_PA")
                gcmd.respond_info(
                    "PA_LOADCELL_CALIBRATE error (%s); applied FAIL_PA=%.4f" % (exc, fail_pa)
                )
                return
            self._restore_pa_state(gcode, orig_snap)
            raise

        # Apply or restore PA
        pa_val = result.get("pa")
        if apply_result:
            if pa_val is not None and result.get("grade") in ("good", "fair"):
                self._apply_pa(
                    gcode,
                    pa_val,
                    result.get("timing_offset_s"),
                    apply_offset=apply_offset,
                )
                if filament:
                    self._cache[ckey] = (time.monotonic(), dict(result))
            else:
                gcmd.respond_info(
                    "PA_LOADCELL_CALIBRATE: unusable result (grade=%s); applying FAIL_PA=%.4f"
                    % (result.get("grade"), fail_pa)
                )
                self._apply_pa(gcode, fail_pa)
        else:
            self._restore_pa_state(gcode, orig_snap)
            if filament and pa_val is not None and result.get("grade") in ("good", "fair"):
                self._cache[ckey] = (time.monotonic(), dict(result))

        lines = [
            "PA_LOADCELL_CALIBRATE (%s): PA=%.4f +/- %.4f [%s]"
            % (mode.upper(), pa_val or 0.0, result.get("unc") or 0.0, result.get("grade") or "none"),
            "  pull(fall)=%s  push(rise)=%s  area=%s  edge=%s  push/pull_gap=%s%%"
            % (
                result.get("pull_pa"),
                result.get("push_pa"),
                result.get("area_pa"),
                result.get("edge_pa"),
                result.get("push_pull_gap_pct"),
            ),
            "  estimated_time_offset=%s s  tested=%d values"
            % (result.get("timing_offset_s"), result.get("values_tested", 0)),
        ]
        if result.get("warnings"):
            lines.append("  warnings: " + "; ".join(result["warnings"]))
        if pa_val is not None:
            cmd_str = "SET_PRESSURE_ADVANCE ADVANCE=%.4f" % (pa_val,)
            if result.get("timing_offset_s") is not None:
                cmd_str += " TIME_OFFSET=%.4f" % (result["timing_offset_s"],)
            lines.append("  recommended: " + cmd_str)
        gcmd.respond_info("\n".join(lines))

    def _cmd_multi_flow(
        self,
        gcmd,
        toolhead,
        gcode,
        ext,
        load_cell,
        orig_snap,
        flows,
        area,
        mode,
        method,
        pa_model_pref,
        slow_flow,
        fast_time,
        slow_time,
        cycles,
        test_accel,
        line_length,
        line_axis,
        smooth_time,
        pa_max,
        upper_step,
        pa_limit,
        max_values,
        filament,
        temp_c,
        apply_result,
        apply_offset,
        fail_pa,
    ):
        sweep_rows = []
        time_offsets = []
        try:
            if self.prime_length > 0.0:
                prime_v = self.prime_flow / area
                pos = list(toolhead.get_position())
                pos[3] += self.prime_length
                toolhead.move(pos, prime_v)
                toolhead.dwell(0.5)
                toolhead.wait_moves()

            for q_fast in flows:
                res = self._run_single_flow_sweep(
                    toolhead,
                    gcode,
                    ext,
                    load_cell,
                    mode,
                    method,
                    q_fast,
                    slow_flow,
                    fast_time,
                    slow_time,
                    cycles,
                    test_accel,
                    line_length,
                    line_axis,
                    smooth_time,
                    pa_max,
                    upper_step,
                    pa_limit,
                    max_values,
                )
                row = {
                    "fast_flow": q_fast,
                    "slow_flow": slow_flow,
                    "v_fast": round(q_fast / area, 4),
                    "v_slow": round(slow_flow / area, 4),
                    "pa": res.get("pa"),
                    "unc": res.get("unc"),
                    "grade": res.get("grade"),
                    "timing_offset_s": res.get("timing_offset_s"),
                }
                sweep_rows.append(row)
                if res.get("timing_offset_s") is not None:
                    time_offsets.append(res["timing_offset_s"])

            est_to = round(_median(time_offsets), 5) if time_offsets else None
            fit = fit_multi_flow_pa(
                sweep_rows,
                filament_area=area,
                extruder_name=self.extruder_name,
                time_offset=est_to if apply_offset else None,
            )
            result = {
                "mode": mode,
                "multi_flow": True,
                "filament": filament,
                "temp_c": temp_c,
                "flows": sweep_rows,
                "timing_offset_s": est_to,
                "linear": fit["linear"],
                "power_law": fit["power_law"],
                "recommended_model": fit["recommended_model"],
                "recommended_command": fit["recommended_command"],
                "warnings": list(fit.get("warnings", [])),
                "pa": (
                    fit["power_law"]["pressure_advance"]
                    if fit["recommended_model"] == "power_law" and fit["power_law"]
                    else (fit["linear"]["pressure_advance"] if fit["linear"] else None)
                ),
            }
            self.last_result = result
        except Exception as exc:
            if apply_result:
                self._apply_pa(gcode, fail_pa)
                logging.exception("PA_LOADCELL_CALIBRATE multi-flow failed; falling back to FAIL_PA")
                gcmd.respond_info(
                    "PA_LOADCELL_CALIBRATE error (%s); applied FAIL_PA=%.4f" % (exc, fail_pa)
                )
                return
            self._restore_pa_state(gcode, orig_snap)
            raise

        chosen_model = (
            result["recommended_model"]
            if pa_model_pref == "auto"
            else pa_model_pref
        )
        if apply_result:
            if chosen_model == "power_law" and result["power_law"] is not None:
                pl = result["power_law"]
                self._apply_pa(
                    gcode,
                    pl["pressure_advance"],
                    result["timing_offset_s"],
                    apply_offset=apply_offset,
                    model="power_law",
                    exponent=pl["power_law_exponent"],
                    velocity=pl["linearization_velocity"],
                )
            elif result["linear"] is not None:
                self._apply_pa(
                    gcode,
                    result["linear"]["pressure_advance"],
                    result["timing_offset_s"],
                    apply_offset=apply_offset,
                    model="linear",
                )
            else:
                gcmd.respond_info(
                    "PA_LOADCELL_CALIBRATE: no valid multi-flow points; applying FAIL_PA=%.4f"
                    % (fail_pa,)
                )
                self._apply_pa(gcode, fail_pa)
        else:
            self._restore_pa_state(gcode, orig_snap)

        lines = [
            "PA_LOADCELL_CALIBRATE MULTI-FLOW (%s): %d flows tested"
            % (mode.upper(), len(sweep_rows))
        ]
        for row in sweep_rows:
            lines.append(
                "  flow=%.1f mm^3/s (v=%.2f mm/s): PA=%s +/- %s [%s]"
                % (
                    row["fast_flow"],
                    row["v_fast"],
                    "%.5f" % row["pa"] if row["pa"] is not None else "none",
                    "%.5f" % row["unc"] if row["unc"] is not None else "none",
                    row["grade"] or "none",
                )
            )
        if result["linear"] is not None:
            lin = result["linear"]
            lines.append(
                "  linear fit:    ADVANCE=%.5f  rmse=%.5f"
                % (lin["pressure_advance"], lin["rmse"])
            )
            lines.append("    " + lin["command"])
        if result["power_law"] is not None:
            pl = result["power_law"]
            lines.append(
                "  power_law fit: ADVANCE=%.5f  EXPONENT=%.4f  VELOCITY=%.4f"
                "  rmse=%.5f (%.1f%% vs linear, R^2=%.4f)"
                % (
                    pl["pressure_advance"],
                    pl["power_law_exponent"],
                    pl["linearization_velocity"],
                    pl["rmse"],
                    pl["rmse_reduction_pct"],
                    pl["r2"],
                )
            )
            lines.append("    " + pl["command"])
        if result["recommended_model"]:
            lines.append(
                "  recommended (%s): %s"
                % (result["recommended_model"], result["recommended_command"])
            )
        if result["warnings"]:
            lines.append("  warnings: " + "; ".join(result["warnings"]))
        gcmd.respond_info("\n".join(lines))

    def cmd_PA_LOADCELL_CACHE_CLEAR(self, gcmd):
        n = len(self._cache)
        self._cache.clear()
        gcmd.respond_info("PA_LOADCELL_CALIBRATE: cleared %d cached entries" % (n,))

    def get_status(self, eventtime):
        return {
            "last_result": self.last_result,
            "cache_size": len(self._cache),
        }


def load_config(config):
    return PALoadCellCalibrate(config)
