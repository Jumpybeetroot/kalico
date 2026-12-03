# Read-only shadow-mode TMC4671 Iq_meas - Iq_FF residual logger & analyzer
#
# Phase 5A of the Dual-Ouroboros + Kalico modular build plan:
# strictly read-only / shadow-mode telemetry capture and offline/online
# bench diagnostics with zero write or pause authority and zero MCU edits.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[tmc4671_iq_logger]``: read-only ``Iq_meas - Iq_FF`` residual logger.

Captures ``(t, x, y, vx, vy, iq_meas_ma, iq_ff_ma, iq_resid_ma, motor_id)``
into a bounded ring buffer from existing ``[tmc4671_sync]`` telemetry without
modifying ``tmc4671_sync.py``, writing TMC registers, or holding any motion
pause/shutdown authority.

Config example (1-line revert: comment out the section or set ``enabled: False``)::

    [tmc4671_iq_logger]
    sync_objects: tmc4671_sync stepper_x, tmc4671_sync stepper_y
    sample_rate_hz: 50.0
    max_samples: 50000
    rotation_distance: 40.0
    kt_nm_per_a: 0.1556
    motors_per_axis: 4
    output_dir: /tmp
    enabled: True

Offline CLI::

    python klippy/extras/tmc4671_iq_logger.py /tmp/iq_log.csv
"""

import argparse
from collections import deque
import csv
from dataclasses import dataclass
import json
import logging
import math
import os
import sys
import time


CSV_COLUMNS = (
    "t",
    "x",
    "y",
    "vx",
    "vy",
    "iq_meas_ma",
    "iq_ff_ma",
    "iq_resid_ma",
    "motor_id",
)

DEFAULT_ROTATION_DISTANCE_MM = 40.0
DEFAULT_KT_NM_PER_A = 0.1556  # Ouroboros ENCSTP: 0.220 Nm/Arms -> 0.1556 Nm/Apeak
DEFAULT_MOTORS_PER_AXIS = 4  # 4x AWD CoreXY
DEFAULT_CURRENT_SCALE_MA_LSB = 1.272
DEFAULT_COGGING_HARMONICS = (1, 2, 4, 50)
OFF_HARMONIC_BINS = (
    3.5,
    5.5,
    7.5,
    11.5,
    17.5,
    23.5,
    31.5,
    37.5,
    43.5,
    57.5,
    63.5,
)


@dataclass(frozen=True)
class IqSample:
    """Single read-only Iq residual telemetry sample."""

    t: float
    x: float
    y: float
    vx: float
    vy: float
    iq_meas_ma: float
    iq_ff_ma: float
    iq_resid_ma: float
    motor_id: str


def extract_signed_torque_lsb(raw_tf_reg):
    """Extract signed 16-bit torque (upper halfword) from TMC4671 32-bit reg."""
    val = (int(raw_tf_reg) >> 16) & 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def pulley_radius_m(rotation_distance_mm):
    if rotation_distance_mm <= 0.0:
        raise ValueError("rotation_distance_mm must be positive")
    return (float(rotation_distance_mm) * 1e-3) / (2.0 * math.pi)


def iq_ma_to_motor_force_n(iq_ma, rotation_distance_mm, kt_nm_per_a):
    """Convert single-motor torque current (mA) to linear belt force (N)."""
    r_m = pulley_radius_m(rotation_distance_mm)
    return (float(iq_ma) * 1e-3) * float(kt_nm_per_a) / r_m


def _median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    n = len(s)
    mid = n // 2
    if n % 2 == 1:
        return s[mid]
    return 0.5 * (s[mid - 1] + s[mid])


def _mean(vals):
    if not vals:
        return 0.0
    return sum(vals) / float(len(vals))


def _rms(vals):
    if not vals:
        return 0.0
    return math.sqrt(sum(v * v for v in vals) / float(len(vals)))


def _std(vals, mu=None):
    if len(vals) < 2:
        return 0.0
    if mu is None:
        mu = _mean(vals)
    var = sum((v - mu) ** 2 for v in vals) / float(len(vals))
    return math.sqrt(var)


# ----------------------------------------------------------------------
# CSV I/O
# ----------------------------------------------------------------------


def write_samples_csv(samples, path):
    """Write an iterable of IqSample objects to CSV. Returns row count."""
    parent = os.path.dirname(os.path.abspath(path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    count = 0
    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(CSV_COLUMNS)
        for s in samples:
            writer.writerow(
                (
                    f"{s.t:.6f}",
                    f"{s.x:.4f}",
                    f"{s.y:.4f}",
                    f"{s.vx:.3f}",
                    f"{s.vy:.3f}",
                    f"{s.iq_meas_ma:.3f}",
                    f"{s.iq_ff_ma:.3f}",
                    f"{s.iq_resid_ma:.3f}",
                    s.motor_id,
                )
            )
            count += 1
    return count


def read_samples_csv(path):
    """Load IqSample list from a CSV exported by write_samples_csv."""
    out = []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            iq_meas = float(row["iq_meas_ma"])
            iq_ff = float(row["iq_ff_ma"])
            resid_raw = row.get("iq_resid_ma")
            iq_resid = (
                float(resid_raw)
                if resid_raw not in (None, "")
                else (iq_meas - iq_ff)
            )
            out.append(
                IqSample(
                    t=float(row["t"]),
                    x=float(row["x"]),
                    y=float(row["y"]),
                    vx=float(row["vx"]),
                    vy=float(row["vy"]),
                    iq_meas_ma=iq_meas,
                    iq_ff_ma=iq_ff,
                    iq_resid_ma=iq_resid,
                    motor_id=str(row["motor_id"]).strip(),
                )
            )
    return out


# ----------------------------------------------------------------------
# Diagnostic Analyzer 1: Rail Coulomb Friction Fit
# ----------------------------------------------------------------------


def _estimate_per_sample_accel(samples_for_motor):
    """Finite-difference (ax, ay) in mm/s^2 for one motor's sorted samples."""
    n = len(samples_for_motor)
    accels = [(0.0, 0.0)] * n
    for i in range(n):
        if i == 0 and n > 1:
            dt = samples_for_motor[1].t - samples_for_motor[0].t
            if dt > 1e-6:
                accels[i] = (
                    (samples_for_motor[1].vx - samples_for_motor[0].vx) / dt,
                    (samples_for_motor[1].vy - samples_for_motor[0].vy) / dt,
                )
        elif i == n - 1 and n > 1:
            dt = samples_for_motor[i].t - samples_for_motor[i - 1].t
            if dt > 1e-6:
                accels[i] = (
                    (samples_for_motor[i].vx - samples_for_motor[i - 1].vx) / dt,
                    (samples_for_motor[i].vy - samples_for_motor[i - 1].vy) / dt,
                )
        elif 0 < i < n - 1:
            dt = samples_for_motor[i + 1].t - samples_for_motor[i - 1].t
            if dt > 1e-6:
                accels[i] = (
                    (samples_for_motor[i + 1].vx - samples_for_motor[i - 1].vx) / dt,
                    (samples_for_motor[i + 1].vy - samples_for_motor[i - 1].vy) / dt,
                )
    return accels


def fit_rail_friction(
    samples,
    rotation_distance=DEFAULT_ROTATION_DISTANCE_MM,
    kt_nm_per_a=DEFAULT_KT_NM_PER_A,
    motors_per_axis=DEFAULT_MOTORS_PER_AXIS,
    min_cruise_vel_mm_s=20.0,
    max_cross_vel_ratio=0.15,
    max_cruise_accel_mm_s2=500.0,
):
    """Estimate Coulomb rail friction ``F_fric`` (N) and recommended
    ``rail_friction_ff_n`` per axis from steady-cruise ``iq_resid_ma`` vs
    ``sign(v)``.

    Per-motor bidirectional fitting ``iq_resid = bias + c * sign(v)`` cancels
    DC current offsets and handles CoreXY opposite-sign motor directions.
    """
    by_motor = {}
    for s in samples:
        by_motor.setdefault(s.motor_id, []).append(s)

    motor_accels = {}
    for mid, mlist in by_motor.items():
        mlist.sort(key=lambda s: s.t)
        motor_accels[mid] = _estimate_per_sample_accel(mlist)

    results = {}
    for axis in ("x", "y"):
        per_motor = {}
        motor_fric_ma = []
        total_samples = 0
        all_fit_resids = []
        any_bidirectional = False

        for mid, mlist in by_motor.items():
            accels = motor_accels[mid]
            pos_vals = []
            neg_vals = []
            for s, (ax, ay) in zip(mlist, accels):
                v_main = s.vx if axis == "x" else s.vy
                v_cross = s.vy if axis == "x" else s.vx
                a_main = ax if axis == "x" else ay
                if abs(v_main) < min_cruise_vel_mm_s:
                    continue
                if abs(v_cross) > max_cross_vel_ratio * abs(v_main):
                    continue
                if abs(a_main) > max_cruise_accel_mm_s2:
                    continue
                if v_main > 0.0:
                    pos_vals.append(s.iq_resid_ma)
                else:
                    neg_vals.append(s.iq_resid_ma)

            n_pos = len(pos_vals)
            n_neg = len(neg_vals)
            if n_pos + n_neg == 0:
                continue
            total_samples += n_pos + n_neg

            if n_pos > 0 and n_neg > 0:
                mu_pos = _mean(pos_vals)
                mu_neg = _mean(neg_vals)
                c_ma = 0.5 * (mu_pos - mu_neg)
                bias_ma = 0.5 * (mu_pos + mu_neg)
                bidir = True
                any_bidirectional = True
                for v in pos_vals:
                    all_fit_resids.append(v - (bias_ma + c_ma))
                for v in neg_vals:
                    all_fit_resids.append(v - (bias_ma - c_ma))
            elif n_pos > 0:
                mu_pos = _mean(pos_vals)
                c_ma = mu_pos
                bias_ma = 0.0
                bidir = False
                for v in pos_vals:
                    all_fit_resids.append(v - mu_pos)
            else:
                mu_neg = _mean(neg_vals)
                c_ma = -mu_neg
                bias_ma = 0.0
                bidir = False
                for v in neg_vals:
                    all_fit_resids.append(v - mu_neg)

            fric_ma = abs(c_ma)
            motor_fric_ma.append(fric_ma)
            per_motor[mid] = {
                "iq_fric_ma": round(fric_ma, 3),
                "iq_bias_ma": round(bias_ma, 3),
                "signed_slope_ma": round(c_ma, 3),
                "n_pos": n_pos,
                "n_neg": n_neg,
                "bidirectional": bidir,
            }

        if motor_fric_ma:
            mean_motor_iq_ma = _mean(motor_fric_ma)
            f_per_motor_n = iq_ma_to_motor_force_n(
                mean_motor_iq_ma, rotation_distance, kt_nm_per_a
            )
            f_fric_n = f_per_motor_n * float(motors_per_axis)
            rec_ff_n = round(max(0.0, f_fric_n), 3)
            results[axis] = {
                "f_fric_n": round(f_fric_n, 3),
                "recommended_rail_friction_ff_n": rec_ff_n,
                "mean_motor_iq_fric_ma": round(mean_motor_iq_ma, 3),
                "fit_residual_rms_ma": round(_rms(all_fit_resids), 3),
                "sample_count": total_samples,
                "bidirectional": any_bidirectional,
                "per_motor": per_motor,
            }
        else:
            results[axis] = {
                "f_fric_n": None,
                "recommended_rail_friction_ff_n": None,
                "mean_motor_iq_fric_ma": None,
                "fit_residual_rms_ma": None,
                "sample_count": 0,
                "bidirectional": False,
                "per_motor": {},
            }
    return results


# ----------------------------------------------------------------------
# Diagnostic Analyzer 2: Spatial Rail-Wear / Drag Map
# ----------------------------------------------------------------------


def compute_spatial_drag_map(
    samples,
    cell_size_mm=25.0,
    min_move_vel_mm_s=5.0,
    hotspot_sigma=2.5,
    hotspot_ratio=1.5,
    min_cell_samples=3,
):
    """Bin ``|iq_resid_ma|`` over ``(x, y)`` grid cells and flag drag hotspots."""
    if cell_size_mm <= 0.0:
        raise ValueError("cell_size_mm must be positive")
    if not samples:
        return {
            "cell_size_mm": float(cell_size_mm),
            "total_cells": 0,
            "baseline_median_ma": 0.0,
            "baseline_robust_std_ma": 0.0,
            "hotspot_threshold_ma": 0.0,
            "cells": [],
            "hotspots": [],
        }

    moving = [
        s for s in samples if math.hypot(s.vx, s.vy) >= min_move_vel_mm_s
    ]
    used = moving if moving else list(samples)

    bins = {}
    for s in used:
        ix = int(math.floor(s.x / cell_size_mm))
        iy = int(math.floor(s.y / cell_size_mm))
        bins.setdefault((ix, iy), []).append(abs(s.iq_resid_ma))

    cells = []
    for (ix, iy), vals in sorted(bins.items()):
        if len(vals) < min_cell_samples:
            continue
        cells.append(
            {
                "ix": ix,
                "iy": iy,
                "x_center_mm": round((ix + 0.5) * cell_size_mm, 2),
                "y_center_mm": round((iy + 0.5) * cell_size_mm, 2),
                "count": len(vals),
                "mean_abs_iq_ma": round(_mean(vals), 3),
                "max_abs_iq_ma": round(max(vals), 3),
            }
        )

    if not cells:
        # Relax min_cell_samples if every bin had fewer than min_cell_samples
        for (ix, iy), vals in sorted(bins.items()):
            cells.append(
                {
                    "ix": ix,
                    "iy": iy,
                    "x_center_mm": round((ix + 0.5) * cell_size_mm, 2),
                    "y_center_mm": round((iy + 0.5) * cell_size_mm, 2),
                    "count": len(vals),
                    "mean_abs_iq_ma": round(_mean(vals), 3),
                    "max_abs_iq_ma": round(max(vals), 3),
                }
            )

    cell_means = [c["mean_abs_iq_ma"] for c in cells]
    med = _median(cell_means)
    mad = _median([abs(v - med) for v in cell_means])
    robust_std = max(1.4826 * mad, 1e-6)
    threshold = max(med + hotspot_sigma * robust_std, med * hotspot_ratio)

    hotspots = []
    for c in cells:
        if c["mean_abs_iq_ma"] > threshold:
            entry = dict(c)
            entry["ratio_to_baseline"] = round(
                c["mean_abs_iq_ma"] / max(med, 1e-6), 2
            )
            entry["z_score"] = round(
                (c["mean_abs_iq_ma"] - med) / robust_std, 2
            )
            hotspots.append(entry)

    hotspots.sort(key=lambda c: c["mean_abs_iq_ma"], reverse=True)

    return {
        "cell_size_mm": float(cell_size_mm),
        "total_cells": len(cells),
        "baseline_median_ma": round(med, 3),
        "baseline_robust_std_ma": round(robust_std, 3),
        "hotspot_threshold_ma": round(threshold, 3),
        "cells": cells,
        "hotspots": hotspots,
    }


# ----------------------------------------------------------------------
# Diagnostic Analyzer 3: Motor Cogging / BEMF Harmonic Spectrum
# ----------------------------------------------------------------------


def _fit_single_harmonic(thetas, values, harmonic):
    """Exact 2x2 least-squares projection for ``c*cos(h*theta) + s*sin(h*theta)``.

    Works on non-uniform spatial samples and arbitrary sweep lengths with zero
    spectral leakage between cosine and sine components.
    """
    sum_cc = 0.0
    sum_ss = 0.0
    sum_cs = 0.0
    sum_yc = 0.0
    sum_ys = 0.0
    h = float(harmonic)
    for th, y in zip(thetas, values):
        ang = h * th
        c = math.cos(ang)
        s = math.sin(ang)
        sum_cc += c * c
        sum_ss += s * s
        sum_cs += c * s
        sum_yc += y * c
        sum_ys += y * s
    det = sum_cc * sum_ss - sum_cs * sum_cs
    if abs(det) < 1e-12:
        return 0.0, 0.0
    a_cos = (sum_ss * sum_yc - sum_cs * sum_ys) / det
    a_sin = (sum_cc * sum_ys - sum_cs * sum_yc) / det
    amp = math.hypot(a_cos, a_sin)
    phase = math.atan2(a_sin, a_cos)
    return amp, phase


def _extract_spatial_coord(mlist, coord_mode="auto"):
    if coord_mode == "x":
        return [s.x for s in mlist]
    if coord_mode == "y":
        return [s.y for s in mlist]
    if coord_mode == "a":
        return [s.x + s.y for s in mlist]
    if coord_mode == "b":
        return [s.x - s.y for s in mlist]
    if coord_mode == "path":
        coords = [0.0]
        for i in range(1, len(mlist)):
            ds = math.hypot(
                mlist[i].x - mlist[i - 1].x, mlist[i].y - mlist[i - 1].y
            )
            coords.append(coords[-1] + ds)
        return coords
    # auto: pick dominant axis span
    xs = [s.x for s in mlist]
    ys = [s.y for s in mlist]
    span_x = (max(xs) - min(xs)) if xs else 0.0
    span_y = (max(ys) - min(ys)) if ys else 0.0
    return xs if span_x >= span_y else ys


def analyze_cogging_harmonics(
    samples,
    rotation_distance=DEFAULT_ROTATION_DISTANCE_MM,
    harmonics=DEFAULT_COGGING_HARMONICS,
    coord_mode="auto",
    cogging_go_amp_ma=15.0,
    cogging_go_snr=4.0,
    min_samples=20,
    min_revolutions=1.0,
):
    """Compute spatial harmonics (1x, 2x, 4x, 50x / rev) vs noise floor and
    emit a Go/No-Go verdict on Phase 4C cogging LUT.
    """
    if rotation_distance <= 0.0:
        raise ValueError("rotation_distance must be positive")

    by_motor = {}
    for s in samples:
        by_motor.setdefault(s.motor_id, []).append(s)

    per_motor = {}
    overall_go = False
    any_sufficient = False
    dominant_overall = None

    for mid, mlist in sorted(by_motor.items()):
        mlist_sorted = sorted(mlist, key=lambda s: s.t)
        if len(mlist_sorted) < min_samples:
            per_motor[mid] = {
                "sample_count": len(mlist_sorted),
                "revolutions_covered": 0.0,
                "noise_floor_ma": 0.0,
                "harmonics": {},
                "verdict": "INSUFFICIENT_DATA",
                "dominant_harmonic": None,
            }
            continue

        coords = _extract_spatial_coord(mlist_sorted, coord_mode=coord_mode)
        span_mm = max(coords) - min(coords)
        revs = span_mm / float(rotation_distance)
        if revs < min_revolutions:
            per_motor[mid] = {
                "sample_count": len(mlist_sorted),
                "revolutions_covered": round(revs, 3),
                "noise_floor_ma": 0.0,
                "harmonics": {},
                "verdict": "INSUFFICIENT_DATA",
                "dominant_harmonic": None,
            }
            continue

        any_sufficient = True
        thetas = [2.0 * math.pi * c / float(rotation_distance) for c in coords]
        raw_resids = [s.iq_resid_ma for s in mlist_sorted]
        mu = _mean(raw_resids)
        vals = [v - mu for v in raw_resids]

        # Estimate Nyquist spatial harmonic from median step size
        diffs = [
            abs(coords[i] - coords[i - 1])
            for i in range(1, len(coords))
            if abs(coords[i] - coords[i - 1]) > 1e-9
        ]
        med_step_mm = _median(diffs) if diffs else 0.0
        nyquist_h = (
            (0.5 * float(rotation_distance) / med_step_mm)
            if med_step_mm > 0.0
            else float("inf")
        )

        # Noise floor from off-harmonic reference bins below Nyquist
        noise_bins = [
            h for h in OFF_HARMONIC_BINS if h < 0.95 * nyquist_h
        ]
        if not noise_bins:
            noise_bins = [3.5, 5.5, 7.5]
        noise_amps = [
            _fit_single_harmonic(thetas, vals, h)[0] for h in noise_bins
        ]
        noise_floor_ma = max(_median(noise_amps), 1e-6)

        harm_map = {}
        best_h = None
        best_amp = -1.0
        best_snr = 0.0
        motor_go = False

        for h in harmonics:
            amp, phase = _fit_single_harmonic(thetas, vals, h)
            snr = amp / noise_floor_ma
            harm_map[f"{h}x"] = {
                "harmonic": h,
                "amplitude_ma": round(amp, 3),
                "phase_rad": round(phase, 4),
                "snr": round(snr, 2),
                "aliased": bool(h >= nyquist_h),
            }
            if amp > best_amp:
                best_amp = amp
                best_snr = snr
                best_h = f"{h}x"
            if amp >= cogging_go_amp_ma and snr >= cogging_go_snr:
                motor_go = True

        verdict = "GO" if motor_go else "NO_GO"
        if motor_go:
            overall_go = True
        if dominant_overall is None or best_amp > dominant_overall["amplitude_ma"]:
            dominant_overall = {
                "motor_id": mid,
                "harmonic": best_h,
                "amplitude_ma": round(best_amp, 3),
                "snr": round(best_snr, 2),
            }

        per_motor[mid] = {
            "sample_count": len(mlist_sorted),
            "revolutions_covered": round(revs, 3),
            "nyquist_harmonic": (
                round(nyquist_h, 1) if math.isfinite(nyquist_h) else None
            ),
            "noise_floor_ma": round(noise_floor_ma, 3),
            "harmonics": harm_map,
            "verdict": verdict,
            "dominant_harmonic": best_h,
        }

    if not any_sufficient:
        overall_verdict = "INSUFFICIENT_DATA"
        reason = "Insufficient spatial travel (< 1 rev) or sample count."
    elif overall_go:
        overall_verdict = "GO"
        reason = (
            f"Significant cogging/BEMF harmonic detected on "
            f"{dominant_overall['motor_id']} ({dominant_overall['harmonic']}: "
            f"{dominant_overall['amplitude_ma']:.1f} mA, "
            f"SNR {dominant_overall['snr']:.1f}x) -> enable Phase 4C LUT."
        )
    else:
        overall_verdict = "NO_GO"
        reason = (
            f"All target harmonics (1x/2x/4x/50x) below Go threshold "
            f"({cogging_go_amp_ma:.1f} mA & SNR {cogging_go_snr:.1f}x) "
            f"-> skip Phase 4C cogging LUT."
        )

    return {
        "rotation_distance_mm": float(rotation_distance),
        "verdict": overall_verdict,
        "reason": reason,
        "dominant": dominant_overall,
        "thresholds": {
            "amplitude_ma": float(cogging_go_amp_ma),
            "snr": float(cogging_go_snr),
        },
        "per_motor": per_motor,
    }


# ----------------------------------------------------------------------
# Diagnostic Analyzer 4: AWD Differential Iq Imbalance
# ----------------------------------------------------------------------


def _auto_discover_awd_pairs(motor_ids):
    """Match ``<prefix>:leader`` / ``<prefix>:follower`` or ``*_leader`` / ``*_follower``."""
    ids = set(motor_ids)
    pairs = []
    for mid in sorted(ids):
        if mid.endswith(":leader"):
            prefix = mid[: -len(":leader")]
            cand = f"{prefix}:follower"
            if cand in ids:
                pairs.append((prefix or "default", mid, cand))
        elif mid.endswith("_leader"):
            prefix = mid[: -len("_leader")]
            cand = f"{prefix}_follower"
            if cand in ids:
                pairs.append((prefix or "default", mid, cand))
        elif mid == "leader" and "follower" in ids:
            pairs.append(("default", "leader", "follower"))
    return pairs


def _match_pair_samples(leader_list, follower_list, max_pair_dt_s):
    """Two-pointer timestamp match between sorted leader and follower samples."""
    matched = []
    j = 0
    nf = len(follower_list)
    for ls in leader_list:
        while j + 1 < nf and abs(follower_list[j + 1].t - ls.t) <= abs(
            follower_list[j].t - ls.t
        ):
            j += 1
        if j < nf and abs(follower_list[j].t - ls.t) <= max_pair_dt_s:
            matched.append((ls, follower_list[j]))
    return matched


def analyze_awd_imbalance(
    samples,
    rotation_distance=DEFAULT_ROTATION_DISTANCE_MM,
    kt_nm_per_a=DEFAULT_KT_NM_PER_A,
    pairs=None,
    max_pair_dt_s=0.005,
    warn_ma=15.0,
    alert_ma=35.0,
):
    """Compute mean/RMS ``iq_leader - iq_follower`` (mA) to flag AWD belt
    tension or span mismatch.
    """
    by_motor = {}
    for s in samples:
        by_motor.setdefault(s.motor_id, []).append(s)
    for mlist in by_motor.values():
        mlist.sort(key=lambda s: s.t)

    if pairs is None:
        resolved_pairs = _auto_discover_awd_pairs(by_motor.keys())
    else:
        resolved_pairs = []
        for item in pairs:
            if len(item) == 3:
                resolved_pairs.append(tuple(item))
            elif len(item) == 2:
                resolved_pairs.append((f"{item[0]}_vs_{item[1]}", item[0], item[1]))

    pair_results = {}
    any_flagged = False

    for name, lid, fid in resolved_pairs:
        llist = by_motor.get(lid, [])
        flist = by_motor.get(fid, [])
        matched = _match_pair_samples(llist, flist, max_pair_dt_s)
        if not matched:
            pair_results[name] = {
                "leader_id": lid,
                "follower_id": fid,
                "sample_count": 0,
                "mean_diff_ma": 0.0,
                "rms_diff_ma": 0.0,
                "max_abs_diff_ma": 0.0,
                "estimated_force_diff_n": 0.0,
                "status": "NO_DATA",
                "flagged": False,
            }
            continue

        diffs = [ls.iq_meas_ma - fs.iq_meas_ma for ls, fs in matched]
        mean_d = _mean(diffs)
        rms_d = _rms(diffs)
        max_d = max(abs(d) for d in diffs)
        force_d_n = abs(
            iq_ma_to_motor_force_n(mean_d, rotation_distance, kt_nm_per_a)
        )

        if abs(mean_d) >= alert_ma or rms_d >= alert_ma:
            status = "IMBALANCE"
            flagged = True
        elif abs(mean_d) >= warn_ma or rms_d >= warn_ma:
            status = "WARN"
            flagged = True
        else:
            status = "OK"
            flagged = False

        if flagged:
            any_flagged = True

        pair_results[name] = {
            "leader_id": lid,
            "follower_id": fid,
            "sample_count": len(diffs),
            "mean_diff_ma": round(mean_d, 3),
            "rms_diff_ma": round(rms_d, 3),
            "max_abs_diff_ma": round(max_d, 3),
            "estimated_force_diff_n": round(force_d_n, 3),
            "status": status,
            "flagged": flagged,
        }

    return {
        "any_flagged": any_flagged,
        "thresholds_ma": {"warn": float(warn_ma), "alert": float(alert_ma)},
        "pairs": pair_results,
    }


# ----------------------------------------------------------------------
# Unified Analyzer & Human-Readable Report
# ----------------------------------------------------------------------


def analyze_iq_log(
    samples,
    rotation_distance=DEFAULT_ROTATION_DISTANCE_MM,
    kt_nm_per_a=DEFAULT_KT_NM_PER_A,
    motors_per_axis=DEFAULT_MOTORS_PER_AXIS,
    cell_size_mm=25.0,
    awd_pairs=None,
):
    """Run all four Phase 5A bench diagnostics on a sequence of IqSample."""
    sample_list = list(samples)
    motor_ids = sorted({s.motor_id for s in sample_list})
    duration_s = (
        (max(s.t for s in sample_list) - min(s.t for s in sample_list))
        if len(sample_list) >= 2
        else 0.0
    )

    friction = fit_rail_friction(
        sample_list,
        rotation_distance=rotation_distance,
        kt_nm_per_a=kt_nm_per_a,
        motors_per_axis=motors_per_axis,
    )
    drag_map = compute_spatial_drag_map(
        sample_list,
        cell_size_mm=cell_size_mm,
    )
    cogging = analyze_cogging_harmonics(
        sample_list,
        rotation_distance=rotation_distance,
    )
    awd = analyze_awd_imbalance(
        sample_list,
        rotation_distance=rotation_distance,
        kt_nm_per_a=kt_nm_per_a,
        pairs=awd_pairs,
    )

    return {
        "sample_count": len(sample_list),
        "duration_s": round(duration_s, 3),
        "motor_ids": motor_ids,
        "friction": friction,
        "drag_map": drag_map,
        "cogging": cogging,
        "awd_imbalance": awd,
    }


def format_analysis_report(report):
    """Render an analyze_iq_log() dict into a concise multi-line report."""
    lines = [
        "=== TMC4671 Iq Residual Diagnostic Report (Phase 5A Shadow Mode) ===",
        f"Samples: {report['sample_count']} | Duration: {report['duration_s']:.2f}s | "
        f"Motors: {', '.join(report['motor_ids']) or 'none'}",
        "",
        "[1] Rail Coulomb Friction Fit:",
    ]
    for axis in ("x", "y"):
        ax = report["friction"][axis]
        if ax["f_fric_n"] is None:
            lines.append(f"  {axis.upper()}: insufficient steady-cruise samples")
        else:
            lines.append(
                f"  {axis.upper()}: F_fric={ax['f_fric_n']:.3f} N "
                f"(rec rail_friction_ff_n={ax['recommended_rail_friction_ff_n']:.3f}, "
                f"mean_iq={ax['mean_motor_iq_fric_ma']:.1f} mA, "
                f"rms_resid={ax['fit_residual_rms_ma']:.1f} mA, "
                f"n={ax['sample_count']}, bidir={ax['bidirectional']})"
            )

    dm = report["drag_map"]
    lines.append("")
    lines.append(
        f"[2] Spatial Rail-Wear / Drag Map (cell={dm['cell_size_mm']:.0f}mm, "
        f"cells={dm['total_cells']}, baseline={dm['baseline_median_ma']:.1f} mA, "
        f"thresh={dm['hotspot_threshold_ma']:.1f} mA):"
    )
    if dm["hotspots"]:
        for hs in dm["hotspots"][:5]:
            lines.append(
                f"  HOTSPOT ({hs['x_center_mm']:.1f}, {hs['y_center_mm']:.1f}) mm: "
                f"mean|Iq_res|={hs['mean_abs_iq_ma']:.1f} mA "
                f"({hs['ratio_to_baseline']:.2f}x baseline, n={hs['count']})"
            )
    else:
        lines.append("  No high-drag hotspots detected.")

    cg = report["cogging"]
    lines.append("")
    lines.append(
        f"[3] Cogging / BEMF Harmonics (rot={cg['rotation_distance_mm']:.1f}mm): "
        f"Phase 4C Verdict = {cg['verdict']}"
    )
    lines.append(f"  {cg['reason']}")
    for mid, mc in cg["per_motor"].items():
        if not mc["harmonics"]:
            lines.append(
                f"  {mid}: {mc['verdict']} (n={mc['sample_count']}, "
                f"revs={mc['revolutions_covered']:.2f})"
            )
            continue
        h_str = ", ".join(
            f"{k}={v['amplitude_ma']:.1f}mA(SNR {v['snr']:.1f})"
            for k, v in mc["harmonics"].items()
        )
        lines.append(
            f"  {mid} (floor={mc['noise_floor_ma']:.1f}mA): {h_str} -> {mc['verdict']}"
        )

    awd = report["awd_imbalance"]
    lines.append("")
    lines.append(
        f"[4] AWD Differential Iq Imbalance (flagged={awd['any_flagged']}):"
    )
    if awd["pairs"]:
        for pname, pr in awd["pairs"].items():
            lines.append(
                f"  {pname} ({pr['leader_id']} - {pr['follower_id']}): "
                f"mean={pr['mean_diff_ma']:+.1f} mA, rms={pr['rms_diff_ma']:.1f} mA, "
                f"dF~{pr['estimated_force_diff_n']:.2f} N, n={pr['sample_count']} "
                f"[{pr['status']}]"
            )
    else:
        lines.append("  No leader/follower AWD motor pairs detected.")

    return "\n".join(lines)


# ----------------------------------------------------------------------
# Kalico Standalone Extra: [tmc4671_iq_logger]
# ----------------------------------------------------------------------


def _read_sync_telemetry(sync_name, sync_obj, eventtime=None):
    """Strictly read-only telemetry extraction from a [tmc4671_sync] object.

    Prefers ``sync_obj.get_status(eventtime)`` when available; falls back to
    the existing read-only ``cmd_sync_status`` MCU query used by
    ``DUMP_TMC4671_SYNC`` without editing or mutating ``tmc4671_sync.py``.
    """
    scale = float(
        getattr(
            sync_obj,
            "equalizer_current_scale_ma_lsb",
            DEFAULT_CURRENT_SCALE_MA_LSB,
        )
    )
    leader_id = f"{sync_name}:leader"
    follower_id = f"{sync_name}:follower"

    # 1. Prefer get_status() if exposed
    if hasattr(sync_obj, "get_status"):
        st = sync_obj.get_status(eventtime)
        if isinstance(st, dict):
            if (
                "leader_iq_ma" in st
                or "last_leader_iq_ma" in st
                or "follower_iq_ma" in st
                or "last_follower_iq_ma" in st
            ):
                iq_l = float(
                    st.get("leader_iq_ma", st.get("last_leader_iq_ma", 0.0))
                )
                iq_f = float(
                    st.get("follower_iq_ma", st.get("last_follower_iq_ma", 0.0))
                )
                iq_ff = float(
                    st.get("iq_ff_ma", st.get("last_torque_ff_ma", 0.0))
                )
                return [
                    (leader_id, iq_l, iq_ff),
                    (follower_id, iq_f, iq_ff),
                ]
            if "last_leader_value" in st and "last_follower_value" in st:
                tau_l_ma = (
                    extract_signed_torque_lsb(st["last_leader_value"]) * scale
                )
                tau_f_ma = (
                    extract_signed_torque_lsb(st["last_follower_value"]) * scale
                )
                ff_ma = float(st.get("last_torque_ff", 0)) * scale
                return [
                    (leader_id, tau_l_ma, ff_ma),
                    (follower_id, tau_f_ma, ff_ma),
                ]

    # 2. Fall back to read-only cmd_sync_status MCU query (never writes)
    cmd_status = getattr(sync_obj, "cmd_sync_status", None)
    sync_oid = getattr(sync_obj, "sync_oid", None)
    if cmd_status is not None and sync_oid is not None:
        params = cmd_status.send([sync_oid])
        if isinstance(params, dict):
            tau_l_ma = (
                extract_signed_torque_lsb(params.get("last_leader_value", 0))
                * scale
            )
            tau_f_ma = (
                extract_signed_torque_lsb(params.get("last_follower_value", 0))
                * scale
            )
            ff_ma = float(params.get("last_torque_ff", 0)) * scale
            return [
                (leader_id, tau_l_ma, ff_ma),
                (follower_id, tau_f_ma, ff_ma),
            ]

    return []


class Tmc4671IqLogger:
    """Strictly read-only / shadow-mode Iq residual logger for Kalico."""

    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")

        raw_sync = config.get("sync_objects", "")
        self.sync_object_names = [
            s.strip() for s in str(raw_sync).split(",") if s.strip()
        ]
        self.sample_rate_hz = config.getfloat(
            "sample_rate_hz", 50.0, minval=1.0, maxval=1000.0
        )
        self.max_samples = config.getint(
            "max_samples", 50000, minval=10, maxval=2000000
        )
        self.rotation_distance = config.getfloat(
            "rotation_distance", DEFAULT_ROTATION_DISTANCE_MM, above=0.0
        )
        self.kt_nm_per_a = config.getfloat(
            "kt_nm_per_a", DEFAULT_KT_NM_PER_A, above=0.0
        )
        self.motors_per_axis = config.getint(
            "motors_per_axis", DEFAULT_MOTORS_PER_AXIS, minval=1, maxval=8
        )
        self.cell_size_mm = config.getfloat(
            "cell_size_mm", 25.0, above=0.0
        )
        self.output_dir = config.get("output_dir", "/tmp")
        self.enabled = config.getboolean("enabled", True)

        self.toolhead = None
        self._sync_objs = []  # list of (short_name, obj)
        self._buffer = deque(maxlen=self.max_samples)
        self._samples_dropped = 0
        self._active = False
        self._timer = None
        self._prev_t = None
        self._prev_x = None
        self._prev_y = None
        self._last_csv_path = None
        self._last_analysis = None

        self.printer.register_event_handler(
            "klippy:connect", self._handle_connect
        )
        self.printer.register_event_handler(
            "klippy:disconnect", self._handle_disconnect
        )
        self.gcode.register_command(
            "IQ_LOGGER_START",
            self.cmd_IQ_LOGGER_START,
            desc=self.cmd_IQ_LOGGER_START_help,
        )
        self.gcode.register_command(
            "IQ_LOGGER_STOP",
            self.cmd_IQ_LOGGER_STOP,
            desc=self.cmd_IQ_LOGGER_STOP_help,
        )
        self.gcode.register_command(
            "IQ_LOGGER_ANALYZE",
            self.cmd_IQ_LOGGER_ANALYZE,
            desc=self.cmd_IQ_LOGGER_ANALYZE_help,
        )
        self.gcode.register_command(
            "IQ_LOGGER_STATUS",
            self.cmd_IQ_LOGGER_STATUS,
            desc=self.cmd_IQ_LOGGER_STATUS_help,
        )

    def _handle_connect(self):
        self.toolhead = self.printer.lookup_object("toolhead", None)
        self._sync_objs = []
        if self.sync_object_names:
            for full_name in self.sync_object_names:
                obj = self.printer.lookup_object(full_name, None)
                if obj is not None:
                    short = (
                        full_name.split(" ", 1)[1]
                        if " " in full_name
                        else full_name
                    )
                    self._sync_objs.append((short, obj))
                else:
                    logging.warning(
                        "tmc4671_iq_logger: sync object '%s' not found",
                        full_name,
                    )
        elif hasattr(self.printer, "lookup_objects"):
            for full_name, obj in self.printer.lookup_objects("tmc4671_sync"):
                short = (
                    full_name.split(" ", 1)[1]
                    if " " in full_name
                    else full_name
                )
                self._sync_objs.append((short, obj))
        logging.info(
            "tmc4671_iq_logger: ready in shadow mode (enabled=%s, rate=%.1fHz, "
            "max_samples=%d, sync_objs=%d)",
            self.enabled,
            self.sample_rate_hz,
            self.max_samples,
            len(self._sync_objs),
        )

    def _handle_disconnect(self):
        self._stop_timer()

    def _stop_timer(self):
        self._active = False
        if self._timer is not None and hasattr(self.reactor, "unregister_timer"):
            self.reactor.unregister_timer(self._timer)
        self._timer = None

    def record_sample(
        self, t, x, y, vx, vy, iq_meas_ma, iq_ff_ma, motor_id
    ):
        """Append one sample to the bounded ring buffer."""
        if len(self._buffer) == self._buffer.maxlen:
            self._samples_dropped += 1
        iq_meas = float(iq_meas_ma)
        iq_ff = float(iq_ff_ma)
        sample = IqSample(
            t=float(t),
            x=float(x),
            y=float(y),
            vx=float(vx),
            vy=float(vy),
            iq_meas_ma=iq_meas,
            iq_ff_ma=iq_ff,
            iq_resid_ma=iq_meas - iq_ff,
            motor_id=str(motor_id),
        )
        self._buffer.append(sample)
        return sample

    def _sample_once(self, eventtime):
        x = 0.0
        y = 0.0
        if self.toolhead is not None and hasattr(self.toolhead, "get_position"):
            pos = self.toolhead.get_position()
            if len(pos) >= 2:
                x = float(pos[0])
                y = float(pos[1])

        vx = 0.0
        vy = 0.0
        if self._prev_t is not None:
            dt = eventtime - self._prev_t
            if dt > 1e-6:
                vx = (x - self._prev_x) / dt
                vy = (y - self._prev_y) / dt
        self._prev_t = eventtime
        self._prev_x = x
        self._prev_y = y

        for sync_name, sync_obj in self._sync_objs:
            try:
                readings = _read_sync_telemetry(sync_name, sync_obj, eventtime)
            except Exception as exc:
                logging.debug(
                    "tmc4671_iq_logger: read error on '%s': %s",
                    sync_name,
                    exc,
                )
                continue
            for motor_id, iq_meas_ma, iq_ff_ma in readings:
                self.record_sample(
                    t=eventtime,
                    x=x,
                    y=y,
                    vx=vx,
                    vy=vy,
                    iq_meas_ma=iq_meas_ma,
                    iq_ff_ma=iq_ff_ma,
                    motor_id=motor_id,
                )

    def _sample_timer_cb(self, eventtime):
        if not self._active:
            return self.reactor.NEVER
        self._sample_once(eventtime)
        return eventtime + (1.0 / self.sample_rate_hz)

    def start(self, rate_hz=None, clear=False):
        if not self.enabled:
            return False
        if rate_hz is not None:
            self.sample_rate_hz = max(1.0, min(1000.0, float(rate_hz)))
        if clear:
            self._buffer.clear()
            self._samples_dropped = 0
        self._prev_t = None
        self._prev_x = None
        self._prev_y = None
        if not self._active:
            self._active = True
            if hasattr(self.reactor, "register_timer"):
                self._timer = self.reactor.register_timer(
                    self._sample_timer_cb,
                    self.reactor.monotonic() + (1.0 / self.sample_rate_hz),
                )
        return True

    def stop(self, csv_path=None, save=False):
        self._stop_timer()
        written_path = None
        written_rows = 0
        if csv_path or save:
            target = csv_path
            if not target:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                target = os.path.join(
                    self.output_dir, f"tmc4671_iq_log_{stamp}.csv"
                )
            written_rows = write_samples_csv(self._buffer, target)
            written_path = target
            self._last_csv_path = target
        return written_path, written_rows

    def analyze(self, csv_path=None):
        samples = (
            read_samples_csv(csv_path) if csv_path else list(self._buffer)
        )
        report = analyze_iq_log(
            samples,
            rotation_distance=self.rotation_distance,
            kt_nm_per_a=self.kt_nm_per_a,
            motors_per_axis=self.motors_per_axis,
            cell_size_mm=self.cell_size_mm,
        )
        self._last_analysis = report
        return report

    cmd_IQ_LOGGER_START_help = (
        "Start read-only shadow-mode TMC4671 Iq residual logging"
    )

    def cmd_IQ_LOGGER_START(self, gcmd):
        if not self.enabled:
            gcmd.respond_info(
                "tmc4671_iq_logger: disabled in config (shadow mode inactive)"
            )
            return
        rate = gcmd.get_float("RATE", None, minval=1.0, maxval=1000.0)
        clear = bool(gcmd.get_int("CLEAR", 0))
        self.start(rate_hz=rate, clear=clear)
        gcmd.respond_info(
            "tmc4671_iq_logger: started (rate=%.1fHz, buffered=%d/%d, "
            "sync_objs=%d, shadow_mode=read_only)"
            % (
                self.sample_rate_hz,
                len(self._buffer),
                self.max_samples,
                len(self._sync_objs),
            )
        )

    cmd_IQ_LOGGER_STOP_help = (
        "Stop TMC4671 Iq residual logging and optionally export CSV"
    )

    def cmd_IQ_LOGGER_STOP(self, gcmd):
        csv_path = gcmd.get("FILE", None)
        save = bool(gcmd.get_int("SAVE", 0))
        written_path, written_rows = self.stop(csv_path=csv_path, save=save)
        if written_path:
            gcmd.respond_info(
                "tmc4671_iq_logger: stopped and exported %d samples to %s"
                % (written_rows, written_path)
            )
        else:
            gcmd.respond_info(
                "tmc4671_iq_logger: stopped (buffered=%d/%d)"
                % (len(self._buffer), self.max_samples)
            )

    cmd_IQ_LOGGER_ANALYZE_help = (
        "Run Phase 5A bench diagnostics (friction, drag map, cogging, AWD)"
    )

    def cmd_IQ_LOGGER_ANALYZE(self, gcmd):
        csv_path = gcmd.get("FILE", None)
        report = self.analyze(csv_path=csv_path)
        gcmd.respond_info(format_analysis_report(report))

    cmd_IQ_LOGGER_STATUS_help = (
        "Report TMC4671 Iq logger shadow-mode status and buffer telemetry"
    )

    def cmd_IQ_LOGGER_STATUS(self, gcmd):
        st = self.get_status()
        gcmd.respond_info(
            "tmc4671_iq_logger: enabled=%s active=%s samples=%d/%d "
            "dropped=%d rate=%.1fHz sync_objs=%s last_csv=%s"
            % (
                st["enabled"],
                st["active"],
                st["sample_count"],
                st["max_samples"],
                st["samples_dropped"],
                st["sample_rate_hz"],
                ",".join(st["sync_objects"]) or "none",
                st["last_csv_path"] or "none",
            )
        )

    def get_status(self, eventtime=None):
        summary = None
        if self._last_analysis is not None:
            summary = {
                "sample_count": self._last_analysis["sample_count"],
                "friction_x_n": self._last_analysis["friction"]["x"]["f_fric_n"],
                "friction_y_n": self._last_analysis["friction"]["y"]["f_fric_n"],
                "hotspot_count": len(
                    self._last_analysis["drag_map"]["hotspots"]
                ),
                "cogging_verdict": self._last_analysis["cogging"]["verdict"],
                "awd_flagged": self._last_analysis["awd_imbalance"][
                    "any_flagged"
                ],
            }
        return {
            "enabled": self.enabled,
            "active": self._active,
            "shadow_mode": True,
            "sample_count": len(self._buffer),
            "max_samples": self.max_samples,
            "samples_dropped": self._samples_dropped,
            "sample_rate_hz": self.sample_rate_hz,
            "sync_objects": [name for name, _ in self._sync_objs],
            "last_csv_path": self._last_csv_path,
            "last_analysis": summary,
        }


def load_config(config):
    return Tmc4671IqLogger(config)


# ----------------------------------------------------------------------
# Offline CLI
# ----------------------------------------------------------------------


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Offline Phase 5A TMC4671 Iq_meas - Iq_FF residual bench "
            "diagnostic analyzer (pure Python)."
        )
    )
    parser.add_argument("csv_file", help="Path to exported Iq logger CSV file")
    parser.add_argument(
        "--rotation-distance",
        type=float,
        default=DEFAULT_ROTATION_DISTANCE_MM,
        help="Pulley rotation distance in mm/rev (default: 40.0)",
    )
    parser.add_argument(
        "--kt",
        type=float,
        default=DEFAULT_KT_NM_PER_A,
        help="Motor torque constant Kt in N*m/A_peak (default: 0.1556)",
    )
    parser.add_argument(
        "--motors-per-axis",
        type=int,
        default=DEFAULT_MOTORS_PER_AXIS,
        help="Number of motors sharing axis force (default: 4 for AWD)",
    )
    parser.add_argument(
        "--cell-size",
        type=float,
        default=25.0,
        help="Spatial drag map cell size in mm (default: 25.0)",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit machine-readable JSON instead of human-readable report",
    )
    args = parser.parse_args(argv)

    samples = read_samples_csv(args.csv_file)
    report = analyze_iq_log(
        samples,
        rotation_distance=args.rotation_distance,
        kt_nm_per_a=args.kt,
        motors_per_axis=args.motors_per_axis,
        cell_size_mm=args.cell_size,
    )
    if args.json:
        print(json.dumps(report, indent=2, sort_keys=True))
    else:
        print(format_analysis_report(report))
    return 0


if __name__ == "__main__":
    sys.exit(main())
