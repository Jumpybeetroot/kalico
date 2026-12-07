#!/usr/bin/env python3
"""OrcaSlicer / PrusaSlicer semantic G-code post-processor for Kalico.

Bridges slicer feature semantics into Kalico's motion and cooling features
using Python standard library modules only:

1. Per-feature motion profiles: parses OrcaSlicer / PrusaSlicer / Cura
   ``;TYPE:`` comments and emits transition-only ``SET_PRINT_FEATURE``
   (for ``[feature_accel]``) or ``SET_VELOCITY_LIMIT`` commands with
   per-feature ``SHAPED_CORNER_DEVIATION`` and optional motion limits.
2. Circular G2/G3 arc fitting for Track 5C (``[gcode_arcs]``
   ``shaper_pre_expand``): converts coplanar XY ``G1`` chord runs on
   circular holes/fillets into ``G2``/``G3`` ``I``/``J`` arcs with exact
   total ``E`` conservation (``< 1e-9 mm`` drift), exact start/end
   coordinates, preserved feedrates, and Z-monotonicity.
3. CPAP overhang/bridge pre-spool lookahead: walks backwards along the
   estimated motion timeline before ``;TYPE:Overhang*`` / ``;TYPE:Bridge*``
   sections and injects early ``M106`` pre-spool triggers (and optional
   ``SET_CPAP_LOOKAHEAD`` header configuration) so slow CPAP blowers reach
   target RPM before the first overhang millimeter.
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
import os
import re
import sys
import tempfile
from typing import Dict, List, Optional, Sequence, Tuple


# ---------------------------------------------------------------------------
# Feature normalization & built-in profiles
# ---------------------------------------------------------------------------

# Matches Kalico klippy/extras/feature_accel.py CANONICAL_FEATURES.
# Note: PrusaSlicer emits `;TYPE:External perimeter` for outer walls and
# `;TYPE:Perimeter` for inner walls; OrcaSlicer emits `;TYPE:Outer wall`
# and `;TYPE:Inner wall`.
FEATURE_ALIASES: Dict[str, str] = {
    # Default / misc
    "": "default",
    "default": "default",
    "none": "default",
    "reset": "default",
    "custom": "default",
    "unknown": "default",
    "skirt": "default",
    "brim": "default",
    "skirt_brim": "default",
    "raft": "default",
    "prime_tower": "default",
    "wipe_tower": "default",
    # Outer wall / external perimeter
    "outer_wall": "outer_wall",
    "external_perimeter": "outer_wall",
    "outer_perimeter": "outer_wall",
    "wall_outer": "outer_wall",
    "outer_contour": "outer_wall",
    # Inner wall / internal perimeter
    "inner_wall": "inner_wall",
    "perimeter": "inner_wall",
    "internal_perimeter": "inner_wall",
    "inner_perimeter": "inner_wall",
    "wall_inner": "inner_wall",
    "perimeter_inner": "inner_wall",
    # Overhang
    "overhang": "overhang",
    "overhang_wall": "overhang",
    "overhang_perimeter": "overhang",
    # Bridge
    "bridge": "bridge",
    "bridge_infill": "bridge",
    "internal_bridge": "bridge",
    "internal_bridge_infill": "bridge",
    "bridge_wall": "bridge",
    # Top surface
    "top_surface": "top_surface",
    "top_solid_infill": "top_surface",
    "top_infill": "top_surface",
    "top_shell": "top_surface",
    "ironing": "top_surface",
    "skin": "top_surface",
    # Bottom surface
    "bottom_surface": "bottom_surface",
    "bottom_solid_infill": "bottom_surface",
    "bottom_infill": "bottom_surface",
    "bottom_shell": "bottom_surface",
    # Sparse infill
    "sparse_infill": "sparse_infill",
    "internal_infill": "sparse_infill",
    "infill": "sparse_infill",
    "fill": "sparse_infill",
    "lightning_infill": "sparse_infill",
    # Solid infill
    "solid_infill": "solid_infill",
    "internal_solid_infill": "solid_infill",
    "solid_internal_infill": "solid_infill",
    # Support
    "support": "support",
    "support_material": "support",
    "support_interface": "support",
    "support_material_interface": "support",
    "support_transition": "support",
    "support_tree": "support",
    # Gap fill
    "gap_fill": "gap_fill",
    "gap_infill": "gap_fill",
    "thin_wall": "gap_fill",
    # Travel
    "travel": "travel",
    "travel_move": "travel",
    "non_print": "travel",
    "non_print_move": "travel",
}

BUILTIN_PROFILES: Dict[str, Dict[str, Dict[str, float]]] = {
    "balanced": {
        "outer_wall": {"shaped_corner_deviation": 0.035},
        "inner_wall": {"shaped_corner_deviation": 0.060},
        "top_surface": {"shaped_corner_deviation": 0.045},
        "bottom_surface": {"shaped_corner_deviation": 0.060},
        "overhang": {"shaped_corner_deviation": 0.040},
        "bridge": {"shaped_corner_deviation": 0.050},
        "solid_infill": {"shaped_corner_deviation": 0.100},
        "sparse_infill": {"shaped_corner_deviation": 0.150},
        "support": {"shaped_corner_deviation": 0.150},
        "gap_fill": {"shaped_corner_deviation": 0.080},
        "travel": {"shaped_corner_deviation": 0.200},
        "default": {"shaped_corner_deviation": 0.060},
    },
    "quality": {
        "outer_wall": {"shaped_corner_deviation": 0.025},
        "inner_wall": {"shaped_corner_deviation": 0.045},
        "top_surface": {"shaped_corner_deviation": 0.030},
        "bottom_surface": {"shaped_corner_deviation": 0.045},
        "overhang": {"shaped_corner_deviation": 0.030},
        "bridge": {"shaped_corner_deviation": 0.040},
        "solid_infill": {"shaped_corner_deviation": 0.080},
        "sparse_infill": {"shaped_corner_deviation": 0.120},
        "support": {"shaped_corner_deviation": 0.120},
        "gap_fill": {"shaped_corner_deviation": 0.060},
        "travel": {"shaped_corner_deviation": 0.180},
        "default": {"shaped_corner_deviation": 0.045},
    },
    "speed": {
        "outer_wall": {"shaped_corner_deviation": 0.050},
        "inner_wall": {"shaped_corner_deviation": 0.085},
        "top_surface": {"shaped_corner_deviation": 0.060},
        "bottom_surface": {"shaped_corner_deviation": 0.080},
        "overhang": {"shaped_corner_deviation": 0.055},
        "bridge": {"shaped_corner_deviation": 0.070},
        "solid_infill": {"shaped_corner_deviation": 0.140},
        "sparse_infill": {"shaped_corner_deviation": 0.200},
        "support": {"shaped_corner_deviation": 0.200},
        "gap_fill": {"shaped_corner_deviation": 0.100},
        "travel": {"shaped_corner_deviation": 0.250},
        "default": {"shaped_corner_deviation": 0.080},
    },
}

# Mapping from profile dictionary keys to exact Kalico G-code parameter names
# accepted by both SET_PRINT_FEATURE and SET_VELOCITY_LIMIT.
PARAM_KEY_MAP: Tuple[Tuple[str, str, int], ...] = (
    ("accel", "ACCEL", 1),
    ("max_x_accel", "X_ACCEL", 1),
    ("max_y_accel", "Y_ACCEL", 1),
    ("square_corner_velocity", "SQUARE_CORNER_VELOCITY", 3),
    ("minimum_cruise_ratio", "MINIMUM_CRUISE_RATIO", 4),
    ("curve_junction_deviation", "CURVE_JUNCTION_DEVIATION", 4),
    ("curve_accel_ratio", "CURVE_ACCEL_RATIO", 4),
    ("decel_accel_ratio", "DECEL_ACCEL_RATIO", 4),
    ("shaped_corner_deviation", "SHAPED_CORNER_DEVIATION", 3),
    ("shaped_corner_min_accel_ratio", "SHAPED_CORNER_MIN_ACCEL_RATIO", 4),
)

CPAP_TRIGGER_FEATURES = frozenset(("overhang", "bridge"))

_NORMALIZE_RE = re.compile(r"[\s\-/]+")
_TYPE_COMMENT_RE = re.compile(r"^\s*;\s*TYPE\s*:\s*(.+?)\s*$", re.IGNORECASE)
_WORD_RE = re.compile(r"([A-Za-z])([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?)")
_CMD_RE = re.compile(r"^\s*([GM]\d+|[A-Z_][A-Z0-9_]*)\b")


def normalize_feature_type(raw_type: str) -> str:
    """Normalize an OrcaSlicer / PrusaSlicer / Cura `;TYPE:` string."""
    if not raw_type:
        return "default"
    text = raw_type.strip().strip('"').strip("'").strip().lower()
    if not text:
        return "default"
    key = _NORMALIZE_RE.sub("_", text).strip("_")
    if key in FEATURE_ALIASES:
        return FEATURE_ALIASES[key]
    # Substring fallbacks for slicer variants (e.g. "Overhang wall (100%)")
    if "overhang" in key:
        return "overhang"
    if "bridge" in key:
        return "bridge"
    if "outer" in key and ("wall" in key or "perimeter" in key):
        return "outer_wall"
    if "external" in key and "perimeter" in key:
        return "outer_wall"
    if "inner" in key and ("wall" in key or "perimeter" in key):
        return "inner_wall"
    if "support" in key:
        return "support"
    if "top" in key and ("surface" in key or "infill" in key or "shell" in key):
        return "top_surface"
    if "bottom" in key and (
        "surface" in key or "infill" in key or "shell" in key
    ):
        return "bottom_surface"
    if "solid" in key and "infill" in key:
        return "solid_infill"
    if "infill" in key or "sparse" in key:
        return "sparse_infill"
    return "default"


def load_profile(profile_spec: str) -> Dict[str, Dict[str, float]]:
    """Load a built-in profile by name or a custom JSON profile file."""
    if profile_spec in BUILTIN_PROFILES:
        return {k: dict(v) for k, v in BUILTIN_PROFILES[profile_spec].items()}
    if os.path.isfile(profile_spec):
        with open(profile_spec, "r", encoding="utf-8") as fh:
            raw = json.load(fh)
        if not isinstance(raw, dict):
            raise ValueError("Custom profile JSON must be a top-level object")
        base = {k: dict(v) for k, v in BUILTIN_PROFILES["balanced"].items()}
        for feat_key, params in raw.items():
            if not isinstance(params, dict):
                raise ValueError(
                    f"Profile entry for {feat_key!r} must be a dict"
                )
            canon = normalize_feature_type(feat_key)
            entry = base.setdefault(canon, {})
            for p_k, p_v in params.items():
                entry[str(p_k)] = float(p_v)
        return base
    raise ValueError(
        f"Unknown profile {profile_spec!r}; choose from "
        f"{sorted(BUILTIN_PROFILES)} or provide a JSON file path"
    )


# ---------------------------------------------------------------------------
# Formatting & G-code parsing helpers
# ---------------------------------------------------------------------------


def _fmt_float(val: float, decimals: int = 6) -> str:
    if abs(val) < 0.5 * (10.0 ** (-decimals)):
        val = 0.0
    s = f"{val:.{decimals}f}"
    if "." in s:
        s = s.rstrip("0").rstrip(".")
    return "0" if s in ("-0", "") else s


def _fmt_e(val: float) -> str:
    return _fmt_float(val, 9)


def _strip_comment(line: str) -> str:
    idx = line.find(";")
    return line[:idx] if idx >= 0 else line


def _parse_standard_words(code: str) -> Tuple[Optional[str], Dict[str, float]]:
    """Parse standard G/M command and single-letter numeric words."""
    m = _CMD_RE.match(code)
    if not m:
        return None, {}
    cmd = m.group(1).upper()
    if cmd[0] not in ("G", "M") or not cmd[1:].isdigit():
        return cmd, {}
    # Normalize G00 -> G0, G01 -> G1, M0106 -> M106
    cmd = f"{cmd[0]}{int(cmd[1:])}"
    rest = code[m.end() :]
    words: Dict[str, float] = {}
    for wm in _WORD_RE.finditer(rest):
        words[wm.group(1).upper()] = float(wm.group(2))
    return cmd, words


# ---------------------------------------------------------------------------
# Configuration & Statistics
# ---------------------------------------------------------------------------


@dataclass
class PostProcessConfig:
    profile: str = "balanced"
    enable_features: bool = True
    feature_mode: str = "feature_accel"  # "feature_accel" or "velocity_limit"
    enable_arcs: bool = True
    arc_tol: float = 0.025
    arc_min_points: int = 4
    arc_min_radius: float = 0.5
    arc_max_radius: float = 500.0
    arc_min_angle_deg: float = 10.0
    emit_arc_pre_expand: bool = False
    enable_cpap: bool = True
    cpap_lead_s: float = 0.25
    cpap_lead_mm: float = 0.0
    cpap_overhang_speed: int = 255
    cpap_bridge_speed: int = 255
    cpap_mode: str = "m106"  # "m106", "firmware", or "both"
    emit_header: bool = True


@dataclass
class PostProcessStats:
    input_lines: int = 0
    output_lines: int = 0
    feature_transitions: int = 0
    features_seen: Dict[str, int] = field(default_factory=dict)
    arcs_fitted: int = 0
    g1_segments_replaced: int = 0
    arc_e_drift_mm: float = 0.0
    cpap_prespools_injected: int = 0
    cpap_m106_suppressed: int = 0
    cpap_restores_injected: int = 0


# ---------------------------------------------------------------------------
# Circular arc fitting (Kasa + Gauss-Newton geometric refinement)
# ---------------------------------------------------------------------------


@dataclass
class _MoveSeg:
    line_idx: int
    raw_line: str
    x0: float
    y0: float
    x1: float
    y1: float
    z0: float
    z1: float
    e0: float
    e1: float
    de: float
    has_e: bool
    has_f: bool
    f: float
    abs_e: bool
    length: float


def _fit_circle_points(
    pts: Sequence[Tuple[float, float]],
) -> Optional[Tuple[float, float, float]]:
    """Fit circle (cx, cy, r) to 2D points using centered Kasa + Gauss-Newton."""
    n = len(pts)
    if n < 3:
        return None
    mx = math.fsum(p[0] for p in pts) / n
    my = math.fsum(p[1] for p in pts) / n

    suu = 0.0
    svv = 0.0
    suv = 0.0
    sur2 = 0.0
    svr2 = 0.0
    sr2 = 0.0
    for x, y in pts:
        u = x - mx
        v = y - my
        r2 = u * u + v * v
        suu += u * u
        svv += v * v
        suv += u * v
        sur2 += u * r2
        svr2 += v * r2
        sr2 += r2

    det = suu * svv - suv * suv
    if abs(det) <= 1e-18:
        return None
    uc = 0.5 * (sur2 * svv - svr2 * suv) / det
    vc = 0.5 * (suu * svr2 - suv * sur2) / det
    r_sq = uc * uc + vc * vc + (sr2 / n)
    if r_sq <= 1e-18:
        return None
    cx = mx + uc
    cy = my + vc
    r = math.sqrt(r_sq)

    # 2 geometric Gauss-Newton iterations to remove Kasa short-arc bias
    for _ in range(2):
        sum_r = 0.0
        j00 = 0.0
        j01 = 0.0
        j02 = 0.0
        j11 = 0.0
        j12 = 0.0
        g0 = 0.0
        g1 = 0.0
        g2 = 0.0
        valid = True
        for x, y in pts:
            dx = x - cx
            dy = y - cy
            di = math.hypot(dx, dy)
            if di <= 1e-12:
                valid = False
                break
            ux = -dx / di
            uy = -dy / di
            res = di - r
            sum_r += di
            j00 += ux * ux
            j01 += ux * uy
            j02 -= ux
            j11 += uy * uy
            j12 -= uy
            g0 += ux * res
            g1 += uy * res
            g2 -= res
        if not valid:
            break
        j22 = float(n)
        # Solve 3x3 symmetric linear system J * delta = -g
        sol = _solve_3x3(
            j00, j01, j02, j01, j11, j12, j02, j12, j22, -g0, -g1, -g2
        )
        if sol is None:
            break
        dcx, dcy, dr = sol
        if not (math.isfinite(dcx) and math.isfinite(dcy) and math.isfinite(dr)):
            break
        if abs(dcx) > r * 0.5 or abs(dcy) > r * 0.5 or r + dr <= 1e-9:
            break
        cx += dcx
        cy += dcy
        r += dr
        if abs(dcx) < 1e-10 and abs(dcy) < 1e-10 and abs(dr) < 1e-10:
            break
    return cx, cy, r


def _solve_3x3(
    a00: float,
    a01: float,
    a02: float,
    a10: float,
    a11: float,
    a12: float,
    a20: float,
    a21: float,
    a22: float,
    b0: float,
    b1: float,
    b2: float,
) -> Optional[Tuple[float, float, float]]:
    det = (
        a00 * (a11 * a22 - a12 * a21)
        - a01 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * a21 - a11 * a20)
    )
    if abs(det) <= 1e-18:
        return None
    inv = 1.0 / det
    x0 = (
        b0 * (a11 * a22 - a12 * a21)
        - a01 * (b1 * a22 - a12 * b2)
        + a02 * (b1 * a21 - a11 * b2)
    ) * inv
    x1 = (
        a00 * (b1 * a22 - a12 * b2)
        - b0 * (a10 * a22 - a12 * a20)
        + a02 * (a10 * b2 - b1 * a20)
    ) * inv
    x2 = (
        a00 * (a11 * b2 - b1 * a21)
        - a01 * (a10 * b2 - b1 * a20)
        + b0 * (a10 * a21 - a11 * a20)
    ) * inv
    return x0, x1, x2


def _validate_arc(
    pts: Sequence[Tuple[float, float]],
    cx: float,
    cy: float,
    r: float,
    cfg: PostProcessConfig,
) -> Optional[Tuple[bool, float, float, float, float]]:
    """Validate points against circle (cx, cy, r).

    Returns ``(clockwise, total_sweep_rad, adj_cx, adj_cy, adj_r)`` or None.
    """
    if r < cfg.arc_min_radius or r > cfg.arc_max_radius:
        return None

    tol = cfg.arc_tol
    # Check vertex radial errors and consistent monotonic angular steps
    prev_rx = pts[0][0] - cx
    prev_ry = pts[0][1] - cy
    if abs(math.hypot(prev_rx, prev_ry) - r) > tol:
        return None

    sign = 0
    total_sweep = 0.0
    max_step_rad = math.radians(35.0)
    max_sagitta = max(tol * 4.0, 0.12)
    max_sweep_rad = math.radians(350.0)
    for k in range(1, len(pts)):
        rx = pts[k][0] - cx
        ry = pts[k][1] - cy
        dist = math.hypot(rx, ry)
        if abs(dist - r) > tol:
            return None
        cross = prev_rx * ry - prev_ry * rx
        dot = prev_rx * rx + prev_ry * ry
        dtheta = math.atan2(cross, dot)
        if abs(dtheta) < 1e-7 or abs(dtheta) > max_step_rad:
            return None
        sagitta = r * (1.0 - math.cos(0.5 * dtheta))
        if sagitta > max_sagitta:
            return None
        step_sign = 1 if dtheta > 0.0 else -1
        if sign == 0:
            sign = step_sign
        elif step_sign != sign:
            return None
        total_sweep += dtheta
        if abs(total_sweep) > max_sweep_rad:
            return None
        prev_rx, prev_ry = rx, ry

    # Avoid near-full-circle endpoint coincidence ambiguity
    if (
        abs(total_sweep) > math.pi
        and math.hypot(pts[-1][0] - pts[0][0], pts[-1][1] - pts[0][1]) < 1e-3
    ):
        return None

    # Project center onto perpendicular bisector of (pts[0], pts[-1]) so
    # start and end radii match identically when possible.
    adj_cx, adj_cy, adj_r = cx, cy, r
    x0, y0 = pts[0]
    xn, yn = pts[-1]
    dx = xn - x0
    dy = yn - y0
    chord_sq = dx * dx + dy * dy
    if chord_sq > 1e-8:
        mx = 0.5 * (x0 + xn)
        my = 0.5 * (y0 + yn)
        t = ((cx - mx) * (-dy) + (cy - my) * dx) / chord_sq
        cand_cx = mx - t * dy
        cand_cy = my + t * dx
        cand_r = math.hypot(x0 - cand_cx, y0 - cand_cy)
        if cfg.arc_min_radius <= cand_r <= cfg.arc_max_radius:
            if all(
                abs(math.hypot(px - cand_cx, py - cand_cy) - cand_r) <= tol
                for px, py in pts
            ):
                adj_cx, adj_cy, adj_r = cand_cx, cand_cy, cand_r

    clockwise = sign < 0
    return clockwise, total_sweep, adj_cx, adj_cy, adj_r


def _fit_arcs_in_run(
    segs: Sequence[_MoveSeg],
    cfg: PostProcessConfig,
    stats: PostProcessStats,
    m83_e_residual: List[float],
) -> List[str]:
    """Greedily replace circular sub-sequences of a coplanar G1 run with G2/G3."""
    n = len(segs)
    min_segs = max(2, cfg.arc_min_points - 1)
    min_sweep_rad = math.radians(cfg.arc_min_angle_deg)
    if n < min_segs:
        return [s.raw_line for s in segs]

    out: List[str] = []
    i = 0
    while i < n:
        if n - i < min_segs:
            out.append(segs[i].raw_line)
            i += 1
            continue

        # Build point list starting at segs[i].(x0, y0)
        pts: List[Tuple[float, float]] = [(segs[i].x0, segs[i].y0)]
        for k in range(i, i + min_segs):
            pts.append((segs[k].x1, segs[k].y1))

        fit = _fit_circle_points(pts)
        best_end = -1
        best_arc = None
        if fit is not None:
            val = _validate_arc(pts, fit[0], fit[1], fit[2], cfg)
            if val is not None:
                best_end = i + min_segs
                best_arc = val
                # Greedily extend while points stay on the circle
                cur_cx, cur_cy, cur_r = val[2], val[3], val[4]
                j = i + min_segs
                while j < n:
                    nxt = (segs[j].x1, segs[j].y1)
                    pts.append(nxt)
                    # Fast check against current circle; refit if drift > 0.4*tol
                    err = abs(
                        math.hypot(nxt[0] - cur_cx, nxt[1] - cur_cy) - cur_r
                    )
                    if err <= cfg.arc_tol * 0.4:
                        val2 = _validate_arc(pts, cur_cx, cur_cy, cur_r, cfg)
                    else:
                        val2 = None
                    if val2 is None:
                        fit2 = _fit_circle_points(pts)
                        if fit2 is None:
                            pts.pop()
                            break
                        val2 = _validate_arc(
                            pts, fit2[0], fit2[1], fit2[2], cfg
                        )
                        if val2 is None:
                            pts.pop()
                            break
                    best_end = j + 1
                    best_arc = val2
                    cur_cx, cur_cy, cur_r = val2[2], val2[3], val2[4]
                    j += 1

        if best_arc is not None and abs(best_arc[1]) >= min_sweep_rad:
            # If the arc nearly closed a full circle and fewer than min_segs
            # segments remain in the run, split evenly into two halves so the
            # tail chords also form a valid second arc instead of G1 stubs.
            if (
                abs(best_arc[1]) > math.radians(300.0)
                and best_end < n
                and (n - best_end) < min_segs
                and (best_end - i) >= 2 * min_segs
            ):
                best_end = i + (n - i) // 2

            # Final exact refit on the accepted point range
            final_pts = [(segs[i].x0, segs[i].y0)] + [
                (segs[k].x1, segs[k].y1) for k in range(i, best_end)
            ]
            final_fit = _fit_circle_points(final_pts)
            if final_fit is not None:
                final_val = _validate_arc(
                    final_pts, final_fit[0], final_fit[1], final_fit[2], cfg
                )
                if final_val is not None:
                    best_arc = final_val

            clockwise, _sweep, cx, cy, _r = best_arc
            first_seg = segs[i]
            last_seg = segs[best_end - 1]
            cmd = "G2" if clockwise else "G3"
            i_off = cx - first_seg.x0
            j_off = cy - first_seg.y0

            parts = [
                cmd,
                f"X{_fmt_float(last_seg.x1, 6)}",
                f"Y{_fmt_float(last_seg.y1, 6)}",
                f"I{_fmt_float(i_off, 6)}",
                f"J{_fmt_float(j_off, 6)}",
            ]

            if first_seg.has_e:
                if first_seg.abs_e:
                    e_target = last_seg.e1
                    e_str = _fmt_e(e_target)
                    stats.arc_e_drift_mm += float(e_str) - e_target
                else:
                    exact_de = math.fsum(
                        segs[k].de for k in range(i, best_end)
                    )
                    emit_de = exact_de + m83_e_residual[0]
                    e_str = _fmt_e(emit_de)
                    emitted_val = float(e_str)
                    m83_e_residual[0] = emit_de - emitted_val
                    stats.arc_e_drift_mm += emitted_val - exact_de
                parts.append(f"E{e_str}")

            if first_seg.has_f:
                parts.append(f"F{_fmt_float(first_seg.f, 3)}")

            out.append(" ".join(parts))
            stats.arcs_fitted += 1
            stats.g1_segments_replaced += best_end - i
            i = best_end
        else:
            out.append(segs[i].raw_line)
            i += 1

    return out


# ---------------------------------------------------------------------------
# Pass 1: Feature profile injection + G2/G3 arc fitting
# ---------------------------------------------------------------------------


def _format_feature_cmd(
    feature: str,
    profile_params: Dict[str, float],
    feature_mode: str,
) -> Optional[str]:
    if feature_mode == "velocity_limit":
        parts = ["SET_VELOCITY_LIMIT"]
        for key, gcode_key, dec in PARAM_KEY_MAP:
            if key in profile_params:
                parts.append(f"{gcode_key}={_fmt_float(profile_params[key], dec)}")
        return " ".join(parts) if len(parts) > 1 else None
    # Default: Kalico [feature_accel] SET_PRINT_FEATURE
    parts = ["SET_PRINT_FEATURE", f"FEATURE={feature}"]
    for key, gcode_key, dec in PARAM_KEY_MAP:
        if key in profile_params:
            parts.append(f"{gcode_key}={_fmt_float(profile_params[key], dec)}")
    return " ".join(parts)


def _pass_features_and_arcs(
    lines: Sequence[str],
    cfg: PostProcessConfig,
    profile: Dict[str, Dict[str, float]],
    stats: PostProcessStats,
) -> List[str]:
    abs_xyz = True
    abs_e = True
    plane_xy = True
    cur_x: Optional[float] = None
    cur_y: Optional[float] = None
    cur_z: float = 0.0
    cur_e: float = 0.0
    cur_f: float = 0.0

    last_emitted_feature_cmd: Optional[str] = None
    m83_e_residual = [0.0]

    out: List[str] = []
    run: List[_MoveSeg] = []
    run_e_rate: Optional[float] = None

    def flush_run() -> None:
        nonlocal run, run_e_rate
        if not run:
            return
        if cfg.enable_arcs and len(run) >= max(2, cfg.arc_min_points - 1):
            out.extend(_fit_arcs_in_run(run, cfg, stats, m83_e_residual))
        else:
            for seg in run:
                out.append(seg.raw_line)
        run = []
        run_e_rate = None

    for idx, raw in enumerate(lines):
        line = raw.rstrip("\r\n")

        # Check slicer ;TYPE: comment
        tm = _TYPE_COMMENT_RE.match(line)
        if tm:
            flush_run()
            out.append(line)
            canon = normalize_feature_type(tm.group(1))
            stats.features_seen[canon] = stats.features_seen.get(canon, 0) + 1
            if cfg.enable_features:
                params = profile.get(canon, profile.get("default", {}))
                fcmd = _format_feature_cmd(canon, params, cfg.feature_mode)
                if fcmd and fcmd != last_emitted_feature_cmd:
                    out.append(fcmd)
                    last_emitted_feature_cmd = fcmd
                    stats.feature_transitions += 1
            continue

        code = _strip_comment(line).strip()
        if not code:
            # Blank or pure comment line: flush active arc run to preserve
            # exact comment placement.
            flush_run()
            out.append(line)
            continue

        cmd, words = _parse_standard_words(code)
        if cmd is None:
            flush_run()
            out.append(line)
            continue

        if cmd == "G90":
            flush_run()
            abs_xyz = True
            out.append(line)
            continue
        if cmd == "G91":
            flush_run()
            abs_xyz = False
            out.append(line)
            continue
        if cmd == "M82":
            flush_run()
            abs_e = True
            out.append(line)
            continue
        if cmd == "M83":
            flush_run()
            abs_e = False
            out.append(line)
            continue
        if cmd == "G17":
            flush_run()
            plane_xy = True
            out.append(line)
            continue
        if cmd in ("G18", "G19"):
            flush_run()
            plane_xy = False
            out.append(line)
            continue
        if cmd == "G28":
            flush_run()
            if not words or "X" in words:
                cur_x = None
            if not words or "Y" in words:
                cur_y = None
            if not words or "Z" in words:
                cur_z = 0.0
            out.append(line)
            continue
        if cmd == "G92":
            flush_run()
            if "X" in words:
                cur_x = words["X"]
            if "Y" in words:
                cur_y = words["Y"]
            if "Z" in words:
                cur_z = words["Z"]
            if "E" in words:
                cur_e = words["E"]
            out.append(line)
            continue

        if cmd in ("G0", "G1", "G2", "G3"):
            x0, y0, z0, e0 = cur_x, cur_y, cur_z, cur_e
            f_prev = cur_f
            has_f = "F" in words
            if has_f:
                cur_f = words["F"]

            if abs_xyz:
                x1 = words["X"] if "X" in words else cur_x
                y1 = words["Y"] if "Y" in words else cur_y
                z1 = words["Z"] if "Z" in words else cur_z
            else:
                x1 = (
                    (cur_x + words["X"])
                    if ("X" in words and cur_x is not None)
                    else cur_x
                )
                y1 = (
                    (cur_y + words["Y"])
                    if ("Y" in words and cur_y is not None)
                    else cur_y
                )
                z1 = cur_z + words.get("Z", 0.0)

            has_e = "E" in words
            if has_e:
                if abs_e:
                    e1 = words["E"]
                    de = e1 - e0
                else:
                    de = words["E"]
                    e1 = e0 + de
            else:
                e1 = e0
                de = 0.0

            cur_x, cur_y, cur_z, cur_e = x1, y1, z1, e1

            # Check eligibility for XY G1 arc fitting
            eligible = (
                cfg.enable_arcs
                and cmd == "G1"
                and abs_xyz
                and plane_xy
                and x0 is not None
                and y0 is not None
                and x1 is not None
                and y1 is not None
                and abs(z1 - z0) <= 1e-6
                and (not has_e or de > 0.0)
            )
            if eligible:
                ds = math.hypot(x1 - x0, y1 - y0)
                if ds <= 1e-6:
                    eligible = False
            else:
                ds = 0.0

            if not eligible:
                flush_run()
                out.append(line)
                continue

            seg = _MoveSeg(
                line_idx=idx,
                raw_line=line,
                x0=x0,
                y0=y0,
                x1=x1,
                y1=y1,
                z0=z0,
                z1=z1,
                e0=e0,
                e1=e1,
                de=de,
                has_e=has_e,
                has_f=has_f,
                f=cur_f,
                abs_e=abs_e,
                length=ds,
            )

            e_rate = (de / ds) if has_e else None
            if run:
                prev = run[-1]
                same_e_mode = prev.has_e == seg.has_e and prev.abs_e == seg.abs_e
                same_f = abs(prev.f - seg.f) <= 1e-3
                same_z = abs(prev.z1 - seg.z1) <= 1e-6
                contiguous = (
                    abs(prev.x1 - seg.x0) <= 1e-6
                    and abs(prev.y1 - seg.y0) <= 1e-6
                )
                rate_ok = True
                if e_rate is not None and run_e_rate is not None:
                    rate_ok = abs(e_rate - run_e_rate) <= max(
                        0.002, 0.15 * run_e_rate
                    )
                if not (
                    same_e_mode and same_f and same_z and contiguous and rate_ok
                ):
                    flush_run()
                    run_e_rate = e_rate
            else:
                run_e_rate = e_rate
                # If the very first move in a run changed F from the prior
                # move, make sure we keep its F tag.
                if not seg.has_f and abs(cur_f - f_prev) > 1e-3 and cur_f > 0.0:
                    seg.has_f = True

            run.append(seg)
            continue

        # Any other command breaks an active arc run
        flush_run()
        out.append(line)

    flush_run()
    return out


# ---------------------------------------------------------------------------
# Pass 2: CPAP overhang / bridge pre-spool lookahead
# ---------------------------------------------------------------------------


def _estimate_arc_length(
    x0: float,
    y0: float,
    x1: float,
    y1: float,
    i_off: float,
    j_off: float,
    clockwise: bool,
) -> float:
    r = math.hypot(i_off, j_off)
    if r <= 1e-9:
        return math.hypot(x1 - x0, y1 - y0)
    r0x, r0y = -i_off, -j_off
    r1x, r1y = (x1 - (x0 + i_off)), (y1 - (y0 + j_off))
    sweep = math.atan2(r0x * r1y - r0y * r1x, r0x * r1x + r0y * r1y)
    if sweep < 0.0:
        sweep += 2.0 * math.pi
    if clockwise:
        sweep -= 2.0 * math.pi
    if abs(sweep) < 1e-9 and math.hypot(x1 - x0, y1 - y0) < 1e-6:
        sweep = -2.0 * math.pi if clockwise else 2.0 * math.pi
    return r * abs(sweep)


def _pass_cpap_lookahead(
    lines: Sequence[str],
    cfg: PostProcessConfig,
    stats: PostProcessStats,
) -> List[str]:
    if not cfg.enable_cpap or cfg.cpap_mode == "firmware":
        return list(lines)
    if cfg.cpap_lead_s <= 0.0 and cfg.cpap_lead_mm <= 0.0:
        return list(lines)

    n = len(lines)
    t_at: List[float] = [0.0] * (n + 1)
    d_at: List[float] = [0.0] * (n + 1)
    fan_before: List[float] = [0.0] * n
    is_m106_p0: List[Optional[float]] = [None] * n
    type_at: List[Optional[str]] = [None] * n
    barrier_at: List[bool] = [False] * n

    abs_xyz = True
    cur_x: Optional[float] = None
    cur_y: Optional[float] = None
    cur_z: float = 0.0
    cur_f: float = 0.0
    cur_fan: float = 0.0
    cum_t = 0.0
    cum_d = 0.0

    for idx, line in enumerate(lines):
        t_at[idx] = cum_t
        d_at[idx] = cum_d
        fan_before[idx] = cur_fan

        tm = _TYPE_COMMENT_RE.match(line)
        if tm:
            type_at[idx] = normalize_feature_type(tm.group(1))
            continue

        code = _strip_comment(line).strip()
        if not code:
            continue
        cmd, words = _parse_standard_words(code)
        if cmd is None:
            continue

        if cmd == "G90":
            abs_xyz = True
        elif cmd == "G91":
            abs_xyz = False
        elif cmd == "G28":
            barrier_at[idx] = True
            cur_x = None
            cur_y = None
        elif cmd == "G92":
            if "X" in words:
                cur_x = words["X"]
            if "Y" in words:
                cur_y = words["Y"]
            if "Z" in words:
                cur_z = words["Z"]
        elif cmd == "M106":
            p_idx = int(round(words.get("P", 0.0)))
            if p_idx == 0:
                s_val = max(0.0, min(255.0, words.get("S", 255.0)))
                is_m106_p0[idx] = s_val
                cur_fan = s_val
        elif cmd == "M107":
            p_idx = int(round(words.get("P", 0.0)))
            if p_idx == 0:
                is_m106_p0[idx] = 0.0
                cur_fan = 0.0
        elif cmd in ("G0", "G1", "G2", "G3"):
            if "F" in words:
                cur_f = words["F"]
            x0, y0, z0 = cur_x, cur_y, cur_z
            if abs_xyz:
                x1 = words["X"] if "X" in words else cur_x
                y1 = words["Y"] if "Y" in words else cur_y
                z1 = words["Z"] if "Z" in words else cur_z
            else:
                x1 = (
                    (cur_x + words["X"])
                    if ("X" in words and cur_x is not None)
                    else cur_x
                )
                y1 = (
                    (cur_y + words["Y"])
                    if ("Y" in words and cur_y is not None)
                    else cur_y
                )
                z1 = cur_z + words.get("Z", 0.0)
            cur_x, cur_y, cur_z = x1, y1, z1

            dist = 0.0
            if x0 is not None and y0 is not None and x1 is not None and y1 is not None:
                if cmd in ("G2", "G3"):
                    dist = _estimate_arc_length(
                        x0,
                        y0,
                        x1,
                        y1,
                        words.get("I", 0.0),
                        words.get("J", 0.0),
                        cmd == "G2",
                    )
                else:
                    dist = math.sqrt(
                        (x1 - x0) ** 2 + (y1 - y0) ** 2 + (z1 - z0) ** 2
                    )
            if dist > 0.0 and cur_f > 0.0:
                cum_d += dist
                cum_t += dist / (cur_f / 60.0)

    t_at[n] = cum_t
    d_at[n] = cum_d

    # Identify all contiguous ;TYPE: sections
    type_indices = [i for i, t in enumerate(type_at) if t is not None]
    insert_before: Dict[int, List[str]] = {}
    suppress_lines = set()

    for pos_i, sec_start in enumerate(type_indices):
        feat = type_at[sec_start]
        if feat not in CPAP_TRIGGER_FEATURES:
            continue
        sec_end = (
            type_indices[pos_i + 1] if pos_i + 1 < len(type_indices) else n
        )

        # Find explicit primary fan commands inside the overhang/bridge section
        sec_fan_cmds = [
            (k, is_m106_p0[k])
            for k in range(sec_start, sec_end)
            if is_m106_p0[k] is not None
        ]
        if sec_fan_cmds:
            target_s = max(val for _, val in sec_fan_cmds if val is not None)
            explicit_in_sec = True
        else:
            target_s = float(
                cfg.cpap_bridge_speed
                if feat == "bridge"
                else cfg.cpap_overhang_speed
            )
            explicit_in_sec = False

        if target_s <= 0.0:
            continue

        # Walk backwards from sec_start by cpap_lead_s (and cpap_lead_mm)
        t_ref = t_at[sec_start]
        d_ref = d_at[sec_start]
        inj_idx = sec_start
        k = sec_start - 1
        while k >= 0:
            if barrier_at[k]:
                break
            inj_idx = k
            dt = t_ref - t_at[k]
            dd = d_ref - d_at[k]
            time_ok = cfg.cpap_lead_s <= 0.0 or dt >= cfg.cpap_lead_s
            dist_ok = cfg.cpap_lead_mm <= 0.0 or dd >= cfg.cpap_lead_mm
            if time_ok and dist_ok:
                break
            k -= 1

        # If fan is already at or above target_s at injection point and stays
        # there until sec_start, no pre-spool is needed.
        min_fan_in_window = fan_before[inj_idx]
        for m in range(inj_idx, sec_start):
            if is_m106_p0[m] is not None:
                min_fan_in_window = min(min_fan_in_window, is_m106_p0[m])
        if min_fan_in_window >= target_s - 0.5:
            continue

        prev_fan = fan_before[sec_start]
        actual_lead_s = t_ref - t_at[inj_idx]
        s_int = int(round(target_s))
        insert_before.setdefault(inj_idx, []).append(
            f"M106 S{s_int} ; kalico-post: cpap pre-spool for {feat} "
            f"(lead={actual_lead_s:.3f}s)"
        )
        stats.cpap_prespools_injected += 1

        # Suppress intervening lower M106/M107 between inj_idx and sec_start
        # so the blower does not spin down before reaching the overhang.
        for m in range(inj_idx, sec_start):
            if is_m106_p0[m] is not None and is_m106_p0[m] < target_s - 0.5:
                suppress_lines.add(m)
                stats.cpap_m106_suppressed += 1

        # Suppress redundant identical M106 right inside the start of section
        if explicit_in_sec:
            first_k, first_val = sec_fan_cmds[0]
            if first_val is not None and abs(first_val - target_s) <= 0.5:
                suppress_lines.add(first_k)
                stats.cpap_m106_suppressed += 1
        elif sec_end < n and prev_fan < target_s - 0.5:
            # Slicer did not emit its own M106 inside this section; check if
            # the next section immediately sets M106 before its first move.
            next_has_immediate_m106 = False
            for m in range(sec_end, min(sec_end + 8, n)):
                if is_m106_p0[m] is not None:
                    next_has_immediate_m106 = True
                    break
                c_m = _strip_comment(lines[m]).strip()
                cmd_m, _ = _parse_standard_words(c_m) if c_m else (None, {})
                if cmd_m in ("G0", "G1", "G2", "G3"):
                    break
            if not next_has_immediate_m106:
                prev_int = int(round(prev_fan))
                restore_cmd = (
                    f"M106 S{prev_int}" if prev_int > 0 else "M107"
                )
                insert_before.setdefault(sec_end, []).append(
                    f"{restore_cmd} ; kalico-post: cpap restore after {feat}"
                )
                stats.cpap_restores_injected += 1

    out: List[str] = []
    for idx, line in enumerate(lines):
        if idx in insert_before:
            out.extend(insert_before[idx])
        if idx in suppress_lines:
            out.append(f"; kalico-post: superseded {line}")
        else:
            out.append(line)
    return out


# ---------------------------------------------------------------------------
# Main post-processing entry point
# ---------------------------------------------------------------------------


def build_header_lines(
    cfg: PostProcessConfig, stats: PostProcessStats
) -> List[str]:
    header = [
        "; === Kalico Post-Processor Summary ===",
        (
            f"; profile={cfg.profile} feature_mode={cfg.feature_mode} "
            f"features_emitted={stats.feature_transitions}"
        ),
        (
            f"; arcs_fitted={stats.arcs_fitted} "
            f"g1_replaced={stats.g1_segments_replaced} "
            f"arc_tol={cfg.arc_tol:.4f}mm "
            f"e_drift={stats.arc_e_drift_mm:.9f}mm"
        ),
        (
            f"; cpap_prespools={stats.cpap_prespools_injected} "
            f"cpap_lead={cfg.cpap_lead_s:.3f}s "
            f"cpap_mode={cfg.cpap_mode}"
        ),
        "; =====================================",
    ]
    if cfg.emit_arc_pre_expand and cfg.enable_arcs and stats.arcs_fitted > 0:
        header.append("SET_ARC_PRE_EXPAND ENABLE=1")
    if cfg.enable_cpap and cfg.cpap_mode in ("firmware", "both"):
        fw_lead = max(0.0, min(0.500, cfg.cpap_lead_s))
        header.append(
            f"SET_CPAP_LOOKAHEAD ENABLE=1 SPINUP_LEAD={fw_lead:.3f}"
        )
    return header


def postprocess_lines(
    lines: Sequence[str],
    cfg: Optional[PostProcessConfig] = None,
) -> Tuple[List[str], PostProcessStats]:
    """Run all enabled post-processing passes on G-code lines."""
    if cfg is None:
        cfg = PostProcessConfig()
    profile = load_profile(cfg.profile)
    stats = PostProcessStats(input_lines=len(lines))

    pass1 = _pass_features_and_arcs(lines, cfg, profile, stats)
    pass2 = _pass_cpap_lookahead(pass1, cfg, stats)

    if cfg.emit_header:
        header = build_header_lines(cfg, stats)
        result = header + pass2
    else:
        result = pass2

    stats.output_lines = len(result)
    return result, stats


def postprocess_text(
    gcode_text: str,
    cfg: Optional[PostProcessConfig] = None,
) -> Tuple[str, PostProcessStats]:
    """Post-process a G-code string and return ``(output_text, stats)``."""
    lines = gcode_text.splitlines()
    out_lines, stats = postprocess_lines(lines, cfg)
    trailing_nl = "\n" if gcode_text.endswith("\n") or out_lines else ""
    return "\n".join(out_lines) + trailing_nl, stats


def format_report(cfg: PostProcessConfig, stats: PostProcessStats) -> str:
    feat_summary = ", ".join(
        f"{k}:{v}" for k, v in sorted(stats.features_seen.items())
    )
    return (
        "Kalico G-code Post-Processor Report\n"
        f"  Lines:               {stats.input_lines} -> {stats.output_lines}\n"
        f"  Profile:             {cfg.profile} ({cfg.feature_mode})\n"
        f"  Feature transitions: {stats.feature_transitions}\n"
        f"  Features seen:       {feat_summary or 'none'}\n"
        f"  Arcs fitted:         {stats.arcs_fitted} "
        f"({stats.g1_segments_replaced} G1 segments replaced, "
        f"E drift={stats.arc_e_drift_mm:.3e} mm)\n"
        f"  CPAP pre-spools:     {stats.cpap_prespools_injected} "
        f"(suppressed={stats.cpap_m106_suppressed}, "
        f"restores={stats.cpap_restores_injected}, "
        f"lead={cfg.cpap_lead_s:.3f}s, mode={cfg.cpap_mode})\n"
    )


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description=(
            "OrcaSlicer / PrusaSlicer semantic G-code post-processor for "
            "Kalico ([feature_accel], Track 5C G2/G3 arcs, CPAP pre-spool)."
        )
    )
    p.add_argument(
        "input",
        help="Input G-code file path (use '-' to read from stdin).",
    )
    out_grp = p.add_mutually_exclusive_group()
    out_grp.add_argument(
        "-i",
        "--in-place",
        action="store_true",
        help="Overwrite the input G-code file atomically in place.",
    )
    out_grp.add_argument(
        "-o",
        "--output",
        default=None,
        help="Output G-code file path (defaults to stdout).",
    )
    p.add_argument(
        "--profile",
        default="balanced",
        help=(
            "Feature motion profile name (balanced, quality, speed) or "
            "path to a custom JSON profile file (default: balanced)."
        ),
    )
    p.add_argument(
        "--feature-mode",
        choices=("feature_accel", "velocity_limit"),
        default="feature_accel",
        help=(
            "Command emitted on ;TYPE: transitions: 'feature_accel' emits "
            "SET_PRINT_FEATURE (default), 'velocity_limit' emits "
            "SET_VELOCITY_LIMIT directly."
        ),
    )
    p.add_argument(
        "--no-features",
        action="store_true",
        help="Disable per-feature motion profile injection.",
    )
    p.add_argument(
        "--no-arcs",
        action="store_true",
        help="Disable G2/G3 circular arc fitting.",
    )
    p.add_argument(
        "--arc-tol",
        type=float,
        default=0.025,
        help="Maximum radial deviation in mm for G2/G3 arc fitting (default: 0.025).",
    )
    p.add_argument(
        "--arc-min-points",
        type=int,
        default=4,
        help="Minimum consecutive vertices to fit an arc (default: 4).",
    )
    p.add_argument(
        "--arc-min-radius",
        type=float,
        default=0.5,
        help="Minimum fitted arc radius in mm (default: 0.5).",
    )
    p.add_argument(
        "--arc-max-radius",
        type=float,
        default=500.0,
        help="Maximum fitted arc radius in mm (default: 500.0).",
    )
    p.add_argument(
        "--arc-min-angle",
        type=float,
        default=10.0,
        help="Minimum arc sweep angle in degrees (default: 10.0).",
    )
    p.add_argument(
        "--emit-arc-pre-expand",
        action="store_true",
        help="Emit SET_ARC_PRE_EXPAND ENABLE=1 in the header when arcs are fitted.",
    )
    p.add_argument(
        "--no-cpap",
        action="store_true",
        help="Disable CPAP overhang/bridge pre-spool lookahead.",
    )
    p.add_argument(
        "--cpap-lead-s",
        type=float,
        default=0.25,
        help="CPAP pre-spool lead time in seconds (default: 0.25).",
    )
    p.add_argument(
        "--cpap-lead-mm",
        type=float,
        default=0.0,
        help="Optional minimum CPAP pre-spool lead distance in mm (default: 0.0).",
    )
    p.add_argument(
        "--cpap-overhang-speed",
        type=int,
        default=255,
        help="Fallback M106 S value (0-255) for overhangs without M106 (default: 255).",
    )
    p.add_argument(
        "--cpap-bridge-speed",
        type=int,
        default=255,
        help="Fallback M106 S value (0-255) for bridges without M106 (default: 255).",
    )
    p.add_argument(
        "--cpap-mode",
        choices=("m106", "firmware", "both"),
        default="m106",
        help=(
            "CPAP lookahead mode: 'm106' injects early M106 triggers (default), "
            "'firmware' emits SET_CPAP_LOOKAHEAD, 'both' does both."
        ),
    )
    p.add_argument(
        "--no-header",
        action="store_true",
        help="Do not inject the summary comment header at the top of output.",
    )
    p.add_argument(
        "--report",
        action="store_true",
        help="Print a post-processing summary report to stderr.",
    )
    return p


def _write_atomic(path: str, text: str) -> None:
    parent = os.path.dirname(os.path.abspath(path)) or "."
    mode = None
    if os.path.exists(path):
        mode = os.stat(path).st_mode
    fd, tmp_path = tempfile.mkstemp(prefix=".kalico_post_", dir=parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
            fh.write(text)
        if mode is not None:
            os.chmod(tmp_path, mode)
        os.replace(tmp_path, path)
    except Exception:
        if os.path.exists(tmp_path):
            os.unlink(tmp_path)
        raise


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.in_place and args.input == "-":
        parser.error("--in-place cannot be used with stdin ('-')")

    cfg = PostProcessConfig(
        profile=args.profile,
        enable_features=not args.no_features,
        feature_mode=args.feature_mode,
        enable_arcs=not args.no_arcs,
        arc_tol=args.arc_tol,
        arc_min_points=args.arc_min_points,
        arc_min_radius=args.arc_min_radius,
        arc_max_radius=args.arc_max_radius,
        arc_min_angle_deg=args.arc_min_angle,
        emit_arc_pre_expand=args.emit_arc_pre_expand,
        enable_cpap=not args.no_cpap,
        cpap_lead_s=args.cpap_lead_s,
        cpap_lead_mm=args.cpap_lead_mm,
        cpap_overhang_speed=max(0, min(255, args.cpap_overhang_speed)),
        cpap_bridge_speed=max(0, min(255, args.cpap_bridge_speed)),
        cpap_mode=args.cpap_mode,
        emit_header=not args.no_header,
    )

    if args.input == "-":
        src_text = sys.stdin.read()
    else:
        with open(args.input, "r", encoding="utf-8", errors="replace") as fh:
            src_text = fh.read()

    out_text, stats = postprocess_text(src_text, cfg)

    if args.in_place:
        _write_atomic(args.input, out_text)
    elif args.output and args.output != "-":
        _write_atomic(args.output, out_text)
    else:
        sys.stdout.write(out_text)

    if args.report:
        sys.stderr.write(format_report(cfg, stats))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
