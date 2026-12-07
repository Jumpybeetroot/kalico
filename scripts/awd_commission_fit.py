#!/usr/bin/env python3
"""Offline CLI fitter & 5-minute verification coupon generator for Dual-Ouroboros AWD.

Runs the exact same pure-Python fitters as ``[awd_commission]`` on saved logs:
  - ``--iq-log <csv>``         : ``tmc4671_iq_logger`` CSV (friction, cogging, RLS dynamics)
  - ``--cogging-log <csv>``    : optional dedicated slow-sweep CSV
  - ``--ring-json <json>``     : saved 3x3 ``BELT_STRETCH_CALIBRATE`` JSON
  - ``--resonances-x <csv...>``: ``TEST_RESONANCES`` / ``SHAPER_CALIBRATE`` X CSVs
  - ``--resonances-y <csv...>``: ``TEST_RESONANCES`` / ``SHAPER_CALIBRATE`` Y CSVs
  - ``--out-cfg <path>``       : write ready-to-paste ``awd_calibrated.cfg``
  - ``--out-json <path>``      : optional structured JSON report
  - ``--coupon <out.gcode>``   : generate 5-minute verification print coupon
                                 (sharp 90 deg corners, R=1.5/2.5/5.0 mm G2/G3
                                 holes, seam-blend tower, overhang bridge)

This file may be distributed under the terms of the GNU GPLv3 license.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import sys


REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
EXTRAS_DIR = os.path.join(REPO_ROOT, "klippy", "extras")


def _load_extra(name):
    mod_name = f"_awd_cli_{name}"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    path = os.path.join(EXTRAS_DIR, f"{name}.py")
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


# ---------------------------------------------------------------------------
# 5-Minute Verification Print Coupon Generator
# ---------------------------------------------------------------------------

class _CouponBuilder:
    """Minimal, self-contained G-code builder with exact time/extrusion tracking."""

    def __init__(
        self,
        *,
        bed_x=300.0,
        bed_y=300.0,
        nozzle_temp=210.0,
        bed_temp=60.0,
        layer_height=0.20,
        line_width=0.45,
        filament_diameter=1.75,
        print_speed=180.0,
        first_layer_speed=50.0,
        bridge_speed=60.0,
        travel_speed=300.0,
        max_accel=20000.0,
        retract_mm=0.6,
        retract_speed=40.0,
    ):
        self.bed_x = float(bed_x)
        self.bed_y = float(bed_y)
        self.cx = 0.5 * self.bed_x
        self.cy = 0.5 * self.bed_y
        self.nozzle_temp = float(nozzle_temp)
        self.bed_temp = float(bed_temp)
        self.lh = float(layer_height)
        self.lw = float(line_width)
        self.fil_area = math.pi * (0.5 * float(filament_diameter)) ** 2
        self.e_per_mm = (self.lh * self.lw) / self.fil_area
        self.print_speed = float(print_speed)
        self.first_layer_speed = float(first_layer_speed)
        self.bridge_speed = float(bridge_speed)
        self.travel_speed = float(travel_speed)
        self.max_accel = float(max_accel)
        self.retract_mm = float(retract_mm)
        self.retract_speed = float(retract_speed)

        self.lines = []
        self.x = 0.0
        self.y = 0.0
        self.z = 0.0
        self.current_accel = self.max_accel
        self.total_time_s = 0.0
        self.total_filament_mm = 0.0
        self.retracted = False
        self.arc_counts = {"G2": 0, "G3": 0}
        self.hole_radii_mm = []
        self.min_x = float("inf")
        self.max_x = float("-inf")
        self.min_y = float("inf")
        self.max_y = float("-inf")
        self.max_z = 0.0

    def _track_xy(self, x, y):
        self.min_x = min(self.min_x, x)
        self.max_x = max(self.max_x, x)
        self.min_y = min(self.min_y, y)
        self.max_y = max(self.max_y, y)

    def _add_move_time(self, dist_mm, speed_mm_s):
        if dist_mm <= 0.0 or speed_mm_s <= 0.0:
            return
        a = max(500.0, self.current_accel)
        # Trapezoidal/triangular move duration estimate
        t_ramp = speed_mm_s / a
        d_ramp = speed_mm_s * t_ramp
        if dist_mm >= d_ramp:
            self.total_time_s += t_ramp + (dist_mm - d_ramp) / speed_mm_s
        else:
            self.total_time_s += 2.0 * math.sqrt(dist_mm / a)

    def comment(self, text):
        self.lines.append(f"; {text}")

    def raw(self, line):
        self.lines.append(line)

    def set_accel(self, accel_mm_s2):
        a = min(self.max_accel, max(1000.0, float(accel_mm_s2)))
        if abs(a - self.current_accel) > 1.0:
            self.current_accel = a
            self.lines.append(f"SET_VELOCITY_LIMIT ACCEL={a:.0f}")

    def retract(self):
        if not self.retracted and self.retract_mm > 0.0:
            self.lines.append(
                f"G1 E-{self.retract_mm:.4f} F{self.retract_speed * 60.0:.0f}"
            )
            self.total_time_s += self.retract_mm / self.retract_speed
            self.retracted = True

    def unretract(self):
        if self.retracted and self.retract_mm > 0.0:
            self.lines.append(
                f"G1 E{self.retract_mm:.4f} F{self.retract_speed * 60.0:.0f}"
            )
            self.total_time_s += self.retract_mm / self.retract_speed
            self.retracted = False

    def move_z(self, z_mm):
        dz = abs(float(z_mm) - self.z)
        self.z = float(z_mm)
        self.max_z = max(self.max_z, self.z)
        self.lines.append(f"G0 Z{self.z:.3f} F1200")
        self.total_time_s += dz / 20.0

    def travel(self, x_mm, y_mm):
        x, y = float(x_mm), float(y_mm)
        dist = math.hypot(x - self.x, y - self.y)
        if dist > 2.0:
            self.retract()
        self.lines.append(f"G0 X{x:.3f} Y{y:.3f} F{self.travel_speed * 60.0:.0f}")
        self._add_move_time(dist, self.travel_speed)
        self.x, self.y = x, y
        self._track_xy(x, y)

    def extrude_to(self, x_mm, y_mm, speed_mm_s=None, flow_mult=1.0):
        self.unretract()
        x, y = float(x_mm), float(y_mm)
        spd = self.print_speed if speed_mm_s is None else float(speed_mm_s)
        dist = math.hypot(x - self.x, y - self.y)
        if dist <= 1e-6:
            return
        e = dist * self.e_per_mm * float(flow_mult)
        self.lines.append(f"G1 X{x:.3f} Y{y:.3f} E{e:.5f} F{spd * 60.0:.0f}")
        self._add_move_time(dist, spd)
        self.total_filament_mm += e
        self.x, self.y = x, y
        self._track_xy(x, y)

    def extrude_arc_circle(self, xc, yc, radius, *, ccw=True, speed_mm_s=None, start_angle=0.0):
        """Extrude a full circle using two exact 180-degree G3 (CCW) or G2 (CW) arcs."""
        r = float(radius)
        spd = self.print_speed if speed_mm_s is None else float(speed_mm_s)
        x0 = xc + r * math.cos(start_angle)
        y0 = yc + r * math.sin(start_angle)
        x1 = xc - r * math.cos(start_angle)
        y1 = yc - r * math.sin(start_angle)

        self.travel(x0, y0)
        self.unretract()
        cmd = "G3" if ccw else "G2"
        half_len = math.pi * r
        e_half = half_len * self.e_per_mm

        # First 180 deg arc: (x0, y0) -> (x1, y1), center offset (xc - x0, yc - y0)
        i0 = xc - x0
        j0 = yc - y0
        self.lines.append(
            f"{cmd} X{x1:.3f} Y{y1:.3f} I{i0:.4f} J{j0:.4f} E{e_half:.5f} F{spd * 60.0:.0f}"
        )
        # Second 180 deg arc: (x1, y1) -> (x0, y0), center offset (xc - x1, yc - y1)
        i1 = xc - x1
        j1 = yc - y1
        self.lines.append(
            f"{cmd} X{x0:.3f} Y{y0:.3f} I{i1:.4f} J{j1:.4f} E{e_half:.5f} F{spd * 60.0:.0f}"
        )
        self.arc_counts[cmd] += 2
        self._add_move_time(2.0 * half_len, spd)
        self.total_filament_mm += 2.0 * e_half
        self.x, self.y = x0, y0
        self._track_xy(xc - r, yc - r)
        self._track_xy(xc + r, yc + r)

    def extrude_polygon(self, pts, speed_mm_s=None, close=True):
        if len(pts) < 2:
            return
        self.travel(pts[0][0], pts[0][1])
        for px, py in pts[1:]:
            self.extrude_to(px, py, speed_mm_s=speed_mm_s)
        if close:
            self.extrude_to(pts[0][0], pts[0][1], speed_mm_s=speed_mm_s)

    def extrude_rect(self, x0, y0, x1, y1, speed_mm_s=None):
        self.extrude_polygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], speed_mm_s=speed_mm_s)


def generate_verification_coupon_gcode(
    *,
    bed_x=300.0,
    bed_y=300.0,
    nozzle_temp=210.0,
    bed_temp=60.0,
    layer_height=0.20,
    line_width=0.45,
    filament_diameter=1.75,
    print_speed=180.0,
    max_accel=20000.0,
):
    """Generate a ~5-minute Dual-Ouroboros AWD verification coupon G-code.

    Features included on a single 60x44 mm base plate (zero overlap):
      1. Precision ``G2``/``G3`` holes: ``R = 1.5 mm`` (G3), ``R = 2.5 mm`` (G2),
         and ``R = 5.0 mm`` (G3) through the 2.0 mm base plate.
      2. Sharp 90-degree corner L-wall (28x14.5 mm, Z = 2.2..12.0 mm) with
         stepped acceleration bands for ringing / corner-rounding inspection.
      3. Seam-blend cylindrical tower (R = 6.0 mm, Z = 2.2..16.0 mm) with
         aligned Z-seam, controlled retraction, and inward wipe.
      4. Overhang bridge (20 mm free air span between two piers at Z = 8.2..9.4 mm
         with 100% part cooling fan).

    Returns ``(gcode_text, metadata_dict)``.
    """
    b = _CouponBuilder(
        bed_x=bed_x,
        bed_y=bed_y,
        nozzle_temp=nozzle_temp,
        bed_temp=bed_temp,
        layer_height=layer_height,
        line_width=line_width,
        filament_diameter=filament_diameter,
        print_speed=print_speed,
        max_accel=max_accel,
    )
    cx, cy = b.cx, b.cy
    lw = b.lw
    lh = b.lh

    # Feature coordinates (relative to bed center)
    plate_x0, plate_x1 = cx - 30.0, cx + 30.0
    plate_y0, plate_y1 = cy - 22.0, cy + 22.0
    holes = (
        ("R1.5", cx - 20.0, cy - 13.0, 1.5, True),   # G3 CCW
        ("R2.5", cx - 10.0, cy - 13.0, 2.5, False),  # G2 CW
        ("R5.0", cx + 5.0,  cy - 13.0, 5.0, True),   # G3 CCW
    )
    b.hole_radii_mm = [h[3] for h in holes]

    # Sharp 90-degree L-wall outer & inner polylines (2.7 mm thick = 6 line widths)
    l_x0, l_x1 = cx - 26.0, cx + 2.0
    l_y0, l_y1 = cy + 5.0, cy + 19.5
    l_t = 2.7
    l_poly_outer = [
        (l_x0, l_y0),
        (l_x1, l_y0),
        (l_x1, l_y0 + l_t),
        (l_x0 + l_t, l_y0 + l_t),
        (l_x0 + l_t, l_y1),
        (l_x0, l_y1),
    ]
    l_poly_inner = [
        (l_x0 + lw, l_y0 + lw),
        (l_x1 - lw, l_y0 + lw),
        (l_x1 - lw, l_y0 + l_t - lw),
        (l_x0 + l_t - lw, l_y0 + l_t - lw),
        (l_x0 + l_t - lw, l_y1 - lw),
        (l_x0 + lw, l_y1 - lw),
    ]

    # Overhang bridge piers & 20 mm free air span
    br_y0, br_y1 = cy - 3.5, cy + 1.5
    pier_l = (cx - 26.0, br_y0, cx - 22.0, br_y1)
    pier_r = (cx - 2.0, br_y0, cx + 2.0, br_y1)

    # Seam-blend cylindrical tower
    tw_x, tw_y, tw_r = cx + 19.0, cy + 9.0, 6.0

    # Start sequence
    body = []
    b.comment("START_SEQUENCE")
    b.raw("G90 ; absolute positioning")
    b.raw("M83 ; relative extrusion")
    b.raw(f"M140 S{bed_temp:.0f}")
    b.raw(f"M104 S{nozzle_temp:.0f}")
    b.raw("G28 ; home all axes")
    b.raw(f"M190 S{bed_temp:.0f}")
    b.raw(f"M109 S{nozzle_temp:.0f}")
    b.raw("M106 S0 ; fan off for first layer")

    # Short prime line along front edge
    b.comment("PRIME_LINE")
    b.move_z(0.28)
    b.travel(plate_x0, plate_y0 - 6.0)
    b.extrude_to(plate_x0 + 40.0, plate_y0 - 6.0, speed_mm_s=40.0, flow_mult=1.2)
    b.retract()

    # Layers: 1..70 (Z = 0.20 .. 14.00 mm, ~4.8 min print time)
    total_layers = int(round(14.0 / lh))
    base_layers = int(round(2.0 / lh))          # Z <= 2.0 mm
    bridge_start_layer = int(round(7.2 / lh))   # Z = 7.2 mm
    bridge_end_layer = int(round(8.2 / lh))     # Z = 8.2 mm
    corner_end_layer = int(round(10.0 / lh))    # Z = 10.0 mm

    for layer_idx in range(1, total_layers + 1):
        z_mm = layer_idx * lh
        b.comment(f"LAYER:{layer_idx} Z={z_mm:.2f}")
        b.move_z(z_mm)
        spd = b.first_layer_speed if layer_idx == 1 else b.print_speed

        if layer_idx == 2:
            b.raw("M106 S180 ; normal part cooling")

        # 1. Base plate with R=1.5 / 2.5 / 5.0 mm G2/G3 holes
        if layer_idx <= base_layers:
            b.set_accel(min(max_accel, 10000.0 if layer_idx == 1 else 15000.0))
            b.comment("FEATURE: BASE_PLATE_90DEG_OUTLINE")
            b.extrude_rect(plate_x0, plate_y0, plate_x1, plate_y1, speed_mm_s=spd)
            b.extrude_rect(
                plate_x0 + lw, plate_y0 + lw, plate_x1 - lw, plate_y1 - lw, speed_mm_s=spd
            )
            for tag, hx, hy, hr, ccw in holes:
                b.comment(f"FEATURE: G2_G3_HOLE_{tag}")
                b.extrude_arc_circle(hx, hy, hr, ccw=ccw, speed_mm_s=min(spd, 100.0))
                b.extrude_arc_circle(hx, hy, hr + lw, ccw=ccw, speed_mm_s=min(spd, 100.0))

            # Clean horizontal infill bands on solid top/bottom layers (skip hole band)
            if layer_idx in (1, 2, base_layers - 1, base_layers):
                step_y = lw * 1.15 if layer_idx in (1, base_layers) else lw * 2.2
                y_cur = plate_y0 + 2.0 * lw
                flip = False
                while y_cur <= plate_y1 - 2.0 * lw:
                    # Clip infill segments against circular holes
                    intervals = [(plate_x0 + 2.0 * lw, plate_x1 - 2.0 * lw)]
                    for _, hx, hy, hr, _ in holes:
                        dy = abs(y_cur - hy)
                        r_excl = hr + 2.0 * lw
                        if dy < r_excl:
                            dx = math.sqrt(r_excl * r_excl - dy * dy)
                            cut_lo, cut_hi = hx - dx, hx + dx
                            new_iv = []
                            for a, c in intervals:
                                if cut_hi <= a or cut_lo >= c:
                                    new_iv.append((a, c))
                                else:
                                    if a < cut_lo:
                                        new_iv.append((a, cut_lo))
                                    if c > cut_hi:
                                        new_iv.append((cut_hi, c))
                            intervals = new_iv
                    if flip:
                        intervals = [(c, a) for a, c in reversed(intervals)]
                    for xa, xb in intervals:
                        if abs(xb - xa) >= 1.0:
                            b.travel(xa, y_cur)
                            b.extrude_to(xb, y_cur, speed_mm_s=spd)
                    flip = not flip
                    y_cur += step_y
            continue

        # 2. Sharp 90-degree corner ringing L-wall (Z = 2.2 .. 12.0 mm)
        if layer_idx <= corner_end_layer:
            band = min(4, int((z_mm - 2.0) // 2.0))
            band_accel = min(max_accel, 10000.0 + 5000.0 * band)
            b.set_accel(band_accel)
            b.comment(f"FEATURE: SHARP_90DEG_CORNER_WALL ACCEL={band_accel:.0f}")
            b.extrude_polygon(l_poly_outer, speed_mm_s=spd)
            b.extrude_polygon(l_poly_inner, speed_mm_s=spd)

        # 3. Overhang bridge piers (Z = 2.2 .. 8.0) & 20 mm bridge (Z = 8.2 .. 9.4)
        if layer_idx < bridge_start_layer:
            b.set_accel(min(max_accel, 15000.0))
            b.comment("FEATURE: OVERHANG_BRIDGE_PIERS")
            for x0, y0, x1, y1 in (pier_l, pier_r):
                b.extrude_rect(x0, y0, x1, y1, speed_mm_s=spd)
                b.extrude_rect(x0 + lw, y0 + lw, x1 - lw, y1 - lw, speed_mm_s=spd)
        elif layer_idx <= bridge_end_layer:
            if layer_idx == bridge_start_layer:
                b.raw("M106 S255 ; 100% fan for overhang bridge")
            b.set_accel(min(max_accel, 8000.0))
            b.comment("FEATURE: OVERHANG_BRIDGE_20MM_SPAN")
            b.extrude_rect(pier_l[0], br_y0, pier_r[2], br_y1, speed_mm_s=b.bridge_speed)
            y_cur = br_y0 + lw
            flip = False
            while y_cur <= br_y1 - lw + 1e-6:
                xa, xb = (pier_l[0] + lw, pier_r[2] - lw)
                if flip:
                    xa, xb = xb, xa
                b.travel(xa, y_cur)
                b.extrude_to(xb, y_cur, speed_mm_s=b.bridge_speed)
                flip = not flip
                y_cur += lw
            if layer_idx == bridge_end_layer:
                b.raw("M106 S180 ; restore normal cooling")

        # 4. Seam-blend cylindrical tower (Z = 2.2 .. 16.0 mm)
        b.set_accel(min(max_accel, 15000.0))
        b.comment("FEATURE: SEAM_BLEND_TOWER")
        seam_angle = -0.5 * math.pi  # aligned front seam (-Y)
        b.extrude_arc_circle(
            tw_x, tw_y, tw_r - lw, ccw=True, speed_mm_s=min(spd, 140.0), start_angle=seam_angle
        )
        b.extrude_arc_circle(
            tw_x, tw_y, tw_r, ccw=True, speed_mm_s=min(spd, 120.0), start_angle=seam_angle
        )
        # Controlled inward seam-blend wipe + retract
        b.comment("FEATURE: SEAM_BLEND_WIPE")
        b.retract()
        b.lines.append(
            f"G0 X{tw_x:.3f} Y{tw_y - tw_r + 1.2:.3f} F{b.travel_speed * 60.0:.0f}"
        )
        b.x, b.y = tw_x, tw_y - tw_r + 1.2

    # Snapshot printed-part bounding box before end-park travel
    part_bbox = (b.min_x, b.max_x, b.min_y, b.max_y, b.max_z)

    # End sequence
    b.comment("END_SEQUENCE")
    b.retract()
    b.move_z(b.max_z + 10.0)
    b.travel(10.0, bed_y - 10.0)
    b.raw("M106 S0")
    b.raw("M104 S0")
    b.raw("M140 S0")
    b.raw("M84")

    est_min = b.total_time_s / 60.0
    fil_cm3 = (b.total_filament_mm * b.fil_area) / 1000.0
    header = [
        "; ===========================================================================",
        "; Kalico Dual-Ouroboros AWD 5-Minute Verification Print Coupon",
        f"; Estimated print time : {est_min:.2f} min ({b.total_time_s:.0f} s)",
        f"; Filament used        : {b.total_filament_mm:.1f} mm ({fil_cm3:.2f} cm^3)",
        f"; Layer height / width : {lh:.2f} mm / {lw:.2f} mm  |  Layers: {total_layers}",
        f"; Max speed / accel    : {print_speed:.0f} mm/s / {max_accel:.0f} mm/s^2",
        f"; Bounding box XY (mm) : X[{part_bbox[0]:.1f}, {part_bbox[1]:.1f}] Y[{part_bbox[2]:.1f}, {part_bbox[3]:.1f}] Z[0, {part_bbox[4]:.1f}]",
        f"; Features:",
        f";   1. Sharp 90 deg corner ringing L-wall (Z=2.2..10.0 mm, stepped accel)",
        f";   2. Precision G2/G3 holes: R=1.5 mm (G3), R=2.5 mm (G2), R=5.0 mm (G3)",
        f";   3. Seam-blend tower (R={tw_r:.1f} mm, Z=2.2..14.0 mm, aligned seam + wipe)",
        f";   4. Overhang bridge (20.0 mm clear span, Z=7.2..8.2 mm, 100% fan)",
        "; ===========================================================================",
        "",
    ]

    meta = {
        "estimated_time_s": round(b.total_time_s, 1),
        "estimated_time_min": round(est_min, 2),
        "filament_mm": round(b.total_filament_mm, 1),
        "filament_cm3": round(fil_cm3, 3),
        "total_layers": total_layers,
        "max_z_mm": round(part_bbox[4], 2),
        "bbox_mm": {
            "x_min": round(part_bbox[0], 2),
            "x_max": round(part_bbox[1], 2),
            "y_min": round(part_bbox[2], 2),
            "y_max": round(part_bbox[3], 2),
        },
        "hole_radii_mm": list(b.hole_radii_mm),
        "arc_counts": dict(b.arc_counts),
        "bridge_span_mm": 20.0,
    }
    return "\n".join(header + b.lines) + "\n", meta


def write_verification_coupon(out_path, **kwargs):
    gcode_text, meta = generate_verification_coupon_gcode(**kwargs)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        fh.write(gcode_text)
    return out_path, meta


# ---------------------------------------------------------------------------
# CLI Entry Point
# ---------------------------------------------------------------------------

def _flatten_paths(raw_list):
    out = []
    for item in raw_list or ():
        for part in str(item).split(","):
            p = part.strip()
            if p:
                out.append(p)
    return out


def build_arg_parser():
    p = argparse.ArgumentParser(
        description=(
            "Offline Dual-Ouroboros AWD commissioning fitter & 5-minute "
            "verification coupon generator."
        )
    )
    p.add_argument("--iq-log", nargs="+", help="tmc4671_iq_logger CSV file(s)")
    p.add_argument("--cogging-log", nargs="+", help="Dedicated slow constant-velocity sweep CSV file(s)")
    p.add_argument("--ring-json", help="Saved 3x3 BELT_STRETCH_CALIBRATE JSON file")
    p.add_argument("--resonances-x", nargs="+", help="TEST_RESONANCES / SHAPER_CALIBRATE X CSV file(s)")
    p.add_argument("--resonances-y", nargs="+", help="TEST_RESONANCES / SHAPER_CALIBRATE Y CSV file(s)")
    p.add_argument("--out-cfg", help="Output path for ready-to-paste awd_calibrated.cfg")
    p.add_argument("--out-json", help="Optional output path for machine-readable JSON report")
    p.add_argument("--coupon", help="Generate 5-minute verification print coupon G-code at this path")

    # Hardware / physics parameters
    p.add_argument("--rotation-distance", type=float, default=40.0)
    p.add_argument("--kt", type=float, default=0.1556, help="Torque constant (N*m/Apeak)")
    p.add_argument("--run-current", type=float, default=2.5, help="Driver run_current (A)")
    p.add_argument("--burst-current-ma", type=float, default=3500.0, help="Stator burst limit (<=3500 mA)")
    p.add_argument("--flux-offset-ma", type=float, default=0.0, help="Field weakening |I_d| offset (mA)")
    p.add_argument("--current-scale-ma-lsb", type=float, default=1.272)
    p.add_argument("--motors-per-belt", type=int, default=2)
    p.add_argument("--mass-x-kg", type=float, default=0.204)
    p.add_argument("--mass-y-kg", type=float, default=0.717)
    p.add_argument("--rotor-inertia", type=float, default=8.2e-6, help="Rotor inertia (kg*m^2; 82 g*cm^2 = 8.2e-6)")
    p.add_argument("--kinematics", choices=("corexy", "cartesian"), default="corexy")
    p.add_argument("--notch-freq", type=float, default=None)
    p.add_argument("--notch-q", type=float, default=2.0)
    p.add_argument("--notch-depth-db", type=float, default=-12.0)
    p.add_argument("--pwm-freq", type=float, default=25000.0)
    p.add_argument("--target-accel", type=float, default=20000.0)
    p.add_argument("--sync-names", default="awd_a_loop,awd_b_loop")
    p.add_argument("--drivers", default="stepper_x,stepper_x1,stepper_y,stepper_y1")

    # Coupon print options
    p.add_argument("--bed-x", type=float, default=300.0)
    p.add_argument("--bed-y", type=float, default=300.0)
    p.add_argument("--nozzle-temp", type=float, default=210.0)
    p.add_argument("--bed-temp", type=float, default=60.0)
    p.add_argument("--coupon-speed", type=float, default=180.0)
    p.add_argument("--coupon-accel", type=float, default=20000.0)
    p.add_argument("--layer-height", type=float, default=0.20)
    p.add_argument("--line-width", type=float, default=0.45)
    p.add_argument("--filament-diameter", type=float, default=1.75)
    p.add_argument("--strict", action="store_true", help="Exit non-zero if overall status is FAIL")
    return p


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    did_work = False

    if args.coupon:
        out_path, meta = write_verification_coupon(
            args.coupon,
            bed_x=args.bed_x,
            bed_y=args.bed_y,
            nozzle_temp=args.nozzle_temp,
            bed_temp=args.bed_temp,
            layer_height=args.layer_height,
            line_width=args.line_width,
            filament_diameter=args.filament_diameter,
            print_speed=args.coupon_speed,
            max_accel=args.coupon_accel,
        )
        print(
            f"Generated verification coupon: {out_path} "
            f"(~{meta['estimated_time_min']:.2f} min, {meta['filament_mm']:.0f} mm filament, "
            f"holes R={meta['hole_radii_mm']} mm, arcs G2={meta['arc_counts']['G2']}/G3={meta['arc_counts']['G3']})"
        )
        did_work = True

    iq_paths = _flatten_paths(args.iq_log)
    cog_paths = _flatten_paths(args.cogging_log)
    res_x_paths = _flatten_paths(args.resonances_x)
    res_y_paths = _flatten_paths(args.resonances_y)

    run_fit = any((iq_paths, cog_paths, args.ring_json, res_x_paths, res_y_paths, args.out_cfg, args.out_json))
    if run_fit:
        comm = _load_extra("awd_commission")
        iq_mod = _load_extra("tmc4671_iq_logger")

        iq_samples = []
        for path in iq_paths:
            iq_samples.extend(iq_mod.read_samples_csv(path))
        cog_samples = []
        for path in cog_paths:
            cog_samples.extend(iq_mod.read_samples_csv(path))

        ring_payload = None
        if args.ring_json:
            with open(args.ring_json, "r", encoding="utf-8") as fh:
                ring_payload = json.load(fh)

        sync_names = tuple(s.strip() for s in args.sync_names.split(",") if s.strip())
        drivers = tuple(s.strip() for s in args.drivers.split(",") if s.strip())

        report = comm.run_commissioning_fit(
            iq_samples=iq_samples or None,
            cogging_samples=cog_samples or None,
            ring_payload=ring_payload,
            resonances_x_paths=res_x_paths or None,
            resonances_y_paths=res_y_paths or None,
            rotation_distance_mm=args.rotation_distance,
            kt_nm_per_a=args.kt,
            run_current_a=args.run_current,
            burst_current_ma=args.burst_current_ma,
            flux_offset_ma=args.flux_offset_ma,
            current_scale_ma_lsb=args.current_scale_ma_lsb,
            motors_per_belt=args.motors_per_belt,
            mass_x_kg=args.mass_x_kg,
            mass_y_kg=args.mass_y_kg,
            rotor_inertia_kg_m2=args.rotor_inertia,
            kinematics=args.kinematics,
            notch_freq_hz=args.notch_freq,
            notch_q=args.notch_q,
            notch_depth_db=args.notch_depth_db,
            fs_pwm_hz=args.pwm_freq,
            target_accel_mm_s2=args.target_accel,
            sync_names=sync_names,
            driver_names=drivers,
        )

        out_cfg_written = None
        if args.out_cfg:
            out_cfg_written = comm.write_calibrated_cfg(report, args.out_cfg)
        if args.out_json:
            parent = os.path.dirname(os.path.abspath(args.out_json))
            if parent and not os.path.exists(parent):
                os.makedirs(parent, exist_ok=True)
            with open(args.out_json, "w", encoding="utf-8") as fh:
                json.dump(report, fh, indent=2, sort_keys=True)

        print(comm.format_commission_report(report, out_cfg_path=out_cfg_written))
        did_work = True
        if args.strict and report["status"] == "FAIL":
            return 2

    if not did_work:
        parser.print_help()
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
