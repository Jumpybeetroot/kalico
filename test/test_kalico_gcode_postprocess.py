"""Tests for scripts/kalico_gcode_postprocess.py."""

from __future__ import annotations

import json
import math
import os
import sys
import time

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SCRIPTS_DIR = os.path.join(REPO_ROOT, "scripts")
if SCRIPTS_DIR not in sys.path:
    sys.path.insert(0, SCRIPTS_DIR)

import kalico_gcode_postprocess as pp


def _make_circle_g1(
    cx: float,
    cy: float,
    r: float,
    n_seg: int,
    *,
    start_deg: float = 0.0,
    sweep_deg: float = 180.0,
    f: float = 6000.0,
    e_per_mm: float = 0.04,
    abs_e: bool = False,
    e_start: float = 0.0,
    z: float = 0.2,
) -> list[str]:
    """Generate G1 chord lines along a circular arc."""
    a0 = math.radians(start_deg)
    da = math.radians(sweep_deg) / n_seg
    x0 = cx + r * math.cos(a0)
    y0 = cy + r * math.sin(a0)
    lines = [
        "G90",
        "M82" if abs_e else "M83",
        f"G0 X{x0:.6f} Y{y0:.6f} Z{z:.3f} F9000",
    ]
    if abs_e:
        lines.append(f"G92 E{e_start:.6f}")
    e_cum = e_start
    px, py = x0, y0
    for k in range(1, n_seg + 1):
        ak = a0 + k * da
        xk = cx + r * math.cos(ak)
        yk = cy + r * math.sin(ak)
        ds = math.hypot(xk - px, yk - py)
        de = ds * e_per_mm
        e_cum += de
        e_val = e_cum if abs_e else de
        f_part = f" F{f:.1f}" if k == 1 else ""
        lines.append(f"G1 X{xk:.6f} Y{yk:.6f} E{e_val:.7f}{f_part}")
        px, py = xk, yk
    return lines


def _sum_total_extrusion(lines: list[str]) -> float:
    """Compute exact total net filament extruded across G-code lines."""
    abs_e = True
    cur_e = 0.0
    total = 0.0
    for raw in lines:
        code = pp._strip_comment(raw).strip()
        if not code:
            continue
        cmd, words = pp._parse_standard_words(code)
        if cmd == "M82":
            abs_e = True
        elif cmd == "M83":
            abs_e = False
        elif cmd == "G92" and "E" in words:
            cur_e = words["E"]
        elif cmd in ("G0", "G1", "G2", "G3") and "E" in words:
            if abs_e:
                de = words["E"] - cur_e
                cur_e = words["E"]
            else:
                de = words["E"]
                cur_e += de
            total += de
    return total


# ---------------------------------------------------------------------------
# 1. Per-feature motion profiles
# ---------------------------------------------------------------------------


def test_orcaslicer_and_prusaslicer_feature_transitions():
    gcode = "\n".join(
        [
            ";TYPE:Outer wall",
            "G1 X10 Y0 E0.5 F6000",
            ";TYPE:External perimeter",  # same canonical feature -> no duplicate!
            "G1 X20 Y0 E0.5",
            ";TYPE:Inner wall",
            "G1 X20 Y10 E0.5",
            ";TYPE:Perimeter",  # PrusaSlicer inner wall -> same canonical!
            "G1 X10 Y10 E0.5",
            ";TYPE:Overhang wall",
            "G1 X0 Y10 E0.5",
            ";TYPE:Bridge",
            "G1 X0 Y0 E0.5",
            ";TYPE:Sparse infill",
            "G1 X10 Y10 E0.5",
            ";TYPE:Internal solid infill",
            "G1 X20 Y20 E0.5",
            ";TYPE:Top surface",
            "G1 X30 Y20 E0.5",
            ";TYPE:Support",
            "G1 X30 Y30 E0.5",
        ]
    )
    cfg = pp.PostProcessConfig(enable_arcs=False, enable_cpap=False)
    out_text, stats = pp.postprocess_text(gcode, cfg)
    out_lines = out_text.splitlines()

    emitted = [l for l in out_lines if l.startswith("SET_PRINT_FEATURE ")]
    assert emitted == [
        "SET_PRINT_FEATURE FEATURE=outer_wall SHAPED_CORNER_DEVIATION=0.035",
        "SET_PRINT_FEATURE FEATURE=inner_wall SHAPED_CORNER_DEVIATION=0.06",
        "SET_PRINT_FEATURE FEATURE=overhang SHAPED_CORNER_DEVIATION=0.04",
        "SET_PRINT_FEATURE FEATURE=bridge SHAPED_CORNER_DEVIATION=0.05",
        "SET_PRINT_FEATURE FEATURE=sparse_infill SHAPED_CORNER_DEVIATION=0.15",
        "SET_PRINT_FEATURE FEATURE=solid_infill SHAPED_CORNER_DEVIATION=0.1",
        "SET_PRINT_FEATURE FEATURE=top_surface SHAPED_CORNER_DEVIATION=0.045",
        "SET_PRINT_FEATURE FEATURE=support SHAPED_CORNER_DEVIATION=0.15",
    ]
    assert stats.feature_transitions == 8


def test_velocity_limit_mode_and_custom_json_profile(tmp_path):
    prof_path = tmp_path / "custom_profile.json"
    prof_path.write_text(
        json.dumps(
            {
                "Outer wall": {
                    "shaped_corner_deviation": 0.022,
                    "accel": 25000,
                },
                "Sparse infill": {
                    "shaped_corner_deviation": 0.180,
                    "accel": 80000,
                },
            }
        ),
        encoding="utf-8",
    )
    gcode = "\n".join(
        [
            ";TYPE:Outer wall",
            "G1 X10 Y0 E0.5 F6000",
            ";TYPE:Sparse infill",
            "G1 X20 Y0 E0.5 F12000",
        ]
    )
    cfg = pp.PostProcessConfig(
        profile=str(prof_path),
        feature_mode="velocity_limit",
        enable_arcs=False,
        enable_cpap=False,
    )
    out_text, stats = pp.postprocess_text(gcode, cfg)
    emitted = [
        l for l in out_text.splitlines() if l.startswith("SET_VELOCITY_LIMIT ")
    ]
    assert emitted == [
        "SET_VELOCITY_LIMIT ACCEL=25000 SHAPED_CORNER_DEVIATION=0.022",
        "SET_VELOCITY_LIMIT ACCEL=80000 SHAPED_CORNER_DEVIATION=0.18",
    ]
    assert stats.feature_transitions == 2


def test_no_features_flag():
    gcode = ";TYPE:Outer wall\nG1 X10 Y0 E0.5 F6000\n"
    cfg = pp.PostProcessConfig(
        enable_features=False, enable_arcs=False, enable_cpap=False
    )
    out_text, stats = pp.postprocess_text(gcode, cfg)
    assert "SET_PRINT_FEATURE" not in out_text
    assert "SET_VELOCITY_LIMIT" not in out_text
    assert stats.feature_transitions == 0


# ---------------------------------------------------------------------------
# 2. Circular G2/G3 arc fitting (Track 5C)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("abs_e", [False, True])
@pytest.mark.parametrize("sweep_deg,expected_cmd", [(180.0, "G3"), (-180.0, "G2")])
def test_arc_fitting_ccw_and_cw_exact_e_conservation(
    abs_e: bool, sweep_deg: float, expected_cmd: str
):
    src_lines = _make_circle_g1(
        cx=50.0,
        cy=50.0,
        r=12.0,
        n_seg=24,
        start_deg=0.0,
        sweep_deg=sweep_deg,
        abs_e=abs_e,
        e_start=10.0 if abs_e else 0.0,
    )
    orig_e = _sum_total_extrusion(src_lines)

    cfg = pp.PostProcessConfig(
        enable_features=False, enable_cpap=False, emit_arc_pre_expand=True
    )
    out_lines, stats = pp.postprocess_lines(src_lines, cfg)

    assert "SET_ARC_PRE_EXPAND ENABLE=1" in out_lines
    arc_lines = [l for l in out_lines if l.startswith(("G2 ", "G3 "))]
    assert len(arc_lines) == 1
    assert arc_lines[0].startswith(expected_cmd + " ")
    assert stats.arcs_fitted == 1
    assert stats.g1_segments_replaced == 24

    # Verify exact start/end and center geometry
    cmd, w = pp._parse_standard_words(arc_lines[0])
    assert cmd == expected_cmd
    # Start was (62, 50); center is (50, 50) -> I=-12, J=0
    assert abs(w["I"] - (-12.0)) < 1e-3
    assert abs(w["J"] - 0.0) < 1e-3
    # End was (38, 50)
    assert abs(w["X"] - 38.0) < 1e-6
    assert abs(w["Y"] - 50.0) < 1e-6
    assert abs(w["F"] - 6000.0) < 1e-3

    # Exact total E conservation (< 1e-9 mm drift)
    new_e = _sum_total_extrusion(out_lines)
    assert abs(new_e - orig_e) < 1e-9
    assert abs(stats.arc_e_drift_mm) < 1e-9


def test_full_360_circle_splits_safely_and_conserves_e():
    src_lines = _make_circle_g1(
        cx=100.0,
        cy=100.0,
        r=8.0,
        n_seg=40,
        start_deg=0.0,
        sweep_deg=360.0,
        abs_e=False,
    )
    orig_e = _sum_total_extrusion(src_lines)

    cfg = pp.PostProcessConfig(enable_features=False, enable_cpap=False)
    out_lines, stats = pp.postprocess_lines(src_lines, cfg)

    arc_lines = [l for l in out_lines if l.startswith("G3 ")]
    # Full 360° circle should split cleanly (no zero-length start==end ambiguity)
    assert len(arc_lines) == 2
    assert stats.g1_segments_replaced == 40
    assert abs(_sum_total_extrusion(out_lines) - orig_e) < 1e-9


def test_non_circular_z_change_and_relative_mode_not_fitted():
    # 1. Square path should never fit an arc
    square = [
        "G90",
        "M83",
        "G0 X0 Y0 Z0.2 F9000",
        "G1 X20 Y0 E0.8 F6000",
        "G1 X20 Y20 E0.8",
        "G1 X0 Y20 E0.8",
        "G1 X0 Y0 E0.8",
    ]
    cfg = pp.PostProcessConfig(enable_features=False, enable_cpap=False)
    out_sq, stats_sq = pp.postprocess_lines(square, cfg)
    assert stats_sq.arcs_fitted == 0
    assert not any(l.startswith(("G2 ", "G3 ")) for l in out_sq)

    # 2. Helical / Z-ramping circle must preserve Z monotonicity and not merge
    helix = ["G90", "M83", "G0 X10 Y0 Z0.2 F9000"]
    for k in range(1, 16):
        a = k * math.pi / 16.0
        helix.append(
            f"G1 X{10*math.cos(a):.5f} Y{10*math.sin(a):.5f} "
            f"Z{0.2 + 0.02*k:.4f} E0.05 F6000"
        )
    out_hx, stats_hx = pp.postprocess_lines(helix, cfg)
    assert stats_hx.arcs_fitted == 0
    zs = []
    for l in out_hx:
        c, w = pp._parse_standard_words(pp._strip_comment(l).strip())
        if c in ("G0", "G1") and "Z" in w:
            zs.append(w["Z"])
    assert zs == sorted(zs)
    assert len(zs) == 16

    # 3. Relative XY mode (G91) must never emit G2/G3
    rel = ["G91", "M83", "G1 X1 Y0 E0.05 F6000"] * 10
    _, stats_rel = pp.postprocess_lines(rel, cfg)
    assert stats_rel.arcs_fitted == 0


def test_feedrate_change_splits_arc_and_preserves_f():
    # Two halves of a circle at different feedrates
    part1 = _make_circle_g1(
        50, 50, 10, 12, start_deg=0, sweep_deg=90, f=3000.0
    )
    part2 = _make_circle_g1(
        50, 50, 10, 12, start_deg=90, sweep_deg=90, f=6000.0
    )[3:]  # strip G90/M83/G0 from part2
    src = part1 + part2
    orig_e = _sum_total_extrusion(src)

    cfg = pp.PostProcessConfig(enable_features=False, enable_cpap=False)
    out, stats = pp.postprocess_lines(src, cfg)
    arcs = [l for l in out if l.startswith("G3 ")]
    assert len(arcs) == 2
    assert "F3000" in arcs[0]
    assert "F6000" in arcs[1]
    assert abs(_sum_total_extrusion(out) - orig_e) < 1e-9


# ---------------------------------------------------------------------------
# 3. CPAP overhang / bridge pre-spool lookahead
# ---------------------------------------------------------------------------


def test_cpap_overhang_prespool_injects_early_and_suppresses_dip():
    # 5 segments of 10 mm each at F6000 (100 mm/s) -> 0.1 s per segment.
    # Lead of 0.25 s should inject M106 S255 ~3 segments (0.3 s) before overhang!
    gcode = "\n".join(
        [
            "G90",
            "M83",
            "M106 S80",
            ";TYPE:Inner wall",
            "G0 X0 Y0 Z0.2 F6000",
            "G1 X10 Y0 E0.4 F6000",  # t=0.0..0.1
            "G1 X20 Y0 E0.4",  # t=0.1..0.2
            "G1 X30 Y0 E0.4",  # t=0.2..0.3
            "M106 S60",  # intervening fan dip inside lead window
            "G1 X40 Y0 E0.4",  # t=0.3..0.4
            "G1 X50 Y0 E0.4",  # t=0.4..0.5
            ";TYPE:Overhang wall",
            "M106 S255",
            "G1 X60 Y0 E0.4",
            ";TYPE:Inner wall",
            "M106 S80",
            "G1 X70 Y0 E0.4",
        ]
    )
    cfg = pp.PostProcessConfig(
        enable_features=False,
        enable_arcs=False,
        enable_cpap=True,
        cpap_lead_s=0.25,
    )
    out_text, stats = pp.postprocess_text(gcode, cfg)
    lines = out_text.splitlines()

    assert stats.cpap_prespools_injected == 1
    assert stats.cpap_m106_suppressed == 2  # dip M106 S60 + redundant M106 S255

    prespool_idx = next(
        i for i, l in enumerate(lines) if "cpap pre-spool for overhang" in l
    )
    overhang_idx = next(
        i for i, l in enumerate(lines) if l == ";TYPE:Overhang wall"
    )
    assert lines[prespool_idx].startswith("M106 S255 ")
    assert prespool_idx < overhang_idx
    # Ensure no active M106 S60 remains between prespool and overhang
    between = lines[prespool_idx + 1 : overhang_idx]
    assert not any(l.strip().startswith("M106 S60") for l in between)


def test_cpap_bridge_without_explicit_m106_prespools_and_restores():
    gcode = "\n".join(
        [
            "G90",
            "M83",
            "M106 S90",
            "M106 P2 S255",  # aux fan must be ignored!
            ";TYPE:Inner wall",
            "G0 X0 Y0 Z0.4 F6000",
            "G1 X20 Y0 E0.8 F6000",  # 0.2 s
            "G1 X40 Y0 E0.8",  # 0.2 s
            ";TYPE:Bridge",
            "G1 X60 Y0 E0.8",
            ";TYPE:Inner wall",
            "G1 X80 Y0 E0.8",
        ]
    )
    cfg = pp.PostProcessConfig(
        enable_features=False,
        enable_arcs=False,
        enable_cpap=True,
        cpap_lead_s=0.20,
        cpap_bridge_speed=240,
    )
    out_text, stats = pp.postprocess_text(gcode, cfg)
    lines = out_text.splitlines()

    assert stats.cpap_prespools_injected == 1
    assert stats.cpap_restores_injected == 1
    assert any(l.startswith("M106 S240 ") and "bridge" in l for l in lines)
    assert any(l.startswith("M106 S90 ") and "restore" in l for l in lines)


def test_cpap_firmware_mode_and_no_cpap():
    gcode = ";TYPE:Overhang wall\nG1 X10 Y0 E0.4 F6000\n"
    cfg_fw = pp.PostProcessConfig(
        enable_features=False,
        enable_arcs=False,
        enable_cpap=True,
        cpap_mode="firmware",
        cpap_lead_s=0.30,
    )
    out_fw, stats_fw = pp.postprocess_text(gcode, cfg_fw)
    assert "SET_CPAP_LOOKAHEAD ENABLE=1 SPINUP_LEAD=0.300" in out_fw
    assert stats_fw.cpap_prespools_injected == 0

    cfg_off = pp.PostProcessConfig(
        enable_features=False, enable_arcs=False, enable_cpap=False
    )
    out_off, stats_off = pp.postprocess_text(gcode, cfg_off)
    assert "M106" not in out_off
    assert "SET_CPAP_LOOKAHEAD" not in out_off
    assert stats_off.cpap_prespools_injected == 0


# ---------------------------------------------------------------------------
# 4. CLI, atomic --in-place, --output, --report, and full end-to-end
# ---------------------------------------------------------------------------


def test_cli_in_place_output_and_report(tmp_path, capsys):
    circle_lines = _make_circle_g1(
        cx=60.0, cy=60.0, r=10.0, n_seg=20, sweep_deg=180.0, abs_e=False
    )
    src = "\n".join(
        [
            "M106 S75",
            ";TYPE:Outer wall",
            *circle_lines,
            ";TYPE:Overhang wall",
            "M106 S255",
            "G1 X60 Y50 E0.4 F6000",
            ";TYPE:Sparse infill",
            "M106 S75",
            "G1 X70 Y50 E0.4 F12000",
        ]
    ) + "\n"
    orig_e = _sum_total_extrusion(src.splitlines())

    in_file = tmp_path / "benchy.gcode"
    out_file = tmp_path / "benchy_out.gcode"
    in_file.write_text(src, encoding="utf-8")

    # Test --output + --report
    rc = pp.main([str(in_file), "--output", str(out_file), "--report"])
    assert rc == 0
    captured = capsys.readouterr()
    assert "Kalico G-code Post-Processor Report" in captured.err
    assert "Arcs fitted:" in captured.err

    out_text = out_file.read_text(encoding="utf-8")
    assert "; === Kalico Post-Processor Summary ===" in out_text
    assert "SET_PRINT_FEATURE FEATURE=outer_wall SHAPED_CORNER_DEVIATION=0.035" in out_text
    assert "SET_PRINT_FEATURE FEATURE=sparse_infill SHAPED_CORNER_DEVIATION=0.15" in out_text
    assert any(l.startswith("G3 ") for l in out_text.splitlines())
    assert any("cpap pre-spool for overhang" in l for l in out_text.splitlines())
    assert abs(_sum_total_extrusion(out_text.splitlines()) - orig_e) < 1e-9

    # Test --in-place atomic overwrite
    rc2 = pp.main([str(in_file), "--in-place", "--no-header"])
    assert rc2 == 0
    in_place_text = in_file.read_text(encoding="utf-8")
    assert "; === Kalico Post-Processor Summary ===" not in in_place_text
    assert "SET_PRINT_FEATURE FEATURE=outer_wall" in in_place_text
    assert abs(_sum_total_extrusion(in_place_text.splitlines()) - orig_e) < 1e-9


def test_performance_20k_lines():
    # Generate 20,000 G-code lines mixing straight moves, circles, and types
    circle = _make_circle_g1(50.0, 50.0, 10.0, 32, sweep_deg=180.0)[3:]
    block = [
        ";TYPE:Outer wall",
        "G0 X60 Y50 Z0.2 F9000",
        *circle,
        ";TYPE:Sparse infill",
        "G1 X80 Y50 E0.8 F12000",
        "G1 X80 Y70 E0.8",
        "G1 X60 Y70 E0.8",
    ]
    lines = ["G90", "M83", "M106 S80"] + block * 500
    assert len(lines) >= 19000

    t0 = time.perf_counter()
    out_lines, stats = pp.postprocess_lines(lines)
    dt = time.perf_counter() - t0
    assert stats.arcs_fitted == 500
    assert len(out_lines) < len(lines)
    assert dt < 2.0, f"Post-processing 20k lines took {dt:.3f}s"


def test_arc_radius_bounds_and_kalico_plan_arc_compatibility():
    # Tiny radius below min_radius should not be fitted
    tiny = _make_circle_g1(10.0, 10.0, 0.3, 12, sweep_deg=180.0)
    _, stats_tiny = pp.postprocess_lines(
        tiny,
        pp.PostProcessConfig(
            enable_features=False, enable_cpap=False, arc_min_radius=0.5
        ),
    )
    assert stats_tiny.arcs_fitted == 0

    # Hexagon (60° chords) should never be rounded into a circle
    hex_lines = _make_circle_g1(20.0, 20.0, 10.0, 6, sweep_deg=360.0)
    _, stats_hex = pp.postprocess_lines(
        hex_lines,
        pp.PostProcessConfig(enable_features=False, enable_cpap=False),
    )
    assert stats_hex.arcs_fitted == 0

    # Verify fitted G2/G3 I/J geometry matches Kalico gcode_arcs.ArcSupport.planArc
    src = _make_circle_g1(
        50.0, 40.0, 15.0, 30, start_deg=20.0, sweep_deg=-150.0, abs_e=False
    )
    out, stats = pp.postprocess_lines(
        src, pp.PostProcessConfig(enable_features=False, enable_cpap=False)
    )
    assert stats.arcs_fitted == 1
    arc_line = next(l for l in out if l.startswith("G2 "))
    _, w = pp._parse_standard_words(arc_line)

    # Start point is (50 + 15 cos 20°, 40 + 15 sin 20°)
    x0 = 50.0 + 15.0 * math.cos(math.radians(20.0))
    y0 = 40.0 + 15.0 * math.sin(math.radians(20.0))
    cx = x0 + w["I"]
    cy = y0 + w["J"]
    r_start = math.hypot(x0 - cx, y0 - cy)
    r_end = math.hypot(w["X"] - cx, w["Y"] - cy)
    # Center projected onto perpendicular bisector -> start & end radii match
    assert abs(r_start - r_end) < 1e-4
    assert abs(r_start - 15.0) < 1e-3

