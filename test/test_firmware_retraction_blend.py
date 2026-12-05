"""Unit and physics-invariant tests for Workstream 4B:
Blended retraction/unretraction + sloped ramp & tangent spiral Z-hop in
klippy/extras/firmware_retraction.py.
"""

import math
import pytest

from klippy.extras import firmware_retraction as fw_ret
from klippy.kinematics import extruder as kin_extruder
from klippy.toolhead import Move


# ---------------------------------------------------------------------------
# Lightweight Real-Transform Test Harness
# ---------------------------------------------------------------------------

class FakeConfig:
    def __init__(self, printer, sections, name="firmware_retraction"):
        self._printer = printer
        self._sections = sections
        self._name = name

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def getsection(self, name):
        return FakeConfig(self._printer, self._sections, name=name)

    def _sec(self):
        return self._sections.get(self._name, {})

    def get(self, name, default=None):
        return self._sec().get(name, default)

    def getint(self, name, default=None, minval=None, maxval=None):
        val = self._sec().get(name, default)
        if val is None:
            return None
        val = int(val)
        if minval is not None and val < minval:
            raise ValueError(name)
        if maxval is not None and val > maxval:
            raise ValueError(name)
        return val

    def getfloat(self, name, default=None, above=None, below=None,
                 minval=None, maxval=None):
        val = self._sec().get(name, default)
        if val is None:
            return None
        val = float(val)
        if above is not None and not (val > above):
            raise ValueError(name)
        if below is not None and not (val < below):
            raise ValueError(name)
        if minval is not None and val < minval:
            raise ValueError(name)
        if maxval is not None and val > maxval:
            raise ValueError(name)
        return val

    def getboolean(self, name, default=None):
        val = self._sec().get(name, default)
        if val is None:
            return None
        return bool(val)

    def getchoice(self, name, choices, default=None):
        val = self._sec().get(name, default)
        if val not in choices:
            raise ValueError(f"Invalid choice {val!r}")
        return choices[val]


class FakeGCodeCmd:
    def __init__(self, params=None):
        self._params = dict(params or {})
        self.responses = []

    def error(self, msg):
        return ValueError(msg)

    def get(self, name, default=None):
        return self._params.get(name, default)

    def get_float(self, name, default=None, above=None, below=None,
                  minval=None, maxval=None):
        if name not in self._params:
            return default
        val = float(self._params[name])
        if above is not None and not (val > above):
            raise ValueError(name)
        if below is not None and not (val < below):
            raise ValueError(name)
        if minval is not None and val < minval:
            raise ValueError(name)
        if maxval is not None and val > maxval:
            raise ValueError(name)
        return val

    def get_int(self, name, default=None, minval=None, maxval=None):
        if name not in self._params:
            return default
        val = int(self._params[name])
        if minval is not None and val < minval:
            raise ValueError(name)
        if maxval is not None and val > maxval:
            raise ValueError(name)
        return val

    def respond_info(self, msg):
        self.responses.append(msg)


class RecordingTransform:
    """Captures every physical move submitted to the underlying toolhead."""

    def __init__(self, init_pos, *, xmin=0.0, xmax=300.0, ymin=0.0, ymax=300.0, zmax=250.0,
                 extruder=None, toolhead=None):
        self.pos = list(init_pos)
        self.moves = []  # (start_pos, end_pos, speed, in_unretract_blend)
        self.bounds = ([xmin, ymin, 0.0], [xmax, ymax, zmax])
        self.extruder = extruder
        self.toolhead = toolhead

    def get_position(self):
        return list(self.pos)

    def move(self, newpos, speed):
        newpos = list(newpos)
        # Enforce bed bounds strictly
        assert self.bounds[0][0] - 1e-6 <= newpos[0] <= self.bounds[1][0] + 1e-6, (
            f"X out of bounds: {newpos[0]}"
        )
        assert self.bounds[0][1] - 1e-6 <= newpos[1] <= self.bounds[1][1] + 1e-6, (
            f"Y out of bounds: {newpos[1]}"
        )
        assert self.bounds[0][2] - 1e-6 <= newpos[2] <= self.bounds[1][2] + 1e-6, (
            f"Z out of bounds: {newpos[2]}"
        )
        # Run real PrinterExtruder.check_move if attached!
        if self.extruder is not None and abs(newpos[3] - self.pos[3]) > 1e-12:
            mv = Move(self.toolhead, self.pos, newpos, speed)
            if mv.move_d > 0.0:
                self.extruder.check_move(mv, 3)
        in_unret = bool(getattr(self.extruder, "_in_unretract_blend", False))
        self.moves.append((list(self.pos), list(newpos), float(speed), in_unret))
        self.pos[:] = newpos


class FakeGCodeMove:
    def __init__(self, base_transform):
        self.transform = base_transform
        self.last_position = base_transform.get_position()
        self.extrude_factor = 1.0
        self.speed_factor = 1.0

    def set_move_transform(self, transform, force=False):
        old = self.transform
        self.transform = transform
        return old

    def reset_last_position(self):
        self.last_position = self.transform.get_position()

    def get_status(self, eventtime=None):
        return {
            "extrude_factor": self.extrude_factor,
            "speed_factor": self.speed_factor,
        }

    def move_to(self, x=None, y=None, z=None, e=None, speed=300.0):
        nxt = list(self.last_position)
        if x is not None:
            nxt[0] = x
        if y is not None:
            nxt[1] = y
        if z is not None:
            nxt[2] = z
        if e is not None:
            nxt[3] = e
        self.transform.move(nxt, speed)
        self.last_position = nxt


def _build_harness(
    fw_cfg,
    *,
    init_pos=(50.0, 50.0, 1.0, 10.0),
    max_velocity=500.0,
    max_z_velocity=25.0,
    max_extrude_flow=30.0,
    nozzle_diameter=0.4,
):
    printer = type(
        "_P",
        (),
        {
            "objects": {},
            "handlers": {},
            "lookup_object": lambda self, n, d=None: self.objects.get(n, d),
            "register_event_handler": lambda self, ev, cb: self.handlers.setdefault(ev, []).append(cb),
            "command_error": lambda self, m: RuntimeError(m),
        },
    )()
    gcode = type("_G", (), {"register_command": lambda self, *a, **k: None})()
    printer.objects["gcode"] = gcode

    # Real PrinterExtruder check_move with strict 0.4 mm nozzle cross-section + flow cap
    ext = object.__new__(kin_extruder.PrinterExtruder)
    ext.printer = printer
    ext.nozzle_diameter = nozzle_diameter
    ext.filament_area = math.pi * (0.5 * 1.75) ** 2
    ext.max_e_velocity = 100.0
    ext.max_e_accel = 5000.0
    ext.max_e_dist = 50.0
    ext.max_extrude_ratio = (4.0 * nozzle_diameter**2) / ext.filament_area
    ext.max_extrude_flow = max_extrude_flow
    ext._in_unretract_blend = False
    ext.heater = type("_H", (), {"can_extrude": True})()

    kin = type(
        "_K",
        (),
        {
            "get_status": lambda self, et: {
                "axis_minimum": [0.0, 0.0, 0.0],
                "axis_maximum": [300.0, 300.0, 250.0],
            }
        },
    )()
    th = type(
        "_TH",
        (),
        {
            "printer": printer,
            "max_velocity": max_velocity,
            "max_accel": 30000.0,
            "junction_deviation": 0.01,
            "max_accel_to_decel": 15000.0,
            "min_cruise_ratio": 0.5,
            "square_corner_velocity": 5.0,
            "get_kinematics": lambda self: kin,
            "get_extruder": lambda self: ext,
        },
    )()
    printer.objects["toolhead"] = th

    rec = RecordingTransform(init_pos, extruder=ext, toolhead=th)
    gm = FakeGCodeMove(rec)
    printer.objects["gcode_move"] = gm

    cfg = FakeConfig(
        printer,
        {
            "printer": {
                "max_velocity": max_velocity,
                "max_z_velocity": max_z_velocity,
            },
            "firmware_retraction": dict(fw_cfg),
        },
    )
    fr = fw_ret.FirmwareRetraction(cfg)
    for cb in printer.handlers.get("klippy:ready", ()):
        cb()
    return fr, gm, rec, ext


# ---------------------------------------------------------------------------
# 1. Default stock behavior preservation
# ---------------------------------------------------------------------------

def test_default_linear_zero_blend_matches_stock_behavior():
    fr, gm, rec, _ = _build_harness(
        {
            "retract_length": 0.8,
            "retract_speed": 40.0,
            "unretract_speed": 30.0,
            "z_hop_height": 0.4,
        }
    )
    fr.cmd_G10(FakeGCodeCmd())
    # Stock G10 emits pure E retract then pure Z lift (2 moves, zero XY motion)
    assert len(rec.moves) == 2
    assert rec.moves[0][1] == pytest.approx([50.0, 50.0, 1.0, 9.2])
    assert rec.moves[1][1] == pytest.approx([50.0, 50.0, 1.4, 9.2])

    gm.move_to(x=100.0, y=50.0, speed=400.0)
    assert rec.moves[-1][1] == pytest.approx([100.0, 50.0, 1.4, 9.2])

    fr.cmd_G11(FakeGCodeCmd())
    # Stock G11 emits pure Z drop then pure E unretract
    assert len(rec.moves) == 5
    assert rec.moves[3][1] == pytest.approx([100.0, 50.0, 1.0, 9.2])
    assert rec.moves[4][1] == pytest.approx([100.0, 50.0, 1.0, 10.0])


# ---------------------------------------------------------------------------
# 2. Ramp Z-hop + blended retract into travel start (zero seam pause)
# ---------------------------------------------------------------------------

def test_ramp_zhop_and_blended_retract_zero_seam_dwell():
    fr, gm, rec, ext = _build_harness(
        {
            "retract_length": 0.8,
            "retract_speed": 40.0,
            "unretract_speed": 30.0,
            "z_hop_height": 0.4,
            "z_hop_type": "ramp",
            "z_hop_ramp_slope": 0.25,  # d_z = 0.4 / 0.25 = 1.6 mm
            "retract_blend_dist": 2.4,  # d_e = 2.4 mm (> d_z)
        }
    )
    fr.cmd_G10(FakeGCodeCmd())
    # G10 emits ZERO stationary moves (retract & Z-ramp deferred to travel!)
    assert len(rec.moves) == 0
    assert fr.is_retracted is True
    assert fr.pending_retract_e == pytest.approx(0.8)
    assert fr.pending_z_hop_height == pytest.approx(0.4)
    # Logical E reported to gcode_move already reflects retracted state (9.2)
    assert gm.last_position[3] == pytest.approx(9.2)

    # 20 mm XY travel along +X at 400 mm/s
    gm.move_to(x=70.0, y=50.0, speed=400.0)
    # Splits cleanly into 3 segments: [0->1.6 mm] (Z+E), [1.6->2.4 mm] (E), [2.4->20 mm] (flat travel)
    assert len(rec.moves) == 3
    # End of seg 1 (x = 51.6): Z reached full 1.4, E retracted by 1.6/2.4 * 0.8 = 0.5333 -> 9.4667
    assert rec.moves[0][1][0] == pytest.approx(51.6)
    assert rec.moves[0][1][2] == pytest.approx(1.4)
    assert rec.moves[0][1][3] == pytest.approx(10.0 - 0.8 * (1.6 / 2.4))
    # End of seg 2 (x = 52.4): Z stays 1.4, E finished full retract to 9.2
    assert rec.moves[1][1] == pytest.approx([52.4, 50.0, 1.4, 9.2])
    # End of seg 3 (x = 70.0): full travel speed 400 mm/s, Z=1.4, E=9.2
    assert rec.moves[2][1] == pytest.approx([70.0, 50.0, 1.4, 9.2])
    assert rec.moves[2][2] == pytest.approx(400.0)
    # Verify Z and E speed limits were strictly obeyed on every blended sub-move!
    for p0, p1, spd, _ in rec.moves[:2]:
        d_xyz = math.sqrt(sum((p1[i] - p0[i]) ** 2 for i in range(3)))
        dt = d_xyz / spd
        assert abs(p1[2] - p0[2]) / dt <= 0.8 * 25.0 + 1e-6
        assert abs(p1[3] - p0[3]) / dt <= 40.0 + 1e-6

    # G11 in ramp mode overlaps Z-drop and unretract into 1 combined Z+E move!
    fr.cmd_G11(FakeGCodeCmd())
    assert len(rec.moves) == 4
    assert rec.moves[3][1] == pytest.approx([70.0, 50.0, 1.0, 10.0])
    assert ext._in_unretract_blend is False  # Guard cleanly restored!
    assert gm.last_position == pytest.approx([70.0, 50.0, 1.0, 10.0])


def test_ramp_short_travel_completes_zhop_and_retract_within_travel():
    """Travel shorter than d_z / retract_blend_dist completes both within the travel move."""
    fr, gm, rec, _ = _build_harness(
        {
            "retract_length": 0.6,
            "retract_speed": 40.0,
            "z_hop_height": 0.4,
            "z_hop_type": "ramp",
            "z_hop_ramp_slope": 0.2,  # wants 2.0 mm
            "retract_blend_dist": 3.0,
        }
    )
    fr.cmd_G10(FakeGCodeCmd())
    gm.move_to(x=50.5, y=50.0, speed=400.0)  # only 0.5 mm travel!
    assert len(rec.moves) == 1
    assert rec.moves[0][1] == pytest.approx([50.5, 50.0, 1.4, 9.4])
    assert fr.pending_retract_e == 0.0
    assert fr.pending_z_hop_height == 0.0
    assert fr.current_z_hop_height == pytest.approx(0.4)


# ---------------------------------------------------------------------------
# 3. Spiral Z-hop: tangent helix continuity, bed-bounds safety & exact return
# ---------------------------------------------------------------------------

def test_spiral_zhop_overlapped_retract_and_unretract_strict_04mm_nozzle():
    """360-deg spiral lift & drop start/end at exact XY, obey speed & 0.4 mm extruder checks."""
    fr, gm, rec, ext = _build_harness(
        {
            "retract_length": 1.0,  # would trip 0.4 mm max_extrude_cross_section without guard!
            "retract_speed": 45.0,
            "unretract_speed": 35.0,
            "z_hop_height": 0.4,
            "z_hop_type": "spiral",
            "z_hop_spiral_radius": 0.5,
            "z_hop_spiral_angle": 360.0,
            "z_hop_spiral_segments": 8,
        },
        max_extrude_flow=25.0,
        nozzle_diameter=0.4,
    )
    fr.cmd_G10(FakeGCodeCmd())
    assert len(rec.moves) == 8
    # Starts smoothly at (50, 50, 1.0, 10.0) and returns to EXACT (50, 50, 1.4, 9.0)
    assert rec.moves[0][0] == pytest.approx([50.0, 50.0, 1.0, 10.0])
    assert rec.moves[-1][1] == pytest.approx([50.0, 50.0, 1.4, 9.0])
    # Intermediate points actually sweep a 2D helical path (max displacement ~ 2*r = 1.0 mm)
    max_disp = max(math.hypot(p1[0] - 50.0, p1[1] - 50.0) for _, p1, _, _ in rec.moves)
    assert max_disp == pytest.approx(1.0, rel=0.05)

    # Travel to (120, 80)
    gm.move_to(x=120.0, y=80.0, speed=400.0)
    assert rec.moves[-1][1] == pytest.approx([120.0, 80.0, 1.4, 9.0])

    # Spiral G11 drops cleanly to EXACT (120, 80, 1.0, 10.0) without tripping max_extrude_cross_section
    fr.cmd_G11(FakeGCodeCmd())
    assert len(rec.moves) == 8 + 1 + 8
    assert rec.moves[-1][1] == pytest.approx([120.0, 80.0, 1.0, 10.0])
    assert ext._in_unretract_blend is False
    assert gm.last_position == pytest.approx([120.0, 80.0, 1.0, 10.0])


def test_spiral_zhop_edge_and_corner_bed_bounds_safety():
    """Spiral Z-hop at X=0 edge stays strictly inside bed; at (0,0) corner falls back to vertical."""
    # Edge (0.0, 150.0): tangent helix points into +X, stays strictly inside [0, 300]
    fr_edge, _, rec_edge, _ = _build_harness(
        {
            "retract_length": 0.6,
            "z_hop_height": 0.4,
            "z_hop_type": "spiral",
            "z_hop_spiral_radius": 0.5,
            "z_hop_spiral_segments": 8,
        },
        init_pos=(0.0, 150.0, 1.0, 10.0),
    )
    fr_edge.cmd_G10(FakeGCodeCmd())
    assert len(rec_edge.moves) == 8
    assert all(p1[0] >= -1e-6 for _, p1, _, _ in rec_edge.moves)
    assert rec_edge.moves[-1][1] == pytest.approx([0.0, 150.0, 1.4, 9.4])

    # Exact corner (0.0, 0.0): falls back gracefully to vertical lift (1 move, never out-of-range)
    fr_cor, _, rec_cor, _ = _build_harness(
        {
            "retract_length": 0.6,
            "z_hop_height": 0.4,
            "z_hop_type": "spiral",
            "z_hop_spiral_radius": 0.5,
            "z_hop_spiral_segments": 8,
        },
        init_pos=(0.0, 0.0, 1.0, 10.0),
    )
    fr_cor.cmd_G10(FakeGCodeCmd())
    assert len(rec_cor.moves) == 1
    assert rec_cor.moves[0][1] == pytest.approx([0.0, 0.0, 1.4, 9.4])


# ---------------------------------------------------------------------------
# 4. Blended unretract, immediate G10->G11 cancellation, & SET/GET/RESET
# ---------------------------------------------------------------------------

def test_blended_unretract_into_first_extrusion_and_immediate_g10_g11_cancel():
    fr, gm, rec, ext = _build_harness(
        {
            "retract_length": 0.8,
            "retract_speed": 40.0,
            "unretract_speed": 30.0,
            "z_hop_height": 0.4,
            "z_hop_type": "ramp",
            "retract_blend_dist": 2.0,
            "unretract_blend_dist": 1.5,
        }
    )
    # G10 followed IMMEDIATELY by G11 (zero travel): cancels pending retract & Z-hop cleanly
    fr.cmd_G10(FakeGCodeCmd())
    fr.cmd_G11(FakeGCodeCmd())
    assert len(rec.moves) == 0
    assert fr.is_retracted is False
    assert fr.pending_retract_e == 0.0
    assert fr.pending_unretract_e == 0.0
    assert gm.last_position == pytest.approx([50.0, 50.0, 1.0, 10.0])

    # Normal cycle with travel + blended unretract into next extrusion move
    fr.cmd_G10(FakeGCodeCmd())
    gm.move_to(x=80.0, y=50.0, speed=400.0)
    fr.cmd_G11(FakeGCodeCmd())
    # G11 drops Z to layer height 1.0 and defers unretract_e=0.8
    assert rec.moves[-1][1] == pytest.approx([80.0, 50.0, 1.0, 9.2])
    assert fr.pending_unretract_e == pytest.approx(0.8)
    assert gm.last_position[3] == pytest.approx(10.0)

    # First extrusion move (10 mm along +X extruding +0.4 mm -> logical E 10.0 -> 10.4)
    gm.move_to(x=90.0, y=50.0, e=10.4, speed=200.0)
    # Sub-move 1 (1.5 mm): physical E goes 9.2 -> 10.0 + 0.4*(1.5/10.0) = 10.06
    # Sub-move 2 (8.5 mm): physical E goes 10.06 -> 10.40 at full 200 mm/s
    assert rec.moves[-2][1] == pytest.approx([81.5, 50.0, 1.0, 10.06])
    assert rec.moves[-2][3] is True  # unretract blend flag was active during prime!
    assert rec.moves[-1][1] == pytest.approx([90.0, 50.0, 1.0, 10.4])
    assert rec.moves[-1][3] is False
    assert ext._in_unretract_blend is False


def test_set_get_reset_retraction_commands():
    fr, _, _, _ = _build_harness({"retract_length": 0.5, "z_hop_height": 0.3})
    with pytest.raises(ValueError):
        fr.cmd_SET_RETRACTION(FakeGCodeCmd({"Z_HOP_TYPE": "bogus"}))
    fr.cmd_SET_RETRACTION(
        FakeGCodeCmd(
            {
                "Z_HOP_TYPE": "spiral",
                "RETRACT_BLEND_DIST": "1.8",
                "UNRETRACT_BLEND_DIST": "1.2",
                "Z_HOP_RAMP_SLOPE": "0.35",
                "Z_HOP_SPIRAL_RADIUS": "0.6",
                "Z_HOP_SPIRAL_ANGLE": "270",
                "Z_HOP_SPIRAL_SEGMENTS": "12",
            }
        )
    )
    st = fr.get_status(0.0)
    assert st["z_hop_type"] == "spiral"
    assert st["retract_blend_dist"] == pytest.approx(1.8)
    assert st["unretract_blend_dist"] == pytest.approx(1.2)
    assert st["z_hop_ramp_slope"] == pytest.approx(0.35)
    assert st["z_hop_spiral_radius"] == pytest.approx(0.6)
    assert st["z_hop_spiral_angle"] == pytest.approx(270.0)
    assert st["z_hop_spiral_segments"] == 12

    gcmd = FakeGCodeCmd()
    fr.cmd_GET_RETRACTION(gcmd)
    assert "Z_HOP_TYPE=spiral" in gcmd.responses[0]
    assert "RETRACT_BLEND_DIST=1.8000" in gcmd.responses[0]

    fr.cmd_RESET_RETRACTION(FakeGCodeCmd())
    assert fr.z_hop_type == "linear"
    assert fr.retract_blend_dist == 0.0
    assert fr.unretract_blend_dist == 0.0
