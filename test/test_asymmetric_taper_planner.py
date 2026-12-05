"""Unit, analytical, C-trapq, and integration tests for Workstream 4D:
velocity-dependent acceleration taper and asymmetric accel-vs-braking limits.
"""

import ctypes
import math
import pathlib
import subprocess
import tempfile

import pytest

from klippy.extras import feature_accel, shaper_defs
from klippy.kinematics import cartesian as kin_cartesian
from klippy.kinematics import extruder as kin_extruder
from klippy.kinematics import limited_cartesian, limited_corexy
from klippy.toolhead import (
    LookAheadQueue,
    Move,
    ToolHead,
    ToolHeadCommandHelper,
    build_accel_taper_bands,
)

REPO = pathlib.Path(__file__).parents[1]
CHELPER = REPO / "klippy" / "chelper"


# ---------------------------------------------------------------------------
# Lightweight Real-Physics Harness
# ---------------------------------------------------------------------------

class FakeConfig:
    def __init__(self, printer, values, name="printer"):
        self._printer = printer
        self._values = dict(values)
        self._name = name

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def get(self, name, default=None):
        return self._values.get(name, default)

    def getint(self, name, default=None, minval=None, maxval=None):
        val = self._values.get(name, default)
        if val is None:
            return None
        val = int(val)
        if minval is not None and val < minval:
            raise ValueError(f"{name} < {minval}")
        if maxval is not None and val > maxval:
            raise ValueError(f"{name} > {maxval}")
        return val

    def getfloat(self, name, default=None, above=None, below=None,
                 minval=None, maxval=None):
        val = self._values.get(name, default)
        if val is None:
            return None
        val = float(val)
        if above is not None and not (val > above):
            raise ValueError(f"{name} must be > {above}")
        if below is not None and not (val < below):
            raise ValueError(f"{name} must be < {below}")
        if minval is not None and val < minval:
            raise ValueError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise ValueError(f"{name} must be <= {maxval}")
        return val

    def getboolean(self, name, default=None):
        val = self._values.get(name, default)
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("true", "1", "yes")

    def getchoice(self, name, choices, default=None):
        val = self._values.get(name, default)
        if val not in choices:
            raise ValueError(f"Invalid choice {val!r} for {name}")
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
            raise ValueError(f"{name} must be > {above}")
        if below is not None and not (val < below):
            raise ValueError(f"{name} must be < {below}")
        if minval is not None and val < minval:
            raise ValueError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise ValueError(f"{name} must be <= {maxval}")
        return val

    def get_int(self, name, default=None, minval=None, maxval=None):
        if name not in self._params:
            return default
        val = int(self._params[name])
        if minval is not None and val < minval:
            raise ValueError(f"{name} < {minval}")
        if maxval is not None and val > maxval:
            raise ValueError(f"{name} > {maxval}")
        return val

    def get_command_parameters(self):
        return dict(self._params)

    def respond_info(self, msg, log=True):
        self.responses.append(msg)


class FakeGCode:
    def __init__(self):
        self.commands = {}
        self.scripts = []

    def register_command(self, name, func, when_not_ready=False, desc=None):
        self.commands[name] = func

    def run_script_from_command(self, script):
        self.scripts.append(script)


class FakePrinter:
    def __init__(self):
        self.gcode = FakeGCode()
        self.objects = {"gcode": self.gcode}
        self.handlers = {}
        self.rollover = {}

    def lookup_object(self, name, default=None):
        return self.objects.get(name, default)

    def register_event_handler(self, event, cb):
        self.handlers.setdefault(event, []).append(cb)

    def fire_event(self, event):
        for cb in self.handlers.get(event, ()):
            cb()

    def set_rollover_info(self, name, info):
        self.rollover[name] = info

    def command_error(self, msg):
        return RuntimeError(msg)


def _make_limited_corexy_kin(
    toolhead,
    *,
    max_x_accel=100000.0,
    max_y_accel=60000.0,
    max_z_velocity=30.0,
    max_z_accel=500.0,
    accel_envelope="box",
    scale_per_axis=False,
    preserve_xy_scv=True,
    max_motor_velocity=None,
):
    kin = object.__new__(limited_corexy.LimitedCoreXYKinematics)
    kin._toolhead = toolhead
    kin.limits = [(0.0, 350.0), (0.0, 350.0), (-5.0, 350.0)]
    kin.max_z_velocity = float(max_z_velocity)
    kin.max_z_accel = float(max_z_accel)
    kin.max_x_accel = float(max_x_accel)
    kin.max_y_accel = float(max_y_accel)
    kin.scale_per_axis = bool(scale_per_axis)
    kin.accel_envelope = accel_envelope
    kin.max_motor_x_accel = None
    kin.max_motor_y_accel = None
    kin.max_motor_velocity = max_motor_velocity
    kin.preserve_xy_scv = bool(preserve_xy_scv)
    return kin


def _make_cartesian_kin(toolhead, *, max_z_velocity=30.0, max_z_accel=500.0):
    kin = object.__new__(kin_cartesian.CartKinematics)
    kin.limits = [(0.0, 350.0), (0.0, 350.0), (-5.0, 350.0)]
    kin.max_z_velocity = float(max_z_velocity)
    kin.max_z_accel = float(max_z_accel)
    return kin


def _make_toolhead(
    *,
    max_velocity=1000.0,
    max_accel=50000.0,
    scv=5.0,
    mcr=0.0,
    decel_accel_ratio=1.0,
    max_decel=None,
    taper_start_v=0.0,
    taper_end_v=0.0,
    taper_min_ratio=1.0,
    taper_segments=4,
    kin_kind="limited_corexy",
    kin_kwargs=None,
    max_extrude_flow=0.0,
):
    th = object.__new__(ToolHead)
    th.printer = FakePrinter()
    th.gcode = th.printer.gcode
    th.printer.objects["toolhead"] = th
    th.max_velocity = float(max_velocity)
    th.max_accel = float(max_accel)
    th.min_cruise_ratio = float(mcr)
    th.square_corner_velocity = float(scv)
    th.curve_junction_deviation = 0.0
    th.curve_accel_ratio = 0.5
    th.curve_max_angle = 45.0
    th.curve_max_angle_rad = math.radians(45.0)
    th.max_decel = None if max_decel is None else float(max_decel)
    th.decel_accel_ratio = float(decel_accel_ratio)
    th.accel_taper_start_velocity = float(taper_start_v)
    th.accel_taper_end_velocity = float(taper_end_v)
    th.accel_taper_min_ratio = float(taper_min_ratio)
    th.accel_taper_segments = int(taper_segments)
    th._taper_bands = None
    th.orig_cfg = {
        "max_velocity": th.max_velocity,
        "max_accel": th.max_accel,
        "min_cruise_ratio": th.min_cruise_ratio,
        "square_corner_velocity": th.square_corner_velocity,
        "curve_junction_deviation": th.curve_junction_deviation,
        "curve_accel_ratio": th.curve_accel_ratio,
        "curve_max_angle": th.curve_max_angle,
        "max_decel": th.max_decel,
        "decel_accel_ratio": th.decel_accel_ratio,
        "accel_taper_start_velocity": th.accel_taper_start_velocity,
        "accel_taper_end_velocity": th.accel_taper_end_velocity,
        "accel_taper_min_ratio": th.accel_taper_min_ratio,
    }
    th._calc_junction_deviation()
    th.lookahead = LookAheadQueue()
    th.commanded_pos = [10.0, 10.0, 1.0, 0.0]

    kw = dict(kin_kwargs or {})
    if kin_kind == "limited_corexy":
        th.kin = _make_limited_corexy_kin(th, **kw)
        th.orig_cfg["max_x_accel"] = th.kin.max_x_accel
        th.orig_cfg["max_y_accel"] = th.kin.max_y_accel
        th.orig_cfg["max_z_velocity"] = th.kin.max_z_velocity
        th.orig_cfg["max_z_accel"] = th.kin.max_z_accel
    elif kin_kind == "cartesian":
        th.kin = _make_cartesian_kin(th, **kw)
        th.orig_cfg["max_z_velocity"] = th.kin.max_z_velocity
        th.orig_cfg["max_z_accel"] = th.kin.max_z_accel
    else:
        raise ValueError(kin_kind)

    ext = object.__new__(kin_extruder.PrinterExtruder)
    ext.printer = th.printer
    ext.filament_area = math.pi * (0.5 * 1.75) ** 2
    ext.max_e_velocity = 120.0
    ext.max_e_accel = 5000.0
    ext.max_e_dist = 200.0
    ext.max_extrude_ratio = 50.0 / ext.filament_area
    ext.instant_corner_v = 1.0
    ext.instant_width_change_v = 1.0
    ext.max_extrude_flow = float(max_extrude_flow)
    ext.heater = type("_H", (), {"can_extrude": True})()
    ext.last_position = [0.0, 0.0, 0.0]
    th.extruder = ext
    th.extra_axes = [ext]
    return th


def _plan_moves(th, move_specs):
    """Queue (end_pos, speed) moves and flush LookAheadQueue."""
    for end_pos, speed in move_specs:
        mv = Move(th, th.commanded_pos, end_pos, speed)
        if not mv.move_d:
            continue
        if mv.is_kinematic_move:
            th.kin.check_move(mv)
        for idx, ea in enumerate(th.extra_axes):
            if mv.axes_d[idx + 3]:
                ea.check_move(mv, idx + 3)
        th.commanded_pos[:] = mv.end_pos
        th.lookahead.add_move(mv)
    return th.lookahead.flush(lazy=False)


# ---------------------------------------------------------------------------
# 1. Zero-regression default identity & analytical asymmetric braking
# ---------------------------------------------------------------------------

def test_default_symmetric_matches_stock_exactly():
    th = _make_toolhead(
        max_velocity=500.0,
        max_accel=20000.0,
        scv=5.0,
        mcr=0.5,
        decel_accel_ratio=1.0,
        max_decel=None,
        taper_start_v=0.0,
    )
    moves = _plan_moves(
        th,
        [
            ([110.0, 10.0, 1.0, 4.0], 400.0),
            ([110.0, 110.0, 1.0, 8.0], 400.0),
            ([10.0, 110.0, 1.0, 12.0], 400.0),
        ],
    )
    assert len(moves) == 3
    for mv in moves:
        assert mv.decel == mv.accel
        assert mv.accel_stages is None
        assert mv.smooth_decel_delta_v2 == pytest.approx(mv.smooth_delta_v2)


def test_asymmetric_triangular_move_closed_form():
    """Verify exact closed-form v_tri^2 = 2*L*a*d/(a+d) and faster total time."""
    L = 20.0
    a = 20000.0
    d = 35000.0
    th_asym = _make_toolhead(
        max_velocity=1500.0,
        max_accel=a,
        mcr=0.0,
        decel_accel_ratio=d / a,
        kin_kwargs={"max_x_accel": a, "max_y_accel": a},
    )
    th_sym = _make_toolhead(
        max_velocity=1500.0,
        max_accel=a,
        mcr=0.0,
        decel_accel_ratio=1.0,
        kin_kwargs={"max_x_accel": a, "max_y_accel": a},
    )
    mv_a = _plan_moves(th_asym, [([10.0 + L, 10.0, 1.0, 0.0], 1500.0)])[0]
    mv_s = _plan_moves(th_sym, [([10.0 + L, 10.0, 1.0, 0.0], 1500.0)])[0]

    v_tri = math.sqrt(2.0 * L * a * d / (a + d))
    assert mv_a.accel == pytest.approx(a)
    assert mv_a.decel == pytest.approx(d)
    assert mv_a.cruise_v == pytest.approx(v_tri, rel=1e-9)
    assert mv_a.cruise_t == pytest.approx(0.0, abs=1e-12)
    assert mv_a.accel_t == pytest.approx(v_tri / a, rel=1e-9)
    assert mv_a.decel_t == pytest.approx(v_tri / d, rel=1e-9)
    # Integrated distance exact
    dist = 0.5 * mv_a.cruise_v * (mv_a.accel_t + mv_a.decel_t)
    assert dist == pytest.approx(L, rel=1e-12)
    # Strictly faster than symmetric
    t_asym = mv_a.accel_t + mv_a.cruise_t + mv_a.decel_t
    t_sym = mv_s.accel_t + mv_s.cruise_t + mv_s.decel_t
    assert t_asym < t_sym


def test_asymmetric_minimum_cruise_ratio_exact():
    """Interior peak under MCR=0.25 with decel != accel preserves exact 25% cruise."""
    L = 16.0
    a = 20000.0
    d = 32000.0
    mcr = 0.25
    th = _make_toolhead(
        max_velocity=1500.0,
        max_accel=a,
        mcr=mcr,
        decel_accel_ratio=d / a,
        kin_kwargs={"max_x_accel": a, "max_y_accel": a},
    )
    mv = _plan_moves(th, [([10.0 + L, 10.0, 1.0, 0.0], 1500.0)])[0]
    cruise_d = mv.cruise_v * mv.cruise_t
    assert cruise_d == pytest.approx(mcr * L, rel=1e-9)
    accel_d = 0.5 * mv.cruise_v * mv.accel_t
    decel_d = 0.5 * mv.cruise_v * mv.decel_t
    assert accel_d + cruise_d + decel_d == pytest.approx(L, rel=1e-12)


def test_max_decel_ceiling_and_m204_scaling():
    """max_decel acts as a ceiling while decel_accel_ratio scales proportionally with M204."""
    th = _make_toolhead(
        max_velocity=800.0,
        max_accel=50000.0,
        decel_accel_ratio=1.5,
        max_decel=60000.0,
        kin_kwargs={"max_x_accel": 100000.0, "max_y_accel": 60000.0},
    )
    # At 50k accel: 50k * 1.5 = 75k -> clamped by max_decel=60k
    mv_fast = _plan_moves(th, [([60.0, 10.0, 1.0, 0.0], 800.0)])[0]
    assert mv_fast.accel == pytest.approx(50000.0)
    assert mv_fast.decel == pytest.approx(60000.0)

    # Slicer lowers accel via M204 S20000 (outer wall): 20k * 1.5 = 30k (never jumps to 60k!)
    th.set_max_velocities(None, 20000.0, None, None)
    mv_wall = _plan_moves(th, [([110.0, 10.0, 1.0, 0.0], 300.0)])[0]
    assert mv_wall.accel == pytest.approx(20000.0)
    assert mv_wall.decel == pytest.approx(30000.0)


def test_braking_boost_preserves_sharp_corner_scv_and_respects_soft_decel():
    """Sharp 90-deg corner speed is not inflated by braking boost, and soft decel limits corners."""
    th_sym = _make_toolhead(
        max_velocity=500.0, max_accel=30000.0, scv=5.0, mcr=0.0,
        decel_accel_ratio=1.0,
        kin_kwargs={"max_x_accel": 30000.0, "max_y_accel": 30000.0},
    )
    th_boost = _make_toolhead(
        max_velocity=500.0, max_accel=30000.0, scv=5.0, mcr=0.0,
        decel_accel_ratio=1.5,
        kin_kwargs={"max_x_accel": 30000.0, "max_y_accel": 30000.0},
    )
    path = [([90.0, 10.0, 1.0, 0.0], 500.0), ([90.0, 90.0, 1.0, 0.0], 500.0)]
    m_sym = _plan_moves(th_sym, path)
    m_boost = _plan_moves(th_boost, path)
    # Corner velocity at the 90-deg junction must remain identical (SCV=5 mm/s)
    assert m_boost[0].end_v == pytest.approx(m_sym[0].end_v, rel=1e-9)
    assert m_boost[1].start_v == pytest.approx(5.0, rel=1e-6)
    # Total duration is strictly shorter due to stronger braking into the corner & stop
    t_sym = sum(m.accel_t + m.cruise_t + m.decel_t for m in m_sym)
    t_boost = sum(m.accel_t + m.cruise_t + m.decel_t for m in m_boost)
    assert t_boost < t_sym

    # Soft braking (decel < accel) on short corner also stays valid & distance-conserving
    th_soft = _make_toolhead(
        max_velocity=500.0, max_accel=30000.0, scv=10.0, mcr=0.0,
        decel_accel_ratio=0.5,
        kin_kwargs={"max_x_accel": 30000.0, "max_y_accel": 30000.0},
    )
    m_soft = _plan_moves(
        th_soft,
        [([11.0, 10.0, 1.0, 0.0], 500.0), ([11.0, 11.0, 1.0, 0.0], 500.0)],
    )
    for m in m_soft:
        assert m.decel == pytest.approx(15000.0)
        assert m.cruise_t >= 0.0
        d_tot = (
            0.5 * (m.start_v + m.cruise_v) * m.accel_t
            + m.cruise_v * m.cruise_t
            + 0.5 * (m.cruise_v + m.end_v) * m.decel_t
        )
        assert d_tot == pytest.approx(m.move_d, rel=1e-9)


# ---------------------------------------------------------------------------
# 2. Z-axis, extruder, and max_extrude_flow safety invariants
# ---------------------------------------------------------------------------

def test_z_axis_and_extruder_never_overbraked_and_flow_cap_preserves_decel():
    th = _make_toolhead(
        max_velocity=800.0,
        max_accel=50000.0,
        decel_accel_ratio=1.5,
        taper_start_v=300.0,
        taper_end_v=800.0,
        taper_min_ratio=0.4,
        max_extrude_flow=25.0,
        kin_kwargs={"max_x_accel": 50000.0, "max_y_accel": 50000.0, "max_z_accel": 400.0},
    )
    # 1. Pure Z move: accel & decel <= 400, no XY taper
    mv_z = _plan_moves(th, [([10.0, 10.0, 11.0, 0.0], 50.0)])[0]
    assert mv_z.accel <= 400.0 + 1e-6
    assert mv_z.decel <= 400.0 + 1e-6
    assert mv_z.accel_stages is None

    # 2. Retraction (extrude-only) move: accel & decel <= max_e_accel (5000), no XY taper
    mv_e = _plan_moves(th, [([10.0, 10.0, 11.0, -2.0], 100.0)])[0]
    assert mv_e.accel <= th.extruder.max_e_accel + 1e-6
    assert mv_e.decel <= th.extruder.max_e_accel + 1e-6
    assert mv_e.accel_stages is None

    # 3. Printing move capped by max_extrude_flow: cruise_v capped, decel boost preserved!
    # 50 mm XY move extruding 5 mm filament (cross-sec ~ 0.2405 mm^2 -> flow limit 25 mm^3/s => v <= 103.9 mm/s)
    mv_print = _plan_moves(th, [([60.0, 10.0, 11.0, 3.0], 500.0)])[0]
    expected_v = 25.0 / ((5.0 / 50.0) * th.extruder.filament_area)
    assert mv_print.cruise_v == pytest.approx(expected_v, rel=1e-6)
    assert mv_print.accel == pytest.approx(50000.0)
    assert mv_print.decel == pytest.approx(75000.0)
    assert mv_print.accel_stages is None  # cruise_v (~104) < knee (300)


# ---------------------------------------------------------------------------
# 3. Velocity-tapered acceleration physics & CoreXY/Cartesian direction scaling
# ---------------------------------------------------------------------------

def test_velocity_taper_envelope_continuity_and_fast_path():
    """Tapered ramp stays strictly inside linear a(v), is C1 continuous, and fast-paths below knee."""
    v0, v1, rho, segs = 400.0, 1000.0, 0.4, 4
    a_base = 50000.0
    d_base = 65000.0
    th = _make_toolhead(
        max_velocity=1000.0,
        max_accel=a_base,
        mcr=0.0,
        decel_accel_ratio=d_base / a_base,
        taper_start_v=v0,
        taper_end_v=v1,
        taper_min_ratio=rho,
        taper_segments=segs,
        kin_kwargs={"max_x_accel": a_base, "max_y_accel": a_base},
    )

    # Move 1: below knee (300 mm/s <= 400 mm/s) -> fast path, zero extra stages
    mv_low = _plan_moves(th, [([60.0, 10.0, 1.0, 0.0], 300.0)])[0]
    assert mv_low.accel_stages is None
    assert mv_low.accel_t == pytest.approx(300.0 / a_base, rel=1e-9)

    # Move 2: high speed (0 -> 1000 mm/s over 150 mm) -> 5 accel stages
    mv_hi = _plan_moves(th, [([210.0, 10.0, 1.0, 0.0], 1000.0)])[0]
    assert mv_hi.accel_stages is not None
    assert len(mv_hi.accel_stages) == 1 + segs

    def a_linear(v):
        if v <= v0:
            return a_base
        if v >= v1:
            return a_base * rho
        return a_base * (1.0 - (1.0 - rho) * (v - v0) / (v1 - v0))

    cur_v = mv_hi.start_v
    accel_d = 0.0
    for dt, vs, ak in mv_hi.accel_stages:
        assert dt > 0.0
        assert vs == pytest.approx(cur_v, abs=1e-9)
        ve = vs + ak * dt
        # Strict envelope compliance at BOTH start and end of every band!
        assert ak <= a_linear(vs) + 1e-6
        assert ak <= a_linear(ve) + 1e-6
        accel_d += (vs + 0.5 * ak * dt) * dt
        cur_v = ve
    assert cur_v == pytest.approx(mv_hi.cruise_v, abs=1e-9)
    assert mv_hi.cruise_v == pytest.approx(1000.0, rel=1e-9)
    decel_d = 0.5 * (mv_hi.cruise_v + mv_hi.end_v) * mv_hi.decel_t
    cruise_d = mv_hi.cruise_v * mv_hi.cruise_t
    assert accel_d + cruise_d + decel_d == pytest.approx(150.0, rel=1e-12)
    # Braking uses full boosted decel (65k) even from 1000 mm/s!
    assert mv_hi.decel_t == pytest.approx(1000.0 / d_base, rel=1e-9)


def test_velocity_taper_multimove_continuation_across_knee():
    """Collinear multi-move ramp crossing the knee maintains exact C1 continuity."""
    th = _make_toolhead(
        max_velocity=1000.0,
        max_accel=50000.0,
        mcr=0.0,
        decel_accel_ratio=1.4,
        taper_start_v=400.0,
        taper_end_v=1000.0,
        taper_min_ratio=0.4,
        kin_kwargs={"max_x_accel": 50000.0, "max_y_accel": 50000.0},
    )
    # Three short collinear segments that together accelerate 0 -> ~900 -> 0
    moves = _plan_moves(
        th,
        [
            ([14.0, 10.0, 1.0, 0.0], 1000.0),   # 4 mm
            ([24.0, 10.0, 1.0, 0.0], 1000.0),   # 10 mm (crosses knee)
            ([44.0, 10.0, 1.0, 0.0], 1000.0),   # 20 mm (peaks & brakes)
        ],
    )
    assert len(moves) == 3
    # Move 1 reaches > 400 mm/s, Move 2 continues accelerating past 400 mm/s
    assert moves[0].end_v > 500.0
    assert moves[1].start_v == pytest.approx(moves[0].end_v, abs=1e-9)
    assert moves[1].end_v > moves[1].start_v
    assert moves[2].start_v == pytest.approx(moves[1].end_v, abs=1e-9)
    assert moves[2].end_v == pytest.approx(0.0, abs=1e-9)
    # Every move conserves distance exactly
    for mv in moves:
        if mv.accel_stages:
            accel_d = sum((v0 + 0.5 * a * dt) * dt for dt, v0, a in mv.accel_stages)
            assert sum(dt for dt, _, _ in mv.accel_stages) == pytest.approx(mv.accel_t, abs=1e-12)
        else:
            accel_d = 0.5 * (mv.start_v + mv.cruise_v) * mv.accel_t
        cruise_d = mv.cruise_v * mv.cruise_t
        decel_d = 0.5 * (mv.cruise_v + mv.end_v) * mv.decel_t
        assert accel_d + cruise_d + decel_d == pytest.approx(mv.move_d, rel=1e-9)


def test_corexy_vs_cartesian_diagonal_motor_speed_taper():
    """CoreXY 45-deg diagonal spins one motor at sqrt(2)*v_path; Cartesian at v_path/sqrt(2)."""
    # CoreXY: knee at 400 mm/s motor speed => 45-deg diagonal knee at 400/sqrt(2) = 282.8 mm/s path speed
    th_cxy = _make_toolhead(
        max_velocity=800.0,
        max_accel=40000.0,
        mcr=0.0,
        taper_start_v=400.0,
        taper_end_v=800.0,
        taper_min_ratio=0.4,
        kin_kind="limited_corexy",
        kin_kwargs={"max_x_accel": 40000.0, "max_y_accel": 40000.0, "accel_envelope": "box"},
    )
    # 350 mm/s along 45-deg CoreXY: motor A runs at 350*sqrt(2) = 495 mm/s > 400 -> MUST taper!
    mv_cxy_diag = _plan_moves(th_cxy, [([60.0, 60.0, 1.0, 0.0], 350.0)])[0]
    assert mv_cxy_diag.accel_stages is not None
    assert mv_cxy_diag.accel_stages[0][2] == pytest.approx(mv_cxy_diag.accel)
    assert mv_cxy_diag.accel_stages[-1][2] < mv_cxy_diag.accel

    # Cartesian: knee at 400 mm/s motor speed => 45-deg diagonal at 450 mm/s path has axis v = 318 < 400 -> NO taper!
    th_cart = _make_toolhead(
        max_velocity=800.0,
        max_accel=40000.0,
        mcr=0.0,
        taper_start_v=400.0,
        taper_end_v=800.0,
        taper_min_ratio=0.4,
        kin_kind="cartesian",
    )
    mv_cart_diag = _plan_moves(th_cart, [([60.0, 60.0, 1.0, 0.0], 450.0)])[0]
    assert mv_cart_diag.accel_stages is None
    # At 650 mm/s diagonal on Cartesian: axis v = 459.6 > 400 -> DOES taper!
    mv_cart_fast = _plan_moves(th_cart, [([160.0, 160.0, 1.0, 0.0], 650.0)])[0]
    assert mv_cart_fast.accel_stages is not None


# ---------------------------------------------------------------------------
# 4. Real C-compiled trapq.c + kin_shaper.c + PrinterExtruder synchronization
# ---------------------------------------------------------------------------

def _compile_trapq_shaper_lib(tmpdir):
    out_so = pathlib.Path(tmpdir) / "libtrapq_asym_test.so"
    wrapper_c = pathlib.Path(tmpdir) / "wrapper.c"
    wrapper_c.write_text(
        """
#include <stddef.h>
#include "trapq.h"
#include "itersolve.h"
#include "kin_shaper.h"

int sample_trapq_pos_vel(struct trapq *tq, double t,
                         double *ox, double *oy, double *oz,
                         double *vx, double *vy, double *vz,
                         double *ax, double *ay, double *az) {
    struct move *m;
    list_for_each_entry(m, &tq->moves, node) {
        if (m->print_time <= t && t <= m->print_time + m->move_t) {
            double dt = t - m->print_time;
            struct coord c = move_get_coord(m, dt);
            double v = m->start_v + 2.0 * m->half_accel * dt;
            double a = 2.0 * m->half_accel;
            *ox = c.x; *oy = c.y; *oz = c.z;
            *vx = m->axes_r.x * v; *vy = m->axes_r.y * v; *vz = m->axes_r.z * v;
            *ax = m->axes_r.x * a; *ay = m->axes_r.y * a; *az = m->axes_r.z * a;
            return 1;
        }
    }
    return 0;
}

double sample_shaper_x(struct stepper_kinematics *sk, struct trapq *tq, double t) {
    struct move *m;
    list_for_each_entry(m, &tq->moves, node) {
        if (m->print_time <= t && t <= m->print_time + m->move_t) {
            return sk->calc_position_cb(sk, m, t - m->print_time);
        }
    }
    return 0.0;
}
"""
    )
    srcs = [
        CHELPER / "trapq.c",
        CHELPER / "integrate.c",
        CHELPER / "kin_shaper.c",
        CHELPER / "kin_cartesian.c",
        wrapper_c,
    ]
    cmd = [
        "cc",
        "-shared",
        "-fPIC",
        "-O2",
        "-Wall",
        "-Wextra",
        "-Werror",
        "-Wno-unknown-attributes",
        "-Wno-sign-compare",
        "-Wno-unused-parameter",
        f"-I{CHELPER}",
        *[str(s) for s in srcs],
        "-lm",
        "-o",
        str(out_so),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    assert proc.returncode == 0, f"C compile failed:\n{proc.stderr}"
    lib = ctypes.CDLL(str(out_so))
    vp = ctypes.c_void_p
    dbl = ctypes.c_double
    dbl_p = ctypes.POINTER(dbl)

    lib.trapq_alloc.restype = vp
    lib.trapq_free.argtypes = [vp]
    lib.trapq_append.argtypes = [vp] + [dbl] * 13
    lib.trapq_append_asymmetric.argtypes = [vp] + [dbl] * 14
    lib.sample_trapq_pos_vel.argtypes = [vp, dbl] + [dbl_p] * 9
    lib.sample_trapq_pos_vel.restype = ctypes.c_int

    lib.cartesian_stepper_alloc.argtypes = [ctypes.c_char]
    lib.cartesian_stepper_alloc.restype = vp
    lib.input_shaper_alloc.restype = vp
    lib.input_shaper_set_sk.argtypes = [vp, vp]
    lib.input_shaper_set_sk.restype = ctypes.c_int
    lib.input_shaper_set_smoother_params.argtypes = [
        vp, ctypes.c_char, ctypes.c_int, dbl_p, dbl, dbl,
    ]
    lib.input_shaper_set_smoother_params.restype = ctypes.c_int
    lib.sample_shaper_x.argtypes = [vp, vp, dbl]
    lib.sample_shaper_x.restype = dbl
    return lib


def test_c_trapq_asymmetric_taper_xyz_extruder_and_shaper_sync():
    """Real C trapq.c + kin_shaper.c: verify C0/C1 continuity, E sync, and smoother output."""
    with tempfile.TemporaryDirectory() as tmpdir:
        lib = _compile_trapq_shaper_lib(tmpdir)
        tq_xyz = lib.trapq_alloc()
        tq_ext = lib.trapq_alloc()
        try:
            v0, v1, rho = 350.0, 900.0, 0.45
            a_base = 45000.0
            d_base = 63000.0
            th = _make_toolhead(
                max_velocity=900.0,
                max_accel=a_base,
                mcr=0.05,
                decel_accel_ratio=d_base / a_base,
                taper_start_v=v0,
                taper_end_v=v1,
                taper_min_ratio=rho,
                taper_segments=4,
                kin_kwargs={"max_x_accel": a_base, "max_y_accel": a_base},
            )
            th.trapq = tq_xyz
            th.trapq_append = lib.trapq_append
            th.trapq_append_asymmetric = lib.trapq_append_asymmetric
            th.extruder.trapq = tq_ext
            th.extruder.trapq_append = lib.trapq_append
            th.extruder.trapq_append_asymmetric = lib.trapq_append_asymmetric

            # Initial rest pad so shaper convolution window has valid history
            lib.trapq_append(
                tq_xyz, 0.0, 0.0, 0.2, 0.0,
                10.0, 10.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            )
            lib.trapq_append(
                tq_ext, 0.0, 0.0, 0.2, 0.0,
                0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0,
            )

            # High-speed extruding move along +X (120 mm, 6 mm filament -> r_e = 0.05)
            # followed by 90-deg corner into +Y (80 mm, 4 mm filament -> r_e = 0.05)
            moves = _plan_moves(
                th,
                [
                    ([130.0, 10.0, 1.0, 6.0], 900.0),
                    ([130.0, 90.0, 1.0, 10.0], 900.0),
                ],
            )
            assert moves[0].accel_stages is not None
            assert moves[1].accel_stages is not None

            t_cur = 0.2
            for mv in moves:
                th._append_move_to_trapq(t_cur, mv)
                th.extruder.process_move(t_cur, mv, 3)
                t_cur += mv.accel_t + mv.cruise_t + mv.decel_t
            t_end = t_cur

            # Final rest pad
            lib.trapq_append(
                tq_xyz, t_end, 0.0, 0.2, 0.0,
                130.0, 90.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            )
            lib.trapq_append(
                tq_ext, t_end, 0.0, 0.2, 0.0,
                6.0, 4.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0,
            )

            # Sample densely at 10 kHz across the full trajectory
            ox, oy, oz = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            vx, vy, vz = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            ax, ay, az = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            ex, ey, ez = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            evx, evy, evz = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()
            eax, eay, eaz = ctypes.c_double(), ctypes.c_double(), ctypes.c_double()

            prev_v_mag = 0.0
            max_pos_accel = 0.0
            max_neg_decel = 0.0
            seen_tapered_stage = False
            dt_step = 0.0001
            n_steps = int((t_end - 0.2) / dt_step)
            for k in range(n_steps + 1):
                t = min(0.2 + k * dt_step, t_end - 1e-9)
                ok1 = lib.sample_trapq_pos_vel(
                    tq_xyz, t,
                    ctypes.byref(ox), ctypes.byref(oy), ctypes.byref(oz),
                    ctypes.byref(vx), ctypes.byref(vy), ctypes.byref(vz),
                    ctypes.byref(ax), ctypes.byref(ay), ctypes.byref(az),
                )
                ok2 = lib.sample_trapq_pos_vel(
                    tq_ext, t,
                    ctypes.byref(ex), ctypes.byref(ey), ctypes.byref(ez),
                    ctypes.byref(evx), ctypes.byref(evy), ctypes.byref(evz),
                    ctypes.byref(eax), ctypes.byref(eay), ctypes.byref(eaz),
                )
                assert ok1 == 1 and ok2 == 1
                # Exact E synchronization with XYZ progress on both legs!
                expected_ex = 0.05 * (ox.value - 10.0)
                expected_ey = 0.05 * (oy.value - 10.0)
                assert abs(ex.value - expected_ex) < 1e-7
                assert abs(ey.value - expected_ey) < 1e-7

                v_mag = math.hypot(vx.value, vy.value)
                a_signed = (
                    (vx.value * ax.value + vy.value * ay.value) / v_mag
                    if v_mag > 1e-6
                    else math.hypot(ax.value, ay.value)
                )
                if a_signed > 0.0:
                    max_pos_accel = max(max_pos_accel, a_signed)
                    # Verify instantaneous torque-speed envelope
                    if v_mag > v0 + 1.0:
                        seen_tapered_stage = True
                        frac = min(1.0, (v_mag - v0) / (v1 - v0))
                        a_env = a_base * (1.0 - (1.0 - rho) * frac)
                        assert a_signed <= a_env + 1e-3
                elif a_signed < 0.0:
                    max_neg_decel = max(max_neg_decel, -a_signed)
                    assert -a_signed <= d_base + 1e-3
                prev_v_mag = v_mag

            assert seen_tapered_stage
            assert max_pos_accel == pytest.approx(a_base, rel=1e-4)
            assert max_neg_decel == pytest.approx(d_base, rel=1e-4)

            # Verify final resting positions match exact endpoints
            lib.sample_trapq_pos_vel(
                tq_xyz, t_end + 0.05,
                ctypes.byref(ox), ctypes.byref(oy), ctypes.byref(oz),
                ctypes.byref(vx), ctypes.byref(vy), ctypes.byref(vz),
                ctypes.byref(ax), ctypes.byref(ay), ctypes.byref(az),
            )
            assert ox.value == pytest.approx(130.0, abs=1e-8)
            assert oy.value == pytest.approx(90.0, abs=1e-8)
            assert sum(th.extruder.last_position) == pytest.approx(10.0, abs=1e-8)

            # Verify real kin_shaper.c smooth_flatness integrates cleanly over multi-stage trapq
            sk_base = lib.cartesian_stepper_alloc(b"x")
            sk_shaper = lib.input_shaper_alloc()
            assert lib.input_shaper_set_sk(sk_shaper, sk_base) == 0
            C, t_sm = shaper_defs.get_flatness_smoother(100.0, 0.08)
            t_offs = shaper_defs.get_smoother_offset(C, t_sm, normalized=False)
            c_arr = (ctypes.c_double * len(C))(*C)
            assert lib.input_shaper_set_smoother_params(
                sk_shaper, b"x", len(C), c_arr, t_sm, t_offs
            ) == 0
            x_start = lib.sample_shaper_x(sk_shaper, tq_xyz, 0.1)
            x_end = lib.sample_shaper_x(sk_shaper, tq_xyz, t_end + 0.1)
            assert x_start == pytest.approx(10.0, abs=1e-7)
            assert x_end == pytest.approx(130.0, abs=1e-7)
        finally:
            lib.trapq_free(tq_xyz)
            lib.trapq_free(tq_ext)


# ---------------------------------------------------------------------------
# 5. SET_VELOCITY_LIMIT, RESET_VELOCITY_LIMIT & FeatureAccel integration
# ---------------------------------------------------------------------------

def test_velocity_limit_commands_and_taper_validation(monkeypatch):
    import klippy.toolhead as toolhead_mod

    monkeypatch.setattr(
        toolhead_mod,
        "get_danger_options",
        lambda: type("_DO", (), {"log_velocity_limit_changes": True})(),
    )
    th = _make_toolhead(
        max_velocity=800.0,
        max_accel=50000.0,
        decel_accel_ratio=1.25,
        max_decel=70000.0,
        taper_start_v=400.0,
        taper_end_v=800.0,
        taper_min_ratio=0.5,
    )
    helper = object.__new__(ToolHeadCommandHelper)
    helper.printer = th.printer
    helper.toolhead = th

    # Invalid END <= START raises error without mutating state
    with pytest.raises(ValueError):
        helper.cmd_SET_VELOCITY_LIMIT(
            FakeGCodeCmd(
                {
                    "ACCEL_TAPER_START_VELOCITY": "500",
                    "ACCEL_TAPER_END_VELOCITY": "400",
                }
            )
        )
    assert th.accel_taper_start_velocity == pytest.approx(400.0)

    # Update ratio, clear max_decel via MAX_DECEL=0, update taper
    helper.cmd_SET_VELOCITY_LIMIT(
        FakeGCodeCmd(
            {
                "DECEL_ACCEL_RATIO": "1.6",
                "MAX_DECEL": "0",
                "ACCEL_TAPER_START_VELOCITY": "350",
                "ACCEL_TAPER_END_VELOCITY": "900",
                "ACCEL_TAPER_MIN_RATIO": "0.35",
            }
        )
    )
    assert th.decel_accel_ratio == pytest.approx(1.6)
    assert th.max_decel is None
    assert th.accel_taper_start_velocity == pytest.approx(350.0)
    assert th.accel_taper_end_velocity == pytest.approx(900.0)
    assert th.accel_taper_min_ratio == pytest.approx(0.35)
    assert th._taper_bands is not None

    # RESET_VELOCITY_LIMIT restores original config values
    reset_cmd = FakeGCodeCmd()
    helper.cmd_RESET_VELOCITY_LIMIT(reset_cmd)
    assert th.decel_accel_ratio == pytest.approx(1.25)
    assert th.max_decel == pytest.approx(70000.0)
    assert th.accel_taper_start_velocity == pytest.approx(400.0)
    assert th.accel_taper_end_velocity == pytest.approx(800.0)
    assert th.accel_taper_min_ratio == pytest.approx(0.5)
    assert any("decel_accel_ratio" in r for r in reset_cmd.responses)
    assert any("accel_taper_start_velocity" in r for r in reset_cmd.responses)


def test_feature_accel_decel_ratio_clamping_and_restore():
    th = _make_toolhead(
        max_velocity=800.0,
        max_accel=80000.0,
        scv=10.0,
        mcr=0.25,
        decel_accel_ratio=1.35,
        kin_kwargs={"max_x_accel": 80000.0, "max_y_accel": 50000.0},
    )
    cfg = FakeConfig(
        th.printer,
        {
            "enabled": True,
            "outer_wall_accel": 30000.0,
            "outer_wall_decel_accel_ratio": 1.0,
            "travel_accel": 80000.0,
            "travel_decel_accel_ratio": 2.2,  # exceeds baseline ceiling 1.35 -> clamped
        },
        name="feature_accel",
    )
    fa = feature_accel.FeatureAccel(cfg)
    th.printer.fire_event("klippy:connect")

    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "outer_wall"}))
    assert "DECEL_ACCEL_RATIO=1.0000" in th.gcode.scripts[-1]
    assert fa.get_status()["effective_decel_accel_ratio"] == pytest.approx(1.0)

    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "travel"}))
    assert "DECEL_ACCEL_RATIO=1.3500" in th.gcode.scripts[-1]
    assert fa.get_status()["clamped_count"] == 1

    fa.cmd_FEATURE_ACCEL_DISABLE(FakeGCodeCmd())
    assert "DECEL_ACCEL_RATIO=1.3500" in th.gcode.scripts[-1]


def test_build_accel_taper_bands_edge_cases():
    assert build_accel_taper_bands(0.0, 800.0, 0.5) is None
    assert build_accel_taper_bands(400.0, 800.0, 1.0) is None
    assert build_accel_taper_bands(400.0, 400.0, 0.5) is None
    bands = build_accel_taper_bands(400.0, 1000.0, 0.4, segments=3)
    assert bands is not None
    assert len(bands) == 4
    assert bands[0] == pytest.approx((400.0**2, 1.0))
    assert bands[-1] == pytest.approx((1000.0**2, 0.4))
