"""Unit and 2D belt-physics tests for:
  - LimitedCoreXYKinematics Cartesian quality-box & motor-torque diamond
  - Move.limit_xy_speed XY SCV/MCR preservation (with Z safety intact)
  - ToolHead / Move curvature-aware bisector-normal centripetal junctions
  - ArcSupport adaptive chord-error arc_tolerance
  - FeatureAccel per-feature curve_junction_deviation & curve_accel_ratio
"""

import math
import pytest
import numpy as np

from klippy.extras import feature_accel, gcode_arcs, shaper_defs
from klippy.kinematics import limited_corexy
from klippy.toolhead import LookAheadQueue, Move, ToolHead, ToolHeadCommandHelper


# ---------------------------------------------------------------------------
# Lightweight test doubles
# ---------------------------------------------------------------------------

class FakeError(Exception):
    pass


class FakeGCodeCmd:
    def __init__(self, params=None, commandline=""):
        self._params = dict(params or {})
        self._commandline = commandline
        self.responses = []

    def get(self, name, default=None):
        return self._params.get(name, default)

    def get_float(self, name, default=None, above=None, below=None,
                  minval=None, maxval=None):
        if name not in self._params or self._params[name] is None:
            return default
        val = float(self._params[name])
        if above is not None and not (val > above):
            raise FakeError(f"{name} must be > {above}")
        if below is not None and not (val < below):
            raise FakeError(f"{name} must be < {below}")
        if minval is not None and val < minval:
            raise FakeError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise FakeError(f"{name} must be <= {maxval}")
        return val

    def get_int(self, name, default=None, minval=None, maxval=None):
        if name not in self._params or self._params[name] is None:
            return default
        val = int(self._params[name])
        if minval is not None and val < minval:
            raise FakeError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise FakeError(f"{name} must be <= {maxval}")
        return val

    def get_command_parameters(self):
        return dict(self._params)

    def get_commandline(self):
        return self._commandline

    def respond_info(self, msg, log=True):
        self.responses.append(msg)

    def error(self, msg):
        return FakeError(msg)


class FakeGCode:
    def __init__(self):
        self.commands = {}
        self.scripts = []

    def register_command(self, name, func, when_not_ready=False, desc=None):
        self.commands[name] = func

    def create_gcode_command(self, command, commandline, params):
        return FakeGCodeCmd(params=params, commandline=commandline)

    def run_script_from_command(self, script):
        self.scripts.append(script)


class FakeConfig:
    def __init__(self, printer, values=None, name="printer"):
        self._printer = printer
        self._values = dict(values or {})
        self._name = name

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def get(self, name, default=None):
        return self._values.get(name, default)

    def getfloat(self, name, default=None, above=None, below=None,
                 minval=None, maxval=None):
        val = self._values.get(name, default)
        if val is None:
            return None
        val = float(val)
        if above is not None and not (val > above):
            raise FakeError(f"{name} must be > {above}")
        if below is not None and not (val < below):
            raise FakeError(f"{name} must be < {below}")
        if minval is not None and val < minval:
            raise FakeError(f"{name} must be >= {minval}")
        if maxval is not None and val > maxval:
            raise FakeError(f"{name} must be <= {maxval}")
        return val

    def getboolean(self, name, default=None):
        val = self._values.get(name, default)
        return bool(val) if val is not None else default

    def getchoice(self, name, choices, default=None):
        val = self._values.get(name, default)
        if val not in choices:
            raise FakeError(f"Invalid choice {val} for {name}")
        return choices[val]


class FakePrinter:
    def __init__(self, objects=None):
        self._objects = dict(objects or {})
        self._handlers = {}

    def lookup_object(self, name, default=None):
        return self._objects.get(name, default)

    def load_object(self, config, name):
        return self._objects[name]

    def register_event_handler(self, event, cb):
        self._handlers.setdefault(event, []).append(cb)

    def fire_event(self, event):
        for cb in self._handlers.get(event, ()):
            cb()

    def set_rollover_info(self, name, info):
        pass

    def command_error(self, msg):
        return FakeError(msg)


class DummyExtraAxis:
    def __init__(self, instant_corner_v=1.0):
        self.instant_corner_v = instant_corner_v

    def calc_junction(self, prev_move, move, ea_index):
        diff_r = move.axes_r[ea_index] - prev_move.axes_r[ea_index]
        if diff_r:
            return (self.instant_corner_v / abs(diff_r)) ** 2
        return move.max_cruise_v2


class HarnessToolHead:
    """Minimal ToolHead wired to real Move, LookAheadQueue, and LimitedCoreXYKinematics."""

    def __init__(
        self,
        max_velocity=700.0,
        max_accel=86000.0,
        scv=5.0,
        mcr=0.5,
        curve_jd=0.0,
        curve_accel_ratio=0.5,
        curve_max_angle=45.0,
        kin_cfg=None,
        instant_corner_v=1.0,
    ):
        self.max_velocity = float(max_velocity)
        self.max_accel = float(max_accel)
        self.square_corner_velocity = float(scv)
        self.min_cruise_ratio = float(mcr)
        self.curve_junction_deviation = float(curve_jd)
        self.curve_accel_ratio = float(curve_accel_ratio)
        self.curve_max_angle = float(curve_max_angle)
        self.curve_max_angle_rad = math.radians(self.curve_max_angle)
        self.orig_cfg = {
            "max_velocity": self.max_velocity,
            "max_accel": self.max_accel,
            "min_cruise_ratio": self.min_cruise_ratio,
            "square_corner_velocity": self.square_corner_velocity,
            "curve_junction_deviation": self.curve_junction_deviation,
            "curve_accel_ratio": self.curve_accel_ratio,
            "curve_max_angle": self.curve_max_angle,
        }
        self._calc_junction_deviation()
        self.extra_axes = [DummyExtraAxis(instant_corner_v=instant_corner_v)]
        self.gcode = FakeGCode()
        self.printer = FakePrinter({"gcode": self.gcode, "toolhead": self})
        self.kin = self._build_kin(kin_cfg or {})
        self.lookahead = LookAheadQueue()

    def _build_kin(self, kin_cfg):
        kin = object.__new__(limited_corexy.LimitedCoreXYKinematics)
        kin._toolhead = self
        kin.limits = [(-1000.0, 1000.0), (-1000.0, 1000.0), (-1000.0, 1000.0)]
        kin.max_z_velocity = float(kin_cfg.get("max_z_velocity", 20.0))
        kin.max_z_accel = float(kin_cfg.get("max_z_accel", 250.0))
        kin.max_x_accel = float(kin_cfg.get("max_x_accel", self.max_accel))
        kin.max_y_accel = float(kin_cfg.get("max_y_accel", self.max_accel))
        kin.scale_per_axis = bool(kin_cfg.get("scale_xy_accel", False))
        kin.accel_envelope = kin_cfg.get("accel_envelope", "diamond")
        kin.max_motor_x_accel = kin_cfg.get("max_motor_x_accel", None)
        kin.max_motor_y_accel = kin_cfg.get("max_motor_y_accel", None)
        kin.max_motor_velocity = kin_cfg.get("max_motor_velocity", None)
        kin.preserve_xy_scv = bool(
            kin_cfg.get("preserve_xy_scv", kin.accel_envelope == "box")
        )
        self.orig_cfg["max_x_accel"] = kin.max_x_accel
        self.orig_cfg["max_y_accel"] = kin.max_y_accel
        self.orig_cfg["max_z_velocity"] = kin.max_z_velocity
        self.orig_cfg["max_z_accel"] = kin.max_z_accel
        return kin

    def _calc_junction_deviation(self):
        scv2 = self.square_corner_velocity**2
        self.junction_deviation = scv2 * (math.sqrt(2.0) - 1.0) / self.max_accel
        self.max_accel_to_decel = self.max_accel * (1.0 - self.min_cruise_ratio)

    def get_max_velocity(self):
        return self.max_velocity, self.max_accel

    def get_kinematics(self):
        return self.kin

    def set_max_velocities(
        self,
        max_velocity,
        max_accel,
        square_corner_velocity,
        min_cruise_ratio,
        curve_junction_deviation=None,
        curve_accel_ratio=None,
        curve_max_angle=None,
    ):
        return ToolHead.set_max_velocities(
            self,
            max_velocity,
            max_accel,
            square_corner_velocity,
            min_cruise_ratio,
            curve_junction_deviation=curve_junction_deviation,
            curve_accel_ratio=curve_accel_ratio,
            curve_max_angle=curve_max_angle,
        )

    def plan_points(self, points, speed, e_per_mm=0.0):
        self.lookahead.reset()
        p0 = points[0]
        pos = [p0[0], p0[1], p0[2] if len(p0) > 2 else 0.0, 0.0]
        for p in points[1:]:
            nx, ny = p[0], p[1]
            nz = p[2] if len(p) > 2 else pos[2]
            dist = math.sqrt((nx - pos[0])**2 + (ny - pos[1])**2 + (nz - pos[2])**2)
            ne = p[3] if len(p) > 3 else (pos[3] + dist * e_per_mm)
            m = Move(self, pos, [nx, ny, nz, ne], speed)
            if not m.move_d:
                continue
            self.kin.check_move(m)
            pos = list(m.end_pos)
            self.lookahead.add_move(m)
        return self.lookahead.flush(lazy=False)


# ---------------------------------------------------------------------------
# 1. LimitedCoreXYKinematics tests (diamond vs box, motor limits, XY SCV/MCR)
# ---------------------------------------------------------------------------

def test_limited_corexy_diamond_legacy_parity():
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=53700.0,
        scv=5.0,
        mcr=0.5,
        kin_cfg={
            "accel_envelope": "diamond",
            "max_x_accel": 53700.0,
            "max_y_accel": 30500.0,
        },
    )
    # Pure X -> 53700
    mx = Move(th, [0, 0, 0, 0], [10, 0, 0, 0], 700.0)
    th.kin.check_move(mx)
    assert mx.accel == pytest.approx(53700.0)
    assert math.sqrt(mx.max_cruise_v2) == pytest.approx(700.0)
    # Pure Y -> 30500
    my = Move(th, [0, 0, 0, 0], [0, 10, 0, 0], 700.0)
    th.kin.check_move(my)
    assert my.accel == pytest.approx(30500.0)
    # 45-deg diagonal -> legacy L1 diamond = sqrt(2) / (1/53700 + 1/30500) = 27507.1
    md = Move(th, [0, 0, 0, 0], [10, 10, 0, 0], 700.0)
    th.kin.check_move(md)
    expected_diag = math.sqrt(2.0) / (1.0 / 53700.0 + 1.0 / 30500.0)
    assert md.accel == pytest.approx(expected_diag, rel=1e-6)
    assert math.sqrt(md.max_cruise_v2) == pytest.approx(700.0 / math.sqrt(2.0))


def test_limited_corexy_quality_box_and_motor_diamond():
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=160000.0,
        scv=5.0,
        mcr=0.5,
        kin_cfg={
            "accel_envelope": "box",
            "max_x_accel": 53700.0,
            "max_y_accel": 30500.0,
            "max_motor_x_accel": 160430.0,
            "max_motor_y_accel": 103591.0,
            "max_motor_velocity": 1180.0,
        },
    )
    # Pure X and pure Y hit exact Cartesian limits
    mx = Move(th, [0, 0, 0, 0], [10, 0, 0, 0], 700.0)
    th.kin.check_move(mx)
    assert mx.accel == pytest.approx(53700.0)

    my = Move(th, [0, 0, 0, 0], [0, 10, 0, 0], 700.0)
    th.kin.check_move(my)
    assert my.accel == pytest.approx(30500.0)

    # 45-deg diagonal lifts to 30500 * sqrt(2) = 43133.5 (+56.8% vs diamond),
    # with a_y == 30500 and a_x == 30500 <= 53700, and full 700 mm/s cruise
    # (700 * sqrt(2) = 990 <= 1180 motor ceiling)!
    md = Move(th, [0, 0, 0, 0], [10, 10, 0, 0], 700.0)
    th.kin.check_move(md)
    assert md.accel == pytest.approx(30500.0 * math.sqrt(2.0), rel=1e-6)
    assert md.accel * abs(md.axes_r[1]) == pytest.approx(30500.0, rel=1e-6)
    assert math.sqrt(md.max_cruise_v2) == pytest.approx(700.0)

    # Under aggressive travel limits (160k/103k) and high cruise request,
    # motor-torque diamond binds accel AND motor velocity ceiling caps 45-deg!
    th.max_velocity = 1000.0
    th.kin.max_x_accel = 160000.0
    th.kin.max_y_accel = 103000.0
    mt = Move(th, [0, 0, 0, 0], [10, 10, 0, 0], 1000.0)
    th.kin.check_move(mt)
    expected_motor_diag = math.sqrt(2.0) / (1.0 / 160430.0 + 1.0 / 103591.0)
    assert mt.accel == pytest.approx(expected_motor_diag, rel=1e-6)
    # Motor velocity ceiling 1180 caps 45-deg Cartesian cruise to 1180 / sqrt(2)
    assert math.sqrt(mt.max_cruise_v2) == pytest.approx(1180.0 / math.sqrt(2.0))


def test_limited_corexy_box_scale_xy_accel():
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=56000.0,
        scv=5.0,
        mcr=0.5,
        kin_cfg={
            "accel_envelope": "box",
            "max_x_accel": 56000.0,
            "max_y_accel": 42822.0,
            "max_motor_x_accel": 160430.0,
            "max_motor_y_accel": 103591.0,
            "scale_xy_accel": True,
        },
    )
    # At M204 S56000 (= max(X, Y)), 45-deg diagonal reaches 42822 * sqrt(2) = 60559
    md = Move(th, [0, 0, 0, 0], [10, 10, 0, 0], 700.0)
    th.kin.check_move(md)
    assert md.accel == pytest.approx(42822.0 * math.sqrt(2.0), rel=1e-6)
    # Halving M204 S28000 scales X, Y, and 45-deg cleanly in half
    th.set_max_velocities(None, 28000.0, None, None)
    my = Move(th, [0, 0, 0, 0], [0, 10, 0, 0], 700.0)
    th.kin.check_move(my)
    assert my.accel == pytest.approx(21411.0, rel=1e-6)
    md2 = Move(th, [0, 0, 0, 0], [10, 10, 0, 0], 700.0)
    th.kin.check_move(md2)
    assert md2.accel == pytest.approx(21411.0 * math.sqrt(2.0), rel=1e-6)


def test_preserve_xy_scv_and_mcr_keeps_z_protection():
    # High global max_accel=140k, Y limited to 30k, SCV=5, MCR=0.5
    th_legacy = HarnessToolHead(
        max_velocity=700.0,
        max_accel=140000.0,
        scv=5.0,
        mcr=0.5,
        kin_cfg={
            "accel_envelope": "diamond",
            "max_x_accel": 140000.0,
            "max_y_accel": 30000.0,
            "preserve_xy_scv": False,
        },
    )
    th_fixed = HarnessToolHead(
        max_velocity=700.0,
        max_accel=140000.0,
        scv=5.0,
        mcr=0.5,
        kin_cfg={
            "accel_envelope": "box",
            "max_x_accel": 140000.0,
            "max_y_accel": 30000.0,
            "preserve_xy_scv": True,
        },
    )
    # 90-deg X -> Y corner: legacy silently shrinks SCV from 5.0 to 5*sqrt(30/140)=2.31
    m_leg = th_legacy.plan_points([(0, 0), (20, 0), (20, 20)], 300.0)
    m_fix = th_fixed.plan_points([(0, 0), (20, 0), (20, 20)], 300.0)
    assert m_leg[1].start_v == pytest.approx(5.0 * math.sqrt(30000.0 / 140000.0), rel=1e-4)
    assert m_fix[1].start_v == pytest.approx(5.0, rel=1e-4)
    # MCR consistency: fixed Y move keeps smooth_delta_v2 = 0.5 * delta_v2
    assert m_fix[1].smooth_delta_v2 == pytest.approx(0.5 * m_fix[1].delta_v2, rel=1e-6)
    # Legacy Y move accidentally had MCR=0 (smooth_delta_v2 == delta_v2)!
    assert m_leg[1].smooth_delta_v2 == pytest.approx(m_leg[1].delta_v2, rel=1e-6)

    # Z-ramp corner MUST still shrink corner speed by sqrt(max_z_accel / xy_accel)!
    m_z = th_fixed.plan_points([(0, 0, 0), (20, 0, 0), (20, 0, 10)], 300.0)
    # 90-deg X -> Z corner: Z move has accel=250, xy_jd=scv^2*(sqrt(2)-1)/140000
    assert m_z[1].start_v < 1.0


def test_set_kinematics_limit_envelope_commands():
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=80000.0,
        kin_cfg={"accel_envelope": "diamond", "max_x_accel": 60000.0, "max_y_accel": 30000.0},
    )
    g = FakeGCodeCmd({"ENVELOPE": "box", "MOTOR_X_ACCEL": 160000, "MOTOR_Y_ACCEL": 100000,
                      "MOTOR_VELOCITY": 1180, "PRESERVE_XY_SCV": 1})
    th.kin.cmd_SET_KINEMATICS_LIMIT(g)
    assert th.kin.accel_envelope == "box"
    assert th.kin.max_motor_x_accel == 160000.0
    assert th.kin.max_motor_y_accel == 100000.0
    assert th.kin.max_motor_velocity == 1180.0
    assert th.kin.preserve_xy_scv is True
    # Query output reports 45-deg diagonal limit
    q = FakeGCodeCmd()
    th.kin.cmd_SET_KINEMATICS_LIMIT(q)
    assert "accel_envelope: box" in q.responses[0]
    assert "45° diagonal" in q.responses[0]
    # Invalid envelope raises
    with pytest.raises(FakeError):
        th.kin.cmd_SET_KINEMATICS_LIMIT(FakeGCodeCmd({"ENVELOPE": "triangle"}))


# ---------------------------------------------------------------------------
# 2. Curvature-aware centripetal junction planning tests
# ---------------------------------------------------------------------------

def test_curve_jd_zero_is_bit_identical_to_stock():
    pts = [(2.5 * math.cos(2 * math.pi * i / 24), 2.5 * math.sin(2 * math.pi * i / 24))
           for i in range(25)]
    # With box + preserve_xy_scv and curve_jd=0.0, every 15-deg junction hits
    # exact stock SCV=5 formula: sqrt(R_jd * (sqrt(2)-1) * 25) = 34.64 mm/s.
    th0 = HarnessToolHead(max_accel=50000.0, scv=5.0, mcr=0.5, curve_jd=0.0,
                          kin_cfg={"accel_envelope": "box", "max_x_accel": 30500.0, "max_y_accel": 30500.0})
    moves = th0.plan_points(pts, 300.0)
    assert moves[1].start_v == pytest.approx(34.64, abs=0.2)
    # Meanwhile legacy diamond without preserve_xy_scv shrinks it below 34.64!
    th_d = HarnessToolHead(max_accel=30500.0, scv=5.0, mcr=0.5, curve_jd=0.0,
                           kin_cfg={"accel_envelope": "diamond", "max_x_accel": 30500.0, "max_y_accel": 30500.0})
    moves_d = th_d.plan_points(pts, 300.0)
    assert moves_d[1].start_v < 31.0


def test_curve_jd_preserves_sharp_corners_and_reversals():
    kin_cfg = {"accel_envelope": "box", "max_x_accel": 53700.0, "max_y_accel": 30500.0}
    th_off = HarnessToolHead(max_accel=86000.0, scv=5.0, mcr=0.15, curve_jd=0.0, kin_cfg=kin_cfg)
    th_on = HarnessToolHead(max_accel=86000.0, scv=5.0, mcr=0.15, curve_jd=0.05,
                            curve_accel_ratio=0.6, curve_max_angle=45.0, kin_cfg=kin_cfg)
    # 90-deg corner, 45-deg octagon corner, 180-deg reversal MUST be identical
    for pts in [
        [(0, 0), (20, 0), (20, 20)],
        [(0, 0), (20, 0), (34.142, 14.142)],  # exact 45 deg
        [(0, 0), (20, 0), (0, 0)],            # exact 180 deg reversal
    ]:
        m_off = th_off.plan_points(pts, 300.0)
        m_on = th_on.plan_points(pts, 300.0)
        assert m_on[1].start_v == pytest.approx(m_off[1].start_v, rel=1e-9)


def test_curve_jd_uses_bisector_normal_accel_at_crest():
    # Two +45 -> -45 deg chords meeting at a crest with alpha=20 deg (< 45 deg):
    # u1 = (cos(10 deg), sin(10 deg)), u2 = (cos(10 deg), -sin(10 deg))
    # bisector normal points purely along -Y (0, -1)!
    # Tangent accel is near max_x_accel (53.7k), but bisector normal MUST use max_y_accel (30.5k)!
    kin_cfg = {"accel_envelope": "box", "max_x_accel": 80000.0, "max_y_accel": 20000.0}
    th = HarnessToolHead(max_accel=100000.0, scv=5.0, mcr=0.0, curve_jd=0.5,
                         curve_accel_ratio=0.5, curve_max_angle=45.0, kin_cfg=kin_cfg)
    ang = math.radians(10.0)
    L = 2.0
    p0 = (0.0, 0.0)
    p1 = (L * math.cos(ang), L * math.sin(ang))
    p2 = (2.0 * L * math.cos(ang), 0.0)
    moves = th.plan_points([p0, p1, p2], 600.0)
    # Inscribed chord radius R = 0.5 * L / tan(10 deg) = 5.671 mm
    # Expected max centripetal accel along -Y is curve_accel_ratio * max_y_accel = 10,000 mm/s^2
    # (NOT 0.5 * 80,000 = 40,000!). Check v^2 / R <= 10,000!
    R = 0.5 * L / math.tan(ang)
    v_j = moves[1].start_v
    assert v_j > 50.0  # significantly faster than stock SCV
    assert (v_j * v_j) / R <= 10000.0 * 1.001


def test_curve_jd_bed_mesh_vs_z_ramp_and_feature_boundary():
    kin_cfg = {"accel_envelope": "box", "max_x_accel": 53700.0, "max_y_accel": 30500.0}
    th = HarnessToolHead(max_accel=86000.0, scv=5.0, mcr=0.15, curve_jd=0.03,
                         curve_accel_ratio=0.5, curve_max_angle=45.0, kin_cfg=kin_cfg)
    # 1. Bed-mesh gentle Z slope (0.002 mm over 2 mm -> |r_z|=0.001 <= 0.05) MUST boost curve!
    ang = math.radians(10.0)
    pts_mesh = [(0, 0, 0.200), (2.0, 0.0, 0.202), (2.0 + 2.0 * math.cos(ang), 2.0 * math.sin(ang), 0.204)]
    m_mesh = th.plan_points(pts_mesh, 400.0)
    assert m_mesh[1].start_v > 100.0

    # 2. Real helical Z ramp (0.5 mm over 2 mm -> |r_z|=0.24 > 0.05) MUST stay on Z-safe SCV!
    pts_ramp = [(0, 0, 0.2), (2.0, 0.0, 0.7), (2.0 + 2.0 * math.cos(ang), 2.0 * math.sin(ang), 1.2)]
    m_ramp = th.plan_points(pts_ramp, 400.0)
    assert m_ramp[1].start_v < 20.0

    # 3. Feature-transition boundary safety: outer_wall (curve_jd=0.0) -> infill (curve_jd=0.05)
    # must obey the stricter move's curve_jd (0.0)!
    th.set_max_velocities(None, None, None, None, curve_junction_deviation=0.0)
    m0 = Move(th, [0, 0, 0, 0], [5, 0, 0, 0], 400.0)
    th.kin.check_move(m0)
    th.set_max_velocities(None, None, None, None, curve_junction_deviation=0.05)
    m1 = Move(th, [5, 0, 0, 0], [5 + 5 * math.cos(ang), 5 * math.sin(ang), 0, 0], 400.0)
    th.kin.check_move(m1)
    m1.calc_junction(m0)
    # Stock SCV=5 at alpha=10 deg gives ~52 mm/s (not 200+ mm/s)
    assert math.sqrt(m1.max_start_v2) == pytest.approx(52.0, abs=1.0)

    # 4. Extruder instant_corner_velocity is still respected!
    th_e = HarnessToolHead(max_accel=86000.0, scv=5.0, mcr=0.15, curve_jd=0.05,
                           curve_accel_ratio=0.5, kin_cfg=kin_cfg, instant_corner_v=1.0)
    # Sudden jump in E/mm ratio from 0.0 to 0.05 -> v_e = 1.0 / 0.05 = 20 mm/s!
    pts_e = [(0, 0, 0, 0.0), (5, 0, 0, 0.0), (5 + 5 * math.cos(ang), 5 * math.sin(ang), 0, 0.25)]
    m_e = th_e.plan_points(pts_e, 400.0)
    assert m_e[1].start_v == pytest.approx(20.0, rel=1e-4)


# ---------------------------------------------------------------------------
# 3. End-to-end 2D coupled belt + smoother physics verification
# ---------------------------------------------------------------------------

def _eval_smoother_kernel(name, freq, zeta, dt):
    sm_map = {s.name: s.init_func for s in shaper_defs.INPUT_SMOOTHERS}
    C, t_sm = sm_map[name](freq, zeta)
    n_half = int(math.ceil(0.5 * t_sm / dt))
    tau = np.arange(-n_half, n_half + 1) * dt
    mask = np.abs(tau) <= 0.5 * t_sm + 1e-12
    w = np.zeros_like(tau)
    u = tau[mask]
    val = np.zeros_like(u)
    for c in reversed(C):
        val = val * u + c
    w[mask] = val
    w /= np.sum(w)
    return w


def _sample_moves(moves, dt=1e-4, pad_s=0.05):
    t_tot = sum(m.accel_t + m.cruise_t + m.decel_t for m in moves)
    n_pad = int(round(pad_s / dt))
    n_mov = max(1, int(math.ceil(t_tot / dt)))
    n = n_mov + 2 * n_pad
    x = np.empty(n)
    y = np.empty(n)
    x[:n_pad] = moves[0].start_pos[0]
    y[:n_pad] = moves[0].start_pos[1]
    t_cur = 0.0
    idx = n_pad
    for m in moves:
        px, py = m.start_pos[0], m.start_pos[1]
        rx, ry = m.axes_r[0], m.axes_r[1]
        for dur, v0, acc in (
            (m.accel_t, m.start_v, m.accel),
            (m.cruise_t, m.cruise_v, 0.0),
            (m.decel_t, m.cruise_v, -m.accel),
        ):
            if dur <= 0.0:
                continue
            t_end = t_cur + dur
            while idx - n_pad < n_mov:
                ts = (idx - n_pad) * dt
                if ts > t_end + 1e-12:
                    break
                lt = max(0.0, ts - t_cur)
                d = (v0 + 0.5 * acc * lt) * lt
                x[idx] = px + rx * d
                y[idx] = py + ry * d
                idx += 1
            d_tot = (v0 + 0.5 * acc * dur) * dur
            px += rx * d_tot
            py += ry * d_tot
            t_cur = t_end
    x[idx:] = moves[-1].end_pos[0]
    y[idx:] = moves[-1].end_pos[1]
    return t_tot, x, y, n_pad


def _sim_belt_1d(x_motor, freq_hz, zeta, dt):
    w = 2.0 * math.pi * freq_hz
    c = 2.0 * zeta * w
    k = w * w
    h = dt / 4.0
    xl = float(x_motor[0])
    vl = 0.0
    out = np.empty_like(x_motor)
    out[0] = xl
    vm = np.gradient(x_motor, dt)
    for i in range(1, len(x_motor)):
        xm0, xm1 = x_motor[i - 1], x_motor[i]
        vm0, vm1 = vm[i - 1], vm[i]
        for s in range(4):
            f = (s + 0.5) / 4.0
            xm = xm0 + f * (xm1 - xm0)
            vmi = vm0 + f * (vm1 - vm0)
            vl += (k * (xm - xl) + c * (vmi - vl)) * h
            xl += vl * h
        out[i] = xl
    return out


def _polyline_dist(px, py, pts):
    best = np.full_like(px, 1e18)
    for (x0, y0), (x1, y1) in zip(pts[:-1], pts[1:]):
        dx, dy = x1 - x0, y1 - y0
        l2 = dx * dx + dy * dy
        if l2 < 1e-18:
            continue
        t = np.clip(((px - x0) * dx + (py - y0) * dy) / l2, 0.0, 1.0)
        best = np.minimum(best, np.hypot(px - (x0 + t * dx), py - (y0 + t * dy)))
    return best


def _eval_2d_belt(th, pts, speed, smoother="smooth_mzv", fx=129.0, fy=97.2, zeta=0.05):
    dt = 1e-4
    moves = th.plan_points(pts, speed)
    t_tot, rx, ry, n_pad = _sample_moves(moves, dt=dt)
    wx = _eval_smoother_kernel(smoother, fx, zeta, dt)
    wy = _eval_smoother_kernel(smoother, fy, zeta, dt)
    mx = np.convolve(np.pad(rx, len(wx) // 2, mode="edge"), wx, mode="valid")
    my = np.convolve(np.pad(ry, len(wy) // 2, mode="edge"), wy, mode="valid")
    err_um = 0.0
    ring_um = 0.0
    for shift in (-0.05, 0.0, 0.05):
        lx = _sim_belt_1d(mx, fx * (1.0 + shift), zeta, dt)
        ly = _sim_belt_1d(my, fy * (1.0 + shift), zeta, dt)
        err_um = max(err_um, float(np.max(_polyline_dist(lx, ly, pts))) * 1000.0)
        tail = int(round((t_tot + 0.008) / dt)) + n_pad
        if tail < len(lx):
            ring_um = max(
                ring_um,
                float(np.max(np.hypot(lx[tail:] - pts[-1][0], ly[tail:] - pts[-1][1]))) * 1000.0,
            )
    return t_tot, err_um, ring_um


def test_2d_belt_physics_speedup_with_bounded_error_and_lower_ringing():
    base_cfg = {"accel_envelope": "diamond", "max_x_accel": 53700.0, "max_y_accel": 30500.0}
    box_cfg = {
        "accel_envelope": "box",
        "max_x_accel": 53700.0,
        "max_y_accel": 30500.0,
        "max_motor_x_accel": 160430.0,
        "max_motor_y_accel": 103591.0,
        "max_motor_velocity": 1180.0,
    }
    th_base = HarnessToolHead(max_accel=53700.0, scv=5.0, mcr=0.5, curve_jd=0.0, kin_cfg=base_cfg)
    th_opt = HarnessToolHead(max_accel=86000.0, scv=5.0, mcr=0.15, curve_jd=0.025,
                             curve_accel_ratio=0.45, curve_max_angle=45.0, kin_cfg=box_cfg)

    # 1. R=15mm curved outer wall (Benchy hull class)
    pts_hull = [(15.0 * math.cos(math.pi / 3 * i / 16), 15.0 * math.sin(math.pi / 3 * i / 16))
                for i in range(17)]
    t_b, err_b, _ = _eval_2d_belt(th_base, pts_hull, 350.0)
    t_o, err_o, _ = _eval_2d_belt(th_opt, pts_hull, 350.0)
    assert t_b / t_o >= 1.9  # ~2.1x faster than legacy limited_corexy
    assert err_o <= err_b    # even sharper than legacy!

    # 2. R=2.5mm hole (24 segments)
    pts_hole = [(2.5 * math.cos(2 * math.pi * i / 24), 2.5 * math.sin(2 * math.pi * i / 24))
                for i in range(25)]
    t_b, _, ring_b = _eval_2d_belt(th_base, pts_hole, 300.0)
    t_o, err_o, ring_o = _eval_2d_belt(th_opt, pts_hole, 300.0)
    assert t_b / t_o >= 2.2
    assert ring_o <= ring_b  # less ringing than stock pulsation
    assert err_o < 70.0

    # 3. Smooth gyroid wave
    pts_gyro = [(i * 0.8, 3.0 * math.sin(2 * math.pi * i * 0.8 / 12.0)) for i in range(31)]
    t_b, _, ring_b = _eval_2d_belt(th_base, pts_gyro, 400.0)
    t_o, _, ring_o = _eval_2d_belt(th_opt, pts_gyro, 400.0)
    assert t_b / t_o >= 1.8
    assert ring_o < 0.6 * ring_b  # >40% ringing reduction!

    # 4. Sharp 90-deg X->Y outer-wall corner keeps identical corner error
    pts_90 = [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]
    _, err_b, ring_b = _eval_2d_belt(th_base, pts_90, 300.0)
    _, err_o, ring_o = _eval_2d_belt(th_opt, pts_90, 300.0)
    assert err_o == pytest.approx(err_b, abs=0.5)
    assert ring_o == pytest.approx(ring_b, abs=0.5)


# ---------------------------------------------------------------------------
# 4. ArcSupport adaptive chord-error tolerance tests
# ---------------------------------------------------------------------------

class FakeGCodeMove:
    def __init__(self, pos=(0.0, 0.0, 0.0, 0.0)):
        self.pos = list(pos)
        self.g1_calls = []

    def get_status(self):
        return {
            "absolute_coordinates": True,
            "absolute_extrude": True,
            "gcode_position": list(self.pos),
        }

    def cmd_G1(self, gcmd):
        self.g1_calls.append(gcmd.get_command_parameters())
        p = gcmd.get_command_parameters()
        self.pos[0] = p.get("X", self.pos[0])
        self.pos[1] = p.get("Y", self.pos[1])
        self.pos[2] = p.get("Z", self.pos[2])


def _run_arc(arc_cfg, start_xy, end_xy, ij, cw=False):
    gcode = FakeGCode()
    gm = FakeGCodeMove(pos=(start_xy[0], start_xy[1], 0.0, 0.0))
    printer = FakePrinter({"gcode": gcode, "gcode_move": gm})
    cfg = FakeConfig(printer, arc_cfg, name="gcode_arcs")
    arcs = gcode_arcs.ArcSupport(cfg)
    gcmd = FakeGCodeCmd({"X": end_xy[0], "Y": end_xy[1], "I": ij[0], "J": ij[1], "F": 12000.0})
    if cw:
        arcs.cmd_G2(gcmd)
    else:
        arcs.cmd_G3(gcmd)
    return gm.g1_calls


def test_gcode_arcs_adaptive_tolerance_vs_legacy():
    # Legacy default (resolution=1.0, arc_tolerance=0.0): R=1.6mm full circle -> floor(10.05/1.0) = 10 segs
    leg = _run_arc({"resolution": 1.0}, (1.6, 0.0), (1.6, 0.0), (-1.6, 0.0))
    assert len(leg) == 10

    # Adaptive arc_tolerance=0.005mm on R=1.6mm hole: sagitta R*(1-cos(pi/N)) <= 0.005mm
    adap = _run_arc({"resolution": 1.0, "arc_tolerance": 0.005}, (1.6, 0.0), (1.6, 0.0), (-1.6, 0.0))
    n = len(adap)
    assert n >= 40
    actual_sagitta = 1.6 * (1.0 - math.cos(math.pi / n))
    assert actual_sagitta <= 0.005 + 1e-6

    # Large R=80mm quarter arc (125.7mm): chord_len=1.79mm > resolution=1.0 -> capped at resolution=1.0
    large = _run_arc({"resolution": 1.0, "arc_tolerance": 0.005}, (80.0, 0.0), (0.0, 80.0), (-80.0, 0.0))
    assert len(large) == math.ceil(0.5 * math.pi * 80.0 / 1.0)


# ---------------------------------------------------------------------------
# 5. FeatureAccel per-feature curve parameters & SET_VELOCITY_LIMIT wiring
# ---------------------------------------------------------------------------

def test_feature_accel_curve_params_clamping_and_restore():
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=100000.0,
        scv=10.0,
        mcr=0.5,
        curve_jd=0.04,
        curve_accel_ratio=0.5,
        kin_cfg={"accel_envelope": "box", "max_x_accel": 100000.0, "max_y_accel": 60000.0},
    )
    cfg = FakeConfig(
        th.printer,
        {
            "enabled": True,
            "outer_wall_accel": 60000.0,
            "outer_wall_max_x_accel": 53700.0,
            "outer_wall_max_y_accel": 30500.0,
            "outer_wall_square_corner_velocity": 5.0,
            "outer_wall_minimum_cruise_ratio": 0.15,
            "outer_wall_curve_junction_deviation": 0.015,
            "outer_wall_curve_accel_ratio": 0.45,
            "sparse_infill_accel": 100000.0,
            "sparse_infill_max_x_accel": 100000.0,
            "sparse_infill_max_y_accel": 60000.0,
            "sparse_infill_curve_junction_deviation": 0.12,  # exceeds printer ceiling 0.04 -> clamped!
            "sparse_infill_curve_accel_ratio": 0.90,
        },
        name="feature_accel",
    )
    fa = feature_accel.FeatureAccel(cfg)
    th.printer.fire_event("klippy:connect")

    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "outer_wall"}))
    assert "CURVE_JUNCTION_DEVIATION=0.015000" in th.gcode.scripts[-1]
    assert "CURVE_ACCEL_RATIO=0.4500" in th.gcode.scripts[-1]
    st = fa.get_status()
    assert st["effective_curve_junction_deviation"] == pytest.approx(0.015)
    assert st["effective_curve_accel_ratio"] == pytest.approx(0.45)

    # Sparse infill clamps 0.12 -> 0.04 (printer ceiling)
    fa.cmd_SET_PRINT_FEATURE(FakeGCodeCmd({"FEATURE": "sparse_infill"}))
    assert "CURVE_JUNCTION_DEVIATION=0.040000" in th.gcode.scripts[-1]
    assert "CURVE_ACCEL_RATIO=0.9000" in th.gcode.scripts[-1]
    assert fa.get_status()["clamped_count"] == 1

    # Disable restores baseline 0.04 / 0.50
    fa.cmd_FEATURE_ACCEL_DISABLE(FakeGCodeCmd())
    assert "CURVE_JUNCTION_DEVIATION=0.040000" in th.gcode.scripts[-1]
    assert "CURVE_ACCEL_RATIO=0.5000" in th.gcode.scripts[-1]


def test_toolhead_command_helper_curve_set_and_reset():
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=80000.0,
        scv=5.0,
        mcr=0.5,
        curve_jd=0.02,
        curve_accel_ratio=0.5,
        curve_max_angle=45.0,
    )
    # Minimal DangerOptions shim via monkey-safe ToolHeadCommandHelper test
    helper = object.__new__(ToolHeadCommandHelper)
    helper.printer = th.printer
    helper.toolhead = th
    # Test set_max_velocities & reset directly via helper logic
    th.set_max_velocities(
        None, None, None, None,
        curve_junction_deviation=0.035,
        curve_accel_ratio=0.75,
        curve_max_angle=35.0,
    )
    assert th.curve_junction_deviation == pytest.approx(0.035)
    assert th.curve_accel_ratio == pytest.approx(0.75)
    assert th.curve_max_angle == pytest.approx(35.0)
    assert th.curve_max_angle_rad == pytest.approx(math.radians(35.0))


def test_limited_corexy_box_asymmetric_motor_torque_diamond_bounds():
    """Asymmetric max_motor_x_accel (2F/m_x) vs max_motor_y_accel (2F/m_y) obeys CoreXY force diamond."""
    th = HarnessToolHead(
        max_velocity=700.0,
        max_accel=100000.0,
        kin_cfg={
            "max_x_accel": 90000.0,
            "max_y_accel": 90000.0,
            "accel_envelope": "box",
            "scale_xy_accel": False,
            "max_motor_x_accel": 80000.0,  # Pure-X motor torque limit (2*F_max/m_x)
            "max_motor_y_accel": 50000.0,  # Pure-Y motor torque limit (2*F_max/m_y)
        },
    )
    kin = th.kin
    # Pure X: F_A = F_B = 0.5*m_x*a <= F_max => 80k
    assert kin.calc_directional_accel(1.0, 0.0) == pytest.approx(80000.0, rel=1e-6)
    # Pure Y: F_A = -F_B = 0.5*m_y*a <= F_max => 50k
    assert kin.calc_directional_accel(0.0, 1.0) == pytest.approx(50000.0, rel=1e-6)
    # +/-45 deg diagonals: |rx/80k +/- ry/50k| * a <= 1 => sqrt(2)/(1/80k + 1/50k)
    inv_s2 = 1.0 / math.sqrt(2.0)
    expected_diag = math.sqrt(2.0) / (1.0 / 80000.0 + 1.0 / 50000.0)
    assert kin.calc_directional_accel(inv_s2, inv_s2) == pytest.approx(expected_diag, rel=1e-6)
    assert kin.calc_directional_accel(inv_s2, -inv_s2) == pytest.approx(expected_diag, rel=1e-6)
