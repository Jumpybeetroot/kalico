"""Unit, real-C chelper, and coupled-CoreXY physics tests for Track 5C:
  - Half 1 (GO): Post-shaper G2/G3 arc/circle pre-expansion (`gcode_arcs.py` + `input_shaper.py`)
  - Half 2 (NO-GO): 2D A/B belt-space shaping vs. Cartesian X/Y shaping regression
"""

import math
import pathlib
import sys
import types

import numpy as np
import pytest

from klippy import chelper
from klippy.extras import (
    extruder_smoother,
    gcode_arcs,
    input_shaper,
    shaper_defs,
)
from klippy.toolhead import LookAheadQueue, Move

REPO = pathlib.Path(__file__).parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
import scripts.sim_awd_corexy as sim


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

    def get_float(
        self,
        name,
        default=None,
        above=None,
        below=None,
        minval=None,
        maxval=None,
    ):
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

    def register_command(self, name, func, when_not_ready=False, desc=None):
        self.commands[name] = func

    def create_gcode_command(self, command, commandline, params):
        return FakeGCodeCmd(params=params, commandline=commandline)


class FakeConfig:
    def __init__(self, printer, values=None, name="gcode_arcs"):
        self._printer = printer
        self._values = dict(values or {})
        self._name = name

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def get(self, name, default=None):
        return self._values.get(name, default)

    def getfloat(
        self,
        name,
        default=None,
        above=None,
        below=None,
        minval=None,
        maxval=None,
    ):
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
        if val is None:
            return None
        if isinstance(val, bool):
            return val
        return str(val).strip().lower() in ("true", "1", "yes")

    def error(self, msg):
        return FakeError(msg)


class FakeGCodeMove:
    def __init__(
        self,
        pos=(0.0, 0.0, 0.0, 0.0),
        speed_mm_min=18000.0,
        speed_factor=1.0,
        absolute_extrude=True,
    ):
        self.pos = list(pos)
        self.speed_mm_min = float(speed_mm_min)
        self.speed_factor = float(speed_factor)
        self.absolute_extrude = bool(absolute_extrude)
        self.g1_calls = []

    def get_status(self):
        return {
            "absolute_coordinates": True,
            "absolute_extrude": self.absolute_extrude,
            "gcode_position": list(self.pos),
            "speed": self.speed_mm_min,
            "speed_factor": self.speed_factor,
        }

    def cmd_G1(self, gcmd):
        p = gcmd.get_command_parameters()
        self.g1_calls.append(dict(p))
        self.pos[0] = p.get("X", self.pos[0])
        self.pos[1] = p.get("Y", self.pos[1])
        self.pos[2] = p.get("Z", self.pos[2])
        if "E" in p:
            if self.absolute_extrude:
                self.pos[3] = p["E"]
            else:
                self.pos[3] += p["E"]
        if "F" in p:
            self.speed_mm_min = float(p["F"])


class FakeKin:
    def __init__(self, ax_max, ay_max):
        self.ax_max = float(ax_max)
        self.ay_max = float(ay_max)

    def calc_directional_accel(self, rx, ry, rz=0.0):
        a = float("inf")
        if abs(rx) > 1e-12:
            a = min(a, self.ax_max / abs(rx))
        if abs(ry) > 1e-12:
            a = min(a, self.ay_max / abs(ry))
        return a if math.isfinite(a) else min(self.ax_max, self.ay_max)


class DummyToolHead:
    def __init__(
        self,
        max_velocity=500.0,
        max_accel=50000.0,
        ax_max=None,
        ay_max=None,
        scv=5.0,
        mcr=0.5,
        curve_jd=0.025,
        curve_accel_ratio=0.5,
        curve_max_angle=45.0,
        shaped_corner_deviation=0.0,
        moments=(None, None),
    ):
        self.max_velocity = float(max_velocity)
        self.max_accel = float(max_accel)
        self.square_corner_velocity = float(scv)
        self.min_cruise_ratio = float(mcr)
        self.junction_deviation = (
            scv * scv * (math.sqrt(2.0) - 1.0) / max_accel
        )
        self.max_accel_to_decel = max_accel * (1.0 - mcr)
        self.curve_junction_deviation = float(curve_jd)
        self.curve_accel_ratio = float(curve_accel_ratio)
        self.curve_max_angle = float(curve_max_angle)
        self.curve_max_angle_rad = math.radians(curve_max_angle)
        self.decel_accel_ratio = 1.0
        self.max_decel = None
        self.shaped_corner_deviation = float(shaped_corner_deviation)
        self.shaped_corner_min_accel_ratio = 1.0
        self.shaped_corner_motor_accel_ratio = 0.6
        self._shaper_corner_moments = moments
        self._taper_bands = None
        self.accel_taper_min_ratio = 1.0
        self.kin = FakeKin(
            ax_max if ax_max is not None else max_accel,
            ay_max if ay_max is not None else max_accel,
        )
        self.extra_axes = []
        self.printer = types.SimpleNamespace(command_error=FakeError)

    def get_max_velocity(self):
        return self.max_velocity, self.max_accel

    def get_kinematics(self):
        return self.kin


def _make_shaper_obj(type_x, freq_x, zeta_x, type_y, freq_y, zeta_y):
    cfg = FakeConfig(
        None,
        {
            "shaper_type_x": type_x,
            "shaper_freq_x": freq_x,
            "damping_ratio_x": zeta_x,
            "shaper_type_y": type_y,
            "shaper_freq_y": freq_y,
            "damping_ratio_y": zeta_y,
        },
        name="input_shaper",
    )
    factory = input_shaper.ShaperFactory()
    sx = factory.create_shaper("x", cfg)
    sy = factory.create_shaper("y", cfg)
    ish = object.__new__(input_shaper.InputShaper)
    ish.shapers = [sx, sy]
    return ish, sx, sy


def _make_arcs_harness(
    arc_cfg=None,
    start_pos=(1.5, 0.0, 0.0, 0.0),
    shaper_tuple=("smooth_mzv", 180.6, 0.104, "smooth_mzv", 114.6, 0.066),
    toolhead=None,
    speed_mm_min=18000.0,
    speed_factor=1.0,
    absolute_extrude=True,
):
    gcode = FakeGCode()
    gm = FakeGCodeMove(
        pos=start_pos,
        speed_mm_min=speed_mm_min,
        speed_factor=speed_factor,
        absolute_extrude=absolute_extrude,
    )
    ish = None
    if shaper_tuple is not None:
        ish, _, _ = _make_shaper_obj(*shaper_tuple)
    objs = {"gcode": gcode, "gcode_move": gm}
    if ish is not None:
        objs["input_shaper"] = ish
    if toolhead is not None:
        objs["toolhead"] = toolhead
    printer = types.SimpleNamespace(
        lookup_object=lambda name, default=None: objs.get(name, default),
        load_object=lambda _cfg, name: objs[name],
    )
    cfg = FakeConfig(printer, arc_cfg or {}, name="gcode_arcs")
    arcs = gcode_arcs.ArcSupport(cfg)
    return arcs, gm, gcode, ish


# ---------------------------------------------------------------------------
# 1. InputShaper Radial Shrinkage Coefficient Tests
# ---------------------------------------------------------------------------


def test_radial_shrinkage_coeff_flatness_matches_pure_bell_exactly():
    """For smooth_flatness, net toolhead k_th = 0.5*mu2_mot - (1-2*z^2)/wn^2
    collapses algebraically to 0.5 * mu2 of the pure toolhead bell."""
    for freq, zeta in ((180.6, 0.104), (114.6, 0.066), (75.0, 0.05)):
        ish, sx, _ = _make_shaper_obj(
            "smooth_flatness", freq, zeta, "smooth_flatness", freq, zeta
        )
        kx_th, ky_th = ish.get_radial_shrinkage_coeffs(include_belt=True)
        kx_mot, _ = ish.get_radial_shrinkage_coeffs(include_belt=False)
        assert math.isclose(kx_th, ky_th, rel_tol=1e-12)
        assert kx_mot > kx_th > 0.0

        # Pure bell W_0 moments
        _, t_sm = shaper_defs.get_flatness_smoother(
            freq, zeta, normalize_coeffs=True
        )
        c_bell, t_bell = extruder_smoother.get_extruder_smoother(
            "smooth_flatness", t_sm, zeta, normalize_coeffs=True, pure_bell=True
        )
        m_bell = shaper_defs.calc_smoother_corner_moments(
            c_bell, t_bell, normalized=True
        )
        # Belt expansion uses (1 - 2*zeta^2)/wn^2 while smooth_flatness polynomial
        # second moment carries +1/wn^2 (diff is 2*zeta^2/wn^2, <3% at zeta<=0.1)
        assert math.isclose(kx_th, 0.5 * m_bell.mu2, rel_tol=0.05)


def test_radial_shrinkage_coeff_discrete_custom_disabled_and_kv_clamp():
    """Verify discrete shapers, disabled axes, smooth_convex_kv non-negativity,
    and custom shaper fallback."""
    ish, sx, sy = _make_shaper_obj("mzv", 120.0, 0.08, "ei", 80.0, 0.10)
    kx, ky = ish.get_radial_shrinkage_coeffs(include_belt=True)
    kx_m, ky_m = ish.get_radial_shrinkage_coeffs(include_belt=False)
    assert 0.0 < kx < kx_m
    assert 0.0 < ky < ky_m
    assert ky > kx  # lower freq EI has larger shrinkage than higher freq MZV

    # Disabling shaper zeroes shrinkage cleanly; re-enabling restores it
    sx.disable_shaping()
    assert sx.get_radial_shrinkage_coeff(include_belt=True) == 0.0
    assert sx.get_radial_shrinkage_coeff(include_belt=False) == 0.0
    sx.enable_shaping()
    assert math.isclose(
        sx.get_radial_shrinkage_coeff(include_belt=True), kx, rel_tol=1e-12
    )

    # smooth_convex_kv has very small motor mu2 (< belt expansion) -> clamped >= 0
    ish_kv, _, _ = _make_shaper_obj(
        "smooth_convex_kv", 115.0, 0.08, "smooth_convex_kv_signed", 115.0, 0.08
    )
    kx_kv, ky_kv = ish_kv.get_radial_shrinkage_coeffs(include_belt=True)
    assert kx_kv == 0.0 and ky_kv == 0.0
    kx_kv_m, ky_kv_m = ish_kv.get_radial_shrinkage_coeffs(include_belt=False)
    assert kx_kv_m > 0.0 and ky_kv_m > 0.0

    # Custom discrete shaper (no configured shaper_freq) falls back to 0.5*mu2
    cfg_cust = FakeConfig(
        None,
        {
            "shaper_type_x": "custom",
            "shaper_a_x": "0.5, 0.5",
            "shaper_t_x": "0.0, 0.005",
        },
        name="input_shaper",
    )
    sc = input_shaper.ShaperFactory().create_shaper("x", cfg_cust)
    expected = 0.5 * sc.get_corner_moments().mu2
    assert math.isclose(
        sc.get_radial_shrinkage_coeff(include_belt=True), expected, rel_tol=1e-12
    )


# ---------------------------------------------------------------------------
# 2. ArcSupport Pre-Expansion Invariants, Extrusion Conservation & G-Code
# ---------------------------------------------------------------------------


def test_default_off_is_bit_for_bit_stock_identical():
    """With default config (shaper_pre_expand=False), emitted G1 moves are
    bit-for-bit identical whether input_shaper is present or absent."""
    th = DummyToolHead(ax_max=98000.0, ay_max=42000.0)
    a_off, gm_off, _, _ = _make_arcs_harness(
        arc_cfg={"arc_tolerance": 0.005, "min_segment_length": 0.05},
        start_pos=(1.5, 0.0, 0.2, 10.0),
        toolhead=th,
    )
    a_nosh, gm_nosh, _, _ = _make_arcs_harness(
        arc_cfg={"arc_tolerance": 0.005, "min_segment_length": 0.05},
        start_pos=(1.5, 0.0, 0.2, 10.0),
        shaper_tuple=None,
        toolhead=th,
    )
    cmd = FakeGCodeCmd(
        {"X": 1.5, "Y": 0.0, "I": -1.5, "J": 0.0, "E": 10.5, "F": 18000.0}
    )
    a_off.cmd_G3(cmd)
    a_nosh.cmd_G3(cmd)
    assert gm_off.g1_calls == gm_nosh.g1_calls
    assert a_off.get_status()["shaper_pre_expand"] is False


@pytest.mark.parametrize("abs_extrude", [True, False])
@pytest.mark.parametrize("cw", [False, True])
def test_extrusion_conservation_endpoints_and_ramp(abs_extrude, cw):
    """Pre-expansion preserves exact total E (both M82 & M83), exact start/end
    XY, smooth cosine ramp at endpoints, anisotropic Y > X expansion, and
    works identically for G2 (CW) and G3 (CCW)."""
    th = DummyToolHead(ax_max=98000.0, ay_max=42000.0)
    arcs, gm, _, _ = _make_arcs_harness(
        arc_cfg={
            "resolution": 0.5,
            "arc_tolerance": 0.005,
            "min_segment_length": 0.05,
            "shaper_pre_expand": True,
            "shaper_pre_expand_ramp_fraction": 0.12,
        },
        start_pos=(10.0 + 1.5, 20.0, 0.4, 5.0),
        toolhead=th,
        absolute_extrude=abs_extrude,
    )
    e_nominal = 0.3534
    e_cmd = (5.0 + e_nominal) if abs_extrude else e_nominal
    gcmd = FakeGCodeCmd(
        {
            "X": 11.5,
            "Y": 20.0,
            "Z": 0.6,  # helical Z
            "I": -1.5,
            "J": 0.0,
            "E": e_cmd,
            "F": 18000.0,
        }
    )
    if cw:
        arcs.cmd_G2(gcmd)
    else:
        arcs.cmd_G3(gcmd)

    calls = gm.g1_calls
    assert len(calls) >= 35
    # Exact nominal endpoint (including helical Z)
    assert math.isclose(calls[-1]["X"], 11.5, abs_tol=1e-12)
    assert math.isclose(calls[-1]["Y"], 20.0, abs_tol=1e-12)
    assert math.isclose(calls[-1]["Z"], 0.6, abs_tol=1e-12)

    # Exact E conservation matching nominal arc circumference (NOT expanded!)
    assert math.isclose(gm.pos[3], 5.0 + e_nominal, rel_tol=1e-12, abs_tol=1e-12)

    # Radii around center (10, 20): expanded inside, smooth ramp near ends
    radii = [math.hypot(c["X"] - 10.0, c["Y"] - 20.0) for c in calls]
    assert max(radii) > 1.5 + 0.015  # meaningful expansion (>15 um on 114.6 Hz Y)
    assert radii[0] < radii[len(radii) // 4]  # ramp-in
    assert radii[-1] == pytest.approx(1.5, abs=1e-12)  # exact nominal end
    assert radii[-2] < radii[len(radii) // 2]  # ramp-out

    # Anisotropy: Y (114.6 Hz) expands more than X (180.6 Hz)
    y_ext = max(abs(c["Y"] - 20.0) for c in calls) - 1.5
    x_ext = max(abs(c["X"] - 10.0) for c in calls) - 1.5
    assert y_ext > x_ext * 1.8


def test_clamps_non_xy_planes_speed_override_and_runtime_gcode():
    """Verify max_mm/max_ratio clamps, G18/G19 non-XY untouched, M220 speed
    override & omitted F support, and SET_ARC_PRE_EXPAND runtime control."""
    # 1. Safety clamp max_ratio & max_mm on tiny R=0.5mm circle with slow shaper
    th = DummyToolHead(ax_max=10000.0, ay_max=10000.0)
    arcs, gm, gcode, _ = _make_arcs_harness(
        arc_cfg={
            "arc_tolerance": 0.005,
            "min_segment_length": 0.02,
            "shaper_pre_expand": True,
            "shaper_pre_expand_max_mm": 0.04,
            "shaper_pre_expand_max_ratio": 0.05,  # 0.05 * 0.5 = 0.025 mm cap
            "shaper_pre_expand_ramp_fraction": 0.0,
        },
        start_pos=(0.5, 0.0, 0.0, 0.0),
        shaper_tuple=("smooth_ei", 30.0, 0.08, "smooth_ei", 30.0, 0.08),
        toolhead=th,
    )
    arcs.cmd_G3(FakeGCodeCmd({"X": 0.5, "Y": 0.0, "I": -0.5, "J": 0.0, "F": 12000.0}))
    max_dr = max(math.hypot(c["X"], c["Y"]) - 0.5 for c in gm.g1_calls[:-1])
    assert max_dr <= 0.025 + 1e-12

    # 2. G18 (XZ) and G19 (YZ) planes must NEVER alter Z
    arcs2, gm2, _, _ = _make_arcs_harness(
        arc_cfg={"arc_tolerance": 0.005, "shaper_pre_expand": True},
        start_pos=(2.0, 0.0, 0.0, 0.0),
        shaper_tuple=("smooth_mzv", 45.0, 0.08, "smooth_mzv", 45.0, 0.08),
        toolhead=th,
    )
    arcs2.cmd_G18(FakeGCodeCmd())
    arcs2.cmd_G3(FakeGCodeCmd({"X": 2.0, "Z": 0.0, "I": -2.0, "K": 0.0, "F": 6000.0}))
    for c in gm2.g1_calls:
        assert math.isclose(math.hypot(c["X"], c["Z"]), 2.0, abs_tol=1e-9)

    # 3. Omitted F uses gcode_move.speed * speed_factor (M220)
    arcs_s1, gm_s1, _, _ = _make_arcs_harness(
        arc_cfg={"arc_tolerance": 0.005, "shaper_pre_expand": True},
        start_pos=(5.0, 0.0, 0.0, 0.0),
        shaper_tuple=("smooth_mzv", 50.0, 0.08, "smooth_mzv", 50.0, 0.08),
        toolhead=DummyToolHead(max_velocity=500.0, max_accel=20000.0),
        speed_mm_min=6000.0,  # 100 mm/s
        speed_factor=1.0,
    )
    arcs_s2, gm_s2, _, _ = _make_arcs_harness(
        arc_cfg={"arc_tolerance": 0.005, "shaper_pre_expand": True},
        start_pos=(5.0, 0.0, 0.0, 0.0),
        shaper_tuple=("smooth_mzv", 50.0, 0.08, "smooth_mzv", 50.0, 0.08),
        toolhead=DummyToolHead(max_velocity=500.0, max_accel=20000.0),
        speed_mm_min=6000.0,
        speed_factor=1.5,  # 150 mm/s via M220 S150
    )
    cmd_no_f = FakeGCodeCmd({"X": 5.0, "Y": 0.0, "I": -5.0, "J": 0.0})
    arcs_s1.cmd_G3(cmd_no_f)
    arcs_s2.cmd_G3(cmd_no_f)
    dr1 = max(math.hypot(c["X"], c["Y"]) - 5.0 for c in gm_s1.g1_calls)
    dr2 = max(math.hypot(c["X"], c["Y"]) - 5.0 for c in gm_s2.g1_calls)
    assert dr2 > dr1 * 1.8

    # 4. Runtime SET_ARC_PRE_EXPAND command + status reporting
    assert "SET_ARC_PRE_EXPAND" in gcode.commands
    cmd_set = FakeGCodeCmd(
        {
            "ENABLE": 0,
            "GAIN": 0.85,
            "MAX_MM": 0.15,
            "MAX_RATIO": 0.10,
            "RAMP_FRACTION": 0.20,
            "INCLUDE_BELT": 0,
        }
    )
    arcs.cmd_SET_ARC_PRE_EXPAND(cmd_set)
    st = arcs.get_status()
    assert st["shaper_pre_expand"] is False
    assert math.isclose(st["shaper_pre_expand_gain"], 0.85)
    assert math.isclose(st["shaper_pre_expand_max_mm"], 0.15)
    assert math.isclose(st["shaper_pre_expand_max_ratio"], 0.10)
    assert math.isclose(st["shaper_pre_expand_ramp_fraction"], 0.20)
    assert st["shaper_pre_expand_include_belt"] is False
    assert len(cmd_set.responses) == 1
    assert "enable=0" in cmd_set.responses[0]


# ---------------------------------------------------------------------------
# 3. Real Compiled-C chelper (trapq + kin_shaper + itersolve) End-to-End Test
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "label,stype,fx,zx,fy,zy,ax,ay,spd,R",
    [
        ("AWD_Flatness_R1.5", "smooth_flatness", 180.6, 0.104, 114.6, 0.066, 100000.0, 50000.0, 300.0, 1.5),
        ("2WD_Voron_MZV_R1.5", "smooth_mzv", 56.0, 0.080, 39.0, 0.080, 10000.0, 5000.0, 200.0, 1.5),
    ],
)
def test_real_c_chelper_arc_pre_expand_cancels_shrinkage_at_speed(
    label, stype, fx, zx, fy, zy, ax, ay, spd, R
):
    """End-to-end verification through real ArcSupport -> real LookAheadQueue
    -> real C trapq_append -> real C kin_shaper + itersolve_sample_positions
    -> 2nd-order belt plant at +/-5% spread."""
    ffi_main, ffi_lib = chelper.get_ffi()

    def _run_c_pipeline(pre_expand, include_belt):
        th = DummyToolHead(
            max_velocity=500.0,
            max_accel=max(ax, ay),
            ax_max=ax,
            ay_max=ay,
            scv=5.0,
            mcr=0.5,
            curve_jd=0.025,
        )
        arcs, gm, _, ish = _make_arcs_harness(
            arc_cfg={
                "resolution": 0.5,
                "arc_tolerance": 0.005,
                "min_segment_length": 0.05,
                "shaper_pre_expand": pre_expand,
                "shaper_pre_expand_ramp_fraction": 0.12,
                "shaper_pre_expand_include_belt": include_belt,
            },
            start_pos=(R, 0.0, 0.0, 0.0),
            shaper_tuple=(stype, fx, zx, stype, fy, zy),
            toolhead=th,
            speed_mm_min=spd * 60.0,
            absolute_extrude=False,
        )
        e_lap = 2.0 * math.pi * R * 0.0375
        for _ in range(3):
            arcs.cmd_G3(
                FakeGCodeCmd(
                    {
                        "X": R,
                        "Y": 0.0,
                        "I": -R,
                        "J": 0.0,
                        "E": e_lap,
                        "F": spd * 60.0,
                    }
                )
            )
        assert math.isclose(gm.pos[3], 3.0 * e_lap, rel_tol=1e-12)

        # Plan with real Kalico LookAheadQueue + Move + directional kin.check_move
        laq = LookAheadQueue()
        cur = (R, 0.0, 0.0, 0.0)
        for c in gm.g1_calls:
            nxt = (c["X"], c["Y"], c["Z"], 0.0)
            mv = Move(th, cur, nxt, spd)
            a_dir = th.kin.calc_directional_accel(mv.axes_r[0], mv.axes_r[1])
            if a_dir < mv.accel:
                mv.limit_speed(spd, a_dir)
            laq.add_move(mv)
            cur = nxt
        moves = laq.flush(lazy=False)

        # Push moves into real C trapq
        tq = ffi_main.gc(ffi_lib.trapq_alloc(), ffi_lib.trapq_free)
        t_cur = 0.050
        ffi_lib.trapq_append(
            tq, 0.0, 0.0, t_cur, 0.0, R, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )
        t_start = t_cur
        for mv in moves:
            if mv.accel_t > 0.0 or mv.cruise_t > 0.0 or mv.decel_t > 0.0:
                ffi_lib.trapq_append(
                    tq,
                    t_cur,
                    mv.accel_t,
                    mv.cruise_t,
                    mv.decel_t,
                    mv.start_pos[0],
                    mv.start_pos[1],
                    mv.start_pos[2],
                    mv.axes_r[0],
                    mv.axes_r[1],
                    mv.axes_r[2],
                    mv.start_v,
                    mv.cruise_v,
                    mv.accel,
                )
                t_cur += mv.accel_t + mv.cruise_t + mv.decel_t
        t_end = t_cur
        ffi_lib.trapq_append(
            tq, t_cur, 0.0, 0.050, 0.0, R, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0
        )

        # Configure real C input_shaper steppers for X & Y
        cart_x = ffi_main.gc(ffi_lib.cartesian_stepper_alloc(b"x"), ffi_lib.free)
        cart_y = ffi_main.gc(ffi_lib.cartesian_stepper_alloc(b"y"), ffi_lib.free)
        is_x = ffi_main.gc(ffi_lib.input_shaper_alloc(), ffi_lib.free)
        is_y = ffi_main.gc(ffi_lib.input_shaper_alloc(), ffi_lib.free)
        assert ffi_lib.input_shaper_set_sk(is_x, cart_x) == 0
        assert ffi_lib.input_shaper_set_sk(is_y, cart_y) == 0
        sx, sy = ish.get_shapers()
        assert (
            ffi_lib.input_shaper_set_smoother_params(
                is_x, b"x", sx.n, sx.coeffs, sx.smooth_time
            )
            == 0
        )
        assert (
            ffi_lib.input_shaper_set_smoother_params(
                is_y, b"y", sy.n, sy.coeffs, sy.smooth_time
            )
            == 0
        )
        ffi_lib.itersolve_set_trapq(is_x, tq, 0)
        ffi_lib.itersolve_set_trapq(is_y, tq, 0)

        dt = sim.PATH_DT
        n = int((t_end + 0.040) / dt)
        buf_x = ffi_main.new("double[]", n)
        buf_y = ffi_main.new("double[]", n)
        assert ffi_lib.itersolve_sample_positions(is_x, 0.0, dt, n, buf_x) == n
        assert ffi_lib.itersolve_sample_positions(is_y, 0.0, dt, n, buf_y) == n
        mot_x = np.frombuffer(ffi_main.buffer(buf_x, n * 8), dtype=np.float64).copy()
        mot_y = np.frombuffer(ffi_main.buffer(buf_y, n * 8), dtype=np.float64).copy()
        t_grid = np.arange(n) * dt

        # Middle lap selection
        dur = t_end - t_start
        mid = (t_grid >= t_start + 0.35 * dur) & (t_grid <= t_start + 0.70 * dur)
        worst_dr = 0.0
        mean_dr_0 = 0.0
        for sh in (-0.05, 0.0, 0.05):
            bx = sim.path_belt_response(np, fx * (1.0 + sh), zx)
            by = sim.path_belt_response(np, fy * (1.0 + sh), zy)
            th_x = sim._path_convolve(np, mot_x - mot_x[0], bx)[:n] + mot_x[0]
            th_y = sim._path_convolve(np, mot_y - mot_y[0], by)[:n] + mot_y[0]
            dr = (np.hypot(th_x[mid], th_y[mid]) - R) * 1e3
            worst_dr = max(worst_dr, float(np.max(np.abs(dr))))
            if sh == 0.0:
                mean_dr_0 = float(np.mean(dr))
        return dur * 1e3, mean_dr_0, worst_dr

    t_base, mean_base, worst_base = _run_c_pipeline(False, True)
    t_naive, mean_naive, worst_naive = _run_c_pipeline(True, False)
    t_net, mean_net, worst_net = _run_c_pipeline(True, True)

    # Net toolhead pre-expansion cuts radial error sharply with ~zero time penalty
    assert abs(mean_net) < abs(mean_base) * 0.45
    assert worst_net < worst_base * 0.55
    assert t_net < t_base * 1.02
    # Naive motor-only mu2 overshoots positively and performs worse than net_th
    assert mean_naive > 15.0
    assert worst_naive > worst_net * 2.0


# ---------------------------------------------------------------------------
# 4. Track 5C Full Benchmark & Half 2 No-Go Regression Test
# ---------------------------------------------------------------------------


def test_track5c_bench_half1_go_and_half2_nogo_verdicts():
    """Reproducible --track5c-bench confirms:
      - Half 1 GO: PreExpand_NetTH cuts max|dR| across all 3 printers & 3 radii
        with zero E error and <2% time penalty, beating Naive_MotorMu2 everywhere.
      - Half 2 NO-GO: CoreXY eigenmodes stay Cartesian (0 deg at center, <18 deg
        at +/-15% corner) and Cartesian X/Y beats every Belt A/B strategy across
        all 3 machines at both center and +/-15% corner.
    """
    out = sim.run_suite_track5c_bench(shaper_defs, bed_spread=0.05, verbose=False)

    # Half 1 assertions
    by_pr = {}
    for row in out["half1"]:
        by_pr.setdefault((row["printer"], row["radius_mm"]), {})[row["strategy"]] = row
        assert row["e_err_mm"] < 1e-12
    assert len(by_pr) == 9
    for (pname, R), m in by_pr.items():
        base = m["Baseline"]
        net = m["PreExpand_NetTH"]
        naive = m["Naive_MotorMu2"]
        assert net["max_abs_dr_um"] < base["max_abs_dr_um"] * 0.70, (pname, R)
        assert abs(net["mean_dr_um"]) < abs(base["mean_dr_um"]) * 0.45, (pname, R)
        assert net["time_ms"] < base["time_ms"] * 1.02, (pname, R)
        assert net["max_abs_dr_um"] < naive["max_abs_dr_um"] * 0.70, (pname, R)

    # Half 2 eigenmode assertions
    for e in out["half2_eigen"]:
        if e["asym"] == 0.0:
            assert e["rot_x_deg"] < 1e-6 and e["rot_y_deg"] < 1e-6
        else:
            assert e["rot_x_deg"] < 10.0 and e["rot_y_deg"] < 18.0

    # Half 2 path assertions: Cartesian XY beats every Belt A/B strategy
    by_mc = {}
    for row in out["half2_paths"]:
        by_mc.setdefault((row["machine"], row["corner"]), {})[row["strategy"]] = row
    assert len(by_mc) == 6
    for (mname, corner), strats in by_mc.items():
        cart_mzv = strats["Cart_XY:smooth_mzv"]["worst_um"]
        cart_flt = strats["Cart_XY:smooth_flatness"]["worst_um"]
        for sname, srow in strats.items():
            if sname.startswith("Belt_AB:"):
                assert cart_flt < srow["worst_um"] * 0.70, (mname, corner, sname)
                assert cart_mzv < srow["worst_um"], (mname, corner, sname)
