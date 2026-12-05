"""Deterministic property-based & randomized invariant fuzz suite for:
  1. LookAheadQueue + Move + LimitedCoreXYKinematics (diamond & box + motor limits)
     + PrinterExtruder (Arachne width-change velocity & max_extrude_flow)
  2. ArcSupport adaptive sagitta-bounded arc_tolerance segmentation
  3. Real C-compiled kin_shaper.c overlapping C^2 quintic shaper/smoother/stretch
     crossfade schedules (causal clamping, pruning, overflow guards, C0/C1/C2 continuity)
"""

import ctypes
import math
import pathlib
import random
import subprocess
import tempfile

import numpy as np
import pytest

from klippy.extras import gcode_arcs, shaper_defs
from klippy.kinematics import extruder as kin_extruder
from klippy.kinematics import limited_corexy
from klippy.toolhead import LookAheadQueue, Move, build_accel_taper_bands

REPO = pathlib.Path(__file__).parents[1]
CHELPER = REPO / "klippy" / "chelper"


# ---------------------------------------------------------------------------
# Lightweight Real-Physics Test Harness for LookAheadQueue + LimitedCoreXY + Extruder
# ---------------------------------------------------------------------------


class _FakeConfig:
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


class _StubPrinter:
    def __init__(self):
        self.gcode = _StubGCode()

    def lookup_object(self, name, default=None):
        if name == "gcode":
            return self.gcode
        return default

    def register_event_handler(self, event, callback):
        pass


class _StubGCode:
    def register_command(self, name, func, when_not_ready=False, desc=None):
        pass


class _MockToolHeadForFuzz:
    """Minimal ToolHead compatible with real Move, LookAheadQueue, LimitedCoreXY, and PrinterExtruder."""

    def __init__(
        self,
        kin,
        *,
        max_velocity=500.0,
        max_accel=50000.0,
        max_z_velocity=30.0,
        max_z_accel=500.0,
        scv=5.0,
        mcr=0.15,
        curve_jd=0.025,
        curve_accel_ratio=0.45,
        curve_max_angle=45.0,
        inst_corner_v=1.0,
        inst_width_v=4.0,
        max_extrude_flow=50.0,
        filament_diameter=1.75,
        decel_accel_ratio=1.0,
        max_decel=None,
        taper_start_v=0.0,
        taper_end_v=0.0,
        taper_min_ratio=1.0,
        taper_segments=4,
    ):
        self.kin = kin
        self.kin._toolhead = self
        self.max_velocity = float(max_velocity)
        self.max_accel = float(max_accel)
        self.max_z_velocity = float(max_z_velocity)
        self.max_z_accel = float(max_z_accel)
        self.square_corner_velocity = float(scv)
        self.min_cruise_ratio = float(mcr)
        self.curve_junction_deviation = float(curve_jd)
        self.curve_accel_ratio = float(curve_accel_ratio)
        self.curve_max_angle = float(curve_max_angle)
        self.curve_max_angle_rad = math.radians(self.curve_max_angle)
        self.decel_accel_ratio = float(decel_accel_ratio)
        self.max_decel = None if max_decel is None else float(max_decel)
        self.accel_taper_start_velocity = float(taper_start_v)
        self.accel_taper_end_velocity = float(taper_end_v)
        self.accel_taper_min_ratio = float(taper_min_ratio)
        self.accel_taper_segments = int(taper_segments)
        eff_end = (
            self.accel_taper_end_velocity
            if self.accel_taper_end_velocity > 0.0
            else self.max_velocity
        )
        self._taper_bands = build_accel_taper_bands(
            self.accel_taper_start_velocity,
            eff_end,
            self.accel_taper_min_ratio,
            self.accel_taper_segments,
        )
        self.requested_accel_to_decel = self.max_accel * (1.0 - self.min_cruise_ratio)
        self.junction_deviation = 0.0
        self.max_accel_to_decel = 0.0
        self._calc_junction_deviation()

        self.commanded_pos = [150.0, 150.0, 1.0, 0.0]
        self.flushed_moves = []
        self.lookahead = LookAheadQueue()

        # Build a lightweight PrinterExtruder shell using real check_move & calc_junction
        ext = object.__new__(kin_extruder.PrinterExtruder)
        ext.filament_area = math.pi * (0.5 * filament_diameter) ** 2
        ext.max_e_velocity = 150.0
        ext.max_e_accel = 10000.0
        ext.max_e_dist = 200.0
        ext.max_extrude_ratio = 50.0 / ext.filament_area
        ext.instant_corner_v = float(inst_corner_v)
        ext.instant_width_change_v = float(inst_width_v)
        ext.max_extrude_flow = float(max_extrude_flow)
        ext.heater = type("_H", (), {"can_extrude": True})()
        self.extruder = ext
        self.extra_axes = [ext]

    def _calc_junction_deviation(self):
        scv2 = self.square_corner_velocity ** 2
        self.junction_deviation = scv2 * (math.sqrt(2.0) - 1.0) / self.max_accel
        self.max_accel_to_decel = self.max_accel * (1.0 - self.min_cruise_ratio)

    def get_kinematics(self):
        return self.kin

    def get_max_velocity(self):
        return (self.max_velocity, self.max_accel)

    def _process_lookahead(self, lazy=False):
        self.lookahead.flush(lazy=lazy)

    def _update_move_time(self, next_print_time):
        pass

    def _advance_move_time(self, next_print_time):
        pass

    def _process_move(self, move):
        self.flushed_moves.append(move)

    def _flush_lookahead(self):
        # Capture flushed moves using real LookAheadQueue.flush()
        self.lookahead.flush(lazy=False)

    def submit_move(self, newpos, speed):
        move = Move(self, self.commanded_pos, newpos, speed)
        if not move.move_d:
            return
        if move.is_kinematic_move:
            self.kin.check_move(move)
        if move.axes_d[3]:
            self.extruder.check_move(move, 3)
        self.commanded_pos[:] = move.end_pos
        self.lookahead.add_move(move)


def _make_limited_corexy(
    *,
    accel_envelope="box",
    max_x_accel=50000.0,
    max_y_accel=35000.0,
    max_motor_x_accel=75000.0,
    max_motor_y_accel=75000.0,
    max_z_velocity=30.0,
    max_z_accel=500.0,
    preserve_xy_scv=True,
):
    kin = object.__new__(limited_corexy.LimitedCoreXYKinematics)
    kin.max_z_velocity = float(max_z_velocity)
    kin.max_z_accel = float(max_z_accel)
    kin.limits = [(0.0, 300.0), (0.0, 300.0), (0.0, 250.0)]
    kin.max_velocities = [600.0, 600.0, max_z_velocity]
    kin.max_accels = [float(max_x_accel), float(max_y_accel), float(max_z_accel)]
    kin.max_x_accel = float(max_x_accel)
    kin.max_y_accel = float(max_y_accel)
    kin.xy_hypot_accel = math.hypot(kin.max_x_accel, kin.max_y_accel)
    kin.scale_per_axis = True
    kin.accel_envelope = accel_envelope
    kin.max_motor_x_accel = float(max_motor_x_accel) if max_motor_x_accel is not None else None
    kin.max_motor_y_accel = float(max_motor_y_accel) if max_motor_y_accel is not None else None
    kin.max_motor_velocity = 900.0
    kin.preserve_xy_scv = bool(preserve_xy_scv)
    return kin


def _flush_and_capture(th):
    """Run real LookAheadQueue.flush() by wiring Move.set_junction capture."""
    captured = []
    orig_flush = th.lookahead.flush

    # Patch toolhead._process_move via LookAheadQueue's Move.set_junction + direct inspect:
    # LookAheadQueue.flush computes start_v, cruise_v, end_v and calls toolhead._advance_move_time
    # and move.set_junction; capture the queue right before flush clears it.
    q_ref = list(th.lookahead.queue)

    class _FakeTrapq:
        def append(self, *args):
            pass

    th.trapq_append = lambda *args, **kw: None
    th.trapq = None
    th.print_time = 0.0
    th.mcu = type("_MCU", (), {"estimated_print_time": lambda self, t: 0.0})()
    th.lookahead.flush(lazy=False)
    for m in q_ref:
        if m.move_d > 0.0:
            captured.append(m)
    return captured


def _run_lookahead_and_verify_moves(th, moves_spec, *, check_envelope=True):
    """Submit a sequence of moves, run real LookAheadQueue.flush(), and assert all physics invariants."""
    for pos, spd in moves_spec:
        th.submit_move(pos, spd)

    # Execute real LookAheadQueue.flush() by capturing moves processed by Move.set_junction
    queue_snapshot = list(th.lookahead.queue)
    processed = []

    def _capture_trapq(tq, print_time, accel_t, cruise_t, decel_t,
                       start_x, start_y, start_z, rx, ry, rz,
                       start_v, cruise_v, accel):
        pass

    th.trapq = None
    th.trapq_append = _capture_trapq
    th.print_time = 1.0
    th.extruder.move = lambda pt, mv: None
    th.step_generators = []
    th._advance_move_time = lambda nt: setattr(th, "print_time", nt)

    # Flush using real LookAheadQueue backward/forward junction solver
    th.lookahead.flush(lazy=False)
    processed = queue_snapshot

    fil_area = th.extruder.filament_area
    max_flow = th.extruder.max_extrude_flow
    kin = th.kin

    prev = None
    for idx, mv in enumerate(processed):
        # 1. All times & velocities finite and non-negative
        for val_name, val in (
            ("accel_t", mv.accel_t),
            ("cruise_t", mv.cruise_t),
            ("decel_t", mv.decel_t),
            ("start_v", mv.start_v),
            ("cruise_v", mv.cruise_v),
            ("end_v", mv.end_v),
            ("accel", mv.accel),
        ):
            assert math.isfinite(val), f"Move {idx} {val_name}={val} not finite"
            assert val >= -1e-12, f"Move {idx} {val_name}={val} < 0"

        # 2. Exact trapezoidal / piecewise-tapered distance conservation
        if mv.accel_stages is not None:
            accel_d = 0.0
            stage_t = 0.0
            cur_v = mv.start_v
            for dt_s, v0_s, a_s in mv.accel_stages:
                assert dt_s > 0.0
                assert abs(v0_s - cur_v) <= 1e-6, (
                    f"Move {idx} stage discontinuity: {v0_s} vs {cur_v}"
                )
                assert a_s <= mv.accel + 1e-3
                accel_d += (v0_s + 0.5 * a_s * dt_s) * dt_s
                stage_t += dt_s
                cur_v = v0_s + a_s * dt_s
            assert abs(cur_v - mv.cruise_v) <= 1e-6
            assert abs(stage_t - mv.accel_t) <= 1e-9
        else:
            accel_d = 0.5 * (mv.start_v + mv.cruise_v) * mv.accel_t
        d_int = (
            accel_d
            + mv.cruise_v * mv.cruise_t
            + 0.5 * (mv.cruise_v + mv.end_v) * mv.decel_t
        )
        assert abs(d_int - mv.move_d) <= 1e-6 * max(1.0, mv.move_d), (
            f"Move {idx} distance mismatch: integrated={d_int} vs move_d={mv.move_d}"
        )

        # 3. Velocity bounds (start_v, cruise_v, end_v <= max_v)
        max_v = math.sqrt(mv.max_cruise_v2)
        assert mv.cruise_v <= max_v + 1e-6
        assert mv.start_v <= max_v + 1e-6
        assert mv.end_v <= max_v + 1e-6

        # 4. Ramp acceleration matches mv.accel / mv.decel (never overshoots)
        if mv.accel_t > 1e-9:
            a_eff = (mv.cruise_v - mv.start_v) / mv.accel_t
            assert a_eff <= mv.accel + 1e-3
        if mv.decel_t > 1e-9:
            d_eff = (mv.cruise_v - mv.end_v) / mv.decel_t
            assert d_eff <= mv.decel + 1e-3

        # 5. Exact junction velocity continuity between consecutive moves
        if prev is not None:
            assert abs(prev.end_v - mv.start_v) <= 1e-6, (
                f"Junction discontinuity at {idx}: prev.end_v={prev.end_v} vs cur.start_v={mv.start_v}"
            )
            # Check strict instantaneous_corner_velocity on travel<->extrude or retract junctions
            prev_er = prev.axes_r[3]
            cur_er = mv.axes_r[3]
            if (prev_er <= 0.0) != (cur_er <= 0.0) or (prev_er < 0.0 or cur_er < 0.0):
                dv_e = abs(mv.start_v * cur_er - prev.end_v * prev_er)
                assert dv_e <= th.extruder.instant_corner_v + 1e-5, (
                    f"Extruder corner velocity violated on non-continuous transition {idx}: dv_e={dv_e}"
                )

        # 6. Directional kinematic & motor envelope bounds
        if check_envelope and mv.is_kinematic_move:
            rx, ry, rz = mv.axes_r[0], mv.axes_r[1], mv.axes_r[2]
            ax_comp = abs(rx) * mv.accel
            ay_comp = abs(ry) * mv.accel
            az_comp = abs(rz) * mv.accel
            az_decel = abs(rz) * mv.decel
            assert az_comp <= kin.max_z_accel + 1e-2, f"Z accel exceeded: {az_comp}"
            assert az_decel <= kin.max_z_accel + 1e-2, f"Z decel exceeded: {az_decel}"
            assert abs(rz) * mv.cruise_v <= kin.max_z_velocity + 1e-4, "Z vel exceeded"

            if kin.accel_envelope == "box":
                assert ax_comp <= kin.max_x_accel + 1e-2, f"Box X accel exceeded: {ax_comp}"
                assert ay_comp <= kin.max_y_accel + 1e-2, f"Box Y accel exceeded: {ay_comp}"
                if kin.max_motor_x_accel is not None and kin.max_motor_y_accel is not None:
                    # CoreXY motor torque diamond: |a_x / A_mot_x +/- a_y / A_mot_y| <= 1
                    nx_m = (rx * mv.accel) / kin.max_motor_x_accel
                    ny_m = (ry * mv.accel) / kin.max_motor_y_accel
                    assert max(abs(nx_m + ny_m), abs(nx_m - ny_m)) <= 1.0 + 1e-5, (
                        f"Motor torque diamond exceeded: {max(abs(nx_m + ny_m), abs(nx_m - ny_m))}"
                    )
            else:
                # Diamond L1/elliptic bound: directional accel never exceeds calc_directional_accel
                lim = kin.calc_directional_accel(rx, ry, rz, th.max_accel)
                assert mv.accel <= lim + 1e-2

            # CoreXY motor velocity bound
            if kin.max_motor_velocity is not None:
                va = abs(rx + ry) * mv.cruise_v
                vb = abs(rx - ry) * mv.cruise_v
                assert va <= kin.max_motor_velocity + 1e-3
                assert vb <= kin.max_motor_velocity + 1e-3

        # 7. Volumetric flow cap bound on forward XY extrusions
        if max_flow > 0.0 and mv.is_kinematic_move and mv.axes_r[3] > 0.0:
            flow = mv.cruise_v * mv.axes_r[3] * fil_area
            assert flow <= max_flow + 1e-3, f"Move {idx} flow {flow:.3f} > cap {max_flow:.3f}"

        prev = mv

    return processed


@pytest.mark.parametrize("envelope", ["diamond", "box"])
@pytest.mark.parametrize("curve_jd", [0.0, 0.025])
def test_fuzz_randomized_3d_polylines_and_extrusion_invariants(envelope, curve_jd):
    """600 randomized mixed-feature moves satisfy exact distance, accel, motor, Z, and flow invariants."""
    rng = random.Random(20261204 + (17 if envelope == "box" else 0) + int(curve_jd * 1000))
    kin = _make_limited_corexy(
        accel_envelope=envelope,
        max_x_accel=50000.0,
        max_y_accel=35000.0,
        max_motor_x_accel=75000.0,
        max_motor_y_accel=55000.0,
        preserve_xy_scv=(envelope == "box"),
    )
    th = _MockToolHeadForFuzz(
        kin,
        max_velocity=600.0,
        max_accel=50000.0,
        curve_jd=curve_jd,
        curve_accel_ratio=0.45,
        curve_max_angle=45.0,
        inst_corner_v=1.0,
        inst_width_v=4.5,
        max_extrude_flow=55.0,
    )

    x, y, z, e = 150.0, 150.0, 1.0, 0.0
    heading = 0.0
    moves_spec = []

    for i in range(600):
        mode = rng.random()
        if mode < 0.35:
            # Smooth curved polyline segment (small heading change 3..25 deg, 0.2..4 mm)
            heading += math.radians(rng.uniform(-25.0, 25.0))
            step = rng.uniform(0.2, 4.0)
            dx = step * math.cos(heading)
            dy = step * math.sin(heading)
            dz = rng.uniform(-0.04, 0.04) * step if rng.random() < 0.3 else 0.0
            de = step * rng.uniform(0.015, 0.090)  # Arachne oscillating widths
            spd = rng.uniform(80.0, 600.0)
        elif mode < 0.55:
            # Sharp corner / diagonal / 180 deg reversal
            heading += math.radians(rng.choice([45.0, 90.0, -90.0, 135.0, 180.0]))
            step = rng.uniform(0.15, 18.0)
            dx = step * math.cos(heading)
            dy = step * math.sin(heading)
            dz = 0.0
            de = step * rng.uniform(0.02, 0.12) if rng.random() < 0.75 else 0.0
            spd = rng.uniform(120.0, 600.0)
        elif mode < 0.75:
            # Travel move or Z-hop
            dx = rng.uniform(-15.0, 15.0)
            dy = rng.uniform(-15.0, 15.0)
            dz = rng.uniform(-0.8, 0.8) if rng.random() < 0.4 else 0.0
            de = 0.0
            spd = rng.uniform(200.0, 600.0)
        elif mode < 0.90:
            # Bed-mesh slope straddling the 0.05 threshold (0.01..0.12 slope)
            heading += math.radians(rng.uniform(-15.0, 15.0))
            step = rng.uniform(0.5, 5.0)
            dx = step * math.cos(heading)
            dy = step * math.sin(heading)
            dz = step * rng.choice([-0.08, -0.045, 0.015, 0.048, 0.06, 0.10])
            de = step * 0.035
            spd = rng.uniform(100.0, 400.0)
        else:
            # Pure retract / unretract
            dx = dy = dz = 0.0
            de = rng.choice([-0.8, 0.8, -0.4, 0.4])
            spd = rng.uniform(30.0, 90.0)

        nx = min(280.0, max(20.0, x + dx))
        ny = min(280.0, max(20.0, y + dy))
        nz = min(200.0, max(0.2, z + dz))
        ne = e + de
        if abs(nx - x) + abs(ny - y) + abs(nz - z) + abs(ne - e) < 1e-6:
            continue
        x, y, z, e = nx, ny, nz, ne
        moves_spec.append(([x, y, z, e], spd))

    processed = _run_lookahead_and_verify_moves(th, moves_spec, check_envelope=True)
    assert len(processed) >= 500


@pytest.mark.parametrize("decel_ratio", [0.65, 1.35, 1.75])
@pytest.mark.parametrize("taper_on", [False, True])
def test_fuzz_asymmetric_decel_and_velocity_taper_invariants(decel_ratio, taper_on):
    """500 randomized moves with asymmetric braking and velocity-tapered accel obey all invariants."""
    rng = random.Random(20261205 + int(decel_ratio * 100) + (999 if taper_on else 0))
    kin = _make_limited_corexy(
        accel_envelope="box",
        max_x_accel=65000.0,
        max_y_accel=42000.0,
        max_motor_x_accel=85000.0,
        max_motor_y_accel=60000.0,
        preserve_xy_scv=True,
    )
    v0 = 320.0 if taper_on else 0.0
    v1 = 850.0 if taper_on else 0.0
    rho = 0.40 if taper_on else 1.0
    th = _MockToolHeadForFuzz(
        kin,
        max_velocity=850.0,
        max_accel=55000.0,
        mcr=0.15,
        curve_jd=0.025,
        curve_accel_ratio=0.45,
        curve_max_angle=45.0,
        inst_corner_v=1.0,
        inst_width_v=4.0,
        max_extrude_flow=60.0,
        decel_accel_ratio=decel_ratio,
        max_decel=80000.0 if decel_ratio > 1.5 else None,
        taper_start_v=v0,
        taper_end_v=v1,
        taper_min_ratio=rho,
        taper_segments=4,
    )

    x, y, z, e = 150.0, 150.0, 1.0, 0.0
    heading = 0.0
    moves_spec = []
    for _ in range(500):
        mode = rng.random()
        if mode < 0.30:
            # Long high-speed travel moves that cross the velocity taper knee
            dx = rng.uniform(-90.0, 90.0)
            dy = rng.uniform(-90.0, 90.0)
            dz = 0.0
            de = 0.0
            spd = rng.uniform(450.0, 850.0)
        elif mode < 0.65:
            # Smooth curves & collinear speed ramps
            heading += math.radians(rng.uniform(-18.0, 18.0))
            step = rng.uniform(1.0, 25.0)
            dx = step * math.cos(heading)
            dy = step * math.sin(heading)
            dz = rng.uniform(-0.03, 0.03) * step if rng.random() < 0.25 else 0.0
            de = step * rng.uniform(0.02, 0.07)
            spd = rng.uniform(150.0, 750.0)
        elif mode < 0.88:
            # Sharp corners & short infill reversals
            heading += math.radians(rng.choice([45.0, 90.0, -90.0, 180.0]))
            step = rng.uniform(0.3, 35.0)
            dx = step * math.cos(heading)
            dy = step * math.sin(heading)
            dz = rng.uniform(-0.5, 0.5) if rng.random() < 0.2 else 0.0
            de = step * 0.03 if rng.random() < 0.6 else 0.0
            spd = rng.uniform(100.0, 850.0)
        else:
            # Pure retract / unretract
            dx = dy = dz = 0.0
            de = rng.choice([-0.8, 0.8])
            spd = rng.uniform(30.0, 80.0)

        nx = min(290.0, max(10.0, x + dx))
        ny = min(290.0, max(10.0, y + dy))
        nz = min(200.0, max(0.2, z + dz))
        ne = e + de
        if abs(nx - x) + abs(ny - y) + abs(nz - z) + abs(ne - e) < 1e-6:
            continue
        x, y, z, e = nx, ny, nz, ne
        moves_spec.append(([x, y, z, e], spd))

    processed = _run_lookahead_and_verify_moves(th, moves_spec, check_envelope=True)
    assert len(processed) >= 400
    if taper_on:
        tapered_moves = [m for m in processed if m.accel_stages is not None]
        assert len(tapered_moves) >= 10
        for mv in tapered_moves:
            scale = kin.calc_taper_speed_scale(mv.axes_r[0], mv.axes_r[1], mv.axes_r[2])
            for dt_s, v0_s, a_s in mv.accel_stages:
                v_hi_motor = (v0_s + a_s * dt_s) * scale
                if v_hi_motor > v0 + 1e-6:
                    frac = min(1.0, (v_hi_motor - v0) / (v1 - v0))
                    a_env = mv.accel * (1.0 - (1.0 - rho) * frac)
                    assert a_s <= a_env + 1e-2


def test_fuzz_adaptive_arc_tolerance_sagitta_and_conservation():
    """120 randomized G2/G3 arcs satisfy endpoint exactness, sagitta tolerance, and E conservation."""
    rng = random.Random(20261205)

    class _ArcGCodeCmd:
        def __init__(self, params):
            self._params = dict(params)

        def get_float(self, name, default=None):
            return self._params.get(name, default)

    class _ArcGCode:
        def create_gcode_command(self, cmd, cmdline, params):
            return _ArcGCodeCmd(params)

    class _ArcGCodeMove:
        def __init__(self):
            self.emitted = []

        def cmd_G1(self, gcmd):
            self.emitted.append(gcmd._params)

    for _ in range(120):
        tol = rng.uniform(0.002, 0.080)
        min_seg = rng.uniform(0.05, 0.25)
        arc = object.__new__(gcode_arcs.ArcSupport)
        arc.mm_per_arc_segment = 1.0
        arc.arc_tolerance = tol
        arc.min_segment_length = min_seg
        arc.plane = gcode_arcs.ARC_PLANE_X_Y
        arc.gcode = _ArcGCode()
        arc.gcode_move = _ArcGCodeMove()

        radius = rng.uniform(0.6, 120.0)
        cx = rng.uniform(80.0, 200.0)
        cy = rng.uniform(80.0, 200.0)
        th0 = rng.uniform(-math.pi, math.pi)
        cw = rng.choice([True, False])
        sweep = rng.uniform(math.radians(2.0), 1.9 * math.pi)
        th1 = th0 - sweep if cw else th0 + sweep

        x0 = cx + radius * math.cos(th0)
        y0 = cy + radius * math.sin(th0)
        x1 = cx + radius * math.cos(th1)
        y1 = cy + radius * math.sin(th1)
        z0 = rng.uniform(0.2, 50.0)
        z1 = z0 + rng.uniform(-2.0, 2.0)
        e_total = rng.uniform(0.1, 8.0)

        as_offset = [cx - x0, cy - y0, 0.0]
        cur_pos = [x0, y0, z0, 10.0]
        target_pos = [x1, y1, z1]
        gcmd = _ArcGCodeCmd({"E": 10.0 + e_total, "F": 18000.0})

        arc.planArc(cur_pos, target_pos, as_offset, cw, gcmd, True, 0, 1, 2)
        emitted = arc.gcode_move.emitted
        assert len(emitted) >= 1

        # Exact terminal endpoint & E conservation
        end_pt = emitted[-1]
        assert math.hypot(end_pt["X"] - x1, end_pt["Y"] - y1) < 1e-6
        assert abs(end_pt["Z"] - z1) < 1e-6
        assert abs(end_pt["E"] - (10.0 + e_total)) < 1e-6

        # Every intermediate vertex lies on the exact circle, and chord sagitta obeys tol
        prev_x, prev_y = x0, y0
        for pt in emitted:
            r_pt = math.hypot(pt["X"] - cx, pt["Y"] - cy)
            assert abs(r_pt - radius) < 1e-5
            chord = math.hypot(pt["X"] - prev_x, pt["Y"] - prev_y)
            if chord > min_seg * 1.05 and chord < 2.0 * radius:
                sagitta = radius - math.sqrt(max(0.0, radius * radius - 0.25 * chord * chord))
                assert sagitta <= tol + 1e-6, (
                    f"Sagitta {sagitta:.6f} > tol {tol:.6f} (R={radius:.2f}, chord={chord:.4f})"
                )
            prev_x, prev_y = pt["X"], pt["Y"]


# ---------------------------------------------------------------------------
# Fuzz 3: Real C-Compiled kin_shaper.c Overlapping C^2 Crossfade Schedule Fuzz
# ---------------------------------------------------------------------------

_C_FUZZ_HARNESS = r"""
#include <stddef.h>
#include "itersolve.h"
#include "trapq.h"

struct stepper_kinematics *cartesian_stepper_alloc(char axis);
struct stepper_kinematics *input_shaper_alloc(void);
int input_shaper_set_sk(struct stepper_kinematics *sk,
                        struct stepper_kinematics *orig_sk);
int input_shaper_set_shaper_params(struct stepper_kinematics *sk, char axis,
                                   int n, double a[], double t[]);
int input_shaper_set_smoother_params(struct stepper_kinematics *sk, char axis,
                                     int n, double a[], double t_sm);
int input_shaper_set_stretch_params(struct stepper_kinematics *sk, char axis,
                                    int n, double a[], double t_sm);
void input_shaper_set_min_scan_window(struct stepper_kinematics *sk,
                                      double min_pre, double min_post);
int input_shaper_schedule_shaper_params(struct stepper_kinematics *sk,
                                        char axis, double print_time,
                                        double blend_time,
                                        int n, double a[], double t[]);
int input_shaper_schedule_smoother_params(struct stepper_kinematics *sk,
                                          char axis, double print_time,
                                          double blend_time,
                                          int n, double a[], double t_sm);
int input_shaper_schedule_stretch_params(struct stepper_kinematics *sk,
                                         char axis, int n, double a[],
                                         double t_sm);

void fuzz_set_last_flush_time(struct stepper_kinematics *sk, double t) {
    sk->last_flush_time = t;
}

struct stepcompress;
int stepcompress_append(struct stepcompress *sc, int sdir, double print_time,
                        double step_time) { return 0; }
int stepcompress_commit(struct stepcompress *sc) { return 0; }
int stepcompress_get_step_dir(struct stepcompress *sc) { return 0; }
"""


@pytest.fixture(scope="module")
def c_shaper_fuzz_lib():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        harness_c = tmp_p / "fuzz_harness.c"
        harness_c.write_text(_C_FUZZ_HARNESS)
        so_path = tmp_p / "fuzz_kin_shaper.so"
        cmd = [
            "cc",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-attributes",
            "-Wno-sign-compare",
            "-Wno-unused-parameter",
            f"-I{CHELPER}",
            str(CHELPER / "kin_shaper.c"),
            str(CHELPER / "integrate.c"),
            str(CHELPER / "trapq.c"),
            str(CHELPER / "itersolve.c"),
            str(CHELPER / "kin_cartesian.c"),
            str(CHELPER / "kin_corexy.c"),
            str(harness_c),
            "-lm",
            "-o",
            str(so_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"C compile failed:\n{proc.stderr}"
        lib = ctypes.CDLL(str(so_path))

        vp = ctypes.c_void_p
        dbl = ctypes.c_double
        dp = ctypes.POINTER(ctypes.c_double)

        lib.trapq_alloc.restype = vp
        lib.trapq_free.argtypes = [vp]
        lib.trapq_append.argtypes = [
            vp, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl
        ]
        lib.cartesian_stepper_alloc.argtypes = [ctypes.c_char]
        lib.cartesian_stepper_alloc.restype = vp
        lib.input_shaper_alloc.restype = vp
        lib.input_shaper_set_sk.argtypes = [vp, vp]
        lib.input_shaper_set_sk.restype = ctypes.c_int
        lib.input_shaper_set_min_scan_window.argtypes = [vp, dbl, dbl]
        lib.input_shaper_set_smoother_params.argtypes = [vp, ctypes.c_char, ctypes.c_int, dp, dbl]
        lib.input_shaper_set_smoother_params.restype = ctypes.c_int
        lib.input_shaper_schedule_shaper_params.argtypes = [
            vp, ctypes.c_char, dbl, dbl, ctypes.c_int, dp, dp
        ]
        lib.input_shaper_schedule_shaper_params.restype = ctypes.c_int
        lib.input_shaper_schedule_smoother_params.argtypes = [
            vp, ctypes.c_char, dbl, dbl, ctypes.c_int, dp, dbl
        ]
        lib.input_shaper_schedule_smoother_params.restype = ctypes.c_int
        lib.input_shaper_schedule_stretch_params.argtypes = [
            vp, ctypes.c_char, ctypes.c_int, dp, dbl
        ]
        lib.input_shaper_schedule_stretch_params.restype = ctypes.c_int
        lib.itersolve_set_trapq.argtypes = [vp, vp]
        lib.itersolve_calc_position_from_coord.argtypes = [vp, dbl, dbl, dbl]
        lib.itersolve_calc_position_from_coord.restype = dbl
        lib.itersolve_sample_positions.argtypes = [vp, dbl, dbl, ctypes.c_int, dp]
        lib.itersolve_sample_positions.restype = ctypes.c_int
        lib.fuzz_set_last_flush_time.argtypes = [vp, dbl]
        yield lib


def test_fuzz_c_shaper_overlapping_schedules_c2_continuity_and_guards(c_shaper_fuzz_lib):
    """Fuzz 40 overlapping C^2 shaper/smoother transitions, pruning, queue-full, and scan-window guards."""
    lib = c_shaper_fuzz_lib
    rng = random.Random(20261206)

    tq = lib.trapq_alloc()
    try:
        # Build a rich 4.0 s alternating accel/cruise/decel trajectory + trailing rest sentinel
        t_cur = 0.0
        pos_x = 0.0
        # Initial rest
        lib.trapq_append(tq, 0.0, 0.0, 0.2, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        t_cur = 0.2
        for seg in range(18):
            direction = 1.0 if seg % 2 == 0 else -1.0
            a = 20000.0
            v = 200.0
            ta = v / a
            tc = 0.16
            td = ta
            lib.trapq_append(
                tq, t_cur, ta, tc, td, pos_x, 0.0, 0.0, direction, 0.0, 0.0, 0.0, v, a
            )
            pos_x += direction * (v * ta + v * tc)
            t_cur += ta + tc + td
        # Trailing rest
        lib.trapq_append(tq, t_cur, 0.0, 0.5, 0.0, pos_x, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        sk_orig = lib.cartesian_stepper_alloc(b"x")
        sk = lib.input_shaper_alloc()
        assert lib.input_shaper_set_sk(sk, sk_orig) == 0
        lib.itersolve_set_trapq(sk, tq)

        # Reserve generous window covering 70..160 Hz smoothers & shapers
        lib.input_shaper_set_min_scan_window(sk, 0.030, 0.030)

        # Initial shaper: smooth_mzv @ 110 Hz
        c0, t_sm0 = shaper_defs.get_mzv_smoother(110.0, 0.1, normalize_coeffs=False)
        arr0 = (ctypes.c_double * len(c0))(*c0)
        assert lib.input_shaper_set_smoother_params(sk, b"x", len(c0), arr0, t_sm0) == 0

        # Guard check 1: overly wide shaper (10 Hz -> ~48 ms half-width > 30 ms window) MUST fail with -2
        c_wide, t_wide = shaper_defs.get_mzv_smoother(10.0, 0.1, normalize_coeffs=False)
        arr_wide = (ctypes.c_double * len(c_wide))(*c_wide)
        assert lib.input_shaper_schedule_smoother_params(
            sk, b"x", 0.30, 0.025, len(c_wide), arr_wide, t_wide
        ) == -2

        # Schedule 40 randomized overlapping transitions while advancing last_flush_time
        # (proves causal clamping + pruning allows >16 total transitions smoothly!)
        t_req = 0.25
        for k in range(40):
            # Advance flush clock periodically so completed transitions prune cleanly
            flush_t = max(0.0, t_req - 0.12)
            lib.fuzz_set_last_flush_time(sk, flush_t)

            blend = rng.uniform(0.008, 0.045)
            freq = rng.uniform(85.0, 155.0)
            kind = rng.choice(["smooth_mzv", "smooth_flatness", "smooth_zv", "mzv", "zv"])

            if kind in ("mzv", "zv"):
                fn = shaper_defs.get_mzv_shaper if kind == "mzv" else shaper_defs.get_zv_shaper
                A, T = fn(freq, 0.1)
                a_c = (ctypes.c_double * len(A))(*A)
                t_c = (ctypes.c_double * len(T))(*T)
                rc = lib.input_shaper_schedule_shaper_params(
                    sk, b"x", t_req, blend, len(A), a_c, t_c
                )
            else:
                if kind == "smooth_mzv":
                    C, t_sm = shaper_defs.get_mzv_smoother(freq, 0.1, normalize_coeffs=False)
                elif kind == "smooth_zv":
                    C, t_sm = shaper_defs.get_zv_smoother(freq, 0.1, normalize_coeffs=False)
                else:
                    C, t_sm = shaper_defs.get_flatness_smoother(freq, 0.1, normalize_coeffs=False)
                c_c = (ctypes.c_double * len(C))(*C)
                rc = lib.input_shaper_schedule_smoother_params(
                    sk, b"x", t_req, blend, len(C), c_c, t_sm
                )
                if rc == 0 and kind == "smooth_flatness":
                    cs, ts = shaper_defs.get_flatness_stretch_kernel(
                        freq, normalize_coeffs=False
                    )
                    cs_c = (ctypes.c_double * len(cs))(*cs)
                    assert lib.input_shaper_schedule_stretch_params(
                        sk, b"x", len(cs), cs_c, ts
                    ) == 0

            assert rc == 0, f"Transition {k} ({kind} @ {freq:.1f}Hz) unexpectedly returned {rc}"
            # Deliberately request next transition faster than blend_time half the time!
            t_req += rng.uniform(0.005, 0.065)

        # Sample densely across the entire trajectory and verify strict continuity (no jumps/NaNs)
        dt = 0.0005
        n_samples = int((t_cur - 0.05) / dt)
        out = (ctypes.c_double * n_samples)()
        assert lib.itersolve_sample_positions(sk, 0.05, dt, n_samples, out) == n_samples
        pos = np.ctypeslib.as_array(out)
        assert np.all(np.isfinite(pos))

        vel = np.diff(pos) / dt
        acc = np.diff(vel) / dt
        # Position step per 0.5 ms cannot jump wildly; velocity must stay physically bounded
        assert float(np.max(np.abs(vel))) < 450.0, f"Velocity spike detected: {np.max(np.abs(vel))}"
        # Acceleration must stay smooth and bounded (no C0/C1 discontinuity spikes)
        assert float(np.max(np.abs(acc))) < 120_000.0, f"Accel spike detected: {np.max(np.abs(acc))}"

        # Guard check 2: queue-full overflow (>SHAPER_SCHED_MAX=32 unpruned transitions) MUST fail with -2
        lib.fuzz_set_last_flush_time(sk, 0.0)
        c_ok, t_ok = shaper_defs.get_mzv_smoother(120.0, 0.1, normalize_coeffs=False)
        arr_ok = (ctypes.c_double * len(c_ok))(*c_ok)
        got_full = False
        for k in range(40):
            rc = lib.input_shaper_schedule_smoother_params(
                sk, b"x", 10.0 + k * 0.05, 0.02, len(c_ok), arr_ok, t_ok
            )
            if rc == -2:
                got_full = True
                break
        assert got_full, "Expected SHAPER_SCHED_MAX queue-full guard to return -2"
    finally:
        lib.trapq_free(tq)
