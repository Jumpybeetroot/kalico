"""Synthetic-plant unit tests for Track 3: Guided AWD Commissioning Suite.

Covers:
  - ``klippy/extras/awd_commission.py`` (`[awd_commission]` extra + fitters)
  - ``scripts/awd_commission_fit.py`` (offline CLI + 5-min verification coupon)
"""

from __future__ import annotations

import configparser
import csv
import importlib.util
import json
import math
import pathlib
import random
import re

import pytest


REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"
SCRIPTS = REPO / "scripts"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


comm = _load("awd_commission_under_test", EXTRAS / "awd_commission.py")
iqlog = _load("tmc4671_iq_logger_ref", EXTRAS / "tmc4671_iq_logger.py")
fft = _load("tmc4671_ff_table_ref", EXTRAS / "tmc4671_ff_table.py")
biquad = _load("tmc4671_biquad_ref", EXTRAS / "tmc4671_biquad.py")
cli = _load("awd_commission_fit_cli", SCRIPTS / "awd_commission_fit.py")


# ---------------------------------------------------------------------------
# Test Doubles for Kalico Host Runtime
# ---------------------------------------------------------------------------

class FakeGcmdError(Exception):
    pass


class FakeGcmd:
    error = FakeGcmdError

    def __init__(self, params=None):
        self.params = dict(params or {})
        self.msgs = []

    def get(self, key, default=None):
        return self.params.get(key, default)

    def get_int(self, key, default=None, minval=None, maxval=None):
        v = self.params.get(key, default)
        if v is None:
            return None
        iv = int(v)
        if minval is not None and iv < minval:
            raise self.error(f"{key} below minval {minval}")
        if maxval is not None and iv > maxval:
            raise self.error(f"{key} above maxval {maxval}")
        return iv

    def get_float(self, key, default=None, above=None, minval=None, maxval=None):
        v = self.params.get(key, default)
        if v is None:
            return None
        fv = float(v)
        if above is not None and fv <= above:
            raise self.error(f"{key} must be above {above}")
        if minval is not None and fv < minval:
            raise self.error(f"{key} below minval {minval}")
        if maxval is not None and fv > maxval:
            raise self.error(f"{key} above maxval {maxval}")
        return fv

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeGcode:
    def __init__(self):
        self.handlers = {}
        self.descs = {}

    def register_command(self, name, func, desc=None):
        self.handlers[name] = func
        self.descs[name] = desc


class FakeReactor:
    def __init__(self, now=100.0):
        self.now = now

    def monotonic(self):
        return self.now


class FakeMcu:
    def __init__(self, cpu_hz=550000000.0):
        self._hz = float(cpu_hz)

    def seconds_to_clock(self, secs):
        return int(round(secs * self._hz))


class FakeSpi:
    def __init__(self, mcu):
        self._mcu = mcu

    def get_mcu(self):
        return self._mcu


class FakeTmcSpi:
    def __init__(self, mcu):
        self.spi = FakeSpi(mcu)


class FakeFields:
    def __init__(self, registers):
        self.registers = dict(registers)


class FakeMcuTmc:
    def __init__(self, regs, configured_regs=None, mcu=None):
        self._regs = dict(regs)
        self._fields = FakeFields(configured_regs if configured_regs is not None else regs)
        self.tmc_spi = FakeTmcSpi(mcu or FakeMcu())

    def get_register(self, name):
        if name not in self._regs:
            raise KeyError(name)
        return self._regs[name]

    def get_fields(self):
        return self._fields


class FakeTmcDriver:
    def __init__(
        self,
        *,
        si_type=0x34363731,
        mtnpp=0x00020032,
        configured_mtnpp=0x00020032,
        mode_motion=3,
        torque_limit_lsb=1965,  # ~2500 mA @ 1.272 mA/LSB
        pos_i=0,
        vel_i=0,
        pwm_freq_target=25000.0,
        run_current=2.5,
        mcu=None,
    ):
        regs = {
            "CHIPINFO_SI_TYPE": si_type,
            "MOTOR_TYPE_N_POLE_PAIRS": mtnpp,
            "MODE_RAMP_MODE_MOTION": mode_motion,
            "PID_POSITION_ACTUAL": 12345,
            "PID_TORQUE_FLUX_LIMITS": torque_limit_lsb,
            "PID_POSITION_I": pos_i,
            "PID_VELOCITY_I": vel_i,
        }
        cfg_regs = dict(regs)
        cfg_regs["MOTOR_TYPE_N_POLE_PAIRS"] = configured_mtnpp
        self.mcu_tmc = FakeMcuTmc(regs, configured_regs=cfg_regs, mcu=mcu)
        self.pwm_freq_target = pwm_freq_target
        self.run_current = run_current


class FakeCmdSyncStatus:
    def __init__(self, payload):
        self.payload = dict(payload)

    def send(self, args):
        return dict(self.payload)


class FakeSyncObject:
    def __init__(
        self,
        name="awd_a_loop",
        leader_name="stepper_x",
        follower_name="stepper_x1",
        leader=None,
        follower=None,
        sync_rate=1000,
        trajectory_rate=500,
        max_isr_cycles=39600,  # 72 us @ 550 MHz -> 7.2% of 1000 us
        overrun_count=0,
        paused_count=0,
        trim_counts=15,
        max_trim_counts=492,
        burst_ma=3500.0,
        flux_fw_ma=0.0,
    ):
        self.name = name
        self.leader_name = leader_name
        self.follower_name = follower_name
        self.leader = leader or FakeTmcDriver()
        self.follower = follower or FakeTmcDriver()
        self.sync_mode_name = "position_equalizer"
        self.sync_rate = sync_rate
        self.trajectory_rate = trajectory_rate
        self.equalizer_current_scale_ma_lsb = 1.272
        self.motor_burst_current_ma = burst_ma
        self.ff_field_weakening_max_ma = flux_fw_ma
        self.max_trim_counts = max_trim_counts
        self.sync_oid = 1
        self._is_sync_active = True
        self.cmd_sync_status = FakeCmdSyncStatus(
            {
                "cycle_count": 50000,
                "overrun_count": overrun_count,
                "paused_count": paused_count,
                "eq_frozen_count": 120,
                "last_leader_value": 0,
                "last_follower_value": 0,
                "trim_counts": trim_counts,
                "max_isr_cycles": max_isr_cycles,
                "last_isr_cycles": int(0.8 * max_isr_cycles),
                "last_vel_ff": 0,
                "last_torque_ff": 0,
            }
        )


class FakeToolhead:
    def __init__(self, pos=(150.0, 150.0, 10.0, 0.0), on_move=None):
        self.pos = list(pos)
        self.moves = []
        self._on_move = on_move

    def get_position(self):
        return list(self.pos)

    def get_status(self, eventtime):
        return {
            "axis_minimum": (0.0, 0.0, 0.0, 0.0),
            "axis_maximum": (300.0, 300.0, 300.0, 0.0),
            "max_velocity": 600.0,
            "max_accel": 20000.0,
        }

    def move(self, target, speed):
        prev = list(self.pos)
        self.pos = list(target)
        self.moves.append((prev, list(target), float(speed)))
        if self._on_move is not None:
            self._on_move(prev, list(target), float(speed))

    def dwell(self, dt):
        pass

    def wait_moves(self):
        pass


class FakeIqLogger:
    def __init__(self, samples=None):
        self._buffer = list(samples or [])
        self.sample_rate_hz = 200.0
        self.started = False

    def start(self, rate_hz=None, clear=False):
        self.started = True
        if clear:
            self._buffer.clear()
        return True

    def stop(self, csv_path=None, save=False):
        self.started = False
        return None, 0


class FakePrinter:
    def __init__(self, objects=None):
        self.gcode = FakeGcode()
        self.reactor = FakeReactor()
        self.objects = {"gcode": self.gcode}
        if objects:
            self.objects.update(objects)
        self.events = {}

    def get_reactor(self):
        return self.reactor

    def lookup_object(self, name, default="_MISSING_"):
        if name in self.objects:
            return self.objects[name]
        if default != "_MISSING_":
            return default
        raise KeyError(name)

    def lookup_objects(self, prefix):
        return [
            (k, v)
            for k, v in self.objects.items()
            if k == prefix or k.startswith(prefix + " ")
        ]

    def register_event_handler(self, name, cb):
        self.events.setdefault(name, []).append(cb)

    def send_event(self, name):
        for cb in self.events.get(name, []):
            cb()


class FakeConfig:
    def __init__(self, printer, values=None):
        self._printer = printer
        self._values = dict(values or {})

    def get_printer(self):
        return self._printer

    def get(self, key, default=None):
        return self._values.get(key, default)

    def getfloat(self, key, default=None, above=None, minval=None, maxval=None):
        v = self._values.get(key, default)
        return None if v is None else float(v)

    def getint(self, key, default=None, minval=None, maxval=None):
        v = self._values.get(key, default)
        return None if v is None else int(v)


# ---------------------------------------------------------------------------
# Synthetic Plant Generators
# ---------------------------------------------------------------------------

def _generate_synthetic_cogging_sweep(
    *,
    coulomb_n=4.2,
    viscous_n_per_m_s=3.5,
    harmonics_a=((2, 14.0, -6.0), (4, -9.0, 11.0), (50, 38.0, -22.0), (100, 18.0, 12.0), (200, -11.0, 9.5)),
    harmonics_b=((2, -10.0, 8.0), (4, 7.0, -12.0), (50, -32.0, 25.0), (100, 14.0, -16.0), (200, 12.0, 8.0)),
    rotation_distance_mm=40.0,
    kt_nm_per_a=0.1556,
    motors_per_axis=4,
    noise_ma=1.0,
    step_mm=0.04,
    seed=42,
):
    """Simulate slow multi-speed bidirectional X and Y sweeps with exact
    Coulomb + viscous friction and 2f/4f/50f/100f/200f cogging harmonics."""
    rng = random.Random(seed)
    r_m = (rotation_distance_mm * 1e-3) / (2.0 * math.pi)
    ma_per_n_motor = (r_m / kt_nm_per_a * 1000.0) / float(motors_per_axis)
    coul_ma = coulomb_n * ma_per_n_motor
    visc_ma = viscous_n_per_m_s * ma_per_n_motor

    lut_a = fft.CoggingHarmonicLUT(harmonics_a, rotation_distance_mm=rotation_distance_mm)
    lut_b = fft.CoggingHarmonicLUT(harmonics_b, rotation_distance_mm=rotation_distance_mm)

    samples = []
    t = 0.0
    # Two speeds (20 mm/s and 80 mm/s), both + and -, along X and Y (160 mm = 4 revs)
    travel = 160.0
    n_steps = int(round(travel / step_mm))

    segments = [
        ("x", +20.0), ("x", -20.0), ("x", +80.0), ("x", -80.0),
        ("y", +20.0), ("y", -20.0), ("y", +80.0), ("y", -80.0),
    ]
    for axis, vel in segments:
        dt = step_mm / abs(vel)
        t += 0.25  # dwell gap between segments
        for k in range(n_steps):
            s_pos = (40.0 + k * step_mm) if vel > 0 else (200.0 - k * step_mm)
            x = s_pos if axis == "x" else 150.0
            y = 150.0 if axis == "x" else s_pos
            vx = vel if axis == "x" else 0.0
            vy = 0.0 if axis == "x" else vel

            # CoreXY Loop A = x+y, Loop B = x-y
            pa, va = x + y, vx + vy
            pb, vb = x - y, vx - vy

            iq_a = (
                15.0
                + coul_ma * math.tanh(va / 5.0)
                + visc_ma * (va * 1e-3)
                + lut_a(pa)
                + rng.gauss(0.0, noise_ma)
            )
            iq_b = (
                -11.0
                + coul_ma * math.tanh(vb / 5.0)
                + visc_ma * (vb * 1e-3)
                + lut_b(pb)
                + rng.gauss(0.0, noise_ma)
            )
            samples.append(iqlog.IqSample(t, x, y, vx, vy, iq_a, 0.0, iq_a, "awd_a_loop:leader"))
            samples.append(iqlog.IqSample(t, x, y, vx, vy, iq_b, 0.0, iq_b, "awd_b_loop:leader"))
            t += dt

    return samples


def _generate_synthetic_dynamic_plant(
    *,
    true_rotor=12.6,
    true_load_x=4.8,
    true_load_y=16.4,
    true_recoil_gain=0.90,
    true_coul_ma=35.0,
    true_visc_ma=25.0,
    true_bias_ma=-12.0,
    fx_hz=125.0,
    fy_hz=100.0,
    zx=0.05,
    zy=0.05,
    fs_hz=1000.0,
    noise_ma=1.5,
    seed=123,
):
    """Simulate a 1 kHz 2-mass CoreXY dynamic plant excited by crisp X, Y, and
    diagonal acceleration pulses so motor accel and belt reaction are cleanly
    separable."""
    rng = random.Random(seed)
    dt = 1.0 / fs_hz
    load_x = fft.PlannedLoad(fx_hz, zx)
    load_y = fft.PlannedLoad(fy_hz, zy)

    samples = []
    accels_gt = []
    x = 150.0
    y = 150.0
    vx = 0.0
    vy = 0.0
    t = 0.0

    # Sequence of (duration_s, ax_mm_s2, ay_mm_s2)
    profile = [
        (0.025, 18000.0, 0.0),
        (0.030, 0.0, 0.0),
        (0.025, -18000.0, 0.0),
        (0.030, 0.0, 0.0),
        (0.025, 0.0, 15000.0),
        (0.030, 0.0, 0.0),
        (0.025, 0.0, -15000.0),
        (0.030, 0.0, 0.0),
        (0.020, 14000.0, 14000.0),
        (0.025, 0.0, 0.0),
        (0.020, -14000.0, -14000.0),
        (0.025, 0.0, 0.0),
        (0.020, 12000.0, -12000.0),
        (0.020, -12000.0, 12000.0),
        (0.030, 0.0, 0.0),
    ]

    for dur, ax, ay in profile:
        steps = int(round(dur * fs_hz))
        for _ in range(steps):
            t += dt
            load_x.advance(ax, dt, substeps=4)
            load_y.advance(ay, dt, substeps=4)
            al_x = load_x.accel()
            al_y = load_y.accel()

            vx += ax * dt
            vy += ay * dt
            x += vx * dt
            y += vy * dt

            for mid, sx, sy in (("awd_a_loop:leader", 1.0, 1.0), ("awd_b_loop:leader", 1.0, -1.0)):
                a_m = sx * ax + sy * ay
                v_m = sx * vx + sy * vy
                iq = (
                    1e-3 * (
                        true_rotor * a_m
                        + true_recoil_gain * (sx * true_load_x * al_x + sy * true_load_y * al_y)
                    )
                    + true_coul_ma * math.tanh(v_m / 5.0)
                    + true_visc_ma * (v_m * 1e-3)
                    + true_bias_ma
                    + rng.gauss(0.0, noise_ma)
                )
                samples.append(iqlog.IqSample(t, x, y, vx, vy, iq, 0.0, iq, mid))
                accels_gt.append((ax, ay))

    return samples, accels_gt


def _write_two_mode_psd_csv(path, f1, z1, f2=None, z2=0.05, share=0.0, psd_power=1.0):
    """Write a synthetic Klipper resonance PSD CSV using ring_analysis.two_mode_gain."""
    ring = _load("ring_analysis_ref", EXTRAS / "ring_analysis.py")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["freq", "psd_x", "psd_y", "psd_z", "psd_xyz"])
        for i in range(40, 441):
            f = i * 0.5
            if f2 is not None and share != 0.0:
                g = ring.two_mode_gain(f, f1, z1, f2, z2, share)
            else:
                s = complex(0.0, f)
                g = abs(f1 * f1 / (s * s + 2.0 * z1 * f1 * s + f1 * f1))
            p = (f ** psd_power) * (g * g) * 1e4
            w.writerow([f"{f:.2f}", f"{p:.4f}", f"{p:.4f}", "1.0", f"{p:.4f}"])


# ---------------------------------------------------------------------------
# 1. Stage 1 Tests: AWD_COMMISSION_CHECK
# ---------------------------------------------------------------------------

def test_commission_check_pass_dual_ouroboros():
    sync_a = FakeSyncObject("awd_a_loop", "stepper_x", "stepper_x1", max_isr_cycles=39600)
    sync_b = FakeSyncObject("awd_b_loop", "stepper_y", "stepper_y1", max_isr_cycles=45000)
    printer = FakePrinter({
        "tmc4671_sync awd_a_loop": sync_a,
        "tmc4671_sync awd_b_loop": sync_b,
    })
    extra = comm.load_config(FakeConfig(printer))
    printer.send_event("klippy:connect")

    gcmd = FakeGcmd()
    res = extra.cmd_AWD_COMMISSION_CHECK(gcmd)
    assert res["status"] == "PASS"
    assert res["sync_count"] == 2
    assert res["per_sync"]["awd_a_loop"]["isr"]["max_isr_us"] == pytest.approx(72.0, abs=0.5)
    assert res["per_sync"]["awd_a_loop"]["isr"]["utilization"] < 0.10
    assert res["per_sync"]["awd_a_loop"]["burst_headroom"]["vector_peak_ma"] <= 3500.0
    assert "PASS" in gcmd.msgs[-1]


def test_commission_check_detects_chip_reset_and_isr_overrun():
    # Follower reset to power-on default 0x00000001
    reset_follower = FakeTmcDriver(mtnpp=0x00000001, configured_mtnpp=0x00020032)
    sync_bad = FakeSyncObject(
        "awd_a_loop",
        follower=reset_follower,
        overrun_count=3,
        max_isr_cycles=440000,  # 800 us / 1000 us = 80% > 75% FAIL
    )
    res = comm.run_hardware_checks([("awd_a_loop", sync_bad)], chip_check=True)
    assert res["status"] == "FAIL"
    items = {c["item"]: c["status"] for c in res["checklist"]}
    assert items["chip_identity"] == "FAIL"
    assert items["isr_overruns"] == "FAIL"
    assert items["isr_headroom"] == "FAIL"


def test_commission_check_isr_warn_and_chip_skip():
    sync_warn = FakeSyncObject(
        "awd_a_loop",
        max_isr_cycles=330000,  # 600 us / 1000 us = 60% -> WARN
    )
    res = comm.run_hardware_checks([("awd_a_loop", sync_warn)], chip_check=False)
    assert res["status"] == "WARN"
    items = {c["item"]: c["status"] for c in res["checklist"]}
    assert items["chip_identity"] == "WARN"
    assert items["isr_headroom"] == "WARN"


# ---------------------------------------------------------------------------
# 2. Stage 2 Tests: Coulomb + Viscous Friction & CoggingHarmonicLUT
# ---------------------------------------------------------------------------

def test_fit_friction_and_cogging_recovers_all_5_harmonics():
    harm_a = ((2, 14.0, -6.0), (4, -9.0, 11.0), (50, 38.0, -22.0), (100, 18.0, 12.0), (200, -11.0, 9.5))
    harm_b = ((2, -10.0, 8.0), (4, 7.0, -12.0), (50, -32.0, 25.0), (100, 14.0, -16.0), (200, 12.0, 8.0))
    samples = _generate_synthetic_cogging_sweep(
        coulomb_n=4.2,
        viscous_n_per_m_s=3.5,
        harmonics_a=harm_a,
        harmonics_b=harm_b,
        noise_ma=0.8,
        step_mm=0.04,
    )
    res = comm.fit_friction_and_cogging(samples)

    # Coulomb + viscous friction accuracy on both X and Y
    for ax in ("x", "y"):
        assert res["friction"][ax]["coulomb_n"] == pytest.approx(4.2, rel=0.04)
        assert res["friction"][ax]["viscous_n_per_m_s"] == pytest.approx(3.5, rel=0.06)
        assert res["friction"][ax]["multi_speed"] is True
    assert res["friction"]["recommended_rail_friction_ff_n"] == pytest.approx(4.2, rel=0.04)

    # All 5 harmonics (2f, 4f, 50f, 100f, 200f) recovered accurately
    assert res["cogging"]["verdict"] == "GO"
    for mid, truth in (("awd_a_loop:leader", harm_a), ("awd_b_loop:leader", harm_b)):
        pm = res["cogging"]["per_motor"][mid]
        assert pm["verdict"] == "GO"
        for h, c_true, s_true in truth:
            hinfo = pm["harmonics"][f"{h}f"]
            assert hinfo["aliased"] is False
            assert hinfo["significant"] is True
            assert hinfo["cos_ma"] == pytest.approx(c_true, abs=1.5)
            assert hinfo["sin_ma"] == pytest.approx(s_true, abs=1.5)
        # Round-trip config string through tmc4671_ff_table.parse_cogging_harmonics
        parsed = fft.parse_cogging_harmonics(pm["harmonics_config_str"])
        assert [p[0] for p in parsed] == [2, 4, 50, 100, 200]
        # LUT callable evaluates cleanly
        lut = res["cogging"]["luts"][mid]
        assert type(lut).__name__ == "CoggingHarmonicLUT"
        assert lut.active is True
        assert abs(lut(13.7) - sum(
            c * math.cos(2 * math.pi * h * 13.7 / 40.0) + s * math.sin(2 * math.pi * h * 13.7 / 40.0)
            for h, c, s in truth
        )) < 3.5


def test_cogging_nyquist_aliasing_guard():
    # Step = 0.5 mm on 40 mm/rev -> Nyquist = 40f, so 50f/100f/200f must be marked aliased
    samples = _generate_synthetic_cogging_sweep(step_mm=0.50, noise_ma=0.5)
    res = comm.fit_friction_and_cogging(samples)
    pm = res["cogging"]["per_motor"]["awd_a_loop:leader"]
    assert pm["harmonics"]["2f"]["aliased"] is False
    assert pm["harmonics"]["4f"]["aliased"] is False
    assert pm["harmonics"]["50f"]["aliased"] is True
    assert pm["harmonics"]["100f"]["aliased"] is True
    assert pm["harmonics"]["200f"]["aliased"] is True


# ---------------------------------------------------------------------------
# 3. Stage 3a & 3b Tests: RLS Dynamics Fit & 3.5 A Vector Burst Headroom
# ---------------------------------------------------------------------------

def test_fit_dynamics_rls_recovers_rotor_and_belt_recoil_gains():
    samples, accels_gt = _generate_synthetic_dynamic_plant(
        true_rotor=12.6,
        true_load_x=4.8,
        true_load_y=16.4,
        true_recoil_gain=0.90,
        true_coul_ma=35.0,
        true_visc_ma=25.0,
        true_bias_ma=-12.0,
        fx_hz=125.0,
        fy_hz=100.0,
        zx=0.05,
        zy=0.05,
        noise_ma=1.0,
    )
    res = comm.fit_dynamics_rls(
        samples,
        freq_x_hz=125.0,
        freq_y_hz=100.0,
        zeta_x=0.05,
        zeta_y=0.05,
        planned_accels=accels_gt,
    )
    assert res["valid"] is True
    assert res["collinear_split"] is False
    assert res["r2"] > 0.995
    assert res["ff_table_rotor_ma_per_m_s2"] == pytest.approx(12.6, rel=0.03)
    # Effective belt recoil gains (recoil_gain * load_x/y) must match ground truth!
    eff_x = res["ff_table_recoil_gain"] * res["ff_table_load_x_ma_per_m_s2"]
    eff_y = res["ff_table_recoil_gain"] * res["ff_table_load_y_ma_per_m_s2"]
    assert eff_x == pytest.approx(0.90 * 4.8, rel=0.04)
    assert eff_y == pytest.approx(0.90 * 16.4, rel=0.04)
    assert res["coulomb_ma"] == pytest.approx(35.0, abs=3.0)
    assert res["bias_ma"] == pytest.approx(-12.0, abs=2.5)


def test_burst_headroom_enforces_3p5a_vector_invariant():
    # Case 1: Nominal 2.5 A + 0 flux -> <= 1000 mA headroom, vector <= 3500 mA
    h_nom = comm.enforce_burst_headroom(
        burst_current_ma=3500.0,
        run_current_a=2.5,
        flux_offset_ma=0.0,
    )
    assert h_nom["refused"] is False
    assert 980.0 <= h_nom["ff_max_torque_ma"] <= 1000.0
    assert h_nom["vector_peak_ma"] <= 3500.0 + 1e-6

    # Case 2: Field weakening I_d = -800 mA tightens q-axis headroom strictly via vector norm
    h_fw = comm.enforce_burst_headroom(
        burst_current_ma=3500.0,
        run_current_a=2.5,
        flux_offset_ma=800.0,
    )
    assert h_fw["ff_max_torque_ma"] < h_nom["ff_max_torque_ma"] - 50.0
    assert h_fw["vector_peak_ma"] <= 3500.0 + 1e-6

    # Case 3: Attempt to exceed 3500 mA ceiling is hard-clamped to 3500 mA
    h_cap = comm.enforce_burst_headroom(burst_current_ma=6000.0, run_current_a=2.5)
    assert h_cap["burst_current_ma"] == 3500.0
    assert h_cap["vector_peak_ma"] <= 3500.0 + 1e-6

    # Case 4: run_current >= 3.5 A leaves 0 headroom -> refuses torque FF cleanly
    rep = comm.run_commissioning_fit(run_current_a=3.6, burst_current_ma=3500.0)
    assert rep["burst_headroom"]["refused"] is True
    assert rep["status"] == "FAIL"
    assert rep["dynamics_fit"]["ff_table_rotor_ma_per_m_s2"] == 0.0
    assert rep["dynamics_fit"]["ff_table_load_x_ma_per_m_s2"] == 0.0
    assert rep["dynamics_fit"]["ff_table_load_y_ma_per_m_s2"] == 0.0


# ---------------------------------------------------------------------------
# 4. Stage 3c & 3d Tests: 3x3 Map + second_mode_share + Q3.29 BIQUAD_T Notch
# ---------------------------------------------------------------------------

def test_ring_3x3_map_and_second_mode_share_recommendations(tmp_path):
    # 3x3 BELT_STRETCH_CALIBRATE grid:
    #   X: clean single-mode (+/-6.5% shift, low 2nd mode share) -> smooth_flatness + map
    #   Y: strong 2nd mode (toolhead rocking share ~0.45) -> smooth_flatness_zvd
    ring_payload = {
        "x_points": [30, 150, 270],
        "y_points": [30, 150, 270],
        "freq_x": [132.0, 128.0, 132.2, 125.0, 118.0, 125.2, 131.8, 128.1, 132.0],
        "freq_y": [104.0, 106.5, 103.8, 97.5, 95.0, 97.4, 103.9, 106.4, 104.1],
        "zeta_x": 0.043,
        "zeta_y": 0.061,
        "second_mode": {
            "x": {"peak_ratio": 0.02, "f1": 125.0, "zeta1": 0.043, "f2_peak": 195.0, "psd_power": 1.0},
            "y": {"peak_ratio": 0.35, "f1": 100.0, "zeta1": 0.061, "f2_peak": 148.0, "psd_power": 1.0},
        },
    }
    res = comm.analyze_ring_and_resonance_data(ring_payload=ring_payload)
    assert res["belt_frequency_map"] is not None
    assert len(res["belt_frequency_map"]["freq_x"]) == 9
    assert res["x"]["recommended_shaper"] == "smooth_flatness"
    assert res["x"]["use_map"] is True
    assert res["x"]["damping_ratio"] == pytest.approx(0.043, abs=1e-4)

    assert res["y"]["recommended_shaper"] == "smooth_flatness_zvd"
    assert res["y"]["second_mode_share"] >= 0.20
    assert res["y"]["damping_ratio"] == pytest.approx(0.061, abs=1e-4)

    # Also verify resonance PSD CSV parsing with ring_analysis.second_mode_share
    csv_x = tmp_path / "calibration_data_x_center.csv"
    csv_y = tmp_path / "resonances_y_center.csv"
    _write_two_mode_psd_csv(csv_x, f1=126.0, z1=0.045, psd_power=1.0)
    _write_two_mode_psd_csv(csv_y, f1=100.0, z1=0.055, f2=145.0, z2=0.055, share=0.50, psd_power=2.0)

    res_csv = comm.analyze_ring_and_resonance_data(
        resonances_x_paths=[str(csv_x)],
        resonances_y_paths=[str(csv_y)],
    )
    assert res_csv["x"]["f_geo_hz"] == pytest.approx(126.0, abs=1.0)
    assert res_csv["x"]["damping_ratio"] == pytest.approx(0.045, abs=0.01)
    assert res_csv["y"]["f_geo_hz"] == pytest.approx(100.0, abs=1.5)
    assert res_csv["y"]["second_mode_share"] == pytest.approx(0.50, abs=0.10)
    assert res_csv["y"]["recommended_shaper"] == "smooth_flatness_zvd"


def test_biquad_t_notch_5point_q29_validation():
    res = comm.synthesize_validated_biquad_notch(102.0, q=2.0, depth_db=-12.0, fs_pwm=25000.0)
    assert res["validated"] is True
    assert res["target"] == "torque"
    q29 = res["q29"]
    # Re-validate directly through tmc4671_biquad.validate_tmc_biquad_q29
    metrics = biquad.validate_tmc_biquad_q29(
        q29["a1"], q29["a2"], q29["b0"], q29["b1"], q29["b2"]
    )
    assert metrics["r_max"] <= 0.999
    assert metrics["p1_counts"] >= 10000
    assert metrics["dc_err"] <= 0.001
    assert metrics["pole_gain_inf"] <= 10000.0

    # Reject out-of-envelope depth_db / Q / unstable ultra-low freq
    with pytest.raises(ValueError):
        comm.synthesize_validated_biquad_notch(100.0, q=2.0, depth_db=-25.0)
    with pytest.raises(ValueError):
        comm.synthesize_validated_biquad_notch(100.0, q=4.0, depth_db=-12.0)
    with pytest.raises(ValueError):
        comm.synthesize_validated_biquad_notch(10.0, q=2.0, depth_db=-12.0, fs_pwm=25000.0)


# ---------------------------------------------------------------------------
# 5. End-to-End Host Commissioning Workflow & Config Parser Check
# ---------------------------------------------------------------------------

def test_staged_host_commissioning_end_to_end(tmp_path):
    cog_samples = _generate_synthetic_cogging_sweep(noise_ma=0.8)
    dyn_samples, _ = _generate_synthetic_dynamic_plant(noise_ma=1.0)
    cog_csv = tmp_path / "cogging.csv"
    dyn_csv = tmp_path / "dynamics.csv"
    ring_path = tmp_path / "ring_3x3.json"
    out_cfg = tmp_path / "awd_calibrated.cfg"

    iqlog.write_samples_csv(cog_samples, str(cog_csv))
    iqlog.write_samples_csv(dyn_samples, str(dyn_csv))
    ring_path.write_text(json.dumps({
        "x_points": [30, 150, 270],
        "y_points": [30, 150, 270],
        "freq_x": [131.0, 128.0, 131.2, 126.0, 122.0, 126.0, 130.8, 127.9, 131.1],
        "freq_y": [102.0, 104.5, 101.8, 96.5, 98.5, 96.2, 101.9, 104.3, 102.1],
        "zeta_x": 0.046,
        "zeta_y": 0.054,
    }), encoding="utf-8")

    sync_a = FakeSyncObject("awd_a_loop", "stepper_x", "stepper_x1")
    sync_b = FakeSyncObject("awd_b_loop", "stepper_y", "stepper_y1")
    iq_logger = FakeIqLogger(samples=cog_samples)
    toolhead = FakeToolhead()
    printer = FakePrinter({
        "tmc4671_sync awd_a_loop": sync_a,
        "tmc4671_sync awd_b_loop": sync_b,
        "tmc4671_iq_logger": iq_logger,
        "toolhead": toolhead,
    })
    extra = comm.load_config(FakeConfig(printer, {"output_dir": str(tmp_path)}))
    printer.send_event("klippy:connect")

    assert set(printer.gcode.handlers.keys()) >= {
        "AWD_COMMISSION_CHECK",
        "AWD_COMMISSION_COGGING",
        "AWD_COMMISSION_FIT",
        "AWD_COMMISSION_REPORT",
    }

    # Stage 1: CHECK
    g1 = FakeGcmd()
    r1 = extra.cmd_AWD_COMMISSION_CHECK(g1)
    assert r1["status"] == "PASS"

    # Stage 2: COGGING (from live iq_logger buffer)
    g2 = FakeGcmd()
    r2 = extra.cmd_AWD_COMMISSION_COGGING(g2)
    assert r2["cogging"]["verdict"] == "GO"

    # Stage 3: FIT (consumes prior cogging + dynamic IQ CSV + 3x3 ring JSON)
    g3 = FakeGcmd({
        "IQ_CSV": str(dyn_csv),
        "RING_JSON": str(ring_path),
        "OUT_CFG": str(out_cfg),
    })
    r3 = extra.cmd_AWD_COMMISSION_FIT(g3)
    assert r3["status"] in ("PASS", "PASS_WITH_WARNINGS")
    assert out_cfg.exists()

    # Stage 4: REPORT & get_status()
    g4 = FakeGcmd()
    extra.cmd_AWD_COMMISSION_REPORT(g4)
    assert "Dual-Ouroboros AWD Commissioning Report" in g4.msgs[-1]
    assert "Checklist:" in g4.msgs[-1]
    st = extra.get_status()
    assert st["check_status"] == "PASS"
    assert st["cogging_verdict"] == "GO"
    assert st["last_cfg_path"] == str(out_cfg)

    # Validate awd_calibrated.cfg is cleanly parseable Klipper INI with expected keys
    cfg = configparser.ConfigParser(inline_comment_prefixes=("#", ";"))
    cfg.read(str(out_cfg))
    for drv in ("stepper_x", "stepper_x1", "stepper_y", "stepper_y1"):
        sec = f"tmc4671 {drv}"
        assert cfg.has_section(sec)
        assert cfg.get(sec, "biquad_torque_filter") == "notch"
        assert cfg.getboolean(sec, "biquad_strict_validation") is True
    for sname in ("awd_a_loop", "awd_b_loop"):
        sec = f"tmc4671_sync {sname}"
        assert cfg.has_section(sec)
        assert cfg.get(sec, "ff_source") == "host_table"
        assert cfg.getfloat(sec, "motor_burst_current_ma") <= 3500.0
        assert cfg.getfloat(sec, "ff_max_torque_ma") <= 1000.0
        assert cfg.getboolean(sec, "cogging_lut_enable") is True
        parsed_h = fft.parse_cogging_harmonics(cfg.get(sec, "cogging_lut_harmonics"))
        assert len(parsed_h) == 5
    assert cfg.has_section("belt_frequency_map")
    assert cfg.has_section("input_shaper")
    assert cfg.get("input_shaper", "shaper_type_x") == "smooth_flatness"
    assert cfg.get("input_shaper", "shaper_type_y") == "smooth_flatness"


# ---------------------------------------------------------------------------
# 6. Offline CLI & 5-Minute Verification Print Coupon Tests
# ---------------------------------------------------------------------------

def test_offline_cli_fit_and_coupon_generation(tmp_path):
    cog_csv = tmp_path / "cog.csv"
    iq_csv = tmp_path / "dyn.csv"
    ring_json = tmp_path / "ring.json"
    out_cfg = tmp_path / "awd_calibrated.cfg"
    out_json = tmp_path / "report.json"
    coupon_gcode = tmp_path / "verify_coupon.gcode"

    iqlog.write_samples_csv(_generate_synthetic_cogging_sweep(noise_ma=0.8), str(cog_csv))
    dyn_samples, _ = _generate_synthetic_dynamic_plant(noise_ma=1.2)
    iqlog.write_samples_csv(dyn_samples, str(iq_csv))
    ring_json.write_text(json.dumps({
        "x_points": [30, 150, 270],
        "y_points": [30, 150, 270],
        "freq_x": [130, 127, 130, 125, 121, 125, 130, 127, 130],
        "freq_y": [101, 104, 101, 96, 98, 96, 101, 104, 101],
        "zeta_x": 0.048,
        "zeta_y": 0.056,
    }), encoding="utf-8")

    rc = cli.main([
        "--cogging-log", str(cog_csv),
        "--iq-log", str(iq_csv),
        "--ring-json", str(ring_json),
        "--out-cfg", str(out_cfg),
        "--out-json", str(out_json),
        "--coupon", str(coupon_gcode),
        "--strict",
    ])
    assert rc == 0
    assert out_cfg.exists()
    assert out_json.exists()
    assert coupon_gcode.exists()

    report_data = json.loads(out_json.read_text(encoding="utf-8"))
    assert report_data["burst_headroom"]["vector_peak_ma"] <= 3500.0
    assert report_data["biquad_t"]["validated"] is True

    # Validate generated 5-minute verification print coupon G-code geometry
    text = coupon_gcode.read_text(encoding="utf-8")
    assert "G90" in text and "M83" in text
    assert "FEATURE: SHARP_90DEG_CORNER_WALL" in text
    assert "FEATURE: G2_G3_HOLE_R1.5" in text
    assert "FEATURE: G2_G3_HOLE_R2.5" in text
    assert "FEATURE: G2_G3_HOLE_R5.0" in text
    assert "FEATURE: SEAM_BLEND_TOWER" in text
    assert "FEATURE: SEAM_BLEND_WIPE" in text
    assert "FEATURE: OVERHANG_BRIDGE_20MM_SPAN" in text
    assert "M106 S255" in text

    # Parse every G0/G1/G2/G3 move to verify bounds & exact G2/G3 arc radii (1.5, 2.5, 5.0 mm)
    cur_x, cur_y = 0.0, 0.0
    observed_arc_radii = set()
    g2_count = 0
    g3_count = 0
    num_re = re.compile(r"([XYIJE])([-+]?\d+(?:\.\d+)?)")
    for raw_line in text.splitlines():
        code = raw_line.split(";", 1)[0].strip()
        if not code:
            continue
        cmd = code.split()[0]
        if cmd in ("G0", "G1", "G2", "G3"):
            vals = {m.group(1): float(m.group(2)) for m in num_re.finditer(code)}
            nx = vals.get("X", cur_x)
            ny = vals.get("Y", cur_y)
            assert 0.0 <= nx <= 300.0 and 0.0 <= ny <= 300.0
            if cmd in ("G2", "G3"):
                if cmd == "G2":
                    g2_count += 1
                else:
                    g3_count += 1
                i_off = vals["I"]
                j_off = vals["J"]
                xc = cur_x + i_off
                yc = cur_y + j_off
                r_start = math.hypot(cur_x - xc, cur_y - yc)
                r_end = math.hypot(nx - xc, ny - yc)
                assert r_start == pytest.approx(r_end, abs=1e-2)
                observed_arc_radii.add(round(r_start, 2))
            cur_x, cur_y = nx, ny

    assert g2_count > 0 and g3_count > 0
    for target_r in (1.5, 2.5, 5.0):
        assert target_r in observed_arc_radii

    # Verify ~5-minute print time budget
    _, meta = cli.generate_verification_coupon_gcode()
    assert 120.0 <= meta["estimated_time_s"] <= 420.0
    assert meta["hole_radii_mm"] == [1.5, 2.5, 5.0]


def test_commission_cogging_live_sweep_executes_bidirectional_moves():
    cog_samples = _generate_synthetic_cogging_sweep(noise_ma=0.5)
    iq_logger = FakeIqLogger()

    def _on_move(prev, target, speed):
        # Populate logger buffer once during sweep to simulate timer capture
        if not iq_logger._buffer:
            iq_logger._buffer.extend(cog_samples)

    toolhead = FakeToolhead(on_move=_on_move)
    printer = FakePrinter({
        "tmc4671_iq_logger": iq_logger,
        "toolhead": toolhead,
    })
    extra = comm.load_config(FakeConfig(printer))
    gcmd = FakeGcmd({"SWEEP": 1, "TRAVEL": 160.0})
    res = extra.cmd_AWD_COMMISSION_COGGING(gcmd)
    assert res["cogging"]["verdict"] == "GO"
    assert iq_logger.started is False  # cleanly stopped in finally
    assert len(toolhead.moves) >= 12   # 2 speeds x (3 X moves + 3 Y moves)


def test_fit_dynamics_rls_collinear_slow_sampling_split():
    # Low-rate 50 Hz ramp where belt lag is unobservable -> collinear_split=True
    # Total inertial gain on X = 12.0 mA/(m/s^2), on Y = 22.0 mA/(m/s^2)
    samples = []
    accels = []
    dt = 0.02
    t = 0.0
    vx = vy = 0.0
    x = y = 150.0
    for ax, ay in [(10000.0, 0.0)] * 15 + [(-10000.0, 0.0)] * 15 + [(0.0, 10000.0)] * 15 + [(0.0, -10000.0)] * 15:
        t += dt
        vx += ax * dt
        vy += ay * dt
        x += vx * dt
        y += vy * dt
        for mid, sx, sy in (("awd_a_loop:leader", 1.0, 1.0), ("awd_b_loop:leader", 1.0, -1.0)):
            iq = 1e-3 * (12.0 * sx * ax + 22.0 * sy * ay)
            samples.append(iqlog.IqSample(t, x, y, vx, vy, iq, 0.0, iq, mid))
            accels.append((ax, ay))

    res = comm.fit_dynamics_rls(samples, freq_x_hz=125.0, freq_y_hz=100.0, planned_accels=accels)
    assert res["valid"] is True
    assert res["collinear_split"] is True
    tot_x = res["ff_table_rotor_ma_per_m_s2"] + res["ff_table_recoil_gain"] * res["ff_table_load_x_ma_per_m_s2"]
    tot_y = res["ff_table_rotor_ma_per_m_s2"] + res["ff_table_recoil_gain"] * res["ff_table_load_y_ma_per_m_s2"]
    assert tot_x == pytest.approx(12.0, rel=0.05)
    assert tot_y == pytest.approx(22.0, rel=0.05)


def test_belt_ring_test_list_format_ingestion():
    xs = [30.0, 150.0, 270.0]
    ys = [30.0, 150.0, 270.0]
    fx_grid = [131.0, 128.0, 131.0, 125.0, 122.0, 125.0, 131.0, 128.0, 131.0]
    fy_grid = [101.0, 104.0, 101.0, 96.0, 98.0, 96.0, 101.0, 104.0, 101.0]
    pts = []
    for iy, yv in enumerate(ys):
        for ix, xv in enumerate(xs):
            idx = iy * 3 + ix
            pts.append({"axis": "x", "x": xv, "y": yv, "freq": fx_grid[idx], "zeta": 0.044})
            pts.append({"axis": "y", "x": xv, "y": yv, "freq": fy_grid[idx], "zeta": 0.058})
    res = comm.analyze_ring_and_resonance_data(ring_payload=pts)
    assert res["belt_frequency_map"] is not None
    assert res["x"]["recommended_shaper"] == "smooth_flatness"
    assert res["x"]["use_map"] is True
    assert res["y"]["recommended_shaper"] == "smooth_flatness"
    assert res["y"]["damping_ratio"] == pytest.approx(0.058, abs=1e-4)


def test_commission_fit_handles_invalid_biquad_gracefully():
    rep = comm.run_commissioning_fit(notch_freq_hz=8.0, notch_q=2.0, notch_depth_db=-12.0)
    assert rep["biquad_t"]["validated"] is False
    assert rep["status"] == "FAIL"
    cfg_txt = comm.render_calibrated_cfg(rep)
    assert "biquad_torque_filter: lpf" in cfg_txt
    assert "biquad_torque_frequency: 1200" in cfg_txt

