"""Tests for ``klippy/extras/tmc4671_iq_logger.py`` (Phase 5A)."""

import importlib.util
import json
import math
import pathlib
import random

import pytest

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


iqlog = _load("tmc4671_iq_logger_under_test", EXTRAS / "tmc4671_iq_logger.py")


# ----------------------------------------------------------------------
# Test doubles for Kalico runtime wiring
# ----------------------------------------------------------------------


class FakeGcmd:
    def __init__(self, params=None):
        self.params = params or {}
        self.msgs = []

    def get(self, key, default=None):
        return self.params.get(key, default)

    def get_int(self, key, default=None, minval=None, maxval=None):
        v = self.params.get(key, default)
        return None if v is None else int(v)

    def get_float(self, key, default=None, minval=None, maxval=None):
        v = self.params.get(key, default)
        return None if v is None else float(v)

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeGcode:
    def __init__(self):
        self.handlers = {}
        self.help = {}

    def register_command(self, name, func, desc=None):
        if func is None:
            return self.handlers.pop(name, None)
        self.handlers[name] = func
        if desc is not None:
            self.help[name] = desc
        return None


class FakeReactor:
    NEVER = 1e18

    def __init__(self, now=10.0):
        self.now = now
        self.timers = []

    def monotonic(self):
        return self.now

    def register_timer(self, cb, waketime):
        token = {"cb": cb, "waketime": waketime, "active": True}
        self.timers.append(token)
        return token

    def unregister_timer(self, token):
        token["active"] = False

    def step_timer(self, dt):
        self.now += dt
        for tok in list(self.timers):
            if tok["active"]:
                nxt = tok["cb"](self.now)
                tok["waketime"] = nxt
                if nxt >= self.NEVER:
                    tok["active"] = False


class FakeToolhead:
    def __init__(self, pos=(0.0, 0.0, 0.0, 0.0)):
        self.pos = list(pos)

    def get_position(self):
        return list(self.pos)


def _pack_torque_reg(torque_lsb):
    """Pack signed 16-bit torque LSB into TMC4671 upper halfword."""
    return ((int(torque_lsb) & 0xFFFF) << 16) | 0x0000


class FakeCmdSyncStatus:
    """Mimics tmc4671_sync.cmd_sync_status (pure read-only query)."""

    def __init__(self, response):
        self.response = response
        self.calls = []

    def send(self, args):
        self.calls.append(tuple(args))
        return dict(self.response)


class FakeTmc4671SyncMcuQuery:
    """Mimics real [tmc4671_sync] exposing cmd_sync_status (no get_status)."""

    def __init__(self, oid=7, scale=1.272):
        self.sync_oid = oid
        self.equalizer_current_scale_ma_lsb = scale
        self.cmd_sync_status = FakeCmdSyncStatus(
            {
                "last_leader_value": _pack_torque_reg(100),  # 127.2 mA
                "last_follower_value": _pack_torque_reg(80),  # 101.76 mA
                "last_torque_ff": 70,  # 89.04 mA
            }
        )


class FakeTmc4671SyncStatusApi:
    """Mimics a [tmc4671_sync] exposing get_status(eventtime)."""

    def __init__(self, leader_ma=120.0, follower_ma=118.0, ff_ma=100.0):
        self.leader_ma = leader_ma
        self.follower_ma = follower_ma
        self.ff_ma = ff_ma

    def get_status(self, eventtime=None):
        return {
            "leader_iq_ma": self.leader_ma,
            "follower_iq_ma": self.follower_ma,
            "iq_ff_ma": self.ff_ma,
        }


class FakePrinter:
    def __init__(self, sync_objs=None, now=10.0):
        self.reactor = FakeReactor(now=now)
        self.gcode = FakeGcode()
        self.toolhead = FakeToolhead()
        self.events = {}
        self._objects = {
            "gcode": self.gcode,
            "toolhead": self.toolhead,
        }
        if sync_objs:
            self._objects.update(sync_objs)

    def get_reactor(self):
        return self.reactor

    def lookup_object(self, name, default=None):
        return self._objects.get(name, default)

    def lookup_objects(self, module=None):
        if module is None:
            return list(self._objects.items())
        prefix = module + " "
        return [
            (k, v)
            for k, v in self._objects.items()
            if k == module or k.startswith(prefix)
        ]

    def register_event_handler(self, event, cb):
        self.events.setdefault(event, []).append(cb)

    def connect(self):
        for cb in self.events.get("klippy:connect", []):
            cb()

    def disconnect(self):
        for cb in self.events.get("klippy:disconnect", []):
            cb()


class FakeConfig:
    def __init__(self, printer, vals=None):
        self._printer = printer
        self._vals = vals or {}

    def get_printer(self):
        return self._printer

    def get(self, key, default=None):
        return self._vals.get(key, default)

    def getint(self, key, default=None, minval=None, maxval=None):
        return int(self._vals.get(key, default))

    def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
        return float(self._vals.get(key, default))

    def getboolean(self, key, default=None):
        return bool(self._vals.get(key, default))


def _make_logger(vals=None, sync_objs=None, now=10.0):
    printer = FakePrinter(sync_objs=sync_objs, now=now)
    cfg = FakeConfig(printer, vals)
    mod = iqlog.load_config(cfg)
    printer.connect()
    return printer, mod


# ----------------------------------------------------------------------
# 1. Synthetic Recovery of Known 2.0 N Rail Friction
# ----------------------------------------------------------------------


def test_rail_friction_recovers_known_2_0_n_with_bias_and_transients():
    """Recover exact 2.0 N Coulomb rail friction across +/- cruise moves
    even with DC bias, CoreXY opposite-sign motors, noise, and accel spikes.
    """
    rng = random.Random(42)
    rot_mm = 40.0
    kt = 0.1556
    n_motors = 4
    true_fric_n = 2.0
    r_m = iqlog.pulley_radius_m(rot_mm)
    # Per-motor friction current in mA for 2.0 N shared across 4 AWD motors
    true_iq_fric_ma = (true_fric_n / n_motors) * r_m / kt * 1000.0  # ~20.46 mA

    samples = []
    motors = [
        ("a:leader", +1.0, +4.5),   # +sign on Y, +4.5 mA DC bias
        ("a:follower", +1.0, -3.0),
        ("b:leader", -1.0, +2.0),   # CoreXY belt B has opposite sign on Y
        ("b:follower", -1.0, -5.0),
    ]

    t = 0.0
    dt = 0.01
    # +Y steady cruise (200 mm/s) for 80 samples, then -Y cruise for 80 samples
    for direction in (+1.0, -1.0):
        vy = 200.0 * direction
        for step in range(80):
            t += dt
            y = 50.0 + direction * step * 2.0
            for mid, m_sign, dc_bias in motors:
                iq_ff = 150.0 * direction * m_sign
                noise = rng.gauss(0.0, 2.0)
                iq_resid = dc_bias + m_sign * direction * true_iq_fric_ma + noise
                samples.append(
                    iqlog.IqSample(
                        t=t,
                        x=150.0,
                        y=y,
                        vx=0.0,
                        vy=vy,
                        iq_meas_ma=iq_ff + iq_resid,
                        iq_ff_ma=iq_ff,
                        iq_resid_ma=iq_resid,
                        motor_id=mid,
                    )
                )

    # Inject high-acceleration transient spikes that MUST be rejected
    for k in range(10):
        t += dt
        vy = 20.0 + k * 40.0  # 4000 mm/s^2 accel >> 500 mm/s^2 threshold
        for mid, _, _ in motors:
            samples.append(
                iqlog.IqSample(
                    t=t,
                    x=150.0,
                    y=150.0,
                    vx=0.0,
                    vy=vy,
                    iq_meas_ma=900.0,
                    iq_ff_ma=200.0,
                    iq_resid_ma=700.0,
                    motor_id=mid,
                )
            )

    res = iqlog.fit_rail_friction(
        samples,
        rotation_distance=rot_mm,
        kt_nm_per_a=kt,
        motors_per_axis=n_motors,
    )
    assert res["x"]["f_fric_n"] is None
    assert res["y"]["bidirectional"] is True
    assert res["y"]["f_fric_n"] == pytest.approx(2.0, abs=0.08)
    assert res["y"]["recommended_rail_friction_ff_n"] == pytest.approx(
        2.0, abs=0.08
    )
    # High-accel transient spikes and reversal boundary points are excluded
    assert 4 * 150 <= res["y"]["sample_count"] <= 4 * 160


# ----------------------------------------------------------------------
# 2. Spatial Rail-Wear / Drag Hotspot Detection
# ----------------------------------------------------------------------


def test_spatial_drag_map_detects_high_drag_hotspot():
    rng = random.Random(7)
    samples = []
    t = 0.0
    # Populate 6x6 grid of 25mm cells (0..150 mm) with ~20 mA baseline drag
    for ix in range(6):
        for iy in range(6):
            cx = (ix + 0.5) * 25.0
            cy = (iy + 0.5) * 25.0
            is_hotspot = (ix == 4 and iy == 2)  # center (112.5, 62.5) mm
            for _ in range(12):
                t += 0.01
                base = 78.0 if is_hotspot else 20.0
                resid = base + rng.gauss(0.0, 2.0)
                samples.append(
                    iqlog.IqSample(
                        t=t,
                        x=cx + rng.uniform(-5.0, 5.0),
                        y=cy + rng.uniform(-5.0, 5.0),
                        vx=150.0,
                        vy=0.0,
                        iq_meas_ma=100.0 + resid,
                        iq_ff_ma=100.0,
                        iq_resid_ma=resid,
                        motor_id="a:leader",
                    )
                )

    drag = iqlog.compute_spatial_drag_map(samples, cell_size_mm=25.0)
    assert drag["total_cells"] == 36
    assert drag["baseline_median_ma"] == pytest.approx(20.0, abs=2.0)
    assert len(drag["hotspots"]) == 1
    hs = drag["hotspots"][0]
    assert (hs["ix"], hs["iy"]) == (4, 2)
    assert hs["x_center_mm"] == pytest.approx(112.5)
    assert hs["y_center_mm"] == pytest.approx(62.5)
    assert hs["mean_abs_iq_ma"] > 70.0
    assert hs["ratio_to_baseline"] > 3.0


def test_spatial_drag_map_clean_bed_reports_no_hotspots():
    rng = random.Random(11)
    samples = []
    t = 0.0
    for ix in range(4):
        for iy in range(4):
            for _ in range(10):
                t += 0.01
                resid = 22.0 + rng.gauss(0.0, 1.5)
                samples.append(
                    iqlog.IqSample(
                        t=t,
                        x=(ix + 0.5) * 25.0,
                        y=(iy + 0.5) * 25.0,
                        vx=100.0,
                        vy=0.0,
                        iq_meas_ma=resid,
                        iq_ff_ma=0.0,
                        iq_resid_ma=resid,
                        motor_id="a:leader",
                    )
                )
    drag = iqlog.compute_spatial_drag_map(samples, cell_size_mm=25.0)
    assert drag["total_cells"] == 16
    assert drag["hotspots"] == []


# ----------------------------------------------------------------------
# 3. 50x/rev Cogging Harmonic Detection & Phase 4C Go/No-Go Verdict
# ----------------------------------------------------------------------


def test_cogging_spectrum_detects_50x_harmonic_and_recommends_go():
    """Inject a 32 mA 50x/rev electrical pole-pair cogging ripple over 3 revs
    (120 mm at 40 mm/rev) and verify exact recovery + Phase 4C GO verdict.
    """
    rng = random.Random(99)
    rot_mm = 40.0
    n_pts = 1200  # 0.1 mm/sample -> Nyquist = 200x/rev >> 50x/rev
    samples = []
    for i in range(n_pts):
        x = i * 0.1
        theta = 2.0 * math.pi * x / rot_mm
        cog50 = 32.0 * math.cos(50.0 * theta - 0.7)
        ecc1 = 6.0 * math.sin(1.0 * theta)
        noise = rng.gauss(0.0, 4.0)
        resid = 20.0 + cog50 + ecc1 + noise
        samples.append(
            iqlog.IqSample(
                t=i * 0.001,
                x=x,
                y=100.0,
                vx=100.0,
                vy=0.0,
                iq_meas_ma=resid,
                iq_ff_ma=0.0,
                iq_resid_ma=resid,
                motor_id="a:leader",
            )
        )

    cg = iqlog.analyze_cogging_harmonics(samples, rotation_distance=rot_mm)
    assert cg["verdict"] == "GO"
    assert cg["dominant"]["harmonic"] == "50x"
    m = cg["per_motor"]["a:leader"]
    assert m["verdict"] == "GO"
    assert m["harmonics"]["50x"]["amplitude_ma"] == pytest.approx(32.0, abs=1.5)
    assert m["harmonics"]["50x"]["snr"] > 20.0
    assert m["harmonics"]["1x"]["amplitude_ma"] == pytest.approx(6.0, abs=1.5)
    assert m["harmonics"]["50x"]["aliased"] is False


def test_cogging_spectrum_pure_noise_recommends_no_go():
    rng = random.Random(123)
    samples = [
        iqlog.IqSample(
            t=i * 0.001,
            x=i * 0.1,
            y=100.0,
            vx=100.0,
            vy=0.0,
            iq_meas_ma=rng.gauss(0.0, 5.0),
            iq_ff_ma=0.0,
            iq_resid_ma=rng.gauss(0.0, 5.0),
            motor_id="a:leader",
        )
        for i in range(1000)
    ]
    cg = iqlog.analyze_cogging_harmonics(samples, rotation_distance=40.0)
    assert cg["verdict"] == "NO_GO"
    assert cg["per_motor"]["a:leader"]["verdict"] == "NO_GO"


# ----------------------------------------------------------------------
# 4. AWD Differential Iq Imbalance
# ----------------------------------------------------------------------


def test_awd_differential_imbalance_flags_mismatch_and_passes_balanced():
    rng = random.Random(55)
    samples = []
    for i in range(100):
        t = i * 0.01
        # Pair A: severely imbalanced (+45 mA leader over follower -> IMBALANCE)
        base_a = 400.0 + rng.gauss(0.0, 3.0)
        samples.append(
            iqlog.IqSample(t, 150.0, 25.0, 0.0, 200.0, base_a + 45.0, 400.0, 45.0, "belt_a:leader")
        )
        samples.append(
            iqlog.IqSample(t, 150.0, 25.0, 0.0, 200.0, base_a, 400.0, 0.0, "belt_a:follower")
        )
        # Pair B: well-balanced (~2 mA noise -> OK)
        base_b = 400.0 + rng.gauss(0.0, 3.0)
        samples.append(
            iqlog.IqSample(t, 150.0, 25.0, 0.0, 200.0, base_b + rng.gauss(0.0, 2.0), 400.0, 0.0, "belt_b:leader")
        )
        samples.append(
            iqlog.IqSample(t, 150.0, 25.0, 0.0, 200.0, base_b, 400.0, 0.0, "belt_b:follower")
        )

    awd = iqlog.analyze_awd_imbalance(samples)
    assert awd["any_flagged"] is True
    pa = awd["pairs"]["belt_a"]
    pb = awd["pairs"]["belt_b"]
    assert pa["status"] == "IMBALANCE"
    assert pa["flagged"] is True
    assert pa["mean_diff_ma"] == pytest.approx(45.0, abs=1.0)
    assert pa["rms_diff_ma"] == pytest.approx(45.0, abs=1.0)
    assert pa["estimated_force_diff_n"] == pytest.approx(
        iqlog.iq_ma_to_motor_force_n(45.0, 40.0, 0.1556), abs=0.05
    )
    assert pb["status"] == "OK"
    assert pb["flagged"] is False


# ----------------------------------------------------------------------
# 5. CSV Round-Trip & Offline CLI
# ----------------------------------------------------------------------


def test_csv_round_trip_and_offline_cli(tmp_path, capsys):
    samples = [
        iqlog.IqSample(
            t=0.01 * i,
            x=10.0 + 2.0 * i,
            y=50.0,
            vx=200.0,
            vy=0.0,
            iq_meas_ma=120.0 + i,
            iq_ff_ma=100.0,
            iq_resid_ma=20.0 + i,
            motor_id="a:leader" if i % 2 == 0 else "a:follower",
        )
        for i in range(20)
    ]
    csv_path = tmp_path / "iq_capture.csv"
    written = iqlog.write_samples_csv(samples, str(csv_path))
    assert written == 20

    loaded = iqlog.read_samples_csv(str(csv_path))
    assert len(loaded) == 20
    for orig, got in zip(samples, loaded):
        assert got.t == pytest.approx(orig.t, abs=1e-5)
        assert got.x == pytest.approx(orig.x, abs=1e-3)
        assert got.iq_meas_ma == pytest.approx(orig.iq_meas_ma, abs=1e-2)
        assert got.iq_ff_ma == pytest.approx(orig.iq_ff_ma, abs=1e-2)
        assert got.iq_resid_ma == pytest.approx(orig.iq_resid_ma, abs=1e-2)
        assert got.motor_id == orig.motor_id

    # Offline CLI human-readable mode
    rc = iqlog.main([str(csv_path)])
    assert rc == 0
    out = capsys.readouterr().out
    assert "TMC4671 Iq Residual Diagnostic Report" in out
    assert "Rail Coulomb Friction Fit" in out

    # Offline CLI JSON mode
    rc_json = iqlog.main([str(csv_path), "--json"])
    assert rc_json == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["sample_count"] == 20
    assert set(payload["motor_ids"]) == {"a:leader", "a:follower"}


# ----------------------------------------------------------------------
# 6. Ring Buffer Cap
# ----------------------------------------------------------------------


def test_ring_buffer_cap_evicts_oldest_and_counts_drops():
    _, mod = _make_logger(vals={"max_samples": 15})
    for i in range(25):
        mod.record_sample(
            t=float(i) * 0.01,
            x=float(i),
            y=0.0,
            vx=100.0,
            vy=0.0,
            iq_meas_ma=50.0,
            iq_ff_ma=30.0,
            motor_id="a:leader",
        )
    st = mod.get_status()
    assert st["sample_count"] == 15
    assert st["max_samples"] == 15
    assert st["samples_dropped"] == 10
    # Oldest retained sample should be index 10 (x=10.0)
    assert mod._buffer[0].x == pytest.approx(10.0)
    assert mod._buffer[-1].x == pytest.approx(24.0)


# ----------------------------------------------------------------------
# 7. G-Code Commands, Read-Only Sync Telemetry & Shadow-Mode Safety
# ----------------------------------------------------------------------


def test_gcode_commands_and_read_only_sync_consumption(tmp_path):
    sync_mcu = FakeTmc4671SyncMcuQuery(oid=7, scale=1.272)
    sync_api = FakeTmc4671SyncStatusApi(leader_ma=140.0, follower_ma=110.0, ff_ma=100.0)
    printer, mod = _make_logger(
        vals={
            "sample_rate_hz": 100.0,
            "max_samples": 500,
            "output_dir": str(tmp_path),
        },
        sync_objs={
            "tmc4671_sync stepper_x": sync_mcu,
            "tmc4671_sync stepper_y": sync_api,
        },
        now=10.0,
    )

    # All 4 G-code commands registered
    for cmd in (
        "IQ_LOGGER_START",
        "IQ_LOGGER_STOP",
        "IQ_LOGGER_ANALYZE",
        "IQ_LOGGER_STATUS",
    ):
        assert cmd in printer.gcode.handlers

    # Start logging
    g_start = FakeGcmd({"RATE": 100.0, "CLEAR": 1})
    printer.gcode.handlers["IQ_LOGGER_START"](g_start)
    assert mod.get_status()["active"] is True
    assert mod.get_status()["shadow_mode"] is True
    assert "shadow_mode=read_only" in g_start.msgs[-1]

    # Step reactor ticks while toolhead moves along +X
    for i in range(5):
        printer.toolhead.pos[0] = float(i * 2.0)  # 200 mm/s at 10 ms/tick
        printer.reactor.step_timer(0.01)

    # 5 ticks * 2 sync objects * 2 motors (leader+follower) = 20 samples
    assert mod.get_status()["sample_count"] == 20
    assert len(sync_mcu.cmd_sync_status.calls) == 5
    # Verify exact scale conversion on cmd_sync_status reading
    x_leader_samples = [
        s for s in mod._buffer if s.motor_id == "stepper_x:leader"
    ]
    assert x_leader_samples[-1].iq_meas_ma == pytest.approx(100 * 1.272)
    assert x_leader_samples[-1].iq_ff_ma == pytest.approx(70 * 1.272)
    assert x_leader_samples[-1].iq_resid_ma == pytest.approx(30 * 1.272)
    assert x_leader_samples[-1].vx == pytest.approx(200.0)

    # Status command
    g_stat = FakeGcmd()
    printer.gcode.handlers["IQ_LOGGER_STATUS"](g_stat)
    assert "active=True" in g_stat.msgs[-1]
    assert "samples=20/500" in g_stat.msgs[-1]

    # Stop & export CSV
    out_csv = tmp_path / "bench.csv"
    g_stop = FakeGcmd({"FILE": str(out_csv)})
    printer.gcode.handlers["IQ_LOGGER_STOP"](g_stop)
    assert mod.get_status()["active"] is False
    assert mod.get_status()["last_csv_path"] == str(out_csv)
    assert out_csv.exists()

    # Analyze command updates get_status()["last_analysis"]
    g_ana = FakeGcmd()
    printer.gcode.handlers["IQ_LOGGER_ANALYZE"](g_ana)
    assert "Phase 5A Shadow Mode" in g_ana.msgs[-1]
    st = mod.get_status()
    assert st["last_analysis"] is not None
    assert st["last_analysis"]["sample_count"] == 20
    assert st["last_analysis"]["awd_flagged"] is True  # 30 mA diff on stepper_y

    # Disconnect safely stops timer if restarted
    mod.start()
    assert mod.get_status()["active"] is True
    printer.disconnect()
    assert mod.get_status()["active"] is False


def test_disabled_config_one_line_revert_stays_inactive():
    printer, mod = _make_logger(vals={"enabled": False})
    g = FakeGcmd()
    printer.gcode.handlers["IQ_LOGGER_START"](g)
    assert mod.get_status()["enabled"] is False
    assert mod.get_status()["active"] is False
    assert "disabled" in g.msgs[-1]
