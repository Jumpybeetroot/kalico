"""Tests for ``klippy/extras/tmc4671_crash_guard.py`` (Phase 5B)."""

import importlib.util
import json
import logging
import pathlib

import pytest

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cg = _load("tmc4671_crash_guard_under_test", EXTRAS / "tmc4671_crash_guard.py")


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

    def get_float(self, key, default=None, minval=None, maxval=None, above=None):
        v = self.params.get(key, default)
        return None if v is None else float(v)

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeGcode:
    def __init__(self, expose_run_script=True):
        self.handlers = {}
        self.help = {}
        self.scripts = []
        if not expose_run_script:
            # Remove run_script_from_command for pause_resume fallback test
            self._no_script = True
        else:
            self._no_script = False

    def register_command(self, name, func, desc=None):
        if func is None:
            return self.handlers.pop(name, None)
        self.handlers[name] = func
        if desc is not None:
            self.help[name] = desc
        return None

    def run_script_from_command(self, script):
        self.scripts.append(script)


class FakeGcodeNoScript:
    """FakeGcode without run_script_from_command to test pause_resume fallback."""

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


class FakePauseResume:
    def __init__(self):
        self.pause_calls = 0

    def send_pause_command(self):
        self.pause_calls += 1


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
    def __init__(self, pos=(100.0, 120.0, 5.0, 0.0)):
        self.pos = list(pos)

    def get_position(self):
        return list(self.pos)


class FakeStepperEnable:
    def __init__(self, steppers=None):
        self.steppers = steppers or {"stepper_x": True, "stepper_y": True}

    def get_status(self, eventtime=None):
        return {"steppers": dict(self.steppers)}


class FakeIdleTimeout:
    def __init__(self, state="Printing"):
        self.state = state

    def get_status(self, eventtime=None):
        return {"state": self.state}


def _pack_torque_reg(torque_lsb):
    return ((int(torque_lsb) & 0xFFFF) << 16) | 0x0000


class FakeCmdSyncStatus:
    def __init__(self, leader_lsb=0, follower_lsb=0, ff_lsb=0):
        self.leader_lsb = leader_lsb
        self.follower_lsb = follower_lsb
        self.ff_lsb = ff_lsb
        self.calls = []

    def send(self, args):
        self.calls.append(tuple(args))
        return {
            "last_leader_value": _pack_torque_reg(self.leader_lsb),
            "last_follower_value": _pack_torque_reg(self.follower_lsb),
            "last_torque_ff": self.ff_lsb,
        }


class FakeTmc4671SyncMcuQuery:
    def __init__(self, oid=7, scale=1.272):
        self.sync_oid = oid
        self.equalizer_current_scale_ma_lsb = scale
        self.cmd_sync_status = FakeCmdSyncStatus()


class FakeTmc4671SyncStatusApi:
    def __init__(self, leader_ma=100.0, follower_ma=100.0, ff_ma=100.0):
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
    def __init__(self, sync_objs=None, extra_objs=None, gcode=None, now=10.0):
        self.reactor = FakeReactor(now=now)
        self.gcode = gcode if gcode is not None else FakeGcode()
        self.toolhead = FakeToolhead()
        self.events = {}
        self.shutdown_reasons = []
        self._objects = {
            "gcode": self.gcode,
            "toolhead": self.toolhead,
        }
        if sync_objs:
            self._objects.update(sync_objs)
        if extra_objs:
            self._objects.update(extra_objs)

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

    def send_event(self, event, *args):
        for cb in self.events.get(event, []):
            cb(*args)

    def connect(self):
        self.send_event("klippy:connect")

    def disconnect(self):
        self.send_event("klippy:disconnect")

    def invoke_shutdown(self, msg):
        self.shutdown_reasons.append(msg)
        self.send_event("klippy:shutdown")


class FakeConfig:
    class error(Exception):
        pass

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


def _make_guard(vals=None, sync_objs=None, extra_objs=None, gcode=None, now=10.0):
    printer = FakePrinter(
        sync_objs=sync_objs, extra_objs=extra_objs, gcode=gcode, now=now
    )
    cfg = FakeConfig(printer, vals)
    mod = cg.load_config(cfg)
    printer.connect()
    return printer, mod


# ----------------------------------------------------------------------
# 1. Shadow-Mode Default (Isolation Rule #4)
# ----------------------------------------------------------------------


def test_default_action_is_shadow_log_and_never_pauses_or_shuts_down(caplog):
    sync = FakeTmc4671SyncStatusApi(leader_ma=200.0, follower_ma=200.0, ff_ma=200.0)
    printer, mod = _make_guard(
        vals={"sample_rate_hz": 200.0},  # action omitted -> MUST default to log
        sync_objs={"tmc4671_sync stepper_x": sync},
    )

    st0 = mod.get_status()
    assert st0["action"] == "log"
    assert st0["shadow_mode"] is True
    assert st0["enabled"] is True
    assert st0["active"] is True
    assert st0["tripped"] is False
    assert st0["trip_count"] == 0

    # Inject sustained 1500 mA residual (> 1200 mA) for 30 ms (6 ticks @ 5 ms)
    sync.leader_ma = 1700.0
    sync.ff_ma = 200.0
    with caplog.at_level(logging.WARNING):
        for _ in range(6):
            printer.reactor.step_timer(0.005)

    st = mod.get_status()
    assert st["tripped"] is True
    assert st["trip_count"] == 1
    assert st["peak_residual_ma"] == pytest.approx(1500.0)
    assert st["last_trip"] is not None
    assert st["last_trip"]["motor_id"] == "stepper_x:leader"
    assert st["last_trip"]["action"] == "log"
    assert st["last_trip"]["duration_ms"] >= 25.0
    assert len(st["trip_history"]) == 1

    # Strict shadow mode: ZERO pause or shutdown calls
    assert printer.gcode.scripts == []
    assert printer.shutdown_reasons == []
    assert any("shadow_mode=log_only" in r.message for r in caplog.records)


def test_invalid_action_in_config_raises_error():
    printer = FakePrinter()
    cfg = FakeConfig(printer, {"action": "reboot_mcu"})
    with pytest.raises(FakeConfig.error):
        cg.load_config(cfg)


# ----------------------------------------------------------------------
# 2. 80k Transient Rejection vs. Sustained Nozzle-Strike Detection
# ----------------------------------------------------------------------


def test_brief_80k_transient_spike_does_not_trip_but_sustained_strike_does():
    sync = FakeTmc4671SyncStatusApi(leader_ma=300.0, follower_ma=300.0, ff_ma=300.0)
    printer, mod = _make_guard(
        vals={
            "threshold_ma": 1200.0,
            "duration_ms": 25.0,
            "sample_rate_hz": 200.0,  # 5 ms ticks
        },
        sync_objs={"tmc4671_sync stepper_y": sync},
    )

    # Burst 1: 20 ms transient spike (5 ticks: t=0, 5, 10, 15, 20 ms -> elapsed=20 ms < 25 ms)
    sync.leader_ma = 2400.0  # residual = 2100 mA (huge 80k accel transient)
    for _ in range(5):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False
    assert mod.get_status()["trip_count"] == 0
    assert mod.get_status()["peak_residual_ma"] == pytest.approx(2100.0)

    # Drop back to normal for 1 tick -> accumulator MUST reset
    sync.leader_ma = 350.0
    printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False

    # Burst 2: another 15 ms transient spike -> still MUST NOT trip
    sync.leader_ma = 2200.0
    for _ in range(4):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False
    assert mod.get_status()["trip_count"] == 0

    # Return to normal
    sync.leader_ma = 300.0
    printer.reactor.step_timer(0.005)

    # Sustained nozzle strike: negative residual (-1450 mA) for 25 ms (6 ticks: 0..25 ms)
    sync.follower_ma = -1150.0  # residual = -1150 - 300 = -1450 mA
    for _ in range(5):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False  # elapsed = 20 ms
    printer.reactor.step_timer(0.005)  # elapsed = 25 ms -> TRIP!

    st = mod.get_status()
    assert st["tripped"] is True
    assert st["trip_count"] == 1
    assert st["last_trip"]["motor_id"] == "stepper_y:follower"
    assert st["last_trip"]["residual_ma"] == pytest.approx(-1450.0)
    assert st["last_trip"]["abs_residual_ma"] == pytest.approx(1450.0)


def test_mcu_cmd_sync_status_fallback_telemetry_triggers_trip():
    sync_mcu = FakeTmc4671SyncMcuQuery(oid=9, scale=1.272)
    printer, mod = _make_guard(
        vals={
            "threshold_ma": 1200.0,
            "duration_ms": 20.0,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync_mcu},
    )

    # 1200 LSB * 1.272 = 1526.4 mA; ff = 100 LSB * 1.272 = 127.2 mA -> resid = 1399.2 mA
    sync_mcu.cmd_sync_status.leader_lsb = 1200
    sync_mcu.cmd_sync_status.ff_lsb = 100
    for _ in range(5):  # 0..20 ms
        printer.reactor.step_timer(0.005)

    st = mod.get_status()
    assert st["tripped"] is True
    assert st["last_trip"]["motor_id"] == "stepper_x:leader"
    assert st["last_trip"]["abs_residual_ma"] == pytest.approx(
        (1200 - 100) * 1.272, abs=0.01
    )
    assert len(sync_mcu.cmd_sync_status.calls) == 5


# ----------------------------------------------------------------------
# 3. Homing & Post-Homing Grace Suppression + Idle Suppression
# ----------------------------------------------------------------------


def test_homing_and_grace_window_suppress_false_trips():
    sync = FakeTmc4671SyncStatusApi(leader_ma=2000.0, follower_ma=2000.0, ff_ma=0.0)
    printer, mod = _make_guard(
        vals={
            "threshold_ma": 1200.0,
            "duration_ms": 20.0,
            "homing_grace_s": 0.15,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync},
        now=10.0,
    )

    # Begin homing: sustained 2000 mA spike for 100 ms MUST be suppressed
    printer.send_event("homing:homing_move_begin", object())
    assert mod.get_status()["homing_suppressed"] is True
    for _ in range(20):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False
    assert mod.get_status()["trip_count"] == 0

    # End homing at t=10.10: grace window lasts until t=10.25
    printer.send_event("homing:homing_move_end", object())
    assert mod.get_status()["homing_suppressed"] is True

    # Step 140 ms (28 ticks -> t=10.24, still inside 0.15 s grace window)
    for _ in range(28):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False
    assert mod.get_status()["homing_suppressed"] is True

    # Advance past grace window (t=10.25+) and sustain for 20 ms (5 ticks -> t=10.275)
    for _ in range(6):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["homing_suppressed"] is False
    assert mod.get_status()["tripped"] is True
    assert mod.get_status()["trip_count"] == 1


def test_idle_and_disabled_motor_suppression():
    sync = FakeTmc4671SyncStatusApi(leader_ma=2000.0, follower_ma=0.0, ff_ma=0.0)
    stepper_enable = FakeStepperEnable({"stepper_x": False, "stepper_y": False})
    idle_timeout = FakeIdleTimeout("Ready")
    printer, mod = _make_guard(
        vals={
            "threshold_ma": 1200.0,
            "duration_ms": 15.0,
            "ignore_when_idle": True,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync},
        extra_objs={
            "stepper_enable": stepper_enable,
            "idle_timeout": idle_timeout,
        },
    )

    # Motors disabled -> suppressed
    for _ in range(6):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False

    # Enable motors but set idle_timeout to Idle -> still suppressed
    stepper_enable.steppers["stepper_x"] = True
    idle_timeout.state = "Idle"
    for _ in range(6):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is False

    # Set idle_timeout to Printing -> now trips
    idle_timeout.state = "Printing"
    for _ in range(4):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["tripped"] is True


# ----------------------------------------------------------------------
# 4. Explicit Action Dispatch: pause & emergency_stop
# ----------------------------------------------------------------------


def test_action_pause_dispatches_pause_via_gcode():
    sync = FakeTmc4671SyncStatusApi(leader_ma=1800.0, follower_ma=100.0, ff_ma=100.0)
    printer, mod = _make_guard(
        vals={
            "action": "pause",
            "threshold_ma": 1200.0,
            "duration_ms": 20.0,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync},
    )
    assert mod.get_status()["action"] == "pause"
    assert mod.get_status()["shadow_mode"] is False

    for _ in range(5):
        printer.reactor.step_timer(0.005)

    assert mod.get_status()["tripped"] is True
    assert printer.gcode.scripts == ["PAUSE"]
    assert printer.shutdown_reasons == []


def test_action_pause_falls_back_to_pause_resume_object():
    sync = FakeTmc4671SyncStatusApi(leader_ma=1800.0, follower_ma=100.0, ff_ma=100.0)
    pr = FakePauseResume()
    printer, mod = _make_guard(
        vals={
            "action": "pause",
            "threshold_ma": 1200.0,
            "duration_ms": 15.0,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync},
        extra_objs={"pause_resume": pr},
        gcode=FakeGcodeNoScript(),
    )

    for _ in range(4):
        printer.reactor.step_timer(0.005)

    assert mod.get_status()["tripped"] is True
    assert pr.pause_calls == 1


def test_action_emergency_stop_invokes_shutdown():
    sync = FakeTmc4671SyncStatusApi(leader_ma=2100.0, follower_ma=0.0, ff_ma=100.0)
    printer, mod = _make_guard(
        vals={
            "action": "emergency_stop",
            "threshold_ma": 1200.0,
            "duration_ms": 20.0,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync},
    )
    assert mod.get_status()["action"] == "emergency_stop"
    assert mod.get_status()["shadow_mode"] is False

    for _ in range(5):
        printer.reactor.step_timer(0.005)

    assert mod.get_status()["tripped"] is True
    assert len(printer.shutdown_reasons) == 1
    assert "CRASH_TRIP" in printer.shutdown_reasons[0]
    assert "stepper_x:leader" in printer.shutdown_reasons[0]
    # Shutdown handler stops the polling timer
    assert mod.get_status()["active"] is False


# ----------------------------------------------------------------------
# 5. Cooldown, G-Code Commands, Reset & JSON get_status() Round-Trip
# ----------------------------------------------------------------------


def test_cooldown_gcode_commands_reset_and_json_status_round_trip():
    sync = FakeTmc4671SyncStatusApi(leader_ma=1600.0, follower_ma=0.0, ff_ma=0.0)
    printer, mod = _make_guard(
        vals={
            "threshold_ma": 1200.0,
            "duration_ms": 20.0,
            "cooldown_s": 1.0,
            "history_size": 3,
            "sample_rate_hz": 200.0,
        },
        sync_objs={"tmc4671_sync stepper_x": sync},
        now=10.0,
    )

    for cmd in (
        "CRASH_GUARD_ENABLE",
        "CRASH_GUARD_DISABLE",
        "CRASH_GUARD_STATUS",
        "CRASH_GUARD_RESET",
    ):
        assert cmd in printer.gcode.handlers

    # Trip #1 at t=10.025
    for _ in range(5):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["trip_count"] == 1

    # During 1.0 s cooldown, sustained spike MUST NOT trigger Trip #2
    for _ in range(20):  # +100 ms
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["trip_count"] == 1

    # Advance past cooldown (total >= 1.0 s since Trip #1) -> Trip #2 fires
    printer.reactor.now += 0.95
    for _ in range(5):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["trip_count"] == 2

    # CRASH_GUARD_DISABLE stops monitoring and ignores sustained spikes
    g_dis = FakeGcmd()
    printer.gcode.handlers["CRASH_GUARD_DISABLE"](g_dis)
    assert mod.get_status()["enabled"] is False
    assert mod.get_status()["active"] is False
    assert "disabled" in g_dis.msgs[-1]

    printer.reactor.now += 2.0
    for _ in range(10):
        printer.reactor.step_timer(0.005)
    assert mod.get_status()["trip_count"] == 2

    # CRASH_GUARD_STATUS formats summary cleanly
    g_stat = FakeGcmd()
    printer.gcode.handlers["CRASH_GUARD_STATUS"](g_stat)
    assert "enabled=False" in g_stat.msgs[-1]
    assert "trips=2" in g_stat.msgs[-1]

    # CRASH_GUARD_RESET clears latched trip state, counters, and peak residual
    g_rst = FakeGcmd()
    printer.gcode.handlers["CRASH_GUARD_RESET"](g_rst)
    st_rst = mod.get_status()
    assert st_rst["tripped"] is False
    assert st_rst["trip_count"] == 0
    assert st_rst["peak_residual_ma"] == 0.0
    assert st_rst["last_trip"] is None
    assert st_rst["trip_history"] == []

    # CRASH_GUARD_ENABLE re-enables with updated threshold
    g_en = FakeGcmd({"THRESHOLD": 1000.0, "DURATION": 15.0, "COOLDOWN": 0.5})
    printer.gcode.handlers["CRASH_GUARD_ENABLE"](g_en)
    st_en = mod.get_status()
    assert st_en["enabled"] is True
    assert st_en["active"] is True
    assert st_en["threshold_ma"] == pytest.approx(1000.0)
    assert st_en["duration_ms"] == pytest.approx(15.0)
    assert st_en["cooldown_s"] == pytest.approx(0.5)

    # Trigger one more trip and verify strict JSON serializability of get_status()
    for _ in range(4):
        printer.reactor.step_timer(0.005)
    status = mod.get_status()
    encoded = json.dumps(status)
    decoded = json.loads(encoded)
    for key in (
        "enabled",
        "action",
        "tripped",
        "trip_count",
        "peak_residual_ma",
        "last_trip",
    ):
        assert key in decoded
    assert decoded["tripped"] is True
    assert decoded["trip_count"] == 1
    assert decoded["last_trip"]["motor_id"] == "stepper_x:leader"

    # Disconnect cleanly stops timer
    printer.disconnect()
    assert mod.get_status()["active"] is False
