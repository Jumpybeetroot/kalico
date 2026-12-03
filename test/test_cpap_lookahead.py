"""Tests for ``klippy/extras/cpap_lookahead.py``."""

import importlib.util
import pathlib

import pytest

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


cpap = _load("cpap_lookahead_under_test", EXTRAS / "cpap_lookahead.py")


class FakeGcmd:
    def __init__(self, params=None):
        self.params = params or {}
        self.msgs = []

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


class FakeMCU:
    def __init__(self, offset=0.0):
        self.offset = offset

    def estimated_print_time(self, eventtime):
        return eventtime + self.offset


class FakeGCRQ:
    def __init__(self):
        self.next_min_flush_time = 0.0


class FakeFan:
    """Mimics Kalico's Fan (set_speed(value, print_time=None))."""

    def __init__(self, mcu):
        self._mcu = mcu
        self.gcrq = FakeGCRQ()
        self.calls = []

    def get_mcu(self):
        return self._mcu

    def set_speed(self, value, print_time=None):
        self.calls.append((value, print_time))


class FakePrinterFan:
    def __init__(self, mcu):
        self.fan = FakeFan(mcu)


class FakeToolhead:
    def __init__(self):
        self.callbacks = []

    def register_lookahead_callback(self, cb):
        self.callbacks.append(cb)

    def flush(self, print_time):
        cbs, self.callbacks = self.callbacks, []
        for cb in cbs:
            cb(print_time)


class FakeReactor:
    def __init__(self, now=10.0):
        self.now = now

    def monotonic(self):
        return self.now


class FakePrinter:
    def __init__(self, now=10.0):
        self.reactor = FakeReactor(now)
        self.gcode = FakeGcode()
        self.mcu = FakeMCU()
        self.toolhead = FakeToolhead()
        self.printer_fan = FakePrinterFan(self.mcu)
        self.events = {}
        self.stock_m106_calls = []
        self.stock_m107_calls = []

        self.gcode.register_command("M106", self._stock_m106)
        self.gcode.register_command("M107", self._stock_m107)

        self._objects = {
            "gcode": self.gcode,
            "toolhead": self.toolhead,
            "fan": self.printer_fan,
        }

    def _stock_m106(self, gcmd):
        self.stock_m106_calls.append(gcmd)

    def _stock_m107(self, gcmd):
        self.stock_m107_calls.append(gcmd)

    def get_reactor(self):
        return self.reactor

    def lookup_object(self, name):
        return self._objects[name]

    def register_event_handler(self, event, cb):
        self.events.setdefault(event, []).append(cb)

    def connect(self):
        for cb in self.events.get("klippy:connect", []):
            cb()


class FakeConfig:
    def __init__(self, printer, vals=None):
        self._printer = printer
        self._vals = vals or {}

    def get_printer(self):
        return self._printer

    def get(self, key, default=None):
        return self._vals.get(key, default)

    def getfloat(self, key, default=None, minval=None, maxval=None):
        return float(self._vals.get(key, default))

    def getboolean(self, key, default=None):
        return bool(self._vals.get(key, default))


def _make(vals=None, now=10.0):
    printer = FakePrinter(now=now)
    cfg = FakeConfig(printer, vals)
    mod = cpap.load_config(cfg)
    printer.connect()
    return printer, mod


def test_spinup_and_spindown_lead_time_scheduling():
    printer, mod = _make(now=10.0)

    # Ramp up from 0 -> 100% with 400 ms lookahead headroom
    printer.gcode.handlers["M106"](FakeGcmd({"S": 255}))
    printer.toolhead.flush(10.400)
    assert len(printer.printer_fan.fan.calls) == 1
    val, pt = printer.printer_fan.fan.calls[-1]
    assert val == pytest.approx(1.0)
    assert pt == pytest.approx(10.200)  # 200 ms spinup lead

    status = mod.get_status()
    assert status["updates_total"] == 1
    assert status["updates_clamped"] == 0
    assert status["last_requested_lead_ms"] == pytest.approx(200.0)
    assert status["last_achieved_lead_ms"] == pytest.approx(200.0)

    # Ramp down 100% -> 20% uses spindown_lead_time (50 ms)
    printer.reactor.now = 10.500
    printer.gcode.handlers["M106"](FakeGcmd({"S": 51}))
    printer.toolhead.flush(10.900)
    val, pt = printer.printer_fan.fan.calls[-1]
    assert val == pytest.approx(51.0 / 255.0)
    assert pt == pytest.approx(10.850)  # 50 ms spindown lead
    assert mod.get_status()["last_achieved_lead_ms"] == pytest.approx(50.0)

    # M107 schedules 0.0 with spindown lead
    printer.reactor.now = 11.000
    printer.gcode.handlers["M107"](FakeGcmd({}))
    printer.toolhead.flush(11.400)
    val, pt = printer.printer_fan.fan.calls[-1]
    assert val == pytest.approx(0.0)
    assert pt == pytest.approx(11.350)


def test_clamping_on_empty_or_short_lookahead_prevents_timer_too_close():
    printer, mod = _make(now=10.0)

    # Short lookahead: print_time is only 50 ms ahead, spinup wants 200 ms -> clamp to now + 25 ms
    printer.gcode.handlers["M106"](FakeGcmd({"S": 255}))
    printer.toolhead.flush(10.050)
    val, pt = printer.printer_fan.fan.calls[-1]
    assert val == pytest.approx(1.0)
    assert pt == pytest.approx(10.025)  # now_pt + min_mcu_margin
    assert mod.get_status()["updates_clamped"] == 1
    assert mod.get_status()["last_achieved_lead_ms"] == pytest.approx(25.0)

    # Empty lookahead: print_time == now_pt -> still scheduled safely above now_pt + min_mcu_margin
    printer.reactor.now = 12.0
    printer.gcode.handlers["M107"](FakeGcmd({}))
    printer.toolhead.flush(12.000)
    val, pt = printer.printer_fan.fan.calls[-1]
    assert val == pytest.approx(0.0)
    assert pt == pytest.approx(12.025)
    assert mod.get_status()["updates_clamped"] == 2
    assert mod.get_status()["last_achieved_lead_ms"] == pytest.approx(0.0)


def test_monotonic_spacing_and_gcrq_floor():
    printer, mod = _make(now=10.0)

    # Three rapid fan commands at the same lookahead print_time
    printer.gcode.handlers["M106"](FakeGcmd({"S": 128}))
    printer.gcode.handlers["M106"](FakeGcmd({"S": 255}))
    printer.gcode.handlers["M107"](FakeGcmd({}))
    printer.toolhead.flush(10.400)

    times = [pt for _, pt in printer.printer_fan.fan.calls]
    assert len(times) == 3
    assert times[0] == pytest.approx(10.200)
    assert times[1] >= times[0] + mod.min_step_time - 1e-9
    assert times[2] >= times[1] + mod.min_step_time - 1e-9
    assert times[0] < times[1] < times[2]

    # Respects Fan.gcrq.next_min_flush_time if ahead
    printer.printer_fan.fan.gcrq.next_min_flush_time = 10.600
    printer.gcode.handlers["M106"](FakeGcmd({"S": 200}))
    printer.toolhead.flush(10.650)
    _, pt = printer.printer_fan.fan.calls[-1]
    assert pt == pytest.approx(10.600)


def test_non_zero_p_index_passes_through_to_stock_handlers():
    printer, mod = _make(now=10.0)

    g1 = FakeGcmd({"P": 1, "S": 180})
    g2 = FakeGcmd({"P": 2})
    printer.gcode.handlers["M106"](g1)
    printer.gcode.handlers["M107"](g2)

    assert printer.stock_m106_calls == [g1]
    assert printer.stock_m107_calls == [g2]
    assert printer.toolhead.callbacks == []
    assert printer.printer_fan.fan.calls == []
    assert mod.get_status()["updates_total"] == 0


def test_enable_zero_bypass_and_runtime_tuning():
    printer, mod = _make(now=10.0)

    # Disable via G-code
    cmd = FakeGcmd({"ENABLE": 0})
    printer.gcode.handlers["SET_CPAP_LOOKAHEAD"](cmd)
    assert not mod.enabled
    assert "enabled=False" in cmd.msgs[0]

    # M106/M107 bypass to stock handlers
    g106 = FakeGcmd({"S": 200})
    g107 = FakeGcmd({})
    printer.gcode.handlers["M106"](g106)
    printer.gcode.handlers["M107"](g107)
    assert printer.stock_m106_calls == [g106]
    assert printer.stock_m107_calls == [g107]
    assert printer.toolhead.callbacks == []

    # Re-enable and tune lead times
    tune = FakeGcmd({"ENABLE": 1, "SPINUP_LEAD": 0.150, "SPINDOWN_LEAD": 0.030})
    printer.gcode.handlers["SET_CPAP_LOOKAHEAD"](tune)
    assert mod.enabled
    assert mod.spinup_lead_time == pytest.approx(0.150)
    assert mod.spindown_lead_time == pytest.approx(0.030)

    # S > 255 clamps cleanly to 1.0 and uses new 150 ms spinup lead
    printer.gcode.handlers["M106"](FakeGcmd({"S": 400}))
    printer.toolhead.flush(10.400)
    val, pt = printer.printer_fan.fan.calls[-1]
    assert val == pytest.approx(1.0)
    assert pt == pytest.approx(10.250)

    # QUERY_CPAP_LOOKAHEAD reports telemetry
    q = FakeGcmd({})
    printer.gcode.handlers["QUERY_CPAP_LOOKAHEAD"](q)
    assert "updates=1" in q.msgs[0]
    assert "last_achieved=150.0ms" in q.msgs[0]


def test_config_disabled_from_start():
    printer, mod = _make(vals={"enabled": False}, now=10.0)
    assert not mod.enabled
    g106 = FakeGcmd({"S": 128})
    printer.gcode.handlers["M106"](g106)
    assert printer.stock_m106_calls == [g106]
    assert printer.printer_fan.fan.calls == []
