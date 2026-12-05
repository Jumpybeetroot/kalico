"""Safety interlocks in klippy/extras/tmc4671_sync.py (review findings 13 and 14).

Host-only tests with fake drivers; nothing here touches hardware.
"""

import importlib
import importlib.util
import math
import pathlib
import sys
import types

import pytest

MODULE_PATH = (
    pathlib.Path(__file__).parents[1] / "klippy" / "extras" / "tmc4671_sync.py"
)
spec = importlib.util.spec_from_file_location("tmc4671_sync_safety_under_test", MODULE_PATH)
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

SCALE = 1.272  # Ouroboros mA per torque LSB
BURST_LSB = math.floor(3500.0 / SCALE)  # 2751
MTNPP_OUROBOROS = 0x00020032  # two-phase stepper, 50 pole pairs
SI_TYPE = 0x34363731


def _load_real_tmc4671():
    """Import klippy/extras/tmc4671.py with stub bus/thermistor modules."""
    extras_dir = str(pathlib.Path(__file__).parents[1] / "klippy" / "extras")
    keys = ("extras", "extras.bus", "extras.thermistor", "extras.tmc4671",
            "extras.tmc4671_regs", "extras.tmc4671_biquad",
            "extras.tmc4671_profiles")
    saved = {k: sys.modules.get(k) for k in keys}
    extras_pkg = types.ModuleType("extras")
    extras_pkg.__path__ = [extras_dir]
    extras_pkg.bus = types.ModuleType("extras.bus")
    extras_pkg.thermistor = types.ModuleType("extras.thermistor")
    sys.modules["extras"] = extras_pkg
    sys.modules["extras.bus"] = extras_pkg.bus
    sys.modules["extras.thermistor"] = extras_pkg.thermistor
    for k in keys[3:]:
        sys.modules.pop(k, None)
    try:
        return importlib.import_module("extras.tmc4671")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


tmc4671_mod = _load_real_tmc4671()
HOMING_MASK = 0x00701000  # any non-zero homing mask


# ---------------------------------------------------------------------------
# Fakes
# ---------------------------------------------------------------------------


class FakeCmd:
    def __init__(self, log, name, response=None):
        self.log = log
        self.name = name
        self.response = response

    def send(self, args):
        self.log.append(("cmd", self.name, list(args)))
        return self.response


class FakeMcu:
    def __init__(self, log):
        self.log = log
        self.config_cmds = []
        self._oid = 0

    def create_oid(self):
        self._oid += 1
        return self._oid

    def add_config_cmd(self, cmd, is_init=False, on_restart=False):
        self.config_cmds.append(cmd)

    def lookup_query_command(self, req, resp, oid=None):
        return FakeCmd(self.log, req.split()[0], response={
            "cycle_count": 0, "overrun_count": 0, "paused_count": 0,
            "eq_frozen_count": 0, "last_leader_value": 0,
            "last_follower_value": 0, "trim_counts": 0,
            "max_isr_cycles": 777, "last_isr_cycles": 0,
            "last_vel_ff": 0, "last_torque_ff": 0,
        })

    def lookup_command(self, fmt):
        return FakeCmd(self.log, fmt.split()[0])

    def get_query_slot(self, print_time):
        return 1234

    def estimated_print_time(self, monotonic):
        return 1.0

    def seconds_to_clock(self, secs):
        return int(secs * 520_000_000)


class FakeMcuTmc:
    name_to_reg = {
        "STATUS_FLAGS": (0x7C, None),
        "PID_POSITION_TARGET": (0x68, None),
        "PID_POSITION_ACTUAL": (0x6B, None),
        "PID_TORQUE_FLUX_TARGET": (0x64, None),
        "PID_TORQUE_FLUX_LIMITS": (0x5E, None),
        "STATUS_MASK": (0x7D, None),
        "CHIPINFO_SI_TYPE": (0x00, 0),
        "MOTOR_TYPE_N_POLE_PAIRS": (0x1B, None),
    }

    def __init__(self, name, mcu, log, limit_lsb, si_type=SI_TYPE,
                 mtnpp=MTNPP_OUROBOROS, configured_mtnpp=MTNPP_OUROBOROS):
        self.name = name
        self.log = log
        self.tmc_spi = type("S", (), {"spi": type("P", (), {"get_mcu": lambda _s: mcu})()})()
        self.regs = {
            "STATUS_FLAGS": 0,
            "PID_POSITION_TARGET": 1000,
            "PID_POSITION_ACTUAL": 1000,
            "PID_TORQUE_FLUX_TARGET": 0,
            "PID_TORQUE_FLUX_LIMITS": limit_lsb,
            "STATUS_MASK": 0,
            "CHIPINFO_SI_TYPE": si_type,
            "MOTOR_TYPE_N_POLE_PAIRS": mtnpp,
        }
        self.fields = {"PID_POSITION_I": 0, "PID_VELOCITY_I": 0, "MODE_MOTION": 3}
        self._configured = {}
        if configured_mtnpp is not None:
            self._configured["MOTOR_TYPE_N_POLE_PAIRS"] = configured_mtnpp

    def get_fields(self):
        return type("F", (), {"registers": self._configured})()

    def get_register(self, reg_name):
        return self.regs[reg_name]

    def set_register(self, reg_name, val, print_time=None):
        self.log.append(("reg_write", self.name, reg_name, val))
        self.regs[reg_name] = val

    def set_register_once(self, reg_name, val, print_time=None):
        self.set_register(reg_name, val, print_time)

    def read_field(self, field):
        return self.fields[field]

    def write_field(self, field, val):
        self.fields[field] = val

    def _read_raw(self, reg, addr):
        for name, (r, a) in self.name_to_reg.items():
            if (r, a) == (reg, addr):
                return self.regs[name]
        return 0

    def _write_raw(self, reg, addr, val, *, verify=False):
        self.log.append(("raw_write", self.name, reg, val))
        for name, (r, a) in self.name_to_reg.items():
            if (r, a) == (reg, addr):
                self.regs[name] = val


class FakeCurrentHelper:
    def __init__(self, run_current, homing_current=None, current_scale=SCALE):
        self.run_current = run_current
        self.homing_current = run_current if homing_current is None else homing_current
        self.current_scale = current_scale


class FakeDriver:
    def __init__(self, oid, mcu_tmc, current_helper=None):
        self._oid = oid
        self.mcu_tmc = mcu_tmc
        if current_helper is not None:
            self.current_helper = current_helper
        self.virtual_pin_helper = make_real_pin_helper(mcu_tmc)

    def get_spi_oid(self):
        return self._oid


class FakeReactor:
    NEVER = 9999999999999999.

    def __init__(self, log):
        self.log = log
        self.now = 10.0
        self.timers = []

    def monotonic(self):
        return self.now

    def register_timer(self, cb, waketime=NEVER):
        timer = [cb, waketime]
        self.timers.append(timer)
        return timer

    def update_timer(self, timer, waketime):
        timer[1] = waketime

    def run_timers_until(self, t):
        self.now = t
        for timer in self.timers:
            if timer[1] <= t:
                timer[1] = timer[0](timer[1])

    def pause(self, waketime):
        self.log.append(("pause", round(waketime - self.now, 6)))
        self.now = max(self.now, waketime)
        for hook in getattr(self, "pause_hooks", []):
            hook(self.now)

    def register_callback(self, cb):
        cb(0.0)


class FakePrinter:
    class command_error(Exception):
        pass

    def __init__(self, objs, log):
        self.objs = objs
        self.reactor = FakeReactor(log)
        self.shutdown_msgs = []
        self.objs.setdefault("pins", FakePins())
        self.objs.setdefault("buttons", FakeButtons())

    def register_event_handler(self, name, fn):
        pass

    def load_object(self, config, name):
        return self.objs[name]

    def invoke_shutdown(self, msg):
        self.shutdown_msgs.append(msg)

    def lookup_object(self, name, default=None):
        if name in self.objs:
            return self.objs[name]
        if default is not None:
            return default
        raise KeyError(name)

    def get_reactor(self):
        return self.reactor


class FakePins:
    def __init__(self):
        self.multi_use = []

    def allow_multi_use_pin(self, pin):
        self.multi_use.append(pin)


class FakeButtons:
    def __init__(self):
        self.callbacks = {}

    def register_buttons(self, pins, callback):
        assert len(pins) == 1
        self.callbacks[pins[0]] = callback


class FakeHelperPrinter:
    """Just enough printer for TMCVirtualPinHelper's homing handlers."""

    def __init__(self):
        self.reactor = FakeReactor([])
        self.toolhead = type("TH", (), {"dwell": lambda _s, t: None})()

    def lookup_object(self, name):
        assert name == "toolhead"
        return self.toolhead

    def get_reactor(self):
        return self.reactor


class FakeStatusFields:
    """FieldProxy stand-in: STATUS_MASK writes land in the fake register."""

    def __init__(self, mcu_tmc):
        self._mcu_tmc = mcu_tmc
        outer = self

        class _Mask:
            def write(self, val, *, verify=False):
                outer._mcu_tmc._write_raw(0x7D, None, val)

        self.STATUS_MASK = _Mask()

    def pretty_format(self, reg_name, val):
        return "%s=%x" % (reg_name, val)


def make_real_pin_helper(mcu_tmc):
    """A real tmc4671.TMCVirtualPinHelper wired to fakes (no config parsing)."""
    helper = object.__new__(tmc4671_mod.TMCVirtualPinHelper)
    helper.printer = FakeHelperPrinter()
    helper.mcu_tmc = mcu_tmc
    helper.fields = FakeStatusFields(mcu_tmc)
    helper.current_helper = None
    helper.diag_pin = None
    helper.mcu_endstop = object()
    helper.status_mask = HOMING_MASK
    helper.running_status_mask = 0
    helper.homing_mask_active = False
    helper.homing_end_time = 0.
    helper._saved_velocity_limit = 0
    helper.name = "tmc4671_" + mcu_tmc.name
    return helper


class FakeHmove:
    def get_mcu_endstops(self):
        return []  # not the active endstop: skip current/velocity-limit changes


class FakeGcode:
    def __init__(self):
        self.msgs = []

    def register_command(self, name, fn, desc=""):
        pass

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeGcmd:
    class error(Exception):
        pass

    def __init__(self, params=None):
        self.msgs = []
        self._params = params or {}

    def get(self, key, default=None):
        return self._params.get(key, default)

    def get_float(self, key, default=None, minval=None, maxval=None):
        v = self._params.get(key, default)
        return None if v is None else float(v)

    def get_int(self, key, default=None, minval=None, maxval=None):
        v = self._params.get(key, default)
        return None if v is None else int(v)

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeConfig:
    class error(Exception):
        pass

    def __init__(self, printer, name, values):
        self._printer = printer
        self._name = name
        self._vals = values

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def get(self, key, default=None):
        return self._vals.get(key, default)

    def getchoice(self, key, choices, default):
        return choices[self._vals.get(key, default)]

    def getint(self, key, default=None, minval=None, maxval=None):
        return self._vals.get(key, default)

    def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
        return self._vals.get(key, default)

    def getboolean(self, key, default=False):
        return self._vals.get(key, default)

    def has_section(self, name):
        return name in self._vals.get("_sections", {})

    def getsection(self, name):
        return FakeConfig(self._printer, name, self._vals["_sections"][name])


def make_sync(run_current=2.5, live_limit_lsb=None, extra_cfg=None,
              follower_run_current=None, with_current_helper=True,
              leader_id=None, follower_id=None, diag_pins=None):
    """Build a position_equalizer TMC4671Sync against fake drivers.

    ``leader_id`` / ``follower_id`` override FakeMcuTmc identity kwargs
    (si_type, mtnpp, configured_mtnpp). ``diag_pins`` is a dict of
    driver section name -> diag_pin used when status_interlock is set.
    """
    log = []
    mcu = FakeMcu(log)
    lead_lim = round(run_current * 1e3 / SCALE)
    f_run = run_current if follower_run_current is None else follower_run_current
    foll_lim = round(f_run * 1e3 / SCALE)
    if live_limit_lsb is not None:
        lead_lim = foll_lim = live_limit_lsb
    leader_tmc = FakeMcuTmc("leader", mcu, log, lead_lim, **(leader_id or {}))
    follower_tmc = FakeMcuTmc("follower", mcu, log, foll_lim, **(follower_id or {}))
    leader = FakeDriver(1, leader_tmc,
                        FakeCurrentHelper(run_current) if with_current_helper else None)
    follower = FakeDriver(2, follower_tmc,
                          FakeCurrentHelper(f_run) if with_current_helper else None)
    printer = FakePrinter({
        "gcode": FakeGcode(),
        "toolhead": type("TH", (), {"wait_moves": lambda _s: None})(),
        "tmc4671 stepper_x": leader,
        "tmc4671 stepper_x1": follower,
    }, log)
    cfg = {
        "leader": "stepper_x",
        "follower": "stepper_x1",
        "sync_mode": "position_equalizer",
        "sync_rate": 1000,
        "ff_accel_ma_per_m_s2": 10.0,
        "ff_max_torque_ma": 1500.0,
    }
    cfg.update(extra_cfg or {})
    if diag_pins is None:
        diag_pins = {"tmc4671 stepper_x": "ouroboros_a:PE2",
                     "tmc4671 stepper_x1": "ouroboros_a:PA2"}
    cfg["_sections"] = {
        sec: ({"diag_pin": pin} if pin is not None else {})
        for sec, pin in diag_pins.items()
    }
    sync = ts.TMC4671Sync(FakeConfig(printer, "tmc4671_sync awd_a", cfg))
    sync.handle_mcu_identify()
    return sync, log, leader_tmc, follower_tmc


def config_ff_cmd(sync):
    cmds = [c for c in sync.leader.mcu_tmc.tmc_spi.spi.get_mcu().config_cmds
            if c.startswith("tmc4671_sync_config_ff")]
    assert len(cmds) == 1
    return dict(kv.split("=") for kv in cmds[0].split()[1:])


def sent(log, name):
    return [e for e in log if e[0] == "cmd" and e[1] == name]


# ---------------------------------------------------------------------------
# Finding 13: torque feedforward clamp = burst rating - PID_TORQUE_FLUX_LIMITS
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "burst_ma,drivers,expected",
    [
        (3500.0, [(1965, SCALE), (1965, SCALE)], BURST_LSB - 1965),  # 2.5 A limit
        (3500.0, [(1965, SCALE), (2200, SCALE)], BURST_LSB - 2200),  # worst driver wins
        (3500.0, [(BURST_LSB, SCALE)] * 2, 0),                        # limit == burst
        (3500.0, [(BURST_LSB + 1, SCALE)] * 2, 0),                    # limit just above
        (3500.0, [(5000, SCALE)] * 2, 0),                             # limit far above
        (3500.0, [(0, SCALE)] * 2, ts.FF_TORQUE_HW_CEILING_LSB),      # 2750 LSB ceiling
        (3500.0, [(None, SCALE), (1965, SCALE)], 0),                  # unknown limit
        (3500.0, [], 0),                                              # no drivers
        (0.0, [(0, SCALE)], 0),                                       # zero burst
        (3500.0, [(1965, SCALE), (1000, 2.0)], 1750 - 1000),          # per-driver scale
    ],
)
def test_ff_torque_headroom_lsb(burst_ma, drivers, expected):
    assert ts.calc_ff_torque_headroom_lsb(burst_ma, drivers) == expected


def test_ff_torque_headroom_rejects_negative_burst():
    with pytest.raises(ValueError):
        ts.calc_ff_torque_headroom_lsb(-1.0, [(0, SCALE)])


def test_limit_plus_clamped_ff_never_exceeds_burst():
    """Sweep limits and requested clamps: limit + clamp stays under the burst."""
    for burst_ma in (3500.0, 3000.0, 2501.3):
        for scale in (SCALE, 1.0, 2.5):
            for limit_lsb in range(0, 4000, 7):
                headroom = ts.calc_ff_torque_headroom_lsb(
                    burst_ma, [(limit_lsb, scale), (limit_lsb // 2, scale)])
                for requested in (0, 100, 1179, 2750):
                    clamp = min(requested, headroom)
                    assert clamp >= 0
                    if clamp > 0:
                        assert (limit_lsb + clamp) * scale <= burst_ma + 1e-9


def test_config_time_clamp_uses_configured_run_current():
    # 2.5 A run current -> 1965 LSB limit -> 786 LSB (~1000 mA) of headroom,
    # below the requested 1500 mA (1179 LSB).
    sync, _log, _l, _f = make_sync(run_current=2.5)
    ff = config_ff_cmd(sync)
    assert int(ff["max_torque_lsb"]) == BURST_LSB - 1965 == 786
    assert int(ff["accel_gain_q16"]) > 0
    assert sync.ff_max_torque_lsb == 786
    # A trim is applied, not refused, and SYNC_START says so.
    gcmd = FakeGcmd()
    sync.cmd_SYNC_START(gcmd)
    assert sync._is_sync_active
    assert any("trimmed to 1000 mA (of 1500 mA requested)" in m for m in gcmd.msgs)


def test_requested_clamp_below_headroom_is_kept():
    sync, _log, _l, _f = make_sync(run_current=1.0, extra_cfg={"ff_max_torque_ma": 500.0})
    assert sync.ff_max_torque_lsb == round(500.0 / SCALE)


def test_feedforward_stays_off_by_default():
    sync, _log, _l, _f = make_sync(run_current=2.5, extra_cfg={"ff_accel_ma_per_m_s2": 0.0})
    ff = config_ff_cmd(sync)
    assert int(ff["accel_gain_q16"]) == 0 and int(ff["vel_gain_q16"]) == 0


@pytest.mark.parametrize(
    "run_current",
    [
        BURST_LSB * SCALE / 1e3,  # limit register == burst (2751 LSB)
        3.5,                      # 2752 LSB, just above the burst rating
        4.0,                      # far above
    ],
)
def test_limit_at_or_above_burst_refuses_torque_feedforward(run_current):
    sync, log, _l, follower_tmc = make_sync(run_current=run_current)
    # Config time: nothing armed yet, the MCU is sent the torque term off.
    ff = config_ff_cmd(sync)
    assert int(ff["max_torque_lsb"]) == 0
    assert int(ff["accel_gain_q16"]) == 0  # torque term fully off, no 0xE5 writes

    # SYNC_START refuses instead of running with torque FF silently off, and
    # changes nothing first.
    log.clear()
    with pytest.raises(FakeGcmd.error) as exc:
        sync.cmd_SYNC_START(FakeGcmd())
    msg = str(exc.value)
    assert "not started: torque feedforward refused" in msg
    assert "Leader 'stepper_x' has a torque limit" in msg and "leaves no room" in msg
    assert "ACCEL_FF=0" in msg
    assert not sync._is_sync_active
    assert [e for e in log if e[0] in ("cmd", "reg_write", "raw_write")] == []
    assert follower_tmc.fields["MODE_MOTION"] == 3

    dump = FakeGcmd()
    sync.cmd_DUMP_TMC4671_SYNC(dump)
    assert "clamp=+/-0mA" in dump.msgs[0]

    # With torque feedforward turned off the same start goes ahead.
    sync.cmd_SYNC_TUNE(FakeGcmd({"ACCEL_FF": 0.0}))
    sync.cmd_SYNC_START(FakeGcmd())
    assert sync._is_sync_active


def test_refusal_names_the_driver_with_no_room():
    sync, _log, _l, _f = make_sync(run_current=2.5, follower_run_current=3.5)
    with pytest.raises(FakeGcmd.error, match="Follower 'stepper_x1' has a torque limit"):
        sync.cmd_SYNC_START(FakeGcmd())


def test_ff_max_ma_zero_is_not_a_refusal():
    # FF_MAX_MA=0 already asks for no torque feedforward, so there is nothing
    # to refuse even when the limit is at the burst rating.
    sync, _log, _l, _f = make_sync(run_current=3.5, extra_cfg={"ff_max_torque_ma": 0.0})
    sync.cmd_SYNC_START(FakeGcmd())
    assert sync._is_sync_active and sync.ff_accel_gain_q16 == 0


def test_sync_tune_refuses_torque_feedforward_with_no_room():
    sync, log, _l, _f = make_sync(run_current=3.5, extra_cfg={"ff_accel_ma_per_m_s2": 0.0})
    log.clear()
    with pytest.raises(FakeGcmd.error, match="torque feedforward refused"):
        sync.cmd_SYNC_TUNE(FakeGcmd({"ACCEL_FF": 10.0, "VEL_FF": 1.0}))
    # Rolled back: the host still matches what the MCU runs, nothing was sent.
    assert sync.ff_accel_ma_per_m_s2 == 0.0 and sync.ff_velocity_gain == 0.0
    assert sent(log, "tmc4671_sync_config_ff") == []
    # Velocity feedforward alone is fine.
    sync.cmd_SYNC_TUNE(FakeGcmd({"VEL_FF": 1.0}))
    assert sync.ff_vel_gain_q16 > 0 and sync.ff_accel_gain_q16 == 0


def test_unknown_limits_give_zero_feedforward():
    sync, _log, _l, _f = make_sync(with_current_helper=False)
    # Configured limits unknown at config time -> no torque feedforward.
    assert sync.ff_max_torque_lsb == 0 and sync.ff_accel_gain_q16 == 0


def test_sync_tune_cannot_raise_clamp_above_headroom():
    sync, log, _l, _f = make_sync(run_current=2.5)
    sync.cmd_SYNC_TUNE(FakeGcmd({"FF_MAX_MA": 3500.0}))
    assert sync.ff_max_torque_lsb == 786
    assert sent(log, "tmc4671_sync_config_ff")[-1][2][5] == 786


def test_sync_start_rereads_live_limit_before_starting():
    # Configured 2.0 A (1572 LSB), but the live register holds 2200 LSB.
    sync, log, _l, _f = make_sync(run_current=2.0, live_limit_lsb=2200)
    assert sync.ff_max_torque_lsb == min(1179, BURST_LSB - 1572)
    sync.cmd_SYNC_START(FakeGcmd())
    names = [e[1] for e in log if e[0] == "cmd"]
    i_ff = len(names) - 1 - names[::-1].index("tmc4671_sync_config_ff")
    assert i_ff < names.index("tmc4671_sync_start")
    assert sent(log, "tmc4671_sync_config_ff")[-1][2][5] == BURST_LSB - 2200 == 551


def test_runtime_limit_raise_reduces_clamp_before_the_write():
    sync, log, leader_tmc, follower_tmc = make_sync(run_current=2.5)
    sync.cmd_SYNC_START(FakeGcmd())
    assert sync.ff_max_torque_lsb == 786
    log.clear()

    # SET_TMC_CURRENT-style write through the wrapped set_register.
    sync.follower.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", 2500)
    kinds = [(e[0], e[1]) for e in log]
    i_ff = kinds.index(("cmd", "tmc4671_sync_config_ff"))
    i_barrier = kinds.index(("cmd", "tmc4671_sync_status"))
    i_pause = [k[0] for k in kinds].index("pause")
    i_write = kinds.index(("reg_write", "follower"))
    assert i_ff < i_barrier < i_pause < i_write
    assert sent(log, "tmc4671_sync_config_ff")[0][2][5] == BURST_LSB - 2500 == 251
    assert sync.ff_max_torque_lsb == 251
    assert follower_tmc.regs["PID_TORQUE_FLUX_LIMITS"] == 2500
    # The barrier read must not lose the ISR max telemetry.
    dump = FakeGcmd()
    sync.cmd_DUMP_TMC4671_SYNC(dump)
    assert sync._isr_max_carry == 0


def test_runtime_limit_drop_raises_clamp_only_after_the_write():
    sync, log, leader_tmc, follower_tmc = make_sync(run_current=2.5)
    sync.cmd_SYNC_START(FakeGcmd())
    sync.follower.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", 2500)
    assert sync.ff_max_torque_lsb == 251
    log.clear()

    # FieldProxy-style raw write (CurrentHelper.set_current / homing current).
    sync.follower.mcu_tmc._write_raw(ts.REG_PID_TORQUE_FLUX_LIMITS, None, 1965)
    kinds = [(e[0], e[1]) for e in log]
    i_write = kinds.index(("raw_write", "follower"))
    i_ff = kinds.index(("cmd", "tmc4671_sync_config_ff"))
    assert i_write < i_ff
    assert ("cmd", "tmc4671_sync_status") not in kinds  # no settle needed to raise
    assert sync.ff_max_torque_lsb == 786


def test_runtime_limit_write_to_burst_turns_feedforward_off():
    sync, log, leader_tmc, _f = make_sync(run_current=2.5)
    sync.cmd_SYNC_START(FakeGcmd())
    log.clear()
    # Mid-sync the limit write is not refused: the trim is re-applied (to 0),
    # and the console is told.
    sync.leader.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", BURST_LSB)
    ff = sent(log, "tmc4671_sync_config_ff")[0][2]
    assert ff[2] == 0 and ff[5] == 0  # accel gain and clamp both zero
    assert sync.ff_max_torque_lsb == 0
    assert leader_tmc.regs["PID_TORQUE_FLUX_LIMITS"] == BURST_LSB
    gcode_msgs = sync.printer.lookup_object("gcode").msgs
    assert len(gcode_msgs) == 1 and "switched off during sync" in gcode_msgs[0]
    # A second write while already off does not repeat the message.
    sync.leader.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", BURST_LSB + 1)
    assert len(gcode_msgs) == 1
    # SYNC_TUNE refuses until torque feedforward is turned off.
    with pytest.raises(FakeGcmd.error, match="torque feedforward refused"):
        sync.cmd_SYNC_TUNE(FakeGcmd({"BANDWIDTH": 2.0}))
    sync.cmd_SYNC_TUNE(FakeGcmd({"ACCEL_FF": 0.0}))
    assert sync.ff_accel_gain_q16 == 0


def test_other_register_writes_are_not_intercepted():
    sync, log, leader_tmc, _f = make_sync(run_current=2.5)
    sync.cmd_SYNC_START(FakeGcmd())
    log.clear()
    sync.leader.mcu_tmc.set_register("PID_TORQUE_FLUX_TARGET", 5)
    sync.leader.mcu_tmc._write_raw(0x64, None, 5)
    assert [e[0] for e in log] == ["reg_write", "raw_write"]


# ---------------------------------------------------------------------------
# Finding 14a: refuse to arm on a reset or unidentified TMC4671
# ---------------------------------------------------------------------------


def test_check_driver_identity_accepts_configured_chip():
    assert ts.check_driver_identity("x", SI_TYPE, MTNPP_OUROBOROS, MTNPP_OUROBOROS) == []


@pytest.mark.parametrize(
    "si_type,live,expected,needle",
    [
        (0x00000000, MTNPP_OUROBOROS, MTNPP_OUROBOROS, "CHIPINFO_SI_TYPE reads 0x00000000"),
        (0xFFFFFFFF, MTNPP_OUROBOROS, MTNPP_OUROBOROS, "not responding"),
        (SI_TYPE, ts.MOTOR_TYPE_N_POLE_PAIRS_RESET, MTNPP_OUROBOROS, "power-on reset value"),
        (SI_TYPE, 0x00020004, MTNPP_OUROBOROS, "N_POLE_PAIRS 4) but 0x00020032"),
        (SI_TYPE, MTNPP_OUROBOROS, None, "not known"),
    ],
)
def test_check_driver_identity_reports_problems(si_type, live, expected, needle):
    problems = ts.check_driver_identity("stepper_x", si_type, live, expected)
    assert len(problems) == 1 and needle in problems[0]
    assert problems[0].startswith("stepper_x:")


def _assert_refused_without_side_effects(sync, log, follower_tmc, needle):
    with pytest.raises(FakePrinter.command_error) as exc:
        sync.cmd_SYNC_START(FakeGcmd())
    assert "refused to start" in str(exc.value) and needle in str(exc.value)
    assert not sync._is_sync_active
    names = [e[1] for e in log if e[0] == "cmd"]
    assert "tmc4671_sync_start" not in names
    assert not [e for e in log if e[0] in ("reg_write", "raw_write")]
    assert follower_tmc.fields["MODE_MOTION"] == 3


def test_sync_start_refuses_after_follower_chip_reset():
    sync, log, _l, follower_tmc = make_sync(
        follower_id={"mtnpp": ts.MOTOR_TYPE_N_POLE_PAIRS_RESET})
    log.clear()
    _assert_refused_without_side_effects(sync, log, follower_tmc, "Follower 'stepper_x1': MOTOR_TYPE_N_POLE_PAIRS")


def test_sync_start_refuses_unidentified_leader():
    sync, log, _l, follower_tmc = make_sync(leader_id={"si_type": 0})
    log.clear()
    _assert_refused_without_side_effects(sync, log, follower_tmc, "Leader 'stepper_x': CHIPINFO_SI_TYPE")


def test_sync_start_refuses_mismatched_motor_pair():
    sync, log, _l, follower_tmc = make_sync(
        follower_id={"mtnpp": 0x00020064, "configured_mtnpp": 0x00020064})
    log.clear()
    _assert_refused_without_side_effects(sync, log, follower_tmc, "matched motors")


def test_sync_start_refuses_when_configured_value_unknown():
    sync, log, _l, follower_tmc = make_sync(leader_id={"configured_mtnpp": None})
    log.clear()
    _assert_refused_without_side_effects(sync, log, follower_tmc, "not known")


def test_sync_start_passes_identity_check_on_good_chips():
    sync, log, _l, _f = make_sync()
    sync.cmd_SYNC_START(FakeGcmd())
    assert sync._is_sync_active
    assert "tmc4671_sync_start" in [e[1] for e in log if e[0] == "cmd"]


def test_identity_check_ignores_undefined_top_byte():
    # MOTOR_TYPE_N_POLE_PAIRS bits 31:24 are not defined; a set top byte on
    # either chip is neither a reset nor a leader/follower mismatch.
    assert ts.check_driver_identity(
        "x", SI_TYPE, 0xAB000000 | MTNPP_OUROBOROS, MTNPP_OUROBOROS) == []
    sync, _log, _l, _f = make_sync(leader_id={"mtnpp": 0xAB000000 | MTNPP_OUROBOROS})
    sync.cmd_SYNC_START(FakeGcmd())
    assert sync._is_sync_active


def test_chip_check_0_skips_the_identity_check_and_says_so():
    sync, log, _l, _f = make_sync(
        leader_id={"si_type": 0},
        follower_id={"mtnpp": ts.MOTOR_TYPE_N_POLE_PAIRS_RESET})
    with pytest.raises(FakePrinter.command_error):
        sync.cmd_SYNC_START(FakeGcmd())
    gcmd = FakeGcmd({"CHIP_CHECK": 0})
    sync.cmd_SYNC_START(gcmd)
    assert sync._is_sync_active
    assert any("CHIP_CHECK=0" in m for m in gcmd.msgs)


# ---------------------------------------------------------------------------
# Finding 14b: STATUS_MASK switching and STATUS-pin interlock (host side)
# ---------------------------------------------------------------------------

FAULT = ts.STATUS_FAULT_MASK_ADC_I_CLIPPED


def test_fault_mask_is_adc_i_clipped_bit_26():
    assert FAULT == 1 << 26
    regs_fields = tmc4671_mod.Fields["STATUS_FLAGS"]
    assert regs_fields["ADC_I_CLIPPED"] == FAULT


def test_pin_helper_restores_running_mask_after_homing():
    tmc = FakeMcuTmc("leader", FakeMcu([]), [], 1965)
    helper = make_real_pin_helper(tmc)
    # Default behaviour unchanged: homing end restores 0.
    helper.handle_homing_move_begin(FakeHmove())
    assert tmc.regs["STATUS_MASK"] == HOMING_MASK and helper.homing_mask_active
    helper.handle_homing_move_end(FakeHmove())
    assert tmc.regs["STATUS_MASK"] == 0 and not helper.homing_mask_active

    helper.set_running_status_mask(FAULT)
    assert tmc.regs["STATUS_MASK"] == FAULT
    helper.handle_homing_move_begin(FakeHmove())
    assert tmc.regs["STATUS_MASK"] == HOMING_MASK
    # Changing the running mask mid-homing is deferred to homing end.
    helper.set_running_status_mask(0)
    assert tmc.regs["STATUS_MASK"] == HOMING_MASK
    helper.set_running_status_mask(FAULT)
    helper.printer.reactor.now = 42.0
    helper.handle_homing_move_end(FakeHmove())
    assert tmc.regs["STATUS_MASK"] == FAULT
    assert helper.homing_end_time == 42.0


def test_set_running_mask_clears_flags_around_the_write():
    log = []
    tmc = FakeMcuTmc("leader", FakeMcu(log), log, 1965)
    tmc.regs["STATUS_FLAGS"] = FAULT  # stale latched flag
    helper = make_real_pin_helper(tmc)
    helper.set_running_status_mask(FAULT)
    assert [e[0] for e in log] == ["reg_write", "raw_write", "reg_write"]
    assert log[0][2:] == ("STATUS_FLAGS", 0) and log[2][2:] == ("STATUS_FLAGS", 0)
    assert tmc.regs["STATUS_FLAGS"] == 0


def make_interlock_sync(**kw):
    sync, log, ltmc, ftmc = make_sync(extra_cfg={"status_interlock": True}, **kw)
    buttons = sync.printer.objs["buttons"]
    return sync, log, ltmc, ftmc, buttons


def test_interlock_is_off_by_default():
    sync, log, ltmc, ftmc = make_sync()
    assert sync.printer.objs["buttons"].callbacks == {}
    sync.cmd_SYNC_START(FakeGcmd())
    assert ltmc.regs["STATUS_MASK"] == 0 and ftmc.regs["STATUS_MASK"] == 0


def test_interlock_needs_diag_pin_on_both_drivers():
    with pytest.raises(FakeConfig.error):
        make_sync(extra_cfg={"status_interlock": True},
                  diag_pins={"tmc4671 stepper_x": "ouroboros_a:PE2",
                             "tmc4671 stepper_x1": None})


def test_interlock_shares_the_homing_diag_pin():
    sync, _log, _l, _f, buttons = make_interlock_sync()
    pins = sync.printer.objs["pins"]
    assert pins.multi_use == ["ouroboros_a:PE2", "ouroboros_a:PA2"]
    assert set(buttons.callbacks) == {"ouroboros_a:PE2", "ouroboros_a:PA2"}


def test_interlock_arms_on_start_and_trips_on_status_pin():
    sync, _log, ltmc, ftmc, buttons = make_interlock_sync()
    # Pin edges before SYNC_START are ignored.
    buttons.callbacks["ouroboros_a:PA2"](11.0, 1)
    buttons.callbacks["ouroboros_a:PA2"](11.1, 0)
    assert sync.printer.shutdown_msgs == []

    sync.cmd_SYNC_START(FakeGcmd())
    assert ltmc.regs["STATUS_MASK"] == FAULT and ftmc.regs["STATUS_MASK"] == FAULT
    assert sync._status_interlock_armed

    buttons.callbacks["ouroboros_a:PA2"](12.0, 1)
    assert len(sync.printer.shutdown_msgs) == 1
    assert "stepper_x1" in sync.printer.shutdown_msgs[0]
    assert "ADC_I_CLIPPED" in sync.printer.shutdown_msgs[0]


def test_interlock_ignores_release_edges():
    sync, _log, _l, _f, buttons = make_interlock_sync()
    sync.cmd_SYNC_START(FakeGcmd())
    buttons.callbacks["ouroboros_a:PE2"](12.0, 0)
    assert sync.printer.shutdown_msgs == []


def test_interlock_disarms_and_restores_mask_on_stop():
    sync, _log, ltmc, ftmc, buttons = make_interlock_sync()
    sync.cmd_SYNC_START(FakeGcmd())
    sync.cmd_SYNC_STOP(FakeGcmd())
    assert ltmc.regs["STATUS_MASK"] == 0 and ftmc.regs["STATUS_MASK"] == 0
    assert not sync._status_interlock_armed
    buttons.callbacks["ouroboros_a:PE2"](20.0, 1)
    assert sync.printer.shutdown_msgs == []


def test_interlock_ignores_homing_and_restores_fault_mask_after():
    sync, _log, ltmc, _f, buttons = make_interlock_sync()
    sync.cmd_SYNC_START(FakeGcmd())
    helper = sync.leader.virtual_pin_helper
    helper.handle_homing_move_begin(FakeHmove())
    assert ltmc.regs["STATUS_MASK"] == HOMING_MASK
    buttons.callbacks["ouroboros_a:PE2"](13.0, 1)  # homing stall = endstop trigger
    assert sync.printer.shutdown_msgs == []
    helper.printer.reactor.now = 13.5
    helper.handle_homing_move_end(FakeHmove())
    assert ltmc.regs["STATUS_MASK"] == FAULT  # running mask, not 0
    buttons.callbacks["ouroboros_a:PE2"](13.52, 0)
    # A real fault well after homing still trips.
    buttons.callbacks["ouroboros_a:PE2"](14.0, 1)
    assert len(sync.printer.shutdown_msgs) == 1


def test_late_homing_edge_is_rechecked_not_tripped():
    sync, _log, _l, _f, buttons = make_interlock_sync()
    sync.cmd_SYNC_START(FakeGcmd())
    helper = sync.leader.virtual_pin_helper
    helper.handle_homing_move_begin(FakeHmove())
    helper.printer.reactor.now = 13.5
    helper.handle_homing_move_end(FakeHmove())
    # Edge reported inside the grace window after homing ended.
    buttons.callbacks["ouroboros_a:PE2"](13.51, 1)
    assert sync.printer.shutdown_msgs == []
    buttons.callbacks["ouroboros_a:PE2"](13.52, 0)  # it was the homing mask
    sync.printer.reactor.run_timers_until(13.6)
    assert sync.printer.shutdown_msgs == []


def test_latched_fault_inside_grace_window_trips_on_recheck():
    sync, _log, _l, _f, buttons = make_interlock_sync()
    sync.cmd_SYNC_START(FakeGcmd())
    helper = sync.leader.virtual_pin_helper
    helper.handle_homing_move_begin(FakeHmove())
    helper.printer.reactor.now = 13.5
    helper.handle_homing_move_end(FakeHmove())
    buttons.callbacks["ouroboros_a:PE2"](13.51, 1)  # stays asserted
    assert sync.printer.shutdown_msgs == []
    sync.printer.reactor.run_timers_until(13.5 + ts.STATUS_HOMING_GRACE_S + 0.02)
    assert len(sync.printer.shutdown_msgs) == 1


def test_interlock_rolls_back_when_arming_fails_midway():
    sync, log, ltmc, ftmc, _b = make_interlock_sync()

    def failing(mask):
        raise RuntimeError("injected SPI failure on follower STATUS_MASK")

    # Leader arms first, then the follower write fails.
    sync.follower.virtual_pin_helper.set_running_status_mask = failing
    with pytest.raises(RuntimeError):
        sync.cmd_SYNC_START(FakeGcmd())
    assert not sync._status_interlock_armed and not sync._is_sync_active
    assert ltmc.regs["STATUS_MASK"] == 0  # leader restored by the rollback
    assert ("cmd", "tmc4671_sync_stop", [sync.sync_oid]) in log


def test_interlock_refuses_when_status_pin_reads_stuck_asserted():
    """Inverted diag_pin polarity reads as permanently asserted: no edge would
    ever arrive, so SYNC_START must refuse instead of running unprotected."""
    sync, log, ltmc, ftmc, buttons = make_interlock_sync()
    buttons.callbacks["ouroboros_a:PE2"](5.0, 1)  # idle level, before start
    with pytest.raises(FakePrinter.command_error) as exc:
        sync.cmd_SYNC_START(FakeGcmd())
    assert "wrong polarity" in str(exc.value) and "stepper_x" in str(exc.value)
    assert not sync._status_interlock_armed and not sync._is_sync_active
    assert ltmc.regs["STATUS_MASK"] == 0 and ftmc.regs["STATUS_MASK"] == 0
    assert ("cmd", "tmc4671_sync_stop", [sync.sync_oid]) in log
    assert sync.printer.shutdown_msgs == []


def test_status_edge_during_arming_is_not_dropped():
    sync, _log, ltmc, _f, buttons = make_interlock_sync()
    orig = sync.follower.virtual_pin_helper.set_running_status_mask

    def arm_and_clip(mask):
        orig(mask)
        if mask:
            # The follower clips while SYNC_START is still arming.
            buttons.callbacks["ouroboros_a:PA2"](12.0, 1)

    sync.follower.virtual_pin_helper.set_running_status_mask = arm_and_clip
    with pytest.raises(FakePrinter.command_error):
        sync.cmd_SYNC_START(FakeGcmd())
    assert len(sync.printer.shutdown_msgs) == 1
    assert "stepper_x1" in sync.printer.shutdown_msgs[0]


def test_stale_homing_assertion_gets_grace_before_stuck_check():
    """SYNC_START right after a homing stall: the release edge is still in
    flight, so arming waits out the grace window instead of refusing."""
    sync, _log, _l, _f, buttons = make_interlock_sync()
    helper = sync.leader.virtual_pin_helper
    helper.handle_homing_move_begin(FakeHmove())
    buttons.callbacks["ouroboros_a:PE2"](9.9, 1)  # homing stall triggered STATUS
    helper.printer.reactor.now = 10.0
    helper.handle_homing_move_end(FakeHmove())
    reactor = sync.printer.reactor
    reactor.now = 10.001
    # The release report arrives while SYNC_START waits.
    reactor.pause_hooks = [lambda now: buttons.callbacks["ouroboros_a:PE2"](10.003, 0)]
    sync.cmd_SYNC_START(FakeGcmd())
    assert sync._status_interlock_armed and sync.printer.shutdown_msgs == []


# ---------------------------------------------------------------------------
# Velocity-scheduled field weakening (0x65[15:0]) & vector burst safety
# ---------------------------------------------------------------------------


def test_calc_field_weakening_params_nominal_and_validation():
    assert ts.calc_field_weakening_params(1000) == (0, 0, 0)
    knee, slope, max_lsb = ts.calc_field_weakening_params(
        sync_rate=1000,
        vel_knee_mm_s=500.0,
        full_vel_mm_s=1000.0,
        max_flux_ma=1000.0,
        rotation_distance=40.0,
        current_scale_ma_lsb=SCALE,
    )
    assert knee == round(500.0 * 65536.0 / 40.0 / 1000.0)
    assert max_lsb == round(1000.0 / SCALE)
    assert slope > 0
    # 1500 mA hard ceiling
    _, _, cap_lsb = ts.calc_field_weakening_params(
        1000, 500.0, 1000.0, 1500.0, 40.0, SCALE
    )
    assert cap_lsb == ts.FW_FLUX_HW_CEILING_LSB
    with pytest.raises(ValueError):
        ts.calc_field_weakening_params(1000, 0.0, 1000.0, 500.0)
    with pytest.raises(ValueError):
        ts.calc_field_weakening_params(1000, 800.0, 800.0, 500.0)
    with pytest.raises(ValueError):
        ts.calc_field_weakening_params(1000, 500.0, 1000.0, 1600.0)


def test_vector_burst_headroom_with_field_weakening():
    """Vector stator current sqrt((limit + torque_ff)^2 + flux_ff^2) never
    exceeds motor_burst_current_ma across all limits, scales, and FW levels."""
    for burst_ma in (3500.0, 3000.0):
        for scale in (SCALE, 1.0):
            for limit_lsb in range(0, 3000, 97):
                drivers = [(limit_lsb, scale), (limit_lsb // 2, scale)]
                fw_room = ts.calc_fw_flux_headroom_lsb(burst_ma, drivers)
                for req_fw in (0, 400, 900, 1179):
                    fw_clamp = min(req_fw, fw_room)
                    trq_room = ts.calc_ff_torque_headroom_lsb(
                        burst_ma, drivers, flux_offset_lsb=fw_clamp
                    )
                    for req_trq in (0, 500, 1179, 2750):
                        trq_clamp = min(req_trq, trq_room)
                        if fw_clamp > 0 or trq_clamp > 0:
                            vec_ma = math.hypot(limit_lsb + trq_clamp, fw_clamp) * scale
                            assert vec_ma <= burst_ma + 1e-6


def test_field_weakening_config_tune_refusal_and_runtime_limit_guard():
    # 1) 2.5 A run current + 1000 mA FW trims torque FF headroom from 786 -> 671 LSB
    sync, log, leader_tmc, _follower = make_sync(
        run_current=2.5,
        extra_cfg={
            "ff_accel_ma_per_m_s2": 12.0,
            "ff_max_torque_ma": 1000.0,
            "ff_field_weakening_vel_mm_s": 500.0,
            "ff_field_weakening_full_vel_mm_s": 1000.0,
            "ff_field_weakening_max_ma": 1000.0,
        },
    )
    assert sync.fw_max_flux_lsb == round(1000.0 / SCALE) == 786
    expected_q_budget = math.isqrt(BURST_LSB * BURST_LSB - 786 * 786)
    assert sync.ff_max_torque_lsb == expected_q_budget - 1965 == 671
    gcmd = FakeGcmd()
    sync.cmd_SYNC_START(gcmd)
    assert any("with 1000 mA field weakening" in m for m in gcmd.msgs)
    assert sent(log, "tmc4671_sync_config_fw")[-1][2][3] == 786

    dump = FakeGcmd()
    sync.cmd_DUMP_TMC4671_SYNC(dump)
    assert "Field Weakening: knee=500mm/s full=1000mm/s clamp=-1000mA" in dump.msgs[0]

    # 2) Runtime limit raise to 3.4 A (2673 LSB) shrinks FW headroom below 786 LSB
    #    and sends tmc4671_sync_config_fw BEFORE the 0x5E write!
    log.clear()
    leader_tmc.set_register("PID_TORQUE_FLUX_LIMITS", 2673)
    fw_cmds = sent(log, "tmc4671_sync_config_fw")
    assert fw_cmds
    new_fw_room = math.isqrt(BURST_LSB * BURST_LSB - 2673 * 2673)
    assert sync.fw_max_flux_lsb == new_fw_room < 786
    assert fw_cmds[0][2][3] == new_fw_room
    # Ensure config_fw occurred before reg_write of 0x5E
    idx_fw = next(i for i, e in enumerate(log) if e[0] == "cmd" and e[1] == "tmc4671_sync_config_fw")
    idx_wr = next(i for i, e in enumerate(log) if e[0] == "reg_write" and e[2] == "PID_TORQUE_FLUX_LIMITS")
    assert idx_fw < idx_wr

    # 3) At 3.5 A (zero headroom), SYNC_START and SYNC_TUNE refuse FW and roll back
    sync2, log2, _l2, _f2 = make_sync(
        run_current=3.5,
        extra_cfg={
            "ff_accel_ma_per_m_s2": 0.0,
            "ff_field_weakening_vel_mm_s": 500.0,
            "ff_field_weakening_full_vel_mm_s": 1000.0,
            "ff_field_weakening_max_ma": 800.0,
        },
    )
    with pytest.raises(FakeGcmd.error, match="field weakening refused"):
        sync2.cmd_SYNC_START(FakeGcmd())
    sync2.cmd_SYNC_TUNE(FakeGcmd({"FW_MAX_MA": 0.0}))
    sync2.cmd_SYNC_START(FakeGcmd())
    assert sync2._is_sync_active
    log2.clear()
    with pytest.raises(FakeGcmd.error, match="field weakening refused"):
        sync2.cmd_SYNC_TUNE(FakeGcmd({"FW_VEL": 500.0, "FW_FULL_VEL": 1000.0, "FW_MAX_MA": 600.0}))
    assert sync2.ff_field_weakening_max_ma == 0.0
    assert sent(log2, "tmc4671_sync_config_fw") == []

    # 4) Regression: config-time FW > 0 followed by SYNC_TUNE PRESET=baseline
    #    BEFORE SYNC_START must still send tmc4671_sync_config_fw(..., 0) to zero MCU!
    sync3, log3, _l3, _f3 = make_sync(
        run_current=2.5,
        extra_cfg={
            "ff_accel_ma_per_m_s2": 0.0,
            "ff_field_weakening_vel_mm_s": 500.0,
            "ff_field_weakening_full_vel_mm_s": 1000.0,
            "ff_field_weakening_max_ma": 800.0,
        },
    )
    assert sync3._fw_sent_nonzero is True
    log3.clear()
    sync3.cmd_SYNC_TUNE(FakeGcmd({"PRESET": "baseline"}))
    fw_sent3 = sent(log3, "tmc4671_sync_config_fw")
    assert len(fw_sent3) == 1 and fw_sent3[0][2][3] == 0
    assert sync3._fw_sent_nonzero is False


def test_48v_dq_field_weakening_lifts_speed_and_torque_ceiling():
    """Verify via compiled scripts/sim_awd_corexy.py DQ model that negative i_d
    substantially lifts available torque current on a 48 V 50-pole-pair hybrid
    stepper at high speed (1100 mm/s on 20T pulley)."""
    import ctypes
    import tempfile

    sim_path = pathlib.Path(__file__).parents[1] / "scripts" / "sim_awd_corexy.py"
    sim_spec = importlib.util.spec_from_file_location("sim_awd_fw_test", sim_path)
    sim_mod = importlib.util.module_from_spec(sim_spec)
    sim_spec.loader.exec_module(sim_mod)

    with tempfile.TemporaryDirectory() as td:
        lib = sim_mod._compile_sim_library(pathlib.Path(td))
        fn = lib.sim_dq_bus_limit_with_fw
        fn.argtypes = [ctypes.c_double] * 8
        fn.restype = ctypes.c_double

        # Ouroboros NEMA 17 50 pp, 1.2 ohm, 1.6 mH, kt=0.22 N*m/A, V_bus_eff=44 V
        # 20T pulley (40 mm/rev) at 1100 mm/s -> 27.5 rev/s -> 172.79 rad/s
        omega_mech = 2.0 * math.pi * (1100.0 / 40.0)
        iq_no_fw = fn(3.5, 0.0, omega_mech, 44.0, 1.2, 1.6e-3, 50.0, 0.22)
        iq_with_fw = fn(3.5, -1.5, omega_mech, 44.0, 1.2, 1.6e-3, 50.0, 0.22)
        # Without FW, 48 V bus clamps i_q well below 1.6 A; -1.5 A FW lifts it > 2.5 A (+80%+)
        assert iq_no_fw < 1.6
        assert iq_with_fw > 2.5
        assert iq_with_fw > 1.75 * iq_no_fw
        # Works identically for reverse rotation (-omega_mech, -i_q, STILL negative i_d!)
        iq_rev_no_fw = fn(-3.5, 0.0, -omega_mech, 44.0, 1.2, 1.6e-3, 50.0, 0.22)
        iq_rev_with_fw = fn(-3.5, -1.5, -omega_mech, 44.0, 1.2, 1.6e-3, 50.0, 0.22)
        assert iq_rev_with_fw == pytest.approx(-iq_with_fw, rel=1e-6)
        assert abs(iq_rev_with_fw) > 1.75 * abs(iq_rev_no_fw)
