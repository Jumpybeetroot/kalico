"""Safety interlocks in klippy/extras/tmc4671_sync.py (review findings 13 and 14).

Host-only tests with fake drivers; nothing here touches hardware.
"""

import importlib.util
import math
import pathlib

import pytest

MODULE_PATH = (
    pathlib.Path(__file__).parents[1] / "klippy" / "extras" / "tmc4671_sync.py"
)
spec = importlib.util.spec_from_file_location("tmc4671_sync_safety_under_test", MODULE_PATH)
ts = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ts)

SCALE = 1.272  # Ouroboros mA per torque LSB
BURST_LSB = math.floor(3500.0 / SCALE)  # 2751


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
    }

    def __init__(self, name, mcu, log, limit_lsb):
        self.name = name
        self.log = log
        self.tmc_spi = type("S", (), {"spi": type("P", (), {"get_mcu": lambda _s: mcu})()})()
        self.regs = {
            "STATUS_FLAGS": 0,
            "PID_POSITION_TARGET": 1000,
            "PID_POSITION_ACTUAL": 1000,
            "PID_TORQUE_FLUX_TARGET": 0,
            "PID_TORQUE_FLUX_LIMITS": limit_lsb,
        }
        self.fields = {"PID_POSITION_I": 0, "PID_VELOCITY_I": 0, "MODE_MOTION": 3}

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

    def get_spi_oid(self):
        return self._oid


class FakeReactor:
    def __init__(self, log):
        self.log = log

    def monotonic(self):
        return 10.0

    def pause(self, waketime):
        self.log.append(("pause", round(waketime - 10.0, 6)))

    def register_callback(self, cb):
        cb(0.0)


class FakePrinter:
    class command_error(Exception):
        pass

    def __init__(self, objs, log):
        self.objs = objs
        self.reactor = FakeReactor(log)

    def register_event_handler(self, name, fn):
        pass

    def lookup_object(self, name, default=None):
        if name in self.objs:
            return self.objs[name]
        if default is not None:
            return default
        raise KeyError(name)

    def get_reactor(self):
        return self.reactor


class FakeGcode:
    def register_command(self, name, fn, desc=""):
        pass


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


def make_sync(run_current=2.5, live_limit_lsb=None, extra_cfg=None,
              follower_run_current=None, with_current_helper=True):
    """Build a position_equalizer TMC4671Sync against fake drivers."""
    log = []
    mcu = FakeMcu(log)
    lead_lim = round(run_current * 1e3 / SCALE)
    f_run = run_current if follower_run_current is None else follower_run_current
    foll_lim = round(f_run * 1e3 / SCALE)
    if live_limit_lsb is not None:
        lead_lim = foll_lim = live_limit_lsb
    leader_tmc = FakeMcuTmc("leader", mcu, log, lead_lim)
    follower_tmc = FakeMcuTmc("follower", mcu, log, foll_lim)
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
def test_limit_at_or_above_burst_gives_zero_feedforward(run_current):
    sync, log, _l, _f = make_sync(run_current=run_current)
    ff = config_ff_cmd(sync)
    assert int(ff["max_torque_lsb"]) == 0
    assert int(ff["accel_gain_q16"]) == 0  # torque term fully off, no 0xE5 writes

    gcmd = FakeGcmd()
    sync.cmd_SYNC_START(gcmd)
    start_ff = sent(log, "tmc4671_sync_config_ff")[-1][2]
    assert start_ff[2] == 0 and start_ff[5] == 0
    assert any("torque feedforward disabled" in m for m in gcmd.msgs)

    dump = FakeGcmd()
    sync.cmd_DUMP_TMC4671_SYNC(dump)
    assert "clamp=+/-0mA" in dump.msgs[0]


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
    sync.leader.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", BURST_LSB)
    ff = sent(log, "tmc4671_sync_config_ff")[0][2]
    assert ff[2] == 0 and ff[5] == 0  # accel gain and clamp both zero
    assert sync.ff_max_torque_lsb == 0


def test_other_register_writes_are_not_intercepted():
    sync, log, leader_tmc, _f = make_sync(run_current=2.5)
    sync.cmd_SYNC_START(FakeGcmd())
    log.clear()
    sync.leader.mcu_tmc.set_register("PID_TORQUE_FLUX_TARGET", 5)
    sync.leader.mcu_tmc._write_raw(0x64, None, 5)
    assert [e[0] for e in log] == ["reg_write", "raw_write"]
