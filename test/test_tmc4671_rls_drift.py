"""Tests for ``klippy/extras/tmc4671_rls_drift.py`` (Phase 5C)."""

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


rls = _load("tmc4671_rls_drift_under_test", EXTRAS / "tmc4671_rls_drift.py")


# ----------------------------------------------------------------------
# Test doubles for Kalico runtime wiring
# ----------------------------------------------------------------------


class FakeGcmd:
    class error(Exception):
        pass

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
    def __init__(self, pos=(100.0, 120.0, 5.0, 0.0)):
        self.pos = list(pos)

    def get_position(self):
        return list(self.pos)


class FakeBeltFrequencyMap:
    def __init__(self):
        self.trim_calls = []

    def set_global_trim_pct(self, axis, trim_pct):
        self.trim_calls.append((axis, float(trim_pct)))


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
    def __init__(self, sync_objs=None, extra_objs=None, now=10.0):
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

    def getboolean(self, key, default=False):
        return bool(self._vals.get(key, default))

    def getint(self, key, default=0, minval=None, maxval=None):
        val = int(self._vals.get(key, default))
        if minval is not None and val < minval:
            raise self.error("%s below minval" % key)
        if maxval is not None and val > maxval:
            raise self.error("%s above maxval" % key)
        return val

    def getfloat(self, key, default=0.0, minval=None, maxval=None, above=None):
        val = float(self._vals.get(key, default))
        if above is not None and val <= above:
            raise self.error("%s must be above %s" % (key, above))
        if minval is not None and val < minval:
            raise self.error("%s below minval" % key)
        if maxval is not None and val > maxval:
            raise self.error("%s above maxval" % key)
        return val


def _make_synthetic_moves(
    true_df_pct,
    n_moves=50,
    noise_std_ma=15.0,
    true_fric_n=2.0,
    true_bias_ma=8.0,
    accel_mag_mm_s2=50000.0,
    vel_mag_mm_s=300.0,
    m_axis_kg=0.717,
    f_nom_hz=111.2,
    r_p_mm=6.3662,
    kt_nm_per_a=0.1556,
    motors_per_axis=4,
    seed=42,
):
    """Generate bidirectional accel/decel move samples with Gaussian noise."""
    rng = random.Random(seed)
    r_p_m = r_p_mm * 1e-3
    fric_ma = true_fric_n * r_p_m / (motors_per_axis * kt_nm_per_a) * 1000.0
    samples = []
    for i in range(n_moves):
        # Alternate forward/reverse and accel/decel so regressors are orthogonal
        a_sign = 1.0 if (i % 2 == 0) else -1.0
        v_sign = 1.0 if ((i // 2) % 2 == 0) else -1.0
        accel = a_sign * accel_mag_mm_s2
        vel = v_sign * vel_mag_mm_s
        sens = rls.compute_stretch_sensitivity_ma_per_pct(
            accel_mm_s2=accel,
            m_axis_kg=m_axis_kg,
            f_nom_hz=f_nom_hz,
            r_p=r_p_mm,
            kt_nm_per_a=kt_nm_per_a,
            motors_per_axis=motors_per_axis,
        )
        iq_ff = 400.0 * a_sign
        iq_resid = (
            sens * true_df_pct
            + fric_ma * math.tanh(vel / 5.0)
            + true_bias_ma
            + rng.gauss(0.0, noise_std_ma)
        )
        samples.append(
            {
                "accel_mm_s2": accel,
                "vel_mm_s": vel,
                "iq_meas_ma": iq_ff + iq_resid,
                "iq_ff_ma": iq_ff,
            }
        )
    return samples


# ----------------------------------------------------------------------
# Tests
# ----------------------------------------------------------------------


def test_default_shadow_mode_never_mutates_belt_map():
    belt_map = FakeBeltFrequencyMap()
    printer = FakePrinter(extra_objs={"belt_frequency_map": belt_map})
    cfg = FakeConfig(printer)
    extra = rls.load_config(cfg)
    printer.connect()

    assert extra.auto_trim is False
    st = extra.get_status()
    assert st["auto_trim"] is False
    assert st["shadow_mode"] is True
    assert st["deadband_pct"] == pytest.approx(1.5)
    assert st["max_trim_pct"] == pytest.approx(8.0)

    # Feed a clear -5.0% drift batch; proposed_trim_pct updates, but belt_map
    # MUST NOT be mutated in default shadow mode.
    batch = _make_synthetic_moves(true_df_pct=-5.0, n_moves=50, noise_std_ma=15.0)
    state_y = extra.process_move_batch("y", batch)
    assert abs(state_y["proposed_trim_pct"] - (-5.0)) < 1.0
    assert state_y["applied_trim_pct"] == 0.0
    assert belt_map.trim_calls == []


def test_opt_in_auto_trim_dispatches_bounded_trim():
    belt_map = FakeBeltFrequencyMap()
    printer = FakePrinter(extra_objs={"belt_frequency_map": belt_map})
    cfg = FakeConfig(printer, {"auto_trim": True})
    extra = rls.load_config(cfg)
    printer.connect()

    assert extra.auto_trim is True
    assert extra.get_status()["shadow_mode"] is False

    batch = _make_synthetic_moves(true_df_pct=-5.0, n_moves=50, noise_std_ma=10.0)
    state_y = extra.process_move_batch("y", batch)
    assert abs(state_y["applied_trim_pct"] - (-5.0)) < 1.0
    assert len(belt_map.trim_calls) == 1
    assert belt_map.trim_calls[0][0] == "y"
    assert abs(belt_map.trim_calls[0][1] - extra.estimators["y"].proposed_trim_pct) < 1e-9
    assert belt_map.trim_calls[0][1] == pytest.approx(state_y["proposed_trim_pct"], abs=1e-4)


def test_direct_update_with_explicit_sensitivity():
    est = rls.BeltDriftRLS(f_nom_hz=111.2, deadband_pct=1.5, max_trim_pct=8.0)
    rng = random.Random(77)
    for i in range(40):
        sign = 1.0 if (i % 2 == 0) else -1.0
        accel = sign * 50000.0
        vel = (1.0 if ((i // 2) % 2 == 0) else -1.0) * 250.0
        sens = sign * 6.0  # 6.0 mA per 1% df
        iq_resid = sens * (-3.5) + 25.0 * math.tanh(vel / 5.0) + 5.0 + rng.gauss(0.0, 10.0)
        est.update(accel, vel, iq_resid, stretch_accel_sensitivity_ma_per_pct=sens)
    assert abs(est.df_pct - (-3.5)) < 1.0
    assert abs(est.proposed_trim_pct - (-3.5)) < 1.0


@pytest.mark.parametrize("true_df_pct,seed", [(-5.0, 101), (+4.5, 202)])
def test_rls_converges_within_1pct_under_15ma_gaussian_noise(true_df_pct, seed):
    est = rls.BeltDriftRLS(
        f_nom_hz=111.2,
        m_axis_kg=0.717,
        r_p=6.3662,
        kt_nm_per_a=0.1556,
        motors_per_axis=4,
        lambda_=0.995,
        deadband_pct=1.5,
        max_trim_pct=8.0,
    )
    samples = _make_synthetic_moves(
        true_df_pct=true_df_pct,
        n_moves=50,
        noise_std_ma=15.0,
        true_fric_n=2.0,
        true_bias_ma=12.0,
        seed=seed,
    )
    state = est.process_move_batch(samples)

    assert state["updates"] == 50
    assert abs(state["df_pct"] - true_df_pct) <= 1.0
    assert abs(state["proposed_trim_pct"] - true_df_pct) <= 1.0
    expected_f = 111.2 * (1.0 + true_df_pct * 0.01)
    assert abs(state["estimated_freq_hz"] - expected_f) <= 1.2
    assert abs(state["fric_n"] - 2.0) < 0.6
    assert state["confidence"] > 0.7


@pytest.mark.parametrize("small_df_pct", [-0.8, 0.0, +0.8])
def test_deadband_holds_proposed_trim_zero_for_small_drift(small_df_pct):
    est = rls.BeltDriftRLS(deadband_pct=1.5, max_trim_pct=8.0)
    samples = _make_synthetic_moves(
        true_df_pct=small_df_pct,
        n_moves=50,
        noise_std_ma=10.0,
        seed=303,
    )
    state = est.process_move_batch(samples)
    assert abs(state["df_pct"]) < 1.5
    assert state["proposed_trim_pct"] == 0.0
    assert state["trimmed_freq_hz"] == pytest.approx(est.f_nom_hz)


@pytest.mark.parametrize("outlier_df_pct,expected_cap", [(-20.0, -8.0), (+20.0, +8.0)])
def test_clamp_bounds_extreme_outlier_inputs(outlier_df_pct, expected_cap):
    est = rls.BeltDriftRLS(deadband_pct=1.5, max_trim_pct=8.0)
    samples = _make_synthetic_moves(
        true_df_pct=outlier_df_pct,
        n_moves=40,
        noise_std_ma=5.0,
        seed=404,
    )
    state = est.process_move_batch(samples)
    assert state["proposed_trim_pct"] == pytest.approx(expected_cap)
    expected_trimmed_f = est.f_nom_hz * (1.0 + expected_cap * 0.01)
    assert state["trimmed_freq_hz"] == pytest.approx(expected_trimmed_f, rel=1e-4)


def test_gcode_commands_and_json_status_round_trip():
    sync_a = FakeTmc4671SyncStatusApi(leader_ma=120.0, follower_ma=118.0, ff_ma=100.0)
    printer = FakePrinter(sync_objs={"tmc4671_sync belt_a": sync_a})
    cfg = FakeConfig(printer)
    extra = rls.load_config(cfg)
    printer.connect()

    # All 4 G-code commands registered
    for cmd_name in (
        "RLS_DRIFT_ENABLE",
        "RLS_DRIFT_DISABLE",
        "RLS_DRIFT_STATUS",
        "RLS_DRIFT_RESET",
    ):
        assert cmd_name in printer.gcode.handlers

    # Feed data to Y axis
    batch = _make_synthetic_moves(true_df_pct=-4.5, n_moves=40, noise_std_ma=8.0)
    extra.process_move_batch("y", batch)

    # RLS_DRIFT_STATUS
    gcmd_status = FakeGcmd()
    printer.gcode.handlers["RLS_DRIFT_STATUS"](gcmd_status)
    assert len(gcmd_status.msgs) == 1
    assert "shadow_mode=True" in gcmd_status.msgs[0]
    assert "Y:" in gcmd_status.msgs[0]

    # JSON-serializable get_status() round-trip
    st = extra.get_status(printer.reactor.monotonic())
    encoded = json.dumps(st)
    decoded = json.loads(encoded)
    assert decoded["auto_trim"] is False
    assert decoded["shadow_mode"] is True
    assert decoded["sync_objects"] == ["belt_a"]
    assert decoded["axes"]["y"]["updates"] == 40
    assert decoded["axes"]["x"]["updates"] == 0

    # RLS_DRIFT_DISABLE
    gcmd_dis = FakeGcmd()
    printer.gcode.handlers["RLS_DRIFT_DISABLE"](gcmd_dis)
    assert extra.enabled is False
    assert extra.get_status()["active"] is False

    # RLS_DRIFT_ENABLE with updated deadband / max_trim / auto_trim=0
    gcmd_en = FakeGcmd({"AUTO_TRIM": 0, "DEADBAND": 2.0, "MAX_TRIM": 6.0})
    printer.gcode.handlers["RLS_DRIFT_ENABLE"](gcmd_en)
    assert extra.enabled is True
    assert extra.auto_trim is False
    assert extra.deadband_pct == pytest.approx(2.0)
    assert extra.max_trim_pct == pytest.approx(6.0)

    # RLS_DRIFT_RESET single axis then all
    gcmd_rst_y = FakeGcmd({"AXIS": "y"})
    printer.gcode.handlers["RLS_DRIFT_RESET"](gcmd_rst_y)
    assert extra.estimators["y"].updates == 0
    assert extra.estimators["y"].df_pct == 0.0

    gcmd_rst_all = FakeGcmd()
    printer.gcode.handlers["RLS_DRIFT_RESET"](gcmd_rst_all)
    assert extra.estimators["x"].updates == 0


def test_timer_polling_reads_sync_objects_read_only():
    sync_a = FakeTmc4671SyncStatusApi(leader_ma=430.0, follower_ma=430.0, ff_ma=400.0)
    printer = FakePrinter(sync_objs={"tmc4671_sync belt_a": sync_a})
    cfg = FakeConfig(printer, {"sample_rate_hz": 200.0, "min_accel_mm_s2": 1000.0})
    extra = rls.load_config(cfg)
    printer.connect()

    # Step toolhead through an accelerating Y ramp at dt = 0.005 s (200 Hz)
    # y(t) = 0.5 * 40000 * t^2 -> ay = 40,000 mm/s^2
    dt = 0.005
    for k in range(5):
        t_rel = k * dt
        printer.toolhead.pos[1] = 100.0 + 0.5 * 40000.0 * (t_rel ** 2)
        printer.reactor.step_timer(dt)

    # First 2 ticks prime pos & vel; subsequent ticks feed Y estimator
    assert extra.estimators["y"].updates >= 2
    assert extra.estimators["x"].updates == 0
    printer.disconnect()
    assert extra.get_status()["active"] is False
