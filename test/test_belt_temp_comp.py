"""Tests for Track 4: Chamber-Temperature Belt-Frequency Compensation.

Covers:
  1. Temperature-scaled ``BeltFrequencyGrid`` / ``BeltFrequencyMap``:
     - opt-in default-disabled stock-identical behavior
     - exact scaling ``f_b(x, y, T) = f_b(x, y, T_ref) * clamp(1 + a*(T-T_ref), 1-s_max, 1+s_max)``
     - safety clamp (``max_temp_shift_pct``) and deadband hysteresis (``min_update_delta_c``)
     - chamber sensor reading (``temperature_sensor``, ``heater_generic``, status dict, faults)
     - status telemetry
  2. Two-point thermal drift calibration (``fit_freq_temp_coeff`` & ``BELT_TEMP_CALIBRATE``)
  3. Safe shaper map refresh (``BELT_FREQUENCY_MAP UPDATE_TEMP=1 [TEMP=<C>]``,
     ``InputShaper.refresh_stretch_map``, ``toolhead.wait_moves()`` ordering,
     zero-overhead when unconfigured, zero-stop C^2 crossfade when safe,
     and compiled C ``kin_shaper.c`` end-to-end physics verification)
  4. Host feedforward table (``tmc4671_ff_table.py``) tracking temperature-scaled map
"""

import ctypes
import importlib
import importlib.util
import math
import pathlib
import subprocess
import sys
import tempfile
import types

import pytest

REPO = pathlib.Path(__file__).parents[1]
EXTRAS = REPO / "klippy" / "extras"
CHELPER = REPO / "klippy" / "chelper"
KLIPPY_DIR = str(REPO / "klippy")


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


bfm = _load("bfm_temp_comp_test", EXTRAS / "belt_frequency_map.py")
sd = _load("shaper_defs_temp_comp_test", EXTRAS / "shaper_defs.py")
fft = _load("tmc4671_ff_table_temp_comp_test", EXTRAS / "tmc4671_ff_table.py")


def _import_extras(mod_name):
    if KLIPPY_DIR not in sys.path:
        sys.path.insert(0, KLIPPY_DIR)
    return importlib.import_module("extras." + mod_name)


XS = [30.0, 150.0, 270.0]
YS = [30.0, 150.0, 270.0]
FREQ_X = [131.0, 128.0, 131.2, 126.1, 122.4, 126.0, 130.8, 127.9, 131.1]
FREQ_Y = [101.5, 104.0, 101.3, 96.2, 98.7, 96.0, 101.4, 103.8, 101.6]


# ---------------------------------------------------------------------------
# 1. BeltFrequencyGrid / BeltFrequencyMap temperature scaling
# ---------------------------------------------------------------------------


def test_default_disabled_is_stock_identical():
    grid = bfm.BeltFrequencyGrid(XS, YS, FREQ_X, FREQ_Y)
    assert not grid.has_temp_compensation()
    assert grid.get_temp_scale("x") == 1.0
    assert grid.get_temp_scale("y") == 1.0
    assert grid.current_temp is None

    base_fx = grid.get_freq("x", 90.0, 90.0)
    base_fy = grid.get_freq("y", 90.0, 90.0)
    base_gains_x = grid.stretch_gains("x", 128.0)
    base_mid_x = grid.get_mid_freq("x")

    # Even if set_temperature is called, zero coeffs keep scales at 1.0
    assert grid.set_temperature(65.0) is True
    assert grid.get_temp_scale("x") == 1.0
    assert grid.get_temp_scale("y") == 1.0
    assert grid.get_freq("x", 90.0, 90.0) == base_fx
    assert grid.get_freq("y", 90.0, 90.0) == base_fy
    assert grid.stretch_gains("x", 128.0) == base_gains_x
    assert grid.get_mid_freq("x") == base_mid_x


def test_temperature_scaling_math_clamping_and_hysteresis():
    grid = bfm.BeltFrequencyGrid(
        XS, YS, FREQ_X, FREQ_Y,
        reference_temp=25.0,
        freq_temp_coeff_x=-0.0015,
        freq_temp_coeff_y=-0.0020,
        max_temp_shift_pct=15.0,
        min_update_delta_c=2.0,
    )
    assert grid.has_temp_compensation()
    base_fx_mid = grid.get_freq("x", 90.0, 90.0)
    base_fy_mid = grid.get_freq("y", 90.0, 90.0)
    base_spread_x = grid.get_spread("x")

    # Heat to 65 C (+40 C): x -> 1 - 0.06 = 0.94, y -> 1 - 0.08 = 0.92
    assert grid.set_temperature(65.0) is True
    assert grid.current_temp == pytest.approx(65.0)
    assert grid.get_temp_scale("x") == pytest.approx(0.94)
    assert grid.get_temp_scale("y") == pytest.approx(0.92)
    assert grid.get_freq("x", 90.0, 90.0) == pytest.approx(base_fx_mid * 0.94)
    assert grid.get_freq("y", 90.0, 90.0) == pytest.approx(base_fy_mid * 0.92)
    assert grid.get_freq("x", 150.0, 150.0) == pytest.approx(122.4 * 0.94)
    assert grid.get_mid_freq("x") == pytest.approx(0.5 * (131.2 + 122.4) * 0.94)
    # Uniform per-axis scaling leaves relative spread invariant
    assert grid.get_spread("x") == pytest.approx(base_spread_x)
    # Stretch gains increase when belt softens at 65 C
    gains_hot = grid.stretch_gains("x", 128.0)
    assert gains_hot[1] == pytest.approx((128.0 / (128.0 * 0.94)) ** 2 - 1.0)
    assert gains_hot[1] > 0.13  # ~+13.17% extra stretch compensation
    assert gains_hot[4] == pytest.approx((128.0 / (122.4 * 0.94)) ** 2 - 1.0)

    # Deadband hysteresis: +/-1.5 C around 65 C is ignored unless force=True
    assert grid.set_temperature(66.5) is False
    assert grid.current_temp == pytest.approx(65.0)
    assert grid.set_temperature(63.2) is False
    assert grid.current_temp == pytest.approx(65.0)
    assert grid.set_temperature(66.5, force=True) is True
    assert grid.current_temp == pytest.approx(66.5)

    # Change >= min_update_delta_c (2.0 C) applies
    assert grid.set_temperature(68.5) is True
    assert grid.current_temp == pytest.approx(68.5)

    # Safety clamp at +/-15%: 150 C -> raw y = 1 - 0.002 * 125 = 0.75 -> clamped to 0.85
    assert grid.set_temperature(150.0) is True
    assert grid.get_temp_scale("x") == pytest.approx(0.85)
    assert grid.get_temp_scale("y") == pytest.approx(0.85)

    # Extreme cold clamp at +15%: -100 C -> raw = 1 + 0.25 -> clamped to 1.15
    assert grid.set_temperature(-100.0) is True
    assert grid.get_temp_scale("x") == pytest.approx(1.15)
    assert grid.get_temp_scale("y") == pytest.approx(1.15)

    # Reset with None returns to reference scale 1.0
    assert grid.set_temperature(None) is True
    assert grid.current_temp is None
    assert grid.get_temp_scale("x") == 1.0
    assert grid.get_temp_scale("y") == 1.0
    assert grid.set_temperature(None) is False


def test_temp_validation_rejects_bad_inputs():
    with pytest.raises(ValueError):
        bfm.calc_temp_freq_scale(float("nan"), 25.0, -0.0015)
    with pytest.raises(ValueError):
        bfm.calc_temp_freq_scale(65.0, 25.0, -0.10)  # > 5%/C sanity bound
    with pytest.raises(ValueError):
        bfm.calc_temp_freq_scale(65.0, 25.0, -0.0015, max_shift_pct=60.0)
    with pytest.raises(ValueError):
        bfm.calc_temp_freq_scale(65.0, 25.0, -0.0015, max_shift_pct=-1.0)
    grid = bfm.BeltFrequencyGrid(XS, YS, FREQ_X, FREQ_Y)
    with pytest.raises(ValueError):
        grid.get_temp_scale("z")
    with pytest.raises(ValueError):
        grid.set_temperature(float("inf"))


# ---------------------------------------------------------------------------
# 2. Fake Klipper harness for BeltFrequencyMap + InputShaper + BeltFrequencyCheck
# ---------------------------------------------------------------------------


class _GcmdError(Exception):
    pass


class _FakeGcmd:
    error = _GcmdError

    def __init__(self, **params):
        self.params = {k.upper(): v for k, v in params.items()}
        self.msgs = []

    def get(self, key, default=None):
        return self.params.get(key, default)

    def get_int(self, key, default=None, minval=None, maxval=None):
        val = self.params.get(key, default)
        if val is None:
            return None
        ival = int(val)
        if minval is not None and ival < minval:
            raise _GcmdError("%s below minval" % (key,))
        if maxval is not None and ival > maxval:
            raise _GcmdError("%s above maxval" % (key,))
        return ival

    def get_float(self, key, default=None, minval=None, maxval=None, above=None):
        val = self.params.get(key, default)
        if val is None:
            return None
        fval = float(val)
        if above is not None and fval <= above:
            raise _GcmdError("%s must be > %s" % (key, above))
        if minval is not None and fval < minval:
            raise _GcmdError("%s below minval" % (key,))
        if maxval is not None and fval > maxval:
            raise _GcmdError("%s above maxval" % (key,))
        return fval

    def respond_info(self, msg):
        self.msgs.append(msg)


class _FakeConfig:
    error = type("ConfigError", (Exception,), {})

    def __init__(self, printer, vals, name="belt_frequency_map"):
        self._printer = printer
        self._vals = dict(vals)
        self._name = name

    def get_printer(self):
        return self._printer

    def get_name(self):
        return self._name

    def get(self, key, default=None):
        return self._vals.get(key, default)

    def getboolean(self, key, default=False):
        return bool(self._vals.get(key, default))

    def getint(self, key, default=None, minval=None, maxval=None):
        return int(self._vals.get(key, default))

    def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
        val = self._vals.get(key, default)
        return None if val is None else float(val)

    def getfloatlist(self, key, default=None, count=None):
        return self._vals.get(key, default)

    def getchoice(self, key, choices, default=None):
        val = self._vals.get(key, default)
        return choices[val]


class _FakeGcode:
    def __init__(self):
        self.commands = {}

    def register_command(self, name, func, desc=None):
        self.commands[name] = func


class _FakePrinter:
    def __init__(self, objects=None):
        self.gcode = _FakeGcode()
        self.objects = dict(objects or {})
        self.objects["gcode"] = self.gcode
        self._clock = 10.0

    def get_reactor(self):
        return types.SimpleNamespace(monotonic=lambda: self._clock)

    def lookup_object(self, name, default=None):
        return self.objects.get(name, default)


def test_chamber_sensor_modes_and_fault_handling():
    sensor = types.SimpleNamespace(
        temp=60.0,
        faulty=False,
        get_temp=lambda t: (sensor.temp, 0.0),
        is_adc_faulty=lambda: sensor.faulty,
    )
    status_only_sensor = types.SimpleNamespace(
        get_status=lambda t: {"temperature": 55.5}
    )
    printer = _FakePrinter({
        "temperature_sensor chamber": sensor,
        "heater_generic chamber": status_only_sensor,
        "toolhead": types.SimpleNamespace(get_position=lambda: [150.0, 150.0, 5.0, 0.0]),
    })
    cfg = _FakeConfig(printer, {
        "x_points": XS, "y_points": YS, "freq_x": FREQ_X, "freq_y": FREQ_Y,
        "chamber_sensor": "temperature_sensor chamber",
        "reference_temp": 25.0,
        "freq_temp_coeff_x": -0.0015,
        "freq_temp_coeff_y": -0.0015,
        "max_temp_shift_pct": 15.0,
        "min_update_delta_c": 2.0,
    })
    bmap = bfm.load_config(cfg)
    assert bmap.read_chamber_temp() == pytest.approx(60.0)

    # ADC fault raises ValueError -> gcmd.error on UPDATE_TEMP=1
    sensor.faulty = True
    with pytest.raises(_GcmdError, match="ADC fault"):
        bmap.cmd_BELT_FREQUENCY_MAP(_FakeGcmd(UPDATE_TEMP=1))
    sensor.faulty = False

    # Status-only sensor works too
    bmap.chamber_sensor_name = "heater_generic chamber"
    assert bmap.read_chamber_temp() == pytest.approx(55.5)

    # Missing sensor errors cleanly
    bmap.chamber_sensor_name = "temperature_sensor missing"
    with pytest.raises(_GcmdError, match="not found"):
        bmap.cmd_BELT_FREQUENCY_MAP(_FakeGcmd(UPDATE_TEMP=1))

    # No sensor configured errors on UPDATE_TEMP=1 without TEMP=
    bmap.chamber_sensor_name = None
    with pytest.raises(_GcmdError, match="no chamber_sensor"):
        bmap.cmd_BELT_FREQUENCY_MAP(_FakeGcmd(UPDATE_TEMP=1))

    # Status telemetry exposes all thermal fields cleanly
    gcmd = _FakeGcmd(UPDATE_TEMP=1, TEMP=65.0)
    bmap.cmd_BELT_FREQUENCY_MAP(gcmd)
    st = bmap.get_status()
    assert st["temp_comp_enabled"] is True
    assert st["reference_temp"] == pytest.approx(25.0)
    assert st["current_temp"] == pytest.approx(65.0)
    assert st["temp_scale_x"] == pytest.approx(0.94)
    assert st["temp_scale_y"] == pytest.approx(0.94)
    assert st["freq_x"] == FREQ_X  # immutable base map preserved
    assert st["effective_freq_x"][4] == pytest.approx(122.4 * 0.94)


# ---------------------------------------------------------------------------
# 3. Safe Shaper Map Refresh (InputShaper.refresh_stretch_map + UPDATE_TEMP=1)
# ---------------------------------------------------------------------------


def test_update_temp_waits_for_moves_before_refreshing_stretch_map(monkeypatch):
    input_shaper = _import_extras("input_shaper")

    events = []
    map_calls = []
    callbacks = []

    sk_x = object()

    class FakeStepper:
        def get_trapq(self):
            return object()

        def get_stepper_kinematics(self):
            return sk_x

    class FakeKin:
        def get_steppers(self):
            return [FakeStepper()]

    class FakeTH:
        def get_kinematics(self):
            return FakeKin()

        def get_position(self):
            return [150.0, 150.0, 5.0, 0.0]

        def wait_moves(self):
            events.append("wait_moves")

        def flush_step_generation(self):
            events.append("flush")
            for cb in list(callbacks):
                cb(1.0)
            callbacks.clear()

        def register_lookahead_callback(self, cb):
            events.append("schedule_cb")
            callbacks.append(cb)

    class FakeFFILib:
        def input_shaper_set_min_scan_window(self, sk, pre, post):
            pass

        def input_shaper_schedule_slots_free(self, sk, axis_b):
            return 31

        def input_shaper_schedule_smoother_params(self, sk, axis_b, pt, bt, n, c, tsm):
            events.append("sched_smoother_" + axis_b.decode())
            return 0

        def input_shaper_schedule_stretch_params(self, sk, axis_b, n, c, tsm):
            events.append("sched_stretch_" + axis_b.decode())
            return 0

        def input_shaper_set_stretch_params(self, sk, axis_b, n, c, tsm):
            return 0

        def input_shaper_set_stretch_map(self, sk, nx, ny, xs, ys, gx, gy):
            events.append("set_stretch_map")
            map_calls.append((nx, ny, list(gx), list(gy)))

    monkeypatch.setattr(input_shaper.chelper, "get_ffi", lambda: (None, FakeFFILib()))

    class FakeShaper:
        def __init__(self, axis, freq, stretch=True):
            self._axis = axis
            self._freq = freq
            self._stretch = stretch

        def get_axis(self):
            return self._axis

        def get_scan_window(self):
            return (0.01, 0.01)

        def snapshot(self):
            return ("smoother", self._axis, 3, [1.0, 0.0, -1.0], 1.0 / self._freq)

        def get_stretch_kernel(self):
            if not self._stretch:
                return None
            return (3, [0.1, 0.0, -0.1], 1.0 / self._freq, self._freq)

        def update_stepper_kinematics(self, is_sk):
            return True

    sensor = types.SimpleNamespace(temp=25.5, get_temp=lambda t: (sensor.temp, 0.0))
    th = FakeTH()
    printer = _FakePrinter({
        "toolhead": th,
        "temperature_sensor chamber": sensor,
        "motion_queuing": types.SimpleNamespace(
            check_step_generation_scan_windows=lambda: None
        ),
    })

    bmap = bfm.load_config(_FakeConfig(printer, {
        "x_points": XS, "y_points": YS, "freq_x": FREQ_X, "freq_y": FREQ_Y,
        "chamber_sensor": "temperature_sensor chamber",
        "reference_temp": 25.0,
        "freq_temp_coeff_x": -0.0015,
        "freq_temp_coeff_y": -0.0015,
        "min_update_delta_c": 2.0,
    }))
    printer.objects["belt_frequency_map"] = bmap

    ish = object.__new__(input_shaper.InputShaper)
    ish.printer = printer
    ish.toolhead = th
    ish.extruders = []
    ish.blend_time = 0.0
    ish.stretch_map_enabled = True
    ish.min_pre_active = 0.02
    ish.min_post_active = 0.02
    ish._active_pre_active = 0.02
    ish._active_post_active = 0.02
    ish._last_axis_snaps = {}
    ish._active_stretch_map_payload = None
    ish._pending_blend_callbacks = {"x": 0, "y": 0}
    ish.input_shaper_stepper_kinematics = [sk_x]
    ish.orig_stepper_kinematics = []
    ish.shapers = [FakeShaper("x", 128.0, True), FakeShaper("y", 100.0, True)]
    printer.objects["input_shaper"] = ish

    # Baseline install at 25 C
    ish._update_input_shaping(blend_time=0.0)
    assert len(map_calls) == 1
    base_gx = list(map_calls[-1][2])
    events.clear()

    # 1. Within min_update_delta_c (25.5 C vs 25.0 C ref): zero overhead!
    gcmd_skip = _FakeGcmd(UPDATE_TEMP=1)
    bmap.cmd_BELT_FREQUENCY_MAP(gcmd_skip)
    assert events == []
    assert any("skipped" in m for m in gcmd_skip.msgs)

    # 2. Heat to 65 C -> UPDATE_TEMP=1 MUST call wait_moves BEFORE flush & set_stretch_map
    sensor.temp = 65.0
    gcmd_hot = _FakeGcmd(UPDATE_TEMP=1)
    bmap.cmd_BELT_FREQUENCY_MAP(gcmd_hot)
    assert events == ["wait_moves", "flush", "set_stretch_map"]
    assert any("refreshed" in m for m in gcmd_hot.msgs)
    hot_gx = map_calls[-1][2]
    assert hot_gx[1] == pytest.approx((128.0 / (128.0 * 0.94)) ** 2 - 1.0)
    assert hot_gx[1] > base_gx[1] + 0.10

    # 3. Repeat UPDATE_TEMP=1 at 65 C -> skipped, zero wait_moves/flush!
    events.clear()
    bmap.cmd_BELT_FREQUENCY_MAP(_FakeGcmd(UPDATE_TEMP=1))
    assert events == []

    # 4. Even with blend_time > 0 configured, mutating an already-active shared
    #    stretch_map MUST wait_moves + flush (preserving kin_shaper.c invariant)
    ish.blend_time = 0.030
    events.clear()
    gcmd_cool = _FakeGcmd(UPDATE_TEMP=1, TEMP=45.0)
    bmap.cmd_BELT_FREQUENCY_MAP(gcmd_cool)
    assert events == ["wait_moves", "flush", "set_stretch_map"]

    # 5. When no active stretch_map is installed yet and shaper + map transition
    #    together with blend_time > 0, refresh_stretch_map uses zero-stop C^2 crossfade!
    ish._active_stretch_map_payload = None
    ish._last_axis_snaps = {}
    events.clear()
    assert ish.refresh_stretch_map(blend_time=0.030) is True
    assert "wait_moves" not in events
    assert "flush" not in events
    assert events == ["schedule_cb"]
    callbacks.pop(0)(2.0)
    assert "set_stretch_map" in events

    # 6. Unconfigured / non-stretch shaper (e.g. smooth_mzv) -> zero overhead!
    ish.shapers = [FakeShaper("x", 128.0, False), FakeShaper("y", 100.0, False)]
    ish._update_input_shaping(blend_time=0.0)
    events.clear()
    bmap.cmd_BELT_FREQUENCY_MAP(_FakeGcmd(UPDATE_TEMP=1, TEMP=25.0))
    assert events == []


# ---------------------------------------------------------------------------
# 4. Compiled C kin_shaper.c end-to-end physics verification
# ---------------------------------------------------------------------------

_C_STUBS = r"""
#include <stdint.h>
struct stepcompress;
int stepcompress_append(struct stepcompress *sc, int sdir, double print_time, double step_time)
{ (void)sc; (void)sdir; (void)print_time; (void)step_time; return 0; }
int stepcompress_commit(struct stepcompress *sc) { (void)sc; return 0; }
int stepcompress_get_step_dir(struct stepcompress *sc) { (void)sc; return 0; }
"""


@pytest.fixture(scope="module")
def kin_shaper_clib():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "stubs.c").write_text(_C_STUBS)
        so_path = tmp / "libchelper_temp_comp.so"
        sources = [str(CHELPER / name) for name in (
            "itersolve.c", "trapq.c", "kin_corexy.c", "kin_cartesian.c",
            "kin_shaper.c", "integrate.c",
        )]
        subprocess.run(
            ["cc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unknown-attributes", "-Wno-sign-compare",
             "-Wno-unused-parameter", f"-I{CHELPER}", *sources,
             str(tmp / "stubs.c"), "-lm", "-o", str(so_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        dbl, ptr, dptr = ctypes.c_double, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
        lib.trapq_alloc.restype = ptr
        lib.trapq_free.argtypes = [ptr]
        lib.trapq_append.argtypes = [ptr] + [dbl] * 13
        lib.cartesian_stepper_alloc.restype = ptr
        lib.cartesian_stepper_alloc.argtypes = [ctypes.c_char]
        lib.input_shaper_alloc.restype = ptr
        lib.input_shaper_set_sk.argtypes = [ptr, ptr]
        lib.input_shaper_set_smoother_params.argtypes = [ptr, ctypes.c_char, ctypes.c_int, dptr, dbl]
        lib.input_shaper_set_stretch_params.argtypes = [ptr, ctypes.c_char, ctypes.c_int, dptr, dbl]
        lib.input_shaper_set_stretch_map.argtypes = [
            ptr, ctypes.c_int, ctypes.c_int, dptr, dptr, dptr, dptr
        ]
        lib.itersolve_set_trapq.argtypes = [ptr, ptr, dbl]
        lib.itersolve_sample_positions.argtypes = [ptr, dbl, dbl, ctypes.c_int32, dptr]
        lib.itersolve_sample_positions.restype = ctypes.c_int32
        yield lib


def _darr(vals):
    return (ctypes.c_double * max(1, len(vals)))(*vals)


def test_compiled_c_kin_shaper_tracks_temperature_scaled_belt_stretch(kin_shaper_clib):
    lib = kin_shaper_clib
    accel, speed = 25000.0, 300.0
    t_acc = speed / accel
    ref_freq = 128.0

    # Flat bed map at 128 Hz @ 25 C with alpha_T = -0.0015 /C (-6% at 65 C -> 120.32 Hz)
    grid = bfm.BeltFrequencyGrid(
        [0.0, 300.0], [0.0, 300.0], [ref_freq] * 4, [100.0] * 4,
        reference_temp=25.0, freq_temp_coeff_x=-0.0015, freq_temp_coeff_y=-0.0015,
    )

    def sample_at_temp(temp_c):
        grid.set_temperature(temp_c, force=True)
        tq = lib.trapq_alloc()
        try:
            lib.trapq_append(tq, 1.0, t_acc, 0.03, t_acc, 100.0, 100.0, 0.0,
                             1.0, 0.0, 0.0, 0.0, speed, accel)
            lib.trapq_append(tq, 1.0 + 2 * t_acc + 0.03, 0.0, 0.2, 0.0,
                             100.0 + speed * (t_acc + 0.03), 100.0, 0.0,
                             1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
            base_sk = lib.cartesian_stepper_alloc(b"x")
            sk = lib.input_shaper_alloc()
            assert lib.input_shaper_set_sk(sk, base_sk) == 0
            lib.itersolve_set_trapq(sk, tq, 0.0125)
            c_sm, t_sm = sd.get_flatness_smoother(ref_freq, 0.0, normalize_coeffs=False)
            c_st, t_st = sd.get_flatness_stretch_kernel(ref_freq, normalize_coeffs=False)
            assert lib.input_shaper_set_smoother_params(
                sk, b"x", len(c_sm), _darr(c_sm), t_sm) == 0
            assert lib.input_shaper_set_stretch_params(
                sk, b"x", len(c_st), _darr(c_st), t_st) == 0
            xs, ys = grid.get_points()
            assert lib.input_shaper_set_stretch_map(
                sk, len(xs), len(ys), _darr(xs), _darr(ys),
                _darr(grid.stretch_gains("x", ref_freq)),
                _darr(grid.stretch_gains("y", 100.0))) == 0
            n = 260
            buf = (ctypes.c_double * n)()
            assert lib.itersolve_sample_positions(sk, 0.995, 0.00025, n, buf) == n
            return list(buf)
        finally:
            lib.trapq_free(tq)

    cold = sample_at_temp(25.0)
    hot = sample_at_temp(65.0)
    # Mid-acceleration sample: extra belt-stretch pre-lead matches exact 1/w^2 physics
    idx = int(round((1.0 + 0.5 * t_acc - 0.995) / 0.00025))
    w_cold = 2.0 * math.pi * ref_freq
    w_hot = 2.0 * math.pi * (ref_freq * 0.94)
    want_extra = accel * (1.0 / (w_hot ** 2) - 1.0 / (w_cold ** 2))
    assert hot[idx] - cold[idx] == pytest.approx(want_extra, abs=2e-5)
    # At rest and constant-velocity cruise, zero position offset!
    cruise_idx = int(round((1.0 + t_acc + 0.015 - 0.995) / 0.00025))
    assert hot[0] == pytest.approx(cold[0], abs=1e-9)
    assert hot[cruise_idx] == pytest.approx(cold[cruise_idx], abs=1e-7)
    assert hot[-1] == pytest.approx(cold[-1], abs=1e-9)


# ---------------------------------------------------------------------------
# 5. Host feedforward table tracks temperature-scaled map automatically
# ---------------------------------------------------------------------------


def test_ff_table_load_model_tracks_temperature_scaled_belt_map():
    grid = bfm.BeltFrequencyGrid(
        [0.0, 300.0], [0.0, 300.0], [100.0] * 4, [100.0] * 4,
        reference_temp=25.0, freq_temp_coeff_x=-0.0025, freq_temp_coeff_y=-0.0025,
    )
    grid.set_temperature(65.0)  # -10% -> 90.0 Hz

    def ramp(t):
        return 0.0 if t <= 1.0 else 0.5 * 20000.0 * (t - 1.0) ** 2

    sampler = lambda start, step, count: [ramp(start + i * step) for i in range(count)]
    zero = lambda start, step, count: [0.0] * count
    loads = (fft.PlannedLoad(100.0, 0.05), fft.PlannedLoad(100.0, 0.05))
    gen = fft.FFTableGenerator(
        0.001, 1.5, 1.0, 0.0, (10.0, 0.0), (1.0, 1.0), loads,
        1.272, lambda: 2750, kinematics="cartesian",
        max_speed=1e9, belt_freq=grid.get_freq,
    )
    gen.start(0.95, 0.0, 0.0, 0.0)
    gen.generate(sampler, sampler, zero, 1.03)
    assert loads[0].omega == pytest.approx(2.0 * math.pi * 90.0)
    assert loads[1].omega == pytest.approx(2.0 * math.pi * 90.0)
