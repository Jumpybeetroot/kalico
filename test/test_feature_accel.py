"""Tests for ``klippy/extras/feature_accel.py`` (Phase 4D)."""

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


fa = _load("feature_accel_under_test", EXTRAS / "feature_accel.py")


class FakeGcmd:
    def __init__(self, params=None):
        self.params = params or {}
        self.msgs = []

    def get(self, key, default=None):
        return self.params.get(key, default)

    def get_int(self, key, default=None, minval=None, maxval=None):
        v = self.params.get(key, default)
        return None if v is None else int(v)

    def get_float(self, key, default=None, minval=None, maxval=None, above=None, below=None):
        v = self.params.get(key, default)
        return None if v is None else float(v)

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeGcode:
    def __init__(self):
        self.handlers = {}
        self.help = {}
        self.scripts = []

    def register_command(self, name, func, desc=None):
        if func is None:
            return self.handlers.pop(name, None)
        self.handlers[name] = func
        if desc is not None:
            self.help[name] = desc
        return None

    def run_script_from_command(self, script):
        self.scripts.append(script)


class FakeKinematics:
    def __init__(self, max_x_accel=None, max_y_accel=None):
        if max_x_accel is not None:
            self.max_x_accel = float(max_x_accel)
        if max_y_accel is not None:
            self.max_y_accel = float(max_y_accel)


class FakeToolhead:
    def __init__(
        self,
        max_velocity=800.0,
        max_accel=140000.0,
        square_corner_velocity=10.0,
        min_cruise_ratio=0.5,
        max_x_accel=140000.0,
        max_y_accel=100000.0,
        limited_xy=True,
    ):
        self.max_velocity = float(max_velocity)
        self.max_accel = float(max_accel)
        self.square_corner_velocity = float(square_corner_velocity)
        self.min_cruise_ratio = float(min_cruise_ratio)
        if limited_xy:
            self.kin = FakeKinematics(max_x_accel, max_y_accel)
        else:
            self.kin = FakeKinematics()
        self.orig_cfg = {
            "max_velocity": self.max_velocity,
            "max_accel": self.max_accel,
            "square_corner_velocity": self.square_corner_velocity,
            "min_cruise_ratio": self.min_cruise_ratio,
        }
        if limited_xy:
            self.orig_cfg["max_x_accel"] = float(max_x_accel)
            self.orig_cfg["max_y_accel"] = float(max_y_accel)

    def get_max_velocity(self):
        return self.max_velocity, self.max_accel

    def get_kinematics(self):
        return self.kin


class FakeShaperParams:
    def __init__(self, status_dict):
        self._status = dict(status_dict)

    def get_status(self):
        return dict(self._status)


class FakeAxisShaper:
    def __init__(self, axis, shaper_type, freq, damping_ratio, **extra):
        self._axis = axis
        self._type = shaper_type
        status = {
            "shaper_type": shaper_type,
            "damping_ratio": "%.6f" % (damping_ratio,),
        }
        if shaper_type.startswith("smooth_"):
            status["smoother_freq"] = "%.3f" % (freq,)
        else:
            status["shaper_freq"] = "%.3f" % (freq,)
        status.update(extra)
        self.params = FakeShaperParams(status)

    def get_axis(self):
        return self._axis

    def get_type(self):
        return self._type


class FakeInputShaper:
    def __init__(self, shapers):
        self._shapers = list(shapers)

    def get_shapers(self):
        return self._shapers


class FakePrinter:
    def __init__(self, toolhead=None, input_shaper=None):
        self.gcode = FakeGcode()
        self.toolhead = toolhead or FakeToolhead()
        self.input_shaper = input_shaper
        self.events = {}
        self._objects = {
            "gcode": self.gcode,
            "toolhead": self.toolhead,
        }
        if input_shaper is not None:
            self._objects["input_shaper"] = input_shaper

    def lookup_object(self, name, default=KeyError):
        if name in self._objects:
            return self._objects[name]
        if default is not KeyError:
            return default
        raise KeyError(name)

    def register_event_handler(self, event, cb):
        self.events.setdefault(event, []).append(cb)

    def connect(self):
        for cb in self.events.get("klippy:connect", []):
            cb()


class FakeConfig:
    def __init__(self, printer, vals=None):
        self._printer = printer
        self._vals = dict(vals or {})

    def get_printer(self):
        return self._printer

    def get(self, key, default=None):
        return self._vals.get(key, default)

    def getfloat(self, key, default=None, minval=None, maxval=None, above=None, below=None):
        v = self._vals.get(key, default)
        return None if v is None else float(v)

    def getboolean(self, key, default=None):
        v = self._vals.get(key, default)
        return bool(v)


def _parse_gcode_kv(cmd_line):
    tokens = cmd_line.split()
    cmd = tokens[0]
    kv = {}
    for tok in tokens[1:]:
        k, v = tok.split("=", 1)
        kv[k] = v
    return cmd, kv


def _make(vals=None, toolhead=None, input_shaper=None):
    printer = FakePrinter(toolhead=toolhead, input_shaper=input_shaper)
    cfg = FakeConfig(printer, vals)
    mod = fa.load_config(cfg)
    printer.connect()
    return printer, mod


def test_canonical_slicer_tag_normalization():
    cases = {
        "Outer wall": "outer_wall",
        "External perimeter": "outer_wall",
        "Wall-Outer": "outer_wall",
        ' "Outer wall" ': "outer_wall",
        "Inner wall": "inner_wall",
        "Internal perimeter": "inner_wall",
        "Top surface": "top_surface",
        "Top solid infill": "top_surface",
        "Bottom surface": "bottom_surface",
        "Sparse infill": "sparse_infill",
        "Internal infill": "sparse_infill",
        "Internal solid infill": "solid_infill",
        "Bridge": "bridge",
        "Bridge infill": "bridge",
        "Overhang": "overhang",
        "Overhang wall": "overhang",
        "Support": "support",
        "Support material": "support",
        "Support interface": "support",
        "Travel": "travel",
        "Travel move": "travel",
        "default": "default",
        "": "default",
        None: "default",
        "Some Unknown Slicer Tag": "default",
    }
    for raw, expected in cases.items():
        assert fa.normalize_feature_name(raw) == expected, f"raw={raw!r}"


def test_dual_ouroboros_outer_wall_vs_infill_vs_travel_switching():
    cfg = {
        "outer_wall_accel": 30000,
        "outer_wall_max_x_accel": 60000,
        "outer_wall_max_y_accel": 30000,
        "outer_wall_square_corner_velocity": 5.0,
        "outer_wall_minimum_cruise_ratio": 0.5,
        "sparse_infill_accel": 80000,
        "sparse_infill_max_x_accel": 140000,
        "sparse_infill_max_y_accel": 80000,
        "sparse_infill_square_corner_velocity": 8.0,
        "sparse_infill_minimum_cruise_ratio": 0.2,
        "travel_accel": 140000,
        "travel_max_x_accel": 140000,
        "travel_max_y_accel": 100000,
        "travel_square_corner_velocity": 10.0,
        "travel_minimum_cruise_ratio": 0.0,
    }
    printer, mod = _make(cfg)

    # Switch to Outer wall (30k Y / 60k X)
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Outer wall"})
    )
    assert len(printer.gcode.scripts) == 1
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert cmd == "SET_VELOCITY_LIMIT"
    assert float(kv["ACCEL"]) == pytest.approx(30000.0)
    assert float(kv["X_ACCEL"]) == pytest.approx(60000.0)
    assert float(kv["Y_ACCEL"]) == pytest.approx(30000.0)
    assert float(kv["SQUARE_CORNER_VELOCITY"]) == pytest.approx(5.0)
    assert float(kv["MINIMUM_CRUISE_RATIO"]) == pytest.approx(0.5)

    # Switch to Sparse infill (80k Y / 140k X)
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Internal infill"})
    )
    assert len(printer.gcode.scripts) == 2
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert cmd == "SET_VELOCITY_LIMIT"
    assert float(kv["ACCEL"]) == pytest.approx(80000.0)
    assert float(kv["X_ACCEL"]) == pytest.approx(140000.0)
    assert float(kv["Y_ACCEL"]) == pytest.approx(80000.0)
    assert float(kv["SQUARE_CORNER_VELOCITY"]) == pytest.approx(8.0)
    assert float(kv["MINIMUM_CRUISE_RATIO"]) == pytest.approx(0.2)

    # Switch to Travel (140k X / 100k Y, 0.0 cruise ratio)
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Travel"})
    )
    assert len(printer.gcode.scripts) == 3
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert cmd == "SET_VELOCITY_LIMIT"
    assert float(kv["ACCEL"]) == pytest.approx(140000.0)
    assert float(kv["X_ACCEL"]) == pytest.approx(140000.0)
    assert float(kv["Y_ACCEL"]) == pytest.approx(100000.0)
    assert float(kv["SQUARE_CORNER_VELOCITY"]) == pytest.approx(10.0)
    assert float(kv["MINIMUM_CRUISE_RATIO"]) == pytest.approx(0.0)

    # Status command and get_status()
    status_gcmd = FakeGcmd()
    printer.gcode.handlers["FEATURE_ACCEL_STATUS"](status_gcmd)
    assert "feature=travel" in status_gcmd.msgs[0]
    assert "accel=140000.0" in status_gcmd.msgs[0]
    st = mod.get_status()
    assert st["active_feature"] == "travel"
    assert st["effective_accel"] == pytest.approx(140000.0)
    assert st["effective_max_y_accel"] == pytest.approx(100000.0)
    assert st["motion_updates"] == 3
    assert st["shaper_updates"] == 0


def test_hardware_ceiling_clamping_from_config_and_inline_typos():
    th = FakeToolhead(
        max_accel=100000.0,
        max_x_accel=140000.0,
        max_y_accel=80000.0,
        square_corner_velocity=8.0,
        min_cruise_ratio=0.5,
        limited_xy=True,
    )
    cfg = {
        "travel_accel": 500000.0,
        "travel_max_x_accel": 300000.0,
        "travel_max_y_accel": 250000.0,
        "travel_square_corner_velocity": 50.0,
        "travel_minimum_cruise_ratio": 0.0,
    }
    printer, mod = _make(cfg, toolhead=th)

    # Config exceeds ceilings -> all clamped to hardware ceilings
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Travel"})
    )
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert cmd == "SET_VELOCITY_LIMIT"
    assert float(kv["ACCEL"]) == pytest.approx(100000.0)
    assert float(kv["X_ACCEL"]) == pytest.approx(140000.0)
    assert float(kv["Y_ACCEL"]) == pytest.approx(80000.0)
    assert float(kv["SQUARE_CORNER_VELOCITY"]) == pytest.approx(8.0)
    assert mod.get_status()["clamped_count"] == 1

    # Inline slicer typo (e.g. ACCEL=999999, MCR=1.5) is also safely clamped
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd(
            {
                "FEATURE": "Outer wall",
                "ACCEL": 999999.0,
                "X_ACCEL": 999999.0,
                "Y_ACCEL": 999999.0,
                "SQUARE_CORNER_VELOCITY": 99.0,
                "MINIMUM_CRUISE_RATIO": 1.5,
            }
        )
    )
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert float(kv["ACCEL"]) == pytest.approx(100000.0)
    assert float(kv["X_ACCEL"]) == pytest.approx(140000.0)
    assert float(kv["Y_ACCEL"]) == pytest.approx(80000.0)
    assert float(kv["SQUARE_CORNER_VELOCITY"]) == pytest.approx(8.0)
    assert float(kv["MINIMUM_CRUISE_RATIO"]) == pytest.approx(0.99)
    assert mod.get_status()["clamped_count"] == 2


def test_standard_corexy_omits_limited_xy_params():
    th = FakeToolhead(
        max_accel=50000.0,
        square_corner_velocity=5.0,
        min_cruise_ratio=0.5,
        limited_xy=False,
    )
    cfg = {
        "outer_wall_accel": 20000.0,
        "outer_wall_max_x_accel": 40000.0,
        "outer_wall_max_y_accel": 20000.0,
    }
    printer, mod = _make(cfg, toolhead=th)

    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Outer wall"})
    )
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert cmd == "SET_VELOCITY_LIMIT"
    assert float(kv["ACCEL"]) == pytest.approx(20000.0)
    assert "X_ACCEL" not in kv
    assert "Y_ACCEL" not in kv
    assert mod.get_status()["limited_xy"] is False
    assert mod.get_status()["effective_max_x_accel"] is None


def test_optional_travel_zv_shaper_switch_and_clean_restore():
    shaper = FakeInputShaper(
        [
            FakeAxisShaper("x", "smooth_mzv", 180.6, 0.104),
            FakeAxisShaper(
                "y",
                "smooth_flatness",
                114.6,
                0.066,
                smoother_window="0.600",
            ),
        ]
    )
    cfg = {
        "outer_wall_accel": 30000.0,
        "sparse_infill_accel": 80000.0,
        "travel_accel": 140000.0,
        "travel_shaper_type_y": "zv",
    }
    printer, mod = _make(cfg, input_shaper=shaper)

    # Outer wall keeps baseline shaper -> NO SET_INPUT_SHAPER emitted
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Outer wall"})
    )
    assert len(printer.gcode.scripts) == 1
    assert printer.gcode.scripts[0].startswith("SET_VELOCITY_LIMIT")
    assert mod.get_status()["shaper_updates"] == 0
    assert mod.get_status()["suppressed_shaper_calls"] == 1

    # Travel switches Y to zv (inheriting baseline Y freq & damping) and leaves X untouched
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Travel"})
    )
    assert len(printer.gcode.scripts) == 3
    sh_cmd, sh_kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert sh_cmd == "SET_INPUT_SHAPER"
    assert sh_kv["SHAPER_TYPE_Y"] == "zv"
    assert float(sh_kv["SHAPER_FREQ_Y"]) == pytest.approx(114.6)
    assert float(sh_kv["DAMPING_RATIO_Y"]) == pytest.approx(0.066)
    assert "SHAPER_TYPE_X" not in sh_kv
    assert "SMOOTHER_WINDOW_Y" not in sh_kv
    assert mod.get_status()["active_shaper_type_y"] == "zv"
    assert mod.get_status()["active_shaper_type_x"] == "smooth_mzv"

    # Returning to Outer wall restores exact baseline smooth_flatness + smoother_window
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "External perimeter"})
    )
    sh_cmd, sh_kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert sh_cmd == "SET_INPUT_SHAPER"
    assert sh_kv["SHAPER_TYPE_Y"] == "smooth_flatness"
    assert float(sh_kv["SHAPER_FREQ_Y"]) == pytest.approx(114.6)
    assert float(sh_kv["DAMPING_RATIO_Y"]) == pytest.approx(0.066)
    assert float(sh_kv["SMOOTHER_WINDOW_Y"]) == pytest.approx(0.600)
    assert mod.get_status()["active_shaper_type_y"] == "smooth_flatness"
    assert mod.get_status()["shaper_updates"] == 2


def test_shaper_switching_disabled_by_kill_switch_or_missing_input_shaper():
    shaper = FakeInputShaper(
        [
            FakeAxisShaper("x", "smooth_mzv", 180.6, 0.10),
            FakeAxisShaper("y", "smooth_convex_kv", 114.6, 0.066),
        ]
    )
    cfg = {
        "enable_shaper_switching": False,
        "travel_accel": 140000.0,
        "travel_shaper_type_y": "zv",
    }
    printer, mod = _make(cfg, input_shaper=shaper)
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Travel"})
    )
    assert all(
        not s.startswith("SET_INPUT_SHAPER") for s in printer.gcode.scripts
    )
    assert mod.get_status()["shaper_switching_active"] is False

    # Missing input_shaper object also works cleanly without error
    printer2, mod2 = _make(
        {"travel_accel": 120000.0, "travel_shaper_type_y": "zv"},
        input_shaper=None,
    )
    printer2.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Travel"})
    )
    assert len(printer2.gcode.scripts) == 1
    assert printer2.gcode.scripts[0].startswith("SET_VELOCITY_LIMIT")
    assert mod2.get_status()["shaper_switching_active"] is False


def test_disable_enable_round_trip_restores_baseline_and_resumes():
    shaper = FakeInputShaper(
        [
            FakeAxisShaper("x", "smooth_mzv", 180.6, 0.10),
            FakeAxisShaper("y", "smooth_convex_kv", 114.6, 0.066),
        ]
    )
    cfg = {
        "outer_wall_accel": 30000.0,
        "outer_wall_max_y_accel": 30000.0,
        "travel_accel": 140000.0,
        "travel_max_y_accel": 100000.0,
        "travel_shaper_type_y": "zv",
    }
    printer, mod = _make(cfg, input_shaper=shaper)

    # Activate travel (140k / zv)
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Travel"})
    )
    assert mod.get_status()["active_shaper_type_y"] == "zv"

    # Disable -> restores baseline motion AND baseline shaper
    dis_gcmd = FakeGcmd()
    printer.gcode.handlers["FEATURE_ACCEL_DISABLE"](dis_gcmd)
    assert not mod.enabled
    assert "disabled" in dis_gcmd.msgs[0]
    assert mod.get_status()["active_shaper_type_y"] == "smooth_convex_kv"
    assert mod.get_status()["effective_accel"] == pytest.approx(140000.0)
    assert mod.get_status()["effective_max_y_accel"] == pytest.approx(100000.0)

    # While disabled, SET_PRINT_FEATURE records active_feature but emits nothing
    before_count = len(printer.gcode.scripts)
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Outer wall"})
    )
    assert len(printer.gcode.scripts) == before_count
    assert mod.active_feature == "outer_wall"

    # Re-enable -> immediately applies pending Outer wall profile (30k)
    en_gcmd = FakeGcmd()
    printer.gcode.handlers["FEATURE_ACCEL_ENABLE"](en_gcmd)
    assert mod.enabled
    assert "active_feature=outer_wall" in en_gcmd.msgs[0]
    cmd, kv = _parse_gcode_kv(printer.gcode.scripts[-1])
    assert cmd == "SET_VELOCITY_LIMIT"
    assert float(kv["ACCEL"]) == pytest.approx(30000.0)
    assert float(kv["Y_ACCEL"]) == pytest.approx(30000.0)


def test_redundant_call_suppression():
    shaper = FakeInputShaper(
        [
            FakeAxisShaper("x", "smooth_mzv", 180.6, 0.10),
            FakeAxisShaper("y", "smooth_mzv", 114.6, 0.066),
        ]
    )
    cfg = {
        "outer_wall_accel": 30000.0,
        "inner_wall_accel": 30000.0,
        "travel_accel": 140000.0,
        "travel_shaper_type_y": "zv",
    }
    printer, mod = _make(cfg, input_shaper=shaper)

    # Initial "default" matches baseline -> suppressed completely
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "default"})
    )
    assert printer.gcode.scripts == []
    assert mod.get_status()["suppressed_motion_calls"] == 1
    assert mod.get_status()["suppressed_shaper_calls"] == 1

    # Switch to Outer wall -> 1 motion update, shaper suppressed
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Outer wall"})
    )
    assert len(printer.gcode.scripts) == 1

    # Repeat Outer wall via PrusaSlicer alias -> both suppressed
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "External perimeter"})
    )
    assert len(printer.gcode.scripts) == 1

    # Inner wall has identical effective limits (30k) & baseline shaper -> both suppressed
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Inner wall"})
    )
    assert len(printer.gcode.scripts) == 1
    st = mod.get_status()
    assert st["motion_updates"] == 1
    assert st["shaper_updates"] == 0
    assert st["suppressed_motion_calls"] == 3
    assert st["suppressed_shaper_calls"] == 4


def test_config_disabled_from_start():
    printer, mod = _make({"enabled": False, "outer_wall_accel": 25000.0})
    assert not mod.enabled
    printer.gcode.handlers["SET_PRINT_FEATURE"](
        FakeGcmd({"FEATURE": "Outer wall"})
    )
    assert printer.gcode.scripts == []
    assert mod.get_status()["motion_updates"] == 0
