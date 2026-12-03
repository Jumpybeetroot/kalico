"""Tests for the measurement commands (klippy/extras/belt_ring_test.py) and the mode
separation script (scripts/analyze_belt_modes.py).

The printer here is a stand-in: its "accelerometer" returns what an ideal two-mass
belt would do after the test move, given the input shaper the command has set. So the
tests cover the whole procedure (moves, shaper settings, analysis, restore) but not a
machine.
"""

import collections
import importlib
import importlib.util
import math
import pathlib
import sys

import pytest

np = pytest.importorskip("numpy")

REPO = pathlib.Path(__file__).parents[1]
KLIPPY_DIR = str(REPO / "klippy")
if KLIPPY_DIR not in sys.path:
    sys.path.insert(0, KLIPPY_DIR)


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


brt = importlib.import_module("extras.belt_ring_test")
sd = importlib.import_module("extras.shaper_defs")
ra = importlib.import_module("extras.ring_analysis")
belt = _load("ring_analysis_belt_model", REPO / "test" / "test_ring_analysis.py")
modes_script = _load("analyze_belt_modes_under_test", REPO / "scripts" / "analyze_belt_modes.py")

Sample = collections.namedtuple("Sample", "time accel_x accel_y accel_z")


class FakeGcmd:
    error = type("GcmdError", (Exception,), {})

    def __init__(self, params=None):
        self.params = params or {}
        self.msgs = []

    def get(self, key, default=None):
        return self.params.get(key, default)

    def get_float(self, key, default=None, minval=None, maxval=None, above=None):
        v = self.params.get(key, default)
        return None if v is None else float(v)

    def get_int(self, key, default=None, minval=None, maxval=None):
        v = self.params.get(key, default)
        return None if v is None else int(v)

    def respond_info(self, msg):
        self.msgs.append(msg)


class FakeParams:
    def __init__(self, axis, shaper_type, freq, zeta):
        self.axis, self.type, self.freq, self.zeta, self.window = axis, shaper_type, freq, zeta, None

    def get_status(self):
        status = collections.OrderedDict([("shaper_type", self.type),
                                          ("smoother_freq", "%.3f" % (self.freq,)),
                                          ("damping_ratio", "%.6f" % (self.zeta,))])
        if self.window is not None and self.type == "smooth_flatness":
            status["smoother_window"] = "%.3f" % (self.window,)
        return status


class FakeShaper:
    def __init__(self, params):
        self.params = params

    def get_axis(self):
        return self.params.axis


class Machine:
    """A stand-in printer with a two-mass belt per axis behind its accelerometer."""

    command_error = type("CommandError", (Exception,), {})

    def __init__(self, true_freq, true_zeta=0.05, shaper=("smooth_mzv", 100.0, 0.1),
                 noise=0.0, second_mode=None):
        # true_freq: {"x": f, "y": f} or a callable (axis, x, y) -> Hz
        self.true_freq, self.true_zeta = true_freq, true_zeta
        self.noise, self.second_mode = noise, second_mode
        self.rng = np.random.RandomState(7)
        self.shapers = [FakeShaper(FakeParams(a, *shaper)) for a in "xy"]
        self.pos = [150.0, 150.0, 10.0, 0.0]
        self.max_accel, self.max_velocity = 10000.0, 500.0
        self.print_time = 100.0
        self.commands = {}
        self.scripts = []
        self.moves = []
        self.map_enabled = True
        self.map_toggles = []
        self.last_move = None
        self.objects = {"gcode": self, "toolhead": self, "input_shaper": self,
                        "resonance_tester": self}
        self.accel_chips = [("xy", self)]
        self.move_speed = 100.0
        self.name = "adxl"

    # printer / reactor
    def get_printer(self):
        return self

    def lookup_object(self, name, default=None):
        return self.objects.get(name, default)

    def get_reactor(self):
        return self

    def monotonic(self):
        return 5.0

    # config
    def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
        return default

    def getint(self, key, default=None, minval=None, maxval=None):
        return default

    def getfloatlist(self, key, default=None):
        return default

    # gcode
    def register_command(self, name, func, desc=None):
        self.commands[name] = func

    def run_script_from_command(self, script):
        self.scripts.append(script)
        words = script.split()
        args = dict(w.split("=", 1) for w in words[1:])
        if words[0] == "SET_VELOCITY_LIMIT":
            self.max_accel = float(args["ACCEL"])
            self.max_velocity = float(args["VELOCITY"])
        elif words[0] == "SET_INPUT_SHAPER":
            for shaper in self.shapers:
                ax = shaper.get_axis().upper()
                p = shaper.params
                p.type = args.get("SHAPER_TYPE_" + ax, p.type)
                p.freq = float(args.get("SHAPER_FREQ_" + ax, p.freq))
                p.zeta = float(args.get("DAMPING_RATIO_" + ax, p.zeta))
                if "SMOOTHER_WINDOW_" + ax in args:
                    p.window = float(args["SMOOTHER_WINDOW_" + ax])

    # input shaper
    def get_shapers(self):
        return self.shapers

    def set_stretch_map_enabled(self, enabled):
        previous = self.map_enabled
        self.map_enabled = bool(enabled)
        self.map_toggles.append(self.map_enabled)
        return previous

    # toolhead
    def get_status(self, eventtime=None):
        return {"axis_minimum": [0.0, 0.0, 0.0, 0.0], "axis_maximum": [300.0, 300.0, 300.0, 0.0],
                "max_accel": self.max_accel, "max_velocity": self.max_velocity,
                "minimum_cruise_ratio": 0.5}

    def get_kinematics(self):
        return object()

    def get_position(self):
        return list(self.pos)

    def dwell(self, t):
        self.print_time += t

    def move(self, target, speed):
        idx = 0 if abs(target[0] - self.pos[0]) > abs(target[1] - self.pos[1]) else 1
        dist = abs(target[idx] - self.pos[idx])
        self.moves.append({"axis": "xy"[idx], "from": list(self.pos), "to": list(target),
                           "speed": speed, "accel": self.max_accel, "dist": dist})
        self.last_move = self.moves[-1]
        self.print_time += dist / speed + speed / self.max_accel
        self.pos = list(target)

    def manual_move(self, coord, speed):
        target = list(self.pos)
        for i, c in enumerate(coord):
            if c is not None:
                target[i] = c
        self.pos = target

    def wait_moves(self):
        pass

    def get_last_move_time(self):
        return self.print_time

    # accelerometer
    def start_internal_client(self):
        return FakeClient(self)

    def freq_at(self, axis, x, y):
        if callable(self.true_freq):
            return self.true_freq(axis, x, y)
        return self.true_freq[axis]

    def response(self, move, t_end):
        """What the accelerometer saw after ``move``, as Klipper samples."""
        axis = move["axis"]
        params = next(s.params for s in self.shapers if s.get_axis() == axis)
        if params.type == "smooth_flatness":
            kernel = sd.get_flatness_smoother(params.freq, params.zeta,
                                              window_alpha=params.window)
        else:
            func = {c.name: c.init_func for c in sd.INPUT_SMOOTHERS}[params.type]
            kernel = func(params.freq, params.zeta)
        f_true = self.freq_at(axis, move["from"][0], move["from"][1])
        cruise = (move["dist"] - move["speed"] ** 2 / move["accel"]) / move["speed"]
        t, acc = belt.stop_move_response(
            kernel, f_true, self.true_zeta, accel=move["accel"], speed=move["speed"],
            cruise=cruise, settle=0.24, second_mode=self.second_mode)
        acc = acc + self.noise * self.rng.standard_normal(len(acc))
        zeros = np.zeros_like(acc)
        ax, ay = (acc, zeros) if axis == "x" else (zeros, acc)
        return [Sample(t_end + ti, xi, yi, 0.0) for ti, xi, yi in zip(t, ax, ay)]


class FakeClient:
    def __init__(self, machine):
        self.machine = machine
        self.is_finished = False
        self.samples = []

    def finish_measurements(self):
        self.is_finished = True
        move = self.machine.last_move
        # The command reads the planned end of the move before the settling dwell
        self.samples = self.machine.response(move, self.t_end)

    @property
    def t_end(self):
        return self.machine.end_times[-1]

    def has_valid_samples(self):
        return bool(self.samples)

    def get_samples(self):
        return self.samples


def make(true_freq, **kwargs):
    machine = Machine(true_freq, **kwargs)
    machine.end_times = []
    real = machine.get_last_move_time

    def get_last_move_time():
        machine.end_times.append(real())
        return machine.end_times[-1]
    machine.get_last_move_time = get_last_move_time
    tool = brt.load_config(machine)
    return machine, tool


# ----------------------------------------------------------------------
# Helpers
# ----------------------------------------------------------------------


def test_auto_speed_stops_in_an_odd_number_of_half_periods():
    v = brt.auto_speed(20000.0, 100.0, 400.0)
    assert v == pytest.approx(100.0)                 # 5 ms to stop = half a period
    v = brt.auto_speed(8000.0, 100.0, 400.0)
    assert v == pytest.approx(120.0)                 # 15 ms = one and a half periods
    assert (v / 8000.0 * 100.0) % 1.0 == pytest.approx(0.5)
    assert brt.auto_speed(200000.0, 60.0, 300.0) == 300.0     # capped by the machine
    assert brt.auto_speed(0.0, 100.0, 300.0) == brt.MIN_TEST_SPEED
    assert brt.move_distance(20000.0, 100.0, 0.15) == pytest.approx(0.5 + 15.0)


def test_format_map_is_a_config_section():
    lines = brt.format_map([30.0, 270.0], [30.0, 150.0, 270.0],
                           {"y": {(0, 0): 101.5, (1, 0): 101.3, (0, 1): 96.2, (1, 1): 96.0,
                                  (0, 2): 101.4, (1, 2): 101.6}})
    assert lines[:3] == ["[belt_frequency_map]", "x_points: 30.0, 270.0",
                         "y_points: 30.0, 150.0, 270.0"]
    assert lines[3] == "freq_y: 101.50, 101.30,"
    assert lines[4].strip() == "96.20, 96.00," and lines[5].strip() == "101.40, 101.60"
    assert not any(ln.startswith("freq_x") for ln in lines)


# ----------------------------------------------------------------------
# CORNER_RING_TEST
# ----------------------------------------------------------------------


def test_corner_ring_test_reports_microns_and_puts_everything_back():
    machine, tool = make({"x": 120.0, "y": 97.0}, shaper=("smooth_flatness", 103.0, 0.05))
    gcmd = FakeGcmd({"AXIS": "y", "ACCEL": "15000,30000"})
    results = tool.cmd_CORNER_RING_TEST(gcmd)
    # The kernel is tuned 6% off the belt: it rings, and twice the acceleration rings
    # about twice as much
    assert [r["accel"] for r in results] == [15000.0, 30000.0]
    assert results[0]["ring_um"] > 2.0
    assert results[1]["ring_um"] == pytest.approx(2.0 * results[0]["ring_um"], rel=0.25)
    assert all(r["freq"] == pytest.approx(97.0, rel=0.04) for r in results)
    assert "ringing" in gcmd.msgs[1] and "um" in gcmd.msgs[1]
    # Test moves ran along Y at the requested acceleration, each followed by a return
    test_moves = [m for m in machine.moves if m["accel"] in (15000.0, 30000.0)]
    assert [m["axis"] for m in test_moves] == ["y", "y"]
    assert machine.pos[:2] == [150.0, 150.0]
    assert machine.max_accel == 10000.0 and machine.max_velocity == 500.0
    # The shaper was not touched
    assert not any(s.startswith("SET_INPUT_SHAPER") for s in machine.scripts)


def test_corner_ring_test_on_a_well_tuned_kernel_finds_little():
    machine, tool = make({"x": 120.0, "y": 97.0}, shaper=("smooth_flatness", 97.0, 0.05))
    tuned = tool.cmd_CORNER_RING_TEST(FakeGcmd({"AXIS": "y", "ACCEL": "30000"}))[0]
    machine2, tool2 = make({"x": 120.0, "y": 97.0}, shaper=("smooth_flatness", 103.0, 0.05))
    off = tool2.cmd_CORNER_RING_TEST(FakeGcmd({"AXIS": "y", "ACCEL": "30000"}))[0]
    left = tuned["ring_um"] if tuned["ring_um"] is not None else tuned["bound_um"]
    assert left < 0.25 * off["ring_um"]


def test_corner_ring_test_argument_errors():
    machine, tool = make({"x": 120.0, "y": 97.0})
    for params, needle in (({}, "AXIS"), ({"AXIS": "z"}, "Unsupported axis"),
                           ({"AXIS": "y", "ACCEL": "abc"}, "Unable to parse"),
                           ({"AXIS": "y", "ACCEL": "-5"}, "positive")):
        with pytest.raises(FakeGcmd.error) as err:
            tool.cmd_CORNER_RING_TEST(FakeGcmd(params))
        assert needle in str(err.value)
    # No room for the move in either direction
    machine.objects["toolhead"] = machine
    machine.get_status = lambda eventtime=None: {
        "axis_minimum": [0.0, 140.0, 0.0, 0.0], "axis_maximum": [300.0, 160.0, 300.0, 0.0],
        "max_accel": 10000.0, "max_velocity": 500.0, "minimum_cruise_ratio": 0.5}
    with pytest.raises(FakeGcmd.error) as err:
        tool.cmd_CORNER_RING_TEST(FakeGcmd({"AXIS": "y"}))
    assert "Not enough room" in str(err.value)


# ----------------------------------------------------------------------
# BELT_STRETCH_CALIBRATE
# ----------------------------------------------------------------------


def test_calibrate_finds_the_belt_and_restores_the_shaper():
    machine, tool = make({"x": 121.0, "y": 96.4}, true_zeta=0.06)
    gcmd = FakeGcmd({"AXIS": "y", "ACCEL": "20000", "FREQ": "100"})
    result = tool.cmd_BELT_STRETCH_CALIBRATE(gcmd)[0]
    assert result["freq"] == pytest.approx(96.4, rel=0.006)
    assert result["zeta"] == pytest.approx(0.06, abs=0.015)
    assert result["final_um"] < 0.3 * result["start_um"] and result["improved"]
    assert "belt frequency 96." in gcmd.msgs[0] and "Nothing was changed" in gcmd.msgs[-1]
    assert not any("Another mode" in m or "did not go down" in m for m in gcmd.msgs)
    # The configured shaper is back, the X axis was never touched
    y = machine.shapers[1].params
    assert (y.type, y.freq, y.zeta) == ("smooth_mzv", 100.0, 0.1)
    x = machine.shapers[0].params
    assert (x.type, x.freq, x.zeta, x.window) == ("smooth_mzv", 100.0, 0.1, None)
    # The map was switched off for the measurement and back on after
    assert machine.map_toggles == [False, True] and machine.map_enabled
    assert machine.max_accel == 10000.0 and machine.pos[:2] == [150.0, 150.0]


def test_calibrate_apply_keeps_the_result():
    machine, tool = make({"x": 121.0, "y": 96.4}, shaper=("smooth_flatness", 100.0, 0.05))
    machine.shapers[1].params.window = 0.60
    result = tool.cmd_BELT_STRETCH_CALIBRATE(
        FakeGcmd({"AXIS": "y", "ACCEL": "20000", "APPLY": "1"}))[0]
    y = machine.shapers[1].params
    assert y.type == "smooth_flatness" and y.freq == pytest.approx(result["freq"], abs=1e-3)
    assert y.zeta == pytest.approx(result["zeta"], abs=1e-4)
    assert y.window == pytest.approx(0.60)          # the configured window is kept
    assert result["window"] == pytest.approx(0.60)
    assert tool.get_status()["last_calibration"][0]["axis"] == "y"


def test_calibrate_both_axes_by_default():
    machine, tool = make({"x": 121.0, "y": 96.4}, shaper=("smooth_flatness", 110.0, 0.05))
    machine.shapers[1].params.freq = 100.0
    results = tool.cmd_BELT_STRETCH_CALIBRATE(FakeGcmd({"ACCEL": "20000", "SPAN": "0.12"}))
    assert [r["axis"] for r in results] == ["x", "y"]
    assert results[0]["freq"] == pytest.approx(121.0, rel=0.01)
    assert results[1]["freq"] == pytest.approx(96.4, rel=0.01)


def test_calibrate_names_a_mode_it_cannot_reach():
    machine, tool = make({"x": 121.0, "y": 96.4}, second_mode=(76.0, 0.04, 0.4))
    gcmd = FakeGcmd({"AXIS": "y", "ACCEL": "20000", "FREQ": "100"})
    result = tool.cmd_BELT_STRETCH_CALIBRATE(gcmd)[0]
    # The belt mode is still found and nulled...
    assert result["freq"] == pytest.approx(96.4, rel=0.02) and result["improved"]
    # ...and the mode the stretch term cannot reach is named
    assert result["final_um"] > 1.0
    assert result["final_freq"] == pytest.approx(76.0, rel=0.05)
    assert any("Another mode keeps ringing" in m for m in gcmd.msgs)


def test_calibrate_restores_the_shaper_when_it_fails():
    machine, tool = make({"x": 121.0, "y": 96.4})
    machine.response = lambda move, t_end: [
        Sample(t_end + i / 3200.0, 0.0, 0.0, 0.0) for i in range(700)]
    with pytest.raises(FakeGcmd.error) as err:
        tool.cmd_BELT_STRETCH_CALIBRATE(FakeGcmd({"AXIS": "y", "ACCEL": "20000"}))
    assert "No ringing could be measured" in str(err.value)
    y = machine.shapers[1].params
    assert (y.type, y.freq, y.zeta) == ("smooth_mzv", 100.0, 0.1)
    assert machine.map_enabled
    del machine.objects["input_shaper"]
    with pytest.raises(FakeGcmd.error) as err:
        tool.cmd_BELT_STRETCH_CALIBRATE(FakeGcmd({"AXIS": "y"}))
    assert "requires an [input_shaper]" in str(err.value)


def test_calibrate_map_measures_every_grid_point():
    # A belt whose Y frequency really depends on where the toolhead is
    def true_freq(axis, x, y):
        return 121.0 if axis == "x" else 100.0 - 0.02 * abs(y - 150.0) + 0.01 * (x - 150.0)
    machine, tool = make(true_freq, shaper=("smooth_flatness", 99.0, 0.05))
    tool.x_points, tool.y_points = [60.0, 240.0], [60.0, 150.0, 240.0]
    gcmd = FakeGcmd({"AXIS": "y", "ACCEL": "20000", "MAP": "1"})
    results = tool.cmd_BELT_STRETCH_CALIBRATE(gcmd)
    assert len(results) == 6
    for r in results:
        x, y = r["point"]
        assert r["freq"] == pytest.approx(true_freq("y", x, y), rel=0.008)
    text = "\n".join(gcmd.msgs)
    assert "[belt_frequency_map]" in text and "x_points: 60.0, 240.0" in text
    assert "freq_y:" in text and "Largest ringing left" in text
    # The section printed parses back into the same numbers, row by row
    section = next(m for m in gcmd.msgs if m.startswith("[belt_frequency_map]"))
    body = section.split("freq_y:")[1]
    printed = [float(v) for v in body.replace("\n", " ").split(",")]
    assert printed == pytest.approx([r["freq"] for r in results], abs=0.006)
    # MAP=1 never applies anything
    y = machine.shapers[1].params
    assert (y.type, y.freq) == ("smooth_flatness", 99.0)
    # Without a grid there is nothing to do
    machine2, tool2 = make({"x": 121.0, "y": 96.4})
    with pytest.raises(FakeGcmd.error) as err:
        tool2.cmd_BELT_STRETCH_CALIBRATE(FakeGcmd({"AXIS": "y", "MAP": "1"}))
    assert "x_points and y_points" in str(err.value)


def test_calibrate_map_physics_fit_probes_five_points_and_emits_dense_grid():
    bfm = importlib.import_module("extras.belt_frequency_map")

    def true_freq(axis, x, y):
        if axis == "x":
            return 121.0
        inv_k = bfm.corexy_belt_geom_compliance(
            x, y, (30.0, 270.0), (30.0, 270.0))
        eta = (y - 150.0) / 120.0
        c = (1.0 / 100.0 ** 2) * (0.65 + 0.35 * inv_k + 0.03 * eta)
        return 1.0 / (c ** 0.5)

    machine, tool = make(true_freq, shaper=("smooth_flatness", 100.0, 0.05))
    tool.x_points, tool.y_points = [30.0, 150.0, 270.0], [30.0, 150.0, 270.0]
    gcmd = FakeGcmd({
        "AXIS": "y", "ACCEL": "20000", "MAP": "1",
        "PHYSICS_FIT": "1", "GRID_POINTS": "5",
    })
    results = tool.cmd_BELT_STRETCH_CALIBRATE(gcmd)
    # Only 5 points probed (4 corners + center), not 9
    assert len(results) == 5
    probed = [r["point"] for r in results]
    assert probed == [(30.0, 30.0), (270.0, 30.0), (30.0, 270.0),
                      (270.0, 270.0), (150.0, 150.0)]
    section = next(m for m in gcmd.msgs if m.startswith("[belt_frequency_map]"))
    assert "x_points: 30.0, 90.0, 150.0, 210.0, 270.0" in section
    assert "y_points: 30.0, 90.0, 150.0, 210.0, 270.0" in section
    body = section.split("freq_y:")[1]
    printed = [float(v) for v in body.replace("\n", " ").split(",")]
    assert len(printed) == 25
    # Verify the emitted 5x5 grid accurately predicts an unprobed mid-edge point
    xs5 = [30.0, 90.0, 150.0, 210.0, 270.0]
    grid = bfm.BeltFrequencyGrid(xs5, xs5, [121.0] * 25, printed)
    assert grid.get_freq("y", 90.0, 30.0) == pytest.approx(
        true_freq("y", 90.0, 30.0), rel=0.015)
    assert grid.get_freq("y", 150.0, 210.0) == pytest.approx(
        true_freq("y", 150.0, 210.0), rel=0.015)
    assert any("5-point physics fit (5 probes -> 5x5 grid" in m for m in gcmd.msgs)


# ----------------------------------------------------------------------
# scripts/analyze_belt_modes.py
# ----------------------------------------------------------------------


def _write_raw(path, times, y_values):
    with open(path, "w") as fh:
        fh.write("#time,accel_x,accel_y,accel_z\n")
        for t, v in zip(times, y_values):
            fh.write("%.6f,%.6f,%.6f,%.6f\n" % (t, 0.0, v, 9806.0))


def test_mode_script_reads_raw_files_and_reports(tmp_path):
    t = np.arange(0.0, 12.0, 1.0 / 2000.0)
    belt_mode = belt._sweep_response(95.0, 0.05, t)
    racking = belt._sweep_response(118.0, 0.05, t)
    # Sensors sampled at their own rates and times, the right one mounted backwards
    tl = np.arange(0.2, 11.8, 1.0 / 3200.0)
    tr = np.arange(0.2003, 11.8, 1.0 / 3150.0)
    _write_raw(tmp_path / "left.csv", tl, np.interp(tl, t, belt_mode - 0.5 * racking))
    _write_raw(tmp_path / "right.csv", tr, -np.interp(tr, t, belt_mode + 0.5 * racking))
    signals = {"left": modes_script.parse_raw(str(tmp_path / "left.csv"), "y"),
               "right": modes_script.parse_raw(str(tmp_path / "right.csv"), "y")}
    modes = modes_script.analyze(np, ra, signals)
    # (a fast sweep reads each peak a few Hz late)
    assert modes["belt_freq"] == pytest.approx(95.0, abs=4.0)
    assert modes["racking_freq"] == pytest.approx(118.0, abs=5.0)
    lines = modes_script.report(modes)
    text = "\n".join(lines)
    assert "mounted the other way round, corrected: right" in text
    assert "Verdict: two modes" in text and "second zero" in text
    # One clean mode
    _write_raw(tmp_path / "right1.csv", tr, np.interp(tr, t, belt_mode))
    _write_raw(tmp_path / "left1.csv", tl, np.interp(tl, t, belt_mode))
    single = modes_script.analyze(np, ra, {
        "left": modes_script.parse_raw(str(tmp_path / "left1.csv"), "y"),
        "right": modes_script.parse_raw(str(tmp_path / "right1.csv"), "y")})
    assert "Verdict: single mode" in "\n".join(modes_script.report(single))


def test_mode_script_rejects_unusable_recordings(tmp_path):
    (tmp_path / "empty.csv").write_text("#time,accel_x,accel_y,accel_z\n")
    with pytest.raises(ValueError):
        modes_script.parse_raw(str(tmp_path / "empty.csv"), "y")
    ta = np.arange(0.0, 5.0, 1.0 / 1000.0)
    tb = np.arange(4.5, 9.5, 1.0 / 1000.0)
    with pytest.raises(ValueError) as err:
        modes_script.analyze(np, ra, {"left": (list(ta), list(np.sin(ta))),
                                      "right": (list(tb), list(np.sin(tb)))})
    assert "same sweep" in str(err.value)
