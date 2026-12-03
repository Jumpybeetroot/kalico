"""Tests for the belt-frequency map and what follows it:

  - ``klippy/extras/belt_frequency_map.py`` (grid, interpolation, gains)
  - the map-scaled belt-stretch term in ``klippy/chelper/kin_shaper.c``, on a small
    library built from the real chelper sources: with a map the step generator's
    position must match a smoother tuned to the local belt frequency
  - the smoother window option and stretch kernel in ``shaper_defs`` / ``input_shaper``
  - the feedforward table generator's load model following the map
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


bfm = _load("belt_frequency_map_under_test", EXTRAS / "belt_frequency_map.py")
sd = _load("shaper_defs_map_test", EXTRAS / "shaper_defs.py")
fft = _load("tmc4671_ff_table_map_test", EXTRAS / "tmc4671_ff_table.py")

XS, YS = [30.0, 150.0, 270.0], [30.0, 150.0, 270.0]
FREQ_X = [131.0, 128.0, 131.2, 126.1, 122.4, 126.0, 130.8, 127.9, 131.1]
FREQ_Y = [101.5, 104.0, 101.3, 96.2, 98.7, 96.0, 101.4, 103.8, 101.6]


def _grid(**kwargs):
    return bfm.BeltFrequencyGrid(XS, YS, FREQ_X, FREQ_Y, **kwargs)


# ----------------------------------------------------------------------
# The map
# ----------------------------------------------------------------------


def _mean_compliance(*freqs):
    return (sum(1.0 / f ** 2 for f in freqs) / len(freqs)) ** -0.5


def test_lookup_is_bilinear_in_compliance_and_clamped():
    grid = _grid()
    # Grid points are returned exactly
    assert grid.get_freq("x", 30.0, 30.0) == pytest.approx(131.0, abs=1e-9)
    assert grid.get_freq("x", 150.0, 150.0) == pytest.approx(122.4, abs=1e-9)
    assert grid.get_freq("y", 270.0, 270.0) == pytest.approx(101.6, abs=1e-9)
    # Halfway along an edge and in the middle of a cell: the mean of 1 / f^2
    assert grid.get_freq("x", 90.0, 30.0) == pytest.approx(_mean_compliance(131.0, 128.0))
    assert grid.get_freq("x", 90.0, 90.0) == pytest.approx(
        _mean_compliance(131.0, 128.0, 126.1, 122.4))
    # ...which for a real map is within a hair of the mean frequency
    assert grid.get_freq("x", 90.0, 30.0) == pytest.approx(129.5, abs=0.05)
    assert bfm.bilinear([0.0, 2.0], [0.0, 2.0], [1.0, 3.0, 5.0, 7.0], 1.0, 1.0) == 4.0
    # Outside the grid the edge value holds
    assert grid.get_freq("x", -50.0, -50.0) == pytest.approx(131.0, abs=1e-9)
    assert grid.get_freq("y", 500.0, 150.0) == pytest.approx(96.0, abs=1e-9)
    assert bfm.grid_cell([0.0, 1.0, 2.0], 1.0) == (1, 0.0)
    assert bfm.grid_cell([5.0], 99.0) == (0, 0.0)
    # A single row, column or point is a valid map
    line = bfm.BeltFrequencyGrid([0.0, 100.0], [50.0], [100.0, 110.0], [90.0, 90.0])
    assert 100.0 < line.get_freq("x", 25.0, 999.0) < 102.5
    point = bfm.BeltFrequencyGrid([0.0], [0.0], [100.0], [90.0])
    assert point.get_freq("y", 3.0, 4.0) == pytest.approx(90.0)


def test_spread_mid_frequency_and_gains():
    grid = _grid(residual_spread=0.02)
    assert grid.get_spread("x") == pytest.approx((131.2 - 122.4) / (131.2 + 122.4))
    assert grid.get_mid_freq("x") == pytest.approx(0.5 * (131.2 + 122.4))
    assert grid.get_residual_spread() == 0.02
    gains = grid.stretch_gains("x", 128.0)
    assert len(gains) == 9
    assert gains[1] == pytest.approx(0.0)                       # tuned frequency: nothing extra
    assert gains[4] == pytest.approx((128.0 / 122.4) ** 2 - 1.0)  # softer spot: more stretch
    assert gains[0] < 0.0                                       # stiffer spot: less
    assert grid.get_points() == (XS, YS)


@pytest.mark.parametrize("xs,ys,fx,fy,needle", [
    ([], YS, FREQ_X, FREQ_Y, "x_points must hold"),
    (list(range(9)), [0.0], [100.0] * 9, [100.0] * 9, "x_points must hold"),
    ([30.0, 30.0, 270.0], YS, FREQ_X, FREQ_Y, "ascending"),
    (XS, [270.0, 150.0, 30.0], FREQ_X, FREQ_Y, "ascending"),
    (XS, YS, FREQ_X[:8], FREQ_Y, "freq_x must hold 9"),
    (XS, YS, FREQ_X, [0.0] + FREQ_Y[1:], "freq_y values must be positive"),
])
def test_unusable_grids_are_rejected(xs, ys, fx, fy, needle):
    with pytest.raises(ValueError) as err:
        bfm.BeltFrequencyGrid(xs, ys, fx, fy)
    assert needle in str(err.value)


def test_config_object_reports_and_serves_the_map():
    class Gcode:
        def __init__(self):
            self.commands = {}

        def register_command(self, name, func, desc=None):
            self.commands[name] = func

    class Printer:
        def __init__(self):
            self.gcode = Gcode()

        def lookup_object(self, name, default=None):
            if name == "gcode":
                return self.gcode
            return type("TH", (), {"get_position": lambda s: [150.0, 150.0, 5.0, 0.0]})()

    class Config:
        error = type("ConfigError", (Exception,), {})

        def __init__(self, vals):
            self.vals, self.printer = vals, Printer()

        def get_printer(self):
            return self.printer

        def getfloatlist(self, key, default=None):
            return self.vals[key]

        def getfloat(self, key, default=None, minval=None, maxval=None):
            return self.vals.get(key, default)

    vals = {"x_points": XS, "y_points": YS, "freq_x": FREQ_X, "freq_y": FREQ_Y}
    cfg = Config(vals)
    obj = bfm.load_config(cfg)
    assert obj.get_residual_spread() == bfm.DEFAULT_RESIDUAL_SPREAD
    assert obj.get_status()["freq_x"] == FREQ_X

    class Gcmd:
        def __init__(self, params):
            self.params, self.msgs = params, []

        def get_float(self, key, default=None):
            return self.params.get(key, default)

        def respond_info(self, msg):
            self.msgs.append(msg)

    here = Gcmd({})
    cfg.printer.gcode.commands["BELT_FREQUENCY_MAP"](here)
    assert "X150.0 Y150.0: x = 122.4 Hz, y = 98.7 Hz" in here.msgs[0]
    there = Gcmd({"X": 30.0, "Y": 30.0})
    cfg.printer.gcode.commands["BELT_FREQUENCY_MAP"](there)
    assert "x = 131.0 Hz" in there.msgs[0]
    with pytest.raises(Config.error) as err:
        bfm.load_config(Config(dict(vals, freq_y=FREQ_Y[:4])))
    assert "freq_y must hold 9" in str(err.value)
    assert bfm.MAX_POINTS == 8
    assert "#define STRETCH_MAP_MAX 8" in (CHELPER / "kin_shaper.c").read_text()


# ----------------------------------------------------------------------
# 5-point physics-shaped belt map fitter
# ----------------------------------------------------------------------


def _synthetic_corexy_freq(x, y, base_hz=111.0, span_weight=0.35,
                           y_grad=0.04, beam_bend=0.02, margin_mm=45.0):
    """Realistic CoreXY span-stiffness + frame + Y-gradient + X-beam field."""
    # Active belt span lengths on a 300x300 CoreXY bed (independent of model margin_frac)
    x0, x1, y0, y1 = 30.0, 270.0, 30.0, 270.0
    xc, yc = 150.0, 150.0
    l_a1 = (y - y0) + (x - x0) + margin_mm
    l_a2 = (y1 - y) + (x1 - x) + margin_mm
    l_b1 = (y - y0) + (x1 - x) + margin_mm
    l_b2 = (y1 - y) + (x - x0) + margin_mm
    k_geom = 0.5 * (1.0 / l_a1 + 1.0 / l_a2 + 1.0 / l_b1 + 1.0 / l_b2)
    k_mid = 2.0 / ((y1 - y0) + margin_mm)
    inv_k_norm = k_mid / k_geom
    xi = (x - xc) / (0.5 * (x1 - x0))
    eta = (y - yc) / (0.5 * (y1 - y0))
    c_mid = 1.0 / (base_hz * base_hz)
    c = c_mid * (
        (1.0 - span_weight)
        + span_weight * inv_k_norm
        + y_grad * eta
        + beam_bend * (1.0 - xi * xi)
    )
    return 1.0 / (c ** 0.5)


def test_five_point_physics_fit_beats_3x3_bilinear_on_corexy_bed_field():
    xs3 = [30.0, 150.0, 270.0]
    ys3 = [30.0, 150.0, 270.0]

    # 3x3 bilinear map (9 measurements)
    fx_3x3 = [_synthetic_corexy_freq(x, y, base_hz=172.0, beam_bend=0.0)
              for y in ys3 for x in xs3]
    fy_3x3 = [_synthetic_corexy_freq(x, y, base_hz=111.0, beam_bend=0.015)
              for y in ys3 for x in xs3]
    grid_3x3 = bfm.BeltFrequencyGrid(xs3, ys3, fx_3x3, fy_3x3)

    # 5-point physics fit (4 corners + center = 5 measurements -> 5x5 grid)
    pts5 = bfm.five_point_positions(xs3, ys3)
    assert len(pts5) == 5
    fx_5 = [_synthetic_corexy_freq(x, y, base_hz=172.0, beam_bend=0.0)
            for x, y in pts5]
    fy_5 = [_synthetic_corexy_freq(x, y, base_hz=111.0, beam_bend=0.015)
            for x, y in pts5]
    grid_phys, models = bfm.fit_physics_grid(pts5, fx_5, fy_5, grid_size=5)
    assert not models["x"].degraded and not models["y"].degraded
    assert len(grid_phys.xs) == 5 and len(grid_phys.ys) == 5

    # Evaluate both maps on a dense 11x11 ground-truth grid
    test_xs = bfm.linspace(30.0, 270.0, 11)
    test_ys = bfm.linspace(30.0, 270.0, 11)
    for axis, base_hz, bend in (("x", 172.0, 0.0), ("y", 111.0, 0.015)):
        err_phys = []
        err_3x3 = []
        for y in test_ys:
            for x in test_xs:
                truth = _synthetic_corexy_freq(
                    x, y, base_hz=base_hz, beam_bend=bend)
                err_phys.append(abs(grid_phys.get_freq(axis, x, y) - truth) / truth)
                err_3x3.append(abs(grid_3x3.get_freq(axis, x, y) - truth) / truth)
        rms_phys = (sum(e * e for e in err_phys) / len(err_phys)) ** 0.5
        rms_3x3 = (sum(e * e for e in err_3x3) / len(err_3x3)) ** 0.5
        assert max(err_phys) < max(err_3x3)
        assert rms_phys < rms_3x3
        assert max(err_phys) < 0.015


@pytest.mark.parametrize("n_pts", [1, 2, 3, 4])
def test_physics_fit_degrades_gracefully_with_fewer_than_five_points(n_pts):
    all_pts = [(30.0, 30.0), (270.0, 30.0), (30.0, 270.0), (270.0, 270.0)]
    pts = all_pts[:n_pts]
    freqs = [_synthetic_corexy_freq(x, y, base_hz=110.0) for x, y in pts]
    model = bfm.fit_physics_compliance(
        pts, freqs, x_bounds=(30.0, 270.0), y_bounds=(30.0, 270.0))
    assert model.degraded
    assert model.n_points == n_pts
    # Predictions across the whole bed stay positive, finite, and sane
    for y in (30.0, 150.0, 270.0):
        for x in (30.0, 150.0, 270.0):
            f = model.predict_freq(x, y)
            assert math.isfinite(f) and 50.0 < f < 250.0
    if n_pts == 1:
        assert model.predict_freq(150.0, 150.0) == pytest.approx(freqs[0])
        assert model.predict_freq(270.0, 270.0) == pytest.approx(freqs[0])


def test_physics_fit_rejects_empty_or_non_positive():
    with pytest.raises(ValueError):
        bfm.fit_physics_compliance([], [])
    with pytest.raises(ValueError):
        bfm.fit_physics_compliance([(30.0, 30.0)], [0.0])


def test_physics_fit_config_mode_populates_standard_grid():
    class Gcode:
        def __init__(self):
            self.commands = {}

        def register_command(self, name, func, desc=None):
            self.commands[name] = func

    class Printer:
        def __init__(self):
            self.gcode = Gcode()

        def lookup_object(self, name, default=None):
            if name == "gcode":
                return self.gcode
            return type("TH", (), {"get_position": lambda s: [150.0, 150.0, 5.0, 0.0]})()

    class Config:
        error = type("ConfigError", (Exception,), {})

        def __init__(self, vals):
            self.vals, self.printer = vals, Printer()

        def get_printer(self):
            return self.printer

        def getboolean(self, key, default=None):
            return bool(self.vals.get(key, default))

        def getint(self, key, default=None, minval=None, maxval=None):
            return int(self.vals.get(key, default))

        def getfloatlist(self, key, default=None):
            return self.vals.get(key, default)

        def getfloat(self, key, default=None, minval=None, maxval=None):
            return float(self.vals.get(key, default))

    pts5 = bfm.five_point_positions([30.0, 270.0], [30.0, 270.0])
    cal_flat = [coord for pt in pts5 for coord in pt]
    cal_fx = [_synthetic_corexy_freq(x, y, base_hz=172.0) for x, y in pts5]
    cal_fy = [_synthetic_corexy_freq(x, y, base_hz=111.0) for x, y in pts5]
    cfg = Config({
        "physics_fit": True,
        "grid_points": 5,
        "cal_points": cal_flat,
        "cal_freq_x": cal_fx,
        "cal_freq_y": cal_fy,
    })
    obj = bfm.load_config(cfg)
    status = obj.get_status()
    assert status["physics_fit"] is True
    assert len(status["x_points"]) == 5 and len(status["y_points"]) == 5
    assert len(status["freq_x"]) == 25 and len(status["freq_y"]) == 25
    assert obj.get_freq("y", 150.0, 150.0) == pytest.approx(cal_fy[-1], rel=0.01)


# ----------------------------------------------------------------------
# Stretch kernel and window in shaper_defs / input_shaper
# ----------------------------------------------------------------------


def _poly(coeffs, tau):
    val = 0.0
    for c in coeffs[::-1]:
        val = val * tau + c
    return val


@pytest.mark.parametrize("window", [None, 0.45, 1.0])
def test_stretch_kernel_is_the_stretch_term_of_smooth_flatness(window):
    freq = 100.0
    alpha = sd.flatness_window_alpha(window)
    full, t_sm = sd.get_flatness_smoother(freq, 0.0, normalize_coeffs=False,
                                          window_alpha=window)
    bell, _ = sd.get_flatness_bell_smoother(freq, normalize_coeffs=False,
                                            window_alpha=window)
    stretch, t_st = sd.get_flatness_stretch_kernel(freq, normalize_coeffs=False,
                                                   window_alpha=window)
    assert t_st == pytest.approx(t_sm) == pytest.approx(alpha / freq)
    # Undamped: smooth_flatness = bell + stretch term, point by point
    for tau in (-0.5, -0.31, 0.0, 0.2, 0.5):
        assert _poly(full, tau) == pytest.approx(_poly(bell, tau) + _poly(stretch, tau),
                                                 abs=1e-9)
    # It carries no net motion and no net velocity; its second moment is 2 / w^2
    n = 4000
    taus = [-0.5 + (i + 0.5) / n for i in range(n)]
    area = sum(_poly(stretch, t) for t in taus) / n
    first = sum(t * _poly(stretch, t) for t in taus) / n
    second = sum(t * t * _poly(stretch, t) for t in taus) / n * t_sm ** 2
    assert area == pytest.approx(0.0, abs=1e-6) and first == pytest.approx(0.0, abs=1e-9)
    assert second == pytest.approx(2.0 / (2.0 * math.pi * freq) ** 2, rel=1e-4)


def _import_input_shaper():
    """extras.input_shaper with klippy.chelper stubbed (it needs the compiled helper)."""
    if KLIPPY_DIR not in sys.path:
        sys.path.insert(0, KLIPPY_DIR)
    names = ("klippy", "klippy.chelper", "extras.input_shaper")
    saved = {k: sys.modules.get(k) for k in names}
    klippy_pkg = types.ModuleType("klippy")
    klippy_pkg.chelper = types.ModuleType("klippy.chelper")
    sys.modules["klippy"] = klippy_pkg
    sys.modules["klippy.chelper"] = klippy_pkg.chelper
    sys.modules.pop("extras.input_shaper", None)
    try:
        return importlib.import_module("extras.input_shaper")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev


class _ShaperConfig:
    error = type("ConfigError", (Exception,), {})

    def __init__(self, vals):
        self.vals = vals

    def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
        return self.vals.get(key, default)


class _Gcmd:
    error = type("GcmdError", (Exception,), {})

    def __init__(self, params):
        self.params = params

    def get_float(self, key, default=None, minval=None, maxval=None, above=None):
        return self.params.get(key, default)


def test_smoother_window_option_and_stretch_kernel_in_input_shaper():
    ins = _import_input_shaper()
    sdm = importlib.import_module("extras.shaper_defs")
    base = {"shaper_freq_x": 100.0, "damping_ratio_x": 0.05}
    plain = ins.TypedInputSmootherParams("x", "smooth_flatness", _ShaperConfig(base))
    n, coeffs, t_sm = plain.get_smoother()
    assert t_sm == pytest.approx(0.70 / 100.0)
    assert "smoother_window" not in plain.get_status()
    # Without the option nothing changes
    assert (coeffs, t_sm) == sdm.get_flatness_smoother(100.0, 0.05, normalize_coeffs=False)
    short = ins.TypedInputSmootherParams(
        "x", "smooth_flatness", _ShaperConfig(dict(base, smoother_window_x=0.5)))
    assert short.get_smoother()[2] == pytest.approx(0.5 / 100.0)
    assert short.get_status()["smoother_window"] == "0.500"
    kn, kcoeffs, kt, kref = short.get_stretch_kernel()
    assert (kn, kref) == (5, 100.0) and kt == pytest.approx(0.005)
    # SET_INPUT_SHAPER SMOOTHER_WINDOW_X=
    short.update("smooth_flatness", _Gcmd({"SMOOTHER_WINDOW_X": 0.9}))
    assert short.get_smoother()[2] == pytest.approx(0.9 / 100.0)
    # Other smoothers ignore the window and have no stretch kernel
    mzv = ins.TypedInputSmootherParams(
        "x", "smooth_mzv", _ShaperConfig(dict(base, smoother_window_x=0.5)))
    assert mzv.get_smoother()[1:] == (
        sdm.get_mzv_smoother(100.0, 0.05, normalize_coeffs=False)[0],
        sdm.get_mzv_smoother(100.0, 0.05, normalize_coeffs=False)[1])
    assert mzv.get_stretch_kernel() is None and "smoother_window" not in mzv.get_status()
    # A disabled smoother offers no stretch kernel
    axis = ins.AxisInputSmoother(short)
    assert axis.get_stretch_kernel() is not None
    axis.disable_shaping()
    assert axis.get_stretch_kernel() is None
    off = ins.TypedInputSmootherParams("y", "smooth_flatness", _ShaperConfig({}))
    assert off.get_stretch_kernel() is None


# ----------------------------------------------------------------------
# The map-scaled stretch term in the step generator's C code
# ----------------------------------------------------------------------

STUBS = r'''
#include <stdint.h>
struct stepcompress;
int stepcompress_append(struct stepcompress *sc, int sdir, double print_time, double step_time)
{ (void)sc; (void)sdir; (void)print_time; (void)step_time; return 0; }
int stepcompress_commit(struct stepcompress *sc) { (void)sc; return 0; }
int stepcompress_get_step_dir(struct stepcompress *sc) { (void)sc; return 0; }
'''


@pytest.fixture(scope="module")
def clib():
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "stubs.c").write_text(STUBS)
        so_path = tmp / "libchelper_map_test.so"
        sources = [str(CHELPER / name) for name in (
            "itersolve.c", "trapq.c", "kin_corexy.c", "kin_cartesian.c", "kin_shaper.c",
            "integrate.c")]
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-w", f"-I{CHELPER}", *sources,
             str(tmp / "stubs.c"), "-lm", "-o", str(so_path)],
            check=True)
        lib = ctypes.CDLL(str(so_path))
        dbl, ptr, dptr = ctypes.c_double, ctypes.c_void_p, ctypes.POINTER(ctypes.c_double)
        lib.trapq_alloc.restype = ptr
        lib.trapq_append.argtypes = [ptr] + [dbl] * 13
        lib.corexy_stepper_alloc.restype = ptr
        lib.corexy_stepper_alloc.argtypes = [ctypes.c_char]
        lib.cartesian_stepper_alloc.restype = ptr
        lib.cartesian_stepper_alloc.argtypes = [ctypes.c_char]
        lib.input_shaper_alloc.restype = ptr
        lib.input_shaper_set_sk.argtypes = [ptr, ptr]
        lib.input_shaper_set_smoother_params.argtypes = [ptr, ctypes.c_char, ctypes.c_int, dptr, dbl]
        lib.input_shaper_set_stretch_params.argtypes = [ptr, ctypes.c_char, ctypes.c_int, dptr, dbl]
        lib.input_shaper_set_stretch_map.argtypes = [ptr, ctypes.c_int, ctypes.c_int,
                                                     dptr, dptr, dptr, dptr]
        lib.itersolve_set_trapq.argtypes = [ptr, ptr, dbl]
        lib.itersolve_sample_positions.argtypes = [ptr, dbl, dbl, ctypes.c_int32, dptr]
        lib.itersolve_sample_positions.restype = ctypes.c_int32
        yield lib


def _arr(values):
    return (ctypes.c_double * max(1, len(values)))(*values)


ACCEL, SPEED = 25000.0, 300.0


class _Rig:
    """One shaped stepper on a queue with a single accel / cruise / decel move."""

    def __init__(self, clib, kind, start, direction, zeta=0.05):
        self.clib, self.zeta = clib, zeta
        self.tq = clib.trapq_alloc()
        if kind in ("x", "y"):
            base = clib.cartesian_stepper_alloc(kind.encode())
        else:
            base = clib.corexy_stepper_alloc(kind.encode())
        self.sk = clib.input_shaper_alloc()
        assert clib.input_shaper_set_sk(self.sk, base) == 0
        clib.itersolve_set_trapq(self.sk, self.tq, 0.0125)
        t_acc = SPEED / ACCEL
        rx, ry = direction
        clib.trapq_append(self.tq, 1.0, t_acc, 0.03, t_acc, start[0], start[1], 0.0,
                          rx, ry, 0.0, 0.0, SPEED, ACCEL)
        dist = SPEED * (t_acc + 0.03)
        clib.trapq_append(self.tq, 1.0 + 2 * t_acc + 0.03, 0.0, 0.3, 0.0,
                          start[0] + rx * dist, start[1] + ry * dist, 0.0,
                          rx, ry, 0.0, 0.0, 0.0, 0.0)
        self.t_end = 1.0 + 2 * t_acc + 0.03

    def smoother(self, freqs, window=None):
        """smooth_flatness on both axes at the given (x, y) frequencies."""
        for axis, freq in zip("xy", freqs):
            coeffs, t_sm = sd.get_flatness_smoother(
                freq, self.zeta, normalize_coeffs=False, window_alpha=window)
            assert self.clib.input_shaper_set_smoother_params(
                self.sk, axis.encode(), len(coeffs), _arr(coeffs), t_sm) == 0

    def stretch(self, freqs, grid=None, window=None, axes="xy"):
        """Stretch kernels for reference frequencies ``freqs`` and a map (None = off)."""
        for axis, freq in zip("xy", freqs):
            if axis not in axes:
                continue
            coeffs, t_sm = sd.get_flatness_stretch_kernel(
                freq, normalize_coeffs=False, window_alpha=window)
            assert self.clib.input_shaper_set_stretch_params(
                self.sk, axis.encode(), len(coeffs), _arr(coeffs), t_sm) == 0
        if grid is None:
            return self.clib.input_shaper_set_stretch_map(
                self.sk, 0, 0, _arr([]), _arr([]), _arr([]), _arr([]))
        xs, ys = grid.get_points()
        return self.clib.input_shaper_set_stretch_map(
            self.sk, len(xs), len(ys), _arr(xs), _arr(ys),
            _arr(grid.stretch_gains("x", freqs[0])), _arr(grid.stretch_gains("y", freqs[1])))

    def sample(self, n=260, step=0.00025):
        buf = (ctypes.c_double * n)()
        got = self.clib.itersolve_sample_positions(self.sk, 0.995, step, n, buf)
        assert got == n
        return list(buf)


def _max_diff(a, b):
    return max(abs(p - q) for p, q in zip(a, b))


def _flat_grid(fx, fy):
    return bfm.BeltFrequencyGrid([0.0, 300.0], [0.0, 300.0], [fx] * 4, [fy] * 4)


@pytest.mark.parametrize("kind,direction", [("x", (1.0, 0.0)), ("y", (0.0, 1.0)),
                                           ("+", (1.0, 0.0)), ("-", (0.0, 1.0)),
                                           ("+", (0.6, 0.8))])
def test_map_makes_the_smoother_match_one_tuned_to_the_local_frequency(clib, kind, direction):
    ref, local = (128.0, 98.0), (117.0, 108.0)
    start = (100.0, 100.0)
    # Smoother tuned to the reference, with a map that says the belt is at 'local' here
    mapped = _Rig(clib, kind, start, direction, zeta=0.0)
    mapped.smoother(ref)
    assert mapped.stretch(ref, _flat_grid(*local)) == 0
    # A smoother with the same window as the reference, but its stretch term at 'local':
    # build it as the reference bell plus the local stretch kernel through the same map
    # machinery turned around (tuned to local, map says local -> gain 0)
    plain_ref = _Rig(clib, kind, start, direction, zeta=0.0)
    plain_ref.smoother(ref)
    got, base = mapped.sample(), plain_ref.sample()
    # The map changes the motor path during acceleration...
    assert _max_diff(got, base) > 0.002
    # ...by exactly (1/w_local^2 - 1/w_ref^2) times the bell-smoothed acceleration. In
    # the middle of the ramp the 5-8 ms kernels sit inside the 12 ms of constant
    # acceleration, so the extra stretch is a * (1/w_local^2 - 1/w_ref^2) per axis
    idx = int(round((1.0 + 0.5 * SPEED / ACCEL - 0.995) / 0.00025))
    extra = []
    for i, d in enumerate(direction):
        w_ref, w_loc = 2 * math.pi * ref[i], 2 * math.pi * local[i]
        extra.append(ACCEL * d * (1.0 / w_loc ** 2 - 1.0 / w_ref ** 2))
    if kind == "x":
        want = extra[0]
    elif kind == "y":
        want = extra[1]
    elif kind == "+":
        want = extra[0] + extra[1]
    else:
        want = extra[0] - extra[1]
    assert got[idx] - base[idx] == pytest.approx(want, abs=2e-5)
    # At rest and at constant speed the map changes nothing
    assert got[0] == pytest.approx(base[0], abs=1e-9)
    cruise = int(round((1.0 + SPEED / ACCEL + 0.015 - 0.995) / 0.00025))
    assert got[cruise] == pytest.approx(base[cruise], abs=1e-7)
    assert got[-1] == pytest.approx(base[-1], abs=1e-9)


def test_map_at_the_tuned_frequency_and_no_map_change_nothing(clib):
    ref = (128.0, 98.0)
    plain = _Rig(clib, "+", (100.0, 100.0), (0.6, 0.8))
    plain.smoother(ref)
    base = plain.sample()
    same = _Rig(clib, "+", (100.0, 100.0), (0.6, 0.8))
    same.smoother(ref)
    assert same.stretch(ref, _flat_grid(*ref)) == 0          # gain 0 everywhere
    assert _max_diff(same.sample(), base) == 0.0
    # Stretch kernels without a map: unused
    kernels_only = _Rig(clib, "+", (100.0, 100.0), (0.6, 0.8))
    kernels_only.smoother(ref)
    assert kernels_only.stretch(ref, None) == 0
    assert _max_diff(kernels_only.sample(), base) == 0.0
    # A map without stretch kernels: unused
    map_only = _Rig(clib, "+", (100.0, 100.0), (0.6, 0.8))
    map_only.smoother(ref)
    xs = _arr([0.0, 300.0])
    assert clib.input_shaper_set_stretch_map(
        map_only.sk, 2, 2, xs, xs, _arr([0.5] * 4), _arr([0.5] * 4)) == 0
    assert _max_diff(map_only.sample(), base) == 0.0
    # Setting the smoother again drops a stretch kernel set before it
    reset = _Rig(clib, "+", (100.0, 100.0), (0.6, 0.8))
    reset.smoother(ref)
    assert reset.stretch(ref, _flat_grid(110.0, 90.0)) == 0
    assert _max_diff(reset.sample(), base) > 0.002
    reset.smoother(ref)
    assert _max_diff(reset.sample(), base) == 0.0


def test_map_gain_follows_the_toolhead_position(clib):
    ref = (128.0, 98.0)
    # X belt frequency falls from 128 Hz at x = 0 to 100 Hz at x = 300
    grid = bfm.BeltFrequencyGrid([0.0, 300.0], [0.0, 300.0],
                                 [128.0, 100.0, 128.0, 100.0], [98.0] * 4)
    extra = {}
    for x0 in (5.0, 140.0, 280.0):
        mapped = _Rig(clib, "x", (x0, 150.0), (1.0, 0.0), zeta=0.0)
        mapped.smoother(ref)
        assert mapped.stretch(ref, grid) == 0
        plain = _Rig(clib, "x", (x0, 150.0), (1.0, 0.0), zeta=0.0)
        plain.smoother(ref)
        idx = int(round((1.0 + 0.5 * SPEED / ACCEL - 0.995) / 0.00025))
        extra[x0] = mapped.sample()[idx] - plain.sample()[idx]
        x_here = x0 + 0.5 * ACCEL * (0.5 * SPEED / ACCEL) ** 2
        f_here = grid.get_freq("x", x_here, 150.0)
        want = ACCEL * (1.0 / (2 * math.pi * f_here) ** 2 - 1.0 / (2 * math.pi * 128.0) ** 2)
        # The step generator and the map agree on the frequency between grid points
        assert extra[x0] == pytest.approx(want, rel=0.03, abs=2e-6)
    assert extra[5.0] < extra[140.0] < extra[280.0]


def test_stretch_setters_reject_what_they_cannot_use(clib):
    rig = _Rig(clib, "+", (100.0, 100.0), (1.0, 0.0))
    coeffs, t_sm = sd.get_flatness_stretch_kernel(128.0, normalize_coeffs=False)
    arr = _arr(coeffs)
    # No smoother on the axis yet
    assert clib.input_shaper_set_stretch_params(rig.sk, b"x", len(coeffs), arr, t_sm) == -1
    rig.smoother((128.0, 98.0))
    assert clib.input_shaper_set_stretch_params(rig.sk, b"x", len(coeffs), arr, t_sm) == 0
    # A window that is not the smoother's
    assert clib.input_shaper_set_stretch_params(rig.sk, b"x", len(coeffs), arr, 2 * t_sm) == -1
    assert clib.input_shaper_set_stretch_params(rig.sk, b"z", len(coeffs), arr, t_sm) == -1
    assert clib.input_shaper_set_stretch_params(rig.sk, b"x", 0, arr, 0.0) == 0   # clear
    ok = _arr([0.0, 300.0])
    zeros = _arr([0.0] * 81)
    assert clib.input_shaper_set_stretch_map(rig.sk, 9, 2, zeros, ok, zeros, zeros) == -1
    assert clib.input_shaper_set_stretch_map(rig.sk, 2, 0, ok, ok, zeros, zeros) == -1
    assert clib.input_shaper_set_stretch_map(
        rig.sk, 2, 2, _arr([300.0, 0.0]), ok, zeros, zeros) == -1
    assert clib.input_shaper_set_stretch_map(rig.sk, 1, 1, ok, ok, zeros, zeros) == 0
    assert clib.input_shaper_set_stretch_map(rig.sk, 0, 0, ok, ok, zeros, zeros) == 0


# ----------------------------------------------------------------------
# Feedforward table load model following the map
# ----------------------------------------------------------------------


def test_planned_load_follows_a_changing_belt_frequency():
    load = fft.PlannedLoad(100.0, 0.6)
    load.reset()
    for _ in range(1200):
        load.advance(20000.0, 0.00025)
    assert load.defl == pytest.approx(20000.0 / (2 * math.pi * 100.0) ** 2, rel=1e-3)
    load.set_freq(80.0)
    assert load.omega == pytest.approx(2 * math.pi * 80.0)
    assert load.damping == pytest.approx(2 * 0.6 * 2 * math.pi * 80.0)
    for _ in range(1200):
        load.advance(20000.0, 0.00025)
    # Softer belt: more stretch for the same acceleration, same load acceleration
    assert load.defl == pytest.approx(20000.0 / (2 * math.pi * 80.0) ** 2, rel=1e-3)
    assert load.accel() == pytest.approx(20000.0, rel=1e-3)
    load.set_freq(0.0)                                   # ignored
    assert load.omega == pytest.approx(2 * math.pi * 80.0)


def test_generator_load_models_use_the_map():
    seen = []

    def belt_freq(axis, x, y):
        seen.append((axis, x, y))
        return 80.0 if axis == "x" else 60.0

    def ramp(t):
        if t <= 1.0:
            return 0.0
        return 0.5 * 20000.0 * (t - 1.0) ** 2

    sampler = lambda start, step, count: [ramp(start + i * step) for i in range(count)]
    zero = lambda start, step, count: [0.0] * count

    def run(lookup):
        loads = (fft.PlannedLoad(100.0, 0.05), fft.PlannedLoad(100.0, 0.05))
        gen = fft.FFTableGenerator(0.001, 1.5, 1.0, 0.0, (10.0, 0.0), (1.0, 1.0), loads,
                                   1.272, lambda: 2750, kinematics="cartesian",
                                   max_speed=1e9, belt_freq=lookup)
        gen.start(0.95, 0.0, 0.0, 0.0)
        entries = gen.generate(sampler, sampler, zero, 1.04)
        return {round(t, 6): q for t, _, q in entries}, loads

    fixed, _ = run(None)
    mapped, loads = run(belt_freq)
    assert loads[0].omega == pytest.approx(2 * math.pi * 80.0)
    assert loads[1].omega == pytest.approx(2 * math.pi * 60.0)
    assert {a for a, _, _ in seen} == {"x", "y"}
    # The lookup is made at the planned toolhead position
    assert max(x for _, x, _ in seen) > 10.0
    # A softer belt loads up more slowly: the torque rises later than with 100 Hz
    assert mapped[1.003] < fixed[1.003]
    # ...and rings at the mapped frequency: first peak about half a period in
    peak_mapped = max(mapped, key=lambda t: mapped[t] if t < 1.02 else -1)
    peak_fixed = max(fixed, key=lambda t: fixed[t] if t < 1.02 else -1)
    assert peak_mapped - 1.0 == pytest.approx(0.5 / 80.0, abs=0.0011)
    assert peak_fixed - 1.0 == pytest.approx(0.5 / 100.0, abs=0.0011)
