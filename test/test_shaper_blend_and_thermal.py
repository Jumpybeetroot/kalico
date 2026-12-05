"""Tests for:
  1. Zero-stop C^2 quintic input-smoother crossfading in klippy/chelper/kin_shaper.c
     (compiled against the real chelper C sources under -Wall -Wextra -Werror)
  2. Host InputShaper + FeatureAccel zero-stop blend scheduling & scan-window reserve
  3. ControlMPC multi-step thermal flow lookahead (energy conservation, horizon clamp,
     and closed-loop temperature-droop reduction)
  4. PrinterExtruder Arachne continuous-extrusion corner velocity & max_extrude_flow
"""

import ctypes
import math
import pathlib
import subprocess
import tempfile
import pytest
import numpy as np

from klippy.extras import control_mpc, feature_accel, input_shaper, shaper_defs
from klippy.kinematics import extruder as kin_extruder
from klippy.toolhead import Move

REPO = pathlib.Path(__file__).parents[1]
CHELPER = REPO / "klippy" / "chelper"


# ---------------------------------------------------------------------------
# Compiled C harness for real kin_shaper.c + integrate.c + trapq.c + itersolve.c
# ---------------------------------------------------------------------------

_C_HARNESS_SRC = r"""
#include <stddef.h>
#include "itersolve.h"
#include "trapq.h"

struct stepper_kinematics *cartesian_stepper_alloc(char axis);
struct stepper_kinematics *input_shaper_alloc(void);
int input_shaper_set_sk(struct stepper_kinematics *sk,
                        struct stepper_kinematics *orig_sk);
int input_shaper_set_shaper_params(struct stepper_kinematics *sk, char axis,
                                   int n, double a[], double t[]);
int input_shaper_set_smoother_params(struct stepper_kinematics *sk, char axis,
                                     int n, double a[], double t_sm);
int input_shaper_set_stretch_params(struct stepper_kinematics *sk, char axis,
                                    int n, double a[], double t_sm);
int input_shaper_set_stretch_map(struct stepper_kinematics *sk, int nx, int ny,
                                 double xs[], double ys[],
                                 double gain_x[], double gain_y[]);
void input_shaper_set_min_scan_window(struct stepper_kinematics *sk,
                                      double min_pre, double min_post);
int input_shaper_schedule_slots_free(struct stepper_kinematics *sk, char axis);
int input_shaper_schedule_shaper_params(struct stepper_kinematics *sk,
                                        char axis, double print_time,
                                        double blend_time,
                                        int n, double a[], double t[]);
int input_shaper_schedule_smoother_params(struct stepper_kinematics *sk,
                                          char axis, double print_time,
                                          double blend_time,
                                          int n, double a[], double t_sm);
int input_shaper_schedule_stretch_params(struct stepper_kinematics *sk,
                                         char axis, int n, double a[],
                                         double t_sm);

void harness_set_last_flush_time(struct stepper_kinematics *sk, double t) {
    sk->last_flush_time = t;
}
double harness_get_pre_active(struct stepper_kinematics *sk) {
    return sk->gen_steps_pre_active;
}
double harness_get_post_active(struct stepper_kinematics *sk) {
    return sk->gen_steps_post_active;
}

/* Unused stepcompress stubs referenced by itersolve_gen_steps_range */
struct stepcompress;
int stepcompress_append(struct stepcompress *sc, int sdir, double print_time,
                        double step_time) { return 0; }
int stepcompress_commit(struct stepcompress *sc) { return 0; }
int stepcompress_get_step_dir(struct stepcompress *sc) { return 0; }
"""


@pytest.fixture(scope="module")
def chelper_lib():
    with tempfile.TemporaryDirectory() as tmp:
        tmp_p = pathlib.Path(tmp)
        harness_c = tmp_p / "harness.c"
        harness_c.write_text(_C_HARNESS_SRC)
        so_path = tmp_p / "test_kin_shaper.so"
        srcs = [
            str(CHELPER / "kin_shaper.c"),
            str(CHELPER / "integrate.c"),
            str(CHELPER / "trapq.c"),
            str(CHELPER / "itersolve.c"),
            str(CHELPER / "kin_cartesian.c"),
            str(CHELPER / "kin_corexy.c"),
            str(harness_c),
        ]
        cmd = [
            "cc",
            "-O2",
            "-shared",
            "-fPIC",
            "-Wall",
            "-Wextra",
            "-Werror",
            "-Wno-unknown-attributes",
            "-Wno-sign-compare",
            "-Wno-unused-parameter",
            f"-I{CHELPER}",
            *srcs,
            "-lm",
            "-o",
            str(so_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True)
        assert proc.returncode == 0, f"C compile failed:\n{proc.stderr}"
        lib = ctypes.CDLL(str(so_path))

        vp = ctypes.c_void_p
        dbl = ctypes.c_double
        dp = ctypes.POINTER(ctypes.c_double)
        ci = ctypes.c_int
        cc = ctypes.c_char

        lib.trapq_alloc.restype = vp
        lib.trapq_free.argtypes = [vp]
        lib.trapq_append.argtypes = [vp] + [dbl] * 13
        lib.cartesian_stepper_alloc.argtypes = [cc]
        lib.cartesian_stepper_alloc.restype = vp
        lib.corexy_stepper_alloc.argtypes = [cc]
        lib.corexy_stepper_alloc.restype = vp
        lib.input_shaper_alloc.restype = vp
        lib.input_shaper_set_sk.argtypes = [vp, vp]
        lib.input_shaper_set_sk.restype = ci
        lib.input_shaper_set_shaper_params.argtypes = [vp, cc, ci, dp, dp]
        lib.input_shaper_set_shaper_params.restype = ci
        lib.input_shaper_set_smoother_params.argtypes = [vp, cc, ci, dp, dbl]
        lib.input_shaper_set_smoother_params.restype = ci
        lib.input_shaper_set_stretch_params.argtypes = [vp, cc, ci, dp, dbl]
        lib.input_shaper_set_stretch_params.restype = ci
        lib.input_shaper_set_stretch_map.argtypes = [vp, ci, ci, dp, dp, dp, dp]
        lib.input_shaper_set_stretch_map.restype = ci
        lib.input_shaper_set_min_scan_window.argtypes = [vp, dbl, dbl]
        lib.input_shaper_schedule_shaper_params.argtypes = [
            vp, cc, dbl, dbl, ci, dp, dp
        ]
        lib.input_shaper_schedule_shaper_params.restype = ci
        lib.input_shaper_schedule_smoother_params.argtypes = [
            vp, cc, dbl, dbl, ci, dp, dbl
        ]
        lib.input_shaper_schedule_smoother_params.restype = ci
        lib.input_shaper_schedule_stretch_params.argtypes = [vp, cc, ci, dp, dbl]
        lib.input_shaper_schedule_stretch_params.restype = ci
        lib.itersolve_set_trapq.argtypes = [vp, vp, dbl]
        lib.itersolve_calc_position_from_coord.argtypes = [vp, dbl, dbl, dbl]
        lib.itersolve_calc_position_from_coord.restype = dbl
        lib.itersolve_sample_positions.argtypes = [vp, dbl, dbl, ci, dp]
        lib.itersolve_sample_positions.restype = ci
        lib.harness_set_last_flush_time.argtypes = [vp, dbl]
        lib.harness_get_pre_active.argtypes = [vp]
        lib.harness_get_pre_active.restype = dbl
        lib.harness_get_post_active.argtypes = [vp]
        lib.harness_get_post_active.restype = dbl
        yield lib


def _darr(vals):
    return (ctypes.c_double * len(vals))(*vals)


def _sample_c(lib, sk, t0, dt, n):
    buf = (ctypes.c_double * n)()
    got = lib.itersolve_sample_positions(sk, t0, dt, n, buf)
    assert got == n
    return np.frombuffer(buf, dtype=np.float64).copy()


# ---------------------------------------------------------------------------
# 1. C kin_shaper.c zero-stop C^2 quintic crossfader tests
# ---------------------------------------------------------------------------

def test_c_crossfade_constant_velocity_identity(chelper_lib):
    lib = chelper_lib
    tq = lib.trapq_alloc()
    try:
        # Rest -> ramp to 300 mm/s -> long cruise -> decel to rest
        lib.trapq_append(tq, 1.0, 0.01, 0.20, 0.01, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 300.0, 30000.0)
        orig = lib.cartesian_stepper_alloc(b"x")
        sk = lib.input_shaper_alloc()
        assert lib.input_shaper_set_sk(sk, orig) == 0
        lib.itersolve_set_trapq(sk, tq, 0.0)

        C_zvd, t_zvd = shaper_defs.get_flatness_zvd_smoother(100.0, 0.05)
        A_zv, T_zv = shaper_defs.get_zv_shaper(100.0, 0.05)

        assert lib.input_shaper_set_smoother_params(sk, b"x", len(C_zvd), _darr(C_zvd), t_zvd) == 0
        # Schedule switch to zv right in the middle of constant-speed cruise (t=1.10s, blend=30ms)
        assert lib.input_shaper_schedule_shaper_params(
            sk, b"x", 1.10, 0.030, len(A_zv), _darr(A_zv), _darr(T_zv)
        ) == 0
        # And switch back to smooth_flatness_zvd at t=1.16s (blend=30ms)
        assert lib.input_shaper_schedule_smoother_params(
            sk, b"x", 1.16, 0.030, len(C_zvd), _darr(C_zvd), t_zvd
        ) == 0

        dt = 0.0005
        ts = 1.05 + np.arange(300) * dt  # 1.05..1.20 s (pure 300 mm/s cruise)
        pos = _sample_c(lib, sk, 1.05, dt, len(ts))
        # Exact analytical cruise position: x(1.01) = 0.5*30000*0.01^2 = 1.5mm
        expected = 1.5 + 300.0 * (ts - 1.01)
        assert np.max(np.abs(pos - expected)) < 1e-10
    finally:
        lib.trapq_free(tq)


def test_c_crossfade_c2_smoothness_and_midpoint_during_acceleration(chelper_lib):
    lib = chelper_lib
    tq = lib.trapq_alloc()
    try:
        # Two sequential moves with a sharp 180-deg reversal right during the blend!
        lib.trapq_append(tq, 1.0, 0.01, 0.03, 0.01, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 300.0, 30000.0)
        lib.trapq_append(tq, 1.05, 0.01, 0.03, 0.01, 12.0, 0.0, 0.0, -1.0, 0.0, 0.0, 0.0, 300.0, 30000.0)

        C_zvd, t_zvd = shaper_defs.get_flatness_zvd_smoother(100.0, 0.05)
        A_zv, T_zv = shaper_defs.get_zv_shaper(100.0, 0.05)

        def make_sk(kind):
            orig = lib.cartesian_stepper_alloc(b"x")
            sk = lib.input_shaper_alloc()
            lib.input_shaper_set_sk(sk, orig)
            lib.itersolve_set_trapq(sk, tq, 0.0)
            if kind == "zvd":
                lib.input_shaper_set_smoother_params(sk, b"x", len(C_zvd), _darr(C_zvd), t_zvd)
            elif kind == "zv":
                lib.input_shaper_set_shaper_params(sk, b"x", len(A_zv), _darr(A_zv), _darr(T_zv))
            elif kind == "blend":
                lib.input_shaper_set_smoother_params(sk, b"x", len(C_zvd), _darr(C_zvd), t_zvd)
                res = lib.input_shaper_schedule_shaper_params(
                    sk, b"x", 1.05, 0.030, len(A_zv), _darr(A_zv), _darr(T_zv)
                )
                assert res == 0
            return sk

        sk_zvd = make_sk("zvd")
        sk_zv = make_sk("zv")
        sk_bl = make_sk("blend")

        dt = 0.0002
        n = 500  # 1.00 .. 1.10 s
        p_zvd = _sample_c(lib, sk_zvd, 1.00, dt, n)
        p_zv = _sample_c(lib, sk_zv, 1.00, dt, n)
        p_bl = _sample_c(lib, sk_bl, 1.00, dt, n)

        # Before start_time (1.035s): identical to zvd
        assert np.max(np.abs(p_bl[:170] - p_zvd[:170])) < 1e-12
        # After end_time (1.065s): identical to zv
        assert np.max(np.abs(p_bl[330:] - p_zv[330:])) < 1e-12
        # Exact midpoint (1.050s -> idx=250): lam(0.5) = 0.5 -> exact average!
        assert p_bl[250] == pytest.approx(0.5 * (p_zvd[250] + p_zv[250]), abs=1e-12)
        # No velocity discontinuity anywhere across the blend boundaries
        vel = np.diff(p_bl) / dt
        acc = np.diff(vel) / dt
        assert np.max(np.abs(acc)) < 55000.0
    finally:
        lib.trapq_free(tq)


def test_c_crossfade_scan_window_guard_causal_clamp_and_pruning(chelper_lib):
    lib = chelper_lib
    orig = lib.cartesian_stepper_alloc(b"x")
    sk = lib.input_shaper_alloc()
    assert lib.input_shaper_set_sk(sk, orig) == 0

    C_zvd, t_zvd = shaper_defs.get_flatness_zvd_smoother(100.0, 0.05)
    A_zv, T_zv = shaper_defs.get_zv_shaper(100.0, 0.05)

    # Start on narrow ZV (pre ~ 2.5ms); trying to schedule wider ZVD (pre ~ 5.9ms)
    # without pre-reserved window MUST return -2 (forcing safe flush fallback!)
    assert lib.input_shaper_set_shaper_params(sk, b"x", len(A_zv), _darr(A_zv), _darr(T_zv)) == 0
    assert lib.input_shaper_schedule_smoother_params(
        sk, b"x", 2.0, 0.030, len(C_zvd), _darr(C_zvd), t_zvd
    ) == -2

    # Reserve scan window for ZVD -> now ZV <-> ZVD succeeds with 0!
    lib.input_shaper_set_min_scan_window(sk, 0.5 * t_zvd + 0.001, 0.5 * t_zvd + 0.001)
    assert lib.harness_get_pre_active(sk) >= 0.5 * t_zvd
    assert lib.input_shaper_schedule_smoother_params(
        sk, b"x", 2.0, 0.030, len(C_zvd), _darr(C_zvd), t_zvd
    ) == 0

    # Pruning test: 30 sequential switches as last_flush_time advances never overflows SHAPER_SCHED_MAX=16
    for k in range(30):
        t_sw = 2.1 + k * 0.1
        lib.harness_set_last_flush_time(sk, t_sw - 0.02)
        if k % 2 == 0:
            res = lib.input_shaper_schedule_shaper_params(
                sk, b"x", t_sw, 0.020, len(A_zv), _darr(A_zv), _darr(T_zv)
            )
        else:
            res = lib.input_shaper_schedule_smoother_params(
                sk, b"x", t_sw, 0.020, len(C_zvd), _darr(C_zvd), t_zvd
            )
        assert res == 0


def test_c_crossfade_with_stretch_map(chelper_lib):
    lib = chelper_lib
    tq = lib.trapq_alloc()
    try:
        # Move 1: accel/cruise/decel from (10,10) to (28,10), followed by rest at (28,10)
        lib.trapq_append(tq, 1.0, 0.01, 0.05, 0.01, 10.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 300.0, 30000.0)
        lib.trapq_append(tq, 1.07, 0.0, 0.05, 0.0, 28.0, 10.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        orig = lib.corexy_stepper_alloc(b"+")
        sk = lib.input_shaper_alloc()
        assert lib.input_shaper_set_sk(sk, orig) == 0
        lib.itersolve_set_trapq(sk, tq, 0.0)

        C_fl, t_fl = shaper_defs.get_flatness_smoother(100.0, 0.05, normalize_coeffs=False)
        C_st, t_st = shaper_defs.get_flatness_stretch_kernel(100.0, normalize_coeffs=False)
        A_zv, T_zv = shaper_defs.get_zv_shaper(100.0, 0.05)

        assert lib.input_shaper_set_smoother_params(sk, b"x", len(C_fl), _darr(C_fl), t_fl) == 0
        assert lib.input_shaper_set_smoother_params(sk, b"y", len(C_fl), _darr(C_fl), t_fl) == 0
        assert lib.input_shaper_set_stretch_params(sk, b"x", len(C_st), _darr(C_st), t_st) == 0
        xs = _darr([0.0, 300.0])
        ys = _darr([0.0, 300.0])
        gx = _darr([0.2, 0.2, 0.2, 0.2])
        gy = _darr([0.0, 0.0, 0.0, 0.0])
        assert lib.input_shaper_set_stretch_map(sk, 2, 2, xs, ys, gx, gy) == 0
        p_ref = _sample_c(lib, sk, 1.0, 0.0005, 180)  # 1.00 .. 1.09 s

        # Transition x to ZV at 1.02s and back to mapped smooth_flatness + stretch kernel at 1.04s
        lib.input_shaper_set_min_scan_window(sk, 0.01, 0.01)
        assert lib.input_shaper_schedule_shaper_params(
            sk, b"x", 1.02, 0.010, len(A_zv), _darr(A_zv), _darr(T_zv)
        ) == 0
        assert lib.input_shaper_schedule_smoother_params(
            sk, b"x", 1.04, 0.010, len(C_fl), _darr(C_fl), t_fl
        ) == 0
        assert lib.input_shaper_schedule_stretch_params(
            sk, b"x", len(C_st), _darr(C_st), t_st
        ) == 0
        pos = _sample_c(lib, sk, 1.0, 0.0005, 180)
        assert np.all(np.isfinite(pos))
        # After second blend completes (t >= 1.045s -> idx >= 90), matches mapped flatness + stretch identically!
        assert np.max(np.abs(pos[100:] - p_ref[100:])) < 1e-10
        assert pos[-1] == pytest.approx(38.0, abs=1e-9)
    finally:
        lib.trapq_free(tq)


# ---------------------------------------------------------------------------
# 2. Host FeatureAccel + InputShaper zero-stop scheduling integration test
# ---------------------------------------------------------------------------

def test_feature_accel_shaper_blend_reserves_window_and_emits_blend_time():
    class FakeConfig:
        def __init__(self, printer, vals):
            self._p = printer
            self._v = dict(vals)
        def get_printer(self): return self._p
        def get(self, k, d=None): return self._v.get(k, d)
        def getfloat(self, k, d=None, **kw):
            v = self._v.get(k, d)
            return None if v is None else float(v)
        def getboolean(self, k, d=None):
            return bool(self._v.get(k, d))

    class FakeGCode:
        def __init__(self):
            self.cmds = {}
            self.scripts = []
        def register_command(self, n, f, desc=None): self.cmds[n] = f
        def run_script_from_command(self, s): self.scripts.append(s)

    class FakeShaper:
        def __init__(self, ax, st, freq):
            self._ax = ax
            self.params = self
            self._st = st
            self._freq = freq
        def get_axis(self): return self._ax
        def get_status(self):
            return {"shaper_type": self._st, "shaper_freq": f"{self._freq:.3f}", "damping_ratio": "0.050000"}

    class FakeIS:
        def __init__(self):
            self.reserved = []
            self._shapers = [FakeShaper("x", "smooth_flatness", 129.0),
                             FakeShaper("y", "smooth_flatness_zvd", 97.2)]
        def get_shapers(self): return self._shapers
        def reserve_scan_window(self, pre, post): self.reserved.append((pre, post))

    class FakeTH:
        def __init__(self):
            self.orig_cfg = {"max_accel": 80000.0, "square_corner_velocity": 5.0, "min_cruise_ratio": 0.5}
        def get_max_velocity(self): return (700.0, 80000.0)
        def get_kinematics(self): return object()

    class FakePrinter:
        def __init__(self):
            self.gcode = FakeGCode()
            self.th = FakeTH()
            self.is_obj = FakeIS()
            self.handlers = {}
        def lookup_object(self, n, d=None):
            return {"gcode": self.gcode, "toolhead": self.th, "input_shaper": self.is_obj}.get(n, d)
        def register_event_handler(self, ev, cb): self.handlers.setdefault(ev, []).append(cb)

    p = FakePrinter()
    cfg = FakeConfig(p, {
        "enabled": True,
        "shaper_blend_time": 0.030,
        "travel_shaper_type_y": "zv",
    })
    fa = feature_accel.FeatureAccel(cfg)
    for cb in p.handlers["klippy:connect"]:
        cb()

    # Connect pre-reserved worst-case scan window (~0.5 * 1.18 / 97.2 = 6.07 ms)
    assert len(p.is_obj.reserved) == 1
    pre, post = p.is_obj.reserved[0]
    assert pre == pytest.approx(0.5 * 1.18 / 97.2, rel=1e-2)
    assert post == pytest.approx(0.5 * 1.18 / 97.2, rel=1e-2)

    class FakeCmd:
        def __init__(self, d): self._d = d
        def get(self, k, d=None): return self._d.get(k, d)
        def get_float(self, k, d=None): return self._d.get(k, d)

    fa.cmd_SET_PRINT_FEATURE(FakeCmd({"FEATURE": "travel"}))
    shaper_cmds = [s for s in p.gcode.scripts if s.startswith("SET_INPUT_SHAPER")]
    assert len(shaper_cmds) == 1
    assert "SHAPER_TYPE_Y=zv" in shaper_cmds[0]
    assert "BLEND_TIME=0.0300" in shaper_cmds[0]


# ---------------------------------------------------------------------------
# 3. ControlMPC multi-step thermal flow lookahead tests
# ---------------------------------------------------------------------------

def _make_mpc(lookahead_time=0.0, e_fn=None, step_gen_time=10.0):
    class FakeHeater:
        def __init__(self, printer):
            self.printer = printer
            self.pwms = []
        def get_name(self): return "extruder"
        def get_max_power(self): return 1.0
        def get_temp(self, t): return (220.0, 220.0)
        def set_pwm(self, t, duty): self.pwms.append((t, duty))

    class FakeExtruder:
        def __init__(self, heater, fn):
            self._h = heater
            self._fn = fn
        def get_heater(self): return self._h
        def find_past_position(self, t): return self._fn(t)

    class FakeMQ:
        def __init__(self, t): self.last_step_gen_time = t

    class FakeTH:
        def __init__(self, ext): self._e = ext
        def get_extruder(self): return self._e

    class FakePrinter:
        def __init__(self):
            self.objs = {}
        def lookup_object(self, n, d=None): return self.objs.get(n, d)

    printer = FakePrinter()
    heater = FakeHeater(printer)
    ext = FakeExtruder(heater, e_fn or (lambda t: 0.0))
    printer.objs["toolhead"] = FakeTH(ext)
    printer.objs["motion_queuing"] = FakeMQ(step_gen_time)
    profile = {
        "block_heat_capacity": 18.0,
        "ambient_transfer": 0.12,
        "target_reach_time": 2.0,
        "heater_power": 120.0,
        "smoothing": 0.83,
        "sensor_responsiveness": 0.15,
        "min_ambient_change": 1.0,
        "steady_state_rate": 0.5,
        "filament_diameter": 1.75,
        "filament_density": 1.24,
        "filament_heat_capacity": 1.8,
        "maximum_retract": 2.0,
        "filament_lookahead_time": lookahead_time,
        "filament_temp_src": (control_mpc.FILAMENT_TEMP_SRC_AMBIENT,),
        "ambient_temp_sensor": None,
        "cooling_fan": None,
        "fan_ambient_transfer": [],
    }
    mpc = control_mpc.ControlMPC(profile, heater, load_clean=True, register=False)
    mpc.state_block_temp = 220.0
    mpc.state_sensor_temp = 220.0
    mpc.state_ambient_temp = 25.0
    mpc.last_temp_time = 0.9
    mpc.last_power = 23.4  # steady ambient loss
    return mpc, heater


def test_mpc_flow_lookahead_preheats_and_preserves_steady_state():
    # Step burst: 0 mm/s for t < 1.25s, then 20 mm/s (~48 mm^3/s) for t >= 1.25s
    def burst_pos(t):
        return 0.0 if t <= 1.25 else 20.0 * (t - 1.25)

    mpc_legacy, h_leg = _make_mpc(lookahead_time=0.0, e_fn=burst_pos, step_gen_time=5.0)
    mpc_la, h_la = _make_mpc(lookahead_time=0.5, e_fn=burst_pos, step_gen_time=5.0)

    # At t=1.00s (0.25s BEFORE burst starts):
    # Legacy (dt=0.1s) sees zero upcoming flow; lookahead=0.3s sees the burst starting at 1.25s!
    mpc_la, h_la = _make_mpc(lookahead_time=0.3, e_fn=burst_pos, step_gen_time=5.0)
    mpc_legacy.temperature_update(1.0, 220.0, 220.0)
    mpc_la.temperature_update(1.0, 220.0, 220.0)
    assert mpc_legacy.last_loss_filament == pytest.approx(0.0)
    assert mpc_la.last_loss_filament > 10.0  # meaningful pre-boost (W)
    assert h_la.pwms[-1][1] > h_leg.pwms[-1][1]

    # Steady-state flow clamped against last_step_gen_time:
    # Constant 10 mm/s extrusion, lookahead=0.6s, but step_gen_time is only 0.35s ahead ->
    # MUST NOT dilute flow by 0.35/0.60!
    def steady_pos(t):
        return 10.0 * min(t, 1.35)

    mpc_s0, _ = _make_mpc(lookahead_time=0.0, e_fn=steady_pos, step_gen_time=1.35)
    mpc_s1, _ = _make_mpc(lookahead_time=0.6, e_fn=steady_pos, step_gen_time=1.35)
    mpc_s0.temperature_update(1.0, 220.0, 220.0)
    mpc_s1.temperature_update(1.0, 220.0, 220.0)
    assert mpc_s1.last_loss_filament == pytest.approx(mpc_s0.last_loss_filament, rel=1e-6)


def test_mpc_flow_lookahead_reduces_thermal_droop_in_closed_loop():
    # Closed-loop 2-node thermal plant with 0.4s heater->meltzone transport lag:
    # burst of 20 mm/s (~48 mm^3/s) from t=2.0s to t=5.0s, then 0 mm/s stop.
    def profile_e(t):
        if t <= 2.0:
            return 0.0
        if t <= 5.0:
            return 20.0 * (t - 2.0)
        return 60.0

    def sim_thermal(lookahead):
        mpc, h = _make_mpc(lookahead_time=lookahead, e_fn=profile_e, step_gen_time=10.0)
        t_block = 220.0
        t_sens = 220.0
        dt = 0.1
        mpc.last_temp_time = 0.0
        # 4-step (0.4s) heater power delay buffer
        p_delay = [23.4] * 4
        min_temp = 220.0
        max_temp = 220.0
        for step in range(1, 80):
            t = step * dt
            mpc.temperature_update(t, t_sens, 220.0)
            p_cmd = h.pwms[-1][1] * 120.0
            p_delay.append(p_cmd)
            p_applied = p_delay.pop(0)
            v_e = (profile_e(t) - profile_e(t - dt)) / dt
            q_amb = (t_block - 25.0) * 0.12
            q_fil = (t_block - 25.0) * v_e * mpc.const_filament_cross_section_heat_capacity
            t_block += (p_applied - q_amb - q_fil) * dt / 18.0
            t_sens += (t_block - t_sens) * 0.15 * dt
            if t >= 1.0:
                min_temp = min(min_temp, t_block)
                max_temp = max(max_temp, t_block)
        return 220.0 - min_temp, max_temp - 220.0

    droop_0, over_0 = sim_thermal(0.0)
    droop_la, over_la = sim_thermal(0.3)  # 0.3s lead + 0.1s built-in dt = exact 0.4s lag match
    assert droop_la < 0.60 * droop_0  # >40% thermal droop reduction!
    assert over_la < over_0           # AND lower post-stop overshoot!


def test_mpc_flow_lookahead_first_order_lagged_observer_no_fight():
    """On a 1st-order lagged hotend (tau=0.35s), lag-aware observer prevents fighting pre-heat."""
    def profile_e(t):
        if t <= 1.0:
            return 0.0
        if t <= 3.2:
            return 27.0 * (t - 1.0)  # ~65 mm^3/s burst
        return 27.0 * 2.2

    def sim_first_order(lookahead):
        mpc, h = _make_mpc(lookahead_time=lookahead, e_fn=profile_e, step_gen_time=10.0)
        mpc.last_temp_time = 0.0
        t_block = 220.0
        t_sens = 220.0
        p_eff = 23.4
        dt = 0.1
        substeps = 10
        dt_sub = dt / substeps
        alpha = 1.0 - math.exp(-dt_sub / 0.35)
        max_droop = 0.0
        max_over = 0.0
        for step in range(1, 55):
            t = step * dt
            mpc.temperature_update(t, t_sens, 220.0)
            p_cmd = h.pwms[-1][1] * 120.0
            v_e = (profile_e(t + dt) - profile_e(t)) / dt
            for _ in range(substeps):
                p_eff += (p_cmd - p_eff) * alpha
                q_amb = (t_block - 25.0) * 0.12
                q_fil = (t_block - 25.0) * v_e * mpc.const_filament_cross_section_heat_capacity
                t_block += (p_eff - q_amb - q_fil) * dt_sub / 18.0
                t_sens += (t_block - t_sens) * 0.18 * dt_sub
            if t >= 0.5:
                max_droop = max(max_droop, 220.0 - t_block)
                max_over = max(max_over, t_block - 220.0)
        return max_droop, max_over

    droop_0, over_0 = sim_first_order(0.0)
    droop_la, over_la = sim_first_order(0.25)
    assert droop_la < 0.50 * droop_0  # >50% droop reduction with lag-aware observer!
    assert over_la < over_0           # lower post-stop overshoot too


# ---------------------------------------------------------------------------
# 4. PrinterExtruder Arachne corner speed & volumetric-flow limit tests
# ---------------------------------------------------------------------------

def _make_extruder(instant_v=1.0, width_change_v=None, max_flow=0.0):
    ext = object.__new__(kin_extruder.PrinterExtruder)
    ext.name = "extruder"
    ext.nozzle_diameter = 0.4
    ext.filament_area = math.pi * (1.75 * 0.5) ** 2
    ext.max_extrude_ratio = (4.0 * 0.4 * 0.4) / ext.filament_area
    ext.max_e_velocity = 120.0
    ext.max_e_accel = 5000.0
    ext.max_e_dist = 50.0
    ext.instant_corner_v = instant_v
    ext.instant_width_change_v = instant_v if width_change_v is None else width_change_v
    ext.max_extrude_flow = max_flow

    class FakeHeater:
        can_extrude = True
    ext.heater = FakeHeater()
    return ext


def _make_move(start_pos, end_pos, speed):
    class TH:
        max_velocity = 700.0
        max_accel = 50000.0
        min_cruise_ratio = 0.5
        square_corner_velocity = 5.0
        junction_deviation = 25.0 * (math.sqrt(2.0) - 1.0) / 50000.0
        max_accel_to_decel = 25000.0
        extra_axes = []
    return Move(TH(), start_pos, end_pos, speed)


def test_extruder_arachne_width_change_vs_travel_and_retract():
    ext_leg = _make_extruder(instant_v=1.0)
    ext_opt = _make_extruder(instant_v=1.0, width_change_v=5.0)

    # Collinear Arachne width jump: 0.42mm (r=0.035) -> 0.65mm (r=0.054), diff_r=0.019
    m1 = _make_move([0, 0, 0, 0.0], [10, 0, 0, 0.35], 300.0)
    m2 = _make_move([10, 0, 0, 0.35], [20, 0, 0, 0.89], 300.0)
    v_leg = math.sqrt(ext_leg.calc_junction(m1, m2, 3))
    v_opt = math.sqrt(ext_opt.calc_junction(m1, m2, 3))
    assert v_leg == pytest.approx(1.0 / 0.019, rel=1e-3)   # ~52.6 mm/s slowdown!
    assert v_opt == pytest.approx(5.0 / 0.019, rel=1e-3)   # ~263.2 mm/s smooth!

    # Travel -> extrude (prev_r=0, cur_r=0.04) MUST remain strictly at instant_corner_v=1.0
    m_trv = _make_move([0, 0, 0, 0.0], [10, 0, 0, 0.0], 500.0)
    m_ext = _make_move([10, 0, 0, 0.0], [20, 0, 0, 0.40], 300.0)
    assert math.sqrt(ext_opt.calc_junction(m_trv, m_ext, 3)) == pytest.approx(25.0, rel=1e-3)

    # Extrude -> retract (cur_r < 0) MUST remain strictly at instant_corner_v=1.0
    m_ret = _make_move([20, 0, 0, 0.40], [30, 0, 0, 0.0], 300.0)
    assert math.sqrt(ext_opt.calc_junction(m_ext, m_ret, 3)) == pytest.approx(1.0 / 0.08, rel=1e-3)


def test_extruder_max_extrude_flow_caps_speed_only():
    ext = _make_extruder(max_flow=35.0)
    # Thick 0.6mm x 0.3mm line (area = 0.18 mm^2) requested at 400 mm/s (72 mm^3/s > 35 mm^3/s!)
    e_per_mm = 0.18 / ext.filament_area
    m_thick = _make_move([0, 0, 0, 0.0], [20, 0, 0, 20.0 * e_per_mm], 400.0)
    orig_accel = m_thick.accel
    ext.check_move(m_thick, 3)
    assert math.sqrt(m_thick.max_cruise_v2) == pytest.approx(35.0 / 0.18, rel=1e-5)
    assert m_thick.accel == pytest.approx(orig_accel)  # accel untouched!

    # Thin wall 0.4mm x 0.2mm (0.08 mm^2) at 300 mm/s (24 mm^3/s < 35) untouched!
    e_thin = 0.08 / ext.filament_area
    m_thin = _make_move([0, 0, 0, 0.0], [20, 0, 0, 20.0 * e_thin], 300.0)
    ext.check_move(m_thin, 3)
    assert math.sqrt(m_thin.max_cruise_v2) == pytest.approx(300.0, rel=1e-6)

    # Tiny high-ratio prime move (axis_r > max_extrude_ratio, but axis_d <= nozzle_diameter * max_extrude_ratio)
    # MUST still obey max_extrude_flow!
    m_prime = _make_move([0, 0, 0, 0.0], [0.02, 0, 0, 0.08], 500.0)
    ext.check_move(m_prime, 3)
    v_prime = math.sqrt(m_prime.max_cruise_v2)
    flow_prime = v_prime * m_prime.axes_r[3] * ext.filament_area
    assert flow_prime <= 35.0 + 1e-6


def test_c_slots_free_and_single_axis_no_redundant_blend(chelper_lib, monkeypatch):
    """Verify input_shaper_schedule_slots_free + InputShaper skips unchanged axes & flushes on map gain change."""
    # 1. Verify C input_shaper_schedule_slots_free tracks capacity & pruning
    lib = chelper_lib
    lib.input_shaper_schedule_slots_free.argtypes = [ctypes.c_void_p, ctypes.c_char]
    lib.input_shaper_schedule_slots_free.restype = ctypes.c_int
    sk_orig = lib.cartesian_stepper_alloc(b"x")
    sk_c = lib.input_shaper_alloc()
    assert lib.input_shaper_set_sk(sk_c, sk_orig) == 0
    lib.input_shaper_set_min_scan_window(sk_c, 0.025, 0.025)
    assert lib.input_shaper_schedule_slots_free(sk_c, b"x") == 31
    assert lib.input_shaper_schedule_slots_free(sk_c, b"y") == 32  # inactive axis
    c_sm, t_sm = shaper_defs.get_mzv_smoother(120.0, 0.1, normalize_coeffs=False)
    arr_sm = (ctypes.c_double * len(c_sm))(*c_sm)
    assert lib.input_shaper_schedule_smoother_params(sk_c, b"x", 1.0, 0.02, len(c_sm), arr_sm, t_sm) == 0
    assert lib.input_shaper_schedule_slots_free(sk_c, b"x") == 30
    lib.harness_set_last_flush_time(sk_c, 2.0)
    assert lib.input_shaper_schedule_slots_free(sk_c, b"x") == 31  # pruned cleanly!
    # 2. Confirm single-axis change in InputShaper schedules ONLY the changed axis, and
    # changing stretch_map gains falls back to flush instead of mutating shared gains mid-lookahead.
    ish = object.__new__(input_shaper.InputShaper)
    ish.extruders = []
    ish.stretch_map_enabled = True
    ish.min_pre_active = 0.02
    ish.min_post_active = 0.02
    ish._active_pre_active = 0.02
    ish._active_post_active = 0.02
    ish._last_axis_snaps = {}
    ish._active_stretch_map_payload = None
    ish._pending_blend_callbacks = {"x": 0, "y": 0}

    sk_x = object()
    ish.input_shaper_stepper_kinematics = [sk_x]
    ish.orig_stepper_kinematics = []

    class FakeStepper:
        def get_trapq(self):
            return object()

        def get_stepper_kinematics(self):
            return sk_x

    class FakeKin:
        def get_steppers(self):
            return [FakeStepper()]

    flushes = []
    callbacks = []

    class FakeTH:
        def get_kinematics(self):
            return FakeKin()

        def flush_step_generation(self):
            flushes.append(True)
            for cb in list(callbacks):
                cb(1.0)
            callbacks.clear()

        def register_lookahead_callback(self, cb):
            callbacks.append(cb)

    class FakeBeltMap:
        def get_points(self):
            return [0.0, 300.0], [0.0, 300.0]

        def stretch_gains(self, axis, ref_freq):
            return [ref_freq / 100.0 - 1.0] * 4

    class FakePrinter:
        def lookup_object(self, name, default=None):
            if name == "belt_frequency_map":
                return FakeBeltMap()
            if name == "motion_queuing":
                return type("_MQ", (), {"check_step_generation_scan_windows": lambda self: None})()
            return default

    scheduled_axes = []
    slots_remaining = {"x": 31, "y": 31}

    class FakeFFILib:
        def input_shaper_set_min_scan_window(self, sk, pre, post):
            pass

        def input_shaper_schedule_slots_free(self, sk, axis_b):
            return slots_remaining[axis_b.decode()]

        def input_shaper_schedule_shaper_params(self, sk, axis_b, pt, bt, n, a, t):
            scheduled_axes.append(axis_b.decode())
            slots_remaining[axis_b.decode()] -= 1
            return 0

        def input_shaper_schedule_smoother_params(self, sk, axis_b, pt, bt, n, c, tsm):
            scheduled_axes.append(axis_b.decode())
            slots_remaining[axis_b.decode()] -= 1
            return 0

        def input_shaper_schedule_stretch_params(self, sk, axis_b, n, c, tsm):
            return 0

        def input_shaper_set_stretch_params(self, sk, axis_b, n, c, tsm):
            return 0

        def input_shaper_set_stretch_map(self, sk, nx, ny, xs, ys, gx, gy):
            pass

    monkeypatch.setattr(input_shaper.chelper, "get_ffi", lambda: (None, FakeFFILib()))
    ish.toolhead = FakeTH()
    ish.printer = FakePrinter()

    class FakeShaper:
        def __init__(self, axis, freq, stretch=False):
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

    # Initial flush establishes baseline snaps & stretch_map (ref_freq=100)
    ish.shapers = [FakeShaper("x", 100.0, stretch=True), FakeShaper("y", 100.0, stretch=False)]
    ish._update_input_shaping(blend_time=0.0)
    assert len(flushes) == 1

    # Change ONLY X (switching stretch off -> no map mutation): Y MUST NOT be scheduled!
    ish.shapers = [FakeShaper("x", 110.0, stretch=False), FakeShaper("y", 100.0, stretch=False)]
    ish._update_input_shaping(blend_time=0.04)
    assert len(flushes) == 1  # zero-stop!
    assert len(callbacks) == 1
    callbacks.pop(0)(2.0)
    assert scheduled_axes == ["x"]  # Y was NOT redundantly scheduled!

    # Identical repeat call -> complete no-op (no flush, no callback!)
    ish._update_input_shaping(blend_time=0.04)
    assert len(flushes) == 1
    assert len(callbacks) == 0

    # Changing smooth_flatness ref_freq (100 -> 125 Hz) changes stretch_map gains -> MUST flush!
    ish.shapers = [FakeShaper("x", 125.0, stretch=True), FakeShaper("y", 100.0, stretch=False)]
    ish._update_input_shaping(blend_time=0.04)
    assert len(flushes) == 2

    # When schedule slots run out (slots_remaining == 0), MUST auto-flush instead of dropping!
    slots_remaining["x"] = 0
    ish.shapers = [FakeShaper("x", 130.0, stretch=False), FakeShaper("y", 100.0, stretch=False)]
    ish._update_input_shaping(blend_time=0.04)
    assert len(flushes) == 3
