"""Compiled-C + Python tests for Track 1:
  1. C^1-smooth regularized power-law PA (kin_extruder.c + PAPowerLawModel)
  2. Multi-flow nonlinear loadcell PA calibration (pa_loadcell_calibrate.py)
  3. Dynamic melt-chamber thermal flow limiter + ControlMPC thermal-margin hook
"""

import ctypes
import math
import os
import subprocess
import sys
import tempfile

import pytest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CHELPER = os.path.join(REPO_ROOT, "klippy", "chelper")
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from klippy import chelper
from klippy.extras import control_mpc, pa_loadcell_calibrate as palc
from klippy.kinematics import extruder as kin_extruder
from klippy.toolhead import Move


# ---------------------------------------------------------------------------
# 1. Compiled-C harness for kin_extruder.c power-law PA (-Wall -Wextra -Werror)
# ---------------------------------------------------------------------------

_C_HARNESS = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdarg.h>

static int g_live_allocs = 0;

static void *tracked_malloc(size_t sz) {
    g_live_allocs++;
    return malloc(sz);
}

static void tracked_free(void *p) {
    if (p) {
        g_live_allocs--;
        free(p);
    }
}

#define malloc tracked_malloc
#define free tracked_free
#include "kin_extruder.c"
#undef malloc
#undef free

void errorf(const char *fmt, ...) {
    (void)fmt;
}

int get_live_allocs(void) { return g_live_allocs; }
void reset_alloc_counters(void) { g_live_allocs = 0; }

double eval_power_law_direct(double pos, double vel, double k0, double n, double v_ref) {
    struct pressure_advance_params p;
    memset(&p, 0, sizeof(p));
    p.power_law_advance = k0;
    p.power_law_exponent = n;
    p.power_law_velocity = v_ref;
    return pressure_advance_power_law_model_func(pos, vel, &p);
}

double eval_linear_direct(double pos, double vel, double k0) {
    struct pressure_advance_params p;
    memset(&p, 0, sizeof(p));
    p.pressure_advance = k0;
    return pressure_advance_linear_model_func(pos, vel, &p);
}

double eval_stepper_position(struct stepper_kinematics *sk, struct trapq *tq,
                             double print_time) {
    struct move *m;
    list_for_each_entry(m, &tq->moves, node) {
        if (print_time >= m->print_time && print_time <= m->print_time + m->move_t) {
            return sk->calc_position_cb(sk, m, print_time - m->print_time);
        }
    }
    return -1e9;
}
"""


@pytest.fixture(scope="module")
def kin_extruder_lib():
    with tempfile.TemporaryDirectory() as tmpdir:
        harness_c = os.path.join(tmpdir, "harness.c")
        harness_o = os.path.join(tmpdir, "harness.o")
        so_path = os.path.join(tmpdir, "libkin_extruder_pl.so")
        with open(harness_c, "w") as f:
            f.write(_C_HARNESS)
        c1 = subprocess.run(
            [
                "gcc",
                "-c",
                "-fPIC",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                "-Wno-unknown-attributes",
                "-Wno-unused-function",
                f"-I{CHELPER}",
                harness_c,
                "-o",
                harness_o,
            ],
            capture_output=True,
            text=True,
        )
        assert c1.returncode == 0, f"kin_extruder.c strict compile failed:\n{c1.stderr}"
        other_sources = [
            os.path.join(CHELPER, "trapq.c"),
            os.path.join(CHELPER, "integrate.c"),
            os.path.join(CHELPER, "kin_shaper.c"),
        ]
        res = subprocess.run(
            [
                "gcc",
                "-shared",
                "-fPIC",
                "-O2",
                "-w",
                f"-I{CHELPER}",
                harness_o,
                *other_sources,
                "-lm",
                "-o",
                so_path,
            ],
            capture_output=True,
            text=True,
        )
        assert res.returncode == 0, f"gcc link failed:\n{res.stderr}"
        lib = ctypes.CDLL(so_path)
        dbl = ctypes.c_double
        vp = ctypes.c_void_p
        lib.eval_power_law_direct.argtypes = [dbl, dbl, dbl, dbl, dbl]
        lib.eval_power_law_direct.restype = dbl
        lib.eval_linear_direct.argtypes = [dbl, dbl, dbl]
        lib.eval_linear_direct.restype = dbl
        lib.extruder_stepper_alloc.restype = vp
        lib.extruder_stepper_free.argtypes = [vp]
        lib.extruder_set_pressure_advance.argtypes = [
            vp,
            dbl,
            ctypes.c_int,
            ctypes.POINTER(dbl),
            vp,
            dbl,
        ]
        lib.extruder_set_smoothing_params.argtypes = [
            vp,
            ctypes.c_char,
            ctypes.c_int,
            ctypes.POINTER(dbl),
            dbl,
            dbl,
        ]
        lib.extruder_set_smoothing_params.restype = ctypes.c_int
        lib.trapq_alloc.restype = vp
        lib.trapq_free.argtypes = [vp]
        lib.trapq_append.argtypes = [vp] + [dbl] * 13
        lib.eval_stepper_position.argtypes = [vp, vp, dbl]
        lib.eval_stepper_position.restype = dbl
        lib._so_path = so_path
        yield lib


def test_c_power_law_pa_formula_linear_limit_and_c1_smoothness(kin_extruder_lib):
    lib = kin_extruder_lib
    k0 = 0.045
    v_ref = 5.0

    # 1. Exact linear limit at n = 1.0 across full speed sweep
    for v in (0.0, 0.01, 0.5, 2.5, 5.0, 15.0, 40.0):
        c_pl = lib.eval_power_law_direct(10.0, v, k0, 1.0, v_ref)
        c_lin = lib.eval_linear_direct(10.0, v, k0)
        assert c_pl == pytest.approx(c_lin, abs=1e-15)

    # 2. Exact identity at v = v_ref and bit-accurate parity with Python helper
    for n in (0.25, 0.45, 0.65, 0.85, 1.0):
        e_ref = lib.eval_power_law_direct(0.0, v_ref, k0, n, v_ref)
        assert e_ref == pytest.approx(k0 * v_ref, abs=1e-14)
        for v in (0.0, 0.001, 0.1, 0.75, 2.5, 5.0, 12.0, 30.0):
            c_val = lib.eval_power_law_direct(3.0, v, k0, n, v_ref) - 3.0
            py_val = kin_extruder.eval_power_law_pa(v, k0, n, v_ref)
            assert c_val == pytest.approx(py_val, abs=1e-14)

    # 3. C^1 smoothness at v = 0 (finite slope, strictly monotone, smooth derivative)
    n = 0.55
    eps = 1e-6
    slope_pos = (
        lib.eval_power_law_direct(0.0, eps, k0, n, v_ref)
        - lib.eval_power_law_direct(0.0, 0.0, k0, n, v_ref)
    ) / eps
    slope_neg = (
        lib.eval_power_law_direct(0.0, 0.0, k0, n, v_ref)
        - lib.eval_power_law_direct(0.0, -eps, k0, n, v_ref)
    ) / eps
    v_eps = kin_extruder.PA_POWER_LAW_EPS_FRAC * v_ref
    analytic_slope0 = k0 * ((v_eps * v_eps) / (v_ref * v_ref + v_eps * v_eps)) ** (
        0.5 * (n - 1.0)
    )
    assert math.isfinite(slope_pos)
    assert slope_pos == pytest.approx(analytic_slope0, rel=1e-6)
    assert slope_neg == pytest.approx(analytic_slope0, rel=1e-6)

    # 4. Shear-thinning: E_pa(v) strictly increasing, but effective PA E_pa(v)/v strictly decreasing
    vs = [0.2, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0]
    disps = [lib.eval_power_law_direct(0.0, v, k0, n, v_ref) for v in vs]
    eff_pas = [d / v for d, v in zip(disps, vs)]
    assert all(disps[i + 1] > disps[i] for i in range(len(disps) - 1))
    assert all(eff_pas[i + 1] < eff_pas[i] for i in range(len(eff_pas) - 1))


def test_c_power_law_pa_trapq_integration_and_smooth_crossfade(kin_extruder_lib):
    lib = kin_extruder_lib
    lib.reset_alloc_counters()
    sk_lin = lib.extruder_stepper_alloc()
    sk_pl = lib.extruder_stepper_alloc()
    tq = lib.trapq_alloc()
    try:
        coeffs = (ctypes.c_double * 5)(15.0 / 8.0, 0.0, -15.0, 0.0, 30.0)
        assert lib.extruder_set_smoothing_params(sk_lin, b"x", 5, coeffs, 0.04, 0.0) == 0
        assert lib.extruder_set_smoothing_params(sk_pl, b"x", 5, coeffs, 0.04, 0.0) == 0

        # Idle -> ramp up to high flow (v_e = 15 mm/s) -> cruise -> ramp down -> idle
        lib.trapq_append(tq, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        lib.trapq_append(tq, 0.5, 0.05, 0.4, 0.05, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 15.0, 300.0)
        lib.trapq_append(tq, 1.0, 0.0, 0.5, 0.0, 6.75, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        lin_fn = ctypes.cast(lib.pressure_advance_linear_model_func, ctypes.c_void_p)
        pl_fn = ctypes.cast(lib.pressure_advance_power_law_model_func, ctypes.c_void_p)

        # At n = 1.0, full smoothed trajectory matches linear PA identically
        p_lin = (ctypes.c_double * 1)(0.04)
        p_pl1 = (ctypes.c_double * 3)(0.04, 1.0, 5.0)
        lib.extruder_set_pressure_advance(sk_lin, 0.0, 1, p_lin, lin_fn, 0.0)
        lib.extruder_set_pressure_advance(sk_pl, 0.0, 3, p_pl1, pl_fn, 0.0)
        for k in range(60):
            t = 0.45 + k * 0.01
            assert lib.eval_stepper_position(sk_pl, tq, t) == pytest.approx(
                lib.eval_stepper_position(sk_lin, tq, t), abs=1e-12
            )

        # With shear thinning (n = 0.6, v_ref = 5.0), high-speed cruise (15 mm/s > v_ref)
        # requires LESS PA advance than linear k0 = 0.04
        p_pl = (ctypes.c_double * 3)(0.04, 0.6, 5.0)
        lib.extruder_set_pressure_advance(sk_pl, 0.65, 3, p_pl, pl_fn, 0.0)
        pos_lin_cruise = lib.eval_stepper_position(sk_lin, tq, 0.80)
        pos_pl_cruise = lib.eval_stepper_position(sk_pl, tq, 0.80)
        expected_diff = (
            kin_extruder.eval_power_law_pa(15.0, 0.04, 0.6, 5.0) - 0.04 * 15.0
        )
        assert (pos_pl_cruise - pos_lin_cruise) == pytest.approx(expected_diff, abs=1e-9)
        assert pos_pl_cruise < pos_lin_cruise

        # Verify smooth C^1 transition across the model switch at t = 0.65 (no step jump)
        dt = 0.001
        pts = [lib.eval_stepper_position(sk_pl, tq, 0.60 + i * dt) for i in range(100)]
        vels = [(pts[i + 1] - pts[i]) / dt for i in range(len(pts) - 1)]
        assert all(math.isfinite(v) for v in vels)
        assert max(abs(vels[i + 1] - vels[i]) for i in range(len(vels) - 1)) < 5.0
    finally:
        lib.trapq_free(tq)
        lib.extruder_stepper_free(sk_lin)
        lib.extruder_stepper_free(sk_pl)
    assert lib.get_live_allocs() == 0


# ---------------------------------------------------------------------------
# 2. Python PAPowerLawModel & ExtruderStepper SET_PRESSURE_ADVANCE tests
# ---------------------------------------------------------------------------

class _MockConfig:
    def __init__(self, vals):
        self._v = dict(vals)

    def getfloat(self, key, default=None, above=None, below=None, minval=None, maxval=None):
        v = self._v.get(key, default)
        if v is None:
            raise ValueError(f"missing {key}")
        v = float(v)
        if above is not None and not (v > above):
            raise ValueError(f"{key}={v} must be > {above}")
        if below is not None and not (v < below):
            raise ValueError(f"{key}={v} must be < {below}")
        if minval is not None and v < minval:
            raise ValueError(f"{key}={v} must be >= {minval}")
        if maxval is not None and v > maxval:
            raise ValueError(f"{key}={v} must be <= {maxval}")
        return v


class _MockGCmd:
    def __init__(self, params=None):
        self._p = dict(params or {})
        self.responses = []

    def error(self, msg):
        return ValueError(msg)

    def get(self, key, default=None):
        return self._p.get(key, default)

    def get_float(self, key, default=None, above=None, below=None, minval=None, maxval=None):
        if key not in self._p:
            return default
        v = float(self._p[key])
        if above is not None and not (v > above):
            raise ValueError(f"{key}={v} must be > {above}")
        if below is not None and not (v < below):
            raise ValueError(f"{key}={v} must be < {below}")
        if minval is not None and v < minval:
            raise ValueError(f"{key}={v} must be >= {minval}")
        if maxval is not None and v > maxval:
            raise ValueError(f"{key}={v} must be <= {maxval}")
        return v

    def get_int(self, key, default=None, minval=None, maxval=None):
        if key not in self._p:
            return default
        v = int(self._p[key])
        if minval is not None and v < minval:
            raise ValueError(f"{key}={v} must be >= {minval}")
        if maxval is not None and v > maxval:
            raise ValueError(f"{key}={v} must be <= {maxval}")
        return v

    def respond_info(self, msg, log=True):
        self.responses.append(msg)


def _parse_gcode_params(cmd_str):
    tokens = cmd_str.strip().split()[1:]
    out = {}
    for tok in tokens:
        k, v = tok.split("=", 1)
        out[k.upper()] = v
    return out


def test_pa_power_law_model_config_gcode_and_ffi(kin_extruder_lib, monkeypatch):
    import cffi

    # Verify klippy/chelper/__init__.py FFI declaration binds cleanly to compiled kin_extruder.c
    ffi = cffi.FFI()
    ffi.cdef("struct stepper_kinematics;")
    ffi.cdef(chelper.defs_kin_extruder)
    cffi_lib = ffi.dlopen(kin_extruder_lib._so_path)
    monkeypatch.setattr(chelper, "get_ffi", lambda: (ffi, cffi_lib))
    monkeypatch.setattr(
        kin_extruder,
        "get_danger_options",
        lambda: type("_DO", (), {"log_pressure_advance_changes": True})(),
    )

    # Config bounds validation
    with pytest.raises(ValueError):
        kin_extruder.PAPowerLawModel(_MockConfig({"power_law_exponent": 0.2}))
    with pytest.raises(ValueError):
        kin_extruder.PAPowerLawModel(_MockConfig({"power_law_exponent": 1.05}))
    with pytest.raises(ValueError):
        kin_extruder.PAPowerLawModel(_MockConfig({"linearization_velocity": 0.0}))

    m = kin_extruder.PAPowerLawModel(
        _MockConfig(
            {
                "pressure_advance": 0.042,
                "power_law_exponent": 0.65,
                "linearization_velocity": 6.0,
            }
        )
    )
    assert m.name == "power_law"
    assert m.enabled() is True
    assert m.get_pa_params() == (0.042, 0.65, 6.0)
    assert m.get_status(0.0) == {
        "pressure_advance": 0.042,
        "power_law_exponent": 0.65,
        "linearization_velocity": 6.0,
    }
    assert "power_law_exponent: 0.650000" in m.get_msg()

    # Verify chelper FFI exports pressure_advance_power_law_model_func
    assert m.get_func() == cffi_lib.pressure_advance_power_law_model_func

    # Update via G-code params (short & full aliases)
    m.update(_MockGCmd({"ADVANCE": "0.038", "EXPONENT": "0.72", "VELOCITY": "8.0"}))
    assert m.get_pa_params() == (0.038, 0.72, 8.0)
    m.update(_MockGCmd({"POWER_LAW_EXPONENT": "0.80", "LINEARIZATION_VELOCITY": "4.5"}))
    assert m.get_pa_params() == (0.038, 0.80, 4.5)

    # Full ExtruderStepper.cmd_SET_PRESSURE_ADVANCE model switching linear <-> power_law
    assert "power_law" in kin_extruder.ExtruderStepper.pa_models
    es = object.__new__(kin_extruder.ExtruderStepper)
    es.name = "extruder"
    es.motion_queue = "extruder"
    es.pa_model = kin_extruder.PALinearModel()
    es.pa_enabled = False
    es.pressure_advance_time_offset = 0.0
    es.smoother = type(
        "_SM",
        (),
        {
            "smooth_time": 0.04,
            "update": lambda self, gcmd: False,
            "update_pa_model": lambda self, pm: None,
            "update_extruder_kinematics": lambda self, sk: True,
            "get_msg": lambda self: "pressure_advance_smooth_time: 0.040000",
            "get_status": lambda self, et: {"smooth_time": 0.04},
        },
    )()
    ffi_main, ffi_lib = chelper.get_ffi()
    es.sk_extruder = ffi_main.gc(
        ffi_lib.extruder_stepper_alloc(), ffi_lib.extruder_stepper_free
    )
    lookahead_cbs = []
    flushes = []
    th = type(
        "_TH",
        (),
        {
            "flush_step_generation": lambda self: flushes.append(True),
            "register_lookahead_callback": lambda self, cb: lookahead_cbs.append(cb),
        },
    )()
    mq = type("_MQ", (), {"check_step_generation_scan_windows": lambda self: None})()
    es.printer = type(
        "_P",
        (),
        {
            "lookup_object": lambda self, n, d=None: {"toolhead": th, "motion_queuing": mq}.get(n, d),
            "set_rollover_info": lambda self, n, s: None,
        },
    )()

    gcmd = _MockGCmd(
        {
            "MODEL": "power_law",
            "ADVANCE": "0.045",
            "EXPONENT": "0.62",
            "VELOCITY": "7.5",
        }
    )
    es.cmd_SET_PRESSURE_ADVANCE(gcmd)
    assert isinstance(es.pa_model, kin_extruder.PAPowerLawModel)
    assert es.pa_model.get_pa_params() == (0.045, 0.62, 7.5)
    assert len(lookahead_cbs) == 1
    # Execute the real C FFI callback registered in lookahead!
    lookahead_cbs[-1](1.25)
    sts = es.get_status(0.0)
    assert sts["pressure_advance_model"] == "power_law"
    assert sts["power_law_exponent"] == pytest.approx(0.62)
    assert sts["linearization_velocity"] == pytest.approx(7.5)
    assert any("pressure_advance_model: power_law" in r for r in gcmd.responses)
    assert any("power_law_exponent: 0.620000" in r for r in gcmd.responses)

    # Switch back to MODEL=linear via SET_PRESSURE_ADVANCE
    gcmd_lin = _MockGCmd({"MODEL": "linear", "ADVANCE": "0.035"})
    es.cmd_SET_PRESSURE_ADVANCE(gcmd_lin)
    assert isinstance(es.pa_model, kin_extruder.PALinearModel)
    assert es.pa_model.pressure_advance == pytest.approx(0.035)
    lookahead_cbs[-1](2.0)


# ---------------------------------------------------------------------------
# 3. Loadcell nonlinear multi-flow PA fitter & host command tests
# ---------------------------------------------------------------------------

def test_multi_flow_pa_fitter_recovers_power_law_and_emits_valid_commands():
    true_k0 = 0.042
    true_n = 0.62
    true_v_ref = 6.0
    area = palc.DEFAULT_FILAMENT_AREA_MM2

    # Case A: point-velocity measurements (v_slow = 0)
    flows_mm3_s = [4.0, 8.0, 14.0, 24.0, 38.0]
    pts_point = [
        {
            "fast_flow": q,
            "pa": palc.predict_effective_pa(q / area, true_k0, true_n, true_v_ref, v_slow=0.0),
            "unc": 0.0008,
        }
        for q in flows_mm3_s
    ]
    fit_a = palc.fit_multi_flow_pa(
        pts_point, v_ref=true_v_ref, filament_area=area, time_offset=0.004
    )
    assert fit_a["recommended_model"] == "power_law"
    assert fit_a["power_law"]["pressure_advance"] == pytest.approx(true_k0, abs=1e-4)
    assert fit_a["power_law"]["power_law_exponent"] == pytest.approx(true_n, abs=1e-3)
    assert fit_a["power_law"]["linearization_velocity"] == pytest.approx(true_v_ref, abs=1e-4)
    assert fit_a["power_law"]["rmse"] < 1e-5
    assert fit_a["linear"]["rmse"] > 0.005
    assert fit_a["power_law"]["rmse_reduction_pct"] > 99.0

    # Case B: real load-cell finite-step secant sweep (v_slow = 1.8 / area > 0)
    slow_flow = 1.8
    pts_secant = [
        {
            "fast_flow": q,
            "slow_flow": slow_flow,
            "pa": palc.predict_effective_pa(
                q / area, true_k0, true_n, true_v_ref, v_slow=slow_flow / area
            ),
            "unc": 0.0008,
        }
        for q in (6.0, 12.0, 24.0, 36.0)
    ]
    fit_b = palc.fit_multi_flow_pa(pts_secant, v_ref=true_v_ref, filament_area=area)
    assert fit_b["recommended_model"] == "power_law"
    assert fit_b["power_law"]["pressure_advance"] == pytest.approx(true_k0, abs=1e-4)
    assert fit_b["power_law"]["power_law_exponent"] == pytest.approx(true_n, abs=1e-3)

    # Verify BOTH emitted commands are ready-to-paste and parse cleanly into PA models
    lin_cmd = fit_a["linear"]["command"]
    pl_cmd = fit_a["power_law"]["command"]
    assert lin_cmd.startswith("SET_PRESSURE_ADVANCE EXTRUDER=extruder MODEL=linear ")
    assert pl_cmd.startswith("SET_PRESSURE_ADVANCE EXTRUDER=extruder MODEL=power_law ")
    assert "TIME_OFFSET=0.00400" in pl_cmd

    pl_model = kin_extruder.PAPowerLawModel()
    pl_model.update(_MockGCmd(_parse_gcode_params(pl_cmd)))
    assert pl_model.pressure_advance == pytest.approx(true_k0, abs=1e-4)
    assert pl_model.power_law_exponent == pytest.approx(true_n, abs=1e-3)
    assert pl_model.linearization_velocity == pytest.approx(true_v_ref, abs=1e-4)

    # Case C: Newtonian melt (constant PA across flows) -> recommends linear
    pts_lin = [
        {"fast_flow": q, "slow_flow": 1.8, "pa": 0.036 + (0.0001 if i % 2 else -0.0001)}
        for i, q in enumerate((6.0, 12.0, 24.0, 36.0))
    ]
    fit_c = palc.fit_multi_flow_pa(pts_lin, filament_area=area)
    assert fit_c["recommended_model"] == "linear"
    assert fit_c["linear"]["pressure_advance"] == pytest.approx(0.036, abs=2e-4)
    assert fit_c["power_law"]["power_law_exponent"] > 0.95


def test_host_pa_loadcell_calibrate_multi_flow_command_and_restore():
    class _GCode:
        def __init__(self):
            self.cmds = {}
            self.scripts = []
            self.responses = []
        def register_command(self, name, fn, desc=""):
            self.cmds[name] = fn
        def run_script_from_command(self, s):
            self.scripts.append(s)

    class _GCmd(_MockGCmd):
        def __init__(self, params, gcode):
            super().__init__(params)
            self._g = gcode
        def respond_info(self, msg, log=True):
            self._g.responses.append(msg)

    class _Cfg:
        def __init__(self, printer):
            self._p = printer
        def get_printer(self): return self._p
        def get_name(self): return "pa_loadcell_calibrate"
        def get(self, k, d=None): return d
        def getfloat(self, k, d=0.0, **kw):
            return 0.0 if k == "prime_length" else float(d)
        def getint(self, k, d=0, **kw): return int(d)
        def getboolean(self, k, d=False): return bool(d)
        def getchoice(self, k, choices, default=None): return choices[default]

    gcode = _GCode()
    area = palc.DEFAULT_FILAMENT_AREA_MM2
    heater = type("_H", (), {"get_temp": lambda self, t: (240.0, 240.0)})()
    es = type(
        "_ES",
        (),
        {
            "smoother": type("_SM", (), {"smooth_time": 0.04})(),
            "pa_model": kin_extruder.PAPowerLawModel(
                _MockConfig(
                    {
                        "pressure_advance": 0.050,
                        "power_law_exponent": 0.70,
                        "linearization_velocity": 5.0,
                    }
                )
            ),
            "pressure_advance_time_offset": 0.002,
        },
    )()
    ext = type(
        "_E",
        (),
        {
            "filament_area": area,
            "extruder_stepper": es,
            "get_heater": lambda self: heater,
        },
    )()
    lc = type("_LC", (), {"get_collector": lambda self: None})()
    th = type("_TH", (), {"wait_moves": lambda self: None})()
    printer = type(
        "_P",
        (),
        {
            "command_error": RuntimeError,
            "get_reactor": lambda self: type("_R", (), {"monotonic": lambda self: 100.0})(),
            "lookup_object": lambda self, n, d=None: {
                "gcode": gcode,
                "toolhead": th,
                "extruder": ext,
                "load_cell_probe": lc,
            }.get(n, d),
        },
    )()
    mod = palc.PALoadCellCalibrate(_Cfg(printer))

    # Synthetic true shear-thinning hotend (k0=0.040 at v_ref=6.0 mm/s, n=0.58)
    true_k0, true_n, true_v_ref = 0.040, 0.58, 6.0

    def fake_single_sweep(
        toolhead, gcode, ext, load_cell, mode, method, fast_flow, slow_flow, *rest
    ):
        pa_true = palc.predict_effective_pa(
            fast_flow / area, true_k0, true_n, true_v_ref, v_slow=slow_flow / area
        )
        return {
            "mode": mode,
            "pa": round(pa_true, 5),
            "unc": 0.0007,
            "grade": "good",
            "timing_offset_s": 0.003,
            "values_tested": 5,
        }

    mod._run_single_flow_sweep = fake_single_sweep

    # 1. Dry run (APPLY=0): fits both linear & power_law, prints both commands, restores original power_law
    mod.cmd_PA_LOADCELL_CALIBRATE(
        _GCmd({"FLOWS": "6,12,24,36", "APPLY": 0}, gcode)
    )
    assert mod.last_result["multi_flow"] is True
    assert mod.last_result["recommended_model"] == "power_law"
    assert mod.last_result["power_law"]["power_law_exponent"] == pytest.approx(true_n, abs=0.01)
    assert any("MODEL=linear" in r and "MODEL=power_law" in r for r in gcode.responses)
    # Restored original power_law state
    assert "MODEL=power_law ADVANCE=0.05000 EXPONENT=0.7000 VELOCITY=5.0000 TIME_OFFSET=0.00200" in gcode.scripts[-1]

    # 2. APPLY=1 + APPLY_TIME_OFFSET=1 applies the fitted power_law model directly
    gcode.scripts.clear()
    mod.cmd_PA_LOADCELL_CALIBRATE(
        _GCmd({"FLOWS": "6,12,24,36", "APPLY": 1, "APPLY_TIME_OFFSET": 1}, gcode)
    )
    applied = gcode.scripts[-1]
    assert "MODEL=power_law" in applied
    assert "TIME_OFFSET=0.00300" in applied
    parsed = _parse_gcode_params(applied)
    # Check effective PA prediction at v_ref=6.0 matches true_k0
    k0_fit = float(parsed["ADVANCE"])
    n_fit = float(parsed["EXPONENT"])
    vref_fit = float(parsed["VELOCITY"])
    assert palc.eval_power_law_pa(true_v_ref, k0_fit, n_fit, vref_fit) / true_v_ref == pytest.approx(
        true_k0, abs=0.001
    )


# ---------------------------------------------------------------------------
# 4. Dynamic melt-chamber thermal flow limiter + ControlMPC hook tests
# ---------------------------------------------------------------------------

def _make_extruder_for_flow(
    *,
    max_flow=0.0,
    steady_flow=0.0,
    peak_flow=0.0,
    capacity_mm3=0.0,
    mpc_control=None,
):
    ext = object.__new__(kin_extruder.PrinterExtruder)
    ext.name = "extruder"
    ext.nozzle_diameter = 0.4
    ext.filament_area = math.pi * (1.75 * 0.5) ** 2
    ext.max_extrude_ratio = (4.0 * 0.4 * 0.4) / ext.filament_area
    ext.max_e_velocity = 120.0
    ext.max_e_accel = 5000.0
    ext.max_e_dist = 50.0
    ext.instant_corner_v = 1.0
    ext.instant_width_change_v = 1.0
    ext.max_extrude_flow = max_flow
    ext.melt_zone_steady_flow = steady_flow
    ext.melt_zone_peak_flow = peak_flow
    ext.melt_zone_capacity_mm3 = capacity_mm3
    ext._melt_reserve_mm3 = capacity_mm3
    ext._melt_last_xyz = None
    ext._melt_planned_time = None
    ext._melt_last_allowed_flow = 0.0
    ext._melt_last_thermal_margin = 1.0
    ext._in_unretract_blend = False

    class _Heater:
        can_extrude = True
        def __init__(self, ctrl):
            self.control = ctrl
        def get_control(self):
            return self.control
        def get_status(self, et):
            return {"temperature": 240.0, "target": 240.0}

    ext.heater = _Heater(mpc_control)
    ext.extruder_steppers = []
    return ext


def _make_move(start_pos, end_pos, speed, *, print_time=None, max_velocity=700.0):
    class _TH:
        pass
    th = _TH()
    th.max_velocity = max_velocity
    th.max_accel = 50000.0
    th.min_cruise_ratio = 0.5
    th.square_corner_velocity = 5.0
    th.junction_deviation = 25.0 * (math.sqrt(2.0) - 1.0) / 50000.0
    th.max_accel_to_decel = 25000.0
    th.extra_axes = []
    if print_time is not None:
        th.print_time = print_time
    return Move(th, start_pos, end_pos, speed)


def _make_mpc_controller(
    *,
    block_temp=240.0,
    target_temp=240.0,
    heater_power=120.0,
    loss_ambient=20.0,
    valid=True,
):
    class _FakeHeater:
        def __init__(self):
            self.printer = None
            self.target_temp = target_temp
        def get_name(self): return "extruder"
        def get_max_power(self): return 1.0
        def get_temp(self, t): return (block_temp, target_temp)
        def set_pwm(self, t, duty): pass

    heater = _FakeHeater()
    profile = {
        "block_heat_capacity": 18.0 if valid else None,
        "ambient_transfer": 0.12 if valid else None,
        "target_reach_time": 2.0,
        "heater_power": heater_power,
        "smoothing": 0.83,
        "sensor_responsiveness": 0.15 if valid else None,
        "min_ambient_change": 1.0,
        "steady_state_rate": 0.5,
        "filament_diameter": 1.75,
        "filament_density": 1.24,
        "filament_heat_capacity": 1.8,
        "maximum_retract": 2.0,
        "filament_lookahead_time": 0.0,
        "filament_temp_src": (control_mpc.FILAMENT_TEMP_SRC_AMBIENT,),
        "ambient_temp_sensor": None,
        "cooling_fan": None,
        "fan_ambient_transfer": [],
    }
    mpc = control_mpc.ControlMPC(profile, heater, load_clean=True, register=False)
    mpc.state_block_temp = block_temp
    mpc.state_sensor_temp = block_temp
    mpc.state_ambient_temp = 25.0
    mpc.last_loss_ambient = loss_ambient
    return mpc


def test_dynamic_melt_flow_default_off_is_stock_identical():
    ext = _make_extruder_for_flow()  # all melt_zone_* = 0.0
    assert ext._melt_zone_enabled() is False
    # 0.6 x 0.3 mm line (0.18 mm^2) at 500 mm/s (90 mm^3/s) -> completely untouched
    e_per_mm = 0.18 / ext.filament_area
    mv = _make_move([0, 0, 0, 0.0], [50, 0, 0, 50.0 * e_per_mm], 500.0)
    ext.check_move(mv, 3)
    assert math.sqrt(mv.max_cruise_v2) == pytest.approx(500.0, rel=1e-9)


def test_dynamic_melt_flow_burst_throttle_and_recharge():
    # Steady 30 mm^3/s, peak 54 mm^3/s, reservoir capacity 24 mm^3
    ext = _make_extruder_for_flow(
        steady_flow=30.0, peak_flow=54.0, capacity_mm3=24.0
    )
    area_e = 0.18  # 0.6 mm width x 0.3 mm layer
    e_per_mm = area_e / ext.filament_area

    # Sustained 20-segment high-flow infill sweep (25 mm each -> 4.5 mm^3/seg)
    # Requested flow: 400 mm/s * 0.18 mm^2 = 72 mm^3/s (> peak 54 mm^3/s)
    flows = []
    x = 0.0
    e = 0.0
    for _ in range(25):
        nx = x + 25.0
        ne = e + 25.0 * e_per_mm
        mv = _make_move([x, 0, 0, e], [nx, 0, 0, ne], 400.0)
        orig_accel = mv.accel
        ext.check_move(mv, 3)
        assert mv.accel == pytest.approx(orig_accel)  # speed-only cap, accel untouched
        v_eff = math.sqrt(mv.max_cruise_v2)
        flows.append(v_eff * area_e)
        x, e = nx, ne

    # First short burst runs right at peak_flow (54 mm^3/s)
    assert flows[0] == pytest.approx(54.0, rel=1e-4)
    # Smoothly monotonically non-increasing back toward steady_flow (30 mm^3/s)
    assert all(flows[i + 1] <= flows[i] + 1e-6 for i in range(len(flows) - 1))
    assert flows[-1] >= 30.0 - 1e-6
    assert flows[-1] < 32.0  # converged right down to steady_flow!

    # Slow outer perimeter (10 mm^3/s for 2 seconds -> +40 mm^3 recharge) restores full burst!
    e_slow = 0.08 / ext.filament_area
    mv_slow = _make_move([x, 0, 0, e], [x + 250.0, 0, 0, e + 250.0 * e_slow], 125.0)
    ext.check_move(mv_slow, 3)
    assert math.sqrt(mv_slow.max_cruise_v2) == pytest.approx(125.0, rel=1e-6)
    assert ext._melt_reserve_mm3 == pytest.approx(24.0, abs=1e-6)

    # Next short burst after recovery runs at full peak_flow again!
    x += 250.0
    e += 250.0 * e_slow
    mv_burst2 = _make_move([x, 0, 0, e], [x + 20.0, 0, 0, e + 20.0 * e_per_mm], 400.0)
    ext.check_move(mv_burst2, 3)
    assert math.sqrt(mv_burst2.max_cruise_v2) * area_e == pytest.approx(54.0, rel=1e-4)

    # Travel move recharge (start_pos jumps 200 mm away -> travel recharge even without check_move on travel!)
    ext.reset_melt_zone_state(reserve_mm3=0.0)
    ext._melt_last_xyz = (0.0, 0.0, 0.0)
    mv_after_travel = _make_move(
        [200.0, 0.0, 0.0, e], [220.0, 0.0, 0.0, e + 20.0 * e_per_mm], 400.0, max_velocity=400.0
    )
    ext.check_move(mv_after_travel, 3)
    # 200 mm / 400 mm/s = 0.5 s travel -> recharges 30 * 0.5 = 15 mm^3 (62.5% of 24 mm^3)
    # Allowed flow = 30 + 0.625 * 24 = 45.0 mm^3/s
    assert math.sqrt(mv_after_travel.max_cruise_v2) * area_e == pytest.approx(45.0, rel=1e-3)


def test_dynamic_melt_flow_single_long_move_energy_budget_and_unretract_guard():
    ext = _make_extruder_for_flow(
        max_flow=60.0, steady_flow=30.0, peak_flow=55.0, capacity_mm3=20.0
    )
    area_e = 0.20
    e_per_mm = area_e / ext.filament_area

    # Single huge 500 mm move (vol = 100 mm^3 >> capacity 20 mm^3)
    # Budget bound: Q_budget = 30 * 100 / (100 - 20) = 37.5 mm^3/s (< peak 55)
    mv_long = _make_move([0, 0, 0, 0.0], [500.0, 0, 0, 500.0 * e_per_mm], 400.0)
    ext.check_move(mv_long, 3)
    q_eff = math.sqrt(mv_long.max_cruise_v2) * area_e
    assert q_eff == pytest.approx(37.5, rel=1e-4)
    # Reservoir is completely drained (exact conservation, never negative)
    assert ext._melt_reserve_mm3 == pytest.approx(0.0, abs=1e-6)

    # Unretract-blend guard MUST NOT be throttled and MUST NOT corrupt reservoir!
    ext.reset_melt_zone_state(reserve_mm3=10.0)
    ext.set_unretract_blend(True)
    # Blended unretract: 1.5 mm XY move pushing 0.85 mm of E (huge apparent flow ~ 130 mm^3/s)
    mv_unret = _make_move([0, 0, 0, 0.0], [1.5, 0, 0, 0.85], 100.0)
    ext.check_move(mv_unret, 3)
    ext.set_unretract_blend(False)
    assert ext._melt_reserve_mm3 == pytest.approx(10.0, abs=1e-9)
    # Speed was limited only by max_e_velocity (120 mm/s -> 120 / (0.85/1.5) = 211 mm/s > 100), not by 30 mm^3/s!
    assert math.sqrt(mv_unret.max_cruise_v2) == pytest.approx(100.0, rel=1e-6)

    # Static max_extrude_flow still acts as hard ceiling when lower than dynamic peak
    ext2 = _make_extruder_for_flow(
        max_flow=40.0, steady_flow=30.0, peak_flow=55.0, capacity_mm3=30.0
    )
    mv_cap = _make_move([0, 0, 0, 0.0], [10.0, 0, 0, 10.0 * e_per_mm], 400.0)
    ext2.check_move(mv_cap, 3)
    assert math.sqrt(mv_cap.max_cruise_v2) * area_e == pytest.approx(40.0, rel=1e-4)


def test_dynamic_melt_flow_mpc_thermal_margin_hook_and_gcode():
    mpc = _make_mpc_controller(
        block_temp=240.0, target_temp=240.0, heater_power=120.0, loss_ambient=20.0
    )
    ext = _make_extruder_for_flow(
        steady_flow=30.0, peak_flow=54.0, capacity_mm3=30.0, mpc_control=mpc
    )
    area_e = 0.18
    e_per_mm = area_e / ext.filament_area

    # 1. At target temp (and within 0.5 C deadband): margin == 1.0 -> full 54 mm^3/s burst
    tm0 = mpc.get_thermal_margin()
    assert tm0["valid"] is True
    assert tm0["margin"] == pytest.approx(1.0)
    assert mpc.get_status(0.0)["thermal_margin"] == pytest.approx(1.0)

    mv1 = _make_move([0, 0, 0, 0.0], [10.0, 0, 0, 10.0 * e_per_mm], 400.0)
    ext.check_move(mv1, 3)
    assert math.sqrt(mv1.max_cruise_v2) * area_e == pytest.approx(54.0, rel=1e-4)

    # 2. Block droops 3.0 C below target (237.0 vs 240.0) -> margin = 0.5 -> peak throttled to 42 mm^3/s
    mpc.state_block_temp = 237.0
    ext.reset_melt_zone_state()
    assert mpc.get_thermal_margin()["margin"] == pytest.approx(0.5, abs=1e-6)
    mv2 = _make_move([0, 0, 0, 0.0], [10.0, 0, 0, 10.0 * e_per_mm], 400.0)
    ext.check_move(mv2, 3)
    assert math.sqrt(mv2.max_cruise_v2) * area_e == pytest.approx(42.0, rel=1e-4)

    # 3. Severe 6.0 C droop -> margin == 0.0 -> burst disabled, clamped right to steady_flow (30 mm^3/s)
    mpc.state_block_temp = 234.0
    ext.reset_melt_zone_state()
    assert mpc.get_thermal_margin()["margin"] == pytest.approx(0.0, abs=1e-6)
    mv3 = _make_move([0, 0, 0, 0.0], [10.0, 0, 0, 10.0 * e_per_mm], 400.0)
    ext.check_move(mv3, 3)
    assert math.sqrt(mv3.max_cruise_v2) * area_e == pytest.approx(30.0, rel=1e-4)

    # 4. Underpowered heater / extreme fan loss -> steady_power_flow caps steady_flow automatically
    mpc_weak = _make_mpc_controller(
        block_temp=240.0, target_temp=240.0, heater_power=30.0, loss_ambient=20.0
    )
    # Power headroom = 10 W; energy/mm^3 ~ 1.24*1.8*215/1000 = 0.47988 J/mm^3 -> steady_power ~ 20.84 mm^3/s
    tm_w = mpc_weak.get_thermal_margin()
    assert tm_w["steady_power_flow_mm3_s"] == pytest.approx(10.0 / (1.24 * 1.8 * 215.0 / 1000.0), rel=1e-3)
    ext_weak = _make_extruder_for_flow(
        steady_flow=30.0, peak_flow=30.0, capacity_mm3=20.0, mpc_control=mpc_weak
    )
    mv_w = _make_move([0, 0, 0, 0.0], [10.0, 0, 0, 10.0 * e_per_mm], 400.0)
    ext_weak.check_move(mv_w, 3)
    assert math.sqrt(mv_w.max_cruise_v2) * area_e == pytest.approx(
        tm_w["steady_power_flow_mm3_s"], rel=1e-3
    )

    # 5. Uncalibrated MPC gracefully reports valid=False, margin=1.0
    mpc_invalid = _make_mpc_controller(valid=False)
    assert mpc_invalid.get_thermal_margin()["valid"] is False
    assert mpc_invalid.get_thermal_margin()["margin"] == 1.0

    # 6. SET_EXTRUDER_FLOW_LIMIT G-code updates dynamic params and validates PEAK >= STEADY
    with pytest.raises(ValueError):
        ext.cmd_SET_EXTRUDER_FLOW_LIMIT(_MockGCmd({"STEADY_FLOW": "40", "PEAK_FLOW": "25"}))
    gcmd = _MockGCmd(
        {
            "MAX_FLOW": "65",
            "STEADY_FLOW": "32",
            "PEAK_FLOW": "58",
            "CAPACITY": "45",
            "RESET_RESERVE": "1",
        }
    )
    ext.cmd_SET_EXTRUDER_FLOW_LIMIT(gcmd)
    sts = ext.get_status(0.0)
    assert sts["max_extrude_flow"] == pytest.approx(65.0)
    assert sts["melt_zone_steady_flow"] == pytest.approx(32.0)
    assert sts["melt_zone_peak_flow"] == pytest.approx(58.0)
    assert sts["melt_zone_capacity_mm3"] == pytest.approx(45.0)
    assert sts["melt_zone_reserve_mm3"] == pytest.approx(45.0)
    assert sts["melt_zone_reserve_frac"] == pytest.approx(1.0)
    assert "melt_zone_steady=32.000" in gcmd.responses[-1]
