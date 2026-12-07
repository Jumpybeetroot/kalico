"""Host C-compiled + Python tests for kin_extruder.c leak fix and pa_loadcell_calibrate."""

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

from klippy.extras import pa_loadcell_calibrate as palc


# ---------------------------------------------------------------------------
# 1. C-compiled kin_extruder.c memory-leak & smoother-guard tests
# ---------------------------------------------------------------------------

_C_HARNESS = r"""
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <stdio.h>
#include <stdarg.h>

static int g_live_allocs = 0;
static int g_total_allocs = 0;
static int g_total_frees = 0;

static void *tracked_malloc(size_t sz) {
    g_live_allocs++;
    g_total_allocs++;
    return malloc(sz);
}

static void tracked_free(void *p) {
    if (p) {
        g_live_allocs--;
        g_total_frees++;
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
int get_total_allocs(void) { return g_total_allocs; }
int get_total_frees(void) { return g_total_frees; }
void reset_alloc_counters(void) {
    g_live_allocs = 0;
    g_total_allocs = 0;
    g_total_frees = 0;
}

void set_last_flush_time(struct stepper_kinematics *sk, double t) {
    sk->last_flush_time = t;
}

double get_pre_active(struct stepper_kinematics *sk) {
    return sk->gen_steps_pre_active;
}

double get_post_active(struct stepper_kinematics *sk) {
    return sk->gen_steps_post_active;
}

double eval_linear_position(struct stepper_kinematics *sk, struct trapq *tq,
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
        so_path = os.path.join(tmpdir, "libkin_extruder_test.so")
        with open(harness_c, "w") as f:
            f.write(_C_HARNESS)
        harness_o = os.path.join(tmpdir, "harness.o")
        # Compile kin_extruder.c (via harness.c) under strict -Wall -Wextra -Werror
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
        assert c1.returncode == 0, f"kin_extruder.c strict compile failed:\n{c1.stderr}\n{c1.stdout}"
        other_sources = [
            os.path.join(CHELPER, "trapq.c"),
            os.path.join(CHELPER, "integrate.c"),
            os.path.join(CHELPER, "kin_shaper.c"),
        ]
        cmd = [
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
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"gcc link failed:\n{res.stderr}\n{res.stdout}"
        lib = ctypes.CDLL(so_path)
        lib.extruder_stepper_alloc.restype = ctypes.c_void_p
        lib.extruder_stepper_free.argtypes = [ctypes.c_void_p]
        lib.extruder_set_pressure_advance.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_void_p,
            ctypes.c_double,
        ]
        lib.extruder_set_smoothing_params.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_double),
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.extruder_set_smoothing_params.restype = ctypes.c_int
        lib.set_last_flush_time.argtypes = [ctypes.c_void_p, ctypes.c_double]
        lib.get_pre_active.argtypes = [ctypes.c_void_p]
        lib.get_pre_active.restype = ctypes.c_double
        lib.get_post_active.argtypes = [ctypes.c_void_p]
        lib.get_post_active.restype = ctypes.c_double
        lib.trapq_alloc.restype = ctypes.c_void_p
        lib.trapq_free.argtypes = [ctypes.c_void_p]
        lib.trapq_append.argtypes = [
            ctypes.c_void_p,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
            ctypes.c_double,
        ]
        lib.eval_linear_position.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_double,
        ]
        lib.eval_linear_position.restype = ctypes.c_double
        yield lib


def test_kin_extruder_pa_cleanup_has_zero_memory_leak(kin_extruder_lib):
    lib = kin_extruder_lib
    lib.reset_alloc_counters()
    sk = lib.extruder_stepper_alloc()
    assert sk is not None
    # Initial allocs: struct extruder_stepper + 1 initial pressure_advance_params = 2
    assert lib.get_live_allocs() == 2

    coeffs = (ctypes.c_double * 5)(15.0 / 8.0, 0.0, -15.0, 0.0, 30.0)
    assert lib.extruder_set_smoothing_params(sk, b"x", 5, coeffs, 0.04, 0.0) == 0
    assert lib.extruder_set_smoothing_params(sk, b"y", 5, coeffs, 0.04, 0.0) == 0

    pa_func = ctypes.cast(lib.pressure_advance_linear_model_func, ctypes.c_void_p)
    # Simulate rapid per-move / 10 ms PA scheduling (like dual_pa on bleeding-edge-v2)
    for i in range(1, 2001):
        t = i * 0.010
        lib.set_last_flush_time(sk, max(0.0, t - 0.050))
        param = (ctypes.c_double * 1)(0.050 if (i % 2 == 0) else 0.060)
        lib.extruder_set_pressure_advance(sk, t, 1, param, pa_func, 0.0)

    # Only the stepper struct + a small active window of PA nodes may remain live
    assert lib.get_live_allocs() <= 12
    assert lib.get_total_frees() >= 1980

    lib.extruder_stepper_free(sk)
    assert lib.get_live_allocs() == 0


def test_kin_extruder_time_offset_updates_scan_window_and_position(kin_extruder_lib):
    lib = kin_extruder_lib
    lib.reset_alloc_counters()
    sk = lib.extruder_stepper_alloc()
    tq = lib.trapq_alloc()
    try:
        coeffs = (ctypes.c_double * 5)(15.0 / 8.0, 0.0, -15.0, 0.0, 30.0)
        assert lib.extruder_set_smoothing_params(sk, b"x", 5, coeffs, 0.04, 0.0) == 0
        # Queue idle -> accel -> cruise -> decel -> idle on X axis (extruder X ratio)
        lib.trapq_append(tq, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        lib.trapq_append(tq, 1.0, 0.1, 0.5, 0.1, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 10.0, 100.0)
        lib.trapq_append(tq, 1.7, 0.0, 1.0, 0.0, 6.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0)

        pa_func = ctypes.cast(lib.pressure_advance_linear_model_func, ctypes.c_void_p)
        param = (ctypes.c_double * 1)(0.05)
        lib.extruder_set_pressure_advance(sk, 0.0, 1, param, pa_func, 0.0)
        pre0 = lib.get_pre_active(sk)
        pos0 = lib.eval_linear_position(sk, tq, 1.05)

        # Applying positive time_offset shifts extruder earlier (larger position during accel)
        lib.extruder_set_pressure_advance(sk, 0.0, 1, param, pa_func, 0.005)
        pre1 = lib.get_pre_active(sk)
        pos1 = lib.eval_linear_position(sk, tq, 1.05)
        assert pre1 == pytest.approx(pre0 + 0.005, abs=1e-9)
        assert pos1 > pos0
    finally:
        lib.trapq_free(tq)
        lib.extruder_stepper_free(sk)
    assert lib.get_live_allocs() == 0


# ---------------------------------------------------------------------------
# 2. Pure signal-processing & synthetic-plant tests for pa_loadcell_calibrate
# ---------------------------------------------------------------------------

def _simulate_loadcell_pulses(
    pa_k,
    tau_rise=0.060,
    tau_fall=0.052,
    sensor_delay=0.005,
    smooth_time=0.04,
    drift_g_per_s=1.5,
    noise_g=0.8,
    cycles=8,
    fast_time=0.6,
    slow_time=1.0,
    ramp_t=0.025,
    sps=320.0,
    seed=42,
):
    """Simulate a compliant hotend + drifting noisy load cell driven by Klipper linear PA."""
    import random

    rng = random.Random(seed + int(round(pa_k * 10000)))
    dt = 1.0 / sps
    v_lo, v_hi = 1.8, 12.0  # proportional flow units
    f_gain = 30.0  # g per mm^3/s (~360 g at 12 mm^3/s)

    # Build nominal flow profile and markers
    markers = []
    segs = [("slow", 0.0, slow_time)]
    t_cur = slow_time
    markers.append({"name": "slow", "t0": 0.0, "t1": slow_time})
    for _ in range(cycles):
        tu_mid = t_cur + 0.5 * ramp_t
        segs.append(("up", t_cur, t_cur + ramp_t))
        t_cur += ramp_t
        segs.append(("fast", t_cur, t_cur + fast_time))
        t_cur += fast_time
        td_mid = t_cur + 0.5 * ramp_t
        segs.append(("dn", t_cur, t_cur + ramp_t))
        t_cur += ramp_t
        markers.append({"name": "fast", "t0": tu_mid, "t1": td_mid})
        segs.append(("slow", t_cur, t_cur + slow_time))
        t_cur += slow_time
        markers.append({"name": "slow", "t0": td_mid, "t1": t_cur})

    n = int(t_cur / dt)
    times = [i * dt for i in range(n)]
    v_nom = [v_lo] * n
    dv_nom = [0.0] * n
    for kind, t0, t1 in segs:
        i0 = max(0, int(t0 / dt))
        i1 = min(n, int(t1 / dt))
        for i in range(i0, i1):
            ti = times[i]
            if kind == "fast":
                v_nom[i] = v_hi
            elif kind == "up":
                v_nom[i] = v_lo + (v_hi - v_lo) * (ti - t0) / (t1 - t0)
                dv_nom[i] = (v_hi - v_lo) / (t1 - t0)
            elif kind == "dn":
                v_nom[i] = v_hi - (v_hi - v_lo) * (ti - t0) / (t1 - t0)
                dv_nom[i] = -(v_hi - v_lo) / (t1 - t0)

    # Apply Klipper linear PA + triangular smoothing
    v_raw = [v_nom[i] + pa_k * dv_nom[i] for i in range(n)]
    half_n = max(1, int(round(0.5 * smooth_time / dt)))
    weights = [1.0 - abs(k) / half_n for k in range(-half_n + 1, half_n)]
    wsum = sum(weights)
    weights = [w / wsum for w in weights]
    v_cmd = [0.0] * n
    for i in range(n):
        acc = 0.0
        for idx, w in enumerate(weights):
            j = min(max(i + idx - (half_n - 1), 0), n - 1)
            acc += w * v_raw[j]
        v_cmd[i] = acc

    # Integrate asymmetric first-order compliance plant: tau * df/dt + f = f_gain * v_cmd
    f_state = f_gain * v_lo
    f_clean = [0.0] * n
    for i in range(n):
        target = f_gain * v_cmd[i]
        tau = tau_rise if target >= f_state else tau_fall
        alpha = 1.0 - math.exp(-dt / max(tau, 1e-4))
        f_state += (target - f_state) * alpha
        f_clean[i] = f_state

    # Apply sensor delay, linear drift, and measurement noise
    delay_n = int(round(sensor_delay / dt))
    forces = []
    for i in range(n):
        src = f_clean[max(0, i - delay_n)]
        forces.append(src + 50.0 + drift_g_per_s * times[i] + rng.gauss(0.0, noise_g))
    return times, forces, markers


def test_build_push_ramp_segments_exact_volume_conservation():
    v0, v1, dur, pa_k = 0.75, 5.0, 0.025, 0.055
    pieces = palc.build_push_ramp_segments(v0, v1, dur, pa_k, piece_max_s=0.001)
    assert len(pieces) == 25
    assert all(dt <= 0.001 + 1e-12 for dt, _ in pieces)
    assert sum(dt for dt, _ in pieces) == pytest.approx(dur, abs=1e-12)
    expected_de = 0.5 * (v0 + v1) * dur + pa_k * (v1 - v0)
    assert sum(de for _, de in pieces) == pytest.approx(expected_de, abs=1e-12)

    # Deceleration ramp also conserves volume identically
    pieces_dn = palc.build_push_ramp_segments(v1, v0, dur, pa_k, piece_max_s=0.001)
    expected_dn = 0.5 * (v0 + v1) * dur + pa_k * (v0 - v1)
    assert sum(de for _, de in pieces_dn) == pytest.approx(expected_dn, abs=1e-12)
    # Round-trip net advance is exactly zero
    assert sum(de for _, de in pieces) + sum(de for _, de in pieces_dn) == pytest.approx(
        (v0 + v1) * dur, abs=1e-12
    )


def test_adaptive_search_recovers_asymmetric_push_pull_and_time_offset():
    # Case A: zero transport delay -> area crossings recover tau_fall & tau_rise directly
    segments_zero = []
    while True:
        cand_pa, stage = palc.choose_next_pa(
            segments_zero, mode="fall", pa_max=0.10, upper_step=0.02, pa_limit=0.20, max_values=7
        )
        if cand_pa is None:
            break
        ts, fs, markers = _simulate_loadcell_pulses(
            cand_pa,
            tau_rise=0.060,
            tau_fall=0.050,
            sensor_delay=0.0,
            drift_g_per_s=2.0,
            noise_g=0.6,
            cycles=7,
        )
        score = palc.compute_pulse_score(ts, fs, markers, smooth_time=0.04)
        assert score is not None
        assert score["snr"] > 50.0
        segments_zero.append({"pa": cand_pa, "stage": stage, "score": score})

    assert 4 <= len(segments_zero) <= 7
    res0 = palc.evaluate_run(segments_zero, mode="fall")
    assert res0["grade"] in ("good", "fair")
    # Half-sided integration from ramp midpoint [td, td+w] carries a small known
    # positive smooth+ramp half-moment (~3-4 ms at 40 ms smooth_time + 25 ms ramp),
    # matching PIRO-FALL's exact definition; push - pull cancels it cleanly.
    assert res0["pull_pa"] == pytest.approx(0.054, abs=0.003)
    assert res0["push_pa"] == pytest.approx(0.064, abs=0.004)
    assert (res0["push_pa"] - res0["pull_pa"]) == pytest.approx(0.010, abs=0.003)
    assert res0["push_pull_gap_pct"] > 10.0
    assert res0["area_pa"] == pytest.approx(0.5 * (res0["pull_pa"] + res0["push_pa"]), abs=0.002)
    assert res0["edge_pa"] is not None and 0.042 <= res0["edge_pa"] <= 0.062

    # Area and edge modes also work cleanly on the exact same segments
    res_area = palc.evaluate_run(segments_zero, mode="area")
    res_edge = palc.evaluate_run(segments_zero, mode="edge")
    assert res_area["pa"] == pytest.approx(res0["area_pa"], abs=1e-5)
    assert res_edge["pa"] == pytest.approx(res0["edge_pa"], abs=1e-5)

    # Case B: +6 ms transport/sensor delay adds +6 ms to integrated lag and shows up in timing_offset_s
    segments_delayed = []
    while True:
        cand_pa, stage = palc.choose_next_pa(
            segments_delayed, mode="fall", pa_max=0.10, upper_step=0.02, pa_limit=0.20, max_values=7
        )
        if cand_pa is None:
            break
        ts, fs, markers = _simulate_loadcell_pulses(
            cand_pa,
            tau_rise=0.060,
            tau_fall=0.050,
            sensor_delay=0.006,
            drift_g_per_s=2.0,
            noise_g=0.6,
            cycles=7,
        )
        score = palc.compute_pulse_score(ts, fs, markers, smooth_time=0.04)
        segments_delayed.append({"pa": cand_pa, "stage": stage, "score": score})

    res_del = palc.evaluate_run(segments_delayed, mode="fall")
    # Shifting a symmetric smoothed step (f(td) ~ 0.5) right by +6 ms adds ~0.5 * 6 ms
    # to the half-sided [td, td+w] integral and shifts the 10% edge crossing t10 by +6 ms.
    assert (res_del["pull_pa"] - res0["pull_pa"]) == pytest.approx(0.003, abs=0.002)
    assert res_del["timing_offset_s"] is not None
    assert (res_del["timing_offset_s"] - res0["timing_offset_s"]) == pytest.approx(0.006, abs=0.002)


# ---------------------------------------------------------------------------
# 3. Host G-code lifecycle, caching & FAIL_PA safety tests
# ---------------------------------------------------------------------------

class _FakeGCode:
    def __init__(self):
        self.commands = {}
        self.scripts = []
        self.responses = []

    def register_command(self, name, func, desc=""):
        self.commands[name] = func

    def run_script_from_command(self, script):
        self.scripts.append(script)


class _FakeGCmd:
    def __init__(self, params, gcode):
        self._p = dict(params)
        self._g = gcode

    def error(self, msg):
        return RuntimeError(msg)

    def get(self, name, default=None):
        return str(self._p.get(name, default)) if name in self._p else default

    def get_float(self, name, default=0.0, **kwargs):
        return float(self._p.get(name, default))

    def get_int(self, name, default=0, **kwargs):
        return int(self._p.get(name, default))

    def respond_info(self, msg):
        self._g.responses.append(msg)


class _FakeConfig:
    def __init__(self, printer, values=None):
        self._printer = printer
        self._values = dict(values or {})

    def get_printer(self):
        return self._printer

    def get_name(self):
        return "pa_loadcell_calibrate"

    def get(self, key, default=None):
        return self._values.get(key, default)

    def getfloat(self, key, default=0.0, **kwargs):
        return float(self._values.get(key, default))

    def getint(self, key, default=0, **kwargs):
        return int(self._values.get(key, default))

    def getboolean(self, key, default=False):
        return bool(self._values.get(key, default))

    def getchoice(self, key, choices, default=None):
        val = self._values.get(key, default)
        return choices[val]


class _FakeReactor:
    def monotonic(self):
        return 100.0


class _FakeHeater:
    def __init__(self, temp=240.0, target=240.0):
        self.temp = temp
        self.target = target

    def get_temp(self, eventtime):
        return self.temp, self.target


class _FakeExtruder:
    def __init__(self, heater):
        self._heater = heater
        self.filament_area = palc.DEFAULT_FILAMENT_AREA_MM2
        self.max_extrude_ratio = 0.25
        self.max_e_velocity = 50.0
        self.max_e_accel = 3000.0
        self.max_e_dist = 50.0
        self.extruder_stepper = type(
            "ES",
            (),
            {
                "smoother": type("SM", (), {"smooth_time": 0.04})(),
                "pa_model": type("PM", (), {"pressure_advance": 0.035})(),
                "pressure_advance_time_offset": 0.0,
            },
        )()

    def get_heater(self):
        return self._heater


class _FakeToolhead:
    def __init__(self):
        self.pos = [100.0, 100.0, 25.0, 0.0]
        self.t = 10.0
        self.max_accel = 10000.0
        self.min_cruise_ratio = 0.5

    def get_position(self):
        return list(self.pos)

    def get_last_move_time(self):
        return self.t

    def move(self, pos, speed):
        d = math.sqrt(sum((a - b) ** 2 for a, b in zip(pos, self.pos)))
        self.pos = list(pos)
        self.t += d / max(speed, 1e-6)

    def dwell(self, dt):
        self.t += dt

    def wait_moves(self):
        pass


class _FakePrinter:
    def __init__(self, objects):
        self._objects = objects
        self._reactor = _FakeReactor()
        self.command_error = RuntimeError

    def lookup_object(self, name, default=None):
        return self._objects.get(name, default)

    def get_reactor(self):
        return self._reactor


def test_host_command_apply_cache_and_fail_safe():
    gcode = _FakeGCode()
    heater = _FakeHeater(temp=240.0, target=240.0)
    ext = _FakeExtruder(heater)
    toolhead = _FakeToolhead()
    fake_lc = type("LC", (), {"get_collector": lambda self: None})()
    printer = _FakePrinter({
        "gcode": gcode,
        "toolhead": toolhead,
        "extruder": ext,
        "load_cell_probe": type("Probe", (), {"_load_cell": fake_lc})(),
    })
    mod = palc.PALoadCellCalibrate(_FakeConfig(printer, {"prime_length": 0.0}))

    # Patch segment runner to return deterministic synthetic scores
    run_calls = []

    def fake_push_seg(toolhead, gcode, ext, lc, pa_k, *args):
        run_calls.append(pa_k)
        ts, fs, markers = _simulate_loadcell_pulses(
            pa_k, tau_rise=0.058, tau_fall=0.050, sensor_delay=0.005, noise_g=0.5, cycles=6
        )
        return palc.compute_pulse_score(ts, fs, markers, smooth_time=0.04)

    mod._run_push_segment = fake_push_seg

    # 1. Run with APPLY=1, APPLY_TIME_OFFSET=1, REUSE_HOURS=6
    mod.cmd_PA_LOADCELL_CALIBRATE(
        _FakeGCmd(
            {"FILAMENT": "PETG Black", "APPLY": 1, "APPLY_TIME_OFFSET": 1, "REUSE_HOURS": 6},
            gcode,
        )
    )
    assert len(run_calls) >= 4
    assert any("SET_PRESSURE_ADVANCE" in s and "TIME_OFFSET=" in s for s in gcode.scripts)
    assert mod.get_status(0.0)["cache_size"] == 1

    # 2. Second call within TTL hits cache and runs zero new segments
    prev_calls = len(run_calls)
    mod.cmd_PA_LOADCELL_CALIBRATE(
        _FakeGCmd({"FILAMENT": "PETG Black", "APPLY": 1, "REUSE_HOURS": 6}, gcode)
    )
    assert len(run_calls) == prev_calls
    assert any("reusing cached PA=" in r for r in gcode.responses)

    # 3. Cache clear resets cache
    mod.cmd_PA_LOADCELL_CACHE_CLEAR(_FakeGCmd({}, gcode))
    assert mod.get_status(0.0)["cache_size"] == 0

    # 4. Cold nozzle with APPLY=1 applies FAIL_PA without raising
    heater.temp = 150.0
    gcode.scripts.clear()
    mod.cmd_PA_LOADCELL_CALIBRATE(_FakeGCmd({"APPLY": 1, "FAIL_PA": 0.025}, gcode))
    assert gcode.scripts[-1] == "SET_PRESSURE_ADVANCE EXTRUDER=extruder ADVANCE=0.02500"
