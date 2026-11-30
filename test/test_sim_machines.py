"""Tests for the ``--machines`` suite of scripts/sim_awd_corexy.py.

They check the PrintSim spec handling, that the machine configuration is inert
when it matches the other suites' fixed machine, the 2WD and open-loop plant
branches, and the usable-acceleration search. They do not assert which drive
or smoother wins: the suite's table is the result, whatever it shows.

PrintSim itself is not run here; a canned evaluation stands in for it.
"""

import ctypes
import importlib.util
import math
import pathlib
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).parents[1]
SIM_PATH = REPO_ROOT / "scripts" / "sim_awd_corexy.py"

SPEC = {
    "name": "Test machine",
    "gantry": {"drive_mode": "awd", "belt": {"pulley_teeth": 20}},
    "kinematics": {
        "xy_stepper": {
            "name": "Test motor",
            "holding_torque_nm": 0.65,
            "rated_current_a": 2.8,
            "run_current_a": 2.2,
            "phase_resistance_ohm": 0.7,
            "inductance_mh": 0.6,
            "steps_per_rev": 200,
            "supply_voltage_v": 48.0,
            "rotor_inertia_kg_m2": 6.8e-6,
        },
    },
}


def _evaluation(drive_mode="awd", motors=4):
    def shaper(belt, struct, bracket, eff, accel, name):
        return {"belt_freq_hz": belt, "structural_freq_hz": struct, "bracket_freq_hz": bracket,
                "effective_freq_hz": eff, "max_accel_mm_s2": accel, "recommended_shaper": name}
    return {
        "geometry": {"mass_summary": {"x_moving_mass_g": 378.0, "y_moving_mass_g": 947.1}},
        "modal_fea": {
            "shaper_x": shaper(186.01, 178.89, 1014.83, 130.31, 54700.0, "MZV"),
            "shaper_y": shaper(118.02, 194.11, 486.8, 97.11, 37100.0, "ZV"),
            "damping": {"x": 0.046, "y": None},
        },
        "kinematics": {"drive_mode": drive_mode, "xy_motor_count": motors,
                       "pulley_circumference_mm": 40.0},
    }


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("sim_awd_corexy_machines_test", SIM_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def env(sim):
    hw = sim.load_printdb_hardware_specs()
    sd, bq, ts = sim._load_kalico_modules()
    with tempfile.TemporaryDirectory() as tmp:
        lib = sim._compile_sim_library(pathlib.Path(tmp))
        yield {"lib": lib, "hw": hw, "sd": sd, "bq": bq, "ts": ts}


def _machine(sim, drive_mode="awd"):
    motors = 4 if drive_mode == "awd" else 2
    return sim.machine_from_printsim("test", SPEC, _evaluation(drive_mode, motors))


# ----------------------------------------------------------------------
# PrintSim spec handling (pure Python)
# ----------------------------------------------------------------------


def test_machine_argument_and_overrides(sim):
    label, spec, overrides = sim.parse_machine_arg(
        "My 2WD=examples/foo.yaml,gantry.drive_mode=2wd,gantry.belt.pulley_teeth=24,"
        "kinematics.pin_rotor_ff=true,toolhead.total_mass_g=148.5")
    assert (label, spec) == ("My 2WD", "examples/foo.yaml")
    assert overrides == {"gantry.drive_mode": "2wd", "gantry.belt.pulley_teeth": 24,
                         "kinematics.pin_rotor_ff": True, "toolhead.total_mass_g": 148.5}
    assert sim.parse_machine_arg("A=/abs/spec.yaml") == ("A", "/abs/spec.yaml", {})
    for bad in ("no-equals", "=spec.yaml", "A=", "A=spec.yaml,novalue"):
        with pytest.raises(ValueError):
            sim.parse_machine_arg(bad)

    changed = sim.apply_spec_overrides(SPEC, {"gantry.drive_mode": "2wd", "frame.new.key": 3})
    assert changed["gantry"]["drive_mode"] == "2wd"
    assert changed["frame"]["new"]["key"] == 3
    # The source spec is not modified
    assert SPEC["gantry"]["drive_mode"] == "awd" and "frame" not in SPEC


def test_machine_from_printsim(sim):
    mach = _machine(sim)
    assert mach["n_motors"] == 4 and mach["drive_mode"] == "awd"
    assert mach["spec_drive"] == "stepper"  # drive_type defaults to open-loop
    assert mach["rot_dist_mm"] == 40.0
    assert mach["axes"]["x"]["mass_kg"] == pytest.approx(0.378)
    assert mach["axes"]["y"]["mass_kg"] == pytest.approx(0.9471)
    # Belt, bracket and structural stiffness in series, motor compliance left out
    f_y = 1.0 / math.sqrt(1 / 118.02**2 + 1 / 486.8**2 + 1 / 194.11**2)
    assert mach["axes"]["y"]["freq_hz"] == pytest.approx(f_y)
    assert 95.0 < f_y < 118.02
    assert mach["axes"]["x"]["zeta"] == pytest.approx(0.046)
    assert mach["axes"]["y"]["zeta"] == pytest.approx(0.05)  # missing -> default
    m = mach["motor"]
    assert m["npp"] == 50.0 and m["l_h"] == pytest.approx(0.6e-3)
    assert m["run_a"] == pytest.approx(2.2) and m["v_supply"] == 48.0

    two = _machine(sim, "2wd")
    assert two["n_motors"] == 2 and two["drive_mode"] == "2wd"
    with pytest.raises(ValueError):
        sim.machine_from_printsim("bad", SPEC, _evaluation("awd", 3))
    with pytest.raises(ValueError):
        sim.locked_rotor_freq({})

    # load_printsim_machine applies overrides before the (injected) evaluation
    seen = {}

    def fake_evaluate(spec, printsim_dir):
        seen["drive_mode"] = spec["gantry"]["drive_mode"]
        return _evaluation("2wd", 2)

    with tempfile.TemporaryDirectory() as tmp:
        yaml = pytest.importorskip("yaml")
        path = pathlib.Path(tmp) / "spec.yaml"
        path.write_text(yaml.safe_dump(SPEC))
        mach = sim.load_printsim_machine(
            "loaded", str(path), {"gantry.drive_mode": "2wd"}, evaluate=fake_evaluate)
    assert seen["drive_mode"] == "2wd" and mach["n_motors"] == 2


def test_loop_parameters_and_current_limits(sim):
    awd, two = _machine(sim), _machine(sim, "2wd")
    r_p = 0.040 / (2.0 * math.pi)
    m_rot = 6.8e-6 / r_p**2
    kt = 0.65 / 2.8
    for mach, n_loop in ((awd, 2), (two, 1)):
        lp = sim.machine_loop_params(mach, "y")
        assert lp["n_loop"] == n_loop
        # A pure Y move splits the moving mass between the two belt loops
        assert lp["m_loop"] == pytest.approx(0.5 * 0.9471)
        assert lp["aff_ma"] == pytest.approx((m_rot + lp["m_loop"] / n_loop) * r_p / kt * 1e3)
        # The motor's magnetic spring can only lower the open-loop frequency
        assert 0.80 * lp["f_locked"] < lp["f_stepper"] < lp["f_locked"]
    # One motor per loop has to accelerate twice the load share
    assert sim.machine_loop_params(two, "y")["aff_ma"] > sim.machine_loop_params(awd, "y")["aff_ma"]

    # Torque limit and feedforward clamp share the burst current (offsets add
    # after the limiter): 3.5 A cap here, since 1.4 x 2.8 A is above it
    limit, clamp = sim.machine_current_limits(awd, feedforward=True)
    assert limit + clamp == pytest.approx(3500.0)
    assert clamp == pytest.approx(0.6 * 3500.0)
    assert sim.machine_current_limits(awd, feedforward=False) == (3500.0, 0.0)


# ----------------------------------------------------------------------
# Usable-acceleration search (pure Python)
# ----------------------------------------------------------------------


def _case(corner, lost=False):
    return {"corner_um": corner, "ring_um": 0.0, "lost_sync": lost, "shutdown": False,
            "nonfinite": False}


def test_usable_accel_search(sim):
    grid = (10000.0, 20000.0, 40000.0, 80000.0)

    # Corner error grows with accel: 100 um is crossed at 50,000
    def linear(axis, accel, f_scale):
        return _case(accel / 500.0)

    usable, failure = sim.find_usable_accel(linear, 100.0, 0.0, grid=grid, refine_steps=6)
    assert usable == pytest.approx(50000.0, rel=0.02)
    assert failure["reason"] == "corner error" and failure["axis"] == "x"

    # The metric is not monotonic: a pass above a failure must not count
    def dip(axis, accel, f_scale):
        return _case(150.0 if 15000.0 < accel < 30000.0 else 10.0)

    usable, failure = sim.find_usable_accel(dip, 100.0, 0.0, grid=grid, refine_steps=6)
    assert 10000.0 <= usable <= 15000.0

    # Only the bed-spread position on Y fails
    def spread(axis, accel, f_scale):
        return _case(500.0 if (axis == "y" and f_scale > 1.05 and accel > 20000.0) else 5.0)

    usable, failure = sim.find_usable_accel(spread, 100.0, 0.123, grid=grid, refine_steps=0)
    assert usable == 20000.0
    assert (failure["axis"], failure["reason"]) == ("y", "corner error")
    assert failure["f_scale"] == pytest.approx(1.123)
    assert sim.find_usable_accel(spread, 100.0, 0.0, grid=grid) == (80000.0, None)

    # Lost steps fail a case whatever its corner error; failing the first grid point gives 0
    usable, failure = sim.find_usable_accel(
        lambda axis, accel, f_scale: _case(1.0, lost=True), 100.0, 0.0, grid=grid)
    assert usable == 0.0 and failure["reason"] == "lost steps"
    assert sim.machine_case_failure(
        {"corner_um": 1.0, "lost_sync": False, "shutdown": True, "nonfinite": False}, 100.0
    ) == "E-stop"


# ----------------------------------------------------------------------
# Plant branches (compiled simulator)
# ----------------------------------------------------------------------


def _suite_stage(sim, env, feedforward=True):
    """The 1D suite's 'Stage 3b' arguments: hardened equalizer, notch, feedforward, smooth_mzv."""
    sd, bq, ts, hw = env["sd"], env["bq"], env["ts"], env["hw"]
    C, t_sm = sd.get_mzv_smoother(120.0, 0.05, normalize_coeffs=False)
    eq = ts.calc_equalizer_params(1000, bandwidth_hz=2.0, rotation_distance=40.0)
    hg = ts.calc_equalizer_hardening_params(
        1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0, rotation_distance=40.0)
    aff = sim._calc_analytical_accel_ff_ma(0.50, 40.0, hw_specs=hw)
    ff = ts.calc_feedforward_params(
        1000, vel_gain=1.0, accel_ma_per_m_s2=aff if feedforward else 0.0, accel_lpf_hz=150.0,
        max_torque_ma=1500.0, rotation_distance=40.0)
    notch = bq.biquad_tmc(*bq.biquad_notch_depth(25000.0, 120.0, 2.0, -12.0))
    return C, t_sm, eq, hg, ff, notch


def _run(sim, env, stage, enable_sync=1, static_off=0.12, accel=40000.0):
    C, t_sm, eq, hg, ff, notch = stage
    hw = env["hw"]
    arr = (ctypes.c_double * len(C))(*C)
    res = sim.SimResult1D()
    env["lib"].run_sim_1d(
        len(C), arr, t_sm, enable_sync,
        eq[0], eq[1], eq[2], hg[0], hg[1], hg[2], 1,
        ff[0], ff[1], ff[2], ff[3], ff[4],
        notch[0], notch[1], notch[3], notch[4], notch[5],
        40.0, 300.0, accel, 120.0, 0.05, static_off, 0.05, 0, 0, 0,
        hw["phase_resistance_ohm"], hw["phase_inductance_h"],
        hw["n_pole_pairs"], hw["kt_nm_per_a"], hw["rotor_inertia_kg_m2"],
        ctypes.byref(res),
    )
    return res


def _with_machine(sim, env, cfg, func):
    out = sim.MachineOut()
    env["lib"].sim_set_machine(ctypes.byref(cfg), ctypes.byref(out))
    try:
        return func(), out
    finally:
        env["lib"].sim_set_machine(None, None)


def _default_cfg(sim):
    cfg = sim.MachineCfg()
    cfg.m_load_kg = 0.50
    cfg.i_max_lsb = 2750.0
    cfg.v_bus_eff = 48.0 * (31440.0 / 32768.0)
    cfg.pos_bw_hz = 25.0
    cfg.n_motors = 2
    cfg.drive = 0
    cfg.ff_single = 0
    return cfg


def test_machine_config_matching_the_fixed_machine_changes_nothing(sim, env):
    stage = _suite_stage(sim, env)
    plain = _run(sim, env, stage)
    same, out = _with_machine(sim, env, _default_cfg(sim), lambda: _run(sim, env, stage))
    for field, _ in sim.SimResult1D._fields_:
        assert getattr(same, field) == getattr(plain, field), field
    assert out.peak_cur_ma > 100.0 and not out.lost_sync and not out.nonfinite
    # Clearing the config restores the plain behaviour
    again = _run(sim, env, stage)
    assert again.corner_rounding_um == plain.corner_rounding_um


def test_single_motor_loop_and_simulated_feedforward(sim, env):
    """2WD: one motor per belt loop, no sync ISR, feedforward step run per motor."""
    cfg = _default_cfg(sim)
    cfg.n_motors = 1
    no_ff, out = _with_machine(
        sim, env, cfg,
        lambda: _run(sim, env, _suite_stage(sim, env, feedforward=False), enable_sync=0,
                     static_off=0.0))
    assert not out.nonfinite
    # No second motor: nothing to fight
    assert no_ff.rms_fight_ma == 0.0 and no_ff.peak_fight_ma == 0.0
    assert no_ff.max_abs_trq_ff == 0

    cfg.ff_single = 1
    with_ff, out = _with_machine(
        sim, env, cfg,
        lambda: _run(sim, env, _suite_stage(sim, env, feedforward=True), enable_sync=0,
                     static_off=0.0))
    assert not out.nonfinite
    # The firmware feedforward step ran and removed most of the servo lag
    assert with_ff.max_abs_trq_ff > 100
    assert with_ff.peak_follow_err_um < 0.4 * no_ff.peak_follow_err_um
    assert with_ff.corner_rounding_um < no_ff.corner_rounding_um


def test_open_loop_stepper_holds_then_loses_steps(sim, env):
    hw = env["hw"]
    r_p = 0.040 / (2.0 * math.pi)
    cfg = _default_cfg(sim)
    cfg.drive = 1
    cfg.step_run_a = 2.0
    k_motor = hw["n_pole_pairs"] * hw["kt_nm_per_a"] * cfg.step_run_a / r_p**2
    cfg.step_damp = 2.0 * 0.08 * math.sqrt(k_motor * hw["rotor_inertia_kg_m2"] / r_p**2)
    stage = _suite_stage(sim, env, feedforward=False)
    res, out = _with_machine(
        sim, env, cfg, lambda: _run(sim, env, stage, enable_sync=0, static_off=0.0))
    assert not out.lost_sync and not out.nonfinite
    assert 0.0 < out.peak_load_angle < 1.0
    assert out.peak_cur_ma == pytest.approx(2000.0, rel=1e-3)
    assert res.corner_rounding_um < 300.0
    # No feedback loop: no torque-limit events, and the pair does not fight
    assert out.limit_steps == 0 and res.rms_fight_ma == 0.0

    # Starve the motor of current: the load angle passes pull-out and steps are lost
    cfg.step_run_a = 0.05
    res, out = _with_machine(
        sim, env, cfg, lambda: _run(sim, env, stage, enable_sync=0, static_off=0.0))
    assert out.lost_sync
    assert sim.machine_case_failure(
        {"corner_um": res.corner_rounding_um, "lost_sync": bool(out.lost_sync),
         "shutdown": False, "nonfinite": bool(out.nonfinite)}, 100.0) in ("lost steps", "diverged")


def test_machine_cases_and_suite_run(sim, env):
    mach = _machine(sim, "2wd")
    lib, sd, bq, ts = env["lib"], env["sd"], env["bq"], env["ts"]
    case = sim.run_machine_case(lib, sd, bq, ts, mach, "y", "foc", True, "smooth_mzv", 20000.0)
    for key in ("corner_um", "ring_um", "peak_cur_ma", "f_tuned"):
        assert math.isfinite(case[key])
    assert case["f_tuned"] == pytest.approx(sim.machine_loop_params(mach, "y")["f_locked"])
    step = sim.run_machine_case(lib, sd, bq, ts, mach, "y", "stepper", False, "smooth_mzv", 20000.0)
    # An open-loop machine is tuned to the coupled frequency a resonance test would find
    assert step["f_tuned"] == pytest.approx(sim.machine_loop_params(mach, "y")["f_stepper"])
    assert step["peak_cur_ma"] == pytest.approx(2200.0, rel=1e-3)

    rows = sim.run_suite_machines(lib, sd, bq, ts, [mach], verbose=False)
    assert [r["config"] for r in rows] == [c[0] for c in sim.MACHINE_CONFIGS]
    for row in rows:
        assert 0.0 <= row["usable_accel"] <= sim.MACHINE_ACCEL_GRID[-1]
        assert row["reference"]["corner_um"] >= 0.0
