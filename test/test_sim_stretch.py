"""Tests for the ``--stretch`` suite of scripts/sim_awd_corexy.py.

They check that the short-window kernel is the registered ``smooth_flatness``
at the stock window, that the exact-feedforward block and the ring limit are
inert unless asked for, that the exact feedforward makes the motor follow its
command, and that the suite completes. They do not assert how much
acceleration stretch compensation buys: the suite's table is the result.

PrintSim itself is not run here; a canned evaluation stands in for it.
"""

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


def _evaluation(drive_mode, motors):
    def shaper(belt, struct, bracket, eff, accel, name):
        return {"belt_freq_hz": belt, "structural_freq_hz": struct, "bracket_freq_hz": bracket,
                "effective_freq_hz": eff, "max_accel_mm_s2": accel, "recommended_shaper": name}
    return {
        "geometry": {"mass_summary": {"x_moving_mass_g": 378.0, "y_moving_mass_g": 947.1}},
        "modal_fea": {
            "shaper_x": shaper(186.01, 178.89, 1014.83, 130.31, 54700.0, "MZV"),
            "shaper_y": shaper(118.02, 194.11, 486.8, 97.11, 37100.0, "ZV"),
            "damping": {"x": 0.046, "y": 0.05},
        },
        "kinematics": {"drive_mode": drive_mode, "xy_motor_count": motors,
                       "pulley_circumference_mm": 40.0},
    }


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("sim_awd_corexy_stretch_test", SIM_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def env(sim):
    sd, bq, ts = sim._load_kalico_modules()
    with tempfile.TemporaryDirectory() as tmp:
        lib = sim._compile_sim_library(pathlib.Path(tmp))
        yield {"lib": lib, "sd": sd, "bq": bq, "ts": ts}


def _machine(sim, drive_mode="awd"):
    motors = 4 if drive_mode == "awd" else 2
    return sim.machine_from_printsim("test", SPEC, _evaluation(drive_mode, motors))


def _case(sim, env, mach, drive, feedforward, accel, **kwargs):
    return sim.run_machine_case(env["lib"], env["sd"], env["bq"], env["ts"], mach, "y",
                                drive, feedforward, "smooth_mzv", accel, **kwargs)


def test_stock_window_is_smooth_flatness(sim, env):
    sd = env["sd"]
    for freq, zeta in ((100.0, 0.05), (74.5, 0.0), (128.0, 0.12)):
        ours = sim.stretch_comp_kernel(sd, sd.FLATNESS_WINDOW_ALPHA)(freq, zeta)
        stock = sd.get_flatness_smoother(freq, zeta, normalize_coeffs=False)
        assert ours[1] == pytest.approx(stock[1])
        assert ours[0] == pytest.approx(stock[0])


def test_shorter_window_costs_motor_acceleration(sim, env):
    sd = env["sd"]
    factors = [sim.stretch_motor_accel_factor(sd, a) for a in (0.70, 0.55, 0.45, 0.35)]
    assert factors[0] == pytest.approx(1.17, abs=0.02)
    assert all(b > a for a, b in zip(factors, factors[1:]))
    # The kernel always integrates to the bell alone: the pre-lead terms add no net motion
    coeffs = sim.stretch_comp_coeffs(0.45, 0.05)
    area = sum(c * (0.5 ** (n + 1) - (-0.5) ** (n + 1)) / (n + 1)
               for n, c in enumerate(reversed(coeffs)))
    assert area == pytest.approx(1.0)


def test_ring_limit_is_optional(sim):
    case = {"nonfinite": False, "lost_sync": False, "shutdown": False,
            "corner_um": 40.0, "ring_um": 70.0}
    assert sim.machine_case_failure(case, 100.0) is None
    assert sim.machine_case_failure(case, 100.0, ring_limit_um=80.0) is None
    assert sim.machine_case_failure(case, 100.0, ring_limit_um=50.0) == "ring"
    assert sim.machine_case_failure(case, 30.0, ring_limit_um=50.0) == "corner error"

    def run_case(axis, accel, f_scale):
        return dict(case, corner_um=accel / 1000.0, ring_um=accel / 500.0)
    grid = (10000.0, 20000.0, 40000.0, 80000.0)
    usable, failure = sim.find_usable_accel(run_case, 100.0, 0.0, grid=grid)
    assert usable == 80000.0 and failure is None
    usable, failure = sim.find_usable_accel(run_case, 100.0, 0.0, grid=grid, ring_limit_um=50.0)
    assert 20000.0 <= usable <= 25000.0 and failure["reason"] == "ring"


def test_kernel_override_matches_the_named_smoother(sim, env):
    sd = env["sd"]
    mach = _machine(sim)
    named = sim.run_machine_case(env["lib"], sd, env["bq"], env["ts"], mach, "y", "foc", True,
                                 "smooth_flatness", 40000.0)
    override = _case(sim, env, mach, "foc", True, 40000.0,
                     kernel=sim.stretch_comp_kernel(sd, sd.FLATNESS_WINDOW_ALPHA))
    for key in ("corner_um", "ring_um", "follow_um", "peak_cur_ma"):
        assert override[key] == pytest.approx(named[key], rel=1e-6, abs=1e-6)


@pytest.mark.parametrize("drive_mode", ["awd", "2wd"])
def test_exact_feedforward_makes_the_motor_follow_its_command(sim, env, drive_mode):
    mach = _machine(sim, drive_mode)
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    firmware = _case(sim, env, mach, "foc", True, 40000.0, kernel=kernel)
    exact = _case(sim, env, mach, "foc", "exact", 40000.0, kernel=kernel)
    for case in (firmware, exact):
        assert all(math.isfinite(case[k]) for k in ("corner_um", "ring_um", "follow_um"))
        assert not case["shutdown"] and not case["nonfinite"]
    assert exact["follow_um"] < 0.5 * firmware["follow_um"]
    # Torque limit and feedforward clamp still share the burst current
    limit_ma, clamp_ma = sim.machine_current_limits(mach, "exact")
    assert clamp_ma > 0.0 and exact["peak_cur_ma"] <= limit_ma + clamp_ma + 1.0


def test_exact_feedforward_does_not_leak_into_later_runs(sim, env):
    mach = _machine(sim, "2wd")
    before = _case(sim, env, mach, "foc", True, 30000.0)
    _case(sim, env, mach, "foc", "exact", 30000.0)
    after = _case(sim, env, mach, "foc", True, 30000.0)
    stepper = _case(sim, env, mach, "stepper", False, 30000.0)
    stepper_exact = _case(sim, env, mach, "stepper", "exact", 30000.0)
    for key in ("corner_um", "ring_um", "follow_um", "peak_cur_ma"):
        assert after[key] == before[key]
        # The exact feedforward is a FOC feature: an open-loop stepper ignores the request
        assert stepper_exact[key] == stepper[key]


def test_single_motor_loop_has_no_pulley_runout(sim, env):
    # With a stiff, well-fed drive and no acceleration to speak of, a single-motor loop
    # has no fixed position error at the turnaround
    mach = _machine(sim, "2wd")
    slow = _case(sim, env, mach, "foc", "exact", 2000.0, speed=40.0)
    assert slow["corner_um"] < 5.0


def test_stretch_suite_runs(sim, env):
    machines = [_machine(sim, "2wd"), _machine(sim, "awd")]
    windows, errors = (0.70, 0.45), (0.0, 0.05)
    rows = sim.run_suite_stretch(
        env["lib"], env["sd"], env["bq"], env["ts"], machines, windows=windows,
        freq_errors=errors, grid=(10000.0, 30000.0, 60000.0), verbose=False)
    assert len(rows) == len(machines) * len(sim.STRETCH_DRIVES) * (1 + len(windows)) * len(errors)
    assert {r["kernel"] for r in rows if r["window"] is None} == {sim.STRETCH_REFERENCE}
    for r in rows:
        assert 0.0 <= r["usable_accel"] <= 60000.0
        assert (r["failure"] is None) == (r["usable_accel"] == 60000.0)


# ----------------------------------------------------------------------
# --feedforward suite
# ----------------------------------------------------------------------

FIRMWARE_LIKE = {"div": 25, "lookahead": False, "two_mass": False, "quantize": True,
                 "lpf_hz": 150.0}


@pytest.mark.parametrize("drive_mode", ["awd", "2wd"])
def test_simulator_feedforward_block_reproduces_the_firmware_step(sim, env, drive_mode):
    # Same tick, same past-target differences, same one-mass model and filter as the
    # firmware feedforward step: the two must land close together
    mach = _machine(sim, drive_mode)
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    firmware = _case(sim, env, mach, "foc", True, 40000.0, kernel=kernel)
    block = _case(sim, env, mach, "foc", FIRMWARE_LIKE, 40000.0, kernel=kernel)
    assert block["follow_um"] == pytest.approx(firmware["follow_um"], rel=0.15)
    assert block["corner_um"] == pytest.approx(firmware["corner_um"], rel=0.15, abs=10.0)


def test_one_tick_of_lookahead_removes_most_of_the_follow_error(sim, env):
    mach = _machine(sim, "2wd")
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    past = _case(sim, env, mach, "foc", dict(FIRMWARE_LIKE, lpf_hz=0.0), 40000.0, kernel=kernel)
    ahead = _case(sim, env, mach, "foc", dict(FIRMWARE_LIKE, lpf_hz=0.0, lookahead=True),
                  40000.0, kernel=kernel)
    both = _case(sim, env, mach, "foc",
                 dict(FIRMWARE_LIKE, lpf_hz=0.0, lookahead=True, two_mass=True),
                 40000.0, kernel=kernel)
    exact = _case(sim, env, mach, "foc", "exact", 40000.0, kernel=kernel)
    assert ahead["follow_um"] < 0.4 * past["follow_um"]
    assert both["follow_um"] <= ahead["follow_um"]
    assert exact["follow_um"] <= both["follow_um"] + 1.0


def test_feedforward_settings_default_to_the_exact_block(sim, env):
    mach = _machine(sim)
    exact = _case(sim, env, mach, "foc", "exact", 30000.0)
    same = _case(sim, env, mach, "foc", {}, 30000.0)
    spelled = _case(sim, env, mach, "foc", dict(sim.FF_EXACT), 30000.0)
    for key in ("corner_um", "ring_um", "follow_um", "peak_cur_ma"):
        assert same[key] == exact[key] and spelled[key] == exact[key]


def test_feedforward_suite_runs(sim, env):
    machines = [_machine(sim, "2wd")]
    variants = (sim.FF_STUDY_VARIANTS[0], sim.FF_STUDY_VARIANTS[3], sim.FF_STUDY_VARIANTS[-1])
    rows = sim.run_suite_feedforward(
        env["lib"], env["sd"], env["bq"], env["ts"], machines, variants=variants,
        windows=(0.45,), freq_errors=(0.05,), grid=(10000.0, 30000.0, 60000.0), verbose=False)
    assert len(rows) == len(variants) * 2
    assert {r["feedforward"] for r in rows} == {v[0] for v in variants}
    for r in rows:
        assert 0.0 <= r["usable_accel"] <= 60000.0 and math.isfinite(r["follow_um"])
    follow = {r["feedforward"]: r["follow_um"] for r in rows}
    assert follow[variants[1][0]] < follow[variants[0][0]]


# ----------------------------------------------------------------------
# Host-computed table through the real firmware queue (src/tmc4671_sync.c)
# ----------------------------------------------------------------------

LOOKAHEAD_BLOCK = {"div": 25, "lookahead": True, "two_mass": True, "quantize": True}


@pytest.mark.parametrize("drive_mode", ["awd", "2wd"])
def test_firmware_table_matches_the_lookahead_block(sim, env, drive_mode):
    mach = _machine(sim, drive_mode)
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    firmware = _case(sim, env, mach, "foc", True, 40000.0, kernel=kernel)
    block = _case(sim, env, mach, "foc", LOOKAHEAD_BLOCK, 40000.0, kernel=kernel)
    table = _case(sim, env, mach, "foc", sim.FF_TABLE, 40000.0, kernel=kernel)
    # The firmware played a value on nearly every tick of the 0.9 s run, refused nothing
    # and never ran dry while the offsets were live (the clock wraps during the run)
    assert table["table_polarity"] == 1 and not table["table_fault"]
    assert table["table_applied"] > 800
    assert table["table_rejected"] == 0 and table["table_underruns"] == 0
    assert not table["shutdown"] and not table["nonfinite"]
    assert table["follow_um"] == pytest.approx(block["follow_um"], rel=0.25, abs=5.0)
    assert table["corner_um"] == pytest.approx(block["corner_um"], rel=0.25, abs=10.0)
    if drive_mode == "2wd":
        assert table["follow_um"] < 0.4 * firmware["follow_um"]
    # Runs without the table report no table activity
    assert block["table_applied"] == 0 and firmware["table_applied"] == 0


def test_firmware_table_does_not_depend_on_the_entry_phase_or_spacing(sim, env):
    mach = _machine(sim, "2wd")
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    base = _case(sim, env, mach, "foc", sim.FF_TABLE, 40000.0, kernel=kernel)
    for phase in (0, 12, 24):
        shifted = _case(sim, env, mach, "foc", {"table": True, "table_phase": phase},
                        40000.0, kernel=kernel)
        assert shifted["table_rejected"] == 0 and shifted["table_underruns"] == 0
        assert shifted["follow_um"] == pytest.approx(base["follow_um"], rel=0.15, abs=3.0)
    # Entries every second tick still interpolate to nearly the same thing
    sparse = _case(sim, env, mach, "foc", {"table": True, "table_entry_ticks": 2},
                   40000.0, kernel=kernel)
    assert sparse["table_underruns"] == 0
    assert sparse["follow_um"] < 2.0 * base["follow_um"] + 5.0


@pytest.mark.parametrize("drive_mode", ["awd", "2wd"])
@pytest.mark.parametrize("invert", [False, True])
def test_firmware_table_learns_the_host_sign_from_the_motion(sim, env, drive_mode, invert):
    mach = _machine(sim, drive_mode)
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    told = _case(sim, env, mach, "foc", sim.FF_TABLE, 40000.0, kernel=kernel)
    learned = _case(sim, env, mach, "foc",
                    {"table": True, "table_invert": invert, "table_polarity": "auto"},
                    40000.0, kernel=kernel)
    assert learned["table_polarity"] == (-1 if invert else 1) and not learned["table_fault"]
    assert learned["table_rejected"] == 0 and learned["table_underruns"] == 0
    # Nothing is played until the polarity is known: the stationary lead-in and the
    # first few ticks of the first acceleration, so the first move follows worse
    assert 400 < learned["table_applied"] < told["table_applied"]
    assert learned["follow_um"] > told["follow_um"]
    # By the corner the table is in use and the result is the same
    assert learned["corner_um"] == pytest.approx(told["corner_um"], rel=0.05, abs=3.0)
    assert learned["ring_um"] == pytest.approx(told["ring_um"], rel=0.05, abs=3.0)


def test_firmware_table_with_the_wrong_fixed_polarity_trips_the_guard(sim, env):
    mach = _machine(sim, "2wd")
    kernel = sim.stretch_comp_kernel(env["sd"], 0.45)
    wrong = _case(sim, env, mach, "foc",
                  {"table": True, "table_invert": True, "table_polarity": "same"},
                  40000.0, kernel=kernel)
    assert wrong["table_fault"]
    # Eight ticks of inverted feedforward, then none: the run still completes
    assert not wrong["shutdown"] and not wrong["nonfinite"]
    assert wrong["table_applied"] < 400


def test_firmware_table_leaves_later_runs_alone(sim, env):
    mach = _machine(sim, "awd")
    before = _case(sim, env, mach, "foc", True, 30000.0)
    _case(sim, env, mach, "foc", sim.FF_TABLE, 30000.0)
    after = _case(sim, env, mach, "foc", True, 30000.0)
    for key in ("corner_um", "ring_um", "follow_um", "peak_cur_ma"):
        assert after[key] == before[key]
