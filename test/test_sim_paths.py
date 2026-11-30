"""Tests for the ``--paths`` suite of scripts/sim_awd_corexy.py.

The suite plans whole 2D paths the way the host does, passes them through a
kernel and one belt mode with an ideal motor, and compares the toolhead path
with the commanded one. These tests check the pieces (planner rules, sampling,
the belt response, the two-sided path distance) against cases with a known
answer, that a matched ``smooth_flatness`` leaves exactly its toolhead-side
bell, and that the suite completes and shows what it was written to show: fine
detail holds less acceleration than a plain corner.

PrintSim itself is not run here; a canned evaluation stands in for it.
"""

import importlib.util
import math
import pathlib

import pytest

np = pytest.importorskip("numpy")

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


def _evaluation():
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
        "kinematics": {"drive_mode": "awd", "xy_motor_count": 4,
                       "pulley_circumference_mm": 40.0},
    }


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("sim_awd_corexy_paths_test", SIM_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def sdp(sim):
    return sim._load_calibrator()[3]


FREQ, ZETA = 100.0, 0.05


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

def test_square_corner_is_taken_at_square_corner_velocity(sim):
    moves = sim.path_plan_moves([(0, 0), (30, 0), (30, 30)], 30000.0, 300.0)
    assert len(moves) == 2
    assert moves[0]["start_v"] == 0.0 and moves[1]["end_v"] == 0.0
    assert moves[0]["end_v"] == pytest.approx(sim.PATH_SCV, rel=1e-9)
    assert moves[1]["start_v"] == pytest.approx(sim.PATH_SCV, rel=1e-9)
    assert moves[0]["cruise_v"] == pytest.approx(300.0)


def test_reversal_stops_and_a_straight_line_does_not(sim):
    back = sim.path_plan_moves([(0, 0), (30, 0), (0, 0)], 30000.0, 300.0)
    assert back[0]["end_v"] == 0.0 and back[1]["start_v"] == 0.0
    straight = sim.path_plan_moves([(0, 0), (30, 0), (60, 0)], 30000.0, 300.0)
    assert straight[0]["end_v"] == pytest.approx(300.0)
    assert straight[1]["start_v"] == pytest.approx(300.0)


def test_short_move_is_held_to_the_minimum_cruise_ratio(sim):
    accel, dist = 30000.0, 1.0
    (move,) = sim.path_plan_moves([(0, 0), (dist, 0)], accel, 300.0)
    # Stop to stop: the host lets it reach the speed half the acceleration would
    assert move["cruise_v"] == pytest.approx(
        math.sqrt(dist * accel * (1.0 - sim.PATH_MIN_CRUISE_RATIO)), rel=1e-9)
    (free,) = sim.path_plan_moves([(0, 0), (dist, 0)], accel, 300.0, min_cruise_ratio=0.0)
    assert free["cruise_v"] == pytest.approx(math.sqrt(dist * accel), rel=1e-9)


def test_junction_speeds_are_consistent_along_a_path(sim):
    for name, pts in sim.path_features():
        moves = sim.path_plan_moves(pts, 40000.0, 300.0)
        for prev, mv in zip(moves[:-1], moves[1:]):
            assert prev["end_v"] == pytest.approx(mv["start_v"], abs=1e-9), name
        for mv in moves:
            assert mv["cruise_v"] <= 300.0 + 1e-9
            assert mv["cruise_v"] >= max(mv["start_v"], mv["end_v"]) - 1e-9
            # The accelerating and decelerating parts fit inside the move
            used = ((mv["cruise_v"] ** 2 - mv["start_v"] ** 2)
                    + (mv["cruise_v"] ** 2 - mv["end_v"] ** 2)) / (2.0 * 40000.0)
            assert used <= mv["dist"] + 1e-9, name


def test_sampled_path_takes_the_trapezoid_time_and_ends_at_the_end(sim):
    accel, speed, dist = 20000.0, 200.0, 40.0
    moves = sim.path_plan_moves([(0, 0), (dist, 0)], accel, speed)
    xy, total = sim.path_sample(np, moves, accel)
    assert total == pytest.approx(dist / speed + speed / accel, rel=1e-9)
    assert tuple(xy[0]) == (0.0, 0.0)
    assert xy[-1, 0] == pytest.approx(dist, abs=1e-9) and xy[-1, 1] == 0.0
    step = np.abs(np.diff(xy[:, 0]))
    assert step.max() <= speed * sim.PATH_DT * (1.0 + 1e-6)
    assert np.all(np.diff(xy[:, 0]) >= -1e-12)


# ---------------------------------------------------------------------------
# Belt response and kernels
# ---------------------------------------------------------------------------

def test_belt_response_has_unit_gain_and_the_right_delay(sim):
    belt = sim.path_belt_response(np, FREQ, ZETA)
    assert float(belt.sum()) == pytest.approx(1.0, abs=1e-6)
    # A ramp comes out later by 2 zeta / w once the transient has gone
    n = len(belt) + 4000
    t = sim.PATH_DT * np.arange(n)
    out = sim._path_convolve(np, t, belt)[:n]
    delay = 2.0 * ZETA / (2.0 * math.pi * FREQ)
    assert out[-1] == pytest.approx(t[-1] - delay, abs=1e-7)


def test_belt_response_rings_at_the_damped_frequency(sim):
    belt = sim.path_belt_response(np, FREQ, ZETA)
    n = 6000
    step = np.ones(n)
    step[0] = 0.0
    out = sim._path_convolve(np, step, belt)[:n]
    # The piecewise-linear input rises over the first sample: the analytic step
    # response half a sample later
    t = sim.PATH_DT * (np.arange(n) - 0.5)
    w = 2.0 * math.pi * FREQ
    wd = w * math.sqrt(1.0 - ZETA * ZETA)
    ref = 1.0 - np.exp(-ZETA * w * t) * (np.cos(wd * t) + ZETA * w / wd * np.sin(wd * t))
    assert np.abs(out[50:] - ref[50:]).max() < 2e-4


def test_kernel_samples_have_unit_area_and_keep_the_shape(sim, sdp):
    for smoother in (sdp.get_mzv_smoother(FREQ, ZETA), sdp.get_flatness_smoother(FREQ, ZETA)):
        kernel, step = sim.path_kernel(np, smoother)
        assert step == sim.PATH_DT
        assert float(kernel.sum()) == pytest.approx(1.0, abs=1e-12)
        assert len(kernel) % 2 == 1          # the middle sample is time zero
        assert (len(kernel) - 2) * step < smoother[1] <= len(kernel) * step
        # Sampling keeps the kernel's second moment (what sets corner rounding)
        u = step * (np.arange(len(kernel)) - (len(kernel) - 1) // 2)
        fine = np.linspace(-0.5 * smoother[1], 0.5 * smoother[1], 20001)
        w = np.zeros(len(fine))
        for c in smoother[0][::-1]:
            w = w * fine + c
        trapz = getattr(np, "trapezoid", None) or np.trapz
        w /= trapz(w, fine)
        exact = trapz(w * fine * fine, fine) - trapz(w * fine, fine) ** 2
        sampled = float(np.sum(kernel * u * u) - np.sum(kernel * u) ** 2)
        assert sampled == pytest.approx(exact + step * step / 12.0, abs=2e-10)


def test_matched_smooth_flatness_leaves_its_toolhead_side_bell(sim, sdp):
    """Kernel through the belt it was built for = the bell alone, with no belt."""
    pts = dict(sim.path_features())["zigzag 1 mm pitch"]
    accel = 40000.0
    xy, _ = sim.path_sample(np, sim.path_plan_moves(pts, accel, 300.0), accel)
    for window in (0.70, 0.55):
        full, _ = sim.path_kernel(np, sdp.get_flatness_smoother(FREQ, ZETA, window_alpha=window))
        bell, _ = sim.path_kernel(np, sdp.get_flatness_bell_smoother(FREQ, window_alpha=window))
        toolhead = sim.path_toolhead(np, xy, full, sim.path_belt_response(np, FREQ, ZETA))
        half = (len(bell) - 1) // 2
        expect = np.empty_like(xy)
        for axis in range(2):
            x0 = xy[0, axis]
            sig = np.concatenate([xy[:, axis] - x0, np.full(len(bell), xy[-1, axis] - x0)])
            expect[:, axis] = np.convolve(sig, bell)[half:half + len(xy)] + x0
        # Within a micron: what is left is the 40 us sampling of the kernel
        assert np.abs(toolhead - expect).max() < 1e-3
        # A belt 5% off does not: the stretch term no longer matches
        off = sim.path_toolhead(np, xy, full, sim.path_belt_response(np, FREQ * 1.05, ZETA))
        assert np.abs(off - expect).max() > 5e-3


# ---------------------------------------------------------------------------
# Path distance
# ---------------------------------------------------------------------------

def test_distance_separates_straying_from_missing(sim):
    corner = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    x = np.linspace(0.0, 10.0, 2001)
    first_leg = np.column_stack([x, np.zeros_like(x)])
    stray, missed = sim.path_distance(np, first_leg, corner)
    assert stray == pytest.approx(0.0, abs=1e-12)
    assert missed == pytest.approx(10.0, abs=sim.PATH_IDEAL_STEP_MM)
    shifted = np.vstack([np.column_stack([x, np.full_like(x, 0.05)]),
                         np.column_stack([np.full_like(x, 10.0), x])])
    stray, missed = sim.path_distance(np, shifted, corner)
    assert stray == pytest.approx(0.05, abs=1e-9)
    assert missed == pytest.approx(0.05, abs=5e-3)


def test_a_cut_corner_is_missed_by_its_diagonal(sim):
    corner = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0)]
    cut = 0.1
    xs = np.linspace(0.0, 10.0 - cut, 1000)
    ys = np.linspace(cut, 10.0, 1000)
    diag = np.linspace(0.0, 1.0, 200)
    toolhead = np.vstack([
        np.column_stack([xs, np.zeros_like(xs)]),
        np.column_stack([10.0 - cut + cut * diag, cut * diag]),
        np.column_stack([np.full_like(ys, 10.0), ys])])
    stray, missed = sim.path_distance(np, toolhead, corner)
    assert stray == pytest.approx(cut / 2.0, abs=2e-3)
    assert missed == pytest.approx(cut / math.sqrt(2.0), abs=2e-3)


# ---------------------------------------------------------------------------
# Path error and the suite
# ---------------------------------------------------------------------------

def test_path_error_grows_with_acceleration_and_frequency_error(sim, sdp):
    pts = dict(sim.path_features())[sim.PATH_CORNER]
    mzv = sdp.get_mzv_smoother(FREQ, ZETA)
    low, t_low = sim.path_error(np, pts, mzv, FREQ, ZETA, 15000.0, 300.0)
    high, t_high = sim.path_error(np, pts, mzv, FREQ, ZETA, 45000.0, 300.0)
    assert 0.0 < low < high
    assert t_high < t_low
    spread, _ = sim.path_error(np, pts, mzv, FREQ, ZETA, 45000.0, 300.0,
                               shifts=(-0.123, 0.0, 0.123))
    assert spread > high


def test_anchor_holds_its_own_acceleration(sim, sdp):
    mzv = sdp.get_mzv_smoother(FREQ, ZETA)
    shifts = (-0.123, 0.0, 0.123)
    for name in (sim.PATH_CORNER, "staircase 0.5 mm"):
        pts = dict(sim.path_features())[name]
        anchor, _ = sim.path_error(np, pts, mzv, FREQ, ZETA, 30000.0, 300.0, shifts)
        held = sim.path_holds(np, pts, mzv, anchor, 30000.0, FREQ, ZETA, 300.0, shifts)
        assert 1.0 <= held < 1.5, name


def test_suite_shows_fine_detail_holding_less_than_a_corner(sim, capsys):
    mach = sim.machine_from_printsim("test", SPEC, _evaluation())
    keep = (sim.PATH_CORNER, "staircase 0.5 mm", "notch 1 mm in a wall")
    features = [(n, p) for n, p in sim.path_features() if n in keep]
    factors = tuple(0.5 + 0.25 * i for i in range(13))
    rows = sim.run_suite_paths([mach], axes=("y",), spreads=(None, 0.03), features=features,
                               factors=factors, verbose=True)
    out = capsys.readouterr().out
    assert "FINE DETAIL" in out and "Not hardware-verified" in out
    assert len(rows) == 2
    unmapped, mapped = rows
    assert unmapped["spread"] is None and mapped["spread"] == 0.03
    for row in rows:
        assert set(row["holds"]) == set(keep)
        assert row["detail_path"] != sim.PATH_CORNER
        assert row["detail_gain"] == min(v for k, v in row["holds"].items()
                                         if k != sim.PATH_CORNER)
        # Fine detail never holds more than the plain corner does
        assert row["detail_gain"] <= row["corner_gain"]
    # A map is what buys acceleration on fine detail too
    assert mapped["detail_gain"] > unmapped["detail_gain"]
    assert mapped["detail_gain"] >= 1.5
    # Without one the recommended window does not beat the anchor on fine detail
    assert unmapped["detail_gain"] <= 1.25
    # and the calibrator's corner-based figure is above what fine detail holds
    assert mapped["predicted_gain"] > mapped["detail_gain"]


def test_features_are_fixed(sim):
    feats = sim.path_features()
    assert [n for n, _ in feats][0] == sim.PATH_CORNER
    assert len({n for n, _ in feats}) == len(feats) == 8
    walk = dict(feats)["random short segments"]
    # The pseudo-random walk comes from a fixed generator, so it never changes
    assert len(walk) == 43
    lengths = [math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(walk[1:-2], walk[2:-1])]
    assert 0.3 <= min(lengths) and max(lengths) <= 2.0
    assert walk == dict(sim.path_features())["random short segments"]
