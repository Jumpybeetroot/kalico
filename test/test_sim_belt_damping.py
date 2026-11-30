"""Sanity tests for the ``--damping`` suite of scripts/sim_awd_corexy.py.

These check the measurement helpers and that the damping blocks are inert when
switched off. They do not assert that any damping method works: the suite's
tables are the result, whatever they show.
"""

import ctypes
import importlib.util
import math
import pathlib
import tempfile

import pytest

REPO_ROOT = pathlib.Path(__file__).parents[1]
SIM_PATH = REPO_ROOT / "scripts" / "sim_awd_corexy.py"


@pytest.fixture(scope="module")
def sim():
    spec = importlib.util.spec_from_file_location("sim_awd_corexy_damping_test", SIM_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def env(sim):
    """Compiled simulator library plus the Kalico modules and hardware specs."""
    hw = sim.load_printdb_hardware_specs()
    sd, bq, ts = sim._load_kalico_modules()
    with tempfile.TemporaryDirectory() as tmp:
        lib = sim._compile_sim_library(pathlib.Path(tmp))
        yield {"lib": lib, "hw": hw, "sd": sd, "bq": bq, "ts": ts,
               "stages": sim.damping_stages(sd, bq, ts, 40.0, hw)}


def _plain_run(sim, env, stage, accel=60000.0, f_plant=120.0):
    """The untouched run_sim_1d call, exactly as run_suite_1d makes it."""
    (coeffs, t_sm), en, eq_p, hg, zoh, ff_p, bq_c = stage
    hw = env["hw"]
    arr = (ctypes.c_double * len(coeffs))(*coeffs)
    res = sim.SimResult1D()
    env["lib"].run_sim_1d(
        len(coeffs), arr, t_sm, en,
        eq_p[0], eq_p[1], eq_p[2], hg[0], hg[1], hg[2], zoh,
        ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
        bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
        40.0, 300.0, accel, f_plant, 0.05, 0.12, 0.05, 0, 0, 0,
        hw["phase_resistance_ohm"], hw["phase_inductance_h"],
        hw["n_pole_pairs"], hw["kt_nm_per_a"], hw["rotor_inertia_kg_m2"],
        ctypes.byref(res),
    )
    return res


def test_ring_fit_recovers_known_decaying_sinusoid(sim, env):
    dt = 2e-4
    freq, zeta, amp = 104.0, 0.07, 5.0
    w = 2.0 * math.pi * freq
    sigma = zeta * w / math.sqrt(1.0 - zeta * zeta)
    samples = [
        amp * math.exp(-sigma * i * dt) * math.cos(w * i * dt + 0.6)
        + 12.0 - 30.0 * i * dt + 8.0 * math.exp(-150.0 * i * dt)
        for i in range(900)
    ]
    fit = sim.fit_ringdown(env["lib"], samples, dt, 60.0, 160.0)
    assert fit is not None
    assert fit["freq_hz"] == pytest.approx(freq, abs=0.3)
    assert fit["zeta"] == pytest.approx(zeta, abs=0.005)
    assert fit["amp"] == pytest.approx(amp, rel=0.05)
    assert fit["r2"] > 0.999


def test_ring_fit_declines_a_flat_trace(sim, env):
    samples = [3.0 + 0.01 * math.sin(0.3 * i) for i in range(400)]
    assert sim.fit_ringdown(env["lib"], samples, 2e-4) is None


def test_mode_band_amplitude_keeps_the_mode_and_drops_drift(sim):
    dt, freq = 2e-4, 100.0
    n = 600
    sine = [4.0 * math.sin(2.0 * math.pi * freq * i * dt) for i in range(n)]
    drift = [50.0 + 200.0 * i * dt for i in range(n)]
    both = [a + b for a, b in zip(sine, drift)]
    assert sim.mode_band_amplitude(sine, 0, n, dt, freq) == pytest.approx(4.0, rel=0.03)
    assert sim.mode_band_amplitude(both, 0, n, dt, freq) == pytest.approx(4.0, rel=0.03)
    assert sim.mode_band_amplitude(drift, 0, n, dt, freq) < 0.01


@pytest.mark.parametrize("div", [25, 12, 6])
def test_observer_error_dynamics_decay(sim, env, div):
    norm = sim.damping_norm(env["hw"], 40.0)
    m_head = sim.DAMP_M_HEAD_KG
    k = norm["k_nom"]
    c = 2.0 * 0.05 * math.sqrt(k * m_head)
    tick = div / sim.DAMP_PWM_HZ
    ad, bd, ld = sim.design_belt_observer(
        norm["m_rot_total"], m_head, k, c, 0.3, tick, (1.0 / tick) / 16.0)
    assert all(math.isfinite(v) for v in ad + bd + ld)
    # e[k+1] = (Ad - L*C) e[k] with C = [1 0 0 0]; start from a 100 um load-position error
    err = [0.0, 0.0, 1e-4, 0.0]
    for _ in range(int(0.1 / tick)):
        err = [sum(ad[4 * r + j] * err[j] for j in range(4)) - ld[r] * err[0] for r in range(4)]
    assert abs(err[0]) + abs(err[2]) < 1e-9


def test_recording_only_and_zero_gain_reproduce_the_plain_run(sim, env):
    stage = env["stages"]["ff_zvd"]
    plain = _plain_run(sim, env, stage)
    recorded = sim.run_damping_case(env["lib"], stage, 60000.0, 120.0, env["hw"], tap=False)
    zero = sim.run_damping_case(
        env["lib"], stage, 60000.0, 120.0, env["hw"],
        damp=sim.make_damp_config(env["hw"], outer_div=6, gain=0.0, force_gain=0.0))
    for r in (recorded, zero):
        assert r["corner_um"] == plain.corner_rounding_um
        assert r["ring_um"] == plain.post_corner_ring_um
        assert r["follow_um"] == plain.peak_follow_err_um
        assert r["peak_inj_ma"] == 0.0
        assert not r["unstable"]


def test_damping_state_does_not_leak_into_later_plain_runs(sim, env):
    stage = env["stages"]["ff_mzv"]
    before = _plain_run(sim, env, stage)
    injected = sim.run_damping_case(
        env["lib"], stage, 60000.0, 120.0, env["hw"],
        damp=sim.make_damp_config(env["hw"], outer_div=6, force_gain=1.0, use_ref=True))
    assert injected["peak_inj_ma"] > 0.0
    after = _plain_run(sim, env, stage)
    assert after.corner_rounding_um == before.corner_rounding_um
    assert after.post_corner_ring_um == before.post_corner_ring_um
    assert after.rms_fight_ma == before.rms_fight_ma


def test_tap_identifies_a_belt_mode_in_the_search_band(sim, env):
    r = sim.run_damping_case(env["lib"], env["stages"]["ff_zvd"], 60000.0, 120.0, env["hw"])
    f_lo, f_hi = sim.belt_mode_band(120.0)
    assert f_lo < r["mode_hz"] < f_hi
    assert 0.01 < r["mode_zeta"] < 0.5
    assert r["tap_tail_um"] > 0.3
    assert r["tap_index"] < len(r["trace"])


def test_damping_suite_runs_to_completion(sim, env):
    results = sim.run_suite_damping(
        env["lib"], env["sd"], env["bq"], env["ts"], 40.0, hw_specs=env["hw"],
        accels=(60000.0,), verbose=False)
    assert set(results) == {"A", "B_gain", "B_model", "B_sens", "B_variants", "C"}
    assert len(results["A"]) == 15
    assert len(results["B_gain"]) == 18
    assert len(results["B_variants"]) == 15
    assert len(results["C"]) == 30
    numeric = ("corner_um", "ring_um", "belt_ring_um", "late_um", "peak_inj_ma", "peak_cmd_ma")
    for rows in results.values():
        for r in rows:
            assert all(math.isfinite(r[key]) for key in numeric)
    # Every zero-gain row of the gain sweep is the same machine as the plain feedforward stage
    base = next(r for r in results["A"] if r["stage"] == "ff_zvd" and r["pos"] == "centre")
    for r in results["B_gain"]:
        if r["gain"] == 0.0:
            assert r["corner_um"] == base["corner_um"]
            assert r["ring_um"] == base["ring_um"]
            assert r["mode_zeta"] == pytest.approx(base["mode_zeta"], abs=1e-9)
