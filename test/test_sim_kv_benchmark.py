"""Tests for Workstream 4C Kelvin-Voigt position-side stretch inverse benchmark."""

import pathlib
import sys
import numpy as np
import pytest

REPO = pathlib.Path(__file__).parents[1]
sys.path.insert(0, str(REPO / "scripts"))

from klippy.extras import shaper_defs as sd
import sim_awd_corexy as sim


def _make_sextic_bell(freq, alpha):
    s = 35.0 / 16.0
    return sd.init_smoother(
        [-64.0 * s, 0.0, 48.0 * s, 0.0, -12.0 * s, 0.0, 1.0 * s],
        alpha / freq,
        True,
    )


@pytest.mark.parametrize("zeta", [0.05, 0.08, 0.18])
def test_kv_position_inverse_exact_plant_cancellation(zeta):
    """Exact identity: G_KV^-1(D) w_0 convolved with G_KV matches w_0 on a step to < 0.05%."""
    freq = 100.0
    bell = _make_sextic_bell(freq, 0.70)
    w0, _ = sim.path_kernel(np, bell)
    kv_k, kv_z, kv_l1 = sim.path_kv_position_kernel(np, bell, freq, zeta)
    plant = sim.path_kv_mode_response(np, freq, zeta)

    assert np.sum(kv_k) == pytest.approx(1.0, abs=1e-9)
    assert np.sum(plant) == pytest.approx(1.0, abs=1e-3)
    assert kv_l1 >= 1.0

    step = np.concatenate([np.zeros(200), np.ones(1400)])
    mot = np.convolve(step, kv_k)[kv_z:kv_z + len(step)]
    th_kv = sim._path_convolve(np, mot, plant)[:len(step)]
    z0 = (len(w0) - 1) // 2
    th_ref = np.convolve(step, w0)[z0:z0 + len(step)]
    err = float(np.max(np.abs(th_kv[50:1100] - th_ref[50:1100])))
    assert err < 5e-4, f"KV inverse cancellation error {err:.6f} too high at zeta={zeta}"


def test_kv_bench_verifies_nogo_at_typical_and_high_damping():
    """Reproduce Workstream 4C No-Go: zero gain at zeta=0.05 and single-mode regression at zeta=0.18."""
    feats = [f for f in sim.path_features() if f[0] in (sim.PATH_CORNER, "staircase 0.5 mm")]
    rows = sim.run_suite_kv_bench(
        sd,
        freq=100.0,
        speed=300.0,
        anchor_accel=25000.0,
        bed_spread=0.05,
        zetas=(0.05, 0.18),
        windows=(0.70,),
        second_share=0.0,
        features=feats,
        stride=4,
        verbose=False,
    )
    by_key = {(r["zeta"], r["scenario"], r["label"]): r for r in rows}

    # At typical belt damping (zeta=0.05): kv_pos offers no usable-accel gain over static_sf
    for sc in ("GD_1mode", "KV_1mode", "MIX_1mode"):
        sf = by_key[(0.05, sc, "static_sf(0.70)")]
        kv = by_key[(0.05, sc, "kv_pos(0.70)")]
        assert kv["usable"] <= sf["usable"] + 1e-6

    # At high damping (zeta=0.18): kv_pos has lower L1 but regresses single-mode usable accel
    for sc in ("GD_1mode", "KV_1mode"):
        sf = by_key[(0.18, sc, "static_sf(0.70)")]
        kv = by_key[(0.18, sc, "kv_pos(0.70)")]
        assert kv["l1"] < sf["l1"]
        assert kv["usable"] <= sf["usable"]
