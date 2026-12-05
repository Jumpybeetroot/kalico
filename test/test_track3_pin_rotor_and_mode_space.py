"""Verification tests for Track 3A (pin_rotor_ff) and Track 3B (CoreXY mode-space decoupling).

Covers:
1. Compiled C `kin_shaper.c` `input_shaper_set_cross_map` (exact CoreXY saddle
   decoupling, zero overhead when unset, bed-center identity, scheduled C^2
   crossfade compatibility, validation guards).
2. `belt_frequency_map.py` `calc_corexy_branch_asymmetry`, `BeltFrequencyGrid`,
   and `BeltFrequencyMap` config/status parsing.
3. `tmc4671_ff_table.py` `recoil_gain` (Track 3A host_table A/B knob) and
   `CoreXYModeSpaceCoupling` (Track 3B coupled 2x2 `PlannedLoad` & decoupled
   `kelvin_voigt` stretch).
4. Host-compiled C-ISR (`src/tmc4671_sync.c` with `-std=gnu99 -Wall -Wextra -Werror`
   and `CONFIG_MACH_STM32H7=1`) for `tmc4671_sync_config_recoil` (zero-extra-SPI
   in-ISR 2-mass planned recoil oscillator: step response, zero idle buzz, clamp
   enforcement, field-weakening packing, mode-gate / pause / stop resets).
5. `tmc4671_sync.py` `calc_recoil_params`, burst-current headroom safety,
   `SYNC_TUNE` / `SYNC_START` wiring, and `host_table` `mode_space_ff` +
   `ff_table_recoil_gain` integration.
"""

import ctypes
import importlib.util
import math
import pathlib
import subprocess
import sys
import tempfile

import pytest

REPO = pathlib.Path(__file__).parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))
if str(REPO / "klippy") not in sys.path:
    sys.path.insert(0, str(REPO / "klippy"))


def _load_by_path(name, rel_path):
    spec = importlib.util.spec_from_file_location(name, REPO / rel_path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


bfm = _load_by_path("bfm_track3_test", "klippy/extras/belt_frequency_map.py")
fft = _load_by_path("fft_track3_test", "klippy/extras/tmc4671_ff_table.py")
tmc_sync = _load_by_path("tmc_sync_track3_test", "klippy/extras/tmc4671_sync.py")
sd = _load_by_path("sd_track3_test", "klippy/extras/shaper_defs.py")


# ---------------------------------------------------------------------------
# 1. Compiled C `kin_shaper.c` tests (Track 3B: input_shaper_set_cross_map)
# ---------------------------------------------------------------------------

def _arr(vals):
    return (ctypes.c_double * len(vals))(*vals)


@pytest.fixture(scope="module")
def chelper_lib():
    src = REPO / "klippy" / "chelper"
    c_files = [
        "trapq.c", "itersolve.c", "integrate.c", "kin_shaper.c",
        "kin_corexy.c", "kin_cartesian.c",
    ]
    stubs_c = (
        "#include <stdint.h>\n"
        "struct stepcompress;\n"
        "int stepcompress_append(struct stepcompress *sc, int sdir, double pt, double st) "
        "{ (void)sc; (void)sdir; (void)pt; (void)st; return 0; }\n"
        "int stepcompress_commit(struct stepcompress *sc) { (void)sc; return 0; }\n"
        "int stepcompress_get_step_dir(struct stepcompress *sc) { (void)sc; return 0; }\n"
    )
    with tempfile.TemporaryDirectory(prefix="kalico_track3_chelper_") as td:
        stub_path = pathlib.Path(td) / "stubs.c"
        stub_path.write_text(stubs_c)
        so = pathlib.Path(td) / "libchelper.so"
        cmd = [
            "cc", "-O2", "-shared", "-fPIC", "-Wall", "-Wextra", "-Werror",
            "-Wno-unknown-attributes", "-Wno-unused-parameter", "-Wno-sign-compare",
            f"-I{src}", "-o", str(so),
            *[str(src / f) for f in c_files], str(stub_path), "-lm",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"chelper compile failed:\n{res.stderr}"
        lib = ctypes.CDLL(str(so))
        vp = ctypes.c_void_p
        dbl = ctypes.c_double
        dp = ctypes.POINTER(dbl)
        ci = ctypes.c_int

        lib.trapq_alloc.restype = vp
        lib.trapq_free.argtypes = [vp]
        lib.trapq_append.argtypes = [vp, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl, dbl]
        lib.trapq_set_position.argtypes = [vp, dbl, dbl, dbl, dbl]
        lib.corexy_stepper_alloc.argtypes = [ctypes.c_char]
        lib.corexy_stepper_alloc.restype = vp
        lib.input_shaper_alloc.restype = vp
        lib.input_shaper_set_sk.argtypes = [vp, vp]
        lib.input_shaper_set_sk.restype = ci
        lib.input_shaper_set_smoother_params.argtypes = [vp, ctypes.c_char, ci, dp, dbl]
        lib.input_shaper_set_smoother_params.restype = ci
        lib.input_shaper_set_stretch_params.argtypes = [vp, ctypes.c_char, ci, dp, dbl]
        lib.input_shaper_set_stretch_params.restype = ci
        lib.input_shaper_set_stretch_map.argtypes = [vp, ci, ci, dp, dp, dp, dp]
        lib.input_shaper_set_stretch_map.restype = ci
        lib.input_shaper_set_cross_map.argtypes = [vp, ci, ci, dp, dp, dp]
        lib.input_shaper_set_cross_map.restype = ci
        lib.input_shaper_set_min_scan_window.argtypes = [vp, dbl, dbl]
        lib.input_shaper_schedule_smoother_params.argtypes = [vp, ctypes.c_char, dbl, dbl, ci, dp, dbl]
        lib.input_shaper_schedule_smoother_params.restype = ci
        lib.input_shaper_schedule_stretch_params.argtypes = [vp, ctypes.c_char, ci, dp, dbl]
        lib.input_shaper_schedule_stretch_params.restype = ci
        lib.itersolve_set_trapq.argtypes = [vp, vp, dbl]
        lib.itersolve_set_position.argtypes = [vp, dbl, dbl, dbl]
        lib.itersolve_sample_positions.argtypes = [vp, dbl, dbl, ctypes.c_int32, dp]
        lib.itersolve_sample_positions.restype = ctypes.c_int32
        yield lib


class _CoreXYRig:
    """Two CoreXY steppers ('+' = x+y, '-' = x-y) sharing one trapq move."""

    ACCEL = 25000.0
    SPEED = 300.0

    def __init__(self, lib, start_xy, direction, zeta=0.0):
        self.lib = lib
        self.zeta = zeta
        self.tq = lib.trapq_alloc()
        x0, y0 = start_xy
        dx, dy = direction
        lib.trapq_set_position(self.tq, 0.0, x0, y0, 0.0)
        ta = self.SPEED / self.ACCEL
        tc = 0.030
        dist = self.SPEED * (ta + tc)
        lib.trapq_append(
            self.tq, 1.0, ta, tc, ta,
            x0, y0, 0.0, dx, dy, 0.0,
            0.0, self.SPEED, self.ACCEL,
        )
        lib.trapq_append(
            self.tq, 1.0 + 2.0 * ta + tc, 0.0, 0.050, 0.0,
            x0 + dx * dist, y0 + dy * dist, 0.0, 0.0, 0.0, 0.0,
            0.0, 0.0, 0.0,
        )
        self.sks = {}
        self.orig = {}
        for kind in ("+", "-"):
            orig = lib.corexy_stepper_alloc(kind.encode())
            sk = lib.input_shaper_alloc()
            assert lib.input_shaper_set_sk(sk, orig) == 0
            lib.itersolve_set_trapq(sk, self.tq, 0.0)
            lib.itersolve_set_position(sk, x0, y0, 0.0)
            self.sks[kind] = sk
            self.orig[kind] = orig

    def set_flatness(self, fx, fy):
        for axis, freq in (("x", fx), ("y", fy)):
            c, t_sm = sd.get_flatness_smoother(
                freq, damping_ratio=self.zeta, normalize_coeffs=False)
            cs, ts = sd.get_flatness_stretch_kernel(
                freq, normalize_coeffs=False)
            for sk in self.sks.values():
                assert self.lib.input_shaper_set_smoother_params(
                    sk, axis.encode(), len(c), _arr(c), t_sm) == 0
                assert self.lib.input_shaper_set_stretch_params(
                    sk, axis.encode(), len(cs), _arr(cs), ts) == 0

    def set_maps(self, grid, ref_freqs):
        xs, ys = grid.get_points()
        gx = grid.stretch_gains("x", ref_freqs[0])
        gy = grid.stretch_gains("y", ref_freqs[1])
        cross = grid.cross_coupling_grid()
        for sk in self.sks.values():
            assert self.lib.input_shaper_set_stretch_map(
                sk, len(xs), len(ys), _arr(xs), _arr(ys), _arr(gx), _arr(gy)) == 0
            if cross is not None:
                assert self.lib.input_shaper_set_cross_map(
                    sk, len(xs), len(ys), _arr(xs), _arr(ys), _arr(cross)) == 0

    def sample_xy(self, n=260, t0=0.995, dt=0.00025):
        out = {}
        for kind, sk in self.sks.items():
            buf = (ctypes.c_double * n)()
            got = self.lib.itersolve_sample_positions(sk, t0, dt, n, buf)
            assert got == n
            out[kind] = list(buf)
        xs = [0.5 * (a + b) for a, b in zip(out["+"], out["-"])]
        ys = [0.5 * (a - b) for a, b in zip(out["+"], out["-"])]
        return xs, ys


def test_c_cross_map_pure_y_decoupling_and_bed_center_identity(chelper_lib):
    xs_pts = [0.0, 150.0, 300.0]
    ys_pts = [0.0, 150.0, 300.0]
    fx_ref, fy_ref = 125.0, 100.0
    # Non-uniform local frequency + CoreXY cross-coupling gain beta = 0.75
    grid_plain = bfm.BeltFrequencyGrid(xs_pts, ys_pts, [115.0] * 9, [92.0] * 9)
    grid_cross = bfm.BeltFrequencyGrid(
        xs_pts, ys_pts, [115.0] * 9, [92.0] * 9,
        corexy_cross_coupling_gain=0.75, belt_fixed_span_mm=31.0,
    )

    # 1. Pure-Y move at Corner FL (45, 45 mm): must inject exact sigma * u_y_local into X!
    rig_base = _CoreXYRig(chelper_lib, (45.0, 45.0), (0.0, 1.0), zeta=0.0)
    rig_base.set_flatness(fx_ref, fy_ref)
    rig_base.set_maps(grid_plain, (fx_ref, fy_ref))
    xb, yb = rig_base.sample_xy()

    rig_ms = _CoreXYRig(chelper_lib, (45.0, 45.0), (0.0, 1.0), zeta=0.0)
    rig_ms.set_flatness(fx_ref, fy_ref)
    rig_ms.set_maps(grid_cross, (fx_ref, fy_ref))
    xm, ym = rig_ms.sample_xy()

    # Midpoint of constant-accel ramp: 1.0 + 0.5 * (300/25000) = 1.006 s
    idx = int(round((1.006 - 0.995) / 0.00025))
    sigma_fl = grid_cross.get_cross_coupling(45.0, ym[idx])
    assert sigma_fl < -0.10  # negative at FL
    wy_local = 2.0 * math.pi * 92.0
    u_y_local = rig_ms.ACCEL / (wy_local ** 2)
    expected_dx = sigma_fl * u_y_local

    # Base has zero X motion; cross-coupled injects exact sigma * u_y_local
    assert xb[idx] == pytest.approx(45.0, abs=1e-9)
    assert xm[idx] - xb[idx] == pytest.approx(expected_dx, abs=2e-4)
    # Y trajectory is untouched on a pure-Y move (st_x == 0)
    assert ym[idx] == pytest.approx(yb[idx], abs=1e-9)
    # At rest and during constant-speed cruise, cross-coupling vanishes
    assert xm[0] == pytest.approx(45.0, abs=1e-9)
    assert xm[-1] == pytest.approx(45.0, abs=1e-9)

    # 2. Pure-Y move at Corner FR (255, 45 mm): opposite sign!
    rig_fr = _CoreXYRig(chelper_lib, (255.0, 45.0), (0.0, 1.0), zeta=0.0)
    rig_fr.set_flatness(fx_ref, fy_ref)
    rig_fr.set_maps(grid_cross, (fx_ref, fy_ref))
    xfr, yfr = rig_fr.sample_xy()
    assert xfr[idx] - 255.0 == pytest.approx(-expected_dx, abs=2e-4)

    # 3. Pure-Y move at bed center (150, 150 mm): sigma == 0 -> exact zero X shift!
    rig_c = _CoreXYRig(chelper_lib, (150.0, 150.0), (0.0, 1.0), zeta=0.0)
    rig_c.set_flatness(fx_ref, fy_ref)
    rig_c.set_maps(grid_cross, (fx_ref, fy_ref))
    xc, _ = rig_c.sample_xy()
    assert max(abs(x - 150.0) for x in xc) < 1e-12


def test_c_cross_map_validation_clearing_and_scheduled_crossfade(chelper_lib):
    rig = _CoreXYRig(chelper_lib, (45.0, 45.0), (0.0, 1.0), zeta=0.0)
    rig.set_flatness(125.0, 100.0)
    sk = rig.sks["+"]
    xs = _arr([0.0, 300.0])
    ys = _arr([0.0, 300.0])
    zeros = _arr([0.0] * 4)
    assert chelper_lib.input_shaper_set_stretch_map(sk, 2, 2, xs, ys, zeros, zeros) == 0

    # Reject out-of-range sigma, NaN, and mismatched grid size
    assert chelper_lib.input_shaper_set_cross_map(sk, 2, 2, xs, ys, _arr([0.96, 0.0, 0.0, 0.0])) == -1
    assert chelper_lib.input_shaper_set_cross_map(sk, 2, 2, xs, ys, _arr([float("nan"), 0.0, 0.0, 0.0])) == -1
    assert chelper_lib.input_shaper_set_cross_map(
        sk, 3, 2, _arr([0.0, 150.0, 300.0]), ys, _arr([0.0] * 6)
    ) == -1
    # Valid set and clear
    assert chelper_lib.input_shaper_set_cross_map(sk, 2, 2, xs, ys, _arr([-0.2, 0.2, 0.2, -0.2])) == 0
    assert chelper_lib.input_shaper_set_cross_map(sk, 0, 0, _arr([]), _arr([]), _arr([])) == 0

    # Scheduled C^2 crossfade keeps cross-coupling active smoothly across transition
    rig_s = _CoreXYRig(chelper_lib, (45.0, 45.0), (0.0, 1.0), zeta=0.0)
    rig_s.set_flatness(125.0, 100.0)
    grid = bfm.BeltFrequencyGrid(
        [0.0, 150.0, 300.0], [0.0, 150.0, 300.0], [125.0] * 9, [100.0] * 9,
        corexy_cross_coupling_gain=0.80,
    )
    rig_s.set_maps(grid, (125.0, 100.0))
    c2, t_sm2 = sd.get_flatness_smoother(100.0, damping_ratio=0.0, normalize_coeffs=False)
    cs2, ts2 = sd.get_flatness_stretch_kernel(100.0, normalize_coeffs=False)
    for sk_i in rig_s.sks.values():
        chelper_lib.input_shaper_set_min_scan_window(sk_i, 0.02, 0.02)
        assert chelper_lib.input_shaper_schedule_smoother_params(
            sk_i, b"y", 1.006, 0.004, len(c2), _arr(c2), t_sm2) == 0
        assert chelper_lib.input_shaper_schedule_stretch_params(
            sk_i, b"y", len(cs2), _arr(cs2), ts2) == 0
    xs_s, _ = rig_s.sample_xy()
    idx = int(round((1.006 - 0.995) / 0.00025))
    wy = 2.0 * math.pi * 100.0
    want = grid.get_cross_coupling(45.0, 45.0) * (rig_s.ACCEL / (wy ** 2))
    assert xs_s[idx] - 45.0 == pytest.approx(want, abs=5e-4)


# ---------------------------------------------------------------------------
# 2. BeltFrequencyMap & CoreXY branch asymmetry tests
# ---------------------------------------------------------------------------

def test_belt_frequency_map_cross_coupling_geometry_and_config():
    # Saddle symmetry across 300x300 mm bed
    s_center = bfm.calc_corexy_branch_asymmetry(150.0, 150.0, 0.0, 300.0, 0.0, 300.0)
    s_mid_x = bfm.calc_corexy_branch_asymmetry(150.0, 45.0, 0.0, 300.0, 0.0, 300.0)
    s_mid_y = bfm.calc_corexy_branch_asymmetry(45.0, 150.0, 0.0, 300.0, 0.0, 300.0)
    s_fl = bfm.calc_corexy_branch_asymmetry(45.0, 45.0, 0.0, 300.0, 0.0, 300.0)
    s_fr = bfm.calc_corexy_branch_asymmetry(255.0, 45.0, 0.0, 300.0, 0.0, 300.0)
    s_rr = bfm.calc_corexy_branch_asymmetry(255.0, 255.0, 0.0, 300.0, 0.0, 300.0)
    s_rl = bfm.calc_corexy_branch_asymmetry(45.0, 255.0, 0.0, 300.0, 0.0, 300.0)

    assert s_center == pytest.approx(0.0, abs=1e-12)
    assert s_mid_x == pytest.approx(0.0, abs=1e-12)
    assert s_mid_y == pytest.approx(0.0, abs=1e-12)
    assert s_fl == pytest.approx(-0.2520, abs=0.005)
    assert s_rr == pytest.approx(s_fl, abs=1e-12)
    assert s_fr == pytest.approx(-s_fl, abs=1e-12)
    assert s_rl == pytest.approx(-s_fl, abs=1e-12)
    # Parity with tmc4671_ff_table.py helper
    assert fft.calc_corexy_branch_asymmetry(45.0, 45.0, 0.0, 300.0, 0.0, 300.0) == pytest.approx(s_fl)

    # Default off
    g_off = bfm.BeltFrequencyGrid([0.0, 300.0], [0.0, 300.0], [120.0] * 4, [100.0] * 4)
    assert g_off.cross_coupling_grid() is None
    assert g_off.get_cross_coupling(45.0, 45.0) == 0.0

    # Negative gain flips sign cleanly (mirrored A/B routing)
    g_pos = bfm.BeltFrequencyGrid(
        [0.0, 150.0, 300.0], [0.0, 150.0, 300.0], [120.0] * 9, [100.0] * 9,
        corexy_cross_coupling_gain=0.70,
    )
    g_neg = bfm.BeltFrequencyGrid(
        [0.0, 150.0, 300.0], [0.0, 150.0, 300.0], [120.0] * 9, [100.0] * 9,
        corexy_cross_coupling_gain=-0.70,
    )
    assert g_neg.get_cross_coupling(45.0, 45.0) == pytest.approx(-g_pos.get_cross_coupling(45.0, 45.0))


# ---------------------------------------------------------------------------
# 3. Host FFTableGenerator: recoil_gain (3A) & mode_space_coupling (3B)
# ---------------------------------------------------------------------------

def test_ff_table_recoil_gain_toggles_planned_two_mass_reaction():
    tick = 0.001
    # Pure X move at 20,000 mm/s^2 for 40 ms
    def s_x(t0, dt, n):
        return [0.5 * 20000.0 * ((t0 + i * dt) ** 2) for i in range(n)]

    def s_zero(t0, dt, n):
        return [0.0] * n

    def run_gen(recoil_gain):
        loads = (fft.PlannedLoad(120.0, 0.35), fft.PlannedLoad(100.0, 0.35))
        gen = fft.FFTableGenerator(
            tick, vel_per_mm_s=1.5, vel_gain=1.0,
            rotor_gain=10.0, load_gains=(40.0, 40.0),
            load_signs=(1.0, 1.0), loads=loads,
            ma_per_lsb=1.0, clamp_lsb=lambda: 2750,
            kinematics="cartesian", recoil_gain=recoil_gain,
        )
        gen.start(0.0, 0.0, 0.0, 0.0)
        return gen.generate(s_x, s_x, s_zero, 0.060)

    e_full = run_gen(1.0)
    e_half = run_gen(0.5)
    e_rot_only = run_gen(0.0)
    # Steady-state torque at t=55 ms: rotor = 10*20 = 200 mA; full = (10+40)*20 = 1000 mA
    t_rot = e_rot_only[-3][2]
    t_half = e_half[-3][2]
    t_full = e_full[-3][2]
    assert t_rot == pytest.approx(200, abs=5)
    assert t_half == pytest.approx(600, abs=15)
    assert t_full == pytest.approx(1000, abs=15)
    assert t_full > 4.0 * t_rot

    with pytest.raises(ValueError):
        run_gen(-0.1)
    with pytest.raises(ValueError):
        run_gen(1.6)


def test_ff_table_mode_space_coupling_cancels_phantom_cross_force_and_decouples_kv():
    tick = 0.001
    fx, fy = 120.0, 100.0
    wy = 2.0 * math.pi * fy
    ms = fft.CoreXYModeSpaceCoupling(0.0, 300.0, 0.0, 300.0, belt_share=1.0, fixed_span_mm=31.0)
    assert ms(150.0, 150.0) == pytest.approx(0.0, abs=1e-12)
    sigma_fl = ms(45.0, 45.0)
    assert sigma_fl < -0.20

    # Cartesian kinematics always returns 0.0
    ms_cart = fft.CoreXYModeSpaceCoupling(0.0, 300.0, 0.0, 300.0, kinematics="cartesian")
    assert ms_cart(45.0, 45.0) == 0.0

    # Smooth pure-Y acceleration profile at corner FL (45, 45 mm), with kin_shaper.c's
    # exact decoupled motor pre-stretch: x_m(t) = 45 + sigma * u_y(t), y_m(t) = 45 + y_L(t) + u_y(t)
    def y_tool(t):
        # C^3 ramp-up of acceleration: a_y(t) = A * sin^2(pi*t/T) over T=20 ms
        T = 0.020
        A = 30000.0
        if t <= 0.0:
            return 0.0, 0.0
        if t < T:
            w = 2.0 * math.pi / T
            # Integral twice of 0.5*A*(1 - cos(w*t))
            y_pos = 0.5 * A * (0.5 * t * t - (1.0 - math.cos(w * t)) / (w * w))
            a_y = 0.5 * A * (1.0 - math.cos(w * t))
            return y_pos, a_y
        # Constant velocity after T
        v_end = 0.5 * A * T
        y_end = 0.25 * A * T * T
        return y_end + v_end * (t - T), 0.0

    def sample_ab(t0, dt, n, sign_b):
        vals = []
        for i in range(n):
            t = t0 + i * dt
            y_l, a_y = y_tool(t)
            u_y = a_y / (wy * wy)
            xm = 45.0 + sigma_fl * u_y
            ym = 45.0 + y_l + u_y
            vals.append(xm + sign_b * ym)
        return vals

    def s_a(t0, dt, n):
        return sample_ab(t0, dt, n, +1.0)

    def s_b(t0, dt, n):
        return sample_ab(t0, dt, n, -1.0)

    # Compare Belt A (+1, +1) and Belt B (+1, -1) load torque magnitude (rotor_gain=0):
    # Pure-Y load force must yield symmetric |tau_A| == |tau_B| (zero phantom X force!)
    # when mode_space_coupling is enabled!
    def run_belt(signs, use_ms):
        loads = (fft.PlannedLoad(fx, 0.0), fft.PlannedLoad(fy, 0.0))
        gen = fft.FFTableGenerator(
            tick, vel_per_mm_s=1.5, vel_gain=1.0,
            rotor_gain=0.0, load_gains=(40.0, 40.0),
            load_signs=signs, loads=loads,
            ma_per_lsb=1.0, clamp_lsb=lambda: 2750,
            kinematics="corexy", belt_inverse_mode="ground_damped",
            mode_space_coupling=(ms if use_ms else None),
        )
        gen.start(0.0, 90.0 if signs[1] > 0 else 0.0, 90.0, 0.0)
        return gen.generate(s_a if signs[1] > 0 else s_b, s_a, s_b, 0.022)

    a_ms = run_belt((1.0, 1.0), True)
    b_ms = run_belt((1.0, -1.0), True)
    # Sum of Belt A + Belt B load torque equals 2 * F_x_phantom; must be near zero!
    max_phantom_x_ms = max(abs(ea[2] + eb[2]) for ea, eb in zip(a_ms, b_ms))
    max_y_ms = max(abs(ea[2] - eb[2]) for ea, eb in zip(a_ms, b_ms))
    assert max_y_ms > 1500
    assert max_phantom_x_ms < 0.03 * max_y_ms

    # Without mode_space_coupling, feeding decoupled x_m creates large phantom X force
    a_no = run_belt((1.0, 1.0), False)
    b_no = run_belt((1.0, -1.0), False)
    max_phantom_x_no = max(abs(ea[2] + eb[2]) for ea, eb in zip(a_no, b_no))
    assert max_phantom_x_no > 4.0 * max_phantom_x_ms

    # Kelvin-Voigt mode: mode_space_coupling decouples u0 into X velocity/accel FF at corner FL
    def s_y_only_a(t0, dt, n):
        return [45.0 + (45.0 + y_tool(t0 + i * dt)[0]) for i in range(n)]

    def s_y_only_b(t0, dt, n):
        return [45.0 - (45.0 + y_tool(t0 + i * dt)[0]) for i in range(n)]

    def run_kv(use_ms):
        loads = (fft.PlannedLoad(fx, 0.05), fft.PlannedLoad(fy, 0.05))
        gen = fft.FFTableGenerator(
            tick, vel_per_mm_s=10.0, vel_gain=1.0,
            rotor_gain=10.0, load_gains=(40.0, 40.0),
            load_signs=(1.0, 1.0), loads=loads,
            ma_per_lsb=1.0, clamp_lsb=lambda: 2750,
            kinematics="corexy", belt_inverse_mode="kelvin_voigt",
            mode_space_coupling=(ms if use_ms else None),
        )
        gen.start(0.0, 90.0, 90.0, 0.0)
        return gen.generate(s_y_only_a, s_y_only_a, s_y_only_b, 0.022)

    kv_ms = run_kv(True)
    kv_no = run_kv(False)
    # On Belt A (x+y) at corner FL (sigma < 0), decoupled stretch shrinks Belt A stretch -> lower peak vel/torque diff
    assert any(a[1] != b[1] for a, b in zip(kv_ms, kv_no))
    assert any(a[2] != b[2] for a, b in zip(kv_ms, kv_no))


# ---------------------------------------------------------------------------
# 4. Compiled C-ISR tests (`src/tmc4671_sync.c` Track 3A in-ISR recoil oscillator)
# ---------------------------------------------------------------------------

ISR_HARNESS = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "spicmds.h"
volatile uint8_t kalico_spi_active = 0;
uint32_t mock_now = 0;
static struct spidev_s spi_l = { 1 }, spi_f = { 2 };
static void *oid_slots[16];
void *oid_alloc(uint8_t oid, void *t, uint16_t sz) { (void)t; oid_slots[oid] = calloc(1, sz); return oid_slots[oid]; }
void *oid_lookup(uint8_t oid, void *t) { (void)t; return oid_slots[oid]; }
struct spidev_s *spidev_oid_lookup(uint8_t oid) { return oid == 1 ? &spi_l : &spi_f; }
static uint32_t reg_l_pos = 0, reg_l_mode = 3;
static int16_t wr_trq_l = 0, wr_trq_f = 0, wr_flux_l = 0, wr_flux_f = 0;
static int e5_writes = 0;
int shutdown_calls = 0;
static uint32_t to_be(uint32_t x) {
  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);
}
void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {
  (void)spi;
  uint32_t v = 0;
  if (d[0] == 0x68) v = reg_l_pos;
  else if (d[0] == 0x6B) v = reg_l_pos;
  else if (d[0] == 0x63) v = reg_l_mode;
  uint32_t be = to_be(v); memcpy(&d[1], &be, 4);
}
void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {
  (void)rx; (void)len;
  uint32_t raw; memcpy(&raw, &d[1], 4); uint32_t v = to_be(raw);
  if (d[0] == 0xE5) {
    e5_writes++;
    int16_t t = (int16_t)(v >> 16);
    int16_t fl = (int16_t)(v & 0xFFFFu);
    if (spi->id == 1) { wr_trq_l = t; wr_flux_l = fl; }
    else { wr_trq_f = t; wr_flux_f = fl; }
  }
}
#include "stm32/internal.h"
RCC_TypeDef mock_rcc; TIM_TypeDef mock_tim6;
#include "tmc4671_sync_test.c"

#define REST 240000u  // 2 kHz at 480 MHz
static void tick(uint32_t now) { mock_now = now; mock_tim6.SR = 1; TIM6_DAC_IRQHandler(); }
static void setup(uint16_t max_trq) {
  uint32_t cfg[9] = { 1, 1, 2, 10, 1, 0, 0, 500, 0 };
  command_config_tmc4671_sync(cfg);
  uint32_t ff[6] = { 1, 0, 0, 0, 200000, max_trq };
  command_tmc4671_sync_config_ff(ff);
  uint32_t st[4] = { 1, 0, REST, 0 };
  command_tmc4671_sync_start(st);
  reg_l_pos = 0; reg_l_mode = 3;
  wr_trq_l = wr_trq_f = 0; wr_flux_l = wr_flux_f = 0;
  e5_writes = 0;
  tick(REST); tick(2 * REST); // valid_mode_ticks reaches 2
  e5_writes = 0;
}

int test_recoil_off_by_default(void) {
  setup(1500);
  uint32_t pos = 0;
  for (int k = 1; k <= 20; k++) {
    pos += (uint32_t)(k * 10);
    reg_l_pos = pos;
    tick((uint32_t)(2 + k) * REST);
  }
  if (e5_writes != 0) return -1;
  if (sync_global->ff_recoil_defl_q16 != 0 || sync_global->ff_recoil_rate_q16 != 0) return -2;
  return 0;
}

int test_recoil_step_convergence_and_zero_idle_buzz(uint32_t w2_q16, uint32_t damp_q16, uint32_t gain_q16) {
  setup(1500);
  uint32_t rc[4] = { 1, w2_q16, damp_q16, gain_q16 };
  command_tmc4671_sync_config_recoil(rc);
  // Constant acceleration: a = +20 counts/tick^2 for 80 ticks (40 ms @ 2 kHz)
  uint32_t pos = 0, vel = 0;
  for (int k = 1; k <= 80; k++) {
    vel += 20;
    pos += vel;
    reg_l_pos = pos;
    tick((uint32_t)(2 + k) * REST);
  }
  // Expected steady-state torque = (20 * gain_q16) >> 16
  int32_t want = (int32_t)((20LL * (int64_t)gain_q16) >> 16);
  if (wr_trq_l != wr_trq_f) return -1;
  if (wr_trq_l < want - 30 || wr_trq_l > want + 30) return -2;
  // Hold constant velocity (a = 0) for 120 ticks (60 ms): must decay cleanly to 0 with zero idle buzz
  for (int k = 81; k <= 200; k++) {
    pos += vel;
    reg_l_pos = pos;
    tick((uint32_t)(2 + k) * REST);
  }
  if (wr_trq_l > 5 || wr_trq_l < -5) return -3;
  return 0;
}

int test_recoil_clamp_fw_pack_and_resets(uint32_t w2_q16, uint32_t damp_q16, uint32_t gain_q16) {
  setup(400);
  // Enable field weakening alongside recoil FF to verify packed 0x65[31:16] & [15:0]
  uint32_t fw[4] = { 1, 50, 65536, 300 };
  command_tmc4671_sync_config_fw(fw);
  uint32_t rc[4] = { 1, w2_q16, damp_q16, gain_q16 };
  command_tmc4671_sync_config_recoil(rc);
  uint32_t pos = 0, vel = 0;
  for (int k = 1; k <= 40; k++) {
    vel += 100; // huge accel -> must clamp to +400 LSB
    pos += vel;
    reg_l_pos = pos;
    tick((uint32_t)(2 + k) * REST);
  }
  if (wr_trq_l != 400 || wr_trq_f != 400) return -1;
  if (wr_flux_l != -300 || wr_flux_f != -300) return -2;

  // Mode gate closes -> oscillator states and 0xE5 must zero immediately
  reg_l_mode = 0;
  tick(50 * REST);
  if (sync_global->ff_recoil_defl_q16 != 0 || sync_global->ff_recoil_rate_q16 != 0) return -3;
  if (wr_trq_l != 0 || wr_flux_l != 0) return -4;

  // Re-open gate, build state, then SYNC_STOP must clear 0xE5 and states
  reg_l_mode = 3;
  tick(51 * REST); tick(52 * REST);
  vel = 0;
  for (int k = 1; k <= 10; k++) {
    vel += 50; pos += vel; reg_l_pos = pos;
    tick((uint32_t)(52 + k) * REST);
  }
  if (wr_trq_l == 0) return -5;
  uint32_t stop_a[1] = { 1 };
  command_tmc4671_sync_stop(stop_a);
  if (wr_trq_l != 0 || wr_trq_f != 0) return -6;
  if (sync_global->ff_recoil_defl_q16 != 0 || sync_global->ff_recoil_rate_q16 != 0) return -7;
  return 0;
}
'''


@pytest.fixture(scope="module")
def isr_lib():
    with tempfile.TemporaryDirectory(prefix="kalico_track3_isr_") as td:
        tmp = pathlib.Path(td)
        (tmp / "board").mkdir()
        (tmp / "stm32").mkdir()
        (tmp / "generic").mkdir()
        (tmp / "autoconf.h").write_text(
            "#define CONFIG_CLOCK_FREQ 480000000u\n#define CONFIG_MACH_STM32H7 1\n"
        )
        (tmp / "basecmd.h").write_text(
            "#include <stdint.h>\n"
            "void *oid_alloc(uint8_t oid, void *type, uint16_t size);\n"
            "void *oid_lookup(uint8_t oid, void *type);\n"
        )
        (tmp / "command.h").write_text(
            "#define DECL_COMMAND(fn, msg)\n#define sendf(...) ((void)0)\n"
        )
        (tmp / "sched.h").write_text(
            "#define DECL_SHUTDOWN(fn)\n"
            "extern int shutdown_calls;\n"
            "static inline void try_shutdown(const char *m) { (void)m; shutdown_calls++; }\n"
        )
        (tmp / "spicmds.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\n"
            "struct spidev_s { int id; };\n"
            "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
            "void spidev_transfer(struct spidev_s *s, uint8_t rx, uint8_t len, uint8_t *d);\n"
            "void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d);\n"
        )
        (tmp / "board" / "misc.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\nextern uint32_t mock_now;\n"
            "static inline uint32_t timer_read_time(void) { return mock_now; }\n"
        )
        (tmp / "byteorder.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\n"
            "static inline uint32_t be32_to_cpu(uint32_t x) {\n"
            "  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);\n"
            "}\n"
            "static inline uint32_t cpu_to_be32(uint32_t x) { return be32_to_cpu(x); }\n"
        )
        (tmp / "stm32" / "internal.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\n"
            "typedef struct { volatile uint32_t CR1, CR2, R0, DIER, SR, EGR, R1[3], CNT, PSC, ARR; } TIM_TypeDef;\n"
            "typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;\n"
            "extern RCC_TypeDef mock_rcc; extern TIM_TypeDef mock_tim6;\n"
            "#define RCC (&mock_rcc)\n#define TIM6 (&mock_tim6)\n"
            "#define TIM_CR1_CEN 1u\n#define TIM_DIER_UIE 1u\n#define TIM_SR_UIF 1u\n"
            "#define TIM_EGR_UG 1u\n#define RCC_APB1LENR_TIM6EN (1u << 4)\n"
            "#define TIM6_DAC_IRQn 54\n"
            "static inline uint32_t get_pclock_frequency(uint32_t p) { (void)p; return 240000000u; }\n"
        )
        (tmp / "generic" / "armcm_boot.h").write_text(
            "static inline void armcm_enable_irq(void (*fn)(void), int n, int p) { (void)fn; (void)n; (void)p; }\n"
        )
        # Copy real src/tmc4671_sync.c (keep ptr cast clean on 64-bit host)
        src_text = (REPO / "src" / "tmc4671_sync.c").read_text()
        (tmp / "tmc4671_sync_test.c").write_text(src_text)
        harness = tmp / "harness.c"
        harness.write_text(ISR_HARNESS)
        so = tmp / "libisr.so"
        cmd = [
            "cc", "-std=gnu99", "-O2", "-shared", "-fPIC",
            "-Wall", "-Wextra", "-Werror", "-Wno-pointer-to-int-cast",
            f"-I{tmp}", str(harness), "-o", str(so),
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        assert res.returncode == 0, f"ISR compile failed:\n{res.stderr}"
        lib = ctypes.CDLL(str(so))
        lib.test_recoil_off_by_default.restype = ctypes.c_int
        lib.test_recoil_step_convergence_and_zero_idle_buzz.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.test_recoil_step_convergence_and_zero_idle_buzz.restype = ctypes.c_int
        lib.test_recoil_clamp_fw_pack_and_resets.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint32]
        lib.test_recoil_clamp_fw_pack_and_resets.restype = ctypes.c_int
        yield lib


def test_c_isr_recoil_oscillator_end_to_end(isr_lib):
    assert isr_lib.test_recoil_off_by_default() == 0
    w2, damp, gain = tmc_sync.calc_recoil_params(
        sync_rate=2000, freq_hz=125.0, damping_ratio=0.12,
        load_ma_per_m_s2=25.0, rotation_distance=40.0, current_scale_ma_lsb=1.272,
    )
    assert w2 > 0 and damp > 0 and gain > 0
    assert isr_lib.test_recoil_step_convergence_and_zero_idle_buzz(w2, damp, gain) == 0
    assert isr_lib.test_recoil_clamp_fw_pack_and_resets(w2, damp, gain) == 0


# ---------------------------------------------------------------------------
# 5. Host `tmc4671_sync.py` param validation & burst-headroom safety
# ---------------------------------------------------------------------------

def test_host_calc_recoil_params_and_validation():
    assert tmc_sync.calc_recoil_params(2000, freq_hz=0.0, load_ma_per_m_s2=0.0) == (0, 0, 0)
    with pytest.raises(ValueError):
        tmc_sync.calc_recoil_params(2000, freq_hz=0.0, load_ma_per_m_s2=20.0)
    with pytest.raises(ValueError):
        tmc_sync.calc_recoil_params(2000, freq_hz=600.0, load_ma_per_m_s2=20.0)  # > 0.25*f_sync
    with pytest.raises(ValueError):
        tmc_sync.calc_recoil_params(2000, freq_hz=120.0, load_ma_per_m_s2=250.0)

    w2, damp, gain = tmc_sync.calc_recoil_params(
        2000, freq_hz=125.4, damping_ratio=0.05, load_ma_per_m_s2=40.0,
        rotation_distance=40.0, current_scale_ma_lsb=1.272,
    )
    w_hat = 2.0 * math.pi * 125.4 / 2000.0
    assert w2 == pytest.approx(w_hat * w_hat * 65536.0, abs=2)
    assert damp == pytest.approx(2.0 * 0.05 * w_hat * 65536.0, abs=2)
    # Matches accel_gain_q16 units identically
    _, accel_q16, _, _, _ = tmc_sync.calc_feedforward_params(
        2000, accel_ma_per_m_s2=40.0, rotation_distance=40.0, current_scale_ma_lsb=1.272,
    )
    assert gain == accel_q16


def test_host_recoil_burst_headroom_and_sync_tune_lifecycle():
    """Verify ff_pin_rotor_* honors burst-current headroom and SYNC_TUNE presets."""
    log = []

    class FakeCmd:
        def __init__(self, name):
            self.name = name

        def send(self, params, minclock=0, reqclock=0):
            log.append((self.name, list(params)))
            if self.name == "tmc4671_sync_status":
                return {"cycle_count": 10, "overrun_count": 0, "paused_count": 0,
                        "eq_frozen_count": 0, "last_leader_value": 0,
                        "last_follower_value": 0, "trim_counts": 0,
                        "max_isr_cycles": 0, "last_isr_cycles": 0,
                        "last_vel_ff": 0, "last_torque_ff": 0}
            return {}

    class FakeMCU:
        def __init__(self):
            self.oids = 0
            self.cfg_cmds = []

        def create_oid(self):
            self.oids += 1
            return self.oids

        def add_config_cmd(self, cmd, on_restart=False):
            self.cfg_cmds.append(cmd)

        def lookup_command(self, fmt, cq=None):
            return FakeCmd(fmt.split()[0])

        def try_lookup_command(self, fmt, cq=None):
            return FakeCmd(fmt.split()[0])

        def lookup_query_command(self, fmt, resp, oid=None):
            return FakeCmd(fmt.split()[0])

        def alloc_command_queue(self):
            return object()

        def estimated_print_time(self, t):
            return 1.0

        def get_query_slot(self, t):
            return 1000

        def seconds_to_clock(self, s):
            return int(round(s * 480_000_000))

    mcu = FakeMCU()

    class FakeDriver:
        def __init__(self, spi_oid, run_current=2.5, live_lim_lsb=1965):
            self._oid = spi_oid
            self.live_lim_lsb = live_lim_lsb
            self.current_helper = type("CH", (), {
                "current_scale": 1.272, "run_current": run_current,
                "homing_current": run_current,
            })()
            spi = type("SPI", (), {"get_mcu": lambda s: mcu})()
            tmc_spi = type("TMCSPI", (), {"spi": spi})()
            self.mcu_tmc = type("MCUTMC", (), {
                "tmc_spi": tmc_spi,
                "name_to_reg": {"PID_TORQUE_FLUX_LIMITS": (0x5E, None)},
                "get_register": lambda s, r: self.live_lim_lsb if r == "PID_TORQUE_FLUX_LIMITS" else 0,
                "set_register": lambda s, r, v, pt=None: None,
                "set_register_once": lambda s, r, v, pt=None: None,
                "read_field": lambda s, f: 0,
                "write_field": lambda s, f, v: None,
                "get_fields": lambda s: type("F", (), {"registers": {}})(),
            })()

        def get_spi_oid(self):
            return self._oid

    leader = FakeDriver(1, run_current=2.5, live_lim_lsb=1965)
    follower = FakeDriver(2, run_current=2.5, live_lim_lsb=1965)

    class FakePrinter:
        command_error = type("CmdErr", (Exception,), {})
        config_error = type("CfgErr", (Exception,), {})

        def __init__(self):
            self.objs = {
                "gcode": type("G", (), {"register_command": lambda s, *a, **k: None})(),
                "tmc4671 stepper_x": leader,
                "tmc4671 stepper_x1": follower,
                "toolhead": type("TH", (), {"wait_moves": lambda s: None, "max_accel": 20000.0})(),
            }

        def register_event_handler(self, ev, cb):
            pass

        def lookup_object(self, name, default=None):
            if name in self.objs:
                return self.objs[name]
            if default is not None:
                return default
            raise KeyError(name)

        def get_reactor(self):
            return type("R", (), {"monotonic": lambda s: 0.0, "pause": lambda s, t: None})()

    printer = FakePrinter()

    class FakeConfig:
        error = printer.config_error

        def __init__(self, vals):
            self.vals = vals

        def get_printer(self):
            return printer

        def get_name(self):
            return "tmc4671_sync belt_a"

        def get(self, k, default=None):
            return self.vals.get(k, default)

        def getint(self, k, default=None, minval=None, maxval=None):
            return self.vals.get(k, default)

        def getfloat(self, k, default=None, minval=None, maxval=None, above=None):
            return self.vals.get(k, default)

        def getboolean(self, k, default=False):
            return bool(self.vals.get(k, default))

        def getchoice(self, k, choices, default=None):
            return choices[self.vals.get(k, default)]

        def has_section(self, name):
            return False

    cfg = FakeConfig({
        "leader": "stepper_x",
        "follower": "stepper_x1",
        "sync_mode": "position_equalizer",
        "sync_rate": 2000,
        "ff_pin_rotor_freq_hz": 125.0,
        "ff_pin_rotor_damping_ratio": 0.05,
        "ff_pin_rotor_load_ma_per_m_s2": 30.0,
        "ff_max_torque_ma": 800.0,
        "motor_burst_current_ma": 3500.0,
    })
    sync = tmc_sync.TMC4671Sync(cfg)
    sync.handle_mcu_identify()
    assert any(c.startswith("tmc4671_sync_config_recoil ") for c in mcu.cfg_cmds)
    assert sync._recoil_requested() is True
    assert sync._ff_torque_requested() is True
    assert sync.ff_recoil_gain_q16 > 0

    class FakeGcmd:
        error = printer.command_error

        def __init__(self, params):
            self.params = params
            self.msgs = []

        def get(self, k, default=None):
            return self.params.get(k, default)

        def get_int(self, k, default=None, minval=None, maxval=None):
            return int(self.params.get(k, default)) if k in self.params else default

        def get_float(self, k, default=None, minval=None, maxval=None):
            return float(self.params.get(k, default)) if k in self.params else default

        def respond_info(self, msg):
            self.msgs.append(msg)

    # Zero burst headroom -> SYNC_START must refuse recoil FF!
    leader.live_lim_lsb = 2760  # > 3500 mA burst ceiling
    with pytest.raises(printer.command_error, match="torque feedforward refused"):
        sync.cmd_SYNC_START(FakeGcmd({"CHIP_CHECK": 0}))

    # Restore headroom -> SYNC_START succeeds and sends tmc4671_sync_config_recoil
    leader.live_lim_lsb = 1965
    log.clear()
    sync.cmd_SYNC_START(FakeGcmd({"CHIP_CHECK": 0}))
    recoil_cmds = [p for name, p in log if name == "tmc4671_sync_config_recoil"]
    assert len(recoil_cmds) == 1
    assert recoil_cmds[0][3] == sync.ff_recoil_gain_q16 > 0

    # SYNC_TUNE PRESET=baseline must zero recoil gain on MCU!
    log.clear()
    sync.cmd_SYNC_TUNE(FakeGcmd({"PRESET": "baseline"}))
    recoil_cmds = [p for name, p in log if name == "tmc4671_sync_config_recoil"]
    assert len(recoil_cmds) == 1 and recoil_cmds[0][3] == 0
    assert sync.ff_recoil_gain_q16 == 0

    # SYNC_TUNE RECOIL_LOAD_FF=25 RECOIL_FREQ=120 re-enables cleanly
    log.clear()
    sync.cmd_SYNC_TUNE(FakeGcmd({"RECOIL_LOAD_FF": 25.0, "RECOIL_FREQ": 120.0}))
    recoil_cmds = [p for name, p in log if name == "tmc4671_sync_config_recoil"]
    assert len(recoil_cmds) == 1 and recoil_cmds[0][3] > 0

