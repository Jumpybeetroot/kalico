# Offline convex minimax LP polynomial smoother generator (Phase 2B)
#
# Synthesizes C^2-smooth polynomial input-smoother kernels (C, t_sm) for
# Kalico's standard polynomial smoother contract (chelper/integrate.c,
# degree <= 11 / n <= 12). Designed for impedance-matched high-damping FOC
# plants (zeta_eff ~= 0.18) over an asymmetric frequency band (-6% / +3%
# by default to protect against soft-belt creep), in both:
#   - host_only mode (no Kelvin-Voigt inverse, e.g. 0.90 T non-negative)
#   - kv_paired mode (paired with a causal 1-pole KV stretch inverse,
#     e.g. 0.55 T non-negative or 0.65 T signed with bounded L1 norm)
#
# Runtime imports are strictly pure-Python stdlib; numpy and scipy are loaded
# lazily inside the offline solver only.
#
# This file may be distributed under the terms of the GNU GPLv3 license.

import argparse
import csv
import dataclasses
import json
import math
import sys

MAX_KALICO_POLY_COEFFS = 12
MIN_C2_DEGREE = 6
MAX_C2_DEGREE = MAX_KALICO_POLY_COEFFS - 1  # 11

DEFAULT_DAMPING_RATIO = 0.18
DEFAULT_BAND_LOW = -0.06
DEFAULT_BAND_HIGH = 0.03

HOST_ONLY_WINDOW_ALPHA = 0.90
KV_NN_WINDOW_ALPHA = 0.55
KV_SIGNED_WINDOW_ALPHA = 0.65
KV_SIGNED_MAX_L1 = 1.30


@dataclasses.dataclass(frozen=True)
class ConvexSmootherSpec:
    """Design specification for a C^2 convex minimax polynomial smoother."""

    freq_hz: float
    damping_ratio: float = DEFAULT_DAMPING_RATIO
    band_low: float = DEFAULT_BAND_LOW
    band_high: float = DEFAULT_BAND_HIGH
    window_alpha: float = HOST_ONLY_WINDOW_ALPHA
    mode: str = "host_only"  # "host_only" or "kv_paired"
    signed: bool = False
    max_l1: float = KV_SIGNED_MAX_L1
    degree: int = 10
    max_vib: float = None
    min_mu2_tau: float = 0.006
    max_abs_mean_tau: float = 0.08
    notch_freqs_hz: tuple = ()
    notch_max_vib: float = 0.05
    frf_freqs_hz: tuple = ()
    frf_psd: tuple = ()
    n_freq_samples: int = 29
    n_cone_angles: int = 24
    n_grid_points: int = 241


@dataclasses.dataclass(frozen=True)
class ConvexSmootherResult:
    """Synthesized C^2 polynomial smoother and verified engineering metrics."""

    coeffs_desc: list
    coeffs_asc: list
    coeffs_norm: list
    smooth_time: float
    window_alpha: float
    freq_hz: float
    damping_ratio: float
    mode: str
    signed: bool
    area: float
    mean_tau: float
    t_offs: float
    mu2_tau: float
    mu2_s2: float
    mu2_ms2: float
    l1_norm: float
    max_vib_raw: float
    max_vib_eff: float
    endpoint_max_val: float
    endpoint_max_d1: float
    endpoint_max_d2: float
    spec: ConvexSmootherSpec


def _import_scipy_stack():
    """Lazily import numpy and scipy.optimize.linprog for offline synthesis."""
    try:
        import numpy as np
        from scipy.optimize import linprog
    except ImportError as exc:
        raise ImportError(
            "Offline convex smoother synthesis requires numpy and scipy "
            "(install in your host Python environment; never required at "
            "Klippy runtime)."
        ) from exc
    return np, linprog


def _validate_spec(spec):
    if spec.freq_hz <= 0.0:
        raise ValueError("freq_hz must be positive, got %r" % (spec.freq_hz,))
    if not (0.0 <= spec.damping_ratio < 1.0):
        raise ValueError(
            "damping_ratio must be in [0, 1), got %r" % (spec.damping_ratio,)
        )
    if spec.band_low >= spec.band_high:
        raise ValueError(
            "band_low (%r) must be < band_high (%r)"
            % (spec.band_low, spec.band_high)
        )
    if 1.0 + spec.band_low <= 0.0:
        raise ValueError("band_low must be > -1.0, got %r" % (spec.band_low,))
    if spec.window_alpha <= 0.0:
        raise ValueError(
            "window_alpha must be positive, got %r" % (spec.window_alpha,)
        )
    if spec.mode not in ("host_only", "kv_paired"):
        raise ValueError(
            "mode must be 'host_only' or 'kv_paired', got %r" % (spec.mode,)
        )
    if not (MIN_C2_DEGREE <= spec.degree <= MAX_C2_DEGREE):
        raise ValueError(
            "degree must be between %d and %d (chelper/integrate.c limit "
            "%d coeffs), got %r"
            % (MIN_C2_DEGREE, MAX_C2_DEGREE, MAX_KALICO_POLY_COEFFS, spec.degree)
        )
    if spec.signed and spec.max_l1 < 1.0:
        raise ValueError("max_l1 must be >= 1.0, got %r" % (spec.max_l1,))
    if spec.frf_freqs_hz and len(spec.frf_freqs_hz) != len(spec.frf_psd):
        raise ValueError("frf_freqs_hz and frf_psd must have the same length")


def _kv_mismatch_gain(freq_ratio, damping_ratio):
    """Residual oscillatory gain |G_inv(s_pole)| of a 1-pole KV inverse.

    When the nominal Kelvin-Voigt stretch inverse
    ``G_inv(s) = 1 + s^2 / (omega_n^2 + 2*zeta*omega_n*s)`` is applied to a
    belt plant whose true natural frequency is ``r * omega_n`` (damping
    ``zeta``), the closed-loop residue at the plant pole
    ``s_pole = r * omega_n * (-zeta + j*sqrt(1 - zeta^2))`` scales by
    ``|G_inv(s_pole)|``. At ``r = 1`` this is identically zero.
    """
    wd = math.sqrt(max(1e-12, 1.0 - damping_ratio * damping_ratio))
    s = complex(-damping_ratio * freq_ratio, wd * freq_ratio)
    denom = 1.0 + 2.0 * damping_ratio * s
    return abs(1.0 + (s * s) / denom)


def _cheb_to_tau_monomials(beta):
    """Expand w(tau) = (1 - 4*tau^2)^3 * sum_k beta_k T_k(2*tau) in tau^p.

    Returns ascending monomial coefficients ``[a_0, a_1, ..., a_D]`` where
    ``D = len(beta) - 1 + 6``. Because ``(1 - 4*tau^2)^3`` is multiplied in
    exact algebraic form, ``w(+-1/2) = w'(+-1/2) = w''(+-1/2) = 0`` holds to
    machine precision.
    """
    # Chebyshev T_k(x) in ascending powers of x = 2*tau
    n_beta = len(beta)
    t_polys = [[1.0]]
    if n_beta > 1:
        t_polys.append([0.0, 1.0])
    for k in range(2, n_beta):
        prev1 = t_polys[k - 1]
        prev2 = t_polys[k - 2]
        cur = [0.0] * (k + 1)
        for i, v in enumerate(prev1):
            cur[i + 1] += 2.0 * v
        for i, v in enumerate(prev2):
            cur[i] -= v
        t_polys.append(cur)

    # Combine p(tau) = sum_k beta_k T_k(2*tau) in ascending powers of tau
    p_tau = [0.0] * n_beta
    for k, bk in enumerate(beta):
        for i, c_x in enumerate(t_polys[k]):
            p_tau[i] += float(bk) * c_x * (2.0 ** i)

    # Multiply by envelope (1 - 4*tau^2)^3 = 1 - 12*tau^2 + 48*tau^4 - 64*tau^6
    env = [1.0, 0.0, -12.0, 0.0, 48.0, 0.0, -64.0]
    asc = [0.0] * (len(p_tau) + len(env) - 1)
    for i, pi in enumerate(p_tau):
        for j, ej in enumerate(env):
            asc[i + j] += pi * ej
    return asc


def _poly_eval_asc(coeffs_asc, tau):
    val = 0.0
    for c in reversed(coeffs_asc):
        val = val * tau + c
    return val


def _poly_deriv_asc(coeffs_asc):
    return [coeffs_asc[i] * i for i in range(1, len(coeffs_asc))]


def _exact_poly_moments_asc(coeffs_asc):
    """Exact analytical (area, m1, m2) on [-1/2, +1/2] for ascending coeffs."""
    area = 0.0
    m1 = 0.0
    m2 = 0.0
    for i, c in enumerate(coeffs_asc):
        if i % 2 == 0:
            area += c / ((i + 1) * (2.0 ** i))
            m2 += c / ((i + 3) * (2.0 ** (i + 2)))
        else:
            m1 += c / ((i + 2) * (2.0 ** (i + 1)))
    return area, m1, m2


def _normalize_to_physical(coeffs_asc, smooth_time):
    """Convert dimensionless ascending coeffs on [-1/2, 1/2] to physical u."""
    inv_t = 1.0 / smooth_time
    scale = inv_t
    out = []
    for c in coeffs_asc:
        out.append(c * scale)
        scale *= inv_t
    return out


def _frf_band_weights(np, ratios, spec):
    """Optional PSD-derived emphasis weights in [0.5, 1.0] across the band."""
    if not spec.frf_freqs_hz:
        return np.ones_like(ratios)
    frf_f = np.asarray(spec.frf_freqs_hz, dtype=float)
    frf_p = np.asarray(spec.frf_psd, dtype=float)
    order = np.argsort(frf_f)
    frf_f = frf_f[order]
    frf_p = np.maximum(0.0, frf_p[order])
    band_freqs = ratios * spec.freq_hz
    interp_p = np.interp(band_freqs, frf_f, frf_p, left=frf_p[0], right=frf_p[-1])
    peak = float(np.max(interp_p))
    if peak <= 0.0:
        return np.ones_like(ratios)
    # Use sqrt(PSD / peak) floored at 0.5 so out-of-peak band edges stay protected
    return np.clip(np.sqrt(interp_p / peak), 0.5, 1.0)


def design_convex_smoother(spec):
    """Synthesize an optimal C^2 polynomial smoother via minimax LP (HiGHS).

    Parameters
    ----------
    spec : ConvexSmootherSpec
        Target frequency, effective damping, asymmetric band, window length,
        mode (``host_only`` or ``kv_paired``), sign/L1 constraint, and
        optional ADXL FRF or opt-in notch frequencies.

    Returns
    -------
    ConvexSmootherResult
        Dimensionless and physical polynomial coefficients compatible with
        ``shaper_defs.init_smoother`` and ``chelper/integrate.c``, plus
        verified area, C^2 endpoint residuals, 2nd moment mu_2, L1 norm,
        and worst-case band residual vibration.
    """
    _validate_spec(spec)
    np, linprog = _import_scipy_stack()

    m = spec.degree - MIN_C2_DEGREE + 1  # number of Chebyshev basis terms
    n_quad = 320
    x_gl, w_gl = np.polynomial.legendre.leggauss(n_quad)
    tau = 0.5 * x_gl
    wt = 0.5 * w_gl
    env = (1.0 - 4.0 * tau * tau) ** 3

    Phi = np.zeros((n_quad, m), dtype=float)
    for k in range(m):
        c_cheb = np.zeros(k + 1)
        c_cheb[k] = 1.0
        Phi[:, k] = env * np.polynomial.chebyshev.chebval(x_gl, c_cheb)

    area_vec = np.sum(wt[:, None] * Phi, axis=0)
    m1_vec = np.sum((wt * tau)[:, None] * Phi, axis=0)
    m2_vec = np.sum((wt * tau * tau)[:, None] * Phi, axis=0)

    # Collocation grid for non-negativity / L1 norm on [-1/2, +1/2]
    n_grid = spec.n_grid_points
    tau_g = np.linspace(-0.5, 0.5, n_grid)
    x_g = 2.0 * tau_g
    env_g = (1.0 - 4.0 * tau_g * tau_g) ** 3
    Phi_g = np.zeros((n_grid, m), dtype=float)
    for k in range(m):
        c_cheb = np.zeros(k + 1)
        c_cheb[k] = 1.0
        Phi_g[:, k] = env_g * np.polynomial.chebyshev.chebval(x_g, c_cheb)
    trap_w = np.ones(n_grid, dtype=float) / float(n_grid - 1)
    trap_w[0] *= 0.5
    trap_w[-1] *= 0.5

    # Asymmetric frequency band r = f / f_n in [1 + band_low, 1 + band_high]
    ratios = np.linspace(
        1.0 + spec.band_low, 1.0 + spec.band_high, spec.n_freq_samples
    )
    frf_weights = _frf_band_weights(np, ratios, spec)
    angles = np.linspace(0.0, 2.0 * math.pi, spec.n_cone_angles, endpoint=False)
    cos_a = np.cos(angles)
    sin_a = np.sin(angles)

    zeta = spec.damping_ratio
    alpha = spec.window_alpha
    wd_factor = math.sqrt(max(1e-12, 1.0 - zeta * zeta))
    t_shift = 0.5 - tau

    def _vib_rows(freq_ratio):
        w_dim = 2.0 * math.pi * freq_ratio * alpha
        wd_dim = w_dim * wd_factor
        decay = np.exp(-zeta * w_dim * t_shift)
        vc = np.sum((wt * decay * np.cos(wd_dim * t_shift))[:, None] * Phi, axis=0)
        vs = np.sum((wt * decay * np.sin(wd_dim * t_shift))[:, None] * Phi, axis=0)
        return vc, vs

    Vc_rows = np.zeros((len(ratios), m), dtype=float)
    Vs_rows = np.zeros((len(ratios), m), dtype=float)
    eff_gains = np.ones(len(ratios), dtype=float)
    for i, r in enumerate(ratios):
        Vc_rows[i], Vs_rows[i] = _vib_rows(float(r))
        if spec.mode == "kv_paired":
            eff_gains[i] = _kv_mismatch_gain(float(r), zeta)

    # Default vibration caps calibrated to Phase 0C bake-off (§6.1)
    if spec.max_vib is not None:
        max_vib_cap = float(spec.max_vib)
    elif spec.mode == "host_only":
        max_vib_cap = 0.05
    elif spec.signed:
        max_vib_cap = 0.071
    else:
        max_vib_cap = 0.075

    # Decision vector: [beta (m), eps (1), (optional u_abs (n_grid))]
    n_vars = m + 1 + (n_grid if spec.signed else 0)
    c_obj = np.zeros(n_vars, dtype=float)
    c_obj[:m] = m2_vec
    # Trade-off weight between 2nd moment mu_2 and minimax residual vibration eps
    c_obj[m] = 0.5 if spec.mode == "host_only" else 0.01

    A_eq = np.zeros((1, n_vars), dtype=float)
    A_eq[0, :m] = area_vec
    b_eq = np.array([1.0], dtype=float)

    A_ub_list = []
    b_ub_list = []

    # 1. Polyhedral SOCP constraints for residual vibration across asymmetric band
    for i in range(len(ratios)):
        scale_i = float(eff_gains[i] * frf_weights[i])
        if scale_i <= 1e-12:
            continue
        block = np.zeros((len(angles), n_vars), dtype=float)
        block[:, :m] = scale_i * (
            cos_a[:, None] * Vc_rows[i][None, :]
            + sin_a[:, None] * Vs_rows[i][None, :]
        )
        block[:, m] = -1.0
        A_ub_list.append(block)
        b_ub_list.append(np.zeros(len(angles), dtype=float))

    # 2. Optional opt-in secondary notch constraints (OFF by default per §6.1 #2)
    for f_notch in spec.notch_freqs_hz:
        r_notch = float(f_notch) / spec.freq_hz
        vc_n, vs_n = _vib_rows(r_notch)
        block = np.zeros((len(angles), n_vars), dtype=float)
        block[:, :m] = (
            cos_a[:, None] * vc_n[None, :] + sin_a[:, None] * vs_n[None, :]
        )
        A_ub_list.append(block)
        b_ub_list.append(np.full(len(angles), float(spec.notch_max_vib)))

    # 3. Phase-center bound |mean_tau| <= max_abs_mean_tau
    mean_block = np.zeros((2, n_vars), dtype=float)
    mean_block[0, :m] = m1_vec
    mean_block[1, :m] = -m1_vec
    A_ub_list.append(mean_block)
    b_ub_list.append(np.array([spec.max_abs_mean_tau, spec.max_abs_mean_tau]))

    # 4. Non-negativity (NN) or bounded L1 + non-overshooting mu_2 (signed)
    if not spec.signed:
        # Small envelope-scaled interior margin guarantees strict w(tau) >= 0
        # between collocation points without distorting the C^2 endpoints.
        nn_block = np.zeros((n_grid, n_vars), dtype=float)
        nn_block[:, :m] = -Phi_g
        A_ub_list.append(nn_block)
        b_ub_list.append(-5e-4 * env_g)
    else:
        pos_block = np.zeros((n_grid, n_vars), dtype=float)
        pos_block[:, :m] = Phi_g
        pos_block[np.arange(n_grid), m + 1 + np.arange(n_grid)] = -1.0
        neg_block = np.zeros((n_grid, n_vars), dtype=float)
        neg_block[:, :m] = -Phi_g
        neg_block[np.arange(n_grid), m + 1 + np.arange(n_grid)] = -1.0
        l1_row = np.zeros((1, n_vars), dtype=float)
        l1_row[0, m + 1 :] = trap_w
        # Prevent negative 2nd moment (corner overshoot)
        mu2_floor = np.zeros((1, n_vars), dtype=float)
        mu2_floor[0, :m] = -m2_vec
        A_ub_list.extend([pos_block, neg_block, l1_row, mu2_floor])
        b_ub_list.extend([
            np.zeros(n_grid, dtype=float),
            np.zeros(n_grid, dtype=float),
            np.array([spec.max_l1], dtype=float),
            np.array([-spec.min_mu2_tau], dtype=float),
        ])

    A_ub = np.vstack(A_ub_list)
    b_ub = np.concatenate(b_ub_list)

    bounds = [(None, None)] * m + [(0.0, max_vib_cap)]
    if spec.signed:
        bounds.extend([(0.0, None)] * n_grid)

    res = linprog(
        c_obj, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
        bounds=bounds, method="highs",
    )
    if not res.success:
        # Relax cap to pure minimax fallback if the requested cap is infeasible
        bounds_relaxed = [(None, None)] * m + [(0.0, None)]
        if spec.signed:
            bounds_relaxed.extend([(0.0, None)] * n_grid)
        c_minimax = np.zeros(n_vars, dtype=float)
        c_minimax[m] = 1.0
        c_minimax[:m] = 1e-3 * m2_vec
        res = linprog(
            c_minimax, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq,
            bounds=bounds_relaxed, method="highs",
        )
        if not res.success:
            raise RuntimeError(
                "Convex smoother LP failed to converge: %s" % (res.message,)
            )

    beta = res.x[:m]
    coeffs_asc = _cheb_to_tau_monomials(beta)
    area_raw, _, _ = _exact_poly_moments_asc(coeffs_asc)
    if abs(area_raw) < 1e-12:
        raise RuntimeError("Degenerate smoother kernel with zero integral")
    coeffs_asc = [c / area_raw for c in coeffs_asc]
    coeffs_desc = list(reversed(coeffs_asc))

    smooth_time = alpha / spec.freq_hz
    coeffs_norm = _normalize_to_physical(coeffs_asc, smooth_time)

    # Exact verification metrics from the final monomial polynomial
    area, mean_tau, m2_raw = _exact_poly_moments_asc(coeffs_asc)
    mu2_tau = m2_raw - mean_tau * mean_tau
    mu2_s2 = mu2_tau * (smooth_time * smooth_time)
    mu2_ms2 = mu2_s2 * 1e6
    t_offs = mean_tau * smooth_time

    # Dense L1 norm & residual vibration verification
    tau_dense = np.linspace(-0.5, 0.5, 2001)
    w_dense = np.zeros_like(tau_dense)
    for c in coeffs_desc:
        w_dense = w_dense * tau_dense + c
    l1_norm = float(
        np.trapezoid(np.abs(w_dense), tau_dense)
        / abs(np.trapezoid(w_dense, tau_dense))
    )

    ratios_verify = np.linspace(1.0 + spec.band_low, 1.0 + spec.band_high, 61)
    t_shift_d = 0.5 - tau_dense
    max_vib_raw = 0.0
    max_vib_eff = 0.0
    for r in ratios_verify:
        w_dim = 2.0 * math.pi * float(r) * alpha
        wd_dim = w_dim * wd_factor
        dec = np.exp(-zeta * w_dim * t_shift_d)
        vc = float(np.trapezoid(dec * np.cos(wd_dim * t_shift_d) * w_dense, tau_dense))
        vs = float(np.trapezoid(dec * np.sin(wd_dim * t_shift_d) * w_dense, tau_dense))
        vr = math.hypot(vc, vs)
        max_vib_raw = max(max_vib_raw, vr)
        g = _kv_mismatch_gain(float(r), zeta) if spec.mode == "kv_paired" else 1.0
        max_vib_eff = max(max_vib_eff, g * vr)

    # C^2 boundary condition residuals at tau = -0.5, +0.5
    d1 = _poly_deriv_asc(coeffs_asc)
    d2 = _poly_deriv_asc(d1)
    ep_val = max(abs(_poly_eval_asc(coeffs_asc, -0.5)), abs(_poly_eval_asc(coeffs_asc, 0.5)))
    ep_d1 = max(abs(_poly_eval_asc(d1, -0.5)), abs(_poly_eval_asc(d1, 0.5)))
    ep_d2 = max(abs(_poly_eval_asc(d2, -0.5)), abs(_poly_eval_asc(d2, 0.5)))

    return ConvexSmootherResult(
        coeffs_desc=coeffs_desc,
        coeffs_asc=coeffs_asc,
        coeffs_norm=coeffs_norm,
        smooth_time=smooth_time,
        window_alpha=alpha,
        freq_hz=spec.freq_hz,
        damping_ratio=zeta,
        mode=spec.mode,
        signed=spec.signed,
        area=area,
        mean_tau=mean_tau,
        t_offs=t_offs,
        mu2_tau=mu2_tau,
        mu2_s2=mu2_s2,
        mu2_ms2=mu2_ms2,
        l1_norm=l1_norm,
        max_vib_raw=max_vib_raw,
        max_vib_eff=max_vib_eff,
        endpoint_max_val=ep_val,
        endpoint_max_d1=ep_d1,
        endpoint_max_d2=ep_d2,
        spec=spec,
    )


def design_host_only_smoother(
    freq_hz,
    damping_ratio=DEFAULT_DAMPING_RATIO,
    band_low=DEFAULT_BAND_LOW,
    band_high=DEFAULT_BAND_HIGH,
    window_alpha=HOST_ONLY_WINDOW_ALPHA,
    **kwargs,
):
    """Synthesize a Host-only (no KV) non-negative C^2 smoother (default 0.90 T)."""
    spec = ConvexSmootherSpec(
        freq_hz=freq_hz,
        damping_ratio=damping_ratio,
        band_low=band_low,
        band_high=band_high,
        window_alpha=window_alpha,
        mode="host_only",
        signed=False,
        **kwargs,
    )
    return design_convex_smoother(spec)


def design_kv_nn_smoother(
    freq_hz,
    damping_ratio=DEFAULT_DAMPING_RATIO,
    band_low=DEFAULT_BAND_LOW,
    band_high=DEFAULT_BAND_HIGH,
    window_alpha=KV_NN_WINDOW_ALPHA,
    **kwargs,
):
    """Synthesize a KV-paired non-negative C^2 smoother (default 0.55 T)."""
    spec = ConvexSmootherSpec(
        freq_hz=freq_hz,
        damping_ratio=damping_ratio,
        band_low=band_low,
        band_high=band_high,
        window_alpha=window_alpha,
        mode="kv_paired",
        signed=False,
        **kwargs,
    )
    return design_convex_smoother(spec)


def design_kv_signed_smoother(
    freq_hz,
    damping_ratio=DEFAULT_DAMPING_RATIO,
    band_low=DEFAULT_BAND_LOW,
    band_high=DEFAULT_BAND_HIGH,
    window_alpha=KV_SIGNED_WINDOW_ALPHA,
    max_l1=KV_SIGNED_MAX_L1,
    **kwargs,
):
    """Synthesize a KV-paired signed C^2 smoother with bounded L1 (default 0.65 T)."""
    spec = ConvexSmootherSpec(
        freq_hz=freq_hz,
        damping_ratio=damping_ratio,
        band_low=band_low,
        band_high=band_high,
        window_alpha=window_alpha,
        mode="kv_paired",
        signed=True,
        max_l1=max_l1,
        **kwargs,
    )
    return design_convex_smoother(spec)


def load_adxl_frf_csv(path, axis="y"):
    """Load (freqs_hz, psd) from a Klipper resonances_*.csv or 2-column FRF CSV.

    Supports standard Klipper ``SHAPER_CALIBRATE`` output headers
    (``freq,psd_x,psd_y,psd_z,psd_xyz,...``) as well as plain ``freq,psd``
    files. Returns ``(freqs_hz, psd, peak_freq_hz)``.
    """
    axis_col = "psd_" + axis.lower()
    freqs = []
    psd = []
    with open(path, "r", newline="") as fh:
        reader = csv.reader(fh)
        header = None
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            header = [col.strip().lower() for col in row]
            break
        if header is None:
            raise ValueError("Empty CSV file: %s" % (path,))
        try:
            f_idx = header.index("freq")
        except ValueError:
            f_idx = 0
        if axis_col in header:
            p_idx = header.index(axis_col)
        elif "psd" in header:
            p_idx = header.index("psd")
        elif "psd_xyz" in header:
            p_idx = header.index("psd_xyz")
        else:
            p_idx = 1
        for row in reader:
            if not row or row[0].strip().startswith("#"):
                continue
            freqs.append(float(row[f_idx]))
            psd.append(float(row[p_idx]))
    if not freqs:
        raise ValueError("No numeric FRF rows found in %s" % (path,))
    best_i = max(range(len(psd)), key=lambda i: psd[i])
    return tuple(freqs), tuple(psd), freqs[best_i]


def format_kalico_config(result, axis="y"):
    """Format a ready-to-paste [input_shaper] block using Kalico's smoother contract."""
    ax = axis.lower()
    coeffs_str = ", ".join("%.12g" % (c,) for c in result.coeffs_desc)
    lines = [
        "# Phase 2B Convex High-Damping Asymmetric Smoother",
        "#   mode=%s  signed=%s  f_n=%.2f Hz  zeta=%.3f  window=%.3f T"
        % (
            result.mode,
            result.signed,
            result.freq_hz,
            result.damping_ratio,
            result.window_alpha,
        ),
        "#   band=[%+.1f%%, %+.1f%%]  mu2=%.3f ms^2  L1=%.3f  maxV_eff=%.2f%%"
        % (
            result.spec.band_low * 100.0,
            result.spec.band_high * 100.0,
            result.mu2_ms2,
            result.l1_norm,
            result.max_vib_eff * 100.0,
        ),
        "# Revert in 1 line: shaper_type_%s: smooth_mzv" % (ax,),
        "[input_shaper]",
        "shaper_type_%s: smoother" % (ax,),
        "smooth_time_%s: %.9f" % (ax, result.smooth_time),
        "coeffs_%s: %s" % (ax, coeffs_str),
    ]
    return "\n".join(lines)


def _build_arg_parser():
    p = argparse.ArgumentParser(
        description=(
            "Offline convex minimax LP C^2 polynomial smoother generator for "
            "Kalico (Phase 2B)."
        )
    )
    p.add_argument(
        "--mode",
        choices=("host_only", "kv_nn", "kv_signed"),
        default="host_only",
        help="Smoother profile (default: host_only 0.90T NN).",
    )
    p.add_argument(
        "--freq",
        type=float,
        default=0.0,
        help="Nominal resonant frequency in Hz (auto-detected if --adxl-csv given).",
    )
    p.add_argument(
        "--damping",
        type=float,
        default=DEFAULT_DAMPING_RATIO,
        help="Effective damping ratio zeta_eff (default: 0.18).",
    )
    p.add_argument(
        "--band-low",
        type=float,
        default=DEFAULT_BAND_LOW,
        help="Lower relative frequency shift (default: -0.06 = -6%%).",
    )
    p.add_argument(
        "--band-high",
        type=float,
        default=DEFAULT_BAND_HIGH,
        help="Upper relative frequency shift (default: +0.03 = +3%%).",
    )
    p.add_argument(
        "--window-alpha",
        type=float,
        default=None,
        help="Window duration in belt periods T = 1/f_n (overrides mode default).",
    )
    p.add_argument(
        "--max-l1",
        type=float,
        default=KV_SIGNED_MAX_L1,
        help="Max L1 norm for kv_signed mode (default: 1.30).",
    )
    p.add_argument(
        "--degree",
        type=int,
        default=10,
        help="Polynomial degree in [6, 11] (default: 10 -> 11 coeffs).",
    )
    p.add_argument(
        "--notch",
        type=float,
        nargs="*",
        default=[],
        help="Optional opt-in secondary notch frequencies in Hz (OFF by default).",
    )
    p.add_argument(
        "--adxl-csv",
        type=str,
        default=None,
        help="Optional Klipper resonances_*.csv or 2-col freq,psd CSV.",
    )
    p.add_argument(
        "--axis",
        type=str,
        default="y",
        choices=("x", "y"),
        help="Target printer axis for config output & ADXL column (default: y).",
    )
    p.add_argument(
        "--json",
        action="store_true",
        help="Output machine-readable JSON instead of printer.cfg snippet.",
    )
    return p


def main(argv=None):
    args = _build_arg_parser().parse_args(argv)
    frf_freqs = ()
    frf_psd = ()
    freq_hz = args.freq
    if args.adxl_csv:
        frf_freqs, frf_psd, peak_freq = load_adxl_frf_csv(
            args.adxl_csv, axis=args.axis
        )
        if freq_hz <= 0.0:
            freq_hz = peak_freq
    if freq_hz <= 0.0:
        raise SystemExit("Provide --freq <Hz> or --adxl-csv <path>.")

    common = dict(
        damping_ratio=args.damping,
        band_low=args.band_low,
        band_high=args.band_high,
        degree=args.degree,
        notch_freqs_hz=tuple(args.notch),
        frf_freqs_hz=frf_freqs,
        frf_psd=frf_psd,
    )
    if args.window_alpha is not None:
        common["window_alpha"] = args.window_alpha

    if args.mode == "host_only":
        result = design_host_only_smoother(freq_hz, **common)
    elif args.mode == "kv_nn":
        result = design_kv_nn_smoother(freq_hz, **common)
    else:
        result = design_kv_signed_smoother(
            freq_hz, max_l1=args.max_l1, **common
        )

    if args.json:
        payload = {
            "mode": result.mode,
            "signed": result.signed,
            "freq_hz": result.freq_hz,
            "damping_ratio": result.damping_ratio,
            "window_alpha": result.window_alpha,
            "smooth_time": result.smooth_time,
            "coeffs_desc": result.coeffs_desc,
            "coeffs_asc": result.coeffs_asc,
            "area": result.area,
            "mean_tau": result.mean_tau,
            "t_offs": result.t_offs,
            "mu2_tau": result.mu2_tau,
            "mu2_ms2": result.mu2_ms2,
            "l1_norm": result.l1_norm,
            "max_vib_raw": result.max_vib_raw,
            "max_vib_eff": result.max_vib_eff,
        }
        print(json.dumps(payload, indent=2))
    else:
        print(format_kalico_config(result, axis=args.axis))
    return 0


if __name__ == "__main__":
    sys.exit(main())
