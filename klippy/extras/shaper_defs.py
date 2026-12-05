# Definitions of the supported input shapers
#
# Copyright (C) 2020-2023  Dmitry Butyugin <dmbutyugin@google.com>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import collections
import math

def _load_printdb_shaper_constants():
    """Load input-shaping physics constants from PrintDB if installed."""
    try:
        import printdb
        db = printdb.open()
        ref = db.get("references/dynamics/input-shaping-zv-mzv-ei")
        consts = ref.data.get("constants", {})
        v_tol = float(consts.get("ei_tolerable_vibration", 0.05))
        damping = float(consts.get("default_damping_ratio", 0.1))
        return 1.0 / v_tol, damping
    except Exception:
        return 20.0, 0.1


SHAPER_VIBRATION_REDUCTION, DEFAULT_DAMPING_RATIO = (
    _load_printdb_shaper_constants()
)

InputShaperCfg = collections.namedtuple(
    "InputShaperCfg", ("name", "init_func", "min_freq")
)
InputSmootherCfg = collections.namedtuple(
    "InputSmootherCfg", ("name", "init_func", "min_freq")
)
CornerMoments = collections.namedtuple(
    "CornerMoments",
    ("h1", "h2_pos", "h2_neg", "mu2", "w_max", "max_impulse_weight"),
)
ZERO_CORNER_MOMENTS = CornerMoments(0.0, 0.0, 0.0, 0.0, 0.0, 0.0)


def get_none_shaper():
    return ([], [])


def get_zv_shaper(shaper_freq, damping_ratio):
    df = math.sqrt(1.0 - damping_ratio**2)
    K = math.exp(-damping_ratio * math.pi / df)
    t_d = 1.0 / (shaper_freq * df)
    A = [1.0, K]
    T = [0.0, 0.5 * t_d]
    return (A, T)


def get_zvd_shaper(shaper_freq, damping_ratio):
    df = math.sqrt(1.0 - damping_ratio**2)
    K = math.exp(-damping_ratio * math.pi / df)
    t_d = 1.0 / (shaper_freq * df)
    A = [1.0, 2.0 * K, K**2]
    T = [0.0, 0.5 * t_d, t_d]
    return (A, T)


def get_mzv_shaper(shaper_freq, damping_ratio):
    df = math.sqrt(1.0 - damping_ratio**2)
    K = math.exp(-0.75 * damping_ratio * math.pi / df)
    t_d = 1.0 / (shaper_freq * df)

    a1 = 1.0 - 1.0 / math.sqrt(2.0)
    a2 = (math.sqrt(2.0) - 1.0) * K
    a3 = a1 * K * K

    A = [a1, a2, a3]
    T = [0.0, 0.375 * t_d, 0.75 * t_d]
    return (A, T)


def get_ei_shaper(shaper_freq, damping_ratio):
    v_tol = 1.0 / SHAPER_VIBRATION_REDUCTION  # vibration tolerance
    df = math.sqrt(1.0 - damping_ratio**2)
    t_d = 1.0 / (shaper_freq * df)
    dr = damping_ratio

    a1 = (0.24968 + 0.24961 * v_tol) + (
        (0.80008 + 1.23328 * v_tol) + (0.49599 + 3.17316 * v_tol) * dr
    ) * dr
    a3 = (0.25149 + 0.21474 * v_tol) + (
        (-0.83249 + 1.41498 * v_tol) + (0.85181 - 4.90094 * v_tol) * dr
    ) * dr
    a2 = 1.0 - a1 - a3

    t2 = (
        0.4999
        + (
            ((0.46159 + 8.57843 * v_tol) * v_tol)
            + (
                ((4.26169 - 108.644 * v_tol) * v_tol)
                + ((1.75601 + 336.989 * v_tol) * v_tol) * dr
            )
            * dr
        )
        * dr
    )

    A = [a1, a2, a3]
    T = [0.0, t2 * t_d, t_d]
    return (A, T)


def _get_shaper_from_expansion_coeffs(shaper_freq, damping_ratio, t, a):
    tau = 1.0 / shaper_freq
    T = []
    A = []
    n = len(a)
    k = len(a[0])
    for i in range(n):
        u = t[i][k - 1]
        v = a[i][k - 1]
        for j in range(k - 1):
            u = u * damping_ratio + t[i][k - j - 2]
            v = v * damping_ratio + a[i][k - j - 2]
        T.append(u * tau)
        A.append(v)
    return (A, T)


def get_2hump_ei_shaper(shaper_freq, damping_ratio):
    t = [
        [0.0, 0.0, 0.0, 0.0],
        [0.49890, 0.16270, -0.54262, 6.16180],
        [0.99748, 0.18382, -1.58270, 8.17120],
        [1.49920, -0.09297, -0.28338, 1.85710],
    ]
    a = [
        [0.16054, 0.76699, 2.26560, -1.22750],
        [0.33911, 0.45081, -2.58080, 1.73650],
        [0.34089, -0.61533, -0.68765, 0.42261],
        [0.15997, -0.60246, 1.00280, -0.93145],
    ]
    return _get_shaper_from_expansion_coeffs(shaper_freq, damping_ratio, t, a)


def get_3hump_ei_shaper(shaper_freq, damping_ratio):
    t = [
        [0.0, 0.0, 0.0, 0.0],
        [0.49974, 0.23834, 0.44559, 12.4720],
        [0.99849, 0.29808, -2.36460, 23.3990],
        [1.49870, 0.10306, -2.01390, 17.0320],
        [1.99960, -0.28231, 0.61536, 5.40450],
    ]
    a = [
        [0.11275, 0.76632, 3.29160, -1.44380],
        [0.23698, 0.61164, -2.57850, 4.85220],
        [0.30008, -0.19062, -2.14560, 0.13744],
        [0.23775, -0.73297, 0.46885, -2.08650],
        [0.11244, -0.45439, 0.96382, -1.46000],
    ]
    return _get_shaper_from_expansion_coeffs(shaper_freq, damping_ratio, t, a)


def get_shaper_offset(A, T):
    if not A:
        return 0.0
    return sum([a * t for a, t in zip(A, T)]) / sum(A)


def init_smoother(coeffs, smooth_time, normalize_coeffs):
    if not normalize_coeffs:
        return (list(reversed(coeffs)), smooth_time)
    inv_t_sm = inv_t_sm_n = 1.0 / smooth_time
    n = len(coeffs)
    c = [0] * n
    for i in range(n - 1, -1, -1):
        c[n - i - 1] = coeffs[i] * inv_t_sm_n
        inv_t_sm_n *= inv_t_sm
    return (c, smooth_time)


def get_none_smoother():
    return ([1.0], 0.0)


# Input smoother is a polynomial function w(t) which is convolved with the input
# trajectory x(t) as x_sm(T) = integral(x(t) * w(T-t) * dt, t=[T-T_sm...T+T_sm])
# to obtain a modified trajectory which has low residual vibrations in a certain
# frequency range. Similar to discrete input shapers, the amplitude of residual
# vibrations of a step input signal can be calculated as
# *) V_c = integral(exp(-zeta * omega * t) * cos(omega_d * t) *
#                   * w(T_sm/2 - t) * dt, t=[0...T_sm])
# *) V_s = integral(exp(-zeta * omega * t) * sin(omega_d * t) *
#                   * w(T_sm/2 - t) * dt, t=[0...T_sm])
# *) V = sqrt(V_c^2 + V_s^)
#
# The input smoothers defined below were calculated and optimized in the Maxima
# algebra system by calculating V(w, T_sm, omega, zeta) in a closed form for
# several (depending on smoother) omega_i, zeta_i pairs and optimizing T_sm,
# omega_i, and zeta_i in order to obtain a polynomial w(t) with a minimal T_sm
# such that w(t) >= 0 and V(omega) <= 0.05 in a certain frequency range.
#
# Additional constraints that were enforced for w(t) during optimization:
# *) integral(w(t) * dt, t=[-T_sm/2...T_sm/2]) = 1
# *) w(-T_sm/2) = w(T_sm/2) = 0
# The first condition ensures unity norm of w(t) and the second one makes the
# input smoothers usable as extruder smoothers (for the ease of synchronization
# of the extruder with the toolhead motion).


def get_zv_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    coeffs = [
        -118.4265334338076,
        5.861885495127615,
        29.52796003014231,
        -1.465471373781904,
        0.01966833207740377,
    ]
    return init_smoother(coeffs, 0.8025 / shaper_freq, normalize_coeffs)


def get_mzv_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    coeffs = [
        -1906.717580206364,
        125.8892756660212,
        698.0200035767849,
        -37.75923018121473,
        -62.18762409216703,
        1.57172781617736,
        1.713117990217123,
    ]
    return init_smoother(coeffs, 0.95625 / shaper_freq, normalize_coeffs)


def get_ei_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    coeffs = [
        -1797.048868963208,
        120.5310596109878,
        669.6653197989012,
        -35.71975707450795,
        -62.49388325512682,
        1.396748042940248,
        1.848276903900512,
    ]
    return init_smoother(coeffs, 1.06625 / shaper_freq, normalize_coeffs)


def get_2hump_ei_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    coeffs = [
        -22525.88434486782,
        2524.826047114184,
        10554.22832043971,
        -1051.778387878068,
        -1475.914693073253,
        121.2177946817349,
        57.95603221424528,
        -4.018706414213658,
        0.8375784787864095,
    ]
    return init_smoother(coeffs, 1.14875 / shaper_freq, normalize_coeffs)


def get_si_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    coeffs = [
        -6186.76006449789,
        1206.747198930197,
        2579.985143622855,
        -476.8554763069169,
        -295.546608490564,
        52.69679971161049,
        4.234582468800491,
        -2.226157642004671,
        1.267781046297883,
    ]
    return init_smoother(coeffs, 1.245 / shaper_freq, normalize_coeffs)


def get_zvd_ei_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    coeffs = [
        -18835.07746719777,
        1914.349309746547,
        8786.608981369287,
        -807.3061869131075,
        -1209.429748155012,
        96.48879052981883,
        43.1595785340444,
        -3.577268915175282,
        1.083220648523371,
    ]
    return init_smoother(coeffs, 1.475 / shaper_freq, normalize_coeffs)


FLATNESS_WINDOW_ALPHA = 0.70
FLATNESS_WINDOW_ALPHA_MIN = 0.30
FLATNESS_WINDOW_ALPHA_MAX = 1.50
FLATNESS_ZVD_WINDOW_ALPHA = 1.18
FLATNESS_EI_SPLIT_RATIO = 1.16  # f1 = f / 1.16, f2 = f * 1.16 -> <4.5% PRV across +/-20%


def _poly_deriv_asc(coeffs):
    """Differentiate a polynomial in ascending powers [c0, c1, ...]."""
    return [coeffs[i] * i for i in range(1, len(coeffs))]


def _flatness_zvd_base_bell_asc():
    """Normalized degree-10 bell w0(tau) = (693/256)*(1 - 4*tau^2)^5 (ascending)."""
    scale = 693.0 / 256.0
    return [
        scale * 1.0,
        0.0,
        scale * (-20.0),
        0.0,
        scale * 160.0,
        0.0,
        scale * (-640.0),
        0.0,
        scale * 1280.0,
        0.0,
        scale * (-1024.0),
    ]


def flatness_window_alpha(window_alpha=None):
    """Smoothing window of ``smooth_flatness`` in belt periods (default 0.70).

    The belt-stretch pre-lead makes the motor-side kernel cancel the belt
    resonance whatever the window, so the window can be traded: shorter rounds
    corners less but lets more of a belt-frequency error through as ringing and
    raises the motor acceleration (kernel L1 norm). See usable_accel.py.
    """
    if window_alpha is None:
        return FLATNESS_WINDOW_ALPHA
    window_alpha = float(window_alpha)
    if not (FLATNESS_WINDOW_ALPHA_MIN <= window_alpha <= FLATNESS_WINDOW_ALPHA_MAX):
        raise ValueError(
            "smooth_flatness window must be between %.2f and %.2f belt periods"
            % (FLATNESS_WINDOW_ALPHA_MIN, FLATNESS_WINDOW_ALPHA_MAX)
        )
    return window_alpha


def get_flatness_bell_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True,
    window_alpha=None
):
    """Pure C2-smooth sextic bell w0(tau) = (35/16)*(1 - 4*tau^2)^3.

    Represents the exact toolhead/nozzle trajectory produced by
    ``get_flatness_smoother`` after passing through the belt plant ``G(s)``,
    without the motor-side belt-stretch pre-lead. Used for extruder
    synchronization so pressure advance tracks the physical nozzle.
    """
    scale = 35.0 / 16.0
    # Descending powers of tau = u / t_sm (tau^6 .. tau^0)
    coeffs = [
        scale * (-64.0),
        0.0,
        scale * 48.0,
        0.0,
        scale * (-12.0),
        0.0,
        scale * 1.0,
    ]
    return init_smoother(
        coeffs, flatness_window_alpha(window_alpha) / shaper_freq,
        normalize_coeffs
    )


def get_flatness_smoother(
    shaper_freq, damping_ratio=None, normalize_coeffs=True, window_alpha=None
):
    """C4 snap-limited differential-flatness polynomial smoother.

    Applies the exact flexible-belt inverse operator
    ``(1 + (2*zeta/omega_n)*d/dt + (1/omega_n^2)*d^2/dt^2)`` to a C2-smooth
    sextic bell ``w0(tau) = (35/16)*(1 - 4*tau^2)^3`` on ``tau in [-1/2, 1/2]``
    with window ``t_sm = 0.70 / shaper_freq``. Because ``w0`` and its first two
    derivatives vanish at the window endpoints, the combined kernel cancels the
    primary belt resonance and pre-leads inertial belt stretch with ~37% less
    corner rounding than ``smooth_mzv`` (1.0x accel on normal moves; up to
    1.17x L1 peak on rapid short zig-zags).

    ``window_alpha`` replaces the 0.70 window (in belt periods); see
    ``flatness_window_alpha()``.
    """
    alpha = flatness_window_alpha(window_alpha)
    zeta = 0.05 if damping_ratio is None else float(damping_ratio)
    scale = 35.0 / 16.0
    inv_w2 = 1.0 / ((2.0 * math.pi * alpha) ** 2)
    damp_c = zeta / (math.pi * alpha)
    # Descending powers of tau = u / t_sm (tau^6 .. tau^0)
    coeffs = [
        scale * (-64.0),
        scale * (-384.0 * damp_c),
        scale * (48.0 - 1920.0 * inv_w2),
        scale * (192.0 * damp_c),
        scale * (-12.0 + 576.0 * inv_w2),
        scale * (-24.0 * damp_c),
        scale * (1.0 - 24.0 * inv_w2),
    ]
    return init_smoother(coeffs, alpha / shaper_freq, normalize_coeffs)


def get_flatness_stretch_kernel(
    shaper_freq, normalize_coeffs=True, window_alpha=None
):
    """The belt-stretch term of ``smooth_flatness`` on its own.

    ``(1 / omega_n^2) * d^2/dt^2`` applied to the sextic bell, as polynomial
    coefficients over the same window as ``get_flatness_smoother``. It
    integrates to zero: convolved with a trajectory it gives
    ``acceleration / omega_n^2``, the belt stretch, in position units. The
    step generator adds a share of it that follows a belt-frequency map (see
    belt_frequency_map.py); the kernel's area must not be normalised.
    """
    alpha = flatness_window_alpha(window_alpha)
    scale = 35.0 / 16.0
    inv_w2 = 1.0 / ((2.0 * math.pi * alpha) ** 2)
    # Descending powers of tau = u / t_sm (tau^4 .. tau^0)
    coeffs = [
        scale * (-1920.0 * inv_w2),
        0.0,
        scale * (576.0 * inv_w2),
        0.0,
        scale * (-24.0 * inv_w2),
    ]
    return init_smoother(coeffs, alpha / shaper_freq, normalize_coeffs)


def get_flatness_zvd_nozzle_smoother(
    shaper_freq, damping_ratio=None, normalize_coeffs=True
):
    """Exact physical nozzle kernel L(D) * w0_10(tau) for smooth_flatness_zvd.

    Passing ``smooth_flatness_zvd`` (``L(D)^2 * w0_10``) through the belt plant
    ``G(s) = 1 / L(s)`` yields ``L(D) * w0_10(tau)``. At ``alpha = 1.18`` this
    degree-10 kernel is strictly non-negative with C2-smooth zero endpoints,
    making it the exact extruder-synchronization kernel for pressure advance.
    """
    alpha = FLATNESS_ZVD_WINDOW_ALPHA
    zeta = 0.05 if damping_ratio is None else float(damping_ratio)
    c1 = zeta / (math.pi * alpha)
    c2 = 1.0 / ((2.0 * math.pi * alpha) ** 2)
    p0 = _flatness_zvd_base_bell_asc()
    p1 = _poly_deriv_asc(p0)
    p2 = _poly_deriv_asc(p1)
    asc = [0.0] * len(p0)
    for weight, poly in ((1.0, p0), (c1, p1), (c2, p2)):
        for i, v in enumerate(poly):
            asc[i] += weight * v
    return init_smoother(asc[::-1], alpha / shaper_freq, normalize_coeffs)


def get_flatness_dual_smoother(
    freq1,
    freq2,
    damping_ratio1=None,
    damping_ratio2=None,
    normalize_coeffs=True,
):
    """Degree-10 dual-mode differential-flatness smoother L1(D)*L2(D)*w0_10(tau).

    Simultaneously places exact transmission zeros at two distinct resonant
    modes (``freq1`` and ``freq2``, e.g., primary Y belt resonance plus
    off-center gantry racking, or split EI-style zeros for +/-20% bed-wide
    robustness) within 11 polynomial coefficients compatible with
    ``chelper/integrate.c``.
    """
    f1 = float(freq1)
    f2 = float(freq2)
    z1 = 0.05 if damping_ratio1 is None else float(damping_ratio1)
    z2 = z1 if damping_ratio2 is None else float(damping_ratio2)
    f_geo = math.sqrt(f1 * f2)
    t_sm = FLATNESS_ZVD_WINDOW_ALPHA / f_geo
    w1 = 2.0 * math.pi * f1 * t_sm
    w2 = 2.0 * math.pi * f2 * t_sm
    a1, a2 = 2.0 * z1 / w1, 1.0 / (w1 * w1)
    b1, b2 = 2.0 * z2 / w2, 1.0 / (w2 * w2)
    p0 = _flatness_zvd_base_bell_asc()
    p1 = _poly_deriv_asc(p0)
    p2 = _poly_deriv_asc(p1)
    p3 = _poly_deriv_asc(p2)
    p4 = _poly_deriv_asc(p3)
    weights = (1.0, a1 + b1, a2 + b2 + a1 * b1, a1 * b2 + a2 * b1, a2 * b2)
    asc = [0.0] * len(p0)
    for weight, poly in zip(weights, (p0, p1, p2, p3, p4)):
        for i, v in enumerate(poly):
            asc[i] += weight * v
    return init_smoother(asc[::-1], t_sm, normalize_coeffs)


def get_flatness_zvd_smoother(
    shaper_freq, damping_ratio=None, normalize_coeffs=True
):
    """Robust degree-10 ZVD-equivalent differential-flatness smoother.

    Applies the squared inverse belt operator ``L(D)^2`` (4th-order) to the
    normalized degree-10 bell ``w0(tau) = (693/256)*(1 - 4*tau^2)^5`` over
    ``t_sm = 1.18 / shaper_freq`` (11 coefficients, fitting natively in
    ``chelper/integrate.c``). Places a double zero at ``shaper_freq``
    (``V(w_n) = 0`` and ``dV/dw = 0``), holding residual vibration below ~3.0%
    across a +/-12.3% AWD CoreXY corner-to-center frequency shift with low
    peak-acceleration overhead (L1 ~= 1.13).
    """
    return get_flatness_dual_smoother(
        shaper_freq,
        shaper_freq,
        damping_ratio1=damping_ratio,
        damping_ratio2=damping_ratio,
        normalize_coeffs=normalize_coeffs,
    )


def get_flatness_ei_smoother(
    shaper_freq, damping_ratio=None, normalize_coeffs=True
):
    """Ultra-wide degree-10 EI-style split-zero differential-flatness smoother.

    Splits the two zero pairs to ``shaper_freq / 1.16`` and
    ``shaper_freq * 1.16`` over the same ``t_sm = 1.18 / shaper_freq`` window
    as ``smooth_flatness_zvd`` (lower peak accel L1 ~= 1.09), holding residual
    vibration below ~4.5% across a full +/-20% frequency span (ideal for wide
    bed-shift machines or Y-axis primary + gantry-racking split peaks).
    """
    return get_flatness_dual_smoother(
        shaper_freq / FLATNESS_EI_SPLIT_RATIO,
        shaper_freq * FLATNESS_EI_SPLIT_RATIO,
        damping_ratio1=damping_ratio,
        damping_ratio2=damping_ratio,
        normalize_coeffs=normalize_coeffs,
    )


# Phase 2B Convex High-Damping (zeta_eff = 0.18) + Asymmetric (-6% / +3%)
# C^2 polynomial smoothers synthesized offline by klippy/extras/convex_smoother.py.
# Pure-Python at runtime (no scipy dependency); 1-line enable/revert via
# `shaper_type_<axis>: smooth_convex | smooth_convex_kv | smooth_convex_kv_signed`
# <-> `smooth_mzv`.
CONVEX_HOST_ONLY_WINDOW_ALPHA = 0.90
CONVEX_KV_NN_WINDOW_ALPHA = 0.55
CONVEX_KV_SIGNED_WINDOW_ALPHA = 0.65


def get_convex_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    """Host-only C^2 convex smoother for high-damping FOC (zeta=0.18, -6%/+3%).

    Non-negative (L1 = 1.0) degree-10 kernel over ``t_sm = 0.90 / shaper_freq``
    with < 4.0% residual vibration across [-6%, +3%] at zeta = 0.18 and ~21%
    lower 2nd moment mu_2 than ``smooth_mzv`` (no KV stretch inverse required).
    """
    coeffs = [
        -58745.701501149204,
        2493.6661647885003,
        43369.72334038464,
        -1681.4721706412452,
        -10507.239400018861,
        325.97931618524626,
        795.7991569244692,
        -3.5677613966709236,
        8.97708271158223,
        -2.949647702345783,
        0.14976496345833698,
    ]
    return init_smoother(
        coeffs, CONVEX_HOST_ONLY_WINDOW_ALPHA / shaper_freq, normalize_coeffs
    )


def get_convex_kv_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    """KV-paired non-negative C^2 convex smoother (0.55 T, zeta=0.18, -6%/+3%).

    Designed to pair with a causal 1-pole Kelvin-Voigt belt-stretch inverse.
    Non-negative (L1 = 1.0) degree-10 kernel with ~1.7-2.0x lower 2nd moment
    mu_2 than the baseline sextic bell at 0.60-0.65 T.
    """
    coeffs = [
        -22633.869408054357,
        -8210.257912360166,
        20403.88131550414,
        6914.572084545328,
        -7007.578316683622,
        -2107.082346273934,
        1140.770339207157,
        270.20002680722837,
        -89.63905556834646,
        -11.826228910550062,
        3.0057555949359367,
    ]
    return init_smoother(
        coeffs, CONVEX_KV_NN_WINDOW_ALPHA / shaper_freq, normalize_coeffs
    )


def get_convex_kv_signed_smoother(
    shaper_freq, damping_ratio_unused=None, normalize_coeffs=True
):
    """KV-paired signed C^2 convex smoother (0.65 T, L1 <= 1.30, zeta=0.18).

    Designed to pair with a causal 1-pole Kelvin-Voigt belt-stretch inverse.
    Bounded-L1 (L1 ~= 1.30) degree-10 kernel shrinking 2nd moment mu_2 by
    ~2.2-2.6x vs baseline sextic bell while holding asymmetric [-6%, +3%]
    mismatch vibration <= 7.2% without corner overshoot.
    """
    coeffs = [
        63714.27151931776,
        -23439.235432042682,
        -53012.88980984306,
        19232.477838670522,
        15751.344184694733,
        -5634.645091986883,
        -1889.0293847233036,
        676.1851657453869,
        60.02390523490523,
        -25.828926009976676,
        1.804239889740632,
    ]
    return init_smoother(
        coeffs, CONVEX_KV_SIGNED_WINDOW_ALPHA / shaper_freq, normalize_coeffs
    )


# Inverse-model ("differential flatness") smoothers pre-lead the motor by the
# predicted belt stretch, so the kernel sent to the motor is not the kernel the
# toolhead follows. If the belt model holds, the toolhead follows the kernels
# below (motor kernel passed through the belt plant G(s) = 1 / L(s)); the
# extruder is synchronised to them. Do not use them to compare corner
# smoothing with a conventional smoother: the belt narrows what the toolhead
# does for every kernel by the same 2 / omega_b^2 of second moment, so the
# motor-side kernels are the like-for-like comparison.
INVERSE_MODEL_SMOOTHERS = {
    "smooth_flatness": get_flatness_bell_smoother,
    "smooth_flatness_zvd": get_flatness_zvd_nozzle_smoother,
    "smooth_flatness_ei": get_flatness_zvd_nozzle_smoother,
}

# Belt-frequency error (as a +/- fraction of the tuned frequency) each
# inverse-model smoother is designed to absorb: about 5-7% for the single
# zero pair, <3% residual vibration across +/-12.3% for the double zero and
# <4.5% across +/-20% for the split zeros (see get_flatness_*_smoother()).
SMOOTHER_ROBUST_BAND = {
    "smooth_flatness": 0.05,
    "smooth_flatness_zvd": 0.123,
    "smooth_flatness_ei": 0.20,
}

# Default belt-frequency spread across the bed assumed when scoring
# inverse-model smoothers. An exact zero is only as good as the frequency it is
# placed at, so these kernels are scored on their worst case over the spread
# instead of at the measured peak alone.
#
# 5% is a round figure above what a belt-length model gives for a 300 mm
# CoreXY (PrintSim's belt branches with the motors and frame in series): about
# +/-3.5% for AWD on open-loop steppers, +/-4.4% for AWD with the rotor held
# (FOC), +/-2% for 2WD, and +/-5.5% for AWD if the belt were the only thing
# that gives. It was +/-12.3% before, from a belt-only estimate with shorter
# fixed runs. No measured bed map backs either figure: set FREQ_SPREAD /
# BED_SPREAD from a measurement where there is one.
DEFAULT_INVERSE_MODEL_FREQ_SPREAD = 0.05


def get_nozzle_smoother(
    name, shaper_freq, damping_ratio=None, normalize_coeffs=True
):
    """Toolhead-side kernel of an inverse-model smoother, or None.

    Returns None for conventional shapers and smoothers, whose kernel is
    scored as-is.
    """
    func = INVERSE_MODEL_SMOOTHERS.get(name.lower())
    if func is None:
        return None
    return func(shaper_freq, damping_ratio, normalize_coeffs=normalize_coeffs)


def get_smoother_l1_norm(C, t_sm, normalized=True, steps=2000):
    """L1 norm of a smoother kernel relative to its integral (>= 1.0).

    This bounds the motor-side acceleration (and so the inertial motor
    torque) relative to the commanded toolhead acceleration: 1.0 for a
    non-negative kernel, about 1.09-1.17 for the inverse-model smoothers,
    whose negative lobes are the belt-stretch pre-lead.
    """
    if not C or t_sm <= 0.0:
        return 1.0
    half = 0.5 * t_sm if normalized else 0.5
    h = 2.0 * half / steps
    total = total_abs = 0.0
    for i in range(steps + 1):
        u = -half + i * h
        w = 0.0
        for c in reversed(C):
            w = w * u + c
        weight = 0.5 if i in (0, steps) else 1.0
        total += weight * w
        total_abs += weight * abs(w)
    if total == 0.0:
        return 1.0
    return max(1.0, total_abs / abs(total))


def get_smoother_offset(C, t_sm, normalized=True):
    int_t0 = int_t1 = 0.0
    if normalized:
        for i, c in enumerate(C):
            if i & 1:
                int_t1 += c * t_sm ** (i + 2) / (2 ** (i + 1) * (i + 2))
            else:
                int_t0 += c * t_sm ** (i + 1) / (2**i * (i + 1))
    else:
        for i, c in enumerate(C):
            if i & 1:
                int_t1 += c / (2 ** (i + 1) * (i + 2))
            else:
                int_t0 += c / (2**i * (i + 1))
        int_t1 *= t_sm
    return int_t1 / int_t0


def calc_shaper_corner_moments(A, T):
    """Return motor-side CornerMoments for a discrete input shaper (A, T)."""
    if not A or not T or len(A) != len(T):
        return ZERO_CORNER_MOMENTS
    total = sum(A)
    if total <= 0.0:
        return ZERO_CORNER_MOMENTS
    inv_total = 1.0 / total
    t_offs = sum(a * t for a, t in zip(A, T)) * inv_total
    h1_pos = h1_neg = h2_pos = h2_neg = 0.0
    max_abs_a = 0.0
    for a, t in zip(A, T):
        abs_a = abs(a)
        if abs_a > max_abs_a:
            max_abs_a = abs_a
        tau = t - t_offs
        if tau >= 0.0:
            h1_pos += a * tau
            h2_pos += a * tau * tau
        else:
            h1_neg += a * (-tau)
            h2_neg += a * tau * tau
    h1 = max(0.0, 0.5 * (h1_pos + h1_neg) * inv_total)
    h2_pos = max(0.0, 0.5 * h2_pos * inv_total)
    h2_neg = max(0.0, 0.5 * h2_neg * inv_total)
    mu2 = 2.0 * (h2_pos + h2_neg)
    return CornerMoments(
        h1, h2_pos, h2_neg, mu2, 0.0, max_abs_a * inv_total
    )


def _poly_power_integral(C, lo, hi, m):
    """Exact integral int_{lo}^{hi} u^m * sum_k C[k] u^k du."""
    total = 0.0
    for k, c in enumerate(C):
        if c == 0.0:
            continue
        p = k + m + 1
        total += c * (hi**p - lo**p) / float(p)
    return total


def calc_smoother_corner_moments(C, t_sm, normalized=True, w_max_steps=128):
    """Return motor-side CornerMoments for a polynomial input smoother."""
    if not C or t_sm <= 0.0:
        return ZERO_CORNER_MOMENTS
    half = 0.5 * t_sm if normalized else 0.5
    scale_t = 1.0 if normalized else float(t_sm)
    area = _poly_power_integral(C, -half, half, 0)
    if abs(area) <= 1e-18:
        return ZERO_CORNER_MOMENTS
    inv_area = 1.0 / area
    u0 = _poly_power_integral(C, -half, half, 1) * inv_area
    if u0 < -half:
        u0 = -half
    elif u0 > half:
        u0 = half

    # Past (u in [u0, half]) -> tau = (u - u0) * scale_t >= 0 (incoming decel)
    p0 = _poly_power_integral(C, u0, half, 0)
    p1 = _poly_power_integral(C, u0, half, 1)
    p2 = _poly_power_integral(C, u0, half, 2)
    # Future (u in [-half, u0]) -> tau = (u - u0) * scale_t <= 0 (outgoing accel)
    n0 = _poly_power_integral(C, -half, u0, 0)
    n1 = _poly_power_integral(C, -half, u0, 1)
    n2 = _poly_power_integral(C, -half, u0, 2)

    h1 = max(0.0, ((p1 - u0 * p0) * inv_area) * scale_t)
    h2_pos = (
        0.5 * ((p2 - 2.0 * u0 * p1 + u0 * u0 * p0) * inv_area) * (scale_t**2)
    )
    h2_neg = (
        0.5 * ((n2 - 2.0 * u0 * n1 + u0 * u0 * n0) * inv_area) * (scale_t**2)
    )
    mu2 = max(0.0, 2.0 * (h2_pos + h2_neg))

    max_abs_w = 0.0
    step = (2.0 * half) / float(w_max_steps)
    for i in range(w_max_steps + 1):
        u = -half + i * step
        w = 0.0
        for c in reversed(C):
            w = w * u + c
        aw = abs(w)
        if aw > max_abs_w:
            max_abs_w = aw
    w_max = max_abs_w / (abs(area) * scale_t)
    return CornerMoments(h1, h2_pos, h2_neg, mu2, w_max, 0.0)


# min_freq for each shaper is chosen to have projected max_accel ~= 1500
INPUT_SHAPERS = [
    InputShaperCfg("zv", get_zv_shaper, min_freq=21.0),
    InputShaperCfg("mzv", get_mzv_shaper, min_freq=23.0),
    InputShaperCfg("zvd", get_zvd_shaper, min_freq=29.0),
    InputShaperCfg("ei", get_ei_shaper, min_freq=29.0),
    InputShaperCfg("2hump_ei", get_2hump_ei_shaper, min_freq=39.0),
    InputShaperCfg("3hump_ei", get_3hump_ei_shaper, min_freq=48.0),
]

# min_freq for each smoother is chosen to have projected max_accel ~= 1000
INPUT_SMOOTHERS = [
    InputSmootherCfg("smooth_zv", get_zv_smoother, min_freq=18.0),
    InputSmootherCfg("smooth_mzv", get_mzv_smoother, min_freq=20.0),
    InputSmootherCfg("smooth_ei", get_ei_smoother, min_freq=21.0),
    InputSmootherCfg("smooth_2hump_ei", get_2hump_ei_smoother, min_freq=21.5),
    InputSmootherCfg("smooth_zvd_ei", get_zvd_ei_smoother, min_freq=26.0),
    InputSmootherCfg("smooth_si", get_si_smoother, min_freq=21.5),
    InputSmootherCfg("smooth_flatness", get_flatness_smoother, min_freq=20.0),
    InputSmootherCfg(
        "smooth_flatness_zvd", get_flatness_zvd_smoother, min_freq=21.5
    ),
    InputSmootherCfg(
        "smooth_flatness_ei", get_flatness_ei_smoother, min_freq=21.5
    ),
    InputSmootherCfg("smooth_convex", get_convex_smoother, min_freq=20.0),
    InputSmootherCfg("smooth_convex_kv", get_convex_kv_smoother, min_freq=20.0),
    InputSmootherCfg(
        "smooth_convex_kv_signed", get_convex_kv_signed_smoother, min_freq=20.0
    ),
]
