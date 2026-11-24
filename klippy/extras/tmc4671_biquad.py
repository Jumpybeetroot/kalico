# TMC4671 biquad filter design utilities
#
# Copyright (C) 2024       Andrew McGregor <andrewmcgr@gmail.com>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
from __future__ import annotations
import math
from typing import NamedTuple, Optional


class BiquadFilter(NamedTuple):
    type: str
    freq: float
    slope: float
    depth_db: Optional[float] = None


TMC_BIQUAD_Q29_SCALE = 1 << 29
TMC_BIQUAD_S32_MIN = -(1 << 31)
TMC_BIQUAD_S32_MAX = (1 << 31) - 1


######################################################################
# Biquad filter utilities
######################################################################

BIQUAD_FILTER_TYPES = ['lpf', 'notch', 'apf']
BIQUAD_FILTER_TARGETS = {
        'flux': 'CONFIG_BIQUAD_F_ENABLE',
        'torque': 'CONFIG_BIQUAD_T_ENABLE',
        'velocity': 'CONFIG_BIQUAD_V_ENABLE',
        'position': 'CONFIG_BIQUAD_X_ENABLE',
}
BIQUAD_COEFF_REGISTERS = {
        'CONFIG_BIQUAD_X_ENABLE': (
            'CONFIG_BIQUAD_X_A_1', 'CONFIG_BIQUAD_X_A_2',
            'CONFIG_BIQUAD_X_B_0', 'CONFIG_BIQUAD_X_B_1', 'CONFIG_BIQUAD_X_B_2',
        ),
        'CONFIG_BIQUAD_V_ENABLE': (
            'CONFIG_BIQUAD_V_A_1', 'CONFIG_BIQUAD_V_A_2',
            'CONFIG_BIQUAD_V_B_0', 'CONFIG_BIQUAD_V_B_1', 'CONFIG_BIQUAD_V_B_2',
        ),
        'CONFIG_BIQUAD_T_ENABLE': (
            'CONFIG_BIQUAD_T_A_1', 'CONFIG_BIQUAD_T_A_2',
            'CONFIG_BIQUAD_T_B_0', 'CONFIG_BIQUAD_T_B_1', 'CONFIG_BIQUAD_T_B_2',
        ),
        'CONFIG_BIQUAD_F_ENABLE': (
            'CONFIG_BIQUAD_F_A_1', 'CONFIG_BIQUAD_F_A_2',
            'CONFIG_BIQUAD_F_B_0', 'CONFIG_BIQUAD_F_B_1', 'CONFIG_BIQUAD_F_B_2',
        ),
}

# Filter design formula from 4671 datasheet
def biquad_lpf_tmc(fs: float, f: float, D: float) -> tuple[float, float, float, float, float, float]:
    """Design a TMC-specific biquad low-pass filter."""
    w0 = 2.0 * math.pi * f / fs
    b2 = b1 = 0.0
    b0 = 1.0
    a2 = 1.0 / (w0**2)
    a1 = 2.0 * D / w0
    a0 = 1.0
    return b0, b1, b2, a0, a1, a2

# Filter design formulae from https://www.w3.org/TR/audio-eq-cookbook/

# Design a biquad low pass filter in canonical form
def biquad_lpf(fs: float, f: float, Q: float) -> tuple[float, float, float, float, float, float]:
    """Design a biquad low pass filter in canonical form."""
    w0 = 2.0 * math.pi * f / fs
    cw0 = math.cos(w0)
    sw0 = math.sin(w0)
    alpha = 0.5 * sw0 / Q
    b1 = 1.0 - cw0
    b0 = b2 = b1 / 2.0
    a0 = 1 + alpha
    a1 = - 2.0 * cw0
    a2 = 1 - alpha
    return b0, b1, b2, a0, a1, a2

# Design a biquad notch filter in canonical form
def biquad_notch(fs: float, f: float, Q: float) -> tuple[float, float, float, float, float, float]:
    """Design a biquad notch filter in canonical form."""
    w0 = 2.0 * math.pi * f / fs
    cw0 = math.cos(w0)
    sw0 = math.sin(w0)
    alpha = 0.5 * sw0 / Q
    b1 = - 2.0 * cw0
    b0 = b2 = 1.0
    a0 = 1 + alpha
    a1 = - 2.0 * cw0
    a2 = 1 - alpha
    return b0, b1, b2, a0, a1, a2

# Design a pre-warped bilinear depth-limited notch filter in canonical form
def biquad_notch_depth(
    fs: float, f: float, Q: float, depth_db: Optional[float] = None
) -> tuple[float, float, float, float, float, float]:
    """Design a pre-warped bilinear depth-limited servo notch filter.

    Discretizes ``H(s) = (s^2 + g*(w0/Q)*s + w0^2) / (s^2 + (w0/Q)*s + w0^2)``
    with ``g = 10^(depth_db/20)`` in ``[0, 1)``, preserving exact unity gain at
    DC and Nyquist and exact attenuation ``depth_db`` at ``f``. Passing
    ``depth_db=None`` produces the infinite-depth notch (``g = 0``).
    """
    if fs <= 0.0:
        raise ValueError(f"sample rate fs ({fs}) must be positive")
    if not (0.0 < f < 0.49 * fs):
        raise ValueError(f"notch frequency f ({f} Hz) must be in (0, {0.49 * fs:.1f}) Hz")
    if Q <= 0.0:
        raise ValueError(f"notch Q ({Q}) must be positive")
    if depth_db is None:
        g = 0.0
    else:
        if depth_db >= 0.0:
            raise ValueError(
                f"notch depth_db ({depth_db}) must be strictly negative (e.g. -12.0)"
            )
        g = 10.0 ** (float(depth_db) / 20.0)

    k = math.tan(math.pi * float(f) / float(fs))
    k2 = k * k
    k_over_q = k / float(Q)
    norm = 1.0 + k_over_q + k2

    b0 = (1.0 + g * k_over_q + k2) / norm
    b1 = 2.0 * (k2 - 1.0) / norm
    b2 = (1.0 - g * k_over_q + k2) / norm
    a0 = 1.0
    a1 = 2.0 * (k2 - 1.0) / norm
    a2 = (1.0 - k_over_q + k2) / norm
    return b0, b1, b2, a0, a1, a2


def validate_tmc_biquad_q29(
    a1: int,
    a2: int,
    b0: int,
    b1: int,
    b2: int,
    *,
    max_pole_radius: float = 0.999,
    min_p1_counts: int = 10000,
    max_dc_err: float = 0.001,
    max_pole_gain: float = 10000.0,
    check_unity_dc: bool = True,
) -> dict[str, float]:
    """Run the 5-point post-quantization stability & noise-gain validator.

    TMC4671 silicon performs zero hardware plausibility checks on Q3.29 biquad
    coefficients (``y[n] = b0*x[n] + b1*x[n-1] + b2*x[n-2] + a1*y[n-1] + a2*y[n-2]``).
    Validates:
      1. Signed 32-bit integer bounds on all five registers.
      2. Exact integer Jury stability on ``P(z) = S*z^2 - a1*z - a2``.
      3. Quantized pole-radius margin ``r_max <= max_pole_radius``.
      4. Minimum ``P(1)`` denominator counts and DC-gain accuracy.
      5. Closed-form internal all-pole gain ceiling ``|1/A|_inf <= max_pole_gain``.
    """
    S = TMC_BIQUAD_Q29_SCALE
    for name, val in (("a1", a1), ("a2", a2), ("b0", b0), ("b1", b1), ("b2", b2)):
        if not isinstance(val, int) or not (TMC_BIQUAD_S32_MIN <= val <= TMC_BIQUAD_S32_MAX):
            raise ValueError(
                f"TMC4671 biquad coefficient {name}={val} out of signed 32-bit range"
            )

    # 2. Exact integer Jury stability criteria for P(z) = S*z^2 - a1*z - a2
    p_plus = S - a1 - a2
    p_minus = S + a1 - a2
    if abs(a2) >= S or p_plus <= 0 or p_minus <= 0:
        raise ValueError(
            f"TMC4671 biquad failed integer Jury stability: "
            f"a1={a1}, a2={a2}, P(1)={p_plus}, P(-1)={p_minus}"
        )

    # 3. Quantized pole-radius guard
    disc = a1 * a1 + 4 * S * a2
    if disc < 0:
        r_max = math.sqrt(-a2 / float(S))
    else:
        r_max = (abs(a1) + math.sqrt(disc)) / (2.0 * S)
    if r_max > max_pole_radius:
        raise ValueError(
            f"TMC4671 biquad quantized pole radius {r_max:.6f} exceeds limit {max_pole_radius}"
        )

    # 4. Minimum P(1) counts & DC-gain drift check
    if p_plus < min_p1_counts:
        raise ValueError(
            f"TMC4671 biquad P(1)={p_plus} counts below minimum {min_p1_counts} "
            "(frequency too low for Q3.29 at current f_PWM)"
        )
    dc_gain = (b0 + b1 + b2) / float(p_plus)
    dc_err = abs(dc_gain - 1.0)
    if check_unity_dc and dc_err > max_dc_err:
        raise ValueError(
            f"TMC4671 biquad quantized DC gain error {dc_err:.6f} exceeds {max_dc_err}"
        )

    # 5. Exact closed-form peak all-pole gain |1 / A(e^{jw})|_inf
    # A(z) = 1 + alpha1*z^-1 + alpha2*z^-2, where alpha1 = -a1/S, alpha2 = -a2/S
    alpha1 = -a1 / float(S)
    alpha2 = -a2 / float(S)

    def _a_mag2(c: float) -> float:
        return (1.0 - alpha2) ** 2 + alpha1 * alpha1 + 2.0 * alpha1 * (1.0 + alpha2) * c + 4.0 * alpha2 * c * c

    candidates = [-1.0, 1.0]
    if alpha2 > 0.0:
        c_star = -alpha1 * (1.0 + alpha2) / (4.0 * alpha2)
        if -1.0 < c_star < 1.0:
            candidates.append(c_star)
    min_a_mag2 = min(_a_mag2(c) for c in candidates)
    if min_a_mag2 <= 0.0:
        raise ValueError("TMC4671 biquad denominator vanishes on unit circle")
    pole_gain_inf = 1.0 / math.sqrt(min_a_mag2)
    if pole_gain_inf > max_pole_gain:
        raise ValueError(
            f"TMC4671 biquad internal all-pole gain |1/A|_inf={pole_gain_inf:.1f} "
            f"exceeds ceiling {max_pole_gain:.1f} (raise f0, lower Q, or keep f_PWM=25kHz)"
        )

    return {
        "r_max": r_max,
        "p1_counts": float(p_plus),
        "dc_err": dc_err,
        "pole_gain_inf": pole_gain_inf,
    }


# Design a biquad allpass filter in canonical form
def biquad_apf(fs: float, f: float, Q: float) -> tuple[float, float, float, float, float, float]:
    """Design a biquad allpass filter in canonical form."""
    w0 = 2.0 * math.pi * f / fs
    cw0 = math.cos(w0)
    sw0 = math.sin(w0)
    alpha = 0.5 * sw0 / Q
    b2 = 1 + alpha
    b1 = - 2.0 * cw0
    b0 = 1 - alpha
    a0 = 1 + alpha
    a1 = - 2.0 * cw0
    a2 = 1 - alpha
    return b0, b1, b2, a0, a1, a2

# Z-transform and normalise a biquad filter, according to TMC
def biquad_Z_tmc(T: float, b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> tuple[float, float, float, float, float, float]:
    """Z-transform and normalise a biquad filter, according to TMC."""
    den = (T**2 - 2*a1 + 4*a2)
    b2z = (b0*(T**2) + 2*b1*T + 4*b2) / den
    b1z = (2*b0*(T**2) - 8*b2) / den
    b0z = (b0*(T**2) - 2*b1*T + 4*b2) / den
    a2z = (T**2 + 2*a1*T + 4*a2) / den
    a1z = (2*(T**2) - 8*a2) / den
    e29 = 2**29
    b0 = round(b0z/(a0) * e29)
    b1 = round(b1z/(a0) * e29)
    b2 = round(b2z/(a0) * e29)
    a1 = round(-a1z/a0 * e29)
    a2 = round(-a2z/a0 * e29)
    # return in the same order as the config registers
    return a1, a2, 0, b0, b1, b2

# Normalise a biquad filter, according to TMC
def biquad_tmc(b0: float, b1: float, b2: float, a0: float, a1: float, a2: float) -> tuple[int, int, int, int, int, int]:
    """Normalise a biquad filter, according to TMC."""
    e29 = 2**29
    b0 = round(b0/(a0) * e29)
    b1 = round(b1/(a0) * e29)
    b2 = round(b2/(a0) * e29)
    a1 = round(-a1/a0 * e29)
    a2 = round(-a2/a0 * e29)
    # return in the same order as the config registers
    return a1, a2, 0, b0, b1, b2
