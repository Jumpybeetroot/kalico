# Shadow-mode TMC4671 online Iq batch RLS belt-creep estimator
#
# Phase 5C of the Dual-Ouroboros + Kalico modular build plan:
# standalone pure-Python Kalico extra estimating fractional belt frequency
# drift and rail friction offset from motor-side Iq_resid = Iq_meas - Iq_FF
# during acceleration transients, with zero numpy/scipy dependency, zero MCU
# edits, and 1-line revert by commenting out [tmc4671_rls_drift].
#
# Isolation Rule #4 (Shadow Mode Before Closed Loop):
# `auto_trim` MUST default to `False` (log/status-only shadow mode; never
# mutates input_shaper or belt_frequency_map unless explicitly enabled by
# the user after soak-testing against BELT_FREQUENCY_CHECK).
#
# Safety gates:
# - `deadband_pct = 1.5`: ignores estimated drift within +/-1.5% so the
#   estimator never chases encoder quantization buzz.
# - `max_trim_pct = 8.0`: hard clamp at +/-8.0% on proposed/applied trim.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[tmc4671_rls_drift]``: shadow-mode online Iq RLS belt-creep estimator.

Monitors per-motor torque current residuals ``Iq_resid = Iq_meas - Iq_FF``
from existing ``[tmc4671_sync]`` telemetry without modifying
``tmc4671_sync.py`` or writing any TMC4671 registers.

Physical model
--------------
When true belt stiffness ``k_true = k_nom * (1 + df_frac)^2`` shifts from
its nominal value ``k_nom = m_axis * (2*pi*f_nom)^2``, the uncompensated
belt-stretch force during an acceleration transient ``a`` produces a
residual motor current proportional to ``df_frac * m_axis * a``:

    dIq_belt_ma ~= (0.02 * m_axis_kg * r_p_m / (motors * kt_nm_per_a))
                   * accel_mm_s2 * coupling_gain * df_pct

Simultaneously, unmodeled rail Coulomb friction contributes
``fric_ma * tanh(vel_mm_s / v0)`` and ADC/preload offset contributes a DC
``bias_ma``. A pure-Python 3-parameter Recursive Least Squares (RLS)
estimator with exponential forgetting factor ``lambda_`` separates
``[df_frac, fric_ma, bias_ma]`` online over move batches.

Config example (1-line revert: comment out the section or set ``enabled: False``)::

    [tmc4671_rls_drift]
    # Strictly shadow-mode by default (never mutates shaper or belt map)
    auto_trim: False
    deadband_pct: 1.5
    max_trim_pct: 8.0
    forgetting_factor: 0.995
    min_updates: 10
    min_accel_mm_s2: 2000.0
    sample_rate_hz: 200.0
    f_nom_x_hz: 172.5
    f_nom_y_hz: 111.2
    m_x_kg: 0.204
    m_y_kg: 0.717
    pulley_radius_mm: 6.3662
    kt_nm_per_a: 0.1556
    motors_per_axis: 4
    enabled: True
"""

import logging
import math


DEFAULT_AUTO_TRIM = False
DEFAULT_DEADBAND_PCT = 1.5
DEFAULT_MAX_TRIM_PCT = 8.0
DEFAULT_FORGETTING_FACTOR = 0.995
DEFAULT_MIN_UPDATES = 10
DEFAULT_MIN_ACCEL_MM_S2 = 2000.0
DEFAULT_VEL_TANH_MM_S = 5.0
DEFAULT_SAMPLE_RATE_HZ = 200.0
DEFAULT_CURRENT_SCALE_MA_LSB = 1.272

# Dual-Ouroboros Trident 300 AWD reference physical defaults
DEFAULT_F_NOM_X_HZ = 172.5
DEFAULT_F_NOM_Y_HZ = 111.2
DEFAULT_M_X_KG = 0.204
DEFAULT_M_Y_KG = 0.717
DEFAULT_PULLEY_RADIUS_MM = 6.3662
DEFAULT_KT_NM_PER_A = 0.1556
DEFAULT_MOTORS_PER_AXIS = 4
DEFAULT_COUPLING_GAIN = 1.0

# Initial RLS diagonal covariance priors for [df_frac, fric_ma, bias_ma]
_INIT_P_DF = 1.0e-3
_INIT_P_FRIC = 100.0
_INIT_P_BIAS = 100.0
_MAX_P_DF = 1.0e-1
_MAX_P_FRIC = 1.0e4
_MAX_P_BIAS = 1.0e4
_MIN_P_DIAG = 1.0e-12


def extract_signed_torque_lsb(raw_tf_reg):
    """Extract signed 16-bit torque (upper halfword) from TMC4671 32-bit reg."""
    val = (int(raw_tf_reg) >> 16) & 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def _read_sync_telemetry(sync_name, sync_obj, eventtime=None):
    """Strictly read-only telemetry extraction from a [tmc4671_sync] object.

    Matches ``tmc4671_crash_guard._read_sync_telemetry``: prefers
    ``sync_obj.get_status(eventtime)`` when available and falls back to the
    read-only ``cmd_sync_status`` MCU query without mutating ``tmc4671_sync``.
    """
    scale = float(
        getattr(
            sync_obj,
            "equalizer_current_scale_ma_lsb",
            DEFAULT_CURRENT_SCALE_MA_LSB,
        )
    )
    leader_id = "%s:leader" % sync_name
    follower_id = "%s:follower" % sync_name

    # 1. Prefer get_status() if exposed
    if hasattr(sync_obj, "get_status"):
        st = sync_obj.get_status(eventtime)
        if isinstance(st, dict):
            if (
                "leader_iq_ma" in st
                or "last_leader_iq_ma" in st
                or "follower_iq_ma" in st
                or "last_follower_iq_ma" in st
            ):
                iq_l = float(
                    st.get("leader_iq_ma", st.get("last_leader_iq_ma", 0.0))
                )
                iq_f = float(
                    st.get("follower_iq_ma", st.get("last_follower_iq_ma", 0.0))
                )
                iq_ff = float(
                    st.get("iq_ff_ma", st.get("last_torque_ff_ma", 0.0))
                )
                return [
                    (leader_id, iq_l, iq_ff),
                    (follower_id, iq_f, iq_ff),
                ]
            if "last_leader_value" in st and "last_follower_value" in st:
                tau_l_ma = (
                    extract_signed_torque_lsb(st["last_leader_value"]) * scale
                )
                tau_f_ma = (
                    extract_signed_torque_lsb(st["last_follower_value"]) * scale
                )
                ff_ma = float(st.get("last_torque_ff", 0)) * scale
                return [
                    (leader_id, tau_l_ma, ff_ma),
                    (follower_id, tau_f_ma, ff_ma),
                ]

    # 2. Fall back to read-only cmd_sync_status MCU query (never writes)
    cmd_status = getattr(sync_obj, "cmd_sync_status", None)
    sync_oid = getattr(sync_obj, "sync_oid", None)
    if cmd_status is not None and sync_oid is not None:
        params = cmd_status.send([sync_oid])
        if isinstance(params, dict):
            tau_l_ma = (
                extract_signed_torque_lsb(params.get("last_leader_value", 0))
                * scale
            )
            tau_f_ma = (
                extract_signed_torque_lsb(params.get("last_follower_value", 0))
                * scale
            )
            ff_ma = float(params.get("last_torque_ff", 0)) * scale
            return [
                (leader_id, tau_l_ma, ff_ma),
                (follower_id, tau_f_ma, ff_ma),
            ]

    return []


def apply_deadband_and_clamp(
    df_pct,
    deadband_pct=DEFAULT_DEADBAND_PCT,
    max_trim_pct=DEFAULT_MAX_TRIM_PCT,
):
    """Gate estimated drift by +/-deadband_pct and clamp to +/-max_trim_pct."""
    val = float(df_pct)
    if not math.isfinite(val):
        return 0.0
    db = max(0.0, float(deadband_pct))
    cap = max(0.0, float(max_trim_pct))
    if abs(val) <= db:
        return 0.0
    if val > cap:
        return cap
    if val < -cap:
        return -cap
    return val


def compute_stretch_sensitivity_ma_per_pct(
    accel_mm_s2,
    m_axis_kg,
    f_nom_hz,
    r_p,
    kt_nm_per_a,
    motors_per_axis=DEFAULT_MOTORS_PER_AXIS,
    coupling_gain=DEFAULT_COUPLING_GAIN,
):
    """Compute signed motor Iq sensitivity to 1% belt frequency shift (mA / %).

    Parameters
    ----------
    accel_mm_s2 : float
        Axis acceleration in mm/s^2 (signed).
    m_axis_kg : float
        Reflected moving axis mass in kg.
    f_nom_hz : float
        Nominal belt resonance frequency in Hz (must be > 0).
    r_p : float
        Pulley pitch radius. Values > 0.5 are interpreted as mm (e.g. 6.3662
        for a 20T GT2 pulley) and converted to meters; values <= 0.5 are
        interpreted directly as meters (e.g. 0.0063662).
    kt_nm_per_a : float
        Motor torque constant in N*m / A (peak or RMS matching Iq_resid).
    motors_per_axis : int
        Number of motors sharing the axis load (4 for AWD CoreXY, 2 for 2WD).
    coupling_gain : float
        Dimensionless transient coupling factor (default 1.0).

    Returns
    -------
    float
        Signed sensitivity d(Iq_resid_ma) / d(df_pct) in mA per 1% drift.
    """
    if f_nom_hz <= 0.0:
        raise ValueError("f_nom_hz must be positive")
    if m_axis_kg <= 0.0:
        raise ValueError("m_axis_kg must be positive")
    if kt_nm_per_a <= 0.0:
        raise ValueError("kt_nm_per_a must be positive")
    if motors_per_axis <= 0:
        raise ValueError("motors_per_axis must be positive")
    r_p_val = float(r_p)
    if r_p_val <= 0.0:
        raise ValueError("r_p must be positive")

    # Accept pulley radius in either mm (> 0.5) or meters (<= 0.5)
    r_p_m = r_p_val * 1e-3 if r_p_val > 0.5 else r_p_val

    # dF_belt = 2 * df_frac * m_axis * a_m_s2 = 0.02 * df_pct * m_axis * (a_mm_s2 * 1e-3)
    # dIq_ma  = 1000 * (r_p_m / (motors_per_axis * kt_nm_per_a)) * dF_belt
    # Note: 1000 * 1e-3 cancels cleanly.
    coeff = (
        0.02
        * float(m_axis_kg)
        * r_p_m
        * float(coupling_gain)
        / (float(motors_per_axis) * float(kt_nm_per_a))
    )
    return coeff * float(accel_mm_s2)


class BeltDriftRLS:
    """Pure-Python 3-parameter Recursive Least Squares belt-creep estimator.

    Estimates ``theta = [df_frac, fric_ma, bias_ma]`` where:
      - ``df_frac = (f_true - f_nom) / f_nom`` (fractional belt freq shift)
      - ``fric_ma`` = unmodeled rail Coulomb friction current (mA)
      - ``bias_ma`` = constant DC current offset (mA)

    Regression model per sample::

        iq_resid_ma = (100.0 * sens_ma_per_pct) * df_frac
                      + tanh(vel_mm_s / vel_tanh_mm_s) * fric_ma
                      + 1.0 * bias_ma
                      + noise
    """

    def __init__(
        self,
        f_nom_hz=DEFAULT_F_NOM_Y_HZ,
        m_axis_kg=DEFAULT_M_Y_KG,
        r_p=DEFAULT_PULLEY_RADIUS_MM,
        kt_nm_per_a=DEFAULT_KT_NM_PER_A,
        motors_per_axis=DEFAULT_MOTORS_PER_AXIS,
        lambda_=DEFAULT_FORGETTING_FACTOR,
        deadband_pct=DEFAULT_DEADBAND_PCT,
        max_trim_pct=DEFAULT_MAX_TRIM_PCT,
        min_updates=DEFAULT_MIN_UPDATES,
        min_accel_mm_s2=DEFAULT_MIN_ACCEL_MM_S2,
        vel_tanh_mm_s=DEFAULT_VEL_TANH_MM_S,
        coupling_gain=DEFAULT_COUPLING_GAIN,
    ):
        if not (0.5 < float(lambda_) <= 1.0):
            raise ValueError("lambda_ must be in (0.5, 1.0]")
        if float(f_nom_hz) <= 0.0:
            raise ValueError("f_nom_hz must be positive")
        if float(deadband_pct) < 0.0:
            raise ValueError("deadband_pct must be non-negative")
        if float(max_trim_pct) <= 0.0:
            raise ValueError("max_trim_pct must be positive")

        self.f_nom_hz = float(f_nom_hz)
        self.m_axis_kg = float(m_axis_kg)
        self.r_p = float(r_p)
        self.r_p_m = self.r_p * 1e-3 if self.r_p > 0.5 else self.r_p
        self.kt_nm_per_a = float(kt_nm_per_a)
        self.motors_per_axis = int(motors_per_axis)
        self.lambda_ = float(lambda_)
        self.deadband_pct = float(deadband_pct)
        self.max_trim_pct = float(max_trim_pct)
        self.min_updates = max(1, int(min_updates))
        self.min_accel_mm_s2 = max(0.0, float(min_accel_mm_s2))
        self.vel_tanh_mm_s = max(1e-3, float(vel_tanh_mm_s))
        self.coupling_gain = float(coupling_gain)

        self.reset()

    def reset(self):
        """Reset parameter estimates, covariance matrix, and counters."""
        self._theta = [0.0, 0.0, 0.0]  # [df_frac, fric_ma, bias_ma]
        self._P = [
            [_INIT_P_DF, 0.0, 0.0],
            [0.0, _INIT_P_FRIC, 0.0],
            [0.0, 0.0, _INIT_P_BIAS],
        ]
        self.updates = 0
        self.accel_updates = 0
        self._resid_var_ma2 = 225.0  # 15 mA RMS initial noise prior
        self.applied_trim_pct = 0.0

    def compute_sensitivity_ma_per_pct(self, accel_mm_s2):
        """Compute signed d(Iq_resid_ma)/d(df_pct) from stored axis params."""
        return compute_stretch_sensitivity_ma_per_pct(
            accel_mm_s2=accel_mm_s2,
            m_axis_kg=self.m_axis_kg,
            f_nom_hz=self.f_nom_hz,
            r_p=self.r_p_m,
            kt_nm_per_a=self.kt_nm_per_a,
            motors_per_axis=self.motors_per_axis,
            coupling_gain=self.coupling_gain,
        )

    def update(
        self,
        accel_mm_s2,
        vel_mm_s,
        iq_resid_ma,
        stretch_accel_sensitivity_ma_per_pct=None,
    ):
        """Run one 3-parameter RLS update step.

        Parameters
        ----------
        accel_mm_s2 : float
            Instantaneous or move-phase axis acceleration (mm/s^2).
        vel_mm_s : float
            Axis velocity (mm/s) for Coulomb friction sign/smoothness.
        iq_resid_ma : float
            Measured minus feedforward torque current ``Iq_meas - Iq_FF`` (mA).
        stretch_accel_sensitivity_ma_per_pct : float or None
            Signed sensitivity ``d(Iq_resid_ma)/d(df_pct)`` in mA per 1%
            frequency shift. If ``None``, computed automatically from
            ``accel_mm_s2`` and the axis physical parameters.

        Returns
        -------
        dict
            Current axis estimator snapshot.
        """
        accel = float(accel_mm_s2)
        vel = float(vel_mm_s)
        y = float(iq_resid_ma)
        if not (
            math.isfinite(accel) and math.isfinite(vel) and math.isfinite(y)
        ):
            return self.get_state()

        if stretch_accel_sensitivity_ma_per_pct is None:
            sens = self.compute_sensitivity_ma_per_pct(accel)
        else:
            sens = float(stretch_accel_sensitivity_ma_per_pct)
            if not math.isfinite(sens):
                return self.get_state()

        # Gate belt-stiffness regressor when acceleration is below threshold
        accel_excited = abs(accel) >= self.min_accel_mm_s2 and abs(sens) > 1e-12
        phi0 = (100.0 * sens) if accel_excited else 0.0
        phi1 = math.tanh(vel / self.vel_tanh_mm_s)
        phi2 = 1.0

        # Skip pure idle samples to prevent covariance windup
        if not accel_excited and abs(vel) < 1e-3:
            return self.get_state()

        phi = (phi0, phi1, phi2)
        th = self._theta
        P = self._P

        # Prediction error (innovation)
        y_hat = phi0 * th[0] + phi1 * th[1] + phi2 * th[2]
        err = y - y_hat

        # q = P @ phi
        q0 = P[0][0] * phi0 + P[0][1] * phi1 + P[0][2] * phi2
        q1 = P[1][0] * phi0 + P[1][1] * phi1 + P[1][2] * phi2
        q2 = P[2][0] * phi0 + P[2][1] * phi1 + P[2][2] * phi2
        q = (q0, q1, q2)

        # Effective forgetting factor: only forget on excited samples
        lam = self.lambda_ if accel_excited else 1.0
        denom = lam + (phi0 * q0 + phi1 * q1 + phi2 * q2)
        if denom <= 1e-18:
            return self.get_state()

        inv_denom = 1.0 / denom
        K0 = q0 * inv_denom
        K1 = q1 * inv_denom
        K2 = q2 * inv_denom
        K = (K0, K1, K2)

        # State update
        th[0] += K0 * err
        th[1] += K1 * err
        th[2] += K2 * err

        # Symmetrized covariance update with anti-windup bounds
        inv_lam = 1.0 / lam
        new_P = [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]
        for i in range(3):
            ki = K[i]
            pi = P[i]
            for j in range(3):
                new_P[i][j] = (pi[j] - ki * q[j]) * inv_lam

        max_diag = (_MAX_P_DF, _MAX_P_FRIC, _MAX_P_BIAS)
        for i in range(3):
            diag = new_P[i][i]
            if diag < _MIN_P_DIAG:
                diag = _MIN_P_DIAG
            elif diag > max_diag[i]:
                diag = max_diag[i]
            new_P[i][i] = diag
            for j in range(i + 1, 3):
                sym = 0.5 * (new_P[i][j] + new_P[j][i])
                new_P[i][j] = sym
                new_P[j][i] = sym

        self._P = new_P
        self.updates += 1
        if accel_excited:
            self.accel_updates += 1

        # Track EWMA residual variance for confidence estimation
        alpha_var = 0.05
        self._resid_var_ma2 = (
            (1.0 - alpha_var) * self._resid_var_ma2 + alpha_var * (err * err)
        )
        return self.get_state()

    def process_sample(
        self,
        accel_mm_s2,
        vel_mm_s,
        iq_meas_ma,
        iq_ff_ma,
        stretch_accel_sensitivity_ma_per_pct=None,
    ):
        """Process one sample given measured and feedforward Iq (mA)."""
        iq_resid_ma = float(iq_meas_ma) - float(iq_ff_ma)
        return self.update(
            accel_mm_s2=accel_mm_s2,
            vel_mm_s=vel_mm_s,
            iq_resid_ma=iq_resid_ma,
            stretch_accel_sensitivity_ma_per_pct=stretch_accel_sensitivity_ma_per_pct,
        )

    def process_move_batch(self, samples):
        """Process an iterable of move samples and return the updated state.

        Each element of ``samples`` may be:
          - a dict with ``accel_mm_s2``, ``vel_mm_s``, and either
            ``iq_resid_ma`` or (``iq_meas_ma``, ``iq_ff_ma``), plus optional
            ``stretch_accel_sensitivity_ma_per_pct``
          - a 3-tuple ``(accel_mm_s2, vel_mm_s, iq_resid_ma)``
          - a 4-tuple ``(accel_mm_s2, vel_mm_s, iq_meas_ma, iq_ff_ma)``
        """
        for item in samples:
            if isinstance(item, dict):
                accel = item["accel_mm_s2"]
                vel = item.get("vel_mm_s", 0.0)
                sens = item.get("stretch_accel_sensitivity_ma_per_pct", None)
                if "iq_resid_ma" in item:
                    self.update(
                        accel_mm_s2=accel,
                        vel_mm_s=vel,
                        iq_resid_ma=item["iq_resid_ma"],
                        stretch_accel_sensitivity_ma_per_pct=sens,
                    )
                else:
                    self.process_sample(
                        accel_mm_s2=accel,
                        vel_mm_s=vel,
                        iq_meas_ma=item["iq_meas_ma"],
                        iq_ff_ma=item["iq_ff_ma"],
                        stretch_accel_sensitivity_ma_per_pct=sens,
                    )
            elif len(item) == 3:
                accel, vel, iq_resid = item
                self.update(accel, vel, iq_resid)
            elif len(item) == 4:
                accel, vel, iq_meas, iq_ff = item
                self.process_sample(accel, vel, iq_meas, iq_ff)
            else:
                raise ValueError(
                    "BeltDriftRLS.process_move_batch: expected dict, 3-tuple, "
                    "or 4-tuple sample"
                )
        return self.get_state()

    @property
    def df_frac(self):
        return float(self._theta[0])

    @property
    def df_pct(self):
        return 100.0 * self._theta[0]

    @property
    def fric_ma(self):
        return float(self._theta[1])

    @property
    def fric_n(self):
        """Estimated unmodeled rail Coulomb friction force in Newtons."""
        if self.r_p_m <= 0.0:
            return 0.0
        return (
            self._theta[1]
            * 1e-3
            * self.motors_per_axis
            * self.kt_nm_per_a
            / self.r_p_m
        )

    @property
    def bias_ma(self):
        return float(self._theta[2])

    @property
    def proposed_trim_pct(self):
        if self.accel_updates < self.min_updates:
            return 0.0
        return apply_deadband_and_clamp(
            self.df_pct,
            deadband_pct=self.deadband_pct,
            max_trim_pct=self.max_trim_pct,
        )

    @property
    def estimated_freq_hz(self):
        # Bound raw estimated frequency away from non-physical <= 0 Hz
        frac = max(-0.5, min(1.0, self._theta[0]))
        return self.f_nom_hz * (1.0 + frac)

    @property
    def trimmed_freq_hz(self):
        return self.f_nom_hz * (1.0 + self.proposed_trim_pct * 0.01)

    @property
    def confidence(self):
        """Dimensionless estimator confidence in [0.0, 1.0]."""
        if self.accel_updates <= 0:
            return 0.0
        count_factor = min(1.0, float(self.accel_updates) / float(self.min_updates))
        sigma_df_pct = 100.0 * math.sqrt(
            max(0.0, self._P[0][0]) * max(1.0, self._resid_var_ma2)
        )
        # 1.5% 1-sigma corresponds to 0.5 variance factor; <0.5% -> >0.90
        var_factor = 1.0 / (1.0 + (sigma_df_pct / 1.5) ** 2)
        return max(0.0, min(1.0, count_factor * var_factor))

    def get_state(self):
        """Return a JSON-serializable state snapshot for this axis."""
        return {
            "f_nom_hz": round(self.f_nom_hz, 3),
            "df_frac": round(self.df_frac, 6),
            "df_pct": round(self.df_pct, 4),
            "proposed_trim_pct": round(self.proposed_trim_pct, 4),
            "applied_trim_pct": round(float(self.applied_trim_pct), 4),
            "estimated_freq_hz": round(self.estimated_freq_hz, 3),
            "trimmed_freq_hz": round(self.trimmed_freq_hz, 3),
            "fric_ma": round(self.fric_ma, 3),
            "fric_n": round(self.fric_n, 4),
            "bias_ma": round(self.bias_ma, 3),
            "updates": int(self.updates),
            "accel_updates": int(self.accel_updates),
            "confidence": round(self.confidence, 4),
        }


class Tmc4671RlsDrift:
    """Standalone shadow-mode online Iq RLS belt-creep tracker for Kalico."""

    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")

        # Isolation Rule #4: strictly shadow-mode by default
        self.auto_trim = config.getboolean("auto_trim", DEFAULT_AUTO_TRIM)
        self.enabled = config.getboolean("enabled", True)

        self.deadband_pct = config.getfloat(
            "deadband_pct", DEFAULT_DEADBAND_PCT, minval=0.0, maxval=20.0
        )
        self.max_trim_pct = config.getfloat(
            "max_trim_pct", DEFAULT_MAX_TRIM_PCT, above=0.0, maxval=25.0
        )
        self.forgetting_factor = config.getfloat(
            "forgetting_factor",
            DEFAULT_FORGETTING_FACTOR,
            above=0.5,
            maxval=1.0,
        )
        self.min_updates = config.getint(
            "min_updates", DEFAULT_MIN_UPDATES, minval=1, maxval=10000
        )
        self.min_accel_mm_s2 = config.getfloat(
            "min_accel_mm_s2", DEFAULT_MIN_ACCEL_MM_S2, minval=0.0
        )
        self.sample_rate_hz = config.getfloat(
            "sample_rate_hz", DEFAULT_SAMPLE_RATE_HZ, minval=10.0, maxval=1000.0
        )
        self.ignore_when_idle = config.getboolean("ignore_when_idle", True)

        raw_sync = config.get("sync_objects", "")
        self.sync_object_names = [
            s.strip() for s in str(raw_sync).split(",") if s.strip()
        ]

        f_nom_x = config.getfloat("f_nom_x_hz", DEFAULT_F_NOM_X_HZ, above=1.0)
        f_nom_y = config.getfloat("f_nom_y_hz", DEFAULT_F_NOM_Y_HZ, above=1.0)
        m_x = config.getfloat("m_x_kg", DEFAULT_M_X_KG, above=0.001)
        m_y = config.getfloat("m_y_kg", DEFAULT_M_Y_KG, above=0.001)
        r_p = config.getfloat(
            "pulley_radius_mm", DEFAULT_PULLEY_RADIUS_MM, above=0.5
        )
        kt = config.getfloat("kt_nm_per_a", DEFAULT_KT_NM_PER_A, above=0.001)
        motors = config.getint(
            "motors_per_axis", DEFAULT_MOTORS_PER_AXIS, minval=1, maxval=8
        )
        coupling_gain = config.getfloat(
            "coupling_gain", DEFAULT_COUPLING_GAIN, above=0.0, maxval=5.0
        )

        self.estimators = {
            "x": BeltDriftRLS(
                f_nom_hz=f_nom_x,
                m_axis_kg=m_x,
                r_p=r_p,
                kt_nm_per_a=kt,
                motors_per_axis=motors,
                lambda_=self.forgetting_factor,
                deadband_pct=self.deadband_pct,
                max_trim_pct=self.max_trim_pct,
                min_updates=self.min_updates,
                min_accel_mm_s2=self.min_accel_mm_s2,
                coupling_gain=coupling_gain,
            ),
            "y": BeltDriftRLS(
                f_nom_hz=f_nom_y,
                m_axis_kg=m_y,
                r_p=r_p,
                kt_nm_per_a=kt,
                motors_per_axis=motors,
                lambda_=self.forgetting_factor,
                deadband_pct=self.deadband_pct,
                max_trim_pct=self.max_trim_pct,
                min_updates=self.min_updates,
                min_accel_mm_s2=self.min_accel_mm_s2,
                coupling_gain=coupling_gain,
            ),
        }

        self.toolhead = None
        self._stepper_enable = None
        self._idle_timeout = None
        self._belt_frequency_map = None
        self._sync_objs = []

        self._active = False
        self._timer = None

        # Previous kinematics snapshot for finite-difference vel/accel estimation
        self._prev_t = None
        self._prev_pos = None
        self._prev_vel = None

        # Lifecycle handlers
        self.printer.register_event_handler(
            "klippy:connect", self._handle_connect
        )
        self.printer.register_event_handler(
            "klippy:disconnect", self._handle_disconnect
        )
        self.printer.register_event_handler(
            "klippy:shutdown", self._handle_shutdown
        )

        # G-code commands
        self.gcode.register_command(
            "RLS_DRIFT_ENABLE",
            self.cmd_RLS_DRIFT_ENABLE,
            desc=self.cmd_RLS_DRIFT_ENABLE_help,
        )
        self.gcode.register_command(
            "RLS_DRIFT_DISABLE",
            self.cmd_RLS_DRIFT_DISABLE,
            desc=self.cmd_RLS_DRIFT_DISABLE_help,
        )
        self.gcode.register_command(
            "RLS_DRIFT_STATUS",
            self.cmd_RLS_DRIFT_STATUS,
            desc=self.cmd_RLS_DRIFT_STATUS_help,
        )
        self.gcode.register_command(
            "RLS_DRIFT_RESET",
            self.cmd_RLS_DRIFT_RESET,
            desc=self.cmd_RLS_DRIFT_RESET_help,
        )

    # ------------------------------------------------------------------
    # Event handlers & lifecycle
    # ------------------------------------------------------------------

    def _handle_connect(self):
        self.toolhead = self.printer.lookup_object("toolhead", None)
        self._stepper_enable = self.printer.lookup_object(
            "stepper_enable", None
        )
        self._idle_timeout = self.printer.lookup_object("idle_timeout", None)
        self._belt_frequency_map = self.printer.lookup_object(
            "belt_frequency_map", None
        )

        self._sync_objs = []
        if self.sync_object_names:
            for full_name in self.sync_object_names:
                obj = self.printer.lookup_object(full_name, None)
                if obj is not None:
                    short = (
                        full_name.split(" ", 1)[1]
                        if " " in full_name
                        else full_name
                    )
                    self._sync_objs.append((short, obj))
                else:
                    logging.warning(
                        "tmc4671_rls_drift: sync object '%s' not found",
                        full_name,
                    )
        elif hasattr(self.printer, "lookup_objects"):
            for full_name, obj in self.printer.lookup_objects("tmc4671_sync"):
                short = (
                    full_name.split(" ", 1)[1]
                    if " " in full_name
                    else full_name
                )
                self._sync_objs.append((short, obj))

        if self.enabled:
            self._start_timer()

        logging.info(
            "tmc4671_rls_drift: ready (enabled=%s, auto_trim=%s, "
            "shadow_mode=%s, deadband=%.2f%%, max_trim=%.2f%%, "
            "lambda=%.4f, sync_objs=%d)",
            self.enabled,
            self.auto_trim,
            not self.auto_trim,
            self.deadband_pct,
            self.max_trim_pct,
            self.forgetting_factor,
            len(self._sync_objs),
        )

    def _handle_disconnect(self):
        self._stop_timer()

    def _handle_shutdown(self):
        self._stop_timer()

    def _start_timer(self):
        if not self._active:
            self._active = True
            if hasattr(self.reactor, "register_timer"):
                self._timer = self.reactor.register_timer(
                    self._sample_timer_cb,
                    self.reactor.monotonic() + (1.0 / self.sample_rate_hz),
                )

    def _stop_timer(self):
        self._active = False
        if self._timer is not None and hasattr(self.reactor, "unregister_timer"):
            self.reactor.unregister_timer(self._timer)
        self._timer = None
        self._prev_t = None
        self._prev_pos = None
        self._prev_vel = None

    def _is_idle_or_disabled(self, eventtime):
        if not self.ignore_when_idle:
            return False

        if self._stepper_enable is not None and hasattr(
            self._stepper_enable, "get_status"
        ):
            try:
                st = self._stepper_enable.get_status(eventtime)
                steppers = st.get("steppers") if isinstance(st, dict) else None
                if isinstance(steppers, dict) and steppers:
                    if not any(bool(v) for v in steppers.values()):
                        return True
            except Exception:
                pass

        if self._idle_timeout is not None and hasattr(
            self._idle_timeout, "get_status"
        ):
            try:
                st = self._idle_timeout.get_status(eventtime)
                if isinstance(st, dict) and st.get("state") == "Idle":
                    return True
            except Exception:
                pass

        return False

    # ------------------------------------------------------------------
    # Estimator updates & shadow-mode-gated trim application
    # ------------------------------------------------------------------

    def _normalize_axis(self, axis):
        ax = str(axis).strip().lower()
        if ax not in self.estimators:
            raise ValueError(
                "tmc4671_rls_drift: unknown axis '%s' (expected 'x' or 'y')"
                % axis
            )
        return ax

    def _maybe_apply_auto_trim(self, axis):
        """Apply bounded trim ONLY when auto_trim is explicitly enabled."""
        est = self.estimators[axis]
        if not self.auto_trim:
            # Strict shadow mode: never mutate belt_frequency_map or shaper
            est.applied_trim_pct = 0.0
            return False

        proposed = est.proposed_trim_pct
        if proposed == 0.0:
            est.applied_trim_pct = 0.0
            return False

        est.applied_trim_pct = proposed
        if self._belt_frequency_map is not None and hasattr(
            self._belt_frequency_map, "set_global_trim_pct"
        ):
            try:
                self._belt_frequency_map.set_global_trim_pct(axis, proposed)
            except Exception as exc:
                logging.warning(
                    "tmc4671_rls_drift: auto_trim dispatch failed on %s: %s",
                    axis,
                    exc,
                )
        return True

    def process_sample(
        self,
        axis,
        accel_mm_s2,
        vel_mm_s,
        iq_meas_ma,
        iq_ff_ma,
        stretch_accel_sensitivity_ma_per_pct=None,
    ):
        """Feed one telemetry sample into the specified axis RLS estimator."""
        ax = self._normalize_axis(axis)
        if not self.enabled:
            return self.estimators[ax].get_state()
        est = self.estimators[ax]
        est.process_sample(
            accel_mm_s2=accel_mm_s2,
            vel_mm_s=vel_mm_s,
            iq_meas_ma=iq_meas_ma,
            iq_ff_ma=iq_ff_ma,
            stretch_accel_sensitivity_ma_per_pct=stretch_accel_sensitivity_ma_per_pct,
        )
        self._maybe_apply_auto_trim(ax)
        return est.get_state()

    def process_move_batch(self, axis, samples):
        """Feed a batch of move samples into the specified axis estimator."""
        ax = self._normalize_axis(axis)
        if not self.enabled:
            return self.estimators[ax].get_state()
        est = self.estimators[ax]
        est.process_move_batch(samples)
        self._maybe_apply_auto_trim(ax)
        return est.get_state()

    def _sample_once(self, eventtime):
        if not self.enabled or self._is_idle_or_disabled(eventtime):
            self._prev_t = None
            self._prev_pos = None
            self._prev_vel = None
            return

        if self.toolhead is None or not hasattr(self.toolhead, "get_position"):
            return
        pos = self.toolhead.get_position()
        if len(pos) < 2:
            return
        x = float(pos[0])
        y = float(pos[1])
        t = float(eventtime)

        if self._prev_t is None or t <= self._prev_t:
            self._prev_t = t
            self._prev_pos = (x, y)
            self._prev_vel = None
            return

        dt = t - self._prev_t
        vx = (x - self._prev_pos[0]) / dt
        vy = (y - self._prev_pos[1]) / dt

        if self._prev_vel is None:
            self._prev_t = t
            self._prev_pos = (x, y)
            self._prev_vel = (vx, vy)
            return

        ax_mm_s2 = (vx - self._prev_vel[0]) / dt
        ay_mm_s2 = (vy - self._prev_vel[1]) / dt
        self._prev_t = t
        self._prev_pos = (x, y)
        self._prev_vel = (vx, vy)

        # Read-only poll of [tmc4671_sync] residuals
        resids = []
        for sync_name, sync_obj in self._sync_objs:
            try:
                readings = _read_sync_telemetry(sync_name, sync_obj, eventtime)
            except Exception as exc:
                logging.debug(
                    "tmc4671_rls_drift: read error on '%s': %s",
                    sync_name,
                    exc,
                )
                continue
            for _motor_id, iq_meas_ma, iq_ff_ma in readings:
                resids.append(float(iq_meas_ma) - float(iq_ff_ma))

        if not resids:
            return

        mean_resid = sum(resids) / float(len(resids))
        # Update dominant excited axis to avoid cross-axis confounding on pure
        # 1D moves; diagonal moves update whichever axis exceeds threshold.
        if abs(ax_mm_s2) >= self.min_accel_mm_s2 and abs(ax_mm_s2) >= abs(
            ay_mm_s2
        ):
            self.estimators["x"].update(ax_mm_s2, vx, mean_resid)
            self._maybe_apply_auto_trim("x")
        elif abs(ay_mm_s2) >= self.min_accel_mm_s2:
            self.estimators["y"].update(ay_mm_s2, vy, mean_resid)
            self._maybe_apply_auto_trim("y")

    def _sample_timer_cb(self, eventtime):
        if not self._active or not self.enabled:
            return self.reactor.NEVER
        self._sample_once(eventtime)
        if not self._active or not self.enabled:
            return self.reactor.NEVER
        return eventtime + (1.0 / self.sample_rate_hz)

    # ------------------------------------------------------------------
    # Control helpers & G-code commands
    # ------------------------------------------------------------------

    def enable(self, auto_trim=None, deadband_pct=None, max_trim_pct=None):
        if auto_trim is not None:
            self.auto_trim = bool(auto_trim)
        if deadband_pct is not None:
            self.deadband_pct = max(0.0, float(deadband_pct))
            for est in self.estimators.values():
                est.deadband_pct = self.deadband_pct
        if max_trim_pct is not None:
            self.max_trim_pct = max(0.1, float(max_trim_pct))
            for est in self.estimators.values():
                est.max_trim_pct = self.max_trim_pct
        self.enabled = True
        self._start_timer()

    def disable(self):
        self.enabled = False
        self._stop_timer()

    def reset(self, axis=None):
        if axis is None or str(axis).strip().lower() == "all":
            for est in self.estimators.values():
                est.reset()
        else:
            ax = self._normalize_axis(axis)
            self.estimators[ax].reset()
        self._prev_t = None
        self._prev_pos = None
        self._prev_vel = None

    cmd_RLS_DRIFT_ENABLE_help = (
        "Enable TMC4671 online Iq RLS belt-creep estimator "
        "(defaults to shadow mode, auto_trim=False)"
    )

    def cmd_RLS_DRIFT_ENABLE(self, gcmd):
        auto_trim_raw = gcmd.get_int("AUTO_TRIM", None, minval=0, maxval=1)
        deadband = gcmd.get_float(
            "DEADBAND", None, minval=0.0, maxval=20.0
        )
        max_trim = gcmd.get_float(
            "MAX_TRIM", None, above=0.0, maxval=25.0
        )
        auto_trim = None if auto_trim_raw is None else bool(auto_trim_raw)
        self.enable(
            auto_trim=auto_trim,
            deadband_pct=deadband,
            max_trim_pct=max_trim,
        )
        gcmd.respond_info(
            "tmc4671_rls_drift: enabled (auto_trim=%s, shadow_mode=%s, "
            "deadband=%.2f%%, max_trim=%.2f%%, sync_objs=%d)"
            % (
                self.auto_trim,
                not self.auto_trim,
                self.deadband_pct,
                self.max_trim_pct,
                len(self._sync_objs),
            )
        )

    cmd_RLS_DRIFT_DISABLE_help = (
        "Disable TMC4671 online Iq RLS belt-creep estimator"
    )

    def cmd_RLS_DRIFT_DISABLE(self, gcmd):
        self.disable()
        gcmd.respond_info(
            "tmc4671_rls_drift: disabled (x_updates=%d, y_updates=%d)"
            % (
                self.estimators["x"].updates,
                self.estimators["y"].updates,
            )
        )

    cmd_RLS_DRIFT_RESET_help = (
        "Reset TMC4671 online Iq RLS belt-creep estimator state (AXIS=x|y|all)"
    )

    def cmd_RLS_DRIFT_RESET(self, gcmd):
        axis = gcmd.get("AXIS", None)
        try:
            self.reset(axis=axis)
        except ValueError as exc:
            err_cls = getattr(gcmd, "error", ValueError)
            raise err_cls(str(exc))
        gcmd.respond_info(
            "tmc4671_rls_drift: reset (axis=%s, auto_trim=%s)"
            % (axis or "all", self.auto_trim)
        )

    cmd_RLS_DRIFT_STATUS_help = (
        "Report TMC4671 online Iq RLS belt-creep estimates and shadow status"
    )

    def cmd_RLS_DRIFT_STATUS(self, gcmd):
        st = self.get_status(self.reactor.monotonic())
        sx = st["axes"]["x"]
        sy = st["axes"]["y"]
        gcmd.respond_info(
            "tmc4671_rls_drift: enabled=%s active=%s auto_trim=%s "
            "shadow_mode=%s deadband=%.2f%% max_trim=%.2f%% | "
            "X: df=%+.2f%% trim=%+.2f%% f_est=%.2fHz (n=%d conf=%.2f) | "
            "Y: df=%+.2f%% trim=%+.2f%% f_est=%.2fHz (n=%d conf=%.2f)"
            % (
                st["enabled"],
                st["active"],
                st["auto_trim"],
                st["shadow_mode"],
                st["deadband_pct"],
                st["max_trim_pct"],
                sx["df_pct"],
                sx["proposed_trim_pct"],
                sx["estimated_freq_hz"],
                sx["updates"],
                sx["confidence"],
                sy["df_pct"],
                sy["proposed_trim_pct"],
                sy["estimated_freq_hz"],
                sy["updates"],
                sy["confidence"],
            )
        )

    def get_status(self, eventtime=None):
        return {
            "enabled": bool(self.enabled),
            "active": bool(self._active),
            "auto_trim": bool(self.auto_trim),
            "shadow_mode": bool(not self.auto_trim),
            "deadband_pct": float(self.deadband_pct),
            "max_trim_pct": float(self.max_trim_pct),
            "forgetting_factor": float(self.forgetting_factor),
            "min_updates": int(self.min_updates),
            "sync_objects": [name for name, _ in self._sync_objs],
            "axes": {
                "x": self.estimators["x"].get_state(),
                "y": self.estimators["y"].get_state(),
            },
        }


def load_config(config):
    return Tmc4671RlsDrift(config)
