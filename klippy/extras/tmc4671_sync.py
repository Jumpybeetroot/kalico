# AWD Leader-Follower Sync for TMC4671 driver
import logging
import math


SYNC_MODE_TORQUE_MIRROR = 0
SYNC_MODE_POSITION_EQUALIZER = 1
# Two independent motors (a 2WD CoreXY board), each under its own STEP/DIR
# position loop: no mirroring, no equalizer, only the host feedforward table,
# one per motor. "leader" and "follower" are then just motor 0 and motor 1.
SYNC_MODE_FEEDFORWARD = 2
SYNC_MODES = {
    "torque_mirror": SYNC_MODE_TORQUE_MIRROR,
    "position_equalizer": SYNC_MODE_POSITION_EQUALIZER,
    "feedforward": SYNC_MODE_FEEDFORWARD,
}
TMC4671_COUNTS_PER_REV = 65536
# Hard ceiling on |PID_TORQUE_OFFSET| also enforced in src/tmc4671_sync.c
# (3.5 A @ 1.272 mA/LSB).
FF_TORQUE_HW_CEILING_LSB = 2750
# Hard ceiling on |PID_FLUX_OFFSET| (0x65[15:0]) also enforced in
# src/tmc4671_sync.c (~1.5 A @ 1.272 mA/LSB safe hybrid-stepper FW cap).
FW_FLUX_HW_CEILING_LSB = 1179
FW_FLUX_MAX_MA = 1500.0
# Hard ceilings on Q16.16 in-ISR recoil oscillator coefficients (src/tmc4671_sync.c)
RECOIL_MAX_W2_Q16 = 262144
RECOIL_MAX_DAMP_Q16 = 262144
REG_PID_TORQUE_FLUX_LIMITS = 0x5E
# CHIPINFO_SI_TYPE reads ASCII "4671" on a responding TMC4671.
CHIPINFO_SI_TYPE_TMC4671 = 0x34363731
# MOTOR_TYPE_N_POLE_PAIRS (0x1B): N_POLE_PAIRS u16 [15:0], MOTOR_TYPE u8
# [23:16]; bits 31:24 are not defined (Datasheet 19-101065 Rev 1, p. 87), so
# every comparison ignores them.
MOTOR_TYPE_N_POLE_PAIRS_MASK = 0x00FFFFFF
# MOTOR_TYPE_N_POLE_PAIRS power-on value: MOTOR_TYPE 0 (no motor), 1 pole
# pair (Datasheet 19-101065 Rev 1 register reset table, p. 115). Seeing it
# means the chip has reset since the host configured it.
MOTOR_TYPE_N_POLE_PAIRS_RESET = 0x00000001
# Running STATUS_MASK for the sync fault interlock: bit 26 ADC_I_CLIPPED.
# Datasheet 19-101065 Rev 1 section 5 and Table 30 (pp. 69-71): the limiter
# flags (bits 0-18) and pwm_min/pwm_max (24/25) are "usual operation",
# ref_sw / ENC_N bits are position events, and "ADC clipping ... is a good
# indicator of wrong or faulty behavior". aenc_clipped (27) is left out
# because the Ouroboros uses an ABN encoder, so the analog encoder inputs
# are unused.
STATUS_FAULT_MASK_ADC_I_CLIPPED = 1 << 26
# Ignore STATUS-pin edges reported this soon after a homing move ends; they
# may still be the homing mask. A pin that stays asserted is re-checked.
STATUS_HOMING_GRACE_S = 0.050


def wrap_signed_32(val):
    val &= 0xFFFFFFFF
    return val - 0x100000000 if (val & 0x80000000) else val


def extract_signed_torque_lsb(raw_tf_reg):
    val = (raw_tf_reg >> 16) & 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def calc_trajectory_decimation(sync_rate, trajectory_rate):
    if trajectory_rate < 1:
        raise ValueError("trajectory_rate must be at least 1 Hz")
    if trajectory_rate > sync_rate:
        raise ValueError(
            f"trajectory_rate ({trajectory_rate}) must not exceed "
            f"sync_rate ({sync_rate})")
    if sync_rate % trajectory_rate:
        raise ValueError(
            f"trajectory_rate ({trajectory_rate}) must divide sync_rate "
            f"({sync_rate}) exactly")
    decim = sync_rate // trajectory_rate
    if decim > 255:
        raise ValueError(
            f"trajectory_rate too low; computed decimation {decim} exceeds "
            "8-bit limit of 255")
    return decim


def calc_equalizer_params(
    sync_rate,
    bandwidth_hz=2.0,
    max_trim_mm=0.30,
    deadband_ma=40.0,
    rotation_distance=40.0,
    current_scale_ma_lsb=1.272,
    position_stiffness_lsb_per_count=6.25,
):
    """Compute MCU integer parameters (eq_gain_q16, eq_deadband, max_trim_counts).

    Setting ``bandwidth_hz=0.0`` disables equalizer trim integration cleanly
    (``eq_gain_q16=0``) while keeping dual-position mirroring active for A/B
    baseline testing.
    """
    if sync_rate < 100:
        raise ValueError("sync_rate must be at least 100 Hz")
    if bandwidth_hz != 0.0 and not (0.2 <= bandwidth_hz <= 30.0):
        raise ValueError(
            f"equalizer_bandwidth_hz ({bandwidth_hz}) must be 0.0 (off) or in [0.2, 30.0] Hz"
        )
    if bandwidth_hz > 0.1 * sync_rate:
        raise ValueError(
            f"equalizer_bandwidth_hz ({bandwidth_hz}) exceeds 10% of "
            f"sync_rate ({sync_rate})"
        )
    if not (0.01 <= max_trim_mm <= 5.0):
        raise ValueError(
            f"equalizer_max_trim_mm ({max_trim_mm}) must be in [0.01, 5.0] mm"
        )
    if rotation_distance <= 0.0:
        raise ValueError("rotation_distance must be positive")
    if current_scale_ma_lsb <= 0.0:
        raise ValueError("current_scale_ma_lsb must be positive")
    if deadband_ma < 0.0:
        raise ValueError("equalizer_deadband_ma must be non-negative")

    counts_per_mm = TMC4671_COUNTS_PER_REV / float(rotation_distance)
    max_trim_counts = max(1, int(round(max_trim_mm * counts_per_mm)))
    if max_trim_counts > 16384:
        raise ValueError(
            f"computed max_trim ({max_trim_counts} counts) exceeds 0.25-rev "
            "safety cap (16384)"
        )

    deadband_lsb = int(round(deadband_ma / float(current_scale_ma_lsb)))
    deadband_lsb = min(max(deadband_lsb, 0), 32767)

    if bandwidth_hz == 0.0:
        eq_gain_q16 = 0
    else:
        # First-order equalizer crossover: omega_eq = 2*pi*f_eq = K_loop * k_eq * f_sync
        # -> k_eq [counts/(LSB*tick)] = (2*pi*f_eq) / (f_sync * K_loop)
        omega_eq = 2.0 * math.pi * float(bandwidth_hz)
        k_counts_per_lsb_tick = omega_eq / (
            float(sync_rate) * max(float(position_stiffness_lsb_per_count), 0.1)
        )
        eq_gain_q16 = max(1, int(round(k_counts_per_lsb_tick * 65536.0)))
        if eq_gain_q16 > 0xFFFFFFFF:
            raise ValueError("computed eq_gain_q16 exceeds uint32 range")

    return eq_gain_q16, deadband_lsb, max_trim_counts


def calc_equalizer_hardening_params(
    sync_rate,
    lpf_hz=2.5,
    freeze_vel_mm_s=100.0,
    freeze_accel_mm_s2=2000.0,
    rotation_distance=40.0,
):
    """Compute MCU integer parameters (lpf_alpha_q16, freeze_vel, freeze_accel).

    Any parameter set to 0.0 disables that specific guard independently for
    step-by-step A/B testing against baseline behavior.
    """
    if sync_rate < 100:
        raise ValueError("sync_rate must be at least 100 Hz")
    if rotation_distance <= 0.0:
        raise ValueError("rotation_distance must be positive")
    if lpf_hz < 0.0:
        raise ValueError("equalizer_lpf_hz must be non-negative")
    if lpf_hz > 0.25 * sync_rate:
        raise ValueError(
            f"equalizer_lpf_hz ({lpf_hz}) exceeds 25% of sync_rate ({sync_rate})"
        )
    if freeze_vel_mm_s < 0.0:
        raise ValueError("equalizer_freeze_velocity_mm_s must be non-negative")
    if freeze_accel_mm_s2 < 0.0:
        raise ValueError("equalizer_freeze_accel_mm_s2 must be non-negative")

    if lpf_hz == 0.0:
        lpf_alpha_q16 = 0
    else:
        alpha = 1.0 - math.exp(-2.0 * math.pi * float(lpf_hz) / float(sync_rate))
        lpf_alpha_q16 = max(1, min(65535, int(round(alpha * 65536.0))))

    counts_per_mm = TMC4671_COUNTS_PER_REV / float(rotation_distance)
    if freeze_vel_mm_s == 0.0:
        freeze_vel_counts = 0
    else:
        freeze_vel_counts = max(
            1, int(round(float(freeze_vel_mm_s) * counts_per_mm / float(sync_rate)))
        )
        if freeze_vel_counts > 0xFFFFFFFF:
            raise ValueError("computed freeze_vel_counts exceeds uint32 range")

    if freeze_accel_mm_s2 == 0.0:
        freeze_accel_counts = 0
    else:
        freeze_accel_counts = max(
            1,
            int(round(float(freeze_accel_mm_s2) * counts_per_mm / (float(sync_rate) ** 2))),
        )
        if freeze_accel_counts > 0xFFFFFFFF:
            raise ValueError("computed freeze_accel_counts exceeds uint32 range")

    return lpf_alpha_q16, freeze_vel_counts, freeze_accel_counts


FF_TABLE_QUEUE_SIZE = 32            # src/tmc4671_sync.c TMC_SYNC_FF_QUEUE_SIZE
FF_TABLE_MAX_GAP_TICKS = 64         # src/tmc4671_sync.c TMC_SYNC_FF_MAX_GAP_TICKS
FF_TABLE_DEFAULT_MAX_GAP_TICKS = 16
FF_TABLE_DEFAULT_GUARD_TICKS = 8    # disagreeing ticks before the MCU drops the table
FF_TABLE_DEFAULT_MIN_DELTA_COUNTS = 16  # about 10 mm/s at 1 kHz and 40 mm per turn
# How the sign of a table value maps to the drive's count direction
FF_TABLE_POLARITIES = {"auto": 0, "same": 1, "opposite": 2}
FF_SOURCES = ("internal", "host_table")
BELT_INVERSE_MODES = ("ground_damped", "kelvin_voigt", "off")
AWD_MOTOR_ENDS = ("rear", "front")
AWD_FOLLOWER_ENDS = ("auto", "rear", "front")
FF_TABLE_QUEUE_MSG = "tmc4671_sync_queue_ff oid=%c motor=%c clock=%u vel=%i torque=%hi"


def load_ff_table_module():
    """The host table generator (klippy/extras/tmc4671_ff_table.py).

    Imported on first use, and by path when this file was itself loaded by path
    (the tests and the simulator do that), so it stays a plain sibling module.
    """
    try:
        from . import tmc4671_ff_table
        return tmc4671_ff_table
    except ImportError:
        import importlib.util
        import os
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "tmc4671_ff_table.py")
        spec = importlib.util.spec_from_file_location("tmc4671_ff_table", path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module
FF_TABLE_MAX_VEL = 1000000          # same ceiling as ff_max_velocity_rpm
FF_TABLE_MAX_TORQUE_LSB = 2750      # 3.5 A at 1.272 mA/LSB, the MCU hard ceiling


def clamp_ff_table_max_gap_ticks(max_gap_ticks):
    """Longest span (in sync ticks) the MCU may interpolate two table entries over."""
    return max(1, min(FF_TABLE_MAX_GAP_TICKS, int(max_gap_ticks)))


def clamp_ff_table_entry(vel_rpm, torque_lsb):
    """Integer (vel, torque) for tmc4671_sync_queue_ff, clamped to the protocol ranges."""
    vel = int(round(float(vel_rpm)))
    torque = int(round(float(torque_lsb)))
    vel = max(-FF_TABLE_MAX_VEL, min(FF_TABLE_MAX_VEL, vel))
    torque = max(-FF_TABLE_MAX_TORQUE_LSB, min(FF_TABLE_MAX_TORQUE_LSB, torque))
    return vel, torque


def calc_feedforward_params(
    sync_rate,
    vel_gain=0.0,
    accel_ma_per_m_s2=0.0,
    accel_lpf_hz=100.0,
    max_vel_rpm=200000,
    max_torque_ma=1500.0,
    rotation_distance=40.0,
    current_scale_ma_lsb=1.272,
    vel_pole_ratio=1.0,
    pos_poles=1.0,
):
    """Compute MCU integer params for symmetric 0x67/0x65 software feedforward.

    Returns ``(vel_gain_q16, accel_gain_q16, accel_lpf_alpha_q16, max_vel,
    max_torque_lsb)``. Both gains default to 0.0 (disabled, zero extra SPI).
    """
    if sync_rate < 100:
        raise ValueError("sync_rate must be at least 100 Hz")
    if rotation_distance <= 0.0:
        raise ValueError("rotation_distance must be positive")
    if current_scale_ma_lsb <= 0.0:
        raise ValueError("current_scale_ma_lsb must be positive")
    if not (0.0 <= vel_gain <= 1.5):
        raise ValueError(f"ff_velocity_gain ({vel_gain}) must be in [0.0, 1.5]")
    if not (0.0 <= accel_ma_per_m_s2 <= 200.0):
        raise ValueError(
            f"ff_accel_ma_per_m_s2 ({accel_ma_per_m_s2}) must be in [0.0, 200.0]"
        )
    if accel_lpf_hz < 0.0 or accel_lpf_hz > 0.25 * sync_rate:
        raise ValueError(
            f"ff_accel_lpf_hz ({accel_lpf_hz}) must be in [0.0, {0.25 * sync_rate}] Hz"
        )
    if not (0 <= max_vel_rpm <= 1000000):
        raise ValueError(f"ff_max_velocity_rpm ({max_vel_rpm}) must be in [0, 1000000]")
    if not (0.0 <= max_torque_ma <= 3500.0):
        raise ValueError(f"ff_max_torque_ma ({max_torque_ma}) must be in [0.0, 3500.0]")
    if vel_pole_ratio <= 0.0 or pos_poles <= 0.0:
        raise ValueError("pole ratios must be positive")

    if vel_gain == 0.0:
        vel_gain_q16 = 0
    else:
        # vel_reg = delta_counts * (60 * f_sync / 65536) * (vpoles / ppoles) * vel_gain
        # Q16.16 multiplies by 65536 -> 65536 cancels cleanly.
        vel_gain_q16 = int(round(float(vel_gain) * 60.0 * float(sync_rate) * float(vel_pole_ratio)))
        if vel_gain_q16 > 0xFFFFFFFF:
            raise ValueError("computed ff_vel_gain_q16 exceeds uint32 range")

    if accel_ma_per_m_s2 == 0.0:
        accel_gain_q16 = 0
    else:
        # a [m/s^2] = accel_counts * (rot_dist/1000) * f_sync^2 / (65536 * pos_poles)
        k_lsb_per_cnt_tick2 = (
            (float(accel_ma_per_m_s2) / float(current_scale_ma_lsb))
            * (float(rotation_distance) * 1e-3)
            * (float(sync_rate) ** 2)
            / (float(TMC4671_COUNTS_PER_REV) * float(pos_poles))
        )
        accel_gain_q16 = max(1, int(round(k_lsb_per_cnt_tick2 * 65536.0)))
        if accel_gain_q16 > 0xFFFFFFFF:
            raise ValueError("computed ff_accel_gain_q16 exceeds uint32 range")

    if accel_lpf_hz == 0.0:
        accel_lpf_alpha_q16 = 0
    else:
        alpha = 1.0 - math.exp(-2.0 * math.pi * float(accel_lpf_hz) / float(sync_rate))
        accel_lpf_alpha_q16 = max(1, min(65535, int(round(alpha * 65536.0))))

    max_vel = int(max_vel_rpm)
    max_torque_lsb = min(2750, max(0, int(round(float(max_torque_ma) / float(current_scale_ma_lsb)))))
    return vel_gain_q16, accel_gain_q16, accel_lpf_alpha_q16, max_vel, max_torque_lsb


def calc_field_weakening_params(
    sync_rate,
    vel_knee_mm_s=0.0,
    full_vel_mm_s=0.0,
    max_flux_ma=0.0,
    rotation_distance=40.0,
    current_scale_ma_lsb=1.272,
):
    """Compute MCU integer params ``(vel_knee_counts, slope_q16, max_flux_lsb)``
    for zero-extra-SPI velocity-scheduled field weakening into 0x65[15:0].

    Setting ``max_flux_ma=0.0`` disables field weakening cleanly (returns
    ``(0, 0, 0)``, zero extra SPI).
    """
    if sync_rate < 100:
        raise ValueError("sync_rate must be at least 100 Hz")
    if rotation_distance <= 0.0:
        raise ValueError("rotation_distance must be positive")
    if current_scale_ma_lsb <= 0.0:
        raise ValueError("current_scale_ma_lsb must be positive")
    if not (0.0 <= max_flux_ma <= FW_FLUX_MAX_MA):
        raise ValueError(
            f"ff_field_weakening_max_ma ({max_flux_ma}) must be in [0.0, {FW_FLUX_MAX_MA}]"
        )
    if not (0.0 <= vel_knee_mm_s <= 5000.0):
        raise ValueError(
            f"ff_field_weakening_vel_mm_s ({vel_knee_mm_s}) must be in [0.0, 5000.0]"
        )
    if not (0.0 <= full_vel_mm_s <= 10000.0):
        raise ValueError(
            f"ff_field_weakening_full_vel_mm_s ({full_vel_mm_s}) must be in [0.0, 10000.0]"
        )
    if max_flux_ma == 0.0:
        return 0, 0, 0
    if vel_knee_mm_s <= 0.0:
        raise ValueError(
            "ff_field_weakening_vel_mm_s must be positive when ff_field_weakening_max_ma > 0"
        )
    if full_vel_mm_s <= vel_knee_mm_s:
        raise ValueError(
            f"ff_field_weakening_full_vel_mm_s ({full_vel_mm_s}) must exceed "
            f"ff_field_weakening_vel_mm_s ({vel_knee_mm_s})"
        )

    counts_per_mm = TMC4671_COUNTS_PER_REV / float(rotation_distance)
    vel_knee_f = float(vel_knee_mm_s) * counts_per_mm / float(sync_rate)
    full_vel_f = float(full_vel_mm_s) * counts_per_mm / float(sync_rate)
    vel_knee_counts = max(1, int(round(vel_knee_f)))
    if vel_knee_counts > 0xFFFFFFFF:
        raise ValueError("computed fw_vel_knee exceeds uint32 range")
    max_flux_lsb = min(
        FW_FLUX_HW_CEILING_LSB,
        max(1, int(round(float(max_flux_ma) / float(current_scale_ma_lsb)))),
    )
    span_counts = max(1e-6, full_vel_f - vel_knee_f)
    slope_q16 = max(1, int(round((float(max_flux_lsb) / span_counts) * 65536.0)))
    if slope_q16 > 0xFFFFFFFF:
        raise ValueError("computed fw_slope_q16 exceeds uint32 range")
    return vel_knee_counts, slope_q16, max_flux_lsb


def calc_recoil_params(
    sync_rate,
    freq_hz=0.0,
    damping_ratio=0.05,
    load_ma_per_m_s2=0.0,
    rotation_distance=40.0,
    current_scale_ma_lsb=1.272,
    pos_poles=1.0,
):
    """Compute MCU integer params ``(w2_q16, damp_q16, gain_q16)`` for the
    zero-extra-SPI in-ISR 2-mass planned rotor recoil oscillator
    (``pin_rotor_ff`` for ``ff_source: internal``).

    Setting ``load_ma_per_m_s2=0.0`` disables the oscillator cleanly
    (returns ``(0, 0, 0)``, zero ISR overhead).
    """
    if sync_rate < 100:
        raise ValueError("sync_rate must be at least 100 Hz")
    if rotation_distance <= 0.0:
        raise ValueError("rotation_distance must be positive")
    if current_scale_ma_lsb <= 0.0:
        raise ValueError("current_scale_ma_lsb must be positive")
    if pos_poles <= 0.0:
        raise ValueError("pos_poles must be positive")
    if not (0.0 <= load_ma_per_m_s2 <= 200.0):
        raise ValueError(
            f"ff_pin_rotor_load_ma_per_m_s2 ({load_ma_per_m_s2}) must be in [0.0, 200.0]"
        )
    if not (0.0 <= damping_ratio <= 1.0):
        raise ValueError(
            f"ff_pin_rotor_damping_ratio ({damping_ratio}) must be in [0.0, 1.0]"
        )
    if freq_hz < 0.0 or freq_hz > 0.25 * sync_rate:
        raise ValueError(
            f"ff_pin_rotor_freq_hz ({freq_hz}) must be in [0.0, {0.25 * sync_rate}] Hz"
        )
    if load_ma_per_m_s2 == 0.0:
        return 0, 0, 0
    if freq_hz <= 0.0:
        raise ValueError(
            "ff_pin_rotor_freq_hz must be positive when ff_pin_rotor_load_ma_per_m_s2 > 0"
        )

    w_hat = 2.0 * math.pi * float(freq_hz) / float(sync_rate)
    w2_q16 = max(1, min(RECOIL_MAX_W2_Q16, int(round((w_hat * w_hat) * 65536.0))))
    damp_q16 = max(
        0,
        min(RECOIL_MAX_DAMP_Q16, int(round((2.0 * float(damping_ratio) * w_hat) * 65536.0))),
    )
    k_lsb_per_cnt_tick2 = (
        (float(load_ma_per_m_s2) / float(current_scale_ma_lsb))
        * (float(rotation_distance) * 1e-3)
        * (float(sync_rate) ** 2)
        / (float(TMC4671_COUNTS_PER_REV) * float(pos_poles))
    )
    gain_q16 = max(1, int(round(k_lsb_per_cnt_tick2 * 65536.0)))
    if gain_q16 > 0xFFFFFFFF:
        raise ValueError("computed ff_recoil_gain_q16 exceeds uint32 range")
    return w2_q16, damp_q16, gain_q16


def calc_fw_flux_headroom_lsb(burst_current_ma, drivers):
    """Return the largest |PID_FLUX_OFFSET| (LSB) that keeps every driver
    at or under the motor burst rating under vector stator current
    ``sqrt(limit_q^2 + |id|^2) <= burst``.
    """
    if burst_current_ma < 0.0:
        raise ValueError("motor_burst_current_ma must be non-negative")
    headroom = FW_FLUX_HW_CEILING_LSB
    seen = False
    for limit_lsb, scale_ma_lsb in drivers:
        seen = True
        if limit_lsb is None or scale_ma_lsb is None or scale_ma_lsb <= 0.0:
            return 0
        burst_lsb = int(math.floor(float(burst_current_ma) / float(scale_ma_lsb)))
        lim = int(limit_lsb)
        rem_sq = burst_lsb * burst_lsb - lim * lim
        flux_room = math.isqrt(rem_sq) if rem_sq > 0 else 0
        headroom = min(headroom, flux_room)
    if not seen:
        return 0
    return max(0, headroom)


def calc_ff_torque_headroom_lsb(burst_current_ma, drivers, flux_offset_lsb=0):
    """Return the largest |PID_TORQUE_OFFSET| (LSB) that keeps every driver
    at or under the motor burst rating.

    The TMC4671 adds PID_TORQUE_FLUX_OFFSET (0x65) *after* clipping the
    torque target to PID_TORQUE_FLUX_LIMITS (0x5E) (Datasheet 19-101065
    Rev 1, section 4.7.5 p. 57 and Figure 32 p. 58), so the worst-case
    q-axis current is ``limit + |torque_offset|`` and total stator vector
    current is ``sqrt((limit + |torque_offset|)^2 + |flux_offset|^2)``.
    Clamping the torque offset to ``isqrt(burst^2 - flux^2) - limit`` keeps
    the vector total under the burst rating whichever side of the limiter
    the offset is applied. When ``flux_offset_lsb == 0`` this reduces
    identically to ``burst - limit``.

    ``drivers`` is an iterable of ``(limit_lsb, current_scale_ma_lsb)``, one
    per driver that receives the feedforward. An unknown limit (``None``),
    an empty list, or a limit at or above the burst rating gives 0
    headroom. The result is also capped at ``FF_TORQUE_HW_CEILING_LSB``.
    """
    if burst_current_ma < 0.0:
        raise ValueError("motor_burst_current_ma must be non-negative")
    flux_lsb = max(0, int(flux_offset_lsb))
    headroom = FF_TORQUE_HW_CEILING_LSB
    seen = False
    for limit_lsb, scale_ma_lsb in drivers:
        seen = True
        if limit_lsb is None or scale_ma_lsb is None or scale_ma_lsb <= 0.0:
            return 0
        # floor() / isqrt() so sqrt((limit + headroom)^2 + flux^2) <= burst
        burst_lsb = int(math.floor(float(burst_current_ma) / float(scale_ma_lsb)))
        if flux_lsb > 0:
            rem_sq = burst_lsb * burst_lsb - flux_lsb * flux_lsb
            q_budget_lsb = math.isqrt(rem_sq) if rem_sq > 0 else 0
        else:
            q_budget_lsb = burst_lsb
        headroom = min(headroom, q_budget_lsb - int(limit_lsb))
    if not seen:
        return 0
    return max(0, headroom)


def calc_ff_accel_coverage_mm_s2(ff_clamp_ma, accel_ma_per_m_s2,
                                 motor_accel_factor=1.0):
    """Largest commanded toolhead acceleration (mm/s^2) whose inertial
    torque feedforward still fits inside the 0x65 clamp.

    The feedforward current is ``accel_ma_per_m_s2`` times the acceleration
    of the motor, which exceeds the commanded toolhead acceleration by
    ``motor_accel_factor``: the L1 norm of the active input smoother (the
    belt-stretch pre-lead of an inverse-model smoother asks the motor for up
    to 1.09-1.17x) times sqrt(2) on CoreXY, where a diagonal move puts the
    whole acceleration on one motor pair. Above the returned value the
    feedforward is clipped and the servo lag it removes comes back.

    Returns None when torque feedforward is off.
    """
    if accel_ma_per_m_s2 <= 0.0 or ff_clamp_ma <= 0.0:
        return None
    return (1000.0 * float(ff_clamp_ma)
            / (float(accel_ma_per_m_s2) * max(1.0, float(motor_accel_factor))))


def describe_motor_type_n_pole_pairs(val):
    val = int(val) & MOTOR_TYPE_N_POLE_PAIRS_MASK
    return "0x%08x (MOTOR_TYPE %d, N_POLE_PAIRS %d)" % (
        val, (val >> 16) & 0xFF, val & 0xFFFF)


def check_driver_identity(driver_name, si_type, live_mtnpp, expected_mtnpp):
    """Return a list of human-readable problems for one driver (empty = OK).

    ``expected_mtnpp`` is the MOTOR_TYPE_N_POLE_PAIRS value the host
    configured, or None if it is not known (which is itself a problem).
    The undefined top byte of MOTOR_TYPE_N_POLE_PAIRS is ignored.
    """
    problems = []
    si_type = int(si_type) & 0xFFFFFFFF
    if si_type != CHIPINFO_SI_TYPE_TMC4671:
        problems.append(
            "%s: CHIPINFO_SI_TYPE reads 0x%08x, expected 0x%08x ('4671'); "
            "the chip is not responding (unpowered or held in reset) or SPI "
            "reads are corrupted"
            % (driver_name, si_type, CHIPINFO_SI_TYPE_TMC4671))
    live = int(live_mtnpp) & MOTOR_TYPE_N_POLE_PAIRS_MASK
    if expected_mtnpp is None:
        problems.append(
            "%s: the configured MOTOR_TYPE_N_POLE_PAIRS is not known, so a "
            "chip reset cannot be ruled out" % (driver_name,))
    elif live != (int(expected_mtnpp) & MOTOR_TYPE_N_POLE_PAIRS_MASK):
        why = (" (the power-on reset value: the chip has reset since it was "
               "configured)" if live == MOTOR_TYPE_N_POLE_PAIRS_RESET else "")
        problems.append(
            "%s: MOTOR_TYPE_N_POLE_PAIRS reads %s but %s was configured%s"
            % (driver_name, describe_motor_type_n_pole_pairs(live),
               describe_motor_type_n_pole_pairs(expected_mtnpp), why))
    return problems


def calc_divergence_guard_params(
    sync_rate,
    divergence_ma=0.0,
    divergence_ms=250.0,
    current_scale_ma_lsb=1.272,
):
    """Compute MCU integer params ``(div_thresh_lsb, div_ticks)`` for the zero-SPI guard.

    ``divergence_ma=0.0`` disables the guard cleanly (returns ``(0, 0)``).
    """
    if sync_rate < 100:
        raise ValueError("sync_rate must be at least 100 Hz")
    if current_scale_ma_lsb <= 0.0:
        raise ValueError("current_scale_ma_lsb must be positive")
    if not (0.0 <= divergence_ma <= 7000.0):
        raise ValueError(
            f"torque_divergence_ma ({divergence_ma}) must be 0.0 (off) or in (0, 7000.0] mA"
        )
    if divergence_ma == 0.0:
        return 0, 0
    if not (10.0 <= divergence_ms <= 5000.0):
        raise ValueError(
            f"torque_divergence_ms ({divergence_ms}) must be in [10.0, 5000.0] ms"
        )
    thresh_lsb = max(1, min(65535, int(round(float(divergence_ma) / float(current_scale_ma_lsb)))))
    ticks = max(1, min(65535, int(round(float(divergence_ms) * float(sync_rate) / 1000.0))))
    return thresh_lsb, ticks


class TMC4671Sync:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.name = config.get_name().split(' ')[1]
        self.leader_name = config.get("leader")
        self.follower_name = config.get("follower")
        self.follower_stepper_name = config.get("follower_stepper", None)
        self.follower_stepper = None

        if self.leader_name == self.follower_name:
            raise config.error(f"[tmc4671_sync {self.name}]: leader and follower must be different drivers")

        self.sync_mode_name = config.getchoice(
            "sync_mode",
            {k: k for k in SYNC_MODES},
            "torque_mirror",
        )
        self.sync_mode = SYNC_MODES[self.sync_mode_name]

        default_rate = 2000 if self.sync_mode == SYNC_MODE_TORQUE_MIRROR else 1000
        self.sync_rate = config.getint("sync_rate", default_rate, minval=100, maxval=10000)
        # Trajectory loop (target-position write + actual-position read + error
        # check) can run slower than the sync loop. Default = sync_rate.
        self.trajectory_rate = config.getint(
            "trajectory_rate", self.sync_rate, minval=1, maxval=self.sync_rate)
        try:
            self.trajectory_decimation = calc_trajectory_decimation(
                self.sync_rate, self.trajectory_rate)
        except ValueError as e:
            raise config.error(f"[tmc4671_sync {self.name}]: {e}")

        # Position-equalizer parameters (used when sync_mode: position_equalizer).
        # Each hardening feature can be disabled individually (0.0 / False) or
        # toggled live via SYNC_TUNE_<NAME> for clean A/B baseline comparisons.
        self.equalizer_bandwidth_hz = config.getfloat(
            "equalizer_bandwidth_hz", 2.0, minval=0.0, maxval=30.0)
        self.equalizer_max_trim_mm = config.getfloat(
            "equalizer_max_trim_mm", 0.30, minval=0.01, maxval=5.0)
        self.equalizer_deadband_ma = config.getfloat(
            "equalizer_deadband_ma", 40.0, minval=0.0, maxval=1000.0)
        self.equalizer_lpf_hz = config.getfloat(
            "equalizer_lpf_hz", 2.5, minval=0.0, maxval=250.0)
        self.equalizer_freeze_velocity_mm_s = config.getfloat(
            "equalizer_freeze_velocity_mm_s", 100.0, minval=0.0, maxval=5000.0)
        self.equalizer_freeze_accel_mm_s2 = config.getfloat(
            "equalizer_freeze_accel_mm_s2", 2000.0, minval=0.0, maxval=500000.0)
        self.equalizer_zoh_lead = config.getboolean("equalizer_zoh_lead", True)
        self._rotation_distance_configured = config.getfloat(
            "rotation_distance", None, above=0.0)
        self.equalizer_rotation_distance = (
            self._rotation_distance_configured
            if self._rotation_distance_configured is not None
            else 40.0
        )
        self.equalizer_current_scale_ma_lsb = config.getfloat(
            "current_scale_ma_lsb", 1.272, above=0.0)
        self.equalizer_position_stiffness = config.getfloat(
            "equalizer_position_stiffness", 6.25, above=0.1)
        self.equalizer_gain_override = config.getint(
            "equalizer_gain_q16", None, minval=0, maxval=0xFFFFFFFF)
        # Optional symmetric software feedforward into 0x67 (vel) & 0x65 (torque).
        # Both default to 0.0 (disabled, zero extra SPI transfers).
        self.ff_velocity_gain = config.getfloat(
            "ff_velocity_gain", 0.0, minval=0.0, maxval=1.5)
        self.ff_accel_ma_per_m_s2 = config.getfloat(
            "ff_accel_ma_per_m_s2", 0.0, minval=0.0, maxval=200.0)
        self.ff_accel_lpf_hz = config.getfloat(
            "ff_accel_lpf_hz", 100.0, minval=0.0, maxval=2500.0)
        self.ff_max_velocity_rpm = config.getint(
            "ff_max_velocity_rpm", 200000, minval=0, maxval=1000000)
        self.ff_max_torque_ma = config.getfloat(
            "ff_max_torque_ma", 1500.0, minval=0.0, maxval=3500.0)
        # Optional zero-extra-SPI velocity-scheduled field weakening into
        # 0x65[15:0] (PID_FLUX_OFFSET, strictly negative). Default OFF (0 mA).
        self.ff_field_weakening_vel_mm_s = config.getfloat(
            "ff_field_weakening_vel_mm_s", 0.0, minval=0.0, maxval=5000.0)
        self.ff_field_weakening_full_vel_mm_s = config.getfloat(
            "ff_field_weakening_full_vel_mm_s", 0.0, minval=0.0, maxval=10000.0)
        self.ff_field_weakening_max_ma = config.getfloat(
            "ff_field_weakening_max_ma", 0.0, minval=0.0, maxval=FW_FLUX_MAX_MA)
        if (self.ff_field_weakening_max_ma > 0.0
                and self.sync_mode == SYNC_MODE_TORQUE_MIRROR):
            raise config.error(
                f"[tmc4671_sync {self.name}]: ff_field_weakening_max_ma needs "
                f"sync_mode: position_equalizer or feedforward")
        # Optional zero-extra-SPI in-ISR 2-mass planned rotor recoil oscillator
        # (Stage 5A pin_rotor_ff for ff_source: internal). Default OFF (0.0).
        self.ff_pin_rotor_freq_hz = config.getfloat(
            "ff_pin_rotor_freq_hz", 0.0, minval=0.0, maxval=2500.0)
        self.ff_pin_rotor_damping_ratio = config.getfloat(
            "ff_pin_rotor_damping_ratio", 0.05, minval=0.0, maxval=1.0)
        self.ff_pin_rotor_load_ma_per_m_s2 = config.getfloat(
            "ff_pin_rotor_load_ma_per_m_s2", 0.0, minval=0.0, maxval=200.0)
        if (self.ff_pin_rotor_load_ma_per_m_s2 > 0.0
                and self.sync_mode == SYNC_MODE_TORQUE_MIRROR):
            raise config.error(
                f"[tmc4671_sync {self.name}]: ff_pin_rotor_load_ma_per_m_s2 needs "
                f"sync_mode: position_equalizer")
        # Motor burst current rating, the one ceiling for torque feedforward.
        # The chip adds the 0x65 offset after its torque limiter (datasheet
        # Figure 32), so the clamp is trimmed to (burst - PID_TORQUE_FLUX_LIMITS)
        # on the worse driver, and SYNC_START / SYNC_TUNE refuse torque
        # feedforward when that trim leaves 0.
        self.motor_burst_current_ma = config.getfloat(
            "motor_burst_current_ma", 3500.0, minval=0.0, maxval=3500.0)
        # (limit_lsb, current_scale_ma_lsb) per role; None = not known yet,
        # which gives zero torque-feedforward headroom.
        self._torque_limits = {"leader": (None, None), "follower": (None, None)}
        self._ff_max_torque_lsb_requested = 0
        self._ff_accel_gain_q16_requested = 0
        self._ff_recoil_gain_q16_requested = 0
        self.ff_recoil_w2_q16 = 0
        self.ff_recoil_damp_q16 = 0
        self.ff_recoil_gain_q16 = 0
        self._recoil_sent_nonzero = False
        self.cmd_sync_config_recoil = None
        self.ff_torque_headroom_lsb = 0
        self._fw_max_flux_lsb_requested = 0
        self.fw_vel_knee_counts = 0
        self.fw_slope_q16 = 0
        self.fw_flux_headroom_lsb = 0
        self.fw_max_flux_lsb = 0
        self._fw_sent_nonzero = False
        self.cmd_sync_config_fw = None
        self.ff_table_enabled = False
        # Host-computed feedforward table (off unless ff_source: host_table)
        self.ff_source = config.getchoice(
            "ff_source", {k: k for k in FF_SOURCES}, "internal")
        self.ff_table_rotor_ma_per_m_s2 = config.getfloat(
            "ff_table_rotor_ma_per_m_s2", 0.0, minval=0.0, maxval=200.0)
        self.ff_table_load_x_ma_per_m_s2 = config.getfloat(
            "ff_table_load_x_ma_per_m_s2", 0.0, minval=0.0, maxval=200.0)
        self.ff_table_load_y_ma_per_m_s2 = config.getfloat(
            "ff_table_load_y_ma_per_m_s2", 0.0, minval=0.0, maxval=200.0)
        # Track 3A: planned two-mass belt reaction pinning gain in host_table
        # (1.0 = full planned recoil cancellation; 0.0 = rotor-only A/B).
        self.ff_table_recoil_gain = config.getfloat(
            "ff_table_recoil_gain", 1.0, minval=0.0, maxval=1.5)
        # Track 3B: CoreXY mode-space belt-branch decoupling in host_table
        # (default off; pairs with [belt_frequency_map] corexy_cross_coupling_gain).
        self.mode_space_ff = config.getboolean("mode_space_ff", False)
        self.mode_space_belt_share = config.getfloat(
            "mode_space_belt_share", 0.70, minval=-1.0, maxval=1.0)
        self.ff_table_belt_freq_x = config.getfloat(
            "ff_table_belt_freq_x", None, above=0.0)
        self.ff_table_belt_freq_y = config.getfloat(
            "ff_table_belt_freq_y", None, above=0.0)
        self.ff_table_damping_ratio_x = config.getfloat(
            "ff_table_damping_ratio_x", 0.05, minval=0.0, maxval=1.0)
        self.ff_table_damping_ratio_y = config.getfloat(
            "ff_table_damping_ratio_y", 0.05, minval=0.0, maxval=1.0)
        self.ff_table_polarity = config.getchoice(
            "ff_table_polarity", {k: k for k in FF_TABLE_POLARITIES}, "auto")
        self.ff_table_entry_ticks = config.getint(
            "ff_table_entry_ticks", 1, minval=1, maxval=8)
        self.ff_table_time_offset = config.getfloat(
            "ff_table_time_offset", 0.0, minval=-0.005, maxval=0.005)
        # Phase 3A: 1-pole causal Kelvin-Voigt stretch filter (1-line revertible)
        self.belt_inverse_mode = config.getchoice(
            "belt_inverse_mode", {k: k for k in BELT_INVERSE_MODES},
            "ground_damped")
        # Phase 4A: span-weighted AWD torque FF w_i(x, y) (default off)
        self.awd_span_weighting = config.getboolean("awd_span_weighting", False)
        self.awd_span_x_min = config.getfloat("awd_span_x_min", None)
        self.awd_span_x_max = config.getfloat("awd_span_x_max", None)
        self.awd_span_y_min = config.getfloat("awd_span_y_min", None)
        self.awd_span_y_max = config.getfloat("awd_span_y_max", None)
        self.awd_span_fixed_mm = config.getfloat(
            "awd_span_fixed_mm", 31.0, minval=1.0, maxval=2000.0)
        self.awd_leader_end = config.getchoice(
            "awd_leader_end", {k: k for k in AWD_MOTOR_ENDS}, "rear")
        self.awd_follower_end = config.getchoice(
            "awd_follower_end", {k: k for k in AWD_FOLLOWER_ENDS}, "auto")
        if (self.awd_span_x_min is not None and self.awd_span_x_max is not None
                and self.awd_span_x_max < self.awd_span_x_min):
            raise config.error(
                f"[tmc4671_sync {self.name}]: awd_span_x_max must be >= awd_span_x_min")
        if (self.awd_span_y_min is not None and self.awd_span_y_max is not None
                and self.awd_span_y_max < self.awd_span_y_min):
            raise config.error(
                f"[tmc4671_sync {self.name}]: awd_span_y_max must be >= awd_span_y_min")
        # Phase 4B: smooth Coulomb rail friction FF F_fric * tanh(v / v0) (default 0.0 = off)
        self.rail_friction_ff_n = config.getfloat(
            "rail_friction_ff_n", 0.0, minval=0.0, maxval=50.0)
        if self.rail_friction_ff_n < 0.0:
            raise config.error(
                f"[tmc4671_sync {self.name}]: rail_friction_ff_n must not be negative")
        self.rail_friction_v0_mm_s = config.getfloat(
            "rail_friction_v0_mm_s", 5.0, above=0.0, maxval=500.0)
        # Phase 4C: per-motor cogging & BEMF harmonic LUT (default off)
        self.cogging_lut_enable = config.getboolean("cogging_lut_enable", False)
        self.cogging_lut_gain = config.getfloat(
            "cogging_lut_gain", 1.0, minval=0.0, maxval=5.0)
        if self.cogging_lut_gain < 0.0:
            raise config.error(
                f"[tmc4671_sync {self.name}]: cogging_lut_gain must not be negative")
        self.cogging_lut_harmonics_raw = config.get("cogging_lut_harmonics", "")
        self.cogging_lut_follower_harmonics_raw = config.get(
            "cogging_lut_follower_harmonics", None)
        _fft_mod = load_ff_table_module()
        try:
            self.cogging_lut_harmonics = _fft_mod.parse_cogging_harmonics(
                self.cogging_lut_harmonics_raw)
        except ValueError as e:
            raise config.error(
                f"[tmc4671_sync {self.name}]: invalid cogging_lut_harmonics: {e}")
        if self.cogging_lut_follower_harmonics_raw is not None:
            try:
                self.cogging_lut_follower_harmonics = (
                    _fft_mod.parse_cogging_harmonics(
                        self.cogging_lut_follower_harmonics_raw)
                )
            except ValueError as e:
                raise config.error(
                    f"[tmc4671_sync {self.name}]: invalid "
                    f"cogging_lut_follower_harmonics: {e}")
        else:
            self.cogging_lut_follower_harmonics = None
        self.ff_table_torque_constant_nm_per_a = config.getfloat(
            "ff_table_torque_constant_nm_per_a", 0.1556, above=0.0, maxval=10.0)
        self.ff_table_motors_per_belt = config.getint(
            "ff_table_motors_per_belt", None, minval=1, maxval=4)
        if self.sync_mode == SYNC_MODE_FEEDFORWARD:
            if self.ff_source != "host_table":
                raise config.error(
                    f"[tmc4671_sync {self.name}]: sync_mode: feedforward needs "
                    f"ff_source: host_table (the two motors are independent, so "
                    f"the feedforward built into the MCU has nothing to mirror)")
            if self.follower_stepper_name is not None:
                raise config.error(
                    f"[tmc4671_sync {self.name}]: follower_stepper does not apply "
                    f"to sync_mode: feedforward, where both motors keep their own "
                    f"step generation")
        if self.ff_source == "host_table":
            if self.sync_mode == SYNC_MODE_TORQUE_MIRROR:
                raise config.error(
                    f"[tmc4671_sync {self.name}]: ff_source: host_table needs "
                    f"sync_mode: position_equalizer or feedforward")
            has_map = config.has_section("belt_frequency_map")
            for axis in ("x", "y"):
                load = getattr(self, f"ff_table_load_{axis}_ma_per_m_s2")
                if (load > 0.0 and not has_map
                        and getattr(self, f"ff_table_belt_freq_{axis}") is None):
                    raise config.error(
                        f"[tmc4671_sync {self.name}]: ff_table_load_{axis}_ma_per_m_s2 "
                        f"needs ff_table_belt_freq_{axis} (the belt frequency the "
                        f"input smoother is tuned to on that axis) or a "
                        f"[belt_frequency_map]")
        # One (motor index, generator, sender, samplers) per table being streamed
        self._ff_table_streams = []
        self._ff_table_sampler_factory = None   # tests replace the C sampler here
        self._ff_table_error = None
        self._isr_max_carry = 0
        self._ff_vel_pole_ratio_cfg = config.getfloat(
            "ff_vel_pole_ratio", None, above=0.0)
        self.ff_vel_pole_ratio = (
            self._ff_vel_pole_ratio_cfg
            if self._ff_vel_pole_ratio_cfg is not None
            else 1.0
        )
        self.ff_pos_poles = 1.0
        # Optional STATUS-pin hardware fault interlock during sync (finding
        # 14). Uses each driver's existing diag_pin. Off by default until the
        # pin polarity and latency have been checked on the bench.
        self.status_interlock = config.getboolean("status_interlock", False)
        self._status_pins = {}
        self._status_interlock_armed = False
        self._status_pin_state = {"leader": 0, "follower": 0}
        self._status_pin_time = {"leader": 0., "follower": 0.}
        self._status_recheck_timer = None
        if self.status_interlock:
            self._setup_status_interlock(config)
        # Optional zero-SPI persistent torque-divergence E-stop guard (0 = off)
        self.torque_divergence_ma = config.getfloat(
            "torque_divergence_ma", 0.0, minval=0.0, maxval=7000.0)
        self.torque_divergence_ms = config.getfloat(
            "torque_divergence_ms", 250.0, minval=10.0, maxval=5000.0)
        # Save config defaults so SYNC_TUNE_<NAME> PRESET=config can restore them
        self._config_eq_defaults = {
            "bandwidth_hz": self.equalizer_bandwidth_hz,
            "max_trim_mm": self.equalizer_max_trim_mm,
            "deadband_ma": self.equalizer_deadband_ma,
            "lpf_hz": self.equalizer_lpf_hz,
            "freeze_vel_mm_s": self.equalizer_freeze_velocity_mm_s,
            "freeze_accel_mm_s2": self.equalizer_freeze_accel_mm_s2,
            "zoh_lead": self.equalizer_zoh_lead,
            "gain_override": self.equalizer_gain_override,
            "ff_velocity_gain": self.ff_velocity_gain,
            "ff_accel_ma_per_m_s2": self.ff_accel_ma_per_m_s2,
            "ff_accel_lpf_hz": self.ff_accel_lpf_hz,
            "ff_max_velocity_rpm": self.ff_max_velocity_rpm,
            "ff_max_torque_ma": self.ff_max_torque_ma,
            "ff_field_weakening_vel_mm_s": self.ff_field_weakening_vel_mm_s,
            "ff_field_weakening_full_vel_mm_s": self.ff_field_weakening_full_vel_mm_s,
            "ff_field_weakening_max_ma": self.ff_field_weakening_max_ma,
            "ff_pin_rotor_freq_hz": self.ff_pin_rotor_freq_hz,
            "ff_pin_rotor_damping_ratio": self.ff_pin_rotor_damping_ratio,
            "ff_pin_rotor_load_ma_per_m_s2": self.ff_pin_rotor_load_ma_per_m_s2,
            "torque_divergence_ma": self.torque_divergence_ma,
            "torque_divergence_ms": self.torque_divergence_ms,
        }
        # Optional differential velocity slosh damper for torque_mirror mode (Q8.8)
        slosh_gain = config.getfloat(
            "slosh_damp_gain", 0.0, minval=0.0, maxval=255.0)
        self.slosh_gain_q8 = min(65535, int(round(slosh_gain * 256.0)))

        try:
            self._recompute_equalizer_params()
        except ValueError as e:
            raise config.error(f"[tmc4671_sync {self.name}]: {e}")

        self._saved_follower_pos_i = None
        self._saved_follower_vel_i = None

        self.leader = None
        self.follower = None
        self._is_sync_active = False
        self._enable_callbacks_registered = False

        self.printer.register_event_handler("klippy:mcu_identify", self.handle_mcu_identify)
        self.printer.register_event_handler("klippy:connect", self.handle_connect)
        self.printer.register_event_handler("klippy:disconnect", self.handle_disconnect)
        gcode = self.printer.lookup_object('gcode')
        gcode.register_command(
            f"DUMP_SYNC_{self.name.upper()}", self.cmd_DUMP_TMC4671_SYNC,
            desc=f"Dump TMC4671 Leader/Follower sync stats for {self.name}"
        )
        gcode.register_command(
            f"SYNC_STOP_{self.name.upper()}", self.cmd_SYNC_STOP,
            desc=f"Stop TMC4671 Leader/Follower sync for {self.name}"
        )
        gcode.register_command(
            f"SYNC_START_{self.name.upper()}", self.cmd_SYNC_START,
            desc=f"Start TMC4671 Leader/Follower sync for {self.name}"
        )
        gcode.register_command(
            f"SYNC_TUNE_{self.name.upper()}", self.cmd_SYNC_TUNE,
            desc=f"Live-toggle equalizer knobs or presets (baseline/hardened/mirror_only/config) for {self.name}"
        )
        gcode.register_command(
            f"SPI_TEST_{self.name.upper()}", self.cmd_SPI_TEST,
            desc=f"SPI integrity test for TMC4671 drivers in {self.name}"
        )

    def _recompute_equalizer_params(self):
        eq_gain_q16, eq_deadband, max_trim_counts = calc_equalizer_params(
            self.sync_rate,
            bandwidth_hz=self.equalizer_bandwidth_hz,
            max_trim_mm=self.equalizer_max_trim_mm,
            deadband_ma=self.equalizer_deadband_ma,
            rotation_distance=self.equalizer_rotation_distance,
            current_scale_ma_lsb=self.equalizer_current_scale_ma_lsb,
            position_stiffness_lsb_per_count=self.equalizer_position_stiffness,
        )
        lpf_alpha_q16, freeze_vel, freeze_accel = calc_equalizer_hardening_params(
            self.sync_rate,
            lpf_hz=self.equalizer_lpf_hz,
            freeze_vel_mm_s=self.equalizer_freeze_velocity_mm_s,
            freeze_accel_mm_s2=self.equalizer_freeze_accel_mm_s2,
            rotation_distance=self.equalizer_rotation_distance,
        )
        if self.equalizer_gain_override is not None:
            eq_gain_q16 = self.equalizer_gain_override
        self.eq_gain_q16 = eq_gain_q16
        self.eq_deadband = eq_deadband
        self.max_trim_counts = max_trim_counts
        self.eq_lpf_alpha_q16 = lpf_alpha_q16
        self.eq_freeze_vel_counts = freeze_vel
        self.eq_freeze_accel_counts = freeze_accel
        (
            self.ff_vel_gain_q16,
            self._ff_accel_gain_q16_requested,
            self.ff_accel_lpf_alpha_q16,
            self.ff_max_vel,
            self._ff_max_torque_lsb_requested,
        ) = calc_feedforward_params(
            self.sync_rate,
            vel_gain=self.ff_velocity_gain,
            accel_ma_per_m_s2=self.ff_accel_ma_per_m_s2,
            accel_lpf_hz=self.ff_accel_lpf_hz,
            max_vel_rpm=self.ff_max_velocity_rpm,
            max_torque_ma=self.ff_max_torque_ma,
            rotation_distance=self.equalizer_rotation_distance,
            current_scale_ma_lsb=self.equalizer_current_scale_ma_lsb,
            vel_pole_ratio=self.ff_vel_pole_ratio,
            pos_poles=self.ff_pos_poles,
        )
        (
            self.fw_vel_knee_counts,
            self.fw_slope_q16,
            self._fw_max_flux_lsb_requested,
        ) = calc_field_weakening_params(
            self.sync_rate,
            vel_knee_mm_s=self.ff_field_weakening_vel_mm_s,
            full_vel_mm_s=self.ff_field_weakening_full_vel_mm_s,
            max_flux_ma=self.ff_field_weakening_max_ma,
            rotation_distance=self.equalizer_rotation_distance,
            current_scale_ma_lsb=self.equalizer_current_scale_ma_lsb,
        )
        (
            self.ff_recoil_w2_q16,
            self.ff_recoil_damp_q16,
            self._ff_recoil_gain_q16_requested,
        ) = calc_recoil_params(
            self.sync_rate,
            freq_hz=self.ff_pin_rotor_freq_hz,
            damping_ratio=self.ff_pin_rotor_damping_ratio,
            load_ma_per_m_s2=self.ff_pin_rotor_load_ma_per_m_s2,
            rotation_distance=self.equalizer_rotation_distance,
            current_scale_ma_lsb=self.equalizer_current_scale_ma_lsb,
            pos_poles=self.ff_pos_poles,
        )
        self._apply_ff_torque_headroom()
        self.div_thresh_lsb, self.div_ticks = calc_divergence_guard_params(
            self.sync_rate,
            divergence_ma=self.torque_divergence_ma,
            divergence_ms=self.torque_divergence_ms,
            current_scale_ma_lsb=self.equalizer_current_scale_ma_lsb,
        )

    # ------------------------------------------------------------------
    # Torque feedforward headroom (review finding 13)
    # ------------------------------------------------------------------

    def _fw_values(self, limits):
        """Return (fw_headroom_lsb, fw_max_flux_lsb) for limits."""
        drv_list = [limits.get(role, (None, None)) for role in ("leader", "follower")]
        fw_headroom = calc_fw_flux_headroom_lsb(self.motor_burst_current_ma, drv_list)
        if self.sync_mode == SYNC_MODE_TORQUE_MIRROR:
            return fw_headroom, 0
        fw_max_flux = min(int(self._fw_max_flux_lsb_requested), fw_headroom)
        return fw_headroom, fw_max_flux

    def _ff_torque_values(self, limits, fw_max_flux_lsb=None):
        """Return (headroom_lsb, max_torque_lsb, accel_gain_q16) for limits."""
        if fw_max_flux_lsb is None:
            _, fw_max_flux_lsb = self._fw_values(limits)
        headroom = calc_ff_torque_headroom_lsb(
            self.motor_burst_current_ma,
            [limits.get(role, (None, None)) for role in ("leader", "follower")],
            flux_offset_lsb=fw_max_flux_lsb,
        )
        max_torque = min(int(self._ff_max_torque_lsb_requested), headroom)
        # No headroom -> turn the torque term off entirely (no 0xE5 writes).
        accel_gain = self._ff_accel_gain_q16_requested if max_torque > 0 else 0
        return headroom, max_torque, accel_gain

    def _apply_ff_torque_headroom(self, limits=None):
        if limits is not None:
            self._torque_limits = limits
        self.fw_flux_headroom_lsb, self.fw_max_flux_lsb = self._fw_values(
            self._torque_limits
        )
        (
            self.ff_torque_headroom_lsb,
            self.ff_max_torque_lsb,
            self.ff_accel_gain_q16,
        ) = self._ff_torque_values(self._torque_limits, self.fw_max_flux_lsb)
        self.ff_recoil_gain_q16 = (
            self._ff_recoil_gain_q16_requested
            if (self.ff_max_torque_lsb > 0
                and self.sync_mode == SYNC_MODE_POSITION_EQUALIZER)
            else 0
        )

    def _ff_clamp_ma(self):
        return self.ff_max_torque_lsb * self.equalizer_current_scale_ma_lsb

    def _fw_clamp_ma(self):
        return self.fw_max_flux_lsb * self.equalizer_current_scale_ma_lsb

    def _fw_requested(self):
        return self._fw_max_flux_lsb_requested > 0

    def _lookup_optional(self, name):
        """lookup_object() that returns None for a missing object."""
        try:
            return self.printer.lookup_object(name, None)
        except Exception:
            return None

    def _smoother_accel_factor(self):
        """Worst motor/commanded acceleration ratio of the active smoothers."""
        factor = 1.0
        input_shaper = self._lookup_optional('input_shaper')
        get_shapers = getattr(input_shaper, 'get_shapers', None)
        if get_shapers is None:
            return factor
        try:
            for shaper in get_shapers():
                func = getattr(shaper, 'get_motor_accel_factor', None)
                if func is not None:
                    factor = max(factor, float(func()))
        except Exception:
            logging.exception("TMC4671 Sync '%s': could not read the input "
                              "smoother acceleration factor", self.name)
        return factor

    def _kinematics_accel_factor(self):
        """sqrt(2) on CoreXY: a diagonal move loads one motor pair alone."""
        toolhead = self._lookup_optional('toolhead')
        get_kin = getattr(toolhead, 'get_kinematics', None)
        if get_kin is None:
            return 1.0
        try:
            kin_module = type(get_kin()).__module__
        except Exception:
            return 1.0
        return math.sqrt(2.0) if 'corexy' in kin_module else 1.0

    def _ff_accel_coverage(self):
        """(coverage_mm_s2 or None, smoother_factor, kinematics_factor)."""
        smoother = self._smoother_accel_factor()
        kin = self._kinematics_accel_factor()
        accel_ff = self.ff_accel_ma_per_m_s2 if self.ff_accel_gain_q16 > 0 else 0.0
        if getattr(self, "ff_recoil_gain_q16", 0) > 0:
            accel_ff += getattr(self, "ff_pin_rotor_load_ma_per_m_s2", 0.0)
        coverage = calc_ff_accel_coverage_mm_s2(
            self._ff_clamp_ma(), accel_ff, smoother * kin)
        return coverage, smoother, kin

    def _ff_accel_coverage_text(self):
        coverage, smoother, kin = self._ff_accel_coverage()
        if coverage is None:
            return "n/a (torque feedforward off)"
        return (f"{coverage:.0f} mm/s^2 (smoother {smoother:.2f}x, "
                f"kinematics {kin:.2f}x)")

    def _ff_accel_coverage_msg(self):
        """Warn when max_accel asks for more torque feedforward than the
        clamp allows, or None."""
        coverage, smoother, kin = self._ff_accel_coverage()
        if coverage is None:
            return None
        toolhead = self._lookup_optional('toolhead')
        max_accel = getattr(toolhead, 'max_accel', None)
        if max_accel is None or float(max_accel) <= coverage:
            return None
        accel_ff = self.ff_accel_ma_per_m_s2 if self.ff_accel_gain_q16 > 0 else 0.0
        if getattr(self, "ff_recoil_gain_q16", 0) > 0:
            accel_ff += getattr(self, "ff_pin_rotor_load_ma_per_m_s2", 0.0)
        return (f"TMC4671 Sync '{self.name}': torque feedforward saturates "
                f"above {coverage:.0f} mm/s^2 (clamp {self._ff_clamp_ma():.0f} "
                f"mA at {accel_ff:.1f} mA/(m/s^2), input "
                f"smoother motor acceleration {smoother:.2f}x, kinematics "
                f"{kin:.2f}x), but max_accel is {float(max_accel):.0f} "
                f"mm/s^2. Beyond that the feedforward is clipped and the "
                f"servo following error it removes returns. Lower max_accel, "
                f"or raise FF_MAX_MA if the burst headroom allows.")

    def _cogging_lut_active(self):
        """True when Phase 4C cogging LUT is enabled with nonzero gain and harmonics."""
        return (
            self.cogging_lut_enable
            and self.cogging_lut_gain > 0.0
            and (
                bool(self.cogging_lut_harmonics)
                or bool(self.cogging_lut_follower_harmonics)
            )
        )

    def _has_follower_cogging_override(self):
        """True when follower has distinct cogging harmonics from leader."""
        return (
            self._cogging_lut_active()
            and self.cogging_lut_follower_harmonics is not None
            and self.cogging_lut_follower_harmonics != self.cogging_lut_harmonics
        )

    def _ff_table_torque_requested(self):
        """True when the host table is the source and has a torque gain set."""
        load_active = (
            self.ff_table_recoil_gain > 0.0
            and (self.ff_table_load_x_ma_per_m_s2 > 0.0
                 or self.ff_table_load_y_ma_per_m_s2 > 0.0)
        )
        return (self.ff_source == "host_table"
                and (self.ff_table_rotor_ma_per_m_s2 > 0.0
                     or load_active
                     or self.rail_friction_ff_n > 0.0
                     or self._cogging_lut_active()))

    def _recoil_requested(self):
        return self._ff_recoil_gain_q16_requested > 0

    def _ff_torque_requested(self):
        """True when torque feedforward is asked for: ACCEL_FF, in-ISR recoil
        FF, or a host-table torque gain together with FF_MAX_MA."""
        return ((self._ff_accel_gain_q16_requested > 0
                 or self._ff_recoil_gain_q16_requested > 0
                 or self._ff_table_torque_requested())
                and self._ff_max_torque_lsb_requested > 0)

    def _ff_torque_blocked_reason(self):
        """Why the requested torque feedforward or field weakening was trimmed
        to 0, or None.

        None when neither is requested, or when the vector burst trim still
        leaves room for every requested 0x65 offset component.
        """
        torque_blocked = self._ff_torque_requested() and self.ff_max_torque_lsb == 0
        fw_blocked = self._fw_requested() and self.fw_max_flux_lsb == 0
        if not torque_blocked and not fw_blocked:
            return None
        known = {role: lim for role, lim in self._torque_limits.items()
                 if lim[0] is not None and lim[1]}
        if len(known) < 2:
            return ("the torque limit (PID_TORQUE_FLUX_LIMITS) of both drivers "
                    "is not known")

        def room(role):
            limit_lsb, scale = known[role]
            burst_lsb = math.floor(self.motor_burst_current_ma / scale)
            if not fw_blocked and self.fw_max_flux_lsb > 0:
                rem_sq = burst_lsb * burst_lsb - self.fw_max_flux_lsb * self.fw_max_flux_lsb
                q_budget = math.isqrt(rem_sq) if rem_sq > 0 else 0
                return q_budget - int(limit_lsb)
            return burst_lsb - int(limit_lsb)
        role = min(("leader", "follower"), key=room)
        limit_lsb, scale = known[role]
        name = self.leader_name if role == "leader" else self.follower_name
        fw_note = (
            f" together with field weakening ({self._fw_clamp_ma():.0f} mA)"
            if (not fw_blocked and self.fw_max_flux_lsb > 0)
            else ""
        )
        return (f"{role.capitalize()} '{name}' has a torque limit "
                f"(PID_TORQUE_FLUX_LIMITS) of {limit_lsb * scale:.0f} mA "
                f"({limit_lsb} LSB){fw_note}, which leaves no room under "
                f"motor_burst_current_ma ({self.motor_burst_current_ma:.0f} mA)")

    def _ff_torque_refused_msg(self, reason):
        torque_blocked = self._ff_torque_requested() and self.ff_max_torque_lsb == 0
        if torque_blocked:
            fw_hint = " (or lower FW_MAX_MA)" if self.fw_max_flux_lsb > 0 else ""
            return (f"torque feedforward refused: {reason}. The TMC4671 adds the "
                    f"0x65 torque offset after that limit (datasheet Figure 32), "
                    f"so any torque feedforward could push the motor past its "
                    f"burst rating. Lower run_current (and homing_current), or "
                    f"turn torque feedforward off (ACCEL_FF=0){fw_hint}.")
        return (f"field weakening refused: {reason}. The TMC4671 adds the "
                f"0x65 flux offset after that limit (datasheet Figure 32), "
                f"so any field weakening could push the motor past its "
                f"burst rating. Lower run_current (and homing_current), or "
                f"turn field weakening off (FW_MAX_MA=0).")

    def _ff_torque_trim_msg(self):
        """Describe a 0x65 clamp trimmed below requested mA, or None."""
        msgs = []
        if (self._ff_torque_requested()
                and 0 < self.ff_max_torque_lsb < self._ff_max_torque_lsb_requested):
            fw_clause = (
                f" (with {self._fw_clamp_ma():.0f} mA field weakening)"
                if self.fw_max_flux_lsb > 0
                else ""
            )
            msgs.append(
                f"TMC4671 Sync '{self.name}': torque feedforward clamp trimmed "
                f"to {self._ff_clamp_ma():.0f} mA (of "
                f"{self.ff_max_torque_ma:.0f} mA requested){fw_clause} so vector "
                f"stator current stays within motor_burst_current_ma "
                f"({self.motor_burst_current_ma:.0f} mA)."
            )
        if (self._fw_requested()
                and 0 < self.fw_max_flux_lsb < self._fw_max_flux_lsb_requested):
            msgs.append(
                f"TMC4671 Sync '{self.name}': field-weakening flux clamp trimmed "
                f"to {self._fw_clamp_ma():.0f} mA (of "
                f"{self.ff_field_weakening_max_ma:.0f} mA requested) so vector "
                f"stator current stays within motor_burst_current_ma "
                f"({self.motor_burst_current_ma:.0f} mA)."
            )
        return "\n".join(msgs) if msgs else None

    def _driver_torque_limit(self, driver, read_live):
        """Return (limit_lsb, current_scale_ma_lsb) for one driver.

        Uses the larger of the configured run/homing current limits and, when
        ``read_live`` is set, the live PID_TORQUE_FLUX_LIMITS register. Returns
        ``(None, scale)`` when nothing is known (zero headroom).
        """
        ch = getattr(driver, "current_helper", None)
        scale = getattr(ch, "current_scale", None) if ch is not None else None
        if not scale or scale <= 0.0:
            scale = self.equalizer_current_scale_ma_lsb
        limits = []
        if ch is not None:
            for attr in ("run_current", "homing_current"):
                cur = getattr(ch, attr, None)
                if cur is not None:
                    limits.append(int(round(float(cur) * 1e3 / scale)))
        if read_live:
            mcu_tmc = driver.mcu_tmc
            name_to_reg = getattr(mcu_tmc, "name_to_reg", None)
            if name_to_reg is None or "PID_TORQUE_FLUX_LIMITS" in name_to_reg:
                limits.append(
                    int(mcu_tmc.get_register("PID_TORQUE_FLUX_LIMITS")) & 0xFFFF)
        if not limits:
            return None, scale
        return max(limits), scale

    def _read_torque_limits(self, read_live):
        return {
            "leader": self._driver_torque_limit(self.leader, read_live),
            "follower": self._driver_torque_limit(self.follower, read_live),
        }

    def set_ff_table(self, enable, max_gap_ticks=FF_TABLE_DEFAULT_MAX_GAP_TICKS,
                     polarity="auto", guard_ticks=FF_TABLE_DEFAULT_GUARD_TICKS,
                     min_delta_counts=FF_TABLE_DEFAULT_MIN_DELTA_COUNTS):
        """Select the MCU feedforward source: host table (True) or in-ISR differences.

        The MCU empties its table queue and forgets the learned polarity on every
        call. The torque clamp sent by tmc4671_sync_config_ff keeps applying to
        table values, so the burst-current trim stays in force whichever source
        is active.
        """
        max_gap_ticks = clamp_ff_table_max_gap_ticks(max_gap_ticks)
        self.ff_table_enabled = bool(enable)
        self.cmd_sync_config_ff_table.send([
            self.sync_oid, 1 if self.ff_table_enabled else 0, max_gap_ticks,
            FF_TABLE_POLARITIES[polarity],
            max(0, min(255, int(guard_ticks))),
            max(1, min(65535, int(min_delta_counts))),
        ])

    def queue_ff_entry(self, clock, vel_rpm, torque_lsb, minclock=0, motor=0):
        """Queue one host-computed feedforward entry for MCU clock ``clock``.

        ``motor`` is 0 for the pair (position_equalizer) or the leader
        (feedforward mode), 1 for the follower in feedforward mode. Values are
        clamped here to what the MCU accepts; the MCU clamps again to the
        configured velocity and (burst-trimmed) torque limits.
        """
        vel, torque = clamp_ff_table_entry(vel_rpm, torque_lsb)
        self.cmd_sync_queue_ff.send(
            [self.sync_oid, 1 if motor else 0, int(clock) & 0xFFFFFFFF, vel, torque],
            minclock=minclock, reqclock=clock)

    def get_ff_table_status(self, motor=0):
        return self.cmd_sync_ff_table_status.send(
            [self.sync_oid, 1 if motor else 0])

    def _ff_table_text(self):
        """DUMP_SYNC lines for the host feedforward table; empty while it is off."""
        if not self.ff_table_enabled:
            return ""
        if self.sync_mode == SYNC_MODE_FEEDFORWARD or len(self._ff_table_streams) > 1:
            motors = ((0, " '%s'" % (self.leader_name,)),
                      (1, " '%s'" % (self.follower_name,)))
        else:
            motors = ((0, ""),)
        text = ""
        for motor, label in motors:
            params = self.get_ff_table_status(motor)
            if not isinstance(params, dict):
                text += "Feedforward table%s: on (no status from MCU)\n" % (label,)
                continue
            polarity = {1: "same", 2: "opposite"}.get(
                params.get('polarity', 0), "not learned yet")
            fault = (" GUARD TRIPPED (table ignored: its sign kept disagreeing with the"
                     " drive's motion)" if params.get('fault', 0) else "")
            host = ""
            if self._ff_table_error is not None:
                host = " HOST GENERATOR STOPPED (%s)" % (self._ff_table_error,)
            else:
                for m, gen, sender, _ in self._ff_table_streams:
                    if m != motor:
                        continue
                    host = " sent=%d" % (sender.sent,)
                    if gen.jumps:
                        host += " position_jumps=%d" % (gen.jumps,)
            text += ("Feedforward table%s: on, queued=%d applied=%d underruns=%d "
                     "rejected=%d polarity=%s%s%s\n"
                     % (label, params.get('queued', 0), params.get('applied', 0),
                        params.get('underruns', 0), params.get('rejected', 0),
                        polarity, fault, host))
        return text

    # ------------------------------------------------------------------
    # Host-computed feedforward table (ff_source: host_table)
    # ------------------------------------------------------------------

    def _resolve_ff_table_setup(self):
        """Steppers, kinematics and belt model for the table generator.

        Raises printer.command_error when the machine is not one the generator
        can model, so SYNC_START can refuse before it changes anything.
        """
        def fail(msg):
            return self.printer.command_error(
                f"TMC4671 Sync '{self.name}': ff_source: host_table {msg}")
        toolhead = self._lookup_optional('toolhead')
        get_kin = getattr(toolhead, 'get_kinematics', None)
        if get_kin is None:
            raise fail("needs a toolhead")
        kin = get_kin()
        kin_module = type(kin).__module__.rsplit('.', 1)[-1]
        supported = load_ff_table_module().SUPPORTED_KINEMATICS
        if kin_module not in supported:
            raise fail(f"supports {' and '.join(supported)} kinematics, "
                       f"not {kin_module}")
        steppers = {s.get_name(): s for s in kin.get_steppers()}
        for name in ("stepper_x", "stepper_y"):
            if name not in steppers:
                raise fail(f"could not find {name}")

        def motor_setup(index, role, driver_name):
            if driver_name.startswith("stepper_x"):
                own, own_axis = steppers["stepper_x"], 0
            elif driver_name.startswith("stepper_y"):
                own, own_axis = steppers["stepper_y"], 1
            else:
                raise fail(f"cannot tell which belt {role} '{driver_name}' "
                           f"drives (expected a stepper_x* or stepper_y* name)")
            if kin_module == "corexy":
                # stepper_x runs the x+y belt, stepper_y the x-y belt
                signs = (1.0, 1.0) if own_axis == 0 else (1.0, -1.0)
            else:
                signs = (1.0, 0.0) if own_axis == 0 else (0.0, 1.0)
            return {"motor": index, "own": own, "load_signs": signs,
                    "axis": own_axis}

        # Resolve front/rear motor end assignment for AWD span weighting
        leader_end = self.awd_leader_end
        if self.awd_follower_end == "auto":
            if self.sync_mode == SYNC_MODE_POSITION_EQUALIZER:
                follower_end = "front" if leader_end == "rear" else "rear"
            else:
                follower_end = leader_end
        else:
            follower_end = self.awd_follower_end

        # A pair shares one belt and one table unless AWD span weighting gives
        # each end of the belt its own load-torque split; independent motors
        # (feedforward mode) always get one table each.
        leader_motor = motor_setup(0, "Leader", self.leader_name)
        leader_motor["motor_end"] = leader_end
        motors = [leader_motor]
        if self.sync_mode == SYNC_MODE_FEEDFORWARD:
            follower_motor = motor_setup(1, "Follower", self.follower_name)
            follower_motor["motor_end"] = follower_end
            motors.append(follower_motor)
            if motors[0]["axis"] == motors[1]["axis"]:
                raise fail(
                    f"in sync_mode: feedforward expects one motor per belt, but "
                    f"'{self.leader_name}' and '{self.follower_name}' are on the "
                    f"same one")
        elif self.awd_span_weighting or self._has_follower_cogging_override():
            # In position_equalizer mode both motors share the same belt,
            # with opposite front/rear span weights or per-motor cogging LUTs.
            motors.append({
                "motor": 1,
                "own": leader_motor["own"],
                "load_signs": leader_motor["load_signs"],
                "axis": leader_motor["axis"],
                "motor_end": follower_end,
            })
        own, load_signs = motors[0]["own"], motors[0]["load_signs"]
        # Infer bed travel bounds for AWD span weighting from kinematics rails
        # when not explicitly configured (safe 0..300 mm fallback).
        x_min, x_max = 0.0, 300.0
        y_min, y_max = 0.0, 300.0
        rails = getattr(kin, "rails", None)
        if rails is not None and len(rails) >= 2:
            try:
                x_min, x_max = rails[0].get_range()
                y_min, y_max = rails[1].get_range()
            except Exception:
                pass
        if self.awd_span_x_min is not None:
            x_min = self.awd_span_x_min
        if self.awd_span_x_max is not None:
            x_max = self.awd_span_x_max
        if self.awd_span_y_min is not None:
            y_min = self.awd_span_y_min
        if self.awd_span_y_max is not None:
            y_max = self.awd_span_y_max
        if x_max < x_min or y_max < y_min:
            raise fail("awd_span bounds must have max >= min")
        # With a [belt_frequency_map] the load models follow the local frequency;
        # the configured value (or the middle of the map) is only where they start
        belt_map = self._lookup_optional('belt_frequency_map')
        start = {}
        for axis in ("x", "y"):
            freq = getattr(self, f"ff_table_belt_freq_{axis}")
            if freq is None and belt_map is not None:
                freq = belt_map.get_mid_freq(axis)
            # A load gain of 0 makes the frequency irrelevant; 100 Hz is a placeholder
            start[axis] = freq or 100.0
        return {
            "toolhead": toolhead, "kinematics": kin_module,
            "own": own, "a": steppers["stepper_x"], "b": steppers["stepper_y"],
            "load_signs": load_signs, "motors": motors,
            "belt": ((start["x"], self.ff_table_damping_ratio_x),
                     (start["y"], self.ff_table_damping_ratio_y)),
            "belt_freq": belt_map.get_freq if belt_map is not None else None,
            "span_bounds": (x_min, x_max, y_min, y_max),
        }

    def _make_ff_table_samplers(self, setup, own):
        """sample(start_time, step_time, count) callables for own, A and B."""
        steppers = (own, setup["a"], setup["b"])
        if self._ff_table_sampler_factory is not None:
            return tuple(self._ff_table_sampler_factory(st) for st in steppers)
        import chelper
        ffi_main, ffi_lib = chelper.get_ffi()
        scratch = {"size": 0, "buf": None}

        def make(stepper):
            sk = stepper.get_stepper_kinematics()

            def sample(start_time, step_time, count):
                if scratch["size"] < count:
                    scratch["buf"] = ffi_main.new("double[]", count)
                    scratch["size"] = count
                n = ffi_lib.itersolve_sample_positions(
                    sk, start_time, step_time, count, scratch["buf"])
                return list(scratch["buf"][0:n])
            return sample
        return tuple(make(st) for st in steppers)

    @staticmethod
    def _ff_table_max_speed(toolhead, mod):
        """Fastest planned stepper speed the generator still treats as motion."""
        try:
            max_velocity = float(getattr(toolhead, 'max_velocity'))
        except (AttributeError, TypeError, ValueError):
            return mod.MAX_SPEED_MM_S
        # A CoreXY belt moves up to sqrt(2) faster than the toolhead; leave margin
        # for the input smoother's pre-lead on top.
        return max(100.0, 3.0 * max_velocity)

    def _start_ff_table(self, setup):
        """Turn the MCU table on and start streaming entries (sync is running)."""
        mod = load_ff_table_module()
        mcu = self.leader.mcu_tmc.tmc_spi.spi.get_mcu()
        tick = 1.0 / float(self.sync_rate)
        vel_per_mm_s = (60.0 / self.equalizer_rotation_distance
                        * self.ff_vel_pole_ratio * self.ff_pos_poles)
        max_gap_ticks = clamp_ff_table_max_gap_ticks(
            max(FF_TABLE_DEFAULT_MAX_GAP_TICKS, 4 * self.ff_table_entry_ticks))
        start_time = setup["toolhead"].get_last_move_time()
        x_min, x_max, y_min, y_max = setup["span_bounds"]
        if self.ff_table_motors_per_belt is not None:
            motors_per_belt = self.ff_table_motors_per_belt
        elif self.sync_mode == SYNC_MODE_POSITION_EQUALIZER or self.awd_span_weighting:
            motors_per_belt = 2
        else:
            motors_per_belt = 1
        rail_friction_ma_per_n = (
            mod.calc_friction_gain(
                motors_per_belt,
                self.equalizer_rotation_distance,
                self.ff_table_torque_constant_nm_per_a,
                kinematics=setup["kinematics"],
            )
            if self.rail_friction_ff_n > 0.0
            else 0.0
        )
        streams = []
        for motor in setup["motors"]:
            index = motor["motor"]
            # Each motor's table has its own load models: their state is per stream
            loads = tuple(mod.PlannedLoad(freq, zeta) for freq, zeta in setup["belt"])
            span_weight = (
                mod.AWDSpanWeighting(
                    x_min, x_max, y_min, y_max,
                    belt_axis=motor["axis"],
                    motor_end=motor["motor_end"],
                    fixed_span_mm=self.awd_span_fixed_mm,
                    kinematics=setup["kinematics"],
                )
                if self.awd_span_weighting
                else None
            )
            if self._cogging_lut_active():
                if index == 1 and self.cogging_lut_follower_harmonics is not None:
                    motor_harmonics = self.cogging_lut_follower_harmonics
                else:
                    motor_harmonics = self.cogging_lut_harmonics
                cogging_lut = (
                    mod.CoggingHarmonicLUT(
                        motor_harmonics,
                        rotation_distance_mm=self.equalizer_rotation_distance,
                        gain=self.cogging_lut_gain,
                    )
                    if motor_harmonics
                    else None
                )
            else:
                cogging_lut = None
            mode_space_coupling = (
                mod.CoreXYModeSpaceCoupling(
                    x_min, x_max, y_min, y_max,
                    belt_share=self.mode_space_belt_share,
                    fixed_span_mm=self.awd_span_fixed_mm,
                    kinematics=setup["kinematics"],
                )
                if (self.mode_space_ff and setup["kinematics"] == "corexy")
                else None
            )
            gen = mod.FFTableGenerator(
                tick, vel_per_mm_s, self.ff_velocity_gain,
                self.ff_table_rotor_ma_per_m_s2,
                (self.ff_table_load_x_ma_per_m_s2, self.ff_table_load_y_ma_per_m_s2),
                motor["load_signs"], loads, self.equalizer_current_scale_ma_lsb,
                lambda: self.ff_max_torque_lsb, kinematics=setup["kinematics"],
                entry_ticks=self.ff_table_entry_ticks,
                time_offset=self.ff_table_time_offset,
                max_speed=self._ff_table_max_speed(setup["toolhead"], mod),
                belt_freq=setup["belt_freq"],
                belt_inverse_mode=self.belt_inverse_mode,
                span_weight=span_weight,
                rail_friction_ff_n=self.rail_friction_ff_n,
                rail_friction_ma_per_n=rail_friction_ma_per_n,
                rail_friction_v0_mm_s=self.rail_friction_v0_mm_s,
                cogging_lut=cogging_lut,
                recoil_gain=self.ff_table_recoil_gain,
                mode_space_coupling=mode_space_coupling)
            sender = mod.FFTableSender(
                lambda clock, vel, torque, minclock, _m=index: self.queue_ff_entry(
                    clock, vel, torque, minclock=minclock, motor=_m),
                mcu.print_time_to_clock,
                mcu.seconds_to_clock(max_gap_ticks * tick))
            samplers = self._make_ff_table_samplers(setup, motor["own"])
            gen.start(start_time, motor["own"].get_commanded_position(),
                      setup["a"].get_commanded_position(),
                      setup["b"].get_commanded_position())
            streams.append((index, gen, sender, samplers))
        self._ff_table_streams = streams
        self._ff_table_error = None
        self.set_ff_table(True, max_gap_ticks=max_gap_ticks,
                          polarity=self.ff_table_polarity)
        self.printer.lookup_object('motion_queuing').register_flush_callback(
            self._ff_table_flush)

    def _stop_ff_table(self):
        """Stop streaming entries (host side only; the MCU is told separately)."""
        if not self._ff_table_streams:
            return
        for _, gen, _, _ in self._ff_table_streams:
            gen.stop()
        self._ff_table_streams = []
        try:
            self.printer.lookup_object('motion_queuing').unregister_flush_callback(
                self._ff_table_flush)
        except Exception:
            logging.exception("TMC4671 Sync '%s': could not unregister the "
                              "feedforward table flush callback", self.name)

    def _ff_table_flush(self, flush_time, step_gen_time):
        """Motion flush callback: queue the entries up to the step generation time.

        Never raises: a failure here must not break motion. Every generator is
        stopped instead, the MCU tables then run dry and zero the offsets.
        """
        if not self._ff_table_streams or not self._is_sync_active:
            return
        try:
            for _, gen, sender, samplers in self._ff_table_streams:
                s_own, s_a, s_b = samplers
                sender.push(gen.generate(s_own, s_a, s_b, step_gen_time))
        except Exception as e:
            self._ff_table_error = str(e) or type(e).__name__
            logging.exception("TMC4671 Sync '%s': feedforward table generation "
                              "failed; table stopped", self.name)
            for _, gen, _, _ in self._ff_table_streams:
                gen.stop()

    def _send_ff_config(self):
        self.cmd_sync_config_ff.send([
            self.sync_oid,
            self.ff_vel_gain_q16,
            self.ff_accel_gain_q16,
            self.ff_accel_lpf_alpha_q16,
            self.ff_max_vel,
            self.ff_max_torque_lsb,
        ])

    def _send_fw_config(self):
        if self.cmd_sync_config_fw is None:
            return
        self.cmd_sync_config_fw.send([
            self.sync_oid,
            self.fw_vel_knee_counts,
            self.fw_slope_q16,
            self.fw_max_flux_lsb,
        ])
        self._fw_sent_nonzero = self.fw_max_flux_lsb > 0

    def _send_recoil_config(self):
        if self.cmd_sync_config_recoil is None:
            return
        self.cmd_sync_config_recoil.send([
            self.sync_oid,
            self.ff_recoil_w2_q16,
            self.ff_recoil_damp_q16,
            self.ff_recoil_gain_q16,
        ])
        self._recoil_sent_nonzero = self.ff_recoil_gain_q16 > 0

    def _settle_reduced_ff_clamp(self):
        """Wait until the MCU has applied a reduced torque-FF clamp.

        The status query is a barrier on the default command queue, so its
        reply means tmc4671_sync_config_ff has been processed. Waiting a few
        sync periods more lets the ISR overwrite 0x65 with a clamped value.
        """
        params = self.cmd_sync_status.send([self.sync_oid])
        if isinstance(params, dict) and "max_isr_cycles" in params:
            # The MCU resets max_isr_cycles on every status read; keep it.
            self._isr_max_carry = max(self._isr_max_carry,
                                      int(params["max_isr_cycles"]))
        reactor = self.printer.get_reactor()
        pause = getattr(reactor, "pause", None)
        if pause is not None:
            pause(reactor.monotonic() + 3.0 / float(self.sync_rate))

    def _guarded_torque_limit_write(self, role, new_val, do_write, read_back):
        """Write PID_TORQUE_FLUX_LIMITS during sync without ever letting
        vector stator current sqrt((limit + torque_ff)^2 + flux_ff^2) exceed
        the burst rating.

        Before the write, both clamps are recomputed with the larger of the old
        and new limit and, if either shrinks, applied on the MCU first. After
        the write, the register is read back and the clamps follow the real value.
        """
        ff_was_on = self.ff_max_torque_lsb > 0 or self.fw_max_flux_lsb > 0
        limits = dict(self._torque_limits)
        old_limit, scale = limits.get(role, (None, None))
        if not scale:
            scale = self.equalizer_current_scale_ma_lsb
        pending = int(new_val) & 0xFFFF
        worst = pending if old_limit is None else max(int(old_limit), pending)
        limits[role] = (worst, scale)
        _, fw_max_flux = self._fw_values(limits)
        _, max_torque, accel_gain = self._ff_torque_values(limits, fw_max_flux)
        recoil_gain = (
            self._ff_recoil_gain_q16_requested
            if (max_torque > 0 and self.sync_mode == SYNC_MODE_POSITION_EQUALIZER)
            else 0
        )
        ff_changed = (max_torque, accel_gain) != (self.ff_max_torque_lsb,
                                                  self.ff_accel_gain_q16)
        recoil_changed = recoil_gain != self.ff_recoil_gain_q16
        fw_changed = fw_max_flux != self.fw_max_flux_lsb
        if ff_changed or recoil_changed or fw_changed:
            lowered_ff = max_torque < self.ff_max_torque_lsb
            lowered_fw = fw_max_flux < self.fw_max_flux_lsb
            self._apply_ff_torque_headroom(limits)
            if fw_changed:
                self._send_fw_config()
            if recoil_changed:
                self._send_recoil_config()
            if ff_changed:
                self._send_ff_config()
            if ((lowered_ff and (self._ff_accel_gain_q16_requested
                                 or self._ff_recoil_gain_q16_requested
                                 or self._ff_table_torque_requested()))
                    or (lowered_fw and self._fw_requested())):
                self._settle_reduced_ff_clamp()
        else:
            self._torque_limits = limits
        try:
            return do_write()
        finally:
            live = int(read_back()) & 0xFFFF
            limits = dict(self._torque_limits)
            limits[role] = (live, scale)
            _, fw_max_flux = self._fw_values(limits)
            _, max_torque, accel_gain = self._ff_torque_values(limits, fw_max_flux)
            recoil_gain = (
                self._ff_recoil_gain_q16_requested
                if (max_torque > 0 and self.sync_mode == SYNC_MODE_POSITION_EQUALIZER)
                else 0
            )
            ff_changed = (max_torque, accel_gain) != (self.ff_max_torque_lsb,
                                                      self.ff_accel_gain_q16)
            recoil_changed = recoil_gain != self.ff_recoil_gain_q16
            fw_changed = fw_max_flux != self.fw_max_flux_lsb
            self._apply_ff_torque_headroom(limits)
            if fw_changed:
                self._send_fw_config()
            if recoil_changed:
                self._send_recoil_config()
            if ff_changed:
                self._send_ff_config()
            reason = self._ff_torque_blocked_reason()
            if ff_was_on and reason is not None:
                # Mid-sync the write itself is not refused: the trim to 0
                # keeps the motor within its burst rating, and SYNC_TUNE and
                # the next SYNC_START refuse until the user turns FF/FW off.
                torque_blocked = (self._ff_torque_requested()
                                  and self.ff_max_torque_lsb == 0)
                if torque_blocked:
                    msg = (f"TMC4671 Sync '{self.name}': torque feedforward "
                           f"switched off during sync because {reason}. "
                           f"SYNC_TUNE and SYNC_START will refuse it until "
                           f"run_current is lowered or ACCEL_FF=0.")
                else:
                    msg = (f"TMC4671 Sync '{self.name}': field weakening "
                           f"switched off during sync because {reason}. "
                           f"SYNC_TUNE and SYNC_START will refuse it until "
                           f"run_current is lowered or FW_MAX_MA=0.")
                logging.warning(msg)
                gcode = self.printer.lookup_object("gcode", None)
                if gcode is not None and hasattr(gcode, "respond_info"):
                    gcode.respond_info(msg)

    # ------------------------------------------------------------------
    # Chip identity check (finding 14a)
    # ------------------------------------------------------------------

    def _configured_register(self, driver, reg_name):
        get_fields = getattr(driver.mcu_tmc, "get_fields", None)
        if get_fields is None:
            return None
        registers = getattr(get_fields(), "registers", None)
        if registers is None:
            return None
        return registers.get(reg_name)

    def _verify_driver_identity(self):
        """Refuse to arm if either TMC4671 has reset or does not identify.

        The single SYNC_START reset check (finding 14a). For each driver:
        CHIPINFO_SI_TYPE must read "4671", and MOTOR_TYPE_N_POLE_PAIRS must
        match the value the host configured (the power-on value is called out
        as a reset). Leader and follower must then report the same motor.

        Runs at SYNC_START before anything is changed (no trapq unlink, no
        follower arming, no feedforward config), while TIM6 is stopped, so
        the multiplexed CHIPINFO read needs no pause.
        """
        problems = []
        lives = []
        for role, driver, dname in (
                ("Leader", self.leader, self.leader_name),
                ("Follower", self.follower, self.follower_name)):
            mcu_tmc = driver.mcu_tmc
            si_type = mcu_tmc.get_register("CHIPINFO_SI_TYPE")
            live = mcu_tmc.get_register("MOTOR_TYPE_N_POLE_PAIRS")
            expected = self._configured_register(
                driver, "MOTOR_TYPE_N_POLE_PAIRS")
            problems.extend(check_driver_identity(
                "%s '%s'" % (role, dname), si_type, live, expected))
            lives.append(int(live) & MOTOR_TYPE_N_POLE_PAIRS_MASK)
        if not problems and lives[0] != lives[1]:
            problems.append(
                "Leader '%s' and Follower '%s' report different "
                "MOTOR_TYPE_N_POLE_PAIRS (%s vs %s); a sync pair needs "
                "matched motors" % (
                    self.leader_name, self.follower_name,
                    describe_motor_type_n_pole_pairs(lives[0]),
                    describe_motor_type_n_pole_pairs(lives[1])))
        if problems:
            raise self.printer.command_error(
                "TMC4671 Sync '%s' refused to start: %s. If a driver has "
                "reset, run FIRMWARE_RESTART so it is re-initialized and "
                "re-aligned before syncing." % (self.name, "; ".join(problems)))

    # ------------------------------------------------------------------
    # STATUS-pin fault interlock (finding 14b, host side)
    # ------------------------------------------------------------------

    def _setup_status_interlock(self, config):
        ppins = self.printer.lookup_object("pins")
        buttons = self.printer.load_object(config, "buttons")
        for role, dname in (("leader", self.leader_name),
                            ("follower", self.follower_name)):
            section = "tmc4671 %s" % (dname,)
            if not config.has_section(section):
                raise config.error(
                    "[tmc4671_sync %s]: status_interlock needs [%s]"
                    % (self.name, section))
            pin = config.getsection(section).get("diag_pin", None)
            if pin is None:
                raise config.error(
                    "[tmc4671_sync %s]: status_interlock needs diag_pin in "
                    "[%s] (the TMC4671 STATUS output)" % (self.name, section))
            # The same pin may also back the homing virtual endstop.
            ppins.allow_multi_use_pin(pin)
            self._status_pins[role] = pin
            buttons.register_buttons(
                [pin], (lambda t, st, r=role: self._handle_status_pin(r, t, st)))

    def _status_helper(self, role):
        driver = self.leader if role == "leader" else self.follower
        return getattr(driver, "virtual_pin_helper", None) if driver else None

    def _set_running_status_masks(self, mask):
        # Try both drivers even if one fails, then report the first error.
        first_error = None
        for role in ("leader", "follower"):
            try:
                helper = self._status_helper(role)
                if helper is None:
                    raise self.printer.command_error(
                        "TMC4671 Sync '%s': %s driver has no STATUS_MASK "
                        "helper" % (self.name, role))
                helper.set_running_status_mask(mask)
            except Exception as e:
                if first_error is None:
                    first_error = e
        if first_error is not None:
            raise first_error

    def _arm_status_interlock(self):
        if not self.status_interlock:
            return
        # Armed before the mask writes: with flags cleared and only
        # ADC_I_CLIPPED in the mask, any edge reported from here on is a fault.
        self._status_interlock_armed = True
        try:
            self._set_running_status_masks(STATUS_FAULT_MASK_ADC_I_CLIPPED)
        except Exception:
            self._status_interlock_armed = False
            raise
        # A pin already reading "asserted" produces no new edge, so the
        # interlock would never fire. That means a fault is already present
        # or diag_pin has the wrong polarity; refuse either way. An assertion
        # left over from a homing stall gets the grace window to be released.
        reactor = self.printer.get_reactor()
        for role in ("leader", "follower"):
            homing_end = getattr(self._status_helper(role), "homing_end_time", 0.)
            settle = homing_end + STATUS_HOMING_GRACE_S
            if (self._status_pin_state[role]
                    and self._status_pin_time[role] < settle
                    and reactor.monotonic() < settle + 0.010):
                reactor.pause(settle + 0.010)
        stuck = [
            self.leader_name if role == "leader" else self.follower_name
            for role in ("leader", "follower")
            if self._status_pin_state[role]
            and not getattr(self._status_helper(role), "homing_mask_active", False)
        ]
        if stuck:
            self._status_interlock_armed = False
            raise self.printer.command_error(
                "TMC4671 Sync '%s': STATUS pin of %s reads asserted with only "
                "ADC_I_CLIPPED in STATUS_MASK and STATUS_FLAGS cleared. Either "
                "the driver is clipping its current ADC or diag_pin has the "
                "wrong polarity; the interlock cannot work until this is "
                "fixed." % (self.name, ", ".join(stuck)))

    def _disarm_status_interlock(self):
        if not self.status_interlock:
            return
        self._status_interlock_armed = False
        self._set_running_status_masks(0)

    def _handle_status_pin(self, role, eventtime, state):
        self._status_pin_state[role] = state
        self._status_pin_time[role] = eventtime
        if not state or not self._status_interlock_armed:
            return
        helper = self._status_helper(role)
        if helper is not None and helper.homing_mask_active:
            return  # homing mask in place: STATUS is the virtual endstop
        homing_end = getattr(helper, "homing_end_time", 0.) if helper else 0.
        if eventtime < homing_end + STATUS_HOMING_GRACE_S:
            # Possibly a late report of a homing-mask edge. Re-check once the
            # grace window is over; a latched ADC_I_CLIPPED stays asserted.
            reactor = self.printer.get_reactor()
            waketime = homing_end + STATUS_HOMING_GRACE_S + 0.010
            if self._status_recheck_timer is None:
                self._status_recheck_timer = reactor.register_timer(
                    self._recheck_status_pins, waketime)
            else:
                reactor.update_timer(self._status_recheck_timer, waketime)
            return
        self._trip_status_interlock(role)

    def _recheck_status_pins(self, eventtime):
        for role in ("leader", "follower"):
            helper = self._status_helper(role)
            if (self._status_interlock_armed and self._status_pin_state[role]
                    and not (helper is not None and helper.homing_mask_active)):
                self._trip_status_interlock(role)
                break
        return self.printer.get_reactor().NEVER

    def _trip_status_interlock(self, role):
        # Shut down first: reading STATUS_FLAGS for the message would add a
        # host round trip before the MCUs stop.
        dname = self.leader_name if role == "leader" else self.follower_name
        self._status_interlock_armed = False
        self.printer.invoke_shutdown(
            "AWD STATUS interlock: TMC4671 '%s' asserted its STATUS pin "
            "(running mask ADC_I_CLIPPED) during sync" % (dname,))

    def handle_mcu_identify(self):
        # Look up the TMC4671 driver objects
        self.leader = self.printer.lookup_object(f"tmc4671 {self.leader_name}")
        self.follower = self.printer.lookup_object(f"tmc4671 {self.follower_name}")
        
        if not hasattr(self.leader, 'mcu_tmc') or not hasattr(self.follower, 'mcu_tmc'):
            raise self.printer.command_error(
                "TMC4671 Leader/Follower sync requires valid tmc4671 objects"
            )

        mcu = self.leader.mcu_tmc.tmc_spi.spi.get_mcu()
        if mcu is not self.follower.mcu_tmc.tmc_spi.spi.get_mcu():
            raise self.printer.command_error(
                "TMC4671 Leader/Follower sync requires both drivers to be on the same MCU"
            )

        existing_sync = getattr(mcu, "_tmc4671_sync_name", None)
        if existing_sync is not None and existing_sync != self.name:
            raise self.printer.command_error(
                f"Only one [tmc4671_sync] instance is supported per MCU "
                f"(already configured by '{existing_sync}', cannot also register '{self.name}')"
            )
        mcu._tmc4671_sync_name = self.name
            
        leader_spi_oid = self.leader.get_spi_oid() if hasattr(self.leader, 'get_spi_oid') else None
        follower_spi_oid = self.follower.get_spi_oid() if hasattr(self.follower, 'get_spi_oid') else None

        if leader_spi_oid is None or follower_spi_oid is None:
             raise self.printer.command_error("Could not determine SPI OID for TMC4671 drivers")
             
        if leader_spi_oid == follower_spi_oid:
             raise self.printer.command_error(
                 "TMC4671 Leader/Follower sync requires distinct leader and follower drivers"
             )

        # Configured torque limits bound the torque-feedforward headroom from
        # the first config command on (no SPI yet; SYNC_START re-reads live).
        self._apply_ff_torque_headroom(self._read_torque_limits(read_live=False))
        reason = self._ff_torque_blocked_reason()
        if reason is not None:
            logging.warning(
                "TMC4671 Sync '%s': configured %s SYNC_START will refuse to "
                "start until this is fixed.", self.name,
                self._ff_torque_refused_msg(reason))

        if self.follower_stepper_name is not None:
            self.follower_stepper = self.printer.lookup_object(
                f"kalico_follower_stepper {self.follower_stepper_name}")
            if self._rotation_distance_configured is None and hasattr(
                self.follower_stepper.stepper, "get_rotation_distance"
            ):
                rot_dist = self.follower_stepper.stepper.get_rotation_distance()[0]
                if rot_dist > 0.0:
                    self.equalizer_rotation_distance = rot_dist
                    try:
                        self._recompute_equalizer_params()
                    except ValueError as e:
                        raise self.printer.command_error(
                            f"[tmc4671_sync {self.name}]: {e}"
                        )

        # Allocate our custom synced spi oid
        self.sync_oid = mcu.create_oid()
        mcu.add_config_cmd(
            f"config_tmc4671_sync oid={self.sync_oid} "
            f"leader_spi_oid={leader_spi_oid} follower_spi_oid={follower_spi_oid} "
            f"traj_decim={self.trajectory_decimation} sync_mode={self.sync_mode} "
            f"eq_gain_q16={self.eq_gain_q16} eq_deadband={self.eq_deadband} "
            f"max_trim={self.max_trim_counts} slosh_gain_q8={self.slosh_gain_q8}"
        )
        mcu.add_config_cmd(
            f"tmc4671_sync_config_eq oid={self.sync_oid} "
            f"eq_gain_q16={self.eq_gain_q16} eq_deadband={self.eq_deadband} "
            f"max_trim={self.max_trim_counts} lpf_alpha_q16={self.eq_lpf_alpha_q16} "
            f"freeze_vel={self.eq_freeze_vel_counts} "
            f"freeze_accel={self.eq_freeze_accel_counts} "
            f"zoh_lead={1 if self.equalizer_zoh_lead else 0}"
        )
        mcu.add_config_cmd(
            f"tmc4671_sync_config_ff oid={self.sync_oid} "
            f"vel_gain_q16={self.ff_vel_gain_q16} "
            f"accel_gain_q16={self.ff_accel_gain_q16} "
            f"accel_lpf_alpha_q16={self.ff_accel_lpf_alpha_q16} "
            f"max_vel={self.ff_max_vel} "
            f"max_torque_lsb={self.ff_max_torque_lsb}"
        )
        mcu.add_config_cmd(
            f"tmc4671_sync_config_guard oid={self.sync_oid} "
            f"div_thresh_lsb={self.div_thresh_lsb} "
            f"div_ticks={self.div_ticks}"
        )
        # Ensure soft RESTART stops TIM6 before host re-runs TMC4671 register init
        mcu.add_config_cmd(
            f"tmc4671_sync_stop oid={self.sync_oid}", on_restart=True
        )

        self.cmd_sync_status = mcu.lookup_query_command(
            "tmc4671_sync_status oid=%c",
            "tmc4671_sync_status_response oid=%c cycle_count=%u overrun_count=%u"
            " paused_count=%u eq_frozen_count=%u last_leader_value=%u"
            " last_follower_value=%u trim_counts=%i max_isr_cycles=%u"
            " last_isr_cycles=%u last_vel_ff=%i last_torque_ff=%hi",
            oid=self.sync_oid
        )
        self.cmd_sync_config_eq = mcu.lookup_command(
            "tmc4671_sync_config_eq oid=%c eq_gain_q16=%u eq_deadband=%hu"
            " max_trim=%i lpf_alpha_q16=%hu freeze_vel=%u freeze_accel=%u"
            " zoh_lead=%c"
        )
        self.cmd_sync_config_ff = mcu.lookup_command(
            "tmc4671_sync_config_ff oid=%c vel_gain_q16=%u accel_gain_q16=%u"
            " accel_lpf_alpha_q16=%hu max_vel=%i max_torque_lsb=%hu"
        )
        fw_cmd_fmt = (
            "tmc4671_sync_config_fw oid=%c vel_knee=%u slope_q16=%u"
            " max_flux_lsb=%hu"
        )
        try_lookup = getattr(mcu, "try_lookup_command", None)
        if try_lookup is not None:
            self.cmd_sync_config_fw = try_lookup(fw_cmd_fmt)
        else:
            self.cmd_sync_config_fw = mcu.lookup_command(fw_cmd_fmt)
        if self.cmd_sync_config_fw is not None:
            mcu.add_config_cmd(
                f"tmc4671_sync_config_fw oid={self.sync_oid} "
                f"vel_knee={self.fw_vel_knee_counts} "
                f"slope_q16={self.fw_slope_q16} "
                f"max_flux_lsb={self.fw_max_flux_lsb}"
            )
            self._fw_sent_nonzero = self.fw_max_flux_lsb > 0
        elif self._fw_requested():
            raise self.printer.command_error(
                f"[tmc4671_sync {self.name}]: MCU firmware does not support "
                f"tmc4671_sync_config_fw; re-flash MCU firmware to enable "
                f"field weakening"
            )
        recoil_cmd_fmt = (
            "tmc4671_sync_config_recoil oid=%c w2_q16=%u damp_q16=%u"
            " gain_q16=%u"
        )
        if try_lookup is not None:
            self.cmd_sync_config_recoil = try_lookup(recoil_cmd_fmt)
        else:
            self.cmd_sync_config_recoil = mcu.lookup_command(recoil_cmd_fmt)
        if self.cmd_sync_config_recoil is not None:
            mcu.add_config_cmd(
                f"tmc4671_sync_config_recoil oid={self.sync_oid} "
                f"w2_q16={self.ff_recoil_w2_q16} "
                f"damp_q16={self.ff_recoil_damp_q16} "
                f"gain_q16={self.ff_recoil_gain_q16}"
            )
            self._recoil_sent_nonzero = self.ff_recoil_gain_q16 > 0
        elif self._recoil_requested():
            raise self.printer.command_error(
                f"[tmc4671_sync {self.name}]: MCU firmware does not support "
                f"tmc4671_sync_config_recoil; re-flash MCU firmware to enable "
                f"in-ISR rotor recoil cancellation"
            )
        self.cmd_sync_config_guard = mcu.lookup_command(
            "tmc4671_sync_config_guard oid=%c div_thresh_lsb=%hu div_ticks=%hu"
        )
        # Host-computed feedforward table (off by default; nothing sends entries yet)
        self.cmd_sync_config_ff_table = mcu.lookup_command(
            "tmc4671_sync_config_ff_table oid=%c enable=%c max_gap_ticks=%c"
            " polarity=%c guard_ticks=%c min_delta=%hu"
        )
        if self.ff_source == "host_table":
            # Entries are paced with minclock, which stalls everything behind them
            # on the same command queue: give them a queue of their own.
            self.cmd_sync_queue_ff = mcu.lookup_command(
                FF_TABLE_QUEUE_MSG, cq=mcu.alloc_command_queue())
        else:
            self.cmd_sync_queue_ff = mcu.lookup_command(FF_TABLE_QUEUE_MSG)
        self.cmd_sync_ff_table_status = mcu.lookup_query_command(
            "tmc4671_sync_ff_table_status oid=%c motor=%c",
            "tmc4671_sync_ff_table_status_response oid=%c motor=%c enable=%c"
            " queued=%c polarity=%c fault=%c applied=%u underruns=%u rejected=%u",
            oid=self.sync_oid
        )
        self.cmd_sync_stop = mcu.lookup_command("tmc4671_sync_stop oid=%c")
        self.cmd_sync_start = mcu.lookup_command(
            "tmc4671_sync_start oid=%c clock=%u rest_ticks=%u pos_offset=%i")
        self.cmd_sync_pause = mcu.lookup_command("tmc4671_sync_pause oid=%c")
        self.cmd_sync_resume = mcu.lookup_command("tmc4671_sync_resume oid=%c")

        # NOTE: Wrappers are NOT installed here. They are only activated when
        # SYNC_START is called so that the heavy TMC4671 initialization sequence
        # does not flood the MCU command queue with useless pause/resume pairs.
        self._wrap_installed = False

        logging.info(f"TMC4671 Sync configured for Leader {self.leader_name} "
                     f"and Follower {self.follower_name} mode={self.sync_mode_name} "
                     f"at {self.sync_rate}Hz")

    def handle_connect(self):
        if self._enable_callbacks_registered:
            return
        stepper_enable = self.printer.lookup_object("stepper_enable", None)
        if stepper_enable is None:
            return
        for name in (self.leader_name, self.follower_name):
            try:
                enable_line = stepper_enable.lookup_enable(name)
                enable_line.register_state_callback(self._handle_stepper_enable)
            except Exception:
                pass
        self._enable_callbacks_registered = True

    def _handle_stepper_enable(self, print_time, is_enable):
        if not is_enable and self._is_sync_active:
            reactor = self.printer.get_reactor()
            reactor.register_callback(lambda ev: self._auto_stop_on_disable())

    def _auto_stop_on_disable(self):
        if not self._is_sync_active:
            return
        logging.info(
            "TMC4671 Sync '%s': auto-stopping active sync on motor disable",
            self.name,
        )
        self._stop_sync_internal(wait_for_moves=False)

    def _wrap_tmc_methods(self):
        if self._wrap_installed:
            return
        # Wrap leader
        self.old_leader_get_reg = self.leader.mcu_tmc.get_register
        self.old_leader_set_reg = self.leader.mcu_tmc.set_register_once
        self.old_leader_set_reg_m = self.leader.mcu_tmc.set_register
        self.old_leader_read_raw = getattr(self.leader.mcu_tmc, "_read_raw", None)
        self.old_leader_write_raw = getattr(self.leader.mcu_tmc, "_write_raw", None)
        
        self.leader.mcu_tmc.get_register = self._leader_get_reg
        self.leader.mcu_tmc.set_register_once = self._leader_set_reg
        self.leader.mcu_tmc.set_register = self._leader_set_reg_m
        if self.old_leader_read_raw is not None:
            self.leader.mcu_tmc._read_raw = self._leader_read_raw
        if self.old_leader_write_raw is not None:
            self.leader.mcu_tmc._write_raw = self._leader_write_raw

        # Wrap follower
        self.old_follower_get_reg = self.follower.mcu_tmc.get_register
        self.old_follower_set_reg = self.follower.mcu_tmc.set_register_once
        self.old_follower_set_reg_m = self.follower.mcu_tmc.set_register
        self.old_follower_read_raw = getattr(self.follower.mcu_tmc, "_read_raw", None)
        self.old_follower_write_raw = getattr(self.follower.mcu_tmc, "_write_raw", None)
        
        self.follower.mcu_tmc.get_register = self._follower_get_reg
        self.follower.mcu_tmc.set_register_once = self._follower_set_reg
        self.follower.mcu_tmc.set_register = self._follower_set_reg_m
        if self.old_follower_read_raw is not None:
            self.follower.mcu_tmc._read_raw = self._follower_read_raw
        if self.old_follower_write_raw is not None:
            self.follower.mcu_tmc._write_raw = self._follower_write_raw
        self._wrap_installed = True

    def _unwrap_tmc_methods(self):
        if not self._wrap_installed:
            return
        self.leader.mcu_tmc.get_register = self.old_leader_get_reg
        self.leader.mcu_tmc.set_register_once = self.old_leader_set_reg
        self.leader.mcu_tmc.set_register = self.old_leader_set_reg_m
        if self.old_leader_read_raw is not None:
            self.leader.mcu_tmc._read_raw = self.old_leader_read_raw
        if self.old_leader_write_raw is not None:
            self.leader.mcu_tmc._write_raw = self.old_leader_write_raw
        self.follower.mcu_tmc.get_register = self.old_follower_get_reg
        self.follower.mcu_tmc.set_register_once = self.old_follower_set_reg
        self.follower.mcu_tmc.set_register = self.old_follower_set_reg_m
        if self.old_follower_read_raw is not None:
            self.follower.mcu_tmc._read_raw = self.old_follower_read_raw
        if self.old_follower_write_raw is not None:
            self.follower.mcu_tmc._write_raw = self.old_follower_write_raw
        self._wrap_installed = False

    def _needs_sync_pause(self, driver, reg_name):
        # Only multiplexed sub-registers (addr is not None, e.g. 0x01/0x00,
        # 0x4E/0x4D, 0x6E/0x6F) require pausing TIM6 across the 2-transaction
        # address+data sequence. Single-frame direct registers (e.g. STATUS_FLAGS)
        # are already bus-serialized by kalico_spi_active.
        name_to_reg = getattr(driver.mcu_tmc, "name_to_reg", None)
        if name_to_reg is None:
            return True
        entry = name_to_reg.get(reg_name)
        return entry is None or entry[1] is not None

    def _leader_get_reg(self, reg_name):
        if not self._is_sync_active or not self._needs_sync_pause(self.leader, reg_name):
            return self.old_leader_get_reg(reg_name)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_leader_get_reg(reg_name)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _leader_set_reg(self, reg_name, val, print_time=None):
        if self._is_sync_active and reg_name == "PID_TORQUE_FLUX_LIMITS":
            return self._guarded_torque_limit_write(
                "leader", val,
                lambda: self.old_leader_set_reg(reg_name, val, print_time),
                lambda: self.old_leader_get_reg(reg_name))
        if not self._is_sync_active or not self._needs_sync_pause(self.leader, reg_name):
            return self.old_leader_set_reg(reg_name, val, print_time)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_leader_set_reg(reg_name, val, print_time)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])
            
    def _leader_set_reg_m(self, reg_name, val, print_time=None):
        if self._is_sync_active and reg_name == "PID_TORQUE_FLUX_LIMITS":
            return self._guarded_torque_limit_write(
                "leader", val,
                lambda: self.old_leader_set_reg_m(reg_name, val, print_time),
                lambda: self.old_leader_get_reg(reg_name))
        if not self._is_sync_active or not self._needs_sync_pause(self.leader, reg_name):
            return self.old_leader_set_reg_m(reg_name, val, print_time)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_leader_set_reg_m(reg_name, val, print_time)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _follower_get_reg(self, reg_name):
        if not self._is_sync_active or not self._needs_sync_pause(self.follower, reg_name):
            return self.old_follower_get_reg(reg_name)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_follower_get_reg(reg_name)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _follower_set_reg(self, reg_name, val, print_time=None):
        if self._is_sync_active and reg_name == "PID_TORQUE_FLUX_LIMITS":
            return self._guarded_torque_limit_write(
                "follower", val,
                lambda: self.old_follower_set_reg(reg_name, val, print_time),
                lambda: self.old_follower_get_reg(reg_name))
        if not self._is_sync_active or not self._needs_sync_pause(self.follower, reg_name):
            return self.old_follower_set_reg(reg_name, val, print_time)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_follower_set_reg(reg_name, val, print_time)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])
            
    def _follower_set_reg_m(self, reg_name, val, print_time=None):
        if self._is_sync_active and reg_name == "PID_TORQUE_FLUX_LIMITS":
            return self._guarded_torque_limit_write(
                "follower", val,
                lambda: self.old_follower_set_reg_m(reg_name, val, print_time),
                lambda: self.old_follower_get_reg(reg_name))
        if not self._is_sync_active or not self._needs_sync_pause(self.follower, reg_name):
            return self.old_follower_set_reg_m(reg_name, val, print_time)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_follower_set_reg_m(reg_name, val, print_time)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _leader_read_raw(self, reg, addr):
        if not self._is_sync_active or addr is None:
            return self.old_leader_read_raw(reg, addr)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_leader_read_raw(reg, addr)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _leader_write_raw(self, reg, addr, val, *, verify=False):
        if (self._is_sync_active and addr is None
                and reg == REG_PID_TORQUE_FLUX_LIMITS):
            return self._guarded_torque_limit_write(
                "leader", val,
                lambda: self.old_leader_write_raw(reg, addr, val, verify=verify),
                lambda: self.old_leader_get_reg("PID_TORQUE_FLUX_LIMITS"))
        if not self._is_sync_active or addr is None:
            return self.old_leader_write_raw(reg, addr, val, verify=verify)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_leader_write_raw(reg, addr, val, verify=verify)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _follower_read_raw(self, reg, addr):
        if not self._is_sync_active or addr is None:
            return self.old_follower_read_raw(reg, addr)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_follower_read_raw(reg, addr)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _follower_write_raw(self, reg, addr, val, *, verify=False):
        if (self._is_sync_active and addr is None
                and reg == REG_PID_TORQUE_FLUX_LIMITS):
            return self._guarded_torque_limit_write(
                "follower", val,
                lambda: self.old_follower_write_raw(reg, addr, val, verify=verify),
                lambda: self.old_follower_get_reg("PID_TORQUE_FLUX_LIMITS"))
        if not self._is_sync_active or addr is None:
            return self.old_follower_write_raw(reg, addr, val, verify=verify)
        self.cmd_sync_pause.send([self.sync_oid])
        try:
            return self.old_follower_write_raw(reg, addr, val, verify=verify)
        finally:
            self.cmd_sync_resume.send([self.sync_oid])

    def _arm_follower(self):
        if self.sync_mode == SYNC_MODE_FEEDFORWARD:
            # Independent motors: the "follower" keeps its own position loop and
            # step generation. Never change its mode or its targets.
            return
        if not hasattr(self.follower, "mcu_tmc"):
            return
        if self.sync_mode == SYNC_MODE_POSITION_EQUALIZER:
            # Keep follower in collocated Position Mode (MODE_MOTION=3), but
            # zero its internal position & velocity integrators so the slow 8 Hz
            # torque-equalizer trim is the sole DC load-sharing integrator.
            # Sync PID_POSITION_TARGET to PID_POSITION_ACTUAL before enabling
            # position mode so arming is always jump-free.
            if hasattr(self.follower.mcu_tmc, "read_field"):
                self._saved_follower_pos_i = self.follower.mcu_tmc.read_field("PID_POSITION_I")
                self._saved_follower_vel_i = self.follower.mcu_tmc.read_field("PID_VELOCITY_I")
            follower_actual = self.follower.mcu_tmc.get_register("PID_POSITION_ACTUAL")
            self.follower.mcu_tmc.set_register("PID_POSITION_TARGET", follower_actual)
            self.follower.mcu_tmc.write_field("PID_POSITION_I", 0)
            self.follower.mcu_tmc.write_field("PID_VELOCITY_I", 0)
            self.follower.mcu_tmc.write_field("MODE_MOTION", 3)
        else:
            # Zero out the follower's target first to prevent sudden jerks,
            # then put it into torque mode without clobbering PID_TYPE/FF bits.
            self.follower.mcu_tmc.set_register("PID_TORQUE_FLUX_TARGET", 0)
            self.follower.mcu_tmc.write_field("MODE_MOTION", 1)

    def _disarm_follower(self):
        if self.sync_mode == SYNC_MODE_FEEDFORWARD:
            return
        if not (hasattr(self, 'follower') and hasattr(self.follower, "mcu_tmc")):
            return
        if self.sync_mode == SYNC_MODE_POSITION_EQUALIZER:
            if self._saved_follower_pos_i is not None:
                self.follower.mcu_tmc.write_field(
                    "PID_POSITION_I", self._saved_follower_pos_i)
                self._saved_follower_pos_i = None
            if self._saved_follower_vel_i is not None:
                self.follower.mcu_tmc.write_field(
                    "PID_VELOCITY_I", self._saved_follower_vel_i)
                self._saved_follower_vel_i = None
        else:
            self.follower.mcu_tmc.set_register("PID_TORQUE_FLUX_TARGET", 0)

    def handle_disconnect(self):
        self._is_sync_active = False
        self._status_interlock_armed = False
        self._unwrap_tmc_methods()
        if hasattr(self, 'cmd_sync_stop'):
            try:
                self.cmd_sync_stop.send([self.sync_oid])
            except Exception:
                pass
        try:
            self._disarm_follower()
        except Exception:
            pass
        if self.follower_stepper is not None:
            try:
                self.follower_stepper.set_sync_engaged(False)
            except Exception:
                pass

    def cmd_DUMP_TMC4671_SYNC(self, gcmd):
        if not hasattr(self, 'cmd_sync_status'):
            gcmd.respond_info("TMC4671 Sync not fully initialized yet.")
            return
            
        params = self.cmd_sync_status.send([self.sync_oid])

        cycle_count = params['cycle_count']
        overrun_count = params['overrun_count']
        paused_count = params['paused_count']
        eq_frozen_count = params['eq_frozen_count']
        last_leader_value = params['last_leader_value']
        last_follower_value = params['last_follower_value']
        trim_counts = params['trim_counts']
        max_isr_cycles = max(params['max_isr_cycles'], self._isr_max_carry)
        self._isr_max_carry = 0
        last_isr_cycles = params['last_isr_cycles']
        last_vel_ff = params.get('last_vel_ff', 0)
        last_torque_ff = params.get('last_torque_ff', 0)

        # DWT runs at CPU clock; on STM32H7 this matches CONFIG_CLOCK_FREQ.
        mcu = self.leader.mcu_tmc.tmc_spi.spi.get_mcu()
        cpu_hz = mcu.seconds_to_clock(1.0)
        max_isr_us = (max_isr_cycles * 1e6) / cpu_hz if cpu_hz else 0.0
        last_isr_us = (last_isr_cycles * 1e6) / cpu_hz if cpu_hz else 0.0
        period_us = 1e6 / self.sync_rate

        traj_rate = self.sync_rate // self.trajectory_decimation
        tau_l_lsb = extract_signed_torque_lsb(last_leader_value)
        tau_f_lsb = extract_signed_torque_lsb(last_follower_value)
        tau_l_ma = tau_l_lsb * self.equalizer_current_scale_ma_lsb
        tau_f_ma = tau_f_lsb * self.equalizer_current_scale_ma_lsb
        ff_torque_ma = last_torque_ff * self.equalizer_current_scale_ma_lsb
        trim_um = (trim_counts * self.equalizer_rotation_distance * 1000.0) / TMC4671_COUNTS_PER_REV

        fw_text = (
            "off"
            if self.fw_max_flux_lsb == 0 and not self._fw_requested()
            else (
                f"knee={self.ff_field_weakening_vel_mm_s:.0f}mm/s "
                f"full={self.ff_field_weakening_full_vel_mm_s:.0f}mm/s "
                f"clamp=-{self._fw_clamp_ma():.0f}mA "
                f"(of -{self.ff_field_weakening_max_ma:.0f}mA requested, "
                f"headroom {self.fw_flux_headroom_lsb * self.equalizer_current_scale_ma_lsb:.0f}mA)"
            )
        )
        recoil_text = (
            "off"
            if self.ff_recoil_gain_q16 == 0 and not self._recoil_requested()
            else (
                f"f={self.ff_pin_rotor_freq_hz:.1f}Hz "
                f"zeta={self.ff_pin_rotor_damping_ratio:.3f} "
                f"load={self.ff_pin_rotor_load_ma_per_m_s2:.1f}mA/(m/s^2) "
                f"(q16={self.ff_recoil_gain_q16})"
            )
        )
        gcmd.respond_info(f"TMC4671 Sync '{self.name}' Stats (mode={self.sync_mode_name}):\n"
                           f"Cycles: {cycle_count}\n"
                           f"Overruns: {overrun_count}\n"
                           f"Paused frames: {paused_count}\n"
                           f"Frozen frames: {eq_frozen_count}\n"
                           f"Torque Target: leader={tau_l_lsb} LSB ({tau_l_ma:.0f} mA) "
                           f"follower={tau_f_lsb} LSB ({tau_f_ma:.0f} mA) "
                           f"diff={tau_l_lsb - tau_f_lsb} LSB\n"
                           f"Equalizer Trim: {trim_counts} counts ({trim_um:+.1f} um / "
                           f"clamp +/-{self.max_trim_counts})\n"
                           f"Equalizer Config: bw={self.equalizer_bandwidth_hz:.2f}Hz "
                           f"lpf={self.equalizer_lpf_hz:.2f}Hz "
                           f"freeze_v={self.equalizer_freeze_velocity_mm_s:.1f}mm/s "
                           f"freeze_a={self.equalizer_freeze_accel_mm_s2:.0f}mm/s^2 "
                           f"zoh_lead={'on' if self.equalizer_zoh_lead else 'off'}\n"
                           f"Feedforward: vel_gain={self.ff_velocity_gain:.2f} (last={last_vel_ff} RPM) "
                           f"accel={self.ff_accel_ma_per_m_s2:.1f}mA/(m/s^2) "
                           f"(last={last_torque_ff} LSB / {ff_torque_ma:.0f} mA, "
                           f"lpf={self.ff_accel_lpf_hz:.0f}Hz, clamp=+/-{self._ff_clamp_ma():.0f}mA "
                           f"of {self.ff_max_torque_ma:.0f}mA requested, "
                           f"burst headroom {self.ff_torque_headroom_lsb * self.equalizer_current_scale_ma_lsb:.0f}mA)\n"
                           f"Pin-Rotor Recoil FF: {recoil_text}\n"
                           f"Field Weakening: {fw_text}\n"
                           f"Feedforward accel coverage: {self._ff_accel_coverage_text()}\n"
                           f"{self._ff_table_text()}"
                           f"Torque Guard: {'off' if self.div_thresh_lsb == 0 else f'{self.torque_divergence_ma:.0f}mA ({self.div_thresh_lsb} LSB) for {self.torque_divergence_ms:.0f}ms ({self.div_ticks} ticks)'}\n"
                           f"Rates: sync={self.sync_rate} Hz "
                           f"trajectory={traj_rate} Hz (decim={self.trajectory_decimation})\n"
                           f"ISR duration: last={last_isr_us:.1f}us "
                           f"max={max_isr_us:.1f}us / budget={period_us:.1f}us")

    def cmd_SYNC_TUNE(self, gcmd):
        if not hasattr(self, 'cmd_sync_config_eq'):
            gcmd.respond_info("TMC4671 Sync not fully initialized yet.")
            return

        # Snapshot every tunable so a rejected update leaves the host state
        # matching what the MCU is still running.
        tunables = (
            "equalizer_bandwidth_hz", "equalizer_max_trim_mm",
            "equalizer_deadband_ma", "equalizer_lpf_hz",
            "equalizer_freeze_velocity_mm_s", "equalizer_freeze_accel_mm_s2",
            "equalizer_zoh_lead", "equalizer_gain_override",
            "ff_velocity_gain", "ff_accel_ma_per_m_s2", "ff_accel_lpf_hz",
            "ff_max_velocity_rpm", "ff_max_torque_ma",
            "ff_field_weakening_vel_mm_s", "ff_field_weakening_full_vel_mm_s",
            "ff_field_weakening_max_ma",
            "ff_pin_rotor_freq_hz", "ff_pin_rotor_damping_ratio",
            "ff_pin_rotor_load_ma_per_m_s2",
            "torque_divergence_ma", "torque_divergence_ms",
        )
        saved_tunables = {k: getattr(self, k) for k in tunables}

        preset = gcmd.get("PRESET", None)
        if preset is not None:
            preset_key = preset.strip().lower()
            if preset_key == "config":
                d = self._config_eq_defaults
                self.equalizer_bandwidth_hz = d["bandwidth_hz"]
                self.equalizer_max_trim_mm = d["max_trim_mm"]
                self.equalizer_deadband_ma = d["deadband_ma"]
                self.equalizer_lpf_hz = d["lpf_hz"]
                self.equalizer_freeze_velocity_mm_s = d["freeze_vel_mm_s"]
                self.equalizer_freeze_accel_mm_s2 = d["freeze_accel_mm_s2"]
                self.equalizer_zoh_lead = d["zoh_lead"]
                self.equalizer_gain_override = d["gain_override"]
                self.ff_velocity_gain = d["ff_velocity_gain"]
                self.ff_accel_ma_per_m_s2 = d["ff_accel_ma_per_m_s2"]
                self.ff_accel_lpf_hz = d["ff_accel_lpf_hz"]
                self.ff_max_velocity_rpm = d["ff_max_velocity_rpm"]
                self.ff_max_torque_ma = d["ff_max_torque_ma"]
                self.ff_field_weakening_vel_mm_s = d["ff_field_weakening_vel_mm_s"]
                self.ff_field_weakening_full_vel_mm_s = d["ff_field_weakening_full_vel_mm_s"]
                self.ff_field_weakening_max_ma = d["ff_field_weakening_max_ma"]
                self.ff_pin_rotor_freq_hz = d["ff_pin_rotor_freq_hz"]
                self.ff_pin_rotor_damping_ratio = d["ff_pin_rotor_damping_ratio"]
                self.ff_pin_rotor_load_ma_per_m_s2 = d["ff_pin_rotor_load_ma_per_m_s2"]
                self.torque_divergence_ma = d["torque_divergence_ma"]
                self.torque_divergence_ms = d["torque_divergence_ms"]
            elif preset_key == "baseline":
                # Pre-hardening baseline: raw 8 Hz equalizer, no LPF, no freeze, no ZOH lead, FF/FW off
                self.equalizer_bandwidth_hz = 8.0
                self.equalizer_lpf_hz = 0.0
                self.equalizer_freeze_velocity_mm_s = 0.0
                self.equalizer_freeze_accel_mm_s2 = 0.0
                self.equalizer_zoh_lead = False
                self.equalizer_gain_override = None
                self.ff_velocity_gain = 0.0
                self.ff_accel_ma_per_m_s2 = 0.0
                self.ff_pin_rotor_load_ma_per_m_s2 = 0.0
                self.ff_field_weakening_max_ma = 0.0
            elif preset_key == "hardened":
                # Recommended anti-runout hardened defaults (FF/FW off)
                self.equalizer_bandwidth_hz = 2.0
                self.equalizer_lpf_hz = 2.5
                self.equalizer_freeze_velocity_mm_s = 100.0
                self.equalizer_freeze_accel_mm_s2 = 2000.0
                self.equalizer_zoh_lead = True
                self.equalizer_gain_override = None
                self.ff_velocity_gain = 0.0
                self.ff_accel_ma_per_m_s2 = 0.0
                self.ff_pin_rotor_load_ma_per_m_s2 = 0.0
                self.ff_field_weakening_max_ma = 0.0
            elif preset_key == "mirror_only":
                # Pure dual-position mirroring with equalizer trim and FF/FW disabled
                self.equalizer_bandwidth_hz = 0.0
                self.equalizer_lpf_hz = 0.0
                self.equalizer_freeze_velocity_mm_s = 0.0
                self.equalizer_freeze_accel_mm_s2 = 0.0
                self.equalizer_zoh_lead = False
                self.equalizer_gain_override = None
                self.ff_velocity_gain = 0.0
                self.ff_accel_ma_per_m_s2 = 0.0
                self.ff_pin_rotor_load_ma_per_m_s2 = 0.0
                self.ff_field_weakening_max_ma = 0.0
            else:
                raise gcmd.error(
                    f"Unknown PRESET '{preset}' (valid: config, baseline, hardened, mirror_only)"
                )

        # Individual per-knob overrides (0 disables that feature independently)
        bw = gcmd.get_float("BANDWIDTH", None, minval=0.0, maxval=30.0)
        if bw is not None:
            self.equalizer_bandwidth_hz = bw
            self.equalizer_gain_override = None
        max_trim = gcmd.get_float("MAX_TRIM_MM", None, minval=0.01, maxval=5.0)
        if max_trim is not None:
            self.equalizer_max_trim_mm = max_trim
        db_ma = gcmd.get_float("DEADBAND_MA", None, minval=0.0, maxval=1000.0)
        if db_ma is not None:
            self.equalizer_deadband_ma = db_ma
        lpf = gcmd.get_float("LPF_HZ", None, minval=0.0, maxval=250.0)
        if lpf is not None:
            self.equalizer_lpf_hz = lpf
        fv = gcmd.get_float("FREEZE_VEL", None, minval=0.0, maxval=5000.0)
        if fv is not None:
            self.equalizer_freeze_velocity_mm_s = fv
        fa = gcmd.get_float("FREEZE_ACCEL", None, minval=0.0, maxval=500000.0)
        if fa is not None:
            self.equalizer_freeze_accel_mm_s2 = fa
        zoh = gcmd.get_int("ZOH_LEAD", None, minval=0, maxval=1)
        if zoh is not None:
            self.equalizer_zoh_lead = bool(zoh)
        vel_ff = gcmd.get_float("VEL_FF", None, minval=0.0, maxval=1.5)
        if vel_ff is not None:
            self.ff_velocity_gain = vel_ff
        accel_ff = gcmd.get_float("ACCEL_FF", None, minval=0.0, maxval=200.0)
        if accel_ff is not None:
            self.ff_accel_ma_per_m_s2 = accel_ff
        ff_lpf = gcmd.get_float("FF_LPF_HZ", None, minval=0.0, maxval=2500.0)
        if ff_lpf is not None:
            self.ff_accel_lpf_hz = ff_lpf
        ff_max_ma = gcmd.get_float("FF_MAX_MA", None, minval=0.0, maxval=3500.0)
        if ff_max_ma is not None:
            self.ff_max_torque_ma = ff_max_ma
        fw_vel = gcmd.get_float("FW_VEL", None, minval=0.0, maxval=5000.0)
        if fw_vel is not None:
            self.ff_field_weakening_vel_mm_s = fw_vel
        fw_full_vel = gcmd.get_float("FW_FULL_VEL", None, minval=0.0, maxval=10000.0)
        if fw_full_vel is not None:
            self.ff_field_weakening_full_vel_mm_s = fw_full_vel
        fw_max_ma = gcmd.get_float("FW_MAX_MA", None, minval=0.0, maxval=FW_FLUX_MAX_MA)
        if fw_max_ma is not None:
            self.ff_field_weakening_max_ma = fw_max_ma
        recoil_freq = gcmd.get_float("RECOIL_FREQ", None, minval=0.0, maxval=2500.0)
        if recoil_freq is not None:
            self.ff_pin_rotor_freq_hz = recoil_freq
        recoil_damp = gcmd.get_float("RECOIL_DAMP", None, minval=0.0, maxval=1.0)
        if recoil_damp is not None:
            self.ff_pin_rotor_damping_ratio = recoil_damp
        recoil_load = gcmd.get_float("RECOIL_LOAD_FF", None, minval=0.0, maxval=200.0)
        if recoil_load is not None:
            self.ff_pin_rotor_load_ma_per_m_s2 = recoil_load
        div_ma = gcmd.get_float("DIV_MA", None, minval=0.0, maxval=7000.0)
        if div_ma is not None:
            self.torque_divergence_ma = div_ma
        div_ms = gcmd.get_float("DIV_MS", None, minval=10.0, maxval=5000.0)
        if div_ms is not None:
            self.torque_divergence_ms = div_ms

        try:
            if (self.ff_field_weakening_max_ma > 0.0
                    and self.sync_mode == SYNC_MODE_TORQUE_MIRROR):
                raise gcmd.error(
                    f"TMC4671 Sync '{self.name}': field weakening needs "
                    f"sync_mode: position_equalizer or feedforward"
                )
            if (self.ff_field_weakening_max_ma > 0.0
                    and self.cmd_sync_config_fw is None):
                raise gcmd.error(
                    f"TMC4671 Sync '{self.name}': MCU firmware does not "
                    f"support tmc4671_sync_config_fw"
                )
            if (self.ff_pin_rotor_load_ma_per_m_s2 > 0.0
                    and self.sync_mode == SYNC_MODE_TORQUE_MIRROR):
                raise gcmd.error(
                    f"TMC4671 Sync '{self.name}': in-ISR rotor recoil FF needs "
                    f"sync_mode: position_equalizer"
                )
            if (self.ff_pin_rotor_load_ma_per_m_s2 > 0.0
                    and self.cmd_sync_config_recoil is None):
                raise gcmd.error(
                    f"TMC4671 Sync '{self.name}': MCU firmware does not "
                    f"support tmc4671_sync_config_recoil"
                )
            try:
                self._recompute_equalizer_params()
            except ValueError as e:
                raise gcmd.error(str(e))
            # Trim and refuse if trimmed to 0 (finding 13): torque feedforward
            # or field weakening that leaves no room under the burst rating is
            # refused here, not sent to the MCU switched off.
            reason = self._ff_torque_blocked_reason()
            if reason is not None:
                raise gcmd.error(f"TMC4671 Sync '{self.name}': "
                                 f"{self._ff_torque_refused_msg(reason)}")
        except Exception:
            for k, v in saved_tunables.items():
                setattr(self, k, v)
            self._recompute_equalizer_params()
            raise

        toolhead = self.printer.lookup_object('toolhead', None)
        if toolhead is not None:
            toolhead.wait_moves()

        if self._is_sync_active:
            self.cmd_sync_pause.send([self.sync_oid])
        try:
            self.cmd_sync_config_eq.send([
                self.sync_oid,
                self.eq_gain_q16,
                self.eq_deadband,
                self.max_trim_counts,
                self.eq_lpf_alpha_q16,
                self.eq_freeze_vel_counts,
                self.eq_freeze_accel_counts,
                1 if self.equalizer_zoh_lead else 0,
            ])
            self._send_ff_config()
            if (fw_vel is not None or fw_full_vel is not None
                    or fw_max_ma is not None or self.fw_max_flux_lsb > 0
                    or self._fw_sent_nonzero):
                self._send_fw_config()
            if (recoil_freq is not None or recoil_damp is not None
                    or recoil_load is not None or self.ff_recoil_gain_q16 > 0
                    or self._recoil_sent_nonzero):
                self._send_recoil_config()
            if div_ma is not None or div_ms is not None or (preset is not None and preset.strip().lower() == "config"):
                self.cmd_sync_config_guard.send([
                    self.sync_oid,
                    self.div_thresh_lsb,
                    self.div_ticks,
                ])
        finally:
            if self._is_sync_active:
                self.cmd_sync_resume.send([self.sync_oid])

        gcmd.respond_info(
            f"TMC4671 Sync '{self.name}' updated: "
            f"bw={self.equalizer_bandwidth_hz:.2f}Hz (gain_q16={self.eq_gain_q16}), "
            f"deadband={self.equalizer_deadband_ma:.1f}mA ({self.eq_deadband} LSB), "
            f"max_trim={self.equalizer_max_trim_mm:.2f}mm ({self.max_trim_counts} cnt), "
            f"lpf={self.equalizer_lpf_hz:.2f}Hz (alpha_q16={self.eq_lpf_alpha_q16}), "
            f"freeze_v={self.equalizer_freeze_velocity_mm_s:.1f}mm/s ({self.eq_freeze_vel_counts} cnt/tick), "
            f"freeze_a={self.equalizer_freeze_accel_mm_s2:.0f}mm/s^2 ({self.eq_freeze_accel_counts} cnt/tick^2), "
            f"zoh_lead={'on' if self.equalizer_zoh_lead else 'off'}, "
            f"ff_vel={self.ff_velocity_gain:.2f} (q16={self.ff_vel_gain_q16}), "
            f"ff_accel={self.ff_accel_ma_per_m_s2:.1f}mA/(m/s^2) (q16={self.ff_accel_gain_q16}, "
            f"lpf={self.ff_accel_lpf_hz:.0f}Hz, max={self.ff_max_torque_ma:.0f}mA "
            f"requested, {self._ff_clamp_ma():.0f}mA applied), "
            f"fw={'off' if self.fw_max_flux_lsb == 0 else f'-{self._fw_clamp_ma():.0f}mA@{self.ff_field_weakening_vel_mm_s:.0f}..{self.ff_field_weakening_full_vel_mm_s:.0f}mm/s'}"
        )
        msg = self._ff_torque_trim_msg()
        if msg is not None:
            gcmd.respond_info(msg)
        msg = self._ff_accel_coverage_msg()
        if msg is not None:
            gcmd.respond_info(msg)

    def _stop_sync_internal(self, wait_for_moves=True):
        if wait_for_moves:
            toolhead = self.printer.lookup_object('toolhead', None)
            if toolhead is not None:
                toolhead.wait_moves()
        table_was_on = bool(self._ff_table_streams)
        self._stop_ff_table()
        try:
            self.cmd_sync_stop.send([self.sync_oid])
            if table_was_on:
                # tmc4671_sync_stop zeroed the offsets and emptied the queue;
                # leave the source on the built-in default as well.
                self.set_ff_table(False)
        finally:
            try:
                self._disarm_status_interlock()
            except Exception:
                logging.exception("TMC4671 Sync '%s': could not restore "
                                  "STATUS_MASK", self.name)
            self._is_sync_active = False
            self._unwrap_tmc_methods()

            try:
                self._disarm_follower()
            except Exception:
                pass

            # Relink the follower stepper's trapq only after torque is zero and
            # the C-loop is stopped, so the first subsequent step pulse does not
            # fight a still-active sync loop.
            if self.follower_stepper is not None:
                try:
                    self.follower_stepper.set_sync_engaged(False)
                except Exception:
                    pass

    def cmd_SYNC_STOP(self, gcmd):
        if not hasattr(self, 'cmd_sync_stop'):
            gcmd.respond_info("TMC4671 Sync not fully initialized yet.")
            return
        self._stop_sync_internal(wait_for_moves=True)
        gcmd.respond_info(f"TMC4671 Sync '{self.name}' stopped.")

    def cmd_SYNC_START(self, gcmd):
        if not hasattr(self, 'cmd_sync_start'):
            gcmd.respond_info("TMC4671 Sync not fully initialized yet.")
            return
        if self._is_sync_active:
            gcmd.respond_info(f"TMC4671 Sync '{self.name}' already started.")
            return

        # Wait for all queued moves to physically finish before unlinking the
        # follower trapq, arming the follower, or latching pos_offset.
        toolhead = self.printer.lookup_object('toolhead', None)
        if toolhead is not None:
            toolhead.wait_moves()

        # Refuse to arm on a reset or unidentified TMC4671 before changing any
        # state (finding 14a). CHIP_CHECK=0 skips this for a bench or
        # simulator with no TMC4671 attached; never use it with motors powered.
        if gcmd.get_int("CHIP_CHECK", 1, minval=0, maxval=1):
            self._verify_driver_identity()
        else:
            gcmd.respond_info(
                f"TMC4671 Sync '{self.name}': CHIP_CHECK=0, skipping the "
                f"chip identity and reset check.")

        # Trim the torque feedforward to the live PID_TORQUE_FLUX_LIMITS of
        # both drivers (direct register, TIM6 stopped) and refuse if that
        # leaves no room, before anything is changed (finding 13).
        self._apply_ff_torque_headroom(self._read_torque_limits(read_live=True))
        reason = self._ff_torque_blocked_reason()
        if reason is not None:
            raise gcmd.error(f"TMC4671 Sync '{self.name}' not started: "
                             f"{self._ff_torque_refused_msg(reason)}")

        # Refuse a machine the host feedforward table cannot model, also before
        # anything is changed.
        ff_table_setup = None
        if self.ff_source == "host_table":
            ff_table_setup = self._resolve_ff_table_setup()

        follower_unlinked = False
        sync_started = False
        try:
            # Stop generating step pulses for the follower before arming.
            # Leaving the trapq linked would keep Klipper's software position
            # tracker drifting vs. the leader and burn MCU cycles on steps.
            if self.follower_stepper is not None:
                self.follower_stepper.set_sync_engaged(True)
                follower_unlinked = True
            self._arm_follower()
            mcu = self.leader.mcu_tmc.tmc_spi.spi.get_mcu()
            reactor = self.printer.get_reactor()
            clock = mcu.get_query_slot(
                mcu.estimated_print_time(reactor.monotonic()))
            rest_ticks = mcu.seconds_to_clock(1.0 / self.sync_rate)

            # Auto-detect TMC4671 velocity/position pole ratio before starting TIM6
            # when not explicitly overridden in config.
            if self._ff_vel_pole_ratio_cfg is None and hasattr(self.leader, "vpoles") and hasattr(self.leader, "ppoles"):
                try:
                    vp = float(self.leader.vpoles())
                    pp = float(self.leader.ppoles())
                    if vp > 0.0 and pp > 0.0:
                        new_ratio = vp / pp
                        if new_ratio != self.ff_vel_pole_ratio or pp != self.ff_pos_poles:
                            self.ff_vel_pole_ratio = new_ratio
                            self.ff_pos_poles = pp
                            self._recompute_equalizer_params()
                except Exception:
                    pass

            # Send the trimmed torque-feedforward & field-weakening clamps
            # (live limits read above) before the ISR can write 0x65.
            self._send_ff_config()
            if self._fw_requested() or self.fw_max_flux_lsb > 0 or self._fw_sent_nonzero:
                self._send_fw_config()
            if (self._recoil_requested() or self.ff_recoil_gain_q16 > 0
                    or self._recoil_sent_nonzero):
                self._send_recoil_config()

            # For position_equalizer mode, latch the exact encoder/target offset
            # while stationary so engaging sync at any bed position has zero jump.
            pos_offset = 0
            if self.sync_mode == SYNC_MODE_POSITION_EQUALIZER:
                leader_pos0 = self.leader.mcu_tmc.get_register("PID_POSITION_TARGET")
                follower_pos0 = self.follower.mcu_tmc.get_register("PID_POSITION_ACTUAL")
                pos_offset = wrap_signed_32(follower_pos0 - leader_pos0)

            self.cmd_sync_start.send([self.sync_oid, clock, rest_ticks, pos_offset])
            sync_started = True
            # Install wrappers AFTER the sync task is running on the MCU.
            self._wrap_tmc_methods()
            self._is_sync_active = True
            # STATUS_MASK is a direct register, so this needs no pause.
            self._arm_status_interlock()
            if ff_table_setup is not None:
                self._start_ff_table(ff_table_setup)
        except Exception:
            self._is_sync_active = False
            self._stop_ff_table()
            try:
                self._disarm_status_interlock()
            except Exception:
                pass
            self._unwrap_tmc_methods()
            if sync_started:
                try:
                    self.cmd_sync_stop.send([self.sync_oid])
                except Exception:
                    pass
            try:
                self._disarm_follower()
            except Exception:
                pass
            if follower_unlinked and self.follower_stepper is not None:
                try:
                    self.follower_stepper.set_sync_engaged(False)
                except Exception:
                    pass
            raise
        gcmd.respond_info(f"TMC4671 Sync '{self.name}' started at {self.sync_rate}Hz.")
        trim_msg = self._ff_torque_trim_msg()
        if trim_msg is not None:
            gcmd.respond_info(trim_msg)
        coverage_msg = self._ff_accel_coverage_msg()
        if coverage_msg is not None:
            gcmd.respond_info(coverage_msg)

    def cmd_SPI_TEST(self, gcmd):
        count = gcmd.get_int("COUNT", 1000, minval=1, maxval=100000)
        expected = CHIPINFO_SI_TYPE_TMC4671

        leader_errors = 0
        follower_errors = 0
        leader_last_bad = None
        follower_last_bad = None

        gcmd.respond_info(f"SPI integrity test: reading CHIPINFO_SI_TYPE "
                          f"{count} times from each driver...")

        import time
        start = time.monotonic()
        for i in range(count):
            val = self.leader.mcu_tmc.get_register("CHIPINFO_SI_TYPE")
            if val != expected:
                leader_errors += 1
                leader_last_bad = val
            val = self.follower.mcu_tmc.get_register("CHIPINFO_SI_TYPE")
            if val != expected:
                follower_errors += 1
                follower_last_bad = val
        elapsed = time.monotonic() - start

        rate = (count * 2) / elapsed if elapsed > 0 else 0
        result = (f"SPI Test Complete ({count} reads per driver, "
                  f"{elapsed:.2f}s, {rate:.0f} reads/s):\n"
                  f"  Leader  '{self.leader_name}': "
                  f"{leader_errors} errors")
        if leader_last_bad is not None:
            result += f" (last bad: 0x{leader_last_bad:08x})"
        result += (f"\n  Follower '{self.follower_name}': "
                   f"{follower_errors} errors")
        if follower_last_bad is not None:
            result += f" (last bad: 0x{follower_last_bad:08x})"

        if leader_errors == 0 and follower_errors == 0:
            result += "\n  PASS - No SPI corruption detected"
        else:
            result += f"\n  FAIL - {leader_errors + follower_errors} total errors"

        gcmd.respond_info(result)

def load_config_prefix(config):
    return TMC4671Sync(config)
