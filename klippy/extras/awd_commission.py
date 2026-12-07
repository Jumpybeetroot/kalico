# Guided AWD Commissioning Suite for Dual-Ouroboros + Kalico FOC
#
# Automated host commissioning extra (`[awd_commission]`) and shared pure-Python
# fitters for safe, repeatable Dual-Ouroboros AWD bring-up:
#   - AWD_COMMISSION_CHECK   : hardware readiness, chip identity, encoder/mode,
#                              burst-current headroom & ISR duration budget
#   - AWD_COMMISSION_COGGING : slow constant-velocity sweep ingestion/execution
#                              for Coulomb + viscous friction & CoggingHarmonicLUT
#                              harmonics (2f, 4f, 50f, 100f, 200f)
#   - AWD_COMMISSION_FIT     : RLS dynamics ID (ff_table rotor inertia & belt
#                              recoil gains under 3.5 A vector burst invariant),
#                              3x3 BELT_STRETCH_CALIBRATE + second_mode_share
#                              shaper recommendation, 5-point Q3.29 BIQUAD_T
#                              notch synthesis, and awd_calibrated.cfg writer
#   - AWD_COMMISSION_REPORT  : structured engineering summary + pass/warn checklist
#
# Read-only with respect to existing extras: imports helpers from
# tmc4671_sync, tmc4671_ff_table, tmc4671_biquad, tmc4671_iq_logger,
# belt_frequency_map, and ring_analysis without mutating them.
#
# This file may be distributed under the terms of the GNU GPLv3 license.

from __future__ import annotations

import csv
import importlib
import importlib.util
import json
import logging
import math
import os
import sys
import time


# ---------------------------------------------------------------------------
# Constants & Engineering Guardrails
# ---------------------------------------------------------------------------

COMMISSION_COGGING_HARMONICS = (2, 4, 50, 100, 200)
OFF_HARMONIC_NOISE_BINS = (
    3.5, 5.5, 7.5, 11.5, 17.5, 23.5, 31.5, 37.5, 43.5,
    57.5, 63.5, 75.5, 125.5, 175.5,
)

MOTOR_BURST_CURRENT_MA_MAX = 3500.0
DEFAULT_CURRENT_SCALE_MA_LSB = 1.272
DEFAULT_ROTATION_DISTANCE_MM = 40.0
DEFAULT_KT_NM_PER_A = 0.1556
DEFAULT_MOTORS_PER_BELT = 2
DEFAULT_MASS_X_KG = 0.204
DEFAULT_MASS_Y_KG = 0.717
DEFAULT_ROTOR_INERTIA_KG_M2 = 8.2e-6  # 82 g*cm^2 NEMA17 hybrid stepper (1 g*cm^2 = 1e-7 kg*m^2)
DEFAULT_PWM_FREQ_HZ = 25000.0
DEFAULT_CPU_HZ_FALLBACK = 550000000.0  # STM32H723 nominal

# ISR duration utilization thresholds (AWD_BRINGUP_CHECKLIST.md: <= 50% budget)
DEFAULT_ISR_WARN_UTIL = 0.50
DEFAULT_ISR_FAIL_UTIL = 0.75

# Depth-limited BIQUAD_T notch defaults & safe envelope (AGENTS.md §3.G)
DEFAULT_NOTCH_Q = 2.0
MIN_NOTCH_Q = 1.5
MAX_NOTCH_Q = 2.5
DEFAULT_NOTCH_DEPTH_DB = -12.0
MIN_NOTCH_DEPTH_DB = -15.0
MAX_NOTCH_DEPTH_DB = -10.0
NOTCH_BAND_MIN_HZ = 60.0
NOTCH_BAND_MAX_HZ = 200.0

# Shaper selection boundaries
DEFAULT_SECOND_MODE_ZVD_SHARE = 0.20
DEFAULT_UNMAPPED_FLATNESS_MAX_SHIFT_PCT = 6.0
DEFAULT_UNMAPPED_ZVD_MAX_SHIFT_PCT = 13.5
DEFAULT_VEL_TANH_MM_S = 5.0
DEFAULT_COGGING_AMP_THRESH_MA = 5.0
DEFAULT_COGGING_SNR_THRESH = 3.0


# ---------------------------------------------------------------------------
# Read-Only Sibling Extra Loader (works both in Kalico and standalone)
# ---------------------------------------------------------------------------

_EXTRA_CACHE = {}


def _load_sibling_extra(name):
    """Import a sibling ``klippy/extras/<name>.py`` module read-only."""
    if name in _EXTRA_CACHE:
        return _EXTRA_CACHE[name]
    if __package__:
        try:
            mod = importlib.import_module(f"{__package__}.{name}")
            _EXTRA_CACHE[name] = mod
            return mod
        except Exception:
            pass
    here = os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(here, f"{name}.py")
    mod_name = f"_awd_commission_extra_{name}"
    if mod_name in sys.modules:
        _EXTRA_CACHE[name] = sys.modules[mod_name]
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not locate sibling extra {name!r} at {path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    _EXTRA_CACHE[name] = mod
    return mod


# ---------------------------------------------------------------------------
# Pure-Python Math & Linear Algebra Helpers
# ---------------------------------------------------------------------------

def _mean(vals):
    return (sum(vals) / float(len(vals))) if vals else 0.0


def _median(vals):
    if not vals:
        return 0.0
    s = sorted(vals)
    mid = len(s) // 2
    if len(s) % 2 == 1:
        return float(s[mid])
    return 0.5 * (s[mid - 1] + s[mid])


def _rms(vals):
    if not vals:
        return 0.0
    return math.sqrt(sum(v * v for v in vals) / float(len(vals)))


def _solve_linear_system(matrix, rhs):
    """Solve ``matrix * x = rhs`` via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    if n == 0:
        return []
    aug = [list(map(float, matrix[i])) + [float(rhs[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-18:
            raise ValueError("singular linear system")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        row_c = aug[col]
        for j in range(col, n + 1):
            row_c[j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                row_r = aug[r]
                for j in range(col, n + 1):
                    row_r[j] -= factor * row_c[j]
    return [aug[i][n] for i in range(n)]


def _fit_ols(rows, targets, ridge=1e-12):
    """Ordinary least squares with optional diagonal ridge regularization."""
    if not rows:
        raise ValueError("empty design matrix")
    p = len(rows[0])
    ata = [[0.0] * p for _ in range(p)]
    aty = [0.0] * p
    for row, y in zip(rows, targets):
        for i in range(p):
            ri = float(row[i])
            aty[i] += ri * float(y)
            ata_i = ata[i]
            for j in range(i, p):
                ata_i[j] += ri * float(row[j])
    for i in range(p):
        ata[i][i] += float(ridge)
        for j in range(i):
            ata[i][j] = ata[j][i]
    return _solve_linear_system(ata, aty)


def _infer_belt_axis(motor_id, kinematics="corexy"):
    """Infer belt axis (0 = Loop A / X, 1 = Loop B / Y) from a motor ID string."""
    low = str(motor_id).lower()
    if any(tok in low for tok in ("_b_", "awd_b", "loop_b", "belt_b", "stepper_y", ":b")):
        return 1
    if any(tok in low for tok in ("_a_", "awd_a", "loop_a", "belt_a", "stepper_x", ":a")):
        return 0
    if low.endswith("_y") or low.startswith("y"):
        return 1
    return 0


def _belt_signs(belt_axis, kinematics="corexy"):
    """Return ``(sx, sy)`` mapping Cartesian ``(x, y)`` to belt coordinate."""
    if kinematics == "corexy":
        return (1.0, 1.0) if int(belt_axis) == 0 else (1.0, -1.0)
    return (1.0, 0.0) if int(belt_axis) == 0 else (0.0, 1.0)


def _estimate_accel_series(mlist):
    """Central finite-difference Cartesian accelerations ``(ax, ay)`` in mm/s^2."""
    n = len(mlist)
    out = [(0.0, 0.0)] * n
    for i in range(n):
        if i == 0 and n > 1:
            dt = mlist[1].t - mlist[0].t
            if dt > 1e-6:
                out[i] = (
                    (mlist[1].vx - mlist[0].vx) / dt,
                    (mlist[1].vy - mlist[0].vy) / dt,
                )
        elif i == n - 1 and n > 1:
            dt = mlist[i].t - mlist[i - 1].t
            if dt > 1e-6:
                out[i] = (
                    (mlist[i].vx - mlist[i - 1].vx) / dt,
                    (mlist[i].vy - mlist[i - 1].vy) / dt,
                )
        elif 0 < i < n - 1:
            dt = mlist[i + 1].t - mlist[i - 1].t
            if dt > 1e-6:
                out[i] = (
                    (mlist[i + 1].vx - mlist[i - 1].vx) / dt,
                    (mlist[i + 1].vy - mlist[i - 1].vy) / dt,
                )
    return out


# ---------------------------------------------------------------------------
# Stage 1: Hardware Readiness & ISR Headroom Verification
# ---------------------------------------------------------------------------

def _configured_reg_value(driver, reg_name):
    mcu_tmc = getattr(driver, "mcu_tmc", None)
    if mcu_tmc is None:
        return None
    get_fields = getattr(mcu_tmc, "get_fields", None)
    if get_fields is None:
        return None
    fields = get_fields()
    registers = getattr(fields, "registers", None)
    if isinstance(registers, dict):
        return registers.get(reg_name)
    return None


def _read_sync_dump_params(sync_obj):
    """Read-only status query matching ``DUMP_TMC4671_SYNC`` without mutating state."""
    cmd_status = getattr(sync_obj, "cmd_sync_status", None)
    sync_oid = getattr(sync_obj, "sync_oid", None)
    if cmd_status is not None and sync_oid is not None:
        params = cmd_status.send([sync_oid])
        if isinstance(params, dict):
            return dict(params)
    if hasattr(sync_obj, "get_status"):
        st = sync_obj.get_status(None)
        if isinstance(st, dict):
            return dict(st)
    return None


def _get_mcu_cpu_hz(sync_obj):
    leader = getattr(sync_obj, "leader", None)
    try:
        mcu = leader.mcu_tmc.tmc_spi.spi.get_mcu()
        hz = float(mcu.seconds_to_clock(1.0))
        if hz > 0.0:
            return hz
    except Exception:
        pass
    cpu_hz = getattr(sync_obj, "cpu_hz", None)
    if cpu_hz is not None and float(cpu_hz) > 0.0:
        return float(cpu_hz)
    return DEFAULT_CPU_HZ_FALLBACK


def check_sync_object_readiness(
    sync_name,
    sync_obj,
    *,
    chip_check=True,
    isr_warn_util=DEFAULT_ISR_WARN_UTIL,
    isr_fail_util=DEFAULT_ISR_FAIL_UTIL,
):
    """Run Stage-1 readiness checks on a single ``[tmc4671_sync]`` instance.

    Verifies:
      1. Chip identity (``CHIPINFO_SI_TYPE == 0x34363731`` &
         ``MOTOR_TYPE_N_POLE_PAIRS`` match configured and each other).
      2. Encoder & mode readiness (``MODE_RAMP_MODE_MOTION``,
         ``PID_POSITION_ACTUAL``, ``I = 0`` outer loops, ``pwm_freq == 25 kHz``).
      3. 3.5 A vector burst-current headroom via ``tmc4671_sync`` helpers.
      4. ``DUMP_SYNC`` ISR duration headroom (``max_isr_us`` vs ``1e6/sync_rate``),
         zero overruns, and equalizer trim margin.
    """
    sync_mod = _load_sibling_extra("tmc4671_sync")
    checklist = []
    status = "PASS"

    def _record(item, level, detail):
        nonlocal status
        checklist.append({
            "sync": sync_name,
            "item": item,
            "status": level,
            "detail": detail,
        })
        if level == "FAIL":
            status = "FAIL"
        elif level == "WARN" and status != "FAIL":
            status = "WARN"

    leader = getattr(sync_obj, "leader", None)
    follower = getattr(sync_obj, "follower", None)
    leader_name = getattr(sync_obj, "leader_name", "leader")
    follower_name = getattr(sync_obj, "follower_name", "follower")
    sync_mode = getattr(sync_obj, "sync_mode_name", "unknown")
    sync_rate = int(getattr(sync_obj, "sync_rate", 1000))
    traj_rate = int(getattr(sync_obj, "trajectory_rate", sync_rate))
    scale_ma_lsb = float(
        getattr(sync_obj, "equalizer_current_scale_ma_lsb", DEFAULT_CURRENT_SCALE_MA_LSB)
    )
    burst_ma = float(getattr(sync_obj, "motor_burst_current_ma", MOTOR_BURST_CURRENT_MA_MAX))

    if leader is None or follower is None:
        _record(
            "drivers_bound",
            "FAIL",
            f"leader ({leader_name}) or follower ({follower_name}) driver not bound",
        )
        return {
            "sync_name": sync_name,
            "status": status,
            "sync_mode": sync_mode,
            "sync_rate_hz": sync_rate,
            "trajectory_rate_hz": traj_rate,
            "checklist": checklist,
            "isr": None,
            "burst_headroom": None,
        }
    _record(
        "drivers_bound",
        "PASS",
        f"leader={leader_name}, follower={follower_name}, mode={sync_mode}",
    )

    # 1. Chip identity check (read-only via mcu_tmc.get_register)
    if not chip_check:
        _record("chip_identity", "WARN", "skipped (CHIP_CHECK=0 bench mode)")
    else:
        problems = []
        lives = []
        for role, drv, dname in (
            ("Leader", leader, leader_name),
            ("Follower", follower, follower_name),
        ):
            mcu_tmc = getattr(drv, "mcu_tmc", None)
            if mcu_tmc is None or not hasattr(mcu_tmc, "get_register"):
                problems.append(f"{role} '{dname}': mcu_tmc.get_register unavailable")
                continue
            try:
                si_type = mcu_tmc.get_register("CHIPINFO_SI_TYPE")
                live_mtnpp = mcu_tmc.get_register("MOTOR_TYPE_N_POLE_PAIRS")
            except Exception as exc:
                problems.append(f"{role} '{dname}': SPI read error ({exc})")
                continue
            expected_mtnpp = _configured_reg_value(drv, "MOTOR_TYPE_N_POLE_PAIRS")
            problems.extend(
                sync_mod.check_driver_identity(
                    f"{role} '{dname}'", si_type, live_mtnpp, expected_mtnpp
                )
            )
            lives.append(int(live_mtnpp) & sync_mod.MOTOR_TYPE_N_POLE_PAIRS_MASK)
        if not problems and len(lives) == 2 and lives[0] != lives[1]:
            problems.append(
                f"Leader '{leader_name}' and Follower '{follower_name}' report mismatched "
                f"MOTOR_TYPE_N_POLE_PAIRS ({sync_mod.describe_motor_type_n_pole_pairs(lives[0])} "
                f"vs {sync_mod.describe_motor_type_n_pole_pairs(lives[1])})"
            )
        if problems:
            _record("chip_identity", "FAIL", "; ".join(problems))
        else:
            _record(
                "chip_identity",
                "PASS",
                f"both TMC4671 report '4671' & matched {sync_mod.describe_motor_type_n_pole_pairs(lives[0])}",
            )

    # 2. Encoder & mode readiness
    enc_problems = []
    enc_warns = []
    for role, drv, dname in (
        ("Leader", leader, leader_name),
        ("Follower", follower, follower_name),
    ):
        mcu_tmc = getattr(drv, "mcu_tmc", None)
        if mcu_tmc is not None and hasattr(mcu_tmc, "get_register"):
            try:
                mode_val = int(mcu_tmc.get_register("MODE_RAMP_MODE_MOTION")) & 0xFF
                if mode_val not in (0, 1, 2, 3, 8):
                    enc_problems.append(f"{role} '{dname}': unexpected MODE_MOTION={mode_val}")
                elif getattr(sync_obj, "_is_sync_active", False) and mode_val != 3:
                    enc_warns.append(
                        f"{role} '{dname}': sync active but MODE_MOTION={mode_val} (expected 3=position)"
                    )
            except Exception as exc:
                enc_warns.append(f"{role} '{dname}': MODE_RAMP_MODE_MOTION unreadable ({exc})")
            try:
                _ = mcu_tmc.get_register("PID_POSITION_ACTUAL")
            except Exception as exc:
                enc_problems.append(f"{role} '{dname}': PID_POSITION_ACTUAL unreadable ({exc})")
        # Verify silicon invariants from driver config if exposed
        pwm_hz = getattr(drv, "pwm_freq_target", None)
        if pwm_hz is not None and abs(float(pwm_hz) - DEFAULT_PWM_FREQ_HZ) > 500.0:
            enc_warns.append(
                f"{role} '{dname}': pwm_freq_target={pwm_hz} Hz (recommended 25000 Hz for Q3.29 biquads)"
            )
        for reg_key, expected_zero in (
            ("PID_POSITION_I", True),
            ("PID_VELOCITY_I", True),
        ):
            reg_val = _configured_reg_value(drv, reg_key)
            if expected_zero and reg_val is not None and int(reg_val) != 0:
                enc_warns.append(
                    f"{role} '{dname}': {reg_key}={reg_val} (recommended 0 for AWD outer loops)"
                )

    if enc_problems:
        _record("encoder_and_mode", "FAIL", "; ".join(enc_problems))
    elif enc_warns:
        _record("encoder_and_mode", "WARN", "; ".join(enc_warns))
    else:
        _record(
            "encoder_and_mode",
            "PASS",
            "encoders readable, motion modes valid, PWM/PID invariants OK",
        )

    # 3. 3.5 A vector burst-current headroom check
    driver_limits = []
    for drv in (leader, follower):
        lim_lsb = None
        mcu_tmc = getattr(drv, "mcu_tmc", None)
        if mcu_tmc is not None and hasattr(mcu_tmc, "get_register"):
            try:
                raw_lim = mcu_tmc.get_register("PID_TORQUE_FLUX_LIMITS")
                lim_lsb = int(raw_lim) & 0x7FFF
            except Exception:
                lim_lsb = None
        if lim_lsb is None:
            cfg_lim = _configured_reg_value(drv, "PID_TORQUE_FLUX_LIMITS")
            if cfg_lim is not None:
                lim_lsb = int(cfg_lim) & 0x7FFF
        if lim_lsb is None:
            rc = getattr(drv, "run_current", None)
            if rc is not None and float(rc) > 0.0:
                lim_lsb = int(math.ceil(float(rc) * 1000.0 / scale_ma_lsb))
        driver_limits.append((lim_lsb, scale_ma_lsb))

    burst_info = enforce_burst_headroom(
        burst_current_ma=burst_ma,
        driver_limits=driver_limits,
        current_scale_ma_lsb=scale_ma_lsb,
        flux_offset_ma=float(getattr(sync_obj, "ff_field_weakening_max_ma", 0.0)),
    )
    if burst_ma > MOTOR_BURST_CURRENT_MA_MAX + 1e-6:
        _record(
            "burst_headroom",
            "FAIL",
            f"motor_burst_current_ma={burst_ma:.0f} mA exceeds 3500 mA invariant",
        )
    elif burst_info["headroom_lsb"] <= 0:
        _record(
            "burst_headroom",
            "WARN",
            f"0 mA torque FF headroom (limit={burst_info['worst_limit_ma']:.0f} mA, "
            f"burst={burst_info['burst_current_ma']:.0f} mA)",
        )
    else:
        _record(
            "burst_headroom",
            "PASS",
            f"headroom={burst_info['headroom_ma']:.0f} mA ({burst_info['headroom_lsb']} LSB) "
            f"at limit={burst_info['worst_limit_ma']:.0f} mA <= {burst_info['burst_current_ma']:.0f} mA burst",
        )

    # 4. DUMP_SYNC ISR duration headroom & counters
    params = _read_sync_dump_params(sync_obj)
    isr_info = None
    if params is None:
        _record("isr_headroom", "WARN", "DUMP_SYNC status unavailable (MCU not connected yet)")
    else:
        period_us = 1e6 / max(1, sync_rate)
        cpu_hz = _get_mcu_cpu_hz(sync_obj)
        max_cycles = int(params.get("max_isr_cycles", 0))
        last_cycles = int(params.get("last_isr_cycles", 0))
        if "max_isr_us" in params:
            max_isr_us = float(params["max_isr_us"])
            last_isr_us = float(params.get("last_isr_us", max_isr_us))
        else:
            max_isr_us = (max_cycles * 1e6) / cpu_hz if cpu_hz > 0.0 else 0.0
            last_isr_us = (last_cycles * 1e6) / cpu_hz if cpu_hz > 0.0 else 0.0
        util = max_isr_us / period_us if period_us > 0.0 else 0.0
        overruns = int(params.get("overrun_count", 0))
        paused = int(params.get("paused_count", 0))
        cycles = int(params.get("cycle_count", 0))
        trim_counts = int(params.get("trim_counts", 0))
        max_trim_counts = int(getattr(sync_obj, "max_trim_counts", 1))
        trim_frac = abs(trim_counts) / float(max(1, max_trim_counts))

        isr_info = {
            "cycle_count": cycles,
            "overrun_count": overruns,
            "paused_count": paused,
            "last_isr_us": round(last_isr_us, 2),
            "max_isr_us": round(max_isr_us, 2),
            "budget_us": round(period_us, 2),
            "utilization": round(util, 4),
            "trim_counts": trim_counts,
            "max_trim_counts": max_trim_counts,
            "trim_fraction": round(trim_frac, 4),
        }

        if overruns > 0:
            _record(
                "isr_overruns",
                "FAIL",
                f"Overruns={overruns} (SPI collision or TIM6 overrun; verify spi_speed=8000000 & disable polling)",
            )
        else:
            _record("isr_overruns", "PASS", f"Overruns=0 over {cycles} cycles")

        if util > isr_fail_util:
            _record(
                "isr_headroom",
                "FAIL",
                f"max_isr={max_isr_us:.1f} us / budget={period_us:.1f} us ({util*100:.1f}% > {isr_fail_util*100:.0f}%)",
            )
        elif util > isr_warn_util:
            _record(
                "isr_headroom",
                "WARN",
                f"max_isr={max_isr_us:.1f} us / budget={period_us:.1f} us ({util*100:.1f}% > {isr_warn_util*100:.0f}%)",
            )
        else:
            _record(
                "isr_headroom",
                "PASS",
                f"max_isr={max_isr_us:.1f} us / budget={period_us:.1f} us ({util*100:.1f}%, headroom {period_us - max_isr_us:.1f} us)",
            )

        if trim_frac >= 0.85:
            _record(
                "equalizer_trim",
                "WARN",
                f"trim_counts={trim_counts} is {trim_frac*100:.0f}% of clamp +/-{max_trim_counts} (check belt tension/polarity)",
            )

    return {
        "sync_name": sync_name,
        "status": status,
        "sync_mode": sync_mode,
        "sync_rate_hz": sync_rate,
        "trajectory_rate_hz": traj_rate,
        "leader_name": leader_name,
        "follower_name": follower_name,
        "isr": isr_info,
        "burst_headroom": burst_info,
        "checklist": checklist,
    }


def run_hardware_checks(sync_objs, *, chip_check=True, isr_warn_util=DEFAULT_ISR_WARN_UTIL,
                        isr_fail_util=DEFAULT_ISR_FAIL_UTIL):
    """Run Stage-1 checks across all ``(sync_name, sync_obj)`` pairs."""
    if not sync_objs:
        return {
            "status": "FAIL",
            "sync_count": 0,
            "per_sync": {},
            "checklist": [{
                "sync": "global",
                "item": "sync_objects_present",
                "status": "FAIL",
                "detail": "No [tmc4671_sync] objects found in printer config",
            }],
        }
    per_sync = {}
    checklist = []
    overall = "PASS"
    for name, obj in sync_objs:
        res = check_sync_object_readiness(
            name,
            obj,
            chip_check=chip_check,
            isr_warn_util=isr_warn_util,
            isr_fail_util=isr_fail_util,
        )
        per_sync[name] = res
        checklist.extend(res["checklist"])
        if res["status"] == "FAIL":
            overall = "FAIL"
        elif res["status"] == "WARN" and overall != "FAIL":
            overall = "WARN"
    return {
        "status": overall,
        "sync_count": len(sync_objs),
        "per_sync": per_sync,
        "checklist": checklist,
    }


# ---------------------------------------------------------------------------
# Stage 2: Coulomb + Viscous Friction & CoggingHarmonicLUT Fitter
# ---------------------------------------------------------------------------

def format_cogging_harmonics_str(harmonics_tuples):
    """Format ``((h, cos_ma, sin_ma), ...)`` into Kalico's config string."""
    parts = []
    for h, c, s in harmonics_tuples:
        if abs(c) < 1e-4 and abs(s) < 1e-4:
            continue
        parts.append(f"{int(h)}:{c:.2f}:{s:.2f}")
    return ", ".join(parts)


def _motor_spatial_coord_and_vel(sample, motor_id, kinematics="corexy", coord_mode="auto"):
    """Return ``(pos_mm, vel_mm_s)`` along this motor's pulley axis."""
    if coord_mode == "x":
        return sample.x, sample.vx
    if coord_mode == "y":
        return sample.y, sample.vy
    if coord_mode == "a":
        return sample.x + sample.y, sample.vx + sample.vy
    if coord_mode == "b":
        return sample.x - sample.y, sample.vx - sample.vy
    belt_axis = _infer_belt_axis(motor_id, kinematics=kinematics)
    sx, sy = _belt_signs(belt_axis, kinematics=kinematics)
    return sx * sample.x + sy * sample.y, sx * sample.vx + sy * sample.vy


def _fit_coulomb_viscous_1d(vels, yvals, vel_tanh_mm_s=DEFAULT_VEL_TANH_MM_S):
    """Fit ``y = bias + c_coul * tanh(v / v0) + c_visc * (v / 1000)``.

    Automatically falls back to 2-parameter ``[bias, c_coul]`` when speed
    diversity is insufficient to separate Coulomb and viscous terms cleanly.
    Returns ``(bias_ma, coulomb_ma, viscous_ma_per_m_s, rms_ma, multi_speed)``.
    """
    if not vels or len(vels) < 2:
        return 0.0, 0.0, 0.0, 0.0, False
    abs_v = [abs(v) for v in vels]
    v_min, v_max = min(abs_v), max(abs_v)
    v_mean = _mean(abs_v)
    v_std = math.sqrt(_mean([(av - v_mean) ** 2 for av in abs_v]))
    multi_speed = (v_max / max(v_min, 1e-6) >= 1.25) and (v_std >= 2.0)

    has_pos = any(v > 0.0 for v in vels)
    has_neg = any(v < 0.0 for v in vels)

    if multi_speed:
        rows = [
            (1.0, math.tanh(v / vel_tanh_mm_s), v * 1e-3)
            for v in vels
        ]
        try:
            bias, c_coul, c_visc = _fit_ols(rows, yvals, ridge=1e-10)
        except ValueError:
            multi_speed = False

    if not multi_speed:
        c_visc = 0.0
        if has_pos and has_neg:
            rows = [(1.0, math.tanh(v / vel_tanh_mm_s)) for v in vels]
            bias, c_coul = _fit_ols(rows, yvals, ridge=1e-10)
        else:
            # Unidirectional constant-speed fallback: attribute mean to Coulomb
            bias = 0.0
            sign = 1.0 if has_pos else -1.0
            c_coul = sign * _mean(yvals)

    resids = [
        y - (bias + c_coul * math.tanh(v / vel_tanh_mm_s) + c_visc * (v * 1e-3))
        for v, y in zip(vels, yvals)
    ]
    return float(bias), float(c_coul), float(c_visc), _rms(resids), multi_speed


def _fit_multi_harmonics_ls(thetas, values, harmonics):
    """Simultaneous exact least-squares projection onto ``cos(h*theta), sin(h*theta)``.

    Simultaneous estimation prevents cross-harmonic spectral leakage even over
    non-integer motor revolution sweeps.
    """
    if not harmonics or len(thetas) < 2 * len(harmonics) + 1:
        return {}
    rows = []
    for th in thetas:
        row = []
        for h in harmonics:
            ang = float(h) * th
            row.append(math.cos(ang))
            row.append(math.sin(ang))
        rows.append(row)
    coeffs = _fit_ols(rows, values, ridge=1e-12)
    out = {}
    for idx, h in enumerate(harmonics):
        c = float(coeffs[2 * idx])
        s = float(coeffs[2 * idx + 1])
        out[int(h)] = (c, s, math.hypot(c, s), math.atan2(s, c))
    return out


def _single_harmonic_amp(thetas, values, h):
    """2x2 least-squares amplitude at a single (possibly non-integer) frequency."""
    sum_cc = sum_ss = sum_cs = sum_yc = sum_ys = 0.0
    hf = float(h)
    for th, y in zip(thetas, values):
        ang = hf * th
        c = math.cos(ang)
        s = math.sin(ang)
        sum_cc += c * c
        sum_ss += s * s
        sum_cs += c * s
        sum_yc += y * c
        sum_ys += y * s
    det = sum_cc * sum_ss - sum_cs * sum_cs
    if abs(det) < 1e-12:
        return 0.0
    a_cos = (sum_ss * sum_yc - sum_cs * sum_ys) / det
    a_sin = (sum_cc * sum_ys - sum_cs * sum_yc) / det
    return math.hypot(a_cos, a_sin)


def fit_friction_and_cogging(
    samples,
    *,
    rotation_distance_mm=DEFAULT_ROTATION_DISTANCE_MM,
    kt_nm_per_a=DEFAULT_KT_NM_PER_A,
    motors_per_belt=DEFAULT_MOTORS_PER_BELT,
    kinematics="corexy",
    harmonics=COMMISSION_COGGING_HARMONICS,
    signal="iq_meas_ma",
    coord_mode="auto",
    vel_tanh_mm_s=DEFAULT_VEL_TANH_MM_S,
    min_cruise_vel_mm_s=5.0,
    max_cross_vel_ratio=0.15,
    max_cruise_accel_mm_s2=500.0,
    cogging_amp_thresh_ma=DEFAULT_COGGING_AMP_THRESH_MA,
    cogging_snr_thresh=DEFAULT_COGGING_SNR_THRESH,
    min_revolutions=1.0,
):
    """Fit Coulomb + viscous friction and ``CoggingHarmonicLUT`` harmonics
    (default ``2f, 4f, 50f, 100f, 200f``) from slow constant-velocity sweeps.

    Consumes ``tmc4671_iq_logger.IqSample`` objects and returns fitted friction
    parameters, per-motor ``CoggingHarmonicLUT`` instances, config strings,
    peak cogging current, and a Go/No-Go LUT verdict.
    """
    fft_mod = _load_sibling_extra("tmc4671_ff_table")
    iq_mod = _load_sibling_extra("tmc4671_iq_logger")

    if rotation_distance_mm <= 0.0 or kt_nm_per_a <= 0.0:
        raise ValueError("rotation_distance_mm and kt_nm_per_a must be positive")
    if signal not in ("iq_meas_ma", "iq_resid_ma"):
        raise ValueError("signal must be 'iq_meas_ma' or 'iq_resid_ma'")

    sample_list = list(samples)
    by_motor = {}
    for s in sample_list:
        by_motor.setdefault(s.motor_id, []).append(s)

    motor_accels = {}
    for mid, mlist in by_motor.items():
        mlist.sort(key=lambda s: s.t)
        motor_accels[mid] = _estimate_accel_series(mlist)

    belts = 2 if kinematics == "corexy" else 1
    motors_per_axis = belts * int(motors_per_belt)

    # 1. Per-axis Coulomb + viscous friction fit
    friction_axes = {}
    for axis in ("x", "y"):
        per_motor_fric = {}
        coul_mas = []
        visc_mas = []
        rms_vals = []
        total_n = 0
        any_multi = False

        for mid, mlist in sorted(by_motor.items()):
            accels = motor_accels[mid]
            vels = []
            yvals = []
            for s, (ax, ay) in zip(mlist, accels):
                v_main = s.vx if axis == "x" else s.vy
                v_cross = s.vy if axis == "x" else s.vx
                a_main = ax if axis == "x" else ay
                if abs(v_main) < min_cruise_vel_mm_s:
                    continue
                if abs(v_cross) > max_cross_vel_ratio * abs(v_main):
                    continue
                if abs(a_main) > max_cruise_accel_mm_s2:
                    continue
                _, v_motor = _motor_spatial_coord_and_vel(
                    s, mid, kinematics=kinematics, coord_mode=coord_mode
                )
                # Use signed motor velocity along belt so CoreXY B-belt Y sign is preserved
                v_eff = v_motor if abs(v_motor) >= min_cruise_vel_mm_s else v_main
                vels.append(v_eff)
                yvals.append(getattr(s, signal))

            if len(vels) < 4:
                continue
            total_n += len(vels)
            bias_ma, coul_ma, visc_ma, fit_rms, multi = _fit_coulomb_viscous_1d(
                vels, yvals, vel_tanh_mm_s=vel_tanh_mm_s
            )
            if multi:
                any_multi = True
            coul_abs = max(0.0, coul_ma) if coul_ma >= 0.0 else abs(coul_ma)
            visc_abs = max(0.0, visc_ma)
            coul_mas.append(coul_abs)
            visc_mas.append(visc_abs)
            rms_vals.append(fit_rms)
            per_motor_fric[mid] = {
                "coulomb_ma": round(coul_abs, 3),
                "viscous_ma_per_m_s": round(visc_abs, 3),
                "bias_ma": round(bias_ma, 3),
                "fit_rms_ma": round(fit_rms, 3),
                "sample_count": len(vels),
                "multi_speed": multi,
            }

        if coul_mas:
            mean_coul_ma = _mean(coul_mas)
            mean_visc_ma = _mean(visc_mas)
            coul_n = iq_mod.iq_ma_to_motor_force_n(
                mean_coul_ma, rotation_distance_mm, kt_nm_per_a
            ) * float(motors_per_axis)
            visc_n_per_m_s = iq_mod.iq_ma_to_motor_force_n(
                mean_visc_ma, rotation_distance_mm, kt_nm_per_a
            ) * float(motors_per_axis)
            friction_axes[axis] = {
                "coulomb_n": round(coul_n, 4),
                "viscous_n_per_m_s": round(visc_n_per_m_s, 4),
                "recommended_rail_friction_ff_n": round(max(0.0, coul_n), 3),
                "mean_motor_coulomb_ma": round(mean_coul_ma, 3),
                "mean_motor_viscous_ma_per_m_s": round(mean_visc_ma, 3),
                "fit_rms_ma": round(_mean(rms_vals), 3),
                "sample_count": total_n,
                "multi_speed": any_multi,
                "per_motor": per_motor_fric,
            }
        else:
            friction_axes[axis] = {
                "coulomb_n": None,
                "viscous_n_per_m_s": None,
                "recommended_rail_friction_ff_n": None,
                "mean_motor_coulomb_ma": None,
                "mean_motor_viscous_ma_per_m_s": None,
                "fit_rms_ma": None,
                "sample_count": 0,
                "multi_speed": False,
                "per_motor": {},
            }

    # Combine recommended rail_friction_ff_n across measured axes
    valid_fric = [
        friction_axes[ax]["recommended_rail_friction_ff_n"]
        for ax in ("x", "y")
        if friction_axes[ax]["recommended_rail_friction_ff_n"] is not None
    ]
    rec_rail_fric_n = round(_mean(valid_fric), 3) if valid_fric else 0.0

    # 2. Per-motor CoggingHarmonicLUT harmonic extraction (2f, 4f, 50f, 100f, 200f)
    per_motor_cog = {}
    luts = {}
    any_sufficient = False
    overall_go = False
    max_peak_cogging_ma = 0.0

    for mid, mlist in sorted(by_motor.items()):
        accels = motor_accels[mid]
        cruise_pts = []
        for s, (ax, ay) in zip(mlist, accels):
            pos_m, v_m = _motor_spatial_coord_and_vel(
                s, mid, kinematics=kinematics, coord_mode=coord_mode
            )
            belt_axis = _infer_belt_axis(mid, kinematics=kinematics)
            sx, sy = _belt_signs(belt_axis, kinematics=kinematics)
            a_m = sx * ax + sy * ay
            if abs(v_m) < min_cruise_vel_mm_s:
                continue
            if abs(a_m) > max_cruise_accel_mm_s2:
                continue
            cruise_pts.append((pos_m, v_m, getattr(s, signal)))

        if len(cruise_pts) < 20:
            per_motor_cog[mid] = {
                "sample_count": len(cruise_pts),
                "revolutions_covered": 0.0,
                "nyquist_harmonic": None,
                "noise_floor_ma": 0.0,
                "harmonics": {},
                "selected_harmonics": (),
                "harmonics_config_str": "",
                "peak_cogging_ma": 0.0,
                "verdict": "INSUFFICIENT_DATA",
            }
            luts[mid] = fft_mod.CoggingHarmonicLUT(
                (), rotation_distance_mm=rotation_distance_mm, gain=1.0
            )
            continue

        coords = [pt[0] for pt in cruise_pts]
        vels = [pt[1] for pt in cruise_pts]
        yraw = [pt[2] for pt in cruise_pts]
        revs = (max(coords) - min(coords)) / float(rotation_distance_mm)
        if revs < min_revolutions:
            per_motor_cog[mid] = {
                "sample_count": len(cruise_pts),
                "revolutions_covered": round(revs, 3),
                "nyquist_harmonic": None,
                "noise_floor_ma": 0.0,
                "harmonics": {},
                "selected_harmonics": (),
                "harmonics_config_str": "",
                "peak_cogging_ma": 0.0,
                "verdict": "INSUFFICIENT_DATA",
            }
            luts[mid] = fft_mod.CoggingHarmonicLUT(
                (), rotation_distance_mm=rotation_distance_mm, gain=1.0
            )
            continue

        any_sufficient = True
        # Detrend DC + Coulomb + viscous friction so direction flips do not alias into cogging
        bias_m, coul_m, visc_m, _, _ = _fit_coulomb_viscous_1d(
            vels, yraw, vel_tanh_mm_s=vel_tanh_mm_s
        )
        detrended = [
            y - (bias_m + coul_m * math.tanh(v / vel_tanh_mm_s) + visc_m * (v * 1e-3))
            for v, y in zip(vels, yraw)
        ]

        thetas = [2.0 * math.pi * c / float(rotation_distance_mm) for c in coords]
        steps = [
            abs(coords[i] - coords[i - 1])
            for i in range(1, len(coords))
            if abs(coords[i] - coords[i - 1]) > 1e-9
        ]
        med_step = _median(steps) if steps else 0.0
        nyquist_h = (
            (0.5 * float(rotation_distance_mm) / med_step)
            if med_step > 0.0
            else float("inf")
        )

        resolvable = [int(h) for h in harmonics if float(h) < 0.95 * nyquist_h]
        fitted_map = _fit_multi_harmonics_ls(thetas, detrended, resolvable)

        # Estimate off-harmonic noise floor on residual after removing resolved harmonics
        noise_resid = list(detrended)
        for h, (c_ma, s_ma, _, _) in fitted_map.items():
            hf = float(h)
            noise_resid = [
                r - (c_ma * math.cos(hf * th) + s_ma * math.sin(hf * th))
                for r, th in zip(noise_resid, thetas)
            ]
        noise_bins = [b for b in OFF_HARMONIC_NOISE_BINS if b < 0.95 * nyquist_h]
        if not noise_bins:
            noise_bins = [3.5, 5.5, 7.5]
        noise_amps = [_single_harmonic_amp(thetas, noise_resid, b) for b in noise_bins]
        noise_floor_ma = max(_median(noise_amps), 1e-4)

        harm_report = {}
        selected = []
        motor_go = False
        for h in harmonics:
            hi = int(h)
            if hi in fitted_map:
                c_ma, s_ma, amp, phase = fitted_map[hi]
                snr = amp / noise_floor_ma
                aliased = False
                significant = (amp >= cogging_amp_thresh_ma) and (snr >= cogging_snr_thresh)
                if significant:
                    selected.append((hi, round(c_ma, 3), round(s_ma, 3)))
                    motor_go = True
            else:
                c_ma = s_ma = amp = phase = snr = 0.0
                aliased = True
                significant = False
            harm_report[f"{hi}f"] = {
                "harmonic": hi,
                "cos_ma": round(c_ma, 3),
                "sin_ma": round(s_ma, 3),
                "amplitude_ma": round(amp, 3),
                "phase_rad": round(phase, 4),
                "snr": round(snr, 2),
                "aliased": aliased,
                "significant": significant,
            }

        lut = fft_mod.CoggingHarmonicLUT(
            selected, rotation_distance_mm=rotation_distance_mm, gain=1.0
        )
        luts[mid] = lut
        if selected:
            peak_ma = max(
                abs(lut(rotation_distance_mm * k / 1024.0)) for k in range(1024)
            )
        else:
            peak_ma = 0.0
        max_peak_cogging_ma = max(max_peak_cogging_ma, peak_ma)

        if motor_go:
            overall_go = True
        per_motor_cog[mid] = {
            "sample_count": len(cruise_pts),
            "revolutions_covered": round(revs, 3),
            "nyquist_harmonic": round(nyquist_h, 1) if math.isfinite(nyquist_h) else None,
            "noise_floor_ma": round(noise_floor_ma, 3),
            "harmonics": harm_report,
            "selected_harmonics": tuple(selected),
            "harmonics_config_str": format_cogging_harmonics_str(selected),
            "peak_cogging_ma": round(peak_ma, 3),
            "verdict": "GO" if motor_go else "NO_GO",
        }

    overall_verdict = (
        "INSUFFICIENT_DATA" if not any_sufficient else ("GO" if overall_go else "NO_GO")
    )

    return {
        "signal": signal,
        "rotation_distance_mm": float(rotation_distance_mm),
        "harmonics_tested": tuple(int(h) for h in harmonics),
        "friction": {
            "x": friction_axes["x"],
            "y": friction_axes["y"],
            "recommended_rail_friction_ff_n": rec_rail_fric_n,
        },
        "cogging": {
            "verdict": overall_verdict,
            "max_peak_cogging_ma": round(max_peak_cogging_ma, 3),
            "per_motor": per_motor_cog,
            "luts": luts,
        },
    }


# ---------------------------------------------------------------------------
# Stage 3a: Dynamics RLS Fitter (Rotor Inertia & Belt Recoil Gains)
# ---------------------------------------------------------------------------

class CommissionDynamicsRLS:
    """Pure-Python 6-parameter Recursive Least Squares dynamics identifier.

    Estimates ``theta = [g_rotor, g_load_x, g_load_y, i_coul, i_visc, i_bias]``
    matching ``tmc4671_ff_table.FFTableGenerator``::

        Iq_meas_ma = g_rotor * (a_motor / 1000)
                   + g_load_x * (sx * a_load_x / 1000)
                   + g_load_y * (sy * a_load_y / 1000)
                   + i_coul * tanh(v_motor / v0)
                   + i_visc * (v_motor / 1000)
                   + i_bias

    where ``a_load_x`` and ``a_load_y`` come from two-mass ``PlannedLoad``
    oscillators driven by motor-side Cartesian accelerations ``(ax, ay)``.
    """

    N_PARAMS = 6

    def __init__(
        self,
        *,
        forgetting_factor=0.9995,
        vel_tanh_mm_s=DEFAULT_VEL_TANH_MM_S,
        prior_diag=(200.0, 200.0, 200.0, 400.0, 200.0, 400.0),
    ):
        if not (0.9 <= float(forgetting_factor) <= 1.0):
            raise ValueError("forgetting_factor must be in [0.9, 1.0]")
        self.lambda_ = float(forgetting_factor)
        self.vel_tanh_mm_s = max(1e-3, float(vel_tanh_mm_s))
        self._prior_diag = tuple(float(v) for v in prior_diag)
        self.reset()

    def reset(self):
        n = self.N_PARAMS
        self._theta = [0.0] * n
        self._P = [[0.0] * n for _ in range(n)]
        for i in range(n):
            self._P[i][i] = self._prior_diag[i]
        self.updates = 0
        self.accel_updates = 0
        self._sse = 0.0
        self._sum_y = 0.0
        self._sum_y2 = 0.0

    def update(self, a_motor_mm_s2, sx_aload_x_mm_s2, sy_aload_y_mm_s2, v_motor_mm_s, iq_ma):
        """Process one dynamic telemetry sample."""
        phi = (
            float(a_motor_mm_s2) * 1e-3,
            float(sx_aload_x_mm_s2) * 1e-3,
            float(sy_aload_y_mm_s2) * 1e-3,
            math.tanh(float(v_motor_mm_s) / self.vel_tanh_mm_s),
            float(v_motor_mm_s) * 1e-3,
            1.0,
        )
        y = float(iq_ma)
        if not (math.isfinite(y) and all(math.isfinite(x) for x in phi)):
            return

        n = self.N_PARAMS
        P = self._P
        th = self._theta
        p_phi = [sum(P[i][j] * phi[j] for j in range(n)) for i in range(n)]
        denom = self.lambda_ + sum(phi[i] * p_phi[i] for i in range(n))
        if denom <= 1e-18:
            return
        k = [v / denom for v in p_phi]
        y_hat = sum(phi[i] * th[i] for i in range(n))
        err = y - y_hat
        for i in range(n):
            th[i] += k[i] * err

        inv_lam = 1.0 / self.lambda_
        for i in range(n):
            ki = k[i]
            Pi = P[i]
            for j in range(i, n):
                val = (Pi[j] - ki * p_phi[j]) * inv_lam
                Pi[j] = val
                P[j][i] = val

        # Post-update residual for fit quality tracking
        err_post = y - sum(phi[i] * th[i] for i in range(n))
        self._sse += err_post * err_post
        self._sum_y += y
        self._sum_y2 += y * y
        self.updates += 1
        if abs(a_motor_mm_s2) >= 500.0:
            self.accel_updates += 1

    @property
    def theta(self):
        return tuple(self._theta)

    def fit_rms_ma(self):
        if self.updates == 0:
            return 0.0
        return math.sqrt(self._sse / float(self.updates))

    def r2(self):
        if self.updates < 2:
            return 0.0
        mean_y = self._sum_y / float(self.updates)
        sst = self._sum_y2 - float(self.updates) * mean_y * mean_y
        if sst <= 1e-12:
            return 1.0 if self._sse <= 1e-12 else 0.0
        return max(-1.0, min(1.0, 1.0 - self._sse / sst))


def fit_dynamics_rls(
    samples,
    *,
    freq_x_hz=125.0,
    freq_y_hz=100.0,
    zeta_x=0.05,
    zeta_y=0.05,
    rotation_distance_mm=DEFAULT_ROTATION_DISTANCE_MM,
    kt_nm_per_a=DEFAULT_KT_NM_PER_A,
    motors_per_belt=DEFAULT_MOTORS_PER_BELT,
    mass_x_kg=DEFAULT_MASS_X_KG,
    mass_y_kg=DEFAULT_MASS_Y_KG,
    rotor_inertia_kg_m2=DEFAULT_ROTOR_INERTIA_KG_M2,
    kinematics="corexy",
    forgetting_factor=1.0,
    vel_tanh_mm_s=DEFAULT_VEL_TANH_MM_S,
    planned_accels=None,
    cogging_luts=None,
):
    """Run RLS identification of ``I_q`` vs planned accel/vel to recover
    ``ff_table`` rotor inertia and belt-recoil load gains.

    When ``samples`` contain fast acceleration transients where ``PlannedLoad``
    lags/rings relative to motor acceleration, RLS separates ``rotor_gain``
    from ``load_x`` / ``load_y`` directly. When sampling is too slow to
    separate rotor vs belt reaction (collinear ``a_motor`` and ``a_load``),
    it preserves exact total inertial gain and splits rotor inertia using the
    physical ``calc_table_gains()`` prior.
    """
    fft_mod = _load_sibling_extra("tmc4671_ff_table")
    nom_rotor, nom_load_x, nom_load_y = fft_mod.calc_table_gains(
        mass_x_kg=mass_x_kg,
        mass_y_kg=mass_y_kg,
        motors_per_belt=motors_per_belt,
        rotation_distance_mm=rotation_distance_mm,
        torque_constant_nm_per_a=kt_nm_per_a,
        rotor_inertia_kg_m2=rotor_inertia_kg_m2,
        kinematics=kinematics,
    )

    sample_list = list(samples)
    if len(sample_list) < 10:
        return {
            "valid": False,
            "reason": "insufficient telemetry samples (< 10)",
            "ff_table_rotor_ma_per_m_s2": round(nom_rotor, 3),
            "ff_table_load_x_ma_per_m_s2": round(nom_load_x, 3),
            "ff_table_load_y_ma_per_m_s2": round(nom_load_y, 3),
            "ff_table_recoil_gain": 1.0,
            "nominal_gains": {
                "rotor": round(nom_rotor, 3),
                "load_x": round(nom_load_x, 3),
                "load_y": round(nom_load_y, 3),
            },
            "fit_rms_ma": None,
            "r2": None,
            "updates": 0,
            "accel_updates": 0,
            "collinear_split": False,
        }

    # Group by motor_id
    by_motor = {}
    for idx, s in enumerate(sample_list):
        by_motor.setdefault(s.motor_id, []).append((idx, s))

    rls = CommissionDynamicsRLS(
        forgetting_factor=forgetting_factor,
        vel_tanh_mm_s=vel_tanh_mm_s,
    )

    # Track collinearity, sampling rate & per-axis excitation
    sum_am2 = sum_al2 = sum_amal = 0.0
    sum_ax2 = sum_ay2 = 0.0
    dts = []
    per_motor_updates = {}

    for mid, idx_list in sorted(by_motor.items()):
        idx_list.sort(key=lambda item: item[1].t)
        mlist = [item[1] for item in idx_list]
        if planned_accels is not None:
            accels = [planned_accels[item[0]] for item in idx_list]
        else:
            accels = _estimate_accel_series(mlist)

        belt_axis = _infer_belt_axis(mid, kinematics=kinematics)
        sx, sy = _belt_signs(belt_axis, kinematics=kinematics)
        load_x = fft_mod.PlannedLoad(freq_x_hz, zeta_x)
        load_y = fft_mod.PlannedLoad(freq_y_hz, zeta_y)
        lut = (cogging_luts or {}).get(mid)

        prev_t = None
        init_dt = (mlist[1].t - mlist[0].t) if len(mlist) > 1 else 0.0
        motor_cnt = 0
        for s, (ax, ay) in zip(mlist, accels):
            if prev_t is not None:
                dt = s.t - prev_t
                if dt > 0.05:
                    # Gap between sweeps: reset belt deflection state
                    load_x.reset()
                    load_y.reset()
                elif dt > 1e-6:
                    dts.append(dt)
                    substeps = max(4, int(math.ceil(dt * max(freq_x_hz, freq_y_hz) * 32.0)))
                    load_x.advance(ax, dt, substeps=substeps)
                    load_y.advance(ay, dt, substeps=substeps)
            elif init_dt > 1e-6 and init_dt <= 0.05 and (abs(ax) > 1.0 or abs(ay) > 1.0):
                substeps = max(4, int(math.ceil(init_dt * max(freq_x_hz, freq_y_hz) * 32.0)))
                load_x.advance(ax, init_dt, substeps=substeps)
                load_y.advance(ay, init_dt, substeps=substeps)
            prev_t = s.t

            al_x = load_x.accel()
            al_y = load_y.accel()
            a_motor = sx * ax + sy * ay
            v_motor = sx * s.vx + sy * s.vy
            s_al_x = sx * al_x
            s_al_y = sy * al_y

            # Subtract known cogging harmonic ripple if provided
            iq_target = float(s.iq_meas_ma)
            if lut is not None and getattr(lut, "active", False):
                pos_m = sx * s.x + sy * s.y
                iq_target -= lut(pos_m)

            if abs(a_motor) < 100.0 and abs(v_motor) < 2.0:
                continue

            rls.update(a_motor, s_al_x, s_al_y, v_motor, iq_target)
            motor_cnt += 1

            am_si = a_motor * 1e-3
            al_si = (s_al_x + s_al_y) * 1e-3
            sum_am2 += am_si * am_si
            sum_al2 += al_si * al_si
            sum_amal += am_si * al_si
            sum_ax2 += (ax * 1e-3) ** 2
            sum_ay2 += (ay * 1e-3) ** 2

        per_motor_updates[mid] = motor_cnt

    if rls.accel_updates < 5:
        return {
            "valid": False,
            "reason": f"insufficient acceleration excitation ({rls.accel_updates} accel samples)",
            "ff_table_rotor_ma_per_m_s2": round(nom_rotor, 3),
            "ff_table_load_x_ma_per_m_s2": round(nom_load_x, 3),
            "ff_table_load_y_ma_per_m_s2": round(nom_load_y, 3),
            "ff_table_recoil_gain": 1.0,
            "nominal_gains": {
                "rotor": round(nom_rotor, 3),
                "load_x": round(nom_load_x, 3),
                "load_y": round(nom_load_y, 3),
            },
            "fit_rms_ma": round(rls.fit_rms_ma(), 3),
            "r2": round(rls.r2(), 4),
            "updates": rls.updates,
            "accel_updates": rls.accel_updates,
            "collinear_split": False,
        }

    g_rotor_raw, g_lx_raw, g_ly_raw, i_coul, i_visc, i_bias = rls.theta
    corr = (
        abs(sum_amal) / math.sqrt(sum_am2 * sum_al2)
        if (sum_am2 > 1e-12 and sum_al2 > 1e-12)
        else 1.0
    )
    x_excited = sum_ax2 > 1.0
    y_excited = sum_ay2 > 1.0

    # Check if a_motor and a_load are collinear or sampled below belt-mode Nyquist
    med_dt = _median(dts) if dts else 0.0
    sample_rate_hz = (1.0 / med_dt) if med_dt > 1e-9 else 0.0
    below_belt_nyquist = (
        sample_rate_hz > 0.0 and sample_rate_hz < 2.2 * max(freq_x_hz, freq_y_hz)
    )
    collinear_split = corr > 0.996 or g_rotor_raw < 0.0 or below_belt_nyquist
    if collinear_split:
        total_x = (g_rotor_raw + g_lx_raw) if x_excited else (nom_rotor + nom_load_x)
        total_y = (g_rotor_raw + g_ly_raw) if y_excited else (nom_rotor + nom_load_y)
        min_tot = min(
            t for t, ex in ((total_x, x_excited), (total_y, y_excited)) if ex
        ) if (x_excited or y_excited) else (nom_rotor + nom_load_x)
        g_rotor = min(nom_rotor, max(0.0, 0.85 * min_tot))
        eff_lx = max(0.0, total_x - g_rotor) if x_excited else nom_load_x
        eff_ly = max(0.0, total_y - g_rotor) if y_excited else nom_load_y
    else:
        g_rotor = max(0.0, g_rotor_raw)
        eff_lx = max(0.0, g_lx_raw) if x_excited else nom_load_x
        eff_ly = max(0.0, g_ly_raw) if y_excited else nom_load_y

    # Clamp to [tmc4671_sync] valid config range [0, 200] mA/(m/s^2)
    g_rotor = min(200.0, max(0.0, g_rotor))
    eff_lx = min(200.0, max(0.0, eff_lx))
    eff_ly = min(200.0, max(0.0, eff_ly))

    # Compute recoil gain relative to nominal belt loads while preserving exact product
    ratios = []
    if x_excited and nom_load_x > 1e-6:
        ratios.append(eff_lx / nom_load_x)
    if y_excited and nom_load_y > 1e-6:
        ratios.append(eff_ly / nom_load_y)
    recoil_ratio_vs_nominal = _mean(ratios) if ratios else 1.0
    # Emit exact fitted load gains with recoil_gain=1.0 (or scaled within [0, 1.5])
    recoil_gain = 1.0
    if not collinear_split and ratios and all(0.0 <= r <= 1.5 for r in ratios):
        # If X and Y scale consistently relative to nominal masses, express via recoil_gain
        if len(ratios) == 1 or abs(ratios[0] - ratios[1]) <= 0.15 * max(0.1, recoil_ratio_vs_nominal):
            recoil_gain = max(0.0, min(1.5, recoil_ratio_vs_nominal))
            if recoil_gain > 1e-4:
                load_x_cfg = min(200.0, eff_lx / recoil_gain)
                load_y_cfg = min(200.0, eff_ly / recoil_gain)
            else:
                load_x_cfg, load_y_cfg = nom_load_x, nom_load_y
        else:
            load_x_cfg, load_y_cfg = eff_lx, eff_ly
    else:
        load_x_cfg, load_y_cfg = eff_lx, eff_ly

    return {
        "valid": True,
        "ff_table_rotor_ma_per_m_s2": round(g_rotor, 3),
        "ff_table_load_x_ma_per_m_s2": round(load_x_cfg, 3),
        "ff_table_load_y_ma_per_m_s2": round(load_y_cfg, 3),
        "ff_table_recoil_gain": round(recoil_gain, 3),
        "effective_load_x_ma_per_m_s2": round(eff_lx, 3),
        "effective_load_y_ma_per_m_s2": round(eff_ly, 3),
        "recoil_ratio_vs_nominal": round(recoil_ratio_vs_nominal, 3),
        "coulomb_ma": round(abs(i_coul), 3),
        "viscous_ma_per_m_s": round(max(0.0, i_visc), 3),
        "bias_ma": round(i_bias, 3),
        "fit_rms_ma": round(rls.fit_rms_ma(), 3),
        "r2": round(rls.r2(), 4),
        "updates": rls.updates,
        "accel_updates": rls.accel_updates,
        "corr_motor_vs_load": round(corr, 4),
        "collinear_split": collinear_split,
        "x_excited": x_excited,
        "y_excited": y_excited,
        "nominal_gains": {
            "rotor": round(nom_rotor, 3),
            "load_x": round(nom_load_x, 3),
            "load_y": round(nom_load_y, 3),
        },
        "per_motor_updates": per_motor_updates,
    }


# ---------------------------------------------------------------------------
# Stage 3b: Strict 3.5 A Vector Burst-Current Headroom Invariant
# ---------------------------------------------------------------------------

def enforce_burst_headroom(
    *,
    burst_current_ma=MOTOR_BURST_CURRENT_MA_MAX,
    run_current_a=2.5,
    driver_limits=None,
    current_scale_ma_lsb=DEFAULT_CURRENT_SCALE_MA_LSB,
    flux_offset_ma=0.0,
    requested_ff_max_ma=None,
    rotor_ma_per_m_s2=0.0,
    load_x_ma_per_m_s2=0.0,
    load_y_ma_per_m_s2=0.0,
    recoil_gain=1.0,
    peak_friction_ma=0.0,
    peak_cogging_ma=0.0,
    target_accel_mm_s2=20000.0,
    motor_accel_factor=1.55,
):
    """Enforce TMC4671 vector stator burst current invariant:

        sqrt((I_lim + |I_q_ff|)^2 + |I_d_fw|^2) <= min(burst_current_ma, 3500 mA)

    Delegates exact integer headroom arithmetic to ``tmc4671_sync`` so host
    commissioning and MCU runtime agree to the LSB.
    """
    sync_mod = _load_sibling_extra("tmc4671_sync")
    scale = float(current_scale_ma_lsb)
    if scale <= 0.0:
        raise ValueError("current_scale_ma_lsb must be positive")

    capped_burst_ma = min(max(0.0, float(burst_current_ma)), MOTOR_BURST_CURRENT_MA_MAX)
    if driver_limits is None:
        # Conservative ceil() so offline limit_lsb never underestimates run_current
        lim_lsb = int(math.ceil((float(run_current_a) * 1000.0) / scale))
        drivers = [(lim_lsb, scale), (lim_lsb, scale)]
    else:
        drivers = list(driver_limits)

    fw_headroom_lsb = sync_mod.calc_fw_flux_headroom_lsb(capped_burst_ma, drivers)
    req_flux_lsb = max(0, int(math.ceil(abs(float(flux_offset_ma)) / scale)))
    flux_lsb = min(req_flux_lsb, fw_headroom_lsb)

    headroom_lsb = sync_mod.calc_ff_torque_headroom_lsb(
        capped_burst_ma, drivers, flux_offset_lsb=flux_lsb
    )
    headroom_ma = headroom_lsb * scale

    if requested_ff_max_ma is None:
        ff_max_torque_ma = headroom_ma
    else:
        ff_max_torque_ma = min(max(0.0, float(requested_ff_max_ma)), headroom_ma)
    # Round down to 0.1 mA so we never exceed integer headroom
    ff_max_torque_ma = math.floor(ff_max_torque_ma * 10.0) / 10.0

    valid_limits = [lim for lim, _ in drivers if lim is not None]
    worst_limit_lsb = max(valid_limits) if valid_limits else 0
    worst_limit_ma = worst_limit_lsb * scale
    flux_ma = flux_lsb * scale
    vector_peak_ma = math.hypot(worst_limit_ma + ff_max_torque_ma, flux_ma)

    # Inertial FF coverage check after subtracting static friction + cogging peaks
    total_accel_gain = float(rotor_ma_per_m_s2) + float(recoil_gain) * max(
        float(load_x_ma_per_m_s2), float(load_y_ma_per_m_s2)
    )
    static_ff_ma = max(0.0, float(peak_friction_ma)) + max(0.0, float(peak_cogging_ma))
    inertial_budget_ma = max(0.0, ff_max_torque_ma - static_ff_ma)
    accel_coverage = sync_mod.calc_ff_accel_coverage_mm_s2(
        inertial_budget_ma, total_accel_gain, motor_accel_factor=motor_accel_factor
    )
    peak_demand_ma = (
        total_accel_gain * (float(target_accel_mm_s2) * float(motor_accel_factor) / 1000.0)
        + static_ff_ma
    )

    refused = headroom_lsb <= 0
    clipped_at_target = (not refused) and (peak_demand_ma > ff_max_torque_ma + 1e-6)
    status = "FAIL" if refused else ("WARN" if clipped_at_target else "PASS")

    return {
        "status": status,
        "burst_current_ma": round(capped_burst_ma, 1),
        "worst_limit_lsb": int(worst_limit_lsb),
        "worst_limit_ma": round(worst_limit_ma, 1),
        "flux_offset_lsb": int(flux_lsb),
        "flux_offset_ma": round(flux_ma, 1),
        "fw_headroom_lsb": int(fw_headroom_lsb),
        "headroom_lsb": int(headroom_lsb),
        "headroom_ma": round(headroom_ma, 1),
        "ff_max_torque_ma": round(ff_max_torque_ma, 1),
        "vector_peak_ma": round(vector_peak_ma, 1),
        "static_ff_ma": round(static_ff_ma, 1),
        "peak_demand_ma_at_target": round(peak_demand_ma, 1),
        "target_accel_mm_s2": round(float(target_accel_mm_s2), 1),
        "accel_coverage_mm_s2": (
            round(accel_coverage, 1) if accel_coverage is not None else None
        ),
        "refused": refused,
        "clipped_at_target": clipped_at_target,
    }


# ---------------------------------------------------------------------------
# Stage 3c: 3x3 BELT_STRETCH_CALIBRATE + Resonance CSV + second_mode_share
# ---------------------------------------------------------------------------

def _detect_csv_psd_power(path):
    """SHAPER_CALIBRATE (calibration_data_*) divides PSD by f (psd_power=1);
    TEST_RESONANCES (resonances_*) saves raw f^2*|G|^2 (psd_power=2)."""
    base = os.path.basename(str(path)).lower()
    if "calibration_data" in base:
        return 1.0
    if "resonances" in base:
        return 2.0
    return 1.0


def _load_psd_csv_pure(path, axis_hint=None, f_min=15.0, f_max=250.0):
    """Load a Klipper resonance PSD CSV without requiring numpy."""
    freqs = []
    psds = []
    with open(path, "r", encoding="utf-8") as fh:
        rows = [
            line.strip()
            for line in fh
            if line.strip() and not line.strip().startswith("#")
        ]
    if not rows:
        raise ValueError(f"empty resonance CSV: {path}")
    header = [h.strip().lower() for h in rows[0].split(",")]
    if "freq" not in header:
        raise ValueError(
            f"{path}: expected PSD CSV with 'freq' column (got {header})"
        )
    f_idx = header.index("freq")
    p_idx = None
    if axis_hint and f"psd_{axis_hint.lower()}" in header:
        p_idx = header.index(f"psd_{axis_hint.lower()}")
    elif "psd_xyz" in header:
        p_idx = header.index("psd_xyz")
    else:
        for cand in ("psd_x", "psd_y", "psd_z"):
            if cand in header:
                p_idx = header.index(cand)
                break
    if p_idx is None:
        raise ValueError(f"{path}: no psd_* column found in {header}")
    for line in rows[1:]:
        parts = line.split(",")
        if len(parts) <= max(f_idx, p_idx):
            continue
        f = float(parts[f_idx])
        p = float(parts[p_idx])
        if f_min <= f <= f_max:
            freqs.append(f)
            psds.append(p)
    if len(freqs) < 5:
        raise ValueError(f"{path}: too few PSD samples in [{f_min}, {f_max}] Hz")
    return freqs, psds


def _analyze_single_psd_pure(freqs, psds, psd_power=1.0):
    """Extract primary peak, -3 dB damping ratio, and secondary peak via
    ``ring_analysis.second_mode_share``."""
    ring_mod = _load_sibling_extra("ring_analysis")
    idx_max = max(range(len(psds)), key=lambda i: psds[i])
    f1 = freqs[idx_max]
    p1 = psds[idx_max]
    half_p = 0.5 * p1

    # -3 dB half-power bandwidth interpolation
    f_lo = f1
    for i in range(idx_max, 0, -1):
        if psds[i - 1] <= half_p <= psds[i]:
            t = (half_p - psds[i - 1]) / max(1e-30, psds[i] - psds[i - 1])
            f_lo = freqs[i - 1] + t * (freqs[i] - freqs[i - 1])
            break
    f_hi = f1
    for i in range(idx_max, len(psds) - 1):
        if psds[i + 1] <= half_p <= psds[i]:
            t = (half_p - psds[i + 1]) / max(1e-30, psds[i] - psds[i + 1])
            f_hi = freqs[i + 1] + t * (freqs[i] - freqs[i + 1])
            break
    bw = max(0.0, f_hi - f_lo)
    zeta1 = min(0.25, max(0.015, bw / (2.0 * f1))) if (bw > 0.0 and f1 > 0.0) else 0.05

    # Find strongest secondary local peak above 1.08 * f1
    sec_best = None
    for i in range(1, len(psds) - 1):
        if freqs[i] < f1 * 1.08:
            continue
        if psds[i] > psds[i - 1] and psds[i] >= psds[i + 1]:
            ratio = psds[i] / max(1e-30, p1)
            if ratio >= 0.04:
                if sec_best is None or ratio > sec_best[1]:
                    sec_best = (freqs[i], ratio)

    sec_info = None
    if sec_best is not None:
        f2_pk, peak_ratio = sec_best
        try:
            sm = ring_mod.second_mode_share(
                peak_ratio=peak_ratio,
                f1=f1,
                zeta1=zeta1,
                f2_peak=f2_pk,
                zeta2=zeta1,
                psd_power=psd_power,
            )
            sec_info = {
                "f2_peak_hz": round(f2_pk, 2),
                "peak_ratio": round(peak_ratio, 4),
                "psd_power": float(psd_power),
                "share": round(sm["share"], 4),
                "mode_freq_hz": round(sm["freq"], 2),
                "dip_hz": round(sm["dip"], 2) if sm["dip"] is not None else None,
                "clipped": bool(sm["clipped"]),
            }
        except ValueError:
            sec_info = None

    return {
        "f_peak_hz": round(f1, 2),
        "zeta": round(zeta1, 4),
        "second_mode": sec_info,
    }


def _parse_ring_json_payload(payload):
    """Normalize saved 3x3 ``BELT_STRETCH_CALIBRATE`` JSON (grid dict, points
    dict, or list of per-point calibration dicts)."""
    ring_mod = _load_sibling_extra("ring_analysis")
    bfm_mod = _load_sibling_extra("belt_frequency_map")

    axes_data = {
        "x": {"freqs": [], "zetas": [], "grid": None, "second_mode": None},
        "y": {"freqs": [], "zetas": [], "grid": None, "second_mode": None},
    }
    x_points = None
    y_points = None

    if isinstance(payload, list):
        points_list = payload
        payload = {"points": points_list}

    if not isinstance(payload, dict):
        raise ValueError("ring calibration JSON must be a dict or list of point dicts")

    # Format A: explicit x_points / y_points / freq_x / freq_y
    if "x_points" in payload and "y_points" in payload:
        x_points = [float(v) for v in payload["x_points"]]
        y_points = [float(v) for v in payload["y_points"]]
        for ax in ("x", "y"):
            key = f"freq_{ax}"
            if key in payload and payload[key]:
                vals = [float(v) for v in payload[key]]
                axes_data[ax]["freqs"] = vals
                if len(vals) == len(x_points) * len(y_points):
                    axes_data[ax]["grid"] = (x_points, y_points, vals)
            zkey = f"zeta_{ax}"
            if zkey in payload and payload[zkey] is not None:
                zval = payload[zkey]
                axes_data[ax]["zetas"] = (
                    [float(v) for v in zval]
                    if isinstance(zval, (list, tuple))
                    else [float(zval)]
                )

    # Format B: list of point dicts (e.g. BeltRingTest.last_calibration)
    if "points" in payload and isinstance(payload["points"], list):
        by_ax_xy = {"x": {}, "y": {}}
        xs_set = set()
        ys_set = set()
        for pt in payload["points"]:
            if not isinstance(pt, dict):
                continue
            ax = str(pt.get("axis", "")).lower()
            if ax not in ("x", "y"):
                continue
            if pt.get("freq") is None:
                continue
            fval = float(pt["freq"])
            axes_data[ax]["freqs"].append(fval)
            if pt.get("zeta") is not None:
                axes_data[ax]["zetas"].append(float(pt["zeta"]))
            if pt.get("x") is not None and pt.get("y") is not None:
                xv, yv = float(pt["x"]), float(pt["y"])
                xs_set.add(xv)
                ys_set.add(yv)
                by_ax_xy[ax][(xv, yv)] = fval
            # Check if BeltRingTest flagged a surviving secondary mode
            if pt.get("final_freq") is not None and pt.get("final_um") is not None and pt.get("start_um"):
                f2 = float(pt["final_freq"])
                if f2 > fval * 1.05 and float(pt["start_um"]) > 0.0:
                    ratio_amp = float(pt["final_um"]) / float(pt["start_um"])
                    # Approximate PSD ratio from displacement ratio * (f2/f1)^4
                    peak_ratio = max(1e-4, (ratio_amp * (f2 / fval) ** 2) ** 2)
                    z1 = float(pt.get("zeta", 0.05) or 0.05)
                    try:
                        sm = ring_mod.second_mode_share(
                            peak_ratio=peak_ratio,
                            f1=fval,
                            zeta1=z1,
                            f2_peak=f2,
                            psd_power=1.0,
                        )
                        cur = axes_data[ax]["second_mode"]
                        if cur is None or abs(sm["share"]) > abs(cur["share"]):
                            axes_data[ax]["second_mode"] = {
                                "f2_peak_hz": round(f2, 2),
                                "peak_ratio": round(peak_ratio, 4),
                                "psd_power": 1.0,
                                "share": round(sm["share"], 4),
                                "mode_freq_hz": round(sm["freq"], 2),
                                "dip_hz": round(sm["dip"], 2) if sm["dip"] is not None else None,
                                "clipped": bool(sm["clipped"]),
                            }
                    except ValueError:
                        pass

        if xs_set and ys_set:
            xs_sorted = sorted(xs_set)
            ys_sorted = sorted(ys_set)
            for ax in ("x", "y"):
                if len(by_ax_xy[ax]) == len(xs_sorted) * len(ys_sorted):
                    vals = [
                        by_ax_xy[ax][(xv, yv)]
                        for yv in ys_sorted
                        for xv in xs_sorted
                    ]
                    axes_data[ax]["grid"] = (xs_sorted, ys_sorted, vals)
                    axes_data[ax]["freqs"] = vals

    # Explicit second_mode measurements in JSON (evaluated through ring_analysis.second_mode_share)
    sm_block = payload.get("second_mode")
    if isinstance(sm_block, dict):
        for ax in ("x", "y"):
            entry = sm_block.get(ax)
            if not isinstance(entry, dict):
                continue
            if "peak_ratio" in entry and "f1" in entry and "f2_peak" in entry:
                z1 = float(entry.get("zeta1", _median(axes_data[ax]["zetas"]) or 0.05))
                z2 = entry.get("zeta2", z1)
                psd_p = float(entry.get("psd_power", 1.0))
                opp = bool(entry.get("opposite", False))
                sm = ring_mod.second_mode_share(
                    peak_ratio=float(entry["peak_ratio"]),
                    f1=float(entry["f1"]),
                    zeta1=z1,
                    f2_peak=float(entry["f2_peak"]),
                    zeta2=float(z2),
                    psd_power=psd_p,
                    opposite=opp,
                )
                axes_data[ax]["second_mode"] = {
                    "f2_peak_hz": round(float(entry["f2_peak"]), 2),
                    "peak_ratio": round(float(entry["peak_ratio"]), 4),
                    "psd_power": psd_p,
                    "share": round(sm["share"], 4),
                    "mode_freq_hz": round(sm["freq"], 2),
                    "dip_hz": round(sm["dip"], 2) if sm["dip"] is not None else None,
                    "clipped": bool(sm["clipped"]),
                }
            elif "share" in entry:
                axes_data[ax]["second_mode"] = {
                    "f2_peak_hz": entry.get("f2_peak_hz"),
                    "peak_ratio": entry.get("peak_ratio"),
                    "psd_power": float(entry.get("psd_power", 1.0)),
                    "share": round(float(entry["share"]), 4),
                    "mode_freq_hz": entry.get("mode_freq_hz"),
                    "dip_hz": entry.get("dip_hz"),
                    "clipped": bool(entry.get("clipped", False)),
                }

    # Validate any extracted 2D grid with BeltFrequencyGrid
    grid_obj = None
    if axes_data["x"]["grid"] is not None and axes_data["y"]["grid"] is not None:
        gx, gy, fx_vals = axes_data["x"]["grid"]
        gx2, gy2, fy_vals = axes_data["y"]["grid"]
        if gx == gx2 and gy == gy2:
            grid_obj = bfm_mod.BeltFrequencyGrid(gx, gy, fx_vals, fy_vals)

    return axes_data, grid_obj


def recommend_shaper_for_axis(
    axis,
    freqs,
    zetas,
    *,
    has_map=False,
    second_mode=None,
    second_mode_zvd_share=DEFAULT_SECOND_MODE_ZVD_SHARE,
):
    """Recommend ``smooth_flatness`` (+ map) vs ``smooth_flatness_zvd`` (or ``_ei``)
    from measured grid frequencies, damping ratio, and ``second_mode_share``."""
    if not freqs:
        return None
    f_min = min(freqs)
    f_max = max(freqs)
    f_geo = math.sqrt(f_min * f_max)
    shift_pct = (0.5 * (f_max - f_min) / f_geo * 100.0) if f_geo > 0.0 else 0.0
    zeta_med = _median(zetas) if zetas else 0.05
    zeta_clamped = min(0.25, max(0.01, zeta_med))

    share = abs(float(second_mode["share"])) if (second_mode and second_mode.get("share") is not None) else 0.0
    strong_second_mode = share >= float(second_mode_zvd_share)

    if strong_second_mode:
        if (not has_map) and shift_pct > DEFAULT_UNMAPPED_ZVD_MAX_SHIFT_PCT:
            shaper = "smooth_flatness_ei"
            use_map = False
            reason = (
                f"second_mode_share={share:.2f} >= {second_mode_zvd_share:.2f} and "
                f"unmapped shift +/-{shift_pct:.1f}% > 13.5% -> smooth_flatness_ei"
            )
        else:
            shaper = "smooth_flatness_zvd"
            use_map = bool(has_map)
            reason = (
                f"second_mode_share={share:.2f} >= {second_mode_zvd_share:.2f} "
                f"(second mode at {second_mode.get('mode_freq_hz', '?')} Hz) -> "
                f"smooth_flatness_zvd double-zero suppresses unmodelled 2nd mode"
            )
    elif has_map:
        shaper = "smooth_flatness"
        use_map = True
        reason = (
            f"3x3/2D belt_frequency_map covers +/-{shift_pct:.1f}% shift and "
            f"second_mode_share={share:.2f} < {second_mode_zvd_share:.2f} -> "
            f"smooth_flatness + [belt_frequency_map] (shortest 0.70/f_b corners)"
        )
    elif len(freqs) >= 2 and shift_pct <= DEFAULT_UNMAPPED_FLATNESS_MAX_SHIFT_PCT:
        shaper = "smooth_flatness"
        use_map = False
        reason = (
            f"tight +/-{shift_pct:.1f}% shift (<= 6%) & single-mode dominant "
            f"(share={share:.2f}) -> smooth_flatness"
        )
    elif shift_pct <= DEFAULT_UNMAPPED_ZVD_MAX_SHIFT_PCT:
        shaper = "smooth_flatness_zvd"
        use_map = False
        reason = (
            f"unmapped +/-{shift_pct:.1f}% shift"
            if len(freqs) >= 2
            else "single sweep without map -> smooth_flatness_zvd absorbs unmeasured corner shift"
        )
    else:
        shaper = "smooth_flatness_ei"
        use_map = False
        reason = (
            f"wide unmapped +/-{shift_pct:.1f}% shift (> 13.5%) -> smooth_flatness_ei"
        )

    return {
        "axis": axis,
        "f_min_hz": round(f_min, 2),
        "f_max_hz": round(f_max, 2),
        "f_geo_hz": round(f_geo, 2),
        "shift_pct": round(shift_pct, 2),
        "damping_ratio": round(zeta_clamped, 4),
        "sample_points": len(freqs),
        "has_map": bool(has_map),
        "use_map": bool(use_map),
        "second_mode": second_mode,
        "second_mode_share": round(share, 4),
        "recommended_shaper": shaper,
        "recommended_freq_hz": round(f_geo, 2),
        "reason": reason,
    }


def analyze_ring_and_resonance_data(
    *,
    ring_payload=None,
    resonances_x_paths=None,
    resonances_y_paths=None,
    second_mode_zvd_share=DEFAULT_SECOND_MODE_ZVD_SHARE,
):
    """Ingest 3x3 ``BELT_STRETCH_CALIBRATE`` JSON and/or resonance CSVs and
    produce per-axis shaper recommendations + optional ``BeltFrequencyGrid``."""
    axes_data = {
        "x": {"freqs": [], "zetas": [], "grid": None, "second_mode": None},
        "y": {"freqs": [], "zetas": [], "grid": None, "second_mode": None},
    }
    grid_obj = None

    if ring_payload is not None:
        axes_data, grid_obj = _parse_ring_json_payload(ring_payload)

    for ax, paths in (("x", resonances_x_paths), ("y", resonances_y_paths)):
        if not paths:
            continue
        for p in paths:
            psd_p = _detect_csv_psd_power(p)
            freqs_arr, psds_arr = _load_psd_csv_pure(p, axis_hint=ax)
            res = _analyze_single_psd_pure(freqs_arr, psds_arr, psd_power=psd_p)
            if axes_data[ax]["grid"] is None:
                axes_data[ax]["freqs"].append(res["f_peak_hz"])
            if not axes_data[ax]["zetas"]:
                axes_data[ax]["zetas"].append(res["zeta"])
            if res["second_mode"] is not None:
                cur = axes_data[ax]["second_mode"]
                if cur is None or abs(res["second_mode"]["share"]) > abs(cur["share"]):
                    axes_data[ax]["second_mode"] = res["second_mode"]

    recs = {}
    for ax in ("x", "y"):
        d = axes_data[ax]
        has_map = d["grid"] is not None and len(d["grid"][0]) >= 2 and len(d["grid"][1]) >= 2
        recs[ax] = recommend_shaper_for_axis(
            ax,
            d["freqs"],
            d["zetas"],
            has_map=has_map,
            second_mode=d["second_mode"],
            second_mode_zvd_share=second_mode_zvd_share,
        )

    map_dict = None
    if grid_obj is not None:
        map_dict = {
            "x_points": list(grid_obj.xs),
            "y_points": list(grid_obj.ys),
            "freq_x": list(grid_obj.freqs["x"]),
            "freq_y": list(grid_obj.freqs["y"]),
            "residual_spread": float(grid_obj.residual_spread),
        }

    return {
        "x": recs["x"],
        "y": recs["y"],
        "belt_frequency_map": map_dict,
    }


# ---------------------------------------------------------------------------
# Stage 3d: Validated Depth-Limited BIQUAD_T Notch Synthesis (5-Point Q3.29)
# ---------------------------------------------------------------------------

def synthesize_validated_biquad_notch(
    freq_hz,
    *,
    q=DEFAULT_NOTCH_Q,
    depth_db=DEFAULT_NOTCH_DEPTH_DB,
    fs_pwm=DEFAULT_PWM_FREQ_HZ,
):
    """Synthesize and strictly validate a depth-limited ``BIQUAD_T`` notch
    through ``tmc4671_biquad.py``'s 5-point Q3.29 validator.

    Enforces:
      - Forward-path ``BIQUAD_T`` only (never ``BIQUAD_V``)
      - Depth-limited attenuation in ``[-15, -10] dB``
      - Moderate ``Q`` in ``[1.5, 2.5]``
      - Full 5-point post-quantization Q3.29 check (S32 bounds, integer Jury
        stability, ``r_max <= 0.999``, ``P(1) >= 10000`` & ``dc_err <= 0.1%``,
        and ``|1/A|_inf <= 10000``).
    """
    bq = _load_sibling_extra("tmc4671_biquad")
    f = float(freq_hz)
    qf = float(q)
    db = float(depth_db)
    fs = float(fs_pwm)

    if not (MIN_NOTCH_Q <= qf <= MAX_NOTCH_Q):
        raise ValueError(
            f"BIQUAD_T notch Q ({qf}) must be in [{MIN_NOTCH_Q}, {MAX_NOTCH_Q}]"
        )
    if not (MIN_NOTCH_DEPTH_DB <= db <= MAX_NOTCH_DEPTH_DB):
        raise ValueError(
            f"BIQUAD_T notch depth_db ({db}) must be in [{MIN_NOTCH_DEPTH_DB}, {MAX_NOTCH_DEPTH_DB}] dB"
        )
    if f <= 0.0 or f >= 0.49 * fs:
        raise ValueError(f"BIQUAD_T notch frequency ({f} Hz) out of valid range")

    coeffs_f = bq.biquad_notch_depth(fs, f, qf, db)
    a1, a2, _, b0, b1, b2 = bq.biquad_tmc(*coeffs_f)
    metrics = bq.validate_tmc_biquad_q29(a1, a2, b0, b1, b2)

    return {
        "target": "torque",
        "filter_type": "notch",
        "freq_hz": round(f, 2),
        "q": round(qf, 3),
        "depth_db": round(db, 2),
        "fs_pwm_hz": round(fs, 1),
        "q29": {"a1": a1, "a2": a2, "b0": b0, "b1": b1, "b2": b2},
        "metrics": {
            "r_max": round(metrics["r_max"], 6),
            "p1_counts": int(round(metrics["p1_counts"])),
            "dc_err": round(metrics["dc_err"], 6),
            "pole_gain_inf": round(metrics["pole_gain_inf"], 2),
        },
        "validated": True,
    }


# ---------------------------------------------------------------------------
# Unified Offline / Online Commissioning Pipeline & Config Writer
# ---------------------------------------------------------------------------

def run_commissioning_fit(
    *,
    iq_samples=None,
    cogging_samples=None,
    ring_payload=None,
    resonances_x_paths=None,
    resonances_y_paths=None,
    hardware_check=None,
    rotation_distance_mm=DEFAULT_ROTATION_DISTANCE_MM,
    kt_nm_per_a=DEFAULT_KT_NM_PER_A,
    run_current_a=2.5,
    burst_current_ma=MOTOR_BURST_CURRENT_MA_MAX,
    flux_offset_ma=0.0,
    current_scale_ma_lsb=DEFAULT_CURRENT_SCALE_MA_LSB,
    motors_per_belt=DEFAULT_MOTORS_PER_BELT,
    mass_x_kg=DEFAULT_MASS_X_KG,
    mass_y_kg=DEFAULT_MASS_Y_KG,
    rotor_inertia_kg_m2=DEFAULT_ROTOR_INERTIA_KG_M2,
    kinematics="corexy",
    driver_limits=None,
    notch_freq_hz=None,
    notch_q=DEFAULT_NOTCH_Q,
    notch_depth_db=DEFAULT_NOTCH_DEPTH_DB,
    fs_pwm_hz=DEFAULT_PWM_FREQ_HZ,
    target_accel_mm_s2=20000.0,
    sync_names=("awd_a_loop", "awd_b_loop"),
    driver_names=("stepper_x", "stepper_x1", "stepper_y", "stepper_y1"),
    planned_accels=None,
    prior_cogging_fit=None,
):
    """Run the full Stage 2 + Stage 3 commissioning pipeline and return a
    structured result dict ready for ``render_calibrated_cfg()`` and
    ``format_commission_report()``."""
    checklist = []
    if hardware_check is not None:
        checklist.extend(hardware_check.get("checklist", []))

    # 1. Resonance / 3x3 belt stretch calibration & second_mode_share
    ring_res = analyze_ring_and_resonance_data(
        ring_payload=ring_payload,
        resonances_x_paths=resonances_x_paths,
        resonances_y_paths=resonances_y_paths,
    )
    fx_hz = ring_res["x"]["f_geo_hz"] if ring_res["x"] is not None else 125.0
    fy_hz = ring_res["y"]["f_geo_hz"] if ring_res["y"] is not None else 100.0
    zx = ring_res["x"]["damping_ratio"] if ring_res["x"] is not None else 0.05
    zy = ring_res["y"]["damping_ratio"] if ring_res["y"] is not None else 0.05

    for ax in ("x", "y"):
        rec = ring_res[ax]
        if rec is None:
            checklist.append({
                "sync": f"axis_{ax}",
                "item": "belt_resonance_fit",
                "status": "WARN",
                "detail": f"No {ax.upper()} belt ring/resonance data provided; using default f={fx_hz if ax == 'x' else fy_hz:.1f} Hz",
            })
        else:
            lvl = "WARN" if rec["second_mode_share"] >= DEFAULT_SECOND_MODE_ZVD_SHARE else "PASS"
            checklist.append({
                "sync": f"axis_{ax}",
                "item": "shaper_recommendation",
                "status": lvl,
                "detail": (
                    f"{rec['recommended_shaper']} @ {rec['recommended_freq_hz']:.2f} Hz, "
                    f"zeta={rec['damping_ratio']:.4f}, shift=+/-{rec['shift_pct']:.1f}%, "
                    f"2nd_mode_share={rec['second_mode_share']:.2f}"
                ),
            })

    # 2. Friction & Cogging Harmonic LUT fit
    cog_input = cogging_samples if cogging_samples is not None else (
        None if prior_cogging_fit is not None else iq_samples
    )
    cogging_res = None
    cogging_luts = None
    peak_cogging_ma = 0.0
    rail_fric_n = 0.0
    peak_fric_ma = 0.0
    if cog_input:
        cogging_res = fit_friction_and_cogging(
            cog_input,
            rotation_distance_mm=rotation_distance_mm,
            kt_nm_per_a=kt_nm_per_a,
            motors_per_belt=motors_per_belt,
            kinematics=kinematics,
            harmonics=COMMISSION_COGGING_HARMONICS,
        )
    elif prior_cogging_fit is not None:
        cogging_res = prior_cogging_fit

    if cogging_res is not None:
        cogging_luts = cogging_res["cogging"].get("luts")
        peak_cogging_ma = cogging_res["cogging"]["max_peak_cogging_ma"]
        rail_fric_n = cogging_res["friction"]["recommended_rail_friction_ff_n"]
        fric_mas = [
            cogging_res["friction"][ax]["mean_motor_coulomb_ma"]
            for ax in ("x", "y")
            if cogging_res["friction"][ax]["mean_motor_coulomb_ma"] is not None
        ]
        peak_fric_ma = max(fric_mas) if fric_mas else 0.0
        checklist.append({
            "sync": "cogging",
            "item": "friction_and_cogging_fit",
            "status": "PASS",
            "detail": (
                f"rail_friction_ff_n={rail_fric_n:.3f} N, "
                f"cogging_verdict={cogging_res['cogging']['verdict']}, "
                f"peak_cogging={peak_cogging_ma:.1f} mA"
            ),
        })
    else:
        checklist.append({
            "sync": "cogging",
            "item": "friction_and_cogging_fit",
            "status": "WARN",
            "detail": "No slow sweep samples provided; skipping cogging LUT & friction fit",
        })

    # 3. Dynamics RLS fit for ff_table rotor inertia & belt recoil gains
    dynamics_res = None
    if iq_samples:
        dynamics_res = fit_dynamics_rls(
            iq_samples,
            freq_x_hz=fx_hz,
            freq_y_hz=fy_hz,
            zeta_x=zx,
            zeta_y=zy,
            rotation_distance_mm=rotation_distance_mm,
            kt_nm_per_a=kt_nm_per_a,
            motors_per_belt=motors_per_belt,
            mass_x_kg=mass_x_kg,
            mass_y_kg=mass_y_kg,
            rotor_inertia_kg_m2=rotor_inertia_kg_m2,
            kinematics=kinematics,
            planned_accels=planned_accels,
            cogging_luts=cogging_luts,
        )
        if dynamics_res["valid"]:
            checklist.append({
                "sync": "dynamics",
                "item": "rls_ff_table_fit",
                "status": "PASS",
                "detail": (
                    f"rotor={dynamics_res['ff_table_rotor_ma_per_m_s2']:.2f}, "
                    f"load_x={dynamics_res['ff_table_load_x_ma_per_m_s2']:.2f}, "
                    f"load_y={dynamics_res['ff_table_load_y_ma_per_m_s2']:.2f} mA/(m/s^2), "
                    f"recoil={dynamics_res['ff_table_recoil_gain']:.2f}, R2={dynamics_res['r2']:.4f}"
                ),
            })
        else:
            checklist.append({
                "sync": "dynamics",
                "item": "rls_ff_table_fit",
                "status": "WARN",
                "detail": f"RLS fallback to nominal gains: {dynamics_res.get('reason', 'insufficient data')}",
            })
    else:
        fft_mod = _load_sibling_extra("tmc4671_ff_table")
        nr, nlx, nly = fft_mod.calc_table_gains(
            mass_x_kg=mass_x_kg,
            mass_y_kg=mass_y_kg,
            motors_per_belt=motors_per_belt,
            rotation_distance_mm=rotation_distance_mm,
            torque_constant_nm_per_a=kt_nm_per_a,
            rotor_inertia_kg_m2=rotor_inertia_kg_m2,
            kinematics=kinematics,
        )
        dynamics_res = {
            "valid": False,
            "reason": "no Iq dynamics log provided (using physical nominal gains)",
            "ff_table_rotor_ma_per_m_s2": round(nr, 3),
            "ff_table_load_x_ma_per_m_s2": round(nlx, 3),
            "ff_table_load_y_ma_per_m_s2": round(nly, 3),
            "ff_table_recoil_gain": 1.0,
            "nominal_gains": {"rotor": round(nr, 3), "load_x": round(nlx, 3), "load_y": round(nly, 3)},
            "fit_rms_ma": None,
            "r2": None,
            "updates": 0,
            "accel_updates": 0,
            "collinear_split": False,
        }
        checklist.append({
            "sync": "dynamics",
            "item": "rls_ff_table_fit",
            "status": "WARN",
            "detail": "No dynamic Iq log provided; populated nominal calc_table_gains()",
        })

    # 4. Enforce strict 3.5 A vector burst-current headroom invariant
    burst_res = enforce_burst_headroom(
        burst_current_ma=burst_current_ma,
        run_current_a=run_current_a,
        driver_limits=driver_limits,
        current_scale_ma_lsb=current_scale_ma_lsb,
        flux_offset_ma=flux_offset_ma,
        rotor_ma_per_m_s2=dynamics_res["ff_table_rotor_ma_per_m_s2"],
        load_x_ma_per_m_s2=dynamics_res["ff_table_load_x_ma_per_m_s2"],
        load_y_ma_per_m_s2=dynamics_res["ff_table_load_y_ma_per_m_s2"],
        recoil_gain=dynamics_res["ff_table_recoil_gain"],
        peak_friction_ma=peak_fric_ma,
        peak_cogging_ma=peak_cogging_ma,
        target_accel_mm_s2=target_accel_mm_s2,
        motor_accel_factor=(1.15 * math.sqrt(2.0)) if kinematics == "corexy" else 1.15,
    )
    if burst_res["refused"]:
        # Refuse torque FF when zero burst headroom remains
        dynamics_res["ff_table_rotor_ma_per_m_s2"] = 0.0
        dynamics_res["ff_table_load_x_ma_per_m_s2"] = 0.0
        dynamics_res["ff_table_load_y_ma_per_m_s2"] = 0.0
        dynamics_res["ff_table_recoil_gain"] = 0.0
        rail_fric_n = 0.0
        checklist.append({
            "sync": "burst_headroom",
            "item": "vector_3p5a_headroom",
            "status": "FAIL",
            "detail": (
                f"0 mA headroom at limit={burst_res['worst_limit_ma']:.0f} mA vs "
                f"burst={burst_res['burst_current_ma']:.0f} mA -> torque FF disabled"
            ),
        })
    else:
        cov = burst_res["accel_coverage_mm_s2"]
        cov_txt = f", non-clipping accel coverage={cov:.0f} mm/s^2" if cov is not None else ""
        checklist.append({
            "sync": "burst_headroom",
            "item": "vector_3p5a_headroom",
            "status": burst_res["status"],
            "detail": (
                f"ff_max_torque_ma={burst_res['ff_max_torque_ma']:.1f} mA, "
                f"vector_peak={burst_res['vector_peak_ma']:.1f} <= {burst_res['burst_current_ma']:.0f} mA"
                f"{cov_txt}"
            ),
        })

    # 5. Synthesize validated depth-limited BIQUAD_T notch (5-point Q3.29)
    if notch_freq_hz is not None:
        f_notch = float(notch_freq_hz)
    elif 80.0 <= fy_hz <= 160.0:
        # On CoreXY the heavier Y gantry mode dominates motor torque ripple
        f_notch = fy_hz
    else:
        f_notch = math.sqrt(max(1.0, fx_hz * fy_hz))

    biquad_res = None
    try:
        biquad_res = synthesize_validated_biquad_notch(
            f_notch,
            q=notch_q,
            depth_db=notch_depth_db,
            fs_pwm=fs_pwm_hz,
        )
        m = biquad_res["metrics"]
        checklist.append({
            "sync": "biquad_t",
            "item": "q29_5point_validation",
            "status": "PASS",
            "detail": (
                f"BIQUAD_T notch {biquad_res['freq_hz']:.1f} Hz Q={biquad_res['q']:.2f} "
                f"{biquad_res['depth_db']:.1f} dB (r_max={m['r_max']:.5f}, "
                f"P(1)={m['p1_counts']}, dc_err={m['dc_err']:.5f}, |1/A|_inf={m['pole_gain_inf']:.1f})"
            ),
        })
    except ValueError as exc:
        biquad_res = {
            "target": "torque",
            "filter_type": "lpf",
            "freq_hz": 1200.0,
            "validated": False,
            "error": str(exc),
        }
        checklist.append({
            "sync": "biquad_t",
            "item": "q29_5point_validation",
            "status": "FAIL",
            "detail": f"BIQUAD_T notch rejected by 5-point Q3.29 validator: {exc}",
        })

    # Aggregate overall status
    statuses = [c["status"] for c in checklist]
    if "FAIL" in statuses:
        overall = "FAIL"
    elif "WARN" in statuses:
        overall = "PASS_WITH_WARNINGS"
    else:
        overall = "PASS"

    return {
        "status": overall,
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S"),
        "kinematics": kinematics,
        "rotation_distance_mm": float(rotation_distance_mm),
        "sync_names": tuple(sync_names),
        "driver_names": tuple(driver_names),
        "hardware_check": hardware_check,
        "cogging_fit": _strip_non_json_luts(cogging_res) if cogging_res is not None else None,
        "dynamics_fit": dynamics_res,
        "burst_headroom": burst_res,
        "ring_and_shaper": ring_res,
        "biquad_t": biquad_res,
        "rail_friction_ff_n": round(rail_fric_n, 3),
        "checklist": checklist,
    }


def _strip_non_json_luts(cogging_res):
    """Return a JSON-serializable copy of ``fit_friction_and_cogging`` output."""
    out = {
        "signal": cogging_res["signal"],
        "rotation_distance_mm": cogging_res["rotation_distance_mm"],
        "harmonics_tested": list(cogging_res["harmonics_tested"]),
        "friction": cogging_res["friction"],
        "cogging": {
            "verdict": cogging_res["cogging"]["verdict"],
            "max_peak_cogging_ma": cogging_res["cogging"]["max_peak_cogging_ma"],
            "per_motor": cogging_res["cogging"]["per_motor"],
        },
    }
    return out


def _pick_motor_cogging_str(cogging_fit, sync_name, role):
    """Find the best matching motor cogging config string for ``(sync_name, role)``."""
    if not cogging_fit:
        return ""
    pm = cogging_fit["cogging"].get("per_motor", {})
    if not pm:
        return ""
    exact = f"{sync_name}:{role}"
    if exact in pm:
        return pm[exact].get("harmonics_config_str", "")
    # Fuzzy match by loop a/b & leader/follower
    belt = _infer_belt_axis(sync_name)
    for mid, info in sorted(pm.items()):
        if _infer_belt_axis(mid) == belt and role in mid.lower():
            return info.get("harmonics_config_str", "")
    for mid, info in sorted(pm.items()):
        if _infer_belt_axis(mid) == belt and info.get("harmonics_config_str"):
            return info["harmonics_config_str"]
    return ""


def render_calibrated_cfg(report):
    """Render a ready-to-paste ``awd_calibrated.cfg`` from a commissioning report."""
    lines = [
        "# ===========================================================================",
        "# Kalico Dual-Ouroboros AWD Calibrated Configuration (awd_calibrated.cfg)",
        f"# Generated: {report.get('timestamp', 'unknown')}  |  Status: {report.get('status', 'UNKNOWN')}",
        "#",
        "# Include via `[include awd_calibrated.cfg]` or paste sections into printer.cfg.",
        "# Instant rollback to safe stock baseline anytime: AWD_STAGE_0_BASELINE",
        "# ===========================================================================",
        "",
    ]

    bh = report["burst_headroom"]
    lines.append(
        f"# Burst-current headroom check: limit={bh['worst_limit_ma']:.0f} mA, "
        f"ff_max_torque_ma={bh['ff_max_torque_ma']:.1f} mA, "
        f"flux_offset={bh['flux_offset_ma']:.0f} mA -> "
        f"vector_peak={bh['vector_peak_ma']:.1f} mA <= {bh['burst_current_ma']:.0f} mA"
    )
    if bh.get("accel_coverage_mm_s2") is not None:
        lines.append(
            f"# Non-clipping inertial FF coverage: up to {bh['accel_coverage_mm_s2']:.0f} mm/s^2"
        )
    lines.append("")

    # 1. Validated BIQUAD_T torque notch per TMC4671 driver
    bq = report["biquad_t"]
    lines.append("# ---------------------------------------------------------------------------")
    lines.append("# 1. Validated Depth-Limited BIQUAD_T Torque Notch (5-Point Q3.29 Verified)")
    lines.append("# ---------------------------------------------------------------------------")
    if bq and bq.get("validated"):
        m = bq["metrics"]
        lines.append(
            f"# Q3.29 metrics @ {bq['fs_pwm_hz']:.0f} Hz: r_max={m['r_max']:.6f}, "
            f"P(1)={m['p1_counts']}, dc_err={m['dc_err']:.6f}, |1/A|_inf={m['pole_gain_inf']:.1f}"
        )
        for drv in report.get("driver_names", ()):
            lines.extend([
                f"[tmc4671 {drv}]",
                "biquad_strict_validation: True",
                "biquad_torque_filter: notch",
                f"biquad_torque_frequency: {bq['freq_hz']:.2f}",
                f"biquad_torque_slope: {bq['q']:.3f}",
                f"biquad_torque_depth_db: {bq['depth_db']:.2f}",
                "",
            ])
    else:
        lines.append(
            f"# BIQUAD_T notch validation failed ({bq.get('error', 'n/a')}); keeping safe 1200 Hz LPF"
        )
        for drv in report.get("driver_names", ()):
            lines.extend([
                f"[tmc4671 {drv}]",
                "biquad_strict_validation: True",
                "biquad_torque_filter: lpf",
                "biquad_torque_frequency: 1200",
                "",
            ])

    # 2. [tmc4671_sync <name>] host_table FF + rail friction + cogging LUT
    dyn = report["dynamics_fit"]
    ring = report["ring_and_shaper"]
    fx = ring["x"]["recommended_freq_hz"] if ring["x"] else 125.0
    fy = ring["y"]["recommended_freq_hz"] if ring["y"] else 100.0
    zx = ring["x"]["damping_ratio"] if ring["x"] else 0.05
    zy = ring["y"]["damping_ratio"] if ring["y"] else 0.05
    fric_n = float(report.get("rail_friction_ff_n", 0.0))
    cog_fit = report.get("cogging_fit")
    ff_allowed = not bh.get("refused", False)

    lines.append("# ---------------------------------------------------------------------------")
    lines.append("# 2. AWD Sync Host Feedforward Table, Rail Friction & Cogging Harmonic LUT")
    lines.append("# ---------------------------------------------------------------------------")
    for sname in report.get("sync_names", ("awd_a_loop", "awd_b_loop")):
        lead_cog = _pick_motor_cogging_str(cog_fit, sname, "leader") if ff_allowed else ""
        foll_cog = _pick_motor_cogging_str(cog_fit, sname, "follower") if ff_allowed else ""
        cog_enable = bool(lead_cog or foll_cog)
        lines.extend([
            f"[tmc4671_sync {sname}]",
            "ff_source: host_table" if ff_allowed else "ff_source: internal",
            f"ff_velocity_gain: {'1.0' if ff_allowed else '0.0'}",
            f"ff_table_rotor_ma_per_m_s2: {dyn['ff_table_rotor_ma_per_m_s2']:.3f}",
            f"ff_table_load_x_ma_per_m_s2: {dyn['ff_table_load_x_ma_per_m_s2']:.3f}",
            f"ff_table_load_y_ma_per_m_s2: {dyn['ff_table_load_y_ma_per_m_s2']:.3f}",
            f"ff_table_recoil_gain: {dyn['ff_table_recoil_gain']:.3f}",
            f"ff_table_belt_freq_x: {fx:.2f}",
            f"ff_table_belt_freq_y: {fy:.2f}",
            f"ff_table_damping_ratio_x: {zx:.4f}",
            f"ff_table_damping_ratio_y: {zy:.4f}",
            f"ff_max_torque_ma: {bh['ff_max_torque_ma']:.1f}",
            f"motor_burst_current_ma: {bh['burst_current_ma']:.1f}",
            f"rail_friction_ff_n: {fric_n:.3f}",
            f"cogging_lut_enable: {'True' if cog_enable else 'False'}",
        ])
        if lead_cog:
            lines.append(f"cogging_lut_harmonics: {lead_cog}")
        if foll_cog and foll_cog != lead_cog:
            lines.append(f"cogging_lut_follower_harmonics: {foll_cog}")
        lines.append("")

    # 3. [belt_frequency_map] (when 2D/3x3 grid was ingested)
    bmap = ring.get("belt_frequency_map")
    if bmap is not None:
        xs = bmap["x_points"]
        ys = bmap["y_points"]
        nx = len(xs)
        lines.append("# ---------------------------------------------------------------------------")
        lines.append("# 3. Measured 2D / 3x3 Belt Frequency Map")
        lines.append("# ---------------------------------------------------------------------------")
        lines.append("[belt_frequency_map]")
        lines.append("x_points: " + ", ".join(f"{v:.1f}" for v in xs))
        lines.append("y_points: " + ", ".join(f"{v:.1f}" for v in ys))
        for ax in ("x", "y"):
            vals = bmap[f"freq_{ax}"]
            rows_txt = [
                ", ".join(f"{vals[iy * nx + ix]:.2f}" for ix in range(nx))
                for iy in range(len(ys))
            ]
            lines.append(
                f"freq_{ax}: {rows_txt[0]}" + ("," if len(rows_txt) > 1 else "")
            )
            for idx_r, row_txt in enumerate(rows_txt[1:], 1):
                lines.append("        " + row_txt + ("," if idx_r < len(rows_txt) - 1 else ""))
        lines.append(f"residual_spread: {bmap.get('residual_spread', 0.03):.3f}")
        lines.append("")

    # 4. [input_shaper]
    rec_x = ring["x"]
    rec_y = ring["y"]
    shaper_x = rec_x["recommended_shaper"] if rec_x else "smooth_flatness_zvd"
    shaper_y = rec_y["recommended_shaper"] if rec_y else "smooth_flatness_zvd"
    lines.append("# ---------------------------------------------------------------------------")
    lines.append("# 4. Recommended Differential-Flatness Input Smoother")
    lines.append("# ---------------------------------------------------------------------------")
    if rec_x:
        lines.append(f"# X rationale: {rec_x['reason']}")
    if rec_y:
        lines.append(f"# Y rationale: {rec_y['reason']}")
    lines.extend([
        "[input_shaper]",
        f"shaper_type_x: {shaper_x}",
        f"smoother_freq_x: {fx:.2f}",
        f"damping_ratio_x: {zx:.4f}",
        f"shaper_type_y: {shaper_y}",
        f"smoother_freq_y: {fy:.2f}",
        f"damping_ratio_y: {zy:.4f}",
        "",
    ])

    return "\n".join(lines)


def write_calibrated_cfg(report, out_path):
    """Write ``awd_calibrated.cfg`` atomically and return the written path."""
    text = render_calibrated_cfg(report)
    parent = os.path.dirname(os.path.abspath(out_path))
    if parent and not os.path.exists(parent):
        os.makedirs(parent, exist_ok=True)
    tmp_path = f"{out_path}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp_path, out_path)
    return out_path


# ---------------------------------------------------------------------------
# Stage 4: Engineering Summary & Pass/Warn Checklist Formatter
# ---------------------------------------------------------------------------

def format_commission_report(report, out_cfg_path=None):
    """Render a clean multi-line engineering summary and pass/warn checklist."""
    lines = [
        "======================================================================",
        f"  Dual-Ouroboros AWD Commissioning Report  [{report.get('status', 'UNKNOWN')}]",
        "======================================================================",
    ]

    hw = report.get("hardware_check")
    if hw is not None:
        lines.append(f"[1] Hardware Check: {hw['status']} ({hw['sync_count']} sync loop(s))")
        for sname, sres in sorted(hw.get("per_sync", {}).items()):
            isr = sres.get("isr")
            isr_txt = (
                f"max_isr={isr['max_isr_us']:.1f}/{isr['budget_us']:.1f} us "
                f"({isr['utilization']*100:.1f}%), overruns={isr['overrun_count']}"
                if isr
                else "ISR stats unavailable"
            )
            lines.append(f"    - {sname} ({sres['sync_mode']}): {sres['status']} | {isr_txt}")
    else:
        lines.append("[1] Hardware Check: (offline / not run)")

    cog = report.get("cogging_fit")
    if cog is not None:
        fr = cog["friction"]
        lines.append(
            f"[2] Friction & Cogging: rail_friction_ff_n={fr['recommended_rail_friction_ff_n']:.3f} N | "
            f"LUT={cog['cogging']['verdict']} (peak={cog['cogging']['max_peak_cogging_ma']:.1f} mA)"
        )
        for ax in ("x", "y"):
            afx = fr[ax]
            if afx["coulomb_n"] is not None:
                lines.append(
                    f"    - Axis {ax.upper()}: Coulomb={afx['coulomb_n']:.3f} N, "
                    f"Viscous={afx['viscous_n_per_m_s']:.3f} N/(m/s), "
                    f"RMS={afx['fit_rms_ma']:.1f} mA (n={afx['sample_count']})"
                )
        for mid, mres in sorted(cog["cogging"]["per_motor"].items()):
            h_txt = mres["harmonics_config_str"] or "none above threshold"
            lines.append(
                f"    - Motor {mid}: {mres['verdict']} ({mres['revolutions_covered']:.1f} rev, "
                f"noise={mres['noise_floor_ma']:.2f} mA) -> {h_txt}"
            )
    else:
        lines.append("[2] Friction & Cogging: (not run)")

    dyn = report.get("dynamics_fit")
    bh = report.get("burst_headroom")
    if dyn is not None and bh is not None:
        lines.append(
            f"[3] Dynamics RLS & 3.5 A Headroom: "
            f"rotor={dyn['ff_table_rotor_ma_per_m_s2']:.2f}, "
            f"load_x={dyn['ff_table_load_x_ma_per_m_s2']:.2f}, "
            f"load_y={dyn['ff_table_load_y_ma_per_m_s2']:.2f} mA/(m/s^2), "
            f"recoil={dyn['ff_table_recoil_gain']:.2f}"
        )
        if dyn.get("r2") is not None:
            lines.append(
                f"    - RLS fit: R2={dyn['r2']:.4f}, RMS={dyn['fit_rms_ma']:.1f} mA "
                f"(updates={dyn['updates']}, accel_updates={dyn['accel_updates']}, "
                f"collinear_split={dyn['collinear_split']})"
            )
        cov = bh.get("accel_coverage_mm_s2")
        cov_txt = f", coverage={cov:.0f} mm/s^2" if cov is not None else ""
        lines.append(
            f"    - Burst Headroom [{bh['status']}]: ff_max_torque_ma={bh['ff_max_torque_ma']:.1f} mA, "
            f"vector_peak={bh['vector_peak_ma']:.1f}/{bh['burst_current_ma']:.0f} mA{cov_txt}"
        )

    ring = report.get("ring_and_shaper")
    if ring is not None:
        lines.append("[4] Belt Map & Shaper Recommendation:")
        for ax in ("x", "y"):
            rec = ring.get(ax)
            if rec is None:
                lines.append(f"    - Axis {ax.upper()}: no data")
            else:
                map_tag = " + [belt_frequency_map]" if rec["use_map"] else ""
                lines.append(
                    f"    - Axis {ax.upper()}: {rec['recommended_shaper']}{map_tag} "
                    f"@ {rec['recommended_freq_hz']:.2f} Hz, zeta={rec['damping_ratio']:.4f} "
                    f"(shift=+/-{rec['shift_pct']:.1f}%, 2nd_mode_share={rec['second_mode_share']:.2f})"
                )

    bq = report.get("biquad_t")
    if bq is not None:
        if bq.get("validated"):
            m = bq["metrics"]
            lines.append(
                f"[5] BIQUAD_T Notch [PASS]: {bq['freq_hz']:.1f} Hz Q={bq['q']:.2f} "
                f"depth={bq['depth_db']:.1f} dB "
                f"(r_max={m['r_max']:.5f}, P(1)={m['p1_counts']}, |1/A|_inf={m['pole_gain_inf']:.1f})"
            )
        else:
            lines.append(f"[5] BIQUAD_T Notch [FAIL]: {bq.get('error', 'validation failed')}")

    if out_cfg_path:
        lines.append(f"[6] Calibrated Config Written: {out_cfg_path}")

    lines.append("")
    lines.append("Checklist:")
    for entry in report.get("checklist", []):
        tag = f"[{entry['status']:4s}]"
        lines.append(f"  {tag} {entry['sync']}.{entry['item']}: {entry['detail']}")

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Klipper / Kalico Host Extra: [awd_commission]
# ---------------------------------------------------------------------------

class AwdCommission:
    """Guided Dual-Ouroboros AWD commissioning extra (`[awd_commission]`)."""

    def __init__(self, config):
        self.printer = config.get_printer()
        self.gcode = self.printer.lookup_object("gcode")

        raw_sync = config.get("sync_objects", "")
        self.sync_object_names = [
            s.strip() for s in str(raw_sync).split(",") if s.strip()
        ]
        self.output_dir = config.get("output_dir", "/tmp")
        self.output_cfg_name = config.get("output_cfg_name", "awd_calibrated.cfg")
        self.rotation_distance = config.getfloat(
            "rotation_distance", DEFAULT_ROTATION_DISTANCE_MM, above=0.0
        )
        self.kt_nm_per_a = config.getfloat(
            "kt_nm_per_a", DEFAULT_KT_NM_PER_A, above=0.0
        )
        self.run_current = config.getfloat("run_current", 2.5, above=0.0, maxval=5.0)
        self.burst_current_ma = config.getfloat(
            "motor_burst_current_ma",
            MOTOR_BURST_CURRENT_MA_MAX,
            minval=0.0,
            maxval=MOTOR_BURST_CURRENT_MA_MAX,
        )
        self.current_scale_ma_lsb = config.getfloat(
            "current_scale_ma_lsb", DEFAULT_CURRENT_SCALE_MA_LSB, above=0.0
        )
        self.motors_per_belt = config.getint(
            "motors_per_belt", DEFAULT_MOTORS_PER_BELT, minval=1, maxval=4
        )
        self.mass_x_kg = config.getfloat("mass_x_kg", DEFAULT_MASS_X_KG, above=0.0)
        self.mass_y_kg = config.getfloat("mass_y_kg", DEFAULT_MASS_Y_KG, above=0.0)
        self.rotor_inertia_kg_m2 = config.getfloat(
            "rotor_inertia_kg_m2", DEFAULT_ROTOR_INERTIA_KG_M2, minval=0.0
        )
        self.kinematics = config.get("kinematics", "corexy").strip().lower()
        self.notch_q = config.getfloat(
            "notch_q", DEFAULT_NOTCH_Q, minval=MIN_NOTCH_Q, maxval=MAX_NOTCH_Q
        )
        self.notch_depth_db = config.getfloat(
            "notch_depth_db",
            DEFAULT_NOTCH_DEPTH_DB,
            minval=MIN_NOTCH_DEPTH_DB,
            maxval=MAX_NOTCH_DEPTH_DB,
        )
        self.pwm_freq_hz = config.getfloat(
            "pwm_freq_hz", DEFAULT_PWM_FREQ_HZ, above=1000.0
        )
        self.sweep_speeds = (20.0, 60.0)
        self.sweep_margin_mm = config.getfloat("sweep_margin_mm", 35.0, minval=5.0)

        self._sync_objs = []
        self.last_check = None
        self.last_cogging = None
        self.last_fit = None
        self.last_cfg_path = None

        self.printer.register_event_handler("klippy:connect", self._handle_connect)
        self.gcode.register_command(
            "AWD_COMMISSION_CHECK",
            self.cmd_AWD_COMMISSION_CHECK,
            desc=self.cmd_AWD_COMMISSION_CHECK_help,
        )
        self.gcode.register_command(
            "AWD_COMMISSION_COGGING",
            self.cmd_AWD_COMMISSION_COGGING,
            desc=self.cmd_AWD_COMMISSION_COGGING_help,
        )
        self.gcode.register_command(
            "AWD_COMMISSION_FIT",
            self.cmd_AWD_COMMISSION_FIT,
            desc=self.cmd_AWD_COMMISSION_FIT_help,
        )
        self.gcode.register_command(
            "AWD_COMMISSION_REPORT",
            self.cmd_AWD_COMMISSION_REPORT,
            desc=self.cmd_AWD_COMMISSION_REPORT_help,
        )

    def _handle_connect(self):
        self._discover_sync_objects()

    def _discover_sync_objects(self):
        objs = []
        if self.sync_object_names:
            for full_name in self.sync_object_names:
                obj = self.printer.lookup_object(full_name, None)
                if obj is not None:
                    short = (
                        full_name.split(" ", 1)[1] if " " in full_name else full_name
                    )
                    objs.append((short, obj))
        elif hasattr(self.printer, "lookup_objects"):
            for full_name, obj in self.printer.lookup_objects("tmc4671_sync"):
                short = full_name.split(" ", 1)[1] if " " in full_name else full_name
                objs.append((short, obj))
        self._sync_objs = objs
        return objs

    def _collect_driver_limits(self):
        limits = []
        scale = self.current_scale_ma_lsb
        for _, sobj in self._sync_objs:
            s_scale = float(getattr(sobj, "equalizer_current_scale_ma_lsb", scale))
            for drv in (getattr(sobj, "leader", None), getattr(sobj, "follower", None)):
                if drv is None:
                    continue
                lim_lsb = None
                mcu_tmc = getattr(drv, "mcu_tmc", None)
                if mcu_tmc is not None and hasattr(mcu_tmc, "get_register"):
                    try:
                        lim_lsb = int(mcu_tmc.get_register("PID_TORQUE_FLUX_LIMITS")) & 0x7FFF
                    except Exception:
                        lim_lsb = None
                if lim_lsb is None:
                    cfg_lim = _configured_reg_value(drv, "PID_TORQUE_FLUX_LIMITS")
                    if cfg_lim is not None:
                        lim_lsb = int(cfg_lim) & 0x7FFF
                if lim_lsb is not None:
                    limits.append((lim_lsb, s_scale))
        return limits if limits else None

    def _run_slow_cogging_sweep(self, gcmd, iq_logger, speeds, travel_mm=None):
        """Execute safe slow constant-velocity bidirectional sweeps on X and Y
        while ``[tmc4671_iq_logger]`` captures motor-side ``I_q``."""
        toolhead = self.printer.lookup_object("toolhead", None)
        if toolhead is None:
            raise gcmd.error("AWD_COMMISSION_COGGING SWEEP=1 requires a toolhead object")
        reactor = self.printer.get_reactor()
        status = toolhead.get_status(reactor.monotonic())
        x_lo = float(status["axis_minimum"][0]) + self.sweep_margin_mm
        x_hi = float(status["axis_maximum"][0]) - self.sweep_margin_mm
        y_lo = float(status["axis_minimum"][1]) + self.sweep_margin_mm
        y_hi = float(status["axis_maximum"][1]) - self.sweep_margin_mm
        if travel_mm is not None:
            xc = 0.5 * (x_lo + x_hi)
            yc = 0.5 * (y_lo + y_hi)
            half = 0.5 * float(travel_mm)
            x_lo, x_hi = max(x_lo, xc - half), min(x_hi, xc + half)
            y_lo, y_hi = max(y_lo, yc - half), min(y_hi, yc + half)
        if (x_hi - x_lo) < self.rotation_distance or (y_hi - y_lo) < self.rotation_distance:
            raise gcmd.error("Insufficient bed travel for >= 1 revolution cogging sweep")

        pos = list(toolhead.get_position())
        xc = 0.5 * (x_lo + x_hi)
        yc = 0.5 * (y_lo + y_hi)
        iq_logger.start(rate_hz=max(200.0, getattr(iq_logger, "sample_rate_hz", 50.0)), clear=True)
        try:
            for spd in speeds:
                # X sweep
                toolhead.move([x_lo, yc, pos[2], pos[3]], max(spd, 60.0))
                toolhead.dwell(0.10)
                toolhead.move([x_hi, yc, pos[2], pos[3]], spd)
                toolhead.dwell(0.10)
                toolhead.move([x_lo, yc, pos[2], pos[3]], spd)
                toolhead.dwell(0.10)
                # Y sweep
                toolhead.move([xc, y_lo, pos[2], pos[3]], max(spd, 60.0))
                toolhead.dwell(0.10)
                toolhead.move([xc, y_hi, pos[2], pos[3]], spd)
                toolhead.dwell(0.10)
                toolhead.move([xc, y_lo, pos[2], pos[3]], spd)
                toolhead.dwell(0.10)
            toolhead.wait_moves()
        finally:
            iq_logger.stop(save=False)
        return list(iq_logger._buffer)

    # -- G-code Commands -----------------------------------------------------

    cmd_AWD_COMMISSION_CHECK_help = (
        "Verify [tmc4671_sync] objects, TMC4671 chip identity, encoder/mode "
        "readiness, burst-current headroom, and ISR duration budget"
    )

    def cmd_AWD_COMMISSION_CHECK(self, gcmd):
        chip_check = bool(gcmd.get_int("CHIP_CHECK", 1, minval=0, maxval=1))
        self._discover_sync_objects()
        res = run_hardware_checks(self._sync_objs, chip_check=chip_check)
        self.last_check = res
        lines = [f"AWD_COMMISSION_CHECK: {res['status']} ({res['sync_count']} sync loop(s))"]
        for item in res["checklist"]:
            lines.append(
                f"  [{item['status']:4s}] {item['sync']}.{item['item']}: {item['detail']}"
            )
        gcmd.respond_info("\n".join(lines))
        return res

    cmd_AWD_COMMISSION_COGGING_help = (
        "Run or consume slow constant-velocity tmc4671_iq_logger sweeps to fit "
        "Coulomb + viscous friction and CoggingHarmonicLUT harmonics (2f,4f,50f,100f,200f)"
    )

    def cmd_AWD_COMMISSION_COGGING(self, gcmd):
        iq_mod = _load_sibling_extra("tmc4671_iq_logger")
        csv_path = gcmd.get("CSV", None)
        do_sweep = bool(gcmd.get_int("SWEEP", 0, minval=0, maxval=1))
        travel_mm = gcmd.get_float("TRAVEL", None, above=0.0)
        samples = None

        if csv_path:
            try:
                samples = iq_mod.read_samples_csv(csv_path)
            except Exception as exc:
                raise gcmd.error(f"Failed to read IQ CSV '{csv_path}': {exc}")
        else:
            iq_logger = self.printer.lookup_object("tmc4671_iq_logger", None)
            if iq_logger is None:
                raise gcmd.error(
                    "AWD_COMMISSION_COGGING requires [tmc4671_iq_logger] or CSV=<path>"
                )
            if do_sweep:
                samples = self._run_slow_cogging_sweep(
                    gcmd, iq_logger, self.sweep_speeds, travel_mm=travel_mm
                )
            else:
                samples = list(getattr(iq_logger, "_buffer", ()))
                if not samples:
                    raise gcmd.error(
                        "tmc4671_iq_logger buffer is empty; run a sweep (SWEEP=1) or pass CSV=<path>"
                    )

        res = fit_friction_and_cogging(
            samples,
            rotation_distance_mm=self.rotation_distance,
            kt_nm_per_a=self.kt_nm_per_a,
            motors_per_belt=self.motors_per_belt,
            kinematics=self.kinematics,
            harmonics=COMMISSION_COGGING_HARMONICS,
        )
        self.last_cogging = res
        fr = res["friction"]
        cog = res["cogging"]
        lines = [
            f"AWD_COMMISSION_COGGING: LUT={cog['verdict']}, "
            f"rail_friction_ff_n={fr['recommended_rail_friction_ff_n']:.3f} N, "
            f"peak_cogging={cog['max_peak_cogging_ma']:.1f} mA"
        ]
        for ax in ("x", "y"):
            afx = fr[ax]
            if afx["coulomb_n"] is not None:
                lines.append(
                    f"  Axis {ax.upper()}: Coulomb={afx['coulomb_n']:.3f} N, "
                    f"Viscous={afx['viscous_n_per_m_s']:.3f} N/(m/s) (n={afx['sample_count']})"
                )
        for mid, mres in sorted(cog["per_motor"].items()):
            lines.append(
                f"  Motor {mid} [{mres['verdict']}]: {mres['harmonics_config_str'] or 'none'}"
            )
        gcmd.respond_info("\n".join(lines))
        return res

    cmd_AWD_COMMISSION_FIT_help = (
        "Run RLS dynamics fit, ingest 3x3 belt calibration & second_mode_share, "
        "synthesize Q3.29 BIQUAD_T notch, and write awd_calibrated.cfg"
    )

    def cmd_AWD_COMMISSION_FIT(self, gcmd):
        iq_mod = _load_sibling_extra("tmc4671_iq_logger")
        self._discover_sync_objects()

        iq_csv = gcmd.get("IQ_CSV", None)
        cog_csv = gcmd.get("COGGING_CSV", None)
        ring_json = gcmd.get("RING_JSON", None)
        res_x_raw = gcmd.get("RESONANCES_X", None)
        res_y_raw = gcmd.get("RESONANCES_Y", None)
        out_cfg = gcmd.get(
            "OUT_CFG", os.path.join(self.output_dir, self.output_cfg_name)
        )
        notch_freq = gcmd.get_float("NOTCH_FREQ", None, above=0.0)
        notch_q = gcmd.get_float("NOTCH_Q", self.notch_q, minval=MIN_NOTCH_Q, maxval=MAX_NOTCH_Q)
        notch_depth = gcmd.get_float(
            "NOTCH_DEPTH_DB",
            self.notch_depth_db,
            minval=MIN_NOTCH_DEPTH_DB,
            maxval=MAX_NOTCH_DEPTH_DB,
        )
        target_accel = gcmd.get_float("TARGET_ACCEL", 20000.0, above=0.0)

        iq_samples = None
        if iq_csv:
            iq_samples = iq_mod.read_samples_csv(iq_csv)
        else:
            iq_logger = self.printer.lookup_object("tmc4671_iq_logger", None)
            if iq_logger is not None and getattr(iq_logger, "_buffer", None):
                iq_samples = list(iq_logger._buffer)

        cog_samples = iq_mod.read_samples_csv(cog_csv) if cog_csv else None

        ring_payload = None
        if ring_json:
            with open(ring_json, "r", encoding="utf-8") as fh:
                ring_payload = json.load(fh)
        else:
            # Auto-ingest live [belt_ring_test] or [belt_frequency_map] if present
            brt = self.printer.lookup_object("belt_ring_test", None)
            if brt is not None and getattr(brt, "last_calibration", None):
                ring_payload = brt.last_calibration
            else:
                bmap = self.printer.lookup_object("belt_frequency_map", None)
                if bmap is not None and hasattr(bmap, "xs") and hasattr(bmap, "freqs"):
                    ring_payload = {
                        "x_points": list(bmap.xs),
                        "y_points": list(bmap.ys),
                        "freq_x": list(bmap.freqs["x"]),
                        "freq_y": list(bmap.freqs["y"]),
                    }

        res_x_paths = [p.strip() for p in res_x_raw.split(",") if p.strip()] if res_x_raw else None
        res_y_paths = [p.strip() for p in res_y_raw.split(",") if p.strip()] if res_y_raw else None

        sync_names = tuple(name for name, _ in self._sync_objs) or ("awd_a_loop", "awd_b_loop")
        driver_names = []
        for _, sobj in self._sync_objs:
            for attr in ("leader_name", "follower_name"):
                dn = getattr(sobj, attr, None)
                if dn and dn not in driver_names:
                    driver_names.append(dn)
        if not driver_names:
            driver_names = ["stepper_x", "stepper_x1", "stepper_y", "stepper_y1"]

        report = run_commissioning_fit(
            iq_samples=iq_samples,
            cogging_samples=cog_samples,
            ring_payload=ring_payload,
            resonances_x_paths=res_x_paths,
            resonances_y_paths=res_y_paths,
            hardware_check=self.last_check,
            rotation_distance_mm=self.rotation_distance,
            kt_nm_per_a=self.kt_nm_per_a,
            run_current_a=self.run_current,
            burst_current_ma=self.burst_current_ma,
            current_scale_ma_lsb=self.current_scale_ma_lsb,
            motors_per_belt=self.motors_per_belt,
            mass_x_kg=self.mass_x_kg,
            mass_y_kg=self.mass_y_kg,
            rotor_inertia_kg_m2=self.rotor_inertia_kg_m2,
            kinematics=self.kinematics,
            driver_limits=self._collect_driver_limits(),
            notch_freq_hz=notch_freq,
            notch_q=notch_q,
            notch_depth_db=notch_depth,
            fs_pwm_hz=self.pwm_freq_hz,
            target_accel_mm_s2=target_accel,
            sync_names=sync_names,
            driver_names=tuple(driver_names),
            prior_cogging_fit=self.last_cogging if cog_samples is None else None,
        )

        written = write_calibrated_cfg(report, out_cfg)
        self.last_fit = report
        self.last_cfg_path = written
        gcmd.respond_info(format_commission_report(report, out_cfg_path=written))
        return report

    cmd_AWD_COMMISSION_REPORT_help = (
        "Print a concise Dual-Ouroboros AWD commissioning summary and pass/warn checklist"
    )

    def cmd_AWD_COMMISSION_REPORT(self, gcmd):
        if self.last_fit is not None:
            gcmd.respond_info(
                format_commission_report(self.last_fit, out_cfg_path=self.last_cfg_path)
            )
            return self.last_fit
        lines = [
            "AWD_COMMISSION_REPORT: INCOMPLETE (run AWD_COMMISSION_CHECK -> "
            "AWD_COMMISSION_COGGING -> AWD_COMMISSION_FIT)"
        ]
        if self.last_check is not None:
            lines.append(f"  Check status: {self.last_check['status']}")
        if self.last_cogging is not None:
            lines.append(
                f"  Cogging status: {self.last_cogging['cogging']['verdict']} "
                f"(rail_friction_ff_n={self.last_cogging['friction']['recommended_rail_friction_ff_n']:.3f} N)"
            )
        gcmd.respond_info("\n".join(lines))
        return None

    def get_status(self, eventtime=None):
        return {
            "check_status": self.last_check["status"] if self.last_check else None,
            "cogging_verdict": (
                self.last_cogging["cogging"]["verdict"] if self.last_cogging else None
            ),
            "fit_status": self.last_fit["status"] if self.last_fit else None,
            "last_cfg_path": self.last_cfg_path,
        }


def load_config(config):
    return AwdCommission(config)
