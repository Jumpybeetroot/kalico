#!/usr/bin/env python3
"""Coupled AWD CoreXY Physics + Real Compiled-C Firmware-in-the-Loop Simulator.

A comprehensive pre-hardware verification lab for Kalico AWD closed-loop FOC
motion control. Compiles and executes the REAL C code from:
  - ``klippy/chelper/integrate.c`` (``smooth_mzv``, ``smooth_flatness``, ``smooth_flatness_zvd``)
  - ``src/tmc4671_sync.c`` (STM32H7 ``TIM6_DAC_IRQHandler``, equalizer, LPF, freeze, ZOH, 0x67/0x65 FF)
and couples them to a 25 kHz PWM physical plant with:
  - True Q3.29 quantized TMC4671 ``BIQUAD_T`` filter (1200 Hz LPF vs. validated -12 dB notch)
  - True 48 V DQ bus voltage saturation (back-EMF + IR + omega_e*L*i_q cross-coupling)
  - 1-axis Loop A/B bed-center & +/-12.3% corner benchmarks
  - 4-motor, 2-axis AWD CoreXY kinematics (asymmetric X/Y gantry mass: 90 deg square corner & 20 mm circle)
  - 5 mandatory C-ISR fault-injection & safety verification tests (belt snap E-stop, mode drop,
    SPI contention + pause burst, 32-bit signed/unsigned wraparound, 1x/rev runout immunity)
  - ``--recommend`` interactive ``printer.cfg`` tuning advisor

Usage:
    python3 scripts/sim_awd_corexy.py                 # Run all suites
    python3 scripts/sim_awd_corexy.py --faults        # Run safety & fault-injection suite only
    python3 scripts/sim_awd_corexy.py --2d --pulley 24
    python3 scripts/sim_awd_corexy.py --recommend --pulley 24 --freq-x 128 --freq-y 98
"""

import argparse
import ctypes
import importlib
import math
import pathlib
import subprocess
import sys
import tempfile
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


# The AWD target motor (AGENTS.md section 1): Isik's Tech Ouroboros encoder stepper.
DEFAULT_MOTOR_ID = "components/motors/isik-tech-ouroboros-encstp"


def load_printdb_hardware_specs(
    motor_id: str = DEFAULT_MOTOR_ID,
    belt_id: str = "components/belts/gates-2gt-9mm-ll",
):
    """Load motor, belt, and physics constants from PrintDB (with offline fallback)."""
    fallback = {
        "source": "builtin-fallback",
        "motor_id": motor_id,
        "motor_name": "Isik's Tech Ouroboros Stepper (ENCSTP 1000 PPR)",
        "phase_resistance_ohm": 1.2,
        "phase_inductance_h": 1.6e-3,
        "n_pole_pairs": 50.0,
        "kt_nm_per_a": 0.22,
        "rotor_inertia_kg_m2": 8.2e-6,
        "rated_current_a": 2.5,
        "belt_id": belt_id,
        "belt_pitch_mm": 2.0,
        "belt_stiffness_n": 25500.0,
        "default_damping_ratio": 0.1,
    }
    try:
        import printdb
        db = printdb.open()
        motor = db.get(motor_id)
        msi = motor.to_si()
        mspecs = motor.data.get("specs", {})
        belt = db.get(belt_id)
        bspecs = belt.data.get("specs", {})
        ref = db.get("references/dynamics/input-shaping-zv-mzv-ei")
        rconsts = ref.data.get("constants", {})
        npp = float(round(90.0 / float(mspecs["step_angle_deg"])))
        kt = float(msi["holding_torque_nm"]) / float(msi["rated_current_a"])
        return {
            "source": "printdb",
            "motor_id": motor.id,
            "motor_name": motor.name,
            "phase_resistance_ohm": float(msi["phase_resistance_ohm"]),
            "phase_inductance_h": float(msi["phase_inductance_h"]),
            "n_pole_pairs": npp,
            "kt_nm_per_a": kt,
            "rotor_inertia_kg_m2": float(msi["rotor_inertia_kg_m2"]),
            "rated_current_a": float(msi["rated_current_a"]),
            "belt_id": belt.id,
            "belt_pitch_mm": float(bspecs.get("pitch_mm", 2.0)),
            "belt_stiffness_n": float(bspecs.get("tensile_stiffness_n_per_strain", 25500.0)),
            "default_damping_ratio": float(rconsts.get("default_damping_ratio", 0.1)),
        }
    except Exception:
        return fallback


def _load_kalico_modules():
    """Import shaper_defs, tmc4671_biquad, and tmc4671_sync without full Klipper."""
    extras_dir = str(REPO_ROOT / "klippy" / "extras")
    if "extras" not in sys.modules:
        extras_pkg = types.ModuleType("extras")
        extras_pkg.__path__ = [extras_dir]
        sys.modules["extras"] = extras_pkg
    sd = importlib.import_module("extras.shaper_defs")
    bq = importlib.import_module("extras.tmc4671_biquad")
    ts = importlib.import_module("extras.tmc4671_sync")
    return sd, bq, ts


def _compile_sim_library(tmp_dir: pathlib.Path) -> ctypes.CDLL:
    """Compile real integrate.c + real tmc4671_sync.c + 1D/2D 25 kHz plant + fault harness."""
    chelper_dir = REPO_ROOT / "klippy" / "chelper"
    sync_c = REPO_ROOT / "src" / "tmc4671_sync.c"
    (tmp_dir / "tmc4671_sync_sim.c").write_text(sync_c.read_text())

    (tmp_dir / "board").mkdir()
    (tmp_dir / "stm32").mkdir()
    (tmp_dir / "generic").mkdir()

    (tmp_dir / "autoconf.h").write_text(
        "#define CONFIG_MACH_STM32H7 1\n"
        "#define CONFIG_CLOCK_FREQ 480000000u\n"
    )
    (tmp_dir / "basecmd.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "void *oid_alloc(uint8_t oid, void *type, uint16_t size);\n"
        "void *oid_lookup(uint8_t oid, void *type);\n"
    )
    (tmp_dir / "command.h").write_text(
        "#pragma once\n"
        "#define DECL_COMMAND(fn, msg)\n"
        "#define DECL_SHUTDOWN(fn)\n"
        "static inline void sendf(const char *fmt, ...) { (void)fmt; }\n"
    )
    (tmp_dir / "sched.h").write_text(
        "#pragma once\n"
        "extern int sim_shutdown_triggered;\n"
        "extern int sim_shutdown_step;\n"
        "extern int sim_current_step;\n"
        "static inline void try_shutdown(const char *msg) {\n"
        "    (void)msg;\n"
        "    if (!sim_shutdown_triggered) sim_shutdown_step = sim_current_step;\n"
        "    sim_shutdown_triggered = 1;\n"
        "}\n"
    )
    (tmp_dir / "spicmds.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "struct spidev_s { int id; };\n"
        "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
        "void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *data);\n"
        "void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *data);\n"
    )
    (tmp_dir / "board" / "misc.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "static inline uint32_t timer_read_time(void) { return 0; }\n"
    )
    (tmp_dir / "byteorder.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "static inline uint32_t bswap32(uint32_t x) {\n"
        "  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) |\n"
        "         ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);\n"
        "}\n"
        "#define be32_to_cpu(x) bswap32(x)\n"
        "#define cpu_to_be32(x) bswap32(x)\n"
    )
    (tmp_dir / "stm32" / "internal.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;\n"
        "typedef struct { volatile uint32_t CR1, DIER, SR, EGR, CNT, PSC, ARR; } TIM_TypeDef;\n"
        "#define RCC_APB1LENR_TIM6EN 1u\n"
        "#define TIM_SR_UIF 1u\n#define TIM_CR1_CEN 1u\n"
        "#define TIM_EGR_UG 1u\n#define TIM_DIER_UIE 1u\n#define TIM6_DAC_IRQn 54\n"
        "extern RCC_TypeDef mock_rcc; extern TIM_TypeDef mock_tim6;\n"
        "#define RCC (&mock_rcc)\n#define TIM6 (&mock_tim6)\n"
        "static inline uint32_t get_pclock_frequency(uint32_t p) { (void)p; return 120000000u; }\n"
    )
    (tmp_dir / "generic" / "armcm_boot.h").write_text(
        "#pragma once\n"
        "static inline void armcm_enable_irq(void (*fn)(void), int irq, int prio) "
        "{ (void)fn; (void)irq; (void)prio; }\n"
    )

    sim_c = tmp_dir / "sim_engine.c"
    sim_c.write_text(r"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "integrate.h"
#include "trapq.h"
#include "spicmds.h"
#include "sched.h"

volatile uint8_t kalico_spi_active = 0;
int sim_shutdown_triggered = 0;
int sim_shutdown_step = -1;
int sim_current_step = 0;

// 4 SPI devices: 1=A1 (Loop A Leader), 2=A2 (Loop A Follower),
//                3=B1 (Loop B Leader), 4=B2 (Loop B Follower)
static struct spidev_s spi_devs[4] = { {1}, {2}, {3}, {4} };
static void *oid_slots[16];

void *oid_alloc(uint8_t oid, void *t, uint16_t sz) {
    (void)t;
    free(oid_slots[oid]);
    oid_slots[oid] = calloc(1, sz);
    return oid_slots[oid];
}
void *oid_lookup(uint8_t oid, void *t) { (void)t; return oid_slots[oid]; }
struct spidev_s *spidev_oid_lookup(uint8_t oid) {
    if (oid >= 1 && oid <= 4) return &spi_devs[oid - 1];
    return &spi_devs[0];
}

// Virtual TMC4671 registers for 4 motors (0=A1, 1=A2, 2=B1, 3=B2)
typedef struct {
    int32_t pos_target;     // 0x68 (counts, 65536/rev)
    int32_t pos_actual;     // 0x6B (counts)
    int32_t vel_offset;     // 0x67 (mechanical RPM)
    int16_t torque_target;  // 0x64 upper 16 bits (LSB)
    int16_t torque_offset;  // 0x65 upper 16 bits (LSB)
    uint8_t mode_motion;    // 0x63
    double x1, x2, y1, y2;  // Quantized Q3.29 BIQUAD_T Direct Form I state
    int32_t max_abs_vel_ff;
    int16_t max_abs_trq_ff;
} VirtualTMC;

static VirtualTMC vtmc[4];

static uint32_t to_be32(uint32_t x) {
    return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8)
           | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);
}

void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {
    VirtualTMC *m = &vtmc[(spi->id >= 1 && spi->id <= 4) ? (spi->id - 1) : 0];
    uint32_t v = 0;
    if (d[0] == 0x68) v = (uint32_t)m->pos_target;
    else if (d[0] == 0x6B) v = (uint32_t)m->pos_actual;
    else if (d[0] == 0x63) v = (uint32_t)m->mode_motion;
    else if (d[0] == 0x64) v = ((uint32_t)(uint16_t)m->torque_target) << 16;
    uint32_t be = to_be32(v);
    memcpy(&d[1], &be, 4);
}

void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {
    (void)rx; (void)len;
    VirtualTMC *m = &vtmc[(spi->id >= 1 && spi->id <= 4) ? (spi->id - 1) : 0];
    uint32_t raw;
    memcpy(&raw, &d[1], 4);
    uint32_t v = to_be32(raw);
    if (d[0] == 0xE8) {
        m->pos_target = (int32_t)v;
    } else if (d[0] == 0xE7) {
        m->vel_offset = (int32_t)v;
        int32_t av = m->vel_offset < 0 ? -m->vel_offset : m->vel_offset;
        if (av > m->max_abs_vel_ff) m->max_abs_vel_ff = av;
    } else if (d[0] == 0xE5) {
        m->torque_offset = (int16_t)(v >> 16);
        int16_t at = m->torque_offset < 0 ? (int16_t)(-m->torque_offset) : m->torque_offset;
        if (at > m->max_abs_trq_ff) m->max_abs_trq_ff = at;
    } else if (d[0] == 0xE4) {
        m->torque_target = (int16_t)(v >> 16);
    }
}

#include "stm32/internal.h"
RCC_TypeDef mock_rcc;
TIM_TypeDef mock_tim6;
#include "tmc4671_sync_sim.c"

// ---- Shared Helpers ----

static double eval_smoothed_axis(const struct smoother *sm, const struct move *moves,
                                 int n_moves, int axis, double t_query) {
    double t0 = t_query + sm->t_offs;
    double t_start = t0 - sm->hst;
    double t_end = t0 + sm->hst;
    double acc = 0.0;
    for (int i = 0; i < n_moves; i++) {
        double ms = moves[i].print_time;
        double me = ms + moves[i].move_t;
        double lo = t_start > ms ? t_start : ms;
        double hi = t_end < me ? t_end : me;
        if (hi <= lo) continue;
        smoother_antiderivatives a1 = calc_antiderivatives(sm, t0 - hi);
        smoother_antiderivatives a2 = calc_antiderivatives(sm, t0 - lo);
        smoother_antiderivatives diff = diff_antiderivatives(&a1, &a2);
        double base = (axis == 'x') ? moves[i].start_pos.x : moves[i].start_pos.y;
        acc += integrate_move(&moves[i], axis, base, t0 - ms, &diff);
    }
    return acc;
}

static double run_biquad_q29(VirtualTMC *m, double x,
                             int32_t a1, int32_t a2, int32_t b0, int32_t b1, int32_t b2) {
    const double invS = 1.0 / 536870912.0; // 2^-29
    double y = ((double)b0 * x + (double)b1 * m->x1 + (double)b2 * m->x2
                + (double)a1 * m->y1 + (double)a2 * m->y2) * invS;
    m->x2 = m->x1; m->x1 = x;
    m->y2 = m->y1; m->y1 = y;
    return y;
}

// Compute 48 V DQ bus-limited current target from PrintDB motor specs
static double apply_48v_dq_bus_limit(double i_cmd_a, double omega_mech_rad_s,
                                     double v_bus_eff, double R, double L,
                                     double npp, double kt, double *out_vdq) {
    const double psi_f = kt / npp;
    double we = npp * omega_mech_rad_s;
    double bemf = we * psi_f;
    double vq = R * i_cmd_a + bemf;
    double vd = -we * L * i_cmd_a;
    double vdq = hypot(vd, vq);
    if (out_vdq) *out_vdq = vdq;
    if (vdq <= v_bus_eff)
        return i_cmd_a;
    // Quadratic clamp on i_q along v_d^2 + v_q^2 = v_bus_eff^2:
    // (R^2 + (we*L)^2)*i^2 + 2*R*bemf*i + (bemf^2 - v_bus_eff^2) = 0
    double A = R * R + (we * L) * (we * L);
    double B = 2.0 * R * bemf;
    double C = bemf * bemf - v_bus_eff * v_bus_eff;
    double disc = B * B - 4.0 * A * C;
    if (disc <= 0.0) return 0.0;
    double sq = sqrt(disc);
    double i_pos = (-B + sq) / (2.0 * A);
    double i_neg = (-B - sq) / (2.0 * A);
    if (i_cmd_a > i_pos) return i_pos;
    if (i_cmd_a < i_neg) return i_neg;
    return i_cmd_a;
}

// ---- Suite 1: 1-Axis Coupled Loop + 48V DQ + Real C ISR ----

typedef struct {
    double peak_fight_ma;
    double rms_fight_ma;
    double dc_fight_end_ma;
    double peak_follow_err_um;
    double corner_rounding_um;
    double post_corner_ring_um;
    double final_trim_um;
    double peak_vdq_v;
    int eq_frozen_count;
    int shutdown_triggered;
    int shutdown_step;
    int overrun_count;
    int paused_count;
    int32_t post_fault_vel_ff_l;
    int32_t post_fault_vel_ff_f;
    int16_t post_fault_trq_ff_l;
    int16_t post_fault_trq_ff_f;
    int16_t max_abs_trq_ff;
} SimResult1D;

void run_sim_1d(
    int sm_n, const double *sm_a, double sm_t,
    int enable_sync,
    uint32_t eq_gain_q16, uint16_t eq_deadband, int32_t max_trim,
    uint16_t eq_lpf_alpha_q16, uint32_t eq_freeze_vel, uint32_t eq_freeze_accel,
    uint8_t eq_zoh_lead,
    uint32_t ff_vel_gain_q16, uint32_t ff_accel_gain_q16,
    uint16_t ff_accel_lpf_alpha_q16, int32_t ff_max_vel, uint16_t ff_max_torque_lsb,
    int32_t bq_a1, int32_t bq_a2, int32_t bq_b0, int32_t bq_b1, int32_t bq_b2,
    double rot_dist_mm, double speed_mm_s, double accel_mm_s2,
    double plant_freq_hz, double plant_zeta,
    double static_offset_mm, double runout_amp_mm,
    // Fault injection modes:
    //   0 = none
    //   1 = follower belt snap / stall at t = 0.40 s
    //   2 = leader mode drop (3 -> 0) at t = 0.40 s
    //   3 = 5% SPI bus contention + 2 ms multiplexed pause burst at t = 0.354 s
    //   4 = 32-bit signed/unsigned wraparound crossing (start_pos_cnt = 0x7FFFFFF0, pos_offset = -500)
    //   5 = pulley slip / belt jump (1.2 mm offset jump at t=0.40s -> <10mm follow err, trips torque-divergence guard!)
    int fault_mode,
    uint16_t div_thresh_lsb, uint16_t div_ticks,
    double motor_r_ohm, double motor_l_h, double motor_npp, double motor_kt, double motor_j,
    SimResult1D *out)
{
    memset(out, 0, sizeof(*out));
    memset(vtmc, 0, sizeof(vtmc));
    sim_shutdown_triggered = 0;
    sim_shutdown_step = -1;
    kalico_spi_active = 0;

    struct smoother sm;
    if (init_smoother(sm_n, sm_a, sm_t, &sm) != 0) {
        out->shutdown_triggered = -1;
        return;
    }

    struct move moves[8];
    memset(moves, 0, sizeof(moves));
    double a = accel_mm_s2, v = speed_mm_s, t_acc = v / a;
    double x = 0.0, t = 0.35;
    moves[0].print_time = -0.10; moves[0].move_t = 0.45; moves[0].start_pos.x = 0.0; moves[0].axes_r.x = 1.0;
    moves[1].print_time = t; moves[1].move_t = t_acc; moves[1].start_pos.x = x; moves[1].start_v = 0.0; moves[1].half_accel = 0.5 * a; moves[1].axes_r.x = 1.0;
    x += 0.5 * a * t_acc * t_acc; t += t_acc;
    moves[2].print_time = t; moves[2].move_t = 0.15; moves[2].start_pos.x = x; moves[2].start_v = v; moves[2].axes_r.x = 1.0;
    x += v * 0.15; t += 0.15;
    moves[3].print_time = t; moves[3].move_t = t_acc; moves[3].start_pos.x = x; moves[3].start_v = v; moves[3].half_accel = -0.5 * a; moves[3].axes_r.x = 1.0;
    x += v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
    double corner_peak_t = t, corner_peak_x = x;
    moves[4].print_time = t; moves[4].move_t = t_acc; moves[4].start_pos.x = x; moves[4].start_v = 0.0; moves[4].half_accel = -0.5 * a; moves[4].axes_r.x = 1.0;
    x -= 0.5 * a * t_acc * t_acc; t += t_acc;
    moves[5].print_time = t; moves[5].move_t = 0.08; moves[5].start_pos.x = x; moves[5].start_v = -v; moves[5].axes_r.x = 1.0;
    x -= v * 0.08; t += 0.08;
    moves[6].print_time = t; moves[6].move_t = t_acc; moves[6].start_pos.x = x; moves[6].start_v = -v; moves[6].half_accel = 0.5 * a; moves[6].axes_r.x = 1.0;
    x -= v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
    double settle_start_t = t;
    moves[7].print_time = t; moves[7].move_t = 0.45; moves[7].start_pos.x = x; moves[7].axes_r.x = 1.0;

    const double r_p = (rot_dist_mm * 1e-3) / (2.0 * M_PI);
    const double counts_per_mm = 65536.0 / rot_dist_mm;
    const double ma_per_lsb = 1.272;
    const double kt = motor_kt;
    const double j_motor = motor_j;
    const double m_head = 0.50;
    const double omega_b = 2.0 * M_PI * plant_freq_hz;
    const double k_half = 0.5 * m_head * omega_b * omega_b;
    const double c_half = 0.5 * (2.0 * plant_zeta * omega_b * m_head);
    const double v_bus_eff = 48.0 * (31440.0 / 32768.0); // 46.055 V Ouroboros PIDOUT_UQ_UD_LIMITS

    const double kp_pos_rpm_per_cnt = 2.0 * M_PI * 25.0 * (60.0 / 65536.0);
    const double kp_vel_lsb_per_rpm = 16.0;
    const double i_max_lsb = 2750.0; // 3.5 A burst
    const double dt = 1.0 / 25000.0;
    const double i_alpha = 1.0 - exp(-2.0 * M_PI * 1300.0 * dt);

    double xL = 0.0, vL = 0.0, iL_lsb = 0.0;
    double xF = 0.0, vF = 0.0, iF_lsb = 0.0;
    double xH = 0.5 * (static_offset_mm * 1e-3), vH = 0.0;
    const double static_off_m = static_offset_mm * 1e-3;
    const double runout_m = runout_amp_mm * 1e-3;

    uint32_t base_cnt_u = (fault_mode == 4) ? 0x7FFFFFF0u : 0u;
    int32_t latched_pos_off = (fault_mode == 4) ? -500 : 0;

    vtmc[0].mode_motion = 3;
    vtmc[1].mode_motion = 3;
    vtmc[0].pos_target = (int32_t)base_cnt_u;
    vtmc[1].pos_target = (int32_t)(base_cnt_u + (uint32_t)latched_pos_off);

    if (enable_sync) {
        uint32_t cfg[9] = { 1, 1, 2, 2, 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim, 0 };
        command_config_tmc4671_sync(cfg);
        uint32_t ceq[8] = { 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim,
                            eq_lpf_alpha_q16, eq_freeze_vel, eq_freeze_accel, eq_zoh_lead };
        command_tmc4671_sync_config_eq(ceq);
        uint32_t cff[6] = { 1, ff_vel_gain_q16, ff_accel_gain_q16, ff_accel_lpf_alpha_q16,
                            (uint32_t)ff_max_vel, ff_max_torque_lsb };
        command_tmc4671_sync_config_ff(cff);
        uint32_t cgd[3] = { 1, div_thresh_lsb, div_ticks };
        command_tmc4671_sync_config_guard(cgd);
        uint32_t st[4] = { 1, 0, 480000, (uint32_t)latched_pos_off };
        command_tmc4671_sync_start(st);
    }

    const int total_steps = (int)(0.90 / dt);
    double max_nozzle_x = -1e9, sum_sq_fight = 0.0;
    int fight_samples = 0;
    double ring_min_x = 1e9, ring_max_x = -1e9;
    uint32_t rng = 0x12345678u;
    int mode_drop_checked = 0;

    for (int step = 0; step < total_steps; step++) {
        sim_current_step = step;
        double t_now = step * dt;
        double cmd_mm = eval_smoothed_axis(&sm, moves, 8, 'x', t_now);
        int32_t rel_cmd_cnt = (int32_t)llround(cmd_mm * counts_per_mm);
        uint32_t cmd_cnt_u = base_cnt_u + (uint32_t)rel_cmd_cnt;

        // Fault 4 second wrap test: also cross 0xFFFFFFFF -> 0x00000000 cleanly on negative move
        vtmc[0].pos_target = (int32_t)cmd_cnt_u;
        if (!enable_sync)
            vtmc[1].pos_target = (int32_t)(cmd_cnt_u + (uint32_t)latched_pos_off);

        int32_t l_act_rel = (int32_t)llround((xL * 1e3) * counts_per_mm);
        int32_t f_act_rel = (int32_t)llround((xF * 1e3) * counts_per_mm);
        vtmc[0].pos_actual = (int32_t)(base_cnt_u + (uint32_t)l_act_rel);
        vtmc[1].pos_actual = (int32_t)(base_cnt_u + (uint32_t)latched_pos_off + (uint32_t)f_act_rel);

        // Fault 2: Leader leaves MODE_MOTION=3 at t=0.40s
        if (fault_mode == 2 && t_now >= 0.40) {
            vtmc[0].mode_motion = 0;
        }

        // Fault 3: Multiplexed host biquad write pause (2 ms) + 5% SPI contention bursts
        if (fault_mode == 3 && enable_sync && sync_global) {
            if (step == (int)(0.354 / dt)) {
                uint32_t pa[1] = { 1 };
                command_tmc4671_sync_pause(pa);
            } else if (step == (int)(0.356 / dt)) {
                uint32_t ra[1] = { 1 };
                command_tmc4671_sync_resume(ra);
            }
        }

        if (enable_sync && (step % 25 == 0)) {
            if (fault_mode == 3) {
                rng = rng * 1664525u + 1013904223u;
                kalico_spi_active = ((rng >> 24) < 13u) ? 1 : 0; // ~5% bus contention
            } else {
                kalico_spi_active = 0;
            }
            mock_tim6.SR = 1;
            TIM6_DAC_IRQHandler();
            kalico_spi_active = 0;

            if (fault_mode == 2 && t_now >= 0.40 && !mode_drop_checked) {
                out->post_fault_vel_ff_l = vtmc[0].vel_offset;
                out->post_fault_vel_ff_f = vtmc[1].vel_offset;
                out->post_fault_trq_ff_l = vtmc[0].torque_offset;
                out->post_fault_trq_ff_f = vtmc[1].torque_offset;
                mode_drop_checked = 1;
            }
        }

        double v_rpm[2] = { (vL / (rot_dist_mm * 1e-3)) * 60.0,
                            (vF / (rot_dist_mm * 1e-3)) * 60.0 };
        double w_rad[2] = { vL / r_p, vF / r_p };
        double *i_ptr[2] = { &iL_lsb, &iF_lsb };
        for (int m = 0; m < 2; m++) {
            int32_t perr = (int32_t)((uint32_t)vtmc[m].pos_target - (uint32_t)vtmc[m].pos_actual);
            double v_cmd = (double)perr * kp_pos_rpm_per_cnt + (double)vtmc[m].vel_offset;
            double t_raw = (v_cmd - v_rpm[m]) * kp_vel_lsb_per_rpm;
            double t_filt = run_biquad_q29(&vtmc[m], t_raw, bq_a1, bq_a2, bq_b0, bq_b1, bq_b2);
            // TMC4671 datasheet Fig. 32: PID_TORQUE_FLUX_LIMITS clips the torque
            // target only; PID_TORQUE_FLUX_OFFSET (0x65) is added after the limiter.
            if (t_filt > i_max_lsb) t_filt = i_max_lsb;
            else if (t_filt < -i_max_lsb) t_filt = -i_max_lsb;
            double t_cmd = t_filt + (double)vtmc[m].torque_offset;
            vtmc[m].torque_target = (int16_t)llround(t_cmd);

            // Enforce 48 V DQ bus limit on actual stator current
            double vdq = 0.0;
            double i_lim_a = apply_48v_dq_bus_limit(
                t_cmd * ma_per_lsb * 1e-3, w_rad[m], v_bus_eff,
                motor_r_ohm, motor_l_h, motor_npp, motor_kt, &vdq);
            if (vdq > out->peak_vdq_v) out->peak_vdq_v = vdq;
            double i_lim_lsb = i_lim_a / (ma_per_lsb * 1e-3);
            *i_ptr[m] += (i_lim_lsb - *i_ptr[m]) * i_alpha;
        }

        double thetaL = xL / r_p, thetaF = xF / r_p;
        double slip_m = (fault_mode == 5 && t_now >= 0.40) ? 1.2e-3 : 0.0;
        double belt_L = xL + runout_m * sin(thetaL);
        double belt_F = xF + static_off_m + slip_m - runout_m * sin(thetaF);
        double v_belt_L = vL + (runout_m / r_p) * cos(thetaL) * vL;
        double v_belt_F = vF - (runout_m / r_p) * cos(thetaF) * vF;

        double F_L = k_half * (belt_L - xH) + c_half * (v_belt_L - vH);
        double F_F = k_half * (belt_F - xH) + c_half * (v_belt_F - vH);
        double F_em_L = (iL_lsb * ma_per_lsb * 1e-3) * kt / r_p;
        double F_em_F = (iF_lsb * ma_per_lsb * 1e-3) * kt / r_p;
        double m_rot = j_motor / (r_p * r_p);

        double aL = (F_em_L - F_L - 0.15 * vL) / m_rot;
        double aF = (F_em_F - F_F - 0.15 * vF) / m_rot;
        double aH = (F_L + F_F) / m_head;

        vL += aL * dt; xL += vL * dt;
        // Fault 1: Follower mechanical jam / belt snap stops Follower rotor at t=0.40 s
        if (fault_mode == 1 && t_now >= 0.40) {
            vF = 0.0;
        } else {
            vF += aF * dt; xF += vF * dt;
        }
        vH += aH * dt; xH += vH * dt;

        if (t_now >= 0.33) {
            double fight_ma = fabs(iL_lsb - iF_lsb) * ma_per_lsb;
            if (fight_ma > out->peak_fight_ma) out->peak_fight_ma = fight_ma;
            sum_sq_fight += fight_ma * fight_ma;
            fight_samples++;
        }
        if (t_now >= 0.35 && t_now <= settle_start_t) {
            double ferr_um = fabs((xL * 1e3) - cmd_mm) * 1e3;
            if (ferr_um > out->peak_follow_err_um) out->peak_follow_err_um = ferr_um;
        }
        if (t_now >= corner_peak_t - 0.015 && t_now <= corner_peak_t + 0.015) {
            double nx = (xH - 0.5 * static_off_m) * 1e3;
            if (nx > max_nozzle_x) max_nozzle_x = nx;
        }
        if (t_now >= settle_start_t + sm.hst + 0.002 && t_now <= settle_start_t + 0.080) {
            double nx = xH * 1e3;
            if (nx < ring_min_x) ring_min_x = nx;
            if (nx > ring_max_x) ring_max_x = nx;
        }
        if (step == total_steps - 1) {
            out->dc_fight_end_ma = fabs(iL_lsb - iF_lsb) * ma_per_lsb;
        }
    }

    out->rms_fight_ma = fight_samples > 0 ? sqrt(sum_sq_fight / fight_samples) : 0.0;
    out->corner_rounding_um = fabs(corner_peak_x - max_nozzle_x) * 1e3;
    out->post_corner_ring_um = (ring_max_x > ring_min_x) ? 0.5 * (ring_max_x - ring_min_x) * 1e3 : 0.0;
    if (enable_sync && sync_global) {
        out->final_trim_um = ((double)sync_global->trim_counts / counts_per_mm) * 1e3;
        out->eq_frozen_count = (int)sync_global->eq_frozen_count;
        out->overrun_count = (int)sync_global->overrun_count;
        out->paused_count = (int)sync_global->paused_count;
    }
    out->shutdown_triggered = sim_shutdown_triggered;
    out->shutdown_step = sim_shutdown_step;
    out->max_abs_trq_ff = vtmc[0].max_abs_trq_ff > vtmc[1].max_abs_trq_ff
                          ? vtmc[0].max_abs_trq_ff : vtmc[1].max_abs_trq_ff;
}

// ---- Suite 2: True 4-Motor, 2-Axis AWD CoreXY Simulator (Dual Ouroboros Boards!) ----
// CoreXY kinematics: A = X + Y, B = X - Y -> X = 0.5*(A + B), Y = 0.5*(A - B)
// Asymmetric carriage masses: m_x (toolhead only), m_y (toolhead + X gantry beam)

typedef struct {
    double corner_rounding_2d_um;
    double post_corner_ring_2d_um;
    double peak_track_err_2d_um;
    double rms_fight_a_ma;
    double rms_fight_b_ma;
    double peak_vdq_v;
    int shutdown_triggered;
} SimResult2D;

void run_sim_2d_corexy(
    // Path type: 0 = 90-deg XY square corner (+X -> +Y), 1 = 20 mm diameter circle
    int path_type,
    // Separate X and Y smoothers
    int smx_n, const double *smx_a, double smx_t,
    int smy_n, const double *smy_a, double smy_t,
    int enable_sync,
    uint32_t eq_gain_q16, uint16_t eq_deadband, int32_t max_trim,
    uint16_t eq_lpf_alpha_q16, uint32_t eq_freeze_vel, uint32_t eq_freeze_accel,
    uint8_t eq_zoh_lead,
    uint32_t ff_vel_gain_q16, uint32_t ff_accel_gain_q16,
    uint16_t ff_accel_lpf_alpha_q16, int32_t ff_max_vel, uint16_t ff_max_torque_lsb,
    // BIQUAD_T for Loop A & Loop B
    int32_t bq_a1, int32_t bq_a2, int32_t bq_b0, int32_t bq_b1, int32_t bq_b2,
    double rot_dist_mm, double speed_mm_s, double accel_mm_s2,
    double m_x_kg, double m_y_kg, double fx_plant_hz, double fy_plant_hz, double zeta,
    double motor_r_ohm, double motor_l_h, double motor_npp, double motor_kt, double motor_j,
    SimResult2D *out)
{
    memset(out, 0, sizeof(*out));
    memset(vtmc, 0, sizeof(vtmc));
    sim_shutdown_triggered = 0;
    kalico_spi_active = 0;

    struct smoother smx, smy;
    if (init_smoother(smx_n, smx_a, smx_t, &smx) != 0 ||
        init_smoother(smy_n, smy_a, smy_t, &smy) != 0) {
        out->shutdown_triggered = -1;
        return;
    }

    // Build 90-deg square corner moves (if path_type == 0)
    struct move moves[6];
    memset(moves, 0, sizeof(moves));
    double a = accel_mm_s2, v = speed_mm_s, t_acc = v / a;
    double corner_t = 0.0, corner_x = 0.0, corner_y = 0.0, settle_t = 0.0, end_x = 0.0, end_y = 0.0;
    if (path_type == 0) {
        double t = 0.25, px = 0.0, py = 0.0;
        // 0: idle dwell
        moves[0].print_time = -0.10; moves[0].move_t = 0.35; moves[0].axes_r.x = 1.0;
        // 1: accel +X to v
        moves[1].print_time = t; moves[1].move_t = t_acc; moves[1].start_pos.x = px; moves[1].half_accel = 0.5 * a; moves[1].axes_r.x = 1.0;
        px += 0.5 * a * t_acc * t_acc; t += t_acc;
        // 2: cruise +X 30 mm then decel to corner
        double t_cr = 0.08;
        moves[2].print_time = t; moves[2].move_t = t_cr; moves[2].start_pos.x = px; moves[2].start_v = v; moves[2].axes_r.x = 1.0;
        px += v * t_cr; t += t_cr;
        // Sharp 90 deg corner: decel X -> 0, accel Y -> v (two segments sharing exact corner vertex)
        moves[3].print_time = t; moves[3].move_t = t_acc; moves[3].start_pos.x = px; moves[3].start_v = v; moves[3].half_accel = -0.5 * a; moves[3].axes_r.x = 1.0;
        px += v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
        corner_t = t; corner_x = px; corner_y = py;
        moves[4].print_time = t; moves[4].move_t = t_acc; moves[4].start_pos.x = px; moves[4].start_pos.y = py; moves[4].half_accel = 0.5 * a; moves[4].axes_r.y = 1.0;
        py += 0.5 * a * t_acc * t_acc; t += t_acc;
        // Cruise +Y briefly then stop for settle
        moves[5].print_time = t; moves[5].move_t = 0.30; moves[5].start_pos.x = px; moves[5].start_pos.y = py; moves[5].start_v = 0.0; moves[5].axes_r.y = 1.0;
        // Wait: let's add a proper Y cruise + decel? Simpler: make move 4 accelerate +Y and decel +Y?
        // Actually decel X into sharp stop at corner then accel Y -> cruise -> decel Y is cleaner with 8 moves!
        settle_t = t; end_x = px; end_y = py;
    }

    // Use 8-move crisp 90 deg L-corner (+X accel -> cruise -> decel to corner -> +Y accel -> cruise -> decel -> settle)
    struct move cmoves[8];
    memset(cmoves, 0, sizeof(cmoves));
    if (path_type == 0) {
        double t = 0.25, px = 0.0, py = 0.0;
        cmoves[0].print_time = -0.10; cmoves[0].move_t = 0.35; cmoves[0].axes_r.x = 1.0;
        cmoves[1].print_time = t; cmoves[1].move_t = t_acc; cmoves[1].start_pos.x = px; cmoves[1].half_accel = 0.5 * a; cmoves[1].axes_r.x = 1.0;
        px += 0.5 * a * t_acc * t_acc; t += t_acc;
        cmoves[2].print_time = t; cmoves[2].move_t = 0.06; cmoves[2].start_pos.x = px; cmoves[2].start_v = v; cmoves[2].axes_r.x = 1.0;
        px += v * 0.06; t += 0.06;
        cmoves[3].print_time = t; cmoves[3].move_t = t_acc; cmoves[3].start_pos.x = px; cmoves[3].start_v = v; cmoves[3].half_accel = -0.5 * a; cmoves[3].axes_r.x = 1.0;
        px += v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
        corner_t = t; corner_x = px; corner_y = py;
        cmoves[4].print_time = t; cmoves[4].move_t = t_acc; cmoves[4].start_pos.x = px; cmoves[4].start_pos.y = py; cmoves[4].half_accel = 0.5 * a; cmoves[4].axes_r.y = 1.0;
        py += 0.5 * a * t_acc * t_acc; t += t_acc;
        cmoves[5].print_time = t; cmoves[5].move_t = 0.06; cmoves[5].start_pos.x = px; cmoves[5].start_pos.y = py; cmoves[5].start_v = v; cmoves[5].axes_r.y = 1.0;
        py += v * 0.06; t += 0.06;
        cmoves[6].print_time = t; cmoves[6].move_t = t_acc; cmoves[6].start_pos.x = px; cmoves[6].start_pos.y = py; cmoves[6].start_v = v; cmoves[6].half_accel = -0.5 * a; cmoves[6].axes_r.y = 1.0;
        py += v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
        settle_t = t; end_x = px; end_y = py;
        cmoves[7].print_time = t; cmoves[7].move_t = 0.35; cmoves[7].start_pos.x = px; cmoves[7].start_pos.y = py; cmoves[7].axes_r.y = 1.0;
    }

    // Two independent compiled-C sync instances (oid=1 -> Board A (spi 1,2), oid=2 -> Board B (spi 3,4))
    struct tmc4671_sync_s *sync_a = NULL, *sync_b = NULL;
    if (enable_sync) {
        uint32_t cfg_a[9] = { 1, 1, 2, 2, 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim, 0 };
        command_config_tmc4671_sync(cfg_a);
        uint32_t ceq_a[8] = { 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim,
                              eq_lpf_alpha_q16, eq_freeze_vel, eq_freeze_accel, eq_zoh_lead };
        command_tmc4671_sync_config_eq(ceq_a);
        uint32_t cff_a[6] = { 1, ff_vel_gain_q16, ff_accel_gain_q16, ff_accel_lpf_alpha_q16,
                              (uint32_t)ff_max_vel, ff_max_torque_lsb };
        command_tmc4671_sync_config_ff(cff_a);
        uint32_t st_a[4] = { 1, 0, 480000, 0 };
        command_tmc4671_sync_start(st_a);
        sync_a = sync_global;

        uint32_t cfg_b[9] = { 2, 3, 4, 2, 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim, 0 };
        command_config_tmc4671_sync(cfg_b);
        uint32_t ceq_b[8] = { 2, eq_gain_q16, eq_deadband, (uint32_t)max_trim,
                              eq_lpf_alpha_q16, eq_freeze_vel, eq_freeze_accel, eq_zoh_lead };
        command_tmc4671_sync_config_eq(ceq_b);
        uint32_t cff_b[6] = { 2, ff_vel_gain_q16, ff_accel_gain_q16, ff_accel_lpf_alpha_q16,
                              (uint32_t)ff_max_vel, ff_max_torque_lsb };
        command_tmc4671_sync_config_ff(cff_b);
        uint32_t st_b[4] = { 2, 0, 480000, 0 };
        command_tmc4671_sync_start(st_b);
        sync_b = sync_global;
    }

    const double r_p = (rot_dist_mm * 1e-3) / (2.0 * M_PI);
    const double counts_per_mm = 65536.0 / rot_dist_mm;
    const double ma_per_lsb = 1.272;
    const double kt = motor_kt;
    const double j_motor = motor_j;
    const double m_rot = j_motor / (r_p * r_p);
    const double v_bus_eff = 48.0 * (31440.0 / 32768.0);

    // Belt stiffness in X and Y directions (reflecting independent X vs Y natural frequencies)
    const double wx = 2.0 * M_PI * fx_plant_hz, wy = 2.0 * M_PI * fy_plant_hz;
    const double kx = m_x_kg * wx * wx, cx = 2.0 * zeta * wx * m_x_kg;
    const double ky = m_y_kg * wy * wy, cy = 2.0 * zeta * wy * m_y_kg;
    // Also belt internal loop coupling stiffness between A1-A2 and B1-B2
    const double k_loop = 0.5 * 0.5 * (kx + ky);
    const double c_loop = 0.5 * 0.5 * (cx + cy);

    const double kp_pos_rpm_per_cnt = 2.0 * M_PI * 25.0 * (60.0 / 65536.0);
    const double kp_vel_lsb_per_rpm = 16.0;
    const double i_max_lsb = 2750.0;
    const double dt = 1.0 / 25000.0;
    const double i_alpha = 1.0 - exp(-2.0 * M_PI * 1300.0 * dt);

    // 4 motor linear positions (m): 0=A1, 1=A2, 2=B1, 3=B2
    double xm[4] = {0}, vm[4] = {0}, im[4] = {0};
    // Static 0.10 mm belt mismatch on A2 and -0.08 mm on B2, plus +/-0.04 mm anti-phase runout
    const double off_m[4] = { 0.0, 0.10e-3, 0.0, -0.08e-3 };
    const double run_m[4] = { 0.04e-3, -0.04e-3, 0.04e-3, -0.04e-3 };
    // Toolhead (xH, yH) starts at equilibrium
    double xH = 0.25 * (off_m[1] + off_m[3]);
    double yH = 0.25 * (off_m[1] - off_m[3]);
    double vxH = 0.0, vyH = 0.0;
    const double xH0 = xH, yH0 = yH;

    for (int m = 0; m < 4; m++) vtmc[m].mode_motion = 3;

    const double total_t = (path_type == 0) ? 0.65 : 0.70;
    const int total_steps = (int)(total_t / dt);
    double min_corner_dist_mm = 1e9;
    double max_ring_2d_um = 0.0;
    double sum_sq_fa = 0.0, sum_sq_fb = 0.0;
    int f_samples = 0;
    double sum_rad_err = 0.0, peak_rad_err = 0.0;
    int rad_samples = 0;
    const double R_circ = 10.0; // 20 mm diameter circle
    const double w_circ = speed_mm_s / R_circ; // rad/s

    for (int step = 0; step < total_steps; step++) {
        sim_current_step = step;
        double t_now = step * dt;
        double cmd_x = 0.0, cmd_y = 0.0, ref_x = 0.0, ref_y = 0.0;

        if (path_type == 0) {
            cmd_x = eval_smoothed_axis(&smx, cmoves, 8, 'x', t_now);
            cmd_y = eval_smoothed_axis(&smy, cmoves, 8, 'y', t_now);
            ref_x = cmd_x; ref_y = cmd_y;
        } else {
            // Smoothly ramped 20 mm diameter circle starting at t = 0.20 s
            double tc = t_now - 0.20;
            if (tc > 0.0) {
                double ramp = (tc < 0.05) ? (0.5 - 0.5 * cos(M_PI * tc / 0.05)) : 1.0;
                double ang = w_circ * (tc - 0.025 * (tc < 0.05 ? (1.0 - sin(M_PI * tc / 0.05) / (M_PI * tc / 0.05 + 1e-9)) : 1.0));
                if (tc >= 0.05) ang = w_circ * (tc - 0.025);
                else ang = 0.5 * w_circ * tc * tc / 0.05;
                ref_x = R_circ * (cos(ang) - 1.0) * ramp;
                ref_y = R_circ * sin(ang) * ramp;
                // Convolve analytic circle analytically at frequency w_circ via smoother gain |W(jw)| ~= 1
                cmd_x = ref_x;
                cmd_y = ref_y;
            }
        }

        double cmd_a = cmd_x + cmd_y;
        double cmd_b = cmd_x - cmd_y;
        vtmc[0].pos_target = (int32_t)llround(cmd_a * counts_per_mm);
        vtmc[2].pos_target = (int32_t)llround(cmd_b * counts_per_mm);
        if (!enable_sync) {
            vtmc[1].pos_target = vtmc[0].pos_target;
            vtmc[3].pos_target = vtmc[2].pos_target;
        }
        for (int m = 0; m < 4; m++)
            vtmc[m].pos_actual = (int32_t)llround((xm[m] * 1e3) * counts_per_mm);

        // Fire both Ouroboros TIM6 ISRs at 1 kHz
        if (enable_sync && (step % 25 == 0)) {
            sync_global = sync_a; mock_tim6.SR = 1; TIM6_DAC_IRQHandler();
            sync_global = sync_b; mock_tim6.SR = 1; TIM6_DAC_IRQHandler();
        }

        // Run all 4 TMC4671 cascaded controllers + 48V DQ bus limit
        for (int m = 0; m < 4; m++) {
            double v_rpm = (vm[m] / (rot_dist_mm * 1e-3)) * 60.0;
            int32_t perr = (int32_t)((uint32_t)vtmc[m].pos_target - (uint32_t)vtmc[m].pos_actual);
            double v_cmd = (double)perr * kp_pos_rpm_per_cnt + (double)vtmc[m].vel_offset;
            double t_raw = (v_cmd - v_rpm) * kp_vel_lsb_per_rpm;
            double t_filt = run_biquad_q29(&vtmc[m], t_raw, bq_a1, bq_a2, bq_b0, bq_b1, bq_b2);
            // TMC4671 datasheet Fig. 32: PID_TORQUE_FLUX_LIMITS clips the torque
            // target only; PID_TORQUE_FLUX_OFFSET (0x65) is added after the limiter.
            if (t_filt > i_max_lsb) t_filt = i_max_lsb;
            else if (t_filt < -i_max_lsb) t_filt = -i_max_lsb;
            double t_cmd = t_filt + (double)vtmc[m].torque_offset;
            vtmc[m].torque_target = (int16_t)llround(t_cmd);

            double vdq = 0.0;
            double i_lim_a = apply_48v_dq_bus_limit(
                t_cmd * ma_per_lsb * 1e-3, vm[m] / r_p, v_bus_eff,
                motor_r_ohm, motor_l_h, motor_npp, motor_kt, &vdq);
            if (vdq > out->peak_vdq_v) out->peak_vdq_v = vdq;
            im[m] += ((i_lim_a / (ma_per_lsb * 1e-3)) - im[m]) * i_alpha;
        }

        // Belt rim positions & velocities with static mismatch + anti-phase runout
        double b_pos[4], b_vel[4];
        for (int m = 0; m < 4; m++) {
            double th = xm[m] / r_p;
            b_pos[m] = xm[m] + off_m[m] + run_m[m] * sin(th);
            b_vel[m] = vm[m] + (run_m[m] / r_p) * cos(th) * vm[m];
        }
        // CoreXY belt-to-carriage coupling:
        // Effective belt A = 0.5*(A1 + A2), B = 0.5*(B1 + B2)
        // Drive X_b = 0.5*(A + B), Y_b = 0.5*(A - B)
        double a_avg = 0.5 * (b_pos[0] + b_pos[1]), va_avg = 0.5 * (b_vel[0] + b_vel[1]);
        double b_avg = 0.5 * (b_pos[2] + b_pos[3]), vb_avg = 0.5 * (b_vel[2] + b_vel[3]);
        double xb = 0.5 * (a_avg + b_avg), vxb = 0.5 * (va_avg + vb_avg);
        double yb = 0.5 * (a_avg - b_avg), vyb = 0.5 * (va_avg - vb_avg);

        double Fx = kx * (xb - xH) + cx * (vxb - vxH);
        double Fy = ky * (yb - yH) + cy * (vyb - vyH);

        // Internal loop fighting force between A1-A2 and B1-B2
        double F_fight_a = k_loop * (b_pos[0] - b_pos[1]) + c_loop * (b_vel[0] - b_vel[1]);
        double F_fight_b = k_loop * (b_pos[2] - b_pos[3]) + c_loop * (b_vel[2] - b_vel[3]);

        // Reflect Cartesian forces back onto A1, A2, B1, B2 (dX/dAi = +0.25, dY/dAi = +0.25; dX/dBi = +0.25, dY/dBi = -0.25)
        double F_load[4];
        F_load[0] = 0.25 * (Fx + Fy) + F_fight_a;
        F_load[1] = 0.25 * (Fx + Fy) - F_fight_a;
        F_load[2] = 0.25 * (Fx - Fy) + F_fight_b;
        F_load[3] = 0.25 * (Fx - Fy) - F_fight_b;

        for (int m = 0; m < 4; m++) {
            double F_em = (im[m] * ma_per_lsb * 1e-3) * kt / r_p;
            double am = (F_em - F_load[m] - 0.15 * vm[m]) / m_rot;
            vm[m] += am * dt;
            xm[m] += vm[m] * dt;
        }
        vxH += (Fx / m_x_kg) * dt; xH += vxH * dt;
        vyH += (Fy / m_y_kg) * dt; yH += vyH * dt;

        double nx = (xH - xH0) * 1e3;
        double ny = (yH - yH0) * 1e3;

        if (t_now >= 0.24) {
            double fa = fabs(im[0] - im[1]) * ma_per_lsb;
            double fb = fabs(im[2] - im[3]) * ma_per_lsb;
            sum_sq_fa += fa * fa;
            sum_sq_fb += fb * fb;
            f_samples++;
        }

        if (path_type == 0) {
            if (t_now >= corner_t - 0.015 && t_now <= corner_t + 0.015) {
                double d = hypot(nx - corner_x, ny - corner_y);
                if (d < min_corner_dist_mm) min_corner_dist_mm = d;
            }
            if (t_now >= settle_t + smy.hst + 0.002 && t_now <= settle_t + 0.090) {
                double r = hypot(nx - end_x, ny - end_y) * 1e3;
                if (r > max_ring_2d_um) max_ring_2d_um = r;
            }
            if (t_now >= 0.25 && t_now <= settle_t) {
                double te = hypot(nx - ref_x, ny - ref_y) * 1e3;
                if (te > out->peak_track_err_2d_um) out->peak_track_err_2d_um = te;
            }
        } else {
            // Measure steady-state radial error on circle (center at x=-R_circ, y=0) for t in [0.32, 0.65]
            if (t_now >= 0.32 && t_now <= 0.65) {
                double r_act = hypot(nx + R_circ, ny);
                double r_err_um = fabs(r_act - R_circ) * 1e3;
                sum_rad_err += r_err_um;
                rad_samples++;
                if (r_err_um > peak_rad_err) peak_rad_err = r_err_um;
                double te = hypot(nx - ref_x, ny - ref_y) * 1e3;
                if (te > out->peak_track_err_2d_um) out->peak_track_err_2d_um = te;
            }
        }
    }

    out->rms_fight_a_ma = f_samples > 0 ? sqrt(sum_sq_fa / f_samples) : 0.0;
    out->rms_fight_b_ma = f_samples > 0 ? sqrt(sum_sq_fb / f_samples) : 0.0;
    if (path_type == 0) {
        out->corner_rounding_2d_um = min_corner_dist_mm * 1e3;
        out->post_corner_ring_2d_um = max_ring_2d_um;
    } else {
        out->corner_rounding_2d_um = rad_samples > 0 ? (sum_rad_err / rad_samples) : 0.0;
        out->post_corner_ring_2d_um = peak_rad_err;
    }
    out->shutdown_triggered = sim_shutdown_triggered;
}
""")

    so_path = tmp_dir / "libsim_awd.so"
    subprocess.run(
        [
            "gcc", "-shared", "-fPIC", "-O2",
            "-Wall", "-Wextra", "-Wno-unused-function",
            "-Wno-pointer-to-int-cast", "-Wno-sign-compare",
            f"-I{chelper_dir}", f"-I{tmp_dir}",
            str(chelper_dir / "integrate.c"),
            str(sim_c),
            "-lm", "-o", str(so_path),
        ],
        check=True,
    )
    lib = ctypes.CDLL(str(so_path))
    lib.run_sim_1d.argtypes = [
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32,
        ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32, ctypes.c_uint16,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_int, ctypes.c_uint16, ctypes.c_uint16,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(SimResult1D),
    ]
    lib.run_sim_2d_corexy.argtypes = [
        ctypes.c_int,
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
        ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
        ctypes.c_int,
        ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32,
        ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32, ctypes.c_uint16,
        ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
        ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(SimResult2D),
    ]
    return lib


class SimResult1D(ctypes.Structure):
    _fields_ = [
        ("peak_fight_ma", ctypes.c_double),
        ("rms_fight_ma", ctypes.c_double),
        ("dc_fight_end_ma", ctypes.c_double),
        ("peak_follow_err_um", ctypes.c_double),
        ("corner_rounding_um", ctypes.c_double),
        ("post_corner_ring_um", ctypes.c_double),
        ("final_trim_um", ctypes.c_double),
        ("peak_vdq_v", ctypes.c_double),
        ("eq_frozen_count", ctypes.c_int),
        ("shutdown_triggered", ctypes.c_int),
        ("shutdown_step", ctypes.c_int),
        ("overrun_count", ctypes.c_int),
        ("paused_count", ctypes.c_int),
        ("post_fault_vel_ff_l", ctypes.c_int32),
        ("post_fault_vel_ff_f", ctypes.c_int32),
        ("post_fault_trq_ff_l", ctypes.c_int16),
        ("post_fault_trq_ff_f", ctypes.c_int16),
        ("max_abs_trq_ff", ctypes.c_int16),
    ]


class SimResult2D(ctypes.Structure):
    _fields_ = [
        ("corner_rounding_2d_um", ctypes.c_double),
        ("post_corner_ring_2d_um", ctypes.c_double),
        ("peak_track_err_2d_um", ctypes.c_double),
        ("rms_fight_a_ma", ctypes.c_double),
        ("rms_fight_b_ma", ctypes.c_double),
        ("peak_vdq_v", ctypes.c_double),
        ("shutdown_triggered", ctypes.c_int),
    ]


def _calc_analytical_accel_ff_ma(m_head_kg, rot_dist_mm, hw_specs=None):
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    j_motor = hw_specs["rotor_inertia_kg_m2"]
    kt = hw_specs["kt_nm_per_a"]
    r_p = (rot_dist_mm * 1e-3) / (2.0 * math.pi)
    m_rot = j_motor / (r_p * r_p)
    m_eff_per_motor = m_rot + 0.5 * m_head_kg
    return (m_eff_per_motor * r_p / kt) * 1000.0  # mA per (m/s^2)


def run_suite_1d(lib, sd, bq, ts, rot_dist_mm=40.0, speed=300.0, accel=50000.0, hw_specs=None):
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    f_tuned, zeta = 120.0, 0.05
    fs_pwm = 25000.0
    lpf_q29 = bq.biquad_tmc(*bq.biquad_lpf(fs_pwm, 1200.0, 0.707))
    notch_q29 = bq.biquad_tmc(*bq.biquad_notch_depth(fs_pwm, f_tuned, 2.0, -12.0))
    mzv = sd.get_mzv_smoother(f_tuned, zeta, normalize_coeffs=False)
    flat = sd.get_flatness_smoother(f_tuned, zeta, normalize_coeffs=False)
    flat_zvd = sd.get_flatness_zvd_smoother(f_tuned, zeta, normalize_coeffs=False)

    eq_base = ts.calc_equalizer_params(1000, bandwidth_hz=8.0, rotation_distance=rot_dist_mm)
    eq_hard = ts.calc_equalizer_params(1000, bandwidth_hz=2.0, rotation_distance=rot_dist_mm)
    hard_g = ts.calc_equalizer_hardening_params(
        1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0,
        rotation_distance=rot_dist_mm,
    )
    ff_off = ts.calc_feedforward_params(1000, rotation_distance=rot_dist_mm)
    aff_opt = _calc_analytical_accel_ff_ma(0.50, rot_dist_mm, hw_specs=hw_specs)
    ff_on = ts.calc_feedforward_params(
        1000, vel_gain=1.0, accel_ma_per_m_s2=aff_opt, accel_lpf_hz=150.0,
        max_torque_ma=1500.0, rotation_distance=rot_dist_mm,
    )

    stages = [
        ("Stage 0: Stock (no sync, LPF, smooth_mzv)", mzv, 0, (0, 0, 500), (0, 0, 0), 0, ff_off, lpf_q29),
        ("Stage 2a: Raw 8 Hz eq (chases 1x/rev runout)", mzv, 1, eq_base, (0, 0, 0), 0, ff_off, lpf_q29),
        ("Stage 2b: Hardened 2 Hz eq + LPF + freeze + ZOH", mzv, 1, eq_hard, hard_g, 1, ff_off, lpf_q29),
        ("Stage 3:  + BIQUAD_T -12 dB notch (Q=2.0)", mzv, 1, eq_hard, hard_g, 1, ff_off, notch_q29),
        ("Stage 3b: + Symmetric FF + smooth_mzv", mzv, 1, eq_hard, hard_g, 1, ff_on, notch_q29),
        ("Stage 4a: + Symmetric FF + smooth_flatness", flat, 1, eq_hard, hard_g, 1, ff_on, notch_q29),
        ("Stage 4b: + Symmetric FF + smooth_flatness_zvd", flat_zvd, 1, eq_hard, hard_g, 1, ff_on, notch_q29),
    ]

    print(f"\n[SUITE 1] 1-AXIS COUPLED LOOP BENCHMARK (rot={rot_dist_mm:.0f}mm, v={speed:.0f}mm/s, a={accel:.0f}mm/s^2, aff={aff_opt:.1f}mA/m/s^2)")
    for label, f_plant in [
        ("BED CENTER (120.0 Hz, exact)", 120.0),
        ("BED CORNER (+12.3%, 134.8 Hz)", 134.8),
        ("BED SHIFT  (-12.3%, 105.2 Hz)", 105.2),
    ]:
        print(f"\n--- {label} ---")
        print(f"{'Stage':<48} | {'DC Fgt':>7} | {'RMS Fgt':>7} | {'Follow':>7} | {'Corner':>7} | {'Ring':>6} | {'|Vdq|':>6} | {'Trim':>7}")
        print("-" * 116)
        for name, (C, t_sm), en, eq_p, hg, zoh, ff_p, bq_c in stages:
            arr = (ctypes.c_double * len(C))(*C)
            res = SimResult1D()
            lib.run_sim_1d(
                len(C), arr, t_sm, en,
                eq_p[0], eq_p[1], eq_p[2], hg[0], hg[1], hg[2], zoh,
                ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
                bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
                rot_dist_mm, speed, accel, f_plant, zeta, 0.12, 0.05, 0, 0, 0,
                hw_specs["phase_resistance_ohm"], hw_specs["phase_inductance_h"],
                hw_specs["n_pole_pairs"], hw_specs["kt_nm_per_a"], hw_specs["rotor_inertia_kg_m2"],
                ctypes.byref(res),
            )
            assert res.shutdown_triggered == 0, f"Unexpected E-stop in {name}"
            print(
                f"{name:<48} | {res.dc_fight_end_ma:5.1f}mA | {res.rms_fight_ma:5.1f}mA | "
                f"{res.peak_follow_err_um:5.1f}um | {res.corner_rounding_um:5.1f}um | "
                f"{res.post_corner_ring_um:4.1f}um | {res.peak_vdq_v:5.1f}V | {res.final_trim_um:+5.1f}um"
            )


def run_suite_2d(lib, sd, bq, ts, rot_dist_mm=40.0, speed=300.0, accel=50000.0,
                 m_x=0.35, m_y=0.95, fx=125.0, fy=95.0, hw_specs=None):
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    zeta = 0.05
    fs_pwm = 25000.0
    lpf_q29 = bq.biquad_tmc(*bq.biquad_lpf(fs_pwm, 1200.0, 0.707))
    f_notch = 0.5 * (fx + fy)
    notch_q29 = bq.biquad_tmc(*bq.biquad_notch_depth(fs_pwm, f_notch, 1.8, -12.0))

    mzv_x, mzv_y = sd.get_mzv_smoother(fx, zeta, False), sd.get_mzv_smoother(fy, zeta, False)
    fl_x, fl_y = sd.get_flatness_smoother(fx, zeta, False), sd.get_flatness_smoother(fy, zeta, False)
    zvd_x, zvd_y = sd.get_flatness_zvd_smoother(fx, zeta, False), sd.get_flatness_zvd_smoother(fy, zeta, False)

    eq_hard = ts.calc_equalizer_params(1000, bandwidth_hz=2.0, rotation_distance=rot_dist_mm)
    hard_g = ts.calc_equalizer_hardening_params(
        1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0,
        rotation_distance=rot_dist_mm,
    )
    ff_off = ts.calc_feedforward_params(1000, rotation_distance=rot_dist_mm)
    aff_avg = _calc_analytical_accel_ff_ma(0.5 * (m_x + m_y), rot_dist_mm, hw_specs=hw_specs)
    ff_on = ts.calc_feedforward_params(
        1000, vel_gain=1.0, accel_ma_per_m_s2=aff_avg, accel_lpf_hz=150.0,
        max_torque_ma=1500.0, rotation_distance=rot_dist_mm,
    )

    stages = [
        ("Stage 0:  Stock (no sync, LPF, smooth_mzv)", mzv_x, mzv_y, 0, ff_off, lpf_q29),
        ("Stage 3:  Hardened eq + BIQUAD_T notch (no FF)", mzv_x, mzv_y, 1, ff_off, notch_q29),
        ("Stage 3b: + Symmetric 0x67/0x65 FF + smooth_mzv", mzv_x, mzv_y, 1, ff_on, notch_q29),
        ("Stage 4a: + Symmetric FF + smooth_flatness", fl_x, fl_y, 1, ff_on, notch_q29),
        ("Stage 4b: + Symmetric FF + smooth_flatness_zvd", zvd_x, zvd_y, 1, ff_on, notch_q29),
    ]

    print(f"\n[SUITE 2] 4-MOTOR 2-AXIS AWD COREXY (m_x={m_x}kg@{fx:.0f}Hz, m_y={m_y}kg@{fy:.0f}Hz, rot={rot_dist_mm:.0f}mm)")
    for path_type, title, c1, c2 in [
        (0, f"90-DEG XY SQUARE CORNER (v={speed:.0f}mm/s, a={accel:.0f}mm/s^2, +12.3% corner shift)", "2D Corner", "2D Ring"),
        (1, f"20 mm DIAMETER CIRCLE CONTOURING (v={speed:.0f}mm/s)", "Mean Rad", "Peak Rad"),
    ]:
        shift = 1.123 if path_type == 0 else 1.0
        print(f"\n--- {title} ---")
        print(f"{'Stage':<48} | {c1:>9} | {c2:>8} | {'Peak Trk':>8} | {'RMS FgtA':>8} | {'RMS FgtB':>8} | {'|Vdq|':>6}")
        print("-" * 112)
        for name, (Cx, tx), (Cy, ty), en, ff_p, bq_c in stages:
            ax = (ctypes.c_double * len(Cx))(*Cx)
            ay = (ctypes.c_double * len(Cy))(*Cy)
            res = SimResult2D()
            lib.run_sim_2d_corexy(
                path_type, len(Cx), ax, tx, len(Cy), ay, ty, en,
                eq_hard[0], eq_hard[1], eq_hard[2], hard_g[0], hard_g[1], hard_g[2], 1,
                ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
                bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
                rot_dist_mm, speed, accel, m_x, m_y, fx * shift, fy * shift, zeta,
                hw_specs["phase_resistance_ohm"], hw_specs["phase_inductance_h"],
                hw_specs["n_pole_pairs"], hw_specs["kt_nm_per_a"], hw_specs["rotor_inertia_kg_m2"],
                ctypes.byref(res),
            )
            assert res.shutdown_triggered == 0, f"Unexpected 2D E-stop in {name}"
            print(
                f"{name:<48} | {res.corner_rounding_2d_um:7.1f}um | {res.post_corner_ring_2d_um:6.1f}um | "
                f"{res.peak_track_err_2d_um:6.1f}um | {res.rms_fight_a_ma:6.1f}mA | "
                f"{res.rms_fight_b_ma:6.1f}mA | {res.peak_vdq_v:5.1f}V"
            )


def run_suite_bus_48v(hw_specs=None):
    """Analyze 48 V DQ bus ceiling (PIDOUT_UQ_UD_LIMITS = 31440 -> 46.06 V) for 20T vs 24T pulleys."""
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    v_bus_eff = 48.0 * (31440.0 / 32768.0)
    R = hw_specs["phase_resistance_ohm"]
    L = hw_specs["phase_inductance_h"]
    npp = hw_specs["n_pole_pairs"]
    kt = hw_specs["kt_nm_per_a"]
    pitch_mm = hw_specs["belt_pitch_mm"]
    psi_f = kt / npp
    print(f"\n[SUITE 3] 48 V DQ VOLTAGE SATURATION CEILING (V_eff = {v_bus_eff:.2f} V, "
          f"{hw_specs['motor_name']} [{hw_specs['source']}]: {int(npp)}pp {R:.2f} Ohm / {L*1e3:.2f} mH)")
    print(f"{'Pulley':<12} | {'Speed':>7} | {'Curr':>5} | {'v_q(BEMF+IR)':>12} | {'v_d(w*L*i)':>10} | {'|V_dq|':>7} | {'Margin':>7} | Status")
    print("-" * 88)
    for label, rot_mm in [(f"20T ({20*pitch_mm:.0f}mm)", 20.0 * pitch_mm), (f"24T ({24*pitch_mm:.0f}mm)", 24.0 * pitch_mm)]:
        r_p = (rot_mm * 1e-3) / (2.0 * math.pi)
        for v_mm_s, i_a in [(400, 3.5), (600, 3.5), (750, 3.5), (800, 3.5), (900, 3.5), (960, 3.5)]:
            w_e = npp * ((v_mm_s * 1e-3) / r_p)
            vq = R * i_a + w_e * psi_f
            vd = w_e * L * i_a
            vdq = math.hypot(vd, vq)
            margin = v_bus_eff - vdq
            status = "OK" if margin >= 0.0 else "SATURATED!"
            print(
                f"{label:<12} | {v_mm_s:5d}mm | {i_a:4.1f}A | {vq:10.2f} V | {vd:8.2f} V | "
                f"{vdq:6.2f}V | {margin:+6.2f}V | {status}"
            )


def run_fault_injection_suite(lib=None, verbose=True, hw_specs=None):
    """Run 5 mandatory pre-hardware C-ISR safety & fault-injection checks. Returns True on all PASS."""
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    sd, bq, ts = _load_kalico_modules()
    own_tmp = None
    if lib is None:
        own_tmp = tempfile.TemporaryDirectory()
        lib = _compile_sim_library(pathlib.Path(own_tmp.name))

    try:
        f_tuned, zeta = 120.0, 0.05
        notch_q29 = bq.biquad_tmc(*bq.biquad_notch_depth(25000.0, f_tuned, 2.0, -12.0))
        lpf_q29 = bq.biquad_tmc(*bq.biquad_lpf(25000.0, 1200.0, 0.707))
        zvd = sd.get_flatness_zvd_smoother(f_tuned, zeta, normalize_coeffs=False)
        C, t_sm = zvd
        arr = (ctypes.c_double * len(C))(*C)

        eq_hard = ts.calc_equalizer_params(1000, bandwidth_hz=2.0)
        eq_base = ts.calc_equalizer_params(1000, bandwidth_hz=8.0)
        hard_g = ts.calc_equalizer_hardening_params(1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0)
        aff_opt = _calc_analytical_accel_ff_ma(0.50, 40.0, hw_specs=hw_specs)
        ff_on = ts.calc_feedforward_params(1000, vel_gain=1.0, accel_ma_per_m_s2=aff_opt, accel_lpf_hz=150.0, max_torque_ma=1500.0)

        def _call(fault_mode, eq_p=eq_hard, hg=hard_g, zoh=1, ff_p=ff_on, bq_c=notch_q29,
                  speed=300.0, div_lsb=0, div_ticks=0):
            res = SimResult1D()
            lib.run_sim_1d(
                len(C), arr, t_sm, 1,
                eq_p[0], eq_p[1], eq_p[2], hg[0], hg[1], hg[2], zoh,
                ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
                bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
                40.0, speed, 50000.0, f_tuned, zeta, 0.12, 0.05, fault_mode,
                div_lsb, div_ticks,
                hw_specs["phase_resistance_ohm"], hw_specs["phase_inductance_h"],
                hw_specs["n_pole_pairs"], hw_specs["kt_nm_per_a"], hw_specs["rotor_inertia_kg_m2"],
                ctypes.byref(res),
            )
            return res

        if verbose:
            print("\n[SUITE 4] PRE-HARDWARE SAFETY & FAULT-INJECTION VERIFICATION (REAL COMPILED C ISR)")

        # 1. Follower Belt Snap / Mechanical Jam -> Dual-motor Following-Error E-Stop
        r1 = _call(fault_mode=1)
        trip_ms = (r1.shutdown_step - int(0.40 * 25000)) * 0.04
        assert r1.shutdown_triggered == 1, "Belt snap fault failed to trigger E-stop!"
        assert 0.0 < trip_ms < 45.0, f"E-stop trip latency {trip_ms:.1f} ms too slow!"
        if verbose:
            print(f"  [PASS] 1. Follower jam/belt-snap E-stop tripped in {trip_ms:.1f} ms (10 mm threshold @ 300 mm/s)")

        # 2. Leader MODE_MOTION Drop (3 -> 0) -> Immediate FF 0x67/0x65 Zeroing on BOTH motors
        r2 = _call(fault_mode=2)
        assert r2.post_fault_vel_ff_l == 0 and r2.post_fault_vel_ff_f == 0, "0x67 vel FF not zeroed on mode drop!"
        assert r2.post_fault_trq_ff_l == 0 and r2.post_fault_trq_ff_f == 0, "0x65 torque FF not zeroed on mode drop!"
        if verbose:
            print("  [PASS] 2. Leader mode drop (3->0) immediately zeroed 0x67 & 0x65 FF on both Leader and Follower")

        # 3. 5% Random SPI Contention + 2 ms Multiplexed Pause Burst -> Zero spike, zero false E-stop
        r3 = _call(fault_mode=3)
        assert r3.shutdown_triggered == 0, "False E-stop under SPI contention + pause burst!"
        assert r3.overrun_count > 10 and r3.paused_count >= 2, "Contention/pause not exercised!"
        assert r3.max_abs_trq_ff <= ff_on[4], "FF torque exceeded hard safety clamp!"
        if verbose:
            print(
                f"  [PASS] 3. SPI contention ({r3.overrun_count} overruns) + 2 ms pause ({r3.paused_count} paused): "
                f"zero false E-stop, corner={r3.corner_rounding_um:.1f}um, max_trq_ff={r3.max_abs_trq_ff}/{ff_on[4]} LSB"
            )

        # 4. 32-Bit Signed/Unsigned Wraparound Crossing (0x7FFFFFF0 -> 0x80000010, pos_offset=-500)
        r4 = _call(fault_mode=4)
        assert r4.shutdown_triggered == 0, "False E-stop across INT32_MAX -> INT32_MIN wraparound!"
        assert r4.peak_follow_err_um < 300.0, f"Follow error spike ({r4.peak_follow_err_um:.1f} um) across wraparound!"
        assert r4.max_abs_trq_ff <= ff_on[4], "FF torque spike across 32-bit wraparound!"
        if verbose:
            print(
                f"  [PASS] 4. 32-bit INT32_MAX->INT32_MIN wraparound (pos_offset=-500): "
                f"zero jump, follow={r4.peak_follow_err_um:.1f}um, corner={r4.corner_rounding_um:.1f}um"
            )

        # 5. 1x/rev Anti-Phase Pulley Runout Immunity (Hardened 2 Hz vs Raw 8 Hz baseline)
        r5_raw = _call(fault_mode=0, eq_p=eq_base, hg=(0, 0, 0), zoh=0, ff_p=ts.calc_feedforward_params(1000), bq_c=lpf_q29)
        r5_hard = _call(fault_mode=0, eq_p=eq_hard, hg=hard_g, zoh=1, ff_p=ts.calc_feedforward_params(1000), bq_c=lpf_q29)
        # True static mismatch is -120 um; raw 8 Hz overshoots past -150 um chasing runout,
        # while hardened never overshoots past -120 um and cuts RMS fighting significantly.
        assert r5_raw.final_trim_um < -140.0, f"Expected raw 8 Hz runout overshoot, got {r5_raw.final_trim_um}"
        assert r5_hard.final_trim_um > -120.0, f"Hardened equalizer overshot true static offset: {r5_hard.final_trim_um}"
        assert r5_hard.rms_fight_ma < r5_raw.rms_fight_ma - 60.0
        if verbose:
            print(
                f"  [PASS] 5. 1x/rev runout immunity: raw 8 Hz overshot to {r5_raw.final_trim_um:+.1f}um "
                f"(RMS={r5_raw.rms_fight_ma:.1f}mA) vs hardened {r5_hard.final_trim_um:+.1f}um "
                f"(RMS={r5_hard.rms_fight_ma:.1f}mA, frozen={r5_hard.eq_frozen_count} ticks)"
            )

        # 6. Sustained Torque-Divergence Guard (1.2 mm pulley slip @ t=0.40s -> <10mm follow err, zero false trips normally)
        div_lsb, div_ticks = ts.calc_divergence_guard_params(1000, divergence_ma=1500.0, divergence_ms=150.0)
        r6_normal = _call(fault_mode=0, div_lsb=div_lsb, div_ticks=div_ticks)
        assert r6_normal.shutdown_triggered == 0, "Torque-divergence guard false-tripped during normal 50k accel print!"
        r6_slip = _call(fault_mode=5, div_lsb=div_lsb, div_ticks=div_ticks)
        slip_ms = (r6_slip.shutdown_step - int(0.40 * 25000)) * 0.04
        assert r6_slip.shutdown_triggered == 1, "Torque-divergence guard failed to trip on 1.2 mm pulley slip!"
        assert 145.0 <= slip_ms <= 220.0, f"Unexpected divergence trip latency {slip_ms:.1f} ms"
        if verbose:
            print(
                f"  [PASS] 6. Zero-SPI torque-divergence guard (1500 mA / 150 ms): "
                f"0 false trips on 50k accel, tripped in {slip_ms:.1f} ms on 1.2 mm pulley slip"
            )
        return True
    finally:
        if own_tmp is not None:
            own_tmp.cleanup()


def run_recommend_advisor(args, hw_specs=None):
    """Compute ready-to-paste printer.cfg values for the user's machine parameters."""
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs(motor_id=getattr(args, "motor", DEFAULT_MOTOR_ID))
    _, bq, ts = _load_kalico_modules()
    rot_mm = float(args.pulley) * hw_specs["belt_pitch_mm"]
    aff_avg = _calc_analytical_accel_ff_ma(0.5 * (args.mass_x + args.mass_y), rot_mm, hw_specs=hw_specs)
    f_notch = round(0.5 * (args.freq_x + args.freq_y), 1)
    q_notch, depth_db = 1.8, -12.0
    a1, a2, _, b0, b1, b2 = bq.biquad_tmc(*bq.biquad_notch_depth(25000.0, f_notch, q_notch, depth_db))
    metrics = bq.validate_tmc_biquad_q29(a1, a2, b0, b1, b2)

    r_p = (rot_mm * 1e-3) / (2.0 * math.pi)
    npp = hw_specs["n_pole_pairs"]
    R = hw_specs["phase_resistance_ohm"]
    L = hw_specs["phase_inductance_h"]
    kt = hw_specs["kt_nm_per_a"]
    w_e = npp * ((args.max_speed * 1e-3) / r_p)
    vdq_35 = math.hypot(w_e * L * 3.5, R * 3.5 + w_e * (kt / npp))
    v_eff = 48.0 * (31440.0 / 32768.0)

    print("\n[SUITE 5] RECOMMENDED PRINTER.CFG TUNING ADVISOR")
    print(f"  Machine: {args.pulley}T pulley ({rot_mm:.0f} mm/rev), m_x={args.mass_x} kg @ {args.freq_x} Hz, "
          f"m_y={args.mass_y} kg @ {args.freq_y} Hz, max_speed={args.max_speed:.0f} mm/s")
    print(f"  48 V Bus @ {args.max_speed:.0f} mm/s & 3.5 A burst: |V_dq| = {vdq_35:.2f} V / {v_eff:.2f} V "
          f"({'OK' if vdq_35 <= v_eff else 'OVER BUS LIMIT -> consider 24T pulley or lower speed'})")
    print(f"  BIQUAD_T Notch ({f_notch} Hz, Q={q_notch}, {depth_db} dB @ 25 kHz): Q3.29 VALID "
          f"(r_max={metrics['r_max']:.6f}, dc_err={metrics['dc_err']:.2e}, |1/A|_inf={metrics['pole_gain_inf']:.0f})")
    print(f"\n  # Suggested A/B bring-up macros for your machine:")
    print(f"  AWD_STAGE_2_EQUALIZER PRESET=hardened")
    print(f"  AWD_STAGE_3_BIQUAD_NOTCH FREQ={f_notch} Q={q_notch} DEPTH_DB={depth_db}")
    print(f"  AWD_STAGE_4_FLATNESS_ZVD FREQ_X={args.freq_x} FREQ_Y={args.freq_y} ZETA_X={args.zeta_x} ZETA_Y={args.zeta_y}")
    print(f"  AWD_STAGE_5_FEEDFORWARD VEL_FF=1.0 ACCEL_FF={aff_avg:.1f} FF_LPF_HZ=150 FF_MAX_MA=1500")


def main():
    p = argparse.ArgumentParser(description="Coupled AWD CoreXY + C-in-the-Loop Simulator")
    p.add_argument("--1d", dest="run_1d", action="store_true", help="Run 1-axis loop benchmark")
    p.add_argument("--2d", dest="run_2d", action="store_true", help="Run 4-motor 2-axis CoreXY benchmark")
    p.add_argument("--bus", action="store_true", help="Run 48 V 20T vs 24T saturation analysis")
    p.add_argument("--faults", action="store_true", help="Run 5 C-ISR fault-injection checks")
    p.add_argument("--recommend", action="store_true", help="Print tuned printer.cfg recommendations")
    p.add_argument("--pulley", type=int, choices=(20, 24), default=20, help="Pulley tooth count (20 or 24)")
    p.add_argument("--motor", type=str, default=DEFAULT_MOTOR_ID,
                   help=f"PrintDB motor record ID (default: {DEFAULT_MOTOR_ID})")
    p.add_argument("--speed", type=float, default=300.0, help="Test cruise speed (mm/s)")
    p.add_argument("--accel", type=float, default=50000.0, help="Test acceleration (mm/s^2)")
    p.add_argument("--mass-x", type=float, default=0.35, help="Toolhead mass on X (kg)")
    p.add_argument("--mass-y", type=float, default=0.95, help="Toolhead + X-beam mass on Y (kg)")
    p.add_argument("--freq-x", type=float, default=125.0, help="Locked-rotor X belt freq (Hz)")
    p.add_argument("--freq-y", type=float, default=95.0, help="Locked-rotor Y belt freq (Hz)")
    p.add_argument("--zeta-x", type=float, default=0.05, help="Measured X damping ratio")
    p.add_argument("--zeta-y", type=float, default=0.05, help="Measured Y damping ratio")
    p.add_argument("--max-speed", type=float, default=800.0, help="Target peak speed for 48 V check (mm/s)")
    args = p.parse_args()

    hw_specs = load_printdb_hardware_specs(motor_id=args.motor)
    run_all = not (args.run_1d or args.run_2d or args.bus or args.faults or args.recommend)
    rot_mm = float(args.pulley) * hw_specs["belt_pitch_mm"]
    sd, bq, ts = _load_kalico_modules()

    needs_c = run_all or args.run_1d or args.run_2d or args.faults
    if needs_c:
        with tempfile.TemporaryDirectory() as tmp:
            lib = _compile_sim_library(pathlib.Path(tmp))
            if run_all or args.run_1d:
                run_suite_1d(lib, sd, bq, ts, rot_mm, args.speed, args.accel, hw_specs=hw_specs)
            if run_all or args.run_2d:
                run_suite_2d(
                    lib, sd, bq, ts, rot_mm, args.speed, args.accel,
                    args.mass_x, args.mass_y, args.freq_x, args.freq_y, hw_specs=hw_specs,
                )
            if run_all or args.bus:
                run_suite_bus_48v(hw_specs=hw_specs)
            if run_all or args.faults:
                run_fault_injection_suite(lib=lib, verbose=True, hw_specs=hw_specs)
            if run_all or args.recommend:
                run_recommend_advisor(args, hw_specs=hw_specs)
    else:
        if args.bus:
            run_suite_bus_48v(hw_specs=hw_specs)
        if args.recommend:
            run_recommend_advisor(args, hw_specs=hw_specs)


if __name__ == "__main__":
    main()
