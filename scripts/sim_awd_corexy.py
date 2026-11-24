#!/usr/bin/env python3
"""Coupled AWD CoreXY Physics + Real C Firmware-in-the-Loop Simulator.

Simulates a single AWD CoreXY belt loop (Leader A1 + Follower A2 + flexible
2GT belt + toolhead carriage) at the true TMC4671 25 kHz PWM loop rate while
executing:
  1. Kalico's real compiled ``klippy/chelper/integrate.c`` smoother engine
     (``smooth_mzv``, ``smooth_flatness``, ``smooth_flatness_zvd``)
  2. Kalico's real compiled ``src/tmc4671_sync.c`` ``TIM6_DAC_IRQHandler``
     (``position_equalizer``, LPF, vel/accel freeze, ZOH lead, 0x67/0x65 FF)
  3. Quantized TMC4671 Q3.29 ``BIQUAD_T`` filter (1200 Hz LPF vs. -12 dB notch)
  4. Realistic mechanical imperfections:
     - 0.12 mm initial static belt/coupler offset mismatch between A1 & A2
     - +/-0.05 mm anti-phase 1x/rev pulley eccentricity (runout)
     - +/-12.3% bed-center vs. bed-corner belt resonance shift

Usage:
    python3 scripts/sim_awd_corexy.py
"""

import ctypes
import importlib
import math
import pathlib
import subprocess
import sys
import tempfile
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]


def _load_kalico_modules():
    """Import shaper_defs, tmc4671_biquad, and tmc4671_sync without full Klipper."""
    extras_dir = str(REPO_ROOT / "klippy" / "extras")
    extras_pkg = types.ModuleType("extras")
    extras_pkg.__path__ = [extras_dir]
    sys.modules.setdefault("extras", extras_pkg)
    sd = importlib.import_module("extras.shaper_defs")
    bq = importlib.import_module("extras.tmc4671_biquad")
    ts = importlib.import_module("extras.tmc4671_sync")
    return sd, bq, ts


def _compile_sim_library(tmp_dir: pathlib.Path) -> ctypes.CDLL:
    """Compile real integrate.c + real tmc4671_sync.c + 25 kHz coupled 3-DOF plant."""
    chelper_dir = REPO_ROOT / "klippy" / "chelper"
    sync_c = REPO_ROOT / "src" / "tmc4671_sync.c"
    sync_c_copy = tmp_dir / "tmc4671_sync_sim.c"
    sync_c_copy.write_text(sync_c.read_text())

    (tmp_dir / "board").mkdir()
    (tmp_dir / "stm32").mkdir()
    (tmp_dir / "generic").mkdir()

    (tmp_dir / "autoconf.h").write_text(
        "#define CONFIG_MACH_STM32H7 1\n"
        "#define CONFIG_CLOCK_FREQ 480000000u\n"
    )
    (tmp_dir / "basecmd.h").write_text(
        "#include <stdint.h>\n"
        "void *oid_alloc(uint8_t oid, void *type, uint16_t size);\n"
        "void *oid_lookup(uint8_t oid, void *type);\n"
    )
    (tmp_dir / "command.h").write_text(
        "#define DECL_COMMAND(fn, msg)\n"
        "#define DECL_SHUTDOWN(fn)\n"
        "static inline void sendf(const char *fmt, ...) { (void)fmt; }\n"
    )
    (tmp_dir / "sched.h").write_text(
        "extern int sim_shutdown_triggered;\n"
        "static inline void try_shutdown(const char *msg) { (void)msg; sim_shutdown_triggered = 1; }\n"
    )
    (tmp_dir / "spicmds.h").write_text(
        "#pragma once\n#include <stdint.h>\n"
        "struct spidev_s { int id; };\n"
        "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
        "void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *data);\n"
        "void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *data);\n"
    )
    (tmp_dir / "board" / "misc.h").write_text(
        "#include <stdint.h>\n"
        "static inline uint32_t timer_read_time(void) { return 0; }\n"
    )
    (tmp_dir / "byteorder.h").write_text(
        "#include <stdint.h>\n"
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
        "static inline void armcm_enable_irq(void (*fn)(void), int irq, int prio) "
        "{ (void)fn; (void)irq; (void)prio; }\n"
    )

    sim_c = tmp_dir / "sim_engine.c"
    sim_c.write_text(f"""
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "integrate.h"
#include "trapq.h"
#include "spicmds.h"

volatile uint8_t kalico_spi_active = 0;
int sim_shutdown_triggered = 0;

static struct spidev_s spi_l = {{ 1 }}, spi_f = {{ 2 }};
static void *oid_slots[16];

void *oid_alloc(uint8_t oid, void *t, uint16_t sz) {{
    (void)t;
    free(oid_slots[oid]);
    oid_slots[oid] = calloc(1, sz);
    return oid_slots[oid];
}}
void *oid_lookup(uint8_t oid, void *t) {{ (void)t; return oid_slots[oid]; }}
struct spidev_s *spidev_oid_lookup(uint8_t oid) {{ return oid == 1 ? &spi_l : &spi_f; }}

// Virtual TMC4671 registers for Leader (0) and Follower (1)
typedef struct {{
    int32_t pos_target;     // 0x68 (counts, 65536/rev)
    int32_t pos_actual;     // 0x6B (counts)
    int32_t vel_offset;     // 0x67 (mechanical RPM)
    int16_t torque_target;  // 0x64 upper 16 bits (LSB)
    int16_t torque_offset;  // 0x65 upper 16 bits (LSB)
    uint8_t mode_motion;    // 0x63
    // Quantized Q3.29 BIQUAD_T state (Direct Form I)
    double x1, x2, y1, y2;
}} VirtualTMC;

static VirtualTMC vtmc[2];

static uint32_t to_be32(uint32_t x) {{
    return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8)
           | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);
}}

void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {{
    VirtualTMC *m = &vtmc[spi->id == 1 ? 0 : 1];
    uint32_t v = 0;
    if (d[0] == 0x68) v = (uint32_t)m->pos_target;
    else if (d[0] == 0x6B) v = (uint32_t)m->pos_actual;
    else if (d[0] == 0x63) v = (uint32_t)m->mode_motion;
    else if (d[0] == 0x64) v = ((uint32_t)(uint16_t)m->torque_target) << 16;
    uint32_t be = to_be32(v);
    memcpy(&d[1], &be, 4);
}}

void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {{
    (void)rx; (void)len;
    VirtualTMC *m = &vtmc[spi->id == 1 ? 0 : 1];
    uint32_t raw;
    memcpy(&raw, &d[1], 4);
    uint32_t v = to_be32(raw);
    if (d[0] == 0xE8) m->pos_target = (int32_t)v;
    else if (d[0] == 0xE7) m->vel_offset = (int32_t)v;
    else if (d[0] == 0xE5) m->torque_offset = (int16_t)(v >> 16);
    else if (d[0] == 0xE4) m->torque_target = (int16_t)(v >> 16);
}}

#include "stm32/internal.h"
RCC_TypeDef mock_rcc;
TIM_TypeDef mock_tim6;
#include "tmc4671_sync_sim.c"

typedef struct {{
    double peak_fight_ma;
    double rms_fight_ma;
    double dc_fight_end_ma;
    double peak_follow_err_um;
    double corner_rounding_um;
    double post_corner_ring_um;
    double final_trim_um;
    int eq_frozen_count;
    int shutdown_triggered;
}} SimResult;

// Evaluate piecewise-quadratic trajectory over a small move array via integrate.c
static double eval_smoothed_pos(const struct smoother *sm, const struct move *moves,
                                int n_moves, double t_query) {{
    double t0 = t_query + sm->t_offs;
    double t_start = t0 - sm->hst;
    double t_end = t0 + sm->hst;
    double acc = 0.0;
    for (int i = 0; i < n_moves; i++) {{
        double ms = moves[i].print_time;
        double me = ms + moves[i].move_t;
        double lo = t_start > ms ? t_start : ms;
        double hi = t_end < me ? t_end : me;
        if (hi <= lo) continue;
        // Integration variable u = t0 - t -> u in [t0 - hi, t0 - lo]
        smoother_antiderivatives a1 = calc_antiderivatives(sm, t0 - hi);
        smoother_antiderivatives a2 = calc_antiderivatives(sm, t0 - lo);
        smoother_antiderivatives diff = diff_antiderivatives(&a1, &a2);
        acc += integrate_move(&moves[i], 'x', moves[i].start_pos.x, t0 - ms, &diff);
    }}
    return acc;
}}

static double eval_raw_pos(const struct move *moves, int n_moves, double t_query) {{
    for (int i = 0; i < n_moves; i++) {{
        double ms = moves[i].print_time;
        double me = ms + moves[i].move_t;
        if (t_query >= ms && t_query <= me) {{
            double dt = t_query - ms;
            return moves[i].start_pos.x
                   + (moves[i].start_v + moves[i].half_accel * dt) * dt;
        }}
    }}
    const struct move *last = &moves[n_moves - 1];
    double dt = last->move_t;
    return last->start_pos.x + (last->start_v + last->half_accel * dt) * dt;
}}

static double run_biquad_q29(VirtualTMC *m, double x,
                             int32_t a1, int32_t a2, int32_t b0, int32_t b1, int32_t b2) {{
    const double invS = 1.0 / 536870912.0; // 2^-29
    double y = ((double)b0 * x + (double)b1 * m->x1 + (double)b2 * m->x2
                + (double)a1 * m->y1 + (double)a2 * m->y2) * invS;
    m->x2 = m->x1; m->x1 = x;
    m->y2 = m->y1; m->y1 = y;
    return y;
}}

void run_awd_simulation(
    // Smoother coeffs (unnormalized ascending) & smooth_time
    int sm_n, const double *sm_a, double sm_t,
    // Sync & equalizer config
    int enable_sync,
    uint32_t eq_gain_q16, uint16_t eq_deadband, int32_t max_trim,
    uint16_t eq_lpf_alpha_q16, uint32_t eq_freeze_vel, uint32_t eq_freeze_accel,
    uint8_t eq_zoh_lead,
    // Feedforward config
    uint32_t ff_vel_gain_q16, uint32_t ff_accel_gain_q16,
    uint16_t ff_accel_lpf_alpha_q16, int32_t ff_max_vel, uint16_t ff_max_torque_lsb,
    // TMC4671 Q3.29 BIQUAD_T coefficients
    int32_t bq_a1, int32_t bq_a2, int32_t bq_b0, int32_t bq_b1, int32_t bq_b2,
    // Plant perturbations
    double plant_freq_hz, double plant_zeta,
    double static_offset_mm, double runout_amp_mm,
    SimResult *out)
{{
    memset(out, 0, sizeof(*out));
    memset(vtmc, 0, sizeof(vtmc));
    sim_shutdown_triggered = 0;

    struct smoother sm;
    if (init_smoother(sm_n, sm_a, sm_t, &sm) != 0) {{
        out->shutdown_triggered = -1;
        return;
    }}

    // Build a realistic 0.90 s CoreXY maneuver (mm, s):
    //   0.00 - 0.35 s: idle dwell at 0 mm (lets 2 Hz equalizer converge against 0.12 mm mismatch)
    //   0.35 - 0.356 s: accel +50,000 mm/s^2 -> +300 mm/s
    //   0.356 - 0.506 s: cruise +300 mm/s (45 mm = >1.1 pulley revs -> excites 1x/rev runout)
    //   0.506 - 0.518 s: sharp 180-deg reversal at -50,000 mm/s^2 (+300 -> -300 mm/s)
    //   0.518 - 0.598 s: cruise -300 mm/s
    //   0.598 - 0.604 s: decel +50,000 mm/s^2 -> 0 mm/s
    //   0.604 - 0.900 s: settle & measure post-move belt ringing + final DC fighting current
    struct move moves[8];
    memset(moves, 0, sizeof(moves));
    double a = 50000.0, v = 300.0, t_acc = v / a; // 0.006 s
    double x = 0.0, t = 0.0;
    moves[0].print_time = -0.10; moves[0].move_t = 0.45; moves[0].start_pos.x = 0.0; moves[0].start_v = 0.0; moves[0].half_accel = 0.0; moves[0].axes_r.x = 1.0;
    t = 0.35;
    // 1: accel to +v
    moves[1].print_time = t; moves[1].move_t = t_acc; moves[1].start_pos.x = x; moves[1].start_v = 0.0; moves[1].half_accel = 0.5 * a; moves[1].axes_r.x = 1.0;
    x += 0.5 * a * t_acc * t_acc; t += t_acc;
    // 2: cruise +v for 0.15 s (45 mm)
    moves[2].print_time = t; moves[2].move_t = 0.15; moves[2].start_pos.x = x; moves[2].start_v = v; moves[2].half_accel = 0.0; moves[2].axes_r.x = 1.0;
    x += v * 0.15; t += 0.15;
    // 3: decel to 0 (first half of reversal corner)
    moves[3].print_time = t; moves[3].move_t = t_acc; moves[3].start_pos.x = x; moves[3].start_v = v; moves[3].half_accel = -0.5 * a; moves[3].axes_r.x = 1.0;
    x += v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
    double corner_peak_t = t;
    double corner_peak_x = x;
    // 4: accel to -v (second half of reversal corner)
    moves[4].print_time = t; moves[4].move_t = t_acc; moves[4].start_pos.x = x; moves[4].start_v = 0.0; moves[4].half_accel = -0.5 * a; moves[4].axes_r.x = 1.0;
    x -= 0.5 * a * t_acc * t_acc; t += t_acc;
    // 5: cruise -v for 0.08 s
    moves[5].print_time = t; moves[5].move_t = 0.08; moves[5].start_pos.x = x; moves[5].start_v = -v; moves[5].half_accel = 0.0; moves[5].axes_r.x = 1.0;
    x -= v * 0.08; t += 0.08;
    // 6: decel to 0
    moves[6].print_time = t; moves[6].move_t = t_acc; moves[6].start_pos.x = x; moves[6].start_v = -v; moves[6].half_accel = 0.5 * a; moves[6].axes_r.x = 1.0;
    x -= v * t_acc - 0.5 * a * t_acc * t_acc; t += t_acc;
    double settle_start_t = t;
    double final_x = x;
    // 7: long dwell to end + padding
    moves[7].print_time = t; moves[7].move_t = 0.45; moves[7].start_pos.x = x; moves[7].start_v = 0.0; moves[7].half_accel = 0.0; moves[7].axes_r.x = 1.0;

    // Physical constants: Ouroboros 20T AWD CoreXY loop
    const double rot_dist_mm = 40.0;
    const double r_p = (rot_dist_mm * 1e-3) / (2.0 * M_PI); // 6.3662 mm pulley radius
    const double counts_per_mm = 65536.0 / rot_dist_mm;     // 1638.4 cnt/mm
    const double ma_per_lsb = 1.272;
    const double kt = 0.22;         // N*m / A
    const double j_motor = 8.2e-6;  // kg*m^2 (82 g*cm^2)
    const double m_head = 0.50;     // kg reflected effective carriage mass on Loop A
    const double omega_b = 2.0 * M_PI * plant_freq_hz;
    // Two parallel belt spans (each half of total stiffness k_total = m_head * omega_b^2)
    const double k_half = 0.5 * m_head * omega_b * omega_b;
    const double c_half = 0.5 * (2.0 * plant_zeta * omega_b * m_head);

    // TMC4671 servo gains (I=0 outer loops, matched to realistic Ouroboros tuning)
    // Pos P: 25 Hz position loop bandwidth -> 2*pi*25 * (60/65536) = 0.1438 RPM/cnt
    const double kp_pos_rpm_per_cnt = 2.0 * M_PI * 25.0 * (60.0 / 65536.0);
    // Vel P: ~140 Hz velocity bandwidth on effective inertia -> ~15.5 LSB/RPM
    const double kp_vel_lsb_per_rpm = 16.0;
    const double i_max_lsb = 2750.0; // 3.5 A burst
    // FOC current loop 1.3 kHz BW first-order lag
    const double dt = 1.0 / 25000.0; // 40 us PWM step
    const double i_alpha = 1.0 - exp(-2.0 * M_PI * 1300.0 * dt);

    // Mechanical state in meters (xL, xF = pulley linear travel; xH = toolhead)
    // Static mismatch: Follower belt starts pre-tensioned/offset by static_offset_mm
    double xL = 0.0, vL = 0.0, iL_lsb = 0.0;
    double xF = 0.0, vF = 0.0, iF_lsb = 0.0;
    double xH = 0.5 * (static_offset_mm * 1e-3), vH = 0.0;
    const double static_off_m = static_offset_mm * 1e-3;
    const double runout_m = runout_amp_mm * 1e-3;

    vtmc[0].mode_motion = 3;
    vtmc[1].mode_motion = 3;

    if (enable_sync) {{
        uint32_t cfg[9] = {{ 1, 1, 2, 2, 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim, 0 }};
        command_config_tmc4671_sync(cfg);
        uint32_t ceq[8] = {{ 1, eq_gain_q16, eq_deadband, (uint32_t)max_trim,
                             eq_lpf_alpha_q16, eq_freeze_vel, eq_freeze_accel, eq_zoh_lead }};
        command_tmc4671_sync_config_eq(ceq);
        uint32_t cff[6] = {{ 1, ff_vel_gain_q16, ff_accel_gain_q16, ff_accel_lpf_alpha_q16,
                             (uint32_t)ff_max_vel, ff_max_torque_lsb }};
        command_tmc4671_sync_config_ff(cff);
        uint32_t st[4] = {{ 1, 0, 480000, 0 }}; // 1 kHz TIM6
        command_tmc4671_sync_start(st);
    }}

    const int total_steps = (int)(0.90 / dt); // 22,500 steps @ 25 kHz
    double max_nozzle_x = -1e9;
    double sum_sq_fight = 0.0;
    int fight_samples = 0;
    double ring_min_x = 1e9, ring_max_x = -1e9;

    for (int step = 0; step < total_steps; step++) {{
        double t_now = step * dt;
        double cmd_mm = eval_smoothed_pos(&sm, moves, 8, t_now);
        int32_t cmd_cnt = (int32_t)llround(cmd_mm * counts_per_mm);

        // Hardware STEP/DIR drives Leader 0x68 continuously; if sync disabled,
        // host STEP/DIR drives Follower 0x68 identically (standard un-equalized AWD).
        vtmc[0].pos_target = cmd_cnt;
        if (!enable_sync)
            vtmc[1].pos_target = cmd_cnt;

        vtmc[0].pos_actual = (int32_t)llround((xL * 1e3) * counts_per_mm);
        vtmc[1].pos_actual = (int32_t)llround((xF * 1e3) * counts_per_mm);

        // Fire real STM32H7 TIM6_DAC_IRQHandler at 1 kHz (every 25 PWM ticks)
        if (enable_sync && (step % 25 == 0)) {{
            mock_tim6.SR = 1;
            TIM6_DAC_IRQHandler();
        }}

        // Run TMC4671 cascaded Pos P -> Vel P -> BIQUAD_T -> Current loop on both motors
        double v_rpm[2] = {{ (vL / (rot_dist_mm * 1e-3)) * 60.0,
                             (vF / (rot_dist_mm * 1e-3)) * 60.0 }};
        double *i_ptr[2] = {{ &iL_lsb, &iF_lsb }};
        for (int m = 0; m < 2; m++) {{
            int32_t perr = (int32_t)((uint32_t)vtmc[m].pos_target - (uint32_t)vtmc[m].pos_actual);
            double v_cmd = (double)perr * kp_pos_rpm_per_cnt + (double)vtmc[m].vel_offset;
            double t_raw = (v_cmd - v_rpm[m]) * kp_vel_lsb_per_rpm;
            double t_filt = run_biquad_q29(&vtmc[m], t_raw, bq_a1, bq_a2, bq_b0, bq_b1, bq_b2);
            double t_cmd = t_filt + (double)vtmc[m].torque_offset;
            if (t_cmd > i_max_lsb) t_cmd = i_max_lsb;
            else if (t_cmd < -i_max_lsb) t_cmd = -i_max_lsb;
            vtmc[m].torque_target = (int16_t)llround(t_cmd);
            *i_ptr[m] += (t_cmd - *i_ptr[m]) * i_alpha;
        }}

        // Coupled 3-DOF plant dynamics (anti-phase 1x/rev pulley runout + static offset)
        double thetaL = xL / r_p;
        double thetaF = xF / r_p;
        double belt_L = xL + runout_m * sin(thetaL);
        double belt_F = xF + static_off_m - runout_m * sin(thetaF);
        double v_belt_L = vL + (runout_m / r_p) * cos(thetaL) * vL;
        double v_belt_F = vF - (runout_m / r_p) * cos(thetaF) * vF;

        // Belt tension forces pulling toolhead
        double F_L = k_half * (belt_L - xH) + c_half * (v_belt_L - vH);
        double F_F = k_half * (belt_F - xH) + c_half * (v_belt_F - vH);

        // Motor electromagnetic force at pulley rim (F = (I * Kt) / r_p) + light viscous damping
        double F_em_L = (iL_lsb * ma_per_lsb * 1e-3) * kt / r_p;
        double F_em_F = (iF_lsb * ma_per_lsb * 1e-3) * kt / r_p;
        double m_rot = j_motor / (r_p * r_p); // ~0.202 kg equivalent rim mass

        double aL = (F_em_L - F_L - 0.15 * vL) / m_rot;
        double aF = (F_em_F - F_F - 0.15 * vF) / m_rot;
        double aH = (F_L + F_F) / m_head;

        // Symplectic Euler integration at 25 kHz (40 us step -> ~200 steps per belt period)
        vL += aL * dt; xL += vL * dt;
        vF += aF * dt; xF += vF * dt;
        vH += aH * dt; xH += vH * dt;

        // Telemetry & metrics
        if (t_now >= 0.33) {{ // after initial idle dwell
            double fight_ma = fabs(iL_lsb - iF_lsb) * ma_per_lsb;
            if (fight_ma > out->peak_fight_ma) out->peak_fight_ma = fight_ma;
            sum_sq_fight += fight_ma * fight_ma;
            fight_samples++;
        }}
        if (t_now >= 0.35 && t_now <= settle_start_t) {{
            double ferr_um = fabs((xL * 1e3) - cmd_mm) * 1e3;
            if (ferr_um > out->peak_follow_err_um) out->peak_follow_err_um = ferr_um;
        }}
        if (t_now >= corner_peak_t - 0.015 && t_now <= corner_peak_t + 0.015) {{
            double nx = (xH - 0.5 * static_off_m) * 1e3;
            if (nx > max_nozzle_x) max_nozzle_x = nx;
        }}
        // Measure peak-to-peak elastic belt oscillation after smoother window exits
        if (t_now >= settle_start_t + sm.hst + 0.002 && t_now <= settle_start_t + 0.080) {{
            double nx = xH * 1e3;
            if (nx < ring_min_x) ring_min_x = nx;
            if (nx > ring_max_x) ring_max_x = nx;
        }}
        if (step == total_steps - 1) {{
            out->dc_fight_end_ma = fabs(iL_lsb - iF_lsb) * ma_per_lsb;
        }}
    }}

    out->rms_fight_ma = fight_samples > 0 ? sqrt(sum_sq_fight / fight_samples) : 0.0;
    out->corner_rounding_um = fabs(corner_peak_x - max_nozzle_x) * 1e3;
    out->post_corner_ring_um = (ring_max_x > ring_min_x) ? 0.5 * (ring_max_x - ring_min_x) * 1e3 : 0.0;
    (void)final_x;
    if (enable_sync && sync_global) {{
        out->final_trim_um = ((double)sync_global->trim_counts / counts_per_mm) * 1e3;
        out->eq_frozen_count = (int)sync_global->eq_frozen_count;
    }}
    out->shutdown_triggered = sim_shutdown_triggered;
}}
""")

    so_path = tmp_dir / "libsim_awd.so"
    subprocess.run(
        [
            "gcc", "-shared", "-fPIC", "-O2",
            "-Wall", "-Wextra", "-Wno-unused-function", "-Wno-pointer-to-int-cast",
            "-Wno-sign-compare",
            f"-I{chelper_dir}", f"-I{tmp_dir}",
            str(chelper_dir / "integrate.c"),
            str(sim_c),
            "-lm", "-o", str(so_path),
        ],
        check=True,
    )
    return ctypes.CDLL(str(so_path))


class SimResult(ctypes.Structure):
    _fields_ = [
        ("peak_fight_ma", ctypes.c_double),
        ("rms_fight_ma", ctypes.c_double),
        ("dc_fight_end_ma", ctypes.c_double),
        ("peak_follow_err_um", ctypes.c_double),
        ("corner_rounding_um", ctypes.c_double),
        ("post_corner_ring_um", ctypes.c_double),
        ("final_trim_um", ctypes.c_double),
        ("eq_frozen_count", ctypes.c_int),
        ("shutdown_triggered", ctypes.c_int),
    ]


def run_benchmark():
    sd, bq, ts = _load_kalico_modules()
    f_tuned = 120.0
    zeta_tuned = 0.05
    fs_pwm = 25000.0

    lpf_q29 = bq.biquad_tmc(*bq.biquad_lpf(fs_pwm, 1200.0, 0.707))
    notch_q29 = bq.biquad_tmc(*bq.biquad_notch_depth(fs_pwm, f_tuned, 2.0, -12.0))
    bq.validate_tmc_biquad_q29(
        notch_q29[0], notch_q29[1], notch_q29[3], notch_q29[4], notch_q29[5]
    )

    mzv = sd.get_mzv_smoother(f_tuned, zeta_tuned, normalize_coeffs=False)
    flat = sd.get_flatness_smoother(f_tuned, zeta_tuned, normalize_coeffs=False)
    flat_zvd = sd.get_flatness_zvd_smoother(f_tuned, zeta_tuned, normalize_coeffs=False)

    eq_base = ts.calc_equalizer_params(1000, bandwidth_hz=8.0)
    eq_hard = ts.calc_equalizer_params(1000, bandwidth_hz=2.0)
    hard_guards = ts.calc_equalizer_hardening_params(
        1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0
    )
    ff_off = ts.calc_feedforward_params(1000)
    ff_on = ts.calc_feedforward_params(
        1000, vel_gain=1.0, accel_ma_per_m_s2=10.0, accel_lpf_hz=150.0, max_torque_ma=1500.0
    )

    stages = [
        ("Stage 0: Stock (no sync, LPF, smooth_mzv)",
         mzv, 0, (0, 0, 500), (0, 0, 0), 0, ff_off, lpf_q29),
        ("Stage 1: Mirror only (trim=0, zoh=0)",
         mzv, 1, (0, 0, 500), (0, 0, 0), 0, ff_off, lpf_q29),
        ("Stage 2a: Raw 8 Hz eq (baseline, chases runout)",
         mzv, 1, eq_base, (0, 0, 0), 0, ff_off, lpf_q29),
        ("Stage 2b: Hardened 2 Hz eq + LPF + freeze + ZOH",
         mzv, 1, eq_hard, hard_guards, 1, ff_off, lpf_q29),
        ("Stage 3: + BIQUAD_T -12 dB notch (Q=2.0)",
         mzv, 1, eq_hard, hard_guards, 1, ff_off, notch_q29),
        ("Stage 3b: + Symmetric 0x67/0x65 FF + smooth_mzv",
         mzv, 1, eq_hard, hard_guards, 1, ff_on, notch_q29),
        ("Stage 4a: + Symmetric FF + smooth_flatness",
         flat, 1, eq_hard, hard_guards, 1, ff_on, notch_q29),
        ("Stage 4b: + Symmetric FF + smooth_flatness_zvd",
         flat_zvd, 1, eq_hard, hard_guards, 1, ff_on, notch_q29),
    ]

    with tempfile.TemporaryDirectory() as tmp:
        lib = _compile_sim_library(pathlib.Path(tmp))
        lib.run_awd_simulation.argtypes = [
            ctypes.c_int, ctypes.POINTER(ctypes.c_double), ctypes.c_double,
            ctypes.c_int,
            ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32,
            ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint8,
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32, ctypes.c_uint16,
            ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32, ctypes.c_int32,
            ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
            ctypes.POINTER(SimResult),
        ]

        for label, f_plant in [
            ("BED CENTER (f_plant = 120.0 Hz, exact match)", 120.0),
            ("BED CORNER (+12.3% shift, f_plant = 134.8 Hz)", 134.8),
            ("BED SHIFT  (-12.3% shift, f_plant = 105.2 Hz)", 105.2),
        ]:
            print(f"\n=== {label} ===")
            print(
                f"{'Stage':<50} | {'DC Fight':>8} | {'RMS Fgt':>8} | {'Follow':>8} | "
                f"{'Corner':>8} | {'Ring':>7} | {'Trim':>7} | {'Frz':>4}"
            )
            print("-" * 116)
            for name, (C, t_sm), en_sync, eq_p, hg, zoh, ff_p, bq_c in stages:
                arr = (ctypes.c_double * len(C))(*C)
                res = SimResult()
                lib.run_awd_simulation(
                    len(C), arr, t_sm,
                    en_sync,
                    eq_p[0], eq_p[1], eq_p[2],
                    hg[0], hg[1], hg[2], zoh,
                    ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
                    bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
                    f_plant, zeta_tuned, 0.12, 0.05,
                    ctypes.byref(res),
                )
                assert res.shutdown_triggered == 0, f"Unexpected E-stop in {name}"
                print(
                    f"{name:<50} | {res.dc_fight_end_ma:6.1f}mA | {res.rms_fight_ma:6.1f}mA | "
                    f"{res.peak_follow_err_um:6.1f}um | {res.corner_rounding_um:6.1f}um | "
                    f"{res.post_corner_ring_um:5.1f}um | {res.final_trim_um:+5.1f}um | {res.eq_frozen_count:4d}"
                )


if __name__ == "__main__":
    run_benchmark()
