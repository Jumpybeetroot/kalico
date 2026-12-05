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
  - ``--damping`` belt ring study (not part of the default run): ringdown fit of the existing
    cascade, observer-based damping injection, and planned-trajectory rotor recoil cancellation

Usage:
    python3 scripts/sim_awd_corexy.py                 # Run all suites
    python3 scripts/sim_awd_corexy.py --faults        # Run safety & fault-injection suite only
    python3 scripts/sim_awd_corexy.py --2d --pulley 24
    python3 scripts/sim_awd_corexy.py --recommend --pulley 24 --freq-x 128 --freq-y 98
    python3 scripts/sim_awd_corexy.py --damping       # Belt ring damping study only
    python3 scripts/sim_awd_corexy.py --paths         # Fine detail (whole 2D paths) against the
                                                      # toolhead-side recommendation
"""

import argparse
import copy
import ctypes
import hashlib
import importlib
import json
import math
import os
import pathlib
import subprocess
import sys
import tempfile
import types

REPO_ROOT = pathlib.Path(__file__).resolve().parents[1]

# Belt-frequency spread across an unmapped bed, as a +/- fraction: the default
# of --freq-spread and of the --machines / --chain / --paths suites. Kept equal
# to shaper_defs.DEFAULT_INVERSE_MODEL_FREQ_SPREAD, where the figures behind it
# are. The 1D / 2D / --damping benchmarks keep their fixed +/-12.3% corners.
SIM_BED_SPREAD = 0.05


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
        "extern uint32_t sim_clock;\n"
        "static inline uint32_t timer_read_time(void) { return sim_clock; }\n"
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
uint32_t sim_clock = 0;  // MCU clock seen by the firmware (480 MHz ticks)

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
    int16_t flux_offset;    // 0x65 lower 16 bits (LSB, <= 0 for field weakening)
    uint8_t mode_motion;    // 0x63
    double x1, x2, y1, y2;  // Quantized Q3.29 BIQUAD_T Direct Form I state
    int32_t max_abs_vel_ff;
    int16_t max_abs_trq_ff;
    int16_t max_abs_flux_ff;
    double damp_offset;     // --damping suite only: extra 0x65-path offset (LSB), 0 otherwise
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
        m->flux_offset = (int16_t)(v & 0xFFFFu);
        int16_t at = m->torque_offset < 0 ? (int16_t)(-m->torque_offset) : m->torque_offset;
        if (at > m->max_abs_trq_ff) m->max_abs_trq_ff = at;
        int16_t af = m->flux_offset < 0 ? (int16_t)(-m->flux_offset) : m->flux_offset;
        if (af > m->max_abs_flux_ff) m->max_abs_flux_ff = af;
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

// Compute 48 V DQ bus-limited q-axis current target from PrintDB motor specs
// with optional d-axis field-weakening current i_d_a (<= 0 opposes psi_f).
static double apply_48v_dq_bus_limit_id(double i_cmd_a, double i_d_a,
                                        double omega_mech_rad_s,
                                        double v_bus_eff, double R, double L,
                                        double npp, double kt, double *out_vdq) {
    const double psi_f = kt / npp;
    double we = npp * omega_mech_rad_s;
    double eq = we * (psi_f + L * i_d_a);
    double d0 = R * i_d_a;
    double vq = R * i_cmd_a + eq;
    double vd = d0 - we * L * i_cmd_a;
    double vdq = hypot(vd, vq);
    if (out_vdq) *out_vdq = vdq;
    if (vdq <= v_bus_eff)
        return i_cmd_a;
    // Exact quadratic clamp on i_q along v_d^2 + v_q^2 = v_bus_eff^2:
    // (R^2 + (we*L)^2)*i_q^2 + 2*R*we*psi_f*i_q + (eq^2 + d0^2 - v_bus_eff^2) = 0
    // (the cross-terms +2*R*we*L*i_d and -2*we*L*R*i_d cancel identically).
    double A = R * R + (we * L) * (we * L);
    double B = 2.0 * R * we * psi_f;
    double C = eq * eq + d0 * d0 - v_bus_eff * v_bus_eff;
    double disc = B * B - 4.0 * A * C;
    if (disc <= 0.0) return 0.0;
    double sq = sqrt(disc);
    double i_pos = (-B + sq) / (2.0 * A);
    double i_neg = (-B - sq) / (2.0 * A);
    if (i_cmd_a > i_pos) return i_pos;
    if (i_cmd_a < i_neg) return i_neg;
    return i_cmd_a;
}

static double apply_48v_dq_bus_limit(double i_cmd_a, double omega_mech_rad_s,
                                     double v_bus_eff, double R, double L,
                                     double npp, double kt, double *out_vdq) {
    return apply_48v_dq_bus_limit_id(i_cmd_a, 0.0, omega_mech_rad_s, v_bus_eff,
                                     R, L, npp, kt, out_vdq);
}

// Exported helper for Python tests / field-weakening ceiling sweeps
double sim_dq_bus_limit_with_fw(double i_cmd_a, double i_d_a,
                                double omega_mech_rad_s,
                                double v_bus_eff, double R, double L,
                                double npp, double kt) {
    return apply_48v_dq_bus_limit_id(i_cmd_a, i_d_a, omega_mech_rad_s,
                                     v_bus_eff, R, L, npp, kt, NULL);
}

// ---- Suite 6 (--damping) support: inert unless sim_set_damping() installs a config ----

typedef struct {
    int outer_div;        // PWM steps per outer-loop tick (25 = 1000 Hz, 12 = 2083 Hz, 6 = 4167 Hz)
    int obs_enable;       // 1 = belt observer + damping injection
    int recoil_enable;    // 1 = planned-trajectory rotor recoil cancellation
    int use_ref;          // 1 = injection acts on deviation from the planned belt state
    int rec_decim;        // nozzle trace decimation (PWM steps), 0 = off
    int rec_max;          // capacity of rec_x
    double enc_cpr;       // encoder counts/rev seen by the observer (0 = unquantised)
    double Ad[16];        // discrete observer (predictor form), states [x_m v_m x_h v_h] (m, m/s)
    double Bd[4];         // input: total commanded motor force (N)
    double Ld[4];         // correction gain on the encoder position (m)
    double k_model;       // observer belt stiffness (N/m)
    double c_model;       // observer belt damping (N s/m)
    double gain_rate;     // N per (m/s) of estimated belt-deflection rate, total over both motors
    double gain_force;    // fraction of the estimated belt force on the rotors fed back
    double inj_clamp_lsb; // per-motor clamp on the injected offset (LSB)
    double rc_omega;      // recoil oscillator natural frequency (rad/s)
    double rc_zeta;       // recoil oscillator damping ratio
    double rc_mass;       // recoil oscillator load mass (kg)
    double rc_delay_steps;// extra command-to-torque delay (PWM steps, may be fractional)
    double *rec_x;        // nozzle position trace (mm)
    double *rec_d;        // belt deflection trace (mm): nozzle minus mean belt anchor
    double tap_time;      // s: when to tap the load (velocity impulse), <= 0 = no tap
    double tap_dv;        // m/s: load velocity step applied at tap_time
} DampCfg;

typedef struct {
    int rec_n;
    int nonfinite;
    double rec_t0;
    double rec_dt;
    double peak_inj_lsb;     // peak |injected offset| per motor
    double peak_cmd_lsb;     // peak |total commanded torque current| per motor
    double idle_inj_rms_lsb; // RMS injected offset per motor for 0.72 s <= t < 0.80 s (standstill)
    double rms_defl_err_um;  // RMS error of the observer's belt-deflection estimate, t >= 0.35 s
} DampOut;

static const DampCfg *g_damp_cfg = NULL;
static DampOut *g_damp_out = NULL;

void sim_set_damping(const DampCfg *cfg, DampOut *out) {
    g_damp_cfg = (cfg && out) ? cfg : NULL;
    g_damp_out = (cfg && out) ? out : NULL;
}

// ---- Suite 7 (--machines) support: inert unless sim_set_machine() installs a config ----

typedef struct {
    double m_load_kg;       // load carried by this belt loop (kg)
    double i_max_lsb;       // FOC torque limit PID_TORQUE_FLUX_LIMITS (LSB)
    double v_bus_eff;       // usable DQ bus voltage (V)
    double step_run_a;      // open-loop stepper run current (A)
    double step_damp;       // open-loop rotor damping about the commanded speed (N s/m per motor)
    double pos_bw_hz;       // FOC position-loop bandwidth (Hz); the other suites use 25
    int n_motors;           // motors on this belt loop: 1 (2WD) or 2 (AWD)
    int drive;              // 0 = TMC4671 FOC cascade, 1 = open-loop stepper
    int ff_single;          // FOC without sync: run the firmware feedforward step per motor
    int ff_exact;           // --stretch / --feedforward: simulator-side feedforward block on
    double ff_model_hz;     // ff_exact: belt frequency the feedforward model assumes (Hz)
    double ff_model_zeta;   // ff_exact: belt damping ratio the feedforward model assumes
    double ff_clamp_lsb;    // ff_exact: clamp on the torque feedforward (LSB)
    double ff_lpf_hz;       // ff_exact: low-pass on the acceleration estimate (Hz), 0 = none
    int ff_div;             // ff_exact: PWM steps per feedforward tick (1 = every PWM step)
    int ff_lookahead;       // ff_exact: use planned targets one tick ahead instead of past ones
    int ff_two_mass;        // ff_exact: belt force from the planned load, not one rigid mass
    int ff_quantize;        // ff_exact: round the offsets to the register LSBs
    int ff_table;           // host-computed feedforward played through the firmware table queue
    int ff_table_phase;     // ff_table: PWM steps between a sync tick and the entry clocks (0-24)
    int ff_table_entry_ticks; // ff_table: sync ticks between entries (1 = one entry per tick)
    int ff_table_invert;    // ff_table: the host signs its values against the drive's counts
    int ff_table_polarity;  // ff_table: 0 = firmware learns it, 1 = same sign, 2 = opposite
    // --chain: a belt whose frequency changes along the axis, and what the host knows of it
    int map_on;             // the true belt frequency follows the bed position
    int map_smoother;       // the smoother's stretch term follows the host's map
    int map_ff;             // the feedforward load model follows the host's map
    int st_n;               // stretch kernel (shaper_defs.get_flatness_stretch_kernel)
    double map_origin_mm;   // bed position of the simulated x = 0
    double map_span_mm;     // bed length the frequency changes over
    double map_f0, map_f1;  // true belt frequency at bed position 0 and at map_span (Hz)
    double map_known_scale; // what a resonance test reads over the true belt frequency
    double map_error;       // fractional error of the host's map
    double map_f_ref;       // frequency the smoother kernel is tuned to (Hz)
    double st_t_sm;
    double st_a[12];
} MachineCfg;

typedef struct {
    double peak_cur_ma;     // peak torque / phase current per motor (mA)
    double peak_load_angle; // open-loop: peak |electrical load angle| as a fraction of pi/2
    int lost_sync;          // open-loop: the load angle passed pi (lost steps)
    int limit_steps;        // FOC: PWM steps with the torque target on its limit
    int nonfinite;
    int table_applied;      // ff_table: sync ticks on which the firmware applied a table value
    int table_underruns;    // ff_table: firmware underrun counter at the end of the run
    int table_rejected;     // ff_table: entries the firmware refused
    int table_polarity;     // ff_table: polarity the firmware ended with (+1 / -1, 0 = none)
    int table_fault;        // ff_table: the firmware's sign guard tripped
} MachineOut;

static const MachineCfg *g_mach_cfg = NULL;
static MachineOut *g_mach_out = NULL;

// True belt frequency at a bed position: linear in compliance (1 / f^2) between the two
// ends, as the belt-frequency map interpolates it
static double map_true_freq(const MachineCfg *mc, double pos_mm) {
    double u = mc->map_span_mm > 0.0 ? pos_mm / mc->map_span_mm : 0.0;
    if (u < 0.0) u = 0.0;
    else if (u > 1.0) u = 1.0;
    double c0 = 1.0 / (mc->map_f0 * mc->map_f0), c1 = 1.0 / (mc->map_f1 * mc->map_f1);
    return 1.0 / sqrt(c0 + (c1 - c0) * u);
}

// The frequency the host's map holds for that position
static double map_known_freq(const MachineCfg *mc, double pos_mm) {
    return map_true_freq(mc, pos_mm) * mc->map_known_scale * (1.0 + mc->map_error);
}

static struct smoother g_stretch_sm;
static int g_stretch_on = 0;

void sim_set_machine(const MachineCfg *cfg, MachineOut *out) {
    g_mach_cfg = (cfg && out) ? cfg : NULL;
    g_mach_out = (cfg && out) ? out : NULL;
}

// Smoothed motor command of the 1D suites. With a stretch map (--chain) the belt-stretch
// term follows the host's map, as klippy/chelper/kin_shaper.c does it: the smoother plus
// gain(position) times the stretch kernel, gain = (f_ref / f_local)^2 - 1.
static double eval_cmd_x(const struct smoother *sm, const struct move *moves, double t) {
    double x = eval_smoothed_axis(sm, moves, 8, 'x', t);
    if (g_stretch_on) {
        const MachineCfg *mc = g_mach_cfg;
        double f = map_known_freq(mc, mc->map_origin_mm + x);
        double gain = (mc->map_f_ref / f) * (mc->map_f_ref / f) - 1.0;
        if (gain)
            x += gain * eval_smoothed_axis(&g_stretch_sm, moves, 8, 'x', t);
    }
    return x;
}


static int solve_small(double *G, double *b, int n) {
    for (int i = 0; i < n; i++) {
        int p = i;
        for (int r = i + 1; r < n; r++)
            if (fabs(G[r * n + i]) > fabs(G[p * n + i])) p = r;
        if (fabs(G[p * n + i]) < 1e-300) return -1;
        if (p != i) {
            for (int c = 0; c < n; c++) { double t = G[i * n + c]; G[i * n + c] = G[p * n + c]; G[p * n + c] = t; }
            double t = b[i]; b[i] = b[p]; b[p] = t;
        }
        for (int r = i + 1; r < n; r++) {
            double f = G[r * n + i] / G[i * n + i];
            for (int c = i; c < n; c++) G[r * n + c] -= f * G[i * n + c];
            b[r] -= f * b[i];
        }
    }
    for (int i = n - 1; i >= 0; i--) {
        double acc = b[i];
        for (int c = i + 1; c < n; c++) acc -= G[i * n + c] * b[c];
        b[i] = acc / G[i * n + i];
    }
    return 0;
}

// SSE of the linear least-squares fit of
//   y[i] ~ e^{-sg t}(A cos wt + B sin wt) + c0 + c1 t + E e^{-lam t}   (uniform dt, t = i*dt)
// for fixed (f, sg, lam); lam <= 0 drops the last basis. coef gets [A, B, c0, c1, E].
static double ring_fit_sse(const double *y, int n, double dt, double f, double sg, double lam,
                           double *coef) {
    int nb = lam > 0.0 ? 5 : 4;
    double G[25], b[5], yy = 0.0;
    memset(G, 0, sizeof(G)); memset(b, 0, sizeof(b));
    double w = 2.0 * M_PI * f;
    double rr = exp(-sg * dt), cr = rr * cos(w * dt), sr = rr * sin(w * dt);
    double gl = lam > 0.0 ? exp(-lam * dt) : 0.0;
    double zc = 1.0, zs = 0.0, ge = 1.0;
    double inv_n = n > 1 ? 1.0 / (double)(n - 1) : 1.0;
    for (int i = 0; i < n; i++) {
        double ph[5] = { zc, zs, 1.0, (double)i * inv_n, ge };
        for (int a = 0; a < nb; a++) {
            b[a] += ph[a] * y[i];
            for (int c = a; c < nb; c++) G[a * nb + c] += ph[a] * ph[c];
        }
        yy += y[i] * y[i];
        double nc = zc * cr - zs * sr, ns = zc * sr + zs * cr;
        zc = nc; zs = ns; ge *= gl;
    }
    for (int a = 0; a < nb; a++)
        for (int c = 0; c < a; c++) G[a * nb + c] = G[c * nb + a];
    double bb[5];
    memcpy(bb, b, sizeof(bb));
    if (solve_small(G, b, nb) != 0) return 1e300;
    double sse = yy;
    for (int a = 0; a < nb; a++) sse -= bb[a] * b[a];
    if (coef) { for (int a = 0; a < 5; a++) coef[a] = a < nb ? b[a] : 0.0; }
    return sse < 0.0 ? 0.0 : sse;
}

// Fit one decaying sinusoid (plus offset, slope and an optional slow real exponential) to a
// uniformly sampled ringdown. Returns 0 on success, 1 if the trace is too small/short to fit.
// out[12] = [freq_hz, zeta, amp_at_t0, sigma_1_per_s, r2, lambda_1_per_s, half_peak_to_peak,
//            A, B, c0, c1, E]  (c1 multiplies i/(n-1))
int fit_decay_sinusoid(const double *y, int n, double dt, double f_lo, double f_hi,
                       double zeta_max, double min_half_p2p, double *out) {
    for (int i = 0; i < 12; i++) out[i] = 0.0;
    if (n < 16) return 1;
    double ymin = y[0], ymax = y[0], mean = 0.0;
    for (int i = 0; i < n; i++) {
        if (y[i] < ymin) ymin = y[i];
        if (y[i] > ymax) ymax = y[i];
        mean += y[i];
    }
    mean /= n;
    out[6] = 0.5 * (ymax - ymin);
    if (out[6] < min_half_p2p) return 1;
    double sst = 0.0;
    for (int i = 0; i < n; i++) sst += (y[i] - mean) * (y[i] - mean);
    const double lams[6] = { 0.0, 40.0, 80.0, 160.0, 320.0, 640.0 };
    const int nf = 53, ns = 24;
    // sigma <= zeta_max/sqrt(1-zeta_max^2) * w keeps the search to oscillatory modes
    const double sg_per_w = (zeta_max > 0.0 && zeta_max < 1.0)
        ? zeta_max / sqrt(1.0 - zeta_max * zeta_max) : 1e9;
    double best = 1e300, bf = f_lo, bs = 10.0, bl = 0.0;
    for (int il = 0; il < 6; il++) {
        for (int i = 0; i < nf; i++) {
            double f = f_lo + (f_hi - f_lo) * (double)i / (double)(nf - 1);
            for (int j = 0; j < ns; j++) {
                double sg = 3.0 * pow(1000.0, (double)j / (double)(ns - 1));
                if (sg > sg_per_w * 2.0 * M_PI * f) continue;
                double sse = ring_fit_sse(y, n, dt, f, sg, lams[il], NULL);
                if (sse < best) { best = sse; bf = f; bs = sg; bl = lams[il]; }
            }
        }
    }
    double df = (f_hi - f_lo) / (double)(nf - 1), rs = pow(1000.0, 1.0 / (double)(ns - 1));
    for (int round = 0; round < 12; round++) {
        df *= 0.5; rs = sqrt(rs);
        double cf = bf, cs = bs, cl = bl;
        for (int i = -1; i <= 1; i++) {
            for (int j = -1; j <= 1; j++) {
                for (int k = -1; k <= 1; k++) {
                    double f = cf + df * i;
                    double sg = cs * pow(rs, (double)j);
                    double lam = cl > 0.0 ? cl * pow(rs, (double)k) : 0.0;
                    if (cl <= 0.0 && k != 0) continue;
                    if (f < f_lo || f > f_hi) continue;
                    if (sg > sg_per_w * 2.0 * M_PI * f) continue;
                    double sse = ring_fit_sse(y, n, dt, f, sg, lam, NULL);
                    if (sse < best) { best = sse; bf = f; bs = sg; bl = lam; }
                }
            }
        }
    }
    double coef[5];
    ring_fit_sse(y, n, dt, bf, bs, bl, coef);
    double w = 2.0 * M_PI * bf;
    out[0] = bf;
    out[1] = bs / sqrt(bs * bs + w * w);
    out[2] = hypot(coef[0], coef[1]);
    out[3] = bs;
    out[4] = sst > 0.0 ? 1.0 - best / sst : 0.0;
    out[5] = bl;
    for (int i = 0; i < 5; i++) out[7 + i] = coef[i];
    return 0;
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

    // --chain: the stretch kernel shares the smoother's window and time offset
    g_stretch_on = 0;
    if (g_mach_cfg && g_mach_cfg->map_on && g_mach_cfg->map_smoother && g_mach_cfg->st_n) {
        if (init_smoother_raw(g_mach_cfg->st_n, g_mach_cfg->st_a, g_mach_cfg->st_t_sm,
                              sm.t_offs, &g_stretch_sm) != 0) {
            out->shutdown_triggered = -1;
            return;
        }
        g_stretch_on = 1;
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
    // --machines suite config (mc == NULL for every other suite: no effect on them)
    const MachineCfg *mc = g_mach_cfg;
    MachineOut *mout = g_mach_out;
    const int single = mc && mc->n_motors == 1;
    const int open_loop = mc && mc->drive == 1;
    if (mout) memset(mout, 0, sizeof(*mout));
    const double m_head = mc ? mc->m_load_kg : 0.50;
    const double omega_b = 2.0 * M_PI * plant_freq_hz;
    const double k_half = 0.5 * m_head * omega_b * omega_b;
    const double c_half = 0.5 * (2.0 * plant_zeta * omega_b * m_head);
    // One motor per belt loop (2WD) carries the whole belt stiffness
    const double k_lead = single ? 2.0 * k_half : k_half;
    const double c_lead = single ? 2.0 * c_half : c_half;
    const double v_bus_eff = mc ? mc->v_bus_eff
        : 48.0 * (31440.0 / 32768.0); // 46.055 V Ouroboros PIDOUT_UQ_UD_LIMITS

    const double kp_pos_rpm_per_cnt = 2.0 * M_PI * (mc ? mc->pos_bw_hz : 25.0) * (60.0 / 65536.0);
    const double kp_vel_lsb_per_rpm = 16.0;
    const double i_max_lsb = mc ? mc->i_max_lsb : 2750.0; // 3.5 A burst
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
        if (g_mach_cfg && g_mach_cfg->ff_table) {
            // max gap 16 ticks, guard 8 ticks, sign judged above 16 counts per tick
            uint32_t ctb[6] = { 1, 1, 16, (uint32_t)g_mach_cfg->ff_table_polarity, 8, 16 };
            command_tmc4671_sync_config_ff_table(ctb);
        }
        uint32_t st[4] = { 1, 0, 480000, (uint32_t)latched_pos_off };
        command_tmc4671_sync_start(st);
    }

    const int total_steps = (int)(0.90 / dt);
    double max_nozzle_x = -1e9, sum_sq_fight = 0.0;
    int fight_samples = 0;
    double ring_min_x = 1e9, ring_max_x = -1e9;
    uint32_t rng = 0x12345678u;
    int mode_drop_checked = 0;

    // --machines: firmware feedforward step run per motor when there is no sync pair
    struct tmc4671_sync_s ffs;
    memset(&ffs, 0, sizeof(ffs));
    ffs.ff_vel_gain_q16 = ff_vel_gain_q16;
    ffs.ff_accel_gain_q16 = ff_accel_gain_q16;
    ffs.ff_accel_lpf_alpha_q16 = ff_accel_lpf_alpha_q16;
    ffs.ff_max_vel = ff_max_vel;
    ffs.ff_max_torque_lsb = ff_max_torque_lsb;
    uint32_t ffs_prev_tgt = 0;
    int32_t ffs_prev_delta = 0;
    int ffs_ticks = 0;
    double step_prev_cmd_m = 0.0;
    // --stretch / --feedforward: simulator-side feedforward state (planned motor motion and
    // the planned load behind it)
    const int ff_exact = mc && mc->ff_exact && !open_loop;
    const int ff_div = (ff_exact && mc->ff_div > 1) ? mc->ff_div : 1;
    double fx_prev_x = 0.0, fx_prev_v = 0.0, fx_xh = 0.0, fx_vh = 0.0;
    double fx_xm_prev = 0.0, fx_a_lpf = 0.0;
    double fx_vel_rpm = 0.0, fx_trq_lsb = 0.0;
    // Host-computed feedforward through the real firmware table queue. The "host" below
    // runs the exact two-mass feedforward TB_LEAD_STEPS ahead of time and queues entries;
    // the real sync ISR interpolates them at the middle of each tick: in
    // position_equalizer mode for a pair, in feedforward mode (two independent motors,
    // the second mirrored here) for a single motor. The clock starts close to the 32-bit
    // wrap so every table run crosses it.
    enum { TB_LEAD_STEPS = 500, TB_CLOCK_PER_STEP = 19200 };
    const int ff_table = mc && mc->ff_table && !open_loop;
    const uint32_t tb_clock_base = ff_table ? 0xF8000000u : 0u;
    double tb_prev_x = 0.0, tb_prev_v = 0.0, tb_xh = 0.0, tb_vh = 0.0;
    // A host whose sign convention is the opposite of the drive's count direction
    const double tb_sign = (mc && mc->ff_table_invert) ? -1.0 : 1.0;
    // A single motor per loop has no pair to sync: the firmware runs it in feedforward
    // mode, where the ISR only plays each motor's table and checks its following error.
    const int ff_isr = ff_table && !enable_sync;
    if (ff_isr) {
        uint32_t cfg[9] = { 1, 1, 2, 2, 2, 0, 0, 0, 0 };  // traj_decim 2, sync_mode 2
        command_config_tmc4671_sync(cfg);
        uint32_t cff[6] = { 1, 0, 0, 0, (uint32_t)ff_max_vel, ff_max_torque_lsb };
        command_tmc4671_sync_config_ff(cff);
        uint32_t ctb[6] = { 1, 1, 16, (uint32_t)mc->ff_table_polarity, 8, 16 };
        command_tmc4671_sync_config_ff_table(ctb);
        uint32_t st[4] = { 1, 0, 480000, 0 };
        command_tmc4671_sync_start(st);
    }

    // --damping suite state (dc == NULL for every other suite: no effect on them)
    const DampCfg *dc = g_damp_cfg;
    DampOut *dout = g_damp_out;
    double obs_x[4] = { 0.0, 0.0, 0.0, 0.0 };
    double obs_pending_lsb = 0.0, obs_apply_lsb = 0.0;
    double rc_xh = 0.0, rc_vh = 0.0, rc_xcmd_prev = 0.0, rc_now_lsb = 0.0;
    double rc_ref_fbelt = 0.0, rc_ref_drate = 0.0;
    double rc_hist[128];
    double idle_sq = 0.0, derr_sq = 0.0;
    int idle_n = 0, derr_n = 0;
    if (dc) {
        memset(rc_hist, 0, sizeof(rc_hist));
        memset(dout, 0, sizeof(*dout));
        dout->rec_dt = dc->rec_decim * dt;
    }

    for (int step = 0; step < total_steps; step++) {
        sim_current_step = step;
        sim_clock = tb_clock_base + (uint32_t)step * TB_CLOCK_PER_STEP;
        double t_now = step * dt;
        double cmd_mm = eval_cmd_x(&sm, moves, t_now);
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

        if (mc && mc->ff_single && !enable_sync && !open_loop && (step % 25 == 0)) {
            // Same 1 kHz tick and the same tmc4671_ff_step() the sync ISR uses, driven
            // from each motor's own position target instead of a leader/follower pair
            uint32_t tgt = (uint32_t)vtmc[0].pos_target;
            int32_t delta = (int32_t)(tgt - ffs_prev_tgt);
            int64_t accel_cnt = (int64_t)delta - (int64_t)ffs_prev_delta;
            int32_t v_ff = 0;
            int16_t t_ff = 0;
            tmc4671_ff_step(&ffs, delta, ffs_ticks >= 1, accel_cnt, ffs_ticks >= 2,
                            &v_ff, &t_ff);
            for (int m = 0; m < 2; m++) {
                if (ffs_ticks >= 1) vtmc[m].vel_offset = v_ff;
                vtmc[m].torque_offset = t_ff;
                int16_t a_t = t_ff < 0 ? (int16_t)-t_ff : t_ff;
                if (a_t > vtmc[m].max_abs_trq_ff) vtmc[m].max_abs_trq_ff = a_t;
            }
            ffs_prev_tgt = tgt;
            ffs_prev_delta = delta;
            if (ffs_ticks < 2) ffs_ticks++;
        }

        if (ff_table) {
            // "Host": exact two-mass feedforward for the time TB_LEAD_STEPS ahead
            double tg = t_now + TB_LEAD_STEPS * dt;
            double xg = eval_cmd_x(&sm, moves, tg) * 1e-3;
            if (step == 0) { tb_prev_x = xg; tb_xh = xg; }
            double vg = (xg - tb_prev_x) / dt;
            double ag = (vg - tb_prev_v) / dt;
            tb_prev_x = xg; tb_prev_v = vg;
            double wm = 2.0 * M_PI * ((mc->map_on && mc->map_ff)
                ? map_known_freq(mc, mc->map_origin_mm + xg * 1e3) : mc->ff_model_hz);
            double acc_h = wm * wm * (xg - tb_xh) + 2.0 * mc->ff_model_zeta * wm * (vg - tb_vh);
            tb_vh += acc_h * dt; tb_xh += tb_vh * dt;
            int entry_div = 25 * (mc->ff_table_entry_ticks > 1 ? mc->ff_table_entry_ticks : 1);
            if ((step + mc->ff_table_phase) % entry_div == 0) {
                double f_motor = (j_motor / (r_p * r_p)) * ag + 0.15 * vg
                                 + m_head * acc_h / (single ? 1.0 : 2.0);
                double trq = f_motor * r_p / kt / (ma_per_lsb * 1e-3);
                if (trq > mc->ff_clamp_lsb) trq = mc->ff_clamp_lsb;
                else if (trq < -mc->ff_clamp_lsb) trq = -mc->ff_clamp_lsb;
                double vel = vg / (rot_dist_mm * 1e-3) * 60.0;
                uint32_t qa[5] = {
                    1u, 0u,
                    tb_clock_base + (uint32_t)(step + TB_LEAD_STEPS) * TB_CLOCK_PER_STEP,
                    (uint32_t)(int32_t)llround(tb_sign * vel),
                    (uint32_t)(int32_t)llround(tb_sign * trq) };
                command_tmc4671_sync_queue_ff(qa);
                if (ff_isr) {
                    // Feedforward mode has a table per motor; the mirrored second
                    // motor gets the same entries
                    qa[1] = 1u;
                    command_tmc4671_sync_queue_ff(qa);
                }
            }
            if (ff_isr && (step % 25 == 0)) {
                kalico_spi_active = 0;
                mock_tim6.SR = 1;
                TIM6_DAC_IRQHandler();
            }
        }

        if (ff_exact && (step % ff_div == 0)) {
            // Simulator-side feedforward: the planned motor speed into the velocity offset,
            // and into the torque offset the torque for the rotor's own planned acceleration
            // plus the belt force of the planned load. With one PWM step per tick, no
            // look-ahead and no rounding it has no tick delay (the "exact" upper bound);
            // the other settings model what a firmware tick could do. The load model uses
            // the tuned belt frequency, not the plant's, so a frequency error shows up here
            // as it would on a machine.
            double T = ff_div * dt;
            double xc = cmd_mm * 1e-3;
            if (step == 0) { fx_prev_x = xc; fx_xh = xc; fx_xm_prev = xc; }
            double vc, ac, xm_eval;
            if (mc->ff_lookahead) {
                // Planned motion at the middle of the coming hold interval, from targets up
                // to one tick ahead
                double xb = eval_cmd_x(&sm, moves, t_now + 0.5 * T) * 1e-3;
                double xe = eval_cmd_x(&sm, moves, t_now + T) * 1e-3;
                vc = (xe - xc) / T;
                ac = (xe - 2.0 * xb + xc) / (0.25 * T * T);
                xm_eval = xb;
            } else {
                // Backward differences of the sampled target, as the firmware step does
                vc = (xc - fx_prev_x) / T;
                ac = (vc - fx_prev_v) / T;
                xm_eval = xc;
            }
            fx_prev_x = xc; fx_prev_v = vc;
            if (mc->ff_lpf_hz > 0.0) {
                fx_a_lpf += (ac - fx_a_lpf) * (1.0 - exp(-2.0 * M_PI * mc->ff_lpf_hz * T));
                ac = fx_a_lpf;
            }
            // Planned load behind the planned motor, advanced to this evaluation point
            double wm = 2.0 * M_PI * ((mc->map_on && mc->map_ff)
                ? map_known_freq(mc, mc->map_origin_mm + xm_eval * 1e3) : mc->ff_model_hz);
            int n_sub = ff_div > 1 ? 4 : 1;
            double hs = T / n_sub, vm_seg = (xm_eval - fx_xm_prev) / T, acc_h = 0.0;
            if (ff_div == 1) vm_seg = vc;
            for (int sub = 1; sub <= n_sub; sub++) {
                double xm = fx_xm_prev + (xm_eval - fx_xm_prev) * ((double)sub / n_sub);
                acc_h = wm * wm * (xm - fx_xh) + 2.0 * mc->ff_model_zeta * wm * (vm_seg - fx_vh);
                fx_vh += acc_h * hs; fx_xh += fx_vh * hs;
            }
            fx_xm_prev = xm_eval;
            double a_load = mc->ff_two_mass ? acc_h : ac;
            double f_motor = (j_motor / (r_p * r_p)) * ac + 0.15 * vc
                             + m_head * a_load / (single ? 1.0 : 2.0);
            fx_trq_lsb = f_motor * r_p / kt / (ma_per_lsb * 1e-3);
            if (fx_trq_lsb > mc->ff_clamp_lsb) fx_trq_lsb = mc->ff_clamp_lsb;
            else if (fx_trq_lsb < -mc->ff_clamp_lsb) fx_trq_lsb = -mc->ff_clamp_lsb;
            fx_vel_rpm = vc / (rot_dist_mm * 1e-3) * 60.0;
            if (mc->ff_quantize) {
                fx_vel_rpm = (double)llround(fx_vel_rpm);
                fx_trq_lsb = (double)llround(fx_trq_lsb);
            }
        }

        if (dc) {
            const double lsb_per_n = r_p / kt / (ma_per_lsb * 1e-3); // per-motor LSB per newton
            if (dc->outer_div > 0 && (step % dc->outer_div == 0)) {
                double T = dc->outer_div * dt;
                // Planned motor target as the firmware sees it in 0x68 (counts -> m)
                double x_cmd = ((double)rel_cmd_cnt / counts_per_mm) * 1e-3;
                double w2 = dc->rc_omega * dc->rc_omega, cz = 2.0 * dc->rc_zeta * dc->rc_omega;
                double v_cmd = (x_cmd - rc_xcmd_prev) / T;
                if (dc->recoil_enable || dc->use_ref) {
                    // Two-state planned belt oscillator (load driven through the belt by the
                    // planned motor position), 4 semi-implicit Euler substeps per tick.
                    double h = T / 4.0;
                    for (int s = 1; s <= 4; s++) {
                        double xc = rc_xcmd_prev + (x_cmd - rc_xcmd_prev) * (0.25 * s);
                        double acc = w2 * (xc - rc_xh) + cz * (v_cmd - rc_vh);
                        rc_vh += acc * h; rc_xh += rc_vh * h;
                    }
                    // Force the rotors must add to cancel the planned belt reaction
                    double f_tot = dc->rc_mass * (w2 * (x_cmd - rc_xh) + cz * (v_cmd - rc_vh));
                    rc_now_lsb = dc->recoil_enable ? 0.5 * f_tot * lsb_per_n : 0.0;
                    // Planned belt state one tick ahead (command extrapolated at v_cmd), to
                    // line up with the observer's one-tick-ahead prediction below
                    double px = rc_xh, pv = rc_vh;
                    for (int s = 1; s <= 4; s++) {
                        double xc = x_cmd + v_cmd * T * (0.25 * s);
                        double acc = w2 * (xc - px) + cz * (v_cmd - pv);
                        pv += acc * h; px += pv * h;
                    }
                    rc_ref_fbelt = -dc->rc_mass * (w2 * (x_cmd + v_cmd * T - px) + cz * (v_cmd - pv));
                    rc_ref_drate = v_cmd - pv;
                }
                rc_xcmd_prev = x_cmd;
                if (dc->obs_enable) {
                    // One full tick of transport delay: apply what the previous tick computed
                    obs_apply_lsb = obs_pending_lsb;
                    double yL = xL, yF = xF;
                    if (dc->enc_cpr > 0.0) {
                        double q = (rot_dist_mm * 1e-3) / dc->enc_cpr;
                        yL = q * floor(xL / q + 0.5);
                        yF = q * floor(xF / q + 0.5);
                    }
                    double y = 0.5 * (yL + yF);
                    // Commanded torque current of both motors (0x64 readback), not the real current
                    double u = ((double)vtmc[0].torque_target + (double)vtmc[1].torque_target)
                               * (ma_per_lsb * 1e-3) * kt / r_p;
                    if (t_now >= 0.35) {
                        double d_true = 0.5 * (xL + xF) + 0.5 * static_off_m - xH;
                        double de = (obs_x[0] - obs_x[2]) - d_true;
                        derr_sq += de * de; derr_n++;
                    }
                    double e = y - obs_x[0], xn[4];
                    for (int i = 0; i < 4; i++) {
                        xn[i] = dc->Bd[i] * u + dc->Ld[i] * e;
                        for (int j = 0; j < 4; j++) xn[i] += dc->Ad[4 * i + j] * obs_x[j];
                    }
                    memcpy(obs_x, xn, sizeof(obs_x));
                    // xn is the predicted state at the NEXT tick, when this output is applied
                    double d_rate = xn[1] - xn[3];
                    double f_belt = dc->k_model * (xn[2] - xn[0]) + dc->c_model * (xn[3] - xn[1]);
                    if (dc->use_ref) { d_rate -= rc_ref_drate; f_belt -= rc_ref_fbelt; }
                    double lsb = 0.5 * (-dc->gain_rate * d_rate + dc->gain_force * f_belt) * lsb_per_n;
                    if (lsb > dc->inj_clamp_lsb) lsb = dc->inj_clamp_lsb;
                    else if (lsb < -dc->inj_clamp_lsb) lsb = -dc->inj_clamp_lsb;
                    obs_pending_lsb = (double)llround(lsb);
                }
            }
            rc_hist[step & 127] = rc_now_lsb;
            double rc_delayed = 0.0;
            if (dc->recoil_enable) {
                int d0 = (int)floor(dc->rc_delay_steps);
                double fr = dc->rc_delay_steps - (double)d0;
                double h0 = (step - d0 >= 0) ? rc_hist[(step - d0) & 127] : 0.0;
                double h1 = (step - d0 - 1 >= 0) ? rc_hist[(step - d0 - 1) & 127] : 0.0;
                rc_delayed = h0 + (h1 - h0) * fr;
            }
            double inj = obs_apply_lsb + rc_delayed;
            if (inj > dc->inj_clamp_lsb) inj = dc->inj_clamp_lsb;
            else if (inj < -dc->inj_clamp_lsb) inj = -dc->inj_clamp_lsb;
            inj = (double)llround(inj);
            vtmc[0].damp_offset = inj;
            vtmc[1].damp_offset = inj;
            if (fabs(inj) > dout->peak_inj_lsb) dout->peak_inj_lsb = fabs(inj);
            if (t_now >= 0.72 && t_now < 0.80) { idle_sq += inj * inj; idle_n++; }
        }

        double v_rpm[2] = { (vL / (rot_dist_mm * 1e-3)) * 60.0,
                            (vF / (rot_dist_mm * 1e-3)) * 60.0 };
        double w_rad[2] = { vL / r_p, vF / r_p };
        double *i_ptr[2] = { &iL_lsb, &iF_lsb };
        for (int m = 0; m < 2; m++) {
            int32_t perr = (int32_t)((uint32_t)vtmc[m].pos_target - (uint32_t)vtmc[m].pos_actual);
            double v_cmd = (double)perr * kp_pos_rpm_per_cnt + (double)vtmc[m].vel_offset;
            if (ff_exact) v_cmd += fx_vel_rpm;
            double t_raw = (v_cmd - v_rpm[m]) * kp_vel_lsb_per_rpm;
            double t_filt = run_biquad_q29(&vtmc[m], t_raw, bq_a1, bq_a2, bq_b0, bq_b1, bq_b2);
            // TMC4671 datasheet Fig. 32: PID_TORQUE_FLUX_LIMITS clips the torque
            // target only; PID_TORQUE_FLUX_OFFSET (0x65) is added after the limiter.
            if (mout && !open_loop && (m == 0 || !single) && t_now >= 0.35
                && (t_filt >= i_max_lsb || t_filt <= -i_max_lsb))
                mout->limit_steps++;
            if (t_filt > i_max_lsb) t_filt = i_max_lsb;
            else if (t_filt < -i_max_lsb) t_filt = -i_max_lsb;
            double t_cmd = t_filt + (double)vtmc[m].torque_offset;
            if (ff_exact) t_cmd += fx_trq_lsb;
            if (dc) {
                t_cmd += vtmc[m].damp_offset;
                if (fabs(t_cmd) > dout->peak_cmd_lsb) dout->peak_cmd_lsb = fabs(t_cmd);
            }
            vtmc[m].torque_target = (int16_t)llround(t_cmd);

            // Enforce 48 V DQ bus limit on actual stator current (including 0x65[15:0] flux FW)
            double vdq = 0.0;
            double i_lim_a = apply_48v_dq_bus_limit_id(
                t_cmd * ma_per_lsb * 1e-3, vtmc[m].flux_offset * ma_per_lsb * 1e-3,
                w_rad[m], v_bus_eff, motor_r_ohm, motor_l_h, motor_npp, motor_kt, &vdq);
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

        double k_h = k_half, c_h = c_half, k_l = k_lead, c_l = c_lead;
        if (mc && mc->map_on) {
            // The belt's stiffness is what changes with the free belt length
            double w_true = 2.0 * M_PI * map_true_freq(mc, mc->map_origin_mm + xH * 1e3);
            k_h = 0.5 * m_head * w_true * w_true;
            c_h = 0.5 * (2.0 * plant_zeta * w_true * m_head);
            k_l = single ? 2.0 * k_h : k_h;
            c_l = single ? 2.0 * c_h : c_h;
        }
        double F_L = k_l * (belt_L - xH) + c_l * (v_belt_L - vH);
        double F_F = k_h * (belt_F - xH) + c_h * (v_belt_F - vH);
        if (single) F_F = 0.0;
        double F_em_L = (iL_lsb * ma_per_lsb * 1e-3) * kt / r_p;
        double F_em_F = (iF_lsb * ma_per_lsb * 1e-3) * kt / r_p;
        if (open_loop) {
            // Open-loop stepper: the rotor hangs on a magnetic spring around the commanded
            // position, torque = kt * I * sin(pole pairs * mechanical angle error). No
            // feedback; the available current falls with speed through the bus limit.
            double x_cmd_m = cmd_mm * 1e-3;
            double v_cmd_m = (x_cmd_m - step_prev_cmd_m) / dt;
            step_prev_cmd_m = x_cmd_m;
            double xm[2] = { xL, xF + static_off_m }, vm[2] = { vL, vF }, fem[2];
            for (int m = 0; m < 2; m++) {
                double delta = motor_npp * (x_cmd_m - xm[m]) / r_p;
                double i_av = apply_48v_dq_bus_limit(
                    mc->step_run_a, fabs(vm[m]) / r_p, v_bus_eff,
                    motor_r_ohm, motor_l_h, motor_npp, motor_kt, NULL);
                if (i_av < 0.0) i_av = 0.0;
                fem[m] = kt * i_av * sin(delta) / r_p - mc->step_damp * (vm[m] - v_cmd_m);
                if (m == 0 || !single) {
                    double frac = fabs(delta) / (0.5 * M_PI);
                    if (frac > mout->peak_load_angle) mout->peak_load_angle = frac;
                    if (fabs(delta) > M_PI) mout->lost_sync = 1;
                }
            }
            F_em_L = fem[0];
            F_em_F = fem[1];
            // Both phases carry the run current whatever the load: no "fighting" to report
            iL_lsb = iF_lsb = mc->step_run_a * 1e3 / ma_per_lsb;
        }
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
        if (single) {
            // No second motor on this loop: mirror the first so pair metrics read zero
            xF = xL; vF = vL; iF_lsb = iL_lsb;
        }
        if (mout) {
            double cur_ma = fabs(iL_lsb) * ma_per_lsb;
            if (cur_ma > mout->peak_cur_ma) mout->peak_cur_ma = cur_ma;
            if (!isfinite(xH) || !isfinite(xL) || !isfinite(xF)) mout->nonfinite = 1;
        }
        if (dc && dc->tap_time > 0.0 && step == (int)(dc->tap_time / dt))
            vH += dc->tap_dv; // --damping only: unplanned disturbance on the load (a tap)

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
        if (dc) {
            if (!isfinite(xH) || !isfinite(xL) || !isfinite(xF)) dout->nonfinite = 1;
            if (dc->rec_x && dc->rec_decim > 0 && (step % dc->rec_decim == 0)
                && t_now >= settle_start_t + sm.hst + 0.002 && dout->rec_n < dc->rec_max) {
                if (dout->rec_n == 0) dout->rec_t0 = t_now;
                if (dc->rec_d)
                    dc->rec_d[dout->rec_n] = (xH - 0.5 * (xL + xF) - 0.5 * static_off_m) * 1e3;
                dc->rec_x[dout->rec_n++] = xH * 1e3;
            }
        }
    }

    if (dc) {
        dout->idle_inj_rms_lsb = idle_n > 0 ? sqrt(idle_sq / idle_n) : 0.0;
        dout->rms_defl_err_um = derr_n > 0 ? sqrt(derr_sq / derr_n) * 1e6 : 0.0;
    }
    if (ff_table && mout) {
        const struct tmc4671_sync_s *tb = sync_global;
        if (tb) {
            mout->table_applied = (int)tb->ft[0].applied;
            mout->table_underruns = (int)tb->ft[0].underruns;
            mout->table_rejected = (int)tb->ft[0].rejected;
            mout->table_polarity = (int)tb->ft[0].polarity;
            mout->table_fault = (int)tb->ft[0].fault;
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
            double i_lim_a = apply_48v_dq_bus_limit_id(
                t_cmd * ma_per_lsb * 1e-3, vtmc[m].flux_offset * ma_per_lsb * 1e-3,
                vm[m] / r_p, v_bus_eff, motor_r_ohm, motor_l_h, motor_npp, motor_kt, &vdq);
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
    lib.sim_set_damping.argtypes = [ctypes.POINTER(DampCfg), ctypes.POINTER(DampOut)]
    lib.sim_set_damping.restype = None
    lib.sim_set_machine.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
    lib.sim_set_machine.restype = None
    lib.fit_decay_sinusoid.argtypes = [
        ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_double,
        ctypes.c_double, ctypes.c_double, ctypes.c_double, ctypes.c_double,
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.fit_decay_sinusoid.restype = ctypes.c_int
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


class DampCfg(ctypes.Structure):
    """Mirror of the C DampCfg (--damping suite only)."""
    _fields_ = [
        ("outer_div", ctypes.c_int),
        ("obs_enable", ctypes.c_int),
        ("recoil_enable", ctypes.c_int),
        ("use_ref", ctypes.c_int),
        ("rec_decim", ctypes.c_int),
        ("rec_max", ctypes.c_int),
        ("enc_cpr", ctypes.c_double),
        ("Ad", ctypes.c_double * 16),
        ("Bd", ctypes.c_double * 4),
        ("Ld", ctypes.c_double * 4),
        ("k_model", ctypes.c_double),
        ("c_model", ctypes.c_double),
        ("gain_rate", ctypes.c_double),
        ("gain_force", ctypes.c_double),
        ("inj_clamp_lsb", ctypes.c_double),
        ("rc_omega", ctypes.c_double),
        ("rc_zeta", ctypes.c_double),
        ("rc_mass", ctypes.c_double),
        ("rc_delay_steps", ctypes.c_double),
        ("rec_x", ctypes.POINTER(ctypes.c_double)),
        ("rec_d", ctypes.POINTER(ctypes.c_double)),
        ("tap_time", ctypes.c_double),
        ("tap_dv", ctypes.c_double),
    ]


class DampOut(ctypes.Structure):
    """Mirror of the C DampOut (--damping suite only)."""
    _fields_ = [
        ("rec_n", ctypes.c_int),
        ("nonfinite", ctypes.c_int),
        ("rec_t0", ctypes.c_double),
        ("rec_dt", ctypes.c_double),
        ("peak_inj_lsb", ctypes.c_double),
        ("peak_cmd_lsb", ctypes.c_double),
        ("idle_inj_rms_lsb", ctypes.c_double),
        ("rms_defl_err_um", ctypes.c_double),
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


# ---------------------------------------------------------------------------
# Suite 6 (--damping): belt ringdown, observer damping injection, recoil cancel
# ---------------------------------------------------------------------------

DAMP_PWM_HZ = 25000.0
DAMP_MA_PER_LSB = 1.272        # same scale the C plant uses
DAMP_M_HEAD_KG = 0.50          # load mass hardcoded in run_sim_1d
DAMP_ROTOR_VISCOUS = 0.15      # N s/m per rotor, hardcoded in run_sim_1d
DAMP_TRACE_DECIM = 5           # nozzle trace at 5 kHz
DAMP_TRACE_MAX = 2000
DAMP_TAP_TIME_S = 0.80         # a velocity impulse on the load, well after the move has settled
DAMP_TAP_DV_M_S = 0.02         # ~30 um of belt-mode motion at ~100 Hz
DAMP_RATES = ((25, "1000 Hz"), (12, "2083 Hz"), (6, "4167 Hz"))
DAMP_POSITIONS = (("centre", 120.0), ("+12.3%", 134.8), ("-12.3%", 105.2))


def _mat_mul(a, b):
    n, m, k = len(a), len(b[0]), len(b)
    return [[sum(a[i][x] * b[x][j] for x in range(k)) for j in range(m)] for i in range(n)]


def _mat_expm(a):
    """Matrix exponential by scaling and squaring with a Taylor series (small matrices)."""
    n = len(a)
    norm = max(sum(abs(v) for v in row) for row in a)
    sq = 0
    while norm > 0.25:
        norm *= 0.5
        sq += 1
    a = [[v / (2.0 ** sq) for v in row] for row in a]
    result = [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]
    term = [row[:] for row in result]
    for k in range(1, 20):
        term = [[v / k for v in row] for row in _mat_mul(term, a)]
        result = [[result[i][j] + term[i][j] for j in range(n)] for i in range(n)]
    for _ in range(sq):
        result = _mat_mul(result, result)
    return result


def _mat_solve(a, b):
    """Solve a x = b (Gaussian elimination, partial pivoting)."""
    n = len(a)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for i in range(n):
        piv = max(range(i, n), key=lambda r: abs(m[r][i]))
        m[i], m[piv] = m[piv], m[i]
        for r in range(i + 1, n):
            f = m[r][i] / m[i][i]
            for c in range(i, n + 1):
                m[r][c] -= f * m[i][c]
    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        x[i] = (m[i][n] - sum(m[i][c] * x[c] for c in range(i + 1, n))) / m[i][i]
    return x


def design_belt_observer(m_rot_total, m_head, k_belt, c_belt, b_rot_total, tick_s, f_obs_hz):
    """Discrete two-mass Luenberger observer (predictor form) by Ackermann pole placement.

    States [x_m, v_m, x_h, v_h], input = total motor force (N), measurement = x_m.
    Observer poles: two complex pairs (zeta 0.7) at f_obs and 1.6*f_obs, mapped z = exp(s*T).
    Returns (Ad as 16 floats row-major, Bd, Ld).
    """
    a = [
        [0.0, 1.0, 0.0, 0.0],
        [-k_belt / m_rot_total, -(c_belt + b_rot_total) / m_rot_total,
         k_belt / m_rot_total, c_belt / m_rot_total],
        [0.0, 0.0, 0.0, 1.0],
        [k_belt / m_head, c_belt / m_head, -k_belt / m_head, -c_belt / m_head],
    ]
    aug = [[a[i][j] * tick_s for j in range(4)] + [(1.0 / m_rot_total if i == 1 else 0.0) * tick_s]
           for i in range(4)]
    aug.append([0.0] * 5)
    e = _mat_expm(aug)
    ad = [[e[i][j] for j in range(4)] for i in range(4)]
    bd = [e[i][4] for i in range(4)]
    eye = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    ad2 = _mat_mul(ad, ad)
    phi = eye
    for mult in (1.0, 1.6):
        w = 2.0 * math.pi * f_obs_hz * mult
        mag = math.exp(-0.7 * w * tick_s)
        re = mag * math.cos(w * math.sqrt(1.0 - 0.49) * tick_s)
        quad = [[ad2[i][j] - 2.0 * re * ad[i][j] + mag * mag * eye[i][j] for j in range(4)]
                for i in range(4)]
        phi = _mat_mul(phi, quad)
    obs_rows = [[1.0, 0.0, 0.0, 0.0]]
    for _ in range(3):
        obs_rows.append(_mat_mul([obs_rows[-1]], ad)[0])
    x = _mat_solve(obs_rows, [0.0, 0.0, 0.0, 1.0])
    ld = [sum(phi[i][j] * x[j] for j in range(4)) for i in range(4)]
    return [v for row in ad for v in row], bd, ld


def damping_norm(hw_specs, rot_dist_mm, f_tuned=120.0):
    """Normalisation for the damping gains (nominal two-mass model at the tuned frequency).

    gain 1.0 == critical damping of the belt mode of the IDEAL free two-mass model (both rotors
    of total mass M free, load m, belt k): c_crit = 2 * M * w_rel, w_rel = w_b * sqrt(1 + m/M).
    """
    r_p = (rot_dist_mm * 1e-3) / (2.0 * math.pi)
    m_rot_total = 2.0 * hw_specs["rotor_inertia_kg_m2"] / (r_p * r_p)
    w_b = 2.0 * math.pi * f_tuned
    w_rel = w_b * math.sqrt(1.0 + DAMP_M_HEAD_KG / m_rot_total)
    return {
        "r_p": r_p,
        "m_rot_total": m_rot_total,
        "k_nom": DAMP_M_HEAD_KG * w_b * w_b,
        "w_b": w_b,
        "w_rel": w_rel,
        "c_crit": 2.0 * m_rot_total * w_rel,
        "lsb_per_n": r_p / hw_specs["kt_nm_per_a"] / (DAMP_MA_PER_LSB * 1e-3),
    }


def make_damp_config(hw_specs, rot_dist_mm=40.0, outer_div=6, gain=0.0, force_gain=0.0,
                     k_err=0.0, m_err=0.0, enc_cpr=4000.0, f_obs_hz=None, use_ref=False,
                     observer=True, recoil=False, recoil_delay_ms=0.0, clamp_ma=750.0,
                     f_tuned=120.0, zeta=0.05):
    """Describe one --damping configuration (a plain dict; see _fill_damp_cfg)."""
    return dict(
        rot_dist_mm=rot_dist_mm, outer_div=outer_div, gain=gain, force_gain=force_gain,
        k_err=k_err, m_err=m_err, enc_cpr=enc_cpr, f_obs_hz=f_obs_hz, use_ref=use_ref,
        observer=observer, recoil=recoil, recoil_delay_ms=recoil_delay_ms, clamp_ma=clamp_ma,
        f_tuned=f_tuned, zeta=zeta,
    )


def _fill_damp_cfg(cfg, d, hw_specs):
    norm = damping_norm(hw_specs, d["rot_dist_mm"], d["f_tuned"])
    tick_s = d["outer_div"] / DAMP_PWM_HZ
    k_model = norm["k_nom"] * (1.0 + d["k_err"])
    m_model = DAMP_M_HEAD_KG * (1.0 + d["m_err"])
    c_model = 2.0 * d["zeta"] * math.sqrt(k_model * m_model)
    f_obs = d["f_obs_hz"] if d["f_obs_hz"] else (1.0 / tick_s) / 16.0
    ad, bd, ld = design_belt_observer(
        norm["m_rot_total"], m_model, k_model, c_model, 2.0 * DAMP_ROTOR_VISCOUS, tick_s, f_obs)
    cfg.outer_div = d["outer_div"]
    cfg.obs_enable = 1 if d["observer"] else 0
    cfg.recoil_enable = 1 if d["recoil"] else 0
    cfg.use_ref = 1 if d["use_ref"] else 0
    cfg.enc_cpr = d["enc_cpr"]
    for i in range(16):
        cfg.Ad[i] = ad[i]
    for i in range(4):
        cfg.Bd[i] = bd[i]
        cfg.Ld[i] = ld[i]
    cfg.k_model = k_model
    cfg.c_model = c_model
    cfg.gain_rate = d["gain"] * norm["c_crit"]
    cfg.gain_force = d["force_gain"]
    cfg.inj_clamp_lsb = d["clamp_ma"] / DAMP_MA_PER_LSB
    cfg.rc_omega = math.sqrt(k_model / m_model)
    cfg.rc_zeta = d["zeta"]
    cfg.rc_mass = m_model
    cfg.rc_delay_steps = d["recoil_delay_ms"] * 1e-3 * DAMP_PWM_HZ


DAMP_BELT_BAND = (60.0, 300.0)   # Hz: default search band of fit_ringdown
DAMP_ZETA_MAX = 0.6              # the fit only looks for oscillatory modes
DAMP_FIT_SKIP_S = 0.015          # skip the fast, heavily damped part before fitting the tail
DAMP_TAIL_WIN_S = (0.015, 0.075) # window of the model-free tail amplitude


def fit_ringdown(lib, samples, dt, f_lo=DAMP_BELT_BAND[0], f_hi=DAMP_BELT_BAND[1],
                 zeta_max=DAMP_ZETA_MAX, min_half_p2p=0.3):
    """Fit one decaying sinusoid to a uniformly sampled trace (compiled C helper).

    Model: e^{-sigma t}(A cos wt + B sin wt) + c0 + c1 t + E e^{-lambda t}.
    Returns None when the trace swings less than min_half_p2p (same units as samples), else a
    dict with freq_hz, zeta, amp (at the first sample), sigma and r2.
    """
    n = len(samples)
    arr = (ctypes.c_double * n)(*samples)
    out = (ctypes.c_double * 12)()
    rc = lib.fit_decay_sinusoid(arr, n, dt, f_lo, f_hi, zeta_max, min_half_p2p, out)
    if rc != 0:
        return None
    return {"freq_hz": out[0], "zeta": out[1], "amp": out[2], "sigma": out[3], "r2": out[4]}


def mode_band_amplitude(x, i0, i1, dt, f_ref):
    """Equivalent sine amplitude (sqrt(2) * RMS) of x[i0:i1] near f_ref, model-free.

    A one-period (1/f_ref) moving average is subtracted first: it removes offset, drift and
    slow settling and leaves a sinusoid at f_ref untouched (within about +/-13 % for
    frequencies 15 % away). For a decaying ring this is its RMS level over the window.
    """
    n = len(x)
    if dt <= 0 or f_ref <= 0 or n == 0:
        return 0.0
    h = max(1, int(round(0.5 / (f_ref * dt))))
    lo, hi = max(i0, h), min(i1, n - h)
    if hi - lo < 2:
        return 0.0
    acc = sum(x[lo - h:lo + h + 1])
    width = 2 * h + 1
    sq = (x[lo] - acc / width) ** 2
    for i in range(lo + 1, hi):
        acc += x[i + h] - x[i - h - 1]
        sq += (x[i] - acc / width) ** 2
    return math.sqrt(2.0 * sq / (hi - lo))


def damping_stages(sd, bq, ts, rot_dist_mm=40.0, hw_specs=None, f_tuned=120.0, zeta=0.05):
    """Stage parameter tuples for the --damping suite (same values as run_suite_1d)."""
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    fs_pwm = 25000.0
    lpf_q29 = bq.biquad_tmc(*bq.biquad_lpf(fs_pwm, 1200.0, 0.707))
    notch_q29 = bq.biquad_tmc(*bq.biquad_notch_depth(fs_pwm, f_tuned, 2.0, -12.0))
    mzv = sd.get_mzv_smoother(f_tuned, zeta, normalize_coeffs=False)
    flat_zvd = sd.get_flatness_zvd_smoother(f_tuned, zeta, normalize_coeffs=False)
    eq_hard = ts.calc_equalizer_params(1000, bandwidth_hz=2.0, rotation_distance=rot_dist_mm)
    hard_g = ts.calc_equalizer_hardening_params(
        1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0,
        rotation_distance=rot_dist_mm,
    )
    ff_off = ts.calc_feedforward_params(1000, rotation_distance=rot_dist_mm)
    aff_opt = _calc_analytical_accel_ff_ma(DAMP_M_HEAD_KG, rot_dist_mm, hw_specs=hw_specs)
    ff_on = ts.calc_feedforward_params(
        1000, vel_gain=1.0, accel_ma_per_m_s2=aff_opt, accel_lpf_hz=150.0,
        max_torque_ma=1500.0, rotation_distance=rot_dist_mm,
    )
    # Recoil cancellation supplies the load part of the inertial torque itself, so the firmware
    # acceleration feedforward covers the rotor inertia only in those runs.
    aff_rotor = _calc_analytical_accel_ff_ma(0.0, rot_dist_mm, hw_specs=hw_specs)
    ff_rotor = ts.calc_feedforward_params(
        1000, vel_gain=1.0, accel_ma_per_m_s2=aff_rotor, accel_lpf_hz=150.0,
        max_torque_ma=1500.0, rotation_distance=rot_dist_mm,
    )
    return {
        "stock": (mzv, 0, (0, 0, 500), (0, 0, 0), 0, ff_off, lpf_q29),
        "eq_lpf": (mzv, 1, eq_hard, hard_g, 1, ff_off, lpf_q29),
        "notch": (mzv, 1, eq_hard, hard_g, 1, ff_off, notch_q29),
        "ff_mzv": (mzv, 1, eq_hard, hard_g, 1, ff_on, notch_q29),
        "ff_zvd": (flat_zvd, 1, eq_hard, hard_g, 1, ff_on, notch_q29),
        "rc_mzv": (mzv, 1, eq_hard, hard_g, 1, ff_rotor, notch_q29),
        "rc_zvd": (flat_zvd, 1, eq_hard, hard_g, 1, ff_rotor, notch_q29),
    }


def belt_mode_band(f_plant):
    """Frequency band (Hz) searched for the lightly damped belt mode of a plant at f_plant."""
    return 0.60 * f_plant, 1.30 * f_plant


def _tail_metrics(lib, defl, dt, f_plant):
    """Lightly damped belt-mode tail of a ringdown that starts at defl[0].

    Returns (fit, tail_um, f_ref): ``fit`` is fit_ringdown() of the belt deflection from
    DAMP_FIT_SKIP_S onward (None if it swings under 0.3 um), ``tail_um`` the model-free
    mode_band_amplitude() inside DAMP_TAIL_WIN_S, ``f_ref`` the frequency used for it.
    """
    if dt <= 0:
        return None, 0.0, 0.0
    i0 = int(round(DAMP_FIT_SKIP_S / dt))
    w0, w1 = (int(round(t / dt)) for t in DAMP_TAIL_WIN_S)
    f_lo, f_hi = belt_mode_band(f_plant)
    seg = defl[i0:]
    fit = fit_ringdown(lib, seg, dt, f_lo, f_hi) if len(seg) >= 16 else None
    f_ref = fit["freq_hz"] if fit else 0.88 * f_plant
    return fit, mode_band_amplitude(defl, w0, w1, dt, f_ref), f_ref


def run_damping_case(lib, stage, accel, f_plant, hw_specs, damp=None, rot_dist_mm=40.0,
                     speed=300.0, zeta=0.05, tap=True):
    """Run the 1-axis move once, then tap the load, and fit both ringdowns.

    ``damp`` is a dict from make_damp_config() or None (record only, nothing injected).
    Result keys: ``mode_hz``/``mode_zeta``/``tap_tail_um`` (belt mode after the tap) and
    ``move_hz``/``move_zeta``/``belt_ring_um`` (belt-mode ring left by the move itself).
    """
    (coeffs, t_sm), en, eq_p, hg, zoh, ff_p, bq_c = stage
    arr = (ctypes.c_double * len(coeffs))(*coeffs)
    buf = (ctypes.c_double * DAMP_TRACE_MAX)()
    buf_d = (ctypes.c_double * DAMP_TRACE_MAX)()
    cfg = DampCfg()
    out = DampOut()
    cfg.rec_decim = DAMP_TRACE_DECIM
    cfg.rec_max = DAMP_TRACE_MAX
    cfg.rec_x = ctypes.cast(buf, ctypes.POINTER(ctypes.c_double))
    cfg.rec_d = ctypes.cast(buf_d, ctypes.POINTER(ctypes.c_double))
    if tap:
        cfg.tap_time = DAMP_TAP_TIME_S
        cfg.tap_dv = DAMP_TAP_DV_M_S
    if damp is not None:
        _fill_damp_cfg(cfg, damp, hw_specs)
    res = SimResult1D()
    lib.sim_set_damping(ctypes.byref(cfg), ctypes.byref(out))
    try:
        lib.run_sim_1d(
            len(coeffs), arr, t_sm, en,
            eq_p[0], eq_p[1], eq_p[2], hg[0], hg[1], hg[2], zoh,
            ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
            bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
            rot_dist_mm, speed, accel, f_plant, zeta, 0.12, 0.05, 0, 0, 0,
            hw_specs["phase_resistance_ohm"], hw_specs["phase_inductance_h"],
            hw_specs["n_pole_pairs"], hw_specs["kt_nm_per_a"], hw_specs["rotor_inertia_kg_m2"],
            ctypes.byref(res),
        )
    finally:
        lib.sim_set_damping(None, None)
    trace = [buf[i] * 1e3 for i in range(out.rec_n)]    # nozzle position, um
    defl = [buf_d[i] * 1e3 for i in range(out.rec_n)]   # belt deflection, um
    dt = out.rec_dt
    n = len(trace)
    # Samples before the tap belong to the move's own ringdown
    i_tap = n
    if tap and dt > 0:
        i_tap = max(0, min(n, int(math.ceil((DAMP_TAP_TIME_S - out.rec_t0) / dt)) + 1))
    # Both ringdowns are read from the belt deflection (nozzle minus mean rotor): the servo's
    # rigid-body settling largely cancels in it, and the rotors barely move in the belt mode,
    # so its amplitude is close to the nozzle's own motion in that mode.
    n_move = min(i_tap, int(round(0.19 / dt)) if dt > 0 else 0)
    move_fit, belt_ring, f_ref = _tail_metrics(lib, defl[:n_move], dt, f_plant)
    tap_fit, tap_tail = (None, 0.0)
    if tap and n - i_tap >= 16:
        tap_fit, tap_tail, f_ref = _tail_metrics(lib, defl[i_tap:], dt, f_plant)
    # Oscillation still present long after the move (40 ms before the tap / end of run)
    n_late = int(round(0.040 / dt)) if dt > 0 else 0
    late_um = mode_band_amplitude(defl[:i_tap], i_tap - n_late, i_tap, dt, f_ref)
    estop = res.shutdown_triggered != 0
    sustained = late_um > 2.0
    unstable = bool(out.nonfinite) or estop or late_um > 50.0
    return {
        "corner_um": res.corner_rounding_um,
        "ring_um": res.post_corner_ring_um,
        "follow_um": res.peak_follow_err_um,
        "vdq_v": res.peak_vdq_v,
        "mode_hz": tap_fit["freq_hz"] if tap_fit else None,
        "mode_zeta": tap_fit["zeta"] if tap_fit else None,
        "mode_r2": tap_fit["r2"] if tap_fit else None,
        "move_hz": move_fit["freq_hz"] if move_fit else None,
        "move_zeta": move_fit["zeta"] if move_fit else None,
        "move_r2": move_fit["r2"] if move_fit else None,
        "belt_ring_um": belt_ring,
        "tap_tail_um": tap_tail,
        "late_um": late_um,
        "peak_inj_ma": out.peak_inj_lsb * DAMP_MA_PER_LSB,
        "peak_cmd_ma": out.peak_cmd_lsb * DAMP_MA_PER_LSB,
        "idle_inj_rms_ma": out.idle_inj_rms_lsb * DAMP_MA_PER_LSB,
        "defl_err_um": out.rms_defl_err_um,
        "estop": estop,
        "nonfinite": bool(out.nonfinite),
        "sustained": sustained,
        "unstable": unstable,
        "trace": trace,
        "defl": defl,
        "trace_dt": dt,
        "tap_index": i_tap,
    }


def _fmt_fit(r):
    """Belt mode after the tap (frequency, damping ratio, tail) and the ring left by the move."""
    if r["mode_hz"] is None:
        mode = f"{'n/a':>6} {'n/a':>6}"
    else:
        mode = f"{r['mode_hz']:6.1f} {r['mode_zeta']:6.3f}"
    return f"{mode} {r['tap_tail_um']:5.1f}um {r['belt_ring_um']:5.1f}um"


def _fmt_move_fit(r):
    """Belt-mode ring left by the move itself (frequency, damping ratio, fit quality, amplitude)."""
    if r["move_hz"] is None:
        mode = f"{'n/a':>6} {'n/a':>6} {'n/a':>5}"
    else:
        mode = f"{r['move_hz']:6.1f} {r['move_zeta']:6.3f} {r['move_r2']:5.2f}"
    return f"{mode} {r['belt_ring_um']:5.1f}um"


def _fmt_state(r):
    if r["nonfinite"]:
        return "UNSTABLE(nan)"
    if r["estop"]:
        return "UNSTABLE(e-stop)"
    if r["unstable"]:
        return "UNSTABLE"
    return "SUSTAINED" if r["sustained"] else "ok"


def run_suite_damping(lib, sd, bq, ts, rot_dist_mm=40.0, hw_specs=None, accels=(37000.0, 60000.0),
                      verbose=True):
    """Suite 6: what damps the belt ring? Returns all rows as a dict of lists for tests."""
    if hw_specs is None:
        hw_specs = load_printdb_hardware_specs()
    stages = damping_stages(sd, bq, ts, rot_dist_mm, hw_specs)
    norm = damping_norm(hw_specs, rot_dist_mm)
    say = print if verbose else (lambda *a, **k: None)
    results = {"A": [], "B_gain": [], "B_model": [], "B_sens": [], "B_variants": [], "C": []}

    say("\n[SUITE 6] BELT RING DAMPING: EXISTING CASCADE, OBSERVER INJECTION, ROTOR RECOIL CANCELLATION")
    say("  Plant/servo/firmware: unchanged run_sim_1d (2 motors, 0.50 kg load, belt zeta 0.05, smoothers,")
    say("  notch and firmware feedforward tuned to 120 Hz, 300 mm/s, real 1 kHz TIM6 ISR code).")
    say("  How the belt mode is measured (all from the belt DEFLECTION = nozzle minus mean rotor, where the")
    say("  servo's rigid-body settling largely cancels and which is close to the nozzle's motion in that mode):")
    say("   - At t = 0.80 s, long after the move, the load gets a 0.02 m/s velocity tap (an unplanned")
    say("     disturbance). The response has a fast, heavily damped part and a lightly damped tail; 'f Hz'")
    say("     and 'zeta' are a decaying-sinusoid fit of the tail (from 15 ms after the tap; band 0.6-1.3 x")
    say("     plant frequency, zeta <= 0.6, plus offset, slope and one real exponential).")
    say("   - 'tap' = model-free tail left by the tap: equivalent sine amplitude (sqrt(2) x RMS) of the")
    say("     deflection 15-75 ms after it, after removing a one-period moving average.")
    say("   - 'belt' = the same measure 15-75 ms after the move's smoothed command ends (+2 ms).")
    say("   - 'ring' = the existing suite metric (half peak-to-peak of NOZZLE position over the first ~80 ms")
    say("     after the move); it is mostly the servo's own settling, which the measures above leave out.")
    say("   - Section C fits the ring left by the move itself instead of a tap (same fit, no tap).")
    say("  Simplifications:")
    say("   - Outer loop runs on whole 40 us PWM steps: 1000, 2083 and 4167 Hz stand in for 1/2/4 kHz.")
    say("     It is a separate block; the compiled firmware ISR (equalizer + feedforward) stays at 1 kHz.")
    say("   - Only the observer's position input is quantised to 4000 counts/rev (10 um); the driver's")
    say("     own loops keep the simulator's existing 65536 counts/rev feedback.")
    say("   - Observer input is the commanded torque current sampled once per tick (not the real,")
    say("     bus-limited, 1.3 kHz-lagged current). Rotor inertia, torque constant and rotor friction")
    say("     are assumed known exactly; only belt stiffness and load mass are mis-set.")
    say("   - One observer per motor pair on the mean rotor position and summed current; the injected")
    say("     current is split equally and quantised to 1 LSB (1.272 mA), clamp +/-750 mA per motor.")
    say("   - Injection is added where the 0x65 offset enters (after the torque limiter). The simulator's")
    say("     torque limit is already 3.5 A, so compare 'cmd pk' with the 3500 mA ceiling yourself.")
    say("   - Recoil cancellation: firmware accel feedforward covers rotor inertia only, the oscillator")
    say("     supplies the load part (clamp +/-2000 mA); it reads the planned target once per tick, and")
    say("     delay 0 still has the tick zero-order hold (0.12 ms average).")
    say("   - The tap is a simulator-only disturbance; a real machine would need an external knock.")
    say("   - Single axis, linear belt, no position-dependent frequency inside a move, no racking mode.")
    say(f"  Gain normalisation: 1.0 = critical damping of the ideal free two-mass belt mode,")
    say(f"   c_crit = 2*M*w_rel = {norm['c_crit']:.0f} N s/m total "
        f"(M = {norm['m_rot_total']:.3f} kg rotors, w_rel/2pi = {norm['w_rel'] / (2 * math.pi):.0f} Hz),")
    say(f"   i.e. {0.5 * norm['c_crit'] * norm['lsb_per_n'] * DAMP_MA_PER_LSB:.0f} mA per motor per m/s "
        f"of estimated belt-deflection rate (rate law, B1-B3).")
    say("   Reaction-force law (B4-B5): K = fraction of the estimated belt force on the rotors that is")
    say("   added to the torque command (positive K lets the rotors yield to the belt).")
    say("   Observer: poles at rate/16 and 1.6x that (zeta 0.7), predictor form, so its output is the")
    say("   state expected one tick later, when the injection is actually applied.")

    # ---- A. Baseline ringdown of the existing cascade ----
    say("\n--- A. RINGDOWN OF THE EXISTING CASCADE ---")
    say(f"{'accel':>6} {'bed':>7} {'stage':<34} | {'f Hz':>6} {'zeta':>6} {'tap':>7} {'belt':>7} | {'ring':>7} {'corner':>8}")
    say("-" * 92)
    a_stages = (("stock", "Stock (no sync, LPF, mzv)"), ("eq_lpf", "+ equalizer, still LPF (mzv)"),
                ("notch", "+ BIQUAD_T notch for LPF (mzv)"),
                ("ff_mzv", "+ feedforward, smooth_mzv"), ("ff_zvd", "+ feedforward, flatness_zvd"))
    for accel in accels:
        for pos, f_plant in DAMP_POSITIONS:
            for key, label in a_stages:
                r = run_damping_case(lib, stages[key], accel, f_plant, hw_specs, rot_dist_mm=rot_dist_mm)
                r.update(accel=accel, pos=pos, stage=key)
                results["A"].append(r)
                say(f"{accel / 1000:5.0f}k {pos:>7} {label:<34} | {_fmt_fit(r)} | "
                    f"{r['ring_um']:5.1f}um {r['corner_um']:6.1f}um")

    # ---- B. Observer-based damping injection ----
    hdr = (f"{'f Hz':>6} {'zeta':>6} {'tap':>7} {'belt':>7} | {'ring':>7} {'corner':>8} {'late':>6} | "
           f"{'inj pk':>7} {'idle':>6} {'cmd pk':>7} {'est err':>7} | state")

    def b_row(prefix, r):
        say(f"{prefix} | {_fmt_fit(r)} | {r['ring_um']:5.1f}um {r['corner_um']:6.1f}um "
            f"{r['late_um']:4.1f}um | {r['peak_inj_ma']:5.0f}mA {r['idle_inj_rms_ma']:4.1f}mA "
            f"{r['peak_cmd_ma']:5.0f}mA {r['defl_err_um']:5.1f}um | {_fmt_state(r)}")

    def b_case(key, accel, f_plant=120.0, **kw):
        d = make_damp_config(hw_specs, rot_dist_mm, **kw)
        return run_damping_case(lib, stages[key], accel, f_plant, hw_specs, damp=d,
                                rot_dist_mm=rot_dist_mm)

    say("\n  Columns for section B: 'late' = belt-mode oscillation still present in the 40 ms before the tap")
    say("  (SUSTAINED if > 2 um, UNSTABLE if > 50 um, non-finite or firmware E-stop); 'inj pk' / 'cmd pk' =")
    say("  peak injected / peak total commanded current per motor; 'idle' = RMS injected current at")
    say("  standstill (0.72-0.80 s); 'est err' = RMS error of the observer's belt-deflection estimate.")

    say("\n--- B1. RATE LAW AS SPECIFIED: inj = -gain * c_crit * (estimated belt-deflection rate) ---")
    say("  Exact model, gain x loop rate. Base: feedforward + flatness_zvd, bed centre.")
    say(f"{'accel':>6} {'rate':>8} {'gain':>5} | {hdr}")
    say("-" * 122)
    for accel in accels:
        for div, rate_label in DAMP_RATES:
            for gain in (0.0, 0.1, 0.25, 0.5, 0.75, 1.0):
                r = b_case("ff_zvd", accel, outer_div=div, gain=gain)
                r.update(accel=accel, rate=rate_label, div=div, gain=gain)
                results["B_gain"].append(r)
                b_row(f"{accel / 1000:5.0f}k {rate_label:>8} {gain:5.2f}", r)

    model_cases = (
        ("stiffness -25%", dict(k_err=-0.25)),
        ("freq -12.3%", dict(k_err=0.877 ** 2 - 1.0)),
        ("exact", dict()),
        ("freq +12.3%", dict(k_err=1.123 ** 2 - 1.0)),
        ("stiffness +25%", dict(k_err=0.25)),
        ("load mass -25%", dict(m_err=-0.25)),
        ("load mass +25%", dict(m_err=0.25)),
    )
    say("\n--- B2. RATE LAW, OBSERVER MODEL ERROR (4167 Hz, bed centre, plant at 120 Hz) ---")
    say(f"{'accel':>6} {'model error':<18} {'gain':>5} | {hdr}")
    say("-" * 128)
    for accel in accels:
        for gain in (0.5, 1.0):
            for label, kw in model_cases:
                r = b_case("ff_zvd", accel, outer_div=6, gain=gain, **kw)
                r.update(accel=accel, case=label, gain=gain, law="rate")
                results["B_model"].append(r)
                b_row(f"{accel / 1000:5.0f}k {label:<18} {gain:5.2f}", r)

    say("\n--- B3. RATE LAW, WHAT ELSE CHANGES IT (4167 Hz, 60k, exact model, bed centre) ---")
    say("  'dev' = injection acts only on the deviation from the planned belt state (planned oscillator).")
    say("  Negative gain is the opposite sign of the specified law, shown for the sign of the effect only.")
    say(f"{'variant':<40} | {hdr}")
    say("-" * 126)
    rate_variants = (
        ("gain 0.5, encoder 4000 cpr (default)", "ff_zvd", dict(gain=0.5)),
        ("gain 0.5, encoder 65536 cpr", "ff_zvd", dict(gain=0.5, enc_cpr=65536.0)),
        ("gain 0.5, encoder unquantised", "ff_zvd", dict(gain=0.5, enc_cpr=0.0)),
        ("gain 0.5, observer poles 65 Hz", "ff_zvd", dict(gain=0.5, f_obs_hz=65.0)),
        ("gain 0.5, observer poles 130 Hz", "ff_zvd", dict(gain=0.5, f_obs_hz=130.0)),
        ("gain 0.5, observer poles 520 Hz", "ff_zvd", dict(gain=0.5, f_obs_hz=520.0)),
        ("gain 0.5, dev", "ff_zvd", dict(gain=0.5, use_ref=True)),
        ("gain 0.5, smooth_mzv base", "ff_mzv", dict(gain=0.5)),
        ("gain -0.25 (opposite sign)", "ff_zvd", dict(gain=-0.25)),
        ("gain -0.5 (opposite sign)", "ff_zvd", dict(gain=-0.5)),
    )
    for label, key, kw in rate_variants:
        r = b_case(key, 60000.0, outer_div=6, **kw)
        r.update(case=label, law="rate")
        results["B_sens"].append(r)
        b_row(f"{label:<40}", r)

    say("\n--- B4. REACTION-FORCE LAW: inj = +K * (estimated belt force on the rotors), so the rotors yield ---")
    say("  Not the law asked for; added because the rate law above removes damping in this servo-held plant.")
    say("  'dev' = acts only on the deviation from the planned belt force. Exact model, bed centre.")
    say(f"{'accel':>6} {'rate':>8} {'K':>5} {'dev':>4} | {hdr}")
    say("-" * 127)
    for accel in accels:
        for div, rate_label in DAMP_RATES:
            for k_gain, dev in ((0.25, True), (0.5, True), (1.0, True), (2.0, True), (1.0, False)):
                r = b_case("ff_zvd", accel, outer_div=div, force_gain=k_gain, use_ref=dev)
                r.update(accel=accel, rate=rate_label, div=div, force_gain=k_gain, dev=dev)
                results["B_variants"].append(r)
                b_row(f"{accel / 1000:5.0f}k {rate_label:>8} {k_gain:5.2f} {'yes' if dev else 'no':>4}", r)

    say("\n--- B5. REACTION-FORCE LAW K = 1.0 (dev), ROBUSTNESS (4167 Hz) ---")
    say("  Model error rows: plant at 120 Hz, observer and planned oscillator mis-set. Bed rows: observer,")
    say("  planned oscillator and smoother stay at 120 Hz while the plant frequency moves.")
    say(f"{'accel':>6} {'case':<32} | {hdr}")
    say("-" * 125)
    for accel in accels:
        rows = [(label, "ff_zvd", 120.0, kw) for label, kw in model_cases]
        rows += [
            ("bed +12.3% (plant 134.8 Hz)", "ff_zvd", 134.8, dict()),
            ("bed -12.3% (plant 105.2 Hz)", "ff_zvd", 105.2, dict()),
            ("encoder 65536 cpr", "ff_zvd", 120.0, dict(enc_cpr=65536.0)),
            ("encoder unquantised", "ff_zvd", 120.0, dict(enc_cpr=0.0)),
            ("observer poles 65 Hz", "ff_zvd", 120.0, dict(f_obs_hz=65.0)),
            ("observer poles 130 Hz", "ff_zvd", 120.0, dict(f_obs_hz=130.0)),
            ("observer poles 520 Hz", "ff_zvd", 120.0, dict(f_obs_hz=520.0)),
            ("smooth_mzv base", "ff_mzv", 120.0, dict()),
        ]
        for label, key, f_plant, kw in rows:
            r = b_case(key, accel, f_plant=f_plant, outer_div=6, force_gain=1.0, use_ref=True, **kw)
            r.update(accel=accel, case=label, law="force")
            results["B_model"].append(r)
            b_row(f"{accel / 1000:5.0f}k {label:<32}", r)

    # ---- C. Rotor recoil cancellation ----
    say("\n--- C. ROTOR RECOIL CANCELLATION (planned-trajectory belt oscillator at 4167 Hz, model fixed at 120 Hz) ---")
    say("  'ref' rows are the existing full feedforward without recoil cancellation; 'bed' shifts the plant.")
    say(f"{'accel':>6} {'smoother':<13} {'bed':>7} {'delay':>8} | {'f Hz':>6} {'zeta':>6} {'R2':>5} {'belt':>7} | "
        f"{'ring':>7} {'corner':>8} {'follow':>8} | {'inj pk':>7} {'cmd pk':>7} | state")
    say("-" * 122)
    for accel in accels:
        for sm_label, ref_key, rc_key in (("smooth_mzv", "ff_mzv", "rc_mzv"),
                                          ("flatness_zvd", "ff_zvd", "rc_zvd")):
            for pos, f_plant in DAMP_POSITIONS:
                rows = [("ref", ref_key, None)]
                for delay_ms in (0.0, 0.25, 0.5, 1.0):
                    rows.append((f"{delay_ms:.2f} ms", rc_key, make_damp_config(
                        hw_specs, rot_dist_mm, outer_div=6, observer=False, recoil=True,
                        recoil_delay_ms=delay_ms, clamp_ma=2000.0)))
                for delay_label, key, d in rows:
                    r = run_damping_case(lib, stages[key], accel, f_plant, hw_specs, damp=d,
                                         rot_dist_mm=rot_dist_mm, tap=False)
                    r.update(accel=accel, smoother=sm_label, pos=pos, delay=delay_label)
                    results["C"].append(r)
                    say(f"{accel / 1000:5.0f}k {sm_label:<13} {pos:>7} {delay_label:>8} | {_fmt_move_fit(r)} | "
                        f"{r['ring_um']:5.1f}um {r['corner_um']:6.1f}um {r['follow_um']:6.1f}um | "
                        f"{r['peak_inj_ma']:5.0f}mA {r['peak_cmd_ma']:5.0f}mA | {_fmt_state(r)}")
    return results


# ---- Suite 7 (--machines): multi-machine comparison from PrintSim specs ----
#
# One PrintSim spec describes a machine for both tools: PrintSim supplies the
# moving masses, the per-axis stiffness breakdown and the motor; this simulator
# runs the real firmware code on that machine as 2WD or AWD, with open-loop
# steppers or the TMC4671 FOC cascade, and reports the highest acceleration at
# which the toolhead corner error stays under a limit.

MACHINE_ACCEL_GRID = (10000.0, 15000.0, 20000.0, 25000.0, 30000.0, 40000.0, 50000.0,
                      60000.0, 80000.0, 100000.0, 125000.0, 150000.0, 200000.0)
MACHINE_FOC_BURST_A = 3.5          # Ouroboros / TMC4671 current ceiling
MACHINE_FOC_BURST_RATIO = 1.4      # burst current as a multiple of the motor's rated current
MACHINE_FF_CLAMP_FRACTION = 0.6    # share of the burst current reserved for torque feedforward
MACHINE_STEPPER_ZETA = 0.08        # assumed damping ratio of the rotor on its magnetic spring
MACHINE_STEPPER_BUS_FRACTION = 0.95
MACHINE_POS_BW_HZ = 25.0           # FOC position-loop bandwidth used by every other suite
MACHINE_REF_ACCEL = 25000.0        # fixed acceleration reported next to the usable figure
# Simulator-side feedforward settings (run_machine_case feedforward="exact" or a dict that
# overrides some of these): PWM steps per tick, planned targets one tick ahead instead of
# past ones, belt force from the planned load instead of one rigid mass, offsets rounded to
# the register LSBs, low-pass on the acceleration estimate (Hz, 0 = none)
# "table": instead of the simulator-side block, a simulated host computes the exact
# two-mass feedforward ahead of time and queues it through the firmware's real table
# code (tmc4671_sync_queue_ff, interpolated by the ISR at mid-tick); "table_phase" is the
# offset in PWM steps between the sync tick and the entry clocks, "table_entry_ticks"
# the spacing of the entries in sync ticks.
# "table_invert": the host signs its values against the drive's count direction.
# "table_polarity": "same" / "opposite" tells the firmware the mapping, "auto" makes it
# learn the mapping from the first motion (no table output for those few ticks).
FF_EXACT = {"div": 1, "lookahead": False, "two_mass": True, "quantize": False, "lpf_hz": 0.0,
            "table": False, "table_phase": 7, "table_entry_ticks": 1, "table_invert": False,
            "table_polarity": "same"}
FF_TABLE = {"table": True}
DEFAULT_PRINTSIM_SPEC = "examples/voron_monolith_awd.yaml"
DEFAULT_MACHINES = (
    ("Monolith 2WD (stand-in: AWD preset switched to 2WD)", DEFAULT_PRINTSIM_SPEC,
     {"gantry.drive_mode": "2wd"}),
    ("Monolith AWD preset", DEFAULT_PRINTSIM_SPEC, {}),
)
# (label, drive, feedforward, smoother)
MACHINE_CONFIGS = (
    ("Open-loop steppers, smooth_mzv", "stepper", False, "smooth_mzv"),
    ("Open-loop steppers, smooth_flatness_zvd", "stepper", False, "smooth_flatness_zvd"),
    ("FOC, no feedforward, smooth_mzv", "foc", False, "smooth_mzv"),
    ("FOC + feedforward, smooth_mzv", "foc", True, "smooth_mzv"),
    ("FOC + feedforward, smooth_flatness_zvd", "foc", True, "smooth_flatness_zvd"),
    ("FOC + feedforward, smooth_flatness_ei", "foc", True, "smooth_flatness_ei"),
)


class MachineCfg(ctypes.Structure):
    _fields_ = [
        ("m_load_kg", ctypes.c_double),
        ("i_max_lsb", ctypes.c_double),
        ("v_bus_eff", ctypes.c_double),
        ("step_run_a", ctypes.c_double),
        ("step_damp", ctypes.c_double),
        ("pos_bw_hz", ctypes.c_double),
        ("n_motors", ctypes.c_int),
        ("drive", ctypes.c_int),
        ("ff_single", ctypes.c_int),
        ("ff_exact", ctypes.c_int),
        ("ff_model_hz", ctypes.c_double),
        ("ff_model_zeta", ctypes.c_double),
        ("ff_clamp_lsb", ctypes.c_double),
        ("ff_lpf_hz", ctypes.c_double),
        ("ff_div", ctypes.c_int),
        ("ff_lookahead", ctypes.c_int),
        ("ff_two_mass", ctypes.c_int),
        ("ff_quantize", ctypes.c_int),
        ("ff_table", ctypes.c_int),
        ("ff_table_phase", ctypes.c_int),
        ("ff_table_entry_ticks", ctypes.c_int),
        ("ff_table_invert", ctypes.c_int),
        ("ff_table_polarity", ctypes.c_int),
        ("map_on", ctypes.c_int),
        ("map_smoother", ctypes.c_int),
        ("map_ff", ctypes.c_int),
        ("st_n", ctypes.c_int),
        ("map_origin_mm", ctypes.c_double),
        ("map_span_mm", ctypes.c_double),
        ("map_f0", ctypes.c_double),
        ("map_f1", ctypes.c_double),
        ("map_known_scale", ctypes.c_double),
        ("map_error", ctypes.c_double),
        ("map_f_ref", ctypes.c_double),
        ("st_t_sm", ctypes.c_double),
        ("st_a", ctypes.c_double * 12),
    ]


class MachineOut(ctypes.Structure):
    _fields_ = [
        ("peak_cur_ma", ctypes.c_double),
        ("peak_load_angle", ctypes.c_double),
        ("lost_sync", ctypes.c_int),
        ("limit_steps", ctypes.c_int),
        ("nonfinite", ctypes.c_int),
        ("table_applied", ctypes.c_int),
        ("table_underruns", ctypes.c_int),
        ("table_rejected", ctypes.c_int),
        ("table_polarity", ctypes.c_int),
        ("table_fault", ctypes.c_int),
    ]


def default_printsim_dir():
    env = os.environ.get("PRINTSIM_DIR")
    return pathlib.Path(env) if env else REPO_ROOT.parent / "printsim"


def parse_machine_arg(text):
    """Parse ``LABEL=SPEC[,dotted.key=value,...]`` into (label, spec, overrides)."""
    label, sep, rest = text.partition("=")
    if not sep or not label.strip() or not rest.strip():
        raise ValueError(f"--machine expects LABEL=SPEC[,key=value,...], got '{text}'")
    parts = [part.strip() for part in rest.split(",")]
    overrides = {}
    for item in parts[1:]:
        key, sep, val = item.partition("=")
        if not sep or not key.strip():
            raise ValueError(f"--machine override '{item}' is not key=value")
        overrides[key.strip()] = _parse_scalar(val.strip())
    return label.strip(), parts[0], overrides


def _parse_scalar(val):
    if val.lower() in ("true", "false"):
        return val.lower() == "true"
    for cast in (int, float):
        try:
            return cast(val)
        except ValueError:
            pass
    return val


def apply_spec_overrides(spec, overrides):
    """Return a deep copy of a PrintSim spec dict with dotted-path overrides set."""
    out = copy.deepcopy(spec)
    for path, value in (overrides or {}).items():
        node = out
        keys = path.split(".")
        for key in keys[:-1]:
            node = node.setdefault(key, {})
        node[keys[-1]] = value
    return out


def run_printsim_evaluate(spec, printsim_dir=None):
    """Evaluate a PrintSim spec dict with the PrintSim CLI and return its JSON.

    Results are cached per spec content in the system temp directory, because
    one evaluation takes a few seconds and the suite asks for the same machines
    repeatedly.
    """
    import yaml

    printsim_dir = pathlib.Path(printsim_dir or default_printsim_dir())
    text = yaml.safe_dump(spec, sort_keys=True)
    key = hashlib.sha1(text.encode()).hexdigest()[:16]
    cache_dir = pathlib.Path(tempfile.gettempdir()) / "kalico_sim_printsim_cache"
    cache_file = cache_dir / f"{key}.json"
    if cache_file.exists():
        try:
            return json.loads(cache_file.read_text())
        except ValueError:
            pass
    if not (printsim_dir / "pyproject.toml").exists():
        raise RuntimeError(
            f"PrintSim not found at {printsim_dir}; set PRINTSIM_DIR or pass --printsim-dir")
    with tempfile.TemporaryDirectory() as tmp:
        spec_file = pathlib.Path(tmp) / "machine.yaml"
        spec_file.write_text(text)
        proc = subprocess.run(
            ["uv", "run", "printsim", "evaluate", str(spec_file), "--json"],
            cwd=str(printsim_dir), capture_output=True, text=True,
        )
    start = proc.stdout.find("{")
    if proc.returncode != 0 or start < 0:
        raise RuntimeError(
            "printsim evaluate failed:\n" + (proc.stderr or proc.stdout)[-800:])
    result = json.loads(proc.stdout[start:])
    keep = {
        "geometry": {"mass_summary": result["geometry"]["mass_summary"]},
        "modal_fea": {k: result["modal_fea"].get(k) for k in ("shaper_x", "shaper_y")},
        "kinematics": {k: result["kinematics"].get(k) for k in (
            "drive_mode", "xy_motor_count", "pulley_circumference_mm")},
    }
    graphs = result["modal_fea"].get("shaper_graphs") or {}
    keep["modal_fea"]["damping"] = {
        ax: (graphs.get(ax) or {}).get("damping_ratio") for ax in ("x", "y")}
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(keep))
    return keep


def locked_rotor_freq(shaper):
    """Locked-rotor axis frequency from PrintSim's stiffness breakdown.

    PrintSim reports the belt, bracket and structural stiffness of an axis each
    as the frequency it would give the moving mass alone. With the rotor held,
    those compliances act in series; the motor's own compliance is left out
    because the simulator models the motor explicitly.
    """
    inv = 0.0
    for key in ("belt_freq_hz", "bracket_freq_hz", "structural_freq_hz"):
        f = float(shaper.get(key) or 0.0)
        if f > 0.0:
            inv += 1.0 / (f * f)
    if inv <= 0.0:
        raise ValueError("PrintSim result has no belt, bracket or structural frequency")
    return 1.0 / math.sqrt(inv)


def machine_from_printsim(label, spec, evald):
    """Build the simulator's machine description from a PrintSim spec + result."""
    kin_spec = spec.get("kinematics") or {}
    motor = kin_spec.get("xy_stepper") or {}
    kin = evald["kinematics"]
    n_motors = int(kin.get("xy_motor_count") or (4 if kin.get("drive_mode") == "awd" else 2))
    if n_motors not in (2, 4):
        raise ValueError(f"{label}: unsupported XY motor count {n_motors}")
    masses = evald["geometry"]["mass_summary"]
    rated = float(motor.get("rated_current_a", 2.5))
    axes = {}
    for ax in ("x", "y"):
        shaper = evald["modal_fea"]["shaper_" + ax]
        zeta = (evald["modal_fea"].get("damping") or {}).get(ax)
        axes[ax] = {
            "mass_kg": float(masses[ax + "_moving_mass_g"]) * 1e-3,
            "freq_hz": locked_rotor_freq(shaper),
            "zeta": float(zeta) if zeta else 0.05,
            "printsim_freq_hz": float(shaper.get("effective_freq_hz") or 0.0),
            "printsim_max_accel": float(shaper.get("max_accel_mm_s2") or 0.0),
            "printsim_shaper": str(shaper.get("recommended_shaper") or ""),
        }
    return {
        "label": label,
        "n_motors": n_motors,
        "drive_mode": "awd" if n_motors == 4 else "2wd",
        "spec_drive": "stepper"
        if kin_spec.get("drive_type", "open_loop_stepper") == "open_loop_stepper" else "foc",
        "rot_dist_mm": float(kin.get("pulley_circumference_mm") or 40.0),
        "axes": axes,
        "motor": {
            "name": str(motor.get("name", "unnamed motor")),
            "hold_torque_nm": float(motor.get("holding_torque_nm", 0.55)),
            "rated_a": rated,
            "run_a": float(motor.get("run_current_a", rated)),
            "r_ohm": float(motor.get("phase_resistance_ohm", 1.2)),
            "l_h": float(motor.get("inductance_mh", 1.6)) * 1e-3,
            "npp": float(motor.get("steps_per_rev", 200)) / 4.0,
            "j_kg_m2": float(motor.get("rotor_inertia_kg_m2", 8.2e-6)),
            "v_supply": float(motor.get("supply_voltage_v", 48.0)),
        },
    }


def load_printsim_machine(label, spec_path, overrides=None, printsim_dir=None, evaluate=None):
    """Load one machine: read the PrintSim YAML spec, apply overrides, evaluate it."""
    import yaml

    printsim_dir = pathlib.Path(printsim_dir or default_printsim_dir())
    path = pathlib.Path(spec_path)
    if not path.is_absolute() and not path.exists():
        path = printsim_dir / path
    spec = apply_spec_overrides(yaml.safe_load(path.read_text()), overrides)
    evald = (evaluate or run_printsim_evaluate)(spec, printsim_dir)
    return machine_from_printsim(label, spec, evald)


def machine_loop_params(mach, axis):
    """Per-belt-loop quantities for one axis of a CoreXY machine.

    A pure X or Y move shares the moving mass equally between the two belt
    loops, and each loop has one motor (2WD) or two (AWD).
    """
    m = mach["motor"]
    r_p = (mach["rot_dist_mm"] * 1e-3) / (2.0 * math.pi)
    n_loop = mach["n_motors"] // 2
    m_loop = 0.5 * mach["axes"][axis]["mass_kg"]
    m_rot = m["j_kg_m2"] / (r_p * r_p)
    kt = m["hold_torque_nm"] / m["rated_a"]
    f_lr = mach["axes"][axis]["freq_hz"]
    k_belt = m_loop * (2.0 * math.pi * f_lr) ** 2
    # Open-loop stepper: linearised magnetic spring of one motor, at the belt
    k_motor = m["npp"] * kt * m["run_a"] / (r_p * r_p)
    # Lowest mode of rotor(s)-on-magnetic-spring + belt + load: what a resonance
    # test on the open-loop machine would report
    m1, k1 = n_loop * m_rot, n_loop * k_motor
    b = (k1 + k_belt) / m1 + k_belt / m_loop
    c = k1 * k_belt / (m1 * m_loop)
    w2 = 0.5 * (b - math.sqrt(max(b * b - 4.0 * c, 0.0)))
    return {
        "r_p": r_p, "n_loop": n_loop, "m_loop": m_loop, "m_rot": m_rot, "kt": kt,
        "f_locked": f_lr, "f_stepper": math.sqrt(w2) / (2.0 * math.pi),
        "k_motor": k_motor,
        # Inertial current per motor per m/s^2: its own rotor plus its share of the load
        "aff_ma": (m_rot + m_loop / n_loop) * r_p / kt * 1000.0,
    }


def machine_current_limits(mach, feedforward):
    """(torque limit mA, feedforward clamp mA) for the FOC cascade.

    The TMC4671 adds the 0x65 offset after the torque limiter, so the two have
    to share the burst current: limit + clamp == burst.
    """
    burst = min(MACHINE_FOC_BURST_A, MACHINE_FOC_BURST_RATIO * mach["motor"]["rated_a"]) * 1e3
    clamp = MACHINE_FF_CLAMP_FRACTION * burst if feedforward else 0.0
    return burst - clamp, clamp


def run_machine_case(lib, sd, bq, ts, mach, axis, drive, feedforward, smoother_name,
                     accel, f_scale=1.0, speed=300.0, pos_bw_hz=MACHINE_POS_BW_HZ,
                     kernel=None, bed=None):
    """Run one single-axis move on one machine configuration; returns a dict.

    ``kernel(f_tuned, zeta)`` returning ``(coeffs, t_sm)`` replaces the named
    smoother when given (the --stretch suite uses it for window lengths that
    are not registered smoothers). ``feedforward`` is False, True (the firmware
    feedforward step at the 1 kHz sync tick), ``"exact"`` (a two-mass
    feedforward at the PWM rate with no tick delay: simulator only, an upper
    bound on what the drive could be made to do) or a dict of simulator-side
    feedforward settings, see ``FF_EXACT``.

    ``bed`` (the --chain suite) makes the belt frequency change along the axis:
    a dict with ``origin`` (bed position of the start of the move, mm),
    ``span`` (bed length, mm), ``spread`` (the frequency runs from
    ``f * (1 + spread)`` at 0 to ``f * (1 - spread)`` at ``span``), ``error``
    (fractional error of the host's map), ``mapped`` (the smoother's stretch
    term and the feedforward load model follow the map) and ``window`` (the
    smooth_flatness window the stretch kernel is built for). ``f_scale`` is
    not used with it.
    """
    lp = machine_loop_params(mach, axis)
    m = mach["motor"]
    ax = mach["axes"][axis]
    rot = mach["rot_dist_mm"]
    foc = drive == "foc"
    pair = lp["n_loop"] == 2
    # A calibration finds the locked-rotor frequency on a servo (project rule) and
    # the coupled motor-spring + belt frequency on an open-loop machine
    f_tuned = lp["f_locked"] if foc else lp["f_stepper"]
    if kernel is not None:
        C, t_sm = kernel(f_tuned, ax["zeta"])
    else:
        smoother_func = {cfg.name: cfg.init_func for cfg in sd.INPUT_SMOOTHERS}[smoother_name]
        C, t_sm = smoother_func(f_tuned, ax["zeta"], normalize_coeffs=False)
    arr = (ctypes.c_double * len(C))(*C)

    # An empty settings dict still asks for the simulator-side block (all defaults)
    feedforward_on = bool(feedforward) or isinstance(feedforward, dict)
    limit_ma, clamp_ma = machine_current_limits(mach, feedforward_on)
    ff_model = None
    if foc and feedforward == "exact":
        ff_model = FF_EXACT
    elif foc and isinstance(feedforward, dict):
        ff_model = dict(FF_EXACT, **feedforward)
    table_ff = ff_model is not None and bool(ff_model["table"])
    exact_ff = ff_model is not None
    if foc and feedforward_on and not exact_ff:
        ff_p = ts.calc_feedforward_params(
            1000, vel_gain=1.0, accel_ma_per_m_s2=lp["aff_ma"], accel_lpf_hz=150.0,
            max_torque_ma=clamp_ma, rotation_distance=rot)
    elif table_ff:
        # Gains stay 0 (the in-ISR differences are not used); the torque clamp is the
        # one the MCU applies to table values
        ff_p = ts.calc_feedforward_params(1000, max_torque_ma=clamp_ma, rotation_distance=rot)
    else:
        ff_p = ts.calc_feedforward_params(1000, rotation_distance=rot)
    if foc and pair:
        eq_p = ts.calc_equalizer_params(1000, bandwidth_hz=2.0, rotation_distance=rot)
        hg = ts.calc_equalizer_hardening_params(
            1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0,
            rotation_distance=rot)
        zoh = 1
    else:
        eq_p, hg, zoh = (0, 0, 500), (0, 0, 0), 0
    fs_pwm = 25000.0
    if foc:
        bq_c = bq.biquad_tmc(*bq.biquad_notch_depth(fs_pwm, lp["f_locked"], 2.0, -12.0))
    else:
        bq_c = bq.biquad_tmc(*bq.biquad_lpf(fs_pwm, 1200.0, 0.707))

    cfg = MachineCfg()
    cfg.m_load_kg = lp["m_loop"]
    cfg.i_max_lsb = limit_ma / 1.272
    cfg.n_motors = lp["n_loop"]
    cfg.drive = 0 if foc else 1
    cfg.ff_single = 1 if (foc and feedforward_on and not exact_ff and not pair) else 0
    cfg.ff_exact = 1 if (exact_ff and not table_ff) else 0
    cfg.ff_table = 1 if table_ff else 0
    if table_ff:
        cfg.ff_table_phase = int(ff_model["table_phase"]) % 25
        cfg.ff_table_entry_ticks = max(1, int(ff_model["table_entry_ticks"]))
        cfg.ff_table_invert = 1 if ff_model["table_invert"] else 0
        cfg.ff_table_polarity = ts.FF_TABLE_POLARITIES[ff_model["table_polarity"]]
    cfg.ff_model_hz = f_tuned
    cfg.ff_model_zeta = ax["zeta"]
    cfg.ff_clamp_lsb = clamp_ma / 1.272
    if exact_ff:
        cfg.ff_div = int(ff_model["div"])
        cfg.ff_lookahead = 1 if ff_model["lookahead"] else 0
        cfg.ff_two_mass = 1 if ff_model["two_mass"] else 0
        cfg.ff_quantize = 1 if ff_model["quantize"] else 0
        cfg.ff_lpf_hz = float(ff_model["lpf_hz"])
    if foc:
        cfg.v_bus_eff = m["v_supply"] * (31440.0 / 32768.0)
    else:
        cfg.v_bus_eff = m["v_supply"] * MACHINE_STEPPER_BUS_FRACTION
    plant_freq = lp["f_locked"] * f_scale
    if bed is not None:
        cfg.map_on = 1
        cfg.map_origin_mm = float(bed["origin"])
        cfg.map_span_mm = float(bed["span"])
        cfg.map_f0 = lp["f_locked"] * (1.0 + bed["spread"])
        cfg.map_f1 = lp["f_locked"] * (1.0 - bed["spread"])
        # A resonance test reads the coupled frequency on an open-loop machine
        cfg.map_known_scale = f_tuned / lp["f_locked"]
        cfg.map_error = float(bed.get("error", 0.0))
        cfg.map_f_ref = f_tuned
        plant_freq = lp["f_locked"]
        if bed.get("mapped"):
            st_c, st_t = sd.get_flatness_stretch_kernel(
                f_tuned, normalize_coeffs=False, window_alpha=bed.get("window"))
            cfg.map_smoother = 1
            cfg.map_ff = 1
            cfg.st_n = len(st_c)
            cfg.st_t_sm = st_t
            for i, c in enumerate(st_c):
                cfg.st_a[i] = c
    cfg.pos_bw_hz = pos_bw_hz
    cfg.step_run_a = m["run_a"]
    cfg.step_damp = 2.0 * MACHINE_STEPPER_ZETA * math.sqrt(lp["k_motor"] * lp["m_rot"])
    out = MachineOut()
    res = SimResult1D()
    lib.sim_set_machine(ctypes.byref(cfg), ctypes.byref(out))
    try:
        lib.run_sim_1d(
            len(C), arr, t_sm, 1 if (foc and pair) else 0,
            eq_p[0], eq_p[1], eq_p[2], hg[0], hg[1], hg[2], zoh,
            ff_p[0], ff_p[1], ff_p[2], ff_p[3], ff_p[4],
            bq_c[0], bq_c[1], bq_c[3], bq_c[4], bq_c[5],
            rot, speed, accel, plant_freq, ax["zeta"],
            # Pulley runout: the pair's two pulleys are modelled with opposite phase, so it
            # mostly cancels at the toolhead; on a single motor it would add a fixed
            # +/-50 um position error that has nothing to do with acceleration
            0.12 if (pair and foc) else 0.0, 0.05 if pair else 0.0, 0, 0, 0,
            m["r_ohm"], m["l_h"], m["npp"], lp["kt"], m["j_kg_m2"],
            ctypes.byref(res),
        )
    finally:
        lib.sim_set_machine(None, None)
    return {
        "corner_um": res.corner_rounding_um,
        "ring_um": res.post_corner_ring_um,
        "follow_um": res.peak_follow_err_um,
        "vdq_v": res.peak_vdq_v,
        "peak_cur_ma": out.peak_cur_ma,
        "load_angle": out.peak_load_angle,
        "lost_sync": bool(out.lost_sync),
        "limit_steps": out.limit_steps,
        "shutdown": res.shutdown_triggered != 0,
        "nonfinite": bool(out.nonfinite),
        "f_tuned": f_tuned,
        "table_applied": out.table_applied,
        "table_underruns": out.table_underruns,
        "table_rejected": out.table_rejected,
        "table_polarity": out.table_polarity,
        "table_fault": bool(out.table_fault),
    }


def machine_case_failure(case, corner_limit_um, ring_limit_um=None):
    """Why a case does not count as usable, or None."""
    if case["nonfinite"]:
        return "diverged"
    if case["lost_sync"]:
        return "lost steps"
    if case["shutdown"]:
        return "E-stop"
    if case["corner_um"] > corner_limit_um:
        return "corner error"
    if ring_limit_um is not None and case["ring_um"] > ring_limit_um:
        return "ring"
    return None


def find_usable_accel(run_case, corner_limit_um, freq_spread, grid=MACHINE_ACCEL_GRID,
                      refine_steps=4, ring_limit_um=None):
    """Highest acceleration at which every axis and bed position passes.

    ``run_case(axis, accel, f_scale)`` returns a case dict. The search walks the
    grid upward and stops at the first acceleration where any case fails (the
    corner-error metric is not monotonic, so a pass above a failure does not
    count), then bisects between the last pass and that failure.

    Returns (usable_accel or 0.0, limiting dict or None).
    """
    scales = (1.0, 1.0 + freq_spread, 1.0 - freq_spread) if freq_spread else (1.0,)

    def check(accel):
        for axis in ("x", "y"):
            for scale in scales:
                case = run_case(axis, accel, scale)
                reason = machine_case_failure(case, corner_limit_um, ring_limit_um)
                if reason is not None:
                    return {"axis": axis, "f_scale": scale, "reason": reason,
                            "accel": accel, "case": case}
        return None

    last_pass, first_fail = 0.0, None
    for accel in grid:
        failure = check(accel)
        if failure is not None:
            first_fail = failure
            break
        last_pass = accel
    if first_fail is None:
        return last_pass, None
    lo, hi = last_pass, first_fail["accel"]
    if lo > 0.0:
        for _ in range(refine_steps):
            mid = 0.5 * (lo + hi)
            failure = check(mid)
            if failure is None:
                lo = mid
            else:
                hi, first_fail = mid, failure
    return lo, first_fail


def _fmt_accel(val, grid_max):
    if val <= 0.0:
        return "< %.0fk" % (MACHINE_ACCEL_GRID[0] / 1000.0)
    if val >= grid_max:
        return ">= %.0fk" % (grid_max / 1000.0)
    return "%.0f" % (round(val / 500.0) * 500.0)


def _fmt_limit(failure):
    if failure is None:
        return "none up to the top of the grid"
    pos = {1.0: "centre"}.get(failure["f_scale"], "%+.1f%%" % ((failure["f_scale"] - 1.0) * 100.0))
    return "%s on %s, bed %s" % (failure["reason"], failure["axis"].upper(), pos)


def machine_reference_point(run_case, freq_spread, accel=MACHINE_REF_ACCEL):
    """Worst corner error and ring over both axes and the bed spread at one accel."""
    scales = (1.0, 1.0 + freq_spread, 1.0 - freq_spread) if freq_spread else (1.0,)
    cases = [run_case(axis, accel, scale) for axis in ("x", "y") for scale in scales]
    return {
        "corner_um": max(c["corner_um"] for c in cases),
        "ring_um": max(c["ring_um"] for c in cases),
        "peak_cur_ma": max(c["peak_cur_ma"] for c in cases),
        "failed": any(c["lost_sync"] or c["shutdown"] or c["nonfinite"] for c in cases),
    }


def run_suite_machines(lib, sd, bq, ts, machines, corner_limit_um=100.0,
                       freq_spread=SIM_BED_SPREAD,
                       speed=300.0, pos_bw_hz=MACHINE_POS_BW_HZ, detail=False, verbose=True):
    """Compare machines and drive configurations; returns the result rows."""
    grid_max = MACHINE_ACCEL_GRID[-1]
    rows = []
    if verbose:
        print("\n[SUITE 7] MULTI-MACHINE USABLE ACCELERATION (PrintSim specs, real firmware sync code)")
        print(f"  Usable accel: highest acceleration at which toolhead corner error stays <= "
              f"{corner_limit_um:.0f} um on X and Y,")
        print(f"   at bed centre and with the belt frequency +/-{freq_spread * 100.0:.1f}%, "
              f"with no lost steps and no E-stop ({speed:.0f} mm/s reversal).")
        print("  Model and simplifications:")
        print("   - Per axis, one belt loop carries half the moving mass with 1 motor (2WD) or 2 (AWD);")
        print("     diagonal moves, racking and the second axis are not simulated here.")
        print("   - Locked-rotor frequency = PrintSim belt, bracket and structural stiffness in series;")
        print("     moving masses, pulley and motor come from the same PrintSim spec.")
        print("   - Open-loop stepper: rotor on a magnetic spring, torque = kt * I_run * sin(50 * angle"
              f" error), rotor damping ratio {MACHINE_STEPPER_ZETA:.2f}")
        print(f"     (assumed), current limited by {MACHINE_STEPPER_BUS_FRACTION:.0%} of the supply at"
              " speed. Smoother tuned to the coupled frequency.")
        print(f"   - FOC: the simulator's TMC4671 cascade ({pos_bw_hz:.0f} Hz position loop, -12 dB notch),"
              " smoother tuned to the locked-rotor")
        print(f"     frequency. Burst current = min({MACHINE_FOC_BURST_A:.1f} A, "
              f"{MACHINE_FOC_BURST_RATIO:.1f} x rated); with feedforward, "
              f"{MACHINE_FF_CLAMP_FRACTION:.0%} of it is the 0x65 clamp")
        print("     and the rest the torque limit. Servo gains are the AWD tune on every machine.")
        print("   - AWD FOC runs the real sync ISR (equalizer + feedforward). 2WD FOC feedforward runs the"
              " firmware's")
        print("     feedforward step per motor in the simulator only: the firmware cannot do that yet.")
        print("   - An open-loop AWD pair is assumed phase-aligned; a FOC pair starts 0.12 mm apart, as in"
              " the other suites.")
        print("   - Corner error is the distance by which the toolhead misses the turnaround point. It is"
              " the net of kernel")
        print("     rounding (falls short), belt and motor-spring stretch (throws long) and servo error,"
              " which partly cancel,")
        print("     so it is not monotonic in acceleration and a small value is not proof of a clean"
              " corner: read it with the ring.")
        print("   - The open-loop stepper is ideal: no mid-band resonance, detent torque or microstep"
              " error, so its figures are optimistic.")
        print("   - Not hardware-verified.")
    for mach in machines:
        m = mach["motor"]
        if verbose:
            print(f"\n--- {mach['label']} ---")
            print(f"  {mach['n_motors']} XY motors ({mach['drive_mode'].upper()}), "
                  f"{mach['rot_dist_mm']:.0f} mm/rev, motor: {m['name']} "
                  f"({m['hold_torque_nm']:.2f} N m at {m['rated_a']:.1f} A, run {m['run_a']:.1f} A, "
                  f"{m['v_supply']:.0f} V)")
            for axis in ("x", "y"):
                a = mach["axes"][axis]
                lp = machine_loop_params(mach, axis)
                print(f"  {axis.upper()}: {a['mass_kg'] * 1e3:.0f} g moving, locked-rotor "
                      f"{lp['f_locked']:.1f} Hz, open-loop coupled {lp['f_stepper']:.1f} Hz, "
                      f"zeta {a['zeta']:.3f}, feedforward {lp['aff_ma']:.1f} mA/(m/s^2) | PrintSim: "
                      f"{a['printsim_shaper']} @ {a['printsim_freq_hz']:.1f} Hz, "
                      f"{a['printsim_max_accel']:.0f} mm/s^2")
            ref_k = MACHINE_REF_ACCEL / 1000.0
            print(f"  {'Configuration':<42} | {'usable accel':>12} | "
                  f"{'corner/ring @%.0fk' % ref_k:>17} | limited by")
            print("  " + "-" * 118)
        for label, drive, feedforward, smoother in MACHINE_CONFIGS:
            def run_case(axis, accel, f_scale, _d=drive, _f=feedforward, _s=smoother):
                return run_machine_case(lib, sd, bq, ts, mach, axis, _d, _f, _s, accel,
                                        f_scale=f_scale, speed=speed, pos_bw_hz=pos_bw_hz)
            usable, failure = find_usable_accel(run_case, corner_limit_um, freq_spread)
            ref = machine_reference_point(run_case, freq_spread)
            note = ""
            if drive == "foc" and feedforward and mach["n_motors"] == 2:
                note = " [feedforward simulated, not in firmware]"
            rows.append({"machine": mach["label"], "config": label, "drive": drive,
                         "feedforward": feedforward, "smoother": smoother,
                         "usable_accel": usable, "failure": failure, "reference": ref})
            if verbose:
                ref_txt = ("failed" if ref["failed"]
                           else "%4.0f / %3.0f um" % (ref["corner_um"], ref["ring_um"]))
                print(f"  {label:<42} | {_fmt_accel(usable, grid_max):>12} | {ref_txt:>17} | "
                      f"{_fmt_limit(failure)}{note}")
                if detail:
                    scales = ((1.0, 1.0 + freq_spread, 1.0 - freq_spread) if freq_spread
                              else (1.0,))
                    for accel in MACHINE_ACCEL_GRID:
                        cells = []
                        for axis in ("x", "y"):
                            cs = [run_case(axis, accel, sc) for sc in scales]
                            flag = "!" if any(c["lost_sync"] or c["shutdown"] for c in cs) else ""
                            cells.append("%s corner %4.0f ring %3.0f%s" % (
                                axis.upper(), max(c["corner_um"] for c in cs),
                                max(c["ring_um"] for c in cs), flag))
                        print(f"      {accel / 1000.0:5.0f}k  " + "   ".join(cells))
    return rows


# ---------------------------------------------------------------------------
# Suite 8 (--stretch): belt-stretch compensation with a short smoothing window
# ---------------------------------------------------------------------------
# smooth_flatness sends the motor "smoothed path + K * acceleration", K = 1 / (2 pi f)^2,
# which puts back the belt stretch. With that term present the smoothing window no
# longer has to be about one belt period long. This suite shortens the window and asks
# how much acceleration that buys on each machine and drive, as a function of how well
# the belt frequency (and so K) is known where the toolhead is.

STRETCH_WINDOWS = (0.70, 0.55, 0.45, 0.35)        # window as a multiple of the belt period
STRETCH_FREQ_ERRORS = (0.0, 0.01, 0.02, 0.05, 0.123)
STRETCH_REFERENCE = "smooth_mzv"
STRETCH_RING_LIMIT_UM = 50.0
# (label, drive, feedforward)
STRETCH_DRIVES = (
    ("Open-loop steppers", "stepper", False),
    ("FOC, firmware feedforward", "foc", True),
    ("FOC, exact feedforward (simulator only)", "foc", "exact"),
)
_STRETCH_LIMIT_CODE = {"corner error": "c", "ring": "r", "lost steps": "s", "E-stop": "e",
                       "diverged": "d"}


def stretch_comp_coeffs(alpha, damping_ratio):
    """Descending-power coefficients of the stretch-compensating kernel in tau.

    The belt inverse ``1 + (2 zeta / w) D + D^2 / w^2`` applied to the sextic bell
    ``(35/16) (1 - 4 tau^2)^3`` over a window of ``alpha`` belt periods. At
    ``alpha = FLATNESS_WINDOW_ALPHA`` this is ``smooth_flatness`` exactly.
    """
    scale = 35.0 / 16.0
    inv_w2 = 1.0 / ((2.0 * math.pi * alpha) ** 2)
    damp_c = damping_ratio / (math.pi * alpha)
    return [
        scale * (-64.0),
        scale * (-384.0 * damp_c),
        scale * (48.0 - 1920.0 * inv_w2),
        scale * (192.0 * damp_c),
        scale * (-12.0 + 576.0 * inv_w2),
        scale * (-24.0 * damp_c),
        scale * (1.0 - 24.0 * inv_w2),
    ]


def stretch_comp_kernel(sd, alpha):
    """Kernel factory for run_machine_case: (shaper_freq, zeta) -> (coeffs, t_sm)."""
    def kernel(shaper_freq, damping_ratio):
        return sd.init_smoother(stretch_comp_coeffs(alpha, damping_ratio),
                                alpha / shaper_freq, False)
    return kernel


def stretch_motor_accel_factor(sd, alpha, damping_ratio=0.05):
    """Worst-case motor acceleration as a multiple of the toolhead's (kernel L1 norm)."""
    C, t_sm = sd.init_smoother(stretch_comp_coeffs(alpha, damping_ratio), alpha / 100.0, True)
    return sd.get_smoother_l1_norm(C, t_sm)


def _fmt_stretch_cell(usable, failure, grid_max):
    code = "" if failure is None else _STRETCH_LIMIT_CODE.get(failure["reason"], "?")
    return ("%s %s" % (_fmt_accel(usable, grid_max), code)).strip()


def run_suite_stretch(lib, sd, bq, ts, machines, corner_limit_um=100.0,
                      ring_limit_um=STRETCH_RING_LIMIT_UM, speed=300.0,
                      pos_bw_hz=MACHINE_POS_BW_HZ, windows=STRETCH_WINDOWS,
                      freq_errors=STRETCH_FREQ_ERRORS, drives=STRETCH_DRIVES,
                      grid=MACHINE_ACCEL_GRID, verbose=True):
    """Usable acceleration with a short stretch-compensating kernel; returns the rows."""
    grid_max = grid[-1]
    kernels = [(STRETCH_REFERENCE, None, None)]
    kernels += [("stretch comp, window %.2f / f" % a, a, stretch_comp_kernel(sd, a))
                for a in windows]
    rows = []
    if verbose:
        print("\n[SUITE 8] BELT-STRETCH COMPENSATION WITH A SHORT SMOOTHING WINDOW")
        print("  Kernel: motor = smoothed path + K * acceleration, K = 1 / (2 pi f)^2 (the"
              " smooth_flatness form),")
        print("   with the smoothing window shortened from 0.70 belt periods."
              f" Reference: {STRETCH_REFERENCE}.")
        print(f"  Usable accel: highest acceleration with corner error <= {corner_limit_um:.0f} um"
              f" and ring <= {ring_limit_um:.0f} um on X and Y,")
        print(f"   no lost steps and no E-stop ({speed:.0f} mm/s reversal), with the belt"
              " frequency off by the column's error")
        print("   in both directions. The error column stands for how well K is known where the"
              " toolhead is:")
        print("   5% is about one K for the whole bed of an AWD CoreXY (belt-length model:"
              " 2-5.5%), the smaller")
        print("   ones are a K mapped by position, and 12.3% is the wider spread assumed before.")
        print("  After each figure: c = corner error, r = ring, s = lost steps, e = E-stop"
              " stopped it.")
        print("  Motor accel x: worst-case motor acceleration as a multiple of the toolhead's"
              " (back-to-back short moves).")
        print(f"  FOC position loop {pos_bw_hz:.0f} Hz. 'Exact feedforward' is a two-mass"
              " feedforward at the PWM rate with no")
        print("   tick delay: the firmware does not have it (its feedforward runs at the 1 kHz"
              " sync tick and treats")
        print("   motor and toolhead as one mass). It shows what the drive could do, not what"
              " it does today.")
        print("  Other model limits are those of the --machines suite. Not hardware-verified.")
    for mach in machines:
        if verbose:
            print(f"\n--- {mach['label']} ---")
            for axis in ("x", "y"):
                lp = machine_loop_params(mach, axis)
                print(f"  {axis.upper()}: locked-rotor {lp['f_locked']:.1f} Hz, open-loop coupled "
                      f"{lp['f_stepper']:.1f} Hz")
        for d_label, drive, feedforward in drives:
            if verbose:
                head = " | ".join("%9s" % ("+/-%.1f%%" % (e * 100.0)) for e in freq_errors)
                print(f"\n  {d_label}")
                print(f"  {'kernel':<30} | {'motor accel x':>13} | {head}")
                print("  " + "-" * (50 + 12 * len(freq_errors)))
            by_error = {e: {} for e in freq_errors}
            for k_label, alpha, kernel in kernels:
                cells = []
                for err in freq_errors:
                    def run_case(axis, accel, f_scale, _k=kernel):
                        return run_machine_case(
                            lib, sd, bq, ts, mach, axis, drive, feedforward,
                            STRETCH_REFERENCE, accel, f_scale=f_scale, speed=speed,
                            pos_bw_hz=pos_bw_hz, kernel=_k)
                    usable, failure = find_usable_accel(
                        run_case, corner_limit_um, err, grid=grid, ring_limit_um=ring_limit_um)
                    rows.append({"machine": mach["label"], "drive": d_label, "kernel": k_label,
                                 "window": alpha, "freq_error": err, "usable_accel": usable,
                                 "failure": failure})
                    by_error[err][k_label] = usable
                    cells.append("%9s" % _fmt_stretch_cell(usable, failure, grid_max))
                if verbose:
                    factor = 1.0 if alpha is None else stretch_motor_accel_factor(sd, alpha)
                    print(f"  {k_label:<30} | {factor:>12.2f}x | " + " | ".join(cells))
            if verbose:
                gains = []
                for err in freq_errors:
                    ref = by_error[err][STRETCH_REFERENCE]
                    best = max(v for k, v in by_error[err].items() if k != STRETCH_REFERENCE)
                    if ref <= 0.0:
                        gains.append("%9s" % "n/a")
                    else:
                        txt = "%.1fx" % (best / ref)
                        if best >= grid_max:
                            txt = ">=" + txt
                        gains.append("%9s" % txt)
                print(f"  {'best window vs ' + STRETCH_REFERENCE:<30} | {'':>13} | "
                      + " | ".join(gains))
    return rows


# ---------------------------------------------------------------------------
# Suite 9 (--feedforward): what feedforward stretch compensation needs on FOC
# ---------------------------------------------------------------------------
# --stretch shows the short-window kernels only pay off on FOC with an "exact"
# feedforward. This suite takes that apart: tick rate, past targets against
# targets one tick ahead, one rigid mass against a two-mass model, with the
# offsets rounded to the register LSBs, to find what a firmware tick would need.

FF_STUDY_KERNEL_WINDOWS = (0.70, 0.45)
FF_STUDY_FREQ_ERRORS = (0.02, 0.05)
FF_STUDY_FOLLOW_ACCEL = 50000.0
FF_STUDY_FOLLOW_WINDOW = 0.45
# (label, feedforward argument of run_machine_case)
FF_STUDY_VARIANTS = (
    ("Firmware today: 1 kHz, past targets, one mass", True),
    ("1 kHz, past targets, two-mass",
     {"div": 25, "lookahead": False, "two_mass": True, "quantize": True}),
    ("1 kHz, one tick ahead, one mass",
     {"div": 25, "lookahead": True, "two_mass": False, "quantize": True}),
    ("1 kHz, one tick ahead, two-mass",
     {"div": 25, "lookahead": True, "two_mass": True, "quantize": True}),
    ("2 kHz, one tick ahead, two-mass",
     {"div": 12, "lookahead": True, "two_mass": True, "quantize": True}),
    ("4 kHz, past targets, two-mass",
     {"div": 6, "lookahead": False, "two_mass": True, "quantize": True}),
    ("Host table through the firmware queue, 1 kHz", FF_TABLE),
    ("Exact (PWM rate, no delay, two-mass)", "exact"),
)


def run_suite_feedforward(lib, sd, bq, ts, machines, corner_limit_um=100.0,
                          ring_limit_um=STRETCH_RING_LIMIT_UM, speed=300.0,
                          pos_bw_hz=MACHINE_POS_BW_HZ, variants=FF_STUDY_VARIANTS,
                          windows=FF_STUDY_KERNEL_WINDOWS, freq_errors=FF_STUDY_FREQ_ERRORS,
                          grid=MACHINE_ACCEL_GRID, verbose=True):
    """Usable acceleration against the kind of feedforward; returns the rows."""
    grid_max = grid[-1]
    kernels = [(STRETCH_REFERENCE, "mzv", None)]
    kernels += [("stretch comp, window %.2f / f" % a, "%.2f" % a, stretch_comp_kernel(sd, a))
                for a in windows]
    follow_kernel = stretch_comp_kernel(sd, FF_STUDY_FOLLOW_WINDOW)
    rows = []
    if verbose:
        print("\n[SUITE 9] FEEDFORWARD NEEDED FOR BELT-STRETCH COMPENSATION ON FOC")
        print(f"  Usable accel as in --stretch (corner error <= {corner_limit_um:.0f} um, ring <= "
              f"{ring_limit_um:.0f} um, {speed:.0f} mm/s reversal),")
        print(f"   for {STRETCH_REFERENCE} and the stretch-compensating kernel at two windows, with the"
              " belt frequency")
        print("   off by the column's error. FOC position loop "
              f"{pos_bw_hz:.0f} Hz.")
        print("  Feedforward rows: tick rate; 'past targets' differences the sampled position target"
              " as the firmware")
        print("   does, 'one tick ahead' takes speed and acceleration at the middle of the coming"
              " tick from planned")
        print("   targets up to one tick ahead; 'one mass' treats motor and toolhead as rigid,"
              " 'two-mass' sends the")
        print("   rotor's own inertia torque plus the belt force of a planned load model. The"
              " rows between the")
        print("   first and the host table are a simulator-side block with the offsets rounded to"
              " the register LSBs.")
        print("  'Host table': a simulated host computes the two-mass feedforward ahead of time and"
              " queues it through")
        print("   the firmware's real table code (tmc4671_sync_queue_ff), which the sync tick"
              " interpolates at mid-tick.")
        print("   The firmware side exists (off by default); the host generator does not yet.")
        print(f"  Follow error: peak motor-to-command error at {FF_STUDY_FOLLOW_ACCEL / 1000.0:.0f}k"
              f" with the {FF_STUDY_FOLLOW_WINDOW:.2f} window, bed centre: the direct")
        print("   measure of the feedforward. Read it with the usable figures: a feedforward that"
              " lags throws the")
        print("   toolhead long, which cancels kernel rounding in the corner metric, so a 'past"
              " targets' row can")
        print("   read higher than 'exact' without being better.")
        print("  Not hardware-verified.")
    for mach in machines:
        if verbose:
            print(f"\n--- {mach['label']} ---")
            head = " | ".join("%9s" % ("%s %g%%" % (short, e * 100.0))
                              for e in freq_errors for _, short, _ in kernels)
            print(f"  {'feedforward':<46} | {'follow um':>9} | {head}")
            print("  " + "-" * (60 + 12 * len(freq_errors) * len(kernels)))
        for v_label, feedforward in variants:
            follow = max(
                run_machine_case(lib, sd, bq, ts, mach, axis, "foc", feedforward,
                                 STRETCH_REFERENCE, FF_STUDY_FOLLOW_ACCEL, speed=speed,
                                 pos_bw_hz=pos_bw_hz, kernel=follow_kernel)["follow_um"]
                for axis in ("x", "y"))
            cells = []
            for err in freq_errors:
                for k_label, _, kernel in kernels:
                    def run_case(axis, accel, f_scale, _k=kernel):
                        return run_machine_case(
                            lib, sd, bq, ts, mach, axis, "foc", feedforward,
                            STRETCH_REFERENCE, accel, f_scale=f_scale, speed=speed,
                            pos_bw_hz=pos_bw_hz, kernel=_k)
                    usable, failure = find_usable_accel(
                        run_case, corner_limit_um, err, grid=grid, ring_limit_um=ring_limit_um)
                    rows.append({"machine": mach["label"], "feedforward": v_label,
                                 "kernel": k_label, "freq_error": err, "usable_accel": usable,
                                 "failure": failure, "follow_um": follow})
                    cells.append("%9s" % _fmt_stretch_cell(usable, failure, grid_max))
            if verbose:
                print(f"  {v_label:<46} | {follow:>9.0f} | " + " | ".join(cells))
    return rows


# ---------------------------------------------------------------------------
# Suite 10 (--chain): the whole chain against the calibrator's recommendation
# ---------------------------------------------------------------------------
# SHAPER_CALIBRATE USABLE_ACCEL=1 predicts, from a kernel's moments and residual
# vibration alone, the acceleration at which smooth_flatness with a belt-frequency
# map rounds and rings no more than smooth_mzv does at its stock recommendation.
# This suite checks that prediction on a belt whose frequency really changes along
# the axis, with the mapped smoother, the map-following feedforward and the servo.

CHAIN_SPREADS = (None, 0.05, 0.03, 0.02)   # belt-frequency error the map leaves; None = no map
CHAIN_BED_SPAN_MM = 300.0
# Where on the bed the test move starts. It runs about 110 mm out and back, so these put
# the corner and the final stop at both ends of the frequency range and in between.
CHAIN_ORIGINS_MM = (0.0, 95.0, 190.0, 285.0)
# Multiples of the predicted acceleration tried
CHAIN_FACTORS = (0.5, 0.625, 0.75, 0.875, 1.0, 1.125, 1.25)
CHAIN_SPEED_RANGE = (300.0, 700.0)
# The ring left after a move depends on how the two acceleration phases line up with the
# belt period, so every figure is the worst over a few corner speeds
CHAIN_SPEED_FACTORS = (0.85, 1.0, 1.15)
CHAIN_TOLERANCE = (1.10, 3.0)              # "no worse than the anchor": factor, plus microns
# (label, drive, feedforward)
CHAIN_DRIVES = (
    ("FOC, host feedforward table", "foc", FF_TABLE),
    ("Open-loop steppers", "stepper", False),
)


def _load_calibrator():
    """(numpy, shaper_calibrate, usable_accel, shaper_defs) from the klippy package."""
    import numpy
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    try:
        from klippy.extras import shaper_calibrate, shaper_defs, usable_accel
    except ImportError:
        # Something already put klippy/ itself on the path, which makes "klippy"
        # resolve to klippy/klippy.py instead of the package
        klippy_dir = str(REPO_ROOT / "klippy")
        if klippy_dir not in sys.path:
            sys.path.insert(0, klippy_dir)
        from extras import shaper_calibrate, shaper_defs, usable_accel
    return numpy, shaper_calibrate, usable_accel, shaper_defs


def chain_worst(cases):
    """Worst corner error and ring of a set of runs, and whether any failed outright."""
    return {
        "corner_um": max(c["corner_um"] for c in cases),
        "ring_um": max(c["ring_um"] for c in cases),
        "failed": any(c["lost_sync"] or c["shutdown"] or c["nonfinite"]
                      or c.get("table_fault") for c in cases),
    }


def chain_holds(candidate, anchor):
    """True when the candidate is no worse than the anchor in corner error and ring."""
    factor, slack = CHAIN_TOLERANCE
    return (not candidate["failed"]
            and candidate["corner_um"] <= anchor["corner_um"] * factor + slack
            and candidate["ring_um"] <= anchor["ring_um"] * factor + slack)


def run_suite_chain(lib, sd, bq, ts, machines, bed_spread=SIM_BED_SPREAD,
                    pos_bw_hz=MACHINE_POS_BW_HZ, max_motor_accel=None,
                    spreads=CHAIN_SPREADS, drives=CHAIN_DRIVES, verbose=True):
    """Simulated check of the toolhead-side recommendation; returns the rows."""
    np, sc, ua, sdp = _load_calibrator()
    helper = sc.ShaperCalibrate(printer=None)
    if max_motor_accel is None:
        max_motor_accel = ua.DEFAULT_MAX_MOTOR_ACCEL_FACTOR
    rows = []
    if verbose:
        print("\n[SUITE 10] WHOLE CHAIN AGAINST THE TOOLHEAD-SIDE RECOMMENDATION")
        print(f"  Belt frequency changes along each axis by +/-{bed_spread * 100.0:.1f}% over "
              f"{CHAIN_BED_SPAN_MM:.0f} mm (linear in compliance).")
        print("  Anchor: smooth_mzv tuned to the mid frequency, at its stock max_accel, no map.")
        print("  Candidate: smooth_flatness at the window and acceleration SHAPER_CALIBRATE"
              " USABLE_ACCEL=1 recommends")
        print("   for a map good to the row's error. Its stretch term and the feedforward load"
              " model follow the map,")
        print("   which is wrong by that error in either direction. Each figure is the worst of"
              f" {len(CHAIN_ORIGINS_MM)} bed positions")
        print(f"   and {len(CHAIN_SPEED_FACTORS)} corner speeds.")
        print("  'holds in sim' is the highest tried multiple of the predicted acceleration at"
              " which the candidate's")
        print("   corner error and ring are both within "
              f"{(CHAIN_TOLERANCE[0] - 1.0) * 100.0:.0f}% + {CHAIN_TOLERANCE[1]:.0f} um of the"
              " anchor's, as a multiple of the anchor.")
        print(f"  FOC position loop {pos_bw_hz:.0f} Hz; the FOC rows use the firmware's real"
              " feedforward table code.")
        print("  One belt mode per axis, a linear belt, an ideal open-loop stepper. Not"
              " hardware-verified.")
    for mach in machines:
        if verbose:
            print(f"\n--- {mach['label']} ---")
        for d_label, drive, feedforward in drives:
            for axis in ("x", "y"):
                lp = machine_loop_params(mach, axis)
                zeta = mach["axes"][axis]["zeta"]
                f_ref = lp["f_locked"] if drive == "foc" else lp["f_stepper"]
                ref_smoother = sdp.get_mzv_smoother(f_ref, zeta)
                a_ref = helper.find_max_accel(ref_smoother, 5.0, helper._get_smoother_smoothing)
                if verbose:
                    print(f"\n  {d_label}, {axis.upper()} axis: tuned {f_ref:.1f} Hz, anchor "
                          f"smooth_mzv at {round(a_ref / 500.0) * 500.0:.0f} mm/s^2")
                    print(f"  {'map good to':<12} | {'window':>6} | {'predicted':>16} | "
                          f"{'anchor c/r um':>13} | {'candidate c/r um':>16} | holds in sim")
                    print("  " + "-" * 96)
                for spread in spreads:
                    if spread is not None and spread >= bed_spread:
                        continue        # a map no better than the bed itself is not a map
                    rec = ua.recommend(
                        np, sc.estimate_smoother,
                        lambda f, z, w: sdp.get_flatness_smoother(f, z, window_alpha=w),
                        f_ref, zeta, ref_smoother, a_ref, bed_spread=bed_spread,
                        mapped_spread=spread, max_motor_accel_factor=max_motor_accel)
                    name = "no map" if spread is None else "+/-%.0f%%" % (spread * 100.0)
                    best = rec["best"]
                    row = {"machine": mach["label"], "drive": d_label, "axis": axis,
                           "spread": spread, "reference_accel": a_ref, "best": best}
                    if best is None:
                        rows.append(row)
                        if verbose:
                            print(f"  {name:<12} | {'-':>6} | {'no gain predicted':>16} |")
                        continue
                    window, a_pred = best["window"], best["accel"]
                    speed = min(max(1.3 * a_pred * window / f_ref, CHAIN_SPEED_RANGE[0]),
                                CHAIN_SPEED_RANGE[1])

                    def bed(origin, **extra):
                        return dict({"origin": origin, "span": CHAIN_BED_SPAN_MM,
                                     "spread": bed_spread}, **extra)

                    speeds = [speed * k for k in CHAIN_SPEED_FACTORS]
                    anchor = chain_worst([
                        run_machine_case(lib, sd, bq, ts, mach, axis, drive, feedforward,
                                         "smooth_mzv", a_ref, speed=v,
                                         pos_bw_hz=pos_bw_hz, bed=bed(origin))
                        for origin in CHAIN_ORIGINS_MM for v in speeds])
                    kernel = stretch_comp_kernel(sd, window)
                    errors = (0.0,) if spread is None else (spread, -spread)
                    tried = {}
                    for factor in CHAIN_FACTORS:
                        tried[factor] = chain_worst([
                            run_machine_case(
                                lib, sd, bq, ts, mach, axis, drive, feedforward,
                                "smooth_mzv", a_pred * factor, speed=v,
                                pos_bw_hz=pos_bw_hz, kernel=kernel,
                                bed=bed(origin, mapped=spread is not None, window=window,
                                        error=err))
                            for origin in CHAIN_ORIGINS_MM for err in errors
                            for v in speeds])
                    held = [f for f in CHAIN_FACTORS if chain_holds(tried[f], anchor)]
                    sim_gain = max(held) * a_pred / a_ref if held else 0.0
                    row.update({"window": window, "predicted_accel": a_pred,
                                "predicted_gain": best["gain"], "speed": speed,
                                "anchor": anchor, "candidate": tried[1.0],
                                "tried": tried, "sim_gain": sim_gain})
                    rows.append(row)
                    if verbose:
                        cand = tried[1.0]
                        flag = " FAILED" if cand["failed"] else ""
                        held_txt = ("below %.2fx" % (CHAIN_FACTORS[0] * best["gain"],)
                                    if not held else
                                    "%s%.2fx" % (">= " if max(held) == CHAIN_FACTORS[-1] else "",
                                                 sim_gain))
                        print(f"  {name:<12} | {window:>6.2f} | "
                              f"{round(a_pred / 500.0) * 500.0:>8.0f} ({best['gain']:.2f}x) | "
                              f"{anchor['corner_um']:>7.0f} / {anchor['ring_um']:>3.0f} | "
                              f"{cand['corner_um']:>10.0f} / {cand['ring_um']:>3.0f}{flag} | "
                              f"{held_txt}")
    return rows


# ---------------------------------------------------------------------------
# Suite 11 (--paths): fine detail against the toolhead-side recommendation
# ---------------------------------------------------------------------------
# The calibrator's rule and --chain score a kernel on corners and reversals
# whose acceleration phases are at least as long as the kernel. Fine detail is
# a different test: short segments repeat at a rate that rises with
# acceleration and approaches the belt frequency, where a kernel that
# tolerates a belt-frequency error has to remove motion. This suite plans whole
# 2D paths the way the host does (junction deviation, look-ahead, the
# minimum_cruise_ratio limit on short moves), passes both axes through the
# kernel and one belt mode with an ideal motor, and compares the toolhead path
# with the commanded one.

PATH_DT = 40e-6                    # sample time of the planned path, s
PATH_SCV = 5.0                     # square_corner_velocity, mm/s
PATH_MIN_CRUISE_RATIO = 0.5        # the host default
PATH_PAD = 0.06                    # standstill before and after the path, s
PATH_IDEAL_STEP_MM = 0.02          # spacing of the points the commanded path is checked at
PATH_TOLERANCE = (1.02, 1.0)       # "no worse than the anchor": factor, plus microns
PATH_FACTORS = tuple(0.5 + 0.125 * i for i in range(25))   # 0.5x .. 3.5x of the anchor
PATH_CORNER = "square 20 mm"       # the path that stands for an ordinary corner
PATH_SECOND_RATIO = 1.4            # a second mode this far above the belt mode (see README)
PATH_SECOND_SPREAD = 0.03          # how well the second mode's frequency is known
PATH_TWO_MODE_WINDOWS = (0.85, 0.9, 1.0, 1.1, 1.2, 1.4)   # belt periods, two-mode kernel
PATH_TWO_MODE_PROBE = ("square 20 mm", "staircase 0.5 mm", "notch 1 mm in a wall")


def path_features():
    """The test paths, as ordered (name, [(x, y), ...]) pairs in mm."""
    feats = [(PATH_CORNER, [(0, 0), (20, 0), (20, 20), (0, 20), (0, 0)])]
    feats.append(("acute corner (45 deg)",
                  [(-15, 0), (0, 0), (-15 * math.cos(math.pi / 4), 15 * math.sin(math.pi / 4))]))
    small = []
    for _ in range(3):
        small += [(0, 0), (2, 0), (2, 2), (0, 2)]
    feats.append(("square 2 mm, 3 laps", small + [(0, 0)]))
    zigzag = [(-10, 0), (0, 0)]
    for i in range(10):
        zigzag += [(i + 0.5, 2.0), (i + 1.0, 0.0)]
    feats.append(("zigzag 1 mm pitch", zigzag + [(20, 0)]))
    stairs = [(-10, 0), (0, 0)]
    for i in range(10):
        stairs += [(0.5 * i, 0.5 * (i + 1)), (0.5 * (i + 1), 0.5 * (i + 1))]
    feats.append(("staircase 0.5 mm", stairs + [(15, 5)]))
    feats.append(("notch 1 mm in a wall", [(-15, 0), (0, 0), (0, 1), (1, 1), (1, 0), (16, 0)]))
    radius, laps = 1.5, 3
    nseg = max(int(2.0 * math.pi * radius / 0.1), 24)
    circle = [(radius * math.sin(2.0 * math.pi * i / nseg), -radius * math.cos(2.0 * math.pi * i / nseg))
              for i in range(nseg * laps + 1)]
    feats.append(("circle r 1.5 mm, 3 laps", [(-10, -radius)] + circle + [(10, -radius)]))
    # A fixed pseudo-random walk of 0.3-2 mm segments (a linear congruential generator,
    # so the path does not depend on the numpy version)
    state, pos, heading, walk = 12345, [0.0, 0.0], 0.0, [(-10.0, 0.0), (0.0, 0.0)]
    for _ in range(40):
        state = (1103515245 * state + 12345) % 2147483648
        heading += (state / 2147483648.0 - 0.5) * 4.4
        state = (1103515245 * state + 12345) % 2147483648
        length = 0.3 + 1.7 * state / 2147483648.0
        pos = [pos[0] + length * math.cos(heading), pos[1] + length * math.sin(heading)]
        walk.append((pos[0], pos[1]))
    feats.append(("random short segments", walk + [(pos[0] + 10.0, pos[1])]))
    return feats


def path_plan_moves(points, accel, speed, scv=PATH_SCV, min_cruise_ratio=PATH_MIN_CRUISE_RATIO):
    """Trapezoids for a polyline, as klippy/toolhead.py plans them.

    Returns a list of dicts with ``start`` (x, y), ``dir`` (unit vector),
    ``dist`` and the start / cruise / end speeds of each move.
    """
    moves = []
    for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
        dist = math.hypot(x1 - x0, y1 - y0)
        if dist > 1e-9:
            moves.append({"start": (x0, y0), "dir": ((x1 - x0) / dist, (y1 - y0) / dist),
                          "dist": dist})
    junction_deviation = scv * scv * (math.sqrt(2.0) - 1.0) / accel
    accel_to_decel = accel * (1.0 - min_cruise_ratio)
    max_cruise_v2 = speed * speed
    for i, mv in enumerate(moves):
        mv["delta_v2"] = 2.0 * mv["dist"] * accel
        mv["smooth_delta_v2"] = min(2.0 * mv["dist"] * accel_to_decel, mv["delta_v2"])
        mv["max_start_v2"] = mv["max_smoothed_v2"] = 0.0
        if i == 0:
            continue
        prev = moves[i - 1]
        max_start_v2 = min(max_cruise_v2, prev["max_start_v2"] + prev["delta_v2"])
        cos_theta = -(mv["dir"][0] * prev["dir"][0] + mv["dir"][1] * prev["dir"][1])
        sin_half = math.sqrt(max(0.5 * (1.0 - cos_theta), 0.0))
        cos_half = math.sqrt(max(0.5 * (1.0 + cos_theta), 0.0))
        if 1.0 - sin_half > 0.0 and cos_half > 0.0:
            r_jd = sin_half / (1.0 - sin_half)
            quarter_tan = 0.25 * sin_half / cos_half
            max_start_v2 = min(max_start_v2, r_jd * junction_deviation * accel,
                               mv["delta_v2"] * quarter_tan, prev["delta_v2"] * quarter_tan)
        mv["max_start_v2"] = max_start_v2
        mv["max_smoothed_v2"] = min(max_start_v2,
                                    prev["max_smoothed_v2"] + prev["smooth_delta_v2"])

    def set_junction(mv, start_v2, cruise_v2, end_v2):
        mv["start_v"], mv["cruise_v"], mv["end_v"] = (
            math.sqrt(start_v2), math.sqrt(cruise_v2), math.sqrt(end_v2))

    delayed = []
    next_end_v2 = next_smoothed_v2 = peak_cruise_v2 = 0.0
    for mv in reversed(moves):
        reachable_start_v2 = next_end_v2 + mv["delta_v2"]
        start_v2 = min(mv["max_start_v2"], reachable_start_v2)
        reachable_smoothed_v2 = next_smoothed_v2 + mv["smooth_delta_v2"]
        smoothed_v2 = min(mv["max_smoothed_v2"], reachable_smoothed_v2)
        if smoothed_v2 < reachable_smoothed_v2:
            if smoothed_v2 + mv["smooth_delta_v2"] > next_smoothed_v2 or delayed:
                peak_cruise_v2 = min(max_cruise_v2, (smoothed_v2 + reachable_smoothed_v2) * 0.5)
                if delayed:
                    mc_v2 = peak_cruise_v2
                    for m, ms_v2, me_v2 in reversed(delayed):
                        mc_v2 = min(mc_v2, ms_v2)
                        set_junction(m, min(ms_v2, mc_v2), mc_v2, min(me_v2, mc_v2))
                    del delayed[:]
            cruise_v2 = min((start_v2 + reachable_start_v2) * 0.5, max_cruise_v2, peak_cruise_v2)
            set_junction(mv, min(start_v2, cruise_v2), cruise_v2, min(next_end_v2, cruise_v2))
        else:
            delayed.append((mv, start_v2, next_end_v2))
        next_end_v2 = start_v2
        next_smoothed_v2 = smoothed_v2
    return moves


def path_sample(np, moves, accel, dt=PATH_DT, pad=PATH_PAD):
    """Commanded (x, y) every ``dt`` for planned moves; returns (xy, move time)."""
    spans, t0 = [], 0.0
    for mv in moves:
        vs, vc, ve = mv["start_v"], mv["cruise_v"], mv["end_v"]
        accel_t, decel_t = (vc - vs) / accel, (vc - ve) / accel
        accel_d = (vc * vc - vs * vs) / (2.0 * accel)
        decel_d = (vc * vc - ve * ve) / (2.0 * accel)
        cruise_t = max(mv["dist"] - accel_d - decel_d, 0.0) / vc
        spans.append((t0, accel_t, cruise_t, decel_t, accel_d))
        t0 += accel_t + cruise_t + decel_t
    total = t0
    t = np.arange(-pad, total + pad, dt)
    xy = np.empty((len(t), 2))
    xy[:] = moves[0]["start"]
    last = moves[-1]
    xy[t >= total] = (last["start"][0] + last["dir"][0] * last["dist"],
                      last["start"][1] + last["dir"][1] * last["dist"])
    for mv, (tb, accel_t, cruise_t, decel_t, accel_d) in zip(moves, spans):
        sel = (t >= tb) & (t < tb + accel_t + cruise_t + decel_t)
        tt = t[sel] - tb
        vs, vc = mv["start_v"], mv["cruise_v"]
        td = tt - accel_t - cruise_t
        s = np.where(tt < accel_t, vs * tt + 0.5 * accel * tt * tt,
                     np.where(td < 0.0, accel_d + vc * (tt - accel_t),
                              accel_d + vc * cruise_t + vc * td - 0.5 * accel * td * td))
        s = np.clip(s, 0.0, mv["dist"])
        xy[sel, 0] = mv["start"][0] + mv["dir"][0] * s
        xy[sel, 1] = mv["start"][1] + mv["dir"][1] * s
    return xy, total


def path_kernel(np, smoother, dt=PATH_DT):
    """A (coeffs, t_sm) smoother as samples every ``dt``, centred, summing to 1.

    Each sample is the kernel's exact integral over its ``dt`` cell (clipped to
    the window), so the kernel keeps its length to well under a sample. Returns
    (samples, dt); the sample count is odd and the middle one is time zero.
    """
    coeffs, t_sm = smoother
    hst = 0.5 * t_sm
    half = int(math.ceil(hst / dt - 0.5))
    centres = dt * np.arange(-half, half + 1)
    lo = np.clip(centres - 0.5 * dt, -hst, hst)
    hi = np.clip(centres + 0.5 * dt, -hst, hst)

    def antiderivative(u):
        out = np.zeros(len(u))
        for k in range(len(coeffs) - 1, -1, -1):
            out = (out + coeffs[k] / (k + 1.0)) * u
        return out

    w = antiderivative(hi) - antiderivative(lo)
    return w / np.sum(w), dt


def _path_mode_response(np, freq, zeta, dt):
    w = 2.0 * math.pi * freq
    a, b = zeta * w, w * math.sqrt(1.0 - zeta * zeta)
    n = int(min(16.0 / a, 0.6) / dt) + 2
    t = dt * np.arange(-1, n + 1)
    tp = np.maximum(t, 0.0)
    ramp = tp - 2.0 * zeta / w + np.exp(-a * tp) / (w * w) * (
        2.0 * a * np.cos(b * tp) - (b - a * a / b) * np.sin(b * tp))
    ramp[t <= 0.0] = 0.0
    return (ramp[2:] - 2.0 * ramp[1:-1] + ramp[:-2]) / dt


def path_belt_response(np, freq, zeta, dt=PATH_DT, second=None):
    """Discrete response of the belt mode w^2 / (s^2 + 2 zeta w s + w^2).

    Exact for a piecewise-linear input sampled every ``dt`` (second difference
    of the ramp response), so it adds no half-sample delay.

    ``second`` = (freq2, zeta2, share) puts a second mode behind the belt: a
    ``share`` of the toolhead's motion reaches it through a second oscillator
    (a toolhead that pitches on its mount, say), the rest directly:
    ``G1(s) * ((1 - share) + share * G2(s))``. The static gain stays 1.
    """
    belt = _path_mode_response(np, freq, zeta, dt)
    if second is None or second[2] <= 0.0:
        return belt
    freq2, zeta2, share = second
    both = _path_convolve(np, belt, _path_mode_response(np, freq2, zeta2, dt))
    both[:len(belt)] = (1.0 - share) * belt + share * both[:len(belt)]
    both[len(belt):] *= share
    return both


def _path_convolve(np, signal, response):
    n = len(signal) + len(response) - 1
    size = 1 << (n - 1).bit_length()
    return np.fft.irfft(np.fft.rfft(signal, size) * np.fft.rfft(response, size), size)[:n]


def path_toolhead(np, xy, kernel, belt):
    """Toolhead (x, y) for commanded samples: kernel, then the belt mode, per axis."""
    half = (len(kernel) - 1) // 2
    out = np.empty_like(xy)
    for axis in range(2):
        x0 = xy[0, axis]
        # Hold the end value past the last sample so the kernel sees a standstill
        sig = np.concatenate([xy[:, axis] - x0, np.full(len(kernel), xy[-1, axis] - x0)])
        motor = np.convolve(sig, kernel)[half:half + len(xy)]
        out[:, axis] = _path_convolve(np, motor, belt)[:len(xy)] + x0
    return out


def path_distance(np, toolhead, points, step=PATH_IDEAL_STEP_MM):
    """(stray, missed) in mm between a toolhead path and the commanded polyline.

    ``stray`` is the farthest the toolhead gets from the path, ``missed`` the
    farthest any point of the path is from where the toolhead went: a feature
    that is smoothed away shows up in the second, not the first.
    """
    # Drop standstill samples: they add nothing and cost time
    keep = np.ones(len(toolhead), dtype=bool)
    keep[1:] = np.hypot(*(toolhead[1:] - toolhead[:-1]).T) > 1e-5
    th = toolhead[keep]
    pts = np.asarray(points, dtype=float)
    best = np.full(len(th), np.inf)
    ideal = []
    for p0, p1 in zip(pts[:-1], pts[1:]):
        seg = p1 - p0
        length2 = float(seg[0] * seg[0] + seg[1] * seg[1])
        if length2 <= 0.0:
            continue
        frac = np.clip(((th[:, 0] - p0[0]) * seg[0] + (th[:, 1] - p0[1]) * seg[1]) / length2,
                       0.0, 1.0)
        d = np.hypot(th[:, 0] - (p0[0] + frac * seg[0]), th[:, 1] - (p0[1] + frac * seg[1]))
        best = np.minimum(best, d)
        count = max(int(math.ceil(math.sqrt(length2) / step)), 1)
        ideal.append(p0 + np.outer(np.linspace(0.0, 1.0, count, endpoint=False), seg))
    ideal.append(pts[-1:])
    ideal = np.vstack(ideal)
    missed = 0.0
    for i in range(0, len(ideal), 256):
        chunk = ideal[i:i + 256]
        d2 = ((chunk[:, 0:1] - th[None, :, 0]) ** 2 + (chunk[:, 1:2] - th[None, :, 1]) ** 2)
        missed = max(missed, float(np.sqrt(d2.min(axis=1).max())))
    return float(best.max()), missed


def path_scenarios(shifts, second=None):
    """(belt shift, second-mode setting) pairs a path is checked over.

    ``second`` is None or a dict with ``freq``, ``zeta``, ``share`` and
    ``spread`` (fractional error of its frequency). With a second mode every
    belt shift is paired with the second mode at both ends of its spread.
    """
    if second is None or second["share"] <= 0.0:
        return [(shift, None) for shift in shifts]
    spread = second.get("spread", 0.0)

    def mode(err):
        return (second["freq"] * (1.0 + err), second["zeta"], second["share"])

    if not spread:
        return [(shift, mode(0.0)) for shift in shifts]
    out = []
    for shift in shifts:
        if shift == 0.0:
            out.append((shift, mode(0.0)))
        else:
            out += [(shift, mode(-spread)), (shift, mode(spread))]
    if len(out) == 1:
        out += [(0.0, mode(-spread)), (0.0, mode(spread))]
    return out


def path_error(np, points, smoother, freq, zeta, accel, speed, shifts=(0.0,), second=None):
    """Worst path error (mm) of a smoother over belt-frequency shifts; see path_distance."""
    xy, total = path_sample(np, path_plan_moves(points, accel, speed), accel)
    kernel, _ = path_kernel(np, smoother)
    worst = 0.0
    for shift, mode in path_scenarios(shifts, second):
        belt = path_belt_response(np, freq * (1.0 + shift), zeta, second=mode)
        worst = max(worst, max(path_distance(np, path_toolhead(np, xy, kernel, belt), points)))
    return worst, total


def path_holds(np, points, smoother, anchor_error, anchor_accel, freq, zeta, speed, shifts,
               factors=PATH_FACTORS, second=None):
    """Highest multiple of the anchor's acceleration before the path error first exceeds it."""
    factor_tol, slack_um = PATH_TOLERANCE
    held = 0.0
    for factor in factors:
        err, _ = path_error(np, points, smoother, freq, zeta, anchor_accel * factor, speed,
                            shifts, second)
        if err > anchor_error * factor_tol + slack_um * 1e-3:
            break
        held = factor
    return held


def path_two_mode_smoother(sdp, freq1, zeta1, freq2, zeta2, window):
    """Kernel with a zero pair on each of two modes, over ``window`` belt periods.

    ``L1(D) * L2(D)`` applied to the degree-10 bell ``(1 - 4 tau^2)^5``, the form
    of ``shaper_defs.get_flatness_dual_smoother`` with the window left free.
    Through ``G1 * ((1 - share) + share * G2)`` it leaves the toolhead the bell
    times ``1 + (1 - share) * ((2 zeta2 / w2) D + D^2 / w2^2)``: neither mode
    rings, whatever the share. Returns a normalised (coeffs, t_sm) smoother.
    """
    t_sm = window / freq1
    w1 = 2.0 * math.pi * freq1 * t_sm
    w2 = 2.0 * math.pi * freq2 * t_sm
    a1, a2 = 2.0 * zeta1 / w1, 1.0 / (w1 * w1)
    b1, b2 = 2.0 * zeta2 / w2, 1.0 / (w2 * w2)
    # (1 - 4 tau^2)^5 in ascending powers of tau, unit area (693 / 256)
    bell = [0.0] * 11
    for k in range(6):
        bell[2 * k] = (693.0 / 256.0) * math.comb(5, k) * (-4.0) ** k
    polys = [bell]
    for _ in range(4):
        polys.append([i * c for i, c in enumerate(polys[-1])][1:])
    weights = (1.0, a1 + b1, a2 + b2 + a1 * b1, a1 * b2 + a2 * b1, a2 * b2)
    asc = [0.0] * 11
    for weight, poly in zip(weights, polys):
        for i, c in enumerate(poly):
            asc[i] += weight * c
    return sdp.init_smoother(asc[::-1], t_sm, True)


def run_suite_paths(machines, bed_spread=SIM_BED_SPREAD, speed=300.0, max_motor_accel=None,
                    spreads=CHAIN_SPREADS, axes=("x", "y"), features=None,
                    factors=PATH_FACTORS, verbose=True, second_share=0.0,
                    second_ratio=PATH_SECOND_RATIO, second_zeta=None,
                    second_spread=PATH_SECOND_SPREAD):
    """Fine detail against the toolhead-side recommendation; returns the rows.

    ``second_share`` > 0 puts a second mode at ``second_ratio`` times the belt
    frequency behind the belt (see path_belt_response) for anchor and candidate
    alike, and adds a candidate with a zero pair on each mode
    (path_two_mode_smoother) at its best window.
    """
    np, sc, ua, sdp = _load_calibrator()
    helper = sc.ShaperCalibrate(printer=None)
    if max_motor_accel is None:
        max_motor_accel = ua.DEFAULT_MAX_MOTOR_ACCEL_FACTOR
    if features is None:
        features = path_features()
    rows = []
    if verbose:
        print("\n[SUITE 11] FINE DETAIL AGAINST THE TOOLHEAD-SIDE RECOMMENDATION")
        print("  Whole 2D paths planned like the host plans them (square_corner_velocity"
              f" {PATH_SCV:.0f} mm/s, look-ahead,")
        print(f"   minimum_cruise_ratio {PATH_MIN_CRUISE_RATIO:.1f}), {speed:.0f} mm/s. Both axes go"
              " through the kernel and the belt of the axis")
        print("   under test: an ideal motor, one belt mode, no drive. The error of a path is the"
              " larger of how far the")
        print("   toolhead strays from it and how far any part of it is from where the toolhead"
              " went.")
        print("  Anchor: smooth_mzv at its stock max_accel, belt frequency off by up to"
              f" +/-{bed_spread * 100.0:.1f}% (no map).")
        print("  Candidate: smooth_flatness at the window SHAPER_CALIBRATE USABLE_ACCEL=1"
              " recommends, belt frequency off")
        print("   by the row's map error. 'holds' is the highest multiple of the anchor's"
              " acceleration, in steps of")
        print(f"   {factors[1] - factors[0]:.3f}, before the path error first exceeds the anchor's"
              f" by more than {(PATH_TOLERANCE[0] - 1.0) * 100.0:.0f}% +"
              f" {PATH_TOLERANCE[1]:.0f} um.")
        print("  The calibrator's own figure and --chain are tested on corners and reversals"
              " only. Not hardware-verified.")
        if second_share > 0.0:
            print(f"  Second mode: {second_share * 100.0:.0f}% of the toolhead's motion goes through"
                  f" a second oscillator at {second_ratio:.2f}x the belt")
            print("   frequency (same damping unless set), for anchor and candidates alike; its"
                  f" frequency is known to +/-{second_spread * 100.0:.0f}%.")
            print("   'two-mode kernel' has a zero pair on each mode, at the window (belt periods)"
                  " that holds most on")
            print("   " + ", ".join(PATH_TWO_MODE_PROBE) + "; shown as window: plain corner /"
                  " fine detail (worst path).")
    for mach in machines:
        if verbose:
            print(f"\n--- {mach['label']} ---")
        for axis in axes:
            lp = machine_loop_params(mach, axis)
            zeta = mach["axes"][axis]["zeta"]
            f_ref = lp["f_locked"]
            ref_smoother = sdp.get_mzv_smoother(f_ref, zeta)
            a_ref = helper.find_max_accel(ref_smoother, 5.0, helper._get_smoother_smoothing)
            bed_shifts = (-bed_spread, 0.0, bed_spread) if bed_spread else (0.0,)
            second = None
            if second_share > 0.0:
                second = {"freq": f_ref * second_ratio, "share": second_share,
                          "zeta": zeta if second_zeta is None else second_zeta,
                          "spread": second_spread}
            anchor = {name: path_error(np, pts, ref_smoother, f_ref, zeta, a_ref, speed,
                                       bed_shifts, second)[0]
                      for name, pts in features}

            def fmt(value):
                return ("below %.2fx" % factors[0] if value <= 0.0 else
                        "%s%.2fx" % (">= " if value >= factors[-1] else "", value))

            def two_mode(shifts):
                """Best-window two-mode kernel for this axis: a dict, or None."""
                probe_feats = [(n, p) for n, p in features if n in PATH_TWO_MODE_PROBE]
                best_probe = None
                for window in PATH_TWO_MODE_WINDOWS:
                    sm = path_two_mode_smoother(sdp, f_ref, zeta, second["freq"],
                                                second["zeta"], window)
                    if sdp.get_smoother_l1_norm(*sm) > max_motor_accel + 1e-9:
                        continue
                    probe = min(path_holds(np, pts, sm, anchor[n], a_ref, f_ref, zeta, speed,
                                           shifts, factors, second)
                                for n, pts in (probe_feats or features))
                    if best_probe is None or probe > best_probe[0]:
                        best_probe = (probe, window, sm)
                if best_probe is None:
                    return None
                _, window, sm = best_probe
                held = {n: path_holds(np, pts, sm, anchor[n], a_ref, f_ref, zeta, speed,
                                      shifts, factors, second)
                        for n, pts in features}
                rest = {k: v for k, v in held.items() if k != PATH_CORNER}
                worst = min(rest, key=rest.get) if rest else PATH_CORNER
                return {"window": window, "holds": held, "corner_gain": held.get(PATH_CORNER),
                        "detail_gain": held[worst], "detail_path": worst,
                        "motor_accel_factor": sdp.get_smoother_l1_norm(*sm)}

            def fmt_two(two):
                if two is None:
                    return ""
                return (" | two-mode kernel %.2f: %s / %s (%s)"
                        % (two["window"], fmt(two["corner_gain"]), fmt(two["detail_gain"]),
                           two["detail_path"]))
            if verbose:
                print(f"\n  {axis.upper()} axis: belt {f_ref:.1f} Hz, anchor smooth_mzv at "
                      f"{round(a_ref / 500.0) * 500.0:.0f} mm/s^2 (path errors "
                      f"{min(anchor.values()) * 1e3:.0f}-{max(anchor.values()) * 1e3:.0f} um)")
                print(f"  {'map good to':<12} | {'window':>6} | {'calibrator':>10} | "
                      f"{'plain corner':>12} | fine detail (worst path)")
                print("  " + "-" * 86)
            for spread in spreads:
                if spread is not None and spread >= bed_spread:
                    continue            # a map no better than the bed itself is not a map
                rec = ua.recommend(
                    np, sc.estimate_smoother,
                    lambda f, z, w: sdp.get_flatness_smoother(f, z, window_alpha=w),
                    f_ref, zeta, ref_smoother, a_ref, bed_spread=bed_spread,
                    mapped_spread=spread, max_motor_accel_factor=max_motor_accel)
                name = "no map" if spread is None else "+/-%.0f%%" % (spread * 100.0)
                best = rec["best"]
                row = {"machine": mach["label"], "axis": axis, "spread": spread,
                       "reference_accel": a_ref, "best": best, "anchor": anchor,
                       "second": second}
                err = bed_spread if spread is None else spread
                shifts = (-err, 0.0, err) if err else (0.0,)
                if second is not None:
                    row["two_mode"] = two_mode(shifts)
                if best is None:
                    rows.append(row)
                    if verbose:
                        print(f"  {name:<12} | {'-':>6} | {'no gain':>10} | {'':>12} |"
                              f" -{fmt_two(row.get('two_mode'))}")
                    continue
                smoother = sdp.get_flatness_smoother(f_ref, zeta, window_alpha=best["window"])
                holds = {fname: path_holds(np, pts, smoother, anchor[fname], a_ref, f_ref,
                                           zeta, speed, shifts, factors, second)
                         for fname, pts in features}
                detail = {k: v for k, v in holds.items() if k != PATH_CORNER}
                worst_name = min(detail, key=detail.get) if detail else PATH_CORNER
                row.update({"window": best["window"], "predicted_gain": best["gain"],
                            "holds": holds, "corner_gain": holds.get(PATH_CORNER),
                            "detail_gain": holds[worst_name], "detail_path": worst_name})
                rows.append(row)
                if verbose:
                    print(f"  {name:<12} | {best['window']:>6.2f} | {best['gain']:>9.2f}x | "
                          f"{fmt(holds.get(PATH_CORNER, 0.0)):>12} | "
                          f"{fmt(holds[worst_name])} ({worst_name})"
                          f"{fmt_two(row.get('two_mode'))}")
    return rows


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


def path_kv_mode_response(np, freq, zeta, dt=PATH_DT):
    """Exact discrete response of Kelvin-Voigt belt plant
    ``G_KV(s) = (w^2 + 2*zeta*w*s) / (s^2 + 2*zeta*w*s + w^2)``
    for piecewise-linear inputs sampled every ``dt``.
    """
    w = 2.0 * math.pi * freq
    a, b = zeta * w, w * math.sqrt(1.0 - zeta * zeta)
    n = int(min(16.0 / a, 0.6) / dt) + 2
    t = dt * np.arange(-1, n + 1)
    tp = np.maximum(t, 0.0)
    ramp_gd = tp - 2.0 * zeta / w + np.exp(-a * tp) / (w * w) * (
        2.0 * a * np.cos(b * tp) - (b - a * a / b) * np.sin(b * tp)
    )
    step_gd = 1.0 - np.exp(-a * tp) * (np.cos(b * tp) + (a / b) * np.sin(b * tp))
    ramp_kv = ramp_gd + (2.0 * zeta / w) * step_gd
    ramp_kv[t <= 0.0] = 0.0
    return (ramp_kv[2:] - 2.0 * ramp_kv[1:-1] + ramp_kv[:-2]) / dt


def path_kv_position_kernel(np, bell_smoother, freq, zeta, dt=PATH_DT):
    """Discrete impulse response of the causal position-side Kelvin-Voigt inverse
    ``w_m(t) = (1 + (D^2 / w_b^2) / (1 + (2*zeta/w_b)*D)) w_0(t)``.

    Returns ``(samples, zero_index, l1_norm)``.
    """
    coeffs, t_sm = bell_smoother
    w_b = 2.0 * math.pi * freq
    tau_d = 2.0 * zeta / w_b
    hst = 0.5 * t_sm
    c_d2 = [k * (k - 1) * coeffs[k] for k in range(2, len(coeffs))]
    half = int(math.ceil(hst / dt - 0.5))
    tail_n = int(math.ceil(12.0 * tau_d / dt)) + 2 if tau_d > 1e-9 else 0

    def sample_poly_cell(c_asc):
        centres = dt * np.arange(-half, half + 1)
        lo = np.clip(centres - 0.5 * dt, -hst, hst)
        hi = np.clip(centres + 0.5 * dt, -hst, hst)
        out_hi = np.zeros(len(centres))
        out_lo = np.zeros(len(centres))
        for k in range(len(c_asc) - 1, -1, -1):
            out_hi = (out_hi + c_asc[k] / (k + 1.0)) * hi
            out_lo = (out_lo + c_asc[k] / (k + 1.0)) * lo
        return out_hi - out_lo

    w0_s = sample_poly_cell(coeffs)
    area = float(np.sum(w0_s))
    w0_s /= area
    w2_s = sample_poly_cell(c_d2) / (area * w_b * w_b)
    w2_s -= np.mean(w2_s)
    if tau_d > 1e-9:
        k_idx = np.arange(0, tail_n + 1)
        t_lo = np.maximum(0.0, (k_idx - 0.5) * dt)
        t_hi = (k_idx + 0.5) * dt
        h_exp = np.exp(-t_lo / tau_d) - np.exp(-t_hi / tau_d)
        h_exp /= np.sum(h_exp)
        lead_s = np.convolve(w2_s, h_exp)
        tot_len = max(len(w0_s), len(lead_s))
        w_m = np.zeros(tot_len)
        w_m[:len(w0_s)] += w0_s
        w_m[:len(lead_s)] += lead_s
    else:
        w_m = w0_s + w2_s
    w_m /= np.sum(w_m)
    return w_m, half, float(np.sum(np.abs(w_m)))


def run_suite_kv_bench(sd, freq=100.0, speed=300.0, anchor_accel=25000.0,
                       bed_spread=SIM_BED_SPREAD, zetas=(0.05, 0.08, 0.18),
                       windows=(0.70, 0.65), second_share=0.30,
                       second_ratio=PATH_SECOND_RATIO, features=None,
                       stride=4, verbose=True):
    """Benchmark position-side Kelvin-Voigt stretch inverse vs static 2nd-order
    ``smooth_flatness`` across 2D fine-detail paths, +/-spread, and dual-mode plants.
    """
    import numpy as np

    feats = features if features is not None else path_features()
    shifts = (-bed_spread, 0.0, bed_spread)
    prepped = []
    for name, points in feats:
        pts = np.asarray(points, dtype=float)
        ideal = []
        for p0, p1 in zip(pts[:-1], pts[1:]):
            seg = p1 - p0
            length2 = float(seg[0] * seg[0] + seg[1] * seg[1])
            if length2 <= 0.0:
                continue
            count = max(int(math.ceil(math.sqrt(length2) / PATH_IDEAL_STEP_MM)), 1)
            ideal.append(p0 + np.outer(np.linspace(0.0, 1.0, count, endpoint=False), seg))
        ideal.append(pts[-1:])
        prepped.append((name, points, pts, np.vstack(ideal)))

    xy_cache = {}

    def _get_xy(name, points, accel):
        key = (name, round(accel, 3))
        if key not in xy_cache:
            xy_cache[key], _ = path_sample(np, path_plan_moves(points, accel, speed), accel)
        return xy_cache[key]

    def _plant(f_hz, z, ptype, mode):
        if ptype == "gd":
            belt = _path_mode_response(np, f_hz, z, PATH_DT)
        elif ptype == "kv":
            belt = path_kv_mode_response(np, f_hz, z, PATH_DT)
        else:
            g = _path_mode_response(np, f_hz, z, PATH_DT)
            k = path_kv_mode_response(np, f_hz, z, PATH_DT)
            m = max(len(g), len(k))
            belt = np.zeros(m)
            belt[:len(g)] += 0.5 * g
            belt[:len(k)] += 0.5 * k
        if mode is None or mode[2] <= 0.0:
            return belt
        m2 = _path_mode_response(np, mode[0], mode[1], PATH_DT)
        both = _path_convolve(np, belt, m2)
        both[:len(belt)] = (1.0 - mode[2]) * belt + mode[2] * both[:len(belt)]
        both[len(belt):] *= mode[2]
        return both

    def _dist(th_xy, pts, ideal):
        th_sub = th_xy[::stride]
        keep = np.ones(len(th_sub), dtype=bool)
        keep[1:] = np.hypot(*(th_sub[1:] - th_sub[:-1]).T) > 1e-5
        th = th_sub[keep]
        best = np.full(len(th), np.inf)
        for p0, p1 in zip(pts[:-1], pts[1:]):
            seg = p1 - p0
            length2 = float(seg[0] * seg[0] + seg[1] * seg[1])
            if length2 <= 0.0:
                continue
            frac = np.clip(
                ((th[:, 0] - p0[0]) * seg[0] + (th[:, 1] - p0[1]) * seg[1]) / length2,
                0.0, 1.0,
            )
            d = np.hypot(th[:, 0] - (p0[0] + frac * seg[0]), th[:, 1] - (p0[1] + frac * seg[1]))
            best = np.minimum(best, d)
        missed = 0.0
        for i in range(0, len(ideal), 256):
            chunk = ideal[i:i + 256]
            d2 = (chunk[:, 0:1] - th[None, :, 0]) ** 2 + (chunk[:, 1:2] - th[None, :, 1]) ** 2
            missed = max(missed, float(np.sqrt(d2.min(axis=1).max())))
        return max(float(best.max()), missed)

    def _eval(ker, zidx, belts, accel, sub_prepped):
        errs = {}
        k_len = len(ker)
        for name, points, pts, ideal in sub_prepped:
            xy = _get_xy(name, points, accel)
            worst = 0.0
            for belt in belts:
                out = np.empty_like(xy)
                for ax in range(2):
                    x0 = xy[0, ax]
                    sig = np.concatenate([xy[:, ax] - x0, np.full(k_len, xy[-1, ax] - x0)])
                    mot = np.convolve(sig, ker)[zidx:zidx + len(xy)]
                    out[:, ax] = _path_convolve(np, mot, belt)[:len(xy)] + x0
                worst = max(worst, _dist(out, pts, ideal))
            errs[name] = worst
        return errs

    def _bisect(ker, zidx, belts, anc_errs, sub_prepped):
        ftol, slack_um = PATH_TOLERANCE
        factors = PATH_FACTORS

        def _ok(idx):
            errs = _eval(ker, zidx, belts, anchor_accel * factors[idx], sub_prepped)
            return all(errs[n] <= anc_errs[n] * ftol + slack_um * 1e-3 for n, _, _, _ in sub_prepped)

        if not _ok(0):
            return 0.0
        lo, hi = 0, len(factors) - 1
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if _ok(mid):
                lo = mid
            else:
                hi = mid - 1
        return factors[lo]

    rows = []
    s_bell = 35.0 / 16.0
    for zeta in zetas:
        mzv_k, _ = path_kernel(np, sd.get_mzv_smoother(freq, zeta))
        mzv_z = (len(mzv_k) - 1) // 2
        candidates = []
        for alpha in windows:
            sf_k, _ = path_kernel(np, sd.get_flatness_smoother(freq, zeta, window_alpha=alpha))
            candidates.append(("static_sf(%.2f)" % alpha, alpha, sf_k, (len(sf_k) - 1) // 2, float(np.sum(np.abs(sf_k)))))
            bell = sd.init_smoother(
                [-64.0 * s_bell, 0.0, 48.0 * s_bell, 0.0, -12.0 * s_bell, 0.0, 1.0 * s_bell],
                alpha / freq, True,
            )
            kv_k, kv_z, kv_l1 = path_kv_position_kernel(np, bell, freq, zeta)
            candidates.append(("kv_pos(%.2f)" % alpha, alpha, kv_k, kv_z, kv_l1))

        scenarios = [("GD_1mode", "gd", None), ("KV_1mode", "kv", None), ("MIX_1mode", "mixed", None)]
        if second_share > 0.0:
            sec = {"freq": freq * second_ratio, "zeta": zeta, "share": second_share, "spread": PATH_SECOND_SPREAD}
            scenarios += [("GD_2mode", "gd", sec), ("KV_2mode", "kv", sec)]

        if verbose:
            print(f"\n=== KV Position Inverse Benchmark (zeta={zeta:.2f}, +/-{bed_spread*100:.0f}%) ===")
        for sc_name, ptype, sec in scenarios:
            belts = [_plant(freq * (1.0 + sh), zeta, ptype, md) for sh, md in path_scenarios(shifts, sec)]
            anc_errs = _eval(mzv_k, mzv_z, belts, anchor_accel, prepped)
            for label, alpha, ker, zidx, l1 in candidates:
                errs = _eval(ker, zidx, belts, anchor_accel, prepped)
                usable = _bisect(ker, zidx, belts, anc_errs, prepped)
                row = {
                    "zeta": zeta, "scenario": sc_name, "label": label, "alpha": alpha,
                    "err_um": max(errs.values()) * 1e3, "anchor_um": max(anc_errs.values()) * 1e3,
                    "usable": usable, "l1": l1,
                }
                rows.append(row)
                if verbose:
                    print(
                        f"  [{sc_name:8s}] {label:15s}: err={row['err_um']:5.1f}um "
                        f"(mzv={row['anchor_um']:4.1f}um) usable={usable:4.2f}x L1={l1:.3f}"
                    )
    return rows


def run_suite_shaped_corner_bench(
    sd,
    speed=300.0,
    bed_spread=SIM_BED_SPREAD,
    features=None,
    stride=2,
    verbose=True,
):
    """Benchmark Track 5A post-shaper corner deviation (`shaped_corner`) against
    Kalico's completed stack (`SCV` + `curve_junction_deviation` + CoreXY `box`
    + asymmetric braking) across all 8 fine-detail 2D paths at +/-spread.
    """
    import numpy as np

    feats = features if features is not None else path_features()
    shifts = (-bed_spread, 0.0, bed_spread) if bed_spread else (0.0,)

    def _plan_2d(
        points,
        ax_max,
        ay_max,
        scv=PATH_SCV,
        min_cruise_ratio=PATH_MIN_CRUISE_RATIO,
        curve_jd=0.025,
        curve_accel_ratio=0.5,
        curve_max_angle_deg=45.0,
        decel_ratio=1.3,
        shaped_dev_mm=0.0,
        moments_x=None,
        moments_y=None,
        min_accel_ratio=1.0,
        motor_accel_ratio=0.6,
    ):
        moves = []
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist > 1e-9:
                moves.append(
                    {
                        "start": (x0, y0),
                        "dir": ((x1 - x0) / dist, (y1 - y0) / dist),
                        "dist": dist,
                    }
                )

        def dir_accel(rx, ry):
            a = float("inf")
            if abs(rx) > 1e-12:
                a = min(a, ax_max / abs(rx))
            if abs(ry) > 1e-12:
                a = min(a, ay_max / abs(ry))
            return a

        smooth_r = 1.0 - min_cruise_ratio
        cmax_rad = math.radians(curve_max_angle_deg)
        max_cruise_v2 = speed * speed

        for mv in moves:
            rx, ry = mv["dir"]
            a = dir_accel(rx, ry)
            mv["accel"] = a
            mv["decel"] = a * decel_ratio
            mv["jd"] = scv * scv * (math.sqrt(2.0) - 1.0) / a
            mv["delta_v2"] = 2.0 * mv["dist"] * mv["accel"]
            mv["decel_delta_v2"] = 2.0 * mv["dist"] * mv["decel"]
            mv["smooth_delta_v2"] = mv["delta_v2"] * smooth_r
            mv["smooth_decel_delta_v2"] = mv["decel_delta_v2"] * smooth_r
            mv["max_start_v2"] = mv["max_smoothed_v2"] = 0.0

        for i in range(1, len(moves)):
            prev, cur = moves[i - 1], moves[i]
            u1x, u1y = prev["dir"]
            u2x, u2y = cur["dir"]
            max_start_v2 = min(max_cruise_v2, prev["max_start_v2"] + prev["delta_v2"])
            cos_theta = -(u1x * u2x + u1y * u2y)
            sin_half = math.sqrt(max(0.5 * (1.0 - cos_theta), 0.0))
            cos_half = math.sqrt(max(0.5 * (1.0 + cos_theta), 0.0))
            if 1.0 - sin_half > 0.0 and cos_half > 0.0:
                r_jd = sin_half / (1.0 - sin_half)
                q_tan = 0.25 * sin_half / cos_half
                m_cent = min(cur["delta_v2"], cur["decel_delta_v2"]) * q_tan
                p_cent = min(prev["delta_v2"], prev["decel_delta_v2"]) * q_tan
                geom_v2 = min(
                    r_jd * cur["jd"] * cur["accel"],
                    r_jd * prev["jd"] * prev["accel"],
                    m_cent,
                    p_cent,
                )
                alpha = math.acos(max(-1.0, min(1.0, -cos_theta)))
                curve_cent_cap = None
                if curve_jd > 0.0 and 1e-9 < alpha < cmax_rad:
                    dux, duy = u2x - u1x, u2y - u1y
                    nlen = math.hypot(dux, duy)
                    if nlen > 1e-12:
                        a_norm = min(dir_accel(dux / nlen, duy / nlen), cur["decel"], prev["decel"])
                        a_curve = a_norm * curve_accel_ratio
                        curve_cent_cap = min(cur["dist"], prev["dist"]) * 2.0 * a_curve * q_tan
                        cv2 = min(r_jd * curve_jd * a_curve, curve_cent_cap)
                        if cv2 > geom_v2:
                            u = 1.0 - alpha / cmax_rad
                            geom_v2 = geom_v2 + (u * u * (3.0 - 2.0 * u)) * (cv2 - geom_v2)

                if shaped_dev_mm > 0.0 and moments_x and moments_y:
                    h1x, h2xp, h2xn, mu2x, wmaxx, _ = moments_x
                    h1y, h2yp, h2yn, mu2y, wmaxy, _ = moments_y
                    dux, duy = u2x - u1x, u2y - u1y
                    bax = cur["accel"] * h2xn * u2x - prev["decel"] * h2xp * u1x
                    bay = cur["accel"] * h2yn * u2y - prev["decel"] * h2yp * u1y
                    if min_accel_ratio < 1.0:
                        ban = math.hypot(bax, bay)
                        if ban > shaped_dev_mm:
                            sc_a = max(min_accel_ratio, shaped_dev_mm / ban)
                            prev["decel"] *= sc_a
                            prev["decel_delta_v2"] = 2.0 * prev["dist"] * prev["decel"]
                            prev["smooth_decel_delta_v2"] = prev["decel_delta_v2"] * smooth_r
                            cur["accel"] *= sc_a
                            cur["delta_v2"] = 2.0 * cur["dist"] * cur["accel"]
                            cur["smooth_delta_v2"] = cur["delta_v2"] * smooth_r
                            m_cent = min(cur["delta_v2"], cur["decel_delta_v2"]) * q_tan
                            p_cent = min(prev["delta_v2"], prev["decel_delta_v2"]) * q_tan
                            bax = cur["accel"] * h2xn * u2x - prev["decel"] * h2xp * u1x
                            bay = cur["accel"] * h2yn * u2y - prev["decel"] * h2yp * u1y
                    bvx, bvy = h1x * dux, h1y * duy
                    qa = bvx * bvx + bvy * bvy
                    if qa > 1e-18:
                        qb = bvx * bax + bvy * bay
                        qc = (bax * bax + bay * bay) - shaped_dev_mm * shaped_dev_mm
                        v_sh = 0.0 if qc >= 0.0 else max(0.0, (-qb + math.sqrt(max(0.0, qb * qb - qa * qc))) / qa)
                        nlen = math.hypot(dux, duy)
                        if alpha > 1e-9 and nlen > 1e-12:
                            mu2_e = math.hypot(mu2x * (dux / nlen), mu2y * (duy / nlen))
                            if mu2_e > 1e-18:
                                r_eff = 0.5 * min(cur["dist"], prev["dist"]) / max(cos_half / max(sin_half, 1e-9), 1e-9)
                                v_sh = min(v_sh, math.sqrt(2.0 * r_eff * shaped_dev_mm / mu2_e))
                        if motor_accel_ratio > 0.0:
                            if abs(dux) > 1e-9 and wmaxx > 0.0:
                                v_sh = min(v_sh, motor_accel_ratio * ax_max / (abs(dux) * wmaxx))
                            if abs(duy) > 1e-9 and wmaxy > 0.0:
                                v_sh = min(v_sh, motor_accel_ratio * ay_max / (abs(duy) * wmaxy))
                        sc_v2 = min(v_sh * v_sh, m_cent, p_cent)
                        if curve_cent_cap is not None:
                            sc_v2 = min(sc_v2, curve_cent_cap)
                        geom_v2 = sc_v2
                max_start_v2 = min(max_start_v2, geom_v2)
            cur["max_start_v2"] = max_start_v2
            cur["max_smoothed_v2"] = min(max_start_v2, prev["max_smoothed_v2"] + prev["smooth_delta_v2"])

        def peak_v2(mv, s2, e2, dist):
            a, d = mv["accel"], mv["decel"]
            return 0.5 * (s2 + e2 + 2.0 * dist * a) if a == d else (d * s2 + a * (e2 + 2.0 * dist * d)) / (a + d)

        def set_j(mv, s2, c2, e2):
            mv["start_v"], mv["cruise_v"], mv["end_v"] = math.sqrt(max(0.0, s2)), math.sqrt(max(0.0, c2)), math.sqrt(max(0.0, e2))

        delayed = []
        next_end_v2 = next_sm_v2 = peak_c_v2 = 0.0
        for mv in reversed(moves):
            reach_s2 = next_end_v2 + mv["decel_delta_v2"]
            s2 = min(mv["max_start_v2"], reach_s2)
            reach_sm2 = next_sm_v2 + mv["smooth_decel_delta_v2"]
            sm2 = min(mv["max_smoothed_v2"], reach_sm2)
            if sm2 < reach_sm2:
                if sm2 + mv["smooth_delta_v2"] > next_sm_v2 or delayed:
                    peak_c_v2 = min(max_cruise_v2, peak_v2(mv, sm2, next_sm_v2, mv["dist"] * smooth_r))
                    if delayed:
                        mc = peak_c_v2
                        for m, ms2, me2 in reversed(delayed):
                            mc = min(mc, ms2)
                            set_j(m, min(ms2, mc), mc, min(me2, mc))
                        del delayed[:]
                c2 = min(peak_v2(mv, s2, next_end_v2, mv["dist"]), max_cruise_v2, peak_c_v2)
                set_j(mv, min(s2, c2), c2, min(next_end_v2, c2))
            else:
                delayed.append((mv, s2, next_end_v2))
            next_end_v2, next_sm_v2 = s2, sm2
        return moves

    def _sample_2d(moves):
        spans, t0 = [], 0.0
        for mv in moves:
            vs, vc, ve, a, d = mv["start_v"], mv["cruise_v"], mv["end_v"], mv["accel"], mv["decel"]
            at = (vc - vs) / a if vc > vs else 0.0
            dt_ = (vc - ve) / d if vc > ve else 0.0
            ad = (vc * vc - vs * vs) / (2.0 * a) if vc > vs else 0.0
            dd = (vc * vc - ve * ve) / (2.0 * d) if vc > ve else 0.0
            ct = max(mv["dist"] - ad - dd, 0.0) / vc if vc > 1e-9 else 0.0
            spans.append((t0, at, ct, dt_, ad))
            t0 += at + ct + dt_
        t = np.arange(-PATH_PAD, t0 + PATH_PAD, PATH_DT)
        xy = np.empty((len(t), 2))
        xy[:] = moves[0]["start"]
        last = moves[-1]
        xy[t >= t0] = (last["start"][0] + last["dir"][0] * last["dist"],
                       last["start"][1] + last["dir"][1] * last["dist"])
        for mv, (tb, at, ct, dt_, ad) in zip(moves, spans):
            sel = (t >= tb) & (t < tb + at + ct + dt_)
            tt = t[sel] - tb
            vs, vc, a, d = mv["start_v"], mv["cruise_v"], mv["accel"], mv["decel"]
            td = tt - at - ct
            s = np.where(tt < at, vs * tt + 0.5 * a * tt * tt,
                         np.where(td < 0.0, ad + vc * (tt - at),
                                  ad + vc * ct + vc * td - 0.5 * d * td * td))
            s = np.clip(s, 0.0, mv["dist"])
            xy[sel, 0] = mv["start"][0] + mv["dir"][0] * s
            xy[sel, 1] = mv["start"][1] + mv["dir"][1] * s
        return xy, t0

    scenarios = [
        ("Sym100_MZV_25k", "mzv", 100.0, 0.08, 100.0, 0.08, 25000.0, 25000.0),
        ("Aniso_Flatness_100k50k", "flatness", 180.6, 0.104, 114.6, 0.066, 100000.0, 50000.0),
    ]
    rows = []
    for sc_name, stype, fx, zx, fy, zy, ax_max, ay_max in scenarios:
        if stype == "flatness":
            smx = sd.get_flatness_smoother(fx, zx, window_alpha=0.70)
            smy = sd.get_flatness_smoother(fy, zy, window_alpha=0.70)
        else:
            smx = sd.get_mzv_smoother(fx, zx)
            smy = sd.get_mzv_smoother(fy, zy)
        mx = sd.calc_smoother_corner_moments(smx[0], smx[1], normalized=True)
        my = sd.calc_smoother_corner_moments(smy[0], smy[1], normalized=True)
        kx, _ = path_kernel(np, smx)
        ky, _ = path_kernel(np, smy)
        belts_x = [path_belt_response(np, fx * (1.0 + sh), zx) for sh in shifts]
        belts_y = [path_belt_response(np, fy * (1.0 + sh), zy) for sh in shifts]

        cfgs = [
            ("Kalico_Full(SCV=5)", dict(shaped_dev_mm=0.0)),
            ("SC_v(55um)", dict(shaped_dev_mm=0.055, moments_x=mx, moments_y=my)),
            ("SC_v(75um)", dict(shaped_dev_mm=0.075, moments_x=mx, moments_y=my)),
            ("SC_va(55um,0.4x)", dict(shaped_dev_mm=0.055, moments_x=mx, moments_y=my, min_accel_ratio=0.4)),
        ]
        if verbose:
            print(f"\n=== Track 5A Shaped-Corner Bench ({sc_name}, +/-{bed_spread*100:.0f}%, {len(feats)} paths) ===")
        for label, kw in cfgs:
            tot_ms = worst_stray = worst_missed = 0.0
            for _, pts in feats:
                xy, move_t = _sample_2d(_plan_2d(pts, ax_max, ay_max, **kw))
                tot_ms += move_t * 1000.0
                mot = np.empty_like(xy)
                for ax, ker in ((0, kx), (1, ky)):
                    half = (len(ker) - 1) // 2
                    x0 = xy[0, ax]
                    sig = np.concatenate([xy[:, ax] - x0, np.full(len(ker), xy[-1, ax] - x0)])
                    mot[:, ax] = np.convolve(sig, ker)[half : half + len(xy)] + x0
                for bx, by in zip(belts_x, belts_y):
                    th = np.empty_like(mot)
                    th[:, 0] = _path_convolve(np, mot[:, 0] - mot[0, 0], bx)[: len(mot)] + mot[0, 0]
                    th[:, 1] = _path_convolve(np, mot[:, 1] - mot[0, 1], by)[: len(mot)] + mot[0, 1]
                    st, ms = path_distance(np, th[::stride], pts)
                    worst_stray = max(worst_stray, st * 1e3)
                    worst_missed = max(worst_missed, ms * 1e3)
            row = {
                "scenario": sc_name,
                "label": label,
                "time_ms": tot_ms,
                "stray_um": worst_stray,
                "missed_um": worst_missed,
                "worst_um": max(worst_stray, worst_missed),
            }
            rows.append(row)
            if verbose:
                print(
                    f"  {label:<20s} | time={tot_ms:7.1f} ms | "
                    f"stray={worst_stray:5.1f} um | missed={worst_missed:5.1f} um | worst={row['worst_um']:5.1f} um"
                )
    return rows


def run_suite_track5c_bench(
    sd,
    bed_spread=SIM_BED_SPREAD,
    verbose=True,
):
    """Run the Track 5C quantitative Go/No-Go bake-off for BOTH halves:
      Half 1 (GO): Post-shaper G2/G3 arc/circle pre-expansion (`gcode_arcs.py`)
                   with exact net toolhead shrinkage vs. naive motor-only mu2
                   and Track 5A slowdown on R = 1.5, 2.5, 5.0 mm circles across
                   AWD smooth_flatness, AWD smooth_mzv, and 2WD Voron smooth_mzv
                   at +/-bed_spread, checking radial accuracy & E conservation.
      Half 2 (NO-GO): 2D A/B belt-space shaping vs. Cartesian X/Y shaping on a
                   coupled 2-DOF CoreXY belt-carriage plant (eigenmode rotation
                   + 5-path sweep at bed center kA=kB and +/-15% kA/kB corner).
    """
    import types
    import numpy as np

    # Import real Kalico ArcSupport & input_shaper helper without side effects
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from klippy.extras import gcode_arcs, input_shaper as is_mod

    shifts = (-bed_spread, 0.0, bed_spread) if bed_spread else (0.0,)

    def _plan_and_sample_2d(
        points,
        speed,
        ax_max,
        ay_max,
        scv=PATH_SCV,
        min_cruise_ratio=PATH_MIN_CRUISE_RATIO,
        curve_jd=0.025,
        curve_accel_ratio=0.5,
        curve_max_angle_deg=45.0,
        shaped_dev_mm=0.0,
        moments_x=None,
        moments_y=None,
        dt=PATH_DT,
    ):
        moves = []
        for (x0, y0), (x1, y1) in zip(points[:-1], points[1:]):
            dist = math.hypot(x1 - x0, y1 - y0)
            if dist > 1e-9:
                moves.append(
                    {
                        "start": (x0, y0),
                        "dir": ((x1 - x0) / dist, (y1 - y0) / dist),
                        "dist": dist,
                    }
                )

        def dir_accel(rx, ry):
            a = float("inf")
            if abs(rx) > 1e-12:
                a = min(a, ax_max / abs(rx))
            if abs(ry) > 1e-12:
                a = min(a, ay_max / abs(ry))
            return a

        smooth_r = 1.0 - min_cruise_ratio
        cmax_rad = math.radians(curve_max_angle_deg)
        max_cruise_v2 = speed * speed

        for mv in moves:
            rx, ry = mv["dir"]
            a = dir_accel(rx, ry)
            mv["accel"] = mv["decel"] = a
            mv["jd"] = scv * scv * (math.sqrt(2.0) - 1.0) / a
            mv["delta_v2"] = mv["decel_delta_v2"] = 2.0 * mv["dist"] * a
            mv["smooth_delta_v2"] = mv["smooth_decel_delta_v2"] = mv["delta_v2"] * smooth_r
            mv["max_start_v2"] = mv["max_smoothed_v2"] = 0.0

        for i in range(1, len(moves)):
            prev, cur = moves[i - 1], moves[i]
            u1x, u1y = prev["dir"]
            u2x, u2y = cur["dir"]
            max_start_v2 = min(max_cruise_v2, prev["max_start_v2"] + prev["delta_v2"])
            cos_theta = -(u1x * u2x + u1y * u2y)
            sin_half = math.sqrt(max(0.5 * (1.0 - cos_theta), 0.0))
            cos_half = math.sqrt(max(0.5 * (1.0 + cos_theta), 0.0))
            if 1.0 - sin_half > 0.0 and cos_half > 0.0:
                r_jd = sin_half / (1.0 - sin_half)
                q_tan = 0.25 * sin_half / cos_half
                m_cent = cur["delta_v2"] * q_tan
                p_cent = prev["delta_v2"] * q_tan
                geom_v2 = min(
                    r_jd * cur["jd"] * cur["accel"],
                    r_jd * prev["jd"] * prev["accel"],
                    m_cent,
                    p_cent,
                )
                alpha = math.acos(max(-1.0, min(1.0, -cos_theta)))
                curve_cent_cap = None
                if curve_jd > 0.0 and 1e-9 < alpha < cmax_rad:
                    dux, duy = u2x - u1x, u2y - u1y
                    nlen = math.hypot(dux, duy)
                    if nlen > 1e-12:
                        a_norm = min(dir_accel(dux / nlen, duy / nlen), cur["decel"], prev["decel"])
                        a_curve = a_norm * curve_accel_ratio
                        curve_cent_cap = min(cur["dist"], prev["dist"]) * 2.0 * a_curve * q_tan
                        cv2 = min(r_jd * curve_jd * a_curve, curve_cent_cap)
                        if cv2 > geom_v2:
                            u = 1.0 - alpha / cmax_rad
                            geom_v2 = geom_v2 + (u * u * (3.0 - 2.0 * u)) * (cv2 - geom_v2)

                if shaped_dev_mm > 0.0 and moments_x and moments_y:
                    h1x, h2xp, h2xn, mu2x, _, _ = moments_x
                    h1y, h2yp, h2yn, mu2y, _, _ = moments_y
                    dux, duy = u2x - u1x, u2y - u1y
                    bax = cur["accel"] * h2xn * u2x - prev["decel"] * h2xp * u1x
                    bay = cur["accel"] * h2yn * u2y - prev["decel"] * h2yp * u1y
                    bvx, bvy = h1x * dux, h1y * duy
                    qa = bvx * bvx + bvy * bvy
                    if qa > 1e-18:
                        qb = bvx * bax + bvy * bay
                        qc = (bax * bax + bay * bay) - shaped_dev_mm * shaped_dev_mm
                        v_sh = 0.0 if qc >= 0.0 else max(0.0, (-qb + math.sqrt(max(0.0, qb * qb - qa * qc))) / qa)
                        nlen = math.hypot(dux, duy)
                        if alpha > 1e-9 and nlen > 1e-12:
                            mu2_e = math.hypot(mu2x * (dux / nlen), mu2y * (duy / nlen))
                            if mu2_e > 1e-18:
                                r_eff = 0.5 * min(cur["dist"], prev["dist"]) / max(cos_half / max(sin_half, 1e-9), 1e-9)
                                v_sh = min(v_sh, math.sqrt(2.0 * r_eff * shaped_dev_mm / mu2_e))
                        sc_v2 = min(v_sh * v_sh, m_cent, p_cent)
                        if curve_cent_cap is not None:
                            sc_v2 = min(sc_v2, curve_cent_cap)
                        geom_v2 = sc_v2
                max_start_v2 = min(max_start_v2, geom_v2)
            cur["max_start_v2"] = max_start_v2
            cur["max_smoothed_v2"] = min(max_start_v2, prev["max_smoothed_v2"] + prev["smooth_delta_v2"])

        def peak_v2(mv, s2, e2, dist):
            return 0.5 * (s2 + e2 + 2.0 * dist * mv["accel"])

        def set_j(mv, s2, c2, e2):
            mv["start_v"] = math.sqrt(max(0.0, s2))
            mv["cruise_v"] = math.sqrt(max(0.0, c2))
            mv["end_v"] = math.sqrt(max(0.0, e2))

        delayed = []
        next_end_v2 = next_sm_v2 = peak_c_v2 = 0.0
        for mv in reversed(moves):
            reach_s2 = next_end_v2 + mv["decel_delta_v2"]
            s2 = min(mv["max_start_v2"], reach_s2)
            reach_sm2 = next_sm_v2 + mv["smooth_decel_delta_v2"]
            sm2 = min(mv["max_smoothed_v2"], reach_sm2)
            if sm2 < reach_sm2:
                if sm2 + mv["smooth_delta_v2"] > next_sm_v2 or delayed:
                    peak_c_v2 = min(max_cruise_v2, peak_v2(mv, sm2, next_sm_v2, mv["dist"] * smooth_r))
                    if delayed:
                        mc = peak_c_v2
                        for m, ms2, me2 in reversed(delayed):
                            mc = min(mc, ms2)
                            set_j(m, min(ms2, mc), mc, min(me2, mc))
                        del delayed[:]
                c2 = min(peak_v2(mv, s2, next_end_v2, mv["dist"]), max_cruise_v2, peak_c_v2)
                set_j(mv, min(s2, c2), c2, min(next_end_v2, c2))
            else:
                delayed.append((mv, s2, next_end_v2))
            next_end_v2, next_sm_v2 = s2, sm2

        spans, t0 = [], 0.0
        for mv in moves:
            vs, vc, ve, a = mv["start_v"], mv["cruise_v"], mv["end_v"], mv["accel"]
            at = (vc - vs) / a if vc > vs else 0.0
            dt_ = (vc - ve) / a if vc > ve else 0.0
            ad = (vc * vc - vs * vs) / (2.0 * a) if vc > vs else 0.0
            dd = (vc * vc - ve * ve) / (2.0 * a) if vc > ve else 0.0
            ct = max(mv["dist"] - ad - dd, 0.0) / vc if vc > 1e-9 else 0.0
            spans.append((t0, at, ct, dt_, ad))
            t0 += at + ct + dt_

        t = np.arange(-PATH_PAD, t0 + PATH_PAD, dt)
        xy = np.empty((len(t), 2))
        xy[:] = moves[0]["start"]
        last = moves[-1]
        xy[t >= t0] = (
            last["start"][0] + last["dir"][0] * last["dist"],
            last["start"][1] + last["dir"][1] * last["dist"],
        )
        for mv, (tb, at, ct, dt_, ad) in zip(moves, spans):
            sel = (t >= tb) & (t < tb + at + ct + dt_)
            tt = t[sel] - tb
            vs, vc, a = mv["start_v"], mv["cruise_v"], mv["accel"]
            td = tt - at - ct
            s = np.where(
                tt < at,
                vs * tt + 0.5 * a * tt * tt,
                np.where(td < 0.0, ad + vc * (tt - at), ad + vc * ct + vc * td - 0.5 * a * td * td),
            )
            s = np.clip(s, 0.0, mv["dist"])
            xy[sel, 0] = mv["start"][0] + mv["dir"][0] * s
            xy[sel, 1] = mv["start"][1] + mv["dir"][1] * s
        return t, xy, t0

    def _emit_arc_via_real_gcode_arcs(
        radius,
        speed_mm_s,
        ax_max,
        ay_max,
        mx,
        my,
        fx,
        zx,
        fy,
        zy,
        pre_expand=False,
        include_belt=True,
        ramp_fraction=0.12,
        shaped_dev_mm=0.0,
        laps=3,
    ):
        """Invoke real Kalico ArcSupport.cmd_G3 to generate segmented XY + E."""
        class _MiniGCodeCmd:
            def __init__(self, params):
                self._p = dict(params)
            def get_float(self, k, default=None, **_kw):
                return float(self._p[k]) if (k in self._p and self._p[k] is not None) else default
            def get_int(self, k, default=None, **_kw):
                return int(self._p[k]) if (k in self._p and self._p[k] is not None) else default
            def get_command_parameters(self):
                return dict(self._p)
            def respond_info(self, _msg):
                pass
            def error(self, msg):
                return RuntimeError(msg)

        class _MiniGCode:
            def register_command(self, *_a, **_kw):
                pass
            def create_gcode_command(self, _c, _cl, params):
                return _MiniGCodeCmd(params)

        class _MiniGCodeMove:
            def __init__(self, pos):
                self.pos = list(pos)
                self.pts = [(pos[0], pos[1])]
                self.e_total = 0.0
            def get_status(self):
                return {
                    "absolute_coordinates": True,
                    "absolute_extrude": False,
                    "gcode_position": list(self.pos),
                    "speed": speed_mm_s * 60.0,
                    "speed_factor": 1.0,
                }
            def cmd_G1(self, gcmd):
                p = gcmd.get_command_parameters()
                self.pos[0] = p.get("X", self.pos[0])
                self.pos[1] = p.get("Y", self.pos[1])
                self.pos[2] = p.get("Z", self.pos[2])
                self.e_total += float(p.get("E", 0.0))
                self.pts.append((self.pos[0], self.pos[1]))

        class _MiniKin:
            def calc_directional_accel(self, rx, ry, _rz=0.0):
                a = float("inf")
                if abs(rx) > 1e-12:
                    a = min(a, ax_max / abs(rx))
                if abs(ry) > 1e-12:
                    a = min(a, ay_max / abs(ry))
                return a

        class _MiniToolHead:
            square_corner_velocity = PATH_SCV
            min_cruise_ratio = PATH_MIN_CRUISE_RATIO
            curve_junction_deviation = 0.025
            curve_accel_ratio = 0.5
            curve_max_angle_rad = math.radians(45.0)
            shaped_corner_deviation = shaped_dev_mm
            _shaper_corner_moments = (mx, my)
            def get_max_velocity(self):
                return (700.0, max(ax_max, ay_max))
            def get_kinematics(self):
                return _MiniKin()

        class _MiniInputShaper:
            def get_radial_shrinkage_coeffs(self, include_belt=True):
                return (
                    is_mod._calc_radial_shrinkage_coeff(mx, fx, zx, include_belt),
                    is_mod._calc_radial_shrinkage_coeff(my, fy, zy, include_belt),
                )

        gm = _MiniGCodeMove((radius, 0.0, 0.0, 0.0))
        objs = {
            "gcode": _MiniGCode(),
            "gcode_move": gm,
            "toolhead": _MiniToolHead(),
            "input_shaper": _MiniInputShaper(),
        }
        printer = types.SimpleNamespace(
            lookup_object=lambda name, default=None: objs.get(name, default),
            load_object=lambda _cfg, name: objs[name],
        )
        cfg_vals = {
            "resolution": 0.5,
            "arc_tolerance": 0.005,
            "min_segment_length": 0.05,
            "shaper_pre_expand": pre_expand,
            "shaper_pre_expand_gain": 1.0,
            "shaper_pre_expand_max_mm": 0.25,
            "shaper_pre_expand_max_ratio": 0.20,
            "shaper_pre_expand_ramp_fraction": ramp_fraction,
            "shaper_pre_expand_include_belt": include_belt,
        }
        cfg = types.SimpleNamespace(
            get_printer=lambda: printer,
            getfloat=lambda k, d=None, **_kw: float(cfg_vals.get(k, d)),
            getboolean=lambda k, d=None: bool(cfg_vals.get(k, d)),
        )
        arcs = gcode_arcs.ArcSupport(cfg)
        e_per_lap = 2.0 * math.pi * radius * 0.0375  # 0.45 x 0.20 mm bead / 2.405 mm^2
        for _ in range(laps):
            arcs.cmd_G3(
                _MiniGCodeCmd(
                    {
                        "X": radius,
                        "Y": 0.0,
                        "I": -radius,
                        "J": 0.0,
                        "E": e_per_lap,
                        "F": speed_mm_s * 60.0,
                    }
                )
            )
        return gm.pts, gm.e_total, e_per_lap * laps

    # ------------------------------------------------------------------
    # HALF 1 (GO): Post-shaper Arc/Circle Pre-Expansion
    # ------------------------------------------------------------------
    printers_h1 = [
        ("AWD_Flatness(181/115Hz,100k/50k)", "flatness", 180.6, 0.104, 114.6, 0.066, 100000.0, 50000.0, 300.0),
        ("AWD_MZV(181/115Hz,98k/42k)",      "mzv",      180.6, 0.104, 114.6, 0.066,  98000.0, 42000.0, 300.0),
        ("2WD_Voron_MZV(56/39Hz,10k/5k)",   "mzv",       56.0, 0.080,  39.0, 0.080,  10000.0,  5000.0, 200.0),
    ]
    half1_rows = []
    if verbose:
        print(f"\n=== Track 5C Half 1 (GO): Post-Shaper Arc/Circle Pre-Expansion (+/-{bed_spread*100:.0f}% spread) ===")
    for pname, stype, fx, zx, fy, zy, ax_max, ay_max, spd in printers_h1:
        if stype == "flatness":
            smx = sd.get_flatness_smoother(fx, zx, window_alpha=0.70)
            smy = sd.get_flatness_smoother(fy, zy, window_alpha=0.70)
        else:
            smx = sd.get_mzv_smoother(fx, zx)
            smy = sd.get_mzv_smoother(fy, zy)
        mx = sd.calc_smoother_corner_moments(smx[0], smx[1], normalized=True)
        my = sd.calc_smoother_corner_moments(smy[0], smy[1], normalized=True)
        kx, _ = path_kernel(np, smx)
        ky, _ = path_kernel(np, smy)
        belts_x = [path_belt_response(np, fx * (1.0 + sh), zx) for sh in shifts]
        belts_y = [path_belt_response(np, fy * (1.0 + sh), zy) for sh in shifts]
        if verbose:
            print(f"\n  [{pname}]")
            print(f"  {'R(mm)':>5} | {'Strategy':<22} | {'time':>7} | {'mean_dR':>8} | {'max|dR|':>8} | {'E_err':>8}")
            print("  " + "-" * 72)
        for R in (1.5, 2.5, 5.0):
            variants = [
                ("Baseline",          False, True,  0.00, 0.000),
                ("Track5A_Slow(20u)", False, True,  0.00, 0.020),
                ("Naive_MotorMu2",    True,  False, 0.12, 0.000),
                ("PreExpand_NetTH",   True,  True,  0.12, 0.000),
            ]
            for vlabel, do_exp, inc_belt, rfrac, sdev in variants:
                pts, e_tot, e_nom = _emit_arc_via_real_gcode_arcs(
                    R, spd, ax_max, ay_max, mx, my, fx, zx, fy, zy,
                    pre_expand=do_exp, include_belt=inc_belt,
                    ramp_fraction=rfrac, shaped_dev_mm=sdev, laps=3,
                )
                t_s, xy, t0 = _plan_and_sample_2d(
                    pts, spd, ax_max, ay_max,
                    shaped_dev_mm=sdev, moments_x=mx, moments_y=my,
                )
                mot = np.empty_like(xy)
                for ax_i, ker in ((0, kx), (1, ky)):
                    half = (len(ker) - 1) // 2
                    x0 = xy[0, ax_i]
                    sig = np.concatenate([xy[:, ax_i] - x0, np.full(len(ker), xy[-1, ax_i] - x0)])
                    mot[:, ax_i] = np.convolve(sig, ker)[half : half + len(xy)] + x0
                mid = (t_s >= 0.35 * t0) & (t_s <= 0.70 * t0)
                worst_dr = 0.0
                mean_dr_0 = 0.0
                for sh, bx, by in zip(shifts, belts_x, belts_y):
                    th_x = _path_convolve(np, mot[:, 0] - mot[0, 0], bx)[: len(mot)] + mot[0, 0]
                    th_y = _path_convolve(np, mot[:, 1] - mot[0, 1], by)[: len(mot)] + mot[0, 1]
                    dr = (np.hypot(th_x[mid], th_y[mid]) - R) * 1e3
                    worst_dr = max(worst_dr, float(np.max(np.abs(dr))))
                    if sh == 0.0:
                        mean_dr_0 = float(np.mean(dr))
                e_err = abs(e_tot - e_nom)
                row = {
                    "printer": pname,
                    "radius_mm": R,
                    "strategy": vlabel,
                    "time_ms": t0 * 1e3,
                    "mean_dr_um": mean_dr_0,
                    "max_abs_dr_um": worst_dr,
                    "e_err_mm": e_err,
                }
                half1_rows.append(row)
                if verbose:
                    print(
                        f"  {R:5.1f} | {vlabel:<22} | {t0*1e3:6.1f}ms | "
                        f"{mean_dr_0:+7.1f}u | {worst_dr:7.1f}u | {e_err:7.1e}"
                    )

    # ------------------------------------------------------------------
    # HALF 2 (NO-GO): 2D A/B Belt-Space Shaping vs Cartesian X/Y Shaping
    # ------------------------------------------------------------------
    def _sim_coupled_corexy(t, mot_a, mot_b, m_x, m_y, k_a, k_b, c_a, c_b):
        dt = float(t[1] - t[0])
        n = len(t)
        va_m = np.gradient(mot_a, dt)
        vb_m = np.gradient(mot_b, dt)
        x = 0.5 * (mot_a[0] + mot_b[0])
        y = 0.5 * (mot_a[0] - mot_b[0])
        vx = vy = 0.0
        xh = np.empty(n)
        yh = np.empty(n)

        def deriv(xi, yi, vxi, vyi, am, bm, vam, vbm):
            fa = k_a * (am - (xi + yi)) + c_a * (vam - (vxi + vyi))
            fb = k_b * (bm - (xi - yi)) + c_b * (vbm - (vxi - vyi))
            return vxi, vyi, (fa + fb) / m_x, (fa - fb) / m_y

        for i in range(n):
            xh[i], yh[i] = x, y
            if i + 1 >= n:
                break
            am0, bm0, vam0, vbm0 = mot_a[i], mot_b[i], va_m[i], vb_m[i]
            am1, bm1, vam1, vbm1 = mot_a[i + 1], mot_b[i + 1], va_m[i + 1], vb_m[i + 1]
            amm, bmm = 0.5 * (am0 + am1), 0.5 * (bm0 + bm1)
            vamm, vbmm = 0.5 * (vam0 + vam1), 0.5 * (vbm0 + vbm1)
            k1 = deriv(x, y, vx, vy, am0, bm0, vam0, vbm0)
            k2 = deriv(x + 0.5 * dt * k1[0], y + 0.5 * dt * k1[1], vx + 0.5 * dt * k1[2], vy + 0.5 * dt * k1[3], amm, bmm, vamm, vbmm)
            k3 = deriv(x + 0.5 * dt * k2[0], y + 0.5 * dt * k2[1], vx + 0.5 * dt * k2[2], vy + 0.5 * dt * k2[3], amm, bmm, vamm, vbmm)
            k4 = deriv(x + dt * k3[0], y + dt * k3[1], vx + dt * k3[2], vy + dt * k3[3], am1, bm1, vam1, vbm1)
            x += (dt / 6.0) * (k1[0] + 2.0 * k2[0] + 2.0 * k3[0] + k4[0])
            y += (dt / 6.0) * (k1[1] + 2.0 * k2[1] + 2.0 * k3[1] + k4[1])
            vx += (dt / 6.0) * (k1[2] + 2.0 * k2[2] + 2.0 * k3[2] + k4[2])
            vy += (dt / 6.0) * (k1[3] + 2.0 * k2[3] + 2.0 * k3[3] + k4[3])
        return xh, yh

    def _conv_zp(sig, ker):
        half = (len(ker) - 1) // 2
        s0 = sig[0]
        padded = np.concatenate([sig - s0, np.full(len(ker), sig[-1] - s0)])
        return np.convolve(padded, ker)[half : half + len(sig)] + s0

    machines_h2 = [
        ("AWD_Trident(222/125Hz)",   0.662, 222.0, 125.0, 0.080, 0.066, 80000.0, 50000.0, 300.0),
        ("AWD_Ouroboros(181/115Hz)", 0.712, 180.6, 114.6, 0.104, 0.066, 80000.0, 50000.0, 300.0),
        ("2WD_Voron(56/39Hz)",       0.865,  56.0,  39.0, 0.080, 0.080, 10000.0,  5000.0, 200.0),
    ]
    paths_h2 = [
        ("90deg_XY_L",  [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0)]),
        ("45deg_AB_L",  [(0.0, 0.0), (14.142, 14.142), (0.0, 28.284)]),
        ("45deg_Acute", [(0.0, 0.0), (20.0, 0.0), (5.858, 14.142)]),
        ("Square_20",   [(0.0, 0.0), (20.0, 0.0), (20.0, 20.0), (0.0, 20.0), (0.0, 0.0)]),
        ("Notch_1mm",   [(0.0, 0.0), (10.0, 0.0), (10.0, 1.0), (11.0, 1.0), (11.0, 0.0), (21.0, 0.0)]),
    ]
    half2_eigen = []
    half2_rows = []
    if verbose:
        print(f"\n=== Track 5C Half 2 (NO-GO): 2D A/B Belt-Space vs. Cartesian X/Y Shaping (+/-{bed_spread*100:.0f}%) ===")

    dt_h2 = 0.0001  # 10 kHz RK4 (40x above 222 Hz, fast & accurate)
    for mname, my, fx, fy, zx, zy, ax_max, ay_max, spd in machines_h2:
        wy, wx = 2.0 * math.pi * fy, 2.0 * math.pi * fx
        k0 = 0.5 * my * wy * wy
        mx_eff = 2.0 * k0 / (wx * wx)
        z_avg = 0.5 * (zx + zy)
        c0 = z_avg * math.sqrt(2.0 * k0 * my)

        for asym in (0.0, 0.15):
            ka, kb = k0 * (1.0 + asym), k0 * (1.0 - asym)
            K_mat = np.array([[ka + kb, ka - kb], [ka - kb, ka + kb]])
            Minvh = np.diag([1.0 / math.sqrt(mx_eff), 1.0 / math.sqrt(my)])
            vals, vecs = np.linalg.eigh(Minvh @ K_mat @ Minvh)
            freqs = np.sqrt(vals) / (2.0 * math.pi)
            v0, v1 = Minvh @ vecs[:, 0], Minvh @ vecs[:, 1]
            ang_y = math.degrees(math.atan2(abs(v0[0]), abs(v0[1])))
            ang_x = math.degrees(math.atan2(abs(v1[1]), abs(v1[0])))
            half2_eigen.append(
                {
                    "machine": mname,
                    "asym": asym,
                    "f_lo_hz": float(freqs[0]),
                    "f_hi_hz": float(freqs[1]),
                    "rot_x_deg": ang_x,
                    "rot_y_deg": ang_y,
                }
            )
            if verbose:
                print(
                    f"  Eigen {mname:<25} | kA/kB={asym*100:2.0f}% | "
                    f"modes=({freqs[0]:5.1f}, {freqs[1]:5.1f}) Hz | rot_from_XY=({ang_x:4.1f}, {ang_y:4.1f}) deg"
                )

        sm_x_mzv = sd.get_mzv_smoother(fx, zx)
        sm_y_mzv = sd.get_mzv_smoother(fy, zy)
        sm_x_flt = sd.get_flatness_smoother(fx, zx, window_alpha=0.70)
        sm_y_flt = sd.get_flatness_smoother(fy, zy, window_alpha=0.70)
        kx_mzv, _ = path_kernel(np, sm_x_mzv, dt=dt_h2)
        ky_mzv, _ = path_kernel(np, sm_y_mzv, dt=dt_h2)
        kx_flt, _ = path_kernel(np, sm_x_flt, dt=dt_h2)
        ky_flt, _ = path_kernel(np, sm_y_flt, dt=dt_h2)
        ka_geo, _ = path_kernel(np, sd.get_mzv_smoother(math.sqrt(fx * fy), z_avg), dt=dt_h2)
        ka_2ei, _ = path_kernel(np, sd.get_2hump_ei_smoother(fy, z_avg), dt=dt_h2)
        ka_2m = np.convolve(kx_mzv, ky_mzv)
        ka_2m /= np.sum(ka_2m)

        strats = [
            ("Cart_XY:smooth_mzv",       "xy", kx_mzv, ky_mzv),
            ("Cart_XY:smooth_flatness",  "xy", kx_flt, ky_flt),
            ("Belt_AB:smooth_mzv(fy)",   "ab", ky_mzv, ky_mzv),
            ("Belt_AB:smooth_mzv(geo)",  "ab", ka_geo, ka_geo),
            ("Belt_AB:smooth_2hump_ei",  "ab", ka_2ei, ka_2ei),
            ("Belt_AB:2mode_mzv(fx*fy)", "ab", ka_2m,  ka_2m),
        ]
        # Pre-plan trajectories once per machine
        planned = {
            pn: _plan_and_sample_2d(pts, spd, ax_max, ay_max, dt=dt_h2)
            for pn, pts in paths_h2
        }
        for asym_lbl, asym in (("Center(kA=kB)", 0.0), ("Corner(+/-15%)", 0.15)):
            if verbose:
                print(f"\n  [{mname} — {asym_lbl}]")
                print(f"  {'Strategy':<28} | {'90degXY':>7} | {'45degAB':>7} | {'Worst5':>7}")
                print("  " + "-" * 58)
            for slbl, space, k1, k2 in strats:
                per_path = {}
                for pn, pts in paths_h2:
                    t_s, xy, _ = planned[pn]
                    if space == "xy":
                        mx_c = _conv_zp(xy[:, 0], k1)
                        my_c = _conv_zp(xy[:, 1], k2)
                        ma_c, mb_c = mx_c + my_c, mx_c - my_c
                    else:
                        ma_c = _conv_zp(xy[:, 0] + xy[:, 1], k1)
                        mb_c = _conv_zp(xy[:, 0] - xy[:, 1], k2)
                    worst_p = 0.0
                    for df in shifts:
                        k_sc = (1.0 + df) ** 2
                        xh, yh = _sim_coupled_corexy(
                            t_s, ma_c, mb_c, mx_eff, my,
                            k0 * (1.0 + asym) * k_sc, k0 * (1.0 - asym) * k_sc,
                            c0 * (1.0 + asym) * (1.0 + df), c0 * (1.0 - asym) * (1.0 + df),
                        )
                        st, ms = path_distance(np, np.column_stack([xh, yh])[::2], pts)
                        worst_p = max(worst_p, st * 1e3, ms * 1e3)
                    per_path[pn] = worst_p
                worst_all = max(per_path.values())
                half2_rows.append(
                    {
                        "machine": mname,
                        "corner": asym_lbl,
                        "strategy": slbl,
                        "err_90xy_um": per_path["90deg_XY_L"],
                        "err_45ab_um": per_path["45deg_AB_L"],
                        "worst_um": worst_all,
                    }
                )
                if verbose:
                    print(
                        f"  {slbl:<28} | {per_path['90deg_XY_L']:6.1f}u | "
                        f"{per_path['45deg_AB_L']:6.1f}u | {worst_all:6.1f}u"
                    )

    return {"half1": half1_rows, "half2_eigen": half2_eigen, "half2_paths": half2_rows}


def main():
    p = argparse.ArgumentParser(description="Coupled AWD CoreXY + C-in-the-Loop Simulator")
    p.add_argument("--1d", dest="run_1d", action="store_true", help="Run 1-axis loop benchmark")
    p.add_argument("--2d", dest="run_2d", action="store_true", help="Run 4-motor 2-axis CoreXY benchmark")
    p.add_argument("--bus", action="store_true", help="Run 48 V 20T vs 24T saturation analysis")
    p.add_argument("--faults", action="store_true", help="Run 5 C-ISR fault-injection checks")
    p.add_argument("--damping", action="store_true",
                   help="Run belt ring damping study (ringdown fit, observer injection, recoil cancel)")
    p.add_argument("--machines", action="store_true",
                   help="Compare machines from PrintSim specs: usable accel per drive configuration")
    p.add_argument("--stretch", action="store_true",
                   help="Run the belt-stretch compensation study (short smoothing window, K error sweep)")
    p.add_argument("--feedforward", action="store_true",
                   help="Run the feedforward study (what stretch compensation needs from the FOC feedforward)")
    p.add_argument("--chain", action="store_true",
                   help="Run the whole chain (varying belt, mapped smoother and feedforward) against the "
                        "calibrator's toolhead-side recommendation")
    p.add_argument("--paths", action="store_true",
                   help="Run whole 2D paths with fine detail (short segments, zigzags, small "
                        "circles) against the calibrator's toolhead-side recommendation")
    p.add_argument("--kv-bench", action="store_true",
                   help="Run the Workstream 4C Go/No-Go benchmark comparing a position-side "
                        "Kelvin-Voigt stretch inverse against static smooth_flatness")
    p.add_argument("--shaped-corner-bench", action="store_true",
                   help="Run the Track 5A post-shaper corner deviation (shaped_corner) "
                        "benchmark across all 8 fine-detail 2D paths")
    p.add_argument("--track5c-bench", action="store_true",
                   help="Run the Track 5C Go/No-Go benchmark (Half 1: post-shaper G2/G3 "
                        "arc/circle pre-expansion; Half 2: 2D A/B belt-space vs. Cartesian X/Y shaping)")
    p.add_argument("--second-mode", type=float, default=0.0, metavar="SHARE",
                   help="--paths: put a second mode behind the belt that carries this share "
                        "(0-1) of the toolhead's motion, and add a two-mode kernel (default 0: off)")
    p.add_argument("--second-mode-ratio", type=float, default=PATH_SECOND_RATIO,
                   help="--paths: the second mode's frequency as a multiple of the belt's "
                        f"(default {PATH_SECOND_RATIO})")
    p.add_argument("--ring-limit", type=float, default=STRETCH_RING_LIMIT_UM,
                   help="--stretch / --feedforward: residual ring limit that defines usable accel (um)")
    p.add_argument("--machine", action="append", default=[], metavar="LABEL=SPEC[,key=value,...]",
                   help="Machine for --machines: a PrintSim YAML spec (absolute, or relative to the "
                        "PrintSim folder) plus optional dotted-key overrides. Repeatable. "
                        "Default: the Monolith AWD preset as 2WD and as AWD")
    p.add_argument("--corner-limit", type=float, default=100.0,
                   help="Corner-error limit for --machines (um)")
    p.add_argument("--freq-spread", type=float, default=SIM_BED_SPREAD,
                   help="Belt frequency spread across the bed for --machines, --chain and "
                        f"--paths (+/- fraction, default {SIM_BED_SPREAD})")
    p.add_argument("--pos-bw", type=float, default=MACHINE_POS_BW_HZ,
                   help="FOC position-loop bandwidth for --machines (Hz)")
    p.add_argument("--detail", action="store_true",
                   help="With --machines: print worst corner error and ring at every grid accel")
    p.add_argument("--printsim-dir", type=str, default=None,
                   help="PrintSim checkout (default: $PRINTSIM_DIR or ../printsim)")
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
    run_all = not (args.run_1d or args.run_2d or args.bus or args.faults or args.recommend
                   or args.damping or args.machines or args.stretch or args.feedforward
                   or args.chain or args.paths or args.kv_bench or args.shaped_corner_bench
                   or args.track5c_bench)
    rot_mm = float(args.pulley) * hw_specs["belt_pitch_mm"]
    sd, bq, ts = _load_kalico_modules()

    needs_c = (run_all or args.run_1d or args.run_2d or args.faults or args.damping
               or args.machines or args.stretch or args.feedforward or args.chain
               or args.paths)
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
            if args.damping:
                run_suite_damping(lib, sd, bq, ts, rot_mm, hw_specs=hw_specs)
            if (args.machines or args.stretch or args.feedforward or args.chain
                    or args.paths):
                wanted = ([parse_machine_arg(text) for text in args.machine]
                          or list(DEFAULT_MACHINES))
                machines = [
                    load_printsim_machine(label, spec, overrides, printsim_dir=args.printsim_dir)
                    for label, spec, overrides in wanted
                ]
            if args.machines:
                run_suite_machines(lib, sd, bq, ts, machines,
                                   corner_limit_um=args.corner_limit,
                                   freq_spread=args.freq_spread, speed=args.speed,
                                   pos_bw_hz=args.pos_bw, detail=args.detail)
            if args.stretch:
                run_suite_stretch(lib, sd, bq, ts, machines,
                                  corner_limit_um=args.corner_limit,
                                  ring_limit_um=args.ring_limit, speed=args.speed,
                                  pos_bw_hz=args.pos_bw)
            if args.feedforward:
                run_suite_feedforward(lib, sd, bq, ts, machines,
                                      corner_limit_um=args.corner_limit,
                                      ring_limit_um=args.ring_limit, speed=args.speed,
                                      pos_bw_hz=args.pos_bw)
            if args.chain:
                run_suite_chain(lib, sd, bq, ts, machines, bed_spread=args.freq_spread,
                                pos_bw_hz=args.pos_bw)
            if args.paths:
                run_suite_paths(machines, bed_spread=args.freq_spread, speed=args.speed,
                                second_share=args.second_mode,
                                second_ratio=args.second_mode_ratio)
    else:
        if args.bus:
            run_suite_bus_48v(hw_specs=hw_specs)
        if args.recommend:
            run_recommend_advisor(args, hw_specs=hw_specs)
        if args.kv_bench:
            run_suite_kv_bench(
                sd, freq=args.freq_y, speed=args.speed, bed_spread=args.freq_spread,
                second_share=args.second_mode if args.second_mode > 0.0 else 0.30,
                second_ratio=args.second_mode_ratio,
            )
        if args.shaped_corner_bench:
            run_suite_shaped_corner_bench(
                sd, speed=args.speed, bed_spread=args.freq_spread
            )
        if args.track5c_bench:
            run_suite_track5c_bench(
                sd, bed_spread=args.freq_spread
            )


if __name__ == "__main__":
    main()
