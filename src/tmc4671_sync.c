// TMC4671 Leader/Follower synchronization via SPI
//
// This file may be distributed under the terms of the GNU GPLv3 license.

#include <string.h> // memcpy
#include "autoconf.h" // CONFIG_MACH_STM32H7
#include "basecmd.h" // oid_alloc
#include "command.h" // DECL_COMMAND
#include "sched.h" // try_shutdown
#include "spicmds.h" // spidev_transfer
#include "board/misc.h" // timer_read_time
#include "byteorder.h" // be32_to_cpu

#ifdef CONFIG_MACH_STM32H7
#include "stm32/internal.h"
#include "generic/armcm_boot.h" // armcm_enable_irq
#endif

void configure_awd_hardware_engine(void);
void start_awd_hardware_engine(void);
void stop_awd_hardware_engine(void);

enum {
    TMC_SYNC_MODE_TORQUE_MIRROR = 0,
    TMC_SYNC_MODE_POSITION_EQUALIZER = 1,
    // Two independent motors, each under its own STEP/DIR position loop (a 2WD
    // CoreXY board): no mirroring and no equalizer, only the host-computed
    // feedforward table, one per motor.
    TMC_SYNC_MODE_FEEDFORWARD = 2,
};

// Host-computed feedforward table: a small ring of time-stamped offsets that
// the ISR interpolates at the middle of each tick (position_equalizer and
// feedforward modes).
#define TMC_SYNC_FF_QUEUE_SIZE 32 // power of two; one slot is kept free
#define TMC_SYNC_FF_QUEUE_MASK (TMC_SYNC_FF_QUEUE_SIZE - 1)
#define TMC_SYNC_FF_MAX_GAP_TICKS 64
#define TMC_SYNC_FF_LEARN_TICKS 4 // agreeing ticks needed to learn the table polarity
#define TMC_SYNC_FF_UNDERRUN_RAMP_TICKS 6 // ticks to ramp 0x67/0x65 smoothly to 0 on underrun
#define TMC_SYNC_FW_MAX_FLUX_LSB 1179 // ~1.5 A @ 1.272 mA/LSB safe hybrid-stepper FW cap
#define TMC_SYNC_RECOIL_MAX_W2_Q16 262144u   // (2*pi*0.25)^2 ~ 2.47 < 4.0
#define TMC_SYNC_RECOIL_MAX_DAMP_Q16 262144u // 2*1.0*(2*pi*0.25) ~ 3.14 < 4.0

struct tmc4671_ff_entry {
    uint32_t clock;  // MCU clock at which the offsets below are the planned values
    int32_t vel;     // PID_VELOCITY_OFFSET (0x67) value
    int16_t torque;  // PID_TORQUE_FLUX_OFFSET (0x65) torque word
};

// One feedforward table: its queue and what the ISR learned about its polarity.
// Each motor owns its own table, active flags, and last written offsets in
// feedforward mode (mode 2) and dual-table position_equalizer mode (mode 1).
struct tmc4671_ff_table {
    volatile uint8_t head;   // oldest queued entry (advanced by the ISR only)
    volatile uint8_t tail;   // next free slot (advanced by the queue command only)
    int8_t polarity;         // +1 / -1 once known, 0 while still learning
    uint8_t learn_ticks;     // consecutive ticks agreeing on a polarity while learning
    int8_t learn_sign;
    uint8_t mismatch_ticks;
    uint8_t fault;           // 1 = guard tripped: table ignored until reconfigured
    uint8_t underrun_ramp_rem; // remaining smooth ramp-down ticks after underrun (0 = idle)
    uint8_t vel_active;      // 0x67 written since it was last zeroed
    uint8_t torque_active;   // 0x65 written since it was last zeroed
    uint8_t has_prev_target;
    uint16_t valid_mode_ticks;
    uint32_t prev_target;
    int32_t last_vel;
    int16_t last_torque;
    int16_t last_flux;       // latest flux FF (<= 0) written to 0x65[15:0] (fills 2-byte pad)
    int32_t underrun_start_vel;
    int16_t underrun_start_torque;
    uint32_t applied;        // ticks on which a table value was applied
    uint32_t underruns;      // times the table ran dry while the offsets were non-zero
    uint32_t rejected;       // entries refused: queue full or clock not after the last one
    struct tmc4671_ff_entry q[TMC_SYNC_FF_QUEUE_SIZE];
};

struct tmc4671_sync_s {
    uint32_t rest_time;
    struct spidev_s *leader_spi;
    struct spidev_s *follower_spi;
    uint16_t valid_mode_ticks;
    uint32_t cycle_count;
    uint32_t overrun_count;
    uint32_t paused_count;
    uint32_t eq_frozen_count;
    uint32_t last_leader_value;
    uint32_t last_follower_value;
    uint32_t max_isr_cycles;   // peak ISR duration, timer ticks (1 tick = 1 CPU cycle on H7)
    uint32_t last_isr_cycles;  // most recent ISR duration, timer ticks
    uint8_t trajectory_decimation; // run trajectory loop every Nth fire (1 = every)
    uint8_t trajectory_counter;
    uint8_t sync_mode;         // 0 = torque_mirror, 1 = position_equalizer
    uint8_t paused;
    uint16_t pause_ticks_active;
    uint16_t max_pause_ticks;  // auto-resume safety timeout (~50 ms)
    // Position-equalizer state (sync_mode == 1)
    int32_t pos_offset;        // follower_actual0 - leader_target0 latched at sync start
    uint32_t prev_leader_target;
    int32_t prev_delta_target;
    uint8_t has_prev_leader_target;
    uint8_t has_prev_delta_target;
    int64_t tau_lpf_q16;       // pre-deadband 1st-order LPF state (Q16.16 torque LSB)
    int64_t trim_accum_q16;    // Q16.16 position trim accumulator (TMC4671 counts << 16)
    int32_t trim_counts;       // latest integer position trim delta_p written to follower
    uint32_t eq_gain_q16;      // Q16.16 counts per torque-LSB per TIM6 tick (0 = off)
    uint16_t eq_deadband;      // torque-LSB deadband around zero error
    uint16_t eq_lpf_alpha_q16; // Q0.16 pre-deadband LPF alpha (0 = bypass)
    int32_t max_trim;          // hard symmetric clamp on |delta_p| (TMC4671 counts)
    uint32_t eq_freeze_vel;    // freeze trim when |delta_tgt| > eq_freeze_vel (0 = off)
    uint32_t eq_freeze_accel;  // freeze trim when |ddelta_tgt| > eq_freeze_accel (0 = off)
    uint8_t eq_zoh_lead;       // 1 = half-tick ZOH extrapolation on, 0 = raw ZOH
    // Optional symmetric software feedforward into 0x67 (vel) & 0x65 (torque)
    // Disabled by default (gains = 0 -> zero extra SPI transfers).
    uint32_t ff_vel_gain_q16;        // Q16.16 vel_reg per count/tick (0 = off)
    uint32_t ff_accel_gain_q16;      // Q16.16 torque_LSB per count/tick^2 (0 = off)
    uint16_t ff_accel_lpf_alpha_q16; // Q0.16 1st-order LPF on accel (0 = bypass)
    int32_t ff_max_vel;              // symmetric clamp on |PID_VELOCITY_OFFSET|
    uint16_t ff_max_torque_lsb;      // symmetric clamp on |PID_TORQUE_OFFSET| (<= 2750)
    int64_t ff_accel_lpf_q16;        // Q16.16 filtered accel state
    int32_t last_vel_ff;             // latest velocity FF written to 0x67
    int16_t last_torque_ff;          // latest torque FF written to 0x65
    uint8_t ff_vel_active;           // 1 if 0x67 has been written since last zero
    uint8_t ff_torque_active;        // 1 if 0x65 has been written since last zero
    // Zero-SPI persistent torque-divergence E-stop guard (position_equalizer)
    uint16_t div_thresh_lsb;         // |tau_L - tau_F| threshold in LSB (0 = off)
    uint16_t div_max_ticks;          // consecutive ticks above threshold to trip (0 = off)
    uint16_t div_active_ticks;       // current consecutive divergence counter
    // Optional differential velocity slosh damper for torque_mirror mode (Q8.8)
    uint16_t slosh_gain_q8;
    // Optional host-computed feedforward table (off by default). When enabled it
    // replaces the in-ISR target differences as the source of 0x67 / 0x65; the
    // ff_max_vel / ff_max_torque_lsb clamps above still apply.
    uint8_t ff_table_enable;
    uint8_t ff_table_max_gap_ticks;  // longest span two entries may be interpolated over
    // Table values are signed along the planned direction of motion; the drive counts
    // in its own direction. The ISR compares the sign of the table velocity with the
    // sign of the measured target delta: it learns the polarity from that when asked
    // to (ff_table_polarity_cfg == 0), and drops the table when they keep disagreeing.
    uint8_t ff_table_polarity_cfg;   // 0 = learn, 1 = same sign, 2 = opposite sign
    uint8_t ff_table_guard_ticks;    // consecutive disagreeing ticks that trip the guard (0 = off)
    uint16_t ff_table_min_delta;     // |target delta| per tick below which the sign is not judged
    uint8_t dual_table_seen;         // 1 once motor 1 receives a table entry in position_equalizer
    // Optional zero-extra-SPI velocity-scheduled field weakening into 0x65[15:0]
    // (PID_FLUX_OFFSET, strictly <= 0). Disabled by default (fw_max_flux_lsb = 0).
    uint32_t fw_vel_knee;            // |target delta| counts/tick below which id_ff = 0
    uint32_t fw_slope_q16;           // Q16.16 flux LSB per (count/tick) above knee
    volatile uint16_t fw_max_flux_lsb; // clamp on -id_ff (<= TMC_SYNC_FW_MAX_FLUX_LSB)
    int16_t last_flux_ff;            // latest flux FF (<= 0) written to 0x65[15:0]
    // Optional zero-extra-SPI in-ISR 2-mass planned rotor recoil cancellation
    // (Stage 5A pin_rotor_ff for ff_source: internal). Disabled by default
    // (ff_recoil_gain_q16 = 0 -> zero ISR overhead, zero extra SPI).
    uint32_t ff_recoil_w2_q16;            // Q16.16 (2*pi*f_b / f_sync)^2 (<= 262144)
    uint32_t ff_recoil_damp_q16;          // Q16.16 2*zeta*(2*pi*f_b / f_sync) (<= 262144)
    volatile uint32_t ff_recoil_gain_q16; // Q16.16 torque_LSB per count/tick^2 (0 = off)
    int64_t ff_recoil_defl_q16;           // Q16.16 belt deflection state (counts << 16)
    int64_t ff_recoil_rate_q16;           // Q16.16 belt deflection rate (counts/tick << 16)
    // ft[0] is the leader's table; ft[1] is the follower's table (used in
    // feedforward mode and dual-table position_equalizer mode).
    struct tmc4671_ff_table ft[2];
};

// Global pointer for ISR access
static struct tmc4671_sync_s *sync_global = NULL;

// Forget what the ISR learned about the table polarity and clear the guard
static void
tmc4671_ff_table_reset_polarity(struct tmc4671_sync_s *sync)
{
    for (int m = 0; m < 2; m++) {
        struct tmc4671_ff_table *ft = &sync->ft[m];
        ft->polarity = sync->ff_table_polarity_cfg == 1 ? 1
                       : sync->ff_table_polarity_cfg == 2 ? -1 : 0;
        ft->learn_ticks = 0;
        ft->learn_sign = 0;
        ft->mismatch_ticks = 0;
        ft->fault = 0;
    }
}

// Empty both queues. Single-byte stores: the ISR runs to completion between
// them and always sees a consistent (possibly empty) queue.
static void
tmc4671_ff_table_flush_all(struct tmc4671_sync_s *sync)
{
    sync->ft[0].head = sync->ft[0].tail;
    sync->ft[1].head = sync->ft[1].tail;
}

// Start-of-run state of both tables: empty queues, counters and per-motor
// state zeroed, polarity as configured. Only with TIM6 stopped.
static void
tmc4671_ff_table_reset_all(struct tmc4671_sync_s *sync)
{
    for (int m = 0; m < 2; m++) {
        struct tmc4671_ff_table *ft = &sync->ft[m];
        ft->head = ft->tail = 0;
        ft->underrun_ramp_rem = 0;
        ft->vel_active = ft->torque_active = 0;
        ft->has_prev_target = 0;
        ft->valid_mode_ticks = 0;
        ft->prev_target = 0;
        ft->last_vel = 0;
        ft->last_torque = 0;
        ft->last_flux = 0;
        ft->underrun_start_vel = 0;
        ft->underrun_start_torque = 0;
        ft->applied = ft->underruns = ft->rejected = 0;
    }
    tmc4671_ff_table_reset_polarity(sync);
}

void command_config_tmc4671_sync(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_alloc(args[0], command_config_tmc4671_sync, sizeof(*sync));
    sync->leader_spi = spidev_oid_lookup(args[1]);
    sync->follower_spi = spidev_oid_lookup(args[2]);
    sync->trajectory_decimation = args[3] < 1 ? 1 : args[3];
    sync->sync_mode = args[4] == TMC_SYNC_MODE_FEEDFORWARD
        ? TMC_SYNC_MODE_FEEDFORWARD
        : args[4] ? TMC_SYNC_MODE_POSITION_EQUALIZER : TMC_SYNC_MODE_TORQUE_MIRROR;
    sync->eq_gain_q16 = args[5];
    sync->eq_deadband = args[6];
    int32_t max_trim = (int32_t)args[7];
    if (max_trim < 0)
        max_trim = 0;
    else if (max_trim > 16384)
        max_trim = 16384;
    sync->max_trim = max_trim;
    sync->slosh_gain_q8 = args[8];
    sync->trajectory_counter = 0;
    sync->valid_mode_ticks = 0;
    sync->pos_offset = 0;
    sync->prev_leader_target = 0;
    sync->prev_delta_target = 0;
    sync->has_prev_leader_target = 0;
    sync->has_prev_delta_target = 0;
    sync->tau_lpf_q16 = 0;
    sync->trim_accum_q16 = 0;
    sync->trim_counts = 0;
    sync->eq_lpf_alpha_q16 = 0;
    sync->eq_freeze_vel = 0;
    sync->eq_freeze_accel = 0;
    sync->eq_zoh_lead = 1;
    sync->eq_frozen_count = 0;
    sync->ff_vel_gain_q16 = 0;
    sync->ff_accel_gain_q16 = 0;
    sync->ff_accel_lpf_alpha_q16 = 0;
    sync->ff_max_vel = 200000;
    sync->ff_max_torque_lsb = 1179; // ~1500 mA @ 1.272 mA/LSB
    sync->ff_accel_lpf_q16 = 0;
    sync->last_vel_ff = 0;
    sync->last_torque_ff = 0;
    sync->ff_vel_active = 0;
    sync->ff_torque_active = 0;
    sync->div_thresh_lsb = 0;
    sync->div_max_ticks = 0;
    sync->div_active_ticks = 0;
    sync->last_follower_value = 0;
    sync->paused = 0;
    sync->paused_count = 0;
    sync->pause_ticks_active = 0;
    sync->max_pause_ticks = 50;
    sync->ff_table_enable = 0;
    sync->ff_table_max_gap_ticks = 16;
    sync->ff_table_polarity_cfg = 0;
    sync->ff_table_guard_ticks = 8;
    sync->ff_table_min_delta = 16;
    sync->dual_table_seen = 0;
    sync->fw_vel_knee = 0;
    sync->fw_slope_q16 = 0;
    sync->fw_max_flux_lsb = 0;
    sync->last_flux_ff = 0;
    sync->ff_recoil_w2_q16 = 0;
    sync->ff_recoil_damp_q16 = 0;
    sync->ff_recoil_gain_q16 = 0;
    sync->ff_recoil_defl_q16 = 0;
    sync->ff_recoil_rate_q16 = 0;
    tmc4671_ff_table_reset_all(sync);
    sync_global = sync;
}
DECL_COMMAND(command_config_tmc4671_sync,
             "config_tmc4671_sync oid=%c leader_spi_oid=%c follower_spi_oid=%c"
             " traj_decim=%c sync_mode=%c eq_gain_q16=%u eq_deadband=%hu"
             " max_trim=%i slosh_gain_q8=%hu");

void command_tmc4671_sync_config_eq(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    sync->eq_gain_q16 = args[1];
    sync->eq_deadband = args[2];
    int32_t max_trim = (int32_t)args[3];
    if (max_trim < 0)
        max_trim = 0;
    else if (max_trim > 16384)
        max_trim = 16384;
    sync->max_trim = max_trim;
    sync->eq_lpf_alpha_q16 = args[4];
    sync->eq_freeze_vel = args[5];
    sync->eq_freeze_accel = args[6];
    sync->eq_zoh_lead = args[7] ? 1 : 0;
    int64_t limit_q16 = ((int64_t)sync->max_trim) << 16;
    if (sync->trim_accum_q16 > limit_q16) {
        sync->trim_accum_q16 = limit_q16;
        sync->trim_counts = sync->max_trim;
    } else if (sync->trim_accum_q16 < -limit_q16) {
        sync->trim_accum_q16 = -limit_q16;
        sync->trim_counts = -sync->max_trim;
    }
}
DECL_COMMAND(command_tmc4671_sync_config_eq,
             "tmc4671_sync_config_eq oid=%c eq_gain_q16=%u eq_deadband=%hu"
             " max_trim=%i lpf_alpha_q16=%hu freeze_vel=%u freeze_accel=%u"
             " zoh_lead=%c");

void command_tmc4671_sync_config_ff(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    sync->ff_vel_gain_q16 = args[1];
    sync->ff_accel_gain_q16 = args[2];
    sync->ff_accel_lpf_alpha_q16 = args[3];
    int32_t max_vel = (int32_t)args[4];
    if (max_vel < 0)
        max_vel = 0;
    else if (max_vel > 1000000)
        max_vel = 1000000;
    sync->ff_max_vel = max_vel;
    uint16_t max_torque = (uint16_t)args[5];
    if (max_torque > 2750)
        max_torque = 2750; // Hard 3.5 A safety ceiling @ 1.272 mA/LSB
    sync->ff_max_torque_lsb = max_torque;
    if (sync->ff_accel_gain_q16 == 0)
        sync->ff_accel_lpf_q16 = 0;
    if (sync->ff_max_torque_lsb == 0) {
        sync->ff_recoil_defl_q16 = 0;
        sync->ff_recoil_rate_q16 = 0;
    }
    sync->div_active_ticks = 0;
}
DECL_COMMAND(command_tmc4671_sync_config_ff,
             "tmc4671_sync_config_ff oid=%c vel_gain_q16=%u accel_gain_q16=%u"
             " accel_lpf_alpha_q16=%hu max_vel=%i max_torque_lsb=%hu");

void command_tmc4671_sync_config_fw(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    uint16_t max_flux = (uint16_t)args[3];
    if (max_flux > TMC_SYNC_FW_MAX_FLUX_LSB)
        max_flux = TMC_SYNC_FW_MAX_FLUX_LSB;
    // Disable clamp first so an interleaved TIM6 tick can never pair a newly
    // written knee/slope with a higher prior max_flux_lsb.
    sync->fw_max_flux_lsb = 0;
    sync->fw_vel_knee = args[1];
    sync->fw_slope_q16 = args[2];
    sync->fw_max_flux_lsb = max_flux;
}
DECL_COMMAND(command_tmc4671_sync_config_fw,
             "tmc4671_sync_config_fw oid=%c vel_knee=%u slope_q16=%u max_flux_lsb=%hu");

void command_tmc4671_sync_config_recoil(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    uint32_t w2 = args[1];
    if (w2 > TMC_SYNC_RECOIL_MAX_W2_Q16)
        w2 = TMC_SYNC_RECOIL_MAX_W2_Q16;
    uint32_t damp = args[2];
    if (damp > TMC_SYNC_RECOIL_MAX_DAMP_Q16)
        damp = TMC_SYNC_RECOIL_MAX_DAMP_Q16;
    uint32_t gain = args[3];
    // Disable gain first so an interleaved TIM6 tick never pairs updated
    // oscillator coefficients with an active prior gain or stale states.
    sync->ff_recoil_gain_q16 = 0;
    sync->ff_recoil_w2_q16 = w2;
    sync->ff_recoil_damp_q16 = damp;
    sync->ff_recoil_defl_q16 = 0;
    sync->ff_recoil_rate_q16 = 0;
    sync->ff_recoil_gain_q16 = w2 > 0 ? gain : 0;
}
DECL_COMMAND(command_tmc4671_sync_config_recoil,
             "tmc4671_sync_config_recoil oid=%c w2_q16=%u damp_q16=%u gain_q16=%u");

void command_tmc4671_sync_config_guard(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    sync->div_thresh_lsb = (uint16_t)args[1];
    sync->div_max_ticks = (uint16_t)args[2];
    sync->div_active_ticks = 0;
}
DECL_COMMAND(command_tmc4671_sync_config_guard,
             "tmc4671_sync_config_guard oid=%c div_thresh_lsb=%hu div_ticks=%hu");

// Select the feedforward source: 0 = in-ISR target differences (default),
// 1 = host-computed table. Either way the queue is emptied; offsets that are
// live are zeroed by the ISR on its next tick (the table has nothing queued).
void command_tmc4671_sync_config_ff_table(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    uint8_t max_gap = (uint8_t)args[2];
    if (max_gap < 1)
        max_gap = 1;
    else if (max_gap > TMC_SYNC_FF_MAX_GAP_TICKS)
        max_gap = TMC_SYNC_FF_MAX_GAP_TICKS;
    sync->ff_table_max_gap_ticks = max_gap;
    // Turn the table off first: the ISR runs to completion between these stores and
    // must not play the table while its polarity settings are being replaced.
    sync->ff_table_enable = 0;
    tmc4671_ff_table_flush_all(sync);
    sync->dual_table_seen = 0;
    sync->ff_table_polarity_cfg = args[3] > 2 ? 0 : (uint8_t)args[3];
    sync->ff_table_guard_ticks = (uint8_t)args[4];
    sync->ff_table_min_delta = (uint16_t)args[5] < 1 ? 1 : (uint16_t)args[5];
    tmc4671_ff_table_reset_polarity(sync);
    sync->ff_accel_lpf_q16 = 0;
    sync->ff_table_enable = args[1] ? 1 : 0;
}
DECL_COMMAND(command_tmc4671_sync_config_ff_table,
             "tmc4671_sync_config_ff_table oid=%c enable=%c max_gap_ticks=%c"
             " polarity=%c guard_ticks=%c min_delta=%hu");

// Queue one table entry. Entries must arrive in increasing clock order; one that
// is not after the newest queued entry, or that finds the queue full, is dropped
// and counted (the feedforward is an optimisation: losing it must not stop a print).
// 'motor' selects the table: 0 for the leader (or symmetric pair in
// position_equalizer when motor 1 is unused), 1 for the follower in
// position_equalizer (asymmetric AWD span-weighted / per-motor cogging) and
// feedforward modes. Rejected in torque_mirror mode or for motor > 1.
void command_tmc4671_sync_queue_ff(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);
    uint8_t motor = args[1] ? 1 : 0;
    if (args[1] > 1
        || (motor && sync->sync_mode == TMC_SYNC_MODE_TORQUE_MIRROR)) {
        sync->ft[0].rejected++;
        return;
    }
    struct tmc4671_ff_table *ft = &sync->ft[motor];
    uint8_t head = ft->head, tail = ft->tail;
    uint8_t next = (tail + 1) & TMC_SYNC_FF_QUEUE_MASK;
    uint32_t clock = args[2];
    if (next == head) {
        ft->rejected++;
        return;
    }
    if (tail != head) {
        uint32_t newest = ft->q[(tail - 1) & TMC_SYNC_FF_QUEUE_MASK].clock;
        if ((int32_t)(clock - newest) <= 0) {
            ft->rejected++;
            return;
        }
    }
    struct tmc4671_ff_entry *e = &ft->q[tail];
    e->clock = clock;
    e->vel = (int32_t)args[3];
    e->torque = (int16_t)args[4];
    ft->tail = next; // publish only after the entry is complete
    if (motor && sync->sync_mode == TMC_SYNC_MODE_POSITION_EQUALIZER)
        sync->dual_table_seen = 1;
}
DECL_COMMAND(command_tmc4671_sync_queue_ff,
             "tmc4671_sync_queue_ff oid=%c motor=%c clock=%u vel=%i torque=%hi");

void command_tmc4671_sync_start(uint32_t *args) {
    struct tmc4671_sync_s *sync = oid_lookup(args[0], command_config_tmc4671_sync);

    // Stop any previously running TIM6 engine before modifying state so
    // restarts are atomic with respect to the ISR.
    stop_awd_hardware_engine();

    // Reset counters and accumulators for a clean start
    sync->cycle_count = 0;
    sync->overrun_count = 0;
    sync->paused_count = 0;
    sync->eq_frozen_count = 0;
    sync->valid_mode_ticks = 0;
    sync->last_leader_value = 0;
    sync->last_follower_value = 0;
    sync->max_isr_cycles = 0;
    sync->last_isr_cycles = 0;
    sync->trajectory_counter = 0;
    sync->prev_leader_target = 0;
    sync->prev_delta_target = 0;
    sync->has_prev_leader_target = 0;
    sync->has_prev_delta_target = 0;
    sync->tau_lpf_q16 = 0;
    sync->trim_accum_q16 = 0;
    sync->trim_counts = 0;
    sync->ff_accel_lpf_q16 = 0;
    sync->ff_recoil_defl_q16 = 0;
    sync->ff_recoil_rate_q16 = 0;
    sync->last_vel_ff = 0;
    sync->last_torque_ff = 0;
    sync->last_flux_ff = 0;
    sync->ff_vel_active = 0;
    sync->ff_torque_active = 0;
    sync->dual_table_seen = 0;
    sync->div_active_ticks = 0;
    sync->paused = 0;
    sync->pause_ticks_active = 0;
    tmc4671_ff_table_reset_all(sync);

    // args[1] (clock) is unused; the hardware engine is driven by TIM6, not by
    // Klipper's software scheduler. Kept in the protocol for backward
    // compatibility with existing host code.
    sync->rest_time = args[2];
    sync->pos_offset = (int32_t)args[3];

    uint32_t period_us = ((uint64_t)sync->rest_time * 1000000) / CONFIG_CLOCK_FREQ;
    if (period_us < 10) period_us = 10;
    if (period_us > 65535) period_us = 65535;
    uint32_t max_pause = 50000 / period_us; // 50 ms auto-resume safety guard
    if (max_pause < 5) max_pause = 5;
    if (max_pause > 5000) max_pause = 5000;
    sync->max_pause_ticks = (uint16_t)max_pause;

    sync_global = sync;
    configure_awd_hardware_engine();
    start_awd_hardware_engine();
}
DECL_COMMAND(command_tmc4671_sync_start,
             "tmc4671_sync_start oid=%c clock=%u rest_ticks=%u pos_offset=%i");

void command_tmc4671_sync_stop(uint32_t *args) {
    uint8_t oid = args[0];
    struct tmc4671_sync_s *sync = oid_lookup(oid, command_config_tmc4671_sync);
    // Stop the preemptive engine
    stop_awd_hardware_engine();
    sync->paused = 0;
    sync->pause_ticks_active = 0;
    sync->has_prev_leader_target = 0;
    sync->has_prev_delta_target = 0;
    sync->tau_lpf_q16 = 0;

    if (sync->sync_mode == TMC_SYNC_MODE_TORQUE_MIRROR) {
        // Disarm the follower: Write 0 to PID_TORQUE_FLUX_TARGET (0x64 | 0x80 = 0xE4)
        uint8_t zero_msg[5] = { 0xE4, 0x00, 0x00, 0x00, 0x00 };
        spidev_transfer(sync->follower_spi, 0, 5, zero_msg);
    } else if (sync->sync_mode == TMC_SYNC_MODE_FEEDFORWARD) {
        // Each motor keeps its own position loop; only its offsets are ours.
        for (int m = 0; m < 2; m++) {
            struct tmc4671_ff_table *ft = &sync->ft[m];
            struct spidev_s *spi = m ? sync->follower_spi : sync->leader_spi;
            if (ft->vel_active) {
                uint8_t zero_v[5] = { 0xE7, 0x00, 0x00, 0x00, 0x00 };
                spidev_transfer(spi, 0, 5, zero_v);
            }
            if (ft->torque_active || sync->fw_max_flux_lsb > 0) {
                uint8_t zero_t[5] = { 0xE5, 0x00, 0x00, 0x00, 0x00 };
                spidev_transfer(spi, 0, 5, zero_t);
            }
            ft->vel_active = ft->torque_active = 0;
            ft->last_vel = 0;
            ft->last_torque = 0;
            ft->last_flux = 0;
            ft->has_prev_target = 0;
            ft->valid_mode_ticks = 0;
        }
    } else {
        // Position-equalizer keeps the follower safely in position hold;
        // clear trim accumulator so restart begins neutral.
        sync->trim_accum_q16 = 0;
        sync->trim_counts = 0;
    }
    // Always clear any software feedforward / field-weakening offsets on both motors at stop.
    if (sync->sync_mode != TMC_SYNC_MODE_FEEDFORWARD) {
        if (sync->ff_vel_active || sync->ff_vel_gain_q16 > 0
            || sync->ft[0].vel_active || sync->ft[1].vel_active) {
            uint8_t zero_v_l[5] = { 0xE7, 0x00, 0x00, 0x00, 0x00 };
            uint8_t zero_v_f[5] = { 0xE7, 0x00, 0x00, 0x00, 0x00 };
            spidev_transfer(sync->leader_spi, 0, 5, zero_v_l);
            spidev_transfer(sync->follower_spi, 0, 5, zero_v_f);
            sync->last_vel_ff = 0;
            sync->ff_vel_active = 0;
        }
        if (sync->ff_torque_active || sync->ff_accel_gain_q16 > 0
            || sync->ff_recoil_gain_q16 > 0
            || sync->fw_max_flux_lsb > 0
            || sync->ft[0].torque_active || sync->ft[1].torque_active) {
            uint8_t zero_t_l[5] = { 0xE5, 0x00, 0x00, 0x00, 0x00 };
            uint8_t zero_t_f[5] = { 0xE5, 0x00, 0x00, 0x00, 0x00 };
            spidev_transfer(sync->leader_spi, 0, 5, zero_t_l);
            spidev_transfer(sync->follower_spi, 0, 5, zero_t_f);
            sync->last_torque_ff = 0;
            sync->last_flux_ff = 0;
            sync->ff_torque_active = 0;
        }
        for (int m = 0; m < 2; m++) {
            sync->ft[m].vel_active = 0;
            sync->ft[m].torque_active = 0;
            sync->ft[m].last_vel = 0;
            sync->ft[m].last_torque = 0;
            sync->ft[m].last_flux = 0;
        }
    }
    sync->ff_accel_lpf_q16 = 0;
    sync->ff_recoil_defl_q16 = 0;
    sync->ff_recoil_rate_q16 = 0;
    sync->div_active_ticks = 0;
    sync->dual_table_seen = 0;
    sync->ft[0].underrun_ramp_rem = 0;
    sync->ft[1].underrun_ramp_rem = 0;
    tmc4671_ff_table_flush_all(sync);
}
DECL_COMMAND(command_tmc4671_sync_stop, "tmc4671_sync_stop oid=%c");

void command_tmc4671_sync_pause(uint32_t *args) {
    uint8_t oid = args[0];
    struct tmc4671_sync_s *sync = oid_lookup(oid, command_config_tmc4671_sync);
    sync->pause_ticks_active = 0;
    sync->paused = 1;
}
DECL_COMMAND(command_tmc4671_sync_pause, "tmc4671_sync_pause oid=%c");

void command_tmc4671_sync_resume(uint32_t *args) {
    uint8_t oid = args[0];
    struct tmc4671_sync_s *sync = oid_lookup(oid, command_config_tmc4671_sync);
    sync->paused = 0;
    sync->pause_ticks_active = 0;
}
DECL_COMMAND(command_tmc4671_sync_resume, "tmc4671_sync_resume oid=%c");

extern volatile uint8_t kalico_spi_active;

static inline __attribute__((unused)) int32_t
tmc4671_equalizer_step(struct tmc4671_sync_s *sync, int16_t tau_leader,
                       int16_t tau_follower, uint8_t active)
{
    int32_t tau_raw = (int32_t)tau_leader - (int32_t)tau_follower;
    int32_t tau_err = tau_raw;
    if (sync->eq_lpf_alpha_q16 > 0) {
        int64_t target_q16 = ((int64_t)tau_raw) << 16;
        sync->tau_lpf_q16 += ((target_q16 - sync->tau_lpf_q16)
                              * (int64_t)sync->eq_lpf_alpha_q16) >> 16;
        tau_err = (int32_t)(sync->tau_lpf_q16 >> 16);
    }

    if (!active || sync->eq_gain_q16 == 0 || sync->max_trim <= 0)
        return sync->trim_counts;

    int32_t db = (int32_t)sync->eq_deadband;
    if (tau_err > db)
        tau_err -= db;
    else if (tau_err < -db)
        tau_err += db;
    else
        tau_err = 0;

    if (tau_err != 0) {
        int64_t limit_q16 = ((int64_t)sync->max_trim) << 16;
        int64_t acc = sync->trim_accum_q16
                      + (int64_t)tau_err * (int64_t)sync->eq_gain_q16;
        if (acc > limit_q16)
            acc = limit_q16;
        else if (acc < -limit_q16)
            acc = -limit_q16;
        sync->trim_accum_q16 = acc;
        sync->trim_counts = (int32_t)(acc >> 16);
    }
    return sync->trim_counts;
}

// Zero-extra-SPI in-ISR 2-mass planned rotor recoil oscillator (Stage 5A
// pin_rotor_ff for ff_source: internal). Integrates the planned belt
// deflection driven by the leader position target's 2nd difference (no extra
// SPI reads, zero idle quantization noise) and returns signed torque FF LSB.
static inline __attribute__((unused)) int64_t
tmc4671_ff_recoil_step(struct tmc4671_sync_s *sync, int64_t accel_counts)
{
    uint32_t gain = sync->ff_recoil_gain_q16;
    uint32_t w2_u = sync->ff_recoil_w2_q16;
    if (gain == 0 || w2_u == 0)
        return 0;
    int64_t a_drv = accel_counts;
    if (a_drv > 65536)
        a_drv = 65536;
    else if (a_drv < -65536)
        a_drv = -65536;
    int64_t a_drv_q16 = a_drv * 65536;
    int64_t defl = sync->ff_recoil_defl_q16;
    int64_t rate = sync->ff_recoil_rate_q16;
    int64_t w2 = (int64_t)w2_u;
    int64_t damp = (int64_t)sync->ff_recoil_damp_q16;
    // 4 symplectic Euler substeps per tick (h = 1/4 tick)
    for (int s = 0; s < 4; s++) {
        int64_t a_load_q16 = ((w2 * defl) >> 16) + ((damp * rate) >> 16);
        int64_t rdot_q16 = a_drv_q16 - a_load_q16;
        rate += rdot_q16 >> 2;
        defl += rate >> 2;
    }
    const int64_t state_lim = ((int64_t)16384) * 65536;
    if (defl > state_lim)
        defl = state_lim;
    else if (defl < -state_lim)
        defl = -state_lim;
    if (rate > state_lim)
        rate = state_lim;
    else if (rate < -state_lim)
        rate = -state_lim;
    sync->ff_recoil_defl_q16 = defl;
    sync->ff_recoil_rate_q16 = rate;
    int64_t a_load_q16 = ((w2 * defl) >> 16) + ((damp * rate) >> 16);
    const int64_t a_lim = ((int64_t)65536) * 65536;
    if (a_load_q16 > a_lim)
        a_load_q16 = a_lim;
    else if (a_load_q16 < -a_lim)
        a_load_q16 = -a_lim;
    // Overflow-safe Q16.16 * Q16.16 >> 32 for any uint32 gain
    int64_t a_hi = a_load_q16 >> 16;
    int64_t a_lo = a_load_q16 - (a_hi * 65536);
    int64_t g64 = (int64_t)gain;
    return ((a_hi * g64) >> 16) + ((a_lo * g64) >> 32);
}

static inline __attribute__((unused)) void
tmc4671_ff_step(struct tmc4671_sync_s *sync, int32_t delta_tgt, uint8_t has_vel,
                int64_t accel_counts, uint8_t has_accel,
                int32_t *vel_out, int16_t *torque_out)
{
    int32_t v_ff = 0;
    if (has_vel && sync->ff_vel_gain_q16 > 0 && sync->ff_max_vel > 0) {
        int64_t v64 = ((int64_t)delta_tgt * (int64_t)sync->ff_vel_gain_q16) >> 16;
        if (v64 > sync->ff_max_vel)
            v64 = sync->ff_max_vel;
        else if (v64 < -sync->ff_max_vel)
            v64 = -sync->ff_max_vel;
        v_ff = (int32_t)v64;
    }

    int16_t t_ff = 0;
    uint8_t has_rot_ff = has_accel && sync->ff_accel_gain_q16 > 0;
    uint8_t has_recoil_ff = has_accel && sync->ff_recoil_gain_q16 > 0
                            && sync->ff_recoil_w2_q16 > 0;
    if ((has_rot_ff || has_recoil_ff) && sync->ff_max_torque_lsb > 0) {
        int64_t t64 = 0;
        if (has_rot_ff) {
            int64_t a_q16 = accel_counts * 65536;
            int64_t a_filt_q16;
            if (sync->ff_accel_lpf_alpha_q16 > 0) {
                sync->ff_accel_lpf_q16 += ((a_q16 - sync->ff_accel_lpf_q16)
                                           * (int64_t)sync->ff_accel_lpf_alpha_q16) >> 16;
                a_filt_q16 = sync->ff_accel_lpf_q16;
            } else {
                sync->ff_accel_lpf_q16 = a_q16;
                a_filt_q16 = a_q16;
            }
            t64 += (a_filt_q16 * (int64_t)sync->ff_accel_gain_q16) >> 32;
        } else {
            sync->ff_accel_lpf_q16 = 0;
        }
        if (has_recoil_ff) {
            t64 += tmc4671_ff_recoil_step(sync, accel_counts);
        } else {
            sync->ff_recoil_defl_q16 = 0;
            sync->ff_recoil_rate_q16 = 0;
        }
        int64_t t_lim = (int64_t)sync->ff_max_torque_lsb;
        if (t64 > t_lim)
            t64 = t_lim;
        else if (t64 < -t_lim)
            t64 = -t_lim;
        t_ff = (int16_t)t64;
    } else {
        sync->ff_accel_lpf_q16 = 0;
        sync->ff_recoil_defl_q16 = 0;
        sync->ff_recoil_rate_q16 = 0;
    }

    *vel_out = v_ff;
    *torque_out = t_ff;
}

// Host-computed feedforward table: offsets for the time t_eval, linearly
// interpolated between the two queued entries around it. Returns 1 and fills the
// outputs (already clamped) on a hit, 0 when the table has nothing for t_eval:
// empty, not started yet, or a gap longer than ff_table_max_gap_ticks.
static inline __attribute__((unused)) uint8_t
tmc4671_ff_table_step(struct tmc4671_sync_s *sync, struct tmc4671_ff_table *ft,
                      uint32_t t_eval, int32_t *vel_out, int16_t *torque_out)
{
    uint8_t head = ft->head, tail = ft->tail;
    // Drop entries that are behind t_eval, keeping the newest one at or before it
    while (((tail - head) & TMC_SYNC_FF_QUEUE_MASK) >= 2) {
        uint8_t next = (head + 1) & TMC_SYNC_FF_QUEUE_MASK;
        if ((int32_t)(t_eval - ft->q[next].clock) < 0)
            break;
        head = next;
    }
    uint8_t count = (tail - head) & TMC_SYNC_FF_QUEUE_MASK;
    uint32_t max_gap = (uint32_t)sync->ff_table_max_gap_ticks * sync->rest_time;
    int64_t v = 0, t = 0;
    uint8_t hit = 0;
    if (count) {
        const struct tmc4671_ff_entry *e0 = &ft->q[head];
        int32_t off = (int32_t)(t_eval - e0->clock);
        if (off >= 0) {
            if (count >= 2) {
                const struct tmc4671_ff_entry *e1 =
                    &ft->q[(head + 1) & TMC_SYNC_FF_QUEUE_MASK];
                uint32_t span = e1->clock - e0->clock;
                if (span <= max_gap) {
                    // off < span here (e1 is still ahead of t_eval): Q16 fraction, one division.
                    // Round to nearest: a floor would bias the offsets by half an LSB, and
                    // half a velocity LSB is a few microns of standing position error.
                    int64_t frac_q16 = (int64_t)((((uint64_t)(uint32_t)off) << 16) / span);
                    v = (int64_t)e0->vel
                        + ((((int64_t)e1->vel - (int64_t)e0->vel) * frac_q16 + 32768) >> 16);
                    t = (int64_t)e0->torque
                        + ((((int64_t)e1->torque - (int64_t)e0->torque) * frac_q16 + 32768)
                           >> 16);
                    hit = 1;
                }
            }
            if (!hit) {
                if ((uint32_t)off <= sync->rest_time) {
                    // Last entry of a stream: good for one tick after its clock
                    v = e0->vel;
                    t = e0->torque;
                    hit = 1;
                } else if (count == 1 && (uint32_t)off > max_gap) {
                    // A lone stale entry: drop it long before the 32-bit clock wraps
                    head = tail;
                }
            }
        }
    }
    ft->head = head;
    if (!hit)
        return 0;
    if (v > sync->ff_max_vel)
        v = sync->ff_max_vel;
    else if (v < -sync->ff_max_vel)
        v = -sync->ff_max_vel;
    int64_t t_lim = (int64_t)sync->ff_max_torque_lsb;
    if (t > t_lim)
        t = t_lim;
    else if (t < -t_lim)
        t = -t_lim;
    *vel_out = (int32_t)v;
    *torque_out = (int16_t)t;
    return 1;
}

// Judge the sign of a table velocity against the measured target delta of this
// tick. Returns the polarity to apply (+1 / -1), or 0 when the table must not be
// played: polarity still being learned, or the guard has tripped.
static inline __attribute__((unused)) int8_t
tmc4671_ff_table_polarity_step(struct tmc4671_sync_s *sync, struct tmc4671_ff_table *ft,
                               int32_t table_vel, int32_t delta_tgt, uint8_t has_delta)
{
    if (ft->fault)
        return 0;
    uint32_t abs_delta = delta_tgt < 0 ? (uint32_t)(-(int64_t)delta_tgt)
                                       : (uint32_t)delta_tgt;
    if (has_delta && table_vel != 0 && abs_delta >= sync->ff_table_min_delta) {
        int8_t seen = ((delta_tgt > 0) == (table_vel > 0)) ? 1 : -1;
        if (!ft->polarity) {
            if (seen == ft->learn_sign) {
                if (++ft->learn_ticks >= TMC_SYNC_FF_LEARN_TICKS)
                    ft->polarity = seen;
            } else {
                ft->learn_sign = seen;
                ft->learn_ticks = 1;
            }
        } else if (seen != ft->polarity) {
            if (sync->ff_table_guard_ticks > 0
                && ++ft->mismatch_ticks >= sync->ff_table_guard_ticks) {
                ft->fault = 1;
                return 0;
            }
        } else {
            ft->mismatch_ticks = 0;
        }
    }
    return ft->polarity;
}

// Smoothly ramp active feedforward offsets down to zero over
// TMC_SYNC_FF_UNDERRUN_RAMP_TICKS ticks on a buffer underrun, instead of
// snapping 0x65 torque / 0x67 velocity FF to zero in a single tick.
// Returns 1 while the ramp is still above zero, or 0 once both outputs reach 0.
static inline __attribute__((unused)) uint8_t
tmc4671_ff_underrun_ramp_step(const struct tmc4671_sync_s *sync,
                              struct tmc4671_ff_table *ft,
                              int32_t cur_vel, int16_t cur_torque,
                              int32_t *vel_out, int16_t *torque_out)
{
    if (cur_vel == 0 && cur_torque == 0) {
        ft->underrun_ramp_rem = 0;
        *vel_out = 0;
        *torque_out = 0;
        return 0;
    }
    if (ft->underrun_ramp_rem == 0) {
        ft->underruns++;
        ft->underrun_start_vel = cur_vel;
        ft->underrun_start_torque = cur_torque;
        ft->underrun_ramp_rem = TMC_SYNC_FF_UNDERRUN_RAMP_TICKS;
    }
    ft->underrun_ramp_rem--;
    int64_t v = 0;
    int64_t t = 0;
    if (ft->underrun_ramp_rem > 0) {
        v = ((int64_t)ft->underrun_start_vel * (int64_t)ft->underrun_ramp_rem)
            / TMC_SYNC_FF_UNDERRUN_RAMP_TICKS;
        t = ((int64_t)ft->underrun_start_torque * (int64_t)ft->underrun_ramp_rem)
            / TMC_SYNC_FF_UNDERRUN_RAMP_TICKS;
        if (v > sync->ff_max_vel)
            v = sync->ff_max_vel;
        else if (v < -sync->ff_max_vel)
            v = -sync->ff_max_vel;
        int64_t t_lim = (int64_t)sync->ff_max_torque_lsb;
        if (t > t_lim)
            t = t_lim;
        else if (t < -t_lim)
            t = -t_lim;
    }
    *vel_out = (int32_t)v;
    *torque_out = (int16_t)t;
    if (v == 0 && t == 0) {
        ft->underrun_ramp_rem = 0;
        return 0;
    }
    return 1;
}

static inline __attribute__((unused)) void
tmc4671_write_reg_both(struct tmc4671_sync_s *sync, uint8_t write_addr, uint32_t val)
{
    uint32_t be_val = cpu_to_be32(val);
    uint8_t msg_l[5] = { write_addr, 0, 0, 0, 0 };
    uint8_t msg_f[5] = { write_addr, 0, 0, 0, 0 };
    memcpy(&msg_l[1], &be_val, 4);
    memcpy(&msg_f[1], &be_val, 4);
    spidev_transfer(sync->leader_spi, 0, 5, msg_l);
    spidev_transfer(sync->follower_spi, 0, 5, msg_f);
}

static inline __attribute__((unused)) uint32_t
tmc4671_apply_slosh_damping(uint32_t target_tf, int32_t v_leader,
                            int32_t v_follower, uint16_t slosh_gain_q8)
{
    int16_t tau = (int16_t)(target_tf >> 16);
    uint16_t flux = (uint16_t)(target_tf & 0xFFFF);
    int64_t dv = (int64_t)v_leader - (int64_t)v_follower;
    int64_t adj = (dv * (int64_t)slosh_gain_q8) >> 8;
    int64_t tau_out = (int64_t)tau + adj;
    if (tau_out > 32767)
        tau_out = 32767;
    else if (tau_out < -32767)
        tau_out = -32767;
    return (((uint32_t)(uint16_t)(int16_t)tau_out) << 16) | (uint32_t)flux;
}

static inline __attribute__((unused)) int16_t
tmc4671_fw_flux_step(const struct tmc4671_sync_s *sync, uint32_t abs_delta,
                     uint8_t has_vel, int16_t prev_flux)
{
    uint16_t max_flux = sync->fw_max_flux_lsb;
    if (max_flux == 0 || sync->fw_slope_q16 == 0)
        return 0;
    if (!has_vel) {
        // Hold previous flux across a 1-tick SPI overrun/pause gap (clamped to
        // current max_flux and <= 0) instead of glitching 0x65[15:0] to 0.
        int16_t min_flux = (int16_t)(-(int32_t)max_flux);
        if (prev_flux > 0)
            return 0;
        return prev_flux < min_flux ? min_flux : prev_flux;
    }
    if (abs_delta <= sync->fw_vel_knee)
        return 0;
    uint64_t excess = (uint64_t)(abs_delta - sync->fw_vel_knee);
    uint64_t mag = (excess * (uint64_t)sync->fw_slope_q16 + 32768u) >> 16;
    if (mag > (uint64_t)max_flux)
        mag = (uint64_t)max_flux;
    return (int16_t)(-(int32_t)mag);
}

static inline __attribute__((unused)) uint32_t
tmc4671_pack_tf_offset(int16_t torque_lsb, int16_t flux_lsb)
{
    return (((uint32_t)(uint16_t)torque_lsb) << 16)
           | (uint32_t)(uint16_t)flux_lsb;
}

static inline __attribute__((unused)) void
tmc4671_write_reg(struct spidev_s *spi, uint8_t write_addr, uint32_t val)
{
    uint32_t be_val = cpu_to_be32(val);
    uint8_t msg[5] = { write_addr, 0, 0, 0, 0 };
    memcpy(&msg[1], &be_val, 4);
    spidev_transfer(spi, 0, 5, msg);
}

// Position-equalizer dual-table playback for one motor (motor 0 = leader,
// motor 1 = follower). Plays ft[motor] to its own SPI device with independent
// underrun ramp-down, polarity guard, and packed 0x65 field-weakening flux.
static inline __attribute__((unused)) void
tmc4671_eq_table_motor_step(struct tmc4671_sync_s *sync, uint8_t motor,
                            uint32_t t_eval, int32_t cur_delta_tgt,
                            uint8_t cur_has_vel, int16_t id_ff)
{
    struct spidev_s *spi = motor ? sync->follower_spi : sync->leader_spi;
    struct tmc4671_ff_table *ft = &sync->ft[motor];
    int32_t v_ff = 0;
    int16_t t_ff = 0;
    int8_t pol = 0;
    uint8_t hit = tmc4671_ff_table_step(sync, ft, t_eval, &v_ff, &t_ff);
    if (hit)
        pol = tmc4671_ff_table_polarity_step(sync, ft, v_ff, cur_delta_tgt,
                                             cur_has_vel);
    if (hit && pol) {
        ft->underrun_ramp_rem = 0;
        if (pol < 0) {
            v_ff = -v_ff;
            t_ff = (int16_t)-t_ff;
        }
        ft->applied++;
        if (!ft->vel_active || v_ff != ft->last_vel) {
            tmc4671_write_reg(spi, 0xE7, (uint32_t)v_ff);
            ft->last_vel = v_ff;
            ft->vel_active = 1;
        }
        if (!ft->torque_active || t_ff != ft->last_torque
            || id_ff != ft->last_flux) {
            tmc4671_write_reg(spi, 0xE5, tmc4671_pack_tf_offset(t_ff, id_ff));
            ft->last_torque = t_ff;
            ft->last_flux = id_ff;
            ft->torque_active = 1;
        }
    } else if (ft->vel_active || ft->torque_active || id_ff != ft->last_flux) {
        if (!hit && !ft->fault) {
            int32_t v_next = 0;
            int16_t t_next = 0;
            uint8_t ramping = tmc4671_ff_underrun_ramp_step(
                sync, ft, ft->last_vel, ft->last_torque, &v_next, &t_next);
            if (ft->vel_active && v_next != ft->last_vel) {
                tmc4671_write_reg(spi, 0xE7, (uint32_t)v_next);
                ft->last_vel = v_next;
            }
            if ((ft->torque_active && t_next != ft->last_torque)
                || id_ff != ft->last_flux) {
                tmc4671_write_reg(spi, 0xE5,
                                  tmc4671_pack_tf_offset(t_next, id_ff));
                ft->last_torque = t_next;
                ft->last_flux = id_ff;
                if (t_next != 0 || id_ff != 0)
                    ft->torque_active = 1;
            }
            if (!ramping) {
                ft->last_vel = 0;
                ft->last_torque = 0;
                ft->vel_active = 0;
                if (id_ff == 0)
                    ft->torque_active = 0;
            }
        } else {
            // Polarity guard tripped or polarity unset: zero table FF immediately;
            // hardware-derived field weakening still tracks 0x68 speed cleanly.
            ft->underrun_ramp_rem = 0;
            if (ft->vel_active && ft->last_vel != 0)
                tmc4671_write_reg(spi, 0xE7, 0);
            if ((ft->torque_active && ft->last_torque != 0)
                || id_ff != ft->last_flux)
                tmc4671_write_reg(spi, 0xE5, tmc4671_pack_tf_offset(0, id_ff));
            ft->last_vel = 0;
            ft->last_torque = 0;
            ft->last_flux = id_ff;
            ft->vel_active = 0;
            ft->torque_active = id_ff != 0 ? 1 : 0;
        }
    }
}

// Feedforward mode: one tick of one motor. The motor is under its own STEP/DIR
// position loop; this only plays its feedforward table into 0x67 / 0x65, behind
// the same mode-second gate as the other modes, and checks its following error.
static inline __attribute__((unused)) void
tmc4671_ff_motor_tick(struct tmc4671_sync_s *sync, uint8_t motor,
                      uint32_t isr_start_t, uint8_t check_error)
{
    struct spidev_s *spi = motor ? sync->follower_spi : sync->leader_spi;
    struct tmc4671_ff_table *ft = &sync->ft[motor];

    // Target first, mode second: the target is acted on only if the drive was
    // in position mode when it was captured.
    uint8_t tgt_msg[5] = { 0x68, 0, 0, 0, 0 }; // PID_POSITION_TARGET
    spidev_transfer_tmc4671_read(spi, tgt_msg);
    uint32_t tgt_raw;
    memcpy(&tgt_raw, &tgt_msg[1], 4);
    uint32_t target = be32_to_cpu(tgt_raw);

    uint8_t mode_msg[5] = { 0x63, 0, 0, 0, 0 }; // MODE_RAMP_MODE_MOTION
    spidev_transfer_tmc4671_read(spi, mode_msg);
    uint32_t mode_val;
    memcpy(&mode_val, &mode_msg[1], 4);
    uint8_t mode = be32_to_cpu(mode_val) & 0xFF;

    if (mode == 3) {
        if (ft->valid_mode_ticks < 255)
            ft->valid_mode_ticks++;
    } else {
        ft->valid_mode_ticks = 0;
    }

    int32_t v_ff = 0;
    int16_t t_ff = 0;
    int16_t id_ff = 0;
    int8_t pol = 0;
    uint8_t hit = 0;
    if (ft->valid_mode_ticks >= 2) {
        int32_t delta = 0;
        uint8_t has_delta = ft->has_prev_target;
        if (has_delta)
            delta = (int32_t)(target - ft->prev_target);
        ft->prev_target = target;
        ft->has_prev_target = 1;
        uint32_t abs_delta = delta < 0 ? (uint32_t)(-(int64_t)delta)
                                       : (uint32_t)delta;
        id_ff = tmc4671_fw_flux_step(sync, abs_delta, has_delta, ft->last_flux);
        if (sync->ff_table_enable)
            hit = tmc4671_ff_table_step(sync, ft, isr_start_t + sync->rest_time / 2,
                                        &v_ff, &t_ff);
        if (hit)
            pol = tmc4671_ff_table_polarity_step(sync, ft, v_ff, delta, has_delta);
    } else {
        // Not in position mode: nothing queued for this drive is kept
        ft->has_prev_target = 0;
        ft->head = ft->tail;
    }

    if (hit && pol) {
        ft->underrun_ramp_rem = 0;
        if (pol < 0) {
            v_ff = -v_ff;
            t_ff = (int16_t)-t_ff;
        }
        ft->applied++;
        if (!ft->vel_active || v_ff != ft->last_vel) {
            tmc4671_write_reg(spi, 0xE7, (uint32_t)v_ff);
            ft->last_vel = v_ff;
            ft->vel_active = 1;
        }
        if (!ft->torque_active || t_ff != ft->last_torque
            || id_ff != ft->last_flux) {
            tmc4671_write_reg(spi, 0xE5, tmc4671_pack_tf_offset(t_ff, id_ff));
            ft->last_torque = t_ff;
            ft->last_flux = id_ff;
            ft->torque_active = 1;
        }
    } else if (ft->vel_active || ft->torque_active || id_ff != ft->last_flux) {
        if (!hit && ft->valid_mode_ticks >= 2 && sync->ff_table_enable && !ft->fault) {
            // Buffer underrun while active in position mode: smoothly ramp
            // 0x67 / 0x65 torque down to 0 so belt torque does not snap in 1 tick;
            // hardware-derived field weakening still tracks 0x68 speed cleanly.
            int32_t v_next = 0;
            int16_t t_next = 0;
            uint8_t ramping = tmc4671_ff_underrun_ramp_step(
                sync, ft, ft->last_vel, ft->last_torque, &v_next, &t_next);
            if (ft->vel_active && v_next != ft->last_vel) {
                tmc4671_write_reg(spi, 0xE7, (uint32_t)v_next);
                ft->last_vel = v_next;
            }
            if ((ft->torque_active && t_next != ft->last_torque)
                || id_ff != ft->last_flux) {
                tmc4671_write_reg(spi, 0xE5,
                                  tmc4671_pack_tf_offset(t_next, id_ff));
                ft->last_torque = t_next;
                ft->last_flux = id_ff;
                if (t_next != 0 || id_ff != 0)
                    ft->torque_active = 1;
            }
            if (!ramping) {
                ft->last_vel = 0;
                ft->last_torque = 0;
                ft->vel_active = 0;
                if (id_ff == 0)
                    ft->torque_active = 0;
            }
        } else {
            // Mode gate closed, table off or polarity guard tripped: zero table FF immediately
            ft->underrun_ramp_rem = 0;
            if (ft->vel_active && ft->last_vel != 0)
                tmc4671_write_reg(spi, 0xE7, 0);
            int16_t flux_out = ft->valid_mode_ticks >= 2 ? id_ff : 0;
            if ((ft->torque_active && ft->last_torque != 0)
                || flux_out != ft->last_flux)
                tmc4671_write_reg(spi, 0xE5, tmc4671_pack_tf_offset(0, flux_out));
            ft->last_vel = 0;
            ft->last_torque = 0;
            ft->last_flux = flux_out;
            ft->vel_active = 0;
            ft->torque_active = flux_out != 0 ? 1 : 0;
        }
    }

    // Decimated following-error check, as in the other modes
    if (check_error && ft->valid_mode_ticks >= 2) {
        uint8_t act_msg[5] = { 0x6B, 0, 0, 0, 0 }; // PID_POSITION_ACTUAL
        spidev_transfer_tmc4671_read(spi, act_msg);
        uint32_t act_val;
        memcpy(&act_val, &act_msg[1], 4);
        int32_t err = (int32_t)(target - be32_to_cpu(act_val));
        if (err > 16384 || err < -16384)
            try_shutdown("AWD Following Error E-Stop Triggered");
    }
}

void TIM6_DAC_IRQHandler(void) {
#ifdef CONFIG_MACH_STM32H7
    if (TIM6->SR & TIM_SR_UIF) {
        TIM6->SR = ~TIM_SR_UIF; // Clear interrupt

        // Drop frame if Klipper or the Python host has paused the engine
        if (!sync_global)
            return;
        if (sync_global->paused) {
            sync_global->paused_count++;
            sync_global->has_prev_leader_target = 0;
            sync_global->has_prev_delta_target = 0;
            sync_global->ft[0].has_prev_target = 0;
            sync_global->ft[1].has_prev_target = 0;
            sync_global->ff_accel_lpf_q16 = 0;
            sync_global->ff_recoil_defl_q16 = 0;
            sync_global->ff_recoil_rate_q16 = 0;
            sync_global->div_active_ticks = 0;
            if (sync_global->max_pause_ticks > 0
                && ++sync_global->pause_ticks_active >= sync_global->max_pause_ticks) {
                sync_global->paused = 0;
                sync_global->pause_ticks_active = 0;
            }
            return;
        }

        // If Klipper is actively transmitting on SPI2, we must drop the frame
        // to prevent bus collision. We track this as an overrun.
        if (kalico_spi_active) {
            sync_global->overrun_count++;
            sync_global->has_prev_leader_target = 0;
            sync_global->has_prev_delta_target = 0;
            sync_global->ft[0].has_prev_target = 0;
            sync_global->ft[1].has_prev_target = 0;
            sync_global->ff_accel_lpf_q16 = 0;
            sync_global->ff_recoil_defl_q16 = 0;
            sync_global->ff_recoil_rate_q16 = 0;
            return;
        }

        sync_global->cycle_count++;

        // DIAG: timestamp ISR start using Klipper's timer (400MHz on H7)
        uint32_t isr_start_t = timer_read_time();

        if (sync_global->sync_mode == TMC_SYNC_MODE_FEEDFORWARD) {
            // Feedforward-only mode: two independent motors, each with its own table
            uint8_t check_error = 0;
            if (++sync_global->trajectory_counter >= sync_global->trajectory_decimation) {
                sync_global->trajectory_counter = 0;
                check_error = 1;
            }
            tmc4671_ff_motor_tick(sync_global, 0, isr_start_t, check_error);
            tmc4671_ff_motor_tick(sync_global, 1, isr_start_t, check_error);
        } else if (sync_global->sync_mode == TMC_SYNC_MODE_POSITION_EQUALIZER) {
            // Dual-Position + Slow Torque-Equalizer Trim Mode:
            // Both motors stay in collocated Position Mode (MODE_MOTION=3).
            // Leader target is driven by Klipper hardware STEP/DIR; TIM6 mirrors
            // Leader PID_POSITION_TARGET (0x68) + pos_offset + delta_p to Follower
            // while a slow integrator (~5-10 Hz) equalizes DC torque to zero fighting.
            uint8_t lpos_msg[5] = { 0x68, 0, 0, 0, 0 }; // PID_POSITION_TARGET
            spidev_transfer_tmc4671_read(sync_global->leader_spi, lpos_msg);
            uint32_t lpos_raw;
            memcpy(&lpos_raw, &lpos_msg[1], 4);
            int32_t leader_target = (int32_t)be32_to_cpu(lpos_raw);

            uint8_t ltf_msg[5] = { 0x64, 0, 0, 0, 0 }; // Leader PID_TORQUE_FLUX_TARGET
            spidev_transfer_tmc4671_read(sync_global->leader_spi, ltf_msg);
            uint32_t ltf_raw;
            memcpy(&ltf_raw, &ltf_msg[1], 4);
            uint32_t ltf_host = be32_to_cpu(ltf_raw);
            sync_global->last_leader_value = ltf_host;

            uint8_t mode_msg[5] = { 0x63, 0, 0, 0, 0 }; // MODE_RAMP_MODE_MOTION
            spidev_transfer_tmc4671_read(sync_global->leader_spi, mode_msg);
            uint32_t mode_val;
            memcpy(&mode_val, &mode_msg[1], 4);
            uint8_t mode = be32_to_cpu(mode_val) & 0xFF;

            if (mode == 3) {
                if (sync_global->valid_mode_ticks < 255)
                    sync_global->valid_mode_ticks++;
            } else {
                sync_global->valid_mode_ticks = 0;
            }

            uint8_t ftf_msg[5] = { 0x64, 0, 0, 0, 0 }; // Follower PID_TORQUE_FLUX_TARGET
            spidev_transfer_tmc4671_read(sync_global->follower_spi, ftf_msg);
            uint32_t ftf_raw;
            memcpy(&ftf_raw, &ftf_msg[1], 4);
            uint32_t ftf_host = be32_to_cpu(ftf_raw);
            sync_global->last_follower_value = ftf_host;

            if (sync_global->valid_mode_ticks >= 2) {
                int16_t tau_leader = (int16_t)(ltf_host >> 16);
                int16_t tau_follower = (int16_t)(ftf_host >> 16);

                // Compute per-tick velocity & acceleration from Leader target (zero extra SPI)
                // to gate equalizer integration during fast moves/corners and optionally apply
                // first-order half-tick ZOH extrapolation.
                int32_t lead = 0;
                uint8_t eq_frozen = 0;
                int32_t cur_delta_tgt = 0;
                uint32_t cur_abs_vel = 0;
                uint8_t cur_has_vel = 0;
                int64_t cur_accel_64 = 0;
                uint8_t cur_has_accel = 0;
                if (sync_global->has_prev_leader_target) {
                    int32_t delta_tgt = (int32_t)(
                        (uint32_t)leader_target - sync_global->prev_leader_target);
                    cur_delta_tgt = delta_tgt;
                    cur_has_vel = 1;
                    uint32_t abs_vel = delta_tgt < 0
                        ? (uint32_t)(-(int64_t)delta_tgt) : (uint32_t)delta_tgt;
                    cur_abs_vel = abs_vel;
                    if (sync_global->eq_freeze_vel > 0 && abs_vel > sync_global->eq_freeze_vel)
                        eq_frozen = 1;
                    if (sync_global->has_prev_delta_target) {
                        int64_t accel_64 = (int64_t)delta_tgt
                                           - (int64_t)sync_global->prev_delta_target;
                        cur_accel_64 = accel_64;
                        cur_has_accel = 1;
                        uint64_t abs_accel = accel_64 < 0
                            ? (uint64_t)(-accel_64) : (uint64_t)accel_64;
                        if (sync_global->eq_freeze_accel > 0
                            && abs_accel > sync_global->eq_freeze_accel)
                            eq_frozen = 1;
                    }
                    sync_global->prev_delta_target = delta_tgt;
                    sync_global->has_prev_delta_target = 1;
                    if (sync_global->eq_zoh_lead) {
                        lead = delta_tgt / 2;
                        if (lead > 4096)
                            lead = 4096;
                        else if (lead < -4096)
                            lead = -4096;
                    }
                }
                sync_global->prev_leader_target = (uint32_t)leader_target;
                sync_global->has_prev_leader_target = 1;

                if (eq_frozen)
                    sync_global->eq_frozen_count++;

                int32_t delta_p = tmc4671_equalizer_step(
                    sync_global, tau_leader, tau_follower, !eq_frozen);

                // Zero-SPI persistent torque-divergence E-stop guard (catches pulley
                // slip, partial belt strip, or single-motor phase loss before 10 mm error)
                if (sync_global->div_thresh_lsb > 0 && sync_global->div_max_ticks > 0) {
                    int32_t tau_diff = (int32_t)tau_leader - (int32_t)tau_follower;
                    uint32_t abs_diff = tau_diff < 0
                        ? (uint32_t)(-tau_diff) : (uint32_t)tau_diff;
                    if (abs_diff > (uint32_t)sync_global->div_thresh_lsb) {
                        if (++sync_global->div_active_ticks >= sync_global->div_max_ticks) {
                            try_shutdown("AWD Torque Divergence E-Stop Triggered");
                        }
                    } else {
                        sync_global->div_active_ticks = 0;
                    }
                }

                uint32_t follower_target_u = (uint32_t)leader_target
                                             + (uint32_t)lead
                                             + (uint32_t)sync_global->pos_offset
                                             + (uint32_t)delta_p;
                uint32_t be_ftgt = cpu_to_be32(follower_target_u);
                uint8_t ftgt_msg[5] = { 0xE8, 0, 0, 0, 0 }; // Write Follower PID_POSITION_TARGET
                memcpy(&ftgt_msg[1], &be_ftgt, 4);
                spidev_transfer(sync_global->follower_spi, 0, 5, ftgt_msg);

                // Optional software feedforward into 0x67 (vel) & 0x65 (torque) and
                // zero-extra-SPI velocity-scheduled field weakening into 0x65[15:0].
                // Zero extra SPI writes when gains = 0, table off, and FW off.
                int16_t id_ff = tmc4671_fw_flux_step(sync_global, cur_abs_vel,
                                                     cur_has_vel,
                                                     sync_global->last_flux_ff);
                if (sync_global->ff_table_enable) {
                    uint32_t t_eval = isr_start_t + sync_global->rest_time / 2;
                    if (sync_global->dual_table_seen) {
                        // Dual-table asymmetric AWD: ft[0] -> Leader, ft[1] -> Follower
                        tmc4671_eq_table_motor_step(sync_global, 0, t_eval,
                                                    cur_delta_tgt, cur_has_vel, id_ff);
                        tmc4671_eq_table_motor_step(sync_global, 1, t_eval,
                                                    cur_delta_tgt, cur_has_vel, id_ff);
                        sync_global->last_vel_ff = sync_global->ft[0].last_vel;
                        sync_global->last_torque_ff = sync_global->ft[0].last_torque;
                        sync_global->last_flux_ff = sync_global->ft[0].last_flux;
                        sync_global->ff_vel_active =
                            sync_global->ft[0].vel_active | sync_global->ft[1].vel_active;
                        sync_global->ff_torque_active =
                            sync_global->ft[0].torque_active | sync_global->ft[1].torque_active;
                    } else {
                        // Symmetric single-table AWD: ft[0] mirrored to both motors.
                        // Zero extra SPI while nothing is queued and nothing is live.
                        int32_t v_ff = 0;
                        int16_t t_ff = 0;
                        int8_t pol = 0;
                        uint8_t hit = tmc4671_ff_table_step(
                            sync_global, &sync_global->ft[0], t_eval, &v_ff, &t_ff);
                        if (hit)
                            pol = tmc4671_ff_table_polarity_step(
                                sync_global, &sync_global->ft[0], v_ff, cur_delta_tgt,
                                cur_has_vel);
                        if (hit && pol) {
                            sync_global->ft[0].underrun_ramp_rem = 0;
                            if (pol < 0) {
                                v_ff = -v_ff;
                                t_ff = (int16_t)-t_ff;
                            }
                            sync_global->ft[0].applied++;
                            if (!sync_global->ff_vel_active || v_ff != sync_global->last_vel_ff) {
                                tmc4671_write_reg_both(sync_global, 0xE7, (uint32_t)v_ff);
                                sync_global->last_vel_ff = v_ff;
                                sync_global->ff_vel_active = 1;
                                sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = v_ff;
                                sync_global->ft[0].vel_active = sync_global->ft[1].vel_active = 1;
                            }
                            if (!sync_global->ff_torque_active
                                || t_ff != sync_global->last_torque_ff
                                || id_ff != sync_global->last_flux_ff) {
                                uint32_t tf_off = tmc4671_pack_tf_offset(t_ff, id_ff);
                                tmc4671_write_reg_both(sync_global, 0xE5, tf_off);
                                sync_global->last_torque_ff = t_ff;
                                sync_global->last_flux_ff = id_ff;
                                sync_global->ff_torque_active = 1;
                                sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = t_ff;
                                sync_global->ft[0].last_flux = sync_global->ft[1].last_flux = id_ff;
                                sync_global->ft[0].torque_active = sync_global->ft[1].torque_active = 1;
                            }
                        } else if (sync_global->ff_vel_active || sync_global->ff_torque_active
                                   || id_ff != sync_global->last_flux_ff) {
                            if (!hit && !sync_global->ft[0].fault) {
                                // Buffer underrun while active in position mode: smoothly ramp
                                // 0x67 / 0x65 torque down to 0 so belt torque does not snap in 1 tick.
                                int32_t v_next = 0;
                                int16_t t_next = 0;
                                uint8_t ramping = tmc4671_ff_underrun_ramp_step(
                                    sync_global, &sync_global->ft[0],
                                    sync_global->last_vel_ff, sync_global->last_torque_ff,
                                    &v_next, &t_next);
                                if (sync_global->ff_vel_active
                                    && v_next != sync_global->last_vel_ff) {
                                    tmc4671_write_reg_both(sync_global, 0xE7, (uint32_t)v_next);
                                    sync_global->last_vel_ff = v_next;
                                    sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = v_next;
                                }
                                if ((sync_global->ff_torque_active
                                     && t_next != sync_global->last_torque_ff)
                                    || id_ff != sync_global->last_flux_ff) {
                                    uint32_t tf_off = tmc4671_pack_tf_offset(t_next, id_ff);
                                    tmc4671_write_reg_both(sync_global, 0xE5, tf_off);
                                    sync_global->last_torque_ff = t_next;
                                    sync_global->last_flux_ff = id_ff;
                                    sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = t_next;
                                    sync_global->ft[0].last_flux = sync_global->ft[1].last_flux = id_ff;
                                    if (t_next != 0 || id_ff != 0) {
                                        sync_global->ff_torque_active = 1;
                                        sync_global->ft[0].torque_active = sync_global->ft[1].torque_active = 1;
                                    }
                                }
                                if (!ramping) {
                                    sync_global->last_vel_ff = 0;
                                    sync_global->last_torque_ff = 0;
                                    sync_global->ff_vel_active = 0;
                                    sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = 0;
                                    sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = 0;
                                    sync_global->ft[0].vel_active = sync_global->ft[1].vel_active = 0;
                                    if (id_ff == 0) {
                                        sync_global->ff_torque_active = 0;
                                        sync_global->ft[0].torque_active = sync_global->ft[1].torque_active = 0;
                                    }
                                }
                            } else {
                                // Polarity guard tripped or polarity unset: zero table FF immediately
                                sync_global->ft[0].underrun_ramp_rem = 0;
                                if (sync_global->ff_vel_active && sync_global->last_vel_ff != 0)
                                    tmc4671_write_reg_both(sync_global, 0xE7, 0);
                                if ((sync_global->ff_torque_active
                                     && sync_global->last_torque_ff != 0)
                                    || id_ff != sync_global->last_flux_ff)
                                    tmc4671_write_reg_both(sync_global, 0xE5,
                                                           tmc4671_pack_tf_offset(0, id_ff));
                                sync_global->last_vel_ff = 0;
                                sync_global->last_torque_ff = 0;
                                sync_global->last_flux_ff = id_ff;
                                sync_global->ff_vel_active = 0;
                                sync_global->ff_torque_active = id_ff != 0 ? 1 : 0;
                                sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = 0;
                                sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = 0;
                                sync_global->ft[0].last_flux = sync_global->ft[1].last_flux = id_ff;
                                sync_global->ft[0].vel_active = sync_global->ft[1].vel_active = 0;
                                sync_global->ft[0].torque_active = sync_global->ft[1].torque_active =
                                    sync_global->ff_torque_active;
                            }
                        }
                    }
                } else if (sync_global->ff_vel_gain_q16 > 0 || sync_global->ff_accel_gain_q16 > 0
                    || sync_global->ff_recoil_gain_q16 > 0
                    || sync_global->fw_max_flux_lsb > 0
                    || sync_global->ff_vel_active || sync_global->ff_torque_active) {
                    sync_global->ft[0].underrun_ramp_rem = 0;
                    sync_global->ft[1].underrun_ramp_rem = 0;
                    int32_t v_ff = 0;
                    int16_t t_ff = 0;
                    tmc4671_ff_step(sync_global, cur_delta_tgt, cur_has_vel,
                                    cur_accel_64, cur_has_accel, &v_ff, &t_ff);
                    if (sync_global->ff_vel_gain_q16 > 0) {
                        if (cur_has_vel) {
                            tmc4671_write_reg_both(sync_global, 0xE7, (uint32_t)v_ff);
                            sync_global->last_vel_ff = v_ff;
                            sync_global->ff_vel_active = 1;
                            sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = v_ff;
                            sync_global->ft[0].vel_active = sync_global->ft[1].vel_active = 1;
                        }
                    } else if (sync_global->ff_vel_active) {
                        tmc4671_write_reg_both(sync_global, 0xE7, 0);
                        sync_global->last_vel_ff = 0;
                        sync_global->ff_vel_active = 0;
                        sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = 0;
                        sync_global->ft[0].vel_active = sync_global->ft[1].vel_active = 0;
                    }
                    if (sync_global->ff_accel_gain_q16 > 0
                        || sync_global->ff_recoil_gain_q16 > 0) {
                        uint32_t tf_off = tmc4671_pack_tf_offset(t_ff, id_ff);
                        tmc4671_write_reg_both(sync_global, 0xE5, tf_off);
                        sync_global->last_torque_ff = t_ff;
                        sync_global->last_flux_ff = id_ff;
                        sync_global->ff_torque_active = 1;
                        sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = t_ff;
                        sync_global->ft[0].last_flux = sync_global->ft[1].last_flux = id_ff;
                        sync_global->ft[0].torque_active = sync_global->ft[1].torque_active = 1;
                    } else if (id_ff != sync_global->last_flux_ff
                               || id_ff != sync_global->ft[1].last_flux
                               || (sync_global->ff_torque_active
                                   && (sync_global->last_torque_ff != 0
                                       || sync_global->ft[1].last_torque != 0
                                       || id_ff == 0))) {
                        uint32_t tf_off = tmc4671_pack_tf_offset(0, id_ff);
                        tmc4671_write_reg_both(sync_global, 0xE5, tf_off);
                        sync_global->last_torque_ff = 0;
                        sync_global->last_flux_ff = id_ff;
                        sync_global->ff_torque_active = id_ff != 0 ? 1 : 0;
                        sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = 0;
                        sync_global->ft[0].last_flux = sync_global->ft[1].last_flux = id_ff;
                        sync_global->ft[0].torque_active = sync_global->ft[1].torque_active =
                            sync_global->ff_torque_active;
                    }
                }

                // Decimated dual-motor following-error safety check
                if (++sync_global->trajectory_counter >= sync_global->trajectory_decimation) {
                    sync_global->trajectory_counter = 0;

                    uint8_t lact_msg[5] = { 0x6B, 0, 0, 0, 0 };
                    spidev_transfer_tmc4671_read(sync_global->leader_spi, lact_msg);
                    uint32_t lact_val;
                    memcpy(&lact_val, &lact_msg[1], 4);
                    int32_t l_err = (int32_t)((uint32_t)leader_target - be32_to_cpu(lact_val));

                    uint8_t fact_msg[5] = { 0x6B, 0, 0, 0, 0 };
                    spidev_transfer_tmc4671_read(sync_global->follower_spi, fact_msg);
                    uint32_t fact_val;
                    memcpy(&fact_val, &fact_msg[1], 4);
                    int32_t f_err = (int32_t)(follower_target_u - be32_to_cpu(fact_val));

                    if (l_err > 16384 || l_err < -16384 || f_err > 16384 || f_err < -16384) {
                        try_shutdown("AWD Following Error E-Stop Triggered");
                    }
                }
            } else {
                sync_global->has_prev_leader_target = 0;
                sync_global->has_prev_delta_target = 0;
                sync_global->ff_accel_lpf_q16 = 0;
                sync_global->ff_recoil_defl_q16 = 0;
                sync_global->ff_recoil_rate_q16 = 0;
                sync_global->div_active_ticks = 0;
                // Entries queued for a drive that is not in position mode are not kept
                sync_global->ft[0].head = sync_global->ft[0].tail;
                sync_global->ft[1].head = sync_global->ft[1].tail;
                sync_global->ft[0].underrun_ramp_rem = 0;
                sync_global->ft[1].underrun_ramp_rem = 0;
                if (sync_global->ff_vel_active
                    || sync_global->ft[0].vel_active
                    || sync_global->ft[1].vel_active) {
                    tmc4671_write_reg_both(sync_global, 0xE7, 0);
                    sync_global->last_vel_ff = 0;
                    sync_global->ff_vel_active = 0;
                    sync_global->ft[0].last_vel = sync_global->ft[1].last_vel = 0;
                    sync_global->ft[0].vel_active = sync_global->ft[1].vel_active = 0;
                }
                if (sync_global->ff_torque_active
                    || sync_global->ft[0].torque_active
                    || sync_global->ft[1].torque_active) {
                    tmc4671_write_reg_both(sync_global, 0xE5, 0);
                    sync_global->last_torque_ff = 0;
                    sync_global->last_flux_ff = 0;
                    sync_global->ff_torque_active = 0;
                    sync_global->ft[0].last_torque = sync_global->ft[1].last_torque = 0;
                    sync_global->ft[0].last_flux = sync_global->ft[1].last_flux = 0;
                    sync_global->ft[0].torque_active = sync_global->ft[1].torque_active = 0;
                }
            }
        } else {
            // 10kHz Torque Mirror Loop (original bench-validated mode + optional slosh damper)
            // 0x64 is PID_TORQUE_FLUX_TARGET
            uint8_t read_msg[5] = { 0x64, 0x00, 0x00, 0x00, 0x00 };
            spidev_transfer_tmc4671_read(sync_global->leader_spi, read_msg);

            uint32_t val;
            memcpy(&val, &read_msg[1], 4);
            uint32_t target_host = be32_to_cpu(val);
            sync_global->last_leader_value = target_host;

            // Check leader mode after capturing the target. 0x63 is
            // MODE_RAMP_MODE_MOTION. Reading mode second ensures the captured
            // target is only mirrored if the leader was in a valid closed-loop
            // motion mode at that point in the SPI sequence.
            uint8_t mode_msg[5] = { 0x63, 0x00, 0x00, 0x00, 0x00 };
            spidev_transfer_tmc4671_read(sync_global->leader_spi, mode_msg);

            uint32_t mode_val;
            memcpy(&mode_val, &mode_msg[1], 4);
            uint8_t mode = be32_to_cpu(mode_val) & 0xFF;

            if (mode == 1 || mode == 2 || mode == 3) {
                if (sync_global->valid_mode_ticks < 255)
                    sync_global->valid_mode_ticks++;
            } else {
                sync_global->valid_mode_ticks = 0;
            }

            if (sync_global->valid_mode_ticks < 2) {
                target_host = 0;
                sync_global->last_leader_value = 0;
            } else if (sync_global->slosh_gain_q8 > 0) {
                // Optional differential velocity slosh damper to stabilize Leader-corner mode
                uint8_t lv_msg[5] = { 0x6A, 0, 0, 0, 0 }; // PID_VELOCITY_ACTUAL
                uint8_t fv_msg[5] = { 0x6A, 0, 0, 0, 0 };
                spidev_transfer_tmc4671_read(sync_global->leader_spi, lv_msg);
                spidev_transfer_tmc4671_read(sync_global->follower_spi, fv_msg);
                uint32_t lv_raw, fv_raw;
                memcpy(&lv_raw, &lv_msg[1], 4);
                memcpy(&fv_raw, &fv_msg[1], 4);
                target_host = tmc4671_apply_slosh_damping(
                    target_host,
                    (int32_t)be32_to_cpu(lv_raw),
                    (int32_t)be32_to_cpu(fv_raw),
                    sync_global->slosh_gain_q8);
            }
            sync_global->last_follower_value = target_host;

            uint32_t be_out = cpu_to_be32(target_host);
            uint8_t write_msg[5] = { 0xE4, 0, 0, 0, 0 };
            memcpy(&write_msg[1], &be_out, 4);
            spidev_transfer(sync_global->follower_spi, 0, 5, write_msg);

            // Decimated following-error safety check (hardware STEP/DIR owns
            // Leader PID_POSITION_TARGET 0x68, avoiding non-zero start jumps
            // and STEP_WIDTH != 1 scaling mismatches).
            if (sync_global->valid_mode_ticks >= 2
                && ++sync_global->trajectory_counter >= sync_global->trajectory_decimation) {
                sync_global->trajectory_counter = 0;

                uint8_t tgt_msg[5] = { 0x68, 0, 0, 0, 0 }; // PID_POSITION_TARGET
                spidev_transfer_tmc4671_read(sync_global->leader_spi, tgt_msg);
                uint32_t tgt_val;
                memcpy(&tgt_val, &tgt_msg[1], 4);

                uint8_t act_msg[5] = { 0x6B, 0, 0, 0, 0 }; // PID_POSITION_ACTUAL
                spidev_transfer_tmc4671_read(sync_global->leader_spi, act_msg);
                uint32_t act_val;
                memcpy(&act_val, &act_msg[1], 4);

                int32_t error = (int32_t)(be32_to_cpu(tgt_val) - be32_to_cpu(act_val));

                if (error > 16384 || error < -16384) {
                    try_shutdown("AWD Following Error E-Stop Triggered");
                }
            }
        }

        // DIAG: record ISR duration in timer ticks (uint32 wrap is safe under subtract)
        uint32_t isr_dur = timer_read_time() - isr_start_t;
        sync_global->last_isr_cycles = isr_dur;
        if (isr_dur > sync_global->max_isr_cycles)
            sync_global->max_isr_cycles = isr_dur;
    }
#endif
}

void configure_awd_hardware_engine(void) {
#ifdef CONFIG_MACH_STM32H7
    // Make sure we have a valid reference
    if (!sync_global) return;

    // DIAG: ISR duration measurement uses timer_read_time() (Klipper's existing
    // 400MHz tick source). DWT/TRCENA path was tried first and regressed 5kHz.

    // Enable peripheral clocks for TIM6
    RCC->APB1LENR |= RCC_APB1LENR_TIM6EN;

    // Calculate microseconds from rest_time (system clock ticks)
    uint32_t period_us = ((uint64_t)sync_global->rest_time * 1000000) / CONFIG_CLOCK_FREQ;
    if (period_us < 10) period_us = 10; // Safety floor
    if (period_us > 65535) period_us = 65535; // 16-bit max limit

    // Configure TIM6 dynamically based on host sync_rate.
    // On STM32H7 with APB prescaler > 1 (TIMPRE=0), timer kernel clock is 2x PCLK.
    uint32_t pclk = get_pclock_frequency((uint32_t)TIM6);
    uint32_t timer_clk = pclk;
    if (CONFIG_CLOCK_FREQ / pclk > 1)
        timer_clk *= 2;

    TIM6->CR1 &= ~TIM_CR1_CEN;
    TIM6->PSC = (timer_clk / 1000000) - 1; // 1 MHz tick
    TIM6->ARR = period_us - 1;
    TIM6->CNT = 0;
    TIM6->EGR = TIM_EGR_UG; // Latch buffered PSC/ARR immediately
    TIM6->SR = ~TIM_SR_UIF; // Clear UIF raised by EGR.UG
    TIM6->DIER |= TIM_DIER_UIE; // Update interrupt enable
    // Priority 3 prevents starvation of Klipper's main stepper timer (Priority 2) and USB (Priority 1)
    armcm_enable_irq(TIM6_DAC_IRQHandler, TIM6_DAC_IRQn, 3);
#endif
}

void start_awd_hardware_engine(void) {
#ifdef CONFIG_MACH_STM32H7
    TIM6->CR1 |= TIM_CR1_CEN;
#endif
}

void stop_awd_hardware_engine(void) {
#ifdef CONFIG_MACH_STM32H7
    TIM6->CR1 &= ~TIM_CR1_CEN;
#endif
}

void tmc4671_sync_shutdown(void) {
    stop_awd_hardware_engine();
    if (sync_global) {
        sync_global->paused = 0;
        sync_global->pause_ticks_active = 0;
    }
}
DECL_SHUTDOWN(tmc4671_sync_shutdown);

void command_tmc4671_sync_status(uint32_t *args) {
    uint8_t oid = args[0];
    struct tmc4671_sync_s *sync = oid_lookup(oid, command_config_tmc4671_sync);
    sendf("tmc4671_sync_status_response oid=%c cycle_count=%u overrun_count=%u"
          " paused_count=%u eq_frozen_count=%u last_leader_value=%u"
          " last_follower_value=%u trim_counts=%i max_isr_cycles=%u"
          " last_isr_cycles=%u last_vel_ff=%i last_torque_ff=%hi",
          oid, sync->cycle_count, sync->overrun_count, sync->paused_count,
          sync->eq_frozen_count, sync->last_leader_value,
          sync->last_follower_value, sync->trim_counts,
          sync->max_isr_cycles, sync->last_isr_cycles,
          sync->last_vel_ff, sync->last_torque_ff);
    sync->max_isr_cycles = 0; // DIAG: reset on read so each dump shows peak since last
}
DECL_COMMAND(command_tmc4671_sync_status, "tmc4671_sync_status oid=%c");

void command_tmc4671_sync_ff_table_status(uint32_t *args) {
    uint8_t oid = args[0];
    struct tmc4671_sync_s *sync = oid_lookup(oid, command_config_tmc4671_sync);
    uint8_t motor = args[1] ? 1 : 0;
    const struct tmc4671_ff_table *ft = &sync->ft[motor];
    uint8_t queued = (ft->tail - ft->head) & TMC_SYNC_FF_QUEUE_MASK;
    sendf("tmc4671_sync_ff_table_status_response oid=%c motor=%c enable=%c"
          " queued=%c polarity=%c fault=%c applied=%u underruns=%u rejected=%u",
          oid, motor, sync->ff_table_enable, queued,
          ft->polarity > 0 ? 1 : ft->polarity < 0 ? 2 : 0,
          ft->fault, ft->applied, ft->underruns, ft->rejected);
    (void)queued; // sendf() is compiled out in the host test harnesses
}
DECL_COMMAND(command_tmc4671_sync_ff_table_status,
             "tmc4671_sync_ff_table_status oid=%c motor=%c");
