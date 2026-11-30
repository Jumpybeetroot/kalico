"""Host-compiled tests of the feedforward table in src/tmc4671_sync.c.

The real ISR is built with STM32H7 and SPI stubs (``-Wall -Wextra -Werror``) and a
clock the test controls. Each C scenario returns 0, or a negative code naming the
check that failed.
"""

import ctypes
import importlib.util
import pathlib
import subprocess
import tempfile

import pytest

REPO = pathlib.Path(__file__).parents[1]
# Loaded by path under its own name: adding klippy/extras to sys.path would change how
# the other test files resolve their imports
_spec = importlib.util.spec_from_file_location(
    "tmc4671_sync_ff_table_test", REPO / "klippy" / "extras" / "tmc4671_sync.py")
tmc4671_sync = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(tmc4671_sync)

REST = 480000  # clock ticks per sync tick: 1 kHz at 480 MHz

HARNESS = r'''
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include "spicmds.h"
volatile uint8_t kalico_spi_active = 0;
uint32_t mock_now = 0;
static struct spidev_s spi_l = { 1 }, spi_f = { 2 };
static void *oid_slots[16];
void *oid_alloc(uint8_t oid, void *t, uint16_t sz) { (void)t; oid_slots[oid] = calloc(1, sz); return oid_slots[oid]; }
void *oid_lookup(uint8_t oid, void *t) { (void)t; return oid_slots[oid]; }
struct spidev_s *spidev_oid_lookup(uint8_t oid) { return oid == 1 ? &spi_l : &spi_f; }
static uint32_t reg_l_pos = 0, reg_l_mode = 3;
static int32_t wr_vel_l, wr_vel_f;
static int16_t wr_trq_l, wr_trq_f;
static int ff_writes;
static uint32_t to_be(uint32_t x) {
  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);
}
void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {
  uint32_t v = 0;
  if (d[0] == 0x68 || d[0] == 0x6B) v = reg_l_pos;
  else if (d[0] == 0x63) v = reg_l_mode;
  (void)spi;
  uint32_t be = to_be(v); memcpy(&d[1], &be, 4);
}
void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {
  (void)rx; (void)len;
  uint32_t raw; memcpy(&raw, &d[1], 4); uint32_t v = to_be(raw);
  if (d[0] == 0xE7) {
    ff_writes++;
    if (spi->id == 1) wr_vel_l = (int32_t)v; else wr_vel_f = (int32_t)v;
  } else if (d[0] == 0xE5) {
    ff_writes++;
    int16_t t = (int16_t)(v >> 16);
    if (spi->id == 1) wr_trq_l = t; else wr_trq_f = t;
  }
}
#include "stm32/internal.h"
RCC_TypeDef mock_rcc; TIM_TypeDef mock_tim6;
#include "tmc4671_sync_test.c"

#define REST 480000u
static void tick(uint32_t now) { mock_now = now; mock_tim6.SR = 1; TIM6_DAC_IRQHandler(); }
static void queue(uint32_t clock, int32_t vel, int16_t trq) {
  uint32_t a[4] = { 1, clock, (uint32_t)vel, (uint32_t)(int32_t)trq };
  command_tmc4671_sync_queue_ff(a);
}
// polarity: 0 = learn, 1 = same sign, 2 = opposite sign
static void table_pol(int enable, int max_gap, int polarity, int guard_ticks) {
  uint32_t a[6] = { 1, (uint32_t)enable, (uint32_t)max_gap, (uint32_t)polarity,
                    (uint32_t)guard_ticks, 16 };
  command_tmc4671_sync_config_ff_table(a);
}
// Most scenarios fix the polarity so they test the queue alone
static void table(int enable, int max_gap) { table_pol(enable, max_gap, 1, 8); }
static int queued(void) { return (sync_global->ffq_tail - sync_global->ffq_head) & TMC_SYNC_FF_QUEUE_MASK; }
// Fresh sync object in position_equalizer mode with the mode gate already open at clock t0
static void setup(uint32_t t0, int32_t max_vel, uint16_t max_trq) {
  uint32_t cfg[9] = { 1, 1, 2, 10, 1, 0, 0, 500, 0 };
  command_config_tmc4671_sync(cfg);
  uint32_t ff[6] = { 1, 0, 0, 0, (uint32_t)max_vel, max_trq };
  command_tmc4671_sync_config_ff(ff);
  uint32_t st[4] = { 1, 0, REST, 0 };
  command_tmc4671_sync_start(st);
  reg_l_mode = 3;
  wr_vel_l = wr_vel_f = -1; wr_trq_l = wr_trq_f = -1;
  tick(t0 - 2 * REST); tick(t0 - REST);  // valid_mode_ticks reaches 2
  ff_writes = 0;
}

// Off by default: queued entries are never played and cost no SPI
int test_off_by_default(void) {
  setup(10 * REST, 100000, 2000);
  for (int i = 0; i < 4; i++) queue((10 + i) * REST, 100 * (i + 1), 10 * (i + 1));
  if (sync_global->ff_table_enable) return -1;
  for (int i = 0; i < 4; i++) tick((10 + i) * REST);
  if (ff_writes != 0) return -2;
  if (sync_global->ff_table_applied != 0) return -3;
  return 0;
}

// Values are interpolated at the middle of the tick, whatever the tick phase
int test_interpolation(uint32_t t0, uint32_t phase) {
  setup(t0, 100000, 2000);
  table(1, 16);
  if (ff_writes != 0) return -1;  // enabling alone writes nothing
  for (uint32_t i = 0; i < 5; i++) queue(t0 + i * REST, 100 * (int32_t)(i + 1), (int16_t)(10 * (i + 1)));
  // tick at t0 + phase holds until the next tick: its value is the plan at t0 + phase + REST/2
  tick(t0 + phase);
  int64_t off = (int64_t)phase + REST / 2;
  int32_t want_v = 100 + (int32_t)(100 * off / REST);
  int16_t want_t = (int16_t)(10 + 10 * off / REST);
  if (wr_vel_l != wr_vel_f || wr_trq_l != wr_trq_f) return -2;
  if (wr_vel_l < want_v - 1 || wr_vel_l > want_v + 1) return -3;
  if (wr_trq_l < want_t - 1 || wr_trq_l > want_t + 1) return -4;
  tick(t0 + phase + REST);
  if (wr_vel_l < want_v + 99 || wr_vel_l > want_v + 101) return -5;
  if (wr_trq_l < want_t + 9 || wr_trq_l > want_t + 11) return -6;
  if (sync_global->ff_table_applied != 2) return -7;
  if (sync_global->last_vel_ff != wr_vel_l || sync_global->last_torque_ff != wr_trq_l) return -8;
  return 0;
}

// Table values are clamped by the configured velocity and torque limits
int test_clamps(void) {
  uint32_t t0 = 20 * REST;
  setup(t0, 500, 300);
  table(1, 16);
  queue(t0, 4000, 2500); queue(t0 + REST, 4000, 2500);
  tick(t0);
  if (wr_vel_l != 500 || wr_vel_f != 500 || wr_trq_l != 300 || wr_trq_f != 300) return -1;
  queue(t0 + 2 * REST, -4000, -2500); queue(t0 + 3 * REST, -4000, -2500);
  tick(t0 + 2 * REST);
  if (wr_vel_l != -500 || wr_trq_l != -300 || wr_trq_f != -300) return -2;
  // A tighter clamp sent later (the host's burst-current trim) applies to queued entries
  uint32_t ff[6] = { 1, 0, 0, 0, 500, 120 };
  command_tmc4671_sync_config_ff(ff);
  queue(t0 + 4 * REST, -4000, -2500);
  tick(t0 + 3 * REST);
  if (wr_trq_l != -120 || wr_trq_f != -120) return -3;
  return 0;
}

// Running dry zeroes the offsets once, counts one underrun, then costs no SPI
int test_runs_dry(void) {
  uint32_t t0 = 30 * REST;
  setup(t0, 100000, 2000);
  table(1, 16);
  queue(t0, 100, 10); queue(t0 + REST, 200, 20);
  tick(t0);                           // interpolated
  if (wr_vel_l != 150 || wr_trq_l != 15) return -1;
  tick(t0 + REST);                    // last entry, half a tick after its clock: held
  if (wr_vel_l != 200 || wr_trq_l != 20) return -2;
  tick(t0 + 2 * REST);                // one and a half ticks after it: dry
  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -3;
  if (sync_global->ff_table_underruns != 1) return -4;
  if (sync_global->ff_vel_active || sync_global->ff_torque_active) return -5;
  ff_writes = 0;
  for (int i = 3; i < 40; i++) tick(t0 + (uint32_t)i * REST);
  if (ff_writes != 0) return -6;
  if (sync_global->ff_table_underruns != 1) return -7;
  if (queued() != 0) return -8;       // the stale last entry was dropped
  // A stream that ends on zero is not an underrun
  uint32_t t1 = t0 + 50 * REST;
  queue(t1, 100, 10); queue(t1 + REST, 0, 0);
  tick(t1); tick(t1 + REST); tick(t1 + 2 * REST);
  if (wr_vel_l != 0 || wr_trq_l != 0) return -9;
  if (sync_global->ff_table_underruns != 1) return -10;
  return 0;
}

// Two entries further apart than max_gap_ticks are not interpolated across
int test_gap(void) {
  uint32_t t0 = 40 * REST;
  setup(t0, 100000, 2000);
  table(1, 4);
  queue(t0, 100, 10); queue(t0 + 10 * REST, 900, 90);
  tick(t0);                            // lone-entry hold, half a tick after its clock
  if (wr_vel_l != 100 || wr_trq_l != 10) return -1;
  tick(t0 + REST);
  if (wr_vel_l != 0 || wr_trq_l != 0) return -2;
  for (int i = 2; i < 9; i++) { tick(t0 + (uint32_t)i * REST); if (wr_vel_l != 0) return -3; }
  queue(t0 + 11 * REST, 1000, 100);
  tick(t0 + 10 * REST);                // stream resumes: interpolates the new pair
  if (wr_vel_l != 950 || wr_trq_l != 95) return -4;
  // max_gap_ticks is clamped to 1..64
  table(1, 0);   if (sync_global->ff_table_max_gap_ticks != 1) return -5;
  table(1, 200); if (sync_global->ff_table_max_gap_ticks != 64) return -6;
  if (queued() != 0) return -7;        // every config call empties the queue
  return 0;
}

// Out-of-order entries and a full queue are refused and counted, never played
int test_rejects(void) {
  uint32_t t0 = 60 * REST;
  setup(t0, 100000, 2000);
  table(1, 16);
  queue(t0, 100, 10);
  queue(t0, 111, 11);                  // same clock
  queue(t0 - REST, 222, 22);           // earlier clock
  if (sync_global->ff_table_rejected != 2 || queued() != 1) return -1;
  for (uint32_t i = 1; i < 60; i++) queue(t0 + i * REST, 100, 10);
  if (queued() != TMC_SYNC_FF_QUEUE_SIZE - 1) return -2;
  if (sync_global->ff_table_rejected != 2 + 59 - (TMC_SYNC_FF_QUEUE_SIZE - 2)) return -3;
  tick(t0);
  if (wr_vel_l != 100 || wr_trq_l != 10) return -4;
  // Restarting sync clears the queue and every counter
  uint32_t st[4] = { 1, 0, REST, 0 };
  command_tmc4671_sync_start(st);
  if (queued() != 0 || sync_global->ff_table_rejected != 0 || sync_global->ff_table_applied != 0
      || sync_global->ff_table_underruns != 0) return -5;
  if (!sync_global->ff_table_enable) return -6;  // the source selection itself is kept
  return 0;
}

// Leaving position mode zeroes the offsets and discards what is queued; so does SYNC_STOP
int test_mode_gate_and_stop(void) {
  uint32_t t0 = 80 * REST;
  setup(t0, 100000, 2000);
  table(1, 16);
  for (uint32_t i = 0; i < 6; i++) queue(t0 + i * REST, 300, 30);
  tick(t0);
  if (wr_vel_l != 300 || wr_trq_f != 30) return -1;
  reg_l_mode = 0; tick(t0 + REST);
  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -2;
  if (queued() != 0) return -3;
  // Mode back to 3: nothing is written for the two gate ticks, then the table plays again
  reg_l_mode = 3; ff_writes = 0;
  for (uint32_t i = 2; i < 10; i++) queue(t0 + i * REST, 400, 40);
  tick(t0 + 2 * REST);
  if (ff_writes != 0) return -4;
  for (uint32_t i = 3; i < 10; i++) queue(t0 + i * REST, 400, 40);
  tick(t0 + 3 * REST);
  if (wr_vel_l != 400 || wr_trq_l != 40) return -5;
  uint32_t stop_a[1] = { 1 };
  command_tmc4671_sync_stop(stop_a);
  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -6;
  if (queued() != 0) return -7;
  return 0;
}

// The ISR learns which way the table's sign maps to the drive's counts, plays nothing
// until it knows, and gives up on a table that keeps disagreeing with the motion
int test_polarity(int host_sign, int count_dir) {
  uint32_t t0 = 120 * REST;
  setup(t0, 100000, 2000);
  table_pol(1, 16, 0, 8);
  for (uint32_t i = 0; i < 24; i++) queue(t0 + i * REST, host_sign * 300, (int16_t)(host_sign * 30));
  // Stationary drive: a table value alone teaches nothing and is not played
  tick(t0);
  if (sync_global->ff_table_polarity != 0 || ff_writes != 0) return -1;
  // The drive moves: after TMC_SYNC_FF_LEARN_TICKS agreeing ticks the polarity is known
  uint32_t k = 1;
  for (; k <= TMC_SYNC_FF_LEARN_TICKS; k++) {
    if (sync_global->ff_table_polarity != 0) return -2;
    reg_l_pos += (uint32_t)(count_dir * 100); tick(t0 + k * REST);
  }
  if (sync_global->ff_table_polarity != host_sign * count_dir) return -3;
  // Offsets follow the drive's own count direction whatever sign the host used
  if (wr_vel_l != count_dir * 300 || wr_vel_f != count_dir * 300) return -4;
  if (wr_trq_l != count_dir * 30 || wr_trq_f != count_dir * 30) return -5;
  // A reversal seen one tick late is tolerated...
  reg_l_pos -= (uint32_t)(count_dir * 100); tick(t0 + k * REST); k++;
  if (sync_global->ff_table_fault) return -6;
  reg_l_pos += (uint32_t)(count_dir * 100); tick(t0 + k * REST); k++;
  if (sync_global->ff_table_mismatch_ticks != 0) return -7;
  // ...slow motion is not judged...
  for (int i = 0; i < 12; i++) { reg_l_pos -= (uint32_t)(count_dir * 5); tick(t0 + k * REST); k++; }
  if (sync_global->ff_table_fault) return -8;
  for (uint32_t i = 24; i < 40; i++) queue(t0 + i * REST, host_sign * 300, (int16_t)(host_sign * 30));
  // ...but eight ticks of the drive moving against the table trip the guard
  for (int i = 0; i < 8; i++) { reg_l_pos -= (uint32_t)(count_dir * 100); tick(t0 + k * REST); k++; }
  if (!sync_global->ff_table_fault) return -9;
  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -10;
  if (sync_global->ff_table_underruns != 0) return -11;  // a tripped guard is not an underrun
  ff_writes = 0;
  reg_l_pos += (uint32_t)(count_dir * 100); tick(t0 + k * REST); k++;
  if (ff_writes != 0) return -12;                        // and the table stays ignored
  // Reconfiguring (or SYNC_START) clears the fault and the learned polarity
  table_pol(1, 16, 0, 8);
  if (sync_global->ff_table_fault || sync_global->ff_table_polarity != 0) return -13;
  // A fixed polarity is used from the first tick and still guarded
  table_pol(1, 16, 2, 8);
  if (sync_global->ff_table_polarity != -1) return -14;
  queue(t0 + k * REST, 200, 20); queue(t0 + (k + 1) * REST, 200, 20);
  tick(t0 + k * REST);
  if (wr_vel_l != -200 || wr_trq_l != -20) return -15;
  // guard_ticks = 0 turns the guard off
  table_pol(1, 16, 1, 0);
  for (uint32_t i = 0; i < 30; i++) queue(t0 + (k + 2 + i) * REST, 300, 30);
  for (int i = 0; i < 20; i++) { reg_l_pos -= 100; tick(t0 + (k + 2 + (uint32_t)i) * REST); }
  if (sync_global->ff_table_fault) return -16;
  return 0;
}

// Switching the source back to the in-ISR differences zeroes what the table left live
int test_disable_zeroes(void) {
  uint32_t t0 = 100 * REST;
  setup(t0, 100000, 2000);
  table(1, 16);
  for (uint32_t i = 0; i < 4; i++) queue(t0 + i * REST, 300, 30);
  tick(t0);
  if (wr_vel_l != 300) return -1;
  table(0, 16);
  tick(t0 + REST);
  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -2;
  if (sync_global->ff_vel_active || sync_global->ff_torque_active) return -3;
  return 0;
}
'''


@pytest.fixture(scope="module")
def lib():
    src_path = REPO / "src" / "tmc4671_sync.c"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "tmc4671_sync_test.c").write_text(src_path.read_text())
        for sub in ("board", "stm32", "generic"):
            (tmp / sub).mkdir()
        (tmp / "autoconf.h").write_text(
            "#define CONFIG_MACH_STM32H7 1\n#define CONFIG_CLOCK_FREQ 480000000u\n")
        (tmp / "basecmd.h").write_text(
            "#include <stdint.h>\n"
            "void *oid_alloc(uint8_t oid, void *type, uint16_t size);\n"
            "void *oid_lookup(uint8_t oid, void *type);\n")
        (tmp / "command.h").write_text(
            "#define DECL_COMMAND(fn, msg)\n#define DECL_SHUTDOWN(fn)\n"
            "static inline void sendf(const char *fmt, ...) { (void)fmt; }\n")
        (tmp / "sched.h").write_text(
            "static inline void try_shutdown(const char *msg) { (void)msg; }\n")
        (tmp / "spicmds.h").write_text(
            "#pragma once\n#include <stdint.h>\n"
            "struct spidev_s { int id; };\n"
            "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
            "void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *data);\n"
            "void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *data);\n")
        (tmp / "board" / "misc.h").write_text(
            "#include <stdint.h>\nextern uint32_t mock_now;\n"
            "static inline uint32_t timer_read_time(void) { return mock_now; }\n")
        (tmp / "byteorder.h").write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t bswap32(uint32_t x) {\n"
            "  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) |\n"
            "         ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);\n"
            "}\n"
            "#define be32_to_cpu(x) bswap32(x)\n#define cpu_to_be32(x) bswap32(x)\n")
        (tmp / "stm32" / "internal.h").write_text(
            "#pragma once\n#include <stdint.h>\n"
            "typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;\n"
            "typedef struct { volatile uint32_t CR1, DIER, SR, EGR, CNT, PSC, ARR; } TIM_TypeDef;\n"
            "#define RCC_APB1LENR_TIM6EN 1u\n#define TIM_SR_UIF 1u\n#define TIM_CR1_CEN 1u\n"
            "#define TIM_EGR_UG 1u\n#define TIM_DIER_UIE 1u\n#define TIM6_DAC_IRQn 54\n"
            "extern RCC_TypeDef mock_rcc; extern TIM_TypeDef mock_tim6;\n"
            "#define RCC (&mock_rcc)\n#define TIM6 (&mock_tim6)\n"
            "static inline uint32_t get_pclock_frequency(uint32_t periph) "
            "{ (void)periph; return 120000000u; }\n")
        (tmp / "generic" / "armcm_boot.h").write_text(
            "static inline void armcm_enable_irq(void (*fn)(void), int irq, int prio) "
            "{ (void)fn; (void)irq; (void)prio; }\n")
        harness = tmp / "harness_ff_table.c"
        harness.write_text(HARNESS)
        so_path = tmp / "libtest_ff_table.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", "-Wno-pointer-to-int-cast", f"-I{tmp}",
             str(harness), "-lm", "-o", str(so_path)],
            check=True)
        loaded = ctypes.CDLL(str(so_path))
        loaded.test_interpolation.argtypes = [ctypes.c_uint32, ctypes.c_uint32]
        yield loaded


@pytest.mark.parametrize("scenario", [
    "test_off_by_default", "test_clamps", "test_runs_dry", "test_gap", "test_rejects",
    "test_mode_gate_and_stop", "test_disable_zeroes",
])
def test_ff_table_isr_scenario(lib, scenario):
    func = getattr(lib, scenario)
    func.restype = ctypes.c_int
    assert func() == 0


@pytest.mark.parametrize("host_sign", [1, -1])
@pytest.mark.parametrize("count_dir", [1, -1])
def test_ff_table_learns_its_polarity_and_guards_it(lib, host_sign, count_dir):
    lib.test_polarity.argtypes = [ctypes.c_int, ctypes.c_int]
    lib.test_polarity.restype = ctypes.c_int
    assert lib.test_polarity(host_sign, count_dir) == 0


@pytest.mark.parametrize("phase", [0, REST // 4, REST // 2 - 1])
@pytest.mark.parametrize("t0", [10 * REST, 0xFFFFFFFF - 2 * REST + 12345])
def test_ff_table_interpolates_at_mid_tick_across_clock_wrap(lib, t0, phase):
    lib.test_interpolation.restype = ctypes.c_int
    assert lib.test_interpolation(t0, phase) == 0


def test_host_table_helpers_clamp_to_the_protocol_ranges():
    assert tmc4671_sync.FF_TABLE_QUEUE_SIZE == 32
    assert tmc4671_sync.clamp_ff_table_max_gap_ticks(0) == 1
    assert tmc4671_sync.clamp_ff_table_max_gap_ticks(16) == 16
    assert tmc4671_sync.clamp_ff_table_max_gap_ticks(500) == tmc4671_sync.FF_TABLE_MAX_GAP_TICKS
    assert tmc4671_sync.clamp_ff_table_entry(12.4, -7.6) == (12, -8)
    assert tmc4671_sync.clamp_ff_table_entry(5e9, 5e9) == (1000000, 2750)
    assert tmc4671_sync.clamp_ff_table_entry(-5e9, -5e9) == (-1000000, -2750)


def test_host_polarity_names_match_the_firmware_codes():
    assert tmc4671_sync.FF_TABLE_POLARITIES == {"auto": 0, "same": 1, "opposite": 2}
    src = (REPO / "src" / "tmc4671_sync.c").read_text()
    assert "// 0 = learn, 1 = same sign, 2 = opposite sign" in src


def test_firmware_and_host_agree_on_the_table_constants():
    src = (REPO / "src" / "tmc4671_sync.c").read_text()
    assert "#define TMC_SYNC_FF_QUEUE_SIZE %d " % tmc4671_sync.FF_TABLE_QUEUE_SIZE in src
    assert "#define TMC_SYNC_FF_MAX_GAP_TICKS %d" % tmc4671_sync.FF_TABLE_MAX_GAP_TICKS in src
    assert "max_torque = 2750;" in src and tmc4671_sync.FF_TABLE_MAX_TORQUE_LSB == 2750
    assert "max_vel = 1000000;" in src and tmc4671_sync.FF_TABLE_MAX_VEL == 1000000
