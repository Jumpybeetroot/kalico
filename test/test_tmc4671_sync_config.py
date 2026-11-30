import importlib.util
import pathlib

import pytest


MODULE_PATH = (
    pathlib.Path(__file__).parents[1]
    / "klippy"
    / "extras"
    / "tmc4671_sync.py"
)
spec = importlib.util.spec_from_file_location("tmc4671_sync_under_test", MODULE_PATH)
tmc4671_sync = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tmc4671_sync)


@pytest.mark.parametrize(
    "sync_rate,trajectory_rate,expected_decimation",
    [
        (5000, 2500, 2),
        (10000, 5000, 2),
        (5000, 1000, 5),
        (2000, 2000, 1),
    ],
)
def test_calc_trajectory_decimation_accepts_exact_divisors(
    sync_rate, trajectory_rate, expected_decimation
):
    assert (
        tmc4671_sync.calc_trajectory_decimation(sync_rate, trajectory_rate)
        == expected_decimation
    )


@pytest.mark.parametrize(
    "sync_rate,trajectory_rate",
    [
        (5000, 3000),
        (10000, 3333),
        (5000, 0),
        (5000, 6000),
        (10000, 1),
    ],
)
def test_calc_trajectory_decimation_rejects_invalid_rates(
    sync_rate, trajectory_rate
):
    with pytest.raises(ValueError):
        tmc4671_sync.calc_trajectory_decimation(sync_rate, trajectory_rate)


def test_calc_equalizer_params_nominal_ouroboros():
    eq_gain_q16, deadband_lsb, max_trim_counts = tmc4671_sync.calc_equalizer_params(
        sync_rate=1000,
        bandwidth_hz=8.0,
        max_trim_mm=0.30,
        deadband_ma=40.0,
        rotation_distance=40.0,
        current_scale_ma_lsb=1.272,
    )
    # 0.30 mm on 40 mm/rev (65536 counts/rev) -> 492 counts
    assert max_trim_counts == 492
    # 40 mA / 1.272 mA/LSB -> 31 LSB
    assert deadband_lsb == 31
    # ~527 Q16.16 counts/(LSB*tick) at 8 Hz / 1000 Hz
    assert 400 <= eq_gain_q16 <= 700


def test_calc_equalizer_params_rejects_unsafe_bounds():
    with pytest.raises(ValueError):
        tmc4671_sync.calc_equalizer_params(sync_rate=1000, bandwidth_hz=50.0)
    with pytest.raises(ValueError):
        tmc4671_sync.calc_equalizer_params(sync_rate=1000, max_trim_mm=20.0)
    with pytest.raises(ValueError):
        tmc4671_sync.calc_equalizer_params(sync_rate=1000, deadband_ma=-5.0)


def test_signed_register_helpers():
    assert tmc4671_sync.wrap_signed_32(0xFFFFFFFF) == -1
    assert tmc4671_sync.wrap_signed_32(0x00000010 - 0x00000020) == -16
    # Upper 16 bits = -1000 (0xFC18), lower 16 bits = 0x0010 flux
    assert tmc4671_sync.extract_signed_torque_lsb(0xFC180010) == -1000
    assert tmc4671_sync.extract_signed_torque_lsb(0x03E80000) == 1000


def test_c_equalizer_and_slosh_math_compiles_and_converges():
    """Compile the actual src/tmc4671_sync.c with host stubs and verify equalizer convergence, clamp, deadband, and slosh."""
    import ctypes
    import subprocess
    import tempfile

    repo_root = pathlib.Path(__file__).parents[1]
    sync_c = repo_root / "src" / "tmc4671_sync.c"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "board").mkdir()
        # Minimal host stubs matching Klipper MCU headers so src/tmc4671_sync.c compiles cleanly on host
        (tmp / "autoconf.h").write_text("#define CONFIG_CLOCK_FREQ 400000000\n")
        (tmp / "basecmd.h").write_text(
            "#include <stdint.h>\n"
            "#include <stdlib.h>\n"
            "static void *oid_alloc(uint8_t oid, void *func, uint16_t size) { (void)oid; (void)func; return calloc(1, size); }\n"
            "static void *oid_lookup(uint8_t oid, void *func) { (void)oid; (void)func; return NULL; }\n"
        )
        (tmp / "command.h").write_text(
            "#define DECL_COMMAND(FUNC, MSG)\n"
            "#define sendf(...) ((void)0)\n"
        )
        (tmp / "sched.h").write_text(
            "#define DECL_SHUTDOWN(FUNC)\n"
            "static inline void try_shutdown(const char *msg) { (void)msg; }\n"
        )
        (tmp / "spicmds.h").write_text(
            "#include <stdint.h>\n"
            "struct spidev_s { int dummy; };\n"
            "static inline struct spidev_s *spidev_oid_lookup(uint8_t oid) { (void)oid; return NULL; }\n"
            "static inline void spidev_transfer(struct spidev_s *s, uint8_t rx, uint8_t len, uint8_t *d) { (void)s;(void)rx;(void)len;(void)d; }\n"
            "static inline void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d) { (void)s;(void)d; }\n"
        )
        (tmp / "board" / "misc.h").write_text("static inline uint32_t timer_read_time(void) { return 0; }\n")
        (tmp / "byteorder.h").write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t be32_to_cpu(uint32_t x) { return x; }\n"
            "static inline uint32_t cpu_to_be32(uint32_t x) { return x; }\n"
        )
        (tmp / "tmc4671_sync_copy.c").write_text(sync_c.read_text())
        harness = tmp / "harness.c"
        harness.write_text(
            '#include <stddef.h>\n'
            '#include <stdint.h>\n'
            'volatile int32_t *awd_absolute_target_position_ptr = NULL;\n'
            'volatile uint8_t kalico_spi_active = 0;\n'
            '#include "tmc4671_sync_copy.c"\n'
            'int32_t run_eq_sim(uint32_t eq_gain_q16, uint16_t deadband, int32_t max_trim, int32_t init_mismatch_counts, int steps) {\n'
            '    struct tmc4671_sync_s s;\n'
            '    memset(&s, 0, sizeof(s));\n'
            '    s.eq_gain_q16 = eq_gain_q16;\n'
            '    s.eq_deadband = deadband;\n'
            '    s.max_trim = max_trim;\n'
            '    int32_t trim = 0;\n'
            '    // Physical belt plant: mismatch = init_mismatch + trim; tau_leader = -6*mismatch, tau_follower = +6*mismatch\n'
            '    for (int i = 0; i < steps; ++i) {\n'
            '        int32_t m = init_mismatch_counts + trim;\n'
            '        int16_t tau_l = (int16_t)(-6 * m);\n'
            '        int16_t tau_f = (int16_t)(+6 * m);\n'
            '        trim = tmc4671_equalizer_step(&s, tau_l, tau_f, 1);\n'
            '    }\n'
            '    return trim;\n'
            '}\n'
            'uint32_t run_slosh(uint32_t tf, int32_t vl, int32_t vf, uint16_t gain_q8) {\n'
            '    return tmc4671_apply_slosh_damping(tf, vl, vf, gain_q8);\n'
            '}\n'
        )
        so_path = tmp / "libtest_sync.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", f"-I{tmp}", str(harness), "-o", str(so_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.run_eq_sim.argtypes = [ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32, ctypes.c_int32, ctypes.c_int]
        lib.run_eq_sim.restype = ctypes.c_int32
        lib.run_slosh.argtypes = [ctypes.c_uint32, ctypes.c_int32, ctypes.c_int32, ctypes.c_uint16]
        lib.run_slosh.restype = ctypes.c_uint32

        eq_gain_q16, deadband_lsb, max_trim = tmc4671_sync.calc_equalizer_params(sync_rate=1000)
        # 50-count (~30 um) initial pulley mismatch converges to ~-50 counts within deadband in ~350 ms @ 2 Hz default
        final_trim = lib.run_eq_sim(eq_gain_q16, deadband_lsb, max_trim, 50, 400)
        assert -53 <= final_trim <= -47

        # Huge 2000-count fault is hard-clamped at -max_trim (cannot run away!)
        clamped_trim = lib.run_eq_sim(eq_gain_q16, deadband_lsb, max_trim, 2000, 1000)
        assert clamped_trim == -max_trim

        # Slosh damper preserves lower 16-bit flux target and saturates torque safely at +/-32767
        out_tf = lib.run_slosh((1000 << 16) | 0x0015, 200, 100, 256)  # +100 torque adj
        assert (out_tf & 0xFFFF) == 0x0015
        assert tmc4671_sync.extract_signed_torque_lsb(out_tf) == 1100
        sat_tf = lib.run_slosh((30000 << 16) | 0x0007, 100000, 0, 256)
        assert tmc4671_sync.extract_signed_torque_lsb(sat_tf) == 32767
        assert (sat_tf & 0xFFFF) == 0x0007


def test_c_isr_position_equalizer_mode_gate_and_wraparound():
    """Compile TIM6_DAC_IRQHandler with CONFIG_MACH_STM32H7 stubs (-Wall -Wextra -Werror) and verify mode-second gate, 32-bit wraparound, and INT32_MIN E-stop."""
    import ctypes
    import subprocess
    import tempfile

    repo_root = pathlib.Path(__file__).parents[1]
    sync_c = repo_root / "src" / "tmc4671_sync.c"

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "board").mkdir()
        (tmp / "stm32").mkdir()
        (tmp / "generic").mkdir()

        (tmp / "autoconf.h").write_text(
            "#define CONFIG_CLOCK_FREQ 480000000\n"
            "#define CONFIG_MACH_STM32H7 1\n"
        )
        (tmp / "stm32" / "internal.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\n"
            "typedef struct { volatile uint32_t CR1, CR2, SMCR, DIER, SR, EGR, CCMR1, CCMR2, CCER, CNT, PSC, ARR; } TIM_TypeDef;\n"
            "typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;\n"
            "#define TIM_SR_UIF 1U\n"
            "#define TIM_DIER_UIE 1U\n"
            "#define TIM_CR1_CEN 1U\n"
            "#define TIM_EGR_UG 1U\n"
            "#define RCC_APB1LENR_TIM6EN 1U\n"
            "#define TIM6_DAC_IRQn 54\n"
            "extern TIM_TypeDef mock_tim6;\n"
            "extern RCC_TypeDef mock_rcc;\n"
            "#define TIM6 (&mock_tim6)\n"
            "#define RCC (&mock_rcc)\n"
            "// STM32H7 FREQ_PERIPH = CONFIG_CLOCK_FREQ / 4 = 120 MHz -> timer clk = 240 MHz\n"
            "static inline uint32_t get_pclock_frequency(uint32_t periph) { (void)periph; return 120000000; }\n"
        )
        (tmp / "generic" / "armcm_boot.h").write_text(
            "#pragma once\n"
            "static inline void armcm_enable_irq(void (*fn)(void), int irq, int prio) { (void)fn; (void)irq; (void)prio; }\n"
        )
        (tmp / "basecmd.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\n"
            "#include <stdlib.h>\n"
            "static void *last_alloc_ptr = NULL;\n"
            "static void *oid_alloc(uint8_t oid, void *func, uint16_t size) { (void)oid; (void)func; last_alloc_ptr = calloc(1, size); return last_alloc_ptr; }\n"
            "static void *oid_lookup(uint8_t oid, void *func) { (void)oid; (void)func; return last_alloc_ptr; }\n"
        )
        (tmp / "command.h").write_text(
            "#pragma once\n"
            "#define DECL_COMMAND(FUNC, MSG)\n"
            "#define sendf(...) ((void)0)\n"
        )
        (tmp / "sched.h").write_text(
            "#pragma once\n"
            "#define DECL_SHUTDOWN(FUNC)\n"
            "extern int shutdown_count;\n"
            "static inline void try_shutdown(const char *msg) { (void)msg; shutdown_count++; }\n"
        )
        (tmp / "spicmds.h").write_text(
            "#pragma once\n"
            "#include <stdint.h>\n"
            "struct spidev_s { int id; };\n"
            "extern struct spidev_s mock_leader_spi, mock_follower_spi;\n"
            "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
            "void spidev_transfer(struct spidev_s *s, uint8_t rx, uint8_t len, uint8_t *d);\n"
            "void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d);\n"
        )
        (tmp / "board" / "misc.h").write_text("static inline uint32_t timer_read_time(void) { return 0; }\n")
        (tmp / "byteorder.h").write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t be32_to_cpu(uint32_t x) { return __builtin_bswap32(x); }\n"
            "static inline uint32_t cpu_to_be32(uint32_t x) { return __builtin_bswap32(x); }\n"
        )
        (tmp / "tmc4671_sync_copy.c").write_text(sync_c.read_text())
        harness = tmp / "harness.c"
        harness.write_text(
            '#include <stddef.h>\n'
            '#include <stdint.h>\n'
            '#include <string.h>\n'
            '#include "stm32/internal.h"\n'
            '#include "spicmds.h"\n'
            'TIM_TypeDef mock_tim6;\n'
            'RCC_TypeDef mock_rcc;\n'
            'struct spidev_s mock_leader_spi = { 1 };\n'
            'struct spidev_s mock_follower_spi = { 2 };\n'
            'volatile int32_t *awd_absolute_target_position_ptr = NULL;\n'
            'volatile uint8_t kalico_spi_active = 0;\n'
            'int shutdown_count = 0;\n'
            'uint32_t leader_pos_tgt = 0, leader_pos_act = 0, leader_tf = 0, leader_mode = 0;\n'
            'uint32_t follower_pos_act = 0, follower_tf = 0;\n'
            'int32_t leader_vel_act = 0, follower_vel_act = 0;\n'
            'uint32_t last_follower_pos_written = 0, last_follower_tf_written = 0;\n'
            'int follower_pos_write_count = 0, follower_tf_write_count = 0, leader_pos_write_count = 0;\n'
            'struct spidev_s *spidev_oid_lookup(uint8_t oid) {\n'
            '    return oid == 1 ? &mock_leader_spi : &mock_follower_spi;\n'
            '}\n'
            'void spidev_transfer(struct spidev_s *s, uint8_t rx, uint8_t len, uint8_t *d) {\n'
            '    (void)rx; (void)len;\n'
            '    uint32_t raw;\n'
            '    memcpy(&raw, &d[1], 4);\n'
            '    if (s == &mock_follower_spi && d[0] == 0xE8) {\n'
            '        last_follower_pos_written = __builtin_bswap32(raw);\n'
            '        follower_pos_write_count++;\n'
            '    } else if (s == &mock_follower_spi && d[0] == 0xE4) {\n'
            '        last_follower_tf_written = __builtin_bswap32(raw);\n'
            '        follower_tf_write_count++;\n'
            '    } else if (s == &mock_leader_spi && d[0] == 0xE8) {\n'
            '        leader_pos_write_count++;\n'
            '    }\n'
            '}\n'
            'void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d) {\n'
            '    uint32_t v = 0;\n'
            '    if (s == &mock_leader_spi) {\n'
            '        if (d[0] == 0x68) v = leader_pos_tgt;\n'
            '        else if (d[0] == 0x64) v = leader_tf;\n'
            '        else if (d[0] == 0x63) v = leader_mode;\n'
            '        else if (d[0] == 0x6B) v = leader_pos_act;\n'
            '        else if (d[0] == 0x6A) v = (uint32_t)leader_vel_act;\n'
            '    } else {\n'
            '        if (d[0] == 0x64) v = follower_tf;\n'
            '        else if (d[0] == 0x6B) v = follower_pos_act;\n'
            '        else if (d[0] == 0x6A) v = (uint32_t)follower_vel_act;\n'
            '    }\n'
            '    uint32_t be = __builtin_bswap32(v);\n'
            '    memcpy(&d[1], &be, 4);\n'
            '}\n'
            '#include "tmc4671_sync_copy.c"\n'
            'int test_isr_behavior(void) {\n'
            '    uint32_t cfg[9] = { 0, 1, 2, 1, 1, 527, 31, 492, 0 };\n'
            '    command_config_tmc4671_sync(cfg);\n'
            '    // 1000 Hz at 480 MHz CPU -> rest_ticks = 480000 -> period_us = 1000\n'
            '    uint32_t start[4] = { 0, 0, 480000, (uint32_t)100 };\n'
            '    command_tmc4671_sync_start(start);\n'
            '    // Verify STM32H7 2x APB timer clock prescaler (240 MHz -> PSC = 239) & ARR = 999\n'
            '    if (mock_tim6.PSC != 239 || mock_tim6.ARR != 999 || mock_tim6.EGR != TIM_EGR_UG || mock_tim6.CNT != 0) return 10;\n'
            '    // 1. Leader in mode=0 (stopped) with huge error -> must NOT write 0xE8 or shutdown\n'
            '    leader_mode = 0; leader_pos_tgt = 0x7FFFFFF0U; leader_pos_act = 0;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 0 || shutdown_count != 0) return 1;\n'
            '    // 2. First valid mode=3 tick -> still gated (valid_mode_ticks == 1)\n'
            '    leader_mode = 3; leader_pos_act = 0x7FFFFFF0U; follower_pos_act = 0x7FFFFFF0U + 100U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 0 || shutdown_count != 0) return 2;\n'
            '    // 3. Second valid mode=3 tick -> mirrors with 32-bit modular wrap across INT32_MAX (lead=0 on first active tick)\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 1 || last_follower_pos_written != (0x7FFFFFF0U + 100U) || shutdown_count != 0) return 3;\n'
            '    // 4. Third valid mode=3 tick with +200 count advance -> +100 count half-tick ZOH lead\n'
            '    leader_pos_tgt += 200U; leader_pos_act = leader_pos_tgt; follower_pos_act = leader_pos_tgt + 200U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 2 || last_follower_pos_written != (leader_pos_tgt + 100U + 100U)) return 11;\n'
            '    // 5. Pause auto-resume guard: pause for max_pause_ticks (50 ticks @ 1 kHz) -> auto-resumes & tracks paused_count\n'
            '    uint32_t oid_arg[1] = { 0 };\n'
            '    command_tmc4671_sync_pause(oid_arg);\n'
            '    for (int i = 0; i < 50; ++i) { mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler(); }\n'
            '    if (sync_global->paused != 0 || sync_global->paused_count != 50) return 12;\n'
            '    // First tick after pause must NOT extrapolate multi-tick jump (lead == 0)\n'
            '    leader_pos_tgt += 400U; leader_pos_act = leader_pos_tgt; follower_pos_act = leader_pos_tgt + 100U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (last_follower_pos_written != (leader_pos_tgt + 100U)) return 13;\n'
            '    // 6. Following error == INT32_MIN (0x80000000) MUST trigger E-stop (no negation UB bypass)\n'
            '    leader_pos_act = leader_pos_tgt ^ 0x80000000U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (shutdown_count != 1) return 4;\n'
            '    // 7. Shutdown handler stops TIM6\n'
            '    tmc4671_sync_shutdown();\n'
            '    if (mock_tim6.CR1 & TIM_CR1_CEN) return 14;\n'
            '    return 0;\n'
            '}\n'
            'int test_torque_mirror_isr(void) {\n'
            '    shutdown_count = 0; follower_tf_write_count = 0; leader_pos_write_count = 0;\n'
            '    uint32_t cfg[9] = { 0, 1, 2, 1, 0, 0, 0, 0, 256 }; // torque_mirror + slosh=1.0\n'
            '    command_config_tmc4671_sync(cfg);\n'
            '    uint32_t start[4] = { 0, 0, 240000, 0 }; // 2 kHz @ 480 MHz\n'
            '    command_tmc4671_sync_start(start);\n'
            '    if (mock_tim6.PSC != 239 || mock_tim6.ARR != 499) return 20;\n'
            '    // Non-zero leader position (STEP/DIR owned); mode=0 forces zero torque & no 0xE8 write\n'
            '    leader_mode = 0; leader_tf = (1000U << 16) | 0x0005U;\n'
            '    leader_pos_tgt = 50000U; leader_pos_act = 50000U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (last_follower_tf_written != 0 || leader_pos_write_count != 0 || shutdown_count != 0) return 21;\n'
            '    // Two consecutive valid mode=3 ticks -> mirrors torque + slosh damping, preserves flux\n'
            '    leader_mode = 3; leader_vel_act = 250; follower_vel_act = 100;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler(); // valid_mode_ticks=1 -> still zero\n'
            '    if (last_follower_tf_written != 0) return 22;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler(); // valid_mode_ticks=2 -> 1000 + (250-100) = 1150\n'
            '    if (last_follower_tf_written != ((1150U << 16) | 0x0005U)) return 23;\n'
            '    if (leader_pos_write_count != 0 || shutdown_count != 0) return 24;\n'
            '    // Following error > 16384 on STEP/DIR target triggers E-stop\n'
            '    leader_pos_act = 50000U - 20000U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (shutdown_count != 1) return 25;\n'
            '    return 0;\n'
            '}\n'
        )
        so_path = tmp / "libtest_isr.so"
        subprocess.run(
            [
                "gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
                "-Wno-unused-function", "-Wno-pointer-to-int-cast",
                f"-I{tmp}", str(harness), "-o", str(so_path),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.test_isr_behavior.restype = ctypes.c_int
        lib.test_torque_mirror_isr.restype = ctypes.c_int
        assert lib.test_isr_behavior() == 0
        assert lib.test_torque_mirror_isr() == 0


def test_biquad_register_subaddresses_and_wrapping():
    """Verify TMC4671.enable_biquad writes (a1, a2, b0, b1, b2) to exact sub-addresses 1,2,4,5,6 via set_register."""
    import importlib
    import sys
    import types

    extras_dir = str(pathlib.Path(__file__).parents[1] / "klippy" / "extras")
    saved = {k: sys.modules.get(k) for k in (
        "extras", "extras.bus", "extras.thermistor",
        "extras.tmc4671", "extras.tmc4671_regs",
        "extras.tmc4671_biquad", "extras.tmc4671_profiles",
    )}
    extras_pkg = types.ModuleType("extras")
    extras_pkg.__path__ = [extras_dir]
    extras_pkg.bus = types.ModuleType("extras.bus")
    extras_pkg.thermistor = types.ModuleType("extras.thermistor")
    sys.modules["extras"] = extras_pkg
    sys.modules["extras.bus"] = extras_pkg.bus
    sys.modules["extras.thermistor"] = extras_pkg.thermistor
    for k in ("extras.tmc4671", "extras.tmc4671_regs", "extras.tmc4671_biquad", "extras.tmc4671_profiles"):
        sys.modules.pop(k, None)
    try:
        tmc4671_mod = importlib.import_module("extras.tmc4671")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    writes = []

    class FakeMcuTmc:
        name_to_reg = tmc4671_mod.Registers

        def set_register(self, reg_name, val, print_time=None):
            writes.append((reg_name, self.name_to_reg[reg_name], val))

    drv = object.__new__(tmc4671_mod.TMC4671)
    drv.mcu_tmc = FakeMcuTmc()

    expected = [
        ("CONFIG_BIQUAD_T_A_1", (0x4D, 17), 100),
        ("CONFIG_BIQUAD_T_A_2", (0x4D, 18), (-200) & 0xFFFFFFFF),
        ("CONFIG_BIQUAD_T_B_0", (0x4D, 20), 300),
        ("CONFIG_BIQUAD_T_B_1", (0x4D, 21), (-400) & 0xFFFFFFFF),
        ("CONFIG_BIQUAD_T_B_2", (0x4D, 22), 500),
        ("CONFIG_BIQUAD_T_ENABLE", (0x4D, 23), 1),
    ]
    # 5-tuple form
    drv.enable_biquad("CONFIG_BIQUAD_T_ENABLE", 100, -200, 300, -400, 500)
    assert writes == expected
    # Upstream 6-tuple form (a1, a2, 0, b0, b1, b2) must skip reserved offset 19
    writes.clear()
    drv.enable_biquad("CONFIG_BIQUAD_T_ENABLE", 100, -200, 0, 300, -400, 500)
    assert writes == expected
    writes.clear()
    drv.disable_biquad("CONFIG_BIQUAD_T_ENABLE")
    assert writes == [("CONFIG_BIQUAD_T_ENABLE", (0x4D, 23), 0)]


def test_host_sync_lifecycle_pause_scope_and_rollback():
    """Verify wait_moves, on_restart stop, single-MCU guard, multiplexed-only pause, rollback, and disable auto-stop."""

    class FakeCmd:
        def __init__(self, log, name, response=None):
            self.log = log
            self.name = name
            self.response = response

        def send(self, args):
            self.log.append((self.name, list(args)))
            return self.response

    class FakeSpi:
        def __init__(self, mcu):
            self._mcu = mcu

        def get_mcu(self):
            return self._mcu

    class FakeMcu:
        def __init__(self):
            self.config_cmds = []
            self.cmd_log = []
            self._oid = 0

        def create_oid(self):
            self._oid += 1
            return self._oid

        def add_config_cmd(self, cmd, is_init=False, on_restart=False):
            self.config_cmds.append((cmd, is_init, on_restart))

        def lookup_query_command(self, req, resp, oid=None):
            return FakeCmd(self.cmd_log, "status")

        def lookup_command(self, fmt):
            return FakeCmd(self.cmd_log, fmt.split()[0])

        def get_query_slot(self, print_time):
            return 1234

        def estimated_print_time(self, monotonic):
            return 1.0

        def seconds_to_clock(self, secs):
            return int(secs * 480_000_000)

    class FakeMcuTmc:
        name_to_reg = {
            "STATUS_FLAGS": (0x7C, None),
            "PID_POSITION_TARGET": (0x68, None),
            "PID_POSITION_ACTUAL": (0x6B, None),
            "CONFIG_BIQUAD_T_A_1": (0x4D, 17),
            "CHIPINFO_SI_TYPE": (0x00, 0),
            "MOTOR_TYPE_N_POLE_PAIRS": (0x1B, None),
            "PID_TORQUE_FLUX_LIMITS": (0x5E, None),
        }

        def __init__(self, mcu, pos_tgt=1000, pos_act=1050, fail_on_read=None):
            self.tmc_spi = type("S", (), {"spi": FakeSpi(mcu)})()
            self.regs = {
                "STATUS_FLAGS": 0,
                "PID_POSITION_TARGET": pos_tgt,
                "PID_POSITION_ACTUAL": pos_act,
                "CONFIG_BIQUAD_T_A_1": 0,
                "CHIPINFO_SI_TYPE": 0x34363731,
                "MOTOR_TYPE_N_POLE_PAIRS": 0x00020032,
                "PID_TORQUE_FLUX_LIMITS": 1572,  # 2.0 A at 1.272 mA/LSB
            }
            self.fields = {"PID_POSITION_I": 42, "PID_VELOCITY_I": 99, "MODE_MOTION": 3}
            # Host-side shadow of configured register values (FieldHelper.registers)
            self.field_helper = type(
                "FH", (), {"registers": {"MOTOR_TYPE_N_POLE_PAIRS": 0x00020032}}
            )()
            self.fail_on_read = fail_on_read

        def get_fields(self):
            return self.field_helper

        def get_register(self, reg_name):
            if reg_name == self.fail_on_read:
                raise RuntimeError("injected SPI failure")
            return self.regs[reg_name]

        def set_register(self, reg_name, val, print_time=None):
            self.regs[reg_name] = val

        def set_register_once(self, reg_name, val, print_time=None):
            self.regs[reg_name] = val

        def read_field(self, field):
            return self.fields[field]

        def write_field(self, field, val):
            self.fields[field] = val

        def _read_raw(self, reg, addr):
            return 0

        def _write_raw(self, reg, addr, val, *, verify=False):
            pass

    class FakeDriver:
        def __init__(self, spi_oid, mcu_tmc):
            self._oid = spi_oid
            self.mcu_tmc = mcu_tmc

        def get_spi_oid(self):
            return self._oid

    class FakeFollowerStepper:
        def __init__(self, rot_dist=48.0):
            self.engaged_history = []
            self.stepper = type("St", (), {"get_rotation_distance": lambda _s: (rot_dist, 1)})()

        def set_sync_engaged(self, engaged):
            self.engaged_history.append(engaged)

    class FakeEnableLine:
        def __init__(self):
            self.cbs = []

        def register_state_callback(self, cb):
            self.cbs.append(cb)

        def trigger(self, is_enable):
            for cb in self.cbs:
                cb(0.0, is_enable)

    class FakeToolhead:
        def __init__(self):
            self.wait_moves_calls = 0

        def wait_moves(self):
            self.wait_moves_calls += 1

    class FakeReactor:
        def monotonic(self):
            return 1.0

        def register_callback(self, cb):
            cb(0.0)

    class FakePrinter:
        class command_error(Exception):
            pass

        def __init__(self, objs):
            self.objs = objs
            self.events = {}
            self.reactor = FakeReactor()

        def register_event_handler(self, name, fn):
            self.events.setdefault(name, []).append(fn)

        def lookup_object(self, name, default=None):
            if name in self.objs:
                return self.objs[name]
            if default is not None:
                return default
            raise KeyError(name)

        def get_reactor(self):
            return self.reactor

    class FakeGcode:
        def register_command(self, name, fn, desc=""):
            pass

    class FakeGcmd:
        class error(Exception):
            pass

        def __init__(self, params=None):
            self.msgs = []
            self._params = params or {}

        def get(self, key, default=None):
            return self._params.get(key, default)

        def get_float(self, key, default=None, minval=None, maxval=None):
            v = self._params.get(key, default)
            return None if v is None else float(v)

        def get_int(self, key, default=None, minval=None, maxval=None):
            v = self._params.get(key, default)
            return None if v is None else int(v)

        def respond_info(self, msg):
            self.msgs.append(msg)

    class FakeConfig:
        class error(Exception):
            pass

        def __init__(self, printer, name, values):
            self._printer = printer
            self._name = name
            self._vals = values

        def get_printer(self):
            return self._printer

        def get_name(self):
            return self._name

        def get(self, key, default=object()):
            if key in self._vals:
                return self._vals[key]
            if default is not object():
                return default
            raise KeyError(key)

        def getchoice(self, key, choices, default):
            return choices[self._vals.get(key, default)]

        def getint(self, key, default=None, minval=None, maxval=None):
            return self._vals.get(key, default)

        def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
            return self._vals.get(key, default)

        def getboolean(self, key, default=False):
            return self._vals.get(key, default)

    mcu = FakeMcu()
    leader_tmc = FakeMcuTmc(mcu, pos_tgt=1000, pos_act=1000)
    follower_tmc = FakeMcuTmc(mcu, pos_tgt=0, pos_act=1050)
    follower_stepper = FakeFollowerStepper(rot_dist=48.0)
    toolhead = FakeToolhead()
    leader_en = FakeEnableLine()
    follower_en = FakeEnableLine()
    stepper_enable = type(
        "SE",
        (),
        {"lookup_enable": lambda _s, n: leader_en if n == "stepper_x" else follower_en},
    )()

    printer = FakePrinter({
        "gcode": FakeGcode(),
        "toolhead": toolhead,
        "stepper_enable": stepper_enable,
        "tmc4671 stepper_x": FakeDriver(1, leader_tmc),
        "tmc4671 stepper_x1": FakeDriver(2, follower_tmc),
        "kalico_follower_stepper stepper_x1": follower_stepper,
    })

    sync = tmc4671_sync.TMC4671Sync(
        FakeConfig(
            printer,
            "tmc4671_sync awd_a",
            {
                "leader": "stepper_x",
                "follower": "stepper_x1",
                "follower_stepper": "stepper_x1",
                "sync_mode": "position_equalizer",
                "sync_rate": 1000,
            },
        )
    )
    sync.handle_mcu_identify()
    sync.handle_connect()

    # Auto-resolved 24T rotation_distance (48 mm) from follower_stepper -> 0.30 mm = 410 counts
    assert sync.equalizer_rotation_distance == 48.0
    assert sync.max_trim_counts == 410
    # Restart-time stop command registered
    assert any(cmd.startswith("tmc4671_sync_stop") and on_r for cmd, _, on_r in mcu.config_cmds)

    # Second sync on the same MCU must be rejected
    sync2 = tmc4671_sync.TMC4671Sync(
        FakeConfig(printer, "tmc4671_sync awd_dup", {"leader": "stepper_x", "follower": "stepper_x1"})
    )
    with pytest.raises(FakePrinter.command_error):
        sync2.handle_mcu_identify()

    # Chip-reset sentinel: SYNC_START must refuse, before touching the follower
    # or the MCU, when either chip is absent or has lost its configuration.
    def assert_start_refused(match, exc=FakePrinter.command_error):
        mcu.cmd_log.clear()
        with pytest.raises(exc, match=match):
            sync.cmd_SYNC_START(FakeGcmd())
        assert not sync._is_sync_active
        assert follower_stepper.engaged_history == []
        assert follower_tmc.fields["PID_POSITION_I"] == 42
        assert follower_tmc.fields["PID_VELOCITY_I"] == 99
        assert follower_tmc.regs["PID_POSITION_TARGET"] == 0
        assert mcu.cmd_log == []

    # Follower reset to defaults (motor type and pole pairs lost)
    follower_tmc.regs["MOTOR_TYPE_N_POLE_PAIRS"] = 0
    assert_start_refused("Follower 'stepper_x1': MOTOR_TYPE_N_POLE_PAIRS reads 0x00000000")
    follower_tmc.regs["MOTOR_TYPE_N_POLE_PAIRS"] = 0x00020032
    # Leader not answering on SPI (unpowered or held in reset)
    leader_tmc.regs["CHIPINFO_SI_TYPE"] = 0
    assert_start_refused("Leader 'stepper_x': CHIPINFO_SI_TYPE reads 0x00000000")
    leader_tmc.regs["CHIPINFO_SI_TYPE"] = 0x34363731
    # Leader holds a different pole-pair count than the host configured
    leader_tmc.regs["MOTOR_TYPE_N_POLE_PAIRS"] = 0x00020004
    assert_start_refused("Leader 'stepper_x': MOTOR_TYPE_N_POLE_PAIRS reads 0x00020004")
    leader_tmc.regs["MOTOR_TYPE_N_POLE_PAIRS"] = 0x00020032
    # Feedforward headroom (datasheet Fig. 32: 0x65 joins after the torque limiter):
    # torque FF enabled with a 3.5 A torque limit on the leader trims to 0, so the
    # start is refused before anything changes.
    sync.ff_accel_ma_per_m_s2 = 20.0
    sync._recompute_equalizer_params()
    leader_tmc.regs["PID_TORQUE_FLUX_LIMITS"] = 2752
    assert_start_refused(
        r"Leader 'stepper_x' has a torque limit \(PID_TORQUE_FLUX_LIMITS\) of 3501 mA",
        exc=FakeGcmd.error)
    leader_tmc.regs["PID_TORQUE_FLUX_LIMITS"] = 1572
    sync.ff_accel_ma_per_m_s2 = 0.0
    sync._recompute_equalizer_params()
    # Undefined top byte is ignored in the comparison
    leader_tmc.regs["MOTOR_TYPE_N_POLE_PAIRS"] = 0xAB020032
    mcu.cmd_log.clear()

    # SYNC_START waits for moves, syncs PID_POSITION_TARGET=ACTUAL, zeroes I gains, latches pos_offset=+50
    gcmd = FakeGcmd()
    sync.cmd_SYNC_START(gcmd)
    assert toolhead.wait_moves_calls == 5  # four refused starts + this one
    assert follower_tmc.regs["PID_POSITION_TARGET"] == 1050
    assert follower_tmc.fields["PID_POSITION_I"] == 0
    assert follower_tmc.fields["PID_VELOCITY_I"] == 0
    assert ("tmc4671_sync_start", [sync.sync_oid, 1234, 480000, 50]) in mcu.cmd_log

    # Direct register access (STATUS_FLAGS / _read_raw addr=None) must NOT pause;
    # multiplexed sub-registers (CONFIG_BIQUAD_T_A_1 / _write_raw addr=17) MUST pause.
    mcu.cmd_log.clear()
    _ = sync.leader.mcu_tmc.get_register("STATUS_FLAGS")
    _ = sync.leader.mcu_tmc._read_raw(0x12, None)
    assert mcu.cmd_log == []
    sync.leader.mcu_tmc.set_register("CONFIG_BIQUAD_T_A_1", 123)
    sync.follower.mcu_tmc._write_raw(0x4D, 17, 123, verify=True)
    assert mcu.cmd_log == [
        ("tmc4671_sync_pause", [sync.sync_oid]),
        ("tmc4671_sync_resume", [sync.sync_oid]),
        ("tmc4671_sync_pause", [sync.sync_oid]),
        ("tmc4671_sync_resume", [sync.sync_oid]),
    ]

    # SYNC_TUNE live A/B toggling: switch to baseline, then single-knob ZOH_LEAD=1, then back to config
    mcu.cmd_log.clear()
    sync.cmd_SYNC_TUNE(FakeGcmd({"PRESET": "baseline"}))
    assert sync.equalizer_bandwidth_hz == 8.0 and sync.eq_lpf_alpha_q16 == 0
    assert sync.eq_freeze_vel_counts == 0 and sync.eq_freeze_accel_counts == 0 and not sync.equalizer_zoh_lead
    assert mcu.cmd_log == [
        ("tmc4671_sync_pause", [sync.sync_oid]),
        ("tmc4671_sync_config_eq", [sync.sync_oid, sync.eq_gain_q16, sync.eq_deadband, 410, 0, 0, 0, 0]),
        ("tmc4671_sync_config_ff", [sync.sync_oid, 0, 0, sync.ff_accel_lpf_alpha_q16, sync.ff_max_vel, sync.ff_max_torque_lsb]),
        ("tmc4671_sync_resume", [sync.sync_oid]),
    ]
    sync.cmd_SYNC_TUNE(FakeGcmd({"ZOH_LEAD": 1}))
    assert sync.equalizer_zoh_lead is True
    sync.cmd_SYNC_TUNE(FakeGcmd({"PRESET": "mirror_only"}))
    assert sync.eq_gain_q16 == 0
    sync.cmd_SYNC_TUNE(FakeGcmd({"PRESET": "config"}))
    assert sync.equalizer_bandwidth_hz == 2.0 and sync.eq_lpf_alpha_q16 > 0 and sync.equalizer_zoh_lead is True

    # Live feedforward headroom: 2.0 A limit leaves 1.5 A under the 3.5 A burst rating...
    sync.cmd_SYNC_TUNE(FakeGcmd({"ACCEL_FF": 20.0, "FF_MAX_MA": 1500.0}))
    assert sync.ff_accel_gain_q16 > 0 and sync.ff_max_torque_lsb == 1179
    # ...a 3.5 A limit written to the follower during sync trims it to 0 (FF off)...
    sync.follower.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", 2752)
    assert sync.ff_max_torque_lsb == 0 and sync.ff_accel_gain_q16 == 0
    # ...and then any SYNC_TUNE that keeps torque FF requested is refused, nothing
    # is sent to the MCU, and the host keeps the values the MCU is running.
    mcu.cmd_log.clear()
    with pytest.raises(FakeGcmd.error, match="Follower 'stepper_x1' has a torque limit"):
        sync.cmd_SYNC_TUNE(FakeGcmd({"FF_MAX_MA": 1000.0}))
    assert sync.ff_max_torque_ma == 1500.0 and sync.ff_accel_ma_per_m_s2 == 20.0
    assert mcu.cmd_log == []
    # Turning torque feedforward off is always allowed.
    sync.cmd_SYNC_TUNE(FakeGcmd({"ACCEL_FF": 0.0}))
    assert sync.ff_accel_gain_q16 == 0
    sync.follower.mcu_tmc.set_register("PID_TORQUE_FLUX_LIMITS", 1572)

    # Motor disable auto-stops sync, restores I gains, and relinks follower trapq
    mcu.cmd_log.clear()
    leader_en.trigger(False)
    assert not sync._is_sync_active
    assert follower_tmc.fields["PID_POSITION_I"] == 42
    assert follower_tmc.fields["PID_VELOCITY_I"] == 99
    assert follower_stepper.engaged_history == [True, False]
    assert ("tmc4671_sync_stop", [sync.sync_oid]) in mcu.cmd_log

    # Rollback test: inject SPI failure on pos_offset read during SYNC_START
    leader_tmc.fail_on_read = "PID_POSITION_TARGET"
    with pytest.raises(RuntimeError):
        sync.cmd_SYNC_START(FakeGcmd())
    assert not sync._is_sync_active
    assert follower_tmc.fields["PID_POSITION_I"] == 42
    assert follower_tmc.fields["PID_VELOCITY_I"] == 99
    assert follower_stepper.engaged_history[-1] is False

    # CHIP_CHECK=0 skips the sentinel (bench or simulator with no TMC4671) and says so
    leader_tmc.fail_on_read = None
    leader_tmc.regs["CHIPINFO_SI_TYPE"] = 0
    follower_tmc.regs["MOTOR_TYPE_N_POLE_PAIRS"] = 0
    with pytest.raises(FakePrinter.command_error):
        sync.cmd_SYNC_START(FakeGcmd())
    bypass_gcmd = FakeGcmd({"CHIP_CHECK": 0})
    sync.cmd_SYNC_START(bypass_gcmd)
    assert sync._is_sync_active
    assert any("CHIP_CHECK=0" in m for m in bypass_gcmd.msgs)


def test_equalizer_hardening_params_and_sync_tune_presets():
    """Verify P0 equalizer hardening params (LPF, vel/accel freeze, ZOH toggle) and SYNC_TUNE presets."""
    # bandwidth_hz=0.0 cleanly disables equalizer trim while keeping dual-position mirror
    gain0, db, max_trim = tmc4671_sync.calc_equalizer_params(sync_rate=1000, bandwidth_hz=0.0)
    assert gain0 == 0 and db == 31 and max_trim == 492

    # Hardened nominal defaults @ 1000 Hz, 40 mm/rev
    alpha_q16, fv, fa = tmc4671_sync.calc_equalizer_hardening_params(
        sync_rate=1000, lpf_hz=2.5, freeze_vel_mm_s=100.0, freeze_accel_mm_s2=2000.0, rotation_distance=40.0
    )
    assert 900 <= alpha_q16 <= 1150  # (1 - exp(-2*pi*2.5/1000)) * 65536 ~= 1021
    assert fv == 164  # 100 mm/s * 1638.4 cnt/mm / 1000 Hz
    assert fa == 3    # 2000 mm/s^2 * 1638.4 / 1e6

    # All-zero bypass disables every hardening knob independently
    assert tmc4671_sync.calc_equalizer_hardening_params(
        sync_rate=1000, lpf_hz=0.0, freeze_vel_mm_s=0.0, freeze_accel_mm_s2=0.0
    ) == (0, 0, 0)

    # Verify C-level pre-deadband LPF suppresses 15 Hz AC pulley runout (>40 mA deadband)
    # while passing true DC mismatch, and velocity/accel freeze holds trim_counts.
    import ctypes
    import math
    import subprocess
    import tempfile

    sync_c = pathlib.Path(__file__).parents[1] / "src" / "tmc4671_sync.c"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "board").mkdir()
        (tmp / "stm32").mkdir()
        (tmp / "generic").mkdir()
        (tmp / "autoconf.h").write_text("#define CONFIG_CLOCK_FREQ 480000000\n#define CONFIG_MACH_STM32H7 1\n")
        (tmp / "stm32" / "internal.h").write_text(
            "#pragma once\n#include <stdint.h>\n"
            "typedef struct { volatile uint32_t CR1, CR2, SMCR, DIER, SR, EGR, CCMR1, CCMR2, CCER, CNT, PSC, ARR; } TIM_TypeDef;\n"
            "typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;\n"
            "#define TIM_SR_UIF 1U\n#define TIM_DIER_UIE 1U\n#define TIM_CR1_CEN 1U\n#define TIM_EGR_UG 1U\n"
            "#define RCC_APB1LENR_TIM6EN 1U\n#define TIM6_DAC_IRQn 54\n"
            "extern TIM_TypeDef mock_tim6;\nextern RCC_TypeDef mock_rcc;\n"
            "#define TIM6 (&mock_tim6)\n#define RCC (&mock_rcc)\n"
            "static inline uint32_t get_pclock_frequency(uint32_t p) { (void)p; return 120000000; }\n"
        )
        (tmp / "generic" / "armcm_boot.h").write_text(
            "#pragma once\nstatic inline void armcm_enable_irq(void (*f)(void), int i, int p) { (void)f;(void)i;(void)p; }\n"
        )
        (tmp / "basecmd.h").write_text(
            "#pragma once\n#include <stdint.h>\n#include <stdlib.h>\n"
            "static void *lp = NULL;\n"
            "static void *oid_alloc(uint8_t o, void *f, uint16_t s) { (void)o;(void)f; lp = calloc(1, s); return lp; }\n"
            "static void *oid_lookup(uint8_t o, void *f) { (void)o;(void)f; return lp; }\n"
        )
        (tmp / "command.h").write_text("#pragma once\n#define DECL_COMMAND(F,M)\n#define sendf(...) ((void)0)\n")
        (tmp / "sched.h").write_text("#pragma once\n#define DECL_SHUTDOWN(F)\nstatic inline void try_shutdown(const char *m) { (void)m; }\n")
        (tmp / "spicmds.h").write_text(
            "#pragma once\n#include <stdint.h>\nstruct spidev_s { int id; };\n"
            "extern struct spidev_s ml, mf;\n"
            "struct spidev_s *spidev_oid_lookup(uint8_t o);\n"
            "void spidev_transfer(struct spidev_s *s, uint8_t r, uint8_t l, uint8_t *d);\n"
            "void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d);\n"
        )
        (tmp / "board" / "misc.h").write_text("static inline uint32_t timer_read_time(void) { return 0; }\n")
        (tmp / "byteorder.h").write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t be32_to_cpu(uint32_t x) { return __builtin_bswap32(x); }\n"
            "static inline uint32_t cpu_to_be32(uint32_t x) { return __builtin_bswap32(x); }\n"
        )
        (tmp / "tmc4671_sync_copy.c").write_text(sync_c.read_text())
        harness = tmp / "harness_p0.c"
        harness.write_text(
            '#include <math.h>\n#include <stdint.h>\n#include <string.h>\n'
            '#include "stm32/internal.h"\n#include "spicmds.h"\n'
            'TIM_TypeDef mock_tim6; RCC_TypeDef mock_rcc;\n'
            'struct spidev_s ml = {1}, mf = {2};\n'
            'volatile uint8_t kalico_spi_active = 0;\n'
            'uint32_t l_tgt = 0, l_act = 0, f_act = 0, l_tf = 0, f_tf = 0, l_mode = 3;\n'
            'uint32_t last_f_tgt = 0;\n'
            'struct spidev_s *spidev_oid_lookup(uint8_t o) { return o == 1 ? &ml : &mf; }\n'
            'void spidev_transfer(struct spidev_s *s, uint8_t r, uint8_t l, uint8_t *d) {\n'
            '    (void)r;(void)l;\n'
            '    if (s == &mf && d[0] == 0xE8) { uint32_t v; memcpy(&v, &d[1], 4); last_f_tgt = __builtin_bswap32(v); }\n'
            '}\n'
            'void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d) {\n'
            '    uint32_t v = 0;\n'
            '    if (s == &ml) { if (d[0]==0x68) v=l_tgt; else if (d[0]==0x64) v=l_tf; else if (d[0]==0x63) v=l_mode; else if (d[0]==0x6B) v=l_act; }\n'
            '    else { if (d[0]==0x64) v=f_tf; else if (d[0]==0x6B) v=f_act; }\n'
            '    uint32_t be = __builtin_bswap32(v); memcpy(&d[1], &be, 4);\n'
            '}\n'
            '#include "tmc4671_sync_copy.c"\n'
            'int test_p0_hardening(uint32_t gain_q16, uint16_t db, int32_t max_trim, uint16_t alpha_q16, uint32_t fv, uint32_t fa) {\n'
            '    uint32_t cfg[9] = {0, 1, 2, 1, 1, gain_q16, db, (uint32_t)max_trim, 0};\n'
            '    command_config_tmc4671_sync(cfg);\n'
            '    uint32_t eq[8] = {0, gain_q16, db, (uint32_t)max_trim, alpha_q16, fv, fa, 0}; // zoh_lead=0\n'
            '    command_tmc4671_sync_config_eq(eq);\n'
            '    uint32_t start[4] = {0, 0, 480000, 0};\n'
            '    command_tmc4671_sync_start(start);\n'
            '    // Warm up mode gate (2 ticks)\n'
            '    for (int i = 0; i < 2; ++i) { mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler(); }\n'
            '    // 1. 15 Hz AC pulley runout (+/-60 LSB > 31 LSB deadband) must be suppressed to 0 trim by 2.5 Hz LPF\n'
            '    for (int i = 0; i < 400; ++i) {\n'
            '        int16_t ripple = (int16_t)(60.0 * sin(2.0 * 3.14159265 * 15.0 * i / 1000.0));\n'
            '        l_tf = ((uint32_t)(uint16_t)ripple) << 16; f_tf = 0;\n'
            '        mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    }\n'
            '    if (sync_global->trim_counts != 0) return 1;\n'
            '    // 2. High-speed move (delta_tgt = 300 > fv=164) with huge DC torque diff must FREEZE trim_counts\n'
            '    l_tf = ((uint32_t)(uint16_t)500) << 16; f_tf = 0;\n'
            '    for (int i = 0; i < 50; ++i) {\n'
            '        l_tgt += 300; l_act = l_tgt; f_act = l_tgt;\n'
            '        mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    }\n'
            '    if (sync_global->trim_counts != 0 || sync_global->eq_frozen_count < 45) return 2;\n'
            '    // zoh_lead == 0 -> follower target has NO +150 half-tick lead\n'
            '    if (last_f_tgt != l_tgt) return 3;\n'
            '    // 3. Stationary DC mismatch (+200 LSB) passes through LPF and trims smoothly\n'
            '    l_tf = ((uint32_t)(uint16_t)200) << 16; f_tf = 0;\n'
            '    for (int i = 0; i < 300; ++i) { mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler(); }\n'
            '    if (sync_global->trim_counts <= 10) return 4;\n'
            '    return 0;\n'
            '}\n'
        )
        so_path = tmp / "libtest_p0.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", "-Wno-pointer-to-int-cast", f"-I{tmp}",
             str(harness), "-lm", "-o", str(so_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.test_p0_hardening.argtypes = [
            ctypes.c_uint32, ctypes.c_uint16, ctypes.c_int32,
            ctypes.c_uint16, ctypes.c_uint32, ctypes.c_uint32,
        ]
        lib.test_p0_hardening.restype = ctypes.c_int
        gain2, db2, mt2 = tmc4671_sync.calc_equalizer_params(sync_rate=1000, bandwidth_hz=2.0)
        assert lib.test_p0_hardening(gain2, db2, mt2, alpha_q16, fv, fa) == 0


def test_p1_depth_limited_notch_and_q29_validator():
    """Verify pre-warped bilinear depth-limited notch and 5-point post-quantization Q3.29 validator."""
    import importlib
    import math
    import sys
    import types

    extras_dir = str(pathlib.Path(__file__).parents[1] / "klippy" / "extras")
    saved = {k: sys.modules.get(k) for k in (
        "extras", "extras.bus", "extras.thermistor",
        "extras.tmc4671", "extras.tmc4671_regs",
        "extras.tmc4671_biquad", "extras.tmc4671_profiles",
    )}
    extras_pkg = types.ModuleType("extras")
    extras_pkg.__path__ = [extras_dir]
    extras_pkg.bus = types.ModuleType("extras.bus")
    extras_pkg.thermistor = types.ModuleType("extras.thermistor")
    sys.modules["extras"] = extras_pkg
    sys.modules["extras.bus"] = extras_pkg.bus
    sys.modules["extras.thermistor"] = extras_pkg.thermistor
    for k in ("extras.tmc4671", "extras.tmc4671_regs", "extras.tmc4671_biquad", "extras.tmc4671_profiles"):
        sys.modules.pop(k, None)
    try:
        bq = importlib.import_module("extras.tmc4671_biquad")
        tmc4671_mod = importlib.import_module("extras.tmc4671")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    fs = 25000.0
    f0 = 120.0
    Q = 2.0
    depth_db = -12.0
    params = bq.biquad_notch_depth(fs, f0, Q, depth_db)
    a1, a2, _r, b0, b1, b2 = bq.biquad_tmc(*params)
    metrics = bq.validate_tmc_biquad_q29(a1, a2, b0, b1, b2)

    # Check Report 1 Table 2 benchmarks: r_max < 0.999, DC error < 1e-4, |1/A|_inf ~ 2289
    assert metrics["r_max"] < 0.999
    assert metrics["dc_err"] < 1e-4
    assert 2000.0 <= metrics["pole_gain_inf"] <= 2600.0

    # Evaluate exact quantized frequency response H(e^{jw}) at DC, f0, Nyquist, and worst-case phase lag
    S = float(bq.TMC_BIQUAD_Q29_SCALE)

    def eval_H(freq_hz):
        w = 2.0 * math.pi * freq_hz / fs
        z1 = complex(math.cos(w), -math.sin(w))
        z2 = z1 * z1
        num = (b0 + b1 * z1 + b2 * z2) / S
        den = 1.0 - (a1 * z1 + a2 * z2) / S
        return num / den

    assert abs(abs(eval_H(0.0)) - 1.0) < 1e-4
    assert abs(abs(eval_H(fs * 0.5)) - 1.0) < 1e-4
    notch_mag_db = 20.0 * math.log10(abs(eval_H(f0)))
    assert notch_mag_db == pytest.approx(depth_db, abs=0.05)

    # Depth-limited -12 dB notch caps worst-case phase lag well under 45 deg (vs ~90 deg infinite notch)
    min_phase_deg = min(math.degrees(math.atan2(eval_H(f).imag, eval_H(f).real)) for f in range(10, 120))
    assert min_phase_deg > -45.0

    # Validator MUST reject:
    # 1) Unstable signs (missing TMC negation of a1, a2)
    with pytest.raises(ValueError):
        bq.validate_tmc_biquad_q29(-a1, -a2, b0, b1, b2)
    # 2) Excessive internal all-pole gain (80 Hz, Q=10 @ 25 kHz -> |1/A|_inf ~= 24,800 > 10,000)
    a1_hi, a2_hi, _, b0_hi, b1_hi, b2_hi = bq.biquad_tmc(*bq.biquad_notch_depth(fs, 80.0, 10.0, -12.0))
    with pytest.raises(ValueError):
        bq.validate_tmc_biquad_q29(a1_hi, a2_hi, b0_hi, b1_hi, b2_hi)
    # 3) Ultra-low frequency violating P(1) floor (5 Hz @ 25 kHz)
    a1_lo, a2_lo, _, b0_lo, b1_lo, b2_lo = bq.biquad_tmc(*bq.biquad_lpf(fs, 5.0, 0.707))
    with pytest.raises(ValueError):
        bq.validate_tmc_biquad_q29(a1_lo, a2_lo, b0_lo, b1_lo, b2_lo)
    # 4) Signed 32-bit overflow
    with pytest.raises(ValueError):
        bq.validate_tmc_biquad_q29(1 << 31, a2, b0, b1, b2)

    # _setup_filter must reject an unsafe biquad BEFORE touching SPI
    writes = []

    class FakePrinter:
        class command_error(Exception):
            pass

    class FakeMcuTmc:
        name_to_reg = tmc4671_mod.Registers

        def set_register(self, reg_name, val, print_time=None):
            writes.append((reg_name, val))

    drv = object.__new__(tmc4671_mod.TMC4671)
    drv.printer = FakePrinter()
    drv.pwmfreq = fs
    drv.mcu_tmc = FakeMcuTmc()
    drv.biquad_strict_validation = True

    with pytest.raises(FakePrinter.command_error):
        drv._setup_filter("CONFIG_BIQUAD_T_ENABLE", bq.BiquadFilter("notch", 80.0, 10.0, -12.0))
    assert writes == []  # Zero SPI writes on rejected filter!

    drv._setup_filter("CONFIG_BIQUAD_T_ENABLE", bq.BiquadFilter("notch", 120.0, 2.0, -12.0))
    assert len(writes) == 6
    assert writes[0][0] == "CONFIG_BIQUAD_T_A_1" and writes[-1] == ("CONFIG_BIQUAD_T_ENABLE", 1)


def test_symmetric_software_ff_params_and_c_isr_safety():
    """Verify 0x67/0x65 software FF scaling, zero-SPI when off, symmetric writes, clamp, and mode-gate zeroing."""
    import ctypes
    import subprocess
    import tempfile

    # Disabled by default -> zero gains
    vg0, ag0, lpf0, mv0, mt0 = tmc4671_sync.calc_feedforward_params(sync_rate=1000)
    assert vg0 == 0 and ag0 == 0 and lpf0 > 0 and mv0 == 200000 and mt0 == 1179

    # Nominal Ouroboros 20T @ 1 kHz, mechanical vel/pos (ratio=1):
    # 100 counts/tick * 1000 Hz = 100000 cnt/s = 1.5259 rev/s = 91.55 RPM
    vg, ag, lpf_a, mv, mt = tmc4671_sync.calc_feedforward_params(
        sync_rate=1000,
        vel_gain=1.0,
        accel_ma_per_m_s2=15.0,
        accel_lpf_hz=0.0,  # bypass LPF for exact step check
        max_vel_rpm=5000,
        max_torque_ma=500.0,
        rotation_distance=40.0,
        current_scale_ma_lsb=1.272,
        vel_pole_ratio=1.0,
        pos_poles=1.0,
    )
    assert vg == 60000  # 1.0 * 60 * 1000 * 1.0
    assert ag > 0 and lpf_a == 0 and mv == 5000 and mt == round(500.0 / 1.272)

    # Reject unsafe bounds
    with pytest.raises(ValueError):
        tmc4671_sync.calc_feedforward_params(sync_rate=1000, vel_gain=2.0)
    with pytest.raises(ValueError):
        tmc4671_sync.calc_feedforward_params(sync_rate=1000, max_torque_ma=4000.0)

    # Compile real src/tmc4671_sync.c ISR with STM32H7 + SPI capture stubs
    src_path = pathlib.Path(__file__).parents[1] / "src" / "tmc4671_sync.c"
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = pathlib.Path(tmpdir)
        (tmp / "tmc4671_sync_test.c").write_text(src_path.read_text())
        (tmp / "board").mkdir()
        (tmp / "stm32").mkdir()
        (tmp / "generic").mkdir()
        (tmp / "autoconf.h").write_text(
            "#define CONFIG_MACH_STM32H7 1\n#define CONFIG_CLOCK_FREQ 480000000u\n"
        )
        (tmp / "basecmd.h").write_text(
            "#include <stdint.h>\n"
            "void *oid_alloc(uint8_t oid, void *type, uint16_t size);\n"
            "void *oid_lookup(uint8_t oid, void *type);\n"
        )
        (tmp / "command.h").write_text(
            "#define DECL_COMMAND(fn, msg)\n"
            "#define DECL_SHUTDOWN(fn)\n"
            "static inline void sendf(const char *fmt, ...) { (void)fmt; }\n"
        )
        (tmp / "sched.h").write_text(
            "static inline void try_shutdown(const char *msg) { (void)msg; }\n"
        )
        (tmp / "spicmds.h").write_text(
            "#pragma once\n#include <stdint.h>\n"
            "struct spidev_s { int id; };\n"
            "struct spidev_s *spidev_oid_lookup(uint8_t oid);\n"
            "void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *data);\n"
            "void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *data);\n"
        )
        (tmp / "board" / "misc.h").write_text(
            "#include <stdint.h>\nstatic inline uint32_t timer_read_time(void) { return 0; }\n"
        )
        (tmp / "byteorder.h").write_text(
            "#include <stdint.h>\n"
            "static inline uint32_t bswap32(uint32_t x) {\n"
            "  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) |\n"
            "         ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);\n"
            "}\n"
            "#define be32_to_cpu(x) bswap32(x)\n"
            "#define cpu_to_be32(x) bswap32(x)\n"
        )
        (tmp / "stm32" / "internal.h").write_text(
            "#pragma once\n#include <stdint.h>\n"
            "typedef struct { volatile uint32_t APB1LENR; } RCC_TypeDef;\n"
            "typedef struct { volatile uint32_t CR1, DIER, SR, EGR, CNT, PSC, ARR; } TIM_TypeDef;\n"
            "#define RCC_APB1LENR_TIM6EN 1u\n"
            "#define TIM_SR_UIF 1u\n#define TIM_CR1_CEN 1u\n"
            "#define TIM_EGR_UG 1u\n#define TIM_DIER_UIE 1u\n#define TIM6_DAC_IRQn 54\n"
            "extern RCC_TypeDef mock_rcc; extern TIM_TypeDef mock_tim6;\n"
            "#define RCC (&mock_rcc)\n#define TIM6 (&mock_tim6)\n"
            "static inline uint32_t get_pclock_frequency(uint32_t periph) { (void)periph; return 120000000u; }\n"
        )
        (tmp / "generic" / "armcm_boot.h").write_text(
            "static inline void armcm_enable_irq(void (*fn)(void), int irq, int prio) "
            "{ (void)fn; (void)irq; (void)prio; }\n"
        )
        harness = tmp / "harness_ff.c"
        harness.write_text(
            '#include <stdint.h>\n#include <stdlib.h>\n#include <string.h>\n'
            '#include "spicmds.h"\n'
            'volatile uint8_t kalico_spi_active = 0;\n'
            'static struct spidev_s spi_l = { 1 }, spi_f = { 2 };\n'
            'static void *oid_slots[16];\n'
            'void *oid_alloc(uint8_t oid, void *t, uint16_t sz) { (void)t; oid_slots[oid] = calloc(1, sz); return oid_slots[oid]; }\n'
            'void *oid_lookup(uint8_t oid, void *t) { (void)t; return oid_slots[oid]; }\n'
            'struct spidev_s *spidev_oid_lookup(uint8_t oid) { return oid == 1 ? &spi_l : &spi_f; }\n'
            'static uint32_t reg_l_pos = 0, reg_l_mode = 3;\n'
            'static int32_t wr_vel_l = -1, wr_vel_f = -1;\n'
            'static int16_t wr_trq_l = -1, wr_trq_f = -1;\n'
            'static int ff_spi_writes = 0;\n'
            'static uint32_t to_be(uint32_t x) {\n'
            '  return ((x & 0xffu) << 24) | ((x & 0xff00u) << 8) | ((x & 0xff0000u) >> 8) | ((x >> 24) & 0xffu);\n'
            '}\n'
            'void spidev_transfer_tmc4671_read(struct spidev_s *spi, uint8_t *d) {\n'
            '  uint32_t v = 0;\n'
            '  if (d[0] == 0x68) v = reg_l_pos;\n'
            '  else if (d[0] == 0x63) v = reg_l_mode;\n'
            '  else if (d[0] == 0x6B) v = reg_l_pos;\n'
            '  (void)spi;\n'
            '  uint32_t be = to_be(v); memcpy(&d[1], &be, 4);\n'
            '}\n'
            'void spidev_transfer(struct spidev_s *spi, uint8_t rx, uint8_t len, uint8_t *d) {\n'
            '  (void)rx; (void)len;\n'
            '  uint32_t raw; memcpy(&raw, &d[1], 4); uint32_t v = to_be(raw);\n'
            '  if (d[0] == 0xE7) {\n'
            '    ff_spi_writes++;\n'
            '    if (spi->id == 1) wr_vel_l = (int32_t)v; else wr_vel_f = (int32_t)v;\n'
            '  } else if (d[0] == 0xE5) {\n'
            '    ff_spi_writes++;\n'
            '    int16_t t = (int16_t)(v >> 16);\n'
            '    if (spi->id == 1) wr_trq_l = t; else wr_trq_f = t;\n'
            '  }\n'
            '}\n'
            '#include "stm32/internal.h"\n'
            'RCC_TypeDef mock_rcc; TIM_TypeDef mock_tim6;\n'
            '#include "tmc4671_sync_test.c"\n'
            'int test_ff_isr(uint32_t vg, uint32_t ag, uint16_t lpf_a, int32_t mv, uint16_t mt) {\n'
            '  uint32_t cfg[9] = { 1, 1, 2, 10, 1, 0, 0, 500, 0 };\n'
            '  command_config_tmc4671_sync(cfg);\n'
            '  uint32_t st[4] = { 1, 0, 480000, 0 };\n'
            '  command_tmc4671_sync_start(st);\n'
            '  // 1) With FF disabled (default), ZERO 0xE7/0xE5 writes must occur!\n'
            '  ff_spi_writes = 0;\n'
            '  for (int i = 0; i < 4; i++) { reg_l_pos += 100; mock_tim6.SR = 1; TIM6_DAC_IRQHandler(); }\n'
            '  if (ff_spi_writes != 0) return -1;\n'
            '  // 2) Enable symmetric FF and apply a ramp + acceleration step\n'
            '  uint32_t ff[6] = { 1, vg, ag, lpf_a, (uint32_t)mv, mt };\n'
            '  command_tmc4671_sync_config_ff(ff);\n'
            '  reg_l_pos += 100; mock_tim6.SR = 1; TIM6_DAC_IRQHandler(); // delta=100, accel=0\n'
            '  if (wr_vel_l != wr_vel_f || wr_vel_l < 90 || wr_vel_l > 93) return -2;\n'
            '  if (wr_trq_l != 0 || wr_trq_f != 0) return -3;\n'
            '  reg_l_pos += 200; mock_tim6.SR = 1; TIM6_DAC_IRQHandler(); // delta=200, accel=+100 -> clamped at mt!\n'
            '  if (wr_vel_l != wr_vel_f || wr_vel_l < 182 || wr_vel_l > 185) return -4;\n'
            '  if (wr_trq_l != (int16_t)mt || wr_trq_f != (int16_t)mt) return -5;\n'
            '  // 3) Mode leaves 3 -> valid_mode_ticks resets -> both 0xE7 & 0xE5 MUST be zeroed!\n'
            '  reg_l_mode = 0; mock_tim6.SR = 1; TIM6_DAC_IRQHandler();\n'
            '  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -6;\n'
            '  // 4) Re-engage, write non-zero, then sync_stop MUST clear both 0xE7 & 0xE5!\n'
            '  reg_l_mode = 3;\n'
            '  for (int i = 0; i < 4; i++) { reg_l_pos += 100 * (uint32_t)(i + 1); mock_tim6.SR = 1; TIM6_DAC_IRQHandler(); }\n'
            '  if (wr_vel_l == 0 || wr_trq_l == 0) return -7;\n'
            '  uint32_t stop_a[1] = { 1 };\n'
            '  command_tmc4671_sync_stop(stop_a);\n'
            '  if (wr_vel_l != 0 || wr_vel_f != 0 || wr_trq_l != 0 || wr_trq_f != 0) return -8;\n'
            '  return 0;\n'
            '}\n'
        )
        so_path = tmp / "libtest_ff.so"
        subprocess.run(
            ["gcc", "-shared", "-fPIC", "-O2", "-Wall", "-Wextra", "-Werror",
             "-Wno-unused-function", "-Wno-pointer-to-int-cast", f"-I{tmp}",
             str(harness), "-lm", "-o", str(so_path)],
            check=True,
        )
        lib = ctypes.CDLL(str(so_path))
        lib.test_ff_isr.argtypes = [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint16,
            ctypes.c_int32, ctypes.c_uint16,
        ]
        lib.test_ff_isr.restype = ctypes.c_int
        assert lib.test_ff_isr(vg, ag, lpf_a, mv, mt) == 0


def test_prehardware_fault_injection_suite():
    """Run all 5 coupled 25 kHz C-ISR fault-injection & wraparound safety scenarios."""
    sim_path = pathlib.Path(__file__).parents[1] / "scripts" / "sim_awd_corexy.py"
    spec = importlib.util.spec_from_file_location("sim_awd_corexy_under_test", sim_path)
    sim_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim_mod)
    assert sim_mod.run_fault_injection_suite(verbose=False) is True


def test_wire_protocol_parity_and_non_stm32h7_c99_build():
    """Verify C/Python wire protocol matches msgproto byte-for-byte and non-H7 C99 builds with 0 warnings."""
    import re
    import subprocess
    import sys
    import tempfile

    repo = pathlib.Path(__file__).parents[1]
    klippy_dir = str(repo / "klippy")
    if klippy_dir not in sys.path:
        sys.path.insert(0, klippy_dir)
    import msgproto

    src = (repo / "src" / "tmc4671_sync.c").read_text()
    py = (repo / "klippy" / "extras" / "tmc4671_sync.py").read_text()
    py_joined = re.sub(r"\"\s*\n\s*(?:f)?\"", "", py)

    c_msgs = []
    for m in re.finditer(r"DECL_COMMAND\s*\(\s*\w+\s*,\s*((?:\"[^\"]*\"\s*)+)\)", src):
        c_msgs.append("".join(re.findall(r"\"([^\"]*)\"", m.group(1))))
    for m in re.finditer(r"sendf\s*\(\s*((?:\"[^\"]*\"\s*)+)", src):
        c_msgs.append("".join(re.findall(r"\"([^\"]*)\"", m.group(1))))
    assert len(c_msgs) >= 9

    for msg in c_msgs:
        msgproto.MessageFormat(0, msg)
        parts = msg.split()
        name = parts[0]
        params = [p.split("=")[0] for p in parts[1:]]
        if name == "config_tmc4671_sync":
            pat = name + " " + " ".join(rf"{p}=\{{[^}}]+\}}" for p in params)
            assert re.search(pat, py_joined), f"Missing config_cmd match for {msg}"
        else:
            assert msg in py_joined, f"Exact wire-protocol mismatch for {msg}"

    # Verify src/tmc4671_sync.c compiles cleanly with strict C99 -Wall -Wextra -Werror WITHOUT CONFIG_MACH_STM32H7
    with tempfile.TemporaryDirectory() as d:
        tmp = pathlib.Path(d)
        (tmp / "board").mkdir()
        (tmp / "tmc4671_sync.c").write_text(src)
        (tmp / "autoconf.h").write_text("#define CONFIG_CLOCK_FREQ 180000000u\n")
        (tmp / "basecmd.h").write_text(
            "#include <stdint.h>\n"
            "void *oid_alloc(uint8_t, void*, uint16_t);\n"
            "void *oid_lookup(uint8_t, void*);\n"
        )
        (tmp / "command.h").write_text(
            "#define DECL_COMMAND(fn, msg)\n#define DECL_SHUTDOWN(fn)\n"
            "void sendf(const char *, ...);\n"
        )
        (tmp / "sched.h").write_text("void try_shutdown(const char *);\n")
        (tmp / "spicmds.h").write_text(
            "#include <stdint.h>\nstruct spidev_s;\n"
            "struct spidev_s *spidev_oid_lookup(uint8_t);\n"
            "void spidev_transfer(struct spidev_s*, uint8_t, uint8_t, uint8_t*);\n"
            "void spidev_transfer_tmc4671_read(struct spidev_s*, uint8_t*);\n"
        )
        (tmp / "board" / "misc.h").write_text("#include <stdint.h>\nuint32_t timer_read_time(void);\n")
        (tmp / "byteorder.h").write_text(
            "#include <stdint.h>\nuint32_t be32_to_cpu(uint32_t); uint32_t cpu_to_be32(uint32_t);\n"
        )
        subprocess.run(
            ["gcc", "-c", "-std=gnu99", "-Wall", "-Wextra", "-Werror",
             f"-I{tmp}", str(tmp / "tmc4671_sync.c"), "-o", str(tmp / "t.o")],
            check=True,
        )


def test_printdb_hardware_specs_and_physics_constants():
    """Verify PrintDB provides motor specs, belt specs, and shaper constants when installed."""
    import printdb

    db = printdb.open()
    motor = db.get("components/motors/ldo-42sth48-2504ac")
    msi = motor.to_si()
    extras_dir = pathlib.Path(__file__).parents[1] / "klippy" / "extras"

    prof_spec = importlib.util.spec_from_file_location(
        "tmc4671_profiles_printdb_test", extras_dir / "tmc4671_profiles.py"
    )
    prof = importlib.util.module_from_spec(prof_spec)
    prof_spec.loader.exec_module(prof)
    assert "ldo-42sth48-2504ac" in prof.BUILTIN_MOTORS
    assert "components/motors/ldo-42sth48-2504ac" in prof.BUILTIN_MOTORS
    entry = prof.BUILTIN_MOTORS["ldo-42sth48-2504ac"]
    assert entry["n_pole_pairs"] == 50
    assert entry["jmotor"] == msi["rotor_inertia_kg_m2"]
    assert entry["rated_current"] == msi["rated_current_a"]

    sd_spec = importlib.util.spec_from_file_location(
        "shaper_defs_printdb_test", extras_dir / "shaper_defs.py"
    )
    sd = importlib.util.module_from_spec(sd_spec)
    sd_spec.loader.exec_module(sd)
    ref = db.get("references/dynamics/input-shaping-zv-mzv-ei")
    assert sd.DEFAULT_DAMPING_RATIO == ref.data["constants"]["default_damping_ratio"]
    assert sd.SHAPER_VIBRATION_REDUCTION == 1.0 / ref.data["constants"]["ei_tolerable_vibration"]

    sim_path = pathlib.Path(__file__).parents[1] / "scripts" / "sim_awd_corexy.py"
    spec = importlib.util.spec_from_file_location("sim_awd_corexy_printdb_test", sim_path)
    sim_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sim_mod)
    # The simulator defaults to the AWD target motor (Ouroboros encoder stepper,
    # 1.6 mH / 82 g*cm^2 per AGENTS.md section 1), not the similar LDO 2504AC.
    awd_motor = db.get("components/motors/isik-tech-ouroboros-encstp")
    awd_si = awd_motor.to_si()
    hw = sim_mod.load_printdb_hardware_specs()
    assert hw["source"] == "printdb"
    assert hw["motor_id"] == "components/motors/isik-tech-ouroboros-encstp"
    assert hw["phase_resistance_ohm"] == awd_si["phase_resistance_ohm"]
    assert hw["phase_inductance_h"] == pytest.approx(1.6e-3)
    assert hw["rotor_inertia_kg_m2"] == pytest.approx(8.2e-6)
    assert hw["belt_pitch_mm"] == 2.0
    # An explicit --motor still selects another record
    hw_ldo = sim_mod.load_printdb_hardware_specs(motor_id="components/motors/ldo-42sth48-2504ac")
    assert hw_ldo["phase_inductance_h"] == msi["phase_inductance_h"]
    assert hw_ldo["rotor_inertia_kg_m2"] == msi["rotor_inertia_kg_m2"]
    # The offline fallback must carry the same motor figures as the PrintDB record
    fb = sim_mod.load_printdb_hardware_specs(motor_id="components/motors/does-not-exist")
    assert fb["source"] == "builtin-fallback"
    for key in ("phase_resistance_ohm", "phase_inductance_h", "n_pole_pairs",
                "kt_nm_per_a", "rotor_inertia_kg_m2", "rated_current_a"):
        assert fb[key] == pytest.approx(hw[key]), key
