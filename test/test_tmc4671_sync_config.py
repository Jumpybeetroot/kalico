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
        (tmp / "sched.h").write_text("static inline void try_shutdown(const char *msg) { (void)msg; }\n")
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
        # 50-count (~30 um) initial pulley mismatch converges to ~-50 counts within deadband in 100 ms
        final_trim = lib.run_eq_sim(eq_gain_q16, deadband_lsb, max_trim, 50, 100)
        assert -53 <= final_trim <= -47

        # Huge 2000-count fault is hard-clamped at -max_trim (cannot run away!)
        clamped_trim = lib.run_eq_sim(eq_gain_q16, deadband_lsb, max_trim, 2000, 500)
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
            "#define CONFIG_CLOCK_FREQ 400000000\n"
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
            "#define RCC_APB1LENR_TIM6EN 1U\n"
            "#define TIM6_DAC_IRQn 54\n"
            "extern TIM_TypeDef mock_tim6;\n"
            "extern RCC_TypeDef mock_rcc;\n"
            "#define TIM6 (&mock_tim6)\n"
            "#define RCC (&mock_rcc)\n"
            "static inline uint32_t get_pclock_frequency(uint32_t periph) { (void)periph; return 200000000; }\n"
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
            'uint32_t last_follower_pos_written = 0;\n'
            'int follower_pos_write_count = 0;\n'
            'struct spidev_s *spidev_oid_lookup(uint8_t oid) {\n'
            '    return oid == 1 ? &mock_leader_spi : &mock_follower_spi;\n'
            '}\n'
            'void spidev_transfer(struct spidev_s *s, uint8_t rx, uint8_t len, uint8_t *d) {\n'
            '    (void)rx; (void)len;\n'
            '    if (s == &mock_follower_spi && d[0] == 0xE8) {\n'
            '        uint32_t raw;\n'
            '        memcpy(&raw, &d[1], 4);\n'
            '        last_follower_pos_written = __builtin_bswap32(raw);\n'
            '        follower_pos_write_count++;\n'
            '    }\n'
            '}\n'
            'void spidev_transfer_tmc4671_read(struct spidev_s *s, uint8_t *d) {\n'
            '    uint32_t v = 0;\n'
            '    if (s == &mock_leader_spi) {\n'
            '        if (d[0] == 0x68) v = leader_pos_tgt;\n'
            '        else if (d[0] == 0x64) v = leader_tf;\n'
            '        else if (d[0] == 0x63) v = leader_mode;\n'
            '        else if (d[0] == 0x6B) v = leader_pos_act;\n'
            '    } else {\n'
            '        if (d[0] == 0x64) v = follower_tf;\n'
            '        else if (d[0] == 0x6B) v = follower_pos_act;\n'
            '    }\n'
            '    uint32_t be = __builtin_bswap32(v);\n'
            '    memcpy(&d[1], &be, 4);\n'
            '}\n'
            '#include "tmc4671_sync_copy.c"\n'
            'int test_isr_behavior(void) {\n'
            '    uint32_t cfg[9] = { 0, 1, 2, 1, 1, 527, 31, 492, 0 };\n'
            '    command_config_tmc4671_sync(cfg);\n'
            '    uint32_t start[4] = { 0, 0, 400000, (uint32_t)100 };\n'
            '    command_tmc4671_sync_start(start);\n'
            '    // 1. Leader in mode=0 (stopped) with huge error -> must NOT write 0xE8 or shutdown\n'
            '    leader_mode = 0; leader_pos_tgt = 0x7FFFFFF0U; leader_pos_act = 0;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 0 || shutdown_count != 0) return 1;\n'
            '    // 2. First valid mode=3 tick -> still gated (valid_mode_ticks == 1)\n'
            '    leader_mode = 3; leader_pos_act = 0x7FFFFFF0U; follower_pos_act = 0x7FFFFFF0U + 100U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 0 || shutdown_count != 0) return 2;\n'
            '    // 3. Second valid mode=3 tick -> mirrors with 32-bit modular wrap across INT32_MAX\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (follower_pos_write_count != 1 || last_follower_pos_written != (0x7FFFFFF0U + 100U) || shutdown_count != 0) return 3;\n'
            '    // 4. Following error == INT32_MIN (0x80000000) MUST trigger E-stop (no negation UB bypass)\n'
            '    leader_pos_act = leader_pos_tgt ^ 0x80000000U;\n'
            '    mock_tim6.SR = TIM_SR_UIF; TIM6_DAC_IRQHandler();\n'
            '    if (shutdown_count != 1) return 4;\n'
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
        assert lib.test_isr_behavior() == 0
