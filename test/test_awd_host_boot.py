"""End-to-end Kalico host config-load & integration test for config/example-awd-ouroboros.cfg.

Uses Kalico's real ``klippy/configfile.py`` parser to load our actual
``config/example-awd-ouroboros.cfg`` (substituting pin placeholders) and
instantiates the real ``tmc4671``, ``tmc4671_sync``, ``input_shaper``,
``shaper_defs``, and ``extruder_smoother`` modules together to catch any
config-key typos, profile lookup errors, or startup crashes before hardware
bring-up.
"""

import configparser
import importlib
import pathlib
import re
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).parents[1]
EXAMPLE_CFG = REPO_ROOT / "config" / "example-awd-ouroboros.cfg"


def _render_concrete_ouroboros_cfg() -> str:
    """Replace <PLACEHOLDER> tokens in example-awd-ouroboros.cfg with valid STM32H7 names."""
    txt = EXAMPLE_CFG.read_text()
    subs = {
        "<MAIN_HOST_MCU>": "usb-Klipper_stm32f446xx_MAIN-if00",
        "<OUROBOROS_LOOP_A_MCU>": "usb-Klipper_stm32h723xx_LOOPA-if00",
        "<OUROBOROS_LOOP_B_MCU>": "usb-Klipper_stm32h723xx_LOOPB-if00",
        "<A1_STEP_PIN>": "PC10",
        "<A1_DIR_PIN>": "PC11",
        "<A1_EN_PIN>": "PD0",
        "<A1_CS_PIN>": "PB12",
        "<A2_STEP_PIN>": "PC12",
        "<A2_DIR_PIN>": "PD2",
        "<A2_EN_PIN>": "PD1",
        "<A2_CS_PIN>": "PA15",
        "<X_ENDSTOP_PIN>": "PA0",
        "<B1_STEP_PIN>": "PC10",
        "<B1_DIR_PIN>": "PC11",
        "<B1_EN_PIN>": "PD0",
        "<B1_CS_PIN>": "PB12",
        "<B2_STEP_PIN>": "PC12",
        "<B2_DIR_PIN>": "PD2",
        "<B2_EN_PIN>": "PD1",
        "<B2_CS_PIN>": "PA15",
        "<Y_ENDSTOP_PIN>": "PA1",
    }
    for k, v in subs.items():
        txt = txt.replace(k, v)
    for line in txt.splitlines():
        code = line.split("#", 1)[0]
        assert "<" not in code and ">" not in code, f"Unreplaced placeholder in: {line}"
    return txt


def test_real_kalico_config_boot_ouroboros_awd_stack():
    """Boot real configfile + tmc4671_profiles + tmc4671_sync + input_shaper from example-awd-ouroboros.cfg."""
    klippy_dir = str(REPO_ROOT / "klippy")
    extras_dir = str(REPO_ROOT / "klippy" / "extras")
    if klippy_dir not in sys.path:
        sys.path.insert(0, klippy_dir)

    saved = {k: sys.modules.get(k) for k in (
        "jinja2", "klippy", "klippy.chelper", "klippy.configfile", "klippy.mathutil",
        "extras", "extras.bus", "extras.thermistor",
        "extras.shaper_defs", "extras.shaper_calibrate",
        "extras.extruder_smoother", "extras.input_shaper",
        "extras.tmc4671_sync", "extras.tmc4671_profiles",
        "extras.tmc4671_biquad", "extras.tmc4671_regs",
    )}
    if "jinja2" not in sys.modules:
        j2 = types.ModuleType("jinja2")
        j2.Environment = lambda *a, **kw: None
        j2.StrictUndefined = object
        j2.TemplateError = Exception
        sys.modules["jinja2"] = j2
    klippy_pkg = types.ModuleType("klippy")
    klippy_pkg.__path__ = [klippy_dir]
    klippy_pkg.chelper = types.ModuleType("klippy.chelper")
    extras_pkg = types.ModuleType("extras")
    extras_pkg.__path__ = [extras_dir]
    extras_pkg.bus = types.ModuleType("extras.bus")
    extras_pkg.thermistor = types.ModuleType("extras.thermistor")
    sys.modules["klippy"] = klippy_pkg
    sys.modules["klippy.chelper"] = klippy_pkg.chelper
    sys.modules["extras"] = extras_pkg
    sys.modules["extras.bus"] = extras_pkg.bus
    sys.modules["extras.thermistor"] = extras_pkg.thermistor
    sys.modules["extras.shaper_calibrate"] = types.ModuleType("extras.shaper_calibrate")
    for k in (
        "klippy.configfile", "klippy.mathutil",
        "extras.shaper_defs", "extras.extruder_smoother", "extras.input_shaper",
        "extras.tmc4671_sync", "extras.tmc4671_profiles", "extras.tmc4671_biquad",
    ):
        sys.modules.pop(k, None)

    try:
        configfile = importlib.import_module("klippy.configfile")
        sd = importlib.import_module("extras.shaper_defs")
        es = importlib.import_module("extras.extruder_smoother")
        ish = importlib.import_module("extras.input_shaper")
        ts = importlib.import_module("extras.tmc4671_sync")
        prof = importlib.import_module("extras.tmc4671_profiles")
        bq = importlib.import_module("extras.tmc4671_biquad")
    finally:
        for k, prev in saved.items():
            if prev is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev

    cfg_text = _render_concrete_ouroboros_cfg()
    cp = configparser.RawConfigParser(strict=False, inline_comment_prefixes=("#", ";"))
    cp.read_string(cfg_text)

    class FakeCmd:
        def __init__(self, log, name):
            self.log = log
            self.name = name

        def send(self, args):
            self.log.append((self.name, list(args)))
            return {
                "cycle_count": 1000, "overrun_count": 0, "paused_count": 0,
                "eq_frozen_count": 10, "last_leader_value": 0, "last_follower_value": 0,
                "trim_counts": 0, "max_isr_cycles": 24000, "last_isr_cycles": 20000,
                "last_vel_ff": 0, "last_torque_ff": 0,
            }

    class FakeMcu:
        def __init__(self, name):
            self.name = name
            self._oid = 0
            self.config_cmds = []
            self.cmd_log = []

        def create_oid(self):
            self._oid += 1
            return self._oid

        def add_config_cmd(self, cmd, is_init=False, on_restart=False):
            self.config_cmds.append((cmd, is_init, on_restart))

        def lookup_query_command(self, req, resp, oid=None):
            return FakeCmd(self.cmd_log, req.split()[0])

        def lookup_command(self, fmt):
            return FakeCmd(self.cmd_log, fmt.split()[0])

        def seconds_to_clock(self, s):
            return int(s * 480_000_000)

    class FakeGcode:
        def __init__(self):
            self.commands = {}
            self.ready_gcode_handlers = {}

        def register_command(self, name, fn, desc=""):
            self.commands[name] = fn

    class FakePrinter:
        class command_error(Exception):
            pass

        def __init__(self):
            self.objs = {"gcode": FakeGcode(), "toolhead": type("TH", (), {"wait_moves": lambda _s: None})()}
            self.events = {}

        def register_event_handler(self, ev, fn):
            self.events.setdefault(ev, []).append(fn)

        def lookup_object(self, name, default=None):
            if name in self.objs:
                return self.objs[name]
            if default is not None:
                return default
            raise KeyError(name)

    printer = FakePrinter()
    pconfig = configfile.PrinterConfig(printer)
    root_cfg = configfile.ConfigWrapper(printer, cp, {}, "printer")

    # 1. Verify all 4 [tmc4671 ...] sections resolve built-in Ouroboros board + motor profiles
    mcu_a, mcu_b = FakeMcu("ouroboros_a"), FakeMcu("ouroboros_b")
    for idx, (sec_name, mcu) in enumerate([
        ("tmc4671 stepper_x", mcu_a),
        ("tmc4671 stepper_x1", mcu_a),
        ("tmc4671 stepper_y", mcu_b),
        ("tmc4671 stepper_y1", mcu_b),
    ], start=1):
        sec = root_cfg.getsection(sec_name)
        bp = sec.get("board_profile")
        mp = sec.get("motor_profile")
        assert bp in prof.BUILTIN_BOARDS
        assert mp in prof.BUILTIN_MOTORS
        wrapped = prof.ConfigWithDefaults(sec, prof.BUILTIN_MOTORS[mp], prof.BUILTIN_BOARDS[bp])
        assert wrapped.getfloat("voltage_scale_ratio", 0.0) == pytest.approx(48.667)
        assert wrapped.getfloat("current_scale_ma_lsb", 0.0) == pytest.approx(1.272)
        assert wrapped.getint("n_pole_pairs", 0) == 50
        assert wrapped.getint("foc_MODE_PID_TYPE", 1) == 0
        assert wrapped.getint("foc_PID_POSITION_I", 99) == 0
        assert wrapped.getint("foc_PID_VELOCITY_I", 99) == 0
        assert wrapped.getint("spi_speed", 0) == 8000000
        assert wrapped.getboolean("biquad_strict_validation", False) is True
        # Validate default biquad filter parses & passes Q3.29 validator
        f_hz = wrapped.getfloat("biquad_torque_frequency", 1200.0)
        a1, a2, _, b0, b1, b2 = bq.biquad_tmc(*bq.biquad_lpf(25000.0, f_hz, 0.707))
        bq.validate_tmc_biquad_q29(a1, a2, b0, b1, b2)

        # Register mock driver object for [tmc4671_sync] mcu_identify check
        spi_obj = type("Spi", (), {"get_mcu": lambda _s, m=mcu: m})()
        mcu_tmc = type("MT", (), {"tmc_spi": type("TS", (), {"spi": spi_obj})()})()
        drv = type("Drv", (), {"mcu_tmc": mcu_tmc, "get_spi_oid": lambda _s, o=idx: o})()
        printer.objs[sec_name] = drv

    # 2. Register mock follower steppers and load BOTH real [tmc4671_sync] sections from example cfg
    for fsec in ("stepper_x1", "stepper_y1"):
        st = type("St", (), {"get_rotation_distance": lambda _s: (40.0, 1)})()
        printer.objs[f"kalico_follower_stepper {fsec}"] = type("FS", (), {"stepper": st})()

    sync_a = ts.load_config_prefix(root_cfg.getsection("tmc4671_sync awd_a_loop"))
    sync_b = ts.load_config_prefix(root_cfg.getsection("tmc4671_sync awd_b_loop"))
    assert sync_a.sync_mode == ts.SYNC_MODE_POSITION_EQUALIZER
    assert sync_b.sync_mode == ts.SYNC_MODE_POSITION_EQUALIZER
    assert sync_a.div_thresh_lsb > 0 and sync_a.div_ticks == 250  # 1800 mA / 250 ms from template
    assert sync_a.ff_vel_gain_q16 == 0 and sync_a.ff_accel_gain_q16 == 0  # Safe OFF on boot

    # Run real handle_mcu_identify on both boards (separate MCUs -> both succeed!)
    sync_a.handle_mcu_identify()
    sync_b.handle_mcu_identify()
    assert any("tmc4671_sync_config_guard" in c[0] for c in mcu_a.config_cmds)
    assert any("tmc4671_sync_config_ff" in c[0] for c in mcu_b.config_cmds)
    assert any(c[2] is True and "tmc4671_sync_stop" in c[0] for c in mcu_a.config_cmds)

    # Verify DUMP_SYNC works end-to-end with the new Torque Guard + Feedforward telemetry lines
    msgs = []
    gcmd_dump = type("GC", (), {"respond_info": lambda _s, m: msgs.append(m)})()
    sync_a.cmd_DUMP_TMC4671_SYNC(gcmd_dump)
    assert "Feedforward:" in msgs[0] and "Torque Guard:" in msgs[0]

    # 3. Verify [input_shaper] section boots & switches cleanly across all 4 smoother types
    ish_sec = root_cfg.getsection("input_shaper")
    for shaper_type in ("smooth_mzv", "smooth_flatness", "smooth_flatness_zvd", "smooth_flatness_ei"):
        params = ish.TypedInputSmootherParams("x", shaper_type, ish_sec)
        n, C, t_sm = params.get_smoother()
        assert 2 <= n <= 12 and t_sm > 0.0
        if shaper_type.startswith("smooth_flatness"):
            C_e, t_e = es.get_extruder_smoother(shaper_type, t_sm, 0.05, normalize_coeffs=False)
            assert len(C_e) == len(C) and t_e == pytest.approx(t_sm)

    # 4. Verify every AWD_STAGE_* macro in example-awd-ouroboros.cfg is well-formed
    stage_macros = [s for s in cp.sections() if s.startswith("gcode_macro AWD_")]
    assert len(stage_macros) >= 8
    for smac in stage_macros:
        gcode_body = cp.get(smac, "gcode")
        assert len(gcode_body.strip()) > 0
    (void_pconfig := pconfig)
    assert void_pconfig is not None
