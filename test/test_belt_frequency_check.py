"""Tests for ``klippy/extras/belt_frequency_check.py`` including
two-point chamber-temperature drift calibration (``fit_freq_temp_coeff``
and ``BELT_TEMP_CALIBRATE``).
"""

import importlib
import pathlib
import sys
import types

import pytest

REPO = pathlib.Path(__file__).parents[1]
KLIPPY_DIR = str(REPO / "klippy")


def _import_extras(mod_name):
    if KLIPPY_DIR not in sys.path:
        sys.path.insert(0, KLIPPY_DIR)
    return importlib.import_module("extras." + mod_name)


class _FakeGcmdError(Exception):
    pass


class _FakeGcmd:
    error = _FakeGcmdError

    def __init__(self, **params):
        self.params = {k.upper(): v for k, v in params.items()}
        self.messages = []

    def get(self, name, default=None):
        return self.params.get(name, default)

    def get_int(self, name, default=None, minval=None, maxval=None):
        val = self.params.get(name, default)
        if val is None:
            return None
        ival = int(val)
        if minval is not None and ival < minval:
            raise _FakeGcmdError("%s below minval" % (name,))
        if maxval is not None and ival > maxval:
            raise _FakeGcmdError("%s above maxval" % (name,))
        return ival

    def get_float(self, name, default=None, above=None, minval=None, maxval=None):
        val = self.params.get(name, default)
        if val is None:
            return None
        fval = float(val)
        if above is not None and fval <= above:
            raise _FakeGcmdError("%s must be > %s" % (name, above))
        return fval

    def respond_info(self, msg):
        self.messages.append(msg)


class _FakeConfig:
    error = type("ConfigError", (Exception,), {})

    def __init__(self, printer, vals, name="belt_frequency_check"):
        self._p = printer
        self._v = dict(vals)
        self._name = name

    def get_printer(self):
        return self._p

    def get_name(self):
        return self._name

    def get(self, key, default=None):
        return self._v.get(key, default)

    def getfloat(self, key, default=None, minval=None, maxval=None, above=None):
        val = self._v.get(key, default)
        return None if val is None else float(val)

    def getfloatlist(self, key, default=None, count=None):
        return self._v.get(key, default)

    def getchoice(self, key, choices, default=None):
        val = self._v.get(key, default)
        return choices[val]


# ---------------------------------------------------------------------------
# Pure math helpers
# ---------------------------------------------------------------------------


def test_fit_freq_temp_coeff_and_projection():
    bfc = _import_extras("belt_frequency_check")
    bfm = _import_extras("belt_frequency_map")

    # 100 Hz @ 25 C -> 94 Hz @ 65 C => -6% / 40 C = -0.0015 /C
    alpha = bfc.fit_freq_temp_coeff(25.0, 100.0, 65.0, 94.0)
    assert alpha == pytest.approx(-0.0015)
    assert bfc.project_temp_shift_pct(alpha) == pytest.approx(-6.0)
    # Round-trip identity with belt_frequency_map.calc_temp_freq_scale
    scale = bfm.calc_temp_freq_scale(65.0, 25.0, alpha)
    assert 100.0 * scale == pytest.approx(94.0)

    # Exact minimum delta-T = 10.0 C is accepted
    alpha_10 = bfc.fit_freq_temp_coeff(25.0, 120.0, 35.0, 118.2)
    assert alpha_10 == pytest.approx((118.2 / 120.0 - 1.0) / 10.0)

    # Positive thermal slope (e.g. steel frame expansion tensioning belts) works too
    alpha_pos = bfc.fit_freq_temp_coeff(20.0, 100.0, 60.0, 102.0)
    assert alpha_pos == pytest.approx(0.0005)
    assert bfc.project_temp_shift_pct(alpha_pos) == pytest.approx(2.0)


@pytest.mark.parametrize("tc,fc,th,fh,needle", [
    (25.0, 100.0, 34.9, 98.0, "below minimum"),
    (25.0, 100.0, 25.0, 100.0, "below minimum"),
    (65.0, 94.0, 25.0, 100.0, "below minimum"),
    (25.0, 0.0, 65.0, 94.0, "positive"),
    (25.0, 100.0, 65.0, -10.0, "positive"),
    (float("nan"), 100.0, 65.0, 94.0, "finite"),
])
def test_fit_freq_temp_coeff_validation(tc, fc, th, fh, needle):
    bfc = _import_extras("belt_frequency_check")
    with pytest.raises(ValueError, match=needle):
        bfc.fit_freq_temp_coeff(tc, fc, th, fh)


# ---------------------------------------------------------------------------
# BELT_TEMP_CALIBRATE command flows (interactive + direct + APPLY/SAVE)
# ---------------------------------------------------------------------------


def _make_rig(peaks=None, sensor_temp=25.0):
    bfc = _import_extras("belt_frequency_check")
    bfm = _import_extras("belt_frequency_map")

    gcode_cmds = {}
    gcode = types.SimpleNamespace(
        register_command=lambda name, fn, desc=None: gcode_cmds.__setitem__(name, fn)
    )
    saved = {}
    configfile = types.SimpleNamespace(
        set=lambda section, opt, val: saved.__setitem__((section, opt), val)
    )
    refreshes = []
    input_shaper = types.SimpleNamespace(
        get_shapers=lambda: [],
        refresh_stretch_map=lambda blend_time=None: (refreshes.append(blend_time) or True),
    )
    sensor = types.SimpleNamespace(
        temp=sensor_temp,
        get_temp=lambda t: (sensor.temp, 0.0),
    )
    objects = {
        "gcode": gcode,
        "configfile": configfile,
        "input_shaper": input_shaper,
        "temperature_sensor chamber": sensor,
    }
    printer = types.SimpleNamespace(
        lookup_object=lambda name, default=None: objects.get(name, default),
        get_reactor=lambda: types.SimpleNamespace(monotonic=lambda: 1.0),
    )
    bmap = bfm.load_config(_FakeConfig(printer, {
        "x_points": [30.0, 270.0],
        "y_points": [30.0, 270.0],
        "freq_x": [130.0, 126.0, 130.0, 126.0],
        "freq_y": [102.0, 98.0, 102.0, 98.0],
        "chamber_sensor": "temperature_sensor chamber",
        "reference_temp": 25.0,
    }, name="belt_frequency_map"))
    objects["belt_frequency_map"] = bmap

    check = bfc.load_config(_FakeConfig(printer, {
        "reference_freq_x": 128.0,
        "reference_freq_y": 100.0,
    }, name="belt_frequency_check"))

    sweeps = []
    peak_queue = list(peaks or [])

    def fake_measure(gcmd, axis, f_lo, f_hi):
        sweeps.append((axis.get_name(), f_lo, f_hi))
        return peak_queue.pop(0)

    check._measure_peak = fake_measure
    return check, bmap, sensor, saved, sweeps, refreshes, gcode_cmds


def test_belt_temp_calibrate_two_stage_interactive_flow():
    # Cold @ 25 C: X=128.0 Hz, Y=100.0 Hz; Hot @ 65 C: X=120.32 Hz (-6%), Y=92.0 Hz (-8%)
    check, bmap, sensor, saved, sweeps, refreshes, cmds = _make_rig(
        peaks=[128.0, 100.0, 120.32, 92.0], sensor_temp=25.0
    )
    assert "BELT_TEMP_CALIBRATE" in cmds

    # STAGE=HOT before STAGE=COLD fails cleanly without sweeping
    with pytest.raises(_FakeGcmdError, match="STAGE=COLD"):
        check.cmd_BELT_TEMP_CALIBRATE(_FakeGcmd(STAGE="HOT"))
    assert sweeps == []

    # STAGE=COLD reads chamber_sensor (25 C) and sweeps X and Y
    gcmd_cold = _FakeGcmd(STAGE="COLD")
    check.cmd_BELT_TEMP_CALIBRATE(gcmd_cold)
    assert [s[0] for s in sweeps] == ["x", "y"]
    assert check.temp_cal_cold["x"] == (pytest.approx(25.0), pytest.approx(128.0))
    assert check.temp_cal_cold["y"] == (pytest.approx(25.0), pytest.approx(100.0))

    # STAGE=HOT with delta-T < 10 C (32 C -> dT=7 C) aborts BEFORE sweeping!
    sensor.temp = 32.0
    with pytest.raises(_FakeGcmdError, match="below minimum 10.0 C"):
        check.cmd_BELT_TEMP_CALIBRATE(_FakeGcmd(STAGE="HOT"))
    assert len(sweeps) == 2  # no extra sweep performed

    # Heat soak to 65 C -> STAGE=HOT with APPLY=1 SAVE=1
    sensor.temp = 65.0
    gcmd_hot = _FakeGcmd(STAGE="HOT", APPLY=1, SAVE=1)
    check.cmd_BELT_TEMP_CALIBRATE(gcmd_hot)
    assert [s[0] for s in sweeps] == ["x", "y", "x", "y"]

    st = check.get_status(0.0)["temp_cal"]
    assert st["x"]["freq_temp_coeff"] == pytest.approx(-0.0015)
    assert st["x"]["projected_shift_25_65_pct"] == pytest.approx(-6.0)
    assert st["y"]["freq_temp_coeff"] == pytest.approx(-0.0020)
    assert st["y"]["projected_shift_25_65_pct"] == pytest.approx(-8.0)

    # Report contains projected 25->65 C shift and config snippet
    joined = "\n".join(gcmd_hot.messages)
    assert "projected 25->65 C shift: -6.00%" in joined
    assert "projected 25->65 C shift: -8.00%" in joined
    assert "[belt_frequency_map]" in joined

    # APPLY=1 updated live belt_frequency_map and refreshed input_shaper
    assert bmap.freq_temp_coeff["x"] == pytest.approx(-0.0015)
    assert bmap.freq_temp_coeff["y"] == pytest.approx(-0.0020)
    assert bmap.current_temp == pytest.approx(65.0)
    assert bmap.get_temp_scale("x") == pytest.approx(0.94)
    assert bmap.get_temp_scale("y") == pytest.approx(0.92)
    assert len(refreshes) == 1

    # SAVE=1 wrote both coefficients to [belt_frequency_map]
    assert saved[("belt_frequency_map", "freq_temp_coeff_x")] == "-0.001500"
    assert saved[("belt_frequency_map", "freq_temp_coeff_y")] == "-0.002000"


def test_belt_temp_calibrate_direct_mode_and_error_cases():
    check, bmap, _, saved, sweeps, refreshes, _ = _make_rig()

    # Single-axis direct fit (no sweep!) with APPLY=1
    gcmd = _FakeGcmd(
        AXIS="X", T_COLD=25.0, F_COLD=130.0, T_HOT=65.0, F_HOT=122.2, APPLY=1
    )
    check.cmd_BELT_TEMP_CALIBRATE(gcmd)
    assert sweeps == []
    assert bmap.freq_temp_coeff["x"] == pytest.approx(-0.0015)
    assert bmap.freq_temp_coeff["y"] == pytest.approx(0.0)
    assert bmap.get_temp_scale("x") == pytest.approx(0.94)
    assert len(refreshes) == 1

    # Direct dual-axis fit without APPLY=1 does not mutate live map
    gcmd_both = _FakeGcmd(
        T_COLD=25.0, T_HOT=65.0,
        F_COLD_X=130.0, F_HOT_X=124.8,
        F_COLD_Y=100.0, F_HOT_Y=94.0,
    )
    check.cmd_BELT_TEMP_CALIBRATE(gcmd_both)
    assert check.get_status(0.0)["temp_cal"]["x"]["freq_temp_coeff"] == pytest.approx(-0.0010)
    assert check.get_status(0.0)["temp_cal"]["y"]["freq_temp_coeff"] == pytest.approx(-0.0015)
    assert bmap.freq_temp_coeff["y"] == pytest.approx(0.0)  # unchanged without APPLY=1

    # Rejects delta-T < 10 C in direct mode
    with pytest.raises(_FakeGcmdError, match="below minimum"):
        check.cmd_BELT_TEMP_CALIBRATE(_FakeGcmd(
            AXIS="X", T_COLD=25.0, F_COLD=130.0, T_HOT=30.0, F_HOT=128.0
        ))

    # Rejects ambiguous F_COLD/F_HOT without AXIS=
    with pytest.raises(_FakeGcmdError, match="AXIS=X or AXIS=Y"):
        check.cmd_BELT_TEMP_CALIBRATE(_FakeGcmd(
            T_COLD=25.0, F_COLD=130.0, T_HOT=65.0, F_HOT=122.2
        ))

    # Rejects missing parameters
    with pytest.raises(_FakeGcmdError, match="STAGE=COLD"):
        check.cmd_BELT_TEMP_CALIBRATE(_FakeGcmd())
