# Pre-print belt frequency drift check
#
# An input shaper, and an inverse-model ("differential flatness") smoother in
# particular, is only as good as the belt frequency it was tuned to. Belt
# tension and temperature move that frequency between prints. This module
# measures the resonance peak with a short sweep around a stored reference
# and compares the drift with what the active shaper is designed to absorb.
#
# The reference is the peak this same sweep measured when the machine was
# tuned (BELT_FREQUENCY_CHECK SAVE=1). It is deliberately not the configured
# shaper frequency: on a closed-loop drive the measured peak is the coupled
# servo+belt mode, which reads lower than the locked-rotor frequency the
# smooth_flatness* smoothers are tuned to. Drift is therefore judged as a
# ratio of two measurements taken the same way.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import math

from . import shaper_calibrate, shaper_defs
from .resonance_tester import TestAxis

# Allowed drift for shapers without a documented robust band
DEFAULT_ROBUST_BAND = 0.05
# Sweep half-width used to find the peak the first time (SAVE=1)
SAVE_SWEEP_SPAN = 0.40


def interpolate_peak(freqs, psd, f_lo, f_hi):
    """Frequency of the largest PSD peak inside [f_lo, f_hi].

    Refined with a parabola through the logarithm of the three bins around
    the maximum, which resolves a lightly damped peak to a fraction of a
    bin. Returns None when no bin falls inside the band or when the maximum
    sits on the first or last bin of the band: the resonance is then outside
    the sweep and its frequency is unknown.
    """
    idx = [i for i in range(len(freqs)) if f_lo <= freqs[i] <= f_hi]
    if len(idx) < 3:
        return None
    best = max(idx, key=lambda i: psd[i])
    if best == idx[0] or best == idx[-1]:
        return None
    y0, y1, y2 = (float(psd[best - 1]), float(psd[best]), float(psd[best + 1]))
    if min(y0, y1, y2) <= 0.0:
        return float(freqs[best])
    l0, l1, l2 = math.log(y0), math.log(y1), math.log(y2)
    denom = l0 - 2.0 * l1 + l2
    if denom >= 0.0:
        return float(freqs[best])
    offset = 0.5 * (l0 - l2) / denom
    offset = max(-0.5, min(0.5, offset))
    step = float(freqs[best + 1]) - float(freqs[best])
    return float(freqs[best]) + offset * step


def calc_allowed_drift(robust_band, bed_frequency_spread, min_allowed_drift):
    """Belt frequency drift (+/- fraction) the shaper can still absorb.

    The shaper's robust band has to cover the frequency spread across the
    bed first; what is left over is the room for drift. Never less than
    ``min_allowed_drift``, which is about the repeatability of the
    measurement itself.
    """
    return max(float(min_allowed_drift),
               float(robust_band) - float(bed_frequency_spread))


def judge_drift(measured, reference, allowed_drift, warn_fraction):
    """Return (drift, verdict): drift as a signed fraction of the reference
    and verdict one of "ok", "warn" or "fail"."""
    drift = float(measured) / float(reference) - 1.0
    if abs(drift) > allowed_drift:
        return drift, "fail"
    if abs(drift) > allowed_drift * warn_fraction:
        return drift, "warn"
    return drift, "ok"


class BeltFrequencyCheck:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.name = config.get_name()
        self.reference = {
            "x": config.getfloat("reference_freq_x", None, above=0.0),
            "y": config.getfloat("reference_freq_y", None, above=0.0),
        }
        self.allowed_drift_cfg = {
            "x": config.getfloat("allowed_drift_x", None, above=0.0,
                                 maxval=0.5),
            "y": config.getfloat("allowed_drift_y", None, above=0.0,
                                 maxval=0.5),
        }
        self.bed_frequency_spread = config.getfloat(
            "bed_frequency_spread", 0.0, minval=0.0, maxval=0.5)
        self.min_allowed_drift = config.getfloat(
            "min_allowed_drift", 0.02, above=0.0, maxval=0.5)
        self.warn_fraction = config.getfloat(
            "warn_fraction", 0.5, above=0.0, maxval=1.0)
        self.sweep_span = config.getfloat(
            "sweep_span", 0.25, minval=0.05, maxval=0.5)
        self.hz_per_sec = config.getfloat(
            "hz_per_sec", 4.0, above=0.0, maxval=10.0)
        self.accel_per_hz = config.getfloat("accel_per_hz", None, above=0.0)
        self.test_point = config.getfloatlist("test_point", None, count=3)
        self.on_fail = config.getchoice(
            "on_fail", {"error": "error", "warn": "warn"}, "error")
        self.last_result = {"x": None, "y": None}
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command(
            "BELT_FREQUENCY_CHECK",
            self.cmd_BELT_FREQUENCY_CHECK,
            desc=self.cmd_BELT_FREQUENCY_CHECK_help,
        )

    # ------------------------------------------------------------------
    def _active_shaper(self, axis_name):
        """(type, freq) of the active shaper on an axis, or (None, None)."""
        input_shaper = self.printer.lookup_object("input_shaper", None)
        get_shapers = getattr(input_shaper, "get_shapers", None)
        if get_shapers is None:
            return None, None
        for shaper in get_shapers():
            if shaper.get_axis() != axis_name:
                continue
            status = shaper.params.get_status()
            freq = status.get("smoother_freq", status.get("shaper_freq"))
            try:
                freq = float(freq)
            except (TypeError, ValueError):
                freq = None
            return shaper.get_type(), (freq if freq else None)
        return None, None

    def _allowed_drift(self, axis_name, shaper_type):
        """(allowed_drift, robust_band or None when set by the user)."""
        cfg = self.allowed_drift_cfg[axis_name]
        if cfg is not None:
            return cfg, None
        band = shaper_defs.SMOOTHER_ROBUST_BAND.get(
            shaper_type, DEFAULT_ROBUST_BAND)
        return (calc_allowed_drift(band, self.bed_frequency_spread,
                                   self.min_allowed_drift), band)

    def _measure_peak(self, gcmd, axis, f_lo, f_hi):
        """Run a short sweep over [f_lo, f_hi] and return the peak (Hz)."""
        tester = self.printer.lookup_object("resonance_tester", None)
        if tester is None:
            raise gcmd.error(
                "BELT_FREQUENCY_CHECK requires a [resonance_tester] section")
        toolhead = self.printer.lookup_object("toolhead")
        gen = tester.generator
        vib = gen.vibration_generator
        saved = (vib.freq_start, vib.freq_end, vib.test_accel_per_hz,
                 vib.test_hz_per_sec, gen.test_sweeping_accel,
                 gen.test_sweeping_period)
        helper = shaper_calibrate.ShaperCalibrate(self.printer)
        clients = []
        try:
            vib.freq_start = f_lo
            vib.freq_end = f_hi
            vib.test_accel_per_hz = (
                self.accel_per_hz if self.accel_per_hz is not None
                else vib.accel_per_hz)
            vib.test_hz_per_sec = self.hz_per_sec
            # A plain frequency sweep: the slow superimposed sweep only adds
            # time and low-frequency content to a narrow-band measurement
            gen.test_sweeping_period = 0.0
            test_seq = gen.gen_test()

            point = self.test_point or tester.probe_points[0]
            toolhead.manual_move(list(point), tester.move_speed)
            toolhead.wait_moves()
            toolhead.dwell(0.500)
            for chip_axis, chip in tester.accel_chips:
                if axis.matches(chip_axis):
                    clients.append((chip.start_internal_client(), chip.name))
            if not clients:
                raise gcmd.error(
                    "No accelerometer configured for the %s axis"
                    % (axis.get_name(),))
            tester.executor.run_test(test_seq, axis, gcmd)
        finally:
            for aclient, _ in clients:
                aclient.finish_measurements()
            (vib.freq_start, vib.freq_end, vib.test_accel_per_hz,
             vib.test_hz_per_sec, gen.test_sweeping_accel,
             gen.test_sweeping_period) = saved

        data = None
        for aclient, chip_name in clients:
            if not aclient.has_valid_samples():
                raise gcmd.error(
                    "accelerometer '%s' measured no data" % (chip_name,))
            new_data = helper.process_accelerometer_data(aclient)
            if data is None:
                data = new_data
            else:
                data.add_data(new_data)
        data.normalize_to_frequencies()
        return interpolate_peak(data.freq_bins, data.psd_sum, f_lo, f_hi)

    # ------------------------------------------------------------------
    cmd_BELT_FREQUENCY_CHECK_help = (
        "Measure the belt resonance peak and compare its drift from the "
        "stored reference with what the active input shaper can absorb"
    )

    def cmd_BELT_FREQUENCY_CHECK(self, gcmd):
        axis_param = gcmd.get("AXIS", None)
        if axis_param is None:
            axis_names = ["x", "y"]
        elif axis_param.lower() in ("x", "y"):
            axis_names = [axis_param.lower()]
        else:
            raise gcmd.error("Unsupported axis '%s'" % (axis_param,))
        save = gcmd.get_int("SAVE", 0, minval=0, maxval=1)
        on_fail = gcmd.get("ON_FAIL", self.on_fail).lower()
        if on_fail not in ("error", "warn"):
            raise gcmd.error("ON_FAIL must be ERROR or WARN")

        failures = []
        for axis_name in axis_names:
            shaper_type, shaper_freq = self._active_shaper(axis_name)
            reference = self.reference[axis_name]
            if save:
                center = gcmd.get_float("FREQ", None, above=0.0)
                center = center or reference or shaper_freq
                if not center:
                    raise gcmd.error(
                        "No frequency to search around on the %s axis: "
                        "configure an input shaper or pass FREQ=<Hz>"
                        % (axis_name.upper(),))
                span = SAVE_SWEEP_SPAN
            else:
                if reference is None:
                    raise gcmd.error(
                        "No reference frequency for the %s axis. Run "
                        "BELT_FREQUENCY_CHECK SAVE=1 on the tuned machine, "
                        "then SAVE_CONFIG." % (axis_name.upper(),))
                center = reference
                span = self.sweep_span
            f_lo, f_hi = center * (1.0 - span), center * (1.0 + span)
            gcmd.respond_info(
                "Belt frequency check, %s axis: sweeping %.0f-%.0f Hz"
                % (axis_name.upper(), f_lo, f_hi))
            peak = self._measure_peak(gcmd, TestAxis(axis_name), f_lo, f_hi)
            if peak is None:
                msg = ("Belt frequency check, %s axis: no resonance peak "
                       "inside %.0f-%.0f Hz. The belt frequency has moved "
                       "out of the sweep or the measurement failed."
                       % (axis_name.upper(), f_lo, f_hi))
                self.last_result[axis_name] = {
                    "measured_freq": None, "reference_freq": reference,
                    "drift": None, "allowed_drift": None, "verdict": "fail"}
                if save:
                    raise gcmd.error(msg)
                failures.append(msg)
                gcmd.respond_info(msg)
                continue

            if save:
                self.reference[axis_name] = peak
                configfile = self.printer.lookup_object("configfile")
                configfile.set(self.name, "reference_freq_" + axis_name,
                               "%.1f" % (peak,))
                self.last_result[axis_name] = {
                    "measured_freq": peak, "reference_freq": peak,
                    "drift": 0.0, "allowed_drift": None, "verdict": "ok"}
                gcmd.respond_info(
                    "Belt frequency check, %s axis: reference set to "
                    "%.1f Hz" % (axis_name.upper(), peak))
                continue

            allowed, band = self._allowed_drift(axis_name, shaper_type)
            drift, verdict = judge_drift(
                peak, reference, allowed, self.warn_fraction)
            self.last_result[axis_name] = {
                "measured_freq": peak, "reference_freq": reference,
                "drift": drift, "allowed_drift": allowed, "verdict": verdict}
            if band is None:
                basis = "allowed_drift_%s" % (axis_name,)
            else:
                basis = ("%s absorbs +/-%.1f%%, bed spread uses %.1f%%"
                         % (shaper_type or "the active shaper", band * 100.0,
                            self.bed_frequency_spread * 100.0))
            msg = ("Belt frequency check, %s axis: measured %.1f Hz, "
                   "reference %.1f Hz, drift %+.1f%% (allowed +/-%.1f%%: "
                   "%s) - %s"
                   % (axis_name.upper(), peak, reference, drift * 100.0,
                      allowed * 100.0, basis, verdict.upper()))
            gcmd.respond_info(msg)
            if verdict == "fail":
                failures.append(msg)

        if save:
            gcmd.respond_info(
                "The SAVE_CONFIG command will store the reference "
                "frequencies in the printer config file.")
        if failures and on_fail == "error":
            raise gcmd.error(
                "Belt frequency drift is outside what the input shaper "
                "absorbs. Re-tension the belts or re-run the shaper "
                "calibration, then BELT_FREQUENCY_CHECK SAVE=1.\n"
                + "\n".join(failures))

    def get_status(self, eventtime):
        return {
            "x": self.last_result["x"],
            "y": self.last_result["y"],
            "reference_freq_x": self.reference["x"],
            "reference_freq_y": self.reference["y"],
        }


def load_config(config):
    return BeltFrequencyCheck(config)
