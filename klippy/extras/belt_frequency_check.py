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
# Minimum temperature separation (deg C) required for two-point thermal fit
MIN_TEMP_CALIBRATE_DELTA_C = 10.0
# Reference temperatures for projected thermal shift report (PLA vs ABS/ASA)
PROJECTED_COLD_TEMP_C = 25.0
PROJECTED_HOT_TEMP_C = 65.0
# Sanity bound on |alpha_T| (5%/C matches belt_frequency_map.MAX_TEMP_COEFF_ABS)
MAX_TEMP_COEFF_ABS = 0.05


def fit_freq_temp_coeff(t_cold, f_cold, t_hot, f_hot,
                        min_delta_t=MIN_TEMP_CALIBRATE_DELTA_C):
    """Fit fractional belt frequency temperature coefficient alpha_T (1/deg C).

    Given a cold measurement ``(t_cold, f_cold)`` and a heat-soaked measurement
    ``(t_hot, f_hot)`` with ``t_hot - t_cold >= min_delta_t`` (default 10 C)::

        alpha_T = (f_hot / f_cold - 1.0) / (t_hot - t_cold)

    Matches ``f_b(T) = f_b(T_ref) * (1 + alpha_T * (T - T_ref))``.
    """
    tc, fc = float(t_cold), float(f_cold)
    th, fh = float(t_hot), float(f_hot)
    md = float(min_delta_t)
    if not all(math.isfinite(v) for v in (tc, fc, th, fh, md)):
        raise ValueError("temperatures and frequencies must be finite")
    if fc <= 0.0 or fh <= 0.0:
        raise ValueError("belt frequencies must be positive")
    if md <= 0.0:
        raise ValueError("min_delta_t must be positive")
    delta_t = th - tc
    if delta_t < md:
        raise ValueError(
            "temperature delta %.1f C is below minimum %.1f C "
            "(t_hot must exceed t_cold by at least %.1f C)"
            % (delta_t, md, md))
    return (fh / fc - 1.0) / delta_t


def project_temp_shift_pct(coeff, t_from=PROJECTED_COLD_TEMP_C,
                           t_to=PROJECTED_HOT_TEMP_C):
    """Projected percentage frequency shift from ``t_from`` to ``t_to``."""
    return float(coeff) * (float(t_to) - float(t_from)) * 100.0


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
        self.temp_cal_cold = {"x": None, "y": None}
        self.last_temp_cal = {"x": None, "y": None}
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command(
            "BELT_FREQUENCY_CHECK",
            self.cmd_BELT_FREQUENCY_CHECK,
            desc=self.cmd_BELT_FREQUENCY_CHECK_help,
        )
        gcode.register_command(
            "BELT_TEMP_CALIBRATE",
            self.cmd_BELT_TEMP_CALIBRATE,
            desc=self.cmd_BELT_TEMP_CALIBRATE_help,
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

    def _resolve_chamber_temp(self, gcmd, param="TEMP"):
        temp = gcmd.get_float(param, None)
        if temp is not None:
            temp_f = float(temp)
            if not math.isfinite(temp_f) or not (-50.0 <= temp_f <= 200.0):
                raise gcmd.error(
                    "%s must be a finite temperature in [-50, 200] C"
                    % (param,))
            return temp_f
        belt_map = self.printer.lookup_object("belt_frequency_map", None)
        read_fn = getattr(belt_map, "read_chamber_temp", None)
        if read_fn is None:
            raise gcmd.error(
                "No %s specified and no [belt_frequency_map] chamber_sensor "
                "available; pass %s=<degC> or configure chamber_sensor."
                % (param, param))
        try:
            return read_fn()
        except ValueError as exc:
            raise gcmd.error(str(exc))

    def _search_center(self, gcmd, axis_name):
        center = gcmd.get_float("FREQ", None, above=0.0)
        if center:
            return center, SAVE_SWEEP_SPAN
        reference = self.reference.get(axis_name)
        if reference:
            return reference, self.sweep_span
        _, shaper_freq = self._active_shaper(axis_name)
        if shaper_freq:
            return shaper_freq, SAVE_SWEEP_SPAN
        belt_map = self.printer.lookup_object("belt_frequency_map", None)
        get_mid = getattr(belt_map, "get_mid_freq", None)
        if get_mid is not None:
            return get_mid(axis_name), SAVE_SWEEP_SPAN
        raise gcmd.error(
            "No frequency to search around on the %s axis: configure an "
            "input shaper, run BELT_FREQUENCY_CHECK SAVE=1, or pass FREQ=<Hz>"
            % (axis_name.upper(),))

    cmd_BELT_TEMP_CALIBRATE_help = (
        "Two-point chamber-temperature belt-frequency drift calibration "
        "(STAGE=COLD then STAGE=HOT, or direct T_COLD/F_COLD/T_HOT/F_HOT)")

    def cmd_BELT_TEMP_CALIBRATE(self, gcmd):
        axis_param = gcmd.get("AXIS", None)
        if axis_param is None:
            axis_names = ["x", "y"]
        elif axis_param.lower() in ("x", "y"):
            axis_names = [axis_param.lower()]
        else:
            raise gcmd.error("Unsupported axis '%s'" % (axis_param,))
        stage = gcmd.get("STAGE", None)
        if stage is not None:
            stage = stage.strip().upper()
            if stage not in ("COLD", "HOT"):
                raise gcmd.error("STAGE must be COLD or HOT")
        apply_live = gcmd.get_int("APPLY", 0, minval=0, maxval=1)
        save_cfg = gcmd.get_int("SAVE", 0, minval=0, maxval=1)

        if not hasattr(self, "temp_cal_cold") or self.temp_cal_cold is None:
            self.temp_cal_cold = {"x": None, "y": None}
        if not hasattr(self, "last_temp_cal") or self.last_temp_cal is None:
            self.last_temp_cal = {"x": None, "y": None}

        # Mode 1: Record cold baseline measurement via accelerometer sweep
        if stage == "COLD":
            t_cold = self._resolve_chamber_temp(gcmd, "TEMP")
            for axis_name in axis_names:
                center, span = self._search_center(gcmd, axis_name)
                f_lo, f_hi = center * (1.0 - span), center * (1.0 + span)
                gcmd.respond_info(
                    "Belt temp calibrate (COLD @ %.1f C), %s axis: "
                    "sweeping %.0f-%.0f Hz"
                    % (t_cold, axis_name.upper(), f_lo, f_hi))
                peak = self._measure_peak(
                    gcmd, TestAxis(axis_name), f_lo, f_hi)
                if peak is None:
                    raise gcmd.error(
                        "Belt temp calibrate (COLD), %s axis: no resonance "
                        "peak inside %.0f-%.0f Hz."
                        % (axis_name.upper(), f_lo, f_hi))
                self.temp_cal_cold[axis_name] = (t_cold, peak)
                gcmd.respond_info(
                    "Belt temp calibrate (COLD), %s axis: %.1f Hz at %.1f C"
                    % (axis_name.upper(), peak, t_cold))
            gcmd.respond_info(
                "Cold baseline recorded. Heat-soak the chamber by at least "
                "%.0f C, then run BELT_TEMP_CALIBRATE STAGE=HOT%s."
                % (MIN_TEMP_CALIBRATE_DELTA_C,
                   "" if axis_param is None
                   else " AXIS=" + axis_param.upper()))
            return

        # Gather (t_cold, f_cold, t_hot, f_hot) pairs either from STAGE=HOT
        # or from direct numeric parameters.
        pairs = {}
        if stage == "HOT":
            t_hot = self._resolve_chamber_temp(gcmd, "TEMP")
            # Validate all cold baselines and minimum delta-T before sweeping
            for axis_name in axis_names:
                cold = self.temp_cal_cold.get(axis_name)
                if cold is None:
                    raise gcmd.error(
                        "No cold baseline recorded for %s axis. Run "
                        "BELT_TEMP_CALIBRATE STAGE=COLD first."
                        % (axis_name.upper(),))
                t_cold, _ = cold
                if (t_hot - t_cold) < MIN_TEMP_CALIBRATE_DELTA_C:
                    raise gcmd.error(
                        "Temperature delta %.1f C (%.1f -> %.1f C) on %s axis "
                        "is below minimum %.1f C. Heat-soak further before "
                        "running STAGE=HOT."
                        % (t_hot - t_cold, t_cold, t_hot,
                           axis_name.upper(), MIN_TEMP_CALIBRATE_DELTA_C))
            for axis_name in axis_names:
                t_cold, f_cold = self.temp_cal_cold[axis_name]
                f_lo = f_cold * (1.0 - self.sweep_span)
                f_hi = f_cold * (1.0 + self.sweep_span)
                gcmd.respond_info(
                    "Belt temp calibrate (HOT @ %.1f C), %s axis: "
                    "sweeping %.0f-%.0f Hz"
                    % (t_hot, axis_name.upper(), f_lo, f_hi))
                f_hot = self._measure_peak(
                    gcmd, TestAxis(axis_name), f_lo, f_hi)
                if f_hot is None:
                    raise gcmd.error(
                        "Belt temp calibrate (HOT), %s axis: no resonance "
                        "peak inside %.0f-%.0f Hz."
                        % (axis_name.upper(), f_lo, f_hi))
                pairs[axis_name] = (t_cold, f_cold, t_hot, f_hot)
        else:
            t_cold = gcmd.get_float("T_COLD", None)
            t_hot = gcmd.get_float("T_HOT", None)
            if t_cold is None or t_hot is None:
                raise gcmd.error(
                    "Specify STAGE=COLD / STAGE=HOT for live sweeps, or "
                    "T_COLD=<C> T_HOT=<C> with F_COLD/F_HOT (or "
                    "F_COLD_X/F_HOT_X, F_COLD_Y/F_HOT_Y).")
            f_cold_single = gcmd.get_float("F_COLD", None, above=0.0)
            f_hot_single = gcmd.get_float("F_HOT", None, above=0.0)
            if (f_cold_single is not None or f_hot_single is not None):
                if len(axis_names) != 1:
                    raise gcmd.error(
                        "Pass AXIS=X or AXIS=Y when using F_COLD/F_HOT, or "
                        "use F_COLD_X/F_HOT_X and F_COLD_Y/F_HOT_Y.")
                if f_cold_single is None or f_hot_single is None:
                    raise gcmd.error("Both F_COLD and F_HOT are required.")
                pairs[axis_names[0]] = (
                    t_cold, f_cold_single, t_hot, f_hot_single)
            else:
                for axis_name in axis_names:
                    suffix = "_" + axis_name.upper()
                    fc = gcmd.get_float("F_COLD" + suffix, None, above=0.0)
                    fh = gcmd.get_float("F_HOT" + suffix, None, above=0.0)
                    if fc is None and fh is None:
                        continue
                    if fc is None or fh is None:
                        raise gcmd.error(
                            "Both F_COLD%s and F_HOT%s are required."
                            % (suffix, suffix))
                    pairs[axis_name] = (t_cold, fc, t_hot, fh)
                if not pairs:
                    raise gcmd.error(
                        "Provide F_COLD/F_HOT (with AXIS=X|Y) or "
                        "F_COLD_X/F_HOT_X and/or F_COLD_Y/F_HOT_Y.")

        fitted = {}
        for axis_name, (tc, fc, th, fh) in pairs.items():
            try:
                coeff = fit_freq_temp_coeff(tc, fc, th, fh)
            except ValueError as exc:
                raise gcmd.error(
                    "Belt temp calibrate, %s axis: %s"
                    % (axis_name.upper(), exc))
            if abs(coeff) > MAX_TEMP_COEFF_ABS:
                raise gcmd.error(
                    "Belt temp calibrate, %s axis: fitted coeff %.6f /C "
                    "exceeds sanity bound +/-%.3f /C"
                    % (axis_name.upper(), coeff, MAX_TEMP_COEFF_ABS))
            proj_pct = project_temp_shift_pct(
                coeff, PROJECTED_COLD_TEMP_C, PROJECTED_HOT_TEMP_C)
            rec = {
                "t_cold": tc,
                "f_cold": fc,
                "t_hot": th,
                "f_hot": fh,
                "delta_t": th - tc,
                "freq_temp_coeff": coeff,
                "projected_shift_25_65_pct": proj_pct,
            }
            fitted[axis_name] = rec
            self.last_temp_cal[axis_name] = rec
            gcmd.respond_info(
                "Belt temp calibrate, %s axis: %.1f Hz @ %.1f C -> %.1f Hz "
                "@ %.1f C (dT=%.1f C): freq_temp_coeff_%s = %.6f /C "
                "(%+.3f%%/C), projected %.0f->%.0f C shift: %+.2f%%."
                % (axis_name.upper(), fc, tc, fh, th, th - tc,
                   axis_name, coeff, coeff * 100.0,
                   PROJECTED_COLD_TEMP_C, PROJECTED_HOT_TEMP_C, proj_pct))

        cfg_lines = ["[belt_frequency_map]"]
        for axis_name in ("x", "y"):
            if axis_name in fitted:
                cfg_lines.append(
                    "freq_temp_coeff_%s: %.6f"
                    % (axis_name, fitted[axis_name]["freq_temp_coeff"]))
        gcmd.respond_info("\n".join(cfg_lines))

        if apply_live:
            belt_map = self.printer.lookup_object("belt_frequency_map", None)
            if belt_map is None:
                raise gcmd.error(
                    "BELT_TEMP_CALIBRATE APPLY=1 requires a "
                    "[belt_frequency_map] section")
            cx = (fitted["x"]["freq_temp_coeff"] if "x" in fitted else None)
            cy = (fitted["y"]["freq_temp_coeff"] if "y" in fitted else None)
            belt_map.set_temp_coeffs(coeff_x=cx, coeff_y=cy)
            apply_temp = next(iter(fitted.values()))["t_hot"]
            _, refreshed = belt_map.apply_temperature_update(
                apply_temp, force=True)
            gcmd.respond_info(
                "Applied thermal coefficients live to [belt_frequency_map] "
                "at %.1f C (input_shaper stretch map %s)."
                % (apply_temp, "refreshed" if refreshed else "unchanged"))

        if save_cfg:
            belt_map = self.printer.lookup_object("belt_frequency_map", None)
            if belt_map is None:
                raise gcmd.error(
                    "BELT_TEMP_CALIBRATE SAVE=1 requires a "
                    "[belt_frequency_map] section")
            configfile = self.printer.lookup_object("configfile")
            for axis_name, rec in fitted.items():
                configfile.set(
                    "belt_frequency_map",
                    "freq_temp_coeff_" + axis_name,
                    "%.6f" % (rec["freq_temp_coeff"],))
            gcmd.respond_info(
                "The SAVE_CONFIG command will store the calibrated "
                "freq_temp_coeff values in [belt_frequency_map].")

    def get_status(self, eventtime):
        return {
            "x": self.last_result["x"],
            "y": self.last_result["y"],
            "reference_freq_x": self.reference["x"],
            "reference_freq_y": self.reference["y"],
            "temp_cal": dict(getattr(
                self, "last_temp_cal", {"x": None, "y": None})),
        }


def load_config(config):
    return BeltFrequencyCheck(config)
