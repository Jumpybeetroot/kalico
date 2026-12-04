# Corner-ringing test and belt-stretch calibration by nulling
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[belt_ring_test]``: measure the ringing a move leaves, and tune it away.

Two commands, both built on one test move along an axis (accelerate, cruise,
stop) recorded by the toolhead accelerometer of ``[resonance_tester]``:

``CORNER_RING_TEST AXIS=<x|y> [ACCEL=<a>[,<a>...]] [SPEED=<v>] [FREQ=<hz>]``
    Reports the ringing left after the stop, in microns, with the input shaper
    as it is configured. Run it with different shapers and accelerations to see
    on the machine what acceleration is usable.

``BELT_STRETCH_CALIBRATE [AXIS=<x|y>] [ACCEL=<a>] [FREQ=<hz>] [SPAN=<fraction>]
[POINTS=<n>] [WINDOW=<belt periods>] [DAMPING=<0|1>] [APPLY=<0|1>] [MAP=<0|1>]``
    Sets the axis to ``smooth_flatness``, runs the test move at a few values of
    the belt frequency and finds the one at which the ringing vanishes (it
    flips sign through zero, which locates it far more sharply than a resonance
    peak), then does the same for the damping ratio. ``MAP=1`` repeats this on
    a grid of bed positions and prints a ``[belt_frequency_map]`` to paste.

    [belt_ring_test]
    #cruise_time: 0.15      # constant-speed part of the test move (s)
    #settle_time: 0.25      # recording time after the stop (s)
    #span: 0.06             # belt frequency tried: +/- this fraction
    #points: 5
    #damping_step: 0.03
    #x_points:              # grid for MAP=1; default: [belt_frequency_map]'s
    #y_points:

Not hardware-verified: tested against a simulated belt and accelerometer.
"""

import math

from . import belt_frequency_map, ring_analysis, shaper_calibrate, shaper_defs
from .resonance_tester import TestAxis, suspend_limits

MIN_TEST_SPEED = 80.0
EDGE_MARGIN_MM = 5.0


def auto_speed(accel, freq, max_speed, min_speed=MIN_TEST_SPEED):
    """Test speed whose stopping time is an odd number of half belt periods.

    The start and the end of the deceleration each leave their own ringing;
    half a period apart (or one and a half, ...) the two add instead of
    cancelling, so the measurement is as sensitive as it can be.
    """
    if accel <= 0.0 or freq <= 0.0:
        return min(max_speed, min_speed)
    speed = min_speed
    for n in range(8):
        speed = accel * (n + 0.5) / freq
        if speed >= min_speed:
            break
    return min(speed, max_speed)


def move_distance(accel, speed, cruise_time):
    """Length of an accelerate / cruise / stop move."""
    return speed * speed / accel + speed * cruise_time


def format_map(xs, ys, freqs):
    """``[belt_frequency_map]`` lines for calibrated frequencies.

    ``freqs`` maps axis name to ``{(ix, iy): freq}``.
    """
    lines = ["[belt_frequency_map]",
             "x_points: " + ", ".join("%.1f" % x for x in xs),
             "y_points: " + ", ".join("%.1f" % y for y in ys)]
    for axis in ("x", "y"):
        if axis not in freqs:
            continue
        rows = [", ".join("%.2f" % freqs[axis][(ix, iy)] for ix in range(len(xs)))
                for iy in range(len(ys))]
        lines.append("freq_%s: %s" % (axis, rows[0] + ("," if len(rows) > 1 else "")))
        for i, row in enumerate(rows[1:], 1):
            lines.append("        " + row + ("," if i < len(rows) - 1 else ""))
    return lines


class BeltRingTest:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.cruise_time = config.getfloat("cruise_time", 0.15, minval=0.05, maxval=1.0)
        self.settle_time = config.getfloat("settle_time", 0.25, minval=0.1, maxval=2.0)
        self.span = config.getfloat("span", 0.06, above=0.0, maxval=0.25)
        self.points = config.getint("points", 5, minval=3, maxval=11)
        self.damping_step = config.getfloat("damping_step", 0.03, above=0.0, maxval=0.1)
        self.x_points = config.getfloatlist("x_points", None)
        self.y_points = config.getfloatlist("y_points", None)
        getboolean = getattr(config, "getboolean", None)
        self.physics_fit = (
            bool(getboolean("physics_fit", False))
            if getboolean is not None else False
        )
        self.physics_grid_points = config.getint(
            "physics_grid_points",
            belt_frequency_map.DEFAULT_PHYSICS_GRID_POINTS,
            minval=2, maxval=belt_frequency_map.MAX_POINTS)
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command("CORNER_RING_TEST", self.cmd_CORNER_RING_TEST,
                               desc=self.cmd_CORNER_RING_TEST_help)
        gcode.register_command("BELT_STRETCH_CALIBRATE", self.cmd_BELT_STRETCH_CALIBRATE,
                               desc=self.cmd_BELT_STRETCH_CALIBRATE_help)

    # ------------------------------------------------------------------
    # Printer objects
    # ------------------------------------------------------------------
    def _numpy(self):
        return shaper_calibrate.ShaperCalibrate(self.printer).numpy

    def _tester(self, gcmd):
        tester = self.printer.lookup_object("resonance_tester", None)
        if tester is None:
            raise gcmd.error("This command requires a [resonance_tester] section")
        return tester

    def _chip(self, gcmd, axis_name):
        axis = TestAxis(axis_name)
        for chip_axis, chip in self._tester(gcmd).accel_chips:
            if axis.matches(chip_axis):
                return chip
        raise gcmd.error("No accelerometer configured for the %s axis" % (axis_name,))

    def _shaper_status(self, axis_name):
        """Status dict of the input shaper on an axis, or {} without one."""
        input_shaper = self.printer.lookup_object("input_shaper", None)
        if input_shaper is None:
            return {}
        for shaper in input_shaper.get_shapers():
            if shaper.get_axis() == axis_name:
                return dict(shaper.params.get_status())
        return {}

    def _guess_freq(self, gcmd, axis_name):
        freq = gcmd.get_float("FREQ", None, above=0.0)
        if freq is not None:
            return freq
        status = self._shaper_status(axis_name)
        for key in ("smoother_freq", "shaper_freq"):
            if float(status.get(key, 0.0) or 0.0) > 0.0:
                return float(status[key])
        raise gcmd.error(
            "No belt frequency to start from on the %s axis: give FREQ=" % (axis_name,))

    def _axis_names(self, gcmd, default_both=False):
        axis = gcmd.get("AXIS", None)
        if axis is None:
            if default_both:
                return ["x", "y"]
            raise gcmd.error("AXIS=X or AXIS=Y is required")
        if axis.lower() not in ("x", "y"):
            raise gcmd.error("Unsupported axis '%s'" % (axis,))
        return [axis.lower()]

    # ------------------------------------------------------------------
    # The test move
    # ------------------------------------------------------------------
    def _ring_move(self, gcmd, axis_name, accel, speed, freq):
        """Run one test move; return (time since its planned end, acceleration
        along the axis) for the settling time after it."""
        np = self._numpy()
        toolhead = self.printer.lookup_object("toolhead")
        idx = 0 if axis_name == "x" else 1
        status = toolhead.get_status(self.printer.get_reactor().monotonic())
        pos = toolhead.get_position()
        dist = move_distance(accel, speed, self.cruise_time)
        lo, hi = status["axis_minimum"][idx], status["axis_maximum"][idx]
        if pos[idx] + dist + EDGE_MARGIN_MM <= hi:
            sign = 1.0
        elif pos[idx] - dist - EDGE_MARGIN_MM >= lo:
            sign = -1.0
        else:
            raise gcmd.error(
                "Not enough room on the %s axis for a %.0f mm test move from %.1f; "
                "lower SPEED or move the toolhead" % (axis_name, dist, pos[idx]))
        target = list(pos)
        target[idx] += sign * dist
        chip = self._chip(gcmd, axis_name)
        max_velocity = max(float(status.get("max_velocity", speed)), speed)
        aclient = None
        try:
            with suspend_limits(self.printer, accel, max_velocity, True):
                toolhead.dwell(0.100)
                aclient = chip.start_internal_client()
                toolhead.dwell(0.050)
                toolhead.move(target, speed)
                t_end = toolhead.get_last_move_time()
                toolhead.dwell(self.settle_time)
                aclient.finish_measurements()
        except Exception:
            if aclient is not None and not aclient.is_finished:
                aclient.finish_measurements()
            raise
        return_speed = getattr(self._tester(gcmd), "move_speed", 50.0)
        toolhead.move(pos, return_speed)
        toolhead.wait_moves()
        if not aclient.has_valid_samples():
            raise gcmd.error("accelerometer '%s' measured no data"
                             % (getattr(chip, "name", "?"),))
        samples = aclient.get_samples()
        times = [s.time for s in samples]
        along = [s.accel_x if axis_name == "x" else s.accel_y for s in samples]
        across = [s.accel_y if axis_name == "x" else s.accel_x for s in samples]
        z_vals = [getattr(s, "accel_z", 0.0) for s in samples]
        # Skip the smoother's own tail: one belt period after the planned end
        guard = max(1.0 / freq, 0.010)
        t_start = t_end + guard
        t_stop = t_end + self.settle_time - 0.010
        t_win, y_win = ring_analysis.window_samples(
            np, times, along, t_start, t_stop, t_end)
        _, ac_win = ring_analysis.window_samples(
            np, times, across, t_start, t_stop, t_end)
        _, z_win = ring_analysis.window_samples(
            np, times, z_vals, t_start, t_stop, t_end)
        self._last_axes_check = ring_analysis.check_ring_axes(
            np, y_win, ac_win, z_win)
        return t_win, y_win

    def _warn_axes_if_needed(self, gcmd, axis_name, check=None):
        chk = self._last_axes_check if check is None else check
        if not chk or not chk.get("warn"):
            return
        parts = []
        if "across" in chk["warn"]:
            parts.append("%.1fx stronger across %s" % (chk["across_ratio"], axis_name.upper()))
        if "z" in chk["warn"]:
            parts.append("%.1fx stronger in Z" % (chk["z_ratio"],))
        gcmd.respond_info(
            "WARNING: %s settling signal is %s than along %s - check accelerometer axes_map"
            % (axis_name.upper(), " and ".join(parts), axis_name.upper()))

    def _test_speed(self, gcmd, accel, freq):
        toolhead = self.printer.lookup_object("toolhead")
        status = toolhead.get_status(self.printer.get_reactor().monotonic())
        max_velocity = float(status.get("max_velocity", 300.0))
        speed = gcmd.get_float("SPEED", None, above=0.0)
        if speed is None:
            speed = auto_speed(accel, freq, 0.8 * max_velocity)
        return speed

    def _default_accel(self):
        toolhead = self.printer.lookup_object("toolhead")
        status = toolhead.get_status(self.printer.get_reactor().monotonic())
        return float(status["max_accel"])

    # ------------------------------------------------------------------
    # CORNER_RING_TEST
    # ------------------------------------------------------------------
    cmd_CORNER_RING_TEST_help = (
        "Measure the ringing left after a move, in microns, with the current "
        "input shaper")

    def cmd_CORNER_RING_TEST(self, gcmd):
        np = self._numpy()
        axis_name = self._axis_names(gcmd)[0]
        freq = self._guess_freq(gcmd, axis_name)
        accel_str = gcmd.get("ACCEL", None)
        try:
            accels = ([float(a) for a in accel_str.split(",")] if accel_str
                      else [self._default_accel()])
        except ValueError:
            raise gcmd.error("Unable to parse ACCEL '%s'" % (accel_str,))
        if any(a <= 0.0 for a in accels):
            raise gcmd.error("ACCEL values must be positive")
        status = self._shaper_status(axis_name)
        gcmd.respond_info(
            "Corner ring test on %s with %s, belt frequency about %.1f Hz"
            % (axis_name.upper(), status.get("shaper_type", "no input shaper"), freq))
        results = []
        warned_axes = False
        for accel in accels:
            speed = self._test_speed(gcmd, accel, freq)
            t, y = self._ring_move(gcmd, axis_name, accel, speed, freq)
            if not warned_axes and getattr(self, "_last_axes_check", None) and self._last_axes_check.get("warn"):
                self._warn_axes_if_needed(gcmd, axis_name)
                warned_axes = True
            fit = ring_analysis.fit_ring(np, t, y, freq, band=0.45)
            stretch_um = accel / (2.0 * math.pi * freq) ** 2 * 1e3
            if fit is None:
                # No ring stands out: report the noise as an upper bound
                noise = float(np.std(y)) if len(y) else 0.0
                bound = ring_analysis.ring_microns(noise * math.sqrt(2.0), freq)
                results.append({"accel": accel, "speed": speed, "ring_um": None,
                                "bound_um": bound})
                gcmd.respond_info(
                    "  accel %.0f, speed %.0f: no ringing found (below about %.1f um; "
                    "belt stretch %.0f um)" % (accel, speed, bound, stretch_um))
                continue
            ring_um = ring_analysis.ring_microns(fit["amp"], fit["freq"])
            results.append({"accel": accel, "speed": speed, "ring_um": ring_um,
                            "freq": fit["freq"], "zeta": fit["zeta"]})
            gcmd.respond_info(
                "  accel %.0f, speed %.0f: ringing %.1f um at %.1f Hz, damping ratio "
                "%.3f (%.0f%% of the %.0f um belt stretch)"
                % (accel, speed, ring_um, fit["freq"], fit["zeta"],
                   100.0 * ring_um / stretch_um if stretch_um else 0.0, stretch_um))
        self.last_ring_test = results
        return results

    # ------------------------------------------------------------------
    # BELT_STRETCH_CALIBRATE
    # ------------------------------------------------------------------
    def _set_shaper(self, axis_name, shaper_type, freq, zeta, window):
        ax = axis_name.upper()
        cmd = ("SET_INPUT_SHAPER SHAPER_TYPE_%s=%s SHAPER_FREQ_%s=%.4f "
               "DAMPING_RATIO_%s=%.5f" % (ax, shaper_type, ax, freq, ax, zeta))
        if window is not None:
            cmd += " SMOOTHER_WINDOW_%s=%.5f" % (ax, window)
        self.printer.lookup_object("gcode").run_script_from_command(cmd)

    def _calibrate_axis(self, gcmd, axis_name, accel, apply_result):
        np = self._numpy()
        saved = self._shaper_status(axis_name)
        if not saved:
            raise gcmd.error("BELT_STRETCH_CALIBRATE requires an [input_shaper] section")
        freq0 = self._guess_freq(gcmd, axis_name)
        zeta0 = float(saved.get("damping_ratio", 0.05) or 0.05)
        if saved.get("shaper_type") != "smooth_flatness":
            # Another shaper's damping ratio is a design value, not the belt's
            zeta0 = 0.05
        window0 = gcmd.get_float(
            "WINDOW", float(saved.get("smoother_window", shaper_defs.FLATNESS_WINDOW_ALPHA)),
            minval=shaper_defs.FLATNESS_WINDOW_ALPHA_MIN + 0.1,
            maxval=shaper_defs.FLATNESS_WINDOW_ALPHA_MAX - 0.3)
        span = gcmd.get_float("SPAN", self.span, above=0.0, maxval=0.25)
        points = gcmd.get_int("POINTS", self.points, minval=3, maxval=11)
        tune_damping = bool(gcmd.get_int("DAMPING", 1, minval=0, maxval=1))
        speed = self._test_speed(gcmd, accel, freq0)

        axes_warn = None

        def measure(freq, zeta, window):
            nonlocal axes_warn
            self._set_shaper(axis_name, "smooth_flatness", freq, zeta, window)
            t_win, y_win = self._ring_move(gcmd, axis_name, accel, speed, freq0)
            chk = getattr(self, "_last_axes_check", None)
            if axes_warn is None and chk and chk.get("warn"):
                axes_warn = chk
            return t_win, y_win

        result = None
        try:
            result = ring_analysis.calibrate_stretch(
                np, measure, freq0, zeta0, window0, span=span, points=points,
                damping_step=self.damping_step, tune_damping=tune_damping)
        finally:
            # A result that did not reduce the belt mode's ringing is not applied
            if result is not None and apply_result and result["improved"]:
                self._set_shaper(axis_name, "smooth_flatness", result["freq"],
                                 result["zeta"], window0)
            else:
                self._set_shaper(
                    axis_name, saved.get("shaper_type", "smooth_flatness"),
                    float(saved.get("smoother_freq", saved.get("shaper_freq", freq0))),
                    float(saved.get("damping_ratio", zeta0)),
                    float(saved.get("smoother_window",
                                    shaper_defs.FLATNESS_WINDOW_ALPHA)))
        if result is None:
            raise gcmd.error(
                "No ringing could be measured on the %s axis. Raise ACCEL, widen SPAN, "
                "or check the accelerometer" % (axis_name,))
        result.update({"axis": axis_name, "start_freq": freq0, "accel": accel,
                       "speed": speed, "window": window0,
                       "axes_check": axes_warn})
        if axes_warn is not None:
            self._warn_axes_if_needed(gcmd, axis_name, axes_warn)
        return result

    def _report(self, gcmd, result, where=""):
        axis = result["axis"]
        note = ""
        if result["extrapolated"]:
            note = (" (the null lies outside the range tried: run again from this "
                    "value, or widen SPAN)")
        gcmd.respond_info(
            "%s axis%s: belt frequency %.2f Hz (was %.2f), damping ratio %.3f%s. "
            "Belt-mode ringing %.1f um before, %.1f um left"
            % (axis.upper(), where, result["freq"], result["start_freq"],
               result["zeta"], note, result["start_um"], result["final_main_um"]))
        if not result["improved"]:
            gcmd.respond_info(
                "  The ringing did not go down: do not use these values. Check the "
                "starting frequency (FREQ=) and the accelerometer")
        if (result["final_freq"] is not None and result["final_um"] > 1.0
                and abs(result["final_freq"] - result["ring_freq"])
                > 0.08 * result["ring_freq"]):
            gcmd.respond_info(
                "  Another mode keeps ringing: %.1f um at %.1f Hz. The stretch term "
                "cannot reach it" % (result["final_um"], result["final_freq"]))

    cmd_BELT_STRETCH_CALIBRATE_help = (
        "Find the belt frequency and damping that null the ringing after a move "
        "(MAP=1: on a grid of bed positions)")

    def cmd_BELT_STRETCH_CALIBRATE(self, gcmd):
        axes = self._axis_names(gcmd, default_both=True)
        accel = gcmd.get_float("ACCEL", self._default_accel(), above=0.0)
        apply_result = bool(gcmd.get_int("APPLY", 0, minval=0, maxval=1))
        do_map = bool(gcmd.get_int("MAP", 0, minval=0, maxval=1))
        input_shaper = self.printer.lookup_object("input_shaper", None)
        if input_shaper is None:
            raise gcmd.error("BELT_STRETCH_CALIBRATE requires an [input_shaper] section")
        # One stretch term at a time: a belt-frequency map would scale it
        set_map = getattr(input_shaper, "set_stretch_map_enabled", None)
        map_was_on = set_map(False) if set_map is not None else None
        results = []
        try:
            if not do_map:
                for axis_name in axes:
                    result = self._calibrate_axis(gcmd, axis_name, accel, apply_result)
                    self._report(gcmd, result)
                    results.append(result)
            else:
                results = self._calibrate_map(gcmd, axes, accel)
        finally:
            if set_map is not None and map_was_on:
                set_map(True)
        if not do_map and not apply_result:
            gcmd.respond_info(
                "Nothing was changed. APPLY=1 keeps the values until restart; put them "
                "in [input_shaper] (shaper_type_*, shaper_freq_*, damping_ratio_*) or "
                "in a [belt_frequency_map] to keep them")
        self.last_calibration = results
        return results

    def _map_points(self, gcmd):
        xs, ys = self.x_points, self.y_points
        if xs is None or ys is None:
            belt_map = self.printer.lookup_object("belt_frequency_map", None)
            if belt_map is None:
                raise gcmd.error(
                    "MAP=1 needs x_points and y_points in [belt_ring_test], or a "
                    "[belt_frequency_map] to take them from")
            xs, ys = belt_map.get_points()
        return list(xs), list(ys)

    def _calibrate_map(self, gcmd, axes, accel):
        xs, ys = self._map_points(gcmd)
        use_physics = bool(
            gcmd.get_int("PHYSICS_FIT", int(self.physics_fit),
                         minval=0, maxval=1))
        if use_physics:
            return self._calibrate_physics_map(gcmd, axes, accel, xs, ys)
        toolhead = self.printer.lookup_object("toolhead")
        tester = self._tester(gcmd)
        travel = getattr(tester, "move_speed", 50.0)
        freqs = {axis: {} for axis in axes}
        results = []
        for iy, y in enumerate(ys):
            for ix, x in enumerate(xs):
                toolhead.manual_move([x, y], travel)
                toolhead.wait_moves()
                for axis_name in axes:
                    result = self._calibrate_axis(gcmd, axis_name, accel, False)
                    result["point"] = (x, y)
                    self._report(gcmd, result, " at X%.0f Y%.0f" % (x, y))
                    freqs[axis_name][(ix, iy)] = result["freq"]
                    results.append(result)
        worst = max((r["final_um"] for r in results), default=0.0)
        gcmd.respond_info("\n".join(format_map(xs, ys, freqs)))
        gcmd.respond_info(
            "Paste the section above into the printer config. Largest ringing left at "
            "a grid point: %.1f um" % (worst,))
        return results

    def _calibrate_physics_map(self, gcmd, axes, accel, xs, ys):
        probe_pts = belt_frequency_map.five_point_positions(xs, ys)
        grid_n = gcmd.get_int(
            "GRID_POINTS", self.physics_grid_points,
            minval=2, maxval=belt_frequency_map.MAX_POINTS)
        x_bounds = (min(xs), max(xs))
        y_bounds = (min(ys), max(ys))
        out_xs = belt_frequency_map.linspace(x_bounds[0], x_bounds[1], grid_n)
        out_ys = belt_frequency_map.linspace(y_bounds[0], y_bounds[1], grid_n)

        toolhead = self.printer.lookup_object("toolhead")
        tester = self._tester(gcmd)
        travel = getattr(tester, "move_speed", 50.0)
        measured = {axis: [] for axis in axes}
        results = []
        for x, y in probe_pts:
            toolhead.manual_move([x, y], travel)
            toolhead.wait_moves()
            for axis_name in axes:
                result = self._calibrate_axis(gcmd, axis_name, accel, False)
                result["point"] = (x, y)
                self._report(gcmd, result, " at X%.0f Y%.0f" % (x, y))
                measured[axis_name].append(result["freq"])
                results.append(result)

        grid_freqs = {}
        fit_notes = []
        for axis_name in axes:
            model = belt_frequency_map.fit_physics_compliance(
                probe_pts, measured[axis_name],
                x_bounds=x_bounds, y_bounds=y_bounds)
            vals = model.to_grid_values(out_xs, out_ys)
            nx = len(out_xs)
            grid_freqs[axis_name] = {
                (ix, iy): vals[iy * nx + ix]
                for iy in range(len(out_ys))
                for ix in range(nx)
            }
            fit_notes.append(
                "%s RMS %.2f%%" % (axis_name.upper(), model.fit_rms_rel * 100.0))

        worst = max((r["final_um"] for r in results), default=0.0)
        gcmd.respond_info("\n".join(format_map(out_xs, out_ys, grid_freqs)))
        gcmd.respond_info(
            "5-point physics fit (%d probes -> %dx%d grid; %s). Paste the "
            "section above into the printer config. Largest ringing left at a "
            "probed point: %.1f um"
            % (len(probe_pts), len(out_xs), len(out_ys),
               ", ".join(fit_notes), worst))
        return results

    def get_status(self, eventtime=None):
        return {
            "last_calibration": [
                {"axis": r["axis"], "freq": r["freq"], "zeta": r["zeta"],
                 "final_um": r["final_um"]}
                for r in getattr(self, "last_calibration", [])],
        }


def load_config(config):
    return BeltRingTest(config)
