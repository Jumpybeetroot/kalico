# Belt frequency by bed position
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[belt_frequency_map]``: the belt resonance of each axis across the bed.

On a CoreXY the free belt lengths change with the toolhead position, so the
belt frequency of an axis is not one number (about +/-12% corner to centre on
a 300 mm AWD machine). A smoother that puts the belt stretch back, and a
feedforward that models the load on the belt, are only as good as the
frequency they are given. This object holds a measured grid and serves it:

* to the input smoother (``smooth_flatness``), which scales its stretch term
  by ``(f_ref / f_local)^2`` in the step generator,
* to the host feedforward table, whose load model follows the local frequency,
* to ``SHAPER_CALIBRATE USABLE_ACCEL=1``, as the frequency error that is left
  (``residual_spread``) and the spread of an unmapped bed.

    [belt_frequency_map]
    x_points: 30, 150, 270
    y_points: 30, 150, 270
    freq_x: 131.0, 128.0, 131.2,     # first row: y = 30, x ascending
            126.1, 122.4, 126.0,
            130.8, 127.9, 131.1
    freq_y: 101.5, 104.0, 101.3,
             96.2,  98.7,  96.0,
            101.4, 103.8, 101.6
    #residual_spread: 0.03          # belt frequency error the map leaves

Measure each point with ``TEST_RESONANCES`` / ``SHAPER_CALIBRATE`` at that bed
position (``scripts/analyze_awd_resonances.py`` reads a 3x3 set).
"""

MAX_POINTS = 8      # klippy/chelper/kin_shaper.c STRETCH_MAP_MAX
DEFAULT_RESIDUAL_SPREAD = 0.03
AXES = ("x", "y")


def grid_cell(points, value):
    """(index, fraction) of the grid interval holding ``value``, clamped."""
    n = len(points)
    if n < 2 or value <= points[0]:
        return 0, 0.0
    if value >= points[-1]:
        return n - 2, 1.0
    i = 0
    while i < n - 2 and value >= points[i + 1]:
        i += 1
    return i, (value - points[i]) / (points[i + 1] - points[i])


def bilinear(xs, ys, values, x, y):
    """Bilinear lookup of a row-major grid (rows along y), clamped at the edges."""
    nx = len(xs)
    ix, fx = grid_cell(xs, x)
    iy, fy = grid_cell(ys, y)
    ix1 = ix + 1 if nx > 1 else ix
    iy1 = iy + 1 if len(ys) > 1 else iy
    v00, v10 = values[iy * nx + ix], values[iy * nx + ix1]
    v01, v11 = values[iy1 * nx + ix], values[iy1 * nx + ix1]
    v0 = v00 + (v10 - v00) * fx
    v1 = v01 + (v11 - v01) * fx
    return v0 + (v1 - v0) * fy


def check_grid(xs, ys, freqs):
    """Why a grid is unusable, or None."""
    for name, pts in (("x_points", xs), ("y_points", ys)):
        if not 1 <= len(pts) <= MAX_POINTS:
            return "%s must hold 1 to %d values" % (name, MAX_POINTS)
        if any(b <= a for a, b in zip(pts, pts[1:])):
            return "%s must be in ascending order" % (name,)
    for axis in AXES:
        vals = freqs[axis]
        if len(vals) != len(xs) * len(ys):
            return ("freq_%s must hold %d values (x_points times y_points)"
                    % (axis, len(xs) * len(ys)))
        if any(v <= 0.0 for v in vals):
            return "freq_%s values must be positive" % (axis,)
    return None


class BeltFrequencyGrid:
    """The map itself, without any printer objects (also used by the tests)."""

    def __init__(self, xs, ys, freq_x, freq_y,
                 residual_spread=DEFAULT_RESIDUAL_SPREAD):
        self.xs = [float(v) for v in xs]
        self.ys = [float(v) for v in ys]
        self.freqs = {"x": [float(v) for v in freq_x],
                      "y": [float(v) for v in freq_y]}
        err = check_grid(self.xs, self.ys, self.freqs)
        if err is not None:
            raise ValueError(err)
        # Interpolation is done on 1 / f^2, which is proportional to the belt
        # compliance: that is what grows with the free belt length, and it is
        # the quantity the step generator's stretch gain is linear in.
        self.compliance = {axis: [1.0 / (f * f) for f in vals]
                           for axis, vals in self.freqs.items()}
        self.residual_spread = float(residual_spread)

    def get_points(self):
        return list(self.xs), list(self.ys)

    def get_freq(self, axis, x, y):
        """Belt frequency (Hz) of ``axis`` with the toolhead at (x, y).

        Bilinear in the belt compliance (1 / f^2) between grid points.
        """
        c = bilinear(self.xs, self.ys, self.compliance[axis], x, y)
        return 1.0 / (c ** 0.5)

    def get_mid_freq(self, axis):
        """Frequency midway between the lowest and highest grid value."""
        vals = self.freqs[axis]
        return 0.5 * (min(vals) + max(vals))

    def get_spread(self, axis):
        """Spread of the grid as a +/- fraction of its mid frequency."""
        vals = self.freqs[axis]
        return (max(vals) - min(vals)) / (max(vals) + min(vals))

    def get_residual_spread(self):
        return self.residual_spread

    def stretch_gains(self, axis, ref_freq):
        """Per grid point, ``(ref_freq / f_local)^2 - 1`` (row-major).

        The extra share of the belt-stretch term a smoother tuned to
        ``ref_freq`` needs at that position.
        """
        return [(ref_freq / f) ** 2 - 1.0 for f in self.freqs[axis]]


class BeltFrequencyMap(BeltFrequencyGrid):
    def __init__(self, config):
        self.printer = config.get_printer()
        xs = config.getfloatlist("x_points")
        ys = config.getfloatlist("y_points")
        freqs = {axis: list(config.getfloatlist("freq_" + axis)) for axis in AXES}
        err = check_grid(list(xs), list(ys), freqs)
        if err is not None:
            raise config.error("[belt_frequency_map]: " + err)
        residual = config.getfloat(
            "residual_spread", DEFAULT_RESIDUAL_SPREAD, minval=0.0, maxval=0.5)
        BeltFrequencyGrid.__init__(self, xs, ys, freqs["x"], freqs["y"], residual)
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command(
            "BELT_FREQUENCY_MAP", self.cmd_BELT_FREQUENCY_MAP,
            desc=self.cmd_BELT_FREQUENCY_MAP_help)

    cmd_BELT_FREQUENCY_MAP_help = (
        "Report the mapped belt frequencies, at X= Y= or at the toolhead")

    def cmd_BELT_FREQUENCY_MAP(self, gcmd):
        x = gcmd.get_float("X", None)
        y = gcmd.get_float("Y", None)
        if x is None or y is None:
            toolhead = self.printer.lookup_object("toolhead")
            pos = toolhead.get_position()
            x = pos[0] if x is None else x
            y = pos[1] if y is None else y
        gcmd.respond_info(
            "Belt frequency at X%.1f Y%.1f: x = %.1f Hz, y = %.1f Hz. Map spread: "
            "x +/-%.1f%%, y +/-%.1f%%; residual after the map +/-%.1f%%."
            % (x, y, self.get_freq("x", x, y), self.get_freq("y", x, y),
               self.get_spread("x") * 100.0, self.get_spread("y") * 100.0,
               self.residual_spread * 100.0))

    def get_status(self, eventtime=None):
        return {
            "x_points": list(self.xs), "y_points": list(self.ys),
            "freq_x": list(self.freqs["x"]), "freq_y": list(self.freqs["y"]),
            "residual_spread": self.residual_spread,
        }


def load_config(config):
    return BeltFrequencyMap(config)
