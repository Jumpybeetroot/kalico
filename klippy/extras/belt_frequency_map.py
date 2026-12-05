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
DEFAULT_PHYSICS_GRID_POINTS = 5
DEFAULT_BELT_MARGIN_FRAC = 0.25
DEFAULT_BELT_FIXED_SPAN_MM = 31.0
MAX_CROSS_COUPLING = 0.95
AXES = ("x", "y")


def calc_corexy_branch_asymmetry(x_mm, y_mm, x_min, x_max, y_min, y_max,
                                 fixed_span_mm=DEFAULT_BELT_FIXED_SPAN_MM):
    """CoreXY off-diagonal / diagonal belt compliance ratio sigma_raw(x, y).

    Uses Klipper's CoreXY convention:
    * Belt p (``stepper_x``, ``x + y``): motors at ``(x_min, y_min)`` and
      ``(x_max, y_max)``.
    * Belt m (``stepper_y``, ``x - y``): motors at ``(x_max, y_min)`` and
      ``(x_min, y_max)``.

    Each belt's parallel branch stiffness scales as ``1/L_front + 1/L_rear``.
    Returns ``(k_(x-y) - k_(x+y)) / (k_(x-y) + k_(x+y))`` in ``(-1, 1)``:
    zero along both bed centerlines, negative at FL/RR, and positive at FR/RL.
    """
    if fixed_span_mm <= 0.0:
        raise ValueError("fixed_span_mm must be positive")
    if x_max < x_min or y_max < y_min:
        raise ValueError("axis max must be >= axis min")
    if x_max == x_min or y_max == y_min:
        return 0.0
    xc = min(max(float(x_mm), float(x_min)), float(x_max))
    yc = min(max(float(y_mm), float(y_min)), float(y_max))
    f = float(fixed_span_mm)
    lp_front = f + (xc - x_min) + (yc - y_min)
    lp_rear = f + (x_max - xc) + (y_max - yc)
    lm_front = f + (x_max - xc) + (yc - y_min)
    lm_rear = f + (xc - x_min) + (y_max - yc)
    kp = (1.0 / lp_front) + (1.0 / lp_rear)
    km = (1.0 / lm_front) + (1.0 / lm_rear)
    return (km - kp) / (km + kp)


def linspace(lo, hi, count):
    """``count`` evenly spaced floats from ``lo`` to ``hi`` inclusive."""
    lo, hi = float(lo), float(hi)
    if count <= 1 or abs(hi - lo) <= 1e-9:
        return [lo]
    step = (hi - lo) / (count - 1)
    return [lo + i * step for i in range(count)]


def five_point_positions(xs, ys):
    """Canonical 5 calibration points (4 corners + center), deduplicated."""
    x0, x1 = float(min(xs)), float(max(xs))
    y0, y1 = float(min(ys)), float(max(ys))
    xc, yc = 0.5 * (x0 + x1), 0.5 * (y0 + y1)
    raw = [(x0, y0), (x1, y0), (x0, y1), (x1, y1), (xc, yc)]
    out = []
    for pt in raw:
        if not any(abs(pt[0] - p[0]) <= 1e-6 and abs(pt[1] - p[1]) <= 1e-6
                   for p in out):
            out.append(pt)
    return out


def corexy_belt_geom_compliance(x, y, x_bounds, y_bounds,
                                margin_frac=DEFAULT_BELT_MARGIN_FRAC):
    """Normalized CoreXY parallel belt-span compliance ``1 / k_belt_geom(x, y)``.

    Models the four active CoreXY belt spans (Belt A front-left / rear-right
    and Belt B front-right / rear-left) acting in parallel, normalized to 1.0
    at the bed center. Moving toward a corner shortens one span strongly,
    raising ``k_belt_geom`` and lowering compliance.
    """
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    hx = 0.5 * (x1 - x0)
    hy = 0.5 * (y1 - y0)
    xi = (float(x) - 0.5 * (x0 + x1)) / hx if hx > 1e-9 else 0.0
    eta = (float(y) - 0.5 * (y0 + y1)) / hy if hy > 1e-9 else 0.0
    d = max(float(margin_frac), 0.05) * 2.0
    l_a1 = max((1.0 + eta) + (1.0 + xi) + d, 1e-6)
    l_a2 = max((1.0 - eta) + (1.0 - xi) + d, 1e-6)
    l_b1 = max((1.0 + eta) + (1.0 - xi) + d, 1e-6)
    l_b2 = max((1.0 - eta) + (1.0 + xi) + d, 1e-6)
    k_geom = 0.5 * (1.0 / l_a1 + 1.0 / l_a2 + 1.0 / l_b1 + 1.0 / l_b2)
    k_center = 2.0 / (2.0 + d)
    return k_center / k_geom


def physics_basis(x, y, x_bounds, y_bounds,
                  margin_frac=DEFAULT_BELT_MARGIN_FRAC):
    """4-parameter CoreXY compliance basis at ``(x, y)``:

    ``(base_frame, belt_geom_delta, y_gradient, x_beam_bend)``.
    """
    x0, x1 = float(x_bounds[0]), float(x_bounds[1])
    y0, y1 = float(y_bounds[0]), float(y_bounds[1])
    hx = 0.5 * (x1 - x0)
    hy = 0.5 * (y1 - y0)
    xi = (float(x) - 0.5 * (x0 + x1)) / hx if hx > 1e-9 else 0.0
    eta = (float(y) - 0.5 * (y0 + y1)) / hy if hy > 1e-9 else 0.0
    inv_k = corexy_belt_geom_compliance(
        x, y, x_bounds, y_bounds, margin_frac=margin_frac)
    return (1.0, inv_k - 1.0, eta, 1.0 - xi * xi)


def _solve_linear_system(matrix, rhs):
    """Solve ``matrix * x = rhs`` via Gaussian elimination with partial pivoting."""
    n = len(rhs)
    aug = [list(matrix[i]) + [float(rhs[i])] for i in range(n)]
    for col in range(n):
        pivot = max(range(col, n), key=lambda r: abs(aug[r][col]))
        if abs(aug[pivot][col]) < 1e-18:
            raise ValueError("singular linear system in physics belt fit")
        if pivot != col:
            aug[col], aug[pivot] = aug[pivot], aug[col]
        div = aug[col][col]
        for j in range(col, n + 1):
            aug[col][j] /= div
        for r in range(n):
            if r == col:
                continue
            factor = aug[r][col]
            if factor != 0.0:
                for j in range(col, n + 1):
                    aug[r][j] -= factor * aug[col][j]
    return [aug[i][n] for i in range(n)]


class PhysicsBeltModel:
    """Fitted 4-parameter CoreXY compliance model ``C(x, y) = 1 / f(x, y)^2``."""

    def __init__(self, x_bounds, y_bounds, coeffs, min_measured_compliance,
                 n_points, fit_rms_rel=0.0, degraded=False,
                 margin_frac=DEFAULT_BELT_MARGIN_FRAC):
        self.x_bounds = (float(x_bounds[0]), float(x_bounds[1]))
        self.y_bounds = (float(y_bounds[0]), float(y_bounds[1]))
        self.coeffs = tuple(float(c) for c in coeffs)
        self.min_measured_compliance = float(min_measured_compliance)
        self.n_points = int(n_points)
        self.fit_rms_rel = float(fit_rms_rel)
        self.degraded = bool(degraded)
        self.margin_frac = float(margin_frac)

    def predict_compliance(self, x, y):
        basis = physics_basis(
            x, y, self.x_bounds, self.y_bounds, margin_frac=self.margin_frac)
        c = sum(w * b for w, b in zip(self.coeffs, basis))
        return max(c, 0.25 * self.min_measured_compliance)

    def predict_freq(self, x, y):
        return 1.0 / (self.predict_compliance(x, y) ** 0.5)

    def to_grid_values(self, xs, ys):
        """Evaluate the model on ``xs x ys`` in row-major order (rows along y)."""
        return [self.predict_freq(x, y) for y in ys for x in xs]


def fit_physics_compliance(points, freqs, x_bounds=None, y_bounds=None,
                           margin_frac=DEFAULT_BELT_MARGIN_FRAC):
    """Fit the 4-parameter CoreXY span-compliance model to ``(x, y) -> freq``.

    Designed for 5 calibration points (4 corners + center), and degrades
    gracefully when fewer than 5 points are supplied (down to 1 point).
    """
    pts = [(float(p[0]), float(p[1])) for p in points]
    fvals = [float(f) for f in freqs]
    if not pts or len(pts) != len(fvals):
        raise ValueError("points and freqs must be non-empty and the same length")
    if any(f <= 0.0 for f in fvals):
        raise ValueError("calibration frequencies must be positive")

    if x_bounds is None:
        x_bounds = (min(p[0] for p in pts), max(p[0] for p in pts))
    if y_bounds is None:
        y_bounds = (min(p[1] for p in pts), max(p[1] for p in pts))

    comp = [1.0 / (f * f) for f in fvals]
    min_c = min(comp)
    n = len(pts)

    if n == 1:
        return PhysicsBeltModel(
            x_bounds, y_bounds, (comp[0], 0.0, 0.0, 0.0), min_c,
            n_points=1, fit_rms_rel=0.0, degraded=True,
            margin_frac=margin_frac)

    # Regularize lightly on >= 5 points so symmetric 4-corner + center probes
    # stay well-conditioned (favoring belt-span geometry over X-beam bend when
    # they are collinear on those 5 points, while letting 6+ points separate
    # both). On < 5 points, damp higher-order terms more strongly.
    degraded = n < 5
    regs = (0.0, 1e-4, 1e-3, 1.0) if degraded else (0.0, 1e-10, 1e-10, 0.05)

    rows = [physics_basis(x, y, x_bounds, y_bounds, margin_frac=margin_frac)
            for x, y in pts]
    ata = [[0.0] * 4 for _ in range(4)]
    aty = [0.0] * 4
    for row, yi in zip(rows, comp):
        for i in range(4):
            aty[i] += row[i] * yi
            for j in range(4):
                ata[i][j] += row[i] * row[j]
    for i in range(4):
        ata[i][i] += regs[i]

    coeffs = _solve_linear_system(ata, aty)
    model = PhysicsBeltModel(
        x_bounds, y_bounds, coeffs, min_c,
        n_points=n, fit_rms_rel=0.0, degraded=degraded,
        margin_frac=margin_frac)
    rel_sq = [((model.predict_freq(x, y) - f) / f) ** 2
              for (x, y), f in zip(pts, fvals)]
    model.fit_rms_rel = (sum(rel_sq) / n) ** 0.5
    return model


def fit_physics_grid(points, freq_x, freq_y, xs=None, ys=None,
                     grid_size=DEFAULT_PHYSICS_GRID_POINTS,
                     residual_spread=DEFAULT_RESIDUAL_SPREAD,
                     margin_frac=DEFAULT_BELT_MARGIN_FRAC):
    """Fit both axes with the 4-parameter physics model and return a standard
    ``BeltFrequencyGrid`` (plus the fitted ``(model_x, model_y)`` pair).
    """
    pts = [(float(p[0]), float(p[1])) for p in points]
    if not pts:
        raise ValueError("points must be non-empty")
    x_bounds = (min(p[0] for p in pts), max(p[0] for p in pts))
    y_bounds = (min(p[1] for p in pts), max(p[1] for p in pts))
    gsize = max(1, min(MAX_POINTS, int(grid_size)))
    out_xs = list(xs) if xs is not None else linspace(x_bounds[0], x_bounds[1], gsize)
    out_ys = list(ys) if ys is not None else linspace(y_bounds[0], y_bounds[1], gsize)
    mx = fit_physics_compliance(
        pts, freq_x, x_bounds=x_bounds, y_bounds=y_bounds, margin_frac=margin_frac)
    my = fit_physics_compliance(
        pts, freq_y, x_bounds=x_bounds, y_bounds=y_bounds, margin_frac=margin_frac)
    grid = BeltFrequencyGrid(
        out_xs, out_ys, mx.to_grid_values(out_xs, out_ys),
        my.to_grid_values(out_xs, out_ys), residual_spread=residual_spread)
    return grid, {"x": mx, "y": my}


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
                 residual_spread=DEFAULT_RESIDUAL_SPREAD,
                 corexy_cross_coupling_gain=0.0,
                 belt_fixed_span_mm=DEFAULT_BELT_FIXED_SPAN_MM,
                 cross_xy=None,
                 x_bounds=None, y_bounds=None):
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
        gain = float(corexy_cross_coupling_gain)
        if not (-1.0 <= gain <= 1.0):
            raise ValueError(
                "corexy_cross_coupling_gain must be in [-1.0, 1.0]")
        fixed = float(belt_fixed_span_mm)
        if fixed <= 0.0:
            raise ValueError("belt_fixed_span_mm must be positive")
        self.corexy_cross_coupling_gain = gain
        self.belt_fixed_span_mm = fixed
        xb = ((float(x_bounds[0]), float(x_bounds[1]))
              if x_bounds is not None else (self.xs[0], self.xs[-1]))
        yb = ((float(y_bounds[0]), float(y_bounds[1]))
              if y_bounds is not None else (self.ys[0], self.ys[-1]))
        if xb[1] < xb[0] or yb[1] < yb[0]:
            raise ValueError("cross-coupling bounds must have max >= min")
        self._cross_xy = None
        if cross_xy is not None:
            vals = [float(v) for v in cross_xy]
            if len(vals) != len(self.xs) * len(self.ys):
                raise ValueError(
                    "cross_xy must hold %d values (x_points times y_points)"
                    % (len(self.xs) * len(self.ys),))
            if any(abs(v) > MAX_CROSS_COUPLING for v in vals):
                raise ValueError(
                    "cross_xy entries must be within +/-%.2f"
                    % (MAX_CROSS_COUPLING,))
            if any(v != 0.0 for v in vals):
                self._cross_xy = vals
        elif gain != 0.0:
            vals = [
                max(-MAX_CROSS_COUPLING, min(MAX_CROSS_COUPLING,
                    gain * calc_corexy_branch_asymmetry(
                        x, y, xb[0], xb[1], yb[0], yb[1],
                        fixed_span_mm=fixed)))
                for y in self.ys for x in self.xs
            ]
            if any(v != 0.0 for v in vals):
                self._cross_xy = vals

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

    def cross_coupling_grid(self):
        """Row-major CoreXY off-diagonal stretch grid sigma(x, y), or None."""
        return list(self._cross_xy) if self._cross_xy is not None else None

    def get_cross_coupling(self, x, y):
        """Bilinear lookup of CoreXY cross-coupling ratio sigma(x, y)."""
        if self._cross_xy is None:
            return 0.0
        return bilinear(self.xs, self.ys, self._cross_xy, x, y)


class BeltFrequencyMap(BeltFrequencyGrid):
    def __init__(self, config):
        self.printer = config.get_printer()
        getboolean = getattr(config, "getboolean", None)
        self.physics_fit = (
            bool(getboolean("physics_fit", False))
            if getboolean is not None else False
        )
        self.physics_models = None
        residual = config.getfloat(
            "residual_spread", DEFAULT_RESIDUAL_SPREAD, minval=0.0, maxval=0.5)
        cross_gain = config.getfloat(
            "corexy_cross_coupling_gain", 0.0, minval=-1.0, maxval=1.0)
        fixed_span = config.getfloat(
            "belt_fixed_span_mm", DEFAULT_BELT_FIXED_SPAN_MM,
            minval=1.0, maxval=2000.0)
        try:
            cross_raw = config.getfloatlist("cross_xy", None)
        except KeyError:
            cross_raw = None
        cross_xy = list(cross_raw) if cross_raw is not None else None

        if self.physics_fit:
            xs, ys, freqs, self.physics_models = self._load_physics_fit(config)
        else:
            xs = list(config.getfloatlist("x_points"))
            ys = list(config.getfloatlist("y_points"))
            freqs = {axis: list(config.getfloatlist("freq_" + axis))
                     for axis in AXES}

        err = check_grid(list(xs), list(ys), freqs)
        if err is not None:
            raise config.error("[belt_frequency_map]: " + err)
        try:
            BeltFrequencyGrid.__init__(
                self, xs, ys, freqs["x"], freqs["y"], residual,
                corexy_cross_coupling_gain=cross_gain,
                belt_fixed_span_mm=fixed_span,
                cross_xy=cross_xy)
        except ValueError as exc:
            raise config.error("[belt_frequency_map]: " + str(exc))
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command(
            "BELT_FREQUENCY_MAP", self.cmd_BELT_FREQUENCY_MAP,
            desc=self.cmd_BELT_FREQUENCY_MAP_help)

    def _load_physics_fit(self, config):
        getint = getattr(config, "getint", None)
        grid_size = (
            getint("grid_points", DEFAULT_PHYSICS_GRID_POINTS,
                   minval=1, maxval=MAX_POINTS)
            if getint is not None else DEFAULT_PHYSICS_GRID_POINTS
        )
        margin_frac = config.getfloat(
            "belt_margin_frac", DEFAULT_BELT_MARGIN_FRAC,
            minval=0.05, maxval=2.0)
        cal_raw = config.getfloatlist("cal_points", None)
        if cal_raw is not None:
            cal_raw = list(cal_raw)
            if len(cal_raw) < 2 or len(cal_raw) % 2 != 0:
                raise config.error(
                    "[belt_frequency_map]: cal_points must hold x, y pairs")
            pts = [(cal_raw[i], cal_raw[i + 1])
                   for i in range(0, len(cal_raw), 2)]
            cal_fx = list(config.getfloatlist("cal_freq_x"))
            cal_fy = list(config.getfloatlist("cal_freq_y"))
            out_xs = config.getfloatlist("x_points", None)
            out_ys = config.getfloatlist("y_points", None)
        else:
            in_xs = list(config.getfloatlist("x_points"))
            in_ys = list(config.getfloatlist("y_points"))
            in_freqs = {axis: list(config.getfloatlist("freq_" + axis))
                        for axis in AXES}
            err = check_grid(in_xs, in_ys, in_freqs)
            if err is not None:
                raise config.error("[belt_frequency_map]: " + err)
            pts = [(x, y) for y in in_ys for x in in_xs]
            cal_fx, cal_fy = in_freqs["x"], in_freqs["y"]
            out_xs = linspace(in_xs[0], in_xs[-1], max(len(in_xs), grid_size))
            out_ys = linspace(in_ys[0], in_ys[-1], max(len(in_ys), grid_size))
        try:
            grid, models = fit_physics_grid(
                pts, cal_fx, cal_fy, xs=out_xs, ys=out_ys,
                grid_size=grid_size, margin_frac=margin_frac)
        except ValueError as exc:
            raise config.error("[belt_frequency_map]: " + str(exc))
        return grid.xs, grid.ys, grid.freqs, models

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
        cross_msg = ""
        if self._cross_xy is not None:
            cross_msg = " CoreXY cross-coupling sigma = %+.4f." % (
                self.get_cross_coupling(x, y),)
        gcmd.respond_info(
            "Belt frequency at X%.1f Y%.1f: x = %.1f Hz, y = %.1f Hz. Map spread: "
            "x +/-%.1f%%, y +/-%.1f%%; residual after the map +/-%.1f%%.%s"
            % (x, y, self.get_freq("x", x, y), self.get_freq("y", x, y),
               self.get_spread("x") * 100.0, self.get_spread("y") * 100.0,
               self.residual_spread * 100.0, cross_msg))

    def get_status(self, eventtime=None):
        status = {
            "x_points": list(self.xs), "y_points": list(self.ys),
            "freq_x": list(self.freqs["x"]), "freq_y": list(self.freqs["y"]),
            "residual_spread": self.residual_spread,
            "physics_fit": self.physics_fit,
            "corexy_cross_coupling_gain": self.corexy_cross_coupling_gain,
            "has_cross_coupling": self._cross_xy is not None,
        }
        return status


def load_config(config):
    return BeltFrequencyMap(config)
