# Standalone feature-aware dynamic acceleration and input-shaper extra
# for Kalico / Klipper (Phase 4D).
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[feature_accel]``: slicer-feature-aware dynamic accel & shaper switching.

Maps slicer feature-type hooks (``SET_PRINT_FEATURE FEATURE=<name>``) from
OrcaSlicer, Bambu Studio, PrusaSlicer, SuperSlicer, or Cura onto per-feature
motion limits (``accel``, ``max_x_accel``, ``max_y_accel``,
``square_corner_velocity``, ``minimum_cruise_ratio``) and optional per-feature
input shaper / smoother overrides (for example, switching Y to minimum-time
``zv`` / ``smooth_zv`` on ``travel`` or ``sparse_infill`` while keeping a
precision smoother on ``outer_wall``).

Safety invariants:
- Pure-Python host extra with zero MCU changes (1-line revert: comment out
  ``[feature_accel]`` or set ``enabled: False``).
- Every requested ``accel``, ``max_x_accel``, ``max_y_accel``, and
  ``square_corner_velocity`` is clamped to the printer's configured hardware
  ceilings captured from ``[printer]`` / ``limited_corexy`` at connect time.
- Baseline velocity limits and baseline input shaper parameters are captured
  at ``klippy:connect`` and restored cleanly on ``default`` or
  ``FEATURE_ACCEL_DISABLE``.
- Redundant ``SET_VELOCITY_LIMIT`` and ``SET_INPUT_SHAPER`` calls are
  suppressed whenever consecutive feature tags resolve to the same effective
  limits or shaper configuration.

Config example::

    [feature_accel]
    enabled: True
    outer_wall_accel: 30000
    outer_wall_max_x_accel: 60000
    outer_wall_max_y_accel: 30000
    outer_wall_square_corner_velocity: 5.0
    outer_wall_minimum_cruise_ratio: 0.5
    sparse_infill_accel: 80000
    sparse_infill_max_x_accel: 140000
    sparse_infill_max_y_accel: 80000
    travel_accel: 140000
    travel_max_x_accel: 140000
    travel_max_y_accel: 100000
    travel_square_corner_velocity: 10.0
    travel_minimum_cruise_ratio: 0.0
    # Optional per-feature input shaper switch (disabled unless configured):
    # travel_shaper_type_y: zv
"""

import logging
import re

CANONICAL_FEATURES = (
    "default",
    "outer_wall",
    "inner_wall",
    "top_surface",
    "bottom_surface",
    "sparse_infill",
    "solid_infill",
    "bridge",
    "overhang",
    "support",
    "gap_fill",
    "travel",
)

FEATURE_ALIASES = {
    # Default / misc
    "": "default",
    "default": "default",
    "none": "default",
    "reset": "default",
    "custom": "default",
    "unknown": "default",
    "skirt": "default",
    "brim": "default",
    "raft": "default",
    "prime_tower": "default",
    "wipe_tower": "default",
    # Outer wall / external perimeter
    "outer_wall": "outer_wall",
    "external_perimeter": "outer_wall",
    "outer_perimeter": "outer_wall",
    "wall_outer": "outer_wall",
    "perimeter": "outer_wall",
    "outer_contour": "outer_wall",
    # Inner wall / internal perimeter
    "inner_wall": "inner_wall",
    "internal_perimeter": "inner_wall",
    "inner_perimeter": "inner_wall",
    "wall_inner": "inner_wall",
    "perimeter_inner": "inner_wall",
    # Top surface
    "top_surface": "top_surface",
    "top_solid_infill": "top_surface",
    "top_infill": "top_surface",
    "top_shell": "top_surface",
    "ironing": "top_surface",
    # Bottom surface
    "bottom_surface": "bottom_surface",
    "bottom_solid_infill": "bottom_surface",
    "bottom_infill": "bottom_surface",
    "bottom_shell": "bottom_surface",
    # Sparse infill
    "sparse_infill": "sparse_infill",
    "internal_infill": "sparse_infill",
    "infill": "sparse_infill",
    "fill": "sparse_infill",
    "lightning_infill": "sparse_infill",
    # Solid infill
    "solid_infill": "solid_infill",
    "internal_solid_infill": "solid_infill",
    "solid_internal_infill": "solid_infill",
    # Bridge
    "bridge": "bridge",
    "bridge_infill": "bridge",
    "internal_bridge": "bridge",
    "internal_bridge_infill": "bridge",
    "bridge_wall": "bridge",
    # Overhang
    "overhang": "overhang",
    "overhang_wall": "overhang",
    "overhang_perimeter": "overhang",
    # Support
    "support": "support",
    "support_material": "support",
    "support_interface": "support",
    "support_material_interface": "support",
    "support_transition": "support",
    "support_tree": "support",
    # Gap fill
    "gap_fill": "gap_fill",
    "gap_infill": "gap_fill",
    "thin_wall": "gap_fill",
    # Travel
    "travel": "travel",
    "travel_move": "travel",
    "non_print": "travel",
    "non_print_move": "travel",
}

_NORMALIZE_RE = re.compile(r"[\s\-/]+")
_TOL = 1e-6
_MAX_CRUISE_RATIO = 0.99


def normalize_feature_name(raw_name):
    """Normalize a slicer feature tag to a canonical feature key."""
    if raw_name is None:
        return "default"
    text = str(raw_name).strip().strip('"').strip("'").strip().lower()
    if not text:
        return "default"
    key = _NORMALIZE_RE.sub("_", text).strip("_")
    if key in FEATURE_ALIASES:
        return FEATURE_ALIASES[key]
    if key in CANONICAL_FEATURES:
        return key
    return "default"


class MotionLimits:
    __slots__ = (
        "accel",
        "max_x_accel",
        "max_y_accel",
        "square_corner_velocity",
        "minimum_cruise_ratio",
        "curve_junction_deviation",
        "curve_accel_ratio",
        "decel_accel_ratio",
        "shaped_corner_deviation",
        "shaped_corner_min_accel_ratio",
    )

    def __init__(
        self,
        accel,
        max_x_accel,
        max_y_accel,
        square_corner_velocity,
        minimum_cruise_ratio,
        curve_junction_deviation=None,
        curve_accel_ratio=None,
        decel_accel_ratio=None,
        shaped_corner_deviation=None,
        shaped_corner_min_accel_ratio=None,
    ):
        self.accel = float(accel)
        self.max_x_accel = (
            None if max_x_accel is None else float(max_x_accel)
        )
        self.max_y_accel = (
            None if max_y_accel is None else float(max_y_accel)
        )
        self.square_corner_velocity = float(square_corner_velocity)
        self.minimum_cruise_ratio = float(minimum_cruise_ratio)
        self.curve_junction_deviation = (
            None
            if curve_junction_deviation is None
            else float(curve_junction_deviation)
        )
        self.curve_accel_ratio = (
            None if curve_accel_ratio is None else float(curve_accel_ratio)
        )
        self.decel_accel_ratio = (
            None if decel_accel_ratio is None else float(decel_accel_ratio)
        )
        self.shaped_corner_deviation = (
            None
            if shaped_corner_deviation is None
            else float(shaped_corner_deviation)
        )
        self.shaped_corner_min_accel_ratio = (
            None
            if shaped_corner_min_accel_ratio is None
            else float(shaped_corner_min_accel_ratio)
        )

    def as_dict(self):
        return {
            "accel": self.accel,
            "max_x_accel": self.max_x_accel,
            "max_y_accel": self.max_y_accel,
            "square_corner_velocity": self.square_corner_velocity,
            "minimum_cruise_ratio": self.minimum_cruise_ratio,
            "curve_junction_deviation": self.curve_junction_deviation,
            "curve_accel_ratio": self.curve_accel_ratio,
            "decel_accel_ratio": self.decel_accel_ratio,
            "shaped_corner_deviation": self.shaped_corner_deviation,
            "shaped_corner_min_accel_ratio": (
                self.shaped_corner_min_accel_ratio
            ),
        }


class AxisShaperSpec:
    __slots__ = (
        "shaper_type",
        "freq",
        "damping_ratio",
        "smoother_window",
        "shaper_a",
        "shaper_t",
        "shaper_coeffs",
        "shaper_smooth_time",
    )

    def __init__(
        self,
        shaper_type,
        freq=None,
        damping_ratio=None,
        smoother_window=None,
        shaper_a=None,
        shaper_t=None,
        shaper_coeffs=None,
        shaper_smooth_time=None,
    ):
        self.shaper_type = str(shaper_type).lower()
        self.freq = None if freq is None else float(freq)
        self.damping_ratio = (
            None if damping_ratio is None else float(damping_ratio)
        )
        self.smoother_window = (
            None if smoother_window is None else float(smoother_window)
        )
        self.shaper_a = shaper_a
        self.shaper_t = shaper_t
        self.shaper_coeffs = shaper_coeffs
        self.shaper_smooth_time = (
            None if shaper_smooth_time is None else float(shaper_smooth_time)
        )

    def format_gcode_args(self, axis):
        ax = axis.upper()
        parts = ["SHAPER_TYPE_%s=%s" % (ax, self.shaper_type)]
        if self.shaper_type == "custom":
            if self.shaper_a is not None and self.shaper_t is not None:
                parts.append("SHAPER_A_%s=%s" % (ax, self.shaper_a))
                parts.append("SHAPER_T_%s=%s" % (ax, self.shaper_t))
        elif self.shaper_type == "smoother":
            if self.shaper_coeffs is not None:
                parts.append("COEFFS_%s=%s" % (ax, self.shaper_coeffs))
            if self.shaper_smooth_time is not None:
                parts.append(
                    "SMOOTH_TIME_%s=%.6f" % (ax, self.shaper_smooth_time)
                )
        else:
            if self.freq is not None:
                parts.append("SHAPER_FREQ_%s=%.3f" % (ax, self.freq))
            if self.damping_ratio is not None:
                parts.append(
                    "DAMPING_RATIO_%s=%.6f" % (ax, self.damping_ratio)
                )
            if (
                self.shaper_type == "smooth_flatness"
                and self.smoother_window is not None
            ):
                parts.append(
                    "SMOOTHER_WINDOW_%s=%.3f" % (ax, self.smoother_window)
                )
        return parts


class FeatureProfile:
    __slots__ = (
        "accel",
        "max_x_accel",
        "max_y_accel",
        "square_corner_velocity",
        "minimum_cruise_ratio",
        "curve_junction_deviation",
        "curve_accel_ratio",
        "decel_accel_ratio",
        "shaped_corner_deviation",
        "shaped_corner_min_accel_ratio",
        "shaper_type_x",
        "shaper_type_y",
        "shaper_freq_x",
        "shaper_freq_y",
        "damping_ratio_x",
        "damping_ratio_y",
    )

    def __init__(
        self,
        accel=None,
        max_x_accel=None,
        max_y_accel=None,
        square_corner_velocity=None,
        minimum_cruise_ratio=None,
        curve_junction_deviation=None,
        curve_accel_ratio=None,
        decel_accel_ratio=None,
        shaped_corner_deviation=None,
        shaped_corner_min_accel_ratio=None,
        shaper_type_x=None,
        shaper_type_y=None,
        shaper_freq_x=None,
        shaper_freq_y=None,
        damping_ratio_x=None,
        damping_ratio_y=None,
    ):
        self.accel = accel
        self.max_x_accel = max_x_accel
        self.max_y_accel = max_y_accel
        self.square_corner_velocity = square_corner_velocity
        self.minimum_cruise_ratio = minimum_cruise_ratio
        self.curve_junction_deviation = curve_junction_deviation
        self.curve_accel_ratio = curve_accel_ratio
        self.decel_accel_ratio = decel_accel_ratio
        self.shaped_corner_deviation = shaped_corner_deviation
        self.shaped_corner_min_accel_ratio = shaped_corner_min_accel_ratio
        self.shaper_type_x = shaper_type_x
        self.shaper_type_y = shaper_type_y
        self.shaper_freq_x = shaper_freq_x
        self.shaper_freq_y = shaper_freq_y
        self.damping_ratio_x = damping_ratio_x
        self.damping_ratio_y = damping_ratio_y

    def is_empty(self):
        return all(
            getattr(self, slot) is None for slot in self.__slots__
        )

    def has_shaper_override(self):
        return any(
            v is not None
            for v in (
                self.shaper_type_x,
                self.shaper_type_y,
                self.shaper_freq_x,
                self.shaper_freq_y,
                self.damping_ratio_x,
                self.damping_ratio_y,
            )
        )


def _float_close(a, b, tol=_TOL):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return abs(a - b) <= tol


def _motion_equal(a, b):
    if a is None or b is None:
        return False
    return (
        _float_close(a.accel, b.accel)
        and _float_close(a.max_x_accel, b.max_x_accel)
        and _float_close(a.max_y_accel, b.max_y_accel)
        and _float_close(a.square_corner_velocity, b.square_corner_velocity)
        and _float_close(a.minimum_cruise_ratio, b.minimum_cruise_ratio)
        and _float_close(
            a.curve_junction_deviation, b.curve_junction_deviation
        )
        and _float_close(a.curve_accel_ratio, b.curve_accel_ratio)
        and _float_close(a.decel_accel_ratio, b.decel_accel_ratio)
        and _float_close(a.shaped_corner_deviation, b.shaped_corner_deviation)
        and _float_close(
            a.shaped_corner_min_accel_ratio, b.shaped_corner_min_accel_ratio
        )
    )


def _axis_shaper_equal(a, b):
    if a is None and b is None:
        return True
    if a is None or b is None:
        return False
    return (
        a.shaper_type == b.shaper_type
        and _float_close(a.freq, b.freq, tol=1e-3)
        and _float_close(a.damping_ratio, b.damping_ratio, tol=1e-5)
        and _float_close(a.smoother_window, b.smoother_window, tol=1e-3)
        and a.shaper_a == b.shaper_a
        and a.shaper_t == b.shaper_t
        and a.shaper_coeffs == b.shaper_coeffs
        and _float_close(a.shaper_smooth_time, b.shaper_smooth_time, tol=1e-6)
    )


def _shaper_state_equal(a, b):
    if a is None or b is None:
        return False
    return _axis_shaper_equal(a.get("x"), b.get("x")) and _axis_shaper_equal(
        a.get("y"), b.get("y")
    )


def _read_axis_shaper_spec(shaper):
    """Capture an AxisShaperSpec from a Kalico AxisInputShaper/Smoother."""
    params = getattr(shaper, "params", None)
    status = params.get_status() if params is not None else {}
    shaper_type = status.get("shaper_type")
    if shaper_type is None and hasattr(shaper, "get_type"):
        shaper_type = shaper.get_type()
    if shaper_type is None:
        return None
    freq_raw = status.get("shaper_freq", status.get("smoother_freq"))
    damping_raw = status.get("damping_ratio")
    window_raw = status.get("smoother_window")
    smooth_time_raw = status.get("shaper_smooth_time")
    return AxisShaperSpec(
        shaper_type=shaper_type,
        freq=None if freq_raw is None else float(freq_raw),
        damping_ratio=None if damping_raw is None else float(damping_raw),
        smoother_window=None if window_raw is None else float(window_raw),
        shaper_a=status.get("shaper_a"),
        shaper_t=status.get("shaper_t"),
        shaper_coeffs=status.get("shaper_coeffs"),
        shaper_smooth_time=(
            None if smooth_time_raw is None else float(smooth_time_raw)
        ),
    )


class FeatureAccel:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.gcode = self.printer.lookup_object("gcode")

        self.enabled = config.getboolean("enabled", True)
        self.enable_shaper_switching = config.getboolean(
            "enable_shaper_switching", True
        )
        self.shaper_blend_time = config.getfloat(
            "shaper_blend_time", 0.0, minval=0.0, maxval=0.250
        )
        self._cfg_max_curve_jd = config.getfloat(
            "max_curve_junction_deviation", None, minval=0.0
        )
        self._cfg_max_decel_ratio = config.getfloat(
            "max_decel_accel_ratio", None, above=0.0, maxval=4.0
        )
        self._cfg_max_shaped_corner_dev = config.getfloat(
            "max_shaped_corner_deviation", None, minval=0.0
        )

        # Parse per-feature profiles
        self.profiles = {}
        self._has_shaper_overrides = False
        self._has_curve_overrides = False
        self._has_decel_overrides = False
        self._has_shaped_corner_overrides = False
        for feat in CANONICAL_FEATURES:
            shaper_both = config.get("%s_shaper_type" % (feat,), None)
            if shaper_both is not None:
                shaper_both = shaper_both.strip().lower() or None
            shaper_x = config.get("%s_shaper_type_x" % (feat,), shaper_both)
            if shaper_x is not None:
                shaper_x = shaper_x.strip().lower() or None
            shaper_y = config.get("%s_shaper_type_y" % (feat,), shaper_both)
            if shaper_y is not None:
                shaper_y = shaper_y.strip().lower() or None

            prof = FeatureProfile(
                accel=config.getfloat(
                    "%s_accel" % (feat,), None, above=0.0
                ),
                max_x_accel=config.getfloat(
                    "%s_max_x_accel" % (feat,), None, above=0.0
                ),
                max_y_accel=config.getfloat(
                    "%s_max_y_accel" % (feat,), None, above=0.0
                ),
                square_corner_velocity=config.getfloat(
                    "%s_square_corner_velocity" % (feat,), None, minval=0.0
                ),
                minimum_cruise_ratio=config.getfloat(
                    "%s_minimum_cruise_ratio" % (feat,),
                    None,
                    minval=0.0,
                    below=1.0,
                ),
                curve_junction_deviation=config.getfloat(
                    "%s_curve_junction_deviation" % (feat,), None, minval=0.0
                ),
                curve_accel_ratio=config.getfloat(
                    "%s_curve_accel_ratio" % (feat,),
                    None,
                    above=0.0,
                    maxval=1.0,
                ),
                decel_accel_ratio=config.getfloat(
                    "%s_decel_accel_ratio" % (feat,),
                    None,
                    above=0.0,
                    maxval=4.0,
                ),
                shaped_corner_deviation=config.getfloat(
                    "%s_shaped_corner_deviation" % (feat,), None, minval=0.0
                ),
                shaped_corner_min_accel_ratio=config.getfloat(
                    "%s_shaped_corner_min_accel_ratio" % (feat,),
                    None,
                    above=0.0,
                    maxval=1.0,
                ),
                shaper_type_x=shaper_x,
                shaper_type_y=shaper_y,
                shaper_freq_x=config.getfloat(
                    "%s_shaper_freq_x" % (feat,), None, minval=0.0
                ),
                shaper_freq_y=config.getfloat(
                    "%s_shaper_freq_y" % (feat,), None, minval=0.0
                ),
                damping_ratio_x=config.getfloat(
                    "%s_damping_ratio_x" % (feat,),
                    None,
                    minval=0.0,
                    maxval=1.0,
                ),
                damping_ratio_y=config.getfloat(
                    "%s_damping_ratio_y" % (feat,),
                    None,
                    minval=0.0,
                    maxval=1.0,
                ),
            )
            if not prof.is_empty():
                self.profiles[feat] = prof
                if prof.has_shaper_override():
                    self._has_shaper_overrides = True
                if (
                    prof.curve_junction_deviation is not None
                    or prof.curve_accel_ratio is not None
                ):
                    self._has_curve_overrides = True
                if prof.decel_accel_ratio is not None:
                    self._has_decel_overrides = True
                if (
                    prof.shaped_corner_deviation is not None
                    or prof.shaped_corner_min_accel_ratio is not None
                ):
                    self._has_shaped_corner_overrides = True

        self.toolhead = None
        self.kin = None
        self.input_shaper = None
        self._has_limited_xy = False

        # Captured at klippy:connect
        self._ceiling = None
        self._baseline_motion = None
        self._baseline_shaper = None
        self._applied_motion = None
        self._applied_shaper = None

        # Active state & telemetry
        self.active_feature = "default"
        self.last_raw_feature = "default"
        self._feature_switches = 0
        self._motion_updates = 0
        self._shaper_updates = 0
        self._suppressed_motion_calls = 0
        self._suppressed_shaper_calls = 0
        self._clamped_count = 0

        self.printer.register_event_handler(
            "klippy:connect", self._handle_connect
        )
        self.gcode.register_command(
            "SET_PRINT_FEATURE",
            self.cmd_SET_PRINT_FEATURE,
            desc=self.cmd_SET_PRINT_FEATURE_help,
        )
        self.gcode.register_command(
            "FEATURE_ACCEL_ENABLE",
            self.cmd_FEATURE_ACCEL_ENABLE,
            desc=self.cmd_FEATURE_ACCEL_ENABLE_help,
        )
        self.gcode.register_command(
            "FEATURE_ACCEL_DISABLE",
            self.cmd_FEATURE_ACCEL_DISABLE,
            desc=self.cmd_FEATURE_ACCEL_DISABLE_help,
        )
        self.gcode.register_command(
            "FEATURE_ACCEL_STATUS",
            self.cmd_FEATURE_ACCEL_STATUS,
            desc=self.cmd_FEATURE_ACCEL_STATUS_help,
        )

    def _handle_connect(self):
        self.toolhead = self.printer.lookup_object("toolhead")
        self.kin = self.toolhead.get_kinematics()
        self.input_shaper = self.printer.lookup_object("input_shaper", None)
        self._has_limited_xy = hasattr(self.kin, "max_x_accel") and hasattr(
            self.kin, "max_y_accel"
        )

        orig_cfg = getattr(self.toolhead, "orig_cfg", None) or {}
        _, th_accel = self.toolhead.get_max_velocity()
        base_accel = float(orig_cfg.get("max_accel", th_accel))
        base_scv = float(
            orig_cfg.get(
                "square_corner_velocity",
                getattr(self.toolhead, "square_corner_velocity", 5.0),
            )
        )
        base_mcr = float(
            orig_cfg.get(
                "min_cruise_ratio",
                getattr(self.toolhead, "min_cruise_ratio", 0.5),
            )
        )
        base_curve_jd = float(
            orig_cfg.get(
                "curve_junction_deviation",
                getattr(self.toolhead, "curve_junction_deviation", 0.0),
            )
        )
        base_curve_ratio = float(
            orig_cfg.get(
                "curve_accel_ratio",
                getattr(self.toolhead, "curve_accel_ratio", 0.5),
            )
        )
        base_decel_ratio = float(
            orig_cfg.get(
                "decel_accel_ratio",
                getattr(self.toolhead, "decel_accel_ratio", 1.0),
            )
        )
        base_sc_dev = float(
            orig_cfg.get(
                "shaped_corner_deviation",
                getattr(self.toolhead, "shaped_corner_deviation", 0.0),
            )
        )
        base_sc_min_a = float(
            orig_cfg.get(
                "shaped_corner_min_accel_ratio",
                getattr(self.toolhead, "shaped_corner_min_accel_ratio", 1.0),
            )
        )
        if self._cfg_max_curve_jd is not None:
            ceiling_curve_jd = self._cfg_max_curve_jd
        elif base_curve_jd > 0.0:
            ceiling_curve_jd = base_curve_jd
        else:
            ceiling_curve_jd = 0.25
        if self._cfg_max_decel_ratio is not None:
            ceiling_decel_ratio = self._cfg_max_decel_ratio
        else:
            ceiling_decel_ratio = max(1.0, base_decel_ratio)
        if self._cfg_max_shaped_corner_dev is not None:
            ceiling_sc_dev = self._cfg_max_shaped_corner_dev
        elif base_sc_dev > 0.0:
            ceiling_sc_dev = base_sc_dev
        else:
            ceiling_sc_dev = 0.50
        if self._has_limited_xy:
            base_x = float(
                orig_cfg.get("max_x_accel", self.kin.max_x_accel)
            )
            base_y = float(
                orig_cfg.get("max_y_accel", self.kin.max_y_accel)
            )
        else:
            base_x = None
            base_y = None

        self._ceiling = MotionLimits(
            accel=base_accel,
            max_x_accel=base_x,
            max_y_accel=base_y,
            square_corner_velocity=base_scv,
            minimum_cruise_ratio=_MAX_CRUISE_RATIO,
            curve_junction_deviation=ceiling_curve_jd,
            curve_accel_ratio=1.0,
            decel_accel_ratio=ceiling_decel_ratio,
            shaped_corner_deviation=ceiling_sc_dev,
            shaped_corner_min_accel_ratio=1.0,
        )
        use_curve_baseline = self._has_curve_overrides or base_curve_jd > 0.0
        use_decel_baseline = (
            self._has_decel_overrides or abs(base_decel_ratio - 1.0) > _TOL
        )
        use_sc_baseline = (
            self._has_shaped_corner_overrides or base_sc_dev > 0.0
        )
        self._baseline_motion = MotionLimits(
            accel=base_accel,
            max_x_accel=base_x,
            max_y_accel=base_y,
            square_corner_velocity=base_scv,
            minimum_cruise_ratio=base_mcr,
            curve_junction_deviation=(
                base_curve_jd if use_curve_baseline else None
            ),
            curve_accel_ratio=(
                base_curve_ratio if use_curve_baseline else None
            ),
            decel_accel_ratio=(
                base_decel_ratio if use_decel_baseline else None
            ),
            shaped_corner_deviation=(
                base_sc_dev if use_sc_baseline else None
            ),
            shaped_corner_min_accel_ratio=(
                base_sc_min_a if use_sc_baseline else None
            ),
        )
        self._applied_motion = self._baseline_motion

        self._baseline_shaper = self._capture_shaper_state()
        self._applied_shaper = self._baseline_shaper
        if (
            self.shaper_blend_time > 0.0
            and self.enable_shaper_switching
            and self._has_shaper_overrides
            and self.input_shaper is not None
            and hasattr(self.input_shaper, "reserve_scan_window")
        ):
            self._reserve_shaper_blend_window()

        logging.info(
            "feature_accel: connected (enabled=%s, limited_xy=%s, "
            "profiles=%s, shaper_switching=%s)",
            self.enabled,
            self._has_limited_xy,
            sorted(self.profiles.keys()),
            self.enable_shaper_switching and self._has_shaper_overrides,
        )

    def _capture_shaper_state(self):
        if self.input_shaper is None:
            return None
        state = {}
        for shaper in self.input_shaper.get_shapers():
            axis = shaper.get_axis().lower()
            spec = _read_axis_shaper_spec(shaper)
            if spec is not None:
                state[axis] = spec
        return state if state else None

    def _clamp_motion(self, target):
        clamped = False
        accel = target.accel
        if accel > self._ceiling.accel + _TOL:
            accel = self._ceiling.accel
            clamped = True
        elif accel <= 0.0:
            accel = self._baseline_motion.accel
            clamped = True

        max_x = target.max_x_accel
        max_y = target.max_y_accel
        if self._has_limited_xy:
            if max_x is None:
                max_x = self._baseline_motion.max_x_accel
            if max_x > self._ceiling.max_x_accel + _TOL:
                max_x = self._ceiling.max_x_accel
                clamped = True
            elif max_x <= 0.0:
                max_x = self._baseline_motion.max_x_accel
                clamped = True

            if max_y is None:
                max_y = self._baseline_motion.max_y_accel
            if max_y > self._ceiling.max_y_accel + _TOL:
                max_y = self._ceiling.max_y_accel
                clamped = True
            elif max_y <= 0.0:
                max_y = self._baseline_motion.max_y_accel
                clamped = True
        else:
            max_x = None
            max_y = None

        scv = target.square_corner_velocity
        if scv > self._ceiling.square_corner_velocity + _TOL:
            scv = self._ceiling.square_corner_velocity
            clamped = True
        elif scv < 0.0:
            scv = 0.0
            clamped = True

        mcr = target.minimum_cruise_ratio
        if mcr > _MAX_CRUISE_RATIO + _TOL:
            mcr = _MAX_CRUISE_RATIO
            clamped = True
        elif mcr < 0.0:
            mcr = 0.0
            clamped = True

        cjd = target.curve_junction_deviation
        if cjd is not None:
            if cjd > self._ceiling.curve_junction_deviation + _TOL:
                cjd = self._ceiling.curve_junction_deviation
                clamped = True
            elif cjd < 0.0:
                cjd = 0.0
                clamped = True

        car = target.curve_accel_ratio
        if car is not None:
            if car > 1.0 + _TOL:
                car = 1.0
                clamped = True
            elif car <= 0.0:
                car = (
                    self._baseline_motion.curve_accel_ratio
                    if self._baseline_motion.curve_accel_ratio is not None
                    else 0.5
                )
                clamped = True

        dar = target.decel_accel_ratio
        if dar is not None:
            if dar > self._ceiling.decel_accel_ratio + _TOL:
                dar = self._ceiling.decel_accel_ratio
                clamped = True
            elif dar <= 0.0:
                dar = (
                    self._baseline_motion.decel_accel_ratio
                    if self._baseline_motion.decel_accel_ratio is not None
                    else 1.0
                )
                clamped = True

        scd = target.shaped_corner_deviation
        if scd is not None:
            if scd > self._ceiling.shaped_corner_deviation + _TOL:
                scd = self._ceiling.shaped_corner_deviation
                clamped = True
            elif scd < 0.0:
                scd = 0.0
                clamped = True

        scm = target.shaped_corner_min_accel_ratio
        if scm is not None:
            if scm > 1.0 + _TOL:
                scm = 1.0
                clamped = True
            elif scm <= 0.0:
                scm = (
                    self._baseline_motion.shaped_corner_min_accel_ratio
                    if self._baseline_motion.shaped_corner_min_accel_ratio
                    is not None
                    else 1.0
                )
                clamped = True

        if clamped:
            self._clamped_count += 1
        return MotionLimits(
            accel, max_x, max_y, scv, mcr, cjd, car, dar, scd, scm
        )

    def _resolve_profile(self, feature):
        prof = self.profiles.get(feature)
        if prof is None and feature != "default":
            prof = self.profiles.get("default")
        return prof

    def _resolve_target_motion(self, feature, inline_overrides=None):
        prof = self._resolve_profile(feature)
        base = self._baseline_motion
        ovr = inline_overrides or {}

        accel = ovr.get("accel")
        if accel is None and prof is not None:
            accel = prof.accel
        if accel is None:
            accel = base.accel

        max_x = ovr.get("max_x_accel")
        if max_x is None and prof is not None:
            max_x = prof.max_x_accel
        if max_x is None:
            max_x = base.max_x_accel

        max_y = ovr.get("max_y_accel")
        if max_y is None and prof is not None:
            max_y = prof.max_y_accel
        if max_y is None:
            max_y = base.max_y_accel

        scv = ovr.get("square_corner_velocity")
        if scv is None and prof is not None:
            scv = prof.square_corner_velocity
        if scv is None:
            scv = base.square_corner_velocity

        mcr = ovr.get("minimum_cruise_ratio")
        if mcr is None and prof is not None:
            mcr = prof.minimum_cruise_ratio
        if mcr is None:
            mcr = base.minimum_cruise_ratio

        cjd = ovr.get("curve_junction_deviation")
        if cjd is None and prof is not None:
            cjd = prof.curve_junction_deviation
        if cjd is None:
            cjd = base.curve_junction_deviation

        car = ovr.get("curve_accel_ratio")
        if car is None and prof is not None:
            car = prof.curve_accel_ratio
        if car is None:
            car = base.curve_accel_ratio

        dar = ovr.get("decel_accel_ratio")
        if dar is None and prof is not None:
            dar = prof.decel_accel_ratio
        if dar is None:
            dar = base.decel_accel_ratio

        scd = ovr.get("shaped_corner_deviation")
        if scd is None and prof is not None:
            scd = prof.shaped_corner_deviation
        if scd is None:
            scd = base.shaped_corner_deviation

        scm = ovr.get("shaped_corner_min_accel_ratio")
        if scm is None and prof is not None:
            scm = prof.shaped_corner_min_accel_ratio
        if scm is None:
            scm = base.shaped_corner_min_accel_ratio

        return self._clamp_motion(
            MotionLimits(
                accel, max_x, max_y, scv, mcr, cjd, car, dar, scd, scm
            )
        )

    def _resolve_target_shaper(self, feature):
        if (
            not self.enable_shaper_switching
            or not self._has_shaper_overrides
            or self._baseline_shaper is None
        ):
            return None
        prof = self._resolve_profile(feature)
        if prof is None or not prof.has_shaper_override():
            return dict(self._baseline_shaper)

        result = {}
        for axis in ("x", "y"):
            base_ax = self._baseline_shaper.get(axis)
            if base_ax is None:
                continue
            ov_type = getattr(prof, "shaper_type_%s" % (axis,))
            ov_freq = getattr(prof, "shaper_freq_%s" % (axis,))
            ov_damp = getattr(prof, "damping_ratio_%s" % (axis,))
            if ov_type is None and ov_freq is None and ov_damp is None:
                result[axis] = base_ax
            else:
                shaper_type = (
                    ov_type if ov_type is not None else base_ax.shaper_type
                )
                freq = ov_freq if ov_freq is not None else base_ax.freq
                damp = (
                    ov_damp
                    if ov_damp is not None
                    else base_ax.damping_ratio
                )
                window = (
                    base_ax.smoother_window
                    if shaper_type == "smooth_flatness"
                    else None
                )
                result[axis] = AxisShaperSpec(
                    shaper_type=shaper_type,
                    freq=freq,
                    damping_ratio=damp,
                    smoother_window=window,
                )
        return result

    def _apply_motion(self, target):
        if _motion_equal(target, self._applied_motion):
            self._suppressed_motion_calls += 1
            return False
        parts = ["SET_VELOCITY_LIMIT", "ACCEL=%.3f" % (target.accel,)]
        if self._has_limited_xy:
            parts.append("X_ACCEL=%.3f" % (target.max_x_accel,))
            parts.append("Y_ACCEL=%.3f" % (target.max_y_accel,))
        parts.append(
            "SQUARE_CORNER_VELOCITY=%.3f" % (target.square_corner_velocity,)
        )
        parts.append(
            "MINIMUM_CRUISE_RATIO=%.4f" % (target.minimum_cruise_ratio,)
        )
        if target.curve_junction_deviation is not None:
            parts.append(
                "CURVE_JUNCTION_DEVIATION=%.6f"
                % (target.curve_junction_deviation,)
            )
        if target.curve_accel_ratio is not None:
            parts.append(
                "CURVE_ACCEL_RATIO=%.4f" % (target.curve_accel_ratio,)
            )
        if target.decel_accel_ratio is not None:
            parts.append(
                "DECEL_ACCEL_RATIO=%.4f" % (target.decel_accel_ratio,)
            )
        if target.shaped_corner_deviation is not None:
            parts.append(
                "SHAPED_CORNER_DEVIATION=%.6f"
                % (target.shaped_corner_deviation,)
            )
        if target.shaped_corner_min_accel_ratio is not None:
            parts.append(
                "SHAPED_CORNER_MIN_ACCEL_RATIO=%.4f"
                % (target.shaped_corner_min_accel_ratio,)
            )
        self.gcode.run_script_from_command(" ".join(parts))
        self._applied_motion = target
        self._motion_updates += 1
        return True

    def _reserve_shaper_blend_window(self):
        """Reserve the largest scan window across baseline and feature shaper
        profiles so zero-stop blended switching never triggers a flush."""
        from . import shaper_defs

        shaper_inits = {s.name: s.init_func for s in shaper_defs.INPUT_SHAPERS}
        smoother_inits = {
            s.name: s.init_func for s in shaper_defs.INPUT_SMOOTHERS
        }
        max_pre = 0.0
        max_post = 0.0
        all_features = ("default",) + tuple(self.profiles.keys())
        for feat in all_features:
            target = self._resolve_target_shaper(feat)
            if not target:
                continue
            for spec in target.values():
                if spec is None or not spec.freq or spec.freq <= 0.0:
                    continue
                damp = (
                    spec.damping_ratio
                    if spec.damping_ratio is not None
                    else shaper_defs.DEFAULT_DAMPING_RATIO
                )
                st = spec.shaper_type
                if st in shaper_inits:
                    A, T = shaper_inits[st](spec.freq, damp)
                    if A and T:
                        t_offs = shaper_defs.get_shaper_offset(A, T)
                        max_pre = max(max_pre, max(0.0, t_offs - T[0]))
                        max_post = max(max_post, max(0.0, T[-1] - t_offs))
                elif st in smoother_inits:
                    if st == "smooth_flatness" and spec.smoother_window:
                        C, t_sm = shaper_defs.get_flatness_smoother(
                            spec.freq, damp, window_alpha=spec.smoother_window
                        )
                    else:
                        C, t_sm = smoother_inits[st](spec.freq, damp)
                    if t_sm > 0.0:
                        t_offs = shaper_defs.get_smoother_offset(
                            C, t_sm, normalized=False
                        )
                        hst = 0.5 * t_sm
                        max_pre = max(max_pre, max(0.0, hst + t_offs))
                        max_post = max(max_post, max(0.0, hst - t_offs))
        if max_pre > 0.0 or max_post > 0.0:
            self.input_shaper.reserve_scan_window(max_pre, max_post)

    def _apply_shaper(self, target):
        if target is None or self._baseline_shaper is None:
            return False
        if _shaper_state_equal(target, self._applied_shaper):
            self._suppressed_shaper_calls += 1
            return False
        args = []
        for axis in ("x", "y"):
            new_ax = target.get(axis)
            cur_ax = (
                None
                if self._applied_shaper is None
                else self._applied_shaper.get(axis)
            )
            if new_ax is not None and not _axis_shaper_equal(new_ax, cur_ax):
                args.extend(new_ax.format_gcode_args(axis))
        if not args:
            self._suppressed_shaper_calls += 1
            return False
        if self.shaper_blend_time > 0.0:
            args.append("BLEND_TIME=%.4f" % (self.shaper_blend_time,))
        self.gcode.run_script_from_command("SET_INPUT_SHAPER " + " ".join(args))
        self._applied_shaper = target
        self._shaper_updates += 1
        return True

    def _apply_feature(self, feature, inline_overrides=None):
        target_motion = self._resolve_target_motion(feature, inline_overrides)
        self._apply_motion(target_motion)
        target_shaper = self._resolve_target_shaper(feature)
        if target_shaper is not None:
            self._apply_shaper(target_shaper)

    def _restore_baseline(self):
        if self._baseline_motion is not None:
            self._apply_motion(self._baseline_motion)
        if (
            self._baseline_shaper is not None
            and self._has_shaper_overrides
        ):
            self._apply_shaper(dict(self._baseline_shaper))

    cmd_SET_PRINT_FEATURE_help = (
        "Switch active motion/shaper profile for a slicer feature tag"
    )

    def cmd_SET_PRINT_FEATURE(self, gcmd):
        raw_feature = gcmd.get("FEATURE", None)
        if raw_feature is None:
            raw_feature = gcmd.get("TYPE", "default")
        canonical = normalize_feature_name(raw_feature)
        prev = self.active_feature
        self.last_raw_feature = str(raw_feature)
        self.active_feature = canonical
        if canonical != prev:
            self._feature_switches += 1

        if not self.enabled:
            return

        inline_overrides = {}
        accel = gcmd.get_float("ACCEL", None)
        if accel is not None:
            inline_overrides["accel"] = accel
        x_accel = gcmd.get_float("X_ACCEL", None)
        if x_accel is not None:
            inline_overrides["max_x_accel"] = x_accel
        y_accel = gcmd.get_float("Y_ACCEL", None)
        if y_accel is not None:
            inline_overrides["max_y_accel"] = y_accel
        scv = gcmd.get_float("SQUARE_CORNER_VELOCITY", None)
        if scv is not None:
            inline_overrides["square_corner_velocity"] = scv
        mcr = gcmd.get_float("MINIMUM_CRUISE_RATIO", None)
        if mcr is not None:
            inline_overrides["minimum_cruise_ratio"] = mcr
        cjd = gcmd.get_float("CURVE_JUNCTION_DEVIATION", None)
        if cjd is not None:
            inline_overrides["curve_junction_deviation"] = cjd
        car = gcmd.get_float("CURVE_ACCEL_RATIO", None)
        if car is not None:
            inline_overrides["curve_accel_ratio"] = car
        dar = gcmd.get_float("DECEL_ACCEL_RATIO", None)
        if dar is not None:
            inline_overrides["decel_accel_ratio"] = dar
        scd = gcmd.get_float("SHAPED_CORNER_DEVIATION", None)
        if scd is not None:
            inline_overrides["shaped_corner_deviation"] = scd
        scm = gcmd.get_float("SHAPED_CORNER_MIN_ACCEL_RATIO", None)
        if scm is not None:
            inline_overrides["shaped_corner_min_accel_ratio"] = scm

        self._apply_feature(canonical, inline_overrides or None)

    cmd_FEATURE_ACCEL_ENABLE_help = (
        "Enable feature-aware dynamic acceleration and shaper switching"
    )

    def cmd_FEATURE_ACCEL_ENABLE(self, gcmd):
        self.enabled = True
        self._apply_feature(self.active_feature)
        gcmd.respond_info(
            "feature_accel: enabled (active_feature=%s)"
            % (self.active_feature,)
        )

    cmd_FEATURE_ACCEL_DISABLE_help = (
        "Disable feature-aware switching and restore baseline limits/shaper"
    )

    def cmd_FEATURE_ACCEL_DISABLE(self, gcmd):
        self.enabled = False
        self._restore_baseline()
        gcmd.respond_info(
            "feature_accel: disabled (baseline limits and shaper restored)"
        )

    cmd_FEATURE_ACCEL_STATUS_help = (
        "Report feature_accel state, active profile, and telemetry"
    )

    def cmd_FEATURE_ACCEL_STATUS(self, gcmd):
        st = self.get_status()
        parts = [
            "feature_accel: enabled=%s" % (st["enabled"],),
            "feature=%s" % (st["active_feature"],),
            "accel=%.1f" % (st["effective_accel"],),
        ]
        if self._has_limited_xy:
            parts.append("x_accel=%.1f" % (st["effective_max_x_accel"],))
            parts.append("y_accel=%.1f" % (st["effective_max_y_accel"],))
        parts.extend(
            [
                "scv=%.2f" % (st["effective_square_corner_velocity"],),
                "mcr=%.3f" % (st["effective_minimum_cruise_ratio"],),
                "shaper_x=%s" % (st["active_shaper_type_x"],),
                "shaper_y=%s" % (st["active_shaper_type_y"],),
                "motion_updates=%d" % (st["motion_updates"],),
                "shaper_updates=%d" % (st["shaper_updates"],),
                "suppressed_motion=%d" % (st["suppressed_motion_calls"],),
                "suppressed_shaper=%d" % (st["suppressed_shaper_calls"],),
                "clamped=%d" % (st["clamped_count"],),
            ]
        )
        gcmd.respond_info(" ".join(parts))

    def get_status(self, eventtime=None):
        eff = self._applied_motion
        sh = self._applied_shaper or {}
        sx = sh.get("x")
        sy = sh.get("y")
        return {
            "enabled": self.enabled,
            "active_feature": self.active_feature,
            "last_raw_feature": self.last_raw_feature,
            "limited_xy": self._has_limited_xy,
            "shaper_switching_active": (
                self.enable_shaper_switching
                and self._has_shaper_overrides
                and self._baseline_shaper is not None
            ),
            "effective_accel": eff.accel if eff is not None else 0.0,
            "effective_max_x_accel": (
                eff.max_x_accel if eff is not None else None
            ),
            "effective_max_y_accel": (
                eff.max_y_accel if eff is not None else None
            ),
            "effective_square_corner_velocity": (
                eff.square_corner_velocity if eff is not None else 0.0
            ),
            "effective_minimum_cruise_ratio": (
                eff.minimum_cruise_ratio if eff is not None else 0.0
            ),
            "effective_curve_junction_deviation": (
                eff.curve_junction_deviation if eff is not None else None
            ),
            "effective_curve_accel_ratio": (
                eff.curve_accel_ratio if eff is not None else None
            ),
            "effective_decel_accel_ratio": (
                eff.decel_accel_ratio if eff is not None else None
            ),
            "effective_shaped_corner_deviation": (
                eff.shaped_corner_deviation if eff is not None else None
            ),
            "effective_shaped_corner_min_accel_ratio": (
                eff.shaped_corner_min_accel_ratio if eff is not None else None
            ),
            "active_shaper_type_x": (
                sx.shaper_type if sx is not None else None
            ),
            "active_shaper_type_y": (
                sy.shaper_type if sy is not None else None
            ),
            "feature_switches": self._feature_switches,
            "motion_updates": self._motion_updates,
            "shaper_updates": self._shaper_updates,
            "suppressed_motion_calls": self._suppressed_motion_calls,
            "suppressed_shaper_calls": self._suppressed_shaper_calls,
            "clamped_count": self._clamped_count,
        }


def load_config(config):
    return FeatureAccel(config)
