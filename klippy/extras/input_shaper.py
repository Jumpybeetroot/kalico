# Kinematic input shaper to minimize motion vibrations in XY plane
#
# Copyright (C) 2019-2020  Kevin O'Connor <kevin@koconnor.net>
# Copyright (C) 2020-2023  Dmitry Butyugin <dmbutyugin@google.com>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import collections
import logging
import math

from klippy import chelper

from . import extruder_smoother, shaper_defs


def _calc_radial_shrinkage_coeff(moments, freq, damping_ratio, include_belt):
    """Return second-order circular radial shrinkage coefficient k (s^2) so
    a circle of radius R traversed at speed v shrinks by k * v^2 / R.

    Motor-side convolution shrinks radius by 0.5 * mu2 * v^2 / R, while the
    flexible belt stretches outward under centripetal acceleration by
    (1 - 2 * zeta^2) / wn^2 * v^2 / R. Subtracting the belt term yields the
    exact physical toolhead shrinkage for both standard shapers/smoothers and
    inverse-model smoothers (where it collapses algebraically to 0.5 * mu2 of
    the pure toolhead bell).
    """
    k_mot = 0.5 * moments.mu2
    if k_mot <= 0.0:
        return 0.0
    if include_belt and freq > 0.0:
        wn = 2.0 * math.pi * freq
        belt_expand = (1.0 - 2.0 * damping_ratio * damping_ratio) / (wn * wn)
        return max(0.0, k_mot - belt_expand)
    return k_mot


def parse_float_list(list_str):
    def parse_str(s):
        res = []
        for line in s.split("\n"):
            for coeff in line.split(","):
                res.append(float(coeff.strip()))
        return res

    try:
        return parse_str(list_str)
    except:
        return None


class TypedInputShaperParams:
    shapers = {s.name: s.init_func for s in shaper_defs.INPUT_SHAPERS}

    def __init__(self, axis, shaper_type, config):
        self.axis = axis
        self.shaper_type = shaper_type
        self.damping_ratio = shaper_defs.DEFAULT_DAMPING_RATIO
        self.shaper_freq = 0.0
        if config is not None:
            if shaper_type not in self.shapers:
                raise config.error(
                    "Unsupported shaper type: %s" % (shaper_type,)
                )
            self.damping_ratio = config.getfloat(
                "damping_ratio_" + axis,
                self.damping_ratio,
                minval=0.0,
                maxval=1.0,
            )
            # Accept smoother_freq_* as an alias: a saved calibration may
            # leave it in the config after switching from a smoother type
            smoother_freq = config.getfloat(
                "smoother_freq_" + axis, self.shaper_freq, minval=0.0
            )
            self.shaper_freq = config.getfloat(
                "shaper_freq_" + axis, smoother_freq, minval=0.0
            )

    def get_type(self):
        return self.shaper_type

    def get_axis(self):
        return self.axis

    def update(self, shaper_type, gcmd):
        if shaper_type not in self.shapers:
            raise gcmd.error("Unsupported shaper type: %s" % (shaper_type,))
        axis = self.axis.upper()
        self.damping_ratio = gcmd.get_float(
            "DAMPING_RATIO_" + axis, self.damping_ratio, minval=0.0, maxval=1.0
        )
        self.shaper_freq = gcmd.get_float(
            "SHAPER_FREQ_" + axis, self.shaper_freq, minval=0.0
        )
        self.shaper_type = shaper_type

    def get_shaper(self):
        if not self.shaper_freq:
            A, T = shaper_defs.get_none_shaper()
        else:
            A, T = self.shapers[self.shaper_type](
                self.shaper_freq, self.damping_ratio
            )
        return len(A), A, T

    def get_status(self):
        return collections.OrderedDict(
            [
                ("shaper_type", self.shaper_type),
                ("shaper_freq", "%.3f" % (self.shaper_freq,)),
                ("damping_ratio", "%.6f" % (self.damping_ratio,)),
            ]
        )


class CustomInputShaperParams:
    SHAPER_TYPE = "custom"

    def __init__(self, axis, config):
        self.axis = axis
        self.n, self.A, self.T = 0, [], []
        if config is not None:
            shaper_a_str = config.get("shaper_a_" + axis)
            shaper_t_str = config.get("shaper_t_" + axis)
            self.n, self.A, self.T = self._parse_custom_shaper(
                shaper_a_str, shaper_t_str, config.error
            )

    def get_type(self):
        return self.SHAPER_TYPE

    def get_axis(self):
        return self.axis

    def update(self, shaper_type, gcmd):
        if shaper_type != self.SHAPER_TYPE:
            raise gcmd.error("Unsupported shaper type: %s" % (shaper_type,))
        axis = self.axis.upper()
        shaper_a_str = gcmd.get("SHAPER_A_" + axis, None)
        shaper_t_str = gcmd.get("SHAPER_T_" + axis, None)
        if (shaper_a_str is None) != (shaper_t_str is None):
            raise gcmd.error(
                "Both SHAPER_A_%s and SHAPER_T_%s parameters"
                " must be provided" % (axis, axis)
            )
        if shaper_a_str is not None:
            self.n, self.A, self.T = self._parse_custom_shaper(
                shaper_a_str, shaper_t_str, gcmd.error
            )

    def _parse_custom_shaper(self, custom_a_str, custom_t_str, parse_error):
        A = parse_float_list(custom_a_str)
        if A is None:
            raise parse_error("Invalid shaper A string: '%s'" % (custom_a_str,))
        if min([abs(a) for a in A]) < 0.001:
            raise parse_error("All shaper A coefficients must be non-zero")
        if sum(A) < 0.001:
            raise parse_error(
                "Shaper A parameter must sum up to a positive number"
            )
        T = parse_float_list(custom_t_str)
        if T is None:
            raise parse_error("Invalid shaper T string: '%s'" % (custom_t_str,))
        if T != sorted(T):
            raise parse_error("Shaper T parameter is not ordered: %s" % (T,))
        if len(A) != len(T):
            raise parse_error(
                "Shaper A and T parameters must have the same length:"
                " %d vs %d"
                % (
                    len(A),
                    len(T),
                )
            )
        dur = T[-1] - T[0]
        if len(T) > 1 and dur < 0.001:
            raise parse_error(
                "Shaper duration is too small (%.6f sec)" % (dur,)
            )
        if dur > 0.2:
            raise parse_error(
                "Shaper duration is too large (%.6f sec)" % (dur,)
            )
        return len(A), A, T

    def get_shaper(self):
        return self.n, self.A, self.T

    def get_status(self):
        return collections.OrderedDict(
            [
                ("shaper_type", self.SHAPER_TYPE),
                ("shaper_a", ",".join(["%.6f" % (a,) for a in self.A])),
                ("shaper_t", ",".join(["%.6f" % (t,) for t in self.T])),
            ]
        )


class AxisInputShaper:
    def __init__(self, params):
        self.params = params
        self.n, self.A, self.T = params.get_shaper()
        self.t_offs = shaper_defs.get_shaper_offset(self.A, self.T)
        self.saved = None

    def get_name(self):
        return "shaper_" + self.get_axis()

    def get_type(self):
        return self.params.get_type()

    def get_axis(self):
        return self.params.get_axis()

    def is_extruder_smoothing(self, exact_mode):
        # Custom shapers have no fitted extruder smoother counterpart,
        # they are applied to the extruder exactly (as a convolution)
        return (
            not exact_mode
            and self.A
            and self.get_type() != CustomInputShaperParams.SHAPER_TYPE
        )

    def is_enabled(self):
        return self.n > 0

    def get_corner_moments(self):
        if not self.n:
            return shaper_defs.ZERO_CORNER_MOMENTS
        return shaper_defs.calc_shaper_corner_moments(self.A, self.T)

    def get_radial_shrinkage_coeff(self, include_belt=True):
        if not self.n:
            return 0.0
        freq = float(getattr(self.params, "shaper_freq", 0.0) or 0.0)
        zeta = float(
            getattr(
                self.params,
                "damping_ratio",
                shaper_defs.DEFAULT_DAMPING_RATIO,
            )
        )
        return _calc_radial_shrinkage_coeff(
            self.get_corner_moments(), freq, zeta, include_belt
        )

    def get_scan_window(self):
        if not self.n:
            return (0.0, 0.0)
        return (
            max(0.0, self.t_offs - self.T[0]),
            max(0.0, self.T[-1] - self.t_offs),
        )

    def snapshot(self):
        return ("shaper", self.get_axis(), self.n, list(self.A), list(self.T))

    def update(self, shaper_type, gcmd):
        self.params.update(shaper_type, gcmd)
        self.n, self.A, self.T = self.params.get_shaper()
        self.t_offs = shaper_defs.get_shaper_offset(self.A, self.T)

    def update_stepper_kinematics(self, sk):
        ffi_main, ffi_lib = chelper.get_ffi()
        axis = self.get_axis().encode()
        success = (
            ffi_lib.input_shaper_set_shaper_params(
                sk, axis, self.n, self.A, self.T
            )
            == 0
        )
        if not success:
            self.disable_shaping()
            ffi_lib.input_shaper_set_shaper_params(
                sk, axis, self.n, self.A, self.T
            )
        return success

    def update_extruder_kinematics(self, sk, exact_mode):
        ffi_main, ffi_lib = chelper.get_ffi()
        axis = self.get_axis().encode()
        if not self.is_extruder_smoothing(exact_mode):
            # Make sure to disable any active input smoothing
            coeffs, smooth_time = [], 0.0
            success = (
                ffi_lib.extruder_set_smoothing_params(
                    sk, axis, len(coeffs), coeffs, smooth_time, 0.0
                )
                == 0
            )
            success = (
                ffi_lib.extruder_set_shaper_params(
                    sk, axis, self.n, self.A, self.T
                )
                == 0
            )
        else:
            shaper_type = self.get_type()
            status = self.params.get_status()
            damping_ratio = float(
                status.get("damping_ratio", shaper_defs.DEFAULT_DAMPING_RATIO)
            )

            C_e, t_sm = extruder_smoother.get_extruder_smoother(
                shaper_type,
                self.T[-1] - self.T[0],
                damping_ratio,
                normalize_coeffs=False,
            )
            smoother_offset = self.t_offs - 0.5 * t_sm
            success = (
                ffi_lib.extruder_set_smoothing_params(
                    sk, axis, len(C_e), C_e, t_sm, smoother_offset
                )
                == 0
            )
        if not success:
            self.disable_shaping()
            ffi_lib.extruder_set_shaper_params(sk, axis, self.n, self.A, self.T)
        return success

    def disable_shaping(self):
        was_enabled = False
        if self.saved is None and self.n:
            self.saved = (self.n, self.A, self.T)
            was_enabled = True
        A, T = shaper_defs.get_none_shaper()
        self.n, self.A, self.T = len(A), A, T
        return was_enabled

    def enable_shaping(self):
        if self.saved is None:
            # Input shaper was not disabled
            return False
        self.n, self.A, self.T = self.saved
        self.saved = None
        return True

    def report(self, gcmd):
        info = " ".join(
            [
                "%s_%s:%s" % (key, self.get_axis(), value)
                for (key, value) in self.params.get_status().items()
            ]
        )
        gcmd.respond_info(info)


class TypedInputSmootherParams:
    smoothers = {s.name: s.init_func for s in shaper_defs.INPUT_SMOOTHERS}

    def __init__(self, axis, smoother_type, config):
        self.axis = axis
        self.smoother_type = smoother_type
        self.smoother_freq = 0.0
        self.damping_ratio = shaper_defs.DEFAULT_DAMPING_RATIO
        # Smoothing window of smooth_flatness in belt periods; None = default
        self.smoother_window = None
        if config is not None:
            if smoother_type not in self.smoothers:
                raise config.error(
                    "Unsupported shaper type: %s" % (smoother_type,)
                )
            self.smoother_window = config.getfloat(
                "smoother_window_" + axis,
                None,
                minval=shaper_defs.FLATNESS_WINDOW_ALPHA_MIN,
                maxval=shaper_defs.FLATNESS_WINDOW_ALPHA_MAX,
            )
            # Accept shaper_freq_* as an alias: SHAPER_CALIBRATE and other
            # tools store smoother recommendations under that name
            shaper_freq = config.getfloat(
                "shaper_freq_" + axis, self.smoother_freq, minval=0.0
            )
            self.smoother_freq = config.getfloat(
                "smoother_freq_" + axis, shaper_freq, minval=0.0
            )
            self.damping_ratio = config.getfloat(
                "damping_ratio_" + axis,
                self.damping_ratio,
                minval=0.0,
                maxval=1.0,
            )

    def get_type(self):
        return self.smoother_type

    def get_axis(self):
        return self.axis

    def update(self, smoother_type, gcmd):
        if smoother_type not in self.smoothers:
            raise gcmd.error("Unsupported shaper type: %s" % (smoother_type,))
        axis = self.axis.upper()
        shaper_freq = gcmd.get_float(
            "SHAPER_FREQ_" + axis, self.smoother_freq, minval=0.0
        )
        self.smoother_freq = gcmd.get_float(
            "SMOOTHER_FREQ_" + axis, shaper_freq, minval=0.0
        )
        self.damping_ratio = gcmd.get_float(
            "DAMPING_RATIO_" + axis, self.damping_ratio, minval=0.0, maxval=1.0
        )
        self.smoother_window = gcmd.get_float(
            "SMOOTHER_WINDOW_" + axis,
            self.smoother_window,
            minval=shaper_defs.FLATNESS_WINDOW_ALPHA_MIN,
            maxval=shaper_defs.FLATNESS_WINDOW_ALPHA_MAX,
        )
        self.smoother_type = smoother_type

    def _window_alpha(self):
        """Window override, which only smooth_flatness has."""
        if self.smoother_type != "smooth_flatness":
            return None
        return self.smoother_window

    def get_smoother(self):
        if not self.smoother_freq:
            C, tsm = shaper_defs.get_none_smoother()
        elif self._window_alpha() is not None:
            C, tsm = shaper_defs.get_flatness_smoother(
                self.smoother_freq,
                self.damping_ratio,
                normalize_coeffs=False,
                window_alpha=self._window_alpha(),
            )
        else:
            C, tsm = self.smoothers[self.smoother_type](
                self.smoother_freq, self.damping_ratio, normalize_coeffs=False
            )
        return len(C), C, tsm

    def get_stretch_kernel(self):
        """(n, coeffs, t_sm, reference freq) of the belt-stretch term that a
        belt-frequency map scales, or None when this smoother has none."""
        if self.smoother_type != "smooth_flatness" or not self.smoother_freq:
            return None
        C, tsm = shaper_defs.get_flatness_stretch_kernel(
            self.smoother_freq,
            normalize_coeffs=False,
            window_alpha=self._window_alpha(),
        )
        return len(C), C, tsm, self.smoother_freq

    def get_status(self):
        status = collections.OrderedDict(
            [
                ("shaper_type", self.smoother_type),
                ("smoother_freq", "%.3f" % (self.smoother_freq,)),
                ("damping_ratio", "%.6f" % (self.damping_ratio,)),
            ]
        )
        if self._window_alpha() is not None:
            status["smoother_window"] = "%.3f" % (self._window_alpha(),)
        return status


class CustomInputSmootherParams:
    SHAPER_TYPE = "smoother"

    def __init__(self, axis, config):
        self.axis = axis
        self.coeffs, self.smooth_time = shaper_defs.get_none_smoother()
        if config is not None:
            self.smooth_time = config.getfloat(
                "smooth_time_" + axis, self.smooth_time, minval=0.0
            )
            self.coeffs = list(
                reversed(config.getfloatlist("coeffs_" + axis, self.coeffs))
            )

    def get_type(self):
        return self.SHAPER_TYPE

    def get_axis(self):
        return self.axis

    def update(self, shaper_type, gcmd):
        if shaper_type != self.SHAPER_TYPE:
            raise gcmd.error("Unsupported shaper type: %s" % (shaper_type,))
        axis = self.axis.upper()
        self.smooth_time = gcmd.get_float(
            "SMOOTH_TIME_" + axis, self.smooth_time
        )
        coeffs_str = gcmd.get("COEFFS_" + axis, None)
        if coeffs_str is not None:
            try:
                coeffs = parse_float_list(coeffs_str)
                coeffs.reverse()
            except:
                raise gcmd.error("Invalid format for COEFFS parameter")
            self.coeffs = coeffs

    def get_smoother(self):
        return len(self.coeffs), self.coeffs, self.smooth_time

    def get_status(self):
        return collections.OrderedDict(
            [
                ("shaper_type", self.SHAPER_TYPE),
                (
                    "shaper_coeffs",
                    ",".join(["%.9e" % (a,) for a in reversed(self.coeffs)]),
                ),
                ("shaper_smooth_time", self.smooth_time),
            ]
        )


class AxisInputSmoother:
    def __init__(self, params):
        self.params = params
        self.n, self.coeffs, self.smooth_time = params.get_smoother()
        self.t_offs = shaper_defs.get_smoother_offset(
            self.coeffs, self.smooth_time, normalized=False
        )
        self.saved_smooth_time = 0.0

    def get_name(self):
        return "smoother_" + self.get_axis()

    def get_motor_accel_factor(self):
        # Upper bound on motor acceleration relative to the commanded
        # toolhead acceleration (the kernel's L1 norm): above 1.0 for the
        # inverse-model smoothers, whose negative lobes pre-lead belt stretch
        if not self.is_enabled():
            return 1.0
        return shaper_defs.get_smoother_l1_norm(
            self.coeffs, self.smooth_time, normalized=False
        )

    def get_type(self):
        return self.params.get_type()

    def get_axis(self):
        return self.params.get_axis()

    def is_extruder_smoothing(self, exact_mode):
        return True

    def is_enabled(self):
        return self.smooth_time > 0.0

    def get_corner_moments(self):
        if not self.is_enabled():
            return shaper_defs.ZERO_CORNER_MOMENTS
        return shaper_defs.calc_smoother_corner_moments(
            self.coeffs, self.smooth_time, normalized=False
        )

    def get_radial_shrinkage_coeff(self, include_belt=True):
        if not self.is_enabled():
            return 0.0
        freq = float(getattr(self.params, "smoother_freq", 0.0) or 0.0)
        zeta = float(
            getattr(
                self.params,
                "damping_ratio",
                shaper_defs.DEFAULT_DAMPING_RATIO,
            )
        )
        return _calc_radial_shrinkage_coeff(
            self.get_corner_moments(), freq, zeta, include_belt
        )

    def get_scan_window(self):
        if self.smooth_time <= 0.0:
            return (0.0, 0.0)
        hst = 0.5 * self.smooth_time
        return (
            max(0.0, hst + self.t_offs),
            max(0.0, hst - self.t_offs),
        )

    def snapshot(self):
        return (
            "smoother",
            self.get_axis(),
            self.n,
            list(self.coeffs),
            float(self.smooth_time),
        )

    def update(self, shaper_type, gcmd):
        self.params.update(shaper_type, gcmd)
        self.n, self.coeffs, self.smooth_time = self.params.get_smoother()
        self.t_offs = shaper_defs.get_smoother_offset(
            self.coeffs, self.smooth_time, normalized=False
        )

    def update_stepper_kinematics(self, sk):
        ffi_main, ffi_lib = chelper.get_ffi()
        axis = self.get_axis().encode()
        success = (
            ffi_lib.input_shaper_set_smoother_params(
                sk, axis, self.n, self.coeffs, self.smooth_time
            )
            == 0
        )
        if not success:
            self.disable_shaping()
            ffi_lib.input_shaper_set_smoother_params(
                sk, axis, self.n, self.coeffs, self.smooth_time
            )
        return success

    def get_stretch_kernel(self):
        """The belt-stretch term a belt-frequency map scales, or None."""
        get = getattr(self.params, "get_stretch_kernel", None)
        if get is None or not self.is_enabled():
            return None
        return get()

    def update_extruder_kinematics(self, sk, exact_mode):
        ffi_main, ffi_lib = chelper.get_ffi()
        axis = self.get_axis().encode()
        # Make sure to disable any active input shaping
        A, T = shaper_defs.get_none_shaper()
        ffi_lib.extruder_set_shaper_params(sk, axis, len(A), A, T)
        smoother_type = self.get_type()
        if exact_mode or smoother_type == CustomInputSmootherParams.SHAPER_TYPE:
            # Custom smoothers have no fitted extruder counterpart, apply
            # the smoother itself exactly
            success = (
                ffi_lib.extruder_set_smoothing_params(
                    sk, axis, self.n, self.coeffs, self.smooth_time, self.t_offs
                )
                == 0
            )
        else:
            status = self.params.get_status()
            damping_ratio = float(
                status.get("damping_ratio", shaper_defs.DEFAULT_DAMPING_RATIO)
            )
            C_e, t_sm = extruder_smoother.get_extruder_smoother(
                smoother_type,
                self.smooth_time,
                damping_ratio,
                normalize_coeffs=False,
            )
            success = (
                ffi_lib.extruder_set_smoothing_params(
                    sk, axis, len(C_e), C_e, t_sm, self.t_offs
                )
                == 0
            )
        if not success:
            self.disable_shaping()
            ffi_lib.extruder_set_smoothing_params(
                sk, axis, self.n, self.coeffs, self.smooth_time, 0.0
            )
        return success

    def disable_shaping(self):
        was_enabled = False
        if self.smooth_time:
            self.saved_smooth_time = self.smooth_time
            was_enabled = True
        self.smooth_time = 0.0
        return was_enabled

    def enable_shaping(self):
        if not self.saved_smooth_time:
            # Input smoother was not disabled
            return False
        self.smooth_time = self.saved_smooth_time
        self.saved_smooth_time = 0.0
        return True

    def report(self, gcmd):
        info = " ".join(
            [
                "%s_%s:%s" % (key, self.get_axis(), value)
                for (key, value) in self.params.get_status().items()
            ]
        )
        gcmd.respond_info(info)


class ShaperFactory:
    def __init__(self):
        pass

    def _create_shaper(self, axis, type_name, config=None):
        if type_name == CustomInputSmootherParams.SHAPER_TYPE:
            return AxisInputSmoother(CustomInputSmootherParams(axis, config))
        if type_name == CustomInputShaperParams.SHAPER_TYPE:
            return AxisInputShaper(CustomInputShaperParams(axis, config))
        if type_name in TypedInputShaperParams.shapers:
            return AxisInputShaper(
                TypedInputShaperParams(axis, type_name, config)
            )
        if type_name in TypedInputSmootherParams.smoothers:
            return AxisInputSmoother(
                TypedInputSmootherParams(axis, type_name, config)
            )
        return None

    def create_shaper(self, axis, config):
        shaper_type = config.get("shaper_type", "mzv")
        shaper_type = config.get("shaper_type_" + axis, shaper_type).lower()
        shaper = self._create_shaper(axis, shaper_type, config)
        if shaper is None:
            raise config.error("Unsupported shaper type '%s'" % (shaper_type,))
        return shaper

    def update_shaper(self, shaper, gcmd):
        shaper_type = gcmd.get("SHAPER_TYPE", None)
        if shaper_type is None:
            shaper_type = gcmd.get(
                "SHAPER_TYPE_" + shaper.get_axis().upper(), shaper.get_type()
            )
        shaper_type = shaper_type.lower()
        try:
            shaper.update(shaper_type, gcmd)
            return shaper
        except gcmd.error:
            pass
        shaper = self._create_shaper(shaper.get_axis(), shaper_type)
        if shaper is None:
            raise gcmd.error("Unsupported shaper type '%s'" % (shaper_type,))
        shaper.update(shaper_type, gcmd)
        return shaper


class InputShaper:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.printer.register_event_handler("klippy:connect", self.connect)
        self.toolhead = None
        self.extruders = []
        self.exact_mode = 0
        self.config_extruder_names = config.getlist("enabled_extruders", [])
        self.shaper_factory = ShaperFactory()
        self.shapers = [
            self.shaper_factory.create_shaper("x", config),
            self.shaper_factory.create_shaper("y", config),
        ]
        self.input_shaper_stepper_kinematics = []
        self.orig_stepper_kinematics = []
        # Optional zero-stop C^2 quintic crossfade time for SET_INPUT_SHAPER
        self.blend_time = config.getfloat(
            "blend_time", 0.0, minval=0.0, maxval=0.250
        )
        self.min_pre_active = 0.0
        self.min_post_active = 0.0
        self._active_pre_active = 0.0
        self._active_post_active = 0.0
        self._last_axis_snaps = {}
        self._active_stretch_map_payload = None
        self._pending_blend_callbacks = {"x": 0, "y": 0}
        # Calibration switches the belt-frequency map off to measure one
        # stretch term on its own
        self.stretch_map_enabled = True
        # Register gcode commands
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command(
            "SET_INPUT_SHAPER",
            self.cmd_SET_INPUT_SHAPER,
            desc=self.cmd_SET_INPUT_SHAPER_help,
        )
        gcode.register_command(
            "ENABLE_INPUT_SHAPER",
            self.cmd_ENABLE_INPUT_SHAPER,
            desc=self.cmd_ENABLE_INPUT_SHAPER_help,
        )
        gcode.register_command(
            "DISABLE_INPUT_SHAPER",
            self.cmd_DISABLE_INPUT_SHAPER,
            desc=self.cmd_DISABLE_INPUT_SHAPER_help,
        )

    def get_shapers(self):
        return self.shapers

    def get_radial_shrinkage_coeffs(self, include_belt=True):
        """Return (kx, ky) in s^2 for active X/Y shapers or smoothers."""
        by_axis = {
            shaper.get_axis(): shaper.get_radial_shrinkage_coeff(
                include_belt=include_belt
            )
            for shaper in self.shapers
        }
        return by_axis.get("x", 0.0), by_axis.get("y", 0.0)

    def connect(self):
        self.toolhead = self.printer.lookup_object("toolhead")
        for en in self.config_extruder_names:
            extruder = self.printer.lookup_object(en)
            if not hasattr(extruder, "get_extruder_steppers"):
                raise self.printer.config_error(
                    "Invalid extruder '%s' in [input_shaper]" % (en,)
                )
            self.extruders.append(extruder)
        # Configure initial values
        self._update_input_shaping(error=self.printer.config_error)

    def _get_input_shaper_stepper_kinematics(self, stepper):
        # Lookup stepper kinematics
        sk = stepper.get_stepper_kinematics()
        if sk in self.orig_stepper_kinematics:
            # Already processed this stepper kinematics unsuccessfully
            return None
        if sk in self.input_shaper_stepper_kinematics:
            return sk
        self.orig_stepper_kinematics.append(sk)
        ffi_main, ffi_lib = chelper.get_ffi()
        is_sk = ffi_main.gc(ffi_lib.input_shaper_alloc(), ffi_lib.free)
        stepper.set_stepper_kinematics(is_sk)
        res = ffi_lib.input_shaper_set_sk(is_sk, sk)
        if res < 0:
            stepper.set_stepper_kinematics(sk)
            return None
        self.input_shaper_stepper_kinematics.append(is_sk)
        return is_sk

    def _update_kinematics(self):
        if self.toolhead is None:
            # Klipper initialization is not yet completed
            return
        self.toolhead.flush_step_generation()
        ffi_main, ffi_lib = chelper.get_ffi()
        kin = self.toolhead.get_kinematics()
        for s in kin.get_steppers():
            if s.get_trapq() is None:
                continue
            is_sk = self._get_input_shaper_stepper_kinematics(s)
            if is_sk is None:
                continue
            ffi_lib.input_shaper_update_sk(is_sk)
        motion_queuing = self.printer.lookup_object("motion_queuing")
        motion_queuing.check_step_generation_scan_windows()

    def reserve_scan_window(self, min_pre, min_post):
        """Pre-reserve a minimum scan window so zero-stop blended switches
        between shorter and wider shapers never require a motion flush."""
        new_pre = max(self.min_pre_active, float(min_pre))
        new_post = max(self.min_post_active, float(min_post))
        if (
            new_pre <= self.min_pre_active + 1e-9
            and new_post <= self.min_post_active + 1e-9
        ):
            return
        self.min_pre_active = new_pre
        self.min_post_active = new_post
        if self.toolhead is None:
            return
        self.toolhead.flush_step_generation()
        ffi_main, ffi_lib = chelper.get_ffi()
        for is_sk in self.input_shaper_stepper_kinematics:
            ffi_lib.input_shaper_set_min_scan_window(
                is_sk, self.min_pre_active, self.min_post_active
            )
        self._active_pre_active = max(
            self._active_pre_active, self.min_pre_active
        )
        self._active_post_active = max(
            self._active_post_active, self.min_post_active
        )
        motion_queuing = self.printer.lookup_object("motion_queuing")
        motion_queuing.check_step_generation_scan_windows()

    def _required_scan_window(self):
        pre = self.min_pre_active
        post = self.min_post_active
        for shaper in self.shapers:
            s_pre, s_post = shaper.get_scan_window()
            if s_pre > pre:
                pre = s_pre
            if s_post > post:
                post = s_post
        return pre, post

    def _collect_blend_payload(self):
        snaps = [shaper.snapshot() for shaper in self.shapers]
        belt_map = None
        if self.stretch_map_enabled:
            belt_map = self.printer.lookup_object("belt_frequency_map", None)
        stretch_snaps = {}
        if belt_map is not None:
            for shaper in self.shapers:
                get = getattr(shaper, "get_stretch_kernel", None)
                kernel = get() if get is not None else None
                if kernel is not None:
                    n_st, coeffs_st, t_sm_st, ref_freq = kernel
                    stretch_snaps[shaper.get_axis()] = (
                        n_st,
                        list(coeffs_st),
                        float(t_sm_st),
                        float(ref_freq),
                    )
        map_payload = None
        if stretch_snaps and belt_map is not None:
            xs, ys = belt_map.get_points()
            gains = {}
            for axis in ("x", "y"):
                if axis in stretch_snaps:
                    gains[axis] = list(
                        belt_map.stretch_gains(axis, stretch_snaps[axis][3])
                    )
                else:
                    gains[axis] = [0.0] * (len(xs) * len(ys))
            get_cross = getattr(belt_map, "cross_coupling_grid", None)
            cross_grid = get_cross() if get_cross is not None else None
            map_payload = (
                list(xs),
                list(ys),
                gains["x"],
                gains["y"],
                list(cross_grid) if cross_grid is not None else None,
            )
        changed_axes = []
        for snap in snaps:
            axis = snap[1]
            st_snap = stretch_snaps.get(axis)
            cur_key = (snap, st_snap)
            if cur_key != self._last_axis_snaps.get(axis):
                changed_axes.append((axis, snap, st_snap))
        return snaps, stretch_snaps, map_payload, changed_axes

    def _can_schedule_blend(self, blend_time, changed_axes, map_payload):
        if blend_time <= 0.0 or self.extruders:
            return False
        if not self.input_shaper_stepper_kinematics:
            return False
        if (
            map_payload is not None
            and self._active_stretch_map_payload is not None
            and map_payload != self._active_stretch_map_payload
        ):
            # Shared stretch_map gain grid changed; flush before replacing gains
            return False
        if not changed_axes:
            if (
                map_payload is not None
                and map_payload != self._active_stretch_map_payload
            ):
                return False
            return True
        req_pre, req_post = self._required_scan_window()
        if (
            req_pre > self._active_pre_active + 1e-9
            or req_post > self._active_post_active + 1e-9
        ):
            return False
        ffi_main, ffi_lib = chelper.get_ffi()
        slots_fn = getattr(ffi_lib, "input_shaper_schedule_slots_free", None)
        kin = self.toolhead.get_kinematics()
        for s in kin.get_steppers():
            if s.get_trapq() is None:
                continue
            sk = s.get_stepper_kinematics()
            if (
                sk not in self.input_shaper_stepper_kinematics
                and sk not in self.orig_stepper_kinematics
            ):
                return False
            if sk in self.input_shaper_stepper_kinematics and slots_fn is not None:
                for axis, _, _ in changed_axes:
                    free_slots = slots_fn(sk, axis.encode())
                    if free_slots <= self._pending_blend_callbacks.get(axis, 0):
                        return False
        return True

    def _schedule_input_shaping(self, blend_time, changed_axes, map_payload):
        """Schedule a zero-stop C^2 quintic crossfade via lookahead callback."""
        if not changed_axes:
            return True
        ffi_main, ffi_lib = chelper.get_ffi()
        kin = self.toolhead.get_kinematics()
        active_sks = []
        for s in kin.get_steppers():
            if s.get_trapq() is None:
                continue
            sk = s.get_stepper_kinematics()
            if sk in self.input_shaper_stepper_kinematics:
                active_sks.append(sk)
        if not active_sks:
            return False
        need_map_install = (
            map_payload is not None and self._active_stretch_map_payload is None
        )
        if need_map_install:
            self._active_stretch_map_payload = map_payload
        for axis, snap, st_snap in changed_axes:
            self._last_axis_snaps[axis] = (snap, st_snap)
            self._pending_blend_callbacks[axis] = (
                self._pending_blend_callbacks.get(axis, 0) + 1
            )

        def _apply_at(print_time):
            for axis, _, _ in changed_axes:
                self._pending_blend_callbacks[axis] = max(
                    0, self._pending_blend_callbacks.get(axis, 0) - 1
                )
            for is_sk in active_sks:
                for axis, snap, st_snap in changed_axes:
                    kind = snap[0]
                    axis_b = axis.encode()
                    if kind == "shaper":
                        _, _, n_p, a_p, t_p = snap
                        res = ffi_lib.input_shaper_schedule_shaper_params(
                            is_sk, axis_b, print_time, blend_time, n_p, a_p, t_p
                        )
                    else:
                        _, _, n_s, c_s, t_sm = snap
                        res = ffi_lib.input_shaper_schedule_smoother_params(
                            is_sk,
                            axis_b,
                            print_time,
                            blend_time,
                            n_s,
                            c_s,
                            t_sm,
                        )
                        if res == 0 and st_snap is not None:
                            n_st, c_st, t_sm_st, _ = st_snap
                            ffi_lib.input_shaper_schedule_stretch_params(
                                is_sk, axis_b, n_st, c_st, t_sm_st
                            )
                    if res != 0:
                        logging.warning(
                            "input_shaper: scheduled crossfade for axis '%s' returned %d",
                            axis,
                            res,
                        )
                if need_map_install:
                    xs_m, ys_m, gx_m, gy_m, cross_m = map_payload
                    ffi_lib.input_shaper_set_stretch_map(
                        is_sk, len(xs_m), len(ys_m), xs_m, ys_m, gx_m, gy_m
                    )
                    set_cross = getattr(
                        ffi_lib, "input_shaper_set_cross_map", None
                    )
                    if cross_m is not None and set_cross is not None:
                        set_cross(is_sk, len(xs_m), len(ys_m), xs_m, ys_m, cross_m)

        self.toolhead.register_lookahead_callback(_apply_at)
        return True

    def _sync_toolhead_corner_moments(self):
        if self.toolhead is None:
            return
        setter = getattr(self.toolhead, "set_shaper_corner_moments", None)
        if setter is None:
            return
        by_axis = {
            shaper.get_axis(): shaper.get_corner_moments()
            for shaper in self.shapers
        }
        setter(
            by_axis.get("x", shaper_defs.ZERO_CORNER_MOMENTS),
            by_axis.get("y", shaper_defs.ZERO_CORNER_MOMENTS),
        )

    def _update_input_shaping(self, error=None, blend_time=0.0):
        snaps, stretch_snaps, map_payload, changed_axes = (
            self._collect_blend_payload()
        )
        if self._can_schedule_blend(blend_time, changed_axes, map_payload):
            if self._schedule_input_shaping(
                blend_time, changed_axes, map_payload
            ):
                self._sync_toolhead_corner_moments()
                return
        self.toolhead.flush_step_generation()
        self._pending_blend_callbacks = {"x": 0, "y": 0}
        ffi_main, ffi_lib = chelper.get_ffi()
        kin = self.toolhead.get_kinematics()
        failed_shapers = []
        for s in kin.get_steppers():
            if s.get_trapq() is None:
                continue
            is_sk = self._get_input_shaper_stepper_kinematics(s)
            if is_sk is None:
                continue
            if self.min_pre_active > 0.0 or self.min_post_active > 0.0:
                ffi_lib.input_shaper_set_min_scan_window(
                    is_sk, self.min_pre_active, self.min_post_active
                )
            for shaper in self.shapers:
                if shaper in failed_shapers:
                    continue
                if not shaper.update_stepper_kinematics(is_sk):
                    failed_shapers.append(shaper)
            self._update_stretch_map(is_sk)
        for e in self.extruders:
            for es in e.get_extruder_steppers():
                failed_shapers.extend(
                    es.update_input_shaping(self.shapers, self.exact_mode)
                )
        self._active_pre_active, self._active_post_active = (
            self._required_scan_window()
        )
        self._last_axis_snaps = {
            snap[1]: (snap, stretch_snaps.get(snap[1])) for snap in snaps
        }
        self._active_stretch_map_payload = map_payload
        self._sync_toolhead_corner_moments()
        motion_queuing = self.printer.lookup_object("motion_queuing")
        motion_queuing.check_step_generation_scan_windows()
        if failed_shapers:
            error = error or self.printer.command_error
            raise error(
                "Failed to configure shaper(s) %s with given parameters"
                % (", ".join([s.get_name() for s in failed_shapers]))
            )

    def _update_stretch_map(self, is_sk):
        """Make the belt-stretch term of smooth_flatness follow the
        [belt_frequency_map], if there is one. Setting a smoother clears its
        stretch kernel in the C code, so without a map nothing is left on."""
        ffi_main, ffi_lib = chelper.get_ffi()
        belt_map = None
        if self.stretch_map_enabled:
            belt_map = self.printer.lookup_object("belt_frequency_map", None)
        kernels = {}
        if belt_map is not None:
            for shaper in self.shapers:
                get = getattr(shaper, "get_stretch_kernel", None)
                kernel = get() if get is not None else None
                if kernel is not None:
                    kernels[shaper.get_axis()] = kernel
        if not kernels:
            ffi_lib.input_shaper_set_stretch_map(is_sk, 0, 0, [], [], [], [])
            return
        xs, ys = belt_map.get_points()
        gains = {}
        for axis in ("x", "y"):
            if axis in kernels:
                n, coeffs, t_sm, ref_freq = kernels[axis]
                res = ffi_lib.input_shaper_set_stretch_params(
                    is_sk, axis.encode(), n, coeffs, t_sm
                )
                if res == 0:
                    gains[axis] = belt_map.stretch_gains(axis, ref_freq)
                    continue
            gains[axis] = [0.0] * (len(xs) * len(ys))
        ffi_lib.input_shaper_set_stretch_map(
            is_sk, len(xs), len(ys), xs, ys, gains["x"], gains["y"]
        )
        get_cross = getattr(belt_map, "cross_coupling_grid", None)
        cross_grid = get_cross() if get_cross is not None else None
        set_cross = getattr(ffi_lib, "input_shaper_set_cross_map", None)
        if cross_grid is not None and set_cross is not None:
            set_cross(is_sk, len(xs), len(ys), xs, ys, cross_grid)

    def set_stretch_map_enabled(self, enabled):
        """Use (default) or ignore the [belt_frequency_map] in the step
        generator. Returns the previous setting."""
        previous = self.stretch_map_enabled
        self.stretch_map_enabled = bool(enabled)
        if previous != self.stretch_map_enabled and self.toolhead is not None:
            self._update_input_shaping()
        return previous

    def refresh_stretch_map(self, blend_time=None):
        """Safely refresh ``input_shaper_set_stretch_map`` after
        ``[belt_frequency_map]`` updates (e.g. chamber-temperature scaling).

        Returns True if the kinematics stretch map was updated, False when
        unconfigured or unchanged (zero overhead). Uses the zero-stop C^2
        crossfade path when ``blend_time > 0`` is safe; otherwise drains queued
        motion via ``toolhead.wait_moves()`` before flushing and rewriting
        the shared ``stretch_map`` in ``kin_shaper.c``.
        """
        if self.toolhead is None or not self.stretch_map_enabled:
            return False
        snaps, stretch_snaps, map_payload, changed_axes = (
            self._collect_blend_payload()
        )
        if not changed_axes and (
            map_payload is None
            or map_payload == self._active_stretch_map_payload
        ):
            return False
        bt = self.blend_time if blend_time is None else float(blend_time)
        if bt > 0.0 and self._can_schedule_blend(
            bt, changed_axes, map_payload
        ):
            if self._schedule_input_shaping(bt, changed_axes, map_payload):
                self._sync_toolhead_corner_moments()
                return True
        wait_moves = getattr(self.toolhead, "wait_moves", None)
        if wait_moves is not None:
            wait_moves()
        self._update_input_shaping(blend_time=0.0)
        return True

    def disable_shaping(self):
        for shaper in self.shapers:
            shaper.disable_shaping()
        self._update_input_shaping()

    def enable_shaping(self):
        for shaper in self.shapers:
            shaper.enable_shaping()
        self._update_input_shaping()

    cmd_SET_INPUT_SHAPER_help = "Set cartesian parameters for input shaper"

    def cmd_SET_INPUT_SHAPER(self, gcmd):
        if gcmd.get_command_parameters():
            blend_time = gcmd.get_float(
                "BLEND_TIME", self.blend_time, minval=0.0, maxval=0.250
            )
            self.shapers = [
                self.shaper_factory.update_shaper(shaper, gcmd)
                for shaper in self.shapers
            ]
            self._update_input_shaping(blend_time=blend_time)
        for shaper in self.shapers:
            shaper.report(gcmd)

    cmd_ENABLE_INPUT_SHAPER_help = "Enable input shaper for given objects"

    def cmd_ENABLE_INPUT_SHAPER(self, gcmd):
        self.toolhead.flush_step_generation()
        axes = gcmd.get("AXIS", "")
        msg = ""
        for axis_str in axes.split(","):
            axis = axis_str.strip().lower()
            if not axis:
                continue
            shapers = [s for s in self.shapers if s.get_axis() == axis]
            if not shapers:
                raise gcmd.error("Invalid AXIS='%s'" % (axis_str,))
            for s in shapers:
                if s.enable_shaping():
                    msg += "Enabled input shaper for AXIS='%s'\n" % (axis_str,)
                else:
                    msg += (
                        "Cannot enable input shaper for AXIS='%s': "
                        "was not disabled\n" % (axis_str,)
                    )
        extruders = gcmd.get("EXTRUDER", "")
        self.exact_mode = gcmd.get_int("EXACT", self.exact_mode)
        for en in extruders.split(","):
            extruder_name = en.strip()
            if not extruder_name:
                continue
            extruder = self.printer.lookup_object(extruder_name)
            if not hasattr(extruder, "get_extruder_steppers"):
                raise gcmd.error("Invalid EXTRUDER='%s'" % (en,))
            if extruder not in self.extruders:
                self.extruders.append(extruder)
                msg += "Enabled input shaper for '%s'\n" % (en,)
            else:
                msg += "Input shaper already enabled for '%s'\n" % (en,)
        self._update_input_shaping()
        gcmd.respond_info(msg)

    cmd_DISABLE_INPUT_SHAPER_help = "Disable input shaper for given objects"

    def cmd_DISABLE_INPUT_SHAPER(self, gcmd):
        self.toolhead.flush_step_generation()
        axes = gcmd.get("AXIS", "")
        msg = ""
        for axis_str in axes.split(","):
            axis = axis_str.strip().lower()
            if not axis:
                continue
            shapers = [s for s in self.shapers if s.get_axis() == axis]
            if not shapers:
                raise gcmd.error("Invalid AXIS='%s'" % (axis_str,))
            for s in shapers:
                if s.disable_shaping():
                    msg += "Disabled input shaper for AXIS='%s'\n" % (axis_str,)
                else:
                    msg += (
                        "Cannot disable input shaper for AXIS='%s': not "
                        "enabled or was already disabled\n" % (axis_str,)
                    )
        extruders = gcmd.get("EXTRUDER", "")
        for en in extruders.split(","):
            extruder_name = en.strip()
            if not extruder_name:
                continue
            extruder = self.printer.lookup_object(extruder_name)
            if extruder in self.extruders:
                to_re_enable = [s for s in self.shapers if s.disable_shaping()]
                for es in extruder.get_extruder_steppers():
                    es.update_input_shaping(self.shapers, self.exact_mode)
                for shaper in to_re_enable:
                    shaper.enable_shaping()
                self.extruders.remove(extruder)
                msg += "Disabled input shaper for '%s'\n" % (en,)
            else:
                msg += "Input shaper not enabled for '%s'\n" % (en,)
        self._update_input_shaping()
        gcmd.respond_info(msg)


def load_config(config):
    return InputShaper(config)
