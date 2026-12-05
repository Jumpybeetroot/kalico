# Limits XY accelerations on corexy robots
# with per-axis limits for acceleration
#
# Copyright (C) 2020-2021  Mael Kerbiriou <piezo.wdimd@gmail.com>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
#
# Usage:
# Copying this file under `klipper/klippy/kinematics/` should be enough (click
# the `raw` button on github, then save as)
# Then your config's [printer] should look like:
# [printer]
# kinematics: limited_corexy
# max_velocity: [141% original value]
# max_z_velocity: [untouched]
# max_accel: [default acceleration at startup]
# max_x_accel: [empirically determined, max_accel taken if omitted]
# max_y_accel: [empirically determined, less than max_x_accel because of gantry mass]
# max_z_accel: [untouched]
# scale_xy_accel: [True/False, default False]
#
# If scale_xy_accel is False, `max_accel`, set by M204 or
# SET_VELOCITY_LIMIT, acts as a third limit. This means that moves with an
# acceleration lower than max_x_accel and max_y_accel, have no per-axis
# limits applied. When True, max_x_accel and max_y_accel are scaled by the
# ratio of the dynamically set acceleration and the acceleration of the
# fastest axis (usually max_x_accel). This means that the actual
# acceleration will always depend on the direction.

from math import atan2, pi, sqrt
from sys import float_info

from . import corexy

EPSILON = 2 * float_info.epsilon
ACCEL_ENVELOPES = ("diamond", "box")


class LimitedCoreXYKinematics(corexy.CoreXYKinematics):
    def __init__(self, toolhead, config):
        corexy.CoreXYKinematics.__init__(self, toolhead, config)
        self._toolhead = toolhead
        # Setup x/y axis limits
        _, max_accel = toolhead.get_max_velocity()
        self.max_x_accel = config.getfloat("max_x_accel", max_accel, above=0)
        self.max_y_accel = config.getfloat("max_y_accel", max_accel, above=0)
        self.scale_per_axis = config.getboolean("scale_xy_accel", False)
        self.accel_envelope = config.getchoice(
            "accel_envelope",
            {name: name for name in ACCEL_ENVELOPES},
            "diamond",
        )
        self.max_motor_x_accel = config.getfloat(
            "max_motor_x_accel", None, above=0.0
        )
        self.max_motor_y_accel = config.getfloat(
            "max_motor_y_accel", None, above=0.0
        )
        self.max_motor_velocity = config.getfloat(
            "max_motor_velocity", None, above=0.0
        )
        self.preserve_xy_scv = config.getboolean(
            "preserve_xy_scv", self.accel_envelope == "box"
        )
        config.get_printer().lookup_object("gcode").register_command(
            "SET_KINEMATICS_LIMIT",
            self.cmd_SET_KINEMATICS_LIMIT,
            desc=self.cmd_SET_KINEMATICS_LIMIT_help,
        )
        self.supports_dual_carriage = False

    cmd_SET_KINEMATICS_LIMIT_help = "Set/get CoreXY per axis velocity limits"

    def cmd_SET_KINEMATICS_LIMIT(self, gcmd):
        self.max_x_accel = gcmd.get_float(
            "X_ACCEL", self.max_x_accel, above=0.0
        )
        self.max_y_accel = gcmd.get_float(
            "Y_ACCEL", self.max_y_accel, above=0.0
        )
        self.max_z_accel = gcmd.get_float(
            "Z_ACCEL", self.max_z_accel, above=0.0
        )
        self.scale_per_axis = bool(
            gcmd.get_int("SCALE", self.scale_per_axis, minval=0, maxval=1)
        )
        env = gcmd.get("ENVELOPE", None)
        if env is not None:
            env_norm = env.strip().lower()
            if env_norm not in ACCEL_ENVELOPES:
                raise gcmd.error(
                    "Invalid ENVELOPE '%s' (expected one of: %s)"
                    % (env, ", ".join(ACCEL_ENVELOPES))
                )
            self.accel_envelope = env_norm
        motor_x = gcmd.get_float("MOTOR_X_ACCEL", None, above=0.0)
        if motor_x is not None:
            self.max_motor_x_accel = motor_x
        motor_y = gcmd.get_float("MOTOR_Y_ACCEL", None, above=0.0)
        if motor_y is not None:
            self.max_motor_y_accel = motor_y
        motor_v = gcmd.get_float("MOTOR_VELOCITY", None, above=0.0)
        if motor_v is not None:
            self.max_motor_velocity = motor_v
        preserve = gcmd.get_int("PRESERVE_XY_SCV", None, minval=0, maxval=1)
        if preserve is not None:
            self.preserve_xy_scv = bool(preserve)
        max_accels = (
            self.max_x_accel,
            self.max_y_accel,
            self.max_z_accel,
        )

        if gcmd.get_command_parameters():
            return
        msg = [
            f"x,y,z max_accels: {max_accels!r}",
            f"accel_envelope: {self.accel_envelope} (preserve_xy_scv={self.preserve_xy_scv})",
        ]
        if (
            self.max_motor_x_accel is not None
            or self.max_motor_y_accel is not None
        ):
            msg.append(
                f"motor_max_accels (x,y): ({self.max_motor_x_accel}, {self.max_motor_y_accel})"
            )
        if self.max_motor_velocity is not None:
            msg.append(f"max_motor_velocity: {self.max_motor_velocity:.1f}")
        if self.scale_per_axis:
            msg.append(
                "Per axis accelerations limits scale with current acceleration."
            )
        else:
            msg.append(
                "Per axis accelerations limits are independent of current acceleration."
            )
        if self.accel_envelope == "box":
            inv_sqrt2 = 1.0 / sqrt(2.0)
            diag_accel = self.calc_directional_accel(inv_sqrt2, inv_sqrt2, 0.0)
            msg.append(
                f"45° diagonal XY acceleration limit: {diag_accel:.0f} mm/s²."
            )
        else:
            min_accel = 1 / sqrt(
                self.max_x_accel ** (-2) + self.max_y_accel ** (-2)
            )
            min_angle = atan2(self.max_x_accel, self.max_y_accel)
            msg.append(
                f"Minimum XY acceleration of {min_accel:.0f} mm/s² reached on {180 * min_angle / pi:.0f}° diagonals."
            )
        gcmd.respond_info("\n".join(msg))

    def calc_directional_accel(self, rx, ry, rz=0.0, toolhead_max_accel=None):
        """Return maximum path acceleration along unit direction (rx, ry, rz)."""
        if toolhead_max_accel is None:
            _, toolhead_max_accel = self._toolhead.get_max_velocity()
        max_a = toolhead_max_accel
        ab_linf = max(abs(rx + ry), abs(rx - ry))
        if ab_linf > EPSILON:
            max_x_accel = self.max_x_accel
            max_y_accel = self.max_y_accel
            if self.accel_envelope == "box":
                if self.scale_per_axis:
                    scale = toolhead_max_accel / max(max_x_accel, max_y_accel)
                    ax_eff = max_x_accel * scale
                    ay_eff = max_y_accel * scale
                else:
                    ax_eff = max_x_accel
                    ay_eff = max_y_accel
                box_a = float("inf")
                if abs(rx) > EPSILON:
                    box_a = min(box_a, ax_eff / abs(rx))
                if abs(ry) > EPSILON:
                    box_a = min(box_a, ay_eff / abs(ry))
                if (
                    self.max_motor_x_accel is not None
                    or self.max_motor_y_accel is not None
                ):
                    mx_lim = (
                        self.max_motor_x_accel
                        if self.max_motor_x_accel is not None
                        else self.max_motor_y_accel
                    )
                    my_lim = (
                        self.max_motor_y_accel
                        if self.max_motor_y_accel is not None
                        else self.max_motor_x_accel
                    )
                    # CoreXY motor torque diamond: F_{A,B} = 0.5*(m_x*a_x +/- m_y*a_y)
                    # <= F_max  <=>  |rx / A_mot_x +/- ry / A_mot_y| * a <= 1
                    mx_o = rx / mx_lim
                    my_o = ry / my_lim
                    motor_a = 1.0 / max(abs(mx_o + my_o), abs(mx_o - my_o))
                    box_a = min(box_a, motor_a)
                max_a = box_a if self.scale_per_axis else min(max_a, box_a)
            else:
                x_o_a = rx / max_x_accel
                y_o_a = ry / max_y_accel
                denom = max(abs(x_o_a + y_o_a), abs(x_o_a - y_o_a))
                if self.scale_per_axis:
                    max_a = toolhead_max_accel / (
                        denom * max(max_x_accel, max_y_accel)
                    )
                else:
                    max_a = min(max_a, 1.0 / denom)
        if abs(rz) > EPSILON:
            max_a = min(max_a, self.max_z_accel / abs(rz))
        return max_a

    def check_move(self, move):
        if not move.is_kinematic_move:
            return
        self._check_endstops(move)
        max_v, th_max_a = move.toolhead.get_max_velocity()
        move_d = move.move_d
        rx, ry, rz = move.axes_r[:3]
        ab_linf = max(abs(rx + ry), abs(rx - ry))
        if ab_linf > EPSILON:
            if self.max_motor_velocity is not None:
                max_v = min(max_v, self.max_motor_velocity / ab_linf)
            elif self.accel_envelope == "diamond":
                max_v /= ab_linf
        xy_a = self.calc_directional_accel(
            rx, ry, 0.0, toolhead_max_accel=th_max_a
        )
        allow_inc = self.accel_envelope == "box" and self.scale_per_axis
        if self.preserve_xy_scv or allow_inc:
            move.limit_xy_speed(
                max_v,
                xy_a,
                preserve_scv=self.preserve_xy_scv,
                preserve_mcr=self.preserve_xy_scv,
                allow_accel_increase=allow_inc,
            )
        else:
            move.limit_speed(max_v, xy_a)
        if abs(rz) > EPSILON:
            z_ratio = move_d / abs(move.axes_d[2])
            move.limit_speed(
                self.max_z_velocity * z_ratio, self.max_z_accel * z_ratio
            )


def load_kinematics(toolhead, config):
    return LimitedCoreXYKinematics(toolhead, config)
