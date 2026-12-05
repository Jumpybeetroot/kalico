# Code for coordinating events on the printer toolhead
#
# Copyright (C) 2016-2025  Kevin O'Connor <kevin@koconnor.net>
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import importlib
import logging
import math

from . import chelper
from .extras.danger_options import get_danger_options
from .kinematics import extruder as kinematics_extruder

# Common suffixes: _d is distance (in mm), _v is velocity (in
#   mm/second), _v2 is velocity squared (mm^2/s^2), _t is time (in
#   seconds), _r is ratio (scalar between 0.0 and 1.0)


DEFAULT_ACCEL_TAPER_SEGMENTS = 4


def build_accel_taper_bands(start_v, end_v, min_ratio, segments=DEFAULT_ACCEL_TAPER_SEGMENTS):
    """Build conservative piecewise-constant velocity-taper bands.

    Returns ``None`` when tapering is inactive, or a tuple of
    ``(w_hi_sq_motor, ratio)`` pairs covering ``[0, start_v]`` at ratio ``1.0``
    and ``segments`` equal velocity steps across ``(start_v, end_v]`` down to
    ``min_ratio`` (evaluated at each band's right endpoint so commanded
    acceleration never exceeds the linear torque-speed envelope).
    """
    if (
        start_v <= 0.0
        or min_ratio >= 1.0 - 1e-12
        or end_v <= start_v
        or segments < 1
    ):
        return None
    bands = [(start_v * start_v, 1.0)]
    dv = (end_v - start_v) / float(segments)
    dr = (1.0 - min_ratio) / float(segments)
    for k in range(1, segments + 1):
        w_hi = start_v + k * dv
        ratio = max(min_ratio, 1.0 - k * dr)
        bands.append((w_hi * w_hi, ratio))
    return tuple(bands)


# Class to track each move request
class Move:
    def __init__(self, toolhead, start_pos, end_pos, speed):
        self.toolhead = toolhead
        self.start_pos = tuple(start_pos)
        self.end_pos = tuple(end_pos)
        self.accel = toolhead.max_accel
        self._decel_accel_ratio = getattr(toolhead, "decel_accel_ratio", 1.0)
        self._max_decel = getattr(toolhead, "max_decel", None)
        self.junction_deviation = toolhead.junction_deviation
        self.curve_junction_deviation = getattr(
            toolhead, "curve_junction_deviation", 0.0
        )
        self.curve_accel_ratio = getattr(toolhead, "curve_accel_ratio", 0.5)
        self.curve_max_angle_rad = getattr(
            toolhead, "curve_max_angle_rad", 0.7853981633974483
        )
        self.shaped_corner_deviation = getattr(
            toolhead, "shaped_corner_deviation", 0.0
        )
        self.shaped_corner_min_accel_ratio = getattr(
            toolhead, "shaped_corner_min_accel_ratio", 1.0
        )
        self.shaped_corner_motor_accel_ratio = getattr(
            toolhead, "shaped_corner_motor_accel_ratio", 0.6
        )
        self._shaper_corner_moments = getattr(
            toolhead, "_shaper_corner_moments", (None, None)
        )
        self.timing_callbacks = []
        self.accel_stages = None
        self._taper_bands = None
        self._taper_min_ratio = 1.0
        self._taper_inv_s2 = 1.0
        self._taper_v0_path2 = float("inf")
        velocity = min(speed, toolhead.max_velocity)
        self.is_kinematic_move = True
        self.axes_d = axes_d = [ep - sp for sp, ep in zip(start_pos, end_pos)]
        self.move_d = move_d = math.sqrt(sum([d * d for d in axes_d[:3]]))
        if move_d < 0.000000001:
            # Extrude only move
            self.end_pos = (
                start_pos[0],
                start_pos[1],
                start_pos[2],
            ) + self.end_pos[3:]
            axes_d[0] = axes_d[1] = axes_d[2] = 0.0
            self.move_d = move_d = max([abs(ad) for ad in axes_d[3:]])
            inv_move_d = 0.0
            if move_d:
                inv_move_d = 1.0 / move_d
            self.accel = 99999999.9
            self.decel = self.accel
            velocity = speed
            self.is_kinematic_move = False
        else:
            inv_move_d = 1.0 / move_d
            self.decel = self._calc_decel(self.accel)
        self.axes_r = [d * inv_move_d for d in axes_d]
        if self.is_kinematic_move:
            taper_bands = getattr(toolhead, "_taper_bands", None)
            if taper_bands is not None:
                kin = getattr(toolhead, "kin", None)
                calc_scale = getattr(kin, "calc_taper_speed_scale", None)
                if calc_scale is not None:
                    speed_scale = calc_scale(
                        self.axes_r[0], self.axes_r[1], self.axes_r[2]
                    )
                else:
                    speed_scale = math.hypot(self.axes_r[0], self.axes_r[1])
                if speed_scale > 1e-9:
                    self._taper_bands = taper_bands
                    self._taper_min_ratio = getattr(
                        toolhead, "accel_taper_min_ratio", 1.0
                    )
                    self._taper_inv_s2 = 1.0 / (speed_scale * speed_scale)
                    self._taper_v0_path2 = (
                        taper_bands[0][0] * self._taper_inv_s2
                    )
        self.min_move_t = move_d / velocity
        # Junction speeds are tracked in velocity squared.  The
        # delta_v2 / decel_delta_v2 are the maximum squared-velocity
        # changes achievable during untapered accel and braking.
        self.max_start_v2 = 0.0
        self.max_cruise_v2 = velocity**2
        self.delta_v2 = 2.0 * move_d * self.accel
        self.decel_delta_v2 = 2.0 * move_d * self.decel
        self.max_smoothed_v2 = 0.0
        self.smooth_delta_v2 = min(
            2.0 * move_d * toolhead.max_accel_to_decel, self.delta_v2
        )
        self.smooth_ratio = (
            self.smooth_delta_v2 / self.delta_v2 if self.delta_v2 > 0.0 else 1.0
        )
        self.smooth_decel_delta_v2 = self.decel_delta_v2 * self.smooth_ratio
        self.next_junction_v2 = 999999999.9

    def _calc_decel(self, accel):
        decel = accel * self._decel_accel_ratio
        if self._max_decel is not None and decel > self._max_decel:
            decel = self._max_decel
        return decel

    def _update_deltas(self, preserve_mcr=False):
        self.delta_v2 = 2.0 * self.move_d * self.accel
        self.decel_delta_v2 = 2.0 * self.move_d * self.decel
        if preserve_mcr:
            self.smooth_delta_v2 = (
                self.delta_v2 * (1.0 - self.toolhead.min_cruise_ratio)
            )
        else:
            self.smooth_delta_v2 = min(self.smooth_delta_v2, self.delta_v2)
        self.smooth_ratio = (
            self.smooth_delta_v2 / self.delta_v2 if self.delta_v2 > 0.0 else 1.0
        )
        self.smooth_decel_delta_v2 = self.decel_delta_v2 * self.smooth_ratio

    def limit_speed(self, speed, accel=None):
        speed2 = speed**2
        if speed2 < self.max_cruise_v2:
            self.max_cruise_v2 = speed2
            self.min_move_t = self.move_d / speed
        if accel is not None:
            self.accel = min(self.accel, accel)
            self.decel = min(self.decel, accel)
            self._update_deltas()

    def limit_xy_speed(
        self,
        speed,
        accel,
        preserve_scv=False,
        preserve_mcr=False,
        allow_accel_increase=False,
    ):
        speed2 = speed**2
        if speed2 < self.max_cruise_v2:
            self.max_cruise_v2 = speed2
            self.min_move_t = self.move_d / speed
        if allow_accel_increase:
            self.accel = accel
        else:
            self.accel = min(self.accel, accel)
        self.decel = self._calc_decel(self.accel)
        if preserve_scv and self.accel > 0.0:
            scv2 = self.toolhead.square_corner_velocity**2
            self.junction_deviation = scv2 * (math.sqrt(2.0) - 1.0) / self.accel
        self._update_deltas(preserve_mcr=preserve_mcr)

    def calc_accel_end_v2(self, start_v2, dist=None):
        """Return max v^2 reachable from start_v2 after accelerating over dist."""
        if dist is None:
            dist = self.move_d
        if dist <= 0.0:
            return start_v2
        bands = self._taper_bands
        if bands is None:
            return start_v2 + 2.0 * dist * self.accel
        untapered = start_v2 + 2.0 * dist * self.accel
        if untapered <= self._taper_v0_path2:
            return untapered
        rem_d = dist
        cur_v2 = start_v2
        inv_s2 = self._taper_inv_s2
        accel = self.accel
        for w_hi2_motor, ratio in bands:
            hi_v2 = w_hi2_motor * inv_s2
            if cur_v2 >= hi_v2:
                continue
            a_k = accel * ratio
            max_dv2 = 2.0 * rem_d * a_k
            span_v2 = hi_v2 - cur_v2
            if max_dv2 <= span_v2:
                return cur_v2 + max_dv2
            rem_d -= span_v2 / (2.0 * a_k)
            cur_v2 = hi_v2
        return cur_v2 + 2.0 * rem_d * (accel * self._taper_min_ratio)

    def calc_smoothed_accel_end_v2(self, start_v2):
        return self.calc_accel_end_v2(start_v2, self.move_d * self.smooth_ratio)

    def calc_accel_dist(self, start_v2, end_v2):
        """Return exact distance required to accelerate from start_v2 to end_v2."""
        if end_v2 <= start_v2:
            return 0.0
        bands = self._taper_bands
        if bands is None or end_v2 <= self._taper_v0_path2:
            return (end_v2 - start_v2) * (0.5 / self.accel)
        dist = 0.0
        cur_v2 = start_v2
        inv_s2 = self._taper_inv_s2
        accel = self.accel
        for w_hi2_motor, ratio in bands:
            hi_v2 = w_hi2_motor * inv_s2
            if cur_v2 >= hi_v2:
                continue
            a_k = accel * ratio
            if end_v2 <= hi_v2:
                return dist + (end_v2 - cur_v2) / (2.0 * a_k)
            dist += (hi_v2 - cur_v2) / (2.0 * a_k)
            cur_v2 = hi_v2
        return dist + (end_v2 - cur_v2) / (
            2.0 * accel * self._taper_min_ratio
        )

    def calc_peak_v2(self, start_v2, end_v2, dist=None):
        """Return triangular peak v^2 solving d_accel(start->v) + d_decel(v->end) = dist."""
        if dist is None:
            dist = self.move_d
        accel = self.accel
        decel = self.decel
        bands = self._taper_bands
        if bands is None:
            if accel == decel:
                return 0.5 * (start_v2 + end_v2 + 2.0 * dist * accel)
            return (
                decel * start_v2 + accel * (end_v2 + 2.0 * dist * decel)
            ) / (accel + decel)
        # Fast path when even the untapered peak stays below the taper knee
        if accel == decel:
            untapered_peak = 0.5 * (start_v2 + end_v2 + 2.0 * dist * accel)
        else:
            untapered_peak = (
                decel * start_v2 + accel * (end_v2 + 2.0 * dist * decel)
            ) / (accel + decel)
        if untapered_peak <= self._taper_v0_path2:
            return untapered_peak
        if end_v2 > start_v2:
            lo_v2 = end_v2
            used_d = self.calc_accel_dist(start_v2, end_v2)
        elif start_v2 > end_v2:
            lo_v2 = start_v2
            used_d = (start_v2 - end_v2) * (0.5 / decel)
        else:
            lo_v2 = start_v2
            used_d = 0.0
        rem_d = dist - used_d
        if rem_d <= 0.0:
            return lo_v2
        cur_v2 = lo_v2
        inv_s2 = self._taper_inv_s2
        for w_hi2_motor, ratio in bands:
            hi_v2 = w_hi2_motor * inv_s2
            if cur_v2 >= hi_v2:
                continue
            a_k = accel * ratio
            inv_slope = (2.0 * a_k * decel) / (a_k + decel)
            max_dv2 = rem_d * inv_slope
            span_v2 = hi_v2 - cur_v2
            if max_dv2 <= span_v2:
                return cur_v2 + max_dv2
            rem_d -= span_v2 / inv_slope
            cur_v2 = hi_v2
        a_tail = accel * self._taper_min_ratio
        return cur_v2 + rem_d * ((2.0 * a_tail * decel) / (a_tail + decel))

    def calc_smoothed_peak_v2(self, start_v2, end_v2):
        return self.calc_peak_v2(
            start_v2, end_v2, self.move_d * self.smooth_ratio
        )

    def limit_next_junction_speed(self, speed):
        self.next_junction_v2 = min(self.next_junction_v2, speed**2)

    def move_error(self, msg="Move out of range"):
        ep = self.end_pos
        m = "%s: %.3f %.3f %.3f [%.3f]" % (msg, ep[0], ep[1], ep[2], ep[3])
        return self.toolhead.printer.command_error(m)

    def calc_junction(self, prev_move):
        if not self.is_kinematic_move or not prev_move.is_kinematic_move:
            return
        # Allow extra axes to calculate maximum junction
        ea_v2 = [
            ea.calc_junction(prev_move, self, e_index + 3)
            for e_index, ea in enumerate(self.toolhead.extra_axes)
        ]
        max_start_v2 = min(
            [
                self.max_cruise_v2,
                prev_move.max_cruise_v2,
                prev_move.next_junction_v2,
                prev_move.calc_accel_end_v2(prev_move.max_start_v2),
            ]
            + ea_v2
        )
        # Find max velocity using "approximated centripetal velocity"
        axes_r = self.axes_r
        prev_axes_r = prev_move.axes_r
        junction_cos_theta = -(
            axes_r[0] * prev_axes_r[0]
            + axes_r[1] * prev_axes_r[1]
            + axes_r[2] * prev_axes_r[2]
        )
        sin_theta_d2 = math.sqrt(max(0.5 * (1.0 - junction_cos_theta), 0.0))
        cos_theta_d2 = math.sqrt(max(0.5 * (1.0 + junction_cos_theta), 0.0))
        one_minus_sin_theta_d2 = 1.0 - sin_theta_d2
        if one_minus_sin_theta_d2 > 0.0 and cos_theta_d2 > 0.0:
            R_jd = sin_theta_d2 / one_minus_sin_theta_d2
            move_jd_v2 = R_jd * self.junction_deviation * self.accel
            pmove_jd_v2 = R_jd * prev_move.junction_deviation * prev_move.accel
            # Approximated circle must contact moves no further than mid-move
            #   centripetal_v2 = .5 * self.move_d * min(accel, decel) * tan_theta_d2
            quarter_tan_theta_d2 = 0.25 * sin_theta_d2 / cos_theta_d2
            move_centripetal_v2 = (
                min(self.delta_v2, self.decel_delta_v2) * quarter_tan_theta_d2
            )
            pmove_centripetal_v2 = (
                min(prev_move.delta_v2, prev_move.decel_delta_v2)
                * quarter_tan_theta_d2
            )
            geom_v2 = min(
                move_jd_v2,
                pmove_jd_v2,
                move_centripetal_v2,
                pmove_centripetal_v2,
            )
            # Optional curvature-aware centripetal junction planning for smooth
            # planar curves (decoupled from sharp-corner SCV, using the stricter
            # of the two adjacent moves' tolerances and bisector-normal accel).
            planar_xy = (
                abs(axes_r[2]) <= 0.05 and abs(prev_axes_r[2]) <= 0.05
            )
            eff_curve_jd = min(
                self.curve_junction_deviation,
                prev_move.curve_junction_deviation,
            )
            curve_cent_cap = None
            alpha = None
            if eff_curve_jd > 0.0 and planar_xy:
                cos_alpha = max(-1.0, min(1.0, -junction_cos_theta))
                alpha = math.acos(cos_alpha)
                eff_max_angle = min(
                    self.curve_max_angle_rad, prev_move.curve_max_angle_rad
                )
                if 1e-9 < alpha < eff_max_angle:
                    nx = axes_r[0] - prev_axes_r[0]
                    ny = axes_r[1] - prev_axes_r[1]
                    nz = axes_r[2] - prev_axes_r[2]
                    n_len = math.sqrt(nx * nx + ny * ny + nz * nz)
                    if n_len > 1e-12:
                        inv_n = 1.0 / n_len
                        nx *= inv_n
                        ny *= inv_n
                        nz *= inv_n
                        kin = getattr(self.toolhead, "kin", None)
                        calc_dir_a = getattr(
                            kin, "calc_directional_accel", None
                        )
                        if calc_dir_a is not None:
                            a_normal = calc_dir_a(nx, ny, nz)
                        else:
                            a_normal = min(self.accel, prev_move.accel)
                        a_normal = min(a_normal, self.decel, prev_move.decel)
                        eff_ratio = min(
                            self.curve_accel_ratio,
                            prev_move.curve_accel_ratio,
                        )
                        a_curve = a_normal * eff_ratio
                        curve_jd_v2 = R_jd * eff_curve_jd * a_curve
                        curve_cent_v2 = (
                            min(self.move_d, prev_move.move_d)
                            * 2.0
                            * a_curve
                            * quarter_tan_theta_d2
                        )
                        curve_cent_cap = curve_cent_v2
                        curve_v2 = min(curve_jd_v2, curve_cent_v2)
                        if curve_v2 > geom_v2:
                            u = 1.0 - alpha / eff_max_angle
                            w = u * u * (3.0 - 2.0 * u)
                            geom_v2 = geom_v2 + w * (curve_v2 - geom_v2)

            # Optional post-shaper corner deviation planning (shaped_corner):
            # sizes junction speed (and optionally local corner accel/decel)
            # directly against the active X/Y shaper/smoother corner moments.
            eff_sc_dev = min(
                self.shaped_corner_deviation,
                prev_move.shaped_corner_deviation,
            )
            if eff_sc_dev > 0.0 and planar_xy:
                mx, my = self._shaper_corner_moments
                if (
                    mx is not None
                    and my is not None
                    and (
                        mx[0] > 0.0
                        or my[0] > 0.0
                        or mx[3] > 0.0
                        or my[3] > 0.0
                    )
                ):
                    h1x, h2xp, h2xn, mu2x, wmaxx, max_wx = mx
                    h1y, h2yp, h2yn, mu2y, wmaxy, max_wy = my
                    u1x, u1y = prev_axes_r[0], prev_axes_r[1]
                    u2x, u2y = axes_r[0], axes_r[1]
                    dux = u2x - u1x
                    duy = u2y - u1y
                    bax = self.accel * h2xn * u2x - prev_move.decel * h2xp * u1x
                    bay = self.accel * h2yn * u2y - prev_move.decel * h2yp * u1y
                    eff_min_a_ratio = min(
                        self.shaped_corner_min_accel_ratio,
                        prev_move.shaped_corner_min_accel_ratio,
                    )
                    if eff_min_a_ratio < 1.0:
                        ba_norm = math.hypot(bax, bay)
                        if ba_norm > eff_sc_dev:
                            a_scale = max(eff_min_a_ratio, eff_sc_dev / ba_norm)
                            prev_move.decel *= a_scale
                            prev_move._update_deltas()
                            self.accel *= a_scale
                            self._update_deltas()
                            move_centripetal_v2 = (
                                min(self.delta_v2, self.decel_delta_v2)
                                * quarter_tan_theta_d2
                            )
                            pmove_centripetal_v2 = (
                                min(
                                    prev_move.delta_v2,
                                    prev_move.decel_delta_v2,
                                )
                                * quarter_tan_theta_d2
                            )
                            bax = (
                                self.accel * h2xn * u2x
                                - prev_move.decel * h2xp * u1x
                            )
                            bay = (
                                self.accel * h2yn * u2y
                                - prev_move.decel * h2yp * u1y
                            )
                    bvx = h1x * dux
                    bvy = h1y * duy
                    quad_a = bvx * bvx + bvy * bvy
                    if quad_a > 1e-18:
                        quad_b = bvx * bax + bvy * bay
                        quad_c = (
                            bax * bax + bay * bay
                        ) - eff_sc_dev * eff_sc_dev
                        if quad_c >= 0.0:
                            v_sh = 0.0
                        else:
                            disc = max(
                                0.0, quad_b * quad_b - quad_a * quad_c
                            )
                            v_sh = max(
                                0.0, (-quad_b + math.sqrt(disc)) / quad_a
                            )
                        # Continuous-curvature post-shaper shrinkage cap for
                        # multi-segment arcs and small circles:
                        # 0.5 * mu2_eff * v^2 / R_eff <= eff_sc_dev
                        if alpha is None:
                            cos_alpha = max(
                                -1.0, min(1.0, -junction_cos_theta)
                            )
                            alpha = math.acos(cos_alpha)
                        if alpha > 1e-9:
                            n_len = math.hypot(dux, duy)
                            if n_len > 1e-12:
                                mu2_eff = math.hypot(
                                    mu2x * (dux / n_len),
                                    mu2y * (duy / n_len),
                                )
                                if mu2_eff > 1e-18:
                                    l_eff = min(self.move_d, prev_move.move_d)
                                    tan_half_alpha = cos_theta_d2 / max(
                                        sin_theta_d2, 1e-9
                                    )
                                    r_eff = (
                                        0.5
                                        * l_eff
                                        / max(tan_half_alpha, 1e-9)
                                    )
                                    v_curv = math.sqrt(
                                        2.0 * r_eff * eff_sc_dev / mu2_eff
                                    )
                                    if v_curv < v_sh:
                                        v_sh = v_curv
                        # Motor velocity-jump safety cap: continuous smoothers
                        # cap dv * w_max <= ratio * max_axis_accel; discrete
                        # shapers cap each impulse step <= square_corner_velocity.
                        eff_mot_ratio = min(
                            self.shaped_corner_motor_accel_ratio,
                            prev_move.shaped_corner_motor_accel_ratio,
                        )
                        kin = getattr(self.toolhead, "kin", None)
                        ax_lim = (
                            getattr(kin, "max_x_accel", None)
                            or self.toolhead.max_accel
                        )
                        ay_lim = (
                            getattr(kin, "max_y_accel", None)
                            or self.toolhead.max_accel
                        )
                        scv_step = max(
                            getattr(
                                self.toolhead, "square_corner_velocity", 5.0
                            ),
                            0.0,
                        )
                        abs_dux = abs(dux)
                        if abs_dux > 1e-9:
                            if wmaxx > 0.0:
                                if eff_mot_ratio > 0.0:
                                    v_cap = (
                                        eff_mot_ratio
                                        * ax_lim
                                        / (abs_dux * wmaxx)
                                    )
                                    if v_cap < v_sh:
                                        v_sh = v_cap
                            elif max_wx > 0.0:
                                v_cap = scv_step / (abs_dux * max_wx)
                                if v_cap < v_sh:
                                    v_sh = v_cap
                            else:
                                v_cap = scv_step / abs_dux
                                if v_cap < v_sh:
                                    v_sh = v_cap
                        abs_duy = abs(duy)
                        if abs_duy > 1e-9:
                            if wmaxy > 0.0:
                                if eff_mot_ratio > 0.0:
                                    v_cap = (
                                        eff_mot_ratio
                                        * ay_lim
                                        / (abs_duy * wmaxy)
                                    )
                                    if v_cap < v_sh:
                                        v_sh = v_cap
                            elif max_wy > 0.0:
                                v_cap = scv_step / (abs_duy * max_wy)
                                if v_cap < v_sh:
                                    v_sh = v_cap
                            else:
                                v_cap = scv_step / abs_duy
                                if v_cap < v_sh:
                                    v_sh = v_cap
                        sc_v2 = min(
                            v_sh * v_sh,
                            move_centripetal_v2,
                            pmove_centripetal_v2,
                        )
                        if curve_cent_cap is not None and curve_cent_cap < sc_v2:
                            sc_v2 = curve_cent_cap
                        geom_v2 = sc_v2
            max_start_v2 = min(max_start_v2, geom_v2)
        # Apply limits
        self.max_start_v2 = max_start_v2
        self.max_smoothed_v2 = min(
            max_start_v2,
            prev_move.calc_smoothed_accel_end_v2(prev_move.max_smoothed_v2),
        )

    def set_junction(self, start_v2, cruise_v2, end_v2):
        # Determine move velocities
        self.start_v = start_v = math.sqrt(start_v2)
        self.cruise_v = cruise_v = math.sqrt(cruise_v2)
        self.end_v = end_v = math.sqrt(end_v2)
        # Determine accel, cruise, and decel portions of the move distance
        bands = self._taper_bands
        if (
            bands is not None
            and cruise_v2 > start_v2
            and cruise_v2 > self._taper_v0_path2
        ):
            stages = []
            cur_v2 = start_v2
            cur_v = start_v
            inv_s2 = self._taper_inv_s2
            accel = self.accel
            accel_d = 0.0
            accel_t = 0.0
            for w_hi2_motor, ratio in bands:
                hi_v2 = w_hi2_motor * inv_s2
                if cur_v2 >= hi_v2:
                    continue
                a_k = accel * ratio
                if cruise_v2 <= hi_v2:
                    dt = (cruise_v - cur_v) / a_k
                    d_k = (cruise_v2 - cur_v2) * (0.5 / a_k)
                    if dt > 0.0:
                        stages.append((dt, cur_v, a_k))
                        accel_t += dt
                        accel_d += d_k
                    cur_v2 = cruise_v2
                    cur_v = cruise_v
                    break
                hi_v = math.sqrt(hi_v2)
                dt = (hi_v - cur_v) / a_k
                d_k = (hi_v2 - cur_v2) * (0.5 / a_k)
                if dt > 0.0:
                    stages.append((dt, cur_v, a_k))
                    accel_t += dt
                    accel_d += d_k
                cur_v2 = hi_v2
                cur_v = hi_v
            if cur_v2 < cruise_v2:
                a_tail = accel * self._taper_min_ratio
                dt = (cruise_v - cur_v) / a_tail
                d_k = (cruise_v2 - cur_v2) * (0.5 / a_tail)
                if dt > 0.0:
                    stages.append((dt, cur_v, a_tail))
                    accel_t += dt
                    accel_d += d_k
            self.accel_stages = stages if stages else None
            self.accel_t = accel_t
        else:
            self.accel_stages = None
            accel_d = max(0.0, (cruise_v2 - start_v2) * (0.5 / self.accel))
            self.accel_t = (
                accel_d / ((start_v + cruise_v) * 0.5) if accel_d > 0.0 else 0.0
            )
        decel_d = max(0.0, (cruise_v2 - end_v2) * (0.5 / self.decel))
        self.decel_t = (
            decel_d / ((end_v + cruise_v) * 0.5) if decel_d > 0.0 else 0.0
        )
        cruise_d = self.move_d - accel_d - decel_d
        if cruise_d < 0.0 and cruise_d > -1e-9:
            cruise_d = 0.0
        self.cruise_t = cruise_d / cruise_v if cruise_d > 0.0 else 0.0


LOOKAHEAD_FLUSH_TIME = 0.250


# Class to track a list of pending move requests and to facilitate
# "look-ahead" across moves to reduce acceleration between moves.
class LookAheadQueue:
    def __init__(self):
        self.queue = []
        self.junction_flush = LOOKAHEAD_FLUSH_TIME

    def reset(self):
        del self.queue[:]
        self.junction_flush = LOOKAHEAD_FLUSH_TIME

    def set_flush_time(self, flush_time):
        self.junction_flush = flush_time

    def get_last(self):
        if self.queue:
            return self.queue[-1]
        return None

    def flush(self, lazy=False):
        self.junction_flush = LOOKAHEAD_FLUSH_TIME
        update_flush_count = lazy
        queue = self.queue
        flush_count = len(queue)
        # Traverse queue from last to first move and determine maximum
        # junction speed assuming the robot comes to a complete stop
        # after the last move.
        delayed = []
        next_end_v2 = next_smoothed_v2 = peak_cruise_v2 = 0.0
        for i in range(flush_count - 1, -1, -1):
            move = queue[i]
            reachable_start_v2 = next_end_v2 + move.decel_delta_v2
            start_v2 = min(move.max_start_v2, reachable_start_v2)
            reachable_smoothed_v2 = (
                next_smoothed_v2 + move.smooth_decel_delta_v2
            )
            smoothed_v2 = min(move.max_smoothed_v2, reachable_smoothed_v2)
            if smoothed_v2 < reachable_smoothed_v2:
                # It's possible for this move to accelerate
                if (
                    move.calc_smoothed_accel_end_v2(smoothed_v2)
                    > next_smoothed_v2
                    or delayed
                ):
                    # This move can decelerate or this is a full accel
                    # move after a full decel move
                    if update_flush_count and peak_cruise_v2:
                        flush_count = i
                        update_flush_count = False
                    peak_cruise_v2 = min(
                        move.max_cruise_v2,
                        move.calc_smoothed_peak_v2(
                            smoothed_v2, next_smoothed_v2
                        ),
                    )
                    if delayed:
                        # Propagate peak_cruise_v2 to any delayed moves
                        if not update_flush_count and i < flush_count:
                            mc_v2 = peak_cruise_v2
                            for m, ms_v2, me_v2 in reversed(delayed):
                                mc_v2 = min(mc_v2, ms_v2)
                                m.set_junction(
                                    min(ms_v2, mc_v2), mc_v2, min(me_v2, mc_v2)
                                )
                        del delayed[:]
                if not update_flush_count and i < flush_count:
                    cruise_v2 = min(
                        move.calc_peak_v2(start_v2, next_end_v2),
                        move.max_cruise_v2,
                        peak_cruise_v2,
                    )
                    move.set_junction(
                        min(start_v2, cruise_v2),
                        cruise_v2,
                        min(next_end_v2, cruise_v2),
                    )
            else:
                # Delay calculating this move until peak_cruise_v2 is known
                delayed.append((move, start_v2, next_end_v2))
            next_end_v2 = start_v2
            next_smoothed_v2 = smoothed_v2
        if update_flush_count or not flush_count:
            return []
        # Remove processed moves from the queue
        res = queue[:flush_count]
        del queue[:flush_count]
        return res

    def add_move(self, move):
        self.queue.append(move)
        if len(self.queue) == 1:
            return
        move.calc_junction(self.queue[-2])
        self.junction_flush -= move.min_move_t
        # Check if enough moves have been queued to reach the target flush time.
        return self.junction_flush <= 0.0


BUFFER_TIME_HIGH = 2.0
BUFFER_TIME_START = 0.250


# Main code to track events (and their timing) on the printer toolhead
class ToolHead:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.mcu = self.printer.lookup_object("mcu")

        self.lookahead = LookAheadQueue()
        self.lookahead.set_flush_time(BUFFER_TIME_HIGH)
        self.commanded_pos = [0.0, 0.0, 0.0, 0.0]
        # Velocity and acceleration control
        self.max_velocity = config.getfloat("max_velocity", above=0.0)
        self.max_accel = config.getfloat("max_accel", above=0.0)
        self.min_cruise_ratio = config.getfloat(
            "minimum_cruise_ratio", 0.5, below=1.0, minval=0.0
        )
        self.square_corner_velocity = config.getfloat(
            "square_corner_velocity", 5.0, minval=0.0
        )
        self.curve_junction_deviation = config.getfloat(
            "curve_junction_deviation", 0.0, minval=0.0
        )
        self.curve_accel_ratio = config.getfloat(
            "curve_accel_ratio", 0.5, above=0.0, maxval=1.0
        )
        self.curve_max_angle = config.getfloat(
            "curve_max_angle", 45.0, minval=5.0, maxval=90.0
        )
        self.curve_max_angle_rad = math.radians(self.curve_max_angle)
        self.shaped_corner_deviation = config.getfloat(
            "shaped_corner_deviation", 0.0, minval=0.0
        )
        self.shaped_corner_min_accel_ratio = config.getfloat(
            "shaped_corner_min_accel_ratio", 1.0, above=0.0, maxval=1.0
        )
        self.shaped_corner_motor_accel_ratio = config.getfloat(
            "shaped_corner_motor_accel_ratio", 0.6, minval=0.0, maxval=2.0
        )
        self._shaper_corner_moments = (None, None)
        self.max_decel = config.getfloat("max_decel", None, above=0.0)
        default_decel_ratio = 1.0
        if self.max_decel is not None and self.max_decel > self.max_accel:
            default_decel_ratio = min(4.0, self.max_decel / self.max_accel)
        self.decel_accel_ratio = config.getfloat(
            "decel_accel_ratio",
            default_decel_ratio,
            above=0.0,
            maxval=4.0,
        )
        self.accel_taper_start_velocity = config.getfloat(
            "accel_taper_start_velocity", 0.0, minval=0.0
        )
        self.accel_taper_end_velocity = config.getfloat(
            "accel_taper_end_velocity", 0.0, minval=0.0
        )
        self.accel_taper_min_ratio = config.getfloat(
            "accel_taper_min_ratio", 1.0, above=0.0, maxval=1.0
        )
        self.accel_taper_segments = config.getint(
            "accel_taper_segments",
            DEFAULT_ACCEL_TAPER_SEGMENTS,
            minval=1,
            maxval=16,
        )
        if (
            self.accel_taper_start_velocity > 0.0
            and self.accel_taper_end_velocity > 0.0
            and self.accel_taper_end_velocity <= self.accel_taper_start_velocity
        ):
            raise config.error(
                "accel_taper_end_velocity (%.3f) must be greater than "
                "accel_taper_start_velocity (%.3f)"
                % (
                    self.accel_taper_end_velocity,
                    self.accel_taper_start_velocity,
                )
            )
        self._taper_bands = None
        self.orig_cfg = {}
        self.orig_cfg["max_velocity"] = self.max_velocity
        self.orig_cfg["max_accel"] = self.max_accel
        self.orig_cfg["min_cruise_ratio"] = self.min_cruise_ratio
        self.orig_cfg["square_corner_velocity"] = self.square_corner_velocity
        self.orig_cfg["curve_junction_deviation"] = (
            self.curve_junction_deviation
        )
        self.orig_cfg["curve_accel_ratio"] = self.curve_accel_ratio
        self.orig_cfg["curve_max_angle"] = self.curve_max_angle
        self.orig_cfg["shaped_corner_deviation"] = self.shaped_corner_deviation
        self.orig_cfg["shaped_corner_min_accel_ratio"] = (
            self.shaped_corner_min_accel_ratio
        )
        self.orig_cfg["shaped_corner_motor_accel_ratio"] = (
            self.shaped_corner_motor_accel_ratio
        )
        self.orig_cfg["max_decel"] = self.max_decel
        self.orig_cfg["decel_accel_ratio"] = self.decel_accel_ratio
        self.orig_cfg["accel_taper_start_velocity"] = (
            self.accel_taper_start_velocity
        )
        self.orig_cfg["accel_taper_end_velocity"] = (
            self.accel_taper_end_velocity
        )
        self.orig_cfg["accel_taper_min_ratio"] = self.accel_taper_min_ratio
        self.junction_deviation = self.max_accel_to_decel = 0
        self._calc_junction_deviation()
        # Input stall detection
        self.check_stall_time = 0.0
        self.print_stall = 0
        # Input pause tracking
        self.can_pause = True
        if self.mcu.is_fileoutput():
            self.can_pause = False
        self.need_check_pause = -1.0
        # Print time tracking
        self.print_time = 0.0
        self.special_queuing_state = "NeedPrime"
        self.priming_timer = None

        # Setup for generating moves
        self.motion_queuing = self.printer.load_object(config, "motion_queuing")
        self.motion_queuing.register_flush_callback(
            self._handle_step_flush, can_add_trapq=True
        )
        self.trapq = self.motion_queuing.allocate_trapq()
        self.trapq_append = self.motion_queuing.lookup_trapq_append()
        self.trapq_append_asymmetric = (
            self.motion_queuing.lookup_trapq_append_asymmetric()
        )
        # Create kinematics class
        gcode = self.printer.lookup_object("gcode")
        self.Coord = gcode.Coord
        extruder = kinematics_extruder.DummyExtruder(self.printer)
        self.extra_axes = [extruder]
        kin_name = config.get("kinematics")
        try:
            mod = importlib.import_module("klippy.kinematics." + kin_name)
            self.kin = mod.load_kinematics(self, config)
        except config.error as e:
            raise
        except self.printer.lookup_object("pins").error as e:
            raise
        except:
            msg = "Error loading kinematics '%s'" % (kin_name,)
            logging.exception(msg)
            raise config.error(msg)
        if (
            config.has_section("dual_carriage")
            and not self.kin.supports_dual_carriage
        ):
            raise config.error(
                "dual_carriage not compatible with '%s' kinematics system"
                % (kin_name,)
            )
        if hasattr(self.kin, "max_x_velocity"):
            self.orig_cfg["max_x_velocity"] = self.kin.max_x_velocity
        if hasattr(self.kin, "max_x_accel"):
            self.orig_cfg["max_x_accel"] = self.kin.max_x_accel
        if hasattr(self.kin, "max_y_velocity"):
            self.orig_cfg["max_y_velocity"] = self.kin.max_y_velocity
        if hasattr(self.kin, "max_y_accel"):
            self.orig_cfg["max_y_accel"] = self.kin.max_y_accel
        if hasattr(self.kin, "max_z_velocity"):
            self.orig_cfg["max_z_velocity"] = self.kin.max_z_velocity
        if hasattr(self.kin, "max_z_accel"):
            self.orig_cfg["max_z_accel"] = self.kin.max_z_accel

        # Register handlers
        self.printer.register_event_handler(
            "klippy:shutdown", self._handle_shutdown
        )

    def get_active_rails_for_axis(self, axis):
        # axis is 'x,y,z'
        active_rails = []
        rails = self.kin.rails
        for rail in rails:
            for stepper in rail.get_steppers():
                if stepper.is_active_axis(axis):
                    active_rails.append(rail)
                    break
        return active_rails

    # Print time tracking
    def _advance_move_time(self, next_print_time):
        self.print_time = max(self.print_time, next_print_time)

    def _calc_print_time(self):
        curtime = self.reactor.monotonic()
        est_print_time = self.mcu.estimated_print_time(curtime)
        kin_time = self.motion_queuing.calc_step_gen_restart(est_print_time)
        min_print_time = max(est_print_time + BUFFER_TIME_START, kin_time)
        if min_print_time > self.print_time:
            self.print_time = min_print_time
            self.printer.send_event(
                "toolhead:sync_print_time",
                curtime,
                est_print_time,
                self.print_time,
            )

    def _append_move_to_trapq(self, next_move_time, move):
        if move.accel_stages is None:
            if move.decel == move.accel:
                self.trapq_append(
                    self.trapq,
                    next_move_time,
                    move.accel_t,
                    move.cruise_t,
                    move.decel_t,
                    move.start_pos[0],
                    move.start_pos[1],
                    move.start_pos[2],
                    move.axes_r[0],
                    move.axes_r[1],
                    move.axes_r[2],
                    move.start_v,
                    move.cruise_v,
                    move.accel,
                )
            else:
                self.trapq_append_asymmetric(
                    self.trapq,
                    next_move_time,
                    move.accel_t,
                    move.cruise_t,
                    move.decel_t,
                    move.start_pos[0],
                    move.start_pos[1],
                    move.start_pos[2],
                    move.axes_r[0],
                    move.axes_r[1],
                    move.axes_r[2],
                    move.start_v,
                    move.cruise_v,
                    move.accel,
                    move.decel,
                )
            return
        cur_t = next_move_time
        sx, sy, sz = move.start_pos[0], move.start_pos[1], move.start_pos[2]
        rx, ry, rz = move.axes_r[0], move.axes_r[1], move.axes_r[2]
        for dt, v0, a_k in move.accel_stages:
            self.trapq_append(
                self.trapq,
                cur_t,
                dt,
                0.0,
                0.0,
                sx,
                sy,
                sz,
                rx,
                ry,
                rz,
                v0,
                v0 + a_k * dt,
                a_k,
            )
            d_k = (v0 + 0.5 * a_k * dt) * dt
            cur_t += dt
            sx += rx * d_k
            sy += ry * d_k
            sz += rz * d_k
        if move.cruise_t or move.decel_t:
            self.trapq_append_asymmetric(
                self.trapq,
                cur_t,
                0.0,
                move.cruise_t,
                move.decel_t,
                sx,
                sy,
                sz,
                rx,
                ry,
                rz,
                move.cruise_v,
                move.cruise_v,
                move.accel,
                move.decel,
            )

    def _process_lookahead(self, lazy=False):
        moves = self.lookahead.flush(lazy=lazy)
        if not moves:
            return
        # Resync print_time if necessary
        if self.special_queuing_state:
            # Transition from "NeedPrime"/"Priming" state to main state
            self.special_queuing_state = ""
            self.need_check_pause = -1.0
            self._calc_print_time()
        # Queue moves into trapezoid motion queue (trapq)
        next_move_time = self.print_time
        with self.reactor.assert_no_pause():
            for move in moves:
                if move.is_kinematic_move:
                    self._append_move_to_trapq(next_move_time, move)
                for e_index, ea in enumerate(self.extra_axes):
                    if move.axes_d[e_index + 3]:
                        ea.process_move(next_move_time, move, e_index + 3)
                next_move_time = (
                    next_move_time + move.accel_t + move.cruise_t + move.decel_t
                )
                for cb in move.timing_callbacks:
                    cb(next_move_time)
        # Generate steps for moves
        self._advance_move_time(next_move_time)
        self.motion_queuing.note_mcu_movequeue_activity(next_move_time)

    def _flush_lookahead(self, is_runout=False):
        # Transit from "NeedPrime"/"Priming"/main state to "NeedPrime"
        prev_print_time = self.print_time
        self._process_lookahead()
        self.special_queuing_state = "NeedPrime"
        self.need_check_pause = -1.0
        self.lookahead.set_flush_time(BUFFER_TIME_HIGH)
        self.check_stall_time = 0.0
        if is_runout and prev_print_time != self.print_time:
            self.check_stall_time = self.print_time

    def flush_step_generation(self):
        self._flush_lookahead()
        self.motion_queuing.flush_all_steps()

    def get_last_move_time(self):
        if self.special_queuing_state:
            self._flush_lookahead()
            self._calc_print_time()
        else:
            self._process_lookahead()
        return self.print_time

    def _check_pause(self):
        eventtime = self.reactor.monotonic()
        est_print_time = self.mcu.estimated_print_time(eventtime)
        buffer_time = self.print_time - est_print_time
        if self.special_queuing_state:
            if self.check_stall_time:
                # Was in "NeedPrime" state and got there from idle input
                if est_print_time < self.check_stall_time:
                    self.print_stall += 1
                self.check_stall_time = 0.0
            # Transition from "NeedPrime"/"Priming" state to "Priming" state
            self.special_queuing_state = "Priming"
            self.need_check_pause = -1.0
            if self.priming_timer is None:
                self.priming_timer = self.reactor.register_timer(
                    self._priming_handler
                )
            wtime = eventtime + max(0.100, buffer_time - BUFFER_TIME_HIGH)
            self.reactor.update_timer(self.priming_timer, wtime)
        # Check if there are lots of queued moves and pause if so
        while True:
            pause_time = buffer_time - BUFFER_TIME_HIGH
            if pause_time <= 0.0:
                break
            if not self.can_pause:
                self.need_check_pause = self.reactor.NEVER
                return
            eventtime = self.reactor.pause(
                eventtime + max(0.005, min(1.0, pause_time))
            )
            est_print_time = self.mcu.estimated_print_time(eventtime)
            buffer_time = self.print_time - est_print_time
        if not self.special_queuing_state:
            # In main state - defer pause checking until needed
            self.need_check_pause = est_print_time + BUFFER_TIME_HIGH

    def _priming_handler(self, eventtime):
        self.reactor.unregister_timer(self.priming_timer)
        self.priming_timer = None
        try:
            if self.special_queuing_state == "Priming":
                self._flush_lookahead(is_runout=True)
        except:
            logging.exception("Exception in priming_handler")
            self.printer.invoke_shutdown("Exception in priming_handler")
        return self.reactor.NEVER

    def _handle_step_flush(self, flush_time, step_gen_time):
        if self.special_queuing_state:
            return
        # In "main" state - flush lookahead if buffer runs low
        kin_flush_delay = self.motion_queuing.get_kin_flush_delay()
        if step_gen_time >= self.print_time - kin_flush_delay - 0.001:
            self._flush_lookahead(is_runout=True)

    # Movement commands
    def get_position(self):
        return list(self.commanded_pos)

    def set_position(self, newpos, homing_axes=""):
        self.flush_step_generation()
        ffi_main, ffi_lib = chelper.get_ffi()
        ffi_lib.trapq_set_position(
            self.trapq, self.print_time, newpos[0], newpos[1], newpos[2]
        )
        self.commanded_pos[:3] = newpos[:3]
        self.kin.set_position(newpos, homing_axes)
        self.printer.send_event("toolhead:set_position")

    def limit_next_junction_speed(self, speed):
        last_move = self.lookahead.get_last()
        if last_move is not None:
            last_move.limit_next_junction_speed(speed)

    def move(self, newpos, speed):
        move = Move(self, self.commanded_pos, newpos, speed)
        if not move.move_d:
            return
        if move.is_kinematic_move:
            self.kin.check_move(move)
        for e_index, ea in enumerate(self.extra_axes):
            if move.axes_d[e_index + 3]:
                ea.check_move(move, e_index + 3)
        self.commanded_pos[:] = move.end_pos
        want_flush = self.lookahead.add_move(move)
        if want_flush:
            self._process_lookahead(lazy=True)
        if self.print_time > self.need_check_pause:
            self._check_pause()

    def manual_move(self, coord, speed):
        curpos = list(self.commanded_pos)
        for i in range(len(coord)):
            if coord[i] is not None:
                curpos[i] = coord[i]
        self.move(curpos, speed)
        self.printer.send_event("toolhead:manual_move")

    def dwell(self, delay):
        self._flush_lookahead()
        next_print_time = self.get_last_move_time() + max(0.0, delay)
        self._advance_move_time(next_print_time)
        self._check_pause()

    def wait_moves(self):
        self._flush_lookahead()
        eventtime = self.reactor.monotonic()
        while (
            not self.special_queuing_state
            or self.print_time >= self.mcu.estimated_print_time(eventtime)
        ):
            if not self.can_pause:
                # In batch mode the background flush intentionally lags;
                # generate all pending steps so that stepper positions
                # are deterministic after a wait_moves() (eg, M400)
                self.motion_queuing.flush_all_steps()
                break
            eventtime = self.reactor.pause(eventtime + 0.100)

    def set_extruder(self, extruder, extrude_pos):
        # XXX - should use add_extra_axis
        self.extra_axes[0] = extruder
        self.commanded_pos[3] = extrude_pos

    def get_extruder(self):
        return self.extra_axes[0]

    def add_extra_axis(self, ea, axis_pos):
        self._flush_lookahead()
        self.extra_axes.append(ea)
        self.commanded_pos.append(axis_pos)
        self.printer.send_event("toolhead:update_extra_axes")

    def remove_extra_axis(self, ea):
        self._flush_lookahead()
        if ea not in self.extra_axes:
            return
        ea_index = self.extra_axes.index(ea) + 3
        self.commanded_pos.pop(ea_index)
        self.extra_axes.pop(ea_index - 3)
        self.printer.send_event("toolhead:update_extra_axes")

    def get_extra_axes(self):
        return [None, None, None] + self.extra_axes

    # Homing "drip move" handling

    def _drip_load_trapq(self, submit_move):
        # Queue move into trapezoid motion queue (trapq)
        if submit_move.move_d:
            self.commanded_pos[:] = submit_move.end_pos
            self.lookahead.add_move(submit_move)
        moves = self.lookahead.flush()
        self._calc_print_time()
        start_time = end_time = self.print_time
        for move in moves:
            self._append_move_to_trapq(end_time, move)
            end_time = end_time + move.accel_t + move.cruise_t + move.decel_t
        self.lookahead.reset()
        return start_time, end_time

    def drip_move(self, newpos, speed, drip_completion):
        # Create and verify move is valid
        newpos = newpos[:3] + self.commanded_pos[3:]
        move = Move(self, self.commanded_pos, newpos, speed)
        if move.move_d:
            self.kin.check_move(move)
        # Make sure stepper movement doesn't start before nominal start time
        kin_flush_delay = self.motion_queuing.get_kin_flush_delay()
        self.dwell(kin_flush_delay)
        # Transmit move in "drip" mode
        self._process_lookahead()
        start_time, end_time = self._drip_load_trapq(move)
        self.motion_queuing.drip_update_time(
            start_time, end_time, drip_completion
        )
        # Move finished; cleanup any remnants on trapq
        self.motion_queuing.wipe_trapq(self.trapq)

    # Misc commands
    def stats(self, eventtime):
        est_print_time = self.mcu.estimated_print_time(eventtime)
        buffer_time = self.print_time - est_print_time
        is_active = buffer_time > -60.0 or not self.special_queuing_state
        return is_active, "print_time=%.3f buffer_time=%.3f print_stall=%d" % (
            self.print_time,
            max(buffer_time, 0.0),
            self.print_stall,
        )

    def check_busy(self, eventtime):
        est_print_time = self.mcu.estimated_print_time(eventtime)
        lookahead_empty = not self.lookahead.queue
        return self.print_time, est_print_time, lookahead_empty

    def get_status(self, eventtime):
        print_time = self.print_time
        estimated_print_time = self.mcu.estimated_print_time(eventtime)
        extruder = self.extra_axes[0]
        res = dict(self.kin.get_status(eventtime))
        res.update(
            {
                "print_time": print_time,
                "stalls": self.print_stall,
                "estimated_print_time": estimated_print_time,
                "extruder": extruder.get_name(),
                "position": self.Coord(*self.commanded_pos[:4]),
                "max_velocity": self.max_velocity,
                "max_accel": self.max_accel,
                "minimum_cruise_ratio": self.min_cruise_ratio,
                "square_corner_velocity": self.square_corner_velocity,
                "curve_junction_deviation": self.curve_junction_deviation,
                "curve_accel_ratio": self.curve_accel_ratio,
                "curve_max_angle": self.curve_max_angle,
                "shaped_corner_deviation": self.shaped_corner_deviation,
                "shaped_corner_min_accel_ratio": (
                    self.shaped_corner_min_accel_ratio
                ),
                "shaped_corner_motor_accel_ratio": (
                    self.shaped_corner_motor_accel_ratio
                ),
                "max_decel": self.max_decel,
                "decel_accel_ratio": self.decel_accel_ratio,
                "accel_taper_start_velocity": self.accel_taper_start_velocity,
                "accel_taper_end_velocity": self.accel_taper_end_velocity,
                "accel_taper_min_ratio": self.accel_taper_min_ratio,
            }
        )
        return res

    def _handle_shutdown(self):
        self.can_pause = False
        self.lookahead.reset()

    def get_kinematics(self):
        return self.kin

    def get_trapq(self):
        return self.trapq

    def register_lookahead_callback(self, callback):
        last_move = self.lookahead.get_last()
        if last_move is None:
            callback(self.get_last_move_time())
            return
        last_move.timing_callbacks.append(callback)

    def get_max_velocity(self):
        return self.max_velocity, self.max_accel

    def set_shaper_corner_moments(self, moments_x, moments_y):
        self._shaper_corner_moments = (moments_x, moments_y)

    def get_shaper_corner_moments(self):
        return self._shaper_corner_moments

    def _calc_junction_deviation(self):
        scv2 = self.square_corner_velocity**2
        self.junction_deviation = scv2 * (math.sqrt(2.0) - 1.0) / self.max_accel
        self.max_accel_to_decel = self.max_accel * (1.0 - self.min_cruise_ratio)
        eff_end_v = (
            self.accel_taper_end_velocity
            if self.accel_taper_end_velocity > 0.0
            else self.max_velocity
        )
        self._taper_bands = build_accel_taper_bands(
            self.accel_taper_start_velocity,
            eff_end_v,
            self.accel_taper_min_ratio,
            self.accel_taper_segments,
        )

    def set_max_velocities(
        self,
        max_velocity,
        max_accel,
        square_corner_velocity,
        min_cruise_ratio,
        curve_junction_deviation=None,
        curve_accel_ratio=None,
        curve_max_angle=None,
        decel_accel_ratio=None,
        max_decel=...,
        accel_taper_start_velocity=None,
        accel_taper_end_velocity=None,
        accel_taper_min_ratio=None,
        shaped_corner_deviation=None,
        shaped_corner_min_accel_ratio=None,
        shaped_corner_motor_accel_ratio=None,
    ):
        if max_velocity is not None:
            self.max_velocity = max_velocity
        if max_accel is not None:
            self.max_accel = max_accel
        if square_corner_velocity is not None:
            self.square_corner_velocity = square_corner_velocity
        if min_cruise_ratio is not None:
            self.min_cruise_ratio = min_cruise_ratio
        if curve_junction_deviation is not None:
            self.curve_junction_deviation = curve_junction_deviation
        if curve_accel_ratio is not None:
            self.curve_accel_ratio = curve_accel_ratio
        if curve_max_angle is not None:
            self.curve_max_angle = curve_max_angle
            self.curve_max_angle_rad = math.radians(self.curve_max_angle)
        if decel_accel_ratio is not None:
            self.decel_accel_ratio = decel_accel_ratio
        if max_decel is not ...:
            self.max_decel = max_decel
        if accel_taper_start_velocity is not None:
            self.accel_taper_start_velocity = accel_taper_start_velocity
        if accel_taper_end_velocity is not None:
            self.accel_taper_end_velocity = accel_taper_end_velocity
        if accel_taper_min_ratio is not None:
            self.accel_taper_min_ratio = accel_taper_min_ratio
        if shaped_corner_deviation is not None:
            self.shaped_corner_deviation = shaped_corner_deviation
        if shaped_corner_min_accel_ratio is not None:
            self.shaped_corner_min_accel_ratio = shaped_corner_min_accel_ratio
        if shaped_corner_motor_accel_ratio is not None:
            self.shaped_corner_motor_accel_ratio = (
                shaped_corner_motor_accel_ratio
            )
        self._calc_junction_deviation()
        return (
            self.max_velocity,
            self.max_accel,
            self.square_corner_velocity,
            self.min_cruise_ratio,
        )

    def set_accel(self, accel):
        self.max_accel = accel
        self._calc_junction_deviation()


# Support common G-Code commands relative to the toolhead
class ToolHeadCommandHelper:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.toolhead = self.printer.lookup_object("toolhead")
        # Register commands
        gcode = self.printer.lookup_object("gcode")
        gcode.register_command("G4", self.cmd_G4)
        gcode.register_command("M400", self.cmd_M400)
        gcode.register_command(
            "SET_VELOCITY_LIMIT",
            self.cmd_SET_VELOCITY_LIMIT,
            desc=self.cmd_SET_VELOCITY_LIMIT_help,
        )
        gcode.register_command(
            "RESET_VELOCITY_LIMIT",
            self.cmd_RESET_VELOCITY_LIMIT,
            desc=self.cmd_RESET_VELOCITY_LIMIT_help,
        )
        gcode.register_command("M204", self.cmd_M204)

    def cmd_G4(self, gcmd):
        # Dwell
        delay = gcmd.get_float("P", 0.0, minval=0.0) / 1000.0
        self.toolhead.dwell(delay)

    def cmd_M400(self, gcmd):
        # Wait for current moves to finish
        self.toolhead.wait_moves()

    cmd_SET_VELOCITY_LIMIT_help = "Set printer velocity limits"

    def cmd_SET_VELOCITY_LIMIT(self, gcmd):
        max_velocity = gcmd.get_float("VELOCITY", None, above=0.0)
        max_accel = gcmd.get_float("ACCEL", None, above=0.0)
        square_corner_velocity = gcmd.get_float(
            "SQUARE_CORNER_VELOCITY", None, minval=0.0
        )
        min_cruise_ratio = gcmd.get_float(
            "MINIMUM_CRUISE_RATIO", None, minval=0.0, below=1.0
        )
        curve_jd = gcmd.get_float(
            "CURVE_JUNCTION_DEVIATION", None, minval=0.0
        )
        curve_accel_ratio = gcmd.get_float(
            "CURVE_ACCEL_RATIO", None, above=0.0, maxval=1.0
        )
        curve_max_angle = gcmd.get_float(
            "CURVE_MAX_ANGLE", None, minval=5.0, maxval=90.0
        )
        decel_accel_ratio = gcmd.get_float(
            "DECEL_ACCEL_RATIO", None, above=0.0, maxval=4.0
        )
        max_decel_raw = gcmd.get_float("MAX_DECEL", None, minval=0.0)
        max_decel_arg = (
            ...
            if max_decel_raw is None
            else (None if max_decel_raw == 0.0 else max_decel_raw)
        )
        taper_start_v = gcmd.get_float(
            "ACCEL_TAPER_START_VELOCITY", None, minval=0.0
        )
        taper_end_v = gcmd.get_float(
            "ACCEL_TAPER_END_VELOCITY", None, minval=0.0
        )
        taper_min_ratio = gcmd.get_float(
            "ACCEL_TAPER_MIN_RATIO", None, above=0.0, maxval=1.0
        )
        shaped_corner_dev = gcmd.get_float(
            "SHAPED_CORNER_DEVIATION", None, minval=0.0
        )
        shaped_corner_min_accel_ratio = gcmd.get_float(
            "SHAPED_CORNER_MIN_ACCEL_RATIO", None, above=0.0, maxval=1.0
        )
        shaped_corner_motor_accel_ratio = gcmd.get_float(
            "SHAPED_CORNER_MOTOR_ACCEL_RATIO", None, minval=0.0, maxval=2.0
        )
        eff_start = (
            taper_start_v
            if taper_start_v is not None
            else self.toolhead.accel_taper_start_velocity
        )
        eff_end = (
            taper_end_v
            if taper_end_v is not None
            else self.toolhead.accel_taper_end_velocity
        )
        if eff_start > 0.0 and eff_end > 0.0 and eff_end <= eff_start:
            raise gcmd.error(
                "ACCEL_TAPER_END_VELOCITY (%.3f) must be greater than "
                "ACCEL_TAPER_START_VELOCITY (%.3f)" % (eff_end, eff_start)
            )
        kin = self.toolhead.get_kinematics()
        mv, ma, scv, mcr = self.toolhead.set_max_velocities(
            max_velocity,
            max_accel,
            square_corner_velocity,
            min_cruise_ratio,
            curve_junction_deviation=curve_jd,
            curve_accel_ratio=curve_accel_ratio,
            curve_max_angle=curve_max_angle,
            decel_accel_ratio=decel_accel_ratio,
            max_decel=max_decel_arg,
            accel_taper_start_velocity=taper_start_v,
            accel_taper_end_velocity=taper_end_v,
            accel_taper_min_ratio=taper_min_ratio,
            shaped_corner_deviation=shaped_corner_dev,
            shaped_corner_min_accel_ratio=shaped_corner_min_accel_ratio,
            shaped_corner_motor_accel_ratio=shaped_corner_motor_accel_ratio,
        )
        msg = [
            "max_velocity: %.6f" % mv,
            "max_accel: %.6f" % ma,
        ]
        if hasattr(kin, "max_x_velocity"):
            max_x_velocity = gcmd.get_float("X_VELOCITY", None)
            if max_x_velocity is not None:
                kin.max_x_velocity = max_x_velocity
            msg.append("max_x_velocity: %.6f" % kin.max_x_velocity)

        if hasattr(kin, "max_x_accel"):
            max_x_accel = gcmd.get_float("X_ACCEL", None)
            if max_x_accel is not None:
                kin.max_x_accel = max_x_accel
            msg.append("max_x_accel: %.6f" % kin.max_x_accel)

        if hasattr(kin, "max_y_velocity"):
            max_y_velocity = gcmd.get_float("Y_VELOCITY", None)
            if max_y_velocity is not None:
                kin.max_y_velocity = max_y_velocity
            msg.append("max_y_velocity: %.6f" % kin.max_y_velocity)

        if hasattr(kin, "max_y_accel"):
            max_y_accel = gcmd.get_float("Y_ACCEL", None)
            if max_y_accel is not None:
                kin.max_y_accel = max_y_accel
            msg.append(
                "max_y_accel: %.6f" % kin.max_y_accel,
            )

        if hasattr(kin, "max_z_velocity"):
            max_z_velocity = gcmd.get_float("Z_VELOCITY", None, above=0.0)
            if max_z_velocity is not None:
                kin.max_z_velocity = max_z_velocity
            msg.append("max_z_velocity: %.6f" % kin.max_z_velocity)

        if hasattr(kin, "max_z_accel"):
            max_z_accel = gcmd.get_float("Z_ACCEL", None, above=0.0)
            if max_z_accel is not None:
                kin.max_z_accel = max_z_accel
            msg.append("max_z_accel: %.6f" % kin.max_z_accel)

        msg.extend(
            (
                "minimum_cruise_ratio: %.6f" % mcr,
                "square_corner_velocity: %.6f" % scv,
            )
        )
        if (
            self.toolhead.curve_junction_deviation > 0.0
            or curve_jd is not None
            or curve_accel_ratio is not None
            or curve_max_angle is not None
        ):
            msg.extend(
                (
                    "curve_junction_deviation: %.6f"
                    % self.toolhead.curve_junction_deviation,
                    "curve_accel_ratio: %.6f"
                    % self.toolhead.curve_accel_ratio,
                    "curve_max_angle: %.3f" % self.toolhead.curve_max_angle,
                )
            )
        if (
            self.toolhead.decel_accel_ratio != 1.0
            or self.toolhead.max_decel is not None
            or decel_accel_ratio is not None
            or max_decel_raw is not None
        ):
            msg.append(
                "decel_accel_ratio: %.6f" % self.toolhead.decel_accel_ratio
            )
            if self.toolhead.max_decel is not None:
                msg.append("max_decel: %.6f" % self.toolhead.max_decel)
        if (
            self.toolhead.accel_taper_start_velocity > 0.0
            or taper_start_v is not None
            or taper_end_v is not None
            or taper_min_ratio is not None
        ):
            msg.extend(
                (
                    "accel_taper_start_velocity: %.3f"
                    % self.toolhead.accel_taper_start_velocity,
                    "accel_taper_end_velocity: %.3f"
                    % self.toolhead.accel_taper_end_velocity,
                    "accel_taper_min_ratio: %.6f"
                    % self.toolhead.accel_taper_min_ratio,
                )
            )
        sc_dev = getattr(self.toolhead, "shaped_corner_deviation", 0.0)
        if (
            sc_dev > 0.0
            or shaped_corner_dev is not None
            or shaped_corner_min_accel_ratio is not None
            or shaped_corner_motor_accel_ratio is not None
        ):
            msg.extend(
                (
                    "shaped_corner_deviation: %.6f" % sc_dev,
                    "shaped_corner_min_accel_ratio: %.6f"
                    % getattr(
                        self.toolhead, "shaped_corner_min_accel_ratio", 1.0
                    ),
                    "shaped_corner_motor_accel_ratio: %.6f"
                    % getattr(
                        self.toolhead, "shaped_corner_motor_accel_ratio", 0.6
                    ),
                )
            )

        if get_danger_options().log_velocity_limit_changes:
            self.printer.set_rollover_info(
                "toolhead", "toolhead: %s" % (" ".join(msg),)
            )
            if (
                max_velocity is None
                and max_accel is None
                and square_corner_velocity is None
                and min_cruise_ratio is None
                and curve_jd is None
                and curve_accel_ratio is None
                and curve_max_angle is None
                and decel_accel_ratio is None
                and max_decel_raw is None
                and taper_start_v is None
                and taper_end_v is None
                and taper_min_ratio is None
                and shaped_corner_dev is None
                and shaped_corner_min_accel_ratio is None
                and shaped_corner_motor_accel_ratio is None
            ):
                gcmd.respond_info("\n".join(msg), log=False)

    cmd_RESET_VELOCITY_LIMIT_help = "Reset printer velocity limits"

    def cmd_RESET_VELOCITY_LIMIT(self, gcmd):
        kin = self.toolhead.get_kinematics()
        orig_cfg = self.toolhead.orig_cfg
        mv, ma, scv, mcr = self.toolhead.set_max_velocities(
            orig_cfg["max_velocity"],
            orig_cfg["max_accel"],
            orig_cfg["square_corner_velocity"],
            orig_cfg["min_cruise_ratio"],
            curve_junction_deviation=orig_cfg.get(
                "curve_junction_deviation", 0.0
            ),
            curve_accel_ratio=orig_cfg.get("curve_accel_ratio", 0.5),
            curve_max_angle=orig_cfg.get("curve_max_angle", 45.0),
            decel_accel_ratio=orig_cfg.get("decel_accel_ratio", 1.0),
            max_decel=orig_cfg.get("max_decel", None),
            accel_taper_start_velocity=orig_cfg.get(
                "accel_taper_start_velocity", 0.0
            ),
            accel_taper_end_velocity=orig_cfg.get(
                "accel_taper_end_velocity", 0.0
            ),
            accel_taper_min_ratio=orig_cfg.get("accel_taper_min_ratio", 1.0),
            shaped_corner_deviation=orig_cfg.get(
                "shaped_corner_deviation", 0.0
            ),
            shaped_corner_min_accel_ratio=orig_cfg.get(
                "shaped_corner_min_accel_ratio", 1.0
            ),
            shaped_corner_motor_accel_ratio=orig_cfg.get(
                "shaped_corner_motor_accel_ratio", 0.6
            ),
        )
        msg = [
            "max_velocity: %.6f" % mv,
            "max_accel: %.6f" % ma,
        ]

        if hasattr(kin, "max_x_velocity"):
            kin.max_x_velocity = orig_cfg["max_x_velocity"]
            msg.append("max_x_velocity: %.6f" % kin.max_x_velocity)

        if hasattr(kin, "max_x_accel"):
            kin.max_x_accel = orig_cfg["max_x_accel"]
            msg.append("max_x_accel: %.6f" % kin.max_x_accel)

        if hasattr(kin, "max_y_velocity"):
            kin.max_y_velocity = orig_cfg["max_y_velocity"]
            msg.append("max_y_velocity: %.6f" % kin.max_y_velocity)

        if hasattr(kin, "max_y_accel"):
            kin.max_y_accel = orig_cfg["max_y_accel"]
            msg.append(
                "max_y_accel: %.6f" % kin.max_y_accel,
            )

        if hasattr(kin, "max_z_velocity"):
            kin.max_z_velocity = orig_cfg["max_z_velocity"]
            msg.append("max_z_velocity: %.6f" % kin.max_z_velocity)

        if hasattr(kin, "max_z_accel"):
            kin.max_z_accel = orig_cfg["max_z_accel"]
            msg.append("max_z_accel: %.6f" % kin.max_z_accel)

        msg.extend(
            (
                "minimum_cruise_ratio: %.6f" % mcr,
                "square_corner_velocity: %.6f" % scv,
            )
        )
        if self.toolhead.curve_junction_deviation > 0.0:
            msg.extend(
                (
                    "curve_junction_deviation: %.6f"
                    % self.toolhead.curve_junction_deviation,
                    "curve_accel_ratio: %.6f"
                    % self.toolhead.curve_accel_ratio,
                    "curve_max_angle: %.3f" % self.toolhead.curve_max_angle,
                )
            )
        if (
            self.toolhead.decel_accel_ratio != 1.0
            or self.toolhead.max_decel is not None
        ):
            msg.append(
                "decel_accel_ratio: %.6f" % self.toolhead.decel_accel_ratio
            )
            if self.toolhead.max_decel is not None:
                msg.append("max_decel: %.6f" % self.toolhead.max_decel)
        if self.toolhead.accel_taper_start_velocity > 0.0:
            msg.extend(
                (
                    "accel_taper_start_velocity: %.3f"
                    % self.toolhead.accel_taper_start_velocity,
                    "accel_taper_end_velocity: %.3f"
                    % self.toolhead.accel_taper_end_velocity,
                    "accel_taper_min_ratio: %.6f"
                    % self.toolhead.accel_taper_min_ratio,
                )
            )
        sc_dev = getattr(self.toolhead, "shaped_corner_deviation", 0.0)
        if sc_dev > 0.0:
            msg.extend(
                (
                    "shaped_corner_deviation: %.6f" % sc_dev,
                    "shaped_corner_min_accel_ratio: %.6f"
                    % getattr(
                        self.toolhead, "shaped_corner_min_accel_ratio", 1.0
                    ),
                    "shaped_corner_motor_accel_ratio: %.6f"
                    % getattr(
                        self.toolhead, "shaped_corner_motor_accel_ratio", 0.6
                    ),
                )
            )
        if get_danger_options().log_velocity_limit_changes:
            gcmd.respond_info("\n".join(msg), log=False)

    def cmd_M204(self, gcmd):
        # Use S for accel
        accel = gcmd.get_float("S", None, above=0.0)
        if accel is None:
            # Use minimum of P and T for accel
            p = gcmd.get_float("P", None, above=0.0)
            t = gcmd.get_float("T", None, above=0.0)
            if p is None or t is None:
                gcmd.respond_info(
                    'Invalid M204 command "%s"' % (gcmd.get_commandline(),)
                )
                return
            accel = min(p, t)
        self.toolhead.set_max_velocities(None, accel, None, None)


def add_printer_objects(config):
    printer = config.get_printer()
    printer.add_object("toolhead", ToolHead(config))
    ToolHeadCommandHelper(config)
    # Load default extruder objects
    kinematics_extruder.add_printer_objects(config)
    # Load some default modules
    modules = [
        "gcode_move",
        "homing",
        "idle_timeout",
        "statistics",
        "manual_probe",
        "tuning_tower",
        "garbage_collection",
    ]
    for module_name in modules:
        printer.load_object(config, module_name)
