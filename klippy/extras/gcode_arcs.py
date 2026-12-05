# adds support fro ARC commands via G2/G3
#
# Copyright (C) 2019  Aleksej Vasiljkovic <achmed21@gmail.com>
#
# function planArc() originates from https://github.com/MarlinFirmware/Marlin
# Copyright (C) 2011 Camiel Gubbels / Erik van der Zalm
#
# This file may be distributed under the terms of the GNU GPLv3 license.
import math

# Coordinates created by this are converted into G1 commands.
#
# supports XY, XZ & YZ planes with remaining axis as helical

# Enum
ARC_PLANE_X_Y = 0
ARC_PLANE_X_Z = 1
ARC_PLANE_Y_Z = 2

# Enum
X_AXIS = 0
Y_AXIS = 1
Z_AXIS = 2
E_AXIS = 3


class ArcSupport:
    # Class-level defaults keep object.__new__(ArcSupport) test doubles safe.
    shaper_pre_expand = False
    shaper_pre_expand_gain = 1.0
    shaper_pre_expand_max_mm = 0.25
    shaper_pre_expand_max_ratio = 0.20
    shaper_pre_expand_ramp_fraction = 0.12
    shaper_pre_expand_include_belt = True

    def __init__(self, config):
        self.printer = config.get_printer()
        self.mm_per_arc_segment = config.getfloat("resolution", 1.0, above=0.0)
        self.arc_tolerance = config.getfloat(
            "arc_tolerance", 0.0, minval=0.0
        )
        self.min_segment_length = config.getfloat(
            "min_segment_length", 0.1, above=0.0
        )
        self.shaper_pre_expand = config.getboolean(
            "shaper_pre_expand", False
        )
        self.shaper_pre_expand_gain = config.getfloat(
            "shaper_pre_expand_gain", 1.0, minval=0.0, maxval=2.0
        )
        self.shaper_pre_expand_max_mm = config.getfloat(
            "shaper_pre_expand_max_mm", 0.25, minval=0.0, maxval=2.0
        )
        self.shaper_pre_expand_max_ratio = config.getfloat(
            "shaper_pre_expand_max_ratio", 0.20, minval=0.0, maxval=0.5
        )
        self.shaper_pre_expand_ramp_fraction = config.getfloat(
            "shaper_pre_expand_ramp_fraction", 0.12, minval=0.0, maxval=0.5
        )
        self.shaper_pre_expand_include_belt = config.getboolean(
            "shaper_pre_expand_include_belt", True
        )

        self.gcode_move = self.printer.load_object(config, "gcode_move")
        self.gcode = self.printer.lookup_object("gcode")
        self.gcode.register_command("G2", self.cmd_G2)
        self.gcode.register_command("G3", self.cmd_G3)

        self.gcode.register_command("G17", self.cmd_G17)
        self.gcode.register_command("G18", self.cmd_G18)
        self.gcode.register_command("G19", self.cmd_G19)
        self.gcode.register_command(
            "SET_ARC_PRE_EXPAND",
            self.cmd_SET_ARC_PRE_EXPAND,
            desc=self.cmd_SET_ARC_PRE_EXPAND_help,
        )

        # backwards compatibility, prior implementation only supported XY
        self.plane = ARC_PLANE_X_Y

    def get_status(self, eventtime=None):
        return {
            "resolution": self.mm_per_arc_segment,
            "arc_tolerance": self.arc_tolerance,
            "min_segment_length": self.min_segment_length,
            "shaper_pre_expand": self.shaper_pre_expand,
            "shaper_pre_expand_gain": self.shaper_pre_expand_gain,
            "shaper_pre_expand_max_mm": self.shaper_pre_expand_max_mm,
            "shaper_pre_expand_max_ratio": self.shaper_pre_expand_max_ratio,
            "shaper_pre_expand_ramp_fraction": (
                self.shaper_pre_expand_ramp_fraction
            ),
            "shaper_pre_expand_include_belt": (
                self.shaper_pre_expand_include_belt
            ),
        }

    cmd_SET_ARC_PRE_EXPAND_help = (
        "Configure post-shaper G2/G3 arc radial pre-expansion"
    )

    def cmd_SET_ARC_PRE_EXPAND(self, gcmd):
        enable = gcmd.get_int("ENABLE", None, minval=0, maxval=1)
        if enable is not None:
            self.shaper_pre_expand = bool(enable)
        self.shaper_pre_expand_gain = gcmd.get_float(
            "GAIN", self.shaper_pre_expand_gain, minval=0.0, maxval=2.0
        )
        self.shaper_pre_expand_max_mm = gcmd.get_float(
            "MAX_MM", self.shaper_pre_expand_max_mm, minval=0.0, maxval=2.0
        )
        self.shaper_pre_expand_max_ratio = gcmd.get_float(
            "MAX_RATIO",
            self.shaper_pre_expand_max_ratio,
            minval=0.0,
            maxval=0.5,
        )
        self.shaper_pre_expand_ramp_fraction = gcmd.get_float(
            "RAMP_FRACTION",
            self.shaper_pre_expand_ramp_fraction,
            minval=0.0,
            maxval=0.5,
        )
        inc_belt = gcmd.get_int("INCLUDE_BELT", None, minval=0, maxval=1)
        if inc_belt is not None:
            self.shaper_pre_expand_include_belt = bool(inc_belt)
        gcmd.respond_info(
            "arc_pre_expand: enable=%d gain=%.3f max_mm=%.3f "
            "max_ratio=%.3f ramp_fraction=%.3f include_belt=%d"
            % (
                int(self.shaper_pre_expand),
                self.shaper_pre_expand_gain,
                self.shaper_pre_expand_max_mm,
                self.shaper_pre_expand_max_ratio,
                self.shaper_pre_expand_ramp_fraction,
                int(self.shaper_pre_expand_include_belt),
            )
        )

    def cmd_G2(self, gcmd):
        self._cmd_inner(gcmd, True)

    def cmd_G3(self, gcmd):
        self._cmd_inner(gcmd, False)

    def cmd_G17(self, gcmd):
        self.plane = ARC_PLANE_X_Y

    def cmd_G18(self, gcmd):
        self.plane = ARC_PLANE_X_Z

    def cmd_G19(self, gcmd):
        self.plane = ARC_PLANE_Y_Z

    def _cmd_inner(self, gcmd, clockwise):
        gcodestatus = self.gcode_move.get_status()
        if not gcodestatus["absolute_coordinates"]:
            raise gcmd.error("G2/G3 does not support relative move mode")
        currentPos = gcodestatus["gcode_position"]
        absolut_extrude = gcodestatus["absolute_extrude"]

        # Parse parameters
        asTarget = [
            gcmd.get_float("X", currentPos[0]),
            gcmd.get_float("Y", currentPos[1]),
            gcmd.get_float("Z", currentPos[2]),
        ]

        if gcmd.get_float("R", None) is not None:
            raise gcmd.error("G2/G3 does not support R moves")

        # determine the plane coordinates and the helical axis
        I = gcmd.get_float("I", 0.0)
        J = gcmd.get_float("J", 0.0)
        asPlanar = (I, J)
        axes = (X_AXIS, Y_AXIS, Z_AXIS)
        if self.plane == ARC_PLANE_X_Z:
            K = gcmd.get_float("K", 0.0)
            asPlanar = (I, K)
            axes = (X_AXIS, Z_AXIS, Y_AXIS)
        elif self.plane == ARC_PLANE_Y_Z:
            K = gcmd.get_float("K", 0.0)
            asPlanar = (J, K)
            axes = (Y_AXIS, Z_AXIS, X_AXIS)

        if not (asPlanar[0] or asPlanar[1]):
            raise gcmd.error("G2/G3 requires IJ, IK or JK parameters")

        # Build linear coordinates to move
        self.planArc(
            currentPos,
            asTarget,
            asPlanar,
            clockwise,
            gcmd,
            absolut_extrude,
            *axes,
            gcodestatus=gcodestatus,
        )

    def _estimate_arc_speed(
        self,
        radius,
        start_angle,
        angular_travel,
        theta_per_segment,
        v_cmd,
    ):
        """Estimate steady-state XY arc speed (mm/s) matching Kalico's
        LookAheadQueue junction/centripetal/curve/shaped_corner caps."""
        if v_cmd <= 0.0 or radius <= 0.0:
            return 0.0
        printer = getattr(self, "printer", None)
        toolhead = (
            printer.lookup_object("toolhead", None)
            if printer is not None
            else None
        )
        if toolhead is None:
            return v_cmd
        max_vel, max_accel = toolhead.get_max_velocity()
        v_cap = min(v_cmd, float(max_vel))
        if v_cap <= 0.0 or max_accel <= 0.0:
            return 0.0

        alpha = abs(theta_per_segment)
        if alpha <= 1e-9:
            return v_cap
        sin_half = math.cos(0.5 * alpha)
        cos_half = math.sin(0.5 * alpha)
        if 1.0 - sin_half <= 1e-12 or cos_half <= 1e-12:
            return v_cap

        seg_len = 2.0 * radius * cos_half
        r_jd = sin_half / (1.0 - sin_half)
        q_tan = 0.25 * sin_half / cos_half
        scv = float(getattr(toolhead, "square_corner_velocity", 5.0))
        mcr = float(getattr(toolhead, "min_cruise_ratio", 0.5))
        curve_jd = float(getattr(toolhead, "curve_junction_deviation", 0.0))
        curve_accel_ratio = float(
            getattr(toolhead, "curve_accel_ratio", 0.5)
        )
        curve_max_angle_rad = float(
            getattr(toolhead, "curve_max_angle_rad", math.radians(45.0))
        )
        shaped_dev = float(getattr(toolhead, "shaped_corner_deviation", 0.0))
        moments = getattr(toolhead, "_shaper_corner_moments", (None, None))
        mx, my = moments if moments is not None else (None, None)
        kin = (
            toolhead.get_kinematics()
            if hasattr(toolhead, "get_kinematics")
            else None
        )
        dir_accel_fn = getattr(kin, "calc_directional_accel", None)

        def _dir_accel(ux, uy):
            if dir_accel_fn is not None:
                return float(dir_accel_fn(ux, uy))
            return float(max_accel)

        sign = 1.0 if angular_travel >= 0.0 else -1.0
        n_samples = 8 if abs(angular_travel) >= math.pi else 4
        v_cap2 = v_cap * v_cap
        smooth_r = max(0.0, 1.0 - mcr)
        sample_vs = []
        for k in range(n_samples):
            th = start_angle + angular_travel * ((k + 0.5) / float(n_samples))
            c_th = math.cos(th)
            s_th = math.sin(th)
            tx = -sign * s_th
            ty = sign * c_th
            nx = -c_th
            ny = -s_th
            a_tan = _dir_accel(tx, ty)
            a_nrm = min(_dir_accel(nx, ny), a_tan)
            if a_tan <= 0.0:
                continue
            jd = scv * scv * (math.sqrt(2.0) - 1.0) / a_tan
            cent_v2 = 2.0 * seg_len * a_tan * q_tan
            geom_v2 = min(r_jd * jd * a_tan, cent_v2)

            curve_cent_cap = None
            if curve_jd > 0.0 and alpha < curve_max_angle_rad and a_nrm > 0.0:
                a_curve = a_nrm * curve_accel_ratio
                curve_cent_cap = 2.0 * seg_len * a_curve * q_tan
                cv2 = min(r_jd * curve_jd * a_curve, curve_cent_cap)
                if cv2 > geom_v2:
                    u = 1.0 - alpha / curve_max_angle_rad
                    geom_v2 = geom_v2 + (u * u * (3.0 - 2.0 * u)) * (
                        cv2 - geom_v2
                    )

            if shaped_dev > 0.0 and mx is not None and my is not None:
                du_mag = 2.0 * cos_half
                dux = du_mag * nx
                duy = du_mag * ny
                bvx = mx.h1 * dux
                bvy = my.h1 * duy
                bax = a_tan * (mx.h2_neg - mx.h2_pos) * tx
                bay = a_tan * (my.h2_neg - my.h2_pos) * ty
                qa = bvx * bvx + bvy * bvy
                v_sh = v_cap
                if qa > 1e-18:
                    qb = bvx * bax + bvy * bay
                    qc = (bax * bax + bay * bay) - shaped_dev * shaped_dev
                    if qc >= 0.0:
                        v_sh = 0.0
                    else:
                        disc = max(0.0, qb * qb - qa * qc)
                        v_sh = max(0.0, (-qb + math.sqrt(disc)) / qa)
                mu2_e = math.hypot(mx.mu2 * nx, my.mu2 * ny)
                if mu2_e > 1e-18:
                    r_eff = 0.5 * seg_len / (cos_half / sin_half)
                    v_sh = min(v_sh, math.sqrt(2.0 * r_eff * shaped_dev / mu2_e))
                sc_v2 = min(v_sh * v_sh, cent_v2)
                if curve_cent_cap is not None:
                    sc_v2 = min(sc_v2, curve_cent_cap)
                geom_v2 = sc_v2

            v_j2 = min(v_cap2, max(0.0, geom_v2))
            v_mid2 = min(v_cap2, v_j2 + seg_len * a_tan * smooth_r)
            sample_vs.append(0.5 * (math.sqrt(v_j2) + math.sqrt(v_mid2)))

        if not sample_vs:
            return v_cap
        v_mean = sum(sample_vs) / float(len(sample_vs))
        if shaped_dev > 0.0:
            # Lookahead with MCR cannot accelerate back up between anisotropic
            # shaped_corner bottlenecks on small circles; bias toward min.
            return math.sqrt(min(sample_vs) * v_mean)
        return v_mean

    def _compute_shaper_pre_expansion(
        self,
        radius,
        start_angle,
        angular_travel,
        segments,
        theta_per_segment,
        asF,
        alpha_axis,
        beta_axis,
        gcodestatus,
    ):
        """Return (expand_x, expand_y) in mm for XY-plane post-shaper arc
        pre-expansion, or (0.0, 0.0) when disabled or inapplicable."""
        if (
            not self.shaper_pre_expand
            or self.shaper_pre_expand_gain <= 0.0
            or self.shaper_pre_expand_max_mm <= 0.0
            or self.shaper_pre_expand_max_ratio <= 0.0
            or alpha_axis != X_AXIS
            or beta_axis != Y_AXIS
            or radius <= 0.0
            or segments < 3
        ):
            return 0.0, 0.0
        printer = getattr(self, "printer", None)
        if printer is None:
            return 0.0, 0.0
        input_shaper = printer.lookup_object("input_shaper", None)
        if input_shaper is None:
            return 0.0, 0.0
        get_coeffs = getattr(
            input_shaper, "get_radial_shrinkage_coeffs", None
        )
        if get_coeffs is None:
            return 0.0, 0.0
        kx, ky = get_coeffs(include_belt=self.shaper_pre_expand_include_belt)
        if kx <= 0.0 and ky <= 0.0:
            return 0.0, 0.0

        status = gcodestatus
        if status is None:
            gcode_move = getattr(self, "gcode_move", None)
            status = (
                gcode_move.get_status() if gcode_move is not None else {}
            )
        speed_factor = float(status.get("speed_factor", 1.0))
        if asF is not None:
            v_cmd = float(asF) * (speed_factor / 60.0)
        else:
            v_cmd = float(status.get("speed", 0.0)) * (speed_factor / 60.0)
        if v_cmd <= 0.0:
            return 0.0, 0.0

        v_eff = self._estimate_arc_speed(
            radius, start_angle, angular_travel, theta_per_segment, v_cmd
        )
        if v_eff <= 0.0:
            return 0.0, 0.0

        v2_over_r = (v_eff * v_eff) / radius
        cap = min(
            self.shaper_pre_expand_max_mm,
            self.shaper_pre_expand_max_ratio * radius,
        )
        gain = self.shaper_pre_expand_gain
        ex = min(cap, max(0.0, gain * kx * v2_over_r))
        ey = min(cap, max(0.0, gain * ky * v2_over_r))
        return ex, ey

    # function planArc() originates from marlin plan_arc()
    # https://github.com/MarlinFirmware/Marlin
    #
    # The arc is approximated by generating many small linear segments.
    # The length of each segment is configured in MM_PER_ARC_SEGMENT
    # Arcs smaller then this value, will be a Line only
    #
    # alpha and beta axes are the current plane, helical axis is linear travel
    def planArc(
        self,
        currentPos,
        targetPos,
        offset,
        clockwise,
        gcmd,
        absolut_extrude,
        alpha_axis,
        beta_axis,
        helical_axis,
        gcodestatus=None,
    ):
        # todo: sometimes produces full circles

        # Radius vector from center to current location
        r_P = -offset[0]
        r_Q = -offset[1]

        # Determine angular travel
        center_P = currentPos[alpha_axis] - r_P
        center_Q = currentPos[beta_axis] - r_Q
        rt_Alpha = targetPos[alpha_axis] - center_P
        rt_Beta = targetPos[beta_axis] - center_Q
        angular_travel = math.atan2(
            r_P * rt_Beta - r_Q * rt_Alpha, r_P * rt_Alpha + r_Q * rt_Beta
        )
        if angular_travel < 0.0:
            angular_travel += 2.0 * math.pi
        if clockwise:
            angular_travel -= 2.0 * math.pi

        if (
            angular_travel == 0.0
            and currentPos[alpha_axis] == targetPos[alpha_axis]
            and currentPos[beta_axis] == targetPos[beta_axis]
        ):
            # Make a circle if the angular rotation is 0 and the
            # target is current position
            angular_travel = 2.0 * math.pi

        # Determine number of segments
        linear_travel = targetPos[helical_axis] - currentPos[helical_axis]
        radius = math.hypot(r_P, r_Q)
        flat_mm = radius * angular_travel
        if linear_travel:
            mm_of_travel = math.hypot(flat_mm, linear_travel)
        else:
            mm_of_travel = math.fabs(flat_mm)
        if self.arc_tolerance > 0.0 and radius > self.arc_tolerance:
            tol = self.arc_tolerance
            chord_len = 2.0 * math.sqrt(2.0 * radius * tol - tol * tol)
            eff_seg = max(
                self.min_segment_length,
                min(self.mm_per_arc_segment, chord_len),
            )
            segments = max(1.0, math.ceil(mm_of_travel / eff_seg))
        else:
            segments = max(
                1.0, math.floor(mm_of_travel / self.mm_per_arc_segment)
            )

        # Generate coordinates
        theta_per_segment = angular_travel / segments
        linear_per_segment = linear_travel / segments

        asE = gcmd.get_float("E", None)
        asF = gcmd.get_float("F", None)

        expand_p, expand_q = self._compute_shaper_pre_expansion(
            radius,
            math.atan2(r_Q, r_P),
            angular_travel,
            segments,
            theta_per_segment,
            asF,
            alpha_axis,
            beta_axis,
            gcodestatus,
        )
        do_expand = expand_p > 0.0 or expand_q > 0.0
        inv_radius = (1.0 / radius) if (do_expand and radius > 0.0) else 0.0
        ramp_frac = self.shaper_pre_expand_ramp_fraction

        e_per_move = e_base = 0.0
        if asE is not None:
            if absolut_extrude:
                e_base = currentPos[3]
            e_per_move = (asE - e_base) / segments

        n_seg = int(segments)
        for i in range(1, n_seg + 1):
            dist_Helical = i * linear_per_segment
            c_theta = i * theta_per_segment
            cos_Ti = math.cos(c_theta)
            sin_Ti = math.sin(c_theta)
            r_P = -offset[0] * cos_Ti + offset[1] * sin_Ti
            r_Q = -offset[0] * sin_Ti - offset[1] * cos_Ti

            if do_expand and i < n_seg:
                if ramp_frac > 0.0:
                    frac = i / float(n_seg)
                    s = min(1.0, frac / ramp_frac, (1.0 - frac) / ramp_frac)
                    blend = 0.5 * (1.0 - math.cos(math.pi * s))
                else:
                    blend = 1.0
                r_P *= 1.0 + expand_p * blend * inv_radius
                r_Q *= 1.0 + expand_q * blend * inv_radius

            c = [None, None, None]
            c[alpha_axis] = center_P + r_P
            c[beta_axis] = center_Q + r_Q
            c[helical_axis] = currentPos[helical_axis] + dist_Helical

            if i == n_seg:
                c = targetPos
            # Convert coords into G1 commands
            g1_params = {"X": c[0], "Y": c[1], "Z": c[2]}
            if e_per_move:
                g1_params["E"] = e_base + e_per_move
                if absolut_extrude:
                    e_base += e_per_move
            if asF is not None:
                g1_params["F"] = asF
            g1_gcmd = self.gcode.create_gcode_command("G1", "G1", g1_params)
            self.gcode_move.cmd_G1(g1_gcmd)


def load_config(config):
    return ArcSupport(config)
