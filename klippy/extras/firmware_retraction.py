# Support for Marlin/Smoothie/Reprap style firmware retraction via G10/G11
# Zhop functionality includes:
#   - Standard linear zhop (vertical move up, travel, vertical move down)
#   - Sloped ramp zhop (lifts along the start of travel, optionally blended with retract)
#   - Helical spiral zhop (bed-bounds-safe tangent helix overlapped with retract/unretract)
#
# Copyright (C) 2023  Florian-Patrice Nagel <flopana77@gmail.com>
# Copyright (C) 2019  Len Trigg <lenbok@gmail.com>
#
# This file may be distributed under the terms of the GNU GPLv3 license.

import math

# Constants
ZHOP_MOVE_SPEED_FRACTION = 0.8
MAX_Z_MARGIN = 0.1
ZHOP_TYPES = ("linear", "ramp", "spiral")
MIN_SPIRAL_RADIUS_MM = 0.05


def _blended_move_speed(d_xy, xy_speed, dz, z_speed, de, e_speed):
    """Cap 3D/4D move speed so XY, Z, and E rates stay within configured limits."""
    d_xyz = math.sqrt(d_xy * d_xy + dz * dz)
    if d_xyz <= 1e-9:
        return e_speed if abs(de) > 1e-9 else xy_speed
    speed = xy_speed
    if abs(dz) > 1e-9 and z_speed > 0.0:
        speed = min(speed, z_speed * d_xyz / abs(dz))
    if abs(de) > 1e-9 and e_speed > 0.0:
        speed = min(speed, e_speed * d_xyz / abs(de))
    return speed


class FirmwareRetraction:
    # Class init
    def __init__(self, config):
        self.config_ref = config
        self.printer = config.get_printer()

        # Get retraction params from config, used also in RESET_RETRACTION
        # and initiate params
        self._get_config_params()

        # Initialize variables
        self.is_retracted = False  # Retract state flag
        self.do_zhop = False  # zhop state flag
        self.current_z_hop_height = 0.0
        self.pending_z_hop_height = 0.0
        self.pending_retract_e = 0.0
        self.pending_retract_speed = self.retract_speed
        self.pending_unretract_e = 0.0
        self.pending_unretract_speed = self.unretract_speed
        self._pending_z_speed = 10.0
        self.current_unretract_length = self.unretract_length
        self.current_unretract_speed = self.unretract_speed
        self.last_position = [0.0, 0.0, 0.0, 0.0]
        self.axis_minimum = [0.0, 0.0, 0.0]
        self.axis_maximum = [300.0, 300.0, 300.0]
        self.next_transform = None

        # Get maximum printer z move velocity for zhop moves
        printer_config = config.getsection("printer")
        self.max_xy_vel = printer_config.getfloat("max_velocity")
        self.max_z_vel = printer_config.getfloat(
            "max_z_velocity", self.max_xy_vel
        )

        self.printer.register_event_handler("klippy:ready", self._handle_ready)

        # Register new G-code commands for setting/retrieving retraction
        # parameters as well as clearing retraction state
        self.gcode = self.printer.lookup_object("gcode")
        self.gcode.register_command(
            "SET_RETRACTION",
            self.cmd_SET_RETRACTION,
            desc=self.cmd_SET_RETRACTION_help,
        )
        self.gcode.register_command(
            "GET_RETRACTION",
            self.cmd_GET_RETRACTION,
            desc=self.cmd_GET_RETRACTION_help,
        )
        self.gcode.register_command(
            "CLEAR_RETRACTION",
            self.cmd_CLEAR_RETRACTION,
            desc=self.cmd_CLEAR_RETRACTION_help,
        )
        self.gcode.register_command(
            "RESET_RETRACTION",
            self.cmd_RESET_RETRACTION,
            desc=self.cmd_RESET_RETRACTION_help,
        )

        # Register new G-code commands for firmware retraction/unretraction
        self.gcode.register_command("G10", self.cmd_G10)
        self.gcode.register_command("G11", self.cmd_G11)

    # Helper method to get retraction parameters from config
    def _get_config_params(self):
        self.retract_length = self.config_ref.getfloat(
            "retract_length", 0.0, minval=0.0
        )
        self.retract_speed = self.config_ref.getfloat(
            "retract_speed", 20.0, minval=1
        )
        self.unretract_extra_length = self.config_ref.getfloat(
            "unretract_extra_length", 0.0, minval=0.0
        )
        self.unretract_speed = self.config_ref.getfloat(
            "unretract_speed", 10.0, minval=1
        )
        self.z_hop_height = self.config_ref.getfloat(
            "z_hop_height", 0.0, minval=0.0
        )
        self.clear_zhop = self.config_ref.getboolean(
            "clear_zhop_on_z_moves", False
        )
        self.retract_blend_dist = self.config_ref.getfloat(
            "retract_blend_dist", 0.0, minval=0.0
        )
        self.unretract_blend_dist = self.config_ref.getfloat(
            "unretract_blend_dist", 0.0, minval=0.0
        )
        self.z_hop_type = self.config_ref.getchoice(
            "z_hop_type", {t: t for t in ZHOP_TYPES}, "linear"
        )
        self.z_hop_ramp_slope = self.config_ref.getfloat(
            "z_hop_ramp_slope", 0.25, above=0.0, maxval=10.0
        )
        self.z_hop_spiral_radius = self.config_ref.getfloat(
            "z_hop_spiral_radius", 0.4, minval=0.0
        )
        self.z_hop_spiral_angle = self.config_ref.getfloat(
            "z_hop_spiral_angle", 360.0, above=0.0, maxval=360.0
        )
        self.z_hop_spiral_segments = self.config_ref.getint(
            "z_hop_spiral_segments", 8, minval=4, maxval=32
        )
        self.unretract_length = (
            self.retract_length + self.unretract_extra_length
        )

    # Helper method to register commands and instantiate required objects
    def _handle_ready(self):
        self.gcode_move = self.printer.lookup_object("gcode_move")
        self.exclude_objects = self.printer.lookup_object(
            "exclude_object", None
        )

        # Register move transformation while printer ready
        # important to track Z change request
        self.next_transform = self.gcode_move.set_move_transform(
            self, force=True
        )

        # Get bed bounds & maximum_z
        toolhead = self.printer.lookup_object("toolhead")
        kin = toolhead.get_kinematics()
        kin_status = kin.get_status(None)
        self.axis_minimum = list(kin_status.get("axis_minimum", [0.0, 0.0, 0.0]))
        self.axis_maximum = list(
            kin_status.get("axis_maximum", [300.0, 300.0, 300.0])
        )
        self.maximum_z = self.axis_maximum[2]

        # Register Events to clear retraction when a new print is started, an
        # ongoing print is canceled or a print is finished
        # GCode streaming mode (most commonly done via OctoPrint)
        self.printer.register_event_handler(
            "homing:homing_move_begin", self._execute_clear_z_hop
        )
        self.printer.register_event_handler(
            "stepper_enable:motor_off", self._execute_clear_z_hop
        )

    # Helper method to return the current retraction parameters
    def get_status(self, eventtime):
        return {
            "retract_length": self.retract_length,
            "retract_speed": self.retract_speed,
            "unretract_extra_length": self.unretract_extra_length,
            "unretract_speed": self.unretract_speed,
            "z_hop_height": self.z_hop_height,
            "unretract_length": self.unretract_length,
            "retract_state": self.is_retracted,
            "zhop_state": self.do_zhop,
            "retract_blend_dist": self.retract_blend_dist,
            "unretract_blend_dist": self.unretract_blend_dist,
            "z_hop_type": self.z_hop_type,
            "z_hop_ramp_slope": self.z_hop_ramp_slope,
            "z_hop_spiral_radius": self.z_hop_spiral_radius,
            "z_hop_spiral_angle": self.z_hop_spiral_angle,
            "z_hop_spiral_segments": self.z_hop_spiral_segments,
            "pending_retract_e": self.pending_retract_e,
            "pending_unretract_e": self.pending_unretract_e,
            "pending_z_hop_height": self.pending_z_hop_height,
        }

    # Command to set the firmware retraction parameters
    cmd_SET_RETRACTION_help = "Set firmware retraction parameters"

    def cmd_SET_RETRACTION(self, gcmd):
        self.retract_length = gcmd.get_float(
            "RETRACT_LENGTH", self.retract_length, minval=0.0
        )
        self.retract_speed = gcmd.get_float(
            "RETRACT_SPEED", self.retract_speed, minval=1.0
        )
        self.unretract_extra_length = gcmd.get_float(
            "UNRETRACT_EXTRA_LENGTH",
            self.unretract_extra_length,
            minval=-1.0,
        )
        self.unretract_speed = gcmd.get_float(
            "UNRETRACT_SPEED", self.unretract_speed, minval=1.0
        )
        self.z_hop_height = gcmd.get_float(
            "Z_HOP_HEIGHT", self.z_hop_height, minval=0.0
        )  # z_hop_height with 0mm min. to prevent nozzle crash
        self.retract_blend_dist = gcmd.get_float(
            "RETRACT_BLEND_DIST", self.retract_blend_dist, minval=0.0
        )
        self.unretract_blend_dist = gcmd.get_float(
            "UNRETRACT_BLEND_DIST", self.unretract_blend_dist, minval=0.0
        )
        z_hop_type = gcmd.get("Z_HOP_TYPE", None)
        if z_hop_type is not None:
            z_hop_type_norm = z_hop_type.strip().lower()
            if z_hop_type_norm not in ZHOP_TYPES:
                raise gcmd.error(
                    "Invalid Z_HOP_TYPE '%s' (expected one of: %s)"
                    % (z_hop_type, ", ".join(ZHOP_TYPES))
                )
            self.z_hop_type = z_hop_type_norm
        self.z_hop_ramp_slope = gcmd.get_float(
            "Z_HOP_RAMP_SLOPE", self.z_hop_ramp_slope, above=0.0, maxval=10.0
        )
        self.z_hop_spiral_radius = gcmd.get_float(
            "Z_HOP_SPIRAL_RADIUS", self.z_hop_spiral_radius, minval=0.0
        )
        self.z_hop_spiral_angle = gcmd.get_float(
            "Z_HOP_SPIRAL_ANGLE",
            self.z_hop_spiral_angle,
            above=0.0,
            maxval=360.0,
        )
        self.z_hop_spiral_segments = gcmd.get_int(
            "Z_HOP_SPIRAL_SEGMENTS",
            self.z_hop_spiral_segments,
            minval=4,
            maxval=32,
        )
        self.unretract_length = (
            self.retract_length + self.unretract_extra_length
        )

    # Command to report the current firmware retraction parameters
    cmd_GET_RETRACTION_help = "Report firmware retraction parameters and states"

    def cmd_GET_RETRACTION(self, gcmd):
        msg = (
            "RETRACT_LENGTH=%.5f RETRACT_SPEED=%.5f "
            "UNRETRACT_EXTRA_LENGTH=%.5f UNRETRACT_SPEED=%.5f "
            " Z_HOP_HEIGHT=%.5f "
            " RETRACT_STATE=%s "
            " ZHOP_STATE=%s"
            % (
                self.retract_length,
                self.retract_speed,
                self.unretract_extra_length,
                self.unretract_speed,
                self.z_hop_height,
                self.is_retracted,
                self.do_zhop,
            )
        )
        if (
            self.retract_blend_dist > 0.0
            or self.unretract_blend_dist > 0.0
            or self.z_hop_type != "linear"
        ):
            msg += (
                " Z_HOP_TYPE=%s RETRACT_BLEND_DIST=%.4f"
                " UNRETRACT_BLEND_DIST=%.4f Z_HOP_RAMP_SLOPE=%.4f"
                " Z_HOP_SPIRAL_RADIUS=%.4f Z_HOP_SPIRAL_ANGLE=%.1f"
                % (
                    self.z_hop_type,
                    self.retract_blend_dist,
                    self.unretract_blend_dist,
                    self.z_hop_ramp_slope,
                    self.z_hop_spiral_radius,
                    self.z_hop_spiral_angle,
                )
            )
        gcmd.respond_info(msg)

    # Command to clear FW retraction (add to CANCEL macros at the beginning)
    cmd_CLEAR_RETRACTION_help = (
        "Clear retraction state without retract move if enabled"
    )

    def cmd_CLEAR_RETRACTION(self, gcmd):
        self._execute_clear_z_hop()
        self.is_retracted = False  # Reset retract flag to enable G10 command
        gcmd.respond_info(
            "Retraction was cleared. zhop is undone on next move."
        )

    # Command to reset retraction parameters
    cmd_RESET_RETRACTION_help = "Reset retraction parameters to default values"

    def cmd_RESET_RETRACTION(self, gcmd):
        self._get_config_params()  # Reset retraction parameters to config values

    # Helper to clear z_hop and pending blend offsets
    def _execute_clear_z_hop(self, *args):
        self.do_zhop = False
        self.current_z_hop_height = 0.0  # prevent nozzle crash if G11 occurs
        self.pending_z_hop_height = 0.0
        self.pending_retract_e = 0.0
        self.pending_unretract_e = 0.0

    def _safe_spiral_params(self, pos):
        """Return (radius, dir_x, dir_y) for a bed-bounds-safe tangent helix."""
        radius = self.z_hop_spiral_radius
        if radius < MIN_SPIRAL_RADIUS_MM:
            return 0.0, 1.0, 0.0
        xmin, ymin = self.axis_minimum[0], self.axis_minimum[1]
        xmax, ymax = self.axis_maximum[0], self.axis_maximum[1]
        cx = 0.5 * (xmin + xmax)
        cy = 0.5 * (ymin + ymax)
        vx = cx - pos[0]
        vy = cy - pos[1]
        vlen = math.hypot(vx, vy)
        if vlen > 1e-6:
            dir_x, dir_y = vx / vlen, vy / vlen
        else:
            dir_x, dir_y = 1.0, 0.0
        # Tangent circle centered at (x0 + r*dir_x, y0 + r*dir_y) has
        # bounding box [x0 + r*(dir_x - 1), x0 + r*(dir_x + 1)] in X (and Y).
        r_safe = radius
        if 1.0 - dir_x > 1e-9:
            r_safe = min(r_safe, max(0.0, pos[0] - xmin) / (1.0 - dir_x))
        if 1.0 + dir_x > 1e-9:
            r_safe = min(r_safe, max(0.0, xmax - pos[0]) / (1.0 + dir_x))
        if 1.0 - dir_y > 1e-9:
            r_safe = min(r_safe, max(0.0, pos[1] - ymin) / (1.0 - dir_y))
        if 1.0 + dir_y > 1e-9:
            r_safe = min(r_safe, max(0.0, ymax - pos[1]) / (1.0 + dir_y))
        if r_safe < MIN_SPIRAL_RADIUS_MM:
            return 0.0, dir_x, dir_y
        return r_safe, dir_x, dir_y

    def _set_unretract_blend_flag(self, active):
        toolhead = self.printer.lookup_object("toolhead", None)
        if toolhead is None:
            return
        ext = toolhead.get_extruder()
        setter = getattr(ext, "set_unretract_blend", None)
        if setter is not None:
            setter(active)

    def _emit_spiral_zhop(
        self, start_phys, dz, de, xy_speed, z_speed, e_speed, angle_deg
    ):
        """Emit a tangent helical lift/drop overlapped with optional E motion."""
        unretract = de > 1e-9
        if unretract:
            self._set_unretract_blend_flag(True)
        try:
            r_eff, dir_x, dir_y = self._safe_spiral_params(start_phys)
            if r_eff < MIN_SPIRAL_RADIUS_MM:
                end_phys = [
                    start_phys[0],
                    start_phys[1],
                    start_phys[2] + dz,
                    start_phys[3] + de,
                ]
                spd = _blended_move_speed(0.0, xy_speed, dz, z_speed, de, e_speed)
                self.next_transform.move(end_phys, spd)
                return end_phys

            n_seg = max(4, int(self.z_hop_spiral_segments))
            angle_rad = math.radians(angle_deg)
            sign = 1.0 if dz >= 0.0 else -1.0
            x0, y0, z0, e0 = start_phys
            prev = list(start_phys)
            for k in range(1, n_seg + 1):
                frac = k / float(n_seg)
                theta = sign * angle_rad * frac
                if k == n_seg and abs(angle_deg - 360.0) < 1e-6:
                    xk, yk = x0, y0
                else:
                    one_minus_c = 1.0 - math.cos(theta)
                    s = math.sin(theta)
                    xk = x0 + r_eff * (dir_x * one_minus_c - dir_y * s)
                    yk = y0 + r_eff * (dir_y * one_minus_c + dir_x * s)
                zk = z0 + dz * frac
                ek = e0 + de * frac
                d_xy = math.hypot(xk - prev[0], yk - prev[1])
                seg_dz = zk - prev[2]
                seg_de = ek - prev[3]
                spd = _blended_move_speed(
                    d_xy, xy_speed, seg_dz, z_speed, seg_de, e_speed
                )
                nxt = [xk, yk, zk, ek]
                self.next_transform.move(nxt, spd)
                prev = nxt
            return prev
        finally:
            if unretract:
                self._set_unretract_blend_flag(False)

    def _flush_pending_in_place(self):
        """Execute any deferred retract/unretract/ramp-Z in place before a non-blendable move."""
        if (
            self.pending_retract_e <= 0.0
            and self.pending_unretract_e <= 0.0
            and self.pending_z_hop_height <= 0.0
        ):
            return
        phys = list(self.next_transform.get_position())
        dz = self.pending_z_hop_height
        de = -self.pending_retract_e + self.pending_unretract_e
        e_spd = (
            self.pending_retract_speed
            if de < 0.0
            else self.pending_unretract_speed
        )
        if abs(dz) > 1e-9 or abs(de) > 1e-9:
            target = [phys[0], phys[1], phys[2] + dz, phys[3] + de]
            spd = _blended_move_speed(
                0.0, self.max_xy_vel, dz, self._pending_z_speed, de, e_spd
            )
            if de > 1e-9:
                self._set_unretract_blend_flag(True)
            try:
                self.next_transform.move(target, spd)
            finally:
                if de > 1e-9:
                    self._set_unretract_blend_flag(False)
        self.current_z_hop_height += self.pending_z_hop_height
        self.pending_z_hop_height = 0.0
        self.pending_retract_e = 0.0
        self.pending_unretract_e = 0.0

    # Helper to skip command while in exclude object
    def _test_in_excluded_region(self):
        if self.exclude_objects is not None:
            return self.exclude_objects._test_in_excluded_region()
        else:
            return False

    # Gcode Command G10 to perform firmware retraction
    def cmd_G10(self, gcmd):
        extrude_factor, speed_factor = self._get_factors()

        if (
            not self.is_retracted and not self._test_in_excluded_region()
        ):  # If filament isn't retracted
            # Check if FW retraction enabled
            if self.retract_length == 0.0 and self.z_hop_height == 0.0:
                gcmd.respond_info(
                    "Retraction length and z_hop zero. Firmware retraction "
                    "disabled. G10 Command ignored!"
                )
            else:
                # Flush any residual pending unretract from an immediately preceding G11
                if self.pending_unretract_e > 0.0:
                    self._flush_pending_in_place()
                # Store retract parameters for moves when retracted until next G11
                self.current_unretract_length = self.unretract_length
                self.current_unretract_speed = self.unretract_speed
                self._execute_clear_z_hop()
                # get position (track of bed_mesh, z_thermal_adjust changes)
                position = self.get_position()
                retract_e = self.retract_length * extrude_factor
                retract_spd = self.retract_speed * speed_factor
                zhop_spd = (
                    ZHOP_MOVE_SPEED_FRACTION * self.max_z_vel * speed_factor
                )
                self._pending_z_speed = zhop_spd
                want_zhop = self._limit_zhop(gcmd, position)
                hop_h = self.current_z_hop_height if want_zhop else 0.0

                if self.z_hop_type == "spiral" and want_zhop:
                    # Tangent helical Z-lift overlapped with retraction (zero dwell)
                    start_phys = list(self.next_transform.get_position())
                    de_helix = -retract_e if self.retract_blend_dist == 0.0 else 0.0
                    self._emit_spiral_zhop(
                        start_phys,
                        hop_h,
                        de_helix,
                        self.max_xy_vel * speed_factor,
                        zhop_spd,
                        retract_spd,
                        self.z_hop_spiral_angle,
                    )
                    self.do_zhop = True
                    if self.retract_blend_dist > 0.0 and retract_e > 0.0:
                        self.pending_retract_e = retract_e
                        self.pending_retract_speed = retract_spd
                elif self.z_hop_type == "ramp" and want_zhop:
                    # Defer Z-lift to ramp up along the start of the next travel move
                    self.do_zhop = True
                    self.current_z_hop_height = 0.0
                    self.pending_z_hop_height = hop_h
                    if self.retract_blend_dist > 0.0 and retract_e > 0.0:
                        self.pending_retract_e = retract_e
                        self.pending_retract_speed = retract_spd
                    elif retract_e > 0.0:
                        # Blend retraction over the ramp distance itself
                        self.pending_retract_e = retract_e
                        self.pending_retract_speed = retract_spd
                elif self.retract_blend_dist > 0.0 and retract_e > 0.0:
                    # Linear (or zero) zhop with retract blended into travel
                    if want_zhop:
                        self.do_zhop = True
                        phys = list(self.next_transform.get_position())
                        phys[2] += hop_h
                        self.next_transform.move(phys, zhop_spd)
                    self.pending_retract_e = retract_e
                    self.pending_retract_speed = retract_spd
                else:
                    # Stock linear G10: retract in place, then vertical zhop
                    self.current_z_hop_height = 0.0
                    if retract_e > 0.0:
                        position[3] -= retract_e
                        self.move(position, retract_spd)
                    if want_zhop:
                        self.current_z_hop_height = hop_h
                        self.do_zhop = True
                        self.move(position, zhop_spd)
                # update toolhead position
                self.gcode_move.reset_last_position()
                self.is_retracted = True

    # GCode Command G11 to perform filament unretraction
    def cmd_G11(self, gcmd):
        extrude_factor, speed_factor = self._get_factors()
        if (
            self.is_retracted and not self._test_in_excluded_region()
        ):  # Check if the filament is retracted
            if (
                self.current_unretract_length == 0.0
                and self.current_z_hop_height == 0.0
                and self.pending_z_hop_height == 0.0
            ):  # Check if FW retraction enabled
                gcmd.respond_info(
                    "Retraction length and z_hop zero. Firmware retraction "
                    "disabled. G11 Command ignored!"
                )
            else:
                # Cancel any unexecuted deferred ramp Z-hop (no travel occurred)
                self.pending_z_hop_height = 0.0
                unretract_e = self.current_unretract_length * extrude_factor
                unretract_spd = self.current_unretract_speed * speed_factor
                zhop_spd = (
                    ZHOP_MOVE_SPEED_FRACTION * self.max_z_vel * speed_factor
                )
                # If retract was never executed (no travel before G11), net it out
                if self.pending_retract_e > 0.0:
                    cancelled = min(self.pending_retract_e, max(0.0, unretract_e))
                    self.pending_retract_e -= cancelled
                    unretract_e -= cancelled
                    if self.pending_retract_e > 0.0:
                        self._flush_pending_in_place()

                active_hop = self.current_z_hop_height
                position = self.get_position()

                if self.z_hop_type == "spiral" and active_hop > 0.0:
                    # Reverse 360-deg tangent helix back to exact (x, y, z)
                    start_phys = list(self.next_transform.get_position())
                    de_helix = (
                        unretract_e
                        if (
                            unretract_e > 0.0
                            and self.unretract_blend_dist == 0.0
                        )
                        else 0.0
                    )
                    self._emit_spiral_zhop(
                        start_phys,
                        -active_hop,
                        de_helix,
                        self.max_xy_vel * speed_factor,
                        zhop_spd,
                        unretract_spd,
                        360.0,
                    )
                    self._execute_clear_z_hop()
                    if unretract_e > 0.0 and self.unretract_blend_dist > 0.0:
                        self.pending_unretract_e = unretract_e
                        self.pending_unretract_speed = unretract_spd
                elif (
                    self.z_hop_type == "ramp"
                    and active_hop > 0.0
                    and unretract_e > 0.0
                    and self.unretract_blend_dist == 0.0
                ):
                    # Overlap Z-drop and unretract into one combined Z+E move
                    phys = list(self.next_transform.get_position())
                    target = [
                        phys[0],
                        phys[1],
                        phys[2] - active_hop,
                        phys[3] + unretract_e,
                    ]
                    spd = _blended_move_speed(
                        0.0,
                        self.max_xy_vel * speed_factor,
                        -active_hop,
                        zhop_spd,
                        unretract_e,
                        unretract_spd,
                    )
                    self._set_unretract_blend_flag(True)
                    try:
                        self.next_transform.move(target, spd)
                    finally:
                        self._set_unretract_blend_flag(False)
                    self._execute_clear_z_hop()
                elif unretract_e > 0.0 and self.unretract_blend_dist > 0.0:
                    # Drop Z to layer height first, then blend unretract into extrusion
                    self._execute_clear_z_hop()
                    if active_hop > 0.0:
                        self.move(position, zhop_spd)
                    self.pending_unretract_e = unretract_e
                    self.pending_unretract_speed = unretract_spd
                else:
                    # Stock linear G11: drop Z, then unretract
                    self._execute_clear_z_hop()
                    if active_hop > 0.0 or self.z_hop_type == "linear":
                        self.move(position, zhop_spd)
                    if unretract_e > 0.0:
                        position[3] += unretract_e
                        self.move(position, unretract_spd)
                # update toolhead position
                self.gcode_move.reset_last_position()
            self.is_retracted = False

    # gcode_move transform position helper
    def get_position(self):
        position = self.next_transform.get_position()
        position[2] -= self.current_z_hop_height
        position[3] -= self.pending_retract_e - self.pending_unretract_e
        self.last_position[:] = position
        return position

    # gcode_move transform move helper
    def move(self, newpos, speed):
        # cancel zhop on z moves
        if (
            self.do_zhop
            and self.clear_zhop
            and newpos[2] != self.last_position[2]
        ):
            self.do_zhop = False
            self.current_z_hop_height = 0.0
            self.pending_z_hop_height = 0.0

        dx = newpos[0] - self.last_position[0]
        dy = newpos[1] - self.last_position[1]
        dz_log = newpos[2] - self.last_position[2]
        de_log = newpos[3] - self.last_position[3]
        d_xy = math.hypot(dx, dy)

        # Case 1: Blend deferred retraction and/or ramp Z-hop into travel start
        if self.pending_retract_e > 0.0 or self.pending_z_hop_height > 0.0:
            if d_xy > 1e-6 and de_log <= 1e-9:
                d_z = (
                    min(
                        self.pending_z_hop_height / self.z_hop_ramp_slope, d_xy
                    )
                    if self.pending_z_hop_height > 0.0
                    else 0.0
                )
                if self.pending_retract_e > 0.0:
                    e_target_d = (
                        self.retract_blend_dist
                        if self.retract_blend_dist > 0.0
                        else d_z
                    )
                    d_e = min(e_target_d, d_xy) if e_target_d > 0.0 else d_xy
                else:
                    d_e = 0.0
                raw_bps = sorted(
                    d for d in (d_e, d_z, d_xy) if d > 1e-9
                )
                bps = []
                for bp in raw_bps:
                    if not bps or bp - bps[-1] > 1e-6:
                        bps.append(bp)
                if not bps or abs(bps[-1] - d_xy) > 1e-6:
                    bps.append(d_xy)
                else:
                    bps[-1] = d_xy

                z_start = self.current_z_hop_height
                z_tot = self.pending_z_hop_height
                e_tot = self.pending_retract_e
                prev_z_phys = self.last_position[2] + z_start
                prev_e_phys = self.last_position[3] + e_tot
                prev_s = 0.0
                for s_end in bps:
                    frac = s_end / d_xy
                    x_i = self.last_position[0] + dx * frac
                    y_i = self.last_position[1] + dy * frac
                    z_log_i = self.last_position[2] + dz_log * frac
                    e_log_i = self.last_position[3] + de_log * frac
                    z_frac = min(1.0, s_end / d_z) if d_z > 1e-9 else 1.0
                    e_frac = min(1.0, s_end / d_e) if d_e > 1e-9 else 1.0
                    z_phys_i = z_log_i + z_start + z_tot * z_frac
                    e_phys_i = e_log_i + e_tot * (1.0 - e_frac)
                    seg_dxy = s_end - prev_s
                    seg_dz = z_phys_i - prev_z_phys
                    seg_de = e_phys_i - prev_e_phys
                    seg_spd = _blended_move_speed(
                        seg_dxy,
                        speed,
                        seg_dz,
                        self._pending_z_speed,
                        seg_de,
                        self.pending_retract_speed,
                    )
                    self.next_transform.move(
                        [x_i, y_i, z_phys_i, e_phys_i], seg_spd
                    )
                    prev_s = s_end
                    prev_z_phys = z_phys_i
                    prev_e_phys = e_phys_i
                self.current_z_hop_height = z_start + z_tot
                self.pending_z_hop_height = 0.0
                self.pending_retract_e = 0.0
                self.last_position[:] = newpos
                return
            self._flush_pending_in_place()

        # Case 2: Blend deferred unretraction into the start of the next XY move
        if self.pending_unretract_e > 0.0:
            if d_xy > 1e-6 and de_log >= -1e-9:
                d_u = min(self.unretract_blend_dist, d_xy)
                e_tot = self.pending_unretract_e
                prev_e_phys = self.last_position[3] - e_tot
                frac = d_u / d_xy
                x_u = self.last_position[0] + dx * frac
                y_u = self.last_position[1] + dy * frac
                z_u = self.last_position[2] + dz_log * frac
                e_u = self.last_position[3] + de_log * frac
                seg_dz = z_u - self.last_position[2]
                seg_de = e_u - prev_e_phys
                seg_spd = _blended_move_speed(
                    d_u,
                    speed,
                    seg_dz,
                    ZHOP_MOVE_SPEED_FRACTION * self.max_z_vel,
                    seg_de,
                    self.pending_unretract_speed,
                )
                self._set_unretract_blend_flag(True)
                try:
                    self.next_transform.move(
                        [x_u, y_u, z_u + self.current_z_hop_height, e_u],
                        seg_spd,
                    )
                finally:
                    self._set_unretract_blend_flag(False)
                self.pending_unretract_e = 0.0
                if d_xy - d_u > 1e-6:
                    self.next_transform.move(
                        [
                            newpos[0],
                            newpos[1],
                            newpos[2] + self.current_z_hop_height,
                            newpos[3],
                        ],
                        speed,
                    )
                self.last_position[:] = newpos
                return
            self._flush_pending_in_place()

        adjusted_pos = [
            newpos[0],
            newpos[1],
            newpos[2] + self.current_z_hop_height,
            newpos[3],
        ]
        self.next_transform.move(adjusted_pos, speed)
        self.last_position[:] = newpos

    # Helper to limit z_hop while z_max is reached
    def _limit_zhop(self, gcmd, pos):
        z_margin = self.maximum_z - pos[2] - MAX_Z_MARGIN
        if self.z_hop_height > z_margin:
            self.current_z_hop_height = max(0, z_margin)
            gcmd.respond_info(
                "firmware_retraction : z_hop is limited to %.5f"
                % self.current_z_hop_height
            )
        else:
            self.current_z_hop_height = self.z_hop_height
        return self.current_z_hop_height > 0.0

    # Helper to get extrude_factor & speed_factor
    def _get_factors(self):
        gcodestatus = self.gcode_move.get_status()
        return [gcodestatus["extrude_factor"], gcodestatus["speed_factor"]]


def load_config(config):
    return FirmwareRetraction(config)
