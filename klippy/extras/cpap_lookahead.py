# Standalone CPAP fan lookahead pre-ramp extra for Kalico / Klipper
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[cpap_lookahead]``: pre-schedule part-cooling fan updates ahead of motion.

High-pressure CPAP blowers take ~150-250 ms to spin up from idle to bridge or
overhang pressure. In Kalico, ``M106``/``M107`` register a lookahead callback
that executes with a ``print_time`` ~250-500 ms ahead of the live MCU clock.
This standalone host extra intercepts primary-fan (``P0`` / omitted) ``M106``
and ``M107`` commands and schedules ``fan.set_speed(value, t_sched)`` early by
``spinup_lead_time`` (when ramping up) or ``spindown_lead_time`` (when ramping
down), clamped safely above the live MCU clock and monotonically spaced above
the previous PWM write so it can never cause ``Timer too close``.

Config example (1-line revert: set ``enabled: False`` or remove the section)::

    [cpap_lookahead]
    fan: fan
    spinup_lead_time: 0.200
    spindown_lead_time: 0.050
    min_mcu_margin: 0.025
    min_step_time: 0.015
    enabled: True
"""

import logging


class CpapLookahead:
    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")

        self.fan_name = config.get("fan", "fan")
        self.spinup_lead_time = config.getfloat(
            "spinup_lead_time", 0.200, minval=0.0, maxval=0.500
        )
        self.spindown_lead_time = config.getfloat(
            "spindown_lead_time", 0.050, minval=0.0, maxval=0.500
        )
        self.min_mcu_margin = config.getfloat(
            "min_mcu_margin", 0.025, minval=0.005, maxval=0.100
        )
        self.min_step_time = config.getfloat(
            "min_step_time", 0.015, minval=0.005, maxval=0.100
        )
        self.enabled = config.getboolean("enabled", True)

        self.toolhead = None
        self.fan_obj = None
        self.fan = None
        self.mcu = None

        self._prev_m106 = None
        self._prev_m107 = None
        self._last_sched_time = 0.0
        self._last_speed = 0.0

        # Telemetry for QUERY_CPAP_LOOKAHEAD and get_status()
        self._updates_total = 0
        self._updates_clamped = 0
        self._last_requested_lead_ms = 0.0
        self._last_achieved_lead_ms = 0.0

        self.printer.register_event_handler(
            "klippy:connect", self._handle_connect
        )
        self.gcode.register_command(
            "SET_CPAP_LOOKAHEAD",
            self.cmd_SET_CPAP_LOOKAHEAD,
            desc=self.cmd_SET_CPAP_LOOKAHEAD_help,
        )
        self.gcode.register_command(
            "QUERY_CPAP_LOOKAHEAD",
            self.cmd_QUERY_CPAP_LOOKAHEAD,
            desc=self.cmd_QUERY_CPAP_LOOKAHEAD_help,
        )

    def _handle_connect(self):
        self.toolhead = self.printer.lookup_object("toolhead")
        self.fan_obj = self.printer.lookup_object(self.fan_name)
        # PrinterFan wraps the inner Fan helper at .fan
        self.fan = getattr(self.fan_obj, "fan", self.fan_obj)
        if hasattr(self.fan, "get_mcu"):
            self.mcu = self.fan.get_mcu()
        else:
            self.mcu = self.fan.mcu_fan.get_mcu()

        # Wrap existing M106 / M107 handlers cleanly (preserving stock fallback)
        self._prev_m106 = self.gcode.register_command("M106", None)
        self.gcode.register_command("M106", self.cmd_M106)
        self._prev_m107 = self.gcode.register_command("M107", None)
        self.gcode.register_command("M107", self.cmd_M107)
        logging.info(
            "cpap_lookahead: attached to '%s' (spinup=%.0fms, spindown=%.0fms)",
            self.fan_name,
            self.spinup_lead_time * 1000.0,
            self.spindown_lead_time * 1000.0,
        )

    def _earliest_schedule_time(self):
        now_pt = self.mcu.estimated_print_time(self.reactor.monotonic())
        candidates = [now_pt + self.min_mcu_margin]
        if self._last_sched_time > 0.0:
            candidates.append(self._last_sched_time + self.min_step_time)
        fan_last = getattr(self.fan, "last_fan_time", 0.0)
        if fan_last > 0.0:
            candidates.append(fan_last + self.min_step_time)
        gcrq = getattr(self.fan, "gcrq", None)
        gcrq_next = getattr(gcrq, "next_min_flush_time", 0.0)
        if gcrq_next > 0.0:
            candidates.append(gcrq_next)
        return max(candidates)

    def _schedule_fan_speed(self, value):
        value = max(0.0, min(1.0, float(value)))

        def _lookahead_cb(print_time):
            earliest = self._earliest_schedule_time()
            lead = (
                self.spinup_lead_time
                if value > self._last_speed
                else self.spindown_lead_time
            )
            desired = print_time - lead
            t_sched = max(earliest, desired)

            self._updates_total += 1
            if t_sched > desired + 1e-6:
                self._updates_clamped += 1
            self._last_requested_lead_ms = lead * 1000.0
            self._last_achieved_lead_ms = max(
                0.0, (print_time - t_sched) * 1000.0
            )

            self._last_sched_time = t_sched
            self._last_speed = value
            # Kalico Fan.set_speed signature: set_speed(value, print_time=None)
            self.fan.set_speed(value, t_sched)

        self.toolhead.register_lookahead_callback(_lookahead_cb)

    def cmd_M106(self, gcmd):
        # Only intercept primary fan (P0 or omitted); pass other P-indices through
        if (not self.enabled) or (gcmd.get_int("P", 0) != 0):
            if self._prev_m106 is not None:
                self._prev_m106(gcmd)
            return
        value = gcmd.get_float("S", 255.0, minval=0.0) / 255.0
        self._schedule_fan_speed(value)

    def cmd_M107(self, gcmd):
        if (not self.enabled) or (gcmd.get_int("P", 0) != 0):
            if self._prev_m107 is not None:
                self._prev_m107(gcmd)
            return
        self._schedule_fan_speed(0.0)

    cmd_SET_CPAP_LOOKAHEAD_help = (
        "Enable/disable or tune CPAP fan lookahead lead times"
    )

    def cmd_SET_CPAP_LOOKAHEAD(self, gcmd):
        if gcmd.get_int("ENABLE", None) is not None:
            self.enabled = bool(gcmd.get_int("ENABLE"))
        if gcmd.get_float("SPINUP_LEAD", None) is not None:
            self.spinup_lead_time = gcmd.get_float(
                "SPINUP_LEAD", minval=0.0, maxval=0.500
            )
        if gcmd.get_float("SPINDOWN_LEAD", None) is not None:
            self.spindown_lead_time = gcmd.get_float(
                "SPINDOWN_LEAD", minval=0.0, maxval=0.500
            )
        if gcmd.get_float("MIN_MCU_MARGIN", None) is not None:
            self.min_mcu_margin = gcmd.get_float(
                "MIN_MCU_MARGIN", minval=0.005, maxval=0.100
            )
        if gcmd.get_float("MIN_STEP_TIME", None) is not None:
            self.min_step_time = gcmd.get_float(
                "MIN_STEP_TIME", minval=0.005, maxval=0.100
            )
        gcmd.respond_info(
            "cpap_lookahead: enabled=%s spinup=%.0fms spindown=%.0fms"
            % (
                self.enabled,
                self.spinup_lead_time * 1000.0,
                self.spindown_lead_time * 1000.0,
            )
        )

    cmd_QUERY_CPAP_LOOKAHEAD_help = (
        "Report CPAP lookahead status and achieved lead-time telemetry"
    )

    def cmd_QUERY_CPAP_LOOKAHEAD(self, gcmd):
        gcmd.respond_info(
            "cpap_lookahead: enabled=%s updates=%d clamped=%d "
            "last_req=%.1fms last_achieved=%.1fms"
            % (
                self.enabled,
                self._updates_total,
                self._updates_clamped,
                self._last_requested_lead_ms,
                self._last_achieved_lead_ms,
            )
        )

    def get_status(self, eventtime=None):
        return {
            "enabled": self.enabled,
            "spinup_lead_time": self.spinup_lead_time,
            "spindown_lead_time": self.spindown_lead_time,
            "min_mcu_margin": self.min_mcu_margin,
            "min_step_time": self.min_step_time,
            "updates_total": self._updates_total,
            "updates_clamped": self._updates_clamped,
            "last_requested_lead_ms": round(self._last_requested_lead_ms, 1),
            "last_achieved_lead_ms": round(self._last_achieved_lead_ms, 1),
        }


def load_config(config):
    return CpapLookahead(config)
