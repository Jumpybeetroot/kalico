# Shadow-mode TMC4671 nozzle-strike crash guard
#
# Phase 5B of the Dual-Ouroboros + Kalico modular build plan:
# standalone pure-Python Kalico extra monitoring |Iq_meas - Iq_FF| residuals
# from existing [tmc4671_sync] telemetry with zero MCU edits and 1-line revert.
#
# Isolation Rule #4 (Shadow Mode Before Closed Loop):
# `action` MUST default to `log` (zero pause/shutdown authority) until
# soak-tested on real hardware and explicitly opted into `pause` or
# `emergency_stop` by the user.
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""``[tmc4671_crash_guard]``: shadow-mode nozzle-strike crash guard.

Monitors per-motor torque current residuals ``|iq_meas_ma - iq_ff_ma|`` from
existing ``[tmc4671_sync]`` telemetry without modifying ``tmc4671_sync.py`` or
writing any TMC4671 registers.

A trip fires only when ``|iq_meas_ma - iq_ff_ma| >= threshold_ma`` is
continuously sustained for at least ``duration_ms`` (rejecting single-tick ADC
noise and brief 80k mm/s^2 acceleration transients), outside of homing +
post-homing grace, outside of motor-disabled/idle states (when configured),
and outside of the post-trip cooldown window.

Config example (1-line revert: comment out the section or set ``enabled: False``)::

    [tmc4671_crash_guard]
    # action: log | pause | emergency_stop (MUST default to log)
    action: log
    threshold_ma: 1200.0
    duration_ms: 25.0
    cooldown_s: 2.0
    homing_grace_s: 0.15
    sample_rate_hz: 200.0
    ignore_when_idle: True
    history_size: 50
    enabled: True
"""

from collections import deque
import logging


DEFAULT_ACTION = "log"
VALID_ACTIONS = ("log", "pause", "emergency_stop")

DEFAULT_THRESHOLD_MA = 1200.0
DEFAULT_DURATION_MS = 25.0
DEFAULT_COOLDOWN_S = 2.0
DEFAULT_HOMING_GRACE_S = 0.15
DEFAULT_SAMPLE_RATE_HZ = 200.0
DEFAULT_HISTORY_SIZE = 50
DEFAULT_CURRENT_SCALE_MA_LSB = 1.272

# Tiny epsilon (1 ns) to guard against IEEE-754 rounding on exact tick boundaries
_TIME_EPS_S = 1e-9


def extract_signed_torque_lsb(raw_tf_reg):
    """Extract signed 16-bit torque (upper halfword) from TMC4671 32-bit reg."""
    val = (int(raw_tf_reg) >> 16) & 0xFFFF
    return val - 0x10000 if (val & 0x8000) else val


def _read_sync_telemetry(sync_name, sync_obj, eventtime=None):
    """Strictly read-only telemetry extraction from a [tmc4671_sync] object.

    Matches ``tmc4671_iq_logger._read_sync_telemetry``: prefers
    ``sync_obj.get_status(eventtime)`` when available and falls back to the
    read-only ``cmd_sync_status`` MCU query without mutating ``tmc4671_sync``.
    """
    scale = float(
        getattr(
            sync_obj,
            "equalizer_current_scale_ma_lsb",
            DEFAULT_CURRENT_SCALE_MA_LSB,
        )
    )
    leader_id = f"{sync_name}:leader"
    follower_id = f"{sync_name}:follower"

    # 1. Prefer get_status() if exposed
    if hasattr(sync_obj, "get_status"):
        st = sync_obj.get_status(eventtime)
        if isinstance(st, dict):
            if (
                "leader_iq_ma" in st
                or "last_leader_iq_ma" in st
                or "follower_iq_ma" in st
                or "last_follower_iq_ma" in st
            ):
                iq_l = float(
                    st.get("leader_iq_ma", st.get("last_leader_iq_ma", 0.0))
                )
                iq_f = float(
                    st.get("follower_iq_ma", st.get("last_follower_iq_ma", 0.0))
                )
                iq_ff = float(
                    st.get("iq_ff_ma", st.get("last_torque_ff_ma", 0.0))
                )
                return [
                    (leader_id, iq_l, iq_ff),
                    (follower_id, iq_f, iq_ff),
                ]
            if "last_leader_value" in st and "last_follower_value" in st:
                tau_l_ma = (
                    extract_signed_torque_lsb(st["last_leader_value"]) * scale
                )
                tau_f_ma = (
                    extract_signed_torque_lsb(st["last_follower_value"]) * scale
                )
                ff_ma = float(st.get("last_torque_ff", 0)) * scale
                return [
                    (leader_id, tau_l_ma, ff_ma),
                    (follower_id, tau_f_ma, ff_ma),
                ]

    # 2. Fall back to read-only cmd_sync_status MCU query (never writes)
    cmd_status = getattr(sync_obj, "cmd_sync_status", None)
    sync_oid = getattr(sync_obj, "sync_oid", None)
    if cmd_status is not None and sync_oid is not None:
        params = cmd_status.send([sync_oid])
        if isinstance(params, dict):
            tau_l_ma = (
                extract_signed_torque_lsb(params.get("last_leader_value", 0))
                * scale
            )
            tau_f_ma = (
                extract_signed_torque_lsb(params.get("last_follower_value", 0))
                * scale
            )
            ff_ma = float(params.get("last_torque_ff", 0)) * scale
            return [
                (leader_id, tau_l_ma, ff_ma),
                (follower_id, tau_f_ma, ff_ma),
            ]

    return []


def _validate_action(action_raw, error_cls=ValueError):
    action = str(action_raw).strip().lower()
    if action not in VALID_ACTIONS:
        raise error_cls(
            "tmc4671_crash_guard: invalid action '%s' (expected one of: %s)"
            % (action_raw, ", ".join(VALID_ACTIONS))
        )
    return action


class Tmc4671CrashGuard:
    """Shadow-mode-first nozzle-strike crash guard for TMC4671 AWD drives."""

    def __init__(self, config):
        self.printer = config.get_printer()
        self.reactor = self.printer.get_reactor()
        self.gcode = self.printer.lookup_object("gcode")

        config_error = getattr(config, "error", ValueError)
        self.action = _validate_action(
            config.get("action", DEFAULT_ACTION), error_cls=config_error
        )

        raw_sync = config.get("sync_objects", "")
        self.sync_object_names = [
            s.strip() for s in str(raw_sync).split(",") if s.strip()
        ]
        self.threshold_ma = config.getfloat(
            "threshold_ma", DEFAULT_THRESHOLD_MA, above=0.0
        )
        self.duration_ms = config.getfloat(
            "duration_ms", DEFAULT_DURATION_MS, minval=0.0
        )
        self.cooldown_s = config.getfloat(
            "cooldown_s", DEFAULT_COOLDOWN_S, minval=0.0
        )
        self.homing_grace_s = config.getfloat(
            "homing_grace_s", DEFAULT_HOMING_GRACE_S, minval=0.0
        )
        self.sample_rate_hz = config.getfloat(
            "sample_rate_hz", DEFAULT_SAMPLE_RATE_HZ, minval=10.0, maxval=1000.0
        )
        self.ignore_when_idle = config.getboolean("ignore_when_idle", True)
        self.history_size = config.getint(
            "history_size", DEFAULT_HISTORY_SIZE, minval=1, maxval=1000
        )
        self.enabled = config.getboolean("enabled", True)

        self.toolhead = None
        self._stepper_enable = None
        self._idle_timeout = None
        self._pause_resume = None
        self._sync_objs = []  # list of (short_name, obj)

        self._active = False
        self._timer = None

        # Suppression state
        self._homing_active = False
        self._homing_end_time = None

        # Per-motor sustained-over-threshold trackers:
        # motor_id -> {"start_t": float, "peak_ma": float, "samples": int}
        self._over_state = {}

        # Trip telemetry
        self._tripped = False
        self._trip_count = 0
        self._peak_residual_ma = 0.0
        self._last_trip = None
        self._last_trip_time = None
        self._trip_history = deque(maxlen=self.history_size)

        # Lifecycle & homing event handlers
        self.printer.register_event_handler(
            "klippy:connect", self._handle_connect
        )
        self.printer.register_event_handler(
            "klippy:disconnect", self._handle_disconnect
        )
        self.printer.register_event_handler(
            "klippy:shutdown", self._handle_shutdown
        )
        self.printer.register_event_handler(
            "homing:homing_move_begin", self._handle_homing_begin
        )
        self.printer.register_event_handler(
            "homing:homing_move_end", self._handle_homing_end
        )

        # G-code commands
        self.gcode.register_command(
            "CRASH_GUARD_ENABLE",
            self.cmd_CRASH_GUARD_ENABLE,
            desc=self.cmd_CRASH_GUARD_ENABLE_help,
        )
        self.gcode.register_command(
            "CRASH_GUARD_DISABLE",
            self.cmd_CRASH_GUARD_DISABLE,
            desc=self.cmd_CRASH_GUARD_DISABLE_help,
        )
        self.gcode.register_command(
            "CRASH_GUARD_STATUS",
            self.cmd_CRASH_GUARD_STATUS,
            desc=self.cmd_CRASH_GUARD_STATUS_help,
        )
        self.gcode.register_command(
            "CRASH_GUARD_RESET",
            self.cmd_CRASH_GUARD_RESET,
            desc=self.cmd_CRASH_GUARD_RESET_help,
        )

    # ------------------------------------------------------------------
    # Event handlers & lifecycle
    # ------------------------------------------------------------------

    def _handle_connect(self):
        self.toolhead = self.printer.lookup_object("toolhead", None)
        self._stepper_enable = self.printer.lookup_object(
            "stepper_enable", None
        )
        self._idle_timeout = self.printer.lookup_object("idle_timeout", None)
        self._pause_resume = self.printer.lookup_object("pause_resume", None)

        self._sync_objs = []
        if self.sync_object_names:
            for full_name in self.sync_object_names:
                obj = self.printer.lookup_object(full_name, None)
                if obj is not None:
                    short = (
                        full_name.split(" ", 1)[1]
                        if " " in full_name
                        else full_name
                    )
                    self._sync_objs.append((short, obj))
                else:
                    logging.warning(
                        "tmc4671_crash_guard: sync object '%s' not found",
                        full_name,
                    )
        elif hasattr(self.printer, "lookup_objects"):
            for full_name, obj in self.printer.lookup_objects("tmc4671_sync"):
                short = (
                    full_name.split(" ", 1)[1]
                    if " " in full_name
                    else full_name
                )
                self._sync_objs.append((short, obj))

        if self.enabled:
            self._start_timer()

        logging.info(
            "tmc4671_crash_guard: ready (enabled=%s, action=%s, "
            "shadow_mode=%s, threshold=%.1fmA, duration=%.1fms, "
            "cooldown=%.2fs, homing_grace=%.2fs, rate=%.1fHz, sync_objs=%d)",
            self.enabled,
            self.action,
            self.action == "log",
            self.threshold_ma,
            self.duration_ms,
            self.cooldown_s,
            self.homing_grace_s,
            self.sample_rate_hz,
            len(self._sync_objs),
        )

    def _handle_disconnect(self):
        self._stop_timer()

    def _handle_shutdown(self):
        self._stop_timer()

    def _handle_homing_begin(self, *args):
        self._homing_active = True
        self._over_state.clear()

    def _handle_homing_end(self, *args):
        self._homing_active = False
        self._homing_end_time = self.reactor.monotonic()
        self._over_state.clear()

    def _start_timer(self):
        if not self._active:
            self._active = True
            if hasattr(self.reactor, "register_timer"):
                self._timer = self.reactor.register_timer(
                    self._sample_timer_cb,
                    self.reactor.monotonic() + (1.0 / self.sample_rate_hz),
                )

    def _stop_timer(self):
        self._active = False
        if self._timer is not None and hasattr(self.reactor, "unregister_timer"):
            self.reactor.unregister_timer(self._timer)
        self._timer = None
        self._over_state.clear()

    # ------------------------------------------------------------------
    # Suppression checks
    # ------------------------------------------------------------------

    def _is_homing_suppressed(self, eventtime):
        if self._homing_active:
            return True
        if self._homing_end_time is not None and self.homing_grace_s > 0.0:
            if (eventtime - self._homing_end_time) < (
                self.homing_grace_s - _TIME_EPS_S
            ):
                return True
        return False

    def _is_idle_or_disabled(self, eventtime):
        if not self.ignore_when_idle:
            return False

        if self._stepper_enable is not None and hasattr(
            self._stepper_enable, "get_status"
        ):
            try:
                st = self._stepper_enable.get_status(eventtime)
                steppers = st.get("steppers") if isinstance(st, dict) else None
                if isinstance(steppers, dict) and steppers:
                    if not any(bool(v) for v in steppers.values()):
                        return True
            except Exception:
                pass

        if self._idle_timeout is not None and hasattr(
            self._idle_timeout, "get_status"
        ):
            try:
                st = self._idle_timeout.get_status(eventtime)
                if isinstance(st, dict) and st.get("state") == "Idle":
                    return True
            except Exception:
                pass

        return False

    def _is_suppressed(self, eventtime):
        return self._is_homing_suppressed(eventtime) or self._is_idle_or_disabled(
            eventtime
        )

    # ------------------------------------------------------------------
    # Strike detector & action dispatch
    # ------------------------------------------------------------------

    def _dispatch_trip(self, event):
        self._tripped = True
        self._trip_count += 1
        self._last_trip = dict(event)
        self._last_trip_time = event["t"]
        self._trip_history.append(dict(event))

        summary = (
            "tmc4671_crash_guard: CRASH_TRIP #%d action=%s motor=%s "
            "|iq_resid|=%.1fmA (peak=%.1fmA, meas=%.1fmA, ff=%.1fmA) "
            "sustained=%.1fms pos=(%.2f, %.2f)"
            % (
                self._trip_count,
                self.action,
                event["motor_id"],
                event["abs_residual_ma"],
                event["peak_residual_ma"],
                event["iq_meas_ma"],
                event["iq_ff_ma"],
                event["duration_ms"],
                event["x"],
                event["y"],
            )
        )

        if self.action == "log":
            logging.warning("%s [shadow_mode=log_only]", summary)
            return

        if self.action == "pause":
            logging.warning("%s -> invoking PAUSE", summary)
            try:
                if hasattr(self.gcode, "run_script_from_command"):
                    self.gcode.run_script_from_command("PAUSE")
                elif hasattr(self.gcode, "run_script"):
                    self.gcode.run_script("PAUSE")
                elif self._pause_resume is not None and hasattr(
                    self._pause_resume, "send_pause_command"
                ):
                    self._pause_resume.send_pause_command()
                else:
                    logging.error(
                        "tmc4671_crash_guard: cannot invoke PAUSE "
                        "(no gcode runner or pause_resume)"
                    )
            except Exception as exc:
                logging.error(
                    "tmc4671_crash_guard: PAUSE dispatch failed: %s", exc
                )
            return

        if self.action == "emergency_stop":
            logging.error("%s -> invoking emergency_stop shutdown", summary)
            if hasattr(self.printer, "invoke_shutdown"):
                self.printer.invoke_shutdown(summary)
            else:
                logging.error(
                    "tmc4671_crash_guard: printer has no invoke_shutdown()"
                )

    def process_sample(self, t, motor_id, iq_meas_ma, iq_ff_ma, x=0.0, y=0.0):
        """Evaluate a single per-motor telemetry sample.

        Returns the trip event dict if this sample triggered a trip, else None.
        """
        if not self.enabled:
            return None

        t = float(t)
        if self._is_suppressed(t):
            self._over_state.clear()
            return None

        iq_meas = float(iq_meas_ma)
        iq_ff = float(iq_ff_ma)
        resid = iq_meas - iq_ff
        abs_resid = abs(resid)

        if abs_resid > self._peak_residual_ma:
            self._peak_residual_ma = abs_resid

        if abs_resid < self.threshold_ma:
            self._over_state.pop(motor_id, None)
            return None

        state = self._over_state.get(motor_id)
        if state is None:
            state = {
                "start_t": t,
                "peak_ma": abs_resid,
                "samples": 1,
            }
            self._over_state[motor_id] = state
        else:
            if abs_resid > state["peak_ma"]:
                state["peak_ma"] = abs_resid
            state["samples"] += 1

        elapsed_s = max(0.0, t - state["start_t"])
        duration_s = self.duration_ms * 1e-3
        if elapsed_s + _TIME_EPS_S < duration_s:
            return None

        # Respect cooldown window between successive trips
        if self._last_trip_time is not None and self.cooldown_s > 0.0:
            if (t - self._last_trip_time) < (self.cooldown_s - _TIME_EPS_S):
                return None

        event = {
            "t": round(t, 6),
            "motor_id": str(motor_id),
            "iq_meas_ma": round(iq_meas, 3),
            "iq_ff_ma": round(iq_ff, 3),
            "residual_ma": round(resid, 3),
            "abs_residual_ma": round(abs_resid, 3),
            "peak_residual_ma": round(state["peak_ma"], 3),
            "duration_ms": round(elapsed_s * 1000.0, 3),
            "samples": int(state["samples"]),
            "action": self.action,
            "x": round(float(x), 3),
            "y": round(float(y), 3),
        }
        # Reset this motor's sustained-spike tracker after tripping
        self._over_state.pop(motor_id, None)
        self._dispatch_trip(event)
        return event

    def _sample_once(self, eventtime):
        if not self.enabled:
            return
        if self._is_suppressed(eventtime):
            self._over_state.clear()
            return

        x = 0.0
        y = 0.0
        if self.toolhead is not None and hasattr(self.toolhead, "get_position"):
            pos = self.toolhead.get_position()
            if len(pos) >= 2:
                x = float(pos[0])
                y = float(pos[1])

        for sync_name, sync_obj in self._sync_objs:
            try:
                readings = _read_sync_telemetry(sync_name, sync_obj, eventtime)
            except Exception as exc:
                logging.debug(
                    "tmc4671_crash_guard: read error on '%s': %s",
                    sync_name,
                    exc,
                )
                continue
            for motor_id, iq_meas_ma, iq_ff_ma in readings:
                self.process_sample(
                    t=eventtime,
                    motor_id=motor_id,
                    iq_meas_ma=iq_meas_ma,
                    iq_ff_ma=iq_ff_ma,
                    x=x,
                    y=y,
                )

    def _sample_timer_cb(self, eventtime):
        if not self._active or not self.enabled:
            return self.reactor.NEVER
        self._sample_once(eventtime)
        if not self._active or not self.enabled:
            return self.reactor.NEVER
        return eventtime + (1.0 / self.sample_rate_hz)

    # ------------------------------------------------------------------
    # Control helpers & G-code commands
    # ------------------------------------------------------------------

    def enable(
        self,
        threshold_ma=None,
        duration_ms=None,
        cooldown_s=None,
        action=None,
    ):
        if threshold_ma is not None:
            self.threshold_ma = float(threshold_ma)
        if duration_ms is not None:
            self.duration_ms = float(duration_ms)
        if cooldown_s is not None:
            self.cooldown_s = float(cooldown_s)
        if action is not None:
            self.action = _validate_action(action)
        self.enabled = True
        self._over_state.clear()
        self._start_timer()

    def disable(self):
        self.enabled = False
        self._stop_timer()

    def reset(self):
        self._tripped = False
        self._trip_count = 0
        self._peak_residual_ma = 0.0
        self._last_trip = None
        self._last_trip_time = None
        self._trip_history.clear()
        self._over_state.clear()

    cmd_CRASH_GUARD_ENABLE_help = (
        "Enable TMC4671 nozzle-strike crash guard (defaults to shadow-mode log)"
    )

    def cmd_CRASH_GUARD_ENABLE(self, gcmd):
        threshold = gcmd.get_float("THRESHOLD", None, above=0.0)
        duration = gcmd.get_float("DURATION", None, minval=0.0)
        cooldown = gcmd.get_float("COOLDOWN", None, minval=0.0)
        action = gcmd.get("ACTION", None)
        if action is not None:
            action = _validate_action(
                action, error_cls=getattr(gcmd, "error", ValueError)
            )
        self.enable(
            threshold_ma=threshold,
            duration_ms=duration,
            cooldown_s=cooldown,
            action=action,
        )
        gcmd.respond_info(
            "tmc4671_crash_guard: enabled (action=%s, shadow_mode=%s, "
            "threshold=%.1fmA, duration=%.1fms, cooldown=%.2fs, sync_objs=%d)"
            % (
                self.action,
                self.action == "log",
                self.threshold_ma,
                self.duration_ms,
                self.cooldown_s,
                len(self._sync_objs),
            )
        )

    cmd_CRASH_GUARD_DISABLE_help = (
        "Disable TMC4671 nozzle-strike crash guard monitoring"
    )

    def cmd_CRASH_GUARD_DISABLE(self, gcmd):
        self.disable()
        gcmd.respond_info(
            "tmc4671_crash_guard: disabled (trip_count=%d)" % self._trip_count
        )

    cmd_CRASH_GUARD_RESET_help = (
        "Clear latched crash guard trip state, counters, and peak residual"
    )

    def cmd_CRASH_GUARD_RESET(self, gcmd):
        self.reset()
        gcmd.respond_info(
            "tmc4671_crash_guard: reset (enabled=%s, action=%s, tripped=False)"
            % (self.enabled, self.action)
        )

    cmd_CRASH_GUARD_STATUS_help = (
        "Report TMC4671 nozzle-strike crash guard status and telemetry"
    )

    def cmd_CRASH_GUARD_STATUS(self, gcmd):
        st = self.get_status(self.reactor.monotonic())
        last_str = "none"
        if st["last_trip"] is not None:
            lt = st["last_trip"]
            last_str = "%s@%.1fmA(%.1fms)" % (
                lt["motor_id"],
                lt["peak_residual_ma"],
                lt["duration_ms"],
            )
        gcmd.respond_info(
            "tmc4671_crash_guard: enabled=%s active=%s action=%s "
            "shadow_mode=%s tripped=%s trips=%d peak_resid=%.1fmA "
            "thresh=%.1fmA dur=%.1fms homing_suppressed=%s last_trip=%s"
            % (
                st["enabled"],
                st["active"],
                st["action"],
                st["shadow_mode"],
                st["tripped"],
                st["trip_count"],
                st["peak_residual_ma"],
                st["threshold_ma"],
                st["duration_ms"],
                st["homing_suppressed"],
                last_str,
            )
        )

    def get_status(self, eventtime=None):
        now = (
            self.reactor.monotonic()
            if eventtime is None
            else float(eventtime)
        )
        return {
            "enabled": bool(self.enabled),
            "active": bool(self._active),
            "action": str(self.action),
            "shadow_mode": bool(self.action == "log"),
            "tripped": bool(self._tripped),
            "trip_count": int(self._trip_count),
            "peak_residual_ma": round(float(self._peak_residual_ma), 3),
            "last_trip": (
                dict(self._last_trip) if self._last_trip is not None else None
            ),
            "trip_history": [dict(ev) for ev in self._trip_history],
            "threshold_ma": float(self.threshold_ma),
            "duration_ms": float(self.duration_ms),
            "cooldown_s": float(self.cooldown_s),
            "homing_grace_s": float(self.homing_grace_s),
            "homing_suppressed": bool(self._is_homing_suppressed(now)),
            "sync_objects": [name for name, _ in self._sync_objs],
        }


def load_config(config):
    return Tmc4671CrashGuard(config)
