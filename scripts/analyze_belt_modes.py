#!/usr/bin/env python3
# Tell the belt mode from gantry racking with an accelerometer on each beam end
#
# This file may be distributed under the terms of the GNU GPLv3 license.
"""Is the Y resonance one mode or two?

Mount one accelerometer on each end of the X beam (and, optionally, keep the one
on the toolhead), record a sweep with all of them at once, and pass the raw files:

    TEST_RESONANCES AXIS=Y OUTPUT=raw_data CHIPS=beam_left,beam_right,toolhead NAME=modes
    python3 scripts/analyze_belt_modes.py /tmp/raw_data_y_beam_left_modes.csv \\
        /tmp/raw_data_y_beam_right_modes.csv --toolhead /tmp/raw_data_y_toolhead_modes.csv

The part of the motion the two beam ends share is the gantry translating on the
belts (the belt mode); the part in which they differ is the gantry racking. One
belt-stretch term can cancel one of them, so a racking mode that is both strong
and close to the belt mode limits what stretch compensation can do on that axis.
Sensors mounted the other way round are detected and flipped.
"""

import argparse
import math
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

AXIS_COLUMN = {"x": 1, "y": 2, "z": 3}


def parse_raw(path, axis):
    """(times, accelerations along ``axis``) from a Klipper raw accelerometer CSV."""
    col = AXIS_COLUMN[axis]
    times, values = [], []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split(",")
            if len(parts) < 4:
                continue
            try:
                t, v = float(parts[0]), float(parts[col])
            except ValueError:
                continue
            times.append(t)
            values.append(v)
    if len(times) < 100:
        raise ValueError("%s: no accelerometer samples found" % (path,))
    return times, values


def analyze(np, ring_analysis, signals, rate=2000.0, f_lo=20.0, f_hi=200.0,
            toolhead_fraction=0.5):
    """``signals`` maps "left", "right" and optionally "toolhead" to (times, values)."""
    t_start = max(s[0][0] for s in signals.values())
    t_end = min(s[0][-1] for s in signals.values())
    if t_end - t_start < 2.0:
        raise ValueError(
            "the recordings overlap for only %.1f s: were they taken in the same sweep?"
            % (max(0.0, t_end - t_start),))
    grid = {name: ring_analysis.resample(np, s[0], s[1], t_start, t_end, rate)[1]
            for name, s in signals.items()}
    return ring_analysis.split_modes(
        np, grid["left"], grid["right"], rate, f_lo=f_lo, f_hi=f_hi,
        toolhead=grid.get("toolhead"), toolhead_fraction=toolhead_fraction)


def report(modes, axis="y"):
    """Human-readable lines for an ``analyze()`` result."""
    lines = ["Mode separation on the %s axis" % (axis.upper(),)]
    flipped = [name for name, sign in modes["signs"].items() if sign < 0.0]
    if flipped:
        lines.append("  (sensor(s) mounted the other way round, corrected: %s)"
                     % (", ".join(flipped),))

    def peaks(label, key):
        found = modes[key]
        if not found:
            lines.append("  %-22s none" % (label,))
            return
        top = found[0][1]
        lines.append("  %-22s %s" % (label, ", ".join(
            "%.1f Hz (%.0f%%)" % (f, 100.0 * math.sqrt(p / top)) for f, p in found[:4])))
    peaks("belt (translation):", "translation_peaks")
    peaks("gantry racking:", "racking_peaks")
    if "toolhead_relative" in modes:
        peaks("toolhead on carriage:", "toolhead_peaks")
    lines.append("  Verdict: " + modes["verdict"])
    if modes["verdict"].startswith("two modes"):
        lines.append(
            "  One stretch term cancels one mode. Expect ringing at %.1f Hz to remain "
            "with smooth_flatness; stiffen the gantry against racking, or budget for "
            "a second zero there." % (modes["racking_freq"],))
    return lines


def main():
    import numpy as np
    from klippy.extras import ring_analysis

    p = argparse.ArgumentParser(
        description="Separate the belt mode from gantry racking using an "
                    "accelerometer on each end of the X beam")
    p.add_argument("left", help="raw accelerometer CSV of the left beam end")
    p.add_argument("right", help="raw accelerometer CSV of the right beam end")
    p.add_argument("--toolhead", help="raw accelerometer CSV of the toolhead")
    p.add_argument("--axis", choices=("x", "y"), default="y",
                   help="swept axis (default y)")
    p.add_argument("--toolhead-fraction", type=float, default=0.5,
                   help="toolhead position along the beam during the sweep, "
                        "0 = left end, 1 = right end (default 0.5)")
    p.add_argument("--f-min", type=float, default=20.0)
    p.add_argument("--f-max", type=float, default=200.0)
    args = p.parse_args()
    signals = {"left": parse_raw(args.left, args.axis),
               "right": parse_raw(args.right, args.axis)}
    if args.toolhead:
        signals["toolhead"] = parse_raw(args.toolhead, args.axis)
    modes = analyze(np, ring_analysis, signals, f_lo=args.f_min, f_hi=args.f_max,
                    toolhead_fraction=args.toolhead_fraction)
    print("\n".join(report(modes, args.axis)))


if __name__ == "__main__":
    main()
