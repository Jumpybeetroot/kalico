#!/usr/bin/env python3
"""One-command PrintSim SIL/FIL + Motion-Planner A/B Pareto Regression Gate for Kalico.

Invokes the sibling PrintSim checkout (``../printsim`` or ``$PRINTSIM_REPO``) to run:
  1. PrintSim's 13-scenario Kalico SIL/FIL virtual bench
  2. The real-klippy Motion-Planner A/B Torture Corpus + Nonlinear Per-Span Belt +
     Lagged-Hotend ControlMPC Lookahead Pareto Gate (``--planner-ab``)
  3. Optionally the 4-printer open-loop stepper & FOC fleet stress (``--fleet``)

Usage:
    python3 scripts/run_printsim_sil_gate.py
    python3 scripts/run_printsim_sil_gate.py --fleet --html /tmp/kalico_planner_ab.html
"""

from __future__ import annotations

import argparse
import os
import pathlib
import subprocess
import sys


def _resolve_printsim_repo(explicit: str | None) -> pathlib.Path:
    if explicit:
        return pathlib.Path(explicit).expanduser().resolve()
    env_p = os.environ.get("PRINTSIM_REPO")
    if env_p:
        return pathlib.Path(env_p).expanduser().resolve()
    kalico_root = pathlib.Path(__file__).resolve().parents[1]
    return (kalico_root.parent / "printsim").resolve()


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Run PrintSim's 13-scenario SIL/FIL + Motion-Planner A/B Pareto Gate against this Kalico checkout."
    )
    parser.add_argument(
        "--printsim",
        default=None,
        help="Path to PrintSim checkout (default: $PRINTSIM_REPO or ../printsim)",
    )
    parser.add_argument(
        "--spec",
        default="docs/dual_ouroboros_reference_spec.yaml",
        help="PrintSim printer YAML spec relative to PrintSim repo",
    )
    parser.add_argument(
        "--fleet",
        action="store_true",
        help="Include 4-printer open-loop stepper & FOC fleet stress",
    )
    parser.add_argument(
        "--html",
        default=None,
        help="Optional output path for the Planner A/B HTML/SVG report",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to save full JSON telemetry report",
    )
    args = parser.parse_args()

    kalico_root = pathlib.Path(__file__).resolve().parents[1]
    printsim_root = _resolve_printsim_repo(args.printsim)
    if not (printsim_root / "pyproject.toml").is_file():
        print(
            f"ERROR: PrintSim repo not found at {printsim_root}. "
            "Pass --printsim /path/to/printsim or set PRINTSIM_REPO.",
            file=sys.stderr,
        )
        return 2

    cmd = [
        "uv",
        "--directory",
        str(printsim_root),
        "run",
        "printsim",
        "sil",
        args.spec,
        "--kalico",
        str(kalico_root),
        "--planner-ab",
    ]
    if args.fleet:
        cmd.append("--planner-fleet")
    if args.html:
        cmd.extend(["--planner-ab-html", str(pathlib.Path(args.html).expanduser().resolve())])
    if args.json_out:
        cmd.extend(["--save-json", str(pathlib.Path(args.json_out).expanduser().resolve())])

    print("Running:", " ".join(cmd), flush=True)
    proc = subprocess.run(cmd, check=False)
    return int(proc.returncode)


if __name__ == "__main__":
    raise SystemExit(main())
