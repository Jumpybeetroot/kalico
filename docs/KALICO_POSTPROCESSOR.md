# Kalico Semantic G-code Post-Processor (`scripts/kalico_gcode_postprocess.py`)

`scripts/kalico_gcode_postprocess.py` is a fast, Python standard-library-only G-code post-processor that bridges OrcaSlicer, Bambu Studio, PrusaSlicer, SuperSlicer, and Cura `;TYPE:` semantics directly into Kalico's motion and cooling features:

1. **Per-feature motion profiles (`[feature_accel]` / `SET_PRINT_FEATURE` & `SET_VELOCITY_LIMIT`)** — parses slicer `;TYPE:` comments and emits transition-only `SET_PRINT_FEATURE FEATURE=<canonical> SHAPED_CORNER_DEVIATION=<mm>` commands (or `SET_VELOCITY_LIMIT` directly via `--feature-mode velocity_limit`), tightening corner rounding on outer walls (`0.035 mm`) while letting infill run loose (`0.150 mm`).
2. **Circular `G2`/`G3` arc fitting for Track 5C (`[gcode_arcs]` `shaper_pre_expand`)** — detects coplanar XY `G1` chord runs along circular holes and fillets using a centered Kåsa + Gauss-Newton geometric circle fit, converting them into `G2`/`G3` `I`/`J` arcs with **exact total `E` conservation (`< 1e-9 mm` drift)**, exact start/end coordinates, preserved feedrates, and strict Z-monotonicity.
3. **CPAP overhang & bridge pre-spool lookahead (`M106` / `[cpap_lookahead]`)** — walks backwards along the estimated motion timeline before `;TYPE:Overhang*` and `;TYPE:Bridge*` sections by `--cpap-lead-s` seconds and injects early `M106` pre-spool triggers (suppressing intervening fan dips) so high-inertia CPAP blowers reach target RPM before the first overhang millimeter.

---

## Slicer Setup

Because the script uses **Python standard library modules only**, it runs directly under system `python3` with no virtualenv required.

### OrcaSlicer / Bambu Studio

1. Open **Process Settings → Others → Post-processing Scripts**.
2. Add the command (update the path to your Kalico checkout):
   ```text
   /usr/bin/python3 /path/to/kalico/scripts/kalico_gcode_postprocess.py --in-place --profile balanced --cpap-lead-s 0.25
   ```
3. Ensure **Arc fitting** is disabled in the slicer if you want `kalico_gcode_postprocess.py` to perform Track 5C arc fitting with exact `E` conservation (existing `G2`/`G3` arcs are passed through untouched).

### PrusaSlicer / SuperSlicer

1. Open **Print Settings → Output options → Post-processing scripts**.
2. Add the same command:
   ```text
   /usr/bin/python3 /path/to/kalico/scripts/kalico_gcode_postprocess.py --in-place --profile balanced --cpap-lead-s 0.25
   ```
3. PrusaSlicer's `;TYPE:External perimeter` maps to `outer_wall`, `;TYPE:Perimeter` maps to `inner_wall`, `;TYPE:Overhang perimeter` maps to `overhang`, and `;TYPE:Bridge infill` maps to `bridge`.

---

## Recommended Kalico `printer.cfg` Sections

```ini
[feature_accel]
enabled: True
outer_wall_accel: 30000
sparse_infill_accel: 80000
max_shaped_corner_deviation: 0.250

[gcode_arcs]
resolution: 0.5
arc_tolerance: 0.015
shaper_pre_expand: True

# Optional firmware-side lookahead (if using --cpap-mode m106, set
# --cpap-lead-s to the extra lead beyond spinup_lead_time, or disable
# one of the two to avoid double-shifting):
[cpap_lookahead]
fan: fan
spinup_lead_time: 0.200
spindown_lead_time: 0.050
enabled: True
```

If your `printer.cfg` does **not** define `[feature_accel]`, pass `--feature-mode velocity_limit` so the post-processor emits `SET_VELOCITY_LIMIT SHAPED_CORNER_DEVIATION=...` directly.

---

## Built-in Profiles & Custom JSON Profiles

| Feature | `balanced` (default) | `quality` | `speed` |
| :--- | :---: | :---: | :---: |
| `outer_wall` | `0.035 mm` | `0.025 mm` | `0.050 mm` |
| `top_surface` | `0.045 mm` | `0.030 mm` | `0.060 mm` |
| `overhang` | `0.040 mm` | `0.030 mm` | `0.055 mm` |
| `bridge` | `0.050 mm` | `0.040 mm` | `0.070 mm` |
| `inner_wall` | `0.060 mm` | `0.045 mm` | `0.085 mm` |
| `solid_infill` | `0.100 mm` | `0.080 mm` | `0.140 mm` |
| `sparse_infill` | `0.150 mm` | `0.120 mm` | `0.200 mm` |
| `support` | `0.150 mm` | `0.120 mm` | `0.200 mm` |
| `travel` | `0.200 mm` | `0.180 mm` | `0.250 mm` |

You can pass a custom JSON file to `--profile /path/to/profile.json` to override any feature and add any `SET_PRINT_FEATURE` / `SET_VELOCITY_LIMIT` parameter (`accel`, `max_x_accel`, `max_y_accel`, `square_corner_velocity`, `minimum_cruise_ratio`, `curve_junction_deviation`, `curve_accel_ratio`, `decel_accel_ratio`, `shaped_corner_deviation`, `shaped_corner_min_accel_ratio`):

```json
{
  "Outer wall": {
    "shaped_corner_deviation": 0.030,
    "accel": 28000
  },
  "Sparse infill": {
    "shaped_corner_deviation": 0.160,
    "accel": 90000
  }
}
```

---

## CLI Reference

```bash
python3 scripts/kalico_gcode_postprocess.py [OPTIONS] INPUT
```

| Flag | Default | Description |
| :--- | :--- | :--- |
| `-i`, `--in-place` | off | Atomically overwrite `INPUT` in place (recommended for slicers). |
| `-o`, `--output PATH` | stdout | Write processed G-code to `PATH`. |
| `--profile NAME\|JSON` | `balanced` | `balanced`, `quality`, `speed`, or custom JSON file path. |
| `--feature-mode` | `feature_accel` | `feature_accel` (`SET_PRINT_FEATURE`) or `velocity_limit` (`SET_VELOCITY_LIMIT`). |
| `--no-features` | off | Disable per-feature command injection. |
| `--no-arcs` | off | Disable `G2`/`G3` circular arc fitting. |
| `--arc-tol MM` | `0.025` | Max radial error (mm) for circle fitting. |
| `--arc-min-points N` | `4` | Minimum consecutive vertices required to fit an arc. |
| `--arc-min-radius MM` | `0.5` | Minimum fitted arc radius (mm). |
| `--arc-max-radius MM` | `500.0` | Maximum fitted arc radius (mm). |
| `--arc-min-angle DEG` | `10.0` | Minimum total angular sweep (degrees). |
| `--emit-arc-pre-expand` | off | Emit `SET_ARC_PRE_EXPAND ENABLE=1` in the header when arcs are fitted. |
| `--no-cpap` | off | Disable CPAP overhang/bridge pre-spool lookahead. |
| `--cpap-lead-s SEC` | `0.25` | Pre-spool lead time (seconds) before overhang/bridge sections. |
| `--cpap-lead-mm MM` | `0.0` | Optional minimum lead distance (mm). |
| `--cpap-overhang-speed S` | `255` | Fallback `M106 S` (`0-255`) for overhangs without explicit `M106`. |
| `--cpap-bridge-speed S` | `255` | Fallback `M106 S` (`0-255`) for bridges without explicit `M106`. |
| `--cpap-mode` | `m106` | `m106` (early `M106` injection), `firmware` (`SET_CPAP_LOOKAHEAD`), or `both`. |
| `--no-header` | off | Omit the compact summary comment header. |
| `--report` | off | Print post-processing statistics to `stderr`. |

### Example Output Header

```gcode
; === Kalico Post-Processor Summary ===
; profile=balanced feature_mode=feature_accel features_emitted=42
; arcs_fitted=18 g1_replaced=214 arc_tol=0.0250mm e_drift=0.000000000mm
; cpap_prespools=6 cpap_lead=0.250s cpap_mode=m106
; =====================================
```
