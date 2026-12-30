# Phase II A2 - CPIS minimum-size DMA rule

## Command

`python scripts/phase2_a2_results.py`

## Date and source revision

- Generated: 2026-12-25
- Repository HEAD/base revision: `8c3de2a8b7f31e3085e33d722649095e9ba40481`
- The A2 implementation and report generator were uncommitted at run time; this revision does not identify an exact committed source snapshot.
- Input: `results/cpis_simulation_report.json` and the saved per-zone impact values in each row.
- No raw BATADAL test-set file was opened and no WNTR simulations were rerun.

## Fixed rule

A zone counts only when its new pressure-violation junction-hours are at least
1, or its new unmet demand is at least
1 m³. These are the preregistered defaults.

## Results

- Simulated attacks: 13.
- Failed simulations: 0.
- Not simulated: 1 (attack 1; no observed actuator-status readings).
- Attack 1 has no CPIS score or rank and is excluded from weight-sensitivity calculations.
- Per-attack factors, scores, impacted zones, and ranks before/after are in `per_attack_table.csv`.
- Weight-sensitivity analysis uses only simulated attacks.

The result report is an A2-specific artifact; the Stage 1/2 result files were not overwritten.
