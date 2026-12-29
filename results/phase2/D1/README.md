# Phase II D1 — Corrected impact and recovery

## Status: completed (in Phase F run)

- Executed as part of the one-time Phase F evaluation (`scripts/phase2_final_evaluation.py` with `XR_FINAL_EVAL=1`, frozen tag `phase2-final-candidate` at `a1ceb54`).
- Full outputs: `results/phase2/F1/cpis_per_attack.csv`, `results/phase2/F1/cpis_simulation_report.json`, and `results/phase2/F1/recovery_by_attack.csv`.
- Consolidated summary: [PHASE2_RESULTS.md](../../PHASE2_RESULTS.md).

## Key results (all 14 attacks)

- **Corrected CPIS (A2 rule):** 13 simulated, 0 failed, **1 not simulated** (Attack 1, no observed actuator trace). Highest scores: Attack 3 (`0.2872`, rank 1), Attack 8 (`0.1586`, rank 2), Attack 4 (`0.1343`, rank 3); Attack 14 dropped to `0.0000` (rank 13, 0 affected zones under the `1.0` / `1.0` rule).
- **Dynamic recovery (42 rows = 14 attacks × 3 localization strategies, all evaluated; zero and negative outcomes retained):**

| Localization strategy | Evaluated | Mean unmet-demand reduction vs no action (median) | Mean pressure-violation reduction vs no action (median) |
|---|---:|---:|---:|
| `oracle_true_target` | 14/14 | +2.212% (0.000%) | +4.218% (0.000%) |
| `C1_Method_F_top1` | 14/14 | 0.000% (0.000%) | −0.095% (0.000%) |
| `C2_Method_G_top1` | 14/14 | −0.001% (0.000%) | −0.423% (0.000%) |

The gap between `oracle_true_target` and the system-selected top-1 assets (`C1_Method_F_top1` and `C2_Method_G_top1`) directly reflects the cost of localization errors in simulated PDA recovery.

All hydraulic and recovery outputs are WNTR/PDA simulations under the preregistered replay assumptions, not field-validated operational outcomes.
