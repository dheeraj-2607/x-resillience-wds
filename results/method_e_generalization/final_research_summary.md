# Independent Synthetic Generalization Evaluation of Method E

## Preregistered outcome

> Method E beats Method B on Top-3 localization for unseen faults, with a 95% bootstrap confidence interval excluding zero.

Primary outcome: unseen scenarios, detector timing, Top-3, E_hydraulic_signature vs B_shap_direct_no_graph.
Observed difference: 0.00 percentage points; 95% paired scenario-bootstrap CI [0.00, 0.00]. Criterion met: **false**.
The criterion is met only if Method E's lower confidence bound is greater than zero.

## Signature freeze and protocol

The original [sensitivity signatures](../sensitivity_signatures.npz) were loaded read-only and SHA-256 verified before and after the evaluation: `df7286be503d30ee28295d2c85e4138790c6904a48e77cf98c2f9bae8f700501`. Their 22×43 matrix is ordered by the asset and sensor labels recorded in `frozen_signature_manifest.json`.
Original signatures use 22 controllable assets, 43 BATADAL channels, eight start offsets (0, 21, 42, 63, 84, 105, 126, 147 hours), and 24-hour WNTR/EPANET PDA simulations. For each asset, the two original modes are pump force-ON/OFF, valve force-open/closed, or tank raise-low/lower-high thresholds. Each sensor deviation is standardized by Dataset03's final-20% calibration standard deviation, floored by the existing physical variance floor; absolute deviations are averaged over both modes and all eight offsets. Tank threshold shifts are 10% of the usable level range; tanks without a matching PLC rule use the original initial-level fallback.
The seen group contains one 24-hour scenario per asset/mode. Its start offsets cycle through the original eight values. All original start offsets are present in the declared seen scenarios, but no successful seen simulation was available at offset(s) 147 hours because those simulations failed. The unseen group contains three variants per candidate asset: pump speed at 60% and 80% plus intermittent switching every 2–4 hours; valve setpoints scaled to 30%, 50%, or 70% of their original setting; and three tank threshold offset magnitudes (0.25, 0.75, and 1.25 m), changing only one PLC rule when rules exist. Tank T6 has no PLC rule, so its unseen threshold variant shifts a safe minimum-level boundary. Seven additional unseen tank-level sensor-concealment scenarios hold one reading at its fault-start value.
Unseen starts are selected from hours 3, 12, 24, 33, 45, 54, 66, 75, 87, 96, none of which is a signature offset; their durations are 6, 12, 24, 48, or 72 hours.

## Scenario and detector data

WNTR 1.5.0 generated 117 declared scenarios: 112 simulated successfully and 5 failed. The evaluated set contains 39 valid seen and 73 valid unseen scenarios across 22 assets. All 73 valid unseen scenarios succeeded. Simulation failures remain recorded in the ground-truth CSV and were not scored.
Unscored scenario IDs: `S4-0008`, `S4-0016`, `S4-0024`, `S4-0032`, `S4-0040`.
The normal-only [sim-dataset03](../../data/sim-dataset03/sim-dataset03.csv) has 8760 hourly rows, 43 ordered sensors, no attack-label column, and SHA-256 `2c5e131ad4336cc57ddd32bd38a94e45566b1c4df047bbd643fd3c522b1da44c`. It uses the unmodified C-Town topology and one year of seeded demand-pattern perturbations with independently signed 5–10% hourly multipliers. Scenario and normal-demand seeds are recorded in the configuration and metadata.
The original H=12 SpatioTemporalGNN architecture and 50-epoch/64-batch/Adam training protocol were retained. Five models (seeds 42, 123, 2024, 3407, 9999) used a chronological 80% normal training / 20% normal calibration split. There were 6985 training and 1729 calibration windows. Training loss decreased from 0.6792–0.6965 in epoch 1 to 0.3750–0.3995 in epoch 50. Calibration threshold mean ± SD was 7.0726 ± 0.0726.

## Evidence and scoring

Each method receives the same detector residual / SHAP evidence: absolute permutation-SHAP attributions aggregated by the existing maximum-over-three-highest-scoring-windows procedure with 50 permutations. A uses raw residuals, B uses direct SHAP mass, E compares the full 43-channel evidence vector against the frozen signatures, and E2 excludes only the candidate's own sensor channels. No ground-truth target, fault family, or concealed-sensor field is passed to ranking functions. Detector events are ranked before attack-interval matching. Oracle timing uses the interval only to select its explicitly oracle evidence windows.
**Strict Top-k** is successful only when the exact primary target asset appears in the first k ranked positions. **Lenient Top-k** succeeds when any asset in the declared `attacked_components` set appears in the first k positions. Undetected detector-timing scenarios count as localization failures.

Values below are five-seed mean ± sample standard deviation in percent. Full per-group metrics are in `localization_evaluation.csv`.

### Seen — oracle timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 17.9 ± 1.8 | 33.3 ± 5.1 | 28.2 ± 3.1 | 44.6 ± 4.3 | 39 | — |
| Method B — direct SHAP | 13.3 ± 2.8 | 28.7 ± 5.6 | 16.4 ± 4.3 | 31.3 ± 4.9 | 39 | — |
| Method E — hydraulic signature | 17.9 ± 6.5 | 31.3 ± 7.6 | 17.9 ± 6.5 | 31.8 ± 6.9 | 39 | — |
| Method E2 — candidate-own-masked | 15.4 ± 5.4 | 27.7 ± 7.1 | 16.4 ± 6.4 | 28.7 ± 7.3 | 39 | — |

### Seen — detector timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 12.8 ± 0.0 | 16.4 ± 1.4 | 12.8 ± 0.0 | 16.4 ± 1.4 | 39 | 49/195 (25.1%) |
| Method B — direct SHAP | 8.2 ± 3.3 | 10.3 ± 4.8 | 8.2 ± 3.3 | 10.3 ± 4.8 | 39 | 49/195 (25.1%) |
| Method E — hydraulic signature | 11.3 ± 2.9 | 14.4 ± 3.4 | 11.3 ± 2.9 | 14.4 ± 3.4 | 39 | 49/195 (25.1%) |
| Method E2 — candidate-own-masked | 10.3 ± 0.0 | 13.3 ± 2.1 | 10.3 ± 0.0 | 13.3 ± 2.1 | 39 | 49/195 (25.1%) |

### Unseen — oracle timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 14.5 ± 0.8 | 26.8 ± 1.6 | 20.8 ± 1.1 | 35.3 ± 2.6 | 73 | — |
| Method B — direct SHAP | 19.5 ± 2.3 | 27.7 ± 2.5 | 19.7 ± 1.8 | 27.7 ± 2.5 | 73 | — |
| Method E — hydraulic signature | 12.3 ± 1.0 | 19.7 ± 2.1 | 12.3 ± 1.0 | 19.7 ± 2.1 | 73 | — |
| Method E2 — candidate-own-masked | 3.3 ± 2.1 | 15.3 ± 2.3 | 3.6 ± 2.5 | 15.9 ± 2.8 | 73 | — |

### Unseen — detector timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 6.8 ± 0.0 | 9.6 ± 0.0 | 6.8 ± 0.0 | 9.6 ± 0.0 | 73 | 35/365 (9.6%) |
| Method B — direct SHAP | 6.0 ± 1.2 | 6.3 ± 0.8 | 6.0 ± 1.2 | 6.3 ± 0.8 | 73 | 35/365 (9.6%) |
| Method E — hydraulic signature | 3.8 ± 0.6 | 6.3 ± 0.8 | 3.8 ± 0.6 | 6.3 ± 0.8 | 73 | 35/365 (9.6%) |
| Method E2 — candidate-own-masked | 2.2 ± 0.8 | 4.9 ± 0.8 | 2.2 ± 0.8 | 4.9 ± 0.8 | 73 | 35/365 (9.6%) |

### Actuator Faults — oracle timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 19.4 ± 1.2 | 31.3 ± 1.8 | 19.4 ± 1.2 | 31.3 ± 1.8 | 71 | — |
| Method B — direct SHAP | 13.5 ± 0.8 | 18.3 ± 2.6 | 13.5 ± 0.8 | 18.3 ± 2.6 | 71 | — |
| Method E — hydraulic signature | 9.9 ± 2.0 | 17.5 ± 2.1 | 9.9 ± 2.0 | 17.5 ± 2.1 | 71 | — |
| Method E2 — candidate-own-masked | 7.9 ± 1.6 | 15.8 ± 1.5 | 7.9 ± 1.6 | 15.8 ± 1.5 | 71 | — |

### Actuator Faults — detector timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 14.1 ± 0.0 | 18.9 ± 0.8 | 14.1 ± 0.0 | 18.9 ± 0.8 | 71 | 84/355 (23.7%) |
| Method B — direct SHAP | 10.7 ± 2.4 | 12.1 ± 2.7 | 10.7 ± 2.4 | 12.1 ± 2.7 | 71 | 84/355 (23.7%) |
| Method E — hydraulic signature | 10.1 ± 1.2 | 14.4 ± 2.1 | 10.1 ± 1.2 | 14.4 ± 2.1 | 71 | 84/355 (23.7%) |
| Method E2 — candidate-own-masked | 7.9 ± 0.8 | 12.4 ± 1.5 | 7.9 ± 0.8 | 12.4 ± 1.5 | 71 | 84/355 (23.7%) |

### Tank Thresholds — oracle timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 5.3 ± 2.5 | 21.8 ± 4.5 | 30.6 ± 2.6 | 52.9 ± 4.7 | 34 | — |
| Method B — direct SHAP | 15.9 ± 3.4 | 38.2 ± 6.9 | 20.0 ± 4.4 | 41.2 ± 5.9 | 34 | — |
| Method E — hydraulic signature | 17.1 ± 4.8 | 29.4 ± 8.6 | 17.1 ± 4.8 | 30.0 ± 7.6 | 34 | — |
| Method E2 — candidate-own-masked | 7.1 ± 6.1 | 23.5 ± 6.2 | 8.8 ± 5.5 | 25.9 ± 7.0 | 34 | — |

### Tank Thresholds — detector timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34 | 0/170 (0.0%) |
| Method B — direct SHAP | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34 | 0/170 (0.0%) |
| Method E — hydraulic signature | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34 | 0/170 (0.0%) |
| Method E2 — candidate-own-masked | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 34 | 0/170 (0.0%) |

### Concealment — oracle timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 28.6 ± 14.3 | 42.9 ± 10.1 | 28.6 ± 14.3 | 42.9 ± 10.1 | 7 | — |
| Method B — direct SHAP | 62.9 ± 12.8 | 77.1 ± 7.8 | 62.9 ± 12.8 | 77.1 ± 7.8 | 7 | — |
| Method E — hydraulic signature | 45.7 ± 6.4 | 60.0 ± 6.4 | 45.7 ± 6.4 | 60.0 ± 6.4 | 7 | — |
| Method E2 — candidate-own-masked | 5.7 ± 7.8 | 40.0 ± 18.6 | 5.7 ± 7.8 | 40.0 ± 18.6 | 7 | — |

### Concealment — detector timing

| Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios | Detector hits |
|---|---:|---:|---:|---:|---:|---:|
| Method A — raw residual | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 7 | 0/35 (0.0%) |
| Method B — direct SHAP | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 7 | 0/35 (0.0%) |
| Method E — hydraulic signature | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 7 | 0/35 (0.0%) |
| Method E2 — candidate-own-masked | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 0.0 ± 0.0 | 7 | 0/35 (0.0%) |

Detector-timing localization metrics count no-alarm scenario-seed runs as failures; detector hits are shown in the table for context.

## Detector coverage

| Group | Scenarios with any seed alarm | Scenarios evaluated | Seed runs with alarm | Seed runs evaluated |
|---|---:|---:|---:|---:|
| all | 18 | 112 | 84 | 560 |
| seen | 11 | 39 | 49 | 195 |
| unseen | 7 | 73 | 35 | 365 |
| actuator_faults | 18 | 71 | 84 | 355 |
| tank_thresholds | 0 | 34 | 0 | 170 |
| concealment | 0 | 7 | 0 | 35 |

## Paired scenario bootstrap

Each scenario's outcomes across five detector seeds were averaged before resampling. The same scenario indices were used for both methods in each paired draw. Intervals are two-sided 95% percentile intervals from 10,000 resamples with fixed seed `20261206`. Differences are percentage points.

| Group | Pair (A vs B) | Timing | Metric | Difference pp [95% CI] | A-only runs | B-only runs | Scenarios | Seeds |
|---|---|---|---|---:|---:|---:|---:|---:|
| all | E_vs_B | oracle | top1 | -3.04 [-7.50, 1.25] | 17 | 34 | 112 | 5 |
| all | E_vs_B | oracle | top3 | -4.29 [-10.00, 1.43] | 37 | 61 | 112 | 5 |
| all | E_vs_B | detector | top1 | -0.36 [-3.04, 2.32] | 8 | 10 | 112 | 5 |
| all | E_vs_B | detector | top3 | 1.43 [-0.71, 4.29] | 13 | 5 | 112 | 5 |
| all | A_vs_B | oracle | top1 | -1.61 [-8.04, 5.00] | 43 | 52 | 112 | 5 |
| all | A_vs_B | oracle | top3 | 1.07 [-7.14, 9.46] | 87 | 81 | 112 | 5 |
| all | A_vs_B | detector | top1 | 2.14 [0.18, 4.64] | 13 | 1 | 112 | 5 |
| all | A_vs_B | detector | top3 | 4.29 [1.25, 8.04] | 27 | 3 | 112 | 5 |
| all | E2_vs_B | oracle | top1 | -9.82 [-16.07, -3.75] | 18 | 73 | 112 | 5 |
| all | E2_vs_B | oracle | top3 | -8.39 [-15.00, -1.79] | 40 | 87 | 112 | 5 |
| all | E2_vs_B | detector | top1 | -1.79 [-5.89, 2.14] | 10 | 20 | 112 | 5 |
| all | E2_vs_B | detector | top3 | 0.18 [-3.04, 3.57] | 12 | 11 | 112 | 5 |
| seen | E_vs_B | oracle | top1 | 4.62 [-2.56, 12.82] | 16 | 7 | 39 | 5 |
| seen | E_vs_B | oracle | top3 | 2.56 [-9.23, 14.87] | 28 | 23 | 39 | 5 |
| seen | E_vs_B | detector | top1 | 3.08 [-1.54, 9.74] | 8 | 2 | 39 | 5 |
| seen | E_vs_B | detector | top3 | 4.10 [-2.05, 12.82] | 13 | 5 | 39 | 5 |
| seen | A_vs_B | oracle | top1 | 4.62 [-5.13, 14.36] | 18 | 9 | 39 | 5 |
| seen | A_vs_B | oracle | top3 | 4.62 [-7.18, 16.92] | 32 | 23 | 39 | 5 |
| seen | A_vs_B | detector | top1 | 4.62 [-0.51, 11.29] | 10 | 1 | 39 | 5 |
| seen | A_vs_B | detector | top3 | 6.15 [0.00, 13.33] | 15 | 3 | 39 | 5 |
| seen | E2_vs_B | oracle | top1 | 2.05 [-7.18, 12.82] | 17 | 13 | 39 | 5 |
| seen | E2_vs_B | oracle | top3 | -1.03 [-13.85, 12.31] | 28 | 30 | 39 | 5 |
| seen | E2_vs_B | detector | top1 | 2.05 [-5.13, 11.28] | 10 | 6 | 39 | 5 |
| seen | E2_vs_B | detector | top3 | 3.08 [-3.59, 11.79] | 12 | 6 | 39 | 5 |
| unseen | E_vs_B | oracle | top1 | -7.12 [-12.33, -2.74] | 1 | 27 | 73 | 5 |
| unseen | E_vs_B | oracle | top3 | -7.95 [-13.97, -2.47] | 9 | 38 | 73 | 5 |
| unseen | E_vs_B | detector | top1 | -2.19 [-5.21, 0.00] | 0 | 8 | 73 | 5 |
| unseen | E_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 73 | 5 |
| unseen | A_vs_B | oracle | top1 | -4.93 [-13.70, 3.84] | 25 | 43 | 73 | 5 |
| unseen | A_vs_B | oracle | top3 | -0.82 [-12.05, 10.41] | 55 | 58 | 73 | 5 |
| unseen | A_vs_B | detector | top1 | 0.82 [0.00, 2.19] | 3 | 0 | 73 | 5 |
| unseen | A_vs_B | detector | top3 | 3.29 [0.00, 7.40] | 12 | 0 | 73 | 5 |
| unseen | E2_vs_B | oracle | top1 | -16.16 [-24.11, -9.04] | 1 | 60 | 73 | 5 |
| unseen | E2_vs_B | oracle | top3 | -12.33 [-19.73, -5.48] | 12 | 57 | 73 | 5 |
| unseen | E2_vs_B | detector | top1 | -3.84 [-8.77, 0.00] | 0 | 14 | 73 | 5 |
| unseen | E2_vs_B | detector | top3 | -1.37 [-4.11, 0.00] | 0 | 5 | 73 | 5 |
| actuator_faults | E_vs_B | oracle | top1 | -3.66 [-9.58, 2.25] | 11 | 24 | 71 | 5 |
| actuator_faults | E_vs_B | oracle | top3 | -0.85 [-7.61, 5.92] | 25 | 28 | 71 | 5 |
| actuator_faults | E_vs_B | detector | top1 | -0.56 [-4.79, 3.66] | 8 | 10 | 71 | 5 |
| actuator_faults | E_vs_B | detector | top3 | 2.25 [-1.13, 6.76] | 13 | 5 | 71 | 5 |
| actuator_faults | A_vs_B | oracle | top1 | 5.92 [0.00, 12.68] | 30 | 9 | 71 | 5 |
| actuator_faults | A_vs_B | oracle | top3 | 12.96 [4.51, 21.97] | 63 | 17 | 71 | 5 |
| actuator_faults | A_vs_B | detector | top1 | 3.38 [0.28, 7.32] | 13 | 1 | 71 | 5 |
| actuator_faults | A_vs_B | detector | top3 | 6.76 [1.69, 12.39] | 27 | 3 | 71 | 5 |
| actuator_faults | E2_vs_B | oracle | top1 | -5.63 [-13.24, 1.97] | 14 | 34 | 71 | 5 |
| actuator_faults | E2_vs_B | oracle | top3 | -2.54 [-10.70, 5.63] | 30 | 39 | 71 | 5 |
| actuator_faults | E2_vs_B | detector | top1 | -2.82 [-9.30, 3.38] | 10 | 20 | 71 | 5 |
| actuator_faults | E2_vs_B | detector | top3 | 0.28 [-4.79, 5.63] | 12 | 11 | 71 | 5 |
| tank_thresholds | E_vs_B | oracle | top1 | 1.18 [-2.35, 4.71] | 6 | 4 | 34 | 5 |
| tank_thresholds | E_vs_B | oracle | top3 | -8.82 [-19.41, 1.76] | 11 | 26 | 34 | 5 |
| tank_thresholds | E_vs_B | detector | top1 | 0.00 [0.00, 0.00] | 0 | 0 | 34 | 5 |
| tank_thresholds | E_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 34 | 5 |
| tank_thresholds | A_vs_B | oracle | top1 | -10.59 [-22.35, 0.00] | 5 | 23 | 34 | 5 |
| tank_thresholds | A_vs_B | oracle | top3 | -16.47 [-31.18, -1.76] | 17 | 45 | 34 | 5 |
| tank_thresholds | A_vs_B | detector | top1 | 0.00 [0.00, 0.00] | 0 | 0 | 34 | 5 |
| tank_thresholds | A_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 34 | 5 |
| tank_thresholds | E2_vs_B | oracle | top1 | -8.82 [-17.65, -2.35] | 4 | 19 | 34 | 5 |
| tank_thresholds | E2_vs_B | oracle | top3 | -14.71 [-25.88, -3.53] | 9 | 34 | 34 | 5 |
| tank_thresholds | E2_vs_B | detector | top1 | 0.00 [0.00, 0.00] | 0 | 0 | 34 | 5 |
| tank_thresholds | E2_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 34 | 5 |
| concealment | E_vs_B | oracle | top1 | -17.14 [-45.71, 0.00] | 0 | 6 | 7 | 5 |
| concealment | E_vs_B | oracle | top3 | -17.14 [-48.57, 5.71] | 1 | 7 | 7 | 5 |
| concealment | E_vs_B | detector | top1 | 0.00 [0.00, 0.00] | 0 | 0 | 7 | 5 |
| concealment | E_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 7 | 5 |
| concealment | A_vs_B | oracle | top1 | -34.29 [-82.86, 22.86] | 8 | 20 | 7 | 5 |
| concealment | A_vs_B | oracle | top3 | -34.29 [-80.00, 20.00] | 7 | 19 | 7 | 5 |
| concealment | A_vs_B | detector | top1 | 0.00 [0.00, 0.00] | 0 | 0 | 7 | 5 |
| concealment | A_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 7 | 5 |
| concealment | E2_vs_B | oracle | top1 | -57.14 [-88.57, -25.71] | 0 | 20 | 7 | 5 |
| concealment | E2_vs_B | oracle | top3 | -37.14 [-60.00, -17.14] | 1 | 14 | 7 | 5 |
| concealment | E2_vs_B | detector | top1 | 0.00 [0.00, 0.00] | 0 | 0 | 7 | 5 |
| concealment | E2_vs_B | detector | top3 | 0.00 [0.00, 0.00] | 0 | 0 | 7 | 5 |

For unseen detector-timed Top-3, Method E vs B was 0.00 pp [0.00, 0.00]. The interval includes zero, so the preregistered success criterion was not met. For oracle timing, unseen Top-3 was -7.95 pp [-13.97, -2.47]. This result does not establish that the methods are equivalent or that performance will generalize to field faults.

## Interpretation and limitations

The earlier localization benchmark evaluated closely related synthetic fault templates to those used to build the signatures, which can make template familiarity appear to be generalization. This independent set separates those exact status/threshold forms from speed reduction, intermittent operation, partial valve setpoints, shifted thresholds, and sensor concealment; the signatures were frozen before these scenarios were evaluated.
Method E did not demonstrate a positive Top-3 advantage over direct SHAP on the unseen detector-timed scenarios. The unseen oracle comparison is reported separately and is not used to replace the preregistered detector-timed primary result. E2 applies per-candidate sensor exclusion, while E uses all channels; neither method receives the actual target's sensor mask.
This is a fixed-network synthetic study. Demand variability is an approximate stochastic perturbation, not a measured utility demand distribution. Several original seen fault cases were not executable by EPANET and were reported as failures. Concealment-only cases do not modify plant hydraulics; the detector did not flag these cases in this run, so detector-timed localization scores are zero for that subgroup. Results do not establish field performance or broad fault-family generalization.

## Reproduction

```powershell
.\.venv\Scripts\python.exe scripts\generate_method_e_generalization_data.py
.\.venv\Scripts\python.exe scratch\run_detection_multiseed.py --training-data data\sim-dataset03\sim-dataset03.csv --output-dir results\method_e_generalization\detector --adjacencies A_CTOWN --seeds 42,123,2024,3407,9999
.\.venv\Scripts\python.exe scratch\run_method_e_generalization.py
```

The first command requires `--force` only to replace existing generated outputs. The signature hash check aborts if the frozen artifact has changed.
