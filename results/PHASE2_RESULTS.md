# Phase II final evaluation

Generated 2026-12-29 from repository base `a1ceb54c19c078f80fdc5cb3aac6dda2a0c4af01`.

This is the one-time held-out Phase F evaluation. It uses the five newly reconstructed A3 checkpoints; it is not a reproduction of unavailable original checkpoints. The held-out file was loaded only by this run.

## Detection and fusion

| Dataset | Detector | F1 (mean ± s.d.; median) | Recall (mean ± s.d.; median) | Normal-hour FP (mean; median) | Attacks detected (per seed) |
|---|---|---:|---:|---:|---|
| Dataset04 | B1 | 0.289 ± 0.000; 0.289 | 0.169 ± 0.000; 0.169 | 0.0; 0.0 | 5/5/5/5/5 |
| Dataset04 | B2 | 0.303 ± 0.000; 0.303 | 0.179 ± 0.000; 0.179 | 0.0; 0.0 | 6/6/6/6/6 |
| Dataset04 | B3 | 0.233 ± 0.000; 0.233 | 0.941 ± 0.000; 0.941 | 3017.0; 3017.0 | 7/7/7/7/7 |
| Dataset04 | Fused_OR | 0.238 ± 0.001; 0.237 | 0.963 ± 0.003; 0.961 | 3019.2; 3019.0 | 7/7/7/7/7 |
| Dataset04 | GNN_mean | 0.473 ± 0.012; 0.468 | 0.339 ± 0.011; 0.343 | 46.8; 45.0 | 6/6/6/6/6 |
| Test Dataset | B1 | 0.000 ± 0.000; 0.000 | 0.000 ± 0.000; 0.000 | 0.0; 0.0 | 0/0/0/0/0 |
| Test Dataset | B2 | 0.301 ± 0.000; 0.301 | 0.177 ± 0.000; 0.177 | 0.0; 0.0 | 4/4/4/4/4 |
| Test Dataset | B3 | 0.353 ± 0.000; 0.353 | 0.931 ± 0.000; 0.931 | 1361.0; 1361.0 | 7/7/7/7/7 |
| Test Dataset | Fused_OR | 0.362 ± 0.000; 0.362 | 0.963 ± 0.000; 0.963 | 1365.8; 1366.0 | 7/7/7/7/7 |
| Test Dataset | GNN_mean | 0.308 ± 0.017; 0.310 | 0.205 ± 0.015; 0.206 | 51.0; 51.0 | 5/5/5/5/5 |

Per-seed metrics, attack delays, and normal-hour false alarms are in `results/phase2/F1/detection_by_seed.csv` and `results/phase2/F1/detection_by_attack.csv`.

## Localization

| Dataset | Timing | Method | Strict Top-1 (mean ± s.d.; median) | Strict Top-3 (mean ± s.d.; median) |
|---|---|---|---:|---:|
| Dataset04 | detector | A_raw_residual | 2.9% ± 6.4%; 0.0% | 17.1% ± 12.0%; 14.3% |
| Dataset04 | detector | B_shap_direct_no_graph | 17.1% ± 6.4%; 14.3% | 34.3% ± 7.8%; 28.6% |
| Dataset04 | detector | F_physics_asset_rank | 8.6% ± 7.8%; 14.3% | 40.0% ± 12.0%; 42.9% |
| Dataset04 | detector | random_guess | 0.0% ± 0.0%; 0.0% | 17.1% ± 15.6%; 14.3% |
| Dataset04 | oracle | A_raw_residual | 0.0% ± 0.0%; 0.0% | 11.4% ± 12.0%; 14.3% |
| Dataset04 | oracle | B_shap_direct_no_graph | 2.9% ± 6.4%; 0.0% | 17.1% ± 12.0%; 14.3% |
| Dataset04 | oracle | F_physics_asset_rank | 2.9% ± 6.4%; 0.0% | 54.3% ± 6.4%; 57.1% |
| Dataset04 | oracle | random_guess | 14.3% ± 14.3%; 14.3% | 22.9% ± 21.7%; 14.3% |
| Test Dataset | detector | A_raw_residual | 42.9% ± 10.1%; 42.9% | 62.9% ± 7.8%; 57.1% |
| Test Dataset | detector | B_shap_direct_no_graph | 34.3% ± 12.8%; 28.6% | 60.0% ± 18.6%; 57.1% |
| Test Dataset | detector | F_physics_asset_rank | 14.3% ± 10.1%; 14.3% | 34.3% ± 7.8%; 28.6% |
| Test Dataset | detector | random_guess | 2.9% ± 6.4%; 0.0% | 5.7% ± 7.8%; 0.0% |
| Test Dataset | oracle | A_raw_residual | 42.9% ± 10.1%; 42.9% | 62.9% ± 7.8%; 57.1% |
| Test Dataset | oracle | B_shap_direct_no_graph | 34.3% ± 12.8%; 28.6% | 54.3% ± 12.0%; 57.1% |
| Test Dataset | oracle | F_physics_asset_rank | 25.7% ± 15.6%; 28.6% | 48.6% ± 7.8%; 42.9% |
| Test Dataset | oracle | random_guess | 2.9% ± 6.4%; 0.0% | 17.1% ± 18.6%; 14.3% |

### Method G (simulate-and-match, single ranking per alert)

| Dataset | Timing | Evaluated / Total | Strict Top-1 | Strict Top-3 |
|---|---|---:|---:|---:|
| Dataset04 | detector | 7/7 | 1/7 (14.3%) | 2/7 (28.6%) |
| Dataset04 | oracle | 7/7 | 0/7 (0.0%) | 1/7 (14.3%) |
| Test Dataset | detector | 7/7 | 1/7 (14.3%) | 3/7 (42.9%) |
| Test Dataset | oracle | 7/7 | 1/7 (14.3%) | 3/7 (42.9%) |

Method G is reported separately because it is a single data-driven ranking per attack/timing, not a five-seed model. Full C2 candidate rankings are in `results/phase2/F1/c2_candidate_rankings.csv` and per-attack statuses in `results/phase2/F1/c2_per_attack.csv`.

## Corrected CPIS and recovery

CPIS statuses: {"actuator_replay_policy": "Actuator attacks replay observed status changes. Sensor concealment/threshold attacks evaluate the original CTOWN tank-level rules using the recorded spoofed hourly readings; the corresponding original actuator controls are removed before scheduled replay.", "attack_count": 14, "demand_model": "PDA", "dma_impact_definition": "A DMA is affected when new pressure-violation junction-hours reach 1 or new unmet demand reaches 1 m^3.", "engine": "WNTR EpanetSimulator", "failed_attack_count": 0, "field_validation": "This is a deterministic replay assumption, not a field-validated reconstruction of actual PLC execution.", "hydraulic_timestep_minutes": 15, "min_zone_pressure_violation_junction_hours": 1.0, "min_zone_unmet_demand_m3": 1.0, "minimum_pressure_m": 0.0, "not_simulated_attack_count": 1, "paired_initial_state_assumption": "Normal and attack simulations share pre-attack tank-level and actuator-status readings where available; these values come strictly before attack start. In-attack spoofed readings never replace actual hydraulic tank state. CTOWN.INP initial values are used when pre-attack telemetry is unavailable.", "required_pressure_m": 20.0, "simulation_mechanism_counts": {"observed_actuator_status_replay": 7, "original_controls_no_observed_actuator_status": 1, "spoofed_sensor_drives_original_plc_rules": 6}, "spoofed_value_assumption": "The PLC is assumed to have observed the same spoofed tank-level value recorded in the attack dataset.", "successful_attack_count": 13, "unmet_demand_detection_epsilon_m3_s": 1e-09}.
Attack 1 remains not simulated when no observed actuator trace is available; no score is substituted for it.

Recovery rows: 42 strategy/attack rows, covering 14 distinct attacks. Outcomes retain zero and negative reductions. The true-target, C1 Method F, and C2 simulate-and-match response choices are compared against no action, top-attribution isolation, and one seeded random feasible action.
See `results/phase2/F1/recovery_by_attack.csv` and `results/phase2/F1/cpis_per_attack.csv` for per-attack details.

## Protocol notes

- Detection thresholds and B1/B2/B3 rules were frozen from Dataset03.
- The bundled `BATADAL_test_dataset.csv` has no `ATTACK_FLAG` column; test-set hour-level metrics therefore use the frozen attack-interval table (`data/ground_truth_attacks.csv`) as fallback.
- Method B uses 50 antithetic permutation-SHAP samples per selected evidence window. No threshold or method was tuned on held-out results.
- Recovery is a WNTR/PDA simulation under the preregistered replay assumptions, not a field-validated operational recommendation.
- All detector, localization, CPIS, and recovery values are preserved in the Phase F artifact directory.
