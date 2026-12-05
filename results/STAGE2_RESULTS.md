# Stage 2 Results

## Scope and reproducibility

This report is rendered from the current JSON and CSV research artifacts by `scratch/generate_stage2_artifacts.py`; the reported values are not hand-entered. The experiments use the simulated C-Town network and BATADAL data. They are simulation-based research results, not field validation or evidence of a real attack.

C-Town detection was reused from the five-seed normal-only run (seeds 42, 123, 2024, 3407, 9999; no retraining for release integration). Mean Dataset04 F1 was 0.480 ± 0.030; held-out test F1 was 0.315 ± 0.024. These are benchmark scores, not field performance.

R4 uses five seeds and 50 permutation-SHAP permutations. Detector timing ranks model-positive events before matching them to attack intervals; the separate oracle timing uses labeled intervals only as an explicitly evaluation-only upper bound. The paired attack bootstrap resamples the 14 attacks after averaging each attack's five seed outcomes, with identical sampled attacks for both methods.

## R4 — Root-cause localization

Source: `fair_localization_report.json`, `fair_localization_records.json`, `fair_localization_bootstrap.csv`, and the saved five-seed detector checkpoints.

| Timing | Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Detected / total runs |
|---|---|---:|---:|---:|---:|---:|
| Oracle | A · Raw residual | 17.1 ± 3.9% | 31.4 ± 10.8% | 24.3 ± 6.4% | 58.6 ± 11.7% | 70 / 70 |
| Oracle | B · SHAP | 17.1 ± 6.4% | 28.6 ± 5.1% | 24.3 ± 6.4% | 42.9 ± 7.1% | 70 / 70 |
| Oracle | D · PPR + SHAP | 17.1 ± 6.4% | 28.6 ± 5.1% | 24.3 ± 6.4% | 44.3 ± 6.0% | 70 / 70 |
| Oracle | E · Hydraulic signature | 24.3 ± 3.9% | 44.3 ± 6.0% | 31.4 ± 3.9% | 61.4 ± 6.4% | 70 / 70 |
| Oracle | E2 · Candidate-own masked | 21.4 ± 10.1% | 44.3 ± 10.6% | 34.3 ± 7.8% | 57.1 ± 11.3% | 70 / 70 |
| Detector | A · Raw residual | 18.6 ± 3.9% | 35.7 ± 7.1% | 28.6 ± 7.1% | 48.6 ± 3.2% | 55 / 70 |
| Detector | B · SHAP | 15.7 ± 3.2% | 20.0 ± 6.0% | 21.4 ± 5.1% | 34.3 ± 10.6% | 55 / 70 |
| Detector | D · PPR + SHAP | 15.7 ± 3.2% | 20.0 ± 6.0% | 21.4 ± 5.1% | 35.7 ± 10.1% | 55 / 70 |
| Detector | E · Hydraulic signature | 20.0 ± 6.0% | 32.9 ± 6.4% | 25.7 ± 6.4% | 44.3 ± 10.6% | 55 / 70 |
| Detector | E2 · Candidate-own masked | 15.7 ± 3.2% | 28.6 ± 5.1% | 24.3 ± 3.9% | 35.7 ± 8.7% | 55 / 70 |

Strict matching requires the predicted component label to equal the ground-truth target. Lenient matching accepts a target whose mapped component is among the corresponding network-related candidate labels, as defined by the benchmark scorer. The reported standard deviations describe variation across model seeds; they are not confidence intervals.

Method E compares the absolute permutation-SHAP evidence vector with the frozen hydraulic sensitivity signatures using cosine similarity, retaining all observable sensor channels. The earlier target-aware masking of the true target's sensors has been removed. Changing attack type, target, or concealed-sensor metadata leaves the ranking unchanged. E2 is a separate candidate-wise variant that excludes only the candidate's own mapped sensor channels, never channels selected using the actual target.

The corrected oracle Method E Top-3 is 44.3% versus 41.4% in the preserved target-masked historical report (+2.9 percentage points). The historical figure is retained only as a comparison reference; it is not a target.

### Paired attack bootstrap

Differences are method A minus method B in percentage points. Percentile intervals use 10,000 resamples and seed 20261203.

| Comparison | Timing | Metric | Difference (pp) | 95% CI (pp) | Attacks | Seeds | Resamples |
|---|---|---|---:|---:|---:|---:|---:|
| D vs B | Oracle | top1 | 0.00 | [0.00, 0.00] | 14 | 5 | 10000 |
| D vs B | Oracle | top3 | 0.00 | [0.00, 0.00] | 14 | 5 | 10000 |
| D vs B | Detector | top1 | 0.00 | [0.00, 0.00] | 14 | 5 | 10000 |
| D vs B | Detector | top3 | 0.00 | [0.00, 0.00] | 14 | 5 | 10000 |
| D vs A | Oracle | top1 | 0.00 | [-7.14, 5.71] | 14 | 5 | 10000 |
| D vs A | Oracle | top3 | -2.86 | [-24.29, 18.57] | 14 | 5 | 10000 |
| D vs A | Detector | top1 | -2.86 | [-7.14, 0.00] | 14 | 5 | 10000 |
| D vs A | Detector | top3 | -15.71 | [-34.29, 0.00] | 14 | 5 | 10000 |
| E vs B | Oracle | top1 | 7.14 | [-2.86, 20.00] | 14 | 5 | 10000 |
| E vs B | Oracle | top3 | 15.71 | [0.00, 32.86] | 14 | 5 | 10000 |
| E vs B | Detector | top1 | 4.29 | [0.00, 11.43] | 14 | 5 | 10000 |
| E vs B | Detector | top3 | 12.86 | [0.00, 28.57] | 14 | 5 | 10000 |

These are attack-level paired intervals, not a generalization test. The R4 oracle interval for E versus B touches zero; the corresponding detector interval also touches zero. The independent seen/unseen experiment below is the preregistered generalization analysis.

### Independent seen/unseen Method E evaluation

The original 22 × 43 sensitivity signatures were frozen before evaluation. The signature hash before and after is `df7286be503d30ee28295d2c85e4138790c6904a48e77cf98c2f9bae8f700501`. The generator attempted 117 scenarios: 112 simulated successfully and 5 failed. All 22 assets are represented; the evaluated set includes 39 seen and 73 unseen scenarios. Failed simulations remain in the scenario summary and are excluded from scored metrics.

A simulator-matched normal year used WNTR, 43 sensors, and seeded hourly demand multipliers with 5–10% variability (8760 hourly rows; SHA-256 `2c5e131ad4336cc57ddd32bd38a94e45566b1c4df047bbd643fd3c522b1da44c`). The detector used the existing normal-only 80/20 chronological train/calibration protocol across 50 epochs and 5 seeds. Mean training loss decreased from 0.6847 to 0.3837 across seeds. Normal calibration thresholds had mean 7.073 ± 0.073 (range 7.006–7.173). The detector alarmed in at least one seed for 7/73 unseen scenarios; there were 35/365 unseen scenario-seed runs with alarms. Detector-timed localization counts non-detections as failures. Method D was not part of this independent evaluation.

The following table reports strict and lenient Top-1/Top-3 means ± standard deviations across the five seeds for each evaluated method. The row counts are scenarios, not scenario-seed runs; these deviations are not confidence intervals.

| Group | Timing | Method | Strict Top-1 | Strict Top-3 | Lenient Top-1 | Lenient Top-3 | Scenarios |
|---|---|---|---:|---:|---:|---:|---:|
| seen | oracle | A · Raw residual | 17.9 ± 1.8% | 33.3 ± 5.1% | 28.2 ± 3.1% | 44.6 ± 4.3% | 39 |
| seen | oracle | B · SHAP | 13.3 ± 2.8% | 28.7 ± 5.6% | 16.4 ± 4.3% | 31.3 ± 4.9% | 39 |
| seen | oracle | E2 · Candidate-own masked | 15.4 ± 5.4% | 27.7 ± 7.1% | 16.4 ± 6.4% | 28.7 ± 7.3% | 39 |
| seen | oracle | E · Hydraulic signature | 17.9 ± 6.5% | 31.3 ± 7.6% | 17.9 ± 6.5% | 31.8 ± 6.9% | 39 |
| seen | detector | A · Raw residual | 12.8 ± 0.0% | 16.4 ± 1.4% | 12.8 ± 0.0% | 16.4 ± 1.4% | 39 |
| seen | detector | B · SHAP | 8.2 ± 3.3% | 10.3 ± 4.8% | 8.2 ± 3.3% | 10.3 ± 4.8% | 39 |
| seen | detector | E2 · Candidate-own masked | 10.3 ± 0.0% | 13.3 ± 2.1% | 10.3 ± 0.0% | 13.3 ± 2.1% | 39 |
| seen | detector | E · Hydraulic signature | 11.3 ± 2.9% | 14.4 ± 3.4% | 11.3 ± 2.9% | 14.4 ± 3.4% | 39 |
| unseen | oracle | A · Raw residual | 14.5 ± 0.8% | 26.8 ± 1.6% | 20.8 ± 1.1% | 35.3 ± 2.6% | 73 |
| unseen | oracle | B · SHAP | 19.5 ± 2.3% | 27.7 ± 2.5% | 19.7 ± 1.8% | 27.7 ± 2.5% | 73 |
| unseen | oracle | E2 · Candidate-own masked | 3.3 ± 2.1% | 15.3 ± 2.3% | 3.6 ± 2.5% | 15.9 ± 2.8% | 73 |
| unseen | oracle | E · Hydraulic signature | 12.3 ± 1.0% | 19.7 ± 2.1% | 12.3 ± 1.0% | 19.7 ± 2.1% | 73 |
| unseen | detector | A · Raw residual | 6.8 ± 0.0% | 9.6 ± 0.0% | 6.8 ± 0.0% | 9.6 ± 0.0% | 73 |
| unseen | detector | B · SHAP | 6.0 ± 1.2% | 6.3 ± 0.8% | 6.0 ± 1.2% | 6.3 ± 0.8% | 73 |
| unseen | detector | E2 · Candidate-own masked | 2.2 ± 0.8% | 4.9 ± 0.8% | 2.2 ± 0.8% | 4.9 ± 0.8% | 73 |
| unseen | detector | E · Hydraulic signature | 3.8 ± 0.6% | 6.3 ± 0.8% | 3.8 ± 0.6% | 6.3 ± 0.8% | 73 |

Paired scenario bootstrap comparisons use 10,000 resamples, seed 20261206, and scenario IDs as the independent units; the five seed outcomes are averaged within each scenario before resampling.

| Group | Comparison | Timing | Top-3 difference (pp) | 95% CI (pp) | Scenarios |
|---|---|---|---:|---:|---:|
| seen | A vs B | oracle | 4.62 | [-7.18, 16.92] | 39 |
| seen | A vs B | detector | 6.15 | [0.00, 13.33] | 39 |
| seen | E vs B | oracle | 2.56 | [-9.23, 14.87] | 39 |
| seen | E vs B | detector | 4.10 | [-2.05, 12.82] | 39 |
| seen | E2 vs B | oracle | -1.03 | [-13.85, 12.31] | 39 |
| seen | E2 vs B | detector | 3.08 | [-3.59, 11.79] | 39 |
| unseen | A vs B | oracle | -0.82 | [-12.05, 10.41] | 73 |
| unseen | A vs B | detector | 3.29 | [0.00, 7.40] | 73 |
| unseen | E vs B | oracle | -7.95 | [-13.97, -2.47] | 73 |
| unseen | E vs B | detector | 0.00 | [0.00, 0.00] | 73 |
| unseen | E2 vs B | oracle | -12.33 | [-19.73, -5.48] | 73 |
| unseen | E2 vs B | detector | -1.37 | [-4.11, 0.00] | 73 |

**Preregistered criterion: NOT MET.** Method E beats Method B on Top-3 localization for unseen faults, with a 95% bootstrap confidence interval excluding zero. The unseen detector-timed Method E versus B Top-3 difference was 0.00 pp (95% scenario-bootstrap CI [0.00, 0.00] pp; n=73 scenarios). The interval does not exclude zero, so the criterion was not met. No fault parameters or signatures were changed after observing results.

### R5 — Physical impact and CPIS

Source: `cpis_simulation_report.json`, `cpis_simulation_table.csv`, `cpis_concealment_control_mapping.csv`, and `cpis_pda_timeseries.csv`. The CPIS definition retains the four configured factors: pressure impact, flow/storage impact, service disruption, and infrastructure criticality. The configured weights are pressure_impact=0.30, flow_impact=0.30, service_disruption=0.25, infrastructure_criticality=0.15. CPIS is a prioritization score, not a probability.

WNTR PDA replay succeeded for 14/14 attacks using a 15-minute hydraulic step. Mechanisms: original controls (no observed actuator status): 1, observed actuator-status replay: 7, spoofed sensor drives original PLC rules: 6. For concealment, the explicit assumption is: “The PLC is assumed to have observed the same spoofed tank-level value recorded in the attack dataset.” The spoofed reading drives the PLC decision; actual tank levels remain physical simulation state. This is not a field-validated PLC reconstruction.

A DMA is impacted only if an incident junction-hour has pressure below the 20 m required-pressure threshold or unmet demand above 1e-09 m³/s, and the same condition is absent at that junction-hour in the paired normal run. Per-DMA affected junctions, affected junction-hours, pressure hours, unmet demand, and new-versus-baseline status are preserved in the JSON report. Invalid or missing junction readings fail validation explicitly.

| Attack | Category | Mechanism | CPIS | Pressure factor | Flow/storage factor | Service factor | Criticality factor | Excess pressure-violation junction-hours | Excess unmet demand (m³) | Impacted DMA IDs (n) |
|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | Actuator Manipulation | original_controls_no_observed_actuator_status | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.0000 | 0.00 | 0.000 | None (n=0) |
| 2 | Actuator Manipulation | observed_actuator_status_replay | 0.0923 | 0.0043 | 0.0000 | 0.0040 | 0.6000 | 38.50 | 55.668 | 1;2;4 (n=3) |
| 3 | Sensor Spoofing/Concealment | spoofed_sensor_drives_original_plc_rules | 0.2872 | 0.1305 | 0.2968 | 0.0359 | 1.0000 | 2987.50 | 1253.754 | 1;2;3;4;5 (n=5) |
| 4 | Sensor Spoofing/Concealment | spoofed_sensor_drives_original_plc_rules | 0.1343 | 0.0407 | 0.0000 | 0.0082 | 0.8000 | 1467.50 | 464.270 | 1;2;3;4 (n=4) |
| 5 | Actuator Manipulation | observed_actuator_status_replay | 0.0600 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 0.00 | 0.092 | 1;4 (n=2) |
| 6 | Actuator Manipulation | observed_actuator_status_replay | 0.0902 | 0.0006 | 0.0000 | 0.0000 | 0.6000 | 23.00 | 0.785 | 1;2;4 (n=3) |
| 7 | Actuator Manipulation | observed_actuator_status_replay | 0.1507 | 0.0068 | 0.0954 | 0.0000 | 0.8000 | 286.25 | 2.585 | 1;2;3;4 (n=4) |
| 8 | Sensor Spoofing/Concealment | spoofed_sensor_drives_original_plc_rules | 0.1586 | 0.0745 | 0.0000 | 0.0649 | 0.8000 | 1995.75 | 2709.401 | 1;2;3;4 (n=4) |
| 9 | Sensor Spoofing/Concealment | spoofed_sensor_drives_original_plc_rules | 0.0600 | 0.0000 | 0.0000 | 0.0000 | 0.4000 | 0.00 | 0.008 | 1;2 (n=2) |
| 10 | Actuator Manipulation | observed_actuator_status_replay | 0.0900 | 0.0001 | 0.0000 | 0.0000 | 0.6000 | 1.50 | 0.000 | 1;2;4 (n=3) |
| 11 | Actuator Manipulation | observed_actuator_status_replay | 0.0300 | 0.0001 | 0.0000 | 0.0000 | 0.2000 | 1.25 | 0.000 | 2 (n=1) |
| 12 | Sensor Spoofing/Concealment | spoofed_sensor_drives_original_plc_rules | 0.0900 | 0.0000 | 0.0000 | 0.0000 | 0.6000 | 0.00 | 0.220 | 1;2;4 (n=3) |
| 13 | Actuator Manipulation | observed_actuator_status_replay | 0.0943 | 0.0046 | 0.0083 | 0.0018 | 0.6000 | 140.25 | 85.092 | 1;2;4 (n=3) |
| 14 | Sensor Spoofing/Concealment | spoofed_sensor_drives_original_plc_rules | 0.0300 | 0.0000 | 0.0000 | 0.0000 | 0.2000 | 0.00 | 0.380 | 4 (n=1) |

Weight sensitivity used 1000 Dirichlet(1,1,1,1) draws (seed 42). There were 11 distinct reported CPIS values, 3 tied groups involving 6 attacks (3 tied pairs). Kendall tau-b against the default ranking had mean 0.9755, median 0.9773, and range 0.8840–1.0000. Ties remain ties at reported four-decimal precision; no ID-based tie-break was applied. CPIS versus normalized excess unmet-demand correlation: Spearman ρ=0.846 (n=14; 12 distinct values). This is descriptive because service disruption is itself part of CPIS.

Attack 1 remains at zero CPIS because its paired replay produced no new physical impact. No non-zero impact is forced. The attack-to-sensor/control/actuator mapping and aligned normal/incident timeseries are available in the linked CSV artifacts.

### R6 — Detection-timed recovery

Source: `recovery_benchmark_report.json`. Recovery began at the saved observed detection time and compared no action, top-SHAP naive isolation, a random feasible action, and the optimizer-selected candidate. For concealment cases, post-detection replay resumes the original PLC rules from the saved spoofed observations after the detector time; this remains a simulation assumption.

12 of 14 attacks had a detection-timed evaluation; 2 were not detected and have no post-detection response result. Mean optimizer reduction versus no action was 2.877% for unmet-demand volume and 5.763% for pressure-violation junction-hours. These values are measured simulated outcomes, not evidence of operational effectiveness.

| Attack | Status | Detection delay (h) | Unmet-demand reduction (%) | Pressure-hour reduction (%) |
|---:|---|---:|---:|---:|
| 1 | EVALUATED | 0.00 | 0.000 | 0.000 |
| 2 | NOT_DETECTED | N/A | N/A | N/A |
| 3 | EVALUATED | 4.00 | 0.000 | 0.000 |
| 4 | EVALUATED | 19.00 | 0.000 | 0.000 |
| 5 | EVALUATED | 6.00 | -0.001 | -22.862 |
| 6 | EVALUATED | 11.00 | 0.006 | 4.599 |
| 7 | EVALUATED | 0.00 | 0.000 | 0.000 |
| 8 | EVALUATED | 21.00 | 34.533 | 85.663 |
| 9 | EVALUATED | 1.00 | 0.000 | 0.000 |
| 10 | EVALUATED | 0.00 | -0.003 | 0.949 |
| 11 | EVALUATED | 0.00 | -0.015 | 0.803 |
| 12 | EVALUATED | 32.00 | 0.000 | 0.000 |
| 13 | EVALUATED | 26.00 | 0.000 | 0.000 |
| 14 | NOT_DETECTED | N/A | N/A | N/A |

### Explanation quality

Source: `explanation_quality_report.json`, regenerated with the saved five-seed detector protocol and 50 SHAP permutations. This is an **interval-conditioned, evaluation-only** analysis: ground-truth attack intervals select candidate test windows, and the ensemble-peak residual window within each interval is scored across seeds. The intervals are not model inputs and this analysis does not establish unlabeled explanation performance or detector-timed explanation performance. The top-five SHAP restoration-mask score drop was 207.44 ± 479.85 anomaly-score units; the random-five drop was 16.93 ± 155.40 units. Mean SHAP gain over random was 190.51 units. Cross-seed top-five SHAP Jaccard was 0.470 (70 pairs). SHAP/LIME top-five Jaccard was 0.220, with mean intersection 1.69 of five sensors. Attribution is not causal proof; score-drop variation is high and the two explanation methods show limited overlap.

## Dashboard and integration

The Streamlit research dashboard reads saved inference and benchmark artifacts. Its R4–R6 results view presents detector-time rankings before post-hoc scoring; ground-truth labels are kept in a clearly separated validation expander and are not used to generate rankings. The interactive what-if demo is an in-memory presentation simulation, not an incident reconstruction. Missing reports are shown as unavailable instead of being replaced with hard-coded metrics.

## Figures and reproduction

Publication figures are under `results/final_figures/`: R4 localization, paired seen/unseen bootstrap effects, per-attack CPIS, recovery outcomes, and explanation quality. Error bars are labeled as seed standard deviations or bootstrap confidence intervals, as appropriate; they are not interchanged.

Regenerate the summaries and figures from the repository root:

```powershell
.\.venv\Scripts\python.exe scratch\generate_stage2_artifacts.py
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

The unseen-fault result is conditional on the synthetic scenario family and simulator assumptions. It does not establish real-world fault generalization, field-ready deployment, or validated operational recovery.
