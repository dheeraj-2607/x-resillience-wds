# Stage 2 Results

## Scope and experimental setup

Stage 2 adds physics-informed localization, pressure-dependent-demand (PDA) impact analysis, dynamic recovery comparisons, and a synthetic attack pipeline. The underlying network is `data/raw/CTOWN.INP`; WNTR simulations use `EpanetSimulator`, PDA demand, minimum pressure 0 m, and required pressure 20 m. Synthetic data are research scenarios, not field observations or attack evidence from an operating utility.

The generator produced 71 scenarios with seed `20261019`, sampled start times over a 168-hour horizon, and durations of 6, 12, 24, 48, or 72 hours. Scenario families were actuator manipulation (41), PLC tank-level threshold tampering (23), and tank-level concealment (7). Each sensor CSV uses BATADAL channel names, hourly timestamps, and `ATT_FLAG`; ground truth and per-scenario CSVs are in `synthetic_attack_ground_truth.csv` and `synthetic_attacks/scenarios/`.

Detection uses the five Stage 1 C-Town checkpoints (seeds 42, 123, 2024, 3407, 9999). Hydraulic sensitivity signatures use 22 assets, 43 channels, two fault modes per asset, and eight weekly start offsets. Tank T6 has no PLC threshold rule in the source INP, so its sensitivity case uses a documented initial-level perturbation fallback. For historical attacks, actuator replay uses available status telemetry and tank-level onset state; attacks without an observed actuator channel are treated as sensor/plant replay without invented commands.

## Table R4: SHAP and hydraulic signature localization

Source: `step1_label_independent_events/fair_localization_table_oracle.csv`, `step1_label_independent_events/fair_localization_table_detector.csv`, and `step1_label_independent_events/fair_localization_table_r4.csv`. Values are five-seed mean +/- standard deviation for strict Top-1/Top-3; concealment columns are the attack-type subset. No paired bootstrap intervals are included yet; those are the next roadmap step.

| Timing | Method | Top-1 (%) | Top-3 (%) |
|---|---|---:|---:|
| Oracle | A: Raw residual | 17.1 +/- 3.9 | 31.4 +/- 10.8 |
| Oracle | B: SHAP alone | 17.1 +/- 6.4 | 28.6 +/- 5.1 |
| Oracle | D: PPR + SHAP | 17.1 +/- 6.4 | 28.6 +/- 5.1 |
| Oracle | E: Hydraulic signature, unmasked | 24.3 +/- 3.9 | 44.3 +/- 6.0 |
| Oracle | E2: Candidate-own-sensor masked | 21.4 +/- 10.1 | 44.3 +/- 10.6 |
| Detector | A: Raw residual | 18.6 +/- 3.9 | 35.7 +/- 7.1 |
| Detector | B: SHAP alone | 15.7 +/- 3.2 | 20.0 +/- 6.0 |
| Detector | D: PPR + SHAP | 15.7 +/- 3.2 | 20.0 +/- 6.0 |
| Detector | E: Hydraulic signature, unmasked | 20.0 +/- 6.0 | 32.9 +/- 6.4 |
| Detector | E2: Candidate-own-sensor masked | 15.7 +/- 3.2 | 28.6 +/- 5.1 |

Method E ranks the 22 assets by cosine similarity between absolute permutation-SHAP evidence and each hydraulic response signature, using all sensor channels for every attack. The previous attack-type/target-aware exclusion used ground truth to remove the true target's sensors in spoof/concealment cases; it has been removed. Corrected rankings are invariant to changes in attack type, target, affected-sensor, and concealed-sensor metadata. E2 is a separate candidate-wise variant: for each candidate, it excludes only sensors mapped to that candidate, using the sensor-to-component mapping, then computes cosine similarity. Zero norms score as zero and ties use asset-label order.

The corrected E oracle Top-3 is 2.9 percentage points above its prior masked result (44.3% vs 41.4%) and 15.7 points above SHAP alone (28.6%). Oracle timing is explicitly ground-truth-conditioned evaluation, not inference. Detector-time rankings now come from predicted alarm episodes formed before matching to attack intervals; their Top-3 is 32.9% for E and 20.0% for SHAP alone. These are descriptive comparisons, not paired-bootstrap conclusions. E2 matches E on oracle Top-3 (44.3%) but has lower Top-1 and greater seed variability; detector-time E2 Top-3 is 28.6%. Historical masked artifacts are preserved in `historical/method_e_ground_truth_masked_20261203/`. The prior unmasked but interval-conditioned run is preserved in `step1_unmasked_method_e/`; current label-independent detector-event outputs are in `step1_label_independent_events/`.

The corrected benchmark aggregate is:

| Timing | A: Raw residual Top-1/Top-3 | B: SHAP Top-1/Top-3 | D: PPR + SHAP Top-1/Top-3 | E: Signature Top-1/Top-3 | E2: Own-masked signature Top-1/Top-3 |
|---|---:|---:|---:|---:|---:|
| Oracle | 17.1% / 31.4% | 17.1% / 28.6% | 17.1% / 28.6% | 24.3% / 44.3% | 21.4% / 44.3% |
| Detector | 18.6% / 35.7% | 15.7% / 20.0% | 15.7% / 20.0% | 20.0% / 32.9% | 15.7% / 28.6% |

Method E improved over the prior 41.4% historical oracle Top-3 reference to 44.3% in the corrected run. It should be read as comparable or improved in this benchmark, not forced to reproduce the historical reference. Method E retains every observed channel and is invariant to attack metadata. E2 differs only by applying each candidate asset's own sensor-map mask while never using the actual attacked asset.

## Paired attack-level bootstrap

A paired bootstrap used 14 attacks, five seeds per attack, and 10,000 resamples with fixed seed `20261203`. Each attack was averaged over seeds before attack-level replacement sampling; identical sampled attack indices were used for both methods. Differences are in percentage points.

| Method pair | Timing | Metric | Difference (pp) | 95% CI (pp) | A-only runs | B-only runs | Attacks | Seeds |
|---|---|---|---:|---:|---:|---:|---:|---:|
| D vs B | Oracle | Top-1 | 0.00 | [0.00, 0.00] | 0 | 0 | 14 | 5 |
| D vs B | Oracle | Top-3 | 0.00 | [0.00, 0.00] | 0 | 0 | 14 | 5 |
| D vs B | Detector | Top-1 | 0.00 | [0.00, 0.00] | 0 | 0 | 14 | 5 |
| D vs B | Detector | Top-3 | 0.00 | [0.00, 0.00] | 0 | 0 | 14 | 5 |
| D vs A | Oracle | Top-1 | 0.00 | [-7.14, 5.71] | 2 | 2 | 14 | 5 |
| D vs A | Oracle | Top-3 | -2.86 | [-24.29, 18.57] | 10 | 12 | 14 | 5 |
| D vs A | Detector | Top-1 | -2.86 | [-7.14, 0.00] | 1 | 3 | 14 | 5 |
| D vs A | Detector | Top-3 | -15.71 | [-34.29, 0.00] | 3 | 14 | 14 | 5 |
| E vs B | Oracle | Top-1 | 7.14 | [-2.86, 20.00] | 6 | 1 | 14 | 5 |
| E vs B | Oracle | Top-3 | 15.71 | [0.00, 32.86] | 13 | 2 | 14 | 5 |
| E vs B | Detector | Top-1 | 4.29 | [0.00, 11.43] | 3 | 0 | 14 | 5 |
| E vs B | Detector | Top-3 | 12.86 | [0.00, 28.57] | 10 | 1 | 14 | 5 |

Method E vs Method B:
- Oracle Top-1: +7.14 percentage points [-2.86, 20.00].
- Oracle Top-3: +15.71 percentage points [0.00, 32.86].
- Detector Top-1: +4.29 percentage points [0.00, 11.43].
- Detector Top-3: +12.86 percentage points [0.00, 28.57].

All E-versus-B intervals include zero, including the detector intervals whose lower bound is zero; therefore no E-versus-B improvement is called statistically supported. These sample-specific percentile intervals do not establish generalization.

For detector timing, contiguous model-positive windows are grouped into alarm episodes and ranked without attack labels; labeled intervals are consulted only afterward to associate those already-ranked episodes with incidents for scoring. The oracle row deliberately selects evidence inside the labeled interval as an evaluation upper bound and is not an inference result. The synthetic pipeline code now selects localization evidence from model alarms, but its saved Stage 3 report predates this correction and remains historical until Step 6.

## Table R5: PDA physical CPIS and weight sensitivity

Source: `cpis_simulation_report.json`. Four dimensionless CPIS factors represent pressure-violation junction-hours, excess net tank-storage loss, excess unmet demand, and newly impacted DMA zones, normalized to [0, 1] against each paired normal replay. Physical volumes are retained in m^3; pressure head deficit is reported in m and m·h.

| Measure | Result |
|---|---:|
| Historical attack replays | 14 |
| Dirichlet weight vectors | 1,000 |
| Kendall tau vs default CPIS ranking, mean | 0.9929 |
| Kendall tau vs default CPIS ranking, median | 1.0000 |
| Kendall tau range | 0.9211–1.0000 |
| Spearman correlation, CPIS vs excess unmet-demand factor | 0.8639 |

Only attacks that changed simulated plant behavior relative to the paired baseline receive positive excess-impact factors. Sensor-only spoofing rows with no observed actuator change therefore have zero physical hydraulic delta in this replay design; they are not assigned fabricated hydraulic consequences.

## Table R6: Detection-timed recovery

Source: `recovery_benchmark_report.json`. Response begins from a WNTR state snapshot at the median observed C-Town detection delay across the five seeds. Baseline 0 continues the incident; Baseline 1 isolates the top-SHAP component (or a nearest isolatable link when needed); Baseline 2 samples an action only from optimizer actions actually marked feasible.

| Measure | Result |
|---|---:|
| Historical attacks | 14 |
| Attacks with a detection timestamp | 12 |
| Attacks not detected | 2 |
| Mean optimizer reduction in unmet-demand volume vs no action | -0.0015% |
| Mean optimizer reduction in pressure-violation junction-hours vs no action | 0.1025% |

The measured mean response benefit is negligible: the optimizer did not materially reduce unmet demand in these scenarios. Missed attacks have no post-detection response comparison; random feasible baselines are marked unavailable when no candidate meets the configured feasibility checks. These results do not establish operational recovery effectiveness.

## Synthetic pipeline: scenario-level 95% confidence intervals

Source: `synthetic_attacks/synthetic_attack_pipeline_report.json`. Intervals are percentile bootstrap intervals over 71 scenarios (2,000 resamples), with detection statistics averaged over five trained C-Town seeds per scenario.

This saved Stage 3 report predates the Step 1 unmasking change. Its Method E localization values remain historical masked-protocol outputs and are not represented as corrected; Stage 3 regeneration is reserved for roadmap Step 6.

| Metric | Mean | 95% CI |
|---|---:|---:|
| Detection F1 | 0.2381 | 0.1732–0.3104 |
| Detection precision | 0.3102 | 0.2362–0.3856 |
| Detection recall | 0.3249 | 0.2354–0.4190 |
| Method E localization Top-1 | 32.4% | 22.5–43.7% |
| Method E localization Top-3 | 53.5% | 42.3–64.8% |
| Physical CPIS | 0.0178 | 0.0127–0.0232 |
| Optimizer unmet-demand reduction | -0.0003% | -0.0007–0.0001% |
| Optimizer pressure-violation reduction | -0.3716% | [-1.0757%, -0.0025%] |

The synthetic results are conditional on this generated scenario mix and should not be read as generalization estimates for real attacks. Mean recovery effects are negligible and slightly adverse in the simulation. The selected dashboard walkthrough is `SYN-011`, chosen from scenarios with both detector hits and a completed recovery evaluation; it is not the maximum-impact scenario if that scenario was not detected.

## Explanation quality

`explanation_quality_report.json` reports top-five SHAP masking fidelity against 20 random five-sensor masks, pairwise SHAP top-five Jaccard across five seeds on a shared ensemble-selected attack window, and SHAP/LIME overlap. Mean SHAP gain over random masking was 190.51 anomaly-score units; mean cross-seed Jaccard was 0.470; mean SHAP/LIME Jaccard was 0.220 (mean intersection 1.69 of 5 sensors). Large score-drop dispersion is retained in the JSON rather than hidden by a single point estimate.

## Reproduction

Run from the repository root with the project virtual environment:

```powershell
.\.venv\Scripts\python.exe scripts\generate_synthetic_attacks.py --scenario-count 71 --seed 20261019
.\.venv\Scripts\python.exe -m src.explainability.evaluate_explanations
.\.venv\Scripts\pytest.exe tests\ -v
```

The synthetic pipeline requires the Stage 1 C-Town seed checkpoints and `results/sensitivity_signatures.npz`. The historical Stage 1 results are documented in `STAGE1_RESULTS.md`; source benchmark artifacts and current summaries are indexed in `README.md` and `results/README.md`.
