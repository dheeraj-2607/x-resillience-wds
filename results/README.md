# X-Resilience-WDS Results & Research Artifact Index

This index distinguishes the verified five-seed Stage 1 benchmarks, Stage 2 physical studies, held-out inference, and historical ablations. Numeric claims in release documentation should be sourced from the JSON/CSV artifacts listed here.

## Stage 1: Detection and Localization

- `multiseed_detection_report.json` and `multiseed_detection_table.csv`: five seeds (42, 123, 2024, 3407, 9999), each with C-Town and Identity adjacency; Dataset04 and test detection metrics. Mean F1 is 0.480 / 0.315 for C-Town and 0.502 / 0.333 for Identity (Dataset04 / test).
- `fair_localization_report.json`, `fair_localization_records.json`, `fair_localization_table_oracle.csv`, and `fair_localization_table_detector.csv`: corrected Stage 1 localization methods and random baseline on 22 assets. These runs use five seeds and 50 SHAP permutations.
- `fair_localization_bootstrap.csv`: paired attack-level bootstrap comparisons for D vs B, D vs A, and E vs B; oracle/detector timing; Top-1/Top-3; 14 attacks; five seeds; 10,000 resamples; seed `20261203`.
- `STAGE1_RESULTS.md`: setup, Tables R1–R3, measured findings, and figures.
- Git tag `stage1-results` identifies the Stage 1 release snapshot; resolve its commit with `git rev-parse stage1-results`.
- `smote_baseline_report.json`: separate supervised Random Forest Dataset04 holdout; not comparable as a normal-only GNN result.

## Stage 2: Hydraulic Impact, Sensitivity, and Recovery

- `sensitivity_signatures.npz`: 22 controllable-asset by 43 sensor hydraulic sensitivity signatures; 8 weekly time offsets and 24-hour PDA simulations.
- `step1_label_independent_events/`: five-seed, 50-permutation R4 artifacts. Detector event rankings are produced from model-positive episodes before labeled-attack matching. Oracle Top-1/Top-3: E 24.3 +/- 3.9% / 44.3 +/- 6.0%; B 17.1 +/- 6.4% / 28.6 +/- 5.1%.
- `step1_unmasked_method_e/`: preserved earlier unmasked rerun; its per-attack evidence selection was still interval-conditioned.
- `historical/method_e_ground_truth_masked_20261203/`: preserved prior masked-protocol localization artifacts; do not treat these as corrected results.
- `cpis_simulation_report.json`: 14 historical attack replays with paired normal PDA baselines, physical CPIS factors, m³ volumes, meter-based head deficits, and 1,000 Dirichlet weight draws.
- `recovery_benchmark_report.json`: dynamic recovery at observed detection time, comparing no action, top-SHAP naive isolation, random feasible response, and optimizer ranking. Two of 14 attacks were not detected; they have no response result.
- `explanation_quality_report.json`: SHAP top-five fidelity versus random masking, five-seed Jaccard stability, and SHAP/LIME agreement.
- `STAGE2_RESULTS.md`: physical-study setup, Tables R4–R6, synthetic pipeline statistics, limitations, and reproducibility commands.

## Stage 3: Synthetic Pipeline

- `synthetic_attack_ground_truth.csv`: master table for 71 scenarios.
- `synthetic_attacks/scenarios/SYN-*.csv`: BATADAL-formatted sensor traces and attack flags.
- `synthetic_attacks/synthetic_attack_pipeline_report.json`: 5-seed detection, Method E localization, PDA CPIS, recovery outcomes, and scenario-bootstrap 95% confidence intervals.
- Generated scenario families: actuator manipulation, tank control-threshold tampering, and tank-level concealment; durations span 6–72 hours.

## Step 4: Independent Method E Generalization

- `../configs/method_e_generalization.json`: frozen signature hash, scenario and demand seeds, detector protocol, bootstrap seed, and the preregistered success criterion.
- `../scripts/generate_method_e_generalization_data.py`: WNTR normal-year and seen/unseen scenario generator. The generated simulator training CSV and its metadata are in `../data/sim-dataset03/`.
- `method_e_generalization/frozen_signature_manifest.json`: signature contents and SHA-256 verified before and after the evaluation; the original `sensitivity_signatures.npz` is not rebuilt or changed.
- `method_e_generalization/synthetic_attack_ground_truth.csv` and `method_e_generalization/scenario_simulation_summary.csv`: scenario parameters, targets, timing, random seed, and simulation status, including failures.
- `method_e_generalization/detector/multiseed_detection_report.json`: five-seed simulator-trained detector report, training convergence, calibration thresholds, and Dataset04/test metrics for context.
- `method_e_generalization/localization_records.json` and `method_e_generalization/localization_evaluation.csv`: per-scenario predictions and strict/lenient Top-1/Top-3 results, split by seen/unseen, actuator, tank threshold, concealment, and timing.
- `method_e_generalization/bootstrap_report.json`: paired scenario-level confidence intervals for E vs B, A vs B, and E2 vs B, using 10,000 resamples.
- `method_e_generalization/final_summary.json` and `method_e_generalization/final_research_summary.md`: preregistered criterion and complete measured findings.
- Reproduce with `scripts/generate_method_e_generalization_data.py`, `scratch/run_detection_multiseed.py --training-data ... --adjacencies A_CTOWN`, and `scratch/run_method_e_generalization.py`. The primary success criterion uses unseen detector-timed Top-3; oracle timing is separately labeled as an evaluation upper bound.
- This run evaluated 73 valid unseen scenarios across all 22 assets. The detector alarmed in at least one of five seeds for 7/73 unseen scenarios (35/365 scenario-seed runs; 9.6%); detector-timed localization counts non-detections as failures. The preregistered detector-timed unseen Top-3 E-vs-B difference was 0.00 percentage points [0.00, 0.00], so the criterion was not met. See the final summary for full coverage and subgroup results.

## Held-Out Test Inference

`test_inference/corrected/` contains the saved test scores, contiguous episodes, sensor attribution, and calibrated threshold. The current threshold is 2.943899. Test inference is unsupervised; ground-truth intervals are used only in separate offline benchmarks.

The Step 1 detector-timed ranking uses SHAP evidence and hydraulic signatures without attack-aware masks or interval-conditioned evidence selection. Oracle timing remains a labeled evaluation upper bound. The Stage 3 synthetic report remains from the prior protocol until roadmap Step 6 regenerates it. Historical ablations and promotion audits remain available in their existing JSON/CSV/figure artifacts. Their numeric results are not interchangeable with the Stage 1 five-seed table. CPIS is a configured prioritization score, not a probability; synthetic hydraulic and recovery simulations are not field-validated operational outcomes.

## Verification

Run the full test suite from the repository root with `pytest tests/ -v`. Current release documentation is checked by `tests/test_reporting_integrity.py`.
