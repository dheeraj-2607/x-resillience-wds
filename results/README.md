# X-Resilience-WDS Results & Research Artifact Index

This index distinguishes the verified five-seed Stage 1 benchmarks, corrected Stage 2 studies, independent Method E generalization, held-out inference, and historical artifacts. Numeric claims in release documentation are sourced from the JSON/CSV outputs listed here.

## Stage 1: Detection and Localization

- `multiseed_detection_report.json` and `multiseed_detection_table.csv`: five seeds (42, 123, 2024, 3407, 9999), each with C-Town and Identity adjacency; Dataset04 and test detection metrics. Mean F1 is 0.480 / 0.315 for C-Town and 0.502 / 0.333 for Identity (Dataset04 / test).
- `fair_localization_report.json`, `fair_localization_records.json`, `fair_localization_table_oracle.csv`, and `fair_localization_table_detector.csv`: corrected Stage 1 localization results for A, B, D, E, and E2 on 22 assets. These runs use five seeds and 50 SHAP permutations; detector rankings are generated before matching ground truth.
- `fair_localization_bootstrap.csv`: paired attack-level bootstrap comparisons for D vs B, D vs A, and E vs B; oracle/detector timing; Top-1/Top-3; 14 attacks; five seeds; 10,000 resamples; seed `20261203`.
- `STAGE1_RESULTS.md`: setup, Tables R1–R3, measured findings, and figures.
- Git tag `stage1-results` identifies the Stage 1 release snapshot; resolve its commit with `git rev-parse stage1-results`.
- `smote_baseline_report.json`: separate supervised Random Forest Dataset04 holdout; not comparable as a normal-only GNN result.

## Stage 2: Hydraulic Impact, Sensitivity, and Recovery

- `sensitivity_signatures.npz`: 22 controllable-asset by 43 sensor hydraulic sensitivity signatures; 8 weekly time offsets and 24-hour PDA simulations.
- `fair_localization_report.json` and its tables/records are the current five-seed R4 artifacts. Oracle Top-1/Top-3: E 24.3 ± 3.9% / 44.3 ± 6.0%; B 17.1 ± 6.4% / 28.6 ± 5.1%.
- `step1_unmasked_method_e/`: preserved earlier unmasked rerun; its per-attack evidence selection was still interval-conditioned.
- `historical/method_e_ground_truth_masked_20261203/`: preserved prior masked-protocol localization artifacts; do not treat these as corrected results.
- `cpis_simulation_report.json` and `cpis_simulation_table.csv`: 14 paired normal/attack PDA replays, including hourly spoofed-value PLC control decisions, actual hydraulic impact, per-DMA new pressure/unmet-demand conditions, and per-attack CPIS factors.
- `cpis_concealment_control_mapping.csv`: attack-to-tank-sensor-to-CTOWN control-rule/actuator mapping, including sensors with no mapped control rule.
- `cpis_pda_timeseries.csv`: 15-minute paired aggregate pressure and demand records for the normal and incident simulations.
- CPIS weight sensitivity uses 1,000 Dirichlet draws (seed 42); tied reported scores remain ties under Kendall tau-b, with no attack-ID tie-break. `STAGE2_RESULTS.md` documents the revised DMA rule and replay assumption.
- `phase2/C2/`: WNTR simulate-and-match localization on Dataset04 and 73 synthetic unseen scenarios. Strict Top-3 was 1/7 and 19/73 respectively; the synthetic G-minus-B paired difference was -1.64 percentage points (95% CI [-14.79, 10.96]), so the preregistered criterion was not met. No simulations failed and the held-out test set was not loaded. `summary.json`, `per_scenario.csv`, `candidate_rankings.csv`, and `simulation_failures.csv` contain per-case outcomes and comparisons; the task README documents the protocol and reproduction command.
- `recovery_benchmark_report.json`: dynamic recovery at observed detection time, comparing no action, top-SHAP naive isolation, random feasible response, and optimizer ranking. Two of 14 attacks were not detected; the regenerated mean optimizer reductions are 2.877% for unmet-demand volume and 5.763% for pressure-violation junction-hours versus no action.
- `explanation_quality_report.json`: interval-conditioned, evaluation-only SHAP top-five fidelity versus random masking, five-seed Jaccard stability, and SHAP/LIME agreement. Ground-truth attack intervals select candidate windows; this does not establish unlabeled or detector-timed explanation performance.
- `STAGE2_RESULTS.md`: artifact-generated R4–R6 results, independent seen/unseen evaluation, explanation quality, limitations, and reproduction commands.
- `scratch/generate_stage2_artifacts.py`: reads the generated JSON/CSV benchmark outputs and rebuilds the Stage 2 report and five publication-quality figure pairs (PNG/PDF).
- `final_figures/F4_r4_localization` through `F8_explanation_quality`: current R4, generalization, R5, R6, and explanation figures. `final_figures/README.md` documents sources and uncertainty.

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
- For a fresh, isolated Step 4 reproduction, use a temporary directory outside `results/`. All paths below are explicit and preserve the release artifacts:

  Prerequisites: create `.venv`, install the package, and run commands from the repository root:

  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install -e .
  ```

  ```powershell
  $audit = Join-Path $env:TEMP "wds-step4-reproduction"
  New-Item -ItemType Directory -Path $audit -Force | Out-Null
  .\.venv\Scripts\python.exe scripts\generate_method_e_generalization_data.py --output-dir $audit --normal-dataset (Join-Path $audit "normal.csv")
  .\.venv\Scripts\python.exe scratch\run_detection_multiseed.py --training-data (Join-Path $audit "normal.csv") --output-dir (Join-Path $audit "detector") --adjacencies A_CTOWN --seeds 42,123,2024,3407,9999
  .\.venv\Scripts\python.exe scratch\run_method_e_generalization.py --output-dir $audit --scenario-data-dir $audit --training-data (Join-Path $audit "normal.csv") --detector-dir (Join-Path $audit "detector")
  ```

  The detector checkpoints and report must be under `<temp>\detector\models\seeds\` and `<temp>\detector\multiseed_detection_report.json`. Evaluation reports are written under `<temp>`. Expected outputs include `synthetic_attack_ground_truth.csv`, `scenario_simulation_summary.json`, `localization_records.json`, `localization_evaluation.csv`, `bootstrap_report.json`, and `final_summary.json`. Reuse a released normal dataset with `--normal-dataset` only if its hash is intentionally frozen; for a fresh run, remove only the exact temporary directory first. Omit `--force` for the first run and add `--force` only to intentionally replace every named generated target in that exact output directory.
- This run evaluated 73 valid unseen scenarios across all 22 assets. The detector alarmed in at least one of five seeds for 7/73 unseen scenarios (35/365 scenario-seed runs; 9.6%); detector-timed localization counts non-detections as failures. The preregistered detector-timed unseen Top-3 E-vs-B difference was 0.00 percentage points [0.00, 0.00], so the criterion was not met. See the final summary for full coverage and subgroup results.

## Held-Out Test Inference

The pre-Stage-2 held-out test-inference artifacts are retained under
`historical/pre_stage2/test_inference_corrected/` for traceability only. Current
Phase II final evaluation reports are under `phase2/F1/` and summarized in
[PHASE2_RESULTS.md](PHASE2_RESULTS.md) (generated once with `XR_FINAL_EVAL=1`
from tagged commit `phase2-final-candidate` at `a1ceb54`).
Test inference is unsupervised; ground-truth intervals are used only in separate
offline benchmarks.

The Step 1 detector-timed ranking uses SHAP evidence and hydraulic signatures without attack-aware masks or interval-conditioned evidence selection. Oracle timing remains a labeled evaluation upper bound. The separate `synthetic_attacks/synthetic_attack_pipeline_report.json` is a historical Stage 3 pipeline output and was not regenerated as part of this Stage 2 release. It predates the corrected label-independent detector-event localization procedure and must not be presented as current R4 evidence. Historical ablations and promotion audits remain available in their existing JSON/CSV/figure artifacts; their numeric results are not interchangeable with the Stage 1 five-seed table. CPIS is a configured prioritization score, not a probability; synthetic hydraulic and recovery simulations are not field-validated operational outcomes.

## Verification

From the repository root on Windows, run `.\\.venv\\Scripts\\python.exe -m pytest tests\\ -v`. Current release documentation is checked by `tests/test_reporting_integrity.py`.
