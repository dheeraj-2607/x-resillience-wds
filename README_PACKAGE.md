# X-Resilience-WDS research package

This repository is a simulation-based research framework for normal-only anomaly
detection, sensor attribution, hydraulic root-cause localization, impact prioritization,
and recovery comparisons on BATADAL/C-Town data. It is not a field-validated operational
monitoring or response product.

## Current verified artifacts

- Five-seed C-Town and Identity detection results: `results/multiseed_detection_report.json`
  and `results/multiseed_detection_table.csv`.
- Corrected fair localization and paired attack bootstrap:
  `results/fair_localization_report.json`, `results/fair_localization_records.json`, and
  `results/fair_localization_bootstrap.csv`. Method E inference does not use attack labels,
  concealed-sensor identities, or target-aware sensor masks.
- Independent seen/unseen Method E evaluation:
  `results/method_e_generalization/final_summary.json`,
  `results/method_e_generalization/localization_evaluation.csv`, and
  `results/method_e_generalization/bootstrap_report.json`. The preregistered unseen
  detector-timed Top-3 criterion was not met.
- Concealment-aware CPIS replays: `results/cpis_simulation_report.json`,
  `results/cpis_simulation_table.csv`, `results/cpis_concealment_control_mapping.csv`, and
  `results/cpis_pda_timeseries.csv`.
- Detection-timed recovery and explanation quality:
  `results/recovery_benchmark_report.json` and
  `results/explanation_quality_report.json`.
- Artifact-generated Stage 2 report and figures:
  `results/STAGE2_RESULTS.md` and `results/final_figures/`.

The Stage 2 report and figure captions state the data provenance, timing conventions,
uncertainty definitions, paired-simulation assumptions, and limitations. Historical
reports and figures remain identified as such and are not substituted for current outputs.

## Reproduce and validate

Use the project environment from the repository root on Windows:

```powershell
.\.venv\Scripts\python.exe scratch\run_fair_localization.py
.\.venv\Scripts\python.exe -m src.impact.cpis
.\.venv\Scripts\python.exe -m src.recovery.optimizer
.\.venv\Scripts\python.exe -m src.explainability.evaluate_explanations
.\.venv\Scripts\python.exe scratch\generate_stage2_artifacts.py
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

The independent Method E scenario generation/training workflow is documented in
`results/README.md` and `results/method_e_generalization/final_research_summary.md`.
Existing verified detector checkpoints may be reused when the saved experiment
configuration and hashes match; retraining is not needed to render summaries or figures.

## Interpretation limits

All reported hydraulic outcomes are WNTR simulations. CPIS is a dimensionless
prioritization score, not an attack probability. Oracle localization uses labeled
intervals only as a separate evaluation upper bound. Scenario bootstrap resampling uses
scenario IDs, and attack bootstrap resampling uses attack IDs; model seeds are not treated
as independent incidents. No result establishes field accuracy, confirmed malicious
attribution, or validated operational recovery.
