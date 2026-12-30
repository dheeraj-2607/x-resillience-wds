# X-Resilience-WDS

A spatio-temporal Graph Neural Network framework for detecting operational anomalies in water distribution systems using normal-only forecasting and sensor-topology-aware reasoning.

## Project overview

This project applies a graph-based forecasting model to the BATADAL water distribution benchmark. Instead of learning from attack data, the system is trained on normal operation and flags anomalies when observed sensor behavior deviates sharply from predicted normal dynamics.

The result is an explainable anomaly detection pipeline for cyber-physical water systems, combining:

- graph-based spatial modeling across network topology
- temporal forecasting for multi-step residual prediction
- anomaly threshold calibration on normal data
- episode-level detection and sensor attribution
- operational dashboarding and research artifact generation

---

## At-a-glance metrics

| Item | Result |
|---|---:|
| Model architecture | Spatio-Temporal GNN, direct multi-horizon forecasting (H=12) |
| Default checkpoint | `models/detection_gnn.pt` |
| Median A_CTOWN calibration threshold (five saved seeds) | 3.028633 |
| Detection seeds | 42, 123, 2024, 3407, 9999 |
| C-Town mean F1, Dataset04 / test | 0.480 ± 0.030 / 0.315 ± 0.024 |
| Identity mean F1, Dataset04 / test | 0.502 ± 0.009 / 0.333 ± 0.015 |
| Method E oracle localization, Top-1 / Top-3 | 24.3 ± 3.9% / 44.3 ± 6.0% |
| PDA CPIS weight-rank Kendall tau-b, mean | 0.975 over 1,000 Dirichlet samples |
| Historical Stage 3 scenarios | 71 |
| Step 4 successful seen/unseen scenarios | 112 (39 seen, 73 unseen) |
| Step 4 preregistered Method E criterion | Not met |
| Release verification | `pytest tests/ -v` |

These values come from the repository's Stage 1/2 result artifacts, not the earlier single-checkpoint validation summary. Method E's corrected R4 uses all sensor channels without attack-aware masking; oracle timing remains an explicitly labeled offline evaluation. The corrected PDA CPIS replay evaluates CTOWN control rules using recorded spoofed tank readings while preserving physical tank state, and uses new 20 m pressure/unmet-demand DMA conditions. C-Town adjacency did not improve detection over Identity in these five-seed runs. Recovery outcomes are simulated comparisons and are not field validation.

> Benchmark provenance note: this repository reports only the metrics reproduced by its own scripts and artifacts. Unsupported external benchmark values with a high F1 and ROC-AUC profile are not part of the X-Resilience-WDS benchmark and are intentionally excluded from the project summary.

---

## Why this project matters

Water distribution systems are complex cyber-physical networks where small operational shifts can cascade across pressure, flow, and storage dynamics. The project focuses on identifying abnormal behavior early while avoiding alarmist interpretations that are disconnected from the physical system.

Key scientific principles:

- Learn only from normal system behavior
- Detect deviations using forecasting residuals, not labeled attacks
- Preserve topology-aware sensor relationships
- Separate statistical anomaly detection from confirmatory operational conclusions
- Provide human-readable explanations through sensor attribution and region mapping

---

## Working details

### Modeling approach

The system models the network as a graph where sensors correspond to physically connected infrastructure elements such as junctions, tanks, pump states, and flow measurements. A multi-horizon forecasting head predicts future sensor values from recent history, and residuals are aggregated into a statistical anomaly score.

### Operational workflow

1. Load and preprocess BATADAL time-series data
2. Build topology-aware graph relationships from the C-Town network
3. Train on normal operation only
4. Calibrate a threshold against the normal Dataset03 calibration partition
5. Evaluate predictions against the Dataset04 attack-interval labels
6. Run inference on the held-out test sensor data without labels
7. Aggregate contiguous anomaly episodes and rank sensor drivers
8. Publish results, figures, and dashboard artifacts

The reported GNN workflow does not apply SMOTE. Dataset03 contains normal-operation readings and is split chronologically: its first 80% fits the scaler and model, and its final 20% calibrates the anomaly threshold. Dataset04 is used for benchmark evaluation with the repository's attack-interval annotations; its raw `ATT_FLAG` column contains `-999` for unlabeled rows, so interval labels define the evaluation windows. The local `BATADAL_test_dataset.csv` has no `ATT_FLAG` column, and no separate provenance-verified official row-level test-label file is bundled. Test inference itself uses sensor values without labels; for offline benchmark scoring only, the test attack intervals in `data/ground_truth_attacks.csv` are used as the available label fallback. These interval labels are not model inputs. No resampled attack examples are created from validation or test data.

An optional, separate supervised Random Forest baseline on Dataset04 is available with `python scratch/run_smote_baseline.py`. It chronologically splits Dataset04 before fitting preprocessing, fits imputation and scaling only on the first 80%, and applies SMOTE only to that scaled training partition. The final 20% remains untouched for evaluation; its results are written to `results/smote_baseline_report.json` and are not substituted for the normal-only GNN benchmark.

### Important caveat

This project works on synthetic benchmark data generated by hydraulic simulation rather than real municipal field measurements. That means the outputs are scientifically useful for benchmarking and anomaly detection research, but they are not direct field-validated operational alerts.

---

## Current Stage 2 figures

The current figures are generated from saved R4–R6 and explanation-quality artifacts by
`scratch/generate_stage2_artifacts.py`. See [the figure index](results/final_figures/README.md)
for sources, sample counts, uncertainty labels, and scientific caveats.

![R4 localization accuracy by method and timing](results/final_figures/F4_r4_localization.png)

![Seen and unseen paired bootstrap effects](results/final_figures/F5_method_e_generalization.png)

![CPIS scores by attack](results/final_figures/F6_r5_cpis.png)

![Recovery effect versus no-action baseline](results/final_figures/F7_r6_recovery.png)

![Explanation fidelity, stability, and agreement](results/final_figures/F8_explanation_quality.png)

## Archived figures and dashboard screenshots

The images and dashboard descriptions below are retained for historical reference. They
are not screenshots or evidence from the current integrated results view. Current numeric
claims and figure descriptions are in `results/STAGE2_RESULTS.md` and
`results/final_figures/README.md`.

### 1) Dataset04 validation overview

![Dataset04 validation benchmark](results/final_figures/fig1_dataset04_validation.png)

This legacy figure summarizes an earlier labeled validation run; use `results/multiseed_detection_table.csv` and `results/STAGE1_RESULTS.md` for the current five-seed detection results.

### 2) Forecast horizon comparison

![Forecast horizon comparison](results/final_figures/fig2_h1_vs_h12_horizon.png)

The multi-horizon design is compared against shorter forecasting horizons. This historical ablation is separate from the current C-Town-versus-Identity five-seed experiment.

### 3) Capacity-controlled comparison

![Capacity-controlled experiment](results/final_figures/fig3_capacity_controlled_comparison.png)

A parameter-matched ablation is retained as a historical experiment; current Stage 1 performance and limitations are summarized in `results/STAGE1_RESULTS.md`.

### 4) Held-out test anomaly timeline

![Test anomaly timeline](results/final_figures/fig4_test_anomaly_timeline.png)

This timeline highlights the detection profile over the full held-out test period and shows the anomaly threshold crossing across contiguous episodes.

### 5) Sensor attribution analysis

![Sensor attribution](results/final_figures/fig5_sensor_attribution.png)

The attribution view identifies which sensors contribute most strongly to each anomaly episode, helping connect rising residuals to specific physical components.

### 6) High-severity episode profile

![High-severity episode profile](results/final_figures/fig6_high_severity_episode.png)

Sensor-specific instrument-precision variance floors prevent inactive pump states from producing numerically unbounded residual scores.

### Archived dashboard output generation workflow

This exact screenshot is the output of the dashboard built in `dashboard/app.py`. It is not a live sensor stream; it is a rendered visualization of the model’s saved inference results.

The dashboard flow is:

1. The GNN forecasts normal system behavior on the held-out BATADAL test set.
2. It computes a residual-based anomaly score for each forecasting window.
3. The archived dashboard screenshot was generated from saved inference files under `results/historical/pre_stage2/test_inference_corrected/`; new held-out evaluation artifacts belong under `results/phase2/F1/`.
4. The Streamlit dashboard reads those artifacts, creates a time-series chart, overlays the operational threshold, and highlights anomalous windows.
5. Additional dashboard tabs then show episode severity, sensor attribution, and topology-based interpretation.

## Archived Dashboard Screenshot

![Dashboard screenshot](results/historical/pre_stage2/test_inference_corrected/test_anomaly_timeline.png)

Figure: Operational anomaly dashboard output showing the anomaly-score timeline for the held-out test period. The red dashed baseline represents the calibrated detection threshold, and the highlighted points indicate windows classified as statistical anomalies. This view is generated by loading the saved inference output files into the Streamlit application and visualizing them in an operational dashboard format.

What is happening in this dashboard screenshot:

- The x-axis represents time across the held-out test period.
- The y-axis shows the anomaly score, displayed in the log-scaled format used for a clearer operational view.
- The red dashed horizontal line is the median of the five saved A_CTOWN calibration thresholds, approximately 3.028633, which marks the decision boundary for anomaly detection.
- The red marker points indicate windows that exceeded the threshold and were flagged as statistical anomalies.
- The overall curve shows how the system’s residual deviation rises and falls over time, revealing periods of abnormal hydraulic activity.
- These flagged regions are later grouped into contiguous anomaly episodes for summarization in the dashboard’s episode explorer.

In practical terms, the dashboard is translating the model’s computed anomaly signal into a readable operational timeline so engineers can review when abnormal behavior began, how severe it was, and which sensors contributed most strongly to the deviation.

![Dashboard screenshot](outputs/Screenshot%20(62).png)
Dashboard Overview:The X-Resilience-WDS dashboard provides an overview of the water distribution system monitoring framework, including anomaly detection, sensor attribution, topology mapping, ground-truth validation, and interactive simulation. It displays monitored sensor categories and provides controls to configure and analyze different operational disturbances.

![Dashboard screenshot](outputs/Screenshot%20(63).png)
Anomaly Detection and Simulation: This section allows users to simulate disturbances in monitored components by selecting the component, disturbance type, magnitude, and duration. It displays the affected sensor, baseline and simulated anomaly scores, detection threshold, and model response. The signal plot compares normal and disturbed sensor behavior, while the score chart indicates whether the simulated anomaly exceeds the threshold.

![Dashboard screenshot](outputs/Screenshot%20(64).png)
Root-Cause Analysis and Impact Assessment: This section identifies the suspected source of abnormal behavior using model-based evidence and the configured disturbance information. It traces the affected component through connected network nodes and neighboring sensors, examines potential alternative routes, and provides recommended mitigation actions for investigating and resolving the disturbance.

![Dashboard screenshot](outputs/Screenshot%20(65).png)
Explainable AI Analysis: This section uses SHAP and LIME to explain the sensors contributing to the model's anomaly prediction. It compares the feature importance produced by both methods and maps the selected sensors to their corresponding physical components and topology regions. An agreement indicator highlights differences between the explanations to support cautious interpretation.

![Dashboard screenshot](outputs/Screenshot%20(66).png)
Explainable Incident Summary: This section consolidates the simulation results into a structured incident report containing the affected component, anomaly score, detection threshold, primary evidence, root-cause hypothesis, network impact, SHAP and LIME results, and recommended response. It provides a concise overview for understanding and documenting the simulated incident.

![Dashboard screenshot](outputs/Screenshot%20(67).png)
Dashboard Controls: The sidebar provides controls for selecting the anomaly timeline's display scale and setting a minimum operational severity filter. Users can switch between logarithmic and raw statistical anomaly scores and filter events according to the configured severity threshold, making the displayed results easier to investigate.






---

## Key takeaways

- Five-seed C-Town detection averaged F1 0.480 on Dataset04 and 0.315 on the test set; Identity was slightly higher in these runs.
- Unmasked Method E reached oracle Top-1 24.3 ± 3.9% and Top-3 44.3 ± 6.0% in the regenerated fair-localization benchmark.
- PDA CPIS is a physical-impact prioritization score, not an attack probability; see `results/cpis_simulation_report.json`.
- Recovery evaluation detected 12 of 14 attacks; mean optimizer reductions were 2.877% for unmet-demand volume and 5.763% for pressure-violation junction-hours versus no action. These are simulation outcomes, not operational effectiveness.
- Sensor attribution and hydraulic localization are explanatory evidence, not proof of malicious intent or field-validated causality.
- Sensor-specific variance floors bound residual normalization for sensors that are inactive during normal calibration.
- The project is designed for research-grade operational analysis, with careful terminology and dashboarding to avoid overstating findings.

---

## Repository structure

```text
X-Resilience-WDS/
├── configs/
│   └── config.yaml
├── dashboard/
│   ├── app.py
│   └── README.md
├── data/
│   ├── raw/
│   └── processed/
├── models/
│   ├── detection_gnn.pt
│   └── backups/
├── results/
│   ├── final_figures/
│   ├── historical/
│   ├── phase2/
│   ├── *.json
│   ├── *.csv
│   └── README.md
├── scratch/
│   ├── run_*.py
│   └── audit_*.py
├── src/
│   ├── detection/
│   ├── explainability/
│   ├── impact/
│   ├── localization/
│   ├── network/
│   ├── recovery/
│   ├── root_cause/
│   ├── README.md
│   └── __init__.py
├── tests/
├── requirements.txt
├── .gitignore
├── README.md
└── .venv/
```

---

## Running the project

### Install dependencies (if needed)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

### Run the full test suite

```bash
.\.venv\Scripts\python.exe -m pytest tests\ -v
```

### Launch the dashboard

```bash
.venv\Scripts\python.exe -m streamlit run dashboard/app.py --server.port 8501
```

---

## Project outputs and artifacts

The repository produces several types of outputs:

- model checkpoints in `models/`
- benchmark metric reports in `results/`
- validation and ablation studies as JSON/CSV results
- high-resolution publication figures in `results/final_figures/`
- operational dashboard summaries and sensitivity analysis
- episode-level anomaly tables for test inference

Notable files:

- `results/PHASE2_RESULTS.md` (final Phase II evaluation from tagged commit `phase2-final-candidate` at `a1ceb54`)
- `results/phase2/F1/` (held-out detection, localization, Method G, corrected CPIS, and D1 recovery tables)
- `results/STAGE2_RESULTS.md`
- `results/historical/pre_stage2/production_readiness/FINAL_PUBLICATION_READINESS.md`
- `results/final_figures/README.md`
- `scratch/generate_stage2_artifacts.py`
- `results/historical/pre_stage2/test_inference_corrected/test_anomaly_episodes.csv`
- `results/historical/pre_stage2/test_inference_corrected/test_anomaly_scores.csv`
- `results/fair_localization_report.json`
- `results/method_e_generalization/final_summary.json`
- `results/cpis_simulation_report.json`
- `results/recovery_benchmark_report.json`

---

## Summary

X-Resilience-WDS is a simulation-based research framework for water-distribution-system anomaly detection, localization, physical impact assessment, and recovery comparisons. Results are benchmark findings, not field-validated operational alerts or evidence of confirmed attack attribution.

Its main value is not simply classification accuracy, but the combination of:

- normal-only forecasting and anomaly detection
- topology-aware sensor attribution and hydraulic sensitivity signatures
- paired simulated impact and recovery comparisons
- traceable analysis artifacts for validation and review

This makes it a strong foundation for further work in resilient monitoring, infrastructure risk detection, and cyber-physical validation studies.
