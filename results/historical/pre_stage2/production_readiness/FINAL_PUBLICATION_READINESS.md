# Final Publication Readiness — Stage 2

## Status

Stage 2 integration, benchmark regeneration, dashboard review, and regression testing are complete. This is a simulation-based research release; it is not field validation, operational certification, or proof of real-world attack attribution. Steps 1–5 were completed and their relevant tests and results are included in this release. The preregistered Step 4 success criterion was evaluated as written and was **not met**.

## Completed roadmap work

- **Step 1 — Method E leakage correction:** inference uses observable evidence, frozen hydraulic signatures, and permitted network metadata. Target-aware sensor masking was removed; shuffled attack type, target, and concealed-sensor metadata leave rankings and scores unchanged. Ground truth remains available for post-inference scoring.
- **Step 2 — completed earlier:** its verified implementation and results are retained in the Stage 1 artifacts.
- **Step 3 — completed earlier:** synthetic pipeline artifacts are identified as historical where they are not part of this corrected Stage 2 rerun.
- **Step 4 — independent Method E generalization:** original sensitivity signatures remained frozen (SHA-256 `df7286be503d30ee28295d2c85e4138790c6904a48e77cf98c2f9bae8f700501`). There were 112 successful scenarios, including 39 seen and 73 unseen, covering all 22 assets. The detector-matched experiment was completed; this was not an oracle-only fallback.
- **Step 5 — CPIS correction:** concealment-aware replay drives PLC decisions from recorded spoofed observations while actual simulated tank levels evolve physically. Paired normal/attack replay and the new DMA threshold rule were used to regenerate R5 artifacts.
- **Step 6 — integration and release preparation:** current R4–R6 and explanation artifacts feed the report, figures, and dashboard. Ground-truth validation is separated from inference views; missing reports are represented as unavailable.

## Verified experimental results

- **Detection context:** five-seed C-Town normal-only detector, Dataset04 F1 `0.480 ± 0.030`, held-out test F1 `0.315 ± 0.024`. The saved reproducible detector checkpoints were reused rather than retrained for release integration.
- **R4 localization:** oracle Method E strict Top-3 `44.3 ± 6.0%`; detector-timed strict Top-3 `32.9 ± 6.4%` over five seeds. The corrected oracle result is 2.9 percentage points above the preserved historical target-masked reference (41.4%).
- **Step 4 preregistered criterion:** unseen detector-timed Method E minus Method B Top-3 was `0.00 pp`, 95% scenario-bootstrap CI `[0.00, 0.00]`, `n=73` scenarios. The interval does not exclude zero; criterion **NOT MET**. Do not describe Method E as outperforming Method B on unseen detector-timed Top-3.
- **R5 impact:** paired PDA replay succeeded for `14/14` attacks. The corrected DMA rule counts new pressure-below-20-m or unmet-demand conditions only when absent at the same junction-hour in the paired normal run. CPIS retained its configured factors and weights. Weight sensitivity used 1,000 Dirichlet draws; 11 distinct reported values and three tied groups were preserved without artificial tie-breaking; mean Kendall tau-b was `0.9755`.
- **R6 recovery:** `12/14` attacks had a detection-timed evaluation; two were not detected. Mean simulated optimizer reductions versus no action were `2.877%` unmet-demand volume and `5.763%` pressure-violation junction-hours. Negative and zero outcomes are retained.
- **Explanation quality:** five-seed, 50-permutation benchmark reported top-five SHAP restoration-mask score drop `207.44 ± 479.85`, random-five drop `16.93 ± 155.40`, cross-seed top-five Jaccard `0.470`, and SHAP/LIME top-five Jaccard `0.220`. The high variation and limited method agreement are limitations.
- **Figures:** five current publication figure pairs (F4–F8, PNG and PDF) were generated under `results/final_figures/`; F5 was reviewed after its layout correction. F1–F3 remain historical and are labeled accordingly.

Detailed tables, uncertainty definitions, per-attack results, and assumptions are in `results/STAGE2_RESULTS.md` and the linked source artifacts.

## Validation

- Full regression suite: **137 passed**. Twenty non-fatal WNTR unused-curve warnings were reported.
- Final focused dashboard/report suite: **25 passed**, with two non-fatal WNTR warnings.
- Dashboard walkthrough used the running Streamlit app and reviewed overview, timeline, episodes, attribution, topology, separated validation, R4–R6 results, incident summary, and demo views. A pre-existing server occupied port 8501 and was reused; it was not stopped.
- R4, R5, R6, independent generalization, and explanation-quality scripts produced the current source artifacts. Report generation reads those artifacts rather than hardcoding result values.
- Result JSON/CSV files were regenerated and inspected by the artifact-driven report and integrity tests. Final regression validation additionally checks that tests do not alter files under `results/`.
- The original sensitivity-signature file hash is unchanged. The Method E inference audit found no target-dependent masking path.

## Reproduction

From the repository root in PowerShell, with the project virtual environment installed:

Prerequisites:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e .
```

```powershell
.\.venv\Scripts\python.exe scratch\run_fair_localization.py --seeds 42,123,2024,3407,9999 --permutations 50 --bootstrap-resamples 10000 --bootstrap-seed 20261203
 $audit = Join-Path $env:TEMP "wds-step4-reproduction"
 New-Item -ItemType Directory -Path $audit -Force | Out-Null
 .\.venv\Scripts\python.exe scripts\generate_method_e_generalization_data.py --output-dir $audit --normal-dataset (Join-Path $audit "normal.csv")
 .\.venv\Scripts\python.exe scratch\run_detection_multiseed.py --training-data (Join-Path $audit "normal.csv") --output-dir (Join-Path $audit "detector") --adjacencies A_CTOWN --seeds 42,123,2024,3407,9999
 .\.venv\Scripts\python.exe scratch\run_method_e_generalization.py --output-dir $audit --scenario-data-dir $audit --training-data (Join-Path $audit "normal.csv") --detector-dir (Join-Path $audit "detector")
.\.venv\Scripts\python.exe -m src.impact.cpis --weight-samples 1000 --seed 42 --timestep-minutes 15
.\.venv\Scripts\python.exe -m src.recovery.optimizer
.\.venv\Scripts\python.exe -m src.explainability.evaluate_explanations
.\.venv\Scripts\python.exe scratch\generate_stage2_artifacts.py
.\.venv\Scripts\python.exe -m pytest tests\ -v
.\.venv\Scripts\python.exe -m streamlit run dashboard\app.py
```

These commands regenerate research outputs; review the target paths and preserve historical artifacts before rerunning. The Step 4 protocol and frozen-signature hash are recorded in `configs/method_e_generalization.json`; the five-seed model and all scenario/bootstrap seeds are preserved with the source configurations and reports.

## Limitations and outstanding review

- C-Town, BATADAL, attack traces, and demand variability are simulated or benchmark data; they do not represent a field-validated water utility.
- Concealment replay assumes the PLC observed the same spoofed tank-level value recorded in the attack dataset. PLC execution was not reconstructed from field telemetry.
- Explanation-quality metrics are interval-conditioned and evaluation-only. Ground-truth attack intervals select candidate windows; the analysis does not establish unlabeled or detector-timed explanation performance.
- Hydraulic simulation, attack timings, DMA definitions, component mappings, and recovery action feasibility are model-dependent.
- Detector alarms covered only 7 of 73 unseen scenarios in at least one of five seeds; detector-timed localization counts non-detections as failures.
- Scenario-bootstrap intervals use scenarios as independent units and average five seed outcomes within each scenario. They do not establish broad external generalization.
- CPIS is a prioritization score, not a probability. Correlation with unmet demand is descriptive because service disruption contributes to CPIS.
- External domain-expert review, independent reproduction in a clean environment, and peer review remain outstanding before publication or operational use.
