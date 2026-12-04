# Source module guide

The `src/` package implements a simulation-based research workflow. The modules do not
constitute a field-validated water-system control, attack attribution, or recovery product.

## Research workflow

1. `src/evaluation/` prepares BATADAL data, maintains evaluation labels separately from
   inference inputs, and runs fair detection/localization scoring.
2. `src/network/` loads the C-Town EPANET network and constructs graph/topology metadata.
3. `src/detection/` defines the spatio-temporal forecasting model, preprocessing, inference,
   anomaly scores, and normal-data threshold calibration.
4. `src/explainability/` computes sensor attribution. Explanation scores describe model
   evidence and are not causal proof.
5. `src/localization/` maps sensors to network components and zones.
6. `src/root_cause/` ranks candidate assets from evidence. `sensitivity_signatures.py`
   implements Method E and E2; ranking inputs exclude ground-truth attack targets,
   concealed-sensor identities, attack type, and evaluation-only attack intervals.
7. `src/impact/` contains topology impact and CPIS assessment. The paired WNTR replay in
   `cpis.py` evaluates concealment-driven PLC decisions from recorded spoofed observations
   while allowing actual hydraulic state to evolve independently.
8. `src/recovery/` compares modeled recovery actions against no-action and other simulated
   baselines. These results are not operationally validated.

## Evaluation boundaries

- Ground truth is available to benchmark scorers only after inference predictions are
  created. Oracle timing is a separately labeled evaluation upper bound.
- Method E uses observable evidence, frozen hydraulic sensitivity signatures, and permitted
  network mappings; no target-aware masking is used. E2 masks only the current candidate's
  mapped sensors.
- DMA impact requires a new sub-20 m pressure violation or unmet demand at a junction-hour
  relative to the paired normal replay.
- The concealment replay assumption is that the PLC observed the spoofed value saved in the
  synthetic attack data. This is a deterministic simulation assumption, not field-validated
  PLC execution.

For current numerical results, protocols, reproduction commands, and generated figures,
see `results/STAGE2_RESULTS.md`, `results/README.md`, and `results/final_figures/README.md`.
Run the repository test suite from the root with:

```powershell
.\.venv\Scripts\python.exe -m pytest tests\ -v
```
