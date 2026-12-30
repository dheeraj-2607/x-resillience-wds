# Phase II A3 — GNN score aggregation diagnostic

## Protocol and provenance

- Status: **five-seed reconstruction completed; protocol deviation from the original no-retraining requirement.**
- Command: `.\.venv\Scripts\python.exe scripts\phase2_a3_reconstruct.py`
- Run date: 2026-12-27.
- Repository HEAD/base revision at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (task changes uncommitted at run time).
- Seeds: 42, 123, 2024, 3407, 9999.
- Training: newly trained on Dataset03 only; chronological first 80% training and final 20% calibration; C-Town adjacency; 50 epochs; batch size 64; Adam learning rate 0.001; hidden dimension 64; dropout 0.2; window 12; forecast horizon 12.
- Data hashes and checkpoint hashes are recorded in `aggregation_summary.json`. Reconstructed checkpoints and calibration/training sidecars are under the Git-ignored `models/seeds/` directory.
- Dataset04 was used only for validation. The 112 successful saved synthetic scenarios were evaluation-only. `BATADAL_test_dataset.csv` was not loaded.
- This is a new, reproducible five-seed experiment, **not** a recovery or reproduction of the unavailable original checkpoint results.

Each aggregation uses final-horizon squared sensor residuals normalized by the larger of the calibration variance and the existing physical sensor variance floor. Mean, max, and top-3 mean have independent 99.8th-percentile calibration thresholds.

## Dataset04 aggregate results

| Aggregation | Precision mean (median) | Recall mean (median) | F1 mean ± s.d. (median) | ROC-AUC mean (median) | PR-AUC mean (median) | FPR mean (median) | Attacks detected per seed |
|---|---:|---:|---:|---:|---:|---:|---|
| Mean (baseline) | 0.782 (0.784) | 0.339 (0.343) | 0.473 ± 0.012 (0.468) | 0.798 (0.796) | 0.548 (0.546) | 0.0128 (0.0123) | 6/7, 6/7, 6/7, 6/7, 6/7 |
| Max | 0.783 (0.795) | 0.342 (0.329) | 0.476 ± 0.032 (0.469) | 0.813 (0.813) | 0.562 (0.556) | 0.0128 (0.0123) | 7/7, 7/7, 7/7, 7/7, 6/7 |
| Top-3 mean | 0.756 (0.772) | 0.357 (0.360) | 0.484 ± 0.029 (0.480) | 0.804 (0.805) | 0.552 (0.544) | 0.0157 (0.0145) | 6/7, 6/7, 6/7, 6/7, 6/7 |

Mean aggregation detected attacks 1, 3, 4, 5, and 6 for every seed; attack 2 was not detected by any seed; attack 7 was detected by every seed. First-alarm delays by attack, seed, and aggregation are in `dataset04_attack_delays.csv`.

## Declared decision

- Max F1 improvement over mean: **0.0030**; no seed detected fewer attacks than mean; criterion **not met**.
- Top-3 F1 improvement over mean: **0.0117**; no seed detected fewer attacks than mean; criterion **not met**.
- Decision: **retain mean aggregation**. Neither alternative meets the required mean F1 improvement of at least 0.03.

## Synthetic scenario coverage

Coverage by seed, aggregation, family variant, and fault family is in `synthetic_coverage.csv`; scenario-level alarms and delays are in `synthetic_per_scenario.csv`. Eight of the 112 scenarios had their attack entirely before the forecaster's first target-aligned H=12 score. These are marked non-evaluable due to the 23-hour forecast warm-up; coverage is reported both over evaluable scenarios and over all scenarios, so they are not silently dropped.

## Evidence files

- `aggregation_table.csv`: all requested Dataset04 metrics for each seed and aggregation.
- `dataset04_attack_delays.csv`: attack-level detections and delays.
- `synthetic_coverage.csv`: synthetic coverage by detector, seed, scenario group, and fault family.
- `synthetic_per_scenario.csv`: scenario-level detection, delay, and forecast-warm-up evaluability.
- `per_sensor_residual_evidence.npz`: Dataset04 per-sensor residuals and mean/max/top-3 scores by seed, plus per-scenario timestamps, labels, and scores for the downstream fusion evaluation.
- `aggregation_summary.json`: protocol deviation, hashes, checkpoint references, aggregate results, and decision.
