# Phase II B4 — GNN + physics OR fusion

## Status and protocol boundary

**Evaluation completed; the preregistered success criterion was not met.**

B4 uses the five newly reconstructed A3 checkpoints after user authorization to create missing checkpoints and inference data. This is a documented deviation, not reproduction of the unavailable original five-seed detector. The selected model score is the A3-retained mean aggregation. Dataset03 fits/calibrates B2 and B3 and calibrates the GNN; Dataset04 attacks 1–7 and 112 successful synthetic scenarios are evaluation data. The held-out test CSV was not loaded.

Runner: `.\.venv\Scripts\python.exe scripts\phase2_b4_fusion.py`
Repository HEAD/base revision at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (task changes uncommitted at run time).

Fusion is hourly OR: alarm when the seed-specific GNN mean score reaches its fixed 99.8th-percentile Dataset03 calibration threshold or any B1/B2/B3 check alarms. Physics parameters were fixed in `configs/preregistration.md`: B1 CTOWN control rules (tol 0.0), B2 lags (1, 2), minimum calibration R² 0.6 and 2-hour persistence, and B3 Dataset03-learned frozen/replay thresholds excluding status channels. No thresholds were tuned against Dataset04 or synthetic scenarios.

## Dataset04

Metrics below are means (± s.d.; median) over the five GNN seeds; B1–B3 are seed-independent and therefore repeated in the paired per-seed table.

| Detector | Precision | Recall | F1 | Normal-hour false alarms (of 3,662) | Attacks detected |
|---|---:|---:|---:|---:|---:|
| B1 | 1.000 ± 0.000 (1.000) | 0.169 ± 0.000 (0.169) | 0.289 ± 0.000 (0.289) | 0.0 ± 0.0 (0.0) | 5/7 |
| B2 | 1.000 ± 0.000 (1.000) | 0.179 ± 0.000 (0.179) | 0.303 ± 0.000 (0.303) | 0.0 ± 0.0 (0.0) | 6/7 |
| B3 | 0.133 ± 0.000 (0.133) | 0.941 ± 0.000 (0.941) | 0.233 ± 0.000 (0.233) | 3,017.0 ± 0.0 (3,017.0) | 7/7 |
| GNN mean | 0.782 ± 0.029 (0.784) | 0.339 ± 0.011 (0.343) | 0.473 ± 0.012 (0.468) | 46.8 ± 8.1 (45.0) | 6/7 |
| Fused OR | 0.136 ± 0.000 (0.135) | 0.963 ± 0.003 (0.961) | 0.238 ± 0.001 (0.237) | 3,019.2 ± 0.8 (3,019.0) | 7/7 |

Fused OR detects all 7 attacks, but its normal-hour false alarms substantially exceed GNN alone, so the Dataset04 false-alarm requirement fails. The attack-level delays and seed-specific metrics are retained in the CSV evidence.

## Synthetic scenarios

> **Caution when interpreting the synthetic results:** Tank-threshold scenarios change a PLC threshold, while the B1 control-rule check compares observed status against the original `CTOWN.INP` thresholds. Catching tank-threshold scenarios is therefore expected *by construction*. The more informative synthetic groups for the rule check are the pump-speed and valve-setting variants.

For each seed, fused OR alarms in **98/112** scenarios, versus GNN mean in **35, 57, 33, 42, and 48/112** for seeds 42, 123, 2024, 3407, and 9999. The synthetic coverage criterion is met. Eight scenarios have no attack target after the 23-hour GNN forecast warm-up; these remain in the 112-scenario denominator and are identified in the per-scenario file. The same seed-specific thresholds are used throughout; physics checks are aligned to the A3 forecast target timestamps.

The full joint criterion is **not met** because the Dataset04 false-alarm condition fails. No tuning or post-hoc threshold changes were made. Source-unique scenario detections and delays are retained for downstream analysis; B3 accounts for most of the synthetic coverage and Dataset04 false alarms.

## Evidence

- `dataset04_metrics_by_seed.csv`: per-seed and per-detector precision, recall, F1, FPR, normal-hour false alarms, attack coverage, and unique attack detections.
- `dataset04_metrics_summary.csv`: mean and standard deviation by detector.
- `dataset04_attack_delays.csv`: first alarm delay for every Dataset04 attack, detector, and seed.
- `synthetic_per_scenario.csv`: source-level alarm/delay and unique-detection status for each scenario and seed.
- `synthetic_coverage.csv`: counts and coverage by seed, detector, family variant, and fault family, including the 112-scenario denominator and GNN-evaluable count.
- `fusion_summary.json`: protocol status, per-seed synthetic counts, test-set lock status, and criterion result.
