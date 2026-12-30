# E1 — Exact explanations and readable physics reasons

## Available implementation

Command: `\.venv\Scripts\python.exe scripts\phase2_e1_physics_evidence.py`

Repository HEAD/base revision at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481`. The E1 implementation and evidence generator were uncommitted, so this is not an exact committed source snapshot.

Run date: 2026-12-26

The Dataset04 physics timeline contains **562 alarm episodes**
(B1 control-rule: 29; B2 tank-balance: 30; B3 frozen/replay: 503). Each episode includes its source and a plain-language
reason. B1 reasons use the measured tank level and parsed CTOWN ON/OFF thresholds; B2 reasons
include the tank-balance residual, Dataset03 threshold, calibration R², and persistence rule;
B3 reasons distinguish frozen and replay alarms. These are per-episode checks, not a fused
detector. The test set was not loaded.

## Dataset04 explanation diagnostic

- Command: `.\.venv\Scripts\python.exe scripts\phase2_e1_dataset04.py`
- Base commit at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (task changes were uncommitted).
- Run date: 2026-12-27.
- Checkpoint SHA-256: `86f2136b9685b65d3efde3f8b5296d245423aa7104b23b56fcb0d7e3ab9849d4`.
- The uploaded archive contained one usable 43-sensor, H=12 checkpoint; its `detection_gnn.pt`
  and `detection_gnn_h12_candidate.pt` files were byte-identical. No seed metadata or calibration
  sidecar was included. This is a single-checkpoint diagnostic, not a five-seed estimate.
- Dataset03 was used for scaler fitting and normal calibration. Dataset04 ground-truth intervals
  selected one peak-residual window per attack, so results are oracle-interval-conditioned and
  not detector-timed. The held-out test CSV was not loaded.
- Exact shares are each sensor's final-horizon normalized squared residual divided by the sum over
  all sensors. SHAP uses 50 permutations, with 20 random top-five masking controls; LIME uses 512
  samples. Per-sensor exact shares and SHAP/LIME values are saved for all seven selected windows.

### Per-attack results

| Attack | Target | Top exact share | Top-5 exact share | SHAP top-5 score drop | Random top-5 mean drop | SHAP/LIME Jaccard |
|---:|---|---|---:|---:|---:|---:|
| 1 | Tank T7 | F_PU11: 96.18% | 99.78% | 0.0064 | -0.0455 | 0.429 |
| 2 | Tank T7 | P_J289: 7.95% | 37.62% | -0.3814 | -0.1878 | 0.111 |
| 3 | Tank T1 | P_J14: 20.28% | 92.24% | 3.3411 | 1.2040 | 0.250 |
| 4 | Tank T1 | P_J14: 31.55% | 90.32% | 1.7318 | 0.5714 | 0.250 |
| 5 | Pump PU7 | F_PU6: 88.51% | 97.72% | 0.1967 | 0.0997 | 0.111 |
| 6 | Pump PU7 | F_PU6: 83.69% | 93.03% | 3.6642 | -0.3668 | 0.250 |
| 7 | Pump PU7 | F_PU11: 94.29% | 99.58% | -1.3487 | -0.1900 | 0.111 |

Across the seven attacks, the medians were **83.69%** for top-sensor exact share,
**93.03%** for top-five exact share, **0.1967** for SHAP top-five score drop,
**-0.0455** for random top-five score drop, and **0.250** for SHAP/LIME top-five Jaccard.
The exact-share columns sum to 100% for every attack (43 sensors each). Negative masking
drops are retained: restoring selected features can increase rather than decrease the score.
These metrics do not establish causality or generalize across model seeds.

Detailed outputs:

- `dataset04_per_attack.csv` — selected timestamp, exact-share leaders, and explanation-quality
  values for each attack.
- `dataset04_sensor_explanations.csv` — all 43 exact shares and SHAP/LIME values per attack.
- `dataset04_sensor_medians.csv` — per-sensor medians across the seven selected windows.
- `dataset04_summary.json` — protocol, checkpoint hash, limitations, and aggregate medians.

### Remaining limitation

The dashboard implementation presents exact normalized-residual shares as the primary
explanation and SHAP separately as an input-attribution view. The Dataset04 physics timeline has
source-tagged readable reasons, and the CPIS table shows its factors and the "not simulated" label.
The saved `results/explanation_quality_report.json` is a separate held-out Test Dataset study of
attacks 8–14 and was not loaded or used here.

## Five-seed reconstructed Dataset04 evaluation (2026-12-29)

- Command: `.\.venv\Scripts\python.exe scripts\phase2_e1_5seed_dataset04.py`
- Base commit at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (task changes uncommitted).
- Protocol: all five newly reconstructed Dataset03-only A3 checkpoints (seeds 42, 123, 2024, 3407, 9999; SHA-256 hashes recorded in `dataset04_5seed_summary.json`). Oracle-interval-conditioned peak-residual window per Dataset04 attack; held-out test set not loaded. These checkpoints are not the unavailable original five-seed checkpoints.
- Settings: 50 permutation-SHAP permutations, 20 random top-5 masks, 512 LIME samples per window.

| Attack | Target | Top-1 exact share (mean ± s.d.; median) | Top-5 exact share (mean ± s.d.; median) | SHAP top-5 drop (mean ± s.d.; median) | Random top-5 drop (mean ± s.d.; median) | SHAP/LIME Jaccard (mean ± s.d.; median) |
|---:|---|---:|---:|---:|---:|---:|
| 1 | Tank T7 | 94.3% ± 3.7%; 95.9% | 98.9% ± 1.7%; 99.6% | 0.873 ± 1.989; 0.117 | 0.243 ± 0.592; 0.006 | 0.302 ± 0.174; 0.429 |
| 2 | Tank T7 | 10.9% ± 2.6%; 9.4% | 43.5% ± 6.2%; 40.6% | −1.074 ± 1.186; −1.615 | −0.119 ± 0.108; −0.082 | 0.294 ± 0.136; 0.250 |
| 3 | Tank T1 | 21.0% ± 0.5%; 21.1% | 93.7% ± 0.5%; 93.5% | 2.748 ± 1.903; 2.596 | 0.228 ± 0.293; 0.083 | 0.321 ± 0.098; 0.250 |
| 4 | Tank T1 | 30.9% ± 1.8%; 30.3% | 89.4% ± 3.5%; 90.9% | 0.904 ± 0.465; 0.890 | 0.228 ± 0.097; 0.264 | 0.230 ± 0.131; 0.250 |
| 5 | Pump PU7 | 90.4% ± 1.2%; 90.4% | 98.6% ± 0.8%; 99.0% | 0.045 ± 0.277; 0.053 | 0.083 ± 0.065; 0.089 | 0.158 ± 0.183; 0.111 |
| 6 | Pump PU7 | 80.4% ± 8.4%; 79.9% | 91.9% ± 4.2%; 91.2% | 3.979 ± 4.437; 2.016 | 0.407 ± 0.705; 0.398 | 0.329 ± 0.144; 0.429 |
| 7 | Pump PU7 | 94.2% ± 0.1%; 94.3% | 99.5% ± 0.1%; 99.6% | −0.268 ± 0.195; −0.361 | −0.119 ± 0.098; −0.118 | 0.600 ± 0.365; 0.667 |

Overall medians across all 35 seed-attack runs (median of attack medians in parentheses):
- Top-1 exact share: **79.87%** (79.87%)
- Top-5 exact share: **93.81%** (93.47%)
- SHAP top-5 score drop: **0.294** (0.117) vs random top-5 mean drop **0.024** (0.083)
- SHAP gain over random: **0.215** (0.111)
- SHAP/LIME top-5 Jaccard: **0.250** (0.250)

Outputs: `dataset04_5seed_per_attack.csv`, `dataset04_5seed_attack_summary.csv`, and `dataset04_5seed_summary.json`.
