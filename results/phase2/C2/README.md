# C2 — Simulate-and-match localization

## Protocol

Command: `.\.venv\Scripts\python.exe scripts\phase2_c2_results.py`

Repository HEAD/base revision at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481`. The C2 implementation and runner were uncommitted, so this is not an exact committed source snapshot.  
Run date: 2026-12-26  
Normal-period no-fault normalized RMSE: 0.7958 over 36 sensors.  
One full Dataset04 candidate set: 5.227 seconds.  
One full synthetic candidate set: 33.853 seconds; observed 73-scenario oracle total 2504.504 seconds (41.74 minutes; 34.308 seconds/scenario). The first-case estimate was 41.19 minutes.  
Dataset04 strict Top-3: 1/7.  
Synthetic unseen strict Top-3: 19/73.  
Synthetic unseen paired-bootstrap difference (G minus B): -1.64 percentage points; 95% CI [-14.79, 10.96].
Preregistered success criterion met: False.  
Target fit improved over no-fault (positive no-fault minus target RMSE): Dataset04 4/7, mean/median RMSE improvement 0.0133/0.0069; synthetic unseen 45/73, mean/median 0.0311/0.0092.  
Earlier pilot mean/median (0.6772/0.6817) could not be reconciled to this single-window no-fault score because its underlying rows and calculation were unavailable; do not treat them as directly comparable.  

## Method

For each alert, the observation spans 6 hours before and 12 hours after alert time, inclusive. The network is initialized from observed tank levels at the start of that window. The no-fault candidate and two fixed modes for each of the 22 assets are simulated with WNTR/EPANET. Tank threshold modes shift applicable rule thresholds by 1.0 m, clipped to tank bounds; tanks without a matching rule use the declared initial-level fallback. Each tank also has a sensor-concealment mode, scored using the no-fault simulation with that tank-level channel excluded.

Candidate scores are the mean per-sensor RMSE divided by the Dataset03 standard deviation; channels with zero/non-finite standard deviation are excluded and listed in `summary.json`. The asset rank is determined by its minimum valid mode score. Failed or invalid simulations are retained in `simulation_failures.csv`; they are not silently dropped. No test-set file is loaded.

The primary comparison is strict Top-3 on all successful synthetic unseen scenarios at oracle timing. Method B outcomes come from the saved five-seed localization records. The paired bootstrap resamples scenario IDs after seed outcomes are averaged within each scenario. Dataset04 results are reported separately. The GNN detector coverage and reference ranking rates are included in `summary.json`.

Per-scenario and per-candidate details are in `per_scenario.csv` and `candidate_rankings.csv`.

## Benchmark integration note

Method G is implemented in `src/root_cause/simulate_match.py` and executed via `scripts/phase2_c2_results.py` (and in `scripts/phase2_final_evaluation.py` for Phase F) rather than inside `src/evaluation/fair_localization.py:METHODS`, because it produces a single simulation-based ranking per alert/timing rather than a five-seed GNN attribution ranking. Because the preregistered criterion was not met, it is reported alongside (not replacing) Methods A/B/E/E2/F.
