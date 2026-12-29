# Preregistration

## B1 - Control-rule check module

- Owner: Amal
- Date: 2026-12-13
- Hypothesis: The state-consistency control-rule check detects Dataset04 attacks while producing no false alarms on normal Dataset03 and Dataset04 hours.
- Data: Dataset03 normal data and Dataset04 validation data.
- Exact metric: Per-attack hours flagged and hour-level precision, recall, and F1.
- Success criterion: The module reproduces the prototype rule_check.py results on the same data: Dataset03 false-alarm hours equal the prototype; Dataset04 normal-hour false alarms equal the prototype; per-attack hours flagged equal the prototype; hour-level precision, recall, and F1 equal the prototype.

## B2 - Learned tank-balance check

- Owner: Anoop
- Date: 2026-12-13
- Hypothesis: Tank-balance residuals detect concealment attacks missed by the rule check.
- Data: Fit on Dataset03 first 80%, threshold on Dataset03 last 20% (99.8th percentile), evaluate Dataset04. Test set not used.
- Exact metric: Dataset04 attacks detected; normal-hour false alarms on Dataset04; calibration R2 per tank on the last 20% of Dataset03.
- Definitions: An attack is detected if at least one alarm hour falls inside its window after the 2-consecutive-hour persistence rule. Normal-hour false alarms are alarm hours outside all Dataset04 attack windows, counted after the persistence rule and only from tanks whose calibration R2 >= 0.6. An additional attack is a Dataset04 attack not detected by the rule check, i.e. attack 2 or attack 7.
- Success criterion: >= 1 additional Dataset04 attack detected (beyond the rule check's 5 of 7) AND normal-hour false alarms <= 20.
- Advance declarations: A tank's check is enabled only if its calibration R2 >= 0.6. An alarm needs 2 consecutive hours above threshold.

## B2 addendum — 2026-12-15 (owner: Anoop, entered on behalf of Amal)

This entry was added after the B2 run. The settings below were fixed in the B2 module and README before the single Dataset04 run, but were not written in the original preregistration entry. They are recorded here for completeness; they were not changed after seeing Dataset04 results.
Fixed settings: lagged inputs at t-1 and t-2; ridge lambda 1.0; threshold = 99.8th percentile of absolute residual on Dataset03 last 20%; a tank is enabled only if calibration R2 >= 0.6; alarm after at least 2 consecutive hours above threshold; fused as "any enabled tank".

## A2 CPIS minimum-size zone rule — 2026-12-15 (owner: Anoop)

Disclosure: before this entry was written, an exploratory implementation using a RELATIVE threshold (0.00001) existed uncommitted in the working tree, and it overwrote results/cpis_simulation_*.{json,csv}. That exploratory version is discarded, was not used to choose the rule below, and its patch is kept outside the repository. The Stage 2 result files have been restored.

Hypothesis: the CPIS zone fraction is inflated by zones with negligible impact. Requiring a minimum size makes CPIS reflect real impact.
Rule (taken from the work plan, not tuned): a DMA zone is affected only if its new_pressure_violation_hours >= 1.0 OR its new_unmet_demand_m3 >= 1.0.
Data: the saved per-zone values for the existing simulated attacks (results/cpis_simulation_table.csv as committed at HEAD, column dma_impacts_json). No new WNTR simulation is needed for the first look. Dataset04 attacks 1-7 and the test-set attacks are not used for any threshold choice.
Metric: per attack, the number of affected zones before and after, affected_zone_fraction (renamed from infrastructure_criticality), the four CPIS factors, CPIS, and rank before and after the rule.
Handling of attack 1: it has no observed actuator status and is not simulated. It is labelled "not simulated", excluded from rankings and weight-sensitivity analysis, and never shown as "Low".
Success: the rule is implemented as a configurable parameter with default values 1.0 / 1.0; the unit test passes (a zone with 0.25 junction-hours is not counted, a zone with 1.0 is); results are written to results/phase2/A2/ without overwriting Stage 1/2 files; the dashboard shows the factors and the "not simulated" label.
No threshold will be changed after seeing the results. A change requires a new dated entry with the reason.

## A3 GNN score aggregation diagnostic — 2026-12-25

- Hypothesis: max or top-3 aggregation detects more attacks than the current mean of 43 per-sensor normalized residuals.
- Data: Saved five-seed checkpoints; Dataset03's calibration windows for each aggregation's 99.8th-percentile threshold; Dataset04 for validation; the saved 112-scenario synthetic set for group coverage. No retraining and no test-set access.
- Exact metric: Per seed and aggregation, Dataset04 precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, attacks detected, and delay per attack; synthetic detector coverage by scenario group.
- Success criterion: Adopt an alternative only if mean Dataset04 F1 improves by at least 0.03 across five seeds and no seed detects fewer Dataset04 attacks than the mean aggregation.
- Limitation: The diagnostic requires per-sensor residual matrices from the saved checkpoints; aggregate metrics in the existing report cannot be transformed into max or top-3 scores.

## B3 Frozen / replayed sensor check — 2026-12-25

- Hypothesis: Abnormally long constant runs and repeated 24-hour sensor blocks identify frozen or replayed readings.
- Data: Dataset03 chronological first 80% to learn thresholds, Dataset03 final 20% for calibration false-alarm reporting, Dataset04 for attack evaluation, and the seven saved sensor-concealment scenarios in the 112-successful-scenario set. The test set is not used.
- Exact metric: Dataset03 calibration and Dataset04 normal-hour false alarms; hours flagged and first-alarm delay per Dataset04 attack; hit status and hours flagged per synthetic concealment scenario.
- Frozen rule: Exclude `S_*` channels. For each remaining sensor, learn its longest exact-value run on Dataset03's first 80%, set the limit to that run plus one hour, and alarm only when a run exceeds the limit.
- Replay rule: For each sensor, correlate the most recent 24-hour block with every 24-hour block starting 24 through 168 hours earlier. Learn the maximum finite Pearson correlation on Dataset03's first 80% and alarm only when a later correlation strictly exceeds that maximum. Constant/invalid correlation pairs do not alarm.
- Success criterion: Diagnostic only; report the specified metrics and limitations without a performance pass/fail decision.
- Dataset03-only implementation addendum: If a sensor has no finite Pearson correlation pairs in the training partition because its blocks are constant, disable replay alarms for that sensor and retain its frozen check. This handles undefined correlations without substituting a numeric threshold.

### B3 reporting addendum — 2026-12-25

The first diagnostic run showed that an alarm already active before an attack could be counted as a hit merely because it persisted into the attack window. The final report therefore includes both alarm-hours inside each attack and new alarm onsets inside the attack; only a new onset counts as a newly detected attack/scenario. The active-at-start state is reported separately. This is a reporting clarification, not a threshold or detector change; B3 remains diagnostic-only.

## C3 PageRank alpha re-test — 2026-12-25

- Hypothesis: Using the standard PageRank alpha of 0.85 may make C/D rankings differ from attribution-only method B.
- Data: Dataset04 attacks 1-7 and the saved synthetic scenarios; no test-set access.
- Fixed setting: alpha = 0.85, evaluated once.
- Exact metric: Fraction of runs where C or D differs from B; strict Top-3 paired difference and paired-bootstrap confidence interval.
- Success criterion: C or D differs from B in at least 30% of runs and improves Top-3 with a paired-bootstrap confidence interval excluding zero.
- Initial blocker: Recalculation required per-window attribution vectors and graph evidence; original seed-matched checkpoints were unavailable. The reconstruction addendum below authorizes new checkpoints and records the protocol deviation.

## C2 Simulate-and-match localization — 2026-12-25

- Hypothesis: Matching observed pressure, tank, flow, and status trajectories to WNTR fault simulations improves strict Top-3 localization over attribution-only method B on synthetic unseen scenarios at oracle timing.
- Data: Dataset04 attacks 1-7 and the 73 successful synthetic unseen scenarios; no test-set access.
- Fixed observation window: K = 6 hours before the alert and M = 12 hours after it, inclusive. Initialize tank levels from observations at t0-K; fault candidates are applied from t0-K.
- Exact score: For each candidate, minimize over its declared modes the mean across observed sensors of RMSE(simulated, observed) / sigma_j, where sigma_j is the Dataset03 standard deviation. Sensor-concealment candidates exclude the concealed tank-level sensor from scoring.
- Required feasibility checks: Report no-fault normalized RMSE over a normal Dataset04 period first; time one complete alert candidate set before scaling to all alerts.
- Success criterion: At oracle timing, Method G improves strict Top-3 over attribution-only method B on synthetic unseen scenarios, with a paired-bootstrap 95% confidence interval excluding zero. Report Dataset04 and detector-timed results separately where alert timing is available.
- Limitations: Candidate faults use the modes specified in the work plan; failed/invalid hydraulic simulations are reported, not silently omitted from the candidate ranking.
- Normal-period pilot addendum: The no-fault pilot on Dataset04's first 19 normal hours produced zero Dataset03 standard deviations for seven sensors (`S_PU1`, `F_PU3`, `S_PU3`, `F_PU5`, `S_PU5`, `F_PU9`, `S_PU9`). These sensors are excluded from the normalized-RMSE average and listed in results; no replacement scale is introduced.
- Candidate-mode addendum: Tank threshold modes use the existing synthetic generator's fixed 1.0 m shift, clipped to the tank's configured bounds. This was declared after the normal-only fit check and before candidate simulations.

## E1 Dataset04 single-checkpoint explanation diagnostic — 2026-12-27

- Scope: A Dataset04-only diagnostic using the checkpoint recovered from the uploaded project archive. This does not replace the missing original five-seed explanation evaluation and will not be described as a multi-seed result.
- Checkpoint: `models/detection_gnn.pt`, SHA-256 `86f2136b9685b65d3efde3f8b5296d245423aa7104b23b56fcb0d7e3ab9849d4`; 43 sensors, 12-step input, 12-step forecast. The archive provides no seed or calibration sidecar metadata for this checkpoint.
- Data: Dataset03 for scaler fitting and normal calibration; Dataset04 attacks 1–7 for explanation windows. `BATADAL_test_dataset.csv` is not loaded.
- Window selection: For each Dataset04 attack interval, select the target-aligned window with the highest mean normalized squared residual for this checkpoint. This is oracle-interval-conditioned and is not detector-timed evidence.
- Exact explanation: For each selected window, compute each sensor's share as its final-horizon normalized squared residual divided by the sum across sensors. Save all per-sensor shares and report per-attack top-1 and top-5 cumulative shares.
- SHAP/LIME protocol: Use the existing explanation evaluator with 50 permutation-SHAP permutations, 20 random top-5 masks, 512 LIME samples, and random seed `42 + attack_id * 1009`. Save the per-sensor SHAP attributions, top-5 SHAP masking score drop, random-mask mean score drop, and SHAP/LIME top-5 Jaccard per attack.
- Summary: Report all seven attack rows and the median across attacks for top-1/top-5 exact share, top-5 SHAP score drop, random top-5 score drop, and SHAP/LIME Jaccard. No result is generalized across seeds; no pass/fail or deployment claim is made.
- Test-set protection: Refuse to run if `XR_FINAL_EVAL=1`; use only Dataset03 and Dataset04.

## A3 checkpoint reconstruction addendum — 2026-12-27

- Protocol deviation: A3 originally prohibited retraining and required the saved five-seed checkpoints. The uploaded archive was inspected and contained only one unseeded H=12 checkpoint, duplicated under two filenames; no original seed checkpoints or per-sensor residual matrices were supplied. The user authorized creating missing checkpoints and data: "these are the only things available if we need more chekpoints and data we should analyse and create". The five checkpoints below will therefore be newly trained and will not be represented as the original checkpoints or as an exact reproduction of the earlier five-seed report.
- Hypothesis and decision rule: Test whether max or top-3 normalized residual aggregation improves Dataset04 F1 over mean. Adopt an alternative only if its five-seed mean F1 improves by at least 0.03 and no seed detects fewer Dataset04 attacks than mean. If neither passes, retain mean.
- Training data: Only `data/raw/BATADAL_dataset03.csv`, split chronologically into first 80% training and last 20% calibration. Precision harmonisation rounds Dataset03 sensor values to two decimals. Dataset04 is validation only; synthetic scenarios are evaluation only. The held-out test CSV is not loaded.
- Checkpoint seeds and settings: 42, 123, 2024, 3407, 9999; C-Town adjacency; 50 epochs; batch size 64; Adam learning rate 0.001; hidden dimension 64; window 12; horizon 12; dropout 0.2. Save new checkpoints under `models/seeds/` with calibration sidecars. Do not overwrite the archive-provided checkpoints under `models/`.
- Exact score: For each seed, use `z = (prediction - target)^2 / max(calibration_sensor_variance, physical_variance_floor)` at the final forecast horizon. Evaluate mean, max, and top-3 sensor mean. Calibrate each aggregation's threshold independently at the 99.8th percentile of its Dataset03 calibration scores.
- Metrics: For every seed and aggregation, report Dataset04 precision, recall, F1, ROC-AUC, PR-AUC, false-positive rate, detected attacks, and first alarm delay per attack. Report synthetic scenario coverage by group and seed. Store per-sensor residual evaluation evidence under `results/phase2/A3/`.
- Reproduction boundary: Results describe these newly reconstructed checkpoints and the current code/data hashes. They do not establish equivalence to the unavailable original five checkpoints or validate the old checkpoint performance claims.

## B4 reconstructed-checkpoint GNN + physics fusion — 2026-12-27

- Protocol deviation: B4's original results could not be computed with the unavailable saved hourly GNN predictions. Following user authorization to create missing checkpoints/data, B4 will use the newly reconstructed A3 five-seed checkpoints and outputs. This is not a reproduction of the original Stage 2 five-seed detector.
- Hypothesis: OR fusion of the A3-selected GNN mean aggregation with B1, B2, and B3 detects more Dataset04 attacks and synthetic scenarios than the GNN alone.
- Data: Dataset03 for B2/B3 fitting and GNN calibration; Dataset04 attacks 1–7 for validation; 112 successful saved synthetic scenarios for evaluation. The held-out test file is not loaded.
- GNN choice: Use mean aggregation because A3's preregistered adoption rule was not met by max or top-3. Use the same five reconstructed seeds and their independent 99.8th-percentile calibration thresholds.
- Physics checks: B1 uses the parsed CTOWN control rules with tol=0.0; B2 uses lags (1, 2), minimum calibration R² 0.6, and 2-hour persistence; B3 uses its Dataset03-learned frozen/replay thresholds, excluding status channels.
- Fusion: At each hourly target timestamp, alarm if the GNN mean score is at or above its seed-specific threshold OR any B1/B2/B3 check alarms. No thresholds are tuned on Dataset04 or the synthetic set.
- Exact metrics: Per detector and fusion, report Dataset04 normal-hour false alarms, hour-level precision/recall/F1, attacks detected, per-attack delays, and unique attack detections. On synthetic data report scenario coverage by seen/unseen group and fault family, delays, and unique scenario detections. Preserve non-evaluable GNN forecast-warm-up cases as a separate count and show denominators.
- Success criterion (unchanged): Fused detector detects at least 6/7 Dataset04 attacks with no more Dataset04 normal-hour false alarms than the GNN alone, and alarms in more synthetic scenarios than the GNN alone (historical comparison 18/112). Report whether met; no threshold tuning.

## C1 physics-assisted localization reconstruction — 2026-12-27

- Protocol deviation: C1 uses the newly reconstructed A3 checkpoints and B4 OR alarms after user authorization to create missing checkpoints and inference data. Results are not a reproduction of the unavailable original checkpoints.
- Data: Dataset04 attacks 1–7 and the 73 successful `family_variant=unseen` synthetic scenarios. Use the same reconstructed seeds as B4; do not load attacks 8–14 or the held-out test file.
- Candidate universe: the 22 controllable assets in the frozen hydraulic signature manifest, in its stable asset order.
- Evidence windows: at most the three highest GNN mean-residual windows in the attack interval for oracle timing, or in the matched B4 fused alarm episode for detector timing. Detector episodes are formed from the label-independent hourly B4 OR flags before attack matching. This matches the existing fair-localization selection rule.
- Method A: for each candidate asset, sum the maximum normalized sensor residual over the selected evidence windows for sensors mapped to that asset; rank descending, then asset label for ties.
- Method F: if selected windows contain B1 rule alarms, prioritize their directly named pump/valve assets. If they contain B2 tank alarms, prioritize the named tank and every pump controlled by that tank's parsed CTOWN rules. Order prioritized assets by alarm-hour count, breaking ties by Method A rank; order all remaining candidates by Method A rank. B3-only alarms do not name a controllable asset under this plan and therefore use Method A as fallback. No attack target metadata is provided to ranking.
- Paired comparison: report strict Top-3 for A and F by seed and timing; use 10,000 paired attack/scenario bootstrap resamples with seed 20261203 separately for Dataset04 and unseen synthetic scenarios. For the bootstrap, average seed outcomes within attack/scenario before resampling.
- Success criterion (unchanged): Method F improves detector-timed strict Top-3 over Method A on both Dataset04 and synthetic unseen scenarios, with each paired 95% confidence interval excluding zero. Report all results, including failure; do not tune rankings.

## C3 alpha re-test reconstruction addendum — 2026-12-27

- Protocol deviation: Recompute C/D rankings with the newly reconstructed A3 checkpoints; the prior saved rankings do not contain attribution vectors and are not reused as substitutes.
- Single fixed setting: alpha = 0.85; 50 antithetic permutation-SHAP samples per selected evidence window, matching the existing fair-localization reporting setting. No other alpha value is evaluated.
- Run on all seven Dataset04 attacks and all 112 successful synthetic scenarios, including the 73 unseen scenarios; no test-set access. Evaluate oracle and detector timing and report each data group separately.
- Success decision: The same method (C or D) must meet both the >=30% top-three ranking difference from B and positive paired strict Top-3 95% CI on Dataset04 and synthetic unseen, in detector timing. Oracle timing is reported but does not determine the keep/remove decision.
- Result: The criterion was not met. On Dataset04, C and D detector-timed Top-3 differences versus B were -5.71 pp (95% CI [-17.14, 0.00]) and -2.86 pp ([-8.57, 0.00]); on synthetic unseen they were -0.82 pp ([-3.01, 1.64]) and -0.27 pp ([-1.37, 0.55]). Their synthetic-unseen ranking-change rates were 25.48% and 12.88%. Following the work-plan rule, C and D are removed from the active fair-localization pipeline and dashboard; the one-time audit runner and evidence remain for provenance.

## E1 five-seed reconstructed explanation evaluation — 2026-12-29

- Scope: Evaluate exact normalized-residual shares and SHAP/LIME explanation quality across all five newly reconstructed Dataset03-only A3 checkpoints (seeds 42, 123, 2024, 3407, 9999) on Dataset04 attacks 1–7 only. `BATADAL_test_dataset.csv` is not loaded; refuses to run if `XR_FINAL_EVAL=1`.
- Protocol deviation: Uses the newly trained A3 checkpoints because the original five-seed checkpoints were unavailable. Does not overwrite the existing single-checkpoint E1 diagnostic files.
- Exact metrics: Per-seed and per-attack exact top-1/top-5 residual share, top-5 SHAP score drop, random top-5 mean score drop, SHAP gain over random, and SHAP/LIME top-5 Jaccard; summarize with mean ± s.d. and median across seeds and median across attacks.
- Settings: 50 permutation-SHAP permutations, 20 random top-5 masks, 512 LIME samples per window; peak-residual target-aligned window per attack (oracle-interval-conditioned, explicitly labeled).
