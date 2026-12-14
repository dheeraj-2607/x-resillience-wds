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
