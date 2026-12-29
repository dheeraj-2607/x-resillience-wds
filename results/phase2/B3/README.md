# Phase II B3 - Frozen / replayed sensor check

## Run record

- Command: `python scripts/phase2_b3_results.py`
- Commit hash at run: `8c3de2a8b7f31e3085e33d722649095e9ba40481` (working tree changes are uncommitted).
- Date: 2026-12-25.
- Thresholds: learned on Dataset03's first 80%; Dataset03's final 20% is reported as calibration-only false alarms.
- Success criterion: diagnostic only; no performance pass/fail.
- Test set: not loaded.

## Summary

- Non-status sensors evaluated: 31.
- Dataset03 calibration false-alarm hours: 1752.
- Dataset04 normal-hour false alarms: 3036.
- Dataset04 attacks with a new alarm onset during the attack: 7/7; any alarm during the attack: 7/7.
- Synthetic concealment scenarios with a new alarm onset on the targeted sensor: 7/7; any-sensor alarms: 7/7; target alarms already active at attack start: 0/7 (from the 112 successful scenarios).
- Replay was unavailable for sensors with constant training blocks and undefined Pearson correlation: F_PU3, F_PU5, F_PU9. Their frozen check remains active.
- The large false-alarm counts show that the unfiltered checks are diagnostic and are not ready for fusion as-is.

## Dataset04 per-attack results

| attack_id | target_component | attack_hours | hours_flagged | alarm_active_at_start | detected | delay_to_first_alarm_onset_h | sensors_named |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | T7 | 50 | 50 | True | True | 15 | F_PU10;F_PU11;L_T7;P_J280 |
| 2 | T7 | 24 | 18 | False | True | 2 | F_PU10;L_T7;P_J280 |
| 3 | T1 | 60 | 55 | True | True | 2 | L_T1;P_J280 |
| 4 | T1 | 94 | 94 | True | True | 2 | F_PU1;F_PU2;F_PU6;P_J269;P_J280 |
| 5 | PU7 | 60 | 48 | True | True | 6 | F_PU6;L_T4;P_J280 |
| 6 | PU7 | 94 | 92 | True | True | 14 | F_PU6;F_PU7;L_T4;P_J280 |
| 7 | PU7 | 110 | 106 | True | True | 2 | F_PU7;L_T4;P_J280 |

## Synthetic concealment results

| scenario_id | family_variant | target_component | target_sensor | attack_hours | hours_flagged | any_sensor_detected | any_alarm_active_at_start | new_alarm_onset_in_attack | target_sensor_hours_flagged | target_alarm_active_at_start | target_sensor_detected | target_sensor_checks | delay_to_first_any_sensor_onset_h | delay_to_first_target_sensor_onset_h |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| S4-0111 | unseen | T1 | L_T1 | 24 | 24 | True | True | True | 22 | False | True | frozen | 0 | 2 |
| S4-0112 | unseen | T2 | L_T2 | 24 | 22 | True | False | True | 22 | False | True | frozen | 2 | 2 |
| S4-0113 | unseen | T3 | L_T3 | 48 | 46 | True | False | True | 46 | False | True | frozen | 2 | 2 |
| S4-0114 | unseen | T4 | L_T4 | 48 | 48 | True | True | True | 46 | False | True | frozen | 2 | 2 |
| S4-0115 | unseen | T5 | L_T5 | 24 | 24 | True | True | True | 22 | False | True | frozen | 0 | 2 |
| S4-0116 | unseen | T6 | L_T6 | 72 | 70 | True | True | True | 58 | False | True | frozen | 8 | 14 |
| S4-0117 | unseen | T7 | L_T7 | 24 | 22 | True | True | True | 22 | False | True | frozen | 2 | 2 |

Thresholds and the complete B1-compatible Dataset04 episode list are in the
adjacent CSV files. Synthetic labels are used only to score alarms within the
predeclared attack interval; they are not detector inputs.
