# Phase II B1 - Control-rule results

## Command

```text
python scripts/phase2_b1_results.py
```

## Commit

Module commit: 94b38e05b6eaf10b42edf7161cdce20f0189bf54. Results script and table added in:
807843eeaab10636aaf9656b16110c5e63969506.

## Date

```text
2026-12-13
```

## False-alarm counts

```text
Dataset03: 0/8761
Dataset04 normal hours: 0/3685
```

## Hour-level metrics

```text
P: 1.0
R: 0.16869918699186992
F1: 0.288695652173913
```

## Per-attack results

| attack_id | target_component | hours_flagged | attack_hours | delay_to_first_alarm_h | assets_named | exact_match | related_match |
|---|---|---:|---:|---:|---|---|---|
| 1 | T7 | 17 | 50 | 4 | PU10:3;PU11:14 | False | True |
| 2 | T7 | 0 | 24 |  |  | False | False |
| 3 | T1 | 20 | 60 | 0 | PU2:20 | False | True |
| 4 | T1 | 4 | 94 | 11 | PU2:4 | False | True |
| 5 | PU7 | 7 | 60 | 11 | PU7:7 | True | True |
| 6 | PU7 | 35 | 94 | 14 | PU6:21;PU7:14 | True | True |
| 7 | PU7 | 0 | 110 |  |  | False | False |

## Limitations

- Attacks 2 and 7 have 0 hours flagged.
- Hour-level recall is 0.16869918699186992.
- `exact_match` is True only for attacks 5 and 6.
- Attack 6 names PU6 for 21 hours and PU7 for 14 hours.

## Declared B1 criterion

Met: the module reproduces the prototype exactly (same hours flagged per attack, same P, R, F1).
