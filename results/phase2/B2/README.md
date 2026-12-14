# Phase II B2 - Learned tank-balance results

## Command

```text
.\.venv\Scripts\python.exe scripts\phase2_b2_results.py
```

## Commits

Module commit: d3e2790c127b06b972862c533d0e31234a159172

Results commit: 063cdcc61cb82210417edff9b292fa829fe17edb

## Fixed settings

- Lags: (1, 2).
- Ridge lambda: 1.0.
- Threshold: 99.8th percentile of |residual| on Dataset03's last 20%.
- Minimum calibration R2: 0.6.
- Per-tank persistence: at least 2 consecutive hours, then any enabled tank.

These settings were declared before the Dataset04 run and were not changed.

## Date

2026-12-14

## Results

### Per-tank calibration

| Tank | R2(cal) | Threshold | Enabled |
|---|---:|---:|---|
| T1 | 0.95 | 0.217 | True |
| T2 | 0.96 | 0.486 | True |
| T3 | 0.93 | 0.443 | True |
| T4 | 0.72 | 0.906 | True |
| T5 | 0.88 | 0.689 | True |
| T6 | 0.76 | 0.299 | True |
| T7 | 0.74 | 1.278 | True |

### Per-attack results

| attack_id | target_component | hours_flagged | attack_hours | delay_to_first_alarm_h | tanks_named | target_tanks | named_tank_is_target |
|---:|---|---:|---:|---:|---|---|---|
| 1 | T7 | 18 | 50 | 2 | T6:14;T7:6 | T7 | True |
| 2 | T7 | 4 | 24 | 18 | T6:4 | T7 | False |
| 3 | T1 | 3 | 60 | 52 | T1:3 | T1 | True |
| 4 | T1 | 40 | 94 | 3 | T1:40;T7:2 | T1 | True |
| 5 | PU7 | 11 | 60 | 12 | T4:11 | T4 | True |
| 6 | PU7 | 12 | 94 | 11 | T4:12 | T4 | True |
| 7 | PU7 | 0 | 110 |  |  | T4 | False |

Dataset04 normal-hour false alarms: 0/3685.

Attacks detected: 6/7 (attack IDs `[1, 2, 3, 4, 5, 6]`).

Attack 2: detected=True; hours_flagged=4/24; delay_to_first_alarm_h=18; tanks_named=T6:4.

Attack 7: detected=False; hours_flagged=0/110; delay_to_first_alarm_h=; tanks_named=.

## Declared B2 criterion

Met: 1 additional Dataset04 attack (attack 2) detected beyond B1's 5 of 7, with 0/3685 normal-hour false alarms (criterion limit: 20).

## Limitations

- Attack 2 has 4 of 24 hours flagged, with the first alarm at 18 h; the named tank is T6, not the target T7.
- Attack 7 has 0 of 110 hours flagged.
- Attack 3 has 3 of 60 hours flagged, with a delay of 52 h.
- Hour-of-week and non-linear models were not tried because every tank passed the R2 gate with lags.

## Full raw output

```text
PER_TANK_CALIBRATION
T1: R2(cal)=0.95 threshold=0.217 enabled=True
T2: R2(cal)=0.96 threshold=0.486 enabled=True
T3: R2(cal)=0.93 threshold=0.443 enabled=True
T4: R2(cal)=0.72 threshold=0.906 enabled=True
T5: R2(cal)=0.88 threshold=0.689 enabled=True
T6: R2(cal)=0.76 threshold=0.299 enabled=True
T7: R2(cal)=0.74 threshold=1.278 enabled=True
PER_ATTACK_TABLE
attack_id,target_component,hours_flagged,attack_hours,delay_to_first_alarm_h,tanks_named,target_tanks,named_tank_is_target
1,T7,18,50,2,T6:14;T7:6,T7,True
2,T7,4,24,18,T6:4,T7,False
3,T1,3,60,52,T1:3,T1,True
4,T1,40,94,3,T1:40;T7:2,T1,True
5,PU7,11,60,12,T4:11,T4,True
6,PU7,12,94,11,T4:12,T4,True
7,PU7,0,110,,,T4,False
DATASET04_NORMAL_HOUR_FALSE_ALARMS=0/3685
ATTACKS_DETECTED=6/7 attack_ids=[1, 2, 3, 4, 5, 6]
ADDITIONAL_ATTACKS_DETECTED=1 attack_ids=[2]
ATTACK_2: detected=True hours_flagged=4/24 delay_to_first_alarm_h=18 tanks_named=T6:4
ATTACK_7: detected=False hours_flagged=0/110 delay_to_first_alarm_h= tanks_named=
B2_DECLARED_CRITERION=at least 1 additional attack detected and normal-hour false alarms <= 20
B2_CRITERION_RESULT=met
OUTPUT_PATH=results/phase2/B2/per_attack_table.csv
COMMIT_HASH=cfea8c9321c0f47f2a0b35c27aedaf2a83ec6cc5
TODAY_DATE=2026-12-14
COMMAND=.\.venv\Scripts\python.exe scripts\phase2_b2_results.py
```
