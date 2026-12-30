"""Generate the Phase II B2 learned tank-balance results."""

from __future__ import annotations

import subprocess
import sys
from datetime import date
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.rule_check import ControlRule, parse_control_rules
from src.detection.tank_balance import (
    TANKS,
    fit_tank_balance,
    load_dataset,
    predict_tank_alarms,
)

LAGS = (1, 2)
MINIMUM_CALIBRATION_R2 = 0.6
MINIMUM_CONSECUTIVE_HOURS = 2
ADDITIONAL_ATTACK_IDS = (2, 7)


def target_tanks(
    target_component: str,
    component_type: str,
    rules: list[ControlRule],
) -> tuple[str, ...]:
    if component_type == "Tank":
        return (target_component,)
    if component_type == "Pump":
        tanks = {
            rule.tank for rule in rules if rule.asset == target_component
        }
        if not tanks:
            raise ValueError(
                f"No parsed control rule maps pump {target_component} to a tank"
            )
        return tuple(tank for tank in TANKS if tank in tanks)
    raise ValueError(f"Unsupported target component type: {component_type!r}")


def main() -> int:
    raw_dir = ROOT_DIR / "data" / "raw"
    dataset03 = load_dataset(raw_dir / "BATADAL_dataset03.csv").round(2)
    dataset04 = load_dataset(raw_dir / "BATADAL_dataset04.csv")
    models = fit_tank_balance(dataset03, lags=LAGS)
    alarms = predict_tank_alarms(
        dataset04,
        models,
        minimum_calibration_r2=MINIMUM_CALIBRATION_R2,
        minimum_consecutive_hours=MINIMUM_CONSECUTIVE_HOURS,
    )

    rules = parse_control_rules(raw_dir / "CTOWN.INP")
    ground_truth_path = ROOT_DIR / "data" / "ground_truth_attacks.csv"
    ground_truth = pd.read_csv(ground_truth_path)
    ground_truth["start_time"] = pd.to_datetime(
        ground_truth["start_time"], format="%Y-%m-%d %H:%M"
    )
    ground_truth["end_time"] = pd.to_datetime(
        ground_truth["end_time"], format="%Y-%m-%d %H:%M"
    )
    attacks = ground_truth[ground_truth["dataset"] == "Dataset04"].sort_values(
        "attack_id"
    )

    labeled = pd.Series(False, index=dataset04.index)
    attack_masks: dict[int, pd.Series] = {}
    rows = []
    for attack in attacks.itertuples(index=False):
        attack_mask = (
            (dataset04.index >= attack.start_time)
            & (dataset04.index <= attack.end_time)
        )
        labeled |= attack_mask
        attack_masks[int(attack.attack_id)] = attack_mask

        firing = alarms.loc[attack_mask]
        hours_flagged = int(firing.any(axis=1).sum())
        attack_hours = int(attack_mask.sum())
        first_alarm = firing.any(axis=1)
        delay = (
            int(first_alarm.to_numpy().nonzero()[0][0])
            if first_alarm.any()
            else ""
        )
        named_tanks = [
            tank for tank in TANKS if int(firing[tank].sum()) > 0
        ]
        tanks_named = ";".join(
            f"{tank}:{int(firing[tank].sum())}" for tank in named_tanks
        )
        expected_tanks = target_tanks(
            attack.target_component,
            attack.component_type,
            rules,
        )
        rows.append(
            {
                "attack_id": int(attack.attack_id),
                "target_component": attack.target_component,
                "hours_flagged": hours_flagged,
                "attack_hours": attack_hours,
                "delay_to_first_alarm_h": delay,
                "tanks_named": tanks_named,
                "target_tanks": ";".join(expected_tanks),
                "named_tank_is_target": bool(
                    set(named_tanks).intersection(expected_tanks)
                ),
            }
        )

    output_path = ROOT_DIR / "results" / "phase2" / "B2" / "per_attack_table.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)

    predicted = alarms.any(axis=1)
    normal_false_alarms = int((predicted & ~labeled).sum())
    detected_ids = [
        row["attack_id"] for row in rows if row["hours_flagged"] > 0
    ]
    additional_detected_ids = sorted(
        set(detected_ids).intersection(ADDITIONAL_ATTACK_IDS)
    )
    criterion_met = (
        bool(additional_detected_ids) and normal_false_alarms <= 20
    )
    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    print("PER_TANK_CALIBRATION")
    for tank in TANKS:
        model = models[tank]
        enabled = model.calibration_r2 >= MINIMUM_CALIBRATION_R2
        print(
            f"{tank}: R2(cal)={model.calibration_r2:.2f} "
            f"threshold={model.threshold:.3f} enabled={enabled}"
        )

    print("PER_ATTACK_TABLE")
    print(
        "attack_id,target_component,hours_flagged,attack_hours,"
        "delay_to_first_alarm_h,tanks_named,target_tanks,"
        "named_tank_is_target"
    )
    for row in rows:
        print(
            f"{row['attack_id']},{row['target_component']},"
            f"{row['hours_flagged']},{row['attack_hours']},"
            f"{row['delay_to_first_alarm_h']},{row['tanks_named']},"
            f"{row['target_tanks']},{row['named_tank_is_target']}"
        )

    print(
        "DATASET04_NORMAL_HOUR_FALSE_ALARMS="
        f"{normal_false_alarms}/{int((~labeled).sum())}"
    )
    print(
        f"ATTACKS_DETECTED={len(detected_ids)}/{len(rows)} "
        f"attack_ids={detected_ids}"
    )
    print(
        f"ADDITIONAL_ATTACKS_DETECTED={len(additional_detected_ids)} "
        f"attack_ids={additional_detected_ids}"
    )
    rows_by_id = {row["attack_id"]: row for row in rows}
    for attack_id in ADDITIONAL_ATTACK_IDS:
        row = rows_by_id[attack_id]
        print(
            f"ATTACK_{attack_id}: detected={row['hours_flagged'] > 0} "
            f"hours_flagged={row['hours_flagged']}/{row['attack_hours']} "
            f"delay_to_first_alarm_h={row['delay_to_first_alarm_h']} "
            f"tanks_named={row['tanks_named']}"
        )
    print("B2_DECLARED_CRITERION=at least 1 additional attack detected and normal-hour false alarms <= 20")
    print(f"B2_CRITERION_RESULT={'met' if criterion_met else 'not met'}")
    print(f"OUTPUT_PATH={output_path.relative_to(ROOT_DIR).as_posix()}")
    print(f"COMMIT_HASH={commit_hash}")
    print(f"TODAY_DATE={date.today().isoformat()}")
    print(r"COMMAND=.\.venv\Scripts\python.exe scripts\phase2_b2_results.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
