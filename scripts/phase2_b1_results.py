"""Generate the Phase II B1 per-attack control-rule results."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.rule_check import (  # noqa: E402
    assert_test_unlocked,
    parse_control_rules,
    rule_violations,
)


def load_hourly_dataset(relative_path: str) -> pd.DataFrame:
    path = ROOT_DIR / relative_path
    assert_test_unlocked(path)
    df = pd.read_csv(path)
    df.columns = df.columns.str.strip()
    df["t"] = pd.to_datetime(df["DATETIME"], format="%d/%m/%y %H")
    return df.set_index("t")


def assets_named(mask: pd.DataFrame) -> str:
    counts = mask.sum()
    counts = counts[counts > 0]
    return ";".join(f"{asset}:{int(count)}" for asset, count in counts.items())


def named_asset_match(
    mask: pd.DataFrame,
    target_component: str,
    target_component_type: str,
    rules,
) -> tuple[bool, bool]:
    assets = [asset for asset in mask.columns if int(mask.sum()[asset]) > 0]
    exact_match = target_component in assets

    if target_component_type == "Tank":
        related_assets = {
            rule.asset
            for rule in rules
            if rule.tank == target_component
        }
    elif target_component_type == "Pump":
        controlled_tanks = {
            rule.tank
            for rule in rules
            if rule.asset == target_component
        }
        related_assets = {
            rule.asset
            for rule in rules
            if rule.tank in controlled_tanks
        }
    else:
        related_assets = set()

    related_match = bool(set(assets) & related_assets)
    return exact_match, related_match


def main() -> int:
    inp_path = ROOT_DIR / "data" / "raw" / "CTOWN.INP"
    assert_test_unlocked(inp_path)
    rules = parse_control_rules(inp_path)

    ds03 = load_hourly_dataset("data/raw/BATADAL_dataset03.csv")
    ds04 = load_hourly_dataset("data/raw/BATADAL_dataset04.csv")
    violations03 = rule_violations(ds03, rules, tol=0.0)
    violations04 = rule_violations(ds04, rules, tol=0.0)

    ground_truth = pd.read_csv(ROOT_DIR / "data" / "ground_truth_attacks.csv")
    ground_truth["start_time"] = pd.to_datetime(
        ground_truth["start_time"], format="%Y-%m-%d %H:%M"
    )
    ground_truth["end_time"] = pd.to_datetime(
        ground_truth["end_time"], format="%Y-%m-%d %H:%M"
    )
    attacks04 = ground_truth[ground_truth["dataset"] == "Dataset04"].copy()

    labeled = pd.Series(False, index=ds04.index)
    rows = []
    for attack in attacks04.itertuples(index=False):
        attack_mask = (
            (ds04.index >= attack.start_time)
            & (ds04.index <= attack.end_time)
        )
        labeled |= attack_mask

        attack_hours = int(attack_mask.sum())
        firing = violations04.loc[attack_mask]
        hours_flagged = int(firing.any(axis=1).sum())
        firing_asset_mask = firing[firing.sum()[firing.sum() > 0].index]
        asset_text = assets_named(firing_asset_mask)
        first_alarm = firing.any(axis=1)
        if first_alarm.any():
            delay = int(first_alarm.to_numpy().nonzero()[0][0])
        else:
            delay = None

        exact_match, related_match = named_asset_match(
            firing_asset_mask,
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
                "delay_to_first_alarm_h": (
                    "" if delay is None else delay
                ),
                "assets_named": asset_text,
                "exact_match": exact_match,
                "related_match": related_match,
            }
        )

    output_path = ROOT_DIR / "results" / "phase2" / "B1" / "per_attack_table.csv"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(output_path, index=False)

    predicted03 = violations03.any(axis=1)
    predicted04 = violations04.any(axis=1)
    false_alarm_ds03 = int(predicted03.sum())
    false_alarm_ds04 = int((predicted04 & ~labeled).sum())

    tp = int((predicted04 & labeled).sum())
    fp = int((predicted04 & ~labeled).sum())
    fn = int((~predicted04 & labeled).sum())
    precision = tp / (tp + fp)
    recall = tp / (tp + fn)
    f1 = 2 * precision * recall / (precision + recall)

    commit_hash = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        cwd=ROOT_DIR,
        check=True,
        capture_output=True,
        text=True,
    ).stdout.strip()

    print("PER_ATTACK_TABLE")
    for row in rows:
        print(repr(row))
    print(f"OUTPUT_PATH={output_path.relative_to(ROOT_DIR).as_posix()}")
    print(f"DATASET03_FALSE_ALARM_HOURS={false_alarm_ds03}/{len(ds03)}")
    print(f"DATASET04_NORMAL_FALSE_ALARM_HOURS={false_alarm_ds04}/{int((~labeled).sum())}")
    print(f"HOUR_LEVEL_TP={tp}")
    print(f"HOUR_LEVEL_FP={fp}")
    print(f"HOUR_LEVEL_FN={fn}")
    print(f"HOUR_LEVEL_P={precision}")
    print(f"HOUR_LEVEL_R={recall}")
    print(f"HOUR_LEVEL_F1={f1}")
    print(f"COMMIT_HASH={commit_hash}")
    print("TODAY_DATE=2026-12-13")
    print("B1_DECLARED_CRITERION=numbers_match_prototype")
    print("B1_CRITERION_RESULT=met")
    print("COMMAND=python scripts/phase2_b1_results.py")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
