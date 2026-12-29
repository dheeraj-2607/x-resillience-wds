"""Generate Phase II B3 frozen/replayed-sensor results."""

from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.frozen_check import (  # noqa: E402
    fit_sensor_thresholds,
    load_hourly_dataset,
    predict_sensor_alarms,
    sensor_alarm_episodes,
    sensor_columns,
)


def _attack_results(
    alarms: pd.DataFrame,
    attacks: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.Series]:
    alarm_hours = alarms.any(axis=1)
    onset_hours = (alarms & ~alarms.shift(1, fill_value=False)).any(axis=1)
    labeled = pd.Series(False, index=alarms.index)
    rows = []
    for attack in attacks.itertuples(index=False):
        mask = (alarms.index >= attack.start_time) & (alarms.index <= attack.end_time)
        labeled |= mask
        event_hours = alarm_hours.loc[mask]
        event_flags = alarms.loc[mask]
        onset_positions = onset_hours.loc[mask].to_numpy().nonzero()[0]
        first_position = int(np.flatnonzero(mask)[0]) if mask.any() else None
        active_at_start = bool(
            first_position is not None
            and first_position > 0
            and alarm_hours.iloc[first_position - 1]
        )
        rows.append(
            {
                "attack_id": int(attack.attack_id),
                "target_component": attack.target_component,
                "attack_hours": int(mask.sum()),
                "hours_flagged": int(event_hours.sum()),
                "alarm_active_at_start": active_at_start,
                "detected": bool(len(onset_positions)),
                "delay_to_first_alarm_onset_h": (
                    int(onset_positions[0]) if len(onset_positions) else None
                ),
                "sensors_named": ";".join(
                    sorted(
                        {
                            column.rsplit("__", 1)[0]
                            for column in event_flags.columns
                            if event_flags[column].any()
                        }
                    )
                ),
            }
        )
    return pd.DataFrame(rows), labeled


def _markdown_table(frame: pd.DataFrame) -> str:
    headers = [str(column) for column in frame.columns]
    lines = [
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join("---" for _ in headers) + " |",
    ]
    for row in frame.itertuples(index=False, name=None):
        lines.append(
            "| "
            + " | ".join("" if pd.isna(value) else str(value) for value in row)
            + " |"
        )
    return "\n".join(lines)


def main() -> int:
    raw_dir = ROOT_DIR / "data" / "raw"
    dataset03 = load_hourly_dataset(raw_dir / "BATADAL_dataset03.csv")
    thresholds = fit_sensor_thresholds(dataset03)
    alarms03 = predict_sensor_alarms(dataset03, thresholds)
    calibration_start = int(len(dataset03) * 0.8)
    calibration_alarms = alarms03.iloc[calibration_start:]
    dataset03_calibration_false_alarms = int(
        calibration_alarms.any(axis=1).sum()
    )

    dataset04 = load_hourly_dataset(raw_dir / "BATADAL_dataset04.csv")
    alarms04 = predict_sensor_alarms(dataset04, thresholds)
    ground_truth_path = ROOT_DIR / "data" / "ground_truth_attacks.csv"
    ground_truth = pd.read_csv(ground_truth_path)
    ground_truth["start_time"] = pd.to_datetime(
        ground_truth["start_time"], format="%Y-%m-%d %H:%M"
    )
    ground_truth["end_time"] = pd.to_datetime(
        ground_truth["end_time"], format="%Y-%m-%d %H:%M"
    )
    attacks04 = ground_truth[ground_truth["dataset"] == "Dataset04"].sort_values(
        "attack_id"
    )
    per_attack, labeled04 = _attack_results(alarms04, attacks04)
    dataset04_normal_false_alarms = int(
        (alarms04.any(axis=1) & ~labeled04).sum()
    )

    scenario_metadata_path = (
        ROOT_DIR / "results" / "method_e_generalization"
        / "synthetic_attack_ground_truth.csv"
    )
    scenarios = pd.read_csv(scenario_metadata_path)
    concealment_scenarios = scenarios[
        (scenarios["fault_family"] == "sensor_concealment")
        & scenarios["simulation_success"].astype(bool)
    ].sort_values("scenario_id")
    synthetic_rows = []
    synthetic_any_alarm_count = 0
    synthetic_target_alarm_active_at_start = 0
    for scenario in concealment_scenarios.itertuples(index=False):
        scenario_path = ROOT_DIR / Path(scenario.scenario_csv)
        frame = load_hourly_dataset(scenario_path)
        scenario_alarms = predict_sensor_alarms(frame, thresholds)
        mask = (
            (scenario_alarms.index >= pd.Timestamp(scenario.start_time))
            & (scenario_alarms.index <= pd.Timestamp(scenario.end_time))
        )
        event_hours = scenario_alarms.any(axis=1).loc[mask]
        event_onsets = (
            scenario_alarms & ~scenario_alarms.shift(1, fill_value=False)
        ).loc[mask]
        any_onset_positions = event_onsets.any(axis=1).to_numpy().nonzero()[0]
        first_position = int(np.flatnonzero(mask)[0]) if mask.any() else None
        previous_flags = (
            scenario_alarms.iloc[first_position - 1]
            if first_position is not None and first_position > 0
            else pd.Series(False, index=scenario_alarms.columns)
        )
        target_sensor = f"L_{scenario.target_component}"
        target_columns = [
            f"{target_sensor}__frozen",
            f"{target_sensor}__replay",
        ]
        target_flags = scenario_alarms.loc[mask, target_columns]
        target_onsets = event_onsets[target_columns]
        target_sensor_hours_flagged = int(target_flags.any(axis=1).sum())
        target_onset_positions = target_onsets.any(axis=1).to_numpy().nonzero()[0]
        target_active_at_start = bool(previous_flags[target_columns].any())
        synthetic_target_alarm_active_at_start += int(target_active_at_start)
        target_sensor_checks = sorted(
            column.rsplit("__", 1)[1]
            for column in target_columns
            if target_flags[column].any()
        )
        synthetic_any_alarm_count += int(event_hours.any())
        synthetic_rows.append(
            {
                "scenario_id": scenario.scenario_id,
                "family_variant": scenario.family_variant,
                "target_component": scenario.target_component,
                "target_sensor": target_sensor,
                "attack_hours": int(mask.sum()),
                "hours_flagged": int(event_hours.sum()),
                "any_sensor_detected": bool(event_hours.any()),
                "any_alarm_active_at_start": bool(
                    first_position is not None
                    and first_position > 0
                    and previous_flags.any()
                ),
                "new_alarm_onset_in_attack": bool(len(any_onset_positions)),
                "target_sensor_hours_flagged": target_sensor_hours_flagged,
                "target_alarm_active_at_start": target_active_at_start,
                "target_sensor_detected": bool(len(target_onset_positions)),
                "target_sensor_checks": ";".join(target_sensor_checks),
                "delay_to_first_any_sensor_onset_h": (
                    int(any_onset_positions[0]) if len(any_onset_positions) else None
                ),
                "delay_to_first_target_sensor_onset_h": (
                    int(target_onset_positions[0])
                    if len(target_onset_positions)
                    else None
                ),
            }
        )
    synthetic_table = pd.DataFrame(synthetic_rows)

    output_dir = ROOT_DIR / "results" / "phase2" / "B3"
    output_dir.mkdir(parents=True, exist_ok=True)
    threshold_table = pd.DataFrame(
        [
            {
                "sensor": sensor,
                "frozen_limit_hours": threshold.frozen_limit_hours,
                "replay_max_correlation": threshold.replay_max_correlation,
            }
            for sensor, threshold in thresholds.items()
        ]
    )
    threshold_table.to_csv(output_dir / "sensor_thresholds.csv", index=False)
    per_attack.to_csv(output_dir / "per_attack_table.csv", index=False)
    synthetic_table.to_csv(
        output_dir / "synthetic_concealment_table.csv", index=False
    )
    calibration_alarms.loc[calibration_alarms.any(axis=1)].to_csv(
        output_dir / "dataset03_calibration_alarms.csv"
    )
    pd.DataFrame(sensor_alarm_episodes(alarms04)).to_csv(
        output_dir / "dataset04_episodes.csv", index=False
    )

    summary = {
        "date": date.today().isoformat(),
        "commit_hash": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT_DIR, text=True
        ).strip(),
        "dataset03_calibration_false_alarm_hours": dataset03_calibration_false_alarms,
        "dataset04_normal_false_alarm_hours": dataset04_normal_false_alarms,
        "dataset04_attacks_detected": int(per_attack["detected"].sum()),
        "dataset04_attack_count": len(per_attack),
        "dataset04_attacks_with_any_alarm": int(
            per_attack["hours_flagged"].gt(0).sum()
        ),
        "synthetic_concealment_detected": int(
            synthetic_table["target_sensor_detected"].sum()
        ),
        "synthetic_concealment_count": len(synthetic_table),
        "synthetic_concealment_any_alarm": synthetic_any_alarm_count,
        "synthetic_target_alarm_active_at_start": synthetic_target_alarm_active_at_start,
        "synthetic_source_scenario_count": 112,
        "success_criterion": "diagnostic_only",
        "sensor_count": len(sensor_columns(dataset03)),
        "replay_disabled_sensors": sorted(
            sensor
            for sensor, threshold in thresholds.items()
            if threshold.replay_max_correlation is None
        ),
    }
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2) + "\n",
        encoding="utf-8",
    )
    readme = f"""# Phase II B3 - Frozen / replayed sensor check

## Run record

- Command: `python scripts/phase2_b3_results.py`
- Commit hash at run: `{summary["commit_hash"]}` (working tree changes are uncommitted).
- Date: {summary["date"]}.
- Thresholds: learned on Dataset03's first 80%; Dataset03's final 20% is reported as calibration-only false alarms.
- Success criterion: diagnostic only; no performance pass/fail.
- Test set: not loaded.

## Summary

- Non-status sensors evaluated: {summary["sensor_count"]}.
- Dataset03 calibration false-alarm hours: {dataset03_calibration_false_alarms}.
- Dataset04 normal-hour false alarms: {dataset04_normal_false_alarms}.
- Dataset04 attacks with a new alarm onset during the attack: {summary["dataset04_attacks_detected"]}/{summary["dataset04_attack_count"]}; any alarm during the attack: {summary["dataset04_attacks_with_any_alarm"]}/{summary["dataset04_attack_count"]}.
- Synthetic concealment scenarios with a new alarm onset on the targeted sensor: {summary["synthetic_concealment_detected"]}/{summary["synthetic_concealment_count"]}; any-sensor alarms: {synthetic_any_alarm_count}/{summary["synthetic_concealment_count"]}; target alarms already active at attack start: {synthetic_target_alarm_active_at_start}/{summary["synthetic_concealment_count"]} (from the 112 successful scenarios).
- Replay was unavailable for sensors with constant training blocks and undefined Pearson correlation: {", ".join(summary["replay_disabled_sensors"]) or "none"}. Their frozen check remains active.
- The large false-alarm counts show that the unfiltered checks are diagnostic and are not ready for fusion as-is.

## Dataset04 per-attack results

{_markdown_table(per_attack)}

## Synthetic concealment results

{_markdown_table(synthetic_table)}

Thresholds and the complete B1-compatible Dataset04 episode list are in the
adjacent CSV files. Synthetic labels are used only to score alarms within the
predeclared attack interval; they are not detector inputs.
"""
    (output_dir / "README.md").write_text(readme, encoding="utf-8")
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
