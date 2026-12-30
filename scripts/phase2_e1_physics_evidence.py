"""Write Dataset04 physics-check episodes for the Phase II E1 dashboard."""
from __future__ import annotations

import json
import subprocess
import sys
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.detection.frozen_check import (  # noqa: E402
    fit_sensor_thresholds,
    load_hourly_dataset as load_frozen_dataset,
    predict_sensor_alarms,
    sensor_alarm_episodes,
)
from src.detection.rule_check import (  # noqa: E402
    assert_test_unlocked,
    parse_control_rules,
    rule_episodes,
    rule_violations,
)
from src.detection.tank_balance import (  # noqa: E402
    build_feature_matrix,
    fit_tank_balance,
    load_dataset as load_balance_dataset,
    predict_tank_alarms,
)

DATASET03_PATH = ROOT / "data" / "raw" / "BATADAL_dataset03.csv"
DATASET04_PATH = ROOT / "data" / "raw" / "BATADAL_dataset04.csv"
CTOWN_PATH = ROOT / "data" / "raw" / "CTOWN.INP"
GROUND_TRUTH_PATH = ROOT / "data" / "ground_truth_attacks.csv"
OUTPUT_DIR = ROOT / "results" / "phase2" / "E1"
OUTPUT_PATH = OUTPUT_DIR / "physics_alarm_episodes.csv"
SUMMARY_PATH = OUTPUT_DIR / "physics_alarm_summary.json"
README_PATH = OUTPUT_DIR / "README.md"
TANK_BALANCE_LAGS = (1, 2)
TANK_BALANCE_MINIMUM_R2 = 0.6
TANK_BALANCE_PERSISTENCE_HOURS = 2


def _attack_ids(
    start: pd.Timestamp,
    end: pd.Timestamp,
    attacks: pd.DataFrame,
) -> str:
    matched = attacks[
        (attacks["start_time"] <= end) & (attacks["end_time"] >= start)
    ]["attack_id"]
    return ";".join(str(int(value)) for value in matched)


def _episode_row(
    *,
    source: str,
    start: pd.Timestamp,
    end: pd.Timestamp,
    asset: str,
    reason: str,
    hours: int,
    attacks: pd.DataFrame,
    sensor: str | None = None,
) -> dict[str, Any]:
    return {
        "alarm_source": source,
        "start_time": start,
        "end_time": end,
        "asset": asset,
        "sensor": sensor or "",
        "hours": hours,
        "reason": reason,
        "attack_ids": _attack_ids(start, end, attacks),
    }


def _tank_balance_episodes(
    dataset03: pd.DataFrame,
    dataset04: pd.DataFrame,
    attacks: pd.DataFrame,
) -> list[dict[str, Any]]:
    models = fit_tank_balance(dataset03.round(2), lags=TANK_BALANCE_LAGS)
    alarms = predict_tank_alarms(
        dataset04,
        models,
        minimum_calibration_r2=TANK_BALANCE_MINIMUM_R2,
        minimum_consecutive_hours=TANK_BALANCE_PERSISTENCE_HOURS,
    )
    rows = []
    for tank, model in models.items():
        if model.calibration_r2 < TANK_BALANCE_MINIMUM_R2:
            continue
        features = build_feature_matrix(
            dataset04,
            model.flow_columns,
            model.status_columns,
            model.lags,
        )
        residual = (
            dataset04[f"L_{tank}"].diff().to_numpy(dtype=float)
            - features @ model.weights
        )
        active = alarms[tank].to_numpy(dtype=bool)
        start = 0
        while start < len(active):
            if not active[start]:
                start += 1
                continue
            end = start + 1
            while (
                end < len(active)
                and active[end]
                and dataset04.index[end] - dataset04.index[end - 1]
                == pd.Timedelta(hours=1)
            ):
                end += 1
            positions = np.arange(start, end)
            peak_residual = float(np.nanmax(np.abs(residual[positions])))
            reason = (
                f"{tank} hourly level-change residual reached {peak_residual:.4f} m/h "
                f"(Dataset03 threshold {model.threshold:.4f} m/h; "
                f"calibration R² {model.calibration_r2:.3f}; "
                f"{TANK_BALANCE_PERSISTENCE_HOURS}-hour persistence)"
            )
            rows.append(_episode_row(
                source="B2 tank-balance",
                start=dataset04.index[start],
                end=dataset04.index[end - 1],
                asset=f"Tank {tank}",
                sensor=f"L_{tank}",
                reason=reason,
                hours=end - start,
                attacks=attacks,
            ))
            start = end
    return rows


def _build_episodes() -> list[dict[str, Any]]:
    for path in (DATASET03_PATH, DATASET04_PATH, CTOWN_PATH, GROUND_TRUTH_PATH):
        assert_test_unlocked(path)

    rules = parse_control_rules(CTOWN_PATH)
    dataset03_rule = load_frozen_dataset(DATASET03_PATH)
    dataset04_rule = load_frozen_dataset(DATASET04_PATH)
    control_alarms = rule_violations(dataset04_rule, rules, tol=0.0)

    attacks = pd.read_csv(GROUND_TRUTH_PATH)
    attacks = attacks[attacks["dataset"] == "Dataset04"].copy()
    attacks["start_time"] = pd.to_datetime(attacks["start_time"], format="%Y-%m-%d %H:%M")
    attacks["end_time"] = pd.to_datetime(attacks["end_time"], format="%Y-%m-%d %H:%M")

    rows = []
    for episode in rule_episodes(control_alarms):
        rows.append(_episode_row(
            source="B1 control-rule",
            start=pd.Timestamp(episode["start"]),
            end=pd.Timestamp(episode["end"]),
            asset=str(episode["asset"]),
            reason=str(episode["reason"]),
            hours=int(episode["hours"]),
            attacks=attacks,
        ))

    dataset03_balance = load_balance_dataset(DATASET03_PATH)
    dataset04_balance = load_balance_dataset(DATASET04_PATH)
    rows.extend(_tank_balance_episodes(dataset03_balance, dataset04_balance, attacks))

    thresholds = fit_sensor_thresholds(dataset03_rule)
    frozen_alarms = predict_sensor_alarms(dataset04_rule, thresholds)
    for episode in sensor_alarm_episodes(frozen_alarms):
        rows.append(_episode_row(
            source="B3 frozen/replay",
            start=pd.Timestamp(episode["start"]),
            end=pd.Timestamp(episode["end"]),
            asset=str(episode["asset"]),
            sensor=str(episode["sensor"]),
            reason=str(episode["reason"]),
            hours=int(episode["hours"]),
            attacks=attacks,
        ))
    return sorted(rows, key=lambda row: (row["start_time"], row["alarm_source"], row["asset"]))


def main() -> None:
    if OUTPUT_PATH.exists() or SUMMARY_PATH.exists() or README_PATH.exists():
        raise FileExistsError(
            "Refusing to overwrite existing E1 artifacts under "
            f"{OUTPUT_DIR}; inspect them before rerunning."
        )
    rows = _build_episodes()
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    table = pd.DataFrame(rows, columns=(
        "alarm_source", "start_time", "end_time", "asset", "sensor",
        "hours", "reason", "attack_ids",
    ))
    table.to_csv(OUTPUT_PATH, index=False, date_format="%Y-%m-%d %H:%M:%S")
    summary = {
        "dataset": "Dataset04",
        "test_set_loaded": False,
        "alarm_episode_count": len(table),
        "alarm_episode_count_by_source": (
            table["alarm_source"].value_counts().to_dict() if not table.empty else {}
        ),
        "attack_count": 7,
        "tank_balance_lags": list(TANK_BALANCE_LAGS),
        "tank_balance_minimum_calibration_r2": TANK_BALANCE_MINIMUM_R2,
        "tank_balance_persistence_hours": TANK_BALANCE_PERSISTENCE_HOURS,
        "rule_reason_count": int(
            table.loc[table["alarm_source"] == "B1 control-rule", "reason"].ne("").sum()
        ),
        "path": "results/phase2/E1/physics_alarm_episodes.csv",
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ROOT, text=True
        ).strip(),
        "run_date": date.today().isoformat(),
    }
    source_summary = ", ".join(
        f"{source}: {count}"
        for source, count in sorted(summary["alarm_episode_count_by_source"].items())
    )
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    README_PATH.write_text(
        f"""# E1 — Exact explanations and readable physics reasons

## Available implementation

Command: `\\.venv\\Scripts\\python.exe scripts\\phase2_e1_physics_evidence.py`  
Commit at run: `{summary["commit"]}`  
Run date: {summary["run_date"]}

The Dataset04 physics timeline contains **{summary["alarm_episode_count"]} alarm episodes**
({source_summary}). Each episode includes its source and a plain-language
reason. B1 reasons use the measured tank level and parsed CTOWN ON/OFF thresholds; B2 reasons
include the tank-balance residual, Dataset03 threshold, calibration R², and persistence rule;
B3 reasons distinguish frozen and replay alarms. These are per-episode checks, not a fused
detector. The test set was not loaded.

## E1 status

The dashboard implementation is available: the demo presents exact normalized-residual score
shares as the primary explanation and SHAP as a separate, secondary view of forecast inputs.
The Dataset04 physics timeline includes source-tagged episodes with readable reasons, and the CPIS
table shows its factors and the "not simulated" status.

The single-checkpoint, oracle-interval-conditioned Dataset04 explanation diagnostic is reported
in `dataset04_summary.json` and its companion CSV files. A multi-seed and detector-timed
explanation-quality evaluation remains blocked pending the original five-seed checkpoints and
aligned inference evidence. The saved `results/explanation_quality_report.json` is explicitly a
Test Dataset study of attacks 8–14; it is held out and was not used here.
""",
        encoding="utf-8",
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
