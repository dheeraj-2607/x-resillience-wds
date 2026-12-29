"""Evaluate hourly GNN + B1-B3 OR fusion using the reconstructed A3 evidence."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.dataset_loader import BATADALDatasetLoader
from src.detection.evaluate import DetectionEvaluator
from src.detection.frozen_check import (
    fit_sensor_thresholds,
    load_hourly_dataset,
    predict_sensor_alarms,
)
from src.detection.rule_check import (
    assert_test_unlocked,
    parse_control_rules,
    rule_violations,
)
from src.detection.tank_balance import (
    fit_tank_balance,
    load_dataset as load_balance_dataset,
    predict_tank_alarms,
)
from src.evaluation.data_prep import build_splits

SEEDS = (42, 123, 2024, 3407, 9999)
AGGREGATION = "mean"
TARGET_OFFSET = 23
EVIDENCE_PATH = ROOT / "results" / "phase2" / "A3" / "per_sensor_residual_evidence.npz"
SYNTHETIC_ROOT = ROOT / "results" / "method_e_generalization"
OUTPUT_DIR = ROOT / "results" / "phase2" / "B4"
DETECTORS = ("B1", "B2", "B3", "GNN_mean")


def _or_flags(*detector_flags: np.ndarray) -> np.ndarray:
    if not detector_flags:
        raise ValueError("At least one detector flag array is required.")
    arrays = [np.asarray(flags, dtype=bool).ravel() for flags in detector_flags]
    if len({len(flags) for flags in arrays}) != 1:
        raise ValueError("Detector flag arrays must have equal lengths.")
    return np.logical_or.reduce(arrays)


def _aligned_physics_flags(
    frame: pd.DataFrame,
    timestamps: pd.Series | pd.DatetimeIndex,
    rules: list,
    tank_models: dict,
    sensor_thresholds: dict,
) -> dict[str, np.ndarray]:
    target_index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    if target_index.has_duplicates or not target_index.is_monotonic_increasing:
        raise ValueError("Target timestamps must be unique and increasing.")
    aligned = frame.reindex(target_index)
    if aligned.isna().all(axis=1).any():
        raise ValueError("Physics data is missing one or more target timestamps.")
    b1 = rule_violations(aligned, rules, tol=0.0).any(axis=1).to_numpy(dtype=bool)
    b2 = predict_tank_alarms(
        aligned,
        tank_models,
        minimum_calibration_r2=0.6,
        minimum_consecutive_hours=2,
    ).any(axis=1).to_numpy(dtype=bool)
    b3 = predict_sensor_alarms(aligned, sensor_thresholds).any(axis=1).to_numpy(dtype=bool)
    return {"B1": b1, "B2": b2, "B3": b3}


def _score_metrics(labels: np.ndarray, flags: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(labels).ravel()
    alarms = np.asarray(flags, dtype=bool).ravel()
    if len(truth) != len(alarms):
        raise ValueError("Labels and alarms must have equal lengths.")
    metrics = DetectionEvaluator().evaluate_predictions(truth, alarms.astype(float))
    valid = np.isfinite(truth) & (truth != -999)
    normal = valid & (truth == 0)
    metrics["normal_hour_false_alarms"] = int(np.sum(alarms[normal]))
    metrics["normal_hours"] = int(np.sum(normal))
    return metrics


def _attack_detection(
    timestamps: pd.Series,
    flags: np.ndarray,
    attacks: pd.DataFrame,
) -> list[dict[str, Any]]:
    alarms = np.asarray(flags, dtype=bool)
    rows = []
    for attack in attacks.itertuples(index=False):
        start = pd.Timestamp(attack.start_time)
        end = pd.Timestamp(attack.end_time)
        inside = timestamps.between(start, end).to_numpy()
        hits = np.flatnonzero(inside & alarms)
        rows.append({
            "attack_id": int(attack.attack_id),
            "detected": bool(len(hits)),
            "delay_hours": (
                float((timestamps.iloc[hits[0]] - start).total_seconds() / 3600.0)
                if len(hits)
                else None
            ),
        })
    return rows


def _unique_counts(
    detector_attacks: dict[str, set[str]],
) -> dict[str, int]:
    return {
        detector: sum(
            attack in found
            and all(attack not in other for name, other in detector_attacks.items() if name != detector)
            for attack in set.union(*detector_attacks.values())
        )
        for detector, found in detector_attacks.items()
    }


def run() -> dict[str, Any]:
    if os.environ.get("XR_FINAL_EVAL") == "1":
        raise RuntimeError("B4 must run before the final test-set unlock.")
    output_names = (
        "dataset04_metrics_by_seed.csv",
        "dataset04_metrics_summary.csv",
        "dataset04_attack_delays.csv",
        "synthetic_per_scenario.csv",
        "synthetic_coverage.csv",
        "fusion_summary.json",
    )
    existing_outputs = [OUTPUT_DIR / name for name in output_names if (OUTPUT_DIR / name).exists()]
    if existing_outputs:
        raise FileExistsError(f"Refusing to overwrite B4 outputs: {existing_outputs}")
    if not EVIDENCE_PATH.is_file():
        raise FileNotFoundError(f"Required A3 per-sensor evidence is missing: {EVIDENCE_PATH}")

    raw_dir = ROOT / "data" / "raw"
    d03_rule = load_hourly_dataset(raw_dir / "BATADAL_dataset03.csv")
    d04_rule = load_hourly_dataset(raw_dir / "BATADAL_dataset04.csv")
    d03_balance = load_balance_dataset(raw_dir / "BATADAL_dataset03.csv").round(2)
    d04_balance = load_balance_dataset(raw_dir / "BATADAL_dataset04.csv")
    rules = parse_control_rules(raw_dir / "CTOWN.INP")
    tank_models = fit_tank_balance(d03_balance, lags=(1, 2))
    sensor_thresholds = fit_sensor_thresholds(d03_rule)

    attacks = pd.read_csv(ROOT / "data" / "ground_truth_attacks.csv")
    d04_attacks = attacks[attacks["dataset"] == "Dataset04"].copy()
    d04_attacks["start_time"] = pd.to_datetime(d04_attacks["start_time"])
    d04_attacks["end_time"] = pd.to_datetime(d04_attacks["end_time"])
    splits = build_splits(ROOT, attacks, harmonise=True)
    if set(splits.evaluation) != {"Dataset04"}:
        raise RuntimeError("B4 must only load Dataset04 before Phase F.")
    _, _, d04_timestamps = splits.evaluation["Dataset04"]
    d04_labels = splits.labels["Dataset04"]
    if len(d04_labels) != len(d04_timestamps):
        raise ValueError("Dataset04 labels and target timestamps are not aligned.")
    d04_physics = _aligned_physics_flags(
        d04_rule, d04_timestamps, rules, tank_models, sensor_thresholds
    )

    truth_path = SYNTHETIC_ROOT / "synthetic_attack_ground_truth.csv"
    synthetic_truth = pd.read_csv(truth_path)
    synthetic_truth = synthetic_truth[
        synthetic_truth["simulation_success"].astype(str).str.lower() == "true"
    ].copy()
    if len(synthetic_truth) != 112:
        raise ValueError(f"Expected 112 successful synthetic scenarios, found {len(synthetic_truth)}.")

    metrics_rows: list[dict[str, Any]] = []
    delay_rows: list[dict[str, Any]] = []
    scenario_rows: list[dict[str, Any]] = []
    evidence = np.load(EVIDENCE_PATH, allow_pickle=False)
    loader = BATADALDatasetLoader()
    scenario_physics: dict[str, dict[str, Any]] = {}
    for scenario in synthetic_truth.itertuples(index=False):
        scenario_id = str(scenario.scenario_id)
        path = ROOT / str(scenario.scenario_csv).replace("\\", os.sep)
        if "test_dataset" in str(path).lower():
            raise RuntimeError(f"Refusing to load held-out test data: {path}")
        frame, sensors, label_column = loader.load_csv(path)
        if label_column is None or label_column not in frame:
            raise ValueError(f"Scenario labels missing from {path}.")
        if sensors != splits.sensors:
            raise ValueError(f"Scenario sensor order mismatch: {path}.")
        raw_times = pd.DatetimeIndex(pd.to_datetime(frame["DATETIME"]))
        target_times = raw_times[TARGET_OFFSET:]
        labels = frame[label_column].to_numpy(dtype=float)[TARGET_OFFSET:]
        if len(labels) != len(target_times):
            raise ValueError(f"Scenario label and timestamp alignment failed: {scenario_id}.")
        physics = _aligned_physics_flags(
            frame.set_index("DATETIME", drop=False),
            target_times,
            rules,
            tank_models,
            sensor_thresholds,
        )
        scenario_physics[scenario_id] = {
            "timestamps": pd.Series(target_times),
            "labels": labels,
            "physics": physics,
            "family_variant": str(scenario.family_variant),
            "fault_family": str(scenario.fault_family),
            "attack_type": str(scenario.attack_type),
        }

    for seed in SEEDS:
        calibration_path = ROOT / "models" / "seeds" / (
            f"detection_gnn_A_CTOWN_seed{seed}.calibration.json"
        )
        calibration = json.loads(calibration_path.read_text(encoding="utf-8"))
        threshold = float(calibration["aggregation_thresholds"][AGGREGATION])
        gnn_scores = np.asarray(
            evidence[f"seed_{seed}_dataset04_score_{AGGREGATION}"], dtype=float
        )
        if len(gnn_scores) != len(d04_labels):
            raise ValueError(f"Dataset04 score/label alignment failed for seed {seed}.")
        gnn_flags = gnn_scores >= threshold
        detector_flags = {**d04_physics, "GNN_mean": gnn_flags}
        detector_flags["Fused_OR"] = _or_flags(*detector_flags.values())
        attack_sets: dict[str, set[str]] = {}
        for detector, flags in detector_flags.items():
            result = _score_metrics(d04_labels, flags)
            attack_rows = _attack_detection(d04_timestamps, flags, d04_attacks)
            attack_sets[detector] = {
                f"A{row['attack_id']}" for row in attack_rows if row["detected"]
            }
            metrics_rows.append({
                "dataset": "Dataset04",
                "seed": seed,
                "detector": detector,
                "threshold": threshold if detector in ("GNN_mean", "Fused_OR") else None,
                "precision": result["precision"],
                "recall": result["recall"],
                "f1": result["f1_score"],
                "false_positive_rate": result["false_positive_rate"],
                "normal_hour_false_alarms": result["normal_hour_false_alarms"],
                "normal_hours": result["normal_hours"],
                "attacks_detected": len(attack_sets[detector]),
                "attacks_total": len(d04_attacks),
                "unique_attack_detections": None,
            })
            for row in attack_rows:
                delay_rows.append({
                    "dataset": "Dataset04",
                    "seed": seed,
                    "detector": detector,
                    **row,
                })
        unique = _unique_counts({name: attack_sets[name] for name in DETECTORS})
        for row in metrics_rows[-len(detector_flags):]:
            if row["dataset"] == "Dataset04" and row["seed"] == seed:
                row["unique_attack_detections"] = unique.get(row["detector"])

        for scenario in synthetic_truth.itertuples(index=False):
            scenario_id = str(scenario.scenario_id)
            data = scenario_physics[scenario_id]
            scenario_key = f"seed_{seed}_scenario_{scenario_id}"
            labels = np.asarray(data["labels"], dtype=float)
            timestamps = data["timestamps"]
            stored_labels = evidence[f"{scenario_key}_attack_labels"].astype(bool)
            stored_times = np.asarray(
                evidence[f"{scenario_key}_timestamps_ns"], dtype=np.int64
            )
            if not np.array_equal(stored_labels, labels == 1) or not np.array_equal(
                stored_times, pd.DatetimeIndex(timestamps).asi8
            ):
                raise ValueError(f"Saved A3 evidence is not aligned for {scenario_id}, seed {seed}.")
            scores = np.asarray(
                evidence[f"{scenario_key}_score_{AGGREGATION}"], dtype=float
            )
            if len(scores) != len(labels):
                raise ValueError(f"Synthetic score/label alignment failed: {scenario_id}, seed {seed}.")
            flags = {
                **data["physics"],
                "GNN_mean": scores >= threshold,
            }
            flags["Fused_OR"] = _or_flags(*flags.values())
            attack_positions = np.flatnonzero(labels == 1)
            evaluable = bool(len(attack_positions))
            first_attack = timestamps.iloc[attack_positions[0]] if evaluable else None
            per_scenario_flags = {}
            for detector, alarm_flags in flags.items():
                hits = np.flatnonzero((labels == 1) & alarm_flags)
                detected = bool(len(hits))
                delay = (
                    float(
                        (timestamps.iloc[hits[0]] - first_attack).total_seconds() / 3600.0
                    )
                    if detected and first_attack is not None
                    else None
                )
                per_scenario_flags[detector] = detected
                scenario_rows.append({
                    "seed": seed,
                    "scenario_id": scenario_id,
                    "family_variant": data["family_variant"],
                    "fault_family": data["fault_family"],
                    "detector": detector,
                    "gnn_evaluable": evaluable,
                    "detected": detected,
                    "delay_hours": delay,
                    "unique_scenario_detection": None,
                })
                scenario_metrics = scenario_rows[-1]
                scenario_metrics["scenario_attack_hours"] = int(np.sum(labels == 1))
            for detector in DETECTORS:
                if per_scenario_flags[detector] and sum(
                    per_scenario_flags[name] for name in DETECTORS
                ) == 1:
                    for row in reversed(scenario_rows):
                        if row["seed"] != seed or row["scenario_id"] != scenario_id:
                            break
                        if row["detector"] == detector:
                            row["unique_scenario_detection"] = True
                            break
            for row in reversed(scenario_rows):
                if row["seed"] != seed or row["scenario_id"] != scenario_id:
                    break
                if row["unique_scenario_detection"] is None:
                    row["unique_scenario_detection"] = False if row["detector"] in DETECTORS else None

    metrics = pd.DataFrame(metrics_rows)
    delays = pd.DataFrame(delay_rows)
    scenarios = pd.DataFrame(scenario_rows)
    summary = (
        metrics.groupby(["dataset", "detector"], as_index=False)
        .agg(
            seeds=("seed", "nunique"),
            precision_mean=("precision", "mean"),
            precision_sd=("precision", "std"),
            recall_mean=("recall", "mean"),
            recall_sd=("recall", "std"),
            f1_mean=("f1", "mean"),
            f1_sd=("f1", "std"),
            false_positive_rate_mean=("false_positive_rate", "mean"),
            normal_hour_false_alarms_mean=("normal_hour_false_alarms", "mean"),
            attacks_detected_mean=("attacks_detected", "mean"),
            unique_attack_detections_mean=("unique_attack_detections", "mean"),
        )
    )
    coverage = (
        scenarios.groupby(
            ["seed", "detector", "family_variant", "fault_family"],
            as_index=False,
        )
        .agg(
            scenarios=("scenario_id", "nunique"),
            gnn_evaluable_scenarios=("gnn_evaluable", "sum"),
            detected=("detected", "sum"),
            unique_scenario_detections=("unique_scenario_detection", "sum"),
            coverage_pct_all_scenarios=("detected", lambda values: 100.0 * values.mean()),
        )
    )
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    metrics.to_csv(OUTPUT_DIR / "dataset04_metrics_by_seed.csv", index=False)
    summary.to_csv(OUTPUT_DIR / "dataset04_metrics_summary.csv", index=False)
    delays.to_csv(OUTPUT_DIR / "dataset04_attack_delays.csv", index=False)
    scenarios.to_csv(OUTPUT_DIR / "synthetic_per_scenario.csv", index=False)
    coverage.to_csv(OUTPUT_DIR / "synthetic_coverage.csv", index=False)

    gnn_rows = metrics[(metrics.detector == "GNN_mean")]
    fused_rows = metrics[(metrics.detector == "Fused_OR")]
    gnn_scenarios = scenarios[scenarios.detector == "GNN_mean"]
    fused_scenarios = scenarios[scenarios.detector == "Fused_OR"]
    gnn_scenario_counts = gnn_scenarios.groupby("seed")["detected"].sum()
    fused_scenario_counts = fused_scenarios.groupby("seed")["detected"].sum()
    criterion = {
        "dataset04_minimum_6_of_7_attacks": bool((fused_rows.attacks_detected >= 6).all()),
        "dataset04_no_more_normal_hour_false_alarms_than_gnn": bool(
            (fused_rows.normal_hour_false_alarms.to_numpy()
             <= gnn_rows.normal_hour_false_alarms.to_numpy()).all()
        ),
        "more_synthetic_scenarios_than_gnn_for_every_seed": bool(
            (fused_scenario_counts > gnn_scenario_counts).all()
        ),
    }
    criterion["met"] = all(criterion.values())
    report = {
        "status": "completed",
        "protocol_deviation": "B4 uses newly reconstructed A3 checkpoints trained after user authorization; results are not a reproduction of the original five-seed detector.",
        "test_set_loaded": False,
        "aggregation": AGGREGATION,
        "seeds": list(SEEDS),
        "successful_synthetic_scenarios": int(len(synthetic_truth)),
        "synthetic_scenarios_with_no_gnn_attack_target": int(
            scenarios[(scenarios.detector == "GNN_mean") & ~scenarios.gnn_evaluable]
            .scenario_id.nunique()
        ),
        "synthetic_gnn_scenario_detections_by_seed": {
            str(seed): int(gnn_scenario_counts.get(seed, 0)) for seed in SEEDS
        },
        "synthetic_fused_scenario_detections_by_seed": {
            str(seed): int(fused_scenario_counts.get(seed, 0)) for seed in SEEDS
        },
        "criterion": criterion,
    }
    (OUTPUT_DIR / "fusion_summary.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    evidence.close()
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
