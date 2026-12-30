"""Evaluate source-informed Method F against raw-residual localization."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.phase2_a3_reconstruct as a3
from src.detection.dataset_loader import BATADALDatasetLoader
from src.detection.frozen_check import (
    fit_sensor_thresholds,
    load_hourly_dataset,
    predict_sensor_alarms,
)
from src.detection.graph_model import build_adjacency_matrix_from_graph
from src.detection.preprocessing import DataPreprocessor
from src.detection.rule_check import (
    ControlRule,
    assert_test_unlocked,
    parse_control_rules,
    rule_violations,
)
from src.detection.scoring import calibrated_sensor_variance
from src.detection.tank_balance import (
    fit_tank_balance,
    load_dataset as load_balance_dataset,
    predict_tank_alarms,
)
from src.evaluation.data_prep import build_splits
from src.evaluation.fair_localization import (
    evaluate_physics_method,
    paired_attack_bootstrap,
)
from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import build_network_graph
from src.root_cause.sensitivity_signatures import load_sensitivity_signatures

SEEDS = (42, 123, 2024, 3407, 9999)
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261203
TARGET_OFFSET = 23
EVIDENCE_PATH = ROOT / "results" / "phase2" / "A3" / "per_sensor_residual_evidence.npz"
SYNTHETIC_ROOT = ROOT / "results" / "method_e_generalization"
OUTPUT_DIR = ROOT / "results" / "phase2" / "C1"


def _asset_name(asset: str) -> str:
    if asset.startswith("PU"):
        return f"Pump {asset}"
    if asset.upper().startswith("V"):
        return f"Valve {asset}"
    raise ValueError(f"Unsupported control-rule asset type: {asset}")


def _physics_evidence(
    rule_frame: pd.DataFrame,
    balance_frame: pd.DataFrame,
    timestamps: pd.Series | pd.DatetimeIndex,
    rules: list[ControlRule],
    tank_models: dict,
    sensor_thresholds: dict,
    candidates: list[str],
) -> tuple[np.ndarray, np.ndarray]:
    target_index = pd.DatetimeIndex(pd.to_datetime(timestamps))
    aligned_rules = rule_frame.reindex(target_index)
    aligned_balance = balance_frame.reindex(target_index)
    if aligned_rules.isna().all(axis=1).any() or aligned_balance.isna().all(axis=1).any():
        raise ValueError("Physics datasets are missing target-aligned timestamps.")

    asset_positions = {asset: index for index, asset in enumerate(candidates)}
    asset_flags = np.zeros((len(target_index), len(candidates)), dtype=bool)
    rule_alarm_frame = rule_violations(aligned_rules, rules, tol=0.0)
    for rule in rules:
        asset = _asset_name(rule.asset)
        if asset in asset_positions and rule.asset in rule_alarm_frame:
            asset_flags[:, asset_positions[asset]] |= rule_alarm_frame[rule.asset].to_numpy(dtype=bool)

    tank_alarms = predict_tank_alarms(
        aligned_balance,
        tank_models,
        minimum_calibration_r2=0.6,
        minimum_consecutive_hours=2,
    )
    for tank in tank_alarms.columns:
        tank_asset = f"Tank {tank}"
        active = tank_alarms[tank].to_numpy(dtype=bool)
        if tank_asset in asset_positions:
            asset_flags[:, asset_positions[tank_asset]] |= active
        for rule in rules:
            if rule.tank == tank:
                controlled_asset = _asset_name(rule.asset)
                if controlled_asset in asset_positions:
                    asset_flags[:, asset_positions[controlled_asset]] |= active

    b3_flags = predict_sensor_alarms(aligned_rules, sensor_thresholds).any(axis=1).to_numpy(dtype=bool)
    b1_flags = rule_alarm_frame.any(axis=1).to_numpy(dtype=bool)
    b2_flags = tank_alarms.any(axis=1).to_numpy(dtype=bool)
    return asset_flags, b1_flags | b2_flags | b3_flags


def _scenario_frame(path: Path, loader: BATADALDatasetLoader, sensors: list[str]):
    frame, loaded_sensors, label_column = loader.load_csv(path)
    if loaded_sensors != sensors:
        raise ValueError(f"Scenario sensor order mismatch: {path}.")
    if label_column is None or label_column not in frame:
        raise ValueError(f"Scenario labels missing from {path}.")
    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"])
    indexed = frame.set_index("DATETIME", drop=False)
    return frame, indexed, label_column


def _infer_sensor_scores(
    frame: pd.DataFrame,
    sensors: list[str],
    preprocessor: DataPreprocessor,
    model: torch.nn.Module,
    adjacency: torch.Tensor,
    variance: np.ndarray,
) -> np.ndarray:
    cleaned = preprocessor.handle_missing_values(frame, sensors)
    features = preprocessor.transform_features(cleaned, sensors)
    windows, targets, _ = preprocessor.create_forecasting_windows(
        features, forecast_horizon=a3.HORIZON
    )
    predictions = a3._predict(model, adjacency, windows)
    return np.square(predictions - targets)[:, -1, :] / variance[-1]


def _summary_by_seed(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    frame = pd.DataFrame(records)
    rows = []
    for (dataset, timing, seed), group in frame.groupby(["dataset", "timing", "seed"]):
        rows.append({
            "dataset": dataset,
            "timing": timing,
            "seed": int(seed),
            "attacks_or_scenarios": int(group.attack_id.nunique()),
            "detector_events_matched": int(
                group.loc[group.timing == "detector", "detected"].sum()
            ),
            "A_strict_top3": int(group["A_raw_residual_top3"].sum()),
            "F_strict_top3": int(group["F_physics_asset_rank_top3"].sum()),
            "A_top3_pct": float(100.0 * group["A_raw_residual_top3"].mean()),
            "F_top3_pct": float(100.0 * group["F_physics_asset_rank_top3"].mean()),
        })
    return rows


def run() -> dict[str, Any]:
    if os.environ.get("XR_FINAL_EVAL") == "1":
        raise RuntimeError("C1 must run before the final test-set unlock.")
    output_names = (
        "method_f_records.csv",
        "method_f_summary.csv",
        "method_f_bootstrap.json",
        "method_f_report.json",
    )
    existing = [OUTPUT_DIR / name for name in output_names if (OUTPUT_DIR / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite C1 outputs: {existing}")
    if not EVIDENCE_PATH.is_file():
        raise FileNotFoundError(f"Required A3 evidence is missing: {EVIDENCE_PATH}")

    raw_dir = ROOT / "data" / "raw"
    attacks = pd.read_csv(ROOT / "data" / "ground_truth_attacks.csv")
    d04_attacks = attacks[attacks.dataset == "Dataset04"].copy()
    d04_attacks["start_time"] = pd.to_datetime(d04_attacks.start_time)
    d04_attacks["end_time"] = pd.to_datetime(d04_attacks.end_time)
    splits = build_splits(ROOT, attacks, harmonise=True)
    if set(splits.evaluation) != {"Dataset04"}:
        raise RuntimeError("C1 must only load Dataset04 before Phase F.")

    signatures = load_sensitivity_signatures(ROOT / "results" / "sensitivity_signatures.npz")
    if signatures["sensors"] != splits.sensors:
        raise ValueError("Hydraulic signature sensors do not match Dataset03/04.")
    candidates = list(signatures["asset_labels"])
    if len(candidates) != 22:
        raise ValueError(f"Expected 22 candidate assets, found {len(candidates)}.")

    network = load_ctown_network(raw_dir / "CTOWN.INP")
    graph = build_network_graph(network)
    adjacency = build_adjacency_matrix_from_graph(graph, splits.sensors, max_hops=3)
    rules = parse_control_rules(raw_dir / "CTOWN.INP")
    d03_rule = load_hourly_dataset(raw_dir / "BATADAL_dataset03.csv")
    d04_rule = load_hourly_dataset(raw_dir / "BATADAL_dataset04.csv")
    d03_balance = load_balance_dataset(raw_dir / "BATADAL_dataset03.csv").round(2)
    d04_balance = load_balance_dataset(raw_dir / "BATADAL_dataset04.csv")
    tank_models = fit_tank_balance(d03_balance, lags=(1, 2))
    sensor_thresholds = fit_sensor_thresholds(d03_rule)
    d04_timestamps = splits.evaluation["Dataset04"][2]
    d04_asset_flags, d04_fusion_physics = _physics_evidence(
        d04_rule,
        d04_balance,
        d04_timestamps,
        rules,
        tank_models,
        sensor_thresholds,
        candidates,
    )

    synthetic = pd.read_csv(SYNTHETIC_ROOT / "synthetic_attack_ground_truth.csv")
    synthetic = synthetic[
        (synthetic.simulation_success.astype(str).str.lower() == "true")
        & (synthetic.family_variant == "unseen")
    ].copy()
    if len(synthetic) != 73:
        raise ValueError(f"Expected 73 successful unseen scenarios, found {len(synthetic)}.")

    loader = BATADALDatasetLoader()
    scenarios = {}
    for row in synthetic.itertuples(index=False):
        scenario_id = str(row.scenario_id)
        path = ROOT / str(row.scenario_csv).replace("\\", os.sep)
        if "test_dataset" in str(path).lower():
            raise RuntimeError(f"Refusing to load held-out test data: {path}")
        frame, indexed, label_column = _scenario_frame(path, loader, splits.sensors)
        timestamps = pd.Series(frame.DATETIME.iloc[TARGET_OFFSET:].reset_index(drop=True))
        physics_flags, fusion_physics = _physics_evidence(
            indexed,
            indexed,
            timestamps,
            rules,
            tank_models,
            sensor_thresholds,
            candidates,
        )
        attack = pd.DataFrame([{
            "dataset": "Synthetic unseen",
            "attack_id": scenario_id,
            "attack_type": str(row.attack_type),
            "component_type": str(row.component_type),
            "target_component": str(row.target_component),
            "attacked_components": str(row.affected_components),
            "start_time": pd.Timestamp(row.start_time),
            "end_time": pd.Timestamp(row.end_time),
        }])
        scenarios[scenario_id] = {
            "frame": frame,
            "indexed": indexed,
            "label_column": label_column,
            "timestamps": timestamps,
            "physics_asset_flags": physics_flags,
            "fusion_physics_flags": fusion_physics,
            "attack": attack,
            "row": row,
        }

    d04_labels = splits.labels["Dataset04"]
    if len(d04_labels) != len(d04_timestamps):
        raise ValueError("Dataset04 labels and target timestamps are not aligned.")
    evidence = np.load(EVIDENCE_PATH, allow_pickle=False)
    records: list[dict[str, Any]] = []
    torch.set_num_threads(1)
    for seed in SEEDS:
        model = a3._new_model(len(splits.sensors))
        checkpoint = ROOT / "models" / "seeds" / f"detection_gnn_A_CTOWN_seed{seed}.pt"
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            strict=True,
        )
        model.eval()
        calibration_predictions = a3._predict(model, adjacency, splits.calibration[0])
        calibration_errors = np.square(calibration_predictions - splits.calibration[1])
        variance = calibrated_sensor_variance(
            calibration_errors, splits.sensors, splits.preprocessor.scaler
        )
        calibration_path = ROOT / "models" / "seeds" / (
            f"detection_gnn_A_CTOWN_seed{seed}.calibration.json"
        )
        threshold = float(json.loads(calibration_path.read_text(encoding="utf-8"))[
            "aggregation_thresholds"
        ]["mean"])

        dataset_scores = np.asarray(
            evidence[f"seed_{seed}_dataset04_sensor_residuals"], dtype=float
        )
        gnn_scores = np.asarray(
            evidence[f"seed_{seed}_dataset04_score_mean"], dtype=float
        )
        asset_flags = d04_asset_flags
        fusion_flags = _or_flags(
            gnn_scores >= threshold,
            d04_fusion_physics,
        )
        records.extend(evaluate_physics_method(
            sensor_scores=dataset_scores,
            sensors=splits.sensors,
            timestamps=d04_timestamps,
            attacks=d04_attacks,
            candidate_assets=candidates,
            physics_asset_flags=asset_flags,
            detector_alarm_flags=fusion_flags,
            seed=seed,
        ))

        for scenario_id, data in scenarios.items():
            frame = data["frame"]
            sensor_scores = _infer_sensor_scores(
                frame,
                splits.sensors,
                splits.preprocessor,
                model,
                adjacency,
                variance,
            )
            a3_key = f"seed_{seed}_scenario_{scenario_id}"
            saved_scores = np.asarray(evidence[f"{a3_key}_score_mean"], dtype=float)
            if len(sensor_scores) != len(saved_scores):
                raise ValueError(f"Scenario residual alignment failed: {scenario_id}, seed {seed}.")
            if not np.allclose(sensor_scores.mean(axis=1), saved_scores, rtol=2e-5, atol=1e-6):
                raise ValueError(f"Recomputed residuals do not match A3 evidence: {scenario_id}, seed {seed}.")
            fusion_flags = _or_flags(
                saved_scores >= threshold,
                data["fusion_physics_flags"],
            )
            records.extend(evaluate_physics_method(
                sensor_scores=sensor_scores,
                sensors=splits.sensors,
                timestamps=data["timestamps"],
                attacks=data["attack"],
                candidate_assets=candidates,
                physics_asset_flags=data["physics_asset_flags"],
                detector_alarm_flags=fusion_flags,
                seed=seed,
            ))
        print(f"seed={seed} Method F evaluation complete", flush=True)

    record_frame = pd.DataFrame(records)
    comparisons = {}
    for dataset in ("Dataset04", "Synthetic unseen"):
        selected = [
            row for row in records
            if row["dataset"] == dataset and row["timing"] == "detector"
        ]
        comparisons[dataset] = paired_attack_bootstrap(
            selected,
            "F_physics_asset_rank",
            "A_raw_residual",
            metric="top3",
            timing="detector",
            n_resamples=BOOTSTRAP_RESAMPLES,
            seed=BOOTSTRAP_SEED,
        )
    summary_rows = _summary_by_seed(records)
    success = {
        dataset: bool(
            result["point_difference_pct"] > 0.0
            and result["ci95_lower_pct"] > 0.0
        )
        for dataset, result in comparisons.items()
    }
    report = {
        "status": "completed",
        "protocol_deviation": "Uses the newly reconstructed A3 checkpoints and B4 fusion alerts after user authorization; not a reproduction of the unavailable original checkpoints.",
        "test_set_loaded": False,
        "seeds": list(SEEDS),
        "candidate_count": len(candidates),
        "candidate_assets": candidates,
        "dataset04_attacks": int(len(d04_attacks)),
        "synthetic_unseen_scenarios": int(len(synthetic)),
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "detector_timed_paired_bootstrap": comparisons,
        "success_by_dataset": success,
        "success_criterion_met": bool(all(success.values())),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    record_frame.to_csv(OUTPUT_DIR / "method_f_records.csv", index=False)
    pd.DataFrame(summary_rows).to_csv(OUTPUT_DIR / "method_f_summary.csv", index=False)
    (OUTPUT_DIR / "method_f_bootstrap.json").write_text(
        json.dumps(comparisons, indent=2) + "\n", encoding="utf-8"
    )
    (OUTPUT_DIR / "method_f_report.json").write_text(
        json.dumps(report, indent=2) + "\n", encoding="utf-8"
    )
    evidence.close()
    return report


def _or_flags(*arrays: np.ndarray) -> np.ndarray:
    if not arrays:
        raise ValueError("At least one alarm array is required.")
    flags = [np.asarray(array, dtype=bool).ravel() for array in arrays]
    if len({len(array) for array in flags}) != 1:
        raise ValueError("Alarm arrays must have equal lengths.")
    return np.logical_or.reduce(flags)


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
