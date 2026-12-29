"""Reconstruct five-seed A3 checkpoints and evaluate residual aggregations."""

from __future__ import annotations

import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.dataset_loader import BATADALDatasetLoader
from src.detection.graph_model import SpatioTemporalGNN, build_adjacency_matrix_from_graph
from src.detection.preprocessing import DataPreprocessor
from src.detection.scoring import calibrated_sensor_variance
from src.evaluation.data_prep import build_splits
from src.evaluation.labels import HORIZON, TARGET_OFFSET, WINDOW
from src.evaluation.detection_eval import DetectionEvaluator
from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import build_network_graph

SEEDS = (42, 123, 2024, 3407, 9999)
AGGREGATIONS = ("mean", "max", "top3")
EPOCHS = 50
BATCH_SIZE = 64
LEARNING_RATE = 0.001
THRESHOLD_PERCENTILE = 99.8
SYNTHETIC_ROOT = ROOT / "results" / "method_e_generalization"
OUTPUT_DIR = ROOT / "results" / "phase2" / "A3"
CHECKPOINT_DIR = ROOT / "models" / "seeds"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _aggregate(sensor_scores: np.ndarray) -> dict[str, np.ndarray]:
    if sensor_scores.ndim != 2 or sensor_scores.shape[1] < 3:
        raise ValueError("Sensor residuals must have shape (windows, at least 3 sensors).")
    return {
        "mean": sensor_scores.mean(axis=1),
        "max": sensor_scores.max(axis=1),
        "top3": np.sort(sensor_scores, axis=1)[:, -3:].mean(axis=1),
    }


def _predict(model: SpatioTemporalGNN, adjacency: torch.Tensor, windows: np.ndarray) -> np.ndarray:
    batches = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(windows), 1024):
            batch = torch.from_numpy(
                np.ascontiguousarray(windows[start : start + 1024], dtype=np.float32)
            )
            batches.append(model(batch, adj_matrix=adjacency).cpu().numpy())
    return np.concatenate(batches, axis=0)


def _new_model(sensor_count: int) -> SpatioTemporalGNN:
    return SpatioTemporalGNN(
        in_features=sensor_count,
        window_size=WINDOW,
        hidden_dim=64,
        dropout=0.2,
        forecast_horizon=HORIZON,
    )


def _train(seed: int, x: np.ndarray, y: np.ndarray, adjacency: torch.Tensor, sensors: list[str]):
    np.random.seed(seed)
    torch.manual_seed(seed)
    model = _new_model(len(sensors))
    generator = torch.Generator()
    generator.manual_seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(x), torch.from_numpy(y)),
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator,
    )
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    criterion = nn.MSELoss()
    epoch_losses = []
    for epoch in range(EPOCHS):
        model.train()
        running_loss = 0.0
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x, adj_matrix=adjacency), batch_y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.detach()) * len(batch_x)
        epoch_losses.append(running_loss / len(x))
        print(
            f"seed={seed} epoch={epoch + 1}/{EPOCHS} train_mse={epoch_losses[-1]:.6f}",
            flush=True,
        )
    model.eval()
    return model, epoch_losses


def _checkpoint_paths(seed: int) -> tuple[Path, Path]:
    checkpoint = CHECKPOINT_DIR / f"detection_gnn_A_CTOWN_seed{seed}.pt"
    metadata = CHECKPOINT_DIR / f"detection_gnn_A_CTOWN_seed{seed}.training.json"
    return checkpoint, metadata


def _load_or_train(
    seed: int,
    x: np.ndarray,
    y: np.ndarray,
    adjacency: torch.Tensor,
    sensors: list[str],
    dataset03_hash: str,
) -> tuple[SpatioTemporalGNN, list[float], Path, Path]:
    checkpoint, metadata_path = _checkpoint_paths(seed)
    if checkpoint.exists() or metadata_path.exists():
        if not checkpoint.is_file() or not metadata_path.is_file():
            raise FileExistsError(
                f"Incomplete reconstructed checkpoint pair for seed {seed}: "
                f"{checkpoint}, {metadata_path}"
            )
        metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        expected = {
            "seed": seed,
            "adjacency": "A_CTOWN",
            "epochs": EPOCHS,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "dataset03_sha256": dataset03_hash,
        }
        mismatches = {
            key: (metadata.get(key), value)
            for key, value in expected.items()
            if metadata.get(key) != value
        }
        if mismatches:
            raise ValueError(f"Checkpoint metadata mismatch for seed {seed}: {mismatches}")
        model = _new_model(len(sensors))
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            strict=True,
        )
        model.eval()
        return model, list(metadata["training_loss_by_epoch"]), checkpoint, metadata_path

    model, epoch_losses = _train(seed, x, y, adjacency, sensors)
    torch.save(model.state_dict(), checkpoint)
    metadata = {
        "seed": seed,
        "adjacency": "A_CTOWN",
        "epochs": EPOCHS,
        "batch_size": BATCH_SIZE,
        "learning_rate": LEARNING_RATE,
        "window_size": WINDOW,
        "forecast_horizon": HORIZON,
        "hidden_dim": 64,
        "dropout": 0.2,
        "dataset03_sha256": dataset03_hash,
        "training_loss_by_epoch": epoch_losses,
        "checkpoint_sha256": _sha256(checkpoint),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return model, epoch_losses, checkpoint, metadata_path


def _attack_rows(
    seed: int,
    aggregation: str,
    scores: np.ndarray,
    threshold: float,
    timestamps: pd.Series,
    attacks: pd.DataFrame,
) -> list[dict[str, Any]]:
    alarms = scores >= threshold
    records = []
    for attack in attacks.itertuples(index=False):
        start = pd.Timestamp(attack.start_time)
        end = pd.Timestamp(attack.end_time)
        inside = timestamps.between(start, end).to_numpy()
        alarm_indices = np.flatnonzero(inside & alarms)
        delay = (
            float((timestamps.iloc[alarm_indices[0]] - start).total_seconds() / 3600.0)
            if len(alarm_indices)
            else None
        )
        records.append({
            "seed": seed,
            "aggregation": aggregation,
            "attack_id": int(attack.attack_id),
            "attack_type": str(attack.attack_type),
            "target_component": str(attack.target_component),
            "detected": bool(len(alarm_indices)),
            "alarm_hours_in_attack": int(len(alarm_indices)),
            "delay_hours": delay,
        })
    return records


def _score_frame(
    frame: pd.DataFrame,
    sensors: list[str],
    preprocessor: DataPreprocessor,
    model: SpatioTemporalGNN,
    adjacency: torch.Tensor,
    variance: np.ndarray,
):
    cleaned = preprocessor.handle_missing_values(frame, sensors)
    features = preprocessor.transform_features(cleaned, sensors)
    windows, targets, _ = preprocessor.create_forecasting_windows(
        features, forecast_horizon=HORIZON
    )
    predictions = _predict(model, adjacency, windows)
    residuals = np.square(predictions - targets)[:, -1, :] / variance[-1]
    return _aggregate(residuals), residuals, windows, targets


def run() -> dict[str, Any]:
    if os.environ.get("XR_FINAL_EVAL") == "1":
        raise RuntimeError("A3 reconstruction must run before the final test-set unlock.")
    existing_outputs = [
        OUTPUT_DIR / name for name in (
            "aggregation_table.csv",
            "dataset04_attack_delays.csv",
            "synthetic_coverage.csv",
            "synthetic_per_scenario.csv",
            "per_sensor_residual_evidence.npz",
            "aggregation_summary.json",
        ) if (OUTPUT_DIR / name).exists()
    ]
    if existing_outputs:
        raise FileExistsError(f"Refusing to overwrite A3 outputs: {existing_outputs}")
    torch.set_num_threads(1)

    attacks = pd.read_csv(ROOT / "data" / "ground_truth_attacks.csv")
    d04_attacks = attacks[attacks["dataset"] == "Dataset04"].copy()
    d04_attacks["start_time"] = pd.to_datetime(d04_attacks["start_time"])
    d04_attacks["end_time"] = pd.to_datetime(d04_attacks["end_time"])
    if len(d04_attacks) != 7:
        raise ValueError(f"Expected 7 Dataset04 attacks, found {len(d04_attacks)}.")
    splits = build_splits(ROOT, attacks, harmonise=True)
    if set(splits.evaluation) != {"Dataset04"}:
        raise RuntimeError("A3 must only load Dataset04 before Phase F.")
    network = load_ctown_network(ROOT / "data" / "raw" / "CTOWN.INP")
    graph = build_network_graph(network)
    adjacency = build_adjacency_matrix_from_graph(graph, splits.sensors, max_hops=3)
    synthetic_truth = pd.read_csv(
        SYNTHETIC_ROOT / "synthetic_attack_ground_truth.csv"
    )
    synthetic_truth = synthetic_truth[
        synthetic_truth["simulation_success"].astype(str).str.lower() == "true"
    ].copy()
    if len(synthetic_truth) != 112:
        raise ValueError(
            f"Expected 112 successful synthetic scenarios, found {len(synthetic_truth)}."
        )
    scenario_paths = []
    for row in synthetic_truth.itertuples(index=False):
        path = ROOT / str(row.scenario_csv).replace("\\", os.sep)
        if "test_dataset" in str(path).lower():
            raise RuntimeError(f"Refusing to load held-out test data: {path}")
        if not path.is_file():
            raise FileNotFoundError(f"Synthetic scenario is missing: {path}")
        scenario_paths.append((row, path))

    loader = BATADALDatasetLoader()
    dataset04_windows, dataset04_targets, dataset04_timestamps = splits.evaluation["Dataset04"]
    dataset04_labels = splits.labels["Dataset04"]
    train_x, train_y = splits.train
    calibration_x, calibration_y = splits.calibration
    dataset03_hash = _sha256(ROOT / "data" / "raw" / "BATADAL_dataset03.csv")

    aggregation_rows = []
    attack_delay_rows = []
    scenario_rows = []
    evidence: dict[str, np.ndarray] = {}
    checkpoint_metadata = []

    CHECKPOINT_DIR.mkdir(parents=True, exist_ok=True)
    for seed in SEEDS:
        model, epoch_losses, checkpoint, training_metadata_path = _load_or_train(
            seed,
            train_x,
            train_y,
            adjacency,
            splits.sensors,
            dataset03_hash,
        )

        calibration_predictions = _predict(model, adjacency, calibration_x)
        calibration_errors = np.square(calibration_predictions - calibration_y)
        variance = calibrated_sensor_variance(
            calibration_errors, splits.sensors, splits.preprocessor.scaler
        )
        calibration_sensor_residuals = calibration_errors[:, -1, :] / variance[-1]
        calibration_scores = _aggregate(calibration_sensor_residuals)
        thresholds = {
            name: float(np.percentile(scores, THRESHOLD_PERCENTILE))
            for name, scores in calibration_scores.items()
        }

        dataset04_predictions = _predict(model, adjacency, dataset04_windows)
        dataset04_residuals = (
            np.square(dataset04_predictions - dataset04_targets)[:, -1, :] / variance[-1]
        )
        dataset04_scores = _aggregate(dataset04_residuals)
        evidence[f"seed_{seed}_dataset04_sensor_residuals"] = dataset04_residuals.astype(np.float32)
        for aggregation, scores in dataset04_scores.items():
            threshold = thresholds[aggregation]
            metrics = DetectionEvaluator(threshold=threshold).evaluate_predictions(
                dataset04_labels, scores
            )
            attack_records = _attack_rows(
                seed, aggregation, scores, threshold, dataset04_timestamps, d04_attacks
            )
            detected = sum(row["detected"] for row in attack_records)
            aggregation_rows.append({
                "seed": seed,
                "aggregation": aggregation,
                "threshold": threshold,
                "precision": metrics["precision"],
                "recall": metrics["recall"],
                "f1": metrics["f1_score"],
                "roc_auc": metrics["roc_auc"],
                "pr_auc": metrics["pr_auc"],
                "false_positive_rate": metrics["false_positive_rate"],
                "attacks_detected": detected,
                "attacks_total": len(attack_records),
            })
            attack_delay_rows.extend(attack_records)
            evidence[f"seed_{seed}_dataset04_score_{aggregation}"] = scores.astype(np.float32)

        for scenario_row, scenario_path in scenario_paths:
            scenario_frame, scenario_sensors, label_column = loader.load_csv(scenario_path)
            if scenario_sensors != splits.sensors:
                raise ValueError(f"Sensor order mismatch in {scenario_path.name}.")
            if label_column is None or label_column not in scenario_frame:
                raise ValueError(f"Scenario labels missing from {scenario_path.name}.")
            scenario_frame = splits.preprocessor.handle_missing_values(
                scenario_frame, splits.sensors
            )
            features = splits.preprocessor.transform_features(scenario_frame, splits.sensors)
            windows, targets, _ = splits.preprocessor.create_forecasting_windows(
                features, forecast_horizon=HORIZON
            )
            predictions = _predict(model, adjacency, windows)
            residuals = (
                np.square(predictions - targets)[:, -1, :] / variance[-1]
            )
            scores = _aggregate(residuals)
            aligned_labels = scenario_frame[label_column].to_numpy(dtype=float)[
                TARGET_OFFSET : TARGET_OFFSET + len(windows)
            ]
            if len(aligned_labels) != len(windows):
                raise RuntimeError(f"Scenario label alignment failed: {scenario_path.name}.")
            attack_labels = aligned_labels == 1
            scenario_times = scenario_frame["DATETIME"].iloc[
                TARGET_OFFSET : TARGET_OFFSET + len(windows)
            ].reset_index(drop=True)
            evidence[f"seed_{seed}_scenario_{scenario_row.scenario_id}_attack_labels"] = (
                attack_labels.astype(np.uint8)
            )
            evidence[f"seed_{seed}_scenario_{scenario_row.scenario_id}_timestamps_ns"] = (
                scenario_times.astype("int64").to_numpy()
            )
            for aggregation, values in scores.items():
                alarmed = values >= thresholds[aggregation]
                attack_alarm_indices = np.flatnonzero(attack_labels & alarmed)
                attack_target_indices = np.flatnonzero(attack_labels)
                first_attack_timestamp = (
                    scenario_times.iloc[attack_target_indices[0]]
                    if len(attack_target_indices)
                    else None
                )
                delay = (
                    float(
                        (
                            scenario_times.iloc[attack_alarm_indices[0]]
                            - first_attack_timestamp
                        ).total_seconds()
                        / 3600.0
                    )
                    if len(attack_alarm_indices)
                    else None
                )
                evidence[
                    f"seed_{seed}_scenario_{scenario_row.scenario_id}_score_{aggregation}"
                ] = values.astype(np.float32)
                scenario_rows.append({
                    "seed": seed,
                    "aggregation": aggregation,
                    "scenario_id": str(scenario_row.scenario_id),
                    "family_variant": str(scenario_row.family_variant),
                    "fault_family": str(scenario_row.fault_family),
                    "attack_type": str(scenario_row.attack_type),
                    "target_component": str(scenario_row.target_component),
                    "scenario_evaluable": bool(len(attack_target_indices)),
                    "detected": bool(len(attack_alarm_indices)),
                    "alarm_windows_in_attack": int(len(attack_alarm_indices)),
                    "delay_hours": delay,
                })
        calibration_path = CHECKPOINT_DIR / (
            f"detection_gnn_A_CTOWN_seed{seed}.calibration.json"
        )
        calibration_path.write_text(
            json.dumps({
                "seed": seed,
                "adjacency": "A_CTOWN",
                "checkpoint": checkpoint.name,
                "checkpoint_sha256": _sha256(checkpoint),
                "calibration_threshold": thresholds["mean"],
                "aggregation_thresholds": thresholds,
                "percentile": THRESHOLD_PERCENTILE,
                "physical_variance_floor": True,
            }, indent=2) + "\n",
            encoding="utf-8",
        )
        checkpoint_metadata.append({
            "seed": seed,
            "checkpoint": str(checkpoint.relative_to(ROOT)),
            "sha256": _sha256(checkpoint),
            "training_metadata": str(training_metadata_path.relative_to(ROOT)),
            "calibration_sidecar": str(calibration_path.relative_to(ROOT)),
            "first_epoch_train_mse": epoch_losses[0],
            "last_epoch_train_mse": epoch_losses[-1],
            "epochs": len(epoch_losses),
        })
        print(f"seed={seed} evaluation complete", flush=True)

    aggregation_table = pd.DataFrame(aggregation_rows)
    attack_delays = pd.DataFrame(attack_delay_rows)
    synthetic_per_scenario = pd.DataFrame(scenario_rows)
    synthetic_coverage = (
        synthetic_per_scenario.groupby(
            ["seed", "aggregation", "family_variant", "fault_family"],
            as_index=False,
        )
        .agg(
            scenarios=("scenario_id", "nunique"),
            evaluable_scenarios=("scenario_evaluable", "sum"),
            detected=("detected", "sum"),
            coverage_pct=("detected", lambda values: (
                100.0 * values.sum() / synthetic_per_scenario.loc[values.index, "scenario_evaluable"].sum()
                if synthetic_per_scenario.loc[values.index, "scenario_evaluable"].sum()
                else 0.0
            )),
            coverage_all_scenarios_pct=("detected", lambda values: 100.0 * values.mean()),
        )
    )
    aggregate_summary = {}
    for aggregation in AGGREGATIONS:
        rows = aggregation_table[aggregation_table["aggregation"] == aggregation]
        aggregate_summary[aggregation] = {
            "dataset04_f1_mean": float(rows["f1"].mean()),
            "dataset04_f1_sd": float(rows["f1"].std(ddof=1)),
            "dataset04_attacks_detected_by_seed": {
                str(int(row.seed)): int(row.attacks_detected)
                for row in rows.itertuples(index=False)
            },
            "synthetic_scenarios_detected_by_seed": {
                str(seed): int(
                    synthetic_per_scenario.loc[
                        (synthetic_per_scenario["seed"] == seed)
                        & (synthetic_per_scenario["aggregation"] == aggregation),
                        "detected",
                    ].sum()
                )
                for seed in SEEDS
            },
        }
    mean_summary = aggregate_summary["mean"]
    decision = {}
    for aggregation in ("max", "top3"):
        candidate = aggregate_summary[aggregation]
        decision[aggregation] = {
            "mean_f1_improvement": candidate["dataset04_f1_mean"]
            - mean_summary["dataset04_f1_mean"],
            "no_seed_detects_fewer_attacks": all(
                candidate["dataset04_attacks_detected_by_seed"][str(seed)]
                >= mean_summary["dataset04_attacks_detected_by_seed"][str(seed)]
                for seed in SEEDS
            ),
        }
        decision[aggregation]["criterion_met"] = (
            decision[aggregation]["mean_f1_improvement"] >= 0.03
            and decision[aggregation]["no_seed_detects_fewer_attacks"]
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    aggregation_table.to_csv(OUTPUT_DIR / "aggregation_table.csv", index=False)
    attack_delays.to_csv(OUTPUT_DIR / "dataset04_attack_delays.csv", index=False)
    synthetic_coverage.to_csv(OUTPUT_DIR / "synthetic_coverage.csv", index=False)
    synthetic_per_scenario.to_csv(OUTPUT_DIR / "synthetic_per_scenario.csv", index=False)
    np.savez_compressed(OUTPUT_DIR / "per_sensor_residual_evidence.npz", **evidence)
    report = {
        "status": "reconstructed_five_seed_a3",
        "protocol_deviation": "Checkpoints newly trained after user authorized creation of missing checkpoints; these are not the original checkpoints.",
        "test_set_loaded": False,
        "training_data": "data/raw/BATADAL_dataset03.csv",
        "validation_data": "data/raw/BATADAL_dataset04.csv",
        "synthetic_data": "results/method_e_generalization/scenarios/",
        "seeds": list(SEEDS),
        "epochs": EPOCHS,
        "threshold_percentile": THRESHOLD_PERCENTILE,
        "aggregations": aggregate_summary,
        "decision": decision,
        "criterion": "adopt only if mean Dataset04 F1 improves by >= 0.03 and no seed detects fewer attacks than mean",
        "data_hashes": {
            "dataset03_sha256": _sha256(ROOT / "data" / "raw" / "BATADAL_dataset03.csv"),
            "dataset04_sha256": _sha256(ROOT / "data" / "raw" / "BATADAL_dataset04.csv"),
        },
        "checkpoints": checkpoint_metadata,
    }
    (OUTPUT_DIR / "aggregation_summary.json").write_text(
        json.dumps(report, indent=2, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    return report


def main() -> None:
    print(json.dumps(run(), indent=2), flush=True)


if __name__ == "__main__":
    main()
