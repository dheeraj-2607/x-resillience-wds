"""Evaluate E1 exact residual shares and SHAP on Dataset04 attacks 1-7."""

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

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.detection.graph_model import (
    SpatioTemporalGNN,
    build_adjacency_matrix_from_graph,
)
from src.evaluation.data_prep import build_splits
from src.evaluation.detection_eval import calibrate
from src.explainability.evaluate_explanations import (
    RANDOM_MASKS,
    TOP_K,
    _evaluate_window,
    _predict_fn,
)
from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import build_network_graph

SEED = 42
N_PERMUTATIONS = 50
RANDOM_MASKS_PER_WINDOW = RANDOM_MASKS
LIME_SAMPLES = 512
CHECKPOINT_PATH = ROOT / "models" / "detection_gnn.pt"
ATTACKS_PATH = ROOT / "data" / "ground_truth_attacks.csv"
OUTPUT_DIR = ROOT / "results" / "phase2" / "E1"
PER_ATTACK_PATH = OUTPUT_DIR / "dataset04_per_attack.csv"
SHARES_PATH = OUTPUT_DIR / "dataset04_sensor_explanations.csv"
SENSOR_SUMMARY_PATH = OUTPUT_DIR / "dataset04_sensor_medians.csv"
SUMMARY_PATH = OUTPUT_DIR / "dataset04_summary.json"


def _load_model(sensor_count: int) -> SpatioTemporalGNN:
    model = SpatioTemporalGNN(
        in_features=sensor_count,
        window_size=12,
        hidden_dim=64,
        dropout=0.2,
        forecast_horizon=12,
    )
    model.load_state_dict(
        torch.load(CHECKPOINT_PATH, map_location="cpu", weights_only=True),
        strict=True,
    )
    model.eval()
    return model


def _median(values: list[float]) -> float:
    return float(np.median(np.asarray(values, dtype=float)))


def run() -> dict[str, Any]:
    if os.environ.get("XR_FINAL_EVAL") == "1":
        raise RuntimeError(
            "This Dataset04-only E1 diagnostic must run with XR_FINAL_EVAL unset."
        )
    if not CHECKPOINT_PATH.is_file():
        raise FileNotFoundError(f"Required checkpoint not found: {CHECKPOINT_PATH}")
    for path in (PER_ATTACK_PATH, SHARES_PATH, SENSOR_SUMMARY_PATH, SUMMARY_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing E1 result: {path}")

    attacks = pd.read_csv(ATTACKS_PATH)
    dataset04_attacks = attacks[attacks["dataset"] == "Dataset04"].copy()
    dataset04_attacks["start_time"] = pd.to_datetime(dataset04_attacks["start_time"])
    dataset04_attacks["end_time"] = pd.to_datetime(dataset04_attacks["end_time"])
    if len(dataset04_attacks) != 7:
        raise ValueError(f"Expected 7 Dataset04 attacks, found {len(dataset04_attacks)}.")

    splits = build_splits(ROOT, attacks, harmonise=True)
    if "Test Dataset" in splits.evaluation:
        raise RuntimeError("The locked test dataset must not be loaded by this diagnostic.")
    network = load_ctown_network(ROOT / "data" / "raw" / "CTOWN.INP")
    graph = build_network_graph(network)
    adjacency = build_adjacency_matrix_from_graph(graph, splits.sensors, max_hops=3)
    model = _load_model(len(splits.sensors))
    predict_fn = _predict_fn(model, adjacency)
    variance, threshold = calibrate(predict_fn, splits)
    windows, targets, timestamps = splits.evaluation["Dataset04"]
    normalized_residuals = (
        np.square(predict_fn(windows) - targets)[:, -1, :] / variance[-1]
    )
    window_scores = normalized_residuals.mean(axis=1)

    attack_rows = []
    share_rows = []
    for attack in dataset04_attacks.itertuples(index=False):
        in_attack = timestamps.between(attack.start_time, attack.end_time).to_numpy()
        candidate_indices = np.flatnonzero(in_attack)
        if not len(candidate_indices):
            raise ValueError(f"Attack {attack.attack_id} has no target-aligned window.")
        peak_index = int(candidate_indices[np.argmax(window_scores[candidate_indices])])
        scores = normalized_residuals[peak_index]
        total = float(scores.sum())
        shares = scores / total if total > 0 else np.zeros_like(scores)
        score_order = np.argsort(-scores, kind="stable")

        quality = _evaluate_window(
            predict_fn=predict_fn,
            calibration_windows=splits.calibration[0],
            attack_window=windows[peak_index],
            attack_target=targets[peak_index],
            variance=variance,
            sensors=splits.sensors,
            seed=SEED + int(attack.attack_id) * 1009,
            n_permutations=N_PERMUTATIONS,
            lime_samples=LIME_SAMPLES,
        )
        random5_mean_drop = float(np.mean(quality["random5_score_drops"]))
        attack_rows.append({
            "attack_id": int(attack.attack_id),
            "attack_type": str(attack.attack_type),
            "target": f"{attack.component_type} {attack.target_component}",
            "target_timestamp": str(timestamps.iloc[peak_index]),
            "normalized_residual_score": float(window_scores[peak_index]),
            "detected_at_calibration_threshold": bool(
                window_scores[peak_index] >= threshold
            ),
            "top1_exact_share_pct": float(100.0 * shares[score_order[0]]),
            "top1_exact_share_sensor": splits.sensors[int(score_order[0])],
            "top5_exact_share_pct": float(100.0 * shares[score_order[:TOP_K]].sum()),
            "top5_exact_share_sensors": [
                splits.sensors[int(index)] for index in score_order[:TOP_K]
            ],
            "top5_shap_sensors": quality["shap_top5"],
            "top5_shap_score_drop": float(quality["top5_shap_score_drop"]),
            "random5_mean_score_drop": random5_mean_drop,
            "shap_gain_over_random": float(
                quality["top5_shap_score_drop"] - random5_mean_drop
            ),
            "shap_lime_top5_jaccard": float(quality["shap_lime_jaccard"]),
        })

        for rank, index in enumerate(score_order, start=1):
            sensor = splits.sensors[int(index)]
            share_rows.append({
                "attack_id": int(attack.attack_id),
                "target_timestamp": str(timestamps.iloc[peak_index]),
                "sensor_rank_by_exact_share": rank,
                "sensor": sensor,
                "normalized_residual": float(scores[index]),
                "exact_score_share_pct": float(100.0 * shares[index]),
                "shap_value": float(quality["shap_values"][sensor]),
                "abs_shap_value": abs(float(quality["shap_values"][sensor])),
                "lime_value": float(quality["lime_values"][sensor]),
            })

    per_attack = pd.DataFrame(attack_rows)
    sensor_explanations = pd.DataFrame(share_rows)
    sensor_medians = (
        sensor_explanations.groupby("sensor", as_index=False)
        .agg(
            median_exact_score_share_pct=("exact_score_share_pct", "median"),
            median_abs_shap_value=("abs_shap_value", "median"),
            median_shap_value=("shap_value", "median"),
            attacks_reported=("attack_id", "nunique"),
        )
        .sort_values("median_exact_score_share_pct", ascending=False)
    )
    metric_columns = (
        "top1_exact_share_pct",
        "top5_exact_share_pct",
        "top5_shap_score_drop",
        "random5_mean_score_drop",
        "shap_gain_over_random",
        "shap_lime_top5_jaccard",
    )
    summary = {
        "status": "single_checkpoint_dataset04_diagnostic",
        "dataset": "Dataset04",
        "attack_count": len(per_attack),
        "test_set_loaded": False,
        "oracle_interval_conditioned": True,
        "detector_timed": False,
        "five_seed_result": False,
        "checkpoint_path": str(CHECKPOINT_PATH.relative_to(ROOT)),
        "checkpoint_sha256": hashlib.sha256(CHECKPOINT_PATH.read_bytes()).hexdigest(),
        "checkpoint_seed_metadata": None,
        "calibration_threshold_99_8": float(threshold),
        "n_permutations": N_PERMUTATIONS,
        "random_masks_per_window": RANDOM_MASKS_PER_WINDOW,
        "lime_samples": LIME_SAMPLES,
        "median_across_attacks": {
            column: _median(per_attack[column].astype(float).tolist())
            for column in metric_columns
        },
        "protocol_limitations": [
            "One archive-provided checkpoint was available; results are not a five-seed estimate.",
            "Attack intervals select the peak-residual window; this is not detector-timed evaluation.",
            "The checkpoint archive contained no seed or calibration sidecar metadata.",
        ],
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_attack.to_csv(PER_ATTACK_PATH, index=False)
    sensor_explanations.to_csv(SHARES_PATH, index=False)
    sensor_medians.to_csv(SENSOR_SUMMARY_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
