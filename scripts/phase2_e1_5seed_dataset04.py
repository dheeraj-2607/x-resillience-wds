"""Evaluate E1 exact residual shares and SHAP across the 5 reconstructed A3 seeds on Dataset04."""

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

SEEDS = (42, 123, 2024, 3407, 9999)
N_PERMUTATIONS = 50
LIME_SAMPLES = 512
ATTACKS_PATH = ROOT / "data" / "ground_truth_attacks.csv"
SEEDS_DIR = ROOT / "models" / "seeds"
OUTPUT_DIR = ROOT / "results" / "phase2" / "E1"
PER_SEED_ATTACK_PATH = OUTPUT_DIR / "dataset04_5seed_per_attack.csv"
PER_ATTACK_SUMMARY_PATH = OUTPUT_DIR / "dataset04_5seed_attack_summary.csv"
SUMMARY_PATH = OUTPUT_DIR / "dataset04_5seed_summary.json"


def _load_seed_model(seed: int, sensor_count: int) -> tuple[SpatioTemporalGNN, Path]:
    checkpoint = SEEDS_DIR / f"detection_gnn_A_CTOWN_seed{seed}.pt"
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Reconstructed checkpoint not found: {checkpoint}")
    model = SpatioTemporalGNN(
        in_features=sensor_count,
        window_size=12,
        hidden_dim=64,
        dropout=0.2,
        forecast_horizon=12,
    )
    model.load_state_dict(
        torch.load(checkpoint, map_location="cpu", weights_only=True),
        strict=True,
    )
    model.eval()
    return model, checkpoint


def run() -> dict[str, Any]:
    if os.environ.get("XR_FINAL_EVAL") == "1":
        raise RuntimeError(
            "This Dataset04-only E1 evaluation must run with XR_FINAL_EVAL unset."
        )
    for path in (PER_SEED_ATTACK_PATH, PER_ATTACK_SUMMARY_PATH, SUMMARY_PATH):
        if path.exists():
            raise FileExistsError(f"Refusing to overwrite existing E1 5-seed output: {path}")

    torch.set_num_threads(1)
    attacks = pd.read_csv(ATTACKS_PATH)
    dataset04_attacks = attacks[attacks["dataset"] == "Dataset04"].copy()
    dataset04_attacks["start_time"] = pd.to_datetime(dataset04_attacks["start_time"])
    dataset04_attacks["end_time"] = pd.to_datetime(dataset04_attacks["end_time"])
    if len(dataset04_attacks) != 7:
        raise ValueError(f"Expected 7 Dataset04 attacks, found {len(dataset04_attacks)}.")

    splits = build_splits(ROOT, attacks, harmonise=True)
    if "Test Dataset" in splits.evaluation:
        raise RuntimeError("The locked test dataset must not be loaded.")

    network = load_ctown_network(ROOT / "data" / "raw" / "CTOWN.INP")
    graph = build_network_graph(network)
    adjacency = build_adjacency_matrix_from_graph(graph, splits.sensors, max_hops=3)
    windows, targets, timestamps = splits.evaluation["Dataset04"]

    rows: list[dict[str, Any]] = []
    checkpoint_hashes: dict[str, str] = {}
    for seed in SEEDS:
        model, checkpoint = _load_seed_model(seed, len(splits.sensors))
        checkpoint_hashes[str(seed)] = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        predict_fn = _predict_fn(model, adjacency)
        variance, threshold = calibrate(predict_fn, splits)
        normalized_residuals = (
            np.square(predict_fn(windows) - targets)[:, -1, :] / variance[-1]
        )
        window_scores = normalized_residuals.mean(axis=1)

        for attack in dataset04_attacks.itertuples(index=False):
            in_attack = timestamps.between(attack.start_time, attack.end_time).to_numpy()
            candidate_indices = np.flatnonzero(in_attack)
            peak_index = int(candidate_indices[np.argmax(window_scores[candidate_indices])])
            scores = normalized_residuals[peak_index]
            total = float(scores.sum())
            shares = scores / total if total > 0 else np.zeros_like(scores)
            order = np.argsort(-scores, kind="stable")

            quality = _evaluate_window(
                predict_fn=predict_fn,
                calibration_windows=splits.calibration[0],
                attack_window=windows[peak_index],
                attack_target=targets[peak_index],
                variance=variance,
                sensors=splits.sensors,
                seed=seed + int(attack.attack_id) * 1009,
                n_permutations=N_PERMUTATIONS,
                lime_samples=LIME_SAMPLES,
            )
            random5_mean = float(np.mean(quality["random5_score_drops"]))
            rows.append({
                "seed": seed,
                "attack_id": int(attack.attack_id),
                "target": f"{attack.component_type} {attack.target_component}",
                "target_timestamp": str(timestamps.iloc[peak_index]),
                "normalized_residual_score": float(window_scores[peak_index]),
                "detected_at_calibration_threshold": bool(
                    window_scores[peak_index] >= threshold
                ),
                "top1_exact_share_pct": float(100.0 * shares[order[0]]),
                "top1_exact_share_sensor": splits.sensors[int(order[0])],
                "top5_exact_share_pct": float(100.0 * shares[order[:TOP_K]].sum()),
                "top5_shap_score_drop": float(quality["top5_shap_score_drop"]),
                "random5_mean_score_drop": random5_mean,
                "shap_gain_over_random": float(
                    quality["top5_shap_score_drop"] - random5_mean
                ),
                "shap_lime_top5_jaccard": float(quality["shap_lime_jaccard"]),
            })
        print(f"E1 5-seed: finished seed={seed}", flush=True)

    per_seed_attack = pd.DataFrame(rows)
    metrics = (
        "top1_exact_share_pct",
        "top5_exact_share_pct",
        "top5_shap_score_drop",
        "random5_mean_score_drop",
        "shap_gain_over_random",
        "shap_lime_top5_jaccard",
    )
    attack_summary_rows = []
    for attack_id, group in per_seed_attack.groupby("attack_id"):
        entry: dict[str, Any] = {
            "attack_id": int(attack_id),
            "target": str(group["target"].iloc[0]),
            "seeds_evaluated": int(len(group)),
        }
        for col in metrics:
            entry[f"{col}_mean"] = float(group[col].mean())
            entry[f"{col}_std"] = float(group[col].std(ddof=1))
            entry[f"{col}_median"] = float(group[col].median())
        attack_summary_rows.append(entry)
    attack_summary = pd.DataFrame(attack_summary_rows).sort_values("attack_id")

    overall: dict[str, dict[str, float]] = {}
    for col in metrics:
        overall[col] = {
            "median_across_all_runs": float(per_seed_attack[col].median()),
            "mean_across_all_runs": float(per_seed_attack[col].mean()),
            "std_across_all_runs": float(per_seed_attack[col].std(ddof=1)),
            "median_of_attack_medians": float(attack_summary[f"{col}_median"].median()),
        }

    summary = {
        "status": "reconstructed_five_seed_dataset04_e1",
        "protocol_deviation": (
            "Uses the five newly reconstructed Dataset03-only A3 checkpoints; "
            "not a reproduction of unavailable original checkpoints."
        ),
        "dataset": "Dataset04",
        "seeds": list(SEEDS),
        "checkpoint_sha256": checkpoint_hashes,
        "test_set_loaded": False,
        "oracle_interval_conditioned": True,
        "detector_timed": False,
        "n_permutations": N_PERMUTATIONS,
        "random_masks_per_window": RANDOM_MASKS,
        "lime_samples": LIME_SAMPLES,
        "overall": overall,
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    per_seed_attack.to_csv(PER_SEED_ATTACK_PATH, index=False)
    attack_summary.to_csv(PER_ATTACK_SUMMARY_PATH, index=False)
    SUMMARY_PATH.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
