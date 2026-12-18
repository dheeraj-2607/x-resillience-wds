"""Train the H=12 SpatioTemporalGNN with C-Town and identity adjacency over 5 seeds,
score Dataset04 using attack intervals and test windows using ATTACK_FLAG when supplied,
falling back to the repository's test attack intervals when it is absent,
and save one checkpoint per seed for the fair localization benchmark.

Usage (from the repository root):
    python scratch/run_detection_multiseed.py                  # precision-harmonised (recommended)
    python scratch/run_detection_multiseed.py --no-harmonise   # reproduce the old data handling
    python scratch/run_detection_multiseed.py --training-data data/sim-dataset03/sim-dataset03.csv --output-dir results/method_e_generalization/detector --adjacencies A_CTOWN
Outputs:
    models/seeds/detection_gnn_<adjacency>_seed<seed>.pt
    results/multiseed_detection_report.json
    results/multiseed_detection_table.csv
Runtime: about 1-2 minutes per model on a laptop CPU (10 models).

Custom training data still uses the chronological 80/20 normal training/calibration
split; simulator-trained checkpoints are written beneath the specified output directory.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.graph_model import SpatioTemporalGNN, build_adjacency_matrix_from_graph
from src.detection.dataset_loader import BATADALDatasetLoader
from src.evaluation.data_prep import build_splits
from src.evaluation.detection_eval import calibrate, evaluate_detection, summarise_seeds
from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import build_network_graph

SEEDS = (42, 123, 2024, 3407, 9999)
EPOCHS, BATCH_SIZE, LR = 50, 64, 1e-3


def set_seed(seed: int) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def train(
    seed: int,
    adjacency: torch.Tensor,
    x: np.ndarray,
    y: np.ndarray,
    n_sensors: int,
) -> tuple[SpatioTemporalGNN, list[float]]:
    set_seed(seed)
    model = SpatioTemporalGNN(in_features=n_sensors, window_size=12, hidden_dim=64, dropout=0.2, forecast_horizon=12)
    loader = DataLoader(TensorDataset(torch.from_numpy(x), torch.from_numpy(y)), batch_size=BATCH_SIZE, shuffle=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()
    epoch_losses = []
    for _ in range(EPOCHS):
        model.train()
        batch_losses = []
        for batch_x, batch_y in loader:
            optimizer.zero_grad()
            loss = criterion(model(batch_x, adj_matrix=adjacency), batch_y)
            loss.backward()
            optimizer.step()
            batch_losses.append(float(loss.detach()))
        epoch_losses.append(float(np.mean(batch_losses)))
    model.eval()
    return model, epoch_losses


def make_predict_fn(model: SpatioTemporalGNN, adjacency: torch.Tensor):
    def predict(windows: np.ndarray) -> np.ndarray:
        out = []
        with torch.no_grad():
            for i in range(0, len(windows), 2048):
                out.append(model(torch.from_numpy(np.ascontiguousarray(windows[i:i + 2048], dtype=np.float32)),
                                 adj_matrix=adjacency).numpy())
        return np.concatenate(out)
    return predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-harmonise", action="store_true")
    parser.add_argument("--seeds", default=",".join(map(str, SEEDS)))
    parser.add_argument("--training-data", type=Path, default=None,
                        help="Optional simulator-generated normal dataset03 CSV.")
    parser.add_argument("--output-dir", type=Path, default=ROOT_DIR / "results",
                        help="Directory for model checkpoints and reports.")
    parser.add_argument("--checkpoint-dir", type=Path, default=None,
                        help="Optional checkpoint directory; custom training data defaults beneath output-dir.")
    parser.add_argument("--adjacencies", default="A_CTOWN,Identity",
                        help="Comma-separated adjacency variants to train.")
    args = parser.parse_args()
    seeds = [int(s) for s in args.seeds.split(",")]

    attacks = pd.read_csv(ROOT_DIR / "data" / "ground_truth_attacks.csv")
    splits = build_splits(
        ROOT_DIR,
        attacks,
        harmonise=not args.no_harmonise,
        dataset03_path=args.training_data,
    )
    training_path = (
        args.training_data
        if args.training_data is not None
        else ROOT_DIR / "data" / "raw" / "BATADAL_dataset03.csv"
    )
    training_frame, _, training_label = BATADALDatasetLoader().load_csv(training_path)
    if training_label and training_frame[training_label].dropna().eq(1).any():
        raise ValueError("Normal-only detector training data contains positive attack labels.")
    graph = build_network_graph(load_ctown_network(ROOT_DIR / "data" / "raw" / "CTOWN.INP"))
    a_ctown = build_adjacency_matrix_from_graph(graph, splits.sensors, max_hops=3)
    all_adjacencies = {
        "A_CTOWN": a_ctown,
        "Identity": torch.eye(len(splits.sensors), dtype=a_ctown.dtype),
    }
    requested_adjacencies = [name.strip() for name in args.adjacencies.split(",") if name.strip()]
    if not requested_adjacencies or any(name not in all_adjacencies for name in requested_adjacencies):
        parser.error("--adjacencies must contain A_CTOWN and/or Identity.")
    adjacencies = {name: all_adjacencies[name] for name in requested_adjacencies}

    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT_DIR / args.output_dir
    if args.checkpoint_dir is not None:
        checkpoint_dir = (
            args.checkpoint_dir
            if args.checkpoint_dir.is_absolute()
            else ROOT_DIR / args.checkpoint_dir
        )
    elif args.training_data is None:
        checkpoint_dir = ROOT_DIR / "models" / "seeds"
    else:
        checkpoint_dir = output_dir / "models" / "seeds"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    runs = []
    for seed in seeds:
        for name, adjacency in adjacencies.items():
            model, epoch_losses = train(seed, adjacency, *splits.train, n_sensors=len(splits.sensors))
            checkpoint_path = checkpoint_dir / f"detection_gnn_{name}_seed{seed}.pt"
            torch.save(model.state_dict(), checkpoint_path)
            report = evaluate_detection(make_predict_fn(model, adjacency), splits, attacks)
            variance, threshold = calibrate(make_predict_fn(model, adjacency), splits)
            calibration_path = checkpoint_path.with_suffix(".calibration.json")
            calibration_path.write_text(
                json.dumps(
                    {
                        "checkpoint": checkpoint_path.name,
                        "seed": seed,
                        "adjacency": name,
                        "calibration_threshold": threshold,
                        "calibration_variance_min": float(np.min(variance)),
                        "calibration_variance_max": float(np.max(variance)),
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
            report.pop("variance")
            runs.append({
                "seed": seed,
                "adjacency": name,
                "checkpoint": str(checkpoint_path),
                "calibration_file": str(calibration_path),
                "training_loss_first_epoch": epoch_losses[0],
                "training_loss_last_epoch": epoch_losses[-1],
                "training_loss_by_epoch": epoch_losses,
                "calibration_threshold": threshold,
                "calibration_variance_min": float(np.min(variance)),
                "calibration_variance_max": float(np.max(variance)),
                "report": report,
            })
            d04, test = report["Dataset04"]["metrics"], report["Test Dataset"]["metrics"]
            print(f"seed {seed} {name:8s} | D04 F1 {d04['f1_score']:.3f} AUC {d04['roc_auc']:.3f} "
                  f"| TEST F1 {test['f1_score']:.3f} AUC {test['roc_auc']:.3f}", flush=True)

    table = summarise_seeds(runs)
    print(table.to_string(index=False))
    output_dir.mkdir(parents=True, exist_ok=True)
    table.to_csv(output_dir / "multiseed_detection_table.csv", index=False)
    (output_dir / "multiseed_detection_report.json").write_text(
        json.dumps({
            "harmonised_precision": not args.no_harmonise,
            "training_data": str(args.training_data) if args.training_data else "data/raw/BATADAL_dataset03.csv",
            "training_data_sha256": _sha256_file(training_path),
            "training_rows": int(len(training_frame)),
            "train_windows": int(len(splits.train[0])),
            "calibration_windows": int(len(splits.calibration[0])),
            "sensors": splits.sensors,
            "seeds": seeds,
            "adjacencies": requested_adjacencies,
            "threshold_stability": {
                name: {
                    "mean": float(np.mean(values)),
                    "std": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0,
                    "min": float(np.min(values)),
                    "max": float(np.max(values)),
                }
                for name in requested_adjacencies
                for values in [[
                    run["calibration_threshold"]
                    for run in runs
                    if run["adjacency"] == name
                ]]
            },
            "runs": runs,
        },
                   indent=2, default=float) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
