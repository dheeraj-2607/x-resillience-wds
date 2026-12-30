"""Re-test fair-localization graph methods once at PageRank alpha=0.85."""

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
sys.path.insert(0, str(ROOT / "scratch"))

import scripts.phase2_a3_reconstruct as a3
from run_method_e_generalization import _read_scenario_frames
from src.detection.graph_model import (
    build_adjacency_matrix_from_graph,
    resolve_sensor_locations,
)
from src.evaluation.data_prep import build_splits
from src.evaluation.detection_eval import calibrate
from src.evaluation.fair_localization import paired_attack_bootstrap, evaluate_model
from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import (
    build_directed_hydraulic_graph,
    build_network_graph,
)
from src.network.zoning import assign_zones
from src.root_cause.sensitivity_signatures import load_sensitivity_signatures

SEEDS = (42, 123, 2024, 3407, 9999)
PAGERANK_ALPHA = 0.85
SHAP_PERMUTATIONS = 50
BOOTSTRAP_RESAMPLES = 10_000
BOOTSTRAP_SEED = 20261203
OUTPUT_DIR = ROOT / "results" / "phase2" / "C3"
DATA_DIR = ROOT / "results" / "method_e_generalization"


def _fraction_rankings_differ(
    records: list[dict[str, Any]],
    method: str,
    timing: str,
) -> dict[str, Any]:
    baseline = "B_shap_direct_no_graph_top3_list"
    candidate = f"{method}_top3_list"
    rows = [record for record in records if record["timing"] == timing]
    changed = [
        row for row in rows
        if row.get(candidate) is not None
        and row.get(baseline) is not None
        and row[candidate] != row[baseline]
    ]
    return {
        "different_runs": len(changed),
        "total_runs": len(rows),
        "runs_with_both_rankings": sum(
            row.get(candidate) is not None and row.get(baseline) is not None
            for row in rows
        ),
        "fraction_different": len(changed) / len(rows) if rows else 0.0,
    }


def run() -> dict[str, Any]:
    if os.environ.get("XR_FINAL_EVAL") == "1":
        raise RuntimeError("C3 must run before the final test-set unlock.")
    output_names = (
        "localization_records.json",
        "c3_comparisons.csv",
        "c3_report.json",
    )
    existing = [OUTPUT_DIR / name for name in output_names if (OUTPUT_DIR / name).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite C3 outputs: {existing}")

    attacks = pd.read_csv(ROOT / "data" / "ground_truth_attacks.csv")
    d04_attacks = attacks[attacks.dataset == "Dataset04"].copy()
    d04_attacks["start_time"] = pd.to_datetime(d04_attacks.start_time)
    d04_attacks["end_time"] = pd.to_datetime(d04_attacks.end_time)
    splits = build_splits(ROOT, attacks, harmonise=True)
    if set(splits.evaluation) != {"Dataset04"}:
        raise RuntimeError("C3 must only load Dataset04 before Phase F.")

    signatures = load_sensitivity_signatures(
        ROOT / "results" / "sensitivity_signatures.npz"
    )
    if signatures["sensors"] != splits.sensors:
        raise ValueError("Hydraulic signature sensors do not match Dataset03/04.")
    ground_truth = pd.read_csv(DATA_DIR / "synthetic_attack_ground_truth.csv")
    successful = ground_truth[
        ground_truth.simulation_success.astype(str).str.lower() == "true"
    ].copy()
    if len(successful) != 112:
        raise ValueError(f"Expected 112 successful synthetic scenarios, found {len(successful)}.")
    scenarios, scenario_attacks = _read_scenario_frames(
        successful,
        splits.sensors,
        splits.preprocessor,
        DATA_DIR / "scenarios",
    )
    scenario_metadata = {
        str(row.scenario_id): row._asdict()
        for row in successful.itertuples(index=False)
    }
    for row in scenario_attacks.itertuples(index=False):
        metadata = scenario_metadata[str(row.dataset)]
        metadata["scenario_id"] = str(row.dataset)

    datasets = {"Dataset04": splits.evaluation["Dataset04"], **scenarios}
    all_attacks = pd.concat([d04_attacks, scenario_attacks], ignore_index=True)
    network = load_ctown_network(ROOT / "data" / "raw" / "CTOWN.INP")
    undirected = build_network_graph(network)
    directed = build_directed_hydraulic_graph(network)
    adjacency = build_adjacency_matrix_from_graph(undirected, splits.sensors, max_hops=3)
    sensor_nodes = {
        sensor: set(nodes)
        for sensor, nodes in resolve_sensor_locations(undirected, splits.sensors).items()
    }
    zones = assign_zones(undirected, method="dma")

    torch.set_num_threads(1)
    records: list[dict[str, Any]] = []
    for seed in SEEDS:
        checkpoint = ROOT / "models" / "seeds" / f"detection_gnn_A_CTOWN_seed{seed}.pt"
        model = a3._new_model(len(splits.sensors))
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            strict=True,
        )
        model.eval()
        predict = lambda windows, model=model: a3._predict(model, adjacency, windows)
        variance, threshold = calibrate(predict, splits)
        calibration_path = ROOT / "models" / "seeds" / (
            f"detection_gnn_A_CTOWN_seed{seed}.calibration.json"
        )
        saved_threshold = float(json.loads(calibration_path.read_text(encoding="utf-8"))[
            "aggregation_thresholds"
        ]["mean"])
        if not np.isclose(threshold, saved_threshold, rtol=2e-5, atol=1e-6):
            raise ValueError(f"C3 calibration does not match A3 mean threshold for seed {seed}.")
        seed_records = evaluate_model(
            predict_fn=predict,
            variance=variance,
            threshold=threshold,
            calibration_windows=splits.calibration[0],
            datasets=datasets,
            attacks=all_attacks,
            sensors=splits.sensors,
            directed_graph=directed,
            sensor_nodes=sensor_nodes,
            dma_zones=zones,
            hydraulic_signatures=signatures,
            seed=seed,
            n_permutations=SHAP_PERMUTATIONS,
            evidence_windows=3,
            pagerank_alpha=PAGERANK_ALPHA,
            include_graph_methods=True,
        )
        for record in seed_records:
            if record["dataset"] in scenario_metadata:
                record["scenario_id"] = str(record["dataset"])
                record["family_variant"] = str(
                    scenario_metadata[record["dataset"]]["family_variant"]
                )
        records.extend(seed_records)
        print(f"seed={seed} C3 alpha={PAGERANK_ALPHA} complete", flush=True)

    comparisons: dict[str, Any] = {}
    criteria: dict[str, Any] = {}
    rows = []
    for data_group in ("Dataset04", "Synthetic all", "Synthetic unseen"):
        if data_group == "Dataset04":
            selected = [row for row in records if row["dataset"] == "Dataset04"]
        elif data_group == "Synthetic unseen":
            selected = [
                row for row in records
                if row.get("family_variant") == "unseen"
            ]
        else:
            selected = [row for row in records if row["dataset"] != "Dataset04"]
        comparisons[data_group] = {}
        criteria[data_group] = {}
        for timing in ("oracle", "detector"):
            comparisons[data_group][timing] = {}
            criteria[data_group][timing] = {}
            for method in (
                "C_ppr_only_graph",
                "D_proposed_ppr_plus_shap",
            ):
                result = paired_attack_bootstrap(
                    selected,
                    method,
                    "B_shap_direct_no_graph",
                    metric="top3",
                    timing=timing,
                    n_resamples=BOOTSTRAP_RESAMPLES,
                    seed=BOOTSTRAP_SEED,
                )
                difference = _fraction_rankings_differ(selected, method, timing)
                comparisons[data_group][timing][method] = {
                    **result,
                    "ranking_difference": difference,
                }
                criteria[data_group][timing][method] = bool(
                    difference["fraction_different"] >= 0.30
                    and result["ci95_lower_pct"] > 0.0
                )
                rows.append({
                    "dataset_group": data_group,
                    "timing": timing,
                    "method": method,
                    "fraction_different": difference["fraction_different"],
                    "different_runs": difference["different_runs"],
                    "total_runs": difference["total_runs"],
                    "runs_with_both_rankings": difference["runs_with_both_rankings"],
                    "top3_difference_pct": result["point_difference_pct"],
                    "ci95_lower_pct": result["ci95_lower_pct"],
                    "ci95_upper_pct": result["ci95_upper_pct"],
                    "n_attacks": result["n_attacks"],
                    "n_paired_runs": result["n_paired_runs"],
                    "criterion_met": criteria[data_group][timing][method],
                })

    overall_success = any(
        all(
            criteria[data_group]["detector"][method]
            for data_group in ("Dataset04", "Synthetic unseen")
        )
        for method in ("C_ppr_only_graph", "D_proposed_ppr_plus_shap")
    )
    report = {
        "status": "completed",
        "protocol_deviation": "Uses the newly reconstructed Dataset03-trained A3 checkpoints after user authorization; not a re-test of the unavailable original checkpoints.",
        "test_set_loaded": False,
        "pagerank_alpha": PAGERANK_ALPHA,
        "alpha_values_tested": [PAGERANK_ALPHA],
        "seeds": list(SEEDS),
        "shap_permutations": SHAP_PERMUTATIONS,
        "datasets": {
            "Dataset04_attacks": int(len(d04_attacks)),
            "synthetic_successful": int(len(successful)),
            "synthetic_unseen": int(
                (successful.family_variant == "unseen").sum()
            ),
        },
        "bootstrap_resamples": BOOTSTRAP_RESAMPLES,
        "bootstrap_seed": BOOTSTRAP_SEED,
        "comparisons": comparisons,
        "criterion_by_dataset_timing_method": criteria,
        "overall_success_criterion_met": bool(overall_success),
        "overall_criterion_interpretation": (
            "At least one of C or D must differ from B in >=30% of runs and have a "
            "positive paired Top-3 CI on both Dataset04 and synthetic unseen in detector "
            "timing. Oracle results are reported but do not determine the keep/remove decision."
        ),
    }
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUTPUT_DIR / "localization_records.json").write_text(
        json.dumps(records, indent=1, default=str) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(rows).to_csv(OUTPUT_DIR / "c3_comparisons.csv", index=False)
    (OUTPUT_DIR / "c3_report.json").write_text(
        json.dumps(report, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
