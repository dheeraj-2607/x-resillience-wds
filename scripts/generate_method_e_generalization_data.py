"""Generate the frozen-signature Method E generalization datasets."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import wntr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.evaluation.method_e_generalization import (  # noqa: E402
    generate_normal_year,
    generate_scenarios,
    sha256_file,
    verify_frozen_signatures,
)
from src.root_cause.sensitivity_signatures import load_sensitivity_signatures  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--config",
        type=Path,
        default=ROOT / "configs" / "method_e_generalization.json",
    )
    parser.add_argument(
        "--signatures",
        type=Path,
        default=ROOT / "results" / "sensitivity_signatures.npz",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "results" / "method_e_generalization",
    )
    parser.add_argument(
        "--normal-dataset",
        type=Path,
        default=ROOT / "data" / "sim-dataset03" / "sim-dataset03.csv",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Overwrite only the named generated experiment artifacts.",
    )
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    signature_path = args.signatures if args.signatures.is_absolute() else ROOT / args.signatures
    actual_signature_hash = verify_frozen_signatures(
        signature_path,
        config["signature_freeze"]["sha256"],
    )
    signatures = load_sensitivity_signatures(signature_path)
    if signatures["signatures"].shape != tuple(config["signature_freeze"]["shape"]):
        raise ValueError("Frozen signature shape differs from the preregistered shape.")

    inp_path = ROOT / "data" / "raw" / "CTOWN.INP"
    output_dir = args.output_dir if args.output_dir.is_absolute() else ROOT / args.output_dir
    normal_dataset = (
        args.normal_dataset
        if args.normal_dataset.is_absolute()
        else ROOT / args.normal_dataset
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "scenario_generation_config.json").write_text(
        json.dumps(config, indent=2) + "\n",
        encoding="utf-8",
    )
    with np.load(signature_path, allow_pickle=False) as archive:
        manifest = {
            "path": str(signature_path.relative_to(ROOT)),
            "sha256": actual_signature_hash,
            "shape": list(archive["signatures"].shape),
            "asset_labels": archive["asset_labels"].astype(str).tolist(),
            "sensors": archive["sensors"].astype(str).tolist(),
            "sigma_calib": archive["sigma_calib"].astype(float).tolist(),
            "start_offsets_hours": archive["start_offsets_hours"].astype(int).tolist(),
            "simulation_horizon_hours": int(archive["simulation_horizon_hours"]),
            "aggregation": str(archive["aggregation"]),
            "fault_metadata": json.loads(str(archive["fault_metadata_json"])),
            "ctown_sha256": sha256_file(inp_path),
        }
    (output_dir / "frozen_signature_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    normal_metadata = generate_normal_year(
        inp_path,
        signatures["sensors"],
        normal_dataset,
        normal_dataset.with_name("metadata.json"),
        demand_seed=int(config["demand_noise_seed"]),
        force=args.force,
    )
    _, scenario_report = generate_scenarios(
        inp_path,
        signatures["sensors"],
        output_dir,
        seed=int(config["scenario_seed"]),
        demand_seed=int(config["demand_noise_seed"]),
        force=args.force,
        minimum_unseen_scenarios=int(config["unseen_scenario_minimum"]),
    )
    scenario_report["frozen_signature_sha256"] = actual_signature_hash
    scenario_report["normal_dataset"] = normal_metadata
    (output_dir / "scenario_simulation_summary.json").write_text(
        json.dumps(scenario_report, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    print(json.dumps({
        "normal_dataset": str(normal_dataset),
        "normal_rows": normal_metadata["rows"],
        "normal_dataset_sha256": normal_metadata["dataset_sha256"],
        "scenario_count": scenario_report["scenario_count"],
        "successful_scenarios": scenario_report["successful_scenarios"],
        "successful_unseen_scenarios": scenario_report["successful_unseen_scenarios"],
        "failed_scenarios": scenario_report["failed_scenarios"],
        "frozen_signature_sha256": actual_signature_hash,
        "wntr_version": wntr.__version__,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
