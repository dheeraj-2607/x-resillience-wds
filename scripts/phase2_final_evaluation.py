"""Run the one-time Phase II held-out evaluation and write isolated F1 artifacts."""

from __future__ import annotations

import json
import os
import random
import subprocess
import sys
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import scripts.phase2_a3_reconstruct as a3
import scripts.phase2_b4_fusion as b4
import scripts.phase2_c1_localization as c1
import scripts.phase2_c2_results as c2
from scripts.phase2_a2_results import _table_rows, transform_report
from src.detection.dataset_loader import BATADALDatasetLoader
from src.detection.frozen_check import (
    fit_sensor_thresholds,
    load_hourly_dataset,
)
from src.detection.graph_model import build_adjacency_matrix_from_graph
from src.detection.preprocessing import DataPreprocessor
from src.detection.rule_check import (
    assert_test_unlocked,
    parse_control_rules,
)
from src.detection.scoring import calibrated_sensor_variance
from src.detection.tank_balance import (
    fit_tank_balance,
    load_dataset as load_balance_dataset,
)
from src.evaluation.data_prep import build_splits
from src.detection.evaluate import DetectionEvaluator
from src.evaluation.fair_localization import (
    evaluate_physics_method,
)
from src.evaluation.labels import sensor_component
from src.evaluation.shapley import masked_window_value_fn, permutation_shapley
from src.impact import cpis
from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import build_network_graph
from src.network.zoning import assign_zones
from src.recovery import optimizer as recovery
from src.root_cause.sensitivity_signatures import load_sensitivity_signatures

SEEDS = (42, 123, 2024, 3407, 9999)
SHAP_PERMUTATIONS = 50
SHAP_SEED = 20261229
RANDOM_BASELINE_SEED = 20261229
TARGET_OFFSET = 23
RAW_DIR = ROOT / "data" / "raw"
ATTACKS_PATH = ROOT / "data" / "ground_truth_attacks.csv"
TEST_PATH = RAW_DIR / "BATADAL_test_dataset.csv"
CTOWN_PATH = RAW_DIR / "CTOWN.INP"
SIGNATURE_PATH = ROOT / "results" / "sensitivity_signatures.npz"
OUTPUT_DIR = ROOT / "results" / "phase2" / "F1"
FINAL_REPORT_PATH = ROOT / "results" / "PHASE2_RESULTS.md"


def _required_inputs() -> list[Path]:
    paths = [
        RAW_DIR / "BATADAL_dataset03.csv",
        RAW_DIR / "BATADAL_dataset04.csv",
        TEST_PATH,
        ATTACKS_PATH,
        CTOWN_PATH,
        SIGNATURE_PATH,
        ROOT / "results" / "phase2" / "A3" / "per_sensor_residual_evidence.npz",
        ROOT / "results" / "phase2" / "C1" / "method_f_report.json",
        ROOT / "results" / "phase2" / "C2" / "summary.json",
        ROOT / "configs" / "config.yaml",
    ]
    for seed in SEEDS:
        stem = f"detection_gnn_A_CTOWN_seed{seed}"
        paths.extend([
            ROOT / "models" / "seeds" / f"{stem}.pt",
            ROOT / "models" / "seeds" / f"{stem}.training.json",
            ROOT / "models" / "seeds" / f"{stem}.calibration.json",
        ])
    return paths


def output_preflight() -> None:
    """Require an explicit unlock, complete inputs, and a clean final-output target."""
    if os.environ.get("XR_FINAL_EVAL") != "1":
        raise RuntimeError(
            "Phase F is locked. Set XR_FINAL_EVAL=1 only for the authorized final run."
        )
    missing = [str(path) for path in _required_inputs() if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Phase F inputs are missing: {missing}")
    existing = [
        str(path)
        for path in (OUTPUT_DIR, FINAL_REPORT_PATH)
        if path.exists()
    ]
    if existing:
        raise FileExistsError(
            f"Refusing to overwrite existing Phase F artifacts: {existing}"
        )
    assert_test_unlocked(TEST_PATH)


def _attack_times(attacks: pd.DataFrame) -> pd.DataFrame:
    result = attacks.copy()
    result["start_time"] = pd.to_datetime(result["start_time"])
    result["end_time"] = pd.to_datetime(result["end_time"])
    return result


def _attack_delays(
    timestamps: pd.Series,
    flags: np.ndarray,
    attacks: pd.DataFrame,
) -> list[dict[str, Any]]:
    alarms = np.asarray(flags, dtype=bool).ravel()
    if len(alarms) != len(timestamps):
        raise ValueError("Alarm flags and timestamps must align.")
    rows = []
    for attack in attacks.itertuples(index=False):
        inside = timestamps.between(
            pd.Timestamp(attack.start_time), pd.Timestamp(attack.end_time)
        ).to_numpy()
        hits = np.flatnonzero(inside & alarms)
        rows.append({
            "dataset": str(attack.dataset),
            "attack_id": int(attack.attack_id),
            "detected": bool(len(hits)),
            "delay_hours": (
                float(
                    (
                        timestamps.iloc[hits[0]]
                        - pd.Timestamp(attack.start_time)
                    ).total_seconds() / 3600.0
                )
                if len(hits)
                else None
            ),
            "detection_timestamp": (
                str(timestamps.iloc[hits[0]]) if len(hits) else None
            ),
        })
    return rows


def _matched_event(
    timestamps: pd.Series,
    flags: np.ndarray,
    scores: np.ndarray,
    attack: Any,
) -> np.ndarray | None:
    indices = np.flatnonzero(np.asarray(flags, dtype=bool))
    episodes = (
        np.split(indices, np.flatnonzero(np.diff(indices) > 1) + 1)
        if len(indices)
        else []
    )
    start = pd.Timestamp(attack.start_time)
    end = pd.Timestamp(attack.end_time)
    in_attack = timestamps.between(start, end).to_numpy()
    matched = [
        episode for episode in episodes
        if timestamps.iloc[episode[0]] <= end
        and timestamps.iloc[episode[-1]] >= start
    ]
    return max(
        matched,
        key=lambda episode: (
            int(np.sum(in_attack[episode])),
            float(np.max(scores[episode])),
            -int(episode[0]),
        ),
        default=None,
    )


def _selected_evidence(
    timestamps: pd.Series,
    attack: Any,
    scores: np.ndarray,
    fusion_flags: np.ndarray,
    timing: str,
) -> np.ndarray:
    if timing == "oracle":
        eligible = np.flatnonzero(
            timestamps.between(
                pd.Timestamp(attack.start_time), pd.Timestamp(attack.end_time)
            ).to_numpy()
        )
    else:
        event = _matched_event(timestamps, fusion_flags, scores, attack)
        eligible = event if event is not None else np.asarray([], dtype=int)
    return eligible[np.argsort(-scores[eligible], kind="stable")[:3]]


def _attribute_rank(
    *,
    predict_fn,
    calibration_windows: np.ndarray,
    windows: np.ndarray,
    targets: np.ndarray,
    sensor_scores: np.ndarray,
    evidence_indices: np.ndarray,
    variance: np.ndarray,
    sensors: list[str],
    candidates: list[str],
    seed: int,
) -> list[str]:
    if not len(evidence_indices):
        return list(candidates)
    attributions = []
    for index in evidence_indices:
        distances = np.mean(
            np.square(calibration_windows - windows[index]), axis=(1, 2)
        )
        reference = calibration_windows[int(np.argmin(distances))]
        value_fn = masked_window_value_fn(
            predict_fn,
            reference,
            windows[index],
            targets[index],
            variance,
        )
        attributions.append(np.abs(permutation_shapley(
            value_fn,
            len(sensors),
            n_permutations=SHAP_PERMUTATIONS,
            rng=np.random.default_rng(SHAP_SEED + seed + int(index)),
        )))
    attribution = np.max(attributions, axis=0)
    mass = Counter()
    for sensor, value in zip(sensors, attribution):
        component = sensor_component(sensor)
        if component in candidates:
            mass[component] += float(value)
    return sorted(
        candidates,
        key=lambda asset: (-mass[asset], candidates.index(asset)),
    )


def _binary_metrics(labels: np.ndarray, flags: np.ndarray) -> dict[str, Any]:
    truth = np.asarray(labels).ravel()
    alarms = np.asarray(flags, dtype=bool).ravel()
    if len(truth) != len(alarms):
        raise ValueError("Labels and alarm flags must align.")
    metrics = DetectionEvaluator().evaluate_predictions(truth, alarms.astype(float))
    valid = np.isfinite(truth) & (truth != -999)
    normal = valid & (truth == 0)
    metrics["normal_hour_false_alarms"] = int(np.sum(alarms[normal]))
    metrics["normal_hours"] = int(np.sum(normal))
    return metrics


def _sensor_frame(path: Path, sensors: list[str]) -> pd.DataFrame:
    loader = BATADALDatasetLoader(sensor_cols=sensors)
    frame, loaded_sensors, _ = loader.load_csv(path)
    if loaded_sensors != sensors:
        raise ValueError(f"Sensor order differs in {path}.")
    frame = frame[["DATETIME", *sensors]].copy()
    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"])
    return frame


def _write_localization_rows(
    *,
    seed: int,
    dataset_name: str,
    attacks: pd.DataFrame,
    timestamps: pd.Series,
    windows: np.ndarray,
    targets: np.ndarray,
    sensor_scores: np.ndarray,
    scores: np.ndarray,
    variance: np.ndarray,
    calibration_windows: np.ndarray,
    sensors: list[str],
    candidates: list[str],
    physics_asset_flags: np.ndarray,
    fusion_flags: np.ndarray,
    predict_fn,
) -> list[dict[str, Any]]:
    c1_rows = evaluate_physics_method(
        sensor_scores=sensor_scores,
        sensors=sensors,
        timestamps=timestamps,
        attacks=attacks,
        candidate_assets=candidates,
        physics_asset_flags=physics_asset_flags,
        detector_alarm_flags=fusion_flags,
        seed=seed,
    )
    records = []
    for c1_row in c1_rows:
        attack = attacks[
            attacks["attack_id"].astype(str) == str(c1_row["attack_id"])
        ].iloc[0]
        evidence = _selected_evidence(
            timestamps,
            attack,
            scores,
            fusion_flags,
            c1_row["timing"],
        )
        b_ranking = _attribute_rank(
            predict_fn=predict_fn,
            calibration_windows=calibration_windows,
            windows=windows,
            targets=targets,
            sensor_scores=sensor_scores,
            evidence_indices=evidence,
            variance=variance,
            sensors=sensors,
            candidates=candidates,
            seed=seed,
        )
        rng_seed = (
            RANDOM_BASELINE_SEED
            + seed
            + int(attack["attack_id"])
            + (0 if c1_row["timing"] == "oracle" else 10_000)
            + (0 if dataset_name == "Dataset04" else 20_000)
        )
        random_ranking = list(candidates)
        np.random.default_rng(rng_seed).shuffle(random_ranking)
        target_asset = str(c1_row["target"])
        for method, ranking in (
            ("A_raw_residual", c1_row["A_raw_residual_top3_list"]),
            ("B_shap_direct_no_graph", b_ranking),
            ("F_physics_asset_rank", c1_row["F_physics_asset_rank_top3_list"]),
            ("random_guess", random_ranking),
        ):
            if method in ("A_raw_residual", "F_physics_asset_rank"):
                c1_row[f"{method}_rank"] = c1_row.get(f"{method}_rank_of_target")
            else:
                c1_row[f"{method}_rank"] = (
                    ranking.index(target_asset) + 1 if target_asset in ranking else None
                )
            c1_row[f"{method}_top1"] = bool(ranking and ranking[0] == target_asset)
            c1_row[f"{method}_top3"] = target_asset in ranking[:3]
            c1_row[f"{method}_ranking"] = ranking
        c1_row["seed"] = seed
        c1_row["dataset"] = dataset_name
        c1_row["evidence_indices"] = [int(index) for index in evidence]
        c1_row["shap_top5_sensors"] = (
            _top_sensors(sensor_scores[evidence], sensors) if len(evidence) else []
        )
        records.append(c1_row)
    return records


def _top_sensors(sensor_scores: np.ndarray, sensors: list[str]) -> list[str]:
    aggregate = np.max(np.asarray(sensor_scores, dtype=float), axis=0)
    return [sensors[index] for index in np.argsort(-aggregate)[:5]]


def _localize_c2(
    *,
    dataset_name: str,
    attacks: pd.DataFrame,
    frame: pd.DataFrame,
    sensors: list[str],
    sigma: np.ndarray,
    detection_events: dict[tuple[str, int, int], pd.Timestamp],
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cases = []
    rankings = []
    for attack in attacks.itertuples(index=False):
        attack_id = int(attack.attack_id)
        target = f"{attack.component_type} {attack.target_component}"
        timing_specs = [("oracle", pd.Timestamp(attack.start_time))]
        detector_time = detection_events.get((dataset_name, attack_id, 0))
        timing_specs.append(("detector", detector_time))
        for timing, event_time in timing_specs:
            if event_time is None:
                cases.append({
                    "dataset": dataset_name,
                    "attack_id": attack_id,
                    "timing": timing,
                    "status": "NOT_DETECTED" if timing == "detector" else "NOT_EVALUABLE",
                    "target_asset": target,
                    "top1_asset": None,
                    "target_rank": None,
                    "no_fault_normalized_rmse": None,
                    "target_normalized_rmse": None,
                })
                continue
            positions = np.flatnonzero(
                pd.DatetimeIndex(frame["DATETIME"]).to_numpy()
                == np.datetime64(event_time)
            )
            if len(positions) != 1:
                cases.append({
                    "dataset": dataset_name,
                    "attack_id": attack_id,
                    "timing": timing,
                    "status": "WINDOW_TIMESTAMP_MISSING",
                    "target_asset": target,
                    "top1_asset": None,
                    "target_rank": None,
                    "failure_reason": (
                        f"Expected exactly one observation at {event_time}; "
                        f"found {len(positions)}."
                    ),
                })
                continue
            position = int(positions[0])
            start_position = (
                position - c2.OBSERVATION_BEFORE_HOURS
                if timing == "detector"
                else position
            )
            if start_position < 0 or (
                start_position + c2.OBSERVATION_BEFORE_HOURS
                + c2.OBSERVATION_AFTER_HOURS >= len(frame)
            ):
                cases.append({
                    "dataset": dataset_name,
                    "attack_id": attack_id,
                    "timing": timing,
                    "status": "WINDOW_OUT_OF_RANGE",
                    "target_asset": target,
                    "top1_asset": None,
                    "target_rank": None,
                })
                continue
            case, candidate_rows, failures = c2._evaluate_case(
                dataset=dataset_name,
                scenario_id=f"attack-{attack_id}",
                target=target,
                frame=frame,
                start_position=start_position,
                pattern_start_hour=start_position,
                sigma=sigma,
                sensors=sensors,
                seeded_demand=False,
                timing=timing,
            )
            ranked = sorted(candidate_rows, key=lambda row: row["rank"])
            case.update({
                "status": "EVALUATED",
                "attack_id": attack_id,
                "top1_asset": ranked[0]["candidate_asset"] if ranked else None,
                "simulation_failures": failures,
            })
            cases.append(case)
            for row in ranked:
                rankings.append({
                    "dataset": dataset_name,
                    "attack_id": attack_id,
                    "timing": timing,
                    **row,
                })
    return cases, rankings


def _select_median_detection(
    detection_rows: list[dict[str, Any]],
    dataset_name: str,
    attack_id: int,
) -> dict[str, Any] | None:
    rows = [
        row for row in detection_rows
        if row["dataset"] == dataset_name
        and int(row["attack_id"]) == attack_id
        and row["detector"] == "Fused_OR"
        and row["delay_hours"] is not None
    ]
    if not rows:
        return None
    rows.sort(key=lambda row: (float(row["delay_hours"]), int(row["seed"])))
    return rows[len(rows) // 2]


def _asset_anchor_link(
    asset: str | None,
    network: Any,
    rules: list,
) -> str | None:
    if not asset:
        return None
    kind, _, identifier = str(asset).partition(" ")
    if kind == "Pump" and identifier in network.pump_name_list:
        return identifier
    if kind == "Valve" and identifier in network.valve_name_list:
        return identifier
    if kind == "Tank" and identifier in network.tank_name_list:
        controlled = sorted({
            rule.asset for rule in rules
            if rule.tank == identifier
            and rule.asset in set(network.pump_name_list) | set(network.valve_name_list)
        })
        if controlled:
            return controlled[0]
        return recovery._nearest_controllable_link(network, identifier)
    return None


def _attack_zone_nodes(
    attack: Any,
    zones: dict[str, int],
) -> list[str]:
    raw_zone = str(getattr(attack, "dma_zone", ""))
    digits = "".join(character for character in raw_zone if character.isdigit())
    zone_id = int(digits) if digits else -1
    return [node for node, zone in zones.items() if zone == zone_id]


def _evaluate_recovery_scenarios(
    incident_state: Any,
    actions: list[tuple[str, list[dict[str, Any]]]],
    sim_config: dict[str, Any],
    zones: dict[str, int],
) -> tuple[dict[str, Any] | None, dict[str, Any]]:
    try:
        base_results = recovery._simulate(
            recovery.copy.deepcopy(incident_state), sim_config, "baseline_no_action"
        )
    except recovery.wntr.epanet.exceptions.EpanetException as error:
        return None, {
            name: {
                "status": "NOT_RUN",
                "failure_reason": f"No-action baseline failed: {error}",
            }
            for name, _ in actions
        }
    baseline = cpis._pda_physical_metrics(
        incident_state, base_results, zones, float(sim_config["required_pressure_m"])
    )
    results: dict[str, Any] = {}
    for name, operations in actions:
        scenario = recovery.copy.deepcopy(incident_state)
        recovery._apply_operations(scenario, operations)
        try:
            run = recovery._simulate(scenario, sim_config, name)
        except recovery.wntr.epanet.exceptions.EpanetException as error:
            results[name] = {
                "status": "SIMULATION_FAILED",
                "failure_reason": str(error),
                "operations": operations,
            }
            continue
        metrics = cpis._pda_physical_metrics(
            scenario, run, zones, float(sim_config["required_pressure_m"])
        )
        results[name] = {
            "status": "SIMULATED",
            "operations": operations,
            "unmet_demand_volume_m3": metrics["unmet_demand_volume_m3"],
            "pressure_violation_junction_hours": (
                metrics["pressure_violation_junction_hours"]
            ),
            "unmet_demand_reduction_pct_vs_no_action": recovery._relative_reduction(
                baseline["unmet_demand_volume_m3"],
                metrics["unmet_demand_volume_m3"],
            ),
            "pressure_violation_hours_reduction_pct_vs_no_action": (
                recovery._relative_reduction(
                    baseline["pressure_violation_junction_hours"],
                    metrics["pressure_violation_junction_hours"],
                )
            ),
        }
    return {
        "unmet_demand_volume_m3": baseline["unmet_demand_volume_m3"],
        "pressure_violation_junction_hours": (
            baseline["pressure_violation_junction_hours"]
        ),
        "pressure_head_deficit_mh": baseline["pressure_head_deficit_mh"],
    }, results


def _recovery_for_attack(
    *,
    root: Path,
    attack: Any,
    dataset_frame: pd.DataFrame,
    detection_rows: list[dict[str, Any]],
    localization_rows: list[dict[str, Any]],
    c2_cases: list[dict[str, Any]],
    rules: list,
    zones: dict[str, int],
    recovery_config: dict[str, Any],
    random_seed: int,
) -> list[dict[str, Any]]:
    dataset_name = str(attack.dataset)
    attack_id = int(attack.attack_id)
    detected = _select_median_detection(detection_rows, dataset_name, attack_id)
    strategies = ("oracle_true_target", "C1_Method_F_top1", "C2_Method_G_top1")
    if detected is None:
        return [{
            "dataset": dataset_name,
            "attack_id": attack_id,
            "localization_strategy": strategy,
            "status": "NOT_DETECTED",
            "detection_delay_hours": None,
        } for strategy in strategies]

    seed = int(detected["seed"])
    c1_record = next((
        row for row in localization_rows
        if row["dataset"] == dataset_name
        and int(row["attack_id"]) == attack_id
        and int(row["seed"]) == seed
        and row["timing"] == "detector"
    ), None)
    c2_record = next((
        row for row in c2_cases
        if row["dataset"] == dataset_name
        and int(row["attack_id"]) == attack_id
        and row["timing"] == "detector"
        and row.get("status") == "EVALUATED"
    ), None)
    b_asset = (
        c1_record["B_shap_direct_no_graph_ranking"][0]
        if c1_record and c1_record.get("B_shap_direct_no_graph_ranking")
        else None
    )
    choices = {
        "oracle_true_target": f"{attack.component_type} {attack.target_component}",
        "C1_Method_F_top1": (
            c1_record["F_physics_asset_rank_ranking"][0] if c1_record else None
        ),
        "C2_Method_G_top1": c2_record.get("top1_asset") if c2_record else None,
    }
    start_time = pd.Timestamp(attack.start_time)
    end_time = pd.Timestamp(attack.end_time)
    detection_time = start_time + pd.to_timedelta(
        float(detected["delay_hours"]), unit="h"
    )
    configured = recovery._merge_recovery_config(recovery_config)
    baseline_start, _, _, baseline_initial = cpis._prepare_attack_network(
        root / "data" / "raw" / "CTOWN.INP",
        attack,
        dataset_frame,
        start_time,
        end_time,
        replay_actuators=False,
        timestep_minutes=int(configured["hydraulic_timestep_minutes"]),
    )
    incident_start, _, replay_info, incident_initial = cpis._prepare_attack_network(
        root / "data" / "raw" / "CTOWN.INP",
        attack,
        dataset_frame,
        start_time,
        end_time,
        replay_actuators=True,
        timestep_minutes=int(configured["hydraulic_timestep_minutes"]),
    )
    if baseline_initial != incident_initial:
        raise RuntimeError(f"Attack {attack_id} recovery initial states differ.")
    elapsed = max(0.0, (detection_time - start_time).total_seconds())
    if elapsed > 0:
        pre_config = {
            **configured,
            "simulation_duration_hours": max(
                1, int(np.ceil(float(detected["delay_hours"])))
            ),
        }
        normal_pre = recovery._simulate(
            recovery.copy.deepcopy(baseline_start), pre_config, "normal_to_detection"
        )
        incident_pre = recovery._simulate(
            recovery.copy.deepcopy(incident_start), pre_config, "incident_to_detection"
        )
        normal_index = int(np.argmin(np.abs(
            np.asarray(normal_pre.node["pressure"].index) - elapsed
        )))
        incident_index = int(np.argmin(np.abs(
            np.asarray(incident_pre.node["pressure"].index) - elapsed
        )))
        baseline_state = recovery._snapshot_at_results(
            baseline_start, normal_pre, normal_index, detection_time
        )
        incident_state = recovery._snapshot_at_results(
            incident_start, incident_pre, incident_index, detection_time
        )
    else:
        baseline_state = recovery.copy.deepcopy(baseline_start)
        incident_state = recovery.copy.deepcopy(incident_start)

    for name in list(incident_state.control_name_list):
        if name.startswith(("attack_replay_", "spoofed_plc_")):
            incident_state.remove_control(name)
    remaining_hours = max(
        1, int(np.ceil((end_time - detection_time).total_seconds() / 3600.0))
    )
    sim_config = {
        **configured,
        "simulation_duration_hours": remaining_hours,
        "hydraulic_timestep_minutes": 15,
        "demand_model": "PDA",
        "minimum_pressure_m": 0.0,
        "required_pressure_m": 20.0,
    }
    recovery._configure_network_time(
        baseline_state, detection_time, remaining_hours, 15
    )
    recovery._configure_network_time(
        incident_state, detection_time, remaining_hours, 15
    )
    if cpis._is_sensor_driven_plc_attack(attack):
        original_controls = recovery.wntr.network.WaterNetworkModel(
            str(root / "data" / "raw" / "CTOWN.INP")
        )
        cpis._apply_spoofed_plc_replay(
            incident_state,
            attack,
            dataset_frame,
            detection_time,
            end_time,
            control_source_network=original_controls,
        )
    else:
        cpis._apply_observed_actuator_replay(
            incident_state, attack, dataset_frame, detection_time, end_time
        )

    actual_link = recovery._attack_anchor_link(incident_state, attack)
    if not actual_link:
        return [{
            "dataset": dataset_name,
            "attack_id": attack_id,
            "localization_strategy": strategy,
            "status": "NO_CONTROLLABLE_LINK",
            "detection_seed": seed,
            "detection_delay_hours": float(detected["delay_hours"]),
        } for strategy in strategies]

    critical_nodes = _attack_zone_nodes(attack, zones)
    attributed_link = _asset_anchor_link(b_asset, incident_state, rules) or actual_link
    rows = []
    for strategy_index, strategy in enumerate(strategies):
        selected_asset = choices[strategy]
        anchor = (
            actual_link
            if strategy == "oracle_true_target"
            else _asset_anchor_link(selected_asset, incident_state, rules)
        )
        if anchor is None or anchor not in incident_state.link_name_list:
            rows.append({
                "dataset": dataset_name,
                "attack_id": attack_id,
                "localization_strategy": strategy,
                "status": "NO_CONTROLLABLE_LINK_FOR_LOCALIZED_ASSET",
                "selected_asset": selected_asset,
                "detection_seed": seed,
                "detection_delay_hours": float(detected["delay_hours"]),
            })
            continue
        link = incident_state.get_link(anchor)
        candidates = recovery.generate_recovery_candidates(
            incident_state,
            anchor,
            dma_zones=zones,
            affected_nodes=[link.start_node_name, link.end_node_name],
            recovery_config=configured,
        )
        optimization = recovery.optimize_recovery_actions(
            baseline_state,
            incident_state,
            candidates,
            critical_nodes=critical_nodes,
            recovery_config=sim_config,
        )
        feasible_ids = {
            result["action_id"]
            for result in optimization.get("evaluations", [])
            if result.get("status") == "SIMULATED"
            and result.get("feasible") is True
        }
        feasible = [
            candidate for candidate in candidates
            if candidate["action_id"] in feasible_ids
        ]
        rng = np.random.default_rng(random_seed + attack_id + strategy_index)
        random_action = (
            feasible[int(rng.integers(0, len(feasible)))] if feasible else None
        )
        best = (
            optimization.get("recommended_action")
            or optimization.get("best_available_action")
        )
        naive = [{"operation": "set_link_status", "link_id": attributed_link,
                  "status": "Closed"}]
        actions = [
            ("baseline_1_naive_isolation", naive),
        ]
        if random_action:
            actions.append((
                "baseline_2_random_feasible",
                random_action.get("operations", []),
            ))
        if best:
            actions.append(("optimizer_best", best.get("operations", [])))
        baseline_metrics, action_metrics = _evaluate_recovery_scenarios(
            incident_state, actions, sim_config, zones
        )
        rows.append({
            "dataset": dataset_name,
            "attack_id": attack_id,
            "localization_strategy": strategy,
            "status": "EVALUATED" if baseline_metrics is not None else "BASELINE_FAILED",
            "selected_asset": selected_asset,
            "selected_anchor_link": anchor,
            "detection_seed": seed,
            "detection_delay_hours": float(detected["delay_hours"]),
            "simulation_horizon_after_detection_hours": remaining_hours,
            "simulation_mechanism": replay_info["simulation_mechanism"],
            "top_attributed_asset": b_asset,
            "top_attributed_isolation_link": attributed_link,
            "random_action_id": random_action.get("action_id") if random_action else None,
            "optimizer_status": optimization.get("status"),
            "optimizer_best_action_id": best.get("action_id") if best else None,
            "optimizer_best_operations": best.get("operations") if best else None,
            "baseline_0_no_action": baseline_metrics,
            "baseline_1_naive_isolation": action_metrics.get(
                "baseline_1_naive_isolation"
            ),
            "baseline_2_random_feasible": action_metrics.get(
                "baseline_2_random_feasible"
            ),
            "optimizer_best": action_metrics.get("optimizer_best"),
        })
    return rows


def _markdown_summary(
    report: dict[str, Any],
    detection_frame: pd.DataFrame,
    localization_frame: pd.DataFrame,
    c2_case_frame: pd.DataFrame,
    cpis_report: dict[str, Any],
    recovery_frame: pd.DataFrame,
) -> str:
    test_label_note = (
        "Test-set hour-level metrics use the official `ATTACK_FLAG`; per-attack "
        "delays use the frozen attack-interval table."
        if report["official_test_labels_used_for_hour_metrics"]
        else (
            "The bundled `BATADAL_test_dataset.csv` has no `ATTACK_FLAG` column; "
            "test-set hour-level metrics therefore use the frozen attack-interval "
            "table (`data/ground_truth_attacks.csv`) as fallback."
        )
    )
    lines = [
        "# Phase II final evaluation",
        "",
        f"Generated {report['run_date']} from repository base `{report['base_commit']}`.",
        "",
        "This is the one-time held-out Phase F evaluation. It uses the five newly "
        "reconstructed A3 checkpoints; it is not a reproduction of unavailable "
        "original checkpoints. The held-out file was loaded only by this run.",
        "",
        "## Detection and fusion",
        "",
        "| Dataset | Detector | F1 (mean ± s.d.; median) | Recall (mean ± s.d.; median) | Normal-hour FP (mean; median) | Attacks detected (per seed) |",
        "|---|---|---:|---:|---:|---|",
    ]
    for (dataset, detector), group in detection_frame.groupby(["dataset", "detector"]):
        per_seed_hits = "/".join(
            str(int(value)) for value in group.sort_values("seed")["attacks_detected"]
        )
        fp_col = "normal_hour_false_alarms" if "normal_hour_false_alarms" in group.columns else None
        fp_summary = (
            f"{group[fp_col].mean():.1f}; {group[fp_col].median():.1f}"
            if fp_col
            else "see CSV"
        )
        lines.append(
            f"| {dataset} | {detector} | "
            f"{group['f1_score'].mean():.3f} ± {group['f1_score'].std(ddof=1) if len(group) > 1 else 0.0:.3f}; {group['f1_score'].median():.3f} | "
            f"{group['recall'].mean():.3f} ± {group['recall'].std(ddof=1) if len(group) > 1 else 0.0:.3f}; {group['recall'].median():.3f} | "
            f"{fp_summary} | {per_seed_hits} |"
        )
    lines.extend([
        "",
        "Per-seed metrics, attack delays, and normal-hour false alarms are in "
        "`results/phase2/F1/detection_by_seed.csv` and "
        "`results/phase2/F1/detection_by_attack.csv`.",
        "",
        "## Localization",
        "",
        "| Dataset | Timing | Method | Strict Top-1 (mean ± s.d.; median) | Strict Top-3 (mean ± s.d.; median) |",
        "|---|---|---|---:|---:|",
    ])
    for (dataset, timing), group in localization_frame.groupby(["dataset", "timing"]):
        for method in (
            "A_raw_residual",
            "B_shap_direct_no_graph",
            "F_physics_asset_rank",
            "random_guess",
        ):
            per_seed = group.groupby("seed")[[f"{method}_top1", f"{method}_top3"]].mean() * 100.0
            lines.append(
                f"| {dataset} | {timing} | {method} | "
                f"{per_seed[f'{method}_top1'].mean():.1f}% ± {per_seed[f'{method}_top1'].std(ddof=1) if len(per_seed) > 1 else 0.0:.1f}%; {per_seed[f'{method}_top1'].median():.1f}% | "
                f"{per_seed[f'{method}_top3'].mean():.1f}% ± {per_seed[f'{method}_top3'].std(ddof=1) if len(per_seed) > 1 else 0.0:.1f}%; {per_seed[f'{method}_top3'].median():.1f}% |"
            )
    lines.extend([
        "",
        "### Method G (simulate-and-match, single ranking per alert)",
        "",
        "| Dataset | Timing | Evaluated / Total | Strict Top-1 | Strict Top-3 |",
        "|---|---|---:|---:|---:|",
    ])
    if not c2_case_frame.empty:
        for (dataset, timing), group in c2_case_frame.groupby(["dataset", "timing"]):
            total = len(group)
            evaluated = int((group["status"] == "EVALUATED").sum())
            ranks = pd.to_numeric(group["target_rank"], errors="coerce")
            top1_hits = int((ranks == 1).sum())
            top3_hits = int((ranks <= 3).sum())
            lines.append(
                f"| {dataset} | {timing} | {evaluated}/{total} | "
                f"{top1_hits}/{total} ({100.0 * top1_hits / total:.1f}%) | "
                f"{top3_hits}/{total} ({100.0 * top3_hits / total:.1f}%) |"
            )
    lines.extend([
        "",
        "Method G is reported separately because it is a single data-driven ranking "
        "per attack/timing, not a five-seed model. Full C2 candidate rankings are in "
        "`results/phase2/F1/c2_candidate_rankings.csv` and per-attack statuses in "
        "`results/phase2/F1/c2_per_attack.csv`.",
        "",
        "## Corrected CPIS and recovery",
        "",
        f"CPIS statuses: {json.dumps(cpis_report['simulation'], sort_keys=True)}.",
        "Attack 1 remains not simulated when no observed actuator trace is available; "
        "no score is substituted for it.",
        "",
        f"Recovery rows: {len(recovery_frame)} strategy/attack rows, covering "
        f"{recovery_frame['attack_id'].nunique()} distinct attacks. Outcomes retain "
        "zero and negative reductions. The true-target, C1 Method F, and C2 "
        "simulate-and-match response choices are compared against no action, "
        "top-attribution isolation, and one seeded random feasible action.",
        "See `results/phase2/F1/recovery_by_attack.csv` and "
        "`results/phase2/F1/cpis_per_attack.csv` for per-attack details.",
        "",
        "## Protocol notes",
        "",
        "- Detection thresholds and B1/B2/B3 rules were frozen from Dataset03.",
        f"- {test_label_note}",
        "- Method B uses 50 antithetic permutation-SHAP samples per selected "
        "evidence window. No threshold or method was tuned on held-out results.",
        "- Recovery is a WNTR/PDA simulation under the preregistered replay "
        "assumptions, not a field-validated operational recommendation.",
        "- All detector, localization, CPIS, and recovery values are preserved in "
        "the Phase F artifact directory.",
    ])
    return "\n".join(lines) + "\n"


def run() -> dict[str, Any]:
    output_preflight()
    torch.set_num_threads(1)
    attacks = _attack_times(pd.read_csv(ATTACKS_PATH))
    if len(attacks) != 14:
        raise ValueError(f"Expected 14 attack records, found {len(attacks)}.")
    attacks_by_dataset = {
        name: attacks[attacks["dataset"] == name].copy()
        for name in ("Dataset04", "Test Dataset")
    }
    if [len(attacks_by_dataset[name]) for name in ("Dataset04", "Test Dataset")] != [7, 7]:
        raise ValueError("Expected seven Dataset04 and seven held-out attack records.")

    splits = build_splits(ROOT, attacks, harmonise=True)
    if set(splits.evaluation) != {"Dataset04", "Test Dataset"}:
        raise RuntimeError("Phase F must load Dataset04 and the held-out test split.")
    sensors = splits.sensors
    signatures = load_sensitivity_signatures(SIGNATURE_PATH)
    if signatures["sensors"] != sensors:
        raise ValueError("Sensitivity-signature sensors do not match the evaluation split.")
    candidates = list(signatures["asset_labels"])
    if len(candidates) != 22:
        raise ValueError(f"Expected 22 candidate assets, found {len(candidates)}.")

    loader = BATADALDatasetLoader(sensor_cols=sensors)
    raw_frames = {}
    rule_frames = {}
    balance_frames = {}
    for dataset_name in ("Dataset04", "Test Dataset"):
        path = (
            RAW_DIR / "BATADAL_dataset04.csv"
            if dataset_name == "Dataset04" else TEST_PATH
        )
        assert_test_unlocked(path)
        raw_frames[dataset_name] = _sensor_frame(path, sensors)
        rule_frames[dataset_name] = load_hourly_dataset(path)
        balance_frames[dataset_name] = load_balance_dataset(path)
    d03_rule = load_hourly_dataset(RAW_DIR / "BATADAL_dataset03.csv")
    d03_balance = load_balance_dataset(RAW_DIR / "BATADAL_dataset03.csv").round(2)
    tank_models = fit_tank_balance(d03_balance, lags=(1, 2))
    sensor_thresholds = fit_sensor_thresholds(d03_rule)
    rules = parse_control_rules(CTOWN_PATH)
    network = load_ctown_network(CTOWN_PATH)
    graph = build_network_graph(network)
    adjacency = build_adjacency_matrix_from_graph(graph, sensors, max_hops=3)
    zones = assign_zones(graph, method="dma")

    detection_rows: list[dict[str, Any]] = []
    attack_detection_rows: list[dict[str, Any]] = []
    localization_rows: list[dict[str, Any]] = []
    c2_case_rows: list[dict[str, Any]] = []
    c2_ranking_rows: list[dict[str, Any]] = []
    official_test_labels_used = "ATTACK_FLAG" in {
        str(column).strip() for column in pd.read_csv(TEST_PATH, nrows=0).columns
    }
    detection_events: dict[tuple[str, int, int], pd.Timestamp] = {}
    d03_frame = _sensor_frame(RAW_DIR / "BATADAL_dataset03.csv", sensors)
    sigma = d03_frame[sensors].std(ddof=0).to_numpy(dtype=float)

    for seed in SEEDS:
        model = a3._new_model(len(sensors))
        checkpoint = ROOT / "models" / "seeds" / (
            f"detection_gnn_A_CTOWN_seed{seed}.pt"
        )
        model.load_state_dict(
            torch.load(checkpoint, map_location="cpu", weights_only=True),
            strict=True,
        )
        model.eval()
        predict_fn = lambda windows, model=model: a3._predict(
            model, adjacency, windows
        )
        calibration_predictions = predict_fn(splits.calibration[0])
        calibration_errors = np.square(
            calibration_predictions - splits.calibration[1]
        )
        variance = calibrated_sensor_variance(
            calibration_errors, sensors, splits.preprocessor.scaler
        )
        calibration_score = np.mean(
            calibration_errors[:, -1, :] / variance[-1], axis=1
        )
        threshold = float(np.percentile(calibration_score, 99.8))
        sidecar = json.loads((
            ROOT / "models" / "seeds"
            / f"detection_gnn_A_CTOWN_seed{seed}.calibration.json"
        ).read_text(encoding="utf-8"))
        saved_threshold = float(sidecar["aggregation_thresholds"]["mean"])
        if not np.isclose(threshold, saved_threshold, rtol=2e-5, atol=1e-6):
            raise ValueError(f"Calibration threshold mismatch for seed {seed}.")

        for dataset_name in ("Dataset04", "Test Dataset"):
            windows, targets, timestamps = splits.evaluation[dataset_name]
            timestamps = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
            predictions = predict_fn(windows)
            sensor_scores = (
                np.square(predictions - targets)[:, -1, :] / variance[-1]
            )
            scores = sensor_scores.mean(axis=1)
            physics = b4._aligned_physics_flags(
                rule_frames[dataset_name],
                timestamps,
                rules,
                tank_models,
                sensor_thresholds,
            )
            gnn_flags = scores >= threshold
            fusion_flags = b4._or_flags(
                physics["B1"], physics["B2"], physics["B3"], gnn_flags
            )
            detector_flags = {
                "B1": physics["B1"],
                "B2": physics["B2"],
                "B3": physics["B3"],
                "GNN_mean": gnn_flags,
                "Fused_OR": fusion_flags,
            }
            labels = splits.labels[dataset_name]
            dataset_attacks = attacks_by_dataset[dataset_name]
            for detector, flags in detector_flags.items():
                metrics = _binary_metrics(labels, flags)
                delays = _attack_delays(timestamps, flags, dataset_attacks)
                detected_ids = {
                    int(row["attack_id"]) for row in delays if row["detected"]
                }
                detection_rows.append({
                    "dataset": dataset_name,
                    "seed": seed,
                    "detector": detector,
                    "threshold": threshold if detector in ("GNN_mean", "Fused_OR") else None,
                    **metrics,
                    "attacks_detected": len(detected_ids),
                    "attacks_total": len(dataset_attacks),
                })
                for delay in delays:
                    attack_detection_rows.append({
                        "dataset": dataset_name,
                        "seed": seed,
                        "detector": detector,
                        **delay,
                    })
                    if detector == "Fused_OR" and delay["detection_timestamp"]:
                        detection_events[(
                            dataset_name, int(delay["attack_id"]), seed
                        )] = pd.Timestamp(delay["detection_timestamp"])

            target_index = pd.DatetimeIndex(timestamps)
            aligned_rules = rule_frames[dataset_name].reindex(target_index)
            aligned_balance = balance_frames[dataset_name].reindex(target_index)
            if aligned_rules.isna().all(axis=1).any() or aligned_balance.isna().all(axis=1).any():
                raise ValueError(f"{dataset_name} physics evidence is misaligned.")
            asset_flags, _ = c1._physics_evidence(
                rule_frames[dataset_name],
                balance_frames[dataset_name],
                timestamps,
                rules,
                tank_models,
                sensor_thresholds,
                candidates,
            )
            localization_rows.extend(_write_localization_rows(
                seed=seed,
                dataset_name=dataset_name,
                attacks=dataset_attacks,
                timestamps=timestamps,
                windows=windows,
                targets=targets,
                sensor_scores=sensor_scores,
                scores=scores,
                variance=variance,
                calibration_windows=splits.calibration[0],
                sensors=sensors,
                candidates=candidates,
                physics_asset_flags=asset_flags,
                fusion_flags=fusion_flags,
                predict_fn=predict_fn,
            ))
        print(f"seed={seed} final detection and localization complete", flush=True)

    c2_sigma = sigma.copy()
    for dataset_name in ("Dataset04", "Test Dataset"):
        cases, rankings = _localize_c2(
            dataset_name=dataset_name,
            attacks=attacks_by_dataset[dataset_name],
            frame=raw_frames[dataset_name],
            sensors=sensors,
            sigma=c2_sigma,
            detection_events={
                (dataset, attack_id, 0): event
                for (dataset, attack_id, _seed), event in detection_events.items()
                if _select_median_detection(
                    attack_detection_rows, dataset, attack_id
                ) is not None
                and int(_select_median_detection(
                    attack_detection_rows, dataset, attack_id
                )["seed"]) == _seed
                for dataset, attack_id in [(dataset, attack_id)]
            },
        )
        c2_case_rows.extend(cases)
        c2_ranking_rows.extend(rankings)

    config = yaml.safe_load(
        (ROOT / "configs" / "config.yaml").read_text(encoding="utf-8")
    )
    cpis_source = cpis.run_pda_attack_replays(
        ROOT,
        config.get("impact", {}),
        weight_samples=1000,
        random_seed=42,
        timestep_minutes=15,
    )
    cpis_report = transform_report(cpis_source, config.get("impact", {}))

    recovery_rows = []
    for attack in attacks.itertuples(index=False):
        recovery_rows.extend(_recovery_for_attack(
            root=ROOT,
            attack=attack,
            dataset_frame=raw_frames[str(attack.dataset)],
            detection_rows=attack_detection_rows,
            localization_rows=localization_rows,
            c2_cases=c2_case_rows,
            rules=rules,
            zones=zones,
            recovery_config=config.get("recovery", {}),
            random_seed=RANDOM_BASELINE_SEED,
        ))

    detection_frame = pd.DataFrame(detection_rows)
    attack_detection_frame = pd.DataFrame(attack_detection_rows)
    localization_frame = pd.DataFrame(localization_rows)
    c2_case_frame = pd.DataFrame(c2_case_rows)
    c2_ranking_frame = pd.DataFrame(c2_ranking_rows)
    recovery_frame = pd.DataFrame(recovery_rows)
    report = {
        "status": "completed",
        "run_date": date.today().isoformat(),
        "base_commit": subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=ROOT,
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip(),
        "protocol_deviation": (
            "Uses the five newly reconstructed A3 checkpoints after user "
            "authorization; these do not reproduce unavailable original checkpoints."
        ),
        "test_set_loaded": True,
        "official_test_labels_used_for_hour_metrics": official_test_labels_used,
        "attack_interval_labels_used_for_delay_and_localization": True,
        "seeds": list(SEEDS),
        "shap_permutations_per_evidence_window": SHAP_PERMUTATIONS,
        "attack_count": int(len(attacks)),
        "attacks_by_dataset": {
            name: int(len(dataset)) for name, dataset in attacks_by_dataset.items()
        },
        "candidate_count": len(candidates),
        "candidate_assets": candidates,
        "detection_row_count": len(detection_rows),
        "localization_row_count": len(localization_rows),
        "c2_case_count": len(c2_case_rows),
        "cpis_simulation": cpis_report["simulation"],
        "recovery_row_count": len(recovery_rows),
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=False)
    detection_frame.to_csv(OUTPUT_DIR / "detection_by_seed.csv", index=False)
    attack_detection_frame.to_csv(
        OUTPUT_DIR / "detection_by_attack.csv", index=False
    )
    localization_frame.to_csv(
        OUTPUT_DIR / "localization_by_attack.csv", index=False
    )
    c2_case_frame.to_csv(OUTPUT_DIR / "c2_per_attack.csv", index=False)
    c2_ranking_frame.to_csv(
        OUTPUT_DIR / "c2_candidate_rankings.csv", index=False
    )
    recovery_frame.to_csv(
        OUTPUT_DIR / "recovery_by_attack.csv", index=False
    )
    (OUTPUT_DIR / "cpis_simulation_report.json").write_text(
        json.dumps(cpis_report, indent=2, allow_nan=False, default=float) + "\n",
        encoding="utf-8",
    )
    pd.DataFrame(_table_rows(cpis_report)).to_csv(
        OUTPUT_DIR / "cpis_per_attack.csv", index=False
    )
    (OUTPUT_DIR / "final_evaluation_report.json").write_text(
        json.dumps(report, indent=2, allow_nan=False, default=float) + "\n",
        encoding="utf-8",
    )
    readme = _markdown_summary(
        report,
        detection_frame,
        localization_frame,
        c2_case_frame,
        cpis_report,
        recovery_frame,
    )
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    FINAL_REPORT_PATH.write_text(readme, encoding="utf-8")
    return report


if __name__ == "__main__":
    print(json.dumps(run(), indent=2))
