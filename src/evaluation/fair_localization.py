"""Fair component-localization benchmark for the 14 BATADAL attacks.

Fixes the comparison problems found in src/root_cause/evaluate_localization.py:
  1. every method returns a FULL ranking, so top-3 is meaningful for all of them
     (baseline B was previously cut to one candidate);
  2. every method uses the SAME evidence: the 3 highest-scoring windows of the attack;
  3. every method ranks the SAME candidate set: the tanks, pumps and valves scored by
     rank_upstream_components (junctions are never attack targets);
  4. oracle evidence uses the labeled interval as an explicit evaluation upper bound;
     detector evidence is ranked from label-independent alarm episodes and matched to
     attacks only afterward for scoring;
  5. a random-guess baseline and a lenient score (any attacked component counts) are
     reported, and results are aggregated over several trained models (seeds).

Methods
  A_raw_residual            component score = max normalized residual of its own sensors
  B_shap_direct_no_graph    component score = sum |SHAP| of its own sensors (no graph)
  E_hydraulic_signature     full-channel evidence matched to hydraulic signatures
  E2_signature_own_masked   candidate-specific sensor exclusion, without target labels
  F_physics_asset_rank      rank B1/B2 alarm-named assets before raw-residual ranking

The one-time C3 PageRank re-test can opt into archived C/D rankings explicitly;
they are excluded from the active benchmark after failing the preregistered criterion.

Oracle timing uses a labeled interval only for its explicitly oracle evaluation result;
it is not an inference mode. Detector episodes are formed and ranked from predictions
before attack intervals are consulted. Attack type, target, and affected-sensor
metadata are used only for post-hoc scoring and summaries; ranking functions receive
evidence, signatures, and sensor-to-component metadata.

The core is model-agnostic: pass any `predict_fn(windows)->(N, 12, F)`.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from math import comb
from typing import Any

import networkx as nx
import numpy as np
import pandas as pd

from src.evaluation.labels import attacked_components, sensor_component
from src.evaluation.shapley import masked_window_value_fn, permutation_shapley
from src.root_cause.assessment import rank_upstream_components
from src.root_cause.sensitivity_signatures import (
    signature_ranking,
    signature_ranking_own_masked,
)

METHODS = (
    "A_raw_residual",
    "B_shap_direct_no_graph",
    "E_hydraulic_signature",
    "E2_signature_own_masked",
    "F_physics_asset_rank",
)
C3_GRAPH_METHODS = (
    "C_ppr_only_graph",
    "D_proposed_ppr_plus_shap",
)


def _explain(predict_fn, calibration_windows, window, target, variance, n_perm, seed):
    distances = np.mean(np.square(calibration_windows - window), axis=(1, 2))
    reference = calibration_windows[int(np.argmin(distances))]
    value_fn = masked_window_value_fn(predict_fn, reference, window, target, variance)
    return permutation_shapley(value_fn, window.shape[1], n_perm, np.random.default_rng(seed))


def _label(component_tuple) -> str:
    return f"{component_tuple[0]} {component_tuple[1]}"


def _rank_evidence_windows(
    *,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    calibration_windows: np.ndarray,
    windows: np.ndarray,
    targets: np.ndarray,
    sensor_scores: np.ndarray,
    window_scores: np.ndarray,
    candidate_indices: np.ndarray,
    variance: np.ndarray,
    n_permutations: int,
    seed: int,
    evidence_windows: int,
    sensors: Sequence[str],
    directed_graph: nx.DiGraph,
    sensor_nodes: Mapping[str, set],
    dma_zones: Mapping[str, int],
    signature_matrix: np.ndarray,
    signature_assets: list[str],
    pagerank_alpha: float = 0.5,
    include_graph_methods: bool = False,
) -> dict[str, Any]:
    """Rank evidence selected without attack labels."""
    top = candidate_indices[np.argsort(window_scores[candidate_indices])[-evidence_windows:]]
    shap_abs = np.max(
        [
            np.abs(
                _explain(
                    predict_fn,
                    calibration_windows,
                    windows[index],
                    targets[index],
                    variance,
                    n_permutations,
                    seed + int(index),
                )
            )
            for index in top
        ],
        axis=0,
    )
    raw = np.max(sensor_scores[top], axis=0)

    def ppr(attribution, weight):
        result = rank_upstream_components(
            directed_graph,
            sensor_nodes,
            dict(zip(sensors, attribution)),
            dma_zones,
            alpha=pagerank_alpha,
            direct_shap_weight=weight,
        )
        return [
            _label((component["component_type"], component["component_id"]))
            for component in result["ranked_components"]
        ]

    if include_graph_methods:
        proposed = ppr(shap_abs, 0.5)
        universe = list(proposed)
    else:
        proposed = list(signature_assets)
        universe = list(signature_assets)

    def direct(attribution):
        mass = Counter()
        for sensor, value in zip(sensors, attribution):
            component = sensor_component(sensor)
            if component in universe:
                mass[component] += float(value)
        return sorted(universe, key=lambda component: (-mass[component], proposed.index(component)))

    rankings = {
        "A_raw_residual": direct(raw),
        "B_shap_direct_no_graph": direct(shap_abs),
        "F_physics_asset_rank": direct(raw),
    }
    if include_graph_methods:
        rankings["C_ppr_only_graph"] = ppr(shap_abs, 0.0)
        rankings["D_proposed_ppr_plus_shap"] = proposed
    if set(universe) != set(signature_assets):
        raise ValueError("Hydraulic signature assets must match the benchmark candidate set.")

    masked_sensors: set[str] = set()
    signature_scores = signature_ranking(
        shap_abs,
        signature_matrix,
        signature_assets,
        list(sensors),
        excluded_sensors=masked_sensors,
    )
    rankings["E_hydraulic_signature"] = [asset for asset, _ in signature_scores]
    e2_scores = signature_ranking_own_masked(
        shap_abs,
        signature_matrix,
        signature_assets,
        list(sensors),
        sensor_component,
    )
    rankings["E2_signature_own_masked"] = [asset for asset, _ in e2_scores]
    return {
        "rankings": rankings,
        "n_candidates": len(universe),
        "E_hydraulic_cosine_scores": dict(signature_scores),
        "E2_hydraulic_cosine_scores": dict(e2_scores),
        "E_masked_sensor_channels": sorted(masked_sensors),
        "shap_top5_sensors": [sensors[index] for index in np.argsort(-shap_abs)[:5]],
        "evidence_indices": [int(index) for index in top],
    }


def _rank_method_f(
    sensor_scores: np.ndarray,
    sensors: Sequence[str],
    candidate_assets: Sequence[str],
    physics_asset_flags: np.ndarray,
) -> tuple[list[str], list[str]]:
    """Rank B1/B2-named assets first, using raw residuals as the fallback."""
    scores = np.asarray(sensor_scores, dtype=float)
    flags = np.asarray(physics_asset_flags, dtype=bool)
    assets = list(candidate_assets)
    if scores.ndim != 2 or scores.shape[1] != len(sensors):
        raise ValueError("Sensor scores must have shape (windows, sensors).")
    if flags.shape != (scores.shape[0], len(assets)):
        raise ValueError("Physics asset flags must align with windows and candidate assets.")
    if len(set(assets)) != len(assets):
        raise ValueError("Candidate assets must be unique.")

    raw_sensor_scores = np.max(scores, axis=0)
    raw_asset_scores = {asset: 0.0 for asset in assets}
    for sensor, value in zip(sensors, raw_sensor_scores):
        asset = sensor_component(sensor)
        if asset in raw_asset_scores:
            raw_asset_scores[asset] += float(value)
    raw_ranking = sorted(assets, key=lambda asset: (-raw_asset_scores[asset], asset))

    alarm_counts = flags.sum(axis=0)
    positions = {asset: index for index, asset in enumerate(raw_ranking)}
    prioritized = sorted(
        (asset for index, asset in enumerate(assets) if alarm_counts[index] > 0),
        key=lambda asset: (-alarm_counts[assets.index(asset)], positions[asset]),
    )
    fused_ranking = prioritized + [
        asset for asset in raw_ranking if asset not in set(prioritized)
    ]
    return raw_ranking, fused_ranking


def evaluate_physics_method(
    *,
    sensor_scores: np.ndarray,
    sensors: Sequence[str],
    timestamps: pd.Series,
    attacks: pd.DataFrame,
    candidate_assets: Sequence[str],
    physics_asset_flags: np.ndarray,
    detector_alarm_flags: np.ndarray,
    seed: int,
    evidence_windows: int = 3,
) -> list[dict[str, Any]]:
    """Compare raw-residual Method A with physics-prioritized Method F."""
    scores = np.asarray(sensor_scores, dtype=float)
    times = pd.Series(pd.to_datetime(timestamps)).reset_index(drop=True)
    asset_flags = np.asarray(physics_asset_flags, dtype=bool)
    detector_flags = np.asarray(detector_alarm_flags, dtype=bool).ravel()
    if evidence_windows < 1:
        raise ValueError("evidence_windows must be at least 1.")
    if scores.ndim != 2 or len(scores) != len(times):
        raise ValueError("Sensor scores and timestamps must align.")
    if asset_flags.shape != (len(scores), len(candidate_assets)):
        raise ValueError("Physics asset flags must align with scores and candidate assets.")
    if len(detector_flags) != len(scores):
        raise ValueError("Detector alarms must align with scores.")
    window_scores = scores.mean(axis=1)

    alarm_indices = np.flatnonzero(detector_flags)
    episodes = (
        np.split(alarm_indices, np.flatnonzero(np.diff(alarm_indices) > 1) + 1)
        if len(alarm_indices)
        else []
    )
    rows = []
    for attack in attacks.itertuples(index=False):
        attack_start = pd.Timestamp(attack.start_time)
        attack_end = pd.Timestamp(attack.end_time)
        in_attack = times.between(attack_start, attack_end).to_numpy()
        oracle_indices = np.flatnonzero(in_attack)
        matched = [
            episode for episode in episodes
            if times.iloc[episode[0]] <= attack_end
            and times.iloc[episode[-1]] >= attack_start
        ]
        event = max(
            matched,
            key=lambda episode: (
                int(np.sum(in_attack[episode])),
                float(np.max(window_scores[episode])),
                -int(episode[0]),
            ),
            default=None,
        )

        for timing, indices in (
            ("oracle", oracle_indices),
            ("detector", event if event is not None else np.asarray([], dtype=int)),
        ):
            detected = bool(len(indices))
            selected = (
                indices[
                    np.argsort(-window_scores[indices], kind="stable")[:evidence_windows]
                ]
                if detected
                else np.asarray([], dtype=int)
            )
            if detected:
                a_ranking, f_ranking = _rank_method_f(
                    scores[selected],
                    sensors,
                    candidate_assets,
                    asset_flags[selected],
                )
            else:
                a_ranking, f_ranking = list(candidate_assets), list(candidate_assets)
            target = f"{attack.component_type} {attack.target_component}"
            involved = attacked_components(attack)
            attack_id = getattr(attack, "attack_id")
            row = {
                "seed": seed,
                "dataset": str(getattr(attack, "dataset", "")),
                "attack_id": attack_id,
                "target": target,
                "attacked_components": sorted(involved),
                "timing": timing,
                "detected": detected,
                "attack_evaluable": bool(len(oracle_indices)),
                "evidence_indices": [int(index) for index in selected],
            }
            if timing == "detector" and detected:
                row["evidence_start"] = str(times.iloc[event[0]])
                row["evidence_end"] = str(times.iloc[event[-1]])
            for name, ranking in (
                ("A_raw_residual", a_ranking),
                ("F_physics_asset_rank", f_ranking),
            ):
                row[f"{name}_top3_list"] = ranking[:3]
                row[f"{name}_rank_of_target"] = (
                    ranking.index(target) + 1 if target in ranking else None
                )
                row[f"{name}_top1"] = bool(ranking and ranking[0] == target)
                row[f"{name}_top3"] = target in ranking[:3]
                row[f"{name}_lenient_top1"] = bool(ranking and ranking[0] in involved)
                row[f"{name}_lenient_top3"] = bool(set(ranking[:3]) & involved)
            rows.append(row)
    return rows


def evaluate_model(
    *,
    predict_fn: Callable[[np.ndarray], np.ndarray],
    variance: np.ndarray,
    threshold: float,
    calibration_windows: np.ndarray,
    datasets: Mapping[str, tuple[np.ndarray, np.ndarray, pd.Series]],
    attacks: pd.DataFrame,
    sensors: Sequence[str],
    directed_graph: nx.DiGraph,
    sensor_nodes: Mapping[str, set],
    dma_zones: Mapping[str, int],
    hydraulic_signatures: Mapping[str, Any],
    seed: int,
    n_permutations: int = 50,
    evidence_windows: int = 3,
    pagerank_alpha: float = 0.5,
    include_graph_methods: bool = False,
) -> list[dict[str, Any]]:
    """Rank predicted alarm episodes, then score per-attack and oracle records."""
    if not 0.0 < pagerank_alpha < 1.0:
        raise ValueError("pagerank_alpha must be between 0 and 1.")
    method_names = (
        (*METHODS, *C3_GRAPH_METHODS)
        if include_graph_methods
        else METHODS
    )
    signature_matrix = np.asarray(hydraulic_signatures["signatures"], dtype=float)
    signature_assets = list(hydraulic_signatures["asset_labels"])
    signature_sensors = list(hydraulic_signatures["sensors"])
    if signature_sensors != list(sensors):
        raise ValueError("Hydraulic signature sensor order must match the benchmark sensor order.")
    if signature_matrix.shape != (len(signature_assets), len(signature_sensors)):
        raise ValueError("Hydraulic signature dimensions do not match asset and sensor labels.")

    records = []
    for dataset_name, (windows, targets, timestamps) in datasets.items():
        predictions = predict_fn(windows)
        sensor_scores = np.square(predictions - targets)[:, -1, :] / variance[-1]
        window_scores = sensor_scores.mean(axis=1)
        alarm_indices = np.flatnonzero(window_scores >= threshold)
        alarm_episodes = (
            np.split(alarm_indices, np.flatnonzero(np.diff(alarm_indices) > 1) + 1)
            if len(alarm_indices)
            else []
        )
        detector_events = []
        for episode in alarm_episodes:
            inference = _rank_evidence_windows(
                predict_fn=predict_fn,
                calibration_windows=calibration_windows,
                windows=windows,
                targets=targets,
                sensor_scores=sensor_scores,
                window_scores=window_scores,
                candidate_indices=episode,
                variance=variance,
                n_permutations=n_permutations,
                seed=seed,
                evidence_windows=evidence_windows,
                sensors=sensors,
                directed_graph=directed_graph,
                sensor_nodes=sensor_nodes,
                dma_zones=dma_zones,
                signature_matrix=signature_matrix,
                signature_assets=signature_assets,
                pagerank_alpha=pagerank_alpha,
                include_graph_methods=include_graph_methods,
            )
            detector_events.append({
                "start": timestamps.iloc[int(episode[0])],
                "end": timestamps.iloc[int(episode[-1])],
                "peak_score": float(np.max(window_scores[episode])),
                "inference": inference,
            })

        for attack in attacks[attacks["dataset"] == dataset_name].itertuples(index=False):
            target = f"{attack.component_type} {attack.target_component}"
            involved = attacked_components(attack)
            attack_start = pd.Timestamp(attack.start_time)
            attack_end = pd.Timestamp(attack.end_time)
            in_attack = timestamps.between(attack_start, attack_end).to_numpy()
            oracle_indices = np.flatnonzero(in_attack)
            oracle_inference = (
                _rank_evidence_windows(
                    predict_fn=predict_fn,
                    calibration_windows=calibration_windows,
                    windows=windows,
                    targets=targets,
                    sensor_scores=sensor_scores,
                    window_scores=window_scores,
                    candidate_indices=oracle_indices,
                    variance=variance,
                    n_permutations=n_permutations,
                    seed=seed,
                    evidence_windows=evidence_windows,
                    sensors=sensors,
                    directed_graph=directed_graph,
                    sensor_nodes=sensor_nodes,
                    dma_zones=dma_zones,
                    signature_matrix=signature_matrix,
                    signature_assets=signature_assets,
                    pagerank_alpha=pagerank_alpha,
                    include_graph_methods=include_graph_methods,
                )
                if len(oracle_indices)
                else None
            )

            matched_events = [
                event for event in detector_events
                if event["start"] <= attack_end and event["end"] >= attack_start
            ]
            detector_event = max(
                matched_events,
                key=lambda event: (
                    sum(attack_start <= timestamps.iloc[index] <= attack_end
                        for index in range(len(timestamps))
                        if event["start"] <= timestamps.iloc[index] <= event["end"]),
                    event["peak_score"],
                    event["start"],
                ),
                default=None,
            )

            for timing, inference in (
                ("oracle", oracle_inference),
                ("detector", detector_event["inference"] if detector_event else None),
            ):
                record = {
                    "seed": seed, "dataset": dataset_name, "attack_id": int(attack.attack_id),
                    "attack_type": str(attack.attack_type), "target": target,
                    "attacked_components": sorted(involved), "timing": timing,
                    "detected": inference is not None,
                }
                if inference is None:
                    for method in method_names:
                        record.update({f"{method}_top1": False, f"{method}_top3": False,
                                       f"{method}_lenient_top1": False, f"{method}_lenient_top3": False})
                    record["E_masked_sensor_channels"] = []
                    records.append(record)
                    continue
                rankings = inference["rankings"]
                record.update({key: value for key, value in inference.items() if key != "rankings"})
                if timing == "detector":
                    record["evidence_start"] = str(detector_event["start"])
                    record["evidence_end"] = str(detector_event["end"])
                for method, ranking in rankings.items():
                    record[f"{method}_top3_list"] = ranking[:3]
                    record[f"{method}_rank_of_target"] = ranking.index(target) + 1 if target in ranking else None
                    record[f"{method}_top1"] = ranking[0] == target
                    record[f"{method}_top3"] = target in ranking[:3]
                    record[f"{method}_lenient_top1"] = ranking[0] in involved
                    record[f"{method}_lenient_top3"] = bool(set(ranking[:3]) & involved)
                records.append(record)
    return records


def paired_attack_bootstrap(
    records,
    method_a,
    method_b,
    metric="top3",
    timing="oracle",
    n_resamples=10000,
    seed=0,
):
    """Bootstrap paired attack-level localization differences across random seeds."""
    if isinstance(n_resamples, bool) or not isinstance(n_resamples, int):
        raise ValueError("n_resamples must be an integer.")
    if n_resamples <= 0:
        raise ValueError("n_resamples must be a positive integer.")
    if metric not in {"top1", "top3"}:
        raise ValueError("metric must be 'top1' or 'top3'.")
    if timing not in {"oracle", "detector"}:
        raise ValueError("timing must be 'oracle' or 'detector'.")
    if records is None or not isinstance(records, Sequence):
        raise ValueError("records must be a sequence of mappings.")
    if any(not isinstance(row, Mapping) for row in records):
        raise ValueError("Each record must be a mapping.")

    timing_rows = [row for row in records if row.get("timing") == timing]
    if not timing_rows:
        raise ValueError(f"No records found for timing '{timing}'.")

    def column_name(method):
        candidate = f"{method}_{metric}"
        if any(candidate in row for row in timing_rows):
            return candidate
        if any(method in row for row in timing_rows):
            return method
        raise KeyError(f"Missing method column '{candidate}' for timing '{timing}'.")

    column_a = column_name(method_a)
    column_b = column_name(method_b)

    def attack_key(row):
        if "attack_id" not in row:
            raise KeyError("Record is missing the 'attack_id' field.")
        dataset = row.get("dataset")
        if dataset is None:
            return str(row["attack_id"])
        return (str(dataset), str(row["attack_id"]))

    grouped_a = {}
    grouped_b = {}
    seed_ids = set()
    for row in timing_rows:
        key = attack_key(row)
        if "seed" not in row:
            raise KeyError("Record is missing the 'seed' field.")
        seed_id = row["seed"]
        seed_ids.add(seed_id)
        if (column_a in row) != (column_b in row):
            raise ValueError(
                f"Incomplete paired record for attack {key}, seed {seed_id}: "
                f"both {column_a} and {column_b} must be present."
            )

        for column, grouped in ((column_a, grouped_a), (column_b, grouped_b)):
            if column not in row:
                continue
            value = row[column]
            if value is None:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Invalid {column} value for attack {key}: {value!r}.") from exc
            if not np.isfinite(numeric) or numeric < 0.0 or numeric > 1.0:
                raise ValueError(f"Inconsistent {column} value for attack {key}: {value!r}.")
            grouped.setdefault(key, {}).setdefault(seed_id, []).append(numeric)

    attacks_a = set(grouped_a)
    attacks_b = set(grouped_b)
    paired_attacks = sorted(attacks_a & attacks_b, key=str)
    if not paired_attacks:
        raise ValueError("No attacks contain both method evaluation columns.")

    attack_a = []
    attack_b = []
    a_only_runs = 0
    b_only_runs = 0
    paired_run_count = 0
    paired_seed_ids = set()
    for key in paired_attacks:
        seeds_a = set(grouped_a[key])
        seeds_b = set(grouped_b[key])
        if seeds_a != seeds_b:
            raise ValueError(
                f"Inconsistent seed coverage for attack {key}: "
                f"{column_a}={sorted(seeds_a, key=str)}, "
                f"{column_b}={sorted(seeds_b, key=str)}."
            )
        if not seeds_a:
            raise ValueError(f"Attack {key} has no valid seed observations.")
        paired_run_count += len(seeds_a)
        paired_seed_ids.update(seeds_a)
        seed_results_a = {
            seed_id: float(np.mean(grouped_a[key][seed_id]))
            for seed_id in sorted(seeds_a, key=str)
        }
        seed_results_b = {
            seed_id: float(np.mean(grouped_b[key][seed_id]))
            for seed_id in sorted(seeds_b, key=str)
        }
        attack_a.append(float(np.mean(list(seed_results_a.values()))))
        attack_b.append(float(np.mean(list(seed_results_b.values()))))
        a_only_runs += sum(
            result_a == 1.0 and seed_results_b[seed_id] < 1.0
            for seed_id, result_a in seed_results_a.items()
        )
        b_only_runs += sum(
            result_b == 1.0 and seed_results_a[seed_id] < 1.0
            for seed_id, result_b in seed_results_b.items()
        )

    attack_a = np.asarray(attack_a, dtype=float)
    attack_b = np.asarray(attack_b, dtype=float)
    if attack_a.size == 0:
        raise ValueError("No complete paired attacks remain for bootstrap.")

    point_difference = 100.0 * float(np.mean(attack_a - attack_b))
    if np.isclose(point_difference, 0.0, atol=1e-12):
        point_difference = 0.0
    rng = np.random.default_rng(seed)
    differences = np.empty(n_resamples, dtype=float)
    for index in range(n_resamples):
        sampled = rng.integers(0, len(attack_a), size=len(attack_a))
        differences[index] = 100.0 * float(np.mean(attack_a[sampled] - attack_b[sampled]))
    differences[np.isclose(differences, 0.0, atol=1e-12)] = 0.0
    lower, upper = np.quantile(differences, [0.025, 0.975])

    return {
        "method_a": method_a,
        "method_b": method_b,
        "metric": metric,
        "timing": timing,
        "point_difference_pct": point_difference,
        "ci95": [float(lower), float(upper)],
        "ci95_lower_pct": float(lower),
        "ci95_upper_pct": float(upper),
        "a_only": int(a_only_runs),
        "b_only": int(b_only_runs),
        "n_attacks": int(len(attack_a)),
        "n_seeds": int(len(paired_seed_ids)),
        "n_paired_runs": int(paired_run_count),
        "n_unpaired_attacks_a": int(len(attacks_a - attacks_b)),
        "n_unpaired_attacks_b": int(len(attacks_b - attacks_a)),
        "n_resamples": int(n_resamples),
        "seed": int(seed),
    }


def summarise(
    records: Sequence[Mapping[str, Any]],
    attacks: pd.DataFrame,
    n_bootstrap_resamples: int = 10000,
    bootstrap_seed: int = 20261203,
) -> dict[str, Any]:
    """Mean and standard deviation over seeds, per timing; plus random-guess baselines."""
    seeds = sorted({r["seed"] for r in records})
    n_candidates = max(r.get("n_candidates", 0) for r in records)
    summary: dict[str, Any] = {"seeds": seeds, "n_candidates": n_candidates, "timing": {}}
    for timing in ("oracle", "detector"):
        rows = [r for r in records if r["timing"] == timing]
        block = {"attack_runs": len(rows), "detected_runs": sum(r["detected"] for r in rows), "methods": {}}
        for method in METHODS:
            stats = {}
            for metric in ("top1", "top3", "lenient_top1", "lenient_top3"):
                per_seed = [
                    100.0 * np.mean([bool(r[f"{method}_{metric}"]) for r in rows if r["seed"] == s])
                    for s in seeds
                ]
                stats[metric] = {"mean": float(np.mean(per_seed)),
                                 "std": float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else 0.0}
            for kind in ("Actuator", "Spoof"):
                subset = [r for r in rows if kind in r["attack_type"]]
                for metric in ("top1", "top3"):
                    stats[f"{metric}_{kind.lower()}"] = 100.0 * np.mean(
                        [bool(r[f"{method}_{metric}"]) for r in subset]
                    )
            block["methods"][method] = stats
        summary["timing"][timing] = block
    sizes = [len(attacked_components(a)) for a in attacks.itertuples(index=False)]
    k = n_candidates
    summary["random_guess_pct"] = {
        "top1": 100.0 / k, "top3": 300.0 / k,
        "lenient_top1": 100.0 * float(np.mean([s / k for s in sizes])),
        "lenient_top3": 100.0 * float(np.mean([1 - comb(k - s, 3) / comb(k, 3) for s in sizes])),
    }
    bootstrap = {
        "n_resamples": n_bootstrap_resamples,
        "seed": bootstrap_seed,
        "unit": "attack_id paired across random seeds; each attack's seed outcomes are averaged first",
        "comparisons": {},
    }
    comparison_pairs = (
        ("E_vs_B", "E_hydraulic_signature", "B_shap_direct_no_graph"),
    )
    for comparison, method_a, method_b in comparison_pairs:
        bootstrap["comparisons"][comparison] = {}
        for timing in ("oracle", "detector"):
            bootstrap["comparisons"][comparison][timing] = {}
            for metric in ("top1", "top3"):
                try:
                    bootstrap["comparisons"][comparison][timing][metric] = paired_attack_bootstrap(
                        records,
                        method_a,
                        method_b,
                        metric=metric,
                        timing=timing,
                        n_resamples=n_bootstrap_resamples,
                        seed=bootstrap_seed,
                    )
                except (KeyError, ValueError) as exc:
                    bootstrap["comparisons"][comparison][timing][metric] = {
                        "method_a": method_a,
                        "method_b": method_b,
                        "metric": metric,
                        "timing": timing,
                        "status": "unavailable",
                        "reason": str(exc),
                    }
    summary["bootstrap"] = bootstrap
    return summary


def results_table(summary: Mapping[str, Any], timing: str = "oracle") -> pd.DataFrame:
    """Summary table (mean ± sd over seeds, %)."""
    rows = []
    for method, stats in summary["timing"][timing]["methods"].items():
        fmt = lambda m: f"{stats[m]['mean']:.1f} ± {stats[m]['std']:.1f}"
        rows.append({"method": method, "top1": fmt("top1"), "top3": fmt("top3"),
                     "lenient_top1": fmt("lenient_top1"), "lenient_top3": fmt("lenient_top3"),
                     "top1_actuator": round(stats["top1_actuator"], 1),
                     "top3_actuator": round(stats["top3_actuator"], 1),
                     "top1_concealment": round(stats["top1_spoof"], 1),
                     "top3_concealment": round(stats["top3_spoof"], 1)})
    r = summary["random_guess_pct"]
    rows.append({"method": "random_guess", "top1": f"{r['top1']:.1f}", "top3": f"{r['top3']:.1f}",
                 "lenient_top1": f"{r['lenient_top1']:.1f}", "lenient_top3": f"{r['lenient_top3']:.1f}",
                 "top1_actuator": None, "top3_actuator": None,
                 "top1_concealment": None, "top3_concealment": None})
    return pd.DataFrame(rows)


def method_e_comparison_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    """Return R4: strict SHAP-vs-signature accuracy and concealment performance."""
    rows = []
    for timing in ("oracle", "detector"):
        methods = summary["timing"][timing]["methods"]
        for method in (
            "B_shap_direct_no_graph",
            "E_hydraulic_signature",
            "E2_signature_own_masked",
        ):
            stats = methods[method]
            rows.append({
                "timing": timing,
                "method": method,
                "top1": f"{stats['top1']['mean']:.1f} ± {stats['top1']['std']:.1f}",
                "top3": f"{stats['top3']['mean']:.1f} ± {stats['top3']['std']:.1f}",
                "concealment_top1": round(stats["top1_spoof"], 1),
                "concealment_top3": round(stats["top3_spoof"], 1),
            })
    return pd.DataFrame(rows)


def bootstrap_comparison_table(summary: Mapping[str, Any]) -> pd.DataFrame:
    """Flatten paired attack bootstrap comparisons for CSV reporting."""
    rows = []
    bootstrap = summary.get("bootstrap", {})
    comparisons = bootstrap.get("comparisons", {})
    for comparison, timings in comparisons.items():
        for timing, metrics in timings.items():
            for metric, result in metrics.items():
                rows.append({
                    "comparison": comparison,
                    "timing": timing,
                    "metric": metric,
                    "method_a": result.get("method_a"),
                    "method_b": result.get("method_b"),
                    "point_difference_pct": result.get("point_difference_pct"),
                    "ci95_lower_pct": result.get("ci95_lower_pct"),
                    "ci95_upper_pct": result.get("ci95_upper_pct"),
                    "a_only": result.get("a_only"),
                    "b_only": result.get("b_only"),
                    "n_attacks": result.get("n_attacks"),
                    "n_seeds": result.get("n_seeds"),
                    "n_paired_runs": result.get("n_paired_runs"),
                    "n_unpaired_attacks_a": result.get("n_unpaired_attacks_a"),
                    "n_unpaired_attacks_b": result.get("n_unpaired_attacks_b"),
                    "n_resamples": bootstrap.get("n_resamples"),
                    "bootstrap_seed": bootstrap.get("seed"),
                    "status": result.get("status", "available"),
                    "reason": result.get("reason", ""),
                })
    return pd.DataFrame(rows)
