"""Time-aligned WNTR simulation matching for asset localization."""
from __future__ import annotations

import copy
from typing import Any

import numpy as np
import pandas as pd
import wntr

from src.root_cause.sensitivity_signatures import (
    _apply_asset_fault,
    candidate_asset_labels,
)

OBSERVATION_BEFORE_HOURS = 6
OBSERVATION_AFTER_HOURS = 12
WINDOW_HOURS = OBSERVATION_BEFORE_HOURS + OBSERVATION_AFTER_HOURS + 1
TANK_THRESHOLD_SHIFT_METRES = 1.0
FLOW_TO_LITRES_PER_SECOND = 1000.0


def _apply_tank_threshold_mode(network: Any, tank_id: str, mode: str) -> None:
    tank = network.get_node(tank_id)
    changed = False
    for control_name in network.control_name_list:
        control = network.get_control(control_name)
        condition = getattr(control, "_condition", None)
        source = getattr(condition, "_source_obj", None)
        if getattr(source, "name", None) != tank_id:
            continue
        relation = getattr(getattr(condition, "_relation", None), "name", "")
        threshold = float(condition._threshold)
        if mode == "raise_low_thresholds" and relation in {"lt", "le"}:
            condition._threshold = min(
                float(tank.max_level),
                threshold + TANK_THRESHOLD_SHIFT_METRES,
            )
            changed = True
        elif mode == "lower_high_thresholds" and relation in {"gt", "ge"}:
            condition._threshold = max(
                float(tank.min_level),
                threshold - TANK_THRESHOLD_SHIFT_METRES,
            )
            changed = True

    if not changed:
        direction = 1.0 if mode == "raise_low_thresholds" else -1.0
        tank.init_level = float(
            np.clip(
                float(tank.init_level) + direction * TANK_THRESHOLD_SHIFT_METRES,
                float(tank.min_level),
                float(tank.max_level),
            )
        )


def _apply_candidate_mode(network: Any, asset: str, mode: str) -> None:
    asset_type, asset_id = asset.split(" ", maxsplit=1)
    if asset_type == "Tank":
        _apply_tank_threshold_mode(network, asset_id, mode)
    else:
        _apply_asset_fault(network, asset_type, asset_id, mode)


def _candidate_modes(asset: str) -> tuple[str, str]:
    asset_type = asset.split(" ", maxsplit=1)[0]
    if asset_type == "Pump":
        return ("force_on", "force_off")
    if asset_type == "Valve":
        return ("force_open", "force_closed")
    return ("raise_low_thresholds", "lower_high_thresholds")


def _configure_observation_window(
    network: Any,
    observation: pd.DataFrame,
    sensors: list[str],
    start_position: int,
    pattern_start_hour: int,
) -> None:
    initial = observation.iloc[start_position]
    for tank_id in network.tank_name_list:
        tank = network.get_node(tank_id)
        level = float(initial[f"L_{tank_id}"])
        tank.init_level = float(
            np.clip(level, float(tank.min_level), float(tank.max_level))
        )

    network.options.time.duration = (
        OBSERVATION_BEFORE_HOURS + OBSERVATION_AFTER_HOURS
    ) * 3600
    network.options.time.hydraulic_timestep = 900
    network.options.time.report_timestep = 3600
    network.options.time.start_clocktime = float((pattern_start_hour % 24) * 3600)
    network.options.time.pattern_start = float(pattern_start_hour * 3600)
    network.options.hydraulic.demand_model = "PDA"
    network.options.hydraulic.minimum_pressure = 0.0
    network.options.hydraulic.required_pressure = 20.0


def _simulation_frame(network: Any, results: Any, sensors: list[str]) -> np.ndarray:
    values = []
    for sensor in sensors:
        if sensor.startswith("P_"):
            series = results.node["pressure"][sensor[2:]]
        elif sensor.startswith("L_"):
            tank = network.get_node(sensor[2:])
            series = results.node["head"][sensor[2:]] - float(tank.elevation)
        elif sensor.startswith("F_"):
            series = results.link["flowrate"][sensor[2:]] * FLOW_TO_LITRES_PER_SECOND
        elif sensor.startswith("S_"):
            series = results.link["status"][sensor[2:]]
        else:
            raise ValueError(f"Unsupported BATADAL sensor channel: {sensor}")
        values.append(np.asarray(series, dtype=float))

    frame = np.column_stack(values)
    if frame.shape != (WINDOW_HOURS, len(sensors)):
        raise ValueError(
            f"Expected a {WINDOW_HOURS}-hour simulation, received shape {frame.shape}."
        )
    if not np.isfinite(frame).all():
        raise ValueError("Hydraulic simulation produced non-finite sensor values.")
    return frame


def normalized_rmse(
    simulated: np.ndarray,
    observed: np.ndarray,
    sigma: np.ndarray,
    excluded_indices: set[int] | None = None,
) -> float:
    """Mean per-sensor RMSE divided by Dataset03 standard deviation."""
    simulated = np.asarray(simulated, dtype=float)
    observed = np.asarray(observed, dtype=float)
    sigma = np.asarray(sigma, dtype=float)
    if simulated.shape != observed.shape or simulated.ndim != 2:
        raise ValueError("Simulated and observed arrays must have the same 2D shape.")
    if sigma.shape != (simulated.shape[1],):
        raise ValueError("One calibration standard deviation is required per sensor.")
    keep = np.isfinite(sigma) & (sigma > 0)
    for index in excluded_indices or set():
        if index < 0 or index >= len(keep):
            raise ValueError(f"Excluded sensor index is out of range: {index}.")
        keep[index] = False
    if not keep.any():
        raise ValueError("No finite, positive calibration scales remain for scoring.")
    if not np.isfinite(simulated[:, keep]).all() or not np.isfinite(observed[:, keep]).all():
        raise ValueError("Scored sensor values must be finite.")
    per_sensor_rmse = np.sqrt(np.mean((simulated[:, keep] - observed[:, keep]) ** 2, axis=0))
    return float(np.mean(per_sensor_rmse / sigma[keep]))


def simulate_no_fault(
    base_network: Any,
    observation: pd.DataFrame,
    sensors: list[str],
    sigma: np.ndarray,
    window_start_position: int,
    pattern_start_hour: int,
) -> dict[str, Any]:
    """Score one no-fault simulation against an observed window."""
    expected_columns = set(sensors) | {"DATETIME"}
    if not expected_columns.issubset(observation.columns):
        raise ValueError("Observation is missing one or more required sensor columns.")
    if window_start_position < 0 or (
        window_start_position + WINDOW_HOURS > len(observation)
    ):
        raise ValueError("Observation does not contain the complete matching window.")
    observed = observation.iloc[
        window_start_position:window_start_position + WINDOW_HOURS
    ][sensors].to_numpy(dtype=float)
    if not np.isfinite(observed).all():
        raise ValueError("Observed matching window must contain finite sensor values.")
    network = copy.deepcopy(base_network)
    _configure_observation_window(
        network,
        observation,
        sensors,
        window_start_position,
        pattern_start_hour,
    )
    results = wntr.sim.EpanetSimulator(network).run_sim()
    simulated = _simulation_frame(network, results, sensors)
    return {
        "score": normalized_rmse(simulated, observed, sigma),
        "simulated": simulated,
        "observed": observed,
    }


def simulate_and_rank(
    base_network: Any,
    observation: pd.DataFrame,
    sensors: list[str],
    sigma: np.ndarray,
    window_start_position: int,
    pattern_start_hour: int,
) -> dict[str, Any]:
    """Run a no-fault baseline and every declared asset/mode candidate."""
    expected_columns = set(sensors) | {"DATETIME"}
    if not expected_columns.issubset(observation.columns):
        raise ValueError("Observation is missing one or more required sensor columns.")
    if window_start_position < 0 or (
        window_start_position + WINDOW_HOURS > len(observation)
    ):
        raise ValueError("Observation does not contain the complete matching window.")

    observed = observation.iloc[
        window_start_position:window_start_position + WINDOW_HOURS
    ][sensors].to_numpy(dtype=float)
    if observed.shape != (WINDOW_HOURS, len(sensors)) or not np.isfinite(observed).all():
        raise ValueError("Observed matching window must contain finite sensor values.")

    base = copy.deepcopy(base_network)
    _configure_observation_window(
        base,
        observation,
        sensors,
        window_start_position,
        pattern_start_hour,
    )
    failures: list[dict[str, str]] = []

    def run(candidate_network: Any, candidate: str, mode: str | None) -> np.ndarray | None:
        try:
            results = wntr.sim.EpanetSimulator(candidate_network).run_sim()
            return _simulation_frame(candidate_network, results, sensors)
        except Exception as error:
            failures.append({
                "candidate": candidate,
                "mode": mode or "no_fault",
                "error": f"{type(error).__name__}: {error}",
            })
            return None

    no_fault_frame = run(copy.deepcopy(base), "no_fault", None)
    no_fault_score = (
        normalized_rmse(no_fault_frame, observed, sigma)
        if no_fault_frame is not None
        else None
    )
    candidate_rows = []
    for asset in candidate_asset_labels(base):
        mode_scores: dict[str, float | None] = {}
        for mode in _candidate_modes(asset):
            candidate_network = copy.deepcopy(base)
            _apply_candidate_mode(candidate_network, asset, mode)
            simulated = run(candidate_network, asset, mode)
            mode_scores[mode] = (
                normalized_rmse(simulated, observed, sigma)
                if simulated is not None
                else None
            )

        if asset.startswith("Tank "):
            tank_id = asset.split(" ", maxsplit=1)[1]
            sensor_index = sensors.index(f"L_{tank_id}")
            if no_fault_frame is None:
                mode_scores["sensor_concealment"] = None
            else:
                mode_scores["sensor_concealment"] = normalized_rmse(
                    no_fault_frame,
                    observed,
                    sigma,
                    excluded_indices={sensor_index},
                )

        valid_scores = [score for score in mode_scores.values() if score is not None]
        candidate_rows.append({
            "asset": asset,
            "mode_scores": mode_scores,
            "score": min(valid_scores) if valid_scores else None,
        })

    candidate_rows.sort(
        key=lambda row: (
            row["score"] is None,
            row["score"] if row["score"] is not None else float("inf"),
            row["asset"],
        )
    )
    return {
        "no_fault_score": no_fault_score,
        "ranking": candidate_rows,
        "failures": failures,
        "simulation_count": 1 + sum(len(_candidate_modes(asset)) for asset in candidate_asset_labels(base)),
    }
