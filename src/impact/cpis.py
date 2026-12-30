"""Configurable Cyber-Physical Impact Score factors and severity categories."""

from __future__ import annotations

import argparse
import ast
import copy
import json
import math
import re
from collections.abc import Iterable, Mapping
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import wntr
from scipy.stats import kendalltau, spearmanr
from wntr.network.controls import Comparison, Control, ControlAction, ControlPriority, SimTimeCondition
from wntr.epanet.exceptions import EpanetException

from src.network.ctown_loader import load_ctown_network
from src.network.graph_builder import build_network_graph
from src.network.zoning import assign_zones


CPIS_FACTOR_NAMES = (
    "pressure_impact",
    "flow_impact",
    "service_disruption",
    "affected_zone_fraction",
)
DEFAULT_IMPACT_CONFIG = {
    "weights": {
        "pressure_impact": 0.30,
        "flow_impact": 0.30,
        "service_disruption": 0.25,
        "affected_zone_fraction": 0.15,
    },
    "severity_thresholds": {"low": 0.25, "moderate": 0.50, "high": 0.75},
    "asset_criticality": {"pressure": 0.55, "tank": 0.75, "flow": 0.85, "status": 0.90},
}
UNMET_DEMAND_RATE_EPSILON_M3_S = 1e-9


def read_affected_zone_fraction(
    values: Mapping[str, Any],
    key_prefix: str = "",
) -> Any:
    """Read the renamed factor, falling back to the legacy key in saved data."""
    value = values.get(f"{key_prefix}affected_zone_fraction")
    if value is not None and not pd.isna(value):
        return value
    return values.get(f"{key_prefix}infrastructure_criticality")


def _saturate(value: float, reference: float) -> float:
    value = max(0.0, float(value))
    return value / (value + reference) if value > 0 else 0.0


def parse_dominant_sensor_scores(summary: str) -> dict[str, float]:
    """Parse saved `sensor (type): residualx` episode summaries."""
    scores = {}
    number = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?"
    for entry in str(summary).split(";"):
        match = re.match(rf"\s*([^\s]+)\s+\([^)]*\):\s*({number})x\s*$", entry)
        if match:
            scores[match.group(1)] = float(match.group(2))
    return scores


def derive_episode_impact_factors(
    sensor_scores: Mapping[str, float],
    duration_hours: float,
    threshold: float,
    impact_config: Mapping[str, Any] | None = None,
) -> dict[str, float]:
    """Derive bounded pressure, flow, service and asset-criticality factors.

    Residuals are the episode-average sensor-normalized scores. Service
    disruption is estimated from episode duration and active sensor classes;
    it is a proxy because BATADAL provides no measured service-outage labels.
    Infrastructure criticality uses the configured sensor-class criticality
    prior, also provisional until a utility asset criticality inventory exists.
    """
    config = {**DEFAULT_IMPACT_CONFIG, **(impact_config or {})}
    criticality = {**DEFAULT_IMPACT_CONFIG["asset_criticality"], **config.get("asset_criticality", {})}
    if not math.isfinite(float(threshold)) or threshold <= 0:
        raise ValueError("threshold must be finite and greater than zero.")
    if not math.isfinite(float(duration_hours)) or duration_hours < 0:
        raise ValueError("duration_hours must be finite and nonnegative.")

    groups: dict[str, list[float]] = {name: [] for name in ("pressure", "tank", "flow", "status")}
    for sensor, raw_score in sensor_scores.items():
        score = float(raw_score)
        if not math.isfinite(score):
            raise ValueError(f"Sensor residual score must be finite: {sensor}")
        if sensor.startswith("P_"):
            groups["pressure"].append(max(0.0, score))
        elif sensor.startswith("L_"):
            groups["tank"].append(max(0.0, score))
        elif sensor.startswith("F_"):
            groups["flow"].append(max(0.0, score))
        elif sensor.startswith("S_"):
            groups["status"].append(max(0.0, score))

    group_means = {
        group: sum(values) / len(values) if values else 0.0
        for group, values in groups.items()
    }
    pressure_impact = _saturate(group_means["pressure"], threshold)
    flow_impact = _saturate(group_means["flow"], threshold)

    active_groups = sum(value >= threshold for value in group_means.values())
    sensor_class_coverage = active_groups / len(group_means)
    duration_factor = float(duration_hours) / (float(duration_hours) + 24.0)
    service_disruption = 0.6 * duration_factor + 0.4 * sensor_class_coverage

    asset_scores = []
    for group, values in groups.items():
        class_criticality = float(criticality.get(group, 0.0))
        if not 0.0 <= class_criticality <= 1.0:
            raise ValueError(f"asset_criticality.{group} must be between zero and one.")
        for value in values:
            if value >= threshold:
                asset_scores.append(class_criticality * _saturate(value, threshold))
    affected_zone_fraction = sum(asset_scores) / len(asset_scores) if asset_scores else 0.0

    return {
        "pressure_impact": pressure_impact,
        "flow_impact": flow_impact,
        "service_disruption": service_disruption,
        "affected_zone_fraction": affected_zone_fraction,
    }


def count_topology_nodes(value: object) -> int:
    """Count distinct mapped topology nodes from a CSV list or iterable."""
    nodes = value
    if isinstance(nodes, str):
        try:
            nodes = ast.literal_eval(nodes)
        except (SyntaxError, ValueError):
            nodes = nodes.split(";")

    if not isinstance(nodes, Iterable) or isinstance(nodes, (bytes, dict)):
        return 0

    return len({str(node).strip() for node in nodes if str(node).strip()})


def calculate_cpis(
    impact_factors: Mapping[str, float],
    impact_config: Mapping[str, Any] | None = None,
) -> dict[str, float | str]:
    """Compute weighted CPIS and roadmap severity category from four factors."""
    config = {**DEFAULT_IMPACT_CONFIG, **(impact_config or {})}
    weights = {**DEFAULT_IMPACT_CONFIG["weights"], **config.get("weights", {})}
    thresholds = {**DEFAULT_IMPACT_CONFIG["severity_thresholds"], **config.get("severity_thresholds", {})}
    if set(impact_factors) != set(CPIS_FACTOR_NAMES):
        raise ValueError(f"impact_factors must contain exactly: {', '.join(CPIS_FACTOR_NAMES)}.")

    normalized_weights = {name: float(weights[name]) for name in CPIS_FACTOR_NAMES}
    if any(not math.isfinite(value) or value < 0 for value in normalized_weights.values()):
        raise ValueError("CPIS weights must be finite and nonnegative.")
    weight_total = sum(normalized_weights.values())
    if weight_total <= 0:
        raise ValueError("At least one CPIS weight must be greater than zero.")
    normalized_weights = {name: value / weight_total for name, value in normalized_weights.items()}

    factors = {name: float(impact_factors[name]) for name in CPIS_FACTOR_NAMES}
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in factors.values()):
        raise ValueError("Every CPIS impact factor must be finite and between zero and one.")

    severity_cutoffs = [float(thresholds[key]) for key in ("low", "moderate", "high")]
    if any(not math.isfinite(value) or not 0.0 <= value <= 1.0 for value in severity_cutoffs):
        raise ValueError("CPIS severity thresholds must be between zero and one.")
    if severity_cutoffs != sorted(severity_cutoffs):
        raise ValueError("CPIS severity thresholds must be ordered low <= moderate <= high.")

    score = sum(factors[name] * normalized_weights[name] for name in CPIS_FACTOR_NAMES)
    if score < severity_cutoffs[0]:
        category = "Low"
    elif score < severity_cutoffs[1]:
        category = "Moderate"
    elif score < severity_cutoffs[2]:
        category = "High"
    else:
        category = "Critical"

    return {
        "cpis_score": round(score, 4),
        "cpis_severity": category,
        **{f"cpis_{name}": round(value, 4) for name, value in factors.items()},
    }


def _configure_pda(network: Any, duration_hours: int, timestep_minutes: int = 15) -> None:
    network.options.time.duration = int(duration_hours) * 3600
    network.options.time.hydraulic_timestep = int(timestep_minutes) * 60
    network.options.time.report_timestep = int(timestep_minutes) * 60
    network.options.hydraulic.demand_model = "PDA"
    network.options.hydraulic.minimum_pressure = 0.0
    network.options.hydraulic.required_pressure = 20.0


def _remove_link_controls(network: Any, link_id: str) -> None:
    for name in list(network.control_name_list):
        control = network.get_control(name)
        actions = list(getattr(control, "_then_actions", ())) + list(getattr(control, "_else_actions", ()))
        if any(getattr(getattr(action, "_target_obj", None), "name", None) == link_id for action in actions):
            network.remove_control(name)


def _attack_sensors(attack: Any) -> set[str]:
    return {
        sensor.strip()
        for sensor in str(getattr(attack, "affected_sensors", "") or "").split(";")
        if sensor.strip()
    }


def _is_sensor_driven_plc_attack(attack: Any) -> bool:
    attack_type = str(attack.attack_type).lower()
    return (
        str(attack.component_type).lower() == "tank"
        and any(token in attack_type for token in ("conceal", "spoof", "threshold"))
    )


def _attack_simulation_status(replay_info: Mapping[str, Any]) -> str:
    if replay_info.get("simulation_mechanism") == "original_controls_no_observed_actuator_status":
        return "not_simulated"
    return "simulated"


def _link_status(value: Any) -> Any:
    open_status = wntr.network.LinkStatus.Open
    closed_status = wntr.network.LinkStatus.Closed
    if value == open_status or str(value).strip().lower() in {"open", "1", "1.0"}:
        return open_status
    if value == closed_status or str(value).strip().lower() in {"closed", "0", "0.0"}:
        return closed_status
    if isinstance(value, (int, float, np.number)) and math.isfinite(float(value)):
        if float(value) >= 0.5:
            return open_status
        return closed_status
    raise ValueError(f"Unrecognized actuator status value: {value!r}")


def _status_name(value: Any) -> str:
    return "OPEN" if _link_status(value) == wntr.network.LinkStatus.Open else "CLOSED"


def _comparison_matches(condition: Any, value: float) -> bool:
    threshold = float(condition._threshold)
    relation = getattr(condition._relation, "name", str(condition._relation)).lower()
    if relation == "lt":
        return value < threshold
    if relation == "le":
        return value <= threshold
    if relation == "gt":
        return value > threshold
    if relation == "ge":
        return value >= threshold
    if relation == "eq":
        return value == threshold
    if relation == "ne":
        return value != threshold
    raise ValueError(f"Unsupported PLC comparison {relation!r}.")


def _tank_control_rules(network: Any, tank_id: str) -> dict[str, list[dict[str, Any]]]:
    """Return original tank-level rules grouped by the link whose status they control."""
    rules: dict[str, list[dict[str, Any]]] = {}
    for rule_name in list(network.control_name_list):
        control = network.get_control(rule_name)
        condition = getattr(control, "_condition", None)
        source = getattr(condition, "_source_obj", None)
        if (
            getattr(source, "name", None) != tank_id
            or getattr(condition, "_source_attr", None) != "level"
            or not hasattr(condition, "_threshold")
        ):
            continue
        actions = list(getattr(control, "_then_actions", ()))
        for action in actions:
            target = getattr(action, "_target_obj", None)
            if target is None or getattr(action, "_attribute", None) != "status":
                continue
            rules.setdefault(target.name, []).append({
                "name": rule_name,
                "condition": condition,
                "action_status": _link_status(action._value),
                "threshold": float(condition._threshold),
                "comparison": str(condition._relation.name),
            })
    return rules


def _control_mapping_rows(network: Any, attack: Any) -> list[dict[str, Any]]:
    rows = []
    for sensor in sorted(sensor for sensor in _attack_sensors(attack) if sensor.startswith("L_")):
        tank_id = sensor[2:]
        if tank_id not in network.node_name_list:
            continue
        controls = _tank_control_rules(network, tank_id)
        if not controls:
            rows.append({
                "attack_id": int(attack.attack_id),
                "attacked_sensor": sensor,
                "tank_id": tank_id,
                "rule_name": None,
                "rule_condition": None,
                "actuator_id": None,
                "controlled_state": None,
                "affected_network_component": None,
                "mapping_status": "no CTOWN control reads this tank level",
            })
            continue
        for actuator_id, rules in sorted(controls.items()):
            link = network.get_link(actuator_id)
            for rule in rules:
                condition = rule["condition"]
                rows.append({
                    "attack_id": int(attack.attack_id),
                    "attacked_sensor": sensor,
                    "tank_id": tank_id,
                    "rule_name": rule["name"],
                    "rule_condition": (
                        f"{tank_id}.level {condition._relation.name} {rule['threshold']:g}"
                    ),
                    "actuator_id": actuator_id,
                    "controlled_state": _status_name(rule["action_status"]),
                    "affected_network_component": {
                        "link_id": actuator_id,
                        "start_node": getattr(link, "start_node_name", None),
                        "end_node": getattr(link, "end_node_name", None),
                    },
                    "mapping_status": "mapped",
                })
    return rows


def _last_pre_attack_value(
    source_frame: pd.DataFrame,
    sensor: str,
    start_time: pd.Timestamp,
) -> float | None:
    if sensor not in source_frame:
        return None
    rows = source_frame.loc[
        source_frame["DATETIME"] < start_time, ["DATETIME", sensor]
    ].sort_values("DATETIME")
    values = pd.to_numeric(rows[sensor], errors="coerce").dropna()
    if values.empty:
        return None
    value = float(values.iloc[-1])
    if not math.isfinite(value):
        raise ValueError(f"Non-finite pre-attack value for {sensor} at {start_time}.")
    return value


def _initialize_paired_initial_state(
    network: Any,
    attack: Any,
    source_frame: pd.DataFrame,
    start_time: pd.Timestamp,
) -> dict[str, Any]:
    """Initialize both paired runs from pre-attack telemetry, never spoofed in-window values."""
    sensors = _attack_sensors(attack)
    level_sensors = {sensor for sensor in sensors if sensor.startswith("L_")}
    if str(attack.component_type).lower() == "tank":
        level_sensors.add(f"L_{attack.target_component}")

    links_to_initialize = {
        sensor[2:]
        for sensor in sensors
        if sensor.startswith("S_") and sensor[2:] in network.link_name_list
    }
    for sensor in level_sensors:
        tank_id = sensor[2:]
        if tank_id in network.tank_name_list:
            links_to_initialize.update(_tank_control_rules(network, tank_id))

    initialized_tanks = {}
    for sensor in sorted(level_sensors):
        tank_id = sensor[2:]
        if tank_id not in network.tank_name_list:
            continue
        value = _last_pre_attack_value(source_frame, sensor, start_time)
        if value is None:
            initialized_tanks[tank_id] = {
                "sensor": sensor,
                "source": "CTOWN.INP initial level; no valid pre-attack reading",
                "initial_level_m": float(network.get_node(tank_id).init_level),
            }
            continue
        tank = network.get_node(tank_id)
        if value < float(tank.min_level) - 1e-6 or value > float(tank.max_level) + 1e-6:
            raise ValueError(
                f"Pre-attack level {value} for {sensor} is outside "
                f"[{tank.min_level}, {tank.max_level}]."
            )
        tank.init_level = float(np.clip(value, float(tank.min_level), float(tank.max_level)))
        initialized_tanks[tank_id] = {
            "sensor": sensor,
            "source": "last valid sensor reading strictly before attack start",
            "initial_level_m": float(tank.init_level),
        }

    initialized_links = {}
    for link_id in sorted(links_to_initialize):
        sensor = f"S_{link_id}"
        value = _last_pre_attack_value(source_frame, sensor, start_time)
        if value is None:
            initialized_links[link_id] = {
                "sensor": sensor,
                "source": "CTOWN.INP initial status; no valid pre-attack reading",
                "initial_status": _status_name(network.get_link(link_id).initial_status),
            }
            continue
        if not 0.0 <= value <= 1.0:
            raise ValueError(f"Pre-attack status {value} for {sensor} is outside [0, 1].")
        network.get_link(link_id).initial_status = _link_status(value)
        initialized_links[link_id] = {
            "sensor": sensor,
            "source": "last valid status reading strictly before attack start",
            "initial_status": _status_name(value),
        }
    return {"tank_levels": initialized_tanks, "actuator_statuses": initialized_links}


def _apply_spoofed_plc_replay(
    network: Any,
    attack: Any,
    source_frame: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    control_source_network: Any | None = None,
) -> dict[str, Any]:
    """Replay hourly PLC status decisions from the recorded spoofed tank readings."""
    rule_network = control_source_network if control_source_network is not None else network
    sensors = sorted(sensor for sensor in _attack_sensors(attack) if sensor.startswith("L_"))
    if not sensors and str(attack.component_type).lower() == "tank":
        sensors = [f"L_{attack.target_component}"]

    rules_by_link: dict[str, list[dict[str, Any]]] = {}
    sensor_by_link: dict[str, str] = {}
    mapping = _control_mapping_rows(rule_network, attack)
    for sensor in sensors:
        tank_id = sensor[2:]
        for link_id, rules in _tank_control_rules(rule_network, tank_id).items():
            if link_id in sensor_by_link and sensor_by_link[link_id] != sensor:
                raise ValueError(
                    f"Actuator {link_id} is controlled by multiple spoofed sensors in attack "
                    f"{attack.attack_id}; an explicit PLC rule evaluation order is required."
                )
            sensor_by_link[link_id] = sensor
            rules_by_link[link_id] = rules

    actuator_replays = []
    for link_id, rules in sorted(rules_by_link.items()):
        sensor = sensor_by_link[link_id]
        if sensor not in source_frame:
            raise ValueError(f"Attack {attack.attack_id} lacks required spoofed sensor {sensor}.")
        series = source_frame.loc[
            source_frame["DATETIME"].between(start_time, end_time), ["DATETIME", sensor]
        ].sort_values("DATETIME")
        if series.empty or series["DATETIME"].iloc[0] != start_time:
            raise ValueError(
                f"Attack {attack.attack_id} has no spoofed {sensor} reading at its start time."
            )
        if series["DATETIME"].iloc[-1] != end_time:
            raise ValueError(
                f"Attack {attack.attack_id} has no spoofed {sensor} reading at its end time."
            )
        if series["DATETIME"].duplicated().any():
            raise ValueError(f"Attack {attack.attack_id} has duplicate timestamps for {sensor}.")
        time_deltas = series["DATETIME"].diff().dropna().dt.total_seconds().to_numpy()
        if len(time_deltas) and not np.allclose(time_deltas, 3600.0):
            raise ValueError(f"Attack {attack.attack_id} has non-hourly readings for {sensor}.")
        values = pd.to_numeric(series[sensor], errors="coerce").to_numpy(dtype=float)
        if not np.isfinite(values).all():
            raise ValueError(f"Attack {attack.attack_id} has missing or invalid readings for {sensor}.")

        link = network.get_link(link_id)
        initial_status = _link_status(link.initial_status)
        _remove_link_controls(network, link_id)
        decisions = []
        prior_decision = initial_status
        for row_index, (timestamp, observed_value) in enumerate(
            zip(series["DATETIME"], values)
        ):
            fired_rules = [
                rule for rule in rules
                if _comparison_matches(rule["condition"], float(observed_value))
            ]
            fired_states = {_status_name(rule["action_status"]) for rule in fired_rules}
            if len(fired_states) > 1:
                raise ValueError(
                    f"Conflicting original PLC rules for actuator {link_id} at {timestamp}."
                )
            decision = (
                fired_rules[-1]["action_status"]
                if fired_rules
                else prior_decision
            )
            if row_index == 0:
                link.initial_status = decision
            elif decision != prior_decision:
                elapsed = float((timestamp - start_time).total_seconds())
                event = Control(
                    SimTimeCondition(network, Comparison.ge, elapsed),
                    ControlAction(link, "status", decision),
                    priority=ControlPriority.high,
                )
                network.add_control(f"spoofed_plc_{link_id}_{int(elapsed)}", event)
            decisions.append({
                "timestamp": pd.Timestamp(timestamp).isoformat(),
                "sensor": sensor,
                "spoofed_value_m": float(observed_value),
                "triggered_rules": [rule["name"] for rule in fired_rules],
                "actuator_status": _status_name(decision),
            })
            prior_decision = decision
        actuator_replays.append({
            "sensor": sensor,
            "actuator_id": link_id,
            "removed_original_control_rules": [rule["name"] for rule in rules],
            "initial_pre_attack_status": _status_name(initial_status),
            "first_spoof_driven_status": decisions[0]["actuator_status"],
            "hourly_decisions": decisions,
        })
    return {
        "control_mapping": mapping,
        "actuator_decisions": actuator_replays,
        "actuator_ids_replayed": sorted(rules_by_link),
        "unmapped_level_sensors": [
            row["attacked_sensor"]
            for row in mapping
            if row["mapping_status"] != "mapped"
        ],
    }


def _apply_observed_actuator_replay(
    network: Any,
    attack: Any,
    source_frame: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    initialize_tank_levels: bool = True,
) -> list[str]:
    """Replay observed status-channel changes for actuator attacks only."""
    if "actuator" not in str(attack.attack_type).lower():
        return []
    affected = {sensor.strip() for sensor in str(attack.affected_sensors).split(";")}
    status_sensors = sorted(sensor for sensor in affected if sensor.startswith("S_"))
    tank_sensor = f"L_{attack.target_component}" if attack.component_type == "Tank" else None
    replay_sensors = set(status_sensors)
    if tank_sensor and tank_sensor in affected:
        replay_sensors.add(tank_sensor)
    if not replay_sensors:
        return []
    frame = source_frame[(source_frame["DATETIME"] >= start_time) & (source_frame["DATETIME"] <= end_time)]
    if frame.empty:
        return []

    replayed = []
    if initialize_tank_levels and tank_sensor in replay_sensors and tank_sensor in frame:
        tank_values = frame[["DATETIME", tank_sensor]].dropna().sort_values("DATETIME")
        if not tank_values.empty:
            tank = network.get_node(attack.target_component)
            tank.init_level = float(np.clip(
                float(tank_values.iloc[0][tank_sensor]),
                float(tank.min_level),
                float(tank.max_level),
            ))
            replayed.append(tank_sensor)
    for sensor in status_sensors:
        link_id = sensor[2:]
        if link_id not in network.link_name_list or sensor not in frame:
            continue
        observed = frame[["DATETIME", sensor]].dropna().drop_duplicates("DATETIME")
        if observed.empty:
            continue
        _remove_link_controls(network, link_id)
        first_status = wntr.network.LinkStatus.Open if float(observed.iloc[0][sensor]) >= 0.5 else wntr.network.LinkStatus.Closed
        network.get_link(link_id).initial_status = first_status
        previous = float(observed.iloc[0][sensor])
        for row in observed.iloc[1:].itertuples(index=False):
            observed_time = pd.Timestamp(row[0])
            value = float(row[1])
            if (value >= 0.5) == (previous >= 0.5):
                continue
            elapsed = max(0.0, (observed_time - start_time).total_seconds())
            status = wntr.network.LinkStatus.Open if value >= 0.5 else wntr.network.LinkStatus.Closed
            event = Control(
                SimTimeCondition(network, Comparison.ge, elapsed),
                ControlAction(network.get_link(link_id), "status", status),
                priority=ControlPriority.high,
            )
            network.add_control(f"attack_replay_{link_id}_{int(elapsed)}", event)
            previous = value
        replayed.append(sensor)
    return replayed


def _prepare_attack_network(
    inp_path: Path,
    attack: Any,
    source_frame: pd.DataFrame,
    start_time: pd.Timestamp,
    end_time: pd.Timestamp,
    replay_actuators: bool,
    timestep_minutes: int,
) -> tuple[Any, int, dict[str, Any], dict[str, Any]]:
    network = wntr.network.WaterNetworkModel(str(inp_path))
    duration_hours = max(1, int(math.ceil((end_time - start_time).total_seconds() / 3600.0)))
    _configure_pda(network, duration_hours, timestep_minutes)
    network.options.time.start_clocktime = float((start_time.hour * 3600) + (start_time.minute * 60))
    network.options.time.pattern_start = float(
        (start_time.dayofweek * 24 + start_time.hour) * 3600 + start_time.minute * 60
    )
    initial_state = _initialize_paired_initial_state(network, attack, source_frame, start_time)
    replay_info: dict[str, Any] = {
        "simulation_mechanism": "normal_controls",
        "actuator_status_sensors_replayed": [],
        "concealment_plc_replay": None,
    }
    if replay_actuators and _is_sensor_driven_plc_attack(attack):
        replay_info["simulation_mechanism"] = "spoofed_sensor_drives_original_plc_rules"
        replay_info["concealment_plc_replay"] = _apply_spoofed_plc_replay(
            network, attack, source_frame, start_time, end_time
        )
    elif replay_actuators:
        replayed_sensors = _apply_observed_actuator_replay(
            network,
            attack,
            source_frame,
            start_time,
            end_time,
            initialize_tank_levels=False,
        )
        replay_info["actuator_status_sensors_replayed"] = replayed_sensors
        replay_info["simulation_mechanism"] = (
            "observed_actuator_status_replay"
            if replayed_sensors
            else "original_controls_no_observed_actuator_status"
        )
    return network, duration_hours, replay_info, initial_state


def _tank_volume(network: Any, results: Any, tank_id: str, index: int) -> float:
    tank = network.get_node(tank_id)
    level = float(results.node["head"][tank_id].iloc[index]) - float(tank.elevation)
    return float(tank.get_volume(level))


def _junction_hydraulic_arrays(network: Any, results: Any) -> dict[str, Any]:
    junctions = list(network.junction_name_list)
    pressure_frame = results.node["pressure"]
    demand_frame = results.node["demand"]
    for label, frame in (("pressure", pressure_frame), ("demand", demand_frame)):
        missing = [junction for junction in junctions if junction not in frame.columns]
        if missing:
            raise ValueError(f"Missing {label} readings for junctions: {missing[:10]}.")
    if not pressure_frame.index.equals(demand_frame.index):
        raise ValueError("Pressure and delivered-demand timestamps are not aligned.")
    if not junctions:
        raise ValueError("PDA simulation returned no junction readings.")

    pressure = pressure_frame[junctions].to_numpy(dtype=float)
    raw_delivered_rate = demand_frame[junctions].to_numpy(dtype=float)
    if not np.isfinite(pressure).all():
        raise ValueError("PDA simulation contains missing or non-finite junction pressure readings.")
    if not np.isfinite(raw_delivered_rate).all():
        raise ValueError("PDA simulation contains missing or non-finite delivered-demand readings.")
    time_seconds = np.asarray(pressure_frame.index, dtype=float)
    if (
        time_seconds.ndim != 1
        or len(time_seconds) != len(pressure)
        or len(time_seconds) == 0
        or not np.isfinite(time_seconds).all()
        or np.any(np.diff(time_seconds) < 0)
    ):
        raise ValueError("PDA simulation has an invalid or unordered time index.")
    step_seconds = np.diff(time_seconds, append=time_seconds[-1])
    step_hours = step_seconds / 3600.0
    delivered_rate = np.maximum(raw_delivered_rate, 0.0)

    required_rate = np.zeros_like(delivered_rate)
    for column_index, junction_id in enumerate(junctions):
        junction = network.get_node(junction_id)
        for demand in junction.demand_timeseries_list:
            required_rate[:, column_index] += np.asarray(
                [demand.at(float(t)) for t in time_seconds],
                dtype=float,
            )
    demand_multiplier = float(network.options.hydraulic.demand_multiplier)
    if not math.isfinite(demand_multiplier) or demand_multiplier < 0.0:
        raise ValueError(f"Invalid PDA demand multiplier: {demand_multiplier}.")
    required_rate *= demand_multiplier
    if not np.isfinite(required_rate).all():
        raise ValueError("PDA simulation produced non-finite required-demand readings.")
    unmet_rate = np.maximum(required_rate - delivered_rate, 0.0)
    if not np.isfinite(unmet_rate).all():
        raise ValueError("PDA simulation produced non-finite unmet-demand readings.")
    return {
        "junctions": junctions,
        "time_seconds": time_seconds,
        "step_seconds": step_seconds,
        "step_hours": step_hours,
        "pressure": pressure,
        "required_rate": required_rate,
        "delivered_rate": delivered_rate,
        "unmet_rate": unmet_rate,
    }


def zone_is_affected(
    new_pressure_violation_hours: float,
    new_unmet_demand_m3: float,
    min_pressure_violation_hours: float = 1.0,
    min_unmet_demand_m3: float = 1.0,
) -> bool:
    """A DMA zone counts as affected only if its new pressure-violation junction-hours or new unmet demand (m3) reaches the declared minimum. See configs/preregistration.md (A2)."""
    return (
        new_pressure_violation_hours >= min_pressure_violation_hours
        or new_unmet_demand_m3 >= min_unmet_demand_m3
    )


def _dma_impact_metrics(
    baseline: Mapping[str, Any],
    incident: Mapping[str, Any],
    zones: Mapping[str, int],
    required_pressure_m: float = 20.0,
    min_zone_pressure_violation_junction_hours: float = 1.0,
    min_zone_unmet_demand_m3: float = 1.0,
) -> dict[int, dict[str, Any]]:
    if baseline["junctions"] != incident["junctions"]:
        raise ValueError("Paired normal and incident simulations have different junction ordering.")
    if not np.array_equal(baseline["time_seconds"], incident["time_seconds"]):
        raise ValueError("Paired normal and incident hydraulic timestamps are not aligned.")
    if not np.array_equal(baseline["step_hours"], incident["step_hours"]):
        raise ValueError("Paired normal and incident hydraulic time steps are not aligned.")
    if not math.isfinite(float(required_pressure_m)) or required_pressure_m < 0.0:
        raise ValueError("Required pressure threshold must be finite and nonnegative.")

    junctions = baseline["junctions"]
    base_pressure_violation = baseline["pressure"] < required_pressure_m
    incident_pressure_violation = incident["pressure"] < required_pressure_m
    new_pressure_violation = incident_pressure_violation & ~base_pressure_violation
    base_unmet = baseline["unmet_rate"] > UNMET_DEMAND_RATE_EPSILON_M3_S
    incident_unmet = incident["unmet_rate"] > UNMET_DEMAND_RATE_EPSILON_M3_S
    new_unmet = incident_unmet & ~base_unmet
    new_condition = new_pressure_violation | new_unmet
    step_hours = baseline["step_hours"][:, None]
    step_seconds = baseline["step_seconds"][:, None]

    zone_columns: dict[int, list[int]] = {}
    for column_index, junction_id in enumerate(junctions):
        raw_zone = zones.get(junction_id)
        try:
            zone_id = int(raw_zone)
        except (TypeError, ValueError):
            continue
        if zone_id > 0:
            zone_columns.setdefault(zone_id, []).append(column_index)

    result = {}
    for zone_id, columns in sorted(zone_columns.items()):
        col_index = np.asarray(columns, dtype=int)
        base_pressure = base_pressure_violation[:, col_index]
        incident_pressure = incident_pressure_violation[:, col_index]
        new_pressure = new_pressure_violation[:, col_index]
        base_unmet_zone = base_unmet[:, col_index]
        incident_unmet_zone = incident_unmet[:, col_index]
        new_unmet_zone = new_unmet[:, col_index]
        new_condition_zone = new_condition[:, col_index]
        affected_junction_ids = [
            junctions[column_index]
            for local_index, column_index in enumerate(columns)
            if new_condition_zone[:, local_index].any()
        ]
        incident_unmet_volume = float(
            np.sum(incident["unmet_rate"][:, col_index] * step_seconds)
        )
        baseline_unmet_volume = float(
            np.sum(baseline["unmet_rate"][:, col_index] * step_seconds)
        )
        new_pressure_violation_hours = float(np.sum(new_pressure * step_hours))
        new_unmet_demand_m3 = float(
            np.sum(incident["unmet_rate"][:, col_index] * new_unmet_zone * step_seconds)
        )
        impacted_any_new_condition = bool(new_condition_zone.any())
        result[zone_id] = {
            "affected_junction_count": len(affected_junction_ids),
            "affected_junction_ids": affected_junction_ids,
            "affected_junction_hours": float(np.sum(new_condition_zone * step_hours)),
            "pressure_violation_hours": float(np.sum(incident_pressure * step_hours)),
            "baseline_pressure_violation_hours": float(np.sum(base_pressure * step_hours)),
            "new_pressure_violation_hours": new_pressure_violation_hours,
            "unmet_demand_junction_hours": float(np.sum(incident_unmet_zone * step_hours)),
            "baseline_unmet_demand_junction_hours": float(np.sum(base_unmet_zone * step_hours)),
            "new_unmet_demand_junction_hours": float(np.sum(new_unmet_zone * step_hours)),
            "unmet_demand_m3": incident_unmet_volume,
            "baseline_unmet_demand_m3": baseline_unmet_volume,
            "excess_unmet_demand_m3": max(0.0, incident_unmet_volume - baseline_unmet_volume),
            "new_unmet_demand_m3": new_unmet_demand_m3,
            "condition_new_relative_to_baseline": impacted_any_new_condition,
            "impacted_any_new_condition": impacted_any_new_condition,
            "impacted": zone_is_affected(
                new_pressure_violation_hours,
                new_unmet_demand_m3,
                min_zone_pressure_violation_junction_hours,
                min_zone_unmet_demand_m3,
            ),
        }
    return result


def _paired_pda_timeseries(
    start_time: pd.Timestamp,
    baseline: Mapping[str, Any],
    incident: Mapping[str, Any],
    required_pressure_m: float = 20.0,
) -> list[dict[str, Any]]:
    if baseline["junctions"] != incident["junctions"]:
        raise ValueError("Paired time-series junction ordering does not match.")
    if not np.array_equal(baseline["time_seconds"], incident["time_seconds"]):
        raise ValueError("Paired time-series timestamps are not aligned.")
    rows = []
    for index, elapsed_seconds in enumerate(baseline["time_seconds"]):
        base_pressure = baseline["pressure"][index]
        incident_pressure = incident["pressure"][index]
        base_unmet = baseline["unmet_rate"][index]
        incident_unmet = incident["unmet_rate"][index]
        base_required = baseline["required_rate"][index]
        incident_required = incident["required_rate"][index]
        base_delivered = baseline["delivered_rate"][index]
        incident_delivered = incident["delivered_rate"][index]
        rows.append({
            "timestamp": (start_time + pd.to_timedelta(float(elapsed_seconds), unit="s")).isoformat(),
            "elapsed_seconds": float(elapsed_seconds),
            "normal_mean_pressure_m": float(np.mean(base_pressure)),
            "incident_mean_pressure_m": float(np.mean(incident_pressure)),
            "normal_min_pressure_m": float(np.min(base_pressure)),
            "incident_min_pressure_m": float(np.min(incident_pressure)),
            "normal_pressure_violating_junctions": int(np.count_nonzero(base_pressure < required_pressure_m)),
            "incident_pressure_violating_junctions": int(np.count_nonzero(incident_pressure < required_pressure_m)),
            "normal_required_demand_m3_s": float(np.sum(base_required)),
            "incident_required_demand_m3_s": float(np.sum(incident_required)),
            "normal_delivered_demand_m3_s": float(np.sum(base_delivered)),
            "incident_delivered_demand_m3_s": float(np.sum(incident_delivered)),
            "normal_unmet_demand_m3_s": float(np.sum(base_unmet)),
            "incident_unmet_demand_m3_s": float(np.sum(incident_unmet)),
            "normal_unmet_demand_step_m3": float(np.sum(base_unmet) * baseline["step_seconds"][index]),
            "incident_unmet_demand_step_m3": float(np.sum(incident_unmet) * incident["step_seconds"][index]),
        })
    return rows


def _pda_physical_metrics(
    network: Any,
    results: Any,
    zones: Mapping[str, int],
    required_pressure_m: float = 20.0,
) -> dict[str, Any]:
    arrays = _junction_hydraulic_arrays(network, results)
    junctions = arrays["junctions"]
    pressure = arrays["pressure"]
    delivered_rate = arrays["delivered_rate"]
    required_rate = arrays["required_rate"]
    unmet_rate = arrays["unmet_rate"]
    step_seconds = arrays["step_seconds"]
    step_hours = arrays["step_hours"]
    required_volume = float(np.sum(required_rate * step_seconds[:, None]))
    delivered_volume = float(np.sum(delivered_rate * step_seconds[:, None]))
    unmet_volume = float(np.sum(unmet_rate * step_seconds[:, None]))

    violation = pressure < required_pressure_m
    pressure_violation_junction_hours = float(np.sum(violation * step_hours[:, None]))
    head_deficit_m = np.maximum(required_pressure_m - pressure, 0.0)
    pressure_head_deficit_mh = float(np.sum(head_deficit_m * step_hours[:, None]))
    violating_values = head_deficit_m[violation]

    zone_unmet: dict[int, float] = {}
    zone_pressure_deficit: dict[int, float] = {}
    for column_index, junction_id in enumerate(junctions):
        zone = int(zones.get(junction_id, -1))
        if zone <= 0:
            continue
        zone_unmet[zone] = zone_unmet.get(zone, 0.0) + float(
            np.sum(unmet_rate[:, column_index] * step_seconds)
        )
        zone_pressure_deficit[zone] = zone_pressure_deficit.get(zone, 0.0) + float(
            np.sum(head_deficit_m[:, column_index] * step_hours)
        )

    tank_losses = {}
    tank_capacity = 0.0
    for tank_id in network.tank_name_list:
        tank = network.get_node(tank_id)
        tank_capacity += float(tank.get_volume(float(tank.max_level)) - tank.get_volume(float(tank.min_level)))
        first_volume = _tank_volume(network, results, tank_id, 0)
        last_volume = _tank_volume(network, results, tank_id, -1)
        tank_losses[tank_id] = first_volume - last_volume

    return {
        "duration_hours": float(step_hours.sum()),
        "junction_count": len(junctions),
        "required_demand_volume_m3": required_volume,
        "delivered_demand_volume_m3": delivered_volume,
        "unmet_demand_volume_m3": unmet_volume,
        "unmet_demand_fraction": float(np.clip(unmet_volume / required_volume, 0.0, 1.0)) if required_volume else 0.0,
        "pressure_violation_junction_hours": pressure_violation_junction_hours,
        "pressure_head_deficit_mh": pressure_head_deficit_mh,
        "mean_pressure_head_deficit_m": float(np.mean(violating_values)) if len(violating_values) else 0.0,
        "max_pressure_head_deficit_m": float(np.max(violating_values)) if len(violating_values) else 0.0,
        "tank_net_volume_loss_m3": float(max(0.0, sum(tank_losses.values()))),
        "tank_gross_depletion_m3": float(sum(max(0.0, loss) for loss in tank_losses.values())),
        "tank_net_volume_change_by_tank_m3": tank_losses,
        "total_tank_capacity_m3": tank_capacity,
        "zone_unmet_demand_volume_m3": zone_unmet,
        "zone_pressure_head_deficit_mh": zone_pressure_deficit,
    }


def _weight_sensitivity(
    rows: list[dict[str, Any]],
    weights: Mapping[str, float],
    sample_count: int,
    random_seed: int,
) -> dict[str, Any]:
    if sample_count < 1:
        raise ValueError("weight_samples must be at least one.")
    successful = [row for row in rows if row.get("simulation_success")]
    score_counts: dict[float, int] = {}
    for row in successful:
        score = float(row["cpis_score"])
        score_counts[score] = score_counts.get(score, 0) + 1
    tied_groups = {score: count for score, count in score_counts.items() if count > 1}
    tied_attacks = sum(tied_groups.values())
    tied_pairs = sum(count * (count - 1) // 2 for count in tied_groups.values())

    correlation: dict[str, Any]
    if len(successful) < 2:
        correlation = {
            "status": "unavailable",
            "reason": "Fewer than two successful attack simulations.",
        }
    else:
        scores = np.asarray([float(row["cpis_score"]) for row in successful], dtype=float)
        service_values = np.asarray(
            [float(row["impact_factors"]["service_disruption"]) for row in successful],
            dtype=float,
        )
        distinct_service_values = np.unique(service_values).size
        if distinct_service_values < 2:
            correlation = {
                "status": "unavailable",
                "reason": "Service-disruption (excess unmet-demand) factor is constant across successful attacks.",
                "distinct_service_disruption_values": int(distinct_service_values),
            }
        elif np.unique(scores).size < 2:
            correlation = {
                "status": "unavailable",
                "reason": "CPIS is constant across successful attacks.",
                "distinct_cpis_values": int(np.unique(scores).size),
            }
        else:
            rho = spearmanr(scores, service_values).statistic
            correlation = {
                "status": "available" if np.isfinite(rho) else "unavailable",
                "spearman_rho": float(rho) if np.isfinite(rho) else None,
                "reason": None if np.isfinite(rho) else "Spearman correlation is undefined.",
                "variable": "service_disruption_factor (normalized excess unmet demand)",
                "distinct_service_disruption_values": int(distinct_service_values),
                "n_attacks": len(successful),
            }

    if not successful or len(score_counts) < 2:
        tau_values: list[float] = []
        tau_reason = (
            "No successful simulations."
            if not successful
            else "Default CPIS scores have fewer than two distinct values."
        )
    else:
        factor_matrix = np.asarray(
            [[row["impact_factors"][name] for name in CPIS_FACTOR_NAMES] for row in successful],
            dtype=float,
        )
        default_scores = np.asarray([row["cpis_score"] for row in successful], dtype=float)
        rng = np.random.default_rng(random_seed)
        dirichlet_weights = rng.dirichlet(np.ones(len(CPIS_FACTOR_NAMES)), size=sample_count)
        tau_values = []
        for vector in dirichlet_weights:
            sampled_scores = np.round(factor_matrix @ vector, 4)
            tau = kendalltau(default_scores, sampled_scores, variant="b").statistic
            if np.isfinite(tau):
                tau_values.append(float(tau))
        tau_reason = None if tau_values else "All sampled Kendall tau-b values were undefined."

    return {
        "distribution": "Dirichlet(1,1,1,1)",
        "sample_count": int(sample_count),
        "random_seed": int(random_seed),
        "successful_attack_count": len(successful),
        "distinct_cpis_value_count": len(score_counts),
        "tied_cpis_value_group_count": len(tied_groups),
        "attacks_in_tied_groups": int(tied_attacks),
        "tied_attack_pair_count": int(tied_pairs),
        "tie_handling": (
            "CPIS is rounded to four decimals as reported. Kendall tau-b compares attack-level "
            "scores at that precision; ties remain ties and no attack-index tie-break is applied."
        ),
        "kendall_tau_scope": "Successful attack-level CPIS scores, preserving exact reported ties.",
        "kendall_tau_defined_sample_count": len(tau_values),
        "kendall_tau_vs_default_mean": float(np.mean(tau_values)) if tau_values else None,
        "kendall_tau_vs_default_median": float(np.median(tau_values)) if tau_values else None,
        "kendall_tau_vs_default_min": float(np.min(tau_values)) if tau_values else None,
        "kendall_tau_vs_default_max": float(np.max(tau_values)) if tau_values else None,
        "kendall_tau_unavailable_reason": tau_reason,
        "spearman_cpis_vs_excess_unmet_demand": correlation,
    }


def run_pda_attack_replays(
    root: str | Path,
    impact_config: Mapping[str, Any] | None = None,
    weight_samples: int = 1000,
    random_seed: int = 42,
    timestep_minutes: int = 15,
) -> dict[str, Any]:
    """Replay each published attack against a state- and demand-matched normal PDA baseline."""
    if weight_samples < 1:
        raise ValueError("weight_samples must be at least one.")
    if timestep_minutes < 1:
        raise ValueError("timestep_minutes must be at least one.")
    root = Path(root)
    attack_table = pd.read_csv(root / "data" / "ground_truth_attacks.csv")
    dataset_paths = {
        "Dataset04": root / "data" / "raw" / "BATADAL_dataset04.csv",
        "Test Dataset": root / "data" / "raw" / "BATADAL_test_dataset.csv",
    }
    dataset_frames = {}
    from src.detection.rule_check import assert_test_unlocked

    for dataset_name, path in dataset_paths.items():
        assert_test_unlocked(path)
        frame = pd.read_csv(path)
        frame.columns = frame.columns.astype(str).str.strip()
        frame["DATETIME"] = pd.to_datetime(frame["DATETIME"], format="%d/%m/%y %H")
        dataset_frames[dataset_name] = frame

    network_metadata = load_ctown_network(root / "data" / "raw" / "CTOWN.INP")
    hydraulic_graph = build_network_graph(network_metadata)
    zones = assign_zones(hydraulic_graph, method="dma")
    impact_config = dict(impact_config or DEFAULT_IMPACT_CONFIG)
    weights = {**DEFAULT_IMPACT_CONFIG["weights"], **impact_config.get("weights", {})}
    min_zone_pressure_violation_junction_hours = float(
        impact_config.get("min_zone_pressure_violation_junction_hours", 1.0)
    )
    min_zone_unmet_demand_m3 = float(
        impact_config.get("min_zone_unmet_demand_m3", 1.0)
    )
    if any(not math.isfinite(float(weights[name])) or float(weights[name]) < 0 for name in CPIS_FACTOR_NAMES):
        raise ValueError("CPIS weights must be finite and nonnegative.")
    if sum(float(weights[name]) for name in CPIS_FACTOR_NAMES) <= 0.0:
        raise ValueError("At least one CPIS weight must be greater than zero.")
    zone_count = len({zone for zone in zones.values() if zone > 0})
    rows = []
    control_mapping = []

    for attack in attack_table.itertuples(index=False):
        if attack.dataset not in dataset_frames:
            raise ValueError(f"Attack {attack.attack_id} references unknown dataset {attack.dataset!r}.")
        start_time = pd.Timestamp(attack.start_time)
        end_time = pd.Timestamp(attack.end_time)
        frame = dataset_frames[attack.dataset]
        baseline_network, duration_hours, _, baseline_initial_state = _prepare_attack_network(
            root / "data" / "raw" / "CTOWN.INP", attack, frame, start_time, end_time,
            replay_actuators=False, timestep_minutes=timestep_minutes,
        )
        fault_network, _, replay_info, incident_initial_state = _prepare_attack_network(
            root / "data" / "raw" / "CTOWN.INP", attack, frame, start_time, end_time,
            replay_actuators=True, timestep_minutes=timestep_minutes,
        )
        if baseline_initial_state != incident_initial_state:
            raise RuntimeError(f"Attack {attack.attack_id} paired runs have different initial states.")
        if replay_info.get("concealment_plc_replay"):
            control_mapping.extend(replay_info["concealment_plc_replay"]["control_mapping"])
        if _attack_simulation_status(replay_info) == "not_simulated":
            rows.append({
                "attack_id": int(attack.attack_id),
                "dataset": attack.dataset,
                "attack_category": attack.attack_type,
                "target": f"{attack.component_type} {attack.target_component}",
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "simulation_mechanism": replay_info["simulation_mechanism"],
                "simulation_status": "not_simulated",
                "simulation_success": False,
                "simulation_failure_stage": None,
                "simulation_failure_reason": (
                    "No observed actuator-status readings were available, so no attack "
                    "was applied to the original controls."
                ),
                "initial_physical_state": baseline_initial_state,
                "actuator_status_sensors_replayed": [],
                "concealment_plc_replay": None,
                "impact_factors": None,
                "cpis_score": None,
                "cpis_severity": "not simulated",
            })
            continue

        failure_stage = "normal_baseline"
        try:
            baseline_results = wntr.sim.EpanetSimulator(baseline_network).run_sim()
            failure_stage = "attack_replay"
            fault_results = wntr.sim.EpanetSimulator(fault_network).run_sim()
        except EpanetException as exc:
            rows.append({
                "attack_id": int(attack.attack_id),
                "dataset": attack.dataset,
                "attack_category": attack.attack_type,
                "target": f"{attack.component_type} {attack.target_component}",
                "start_time": start_time.isoformat(),
                "end_time": end_time.isoformat(),
                "simulation_mechanism": replay_info["simulation_mechanism"],
                "simulation_status": "failed",
                "simulation_success": False,
                "simulation_failure_stage": failure_stage,
                "simulation_failure_reason": str(exc),
                "initial_physical_state": baseline_initial_state,
                "actuator_status_sensors_replayed": replay_info["actuator_status_sensors_replayed"],
                "concealment_plc_replay": replay_info["concealment_plc_replay"],
                "impact_factors": None,
                "cpis_score": None,
                "cpis_severity": None,
            })
            continue

        baseline = _pda_physical_metrics(baseline_network, baseline_results, zones)
        incident = _pda_physical_metrics(fault_network, fault_results, zones)
        baseline_arrays = _junction_hydraulic_arrays(baseline_network, baseline_results)
        incident_arrays = _junction_hydraulic_arrays(fault_network, fault_results)
        pda_timeseries = _paired_pda_timeseries(start_time, baseline_arrays, incident_arrays)
        dma_impacts = _dma_impact_metrics(
            baseline_arrays,
            incident_arrays,
            zones,
            required_pressure_m=20.0,
            min_zone_pressure_violation_junction_hours=(
                min_zone_pressure_violation_junction_hours
            ),
            min_zone_unmet_demand_m3=min_zone_unmet_demand_m3,
        )

        pressure_denominator = max(1.0, incident["junction_count"] * duration_hours)
        excess_pressure_hours = max(
            0.0,
            incident["pressure_violation_junction_hours"] - baseline["pressure_violation_junction_hours"],
        )
        pressure_factor = float(np.clip(excess_pressure_hours / pressure_denominator, 0.0, 1.0))
        excess_tank_loss = max(0.0, incident["tank_net_volume_loss_m3"] - baseline["tank_net_volume_loss_m3"])
        storage_factor = float(np.clip(excess_tank_loss / max(incident["total_tank_capacity_m3"], 1e-12), 0.0, 1.0))
        excess_unmet_volume = max(
            0.0,
            incident["unmet_demand_volume_m3"] - baseline["unmet_demand_volume_m3"],
        )
        service_factor = float(np.clip(
            excess_unmet_volume / max(incident["required_demand_volume_m3"], 1e-12), 0.0, 1.0
        ))
        impacted_zones = sorted(zone for zone, result in dma_impacts.items() if result["impacted"])
        zone_factor = float(np.clip(len(impacted_zones) / max(zone_count, 1), 0.0, 1.0))
        factors = {
            "pressure_impact": pressure_factor,
            "flow_impact": storage_factor,
            "service_disruption": service_factor,
            "affected_zone_fraction": zone_factor,
        }
        physical_cpis = calculate_cpis(factors, impact_config)
        rows.append({
            "attack_id": int(attack.attack_id),
            "dataset": attack.dataset,
            "attack_category": attack.attack_type,
            "target": f"{attack.component_type} {attack.target_component}",
            "start_time": start_time.isoformat(),
            "end_time": end_time.isoformat(),
            "simulation_mechanism": replay_info["simulation_mechanism"],
            "simulation_status": "simulated",
            "simulation_success": True,
            "simulation_failure_stage": None,
            "simulation_failure_reason": None,
            "initial_physical_state": baseline_initial_state,
            "actuator_status_sensors_replayed": replay_info["actuator_status_sensors_replayed"],
            "concealment_plc_replay": replay_info["concealment_plc_replay"],
            "pda_baseline": baseline,
            "pda_incident": incident,
            "pda_timeseries": pda_timeseries,
            "baseline_comparison": {
                "pressure_violation_junction_hours_delta": (
                    incident["pressure_violation_junction_hours"]
                    - baseline["pressure_violation_junction_hours"]
                ),
                "unmet_demand_volume_m3_delta": (
                    incident["unmet_demand_volume_m3"] - baseline["unmet_demand_volume_m3"]
                ),
                "tank_net_volume_loss_m3_delta": (
                    incident["tank_net_volume_loss_m3"] - baseline["tank_net_volume_loss_m3"]
                ),
                "required_demand_volume_m3_delta": (
                    incident["required_demand_volume_m3"] - baseline["required_demand_volume_m3"]
                ),
            },
            "excess_pressure_violation_junction_hours": excess_pressure_hours,
            "excess_unmet_demand_volume_m3": excess_unmet_volume,
            "excess_tank_storage_loss_m3": excess_tank_loss,
            "dma_impacts": dma_impacts,
            "impacted_dma_zones": impacted_zones,
            "impact_factors": factors,
            **physical_cpis,
        })

    sensitivity = _weight_sensitivity(rows, weights, weight_samples, random_seed)
    successful_count = sum(bool(row.get("simulation_success")) for row in rows)
    not_simulated_count = sum(
        row.get("simulation_status") == "not_simulated" for row in rows
    )
    failed_count = sum(
        row.get("simulation_status") == "failed" for row in rows
    )
    mechanism_counts: dict[str, int] = {}
    for row in rows:
        mechanism = str(row["simulation_mechanism"])
        mechanism_counts[mechanism] = mechanism_counts.get(mechanism, 0) + 1
    return {
        "simulation": {
            "engine": "WNTR EpanetSimulator",
            "demand_model": "PDA",
            "minimum_pressure_m": 0.0,
            "required_pressure_m": 20.0,
            "hydraulic_timestep_minutes": timestep_minutes,
            "attack_count": len(rows),
            "successful_attack_count": successful_count,
            "failed_attack_count": failed_count,
            "not_simulated_attack_count": not_simulated_count,
            "simulation_mechanism_counts": mechanism_counts,
            "actuator_replay_policy": (
                "Actuator attacks replay observed status changes. Sensor concealment/threshold attacks "
                "evaluate the original CTOWN tank-level rules using the recorded spoofed hourly readings; "
                "the corresponding original actuator controls are removed before scheduled replay."
            ),
            "spoofed_value_assumption": (
                "The PLC is assumed to have observed the same spoofed tank-level value recorded in the attack dataset."
            ),
            "paired_initial_state_assumption": (
                "Normal and attack simulations share pre-attack tank-level and actuator-status readings where "
                "available; these values come strictly before attack start. In-attack spoofed readings never "
                "replace actual hydraulic tank state. CTOWN.INP initial values are used when pre-attack telemetry "
                "is unavailable."
            ),
            "field_validation": (
                "This is a deterministic replay assumption, not a field-validated reconstruction of actual PLC execution."
            ),
            "dma_impact_definition": (
                "A DMA is impacted only when an incident junction-hour is below the 20 m required pressure "
                "threshold or has unmet demand, and the same condition is absent at that junction-hour in the "
                "paired normal run."
            ),
            "unmet_demand_detection_epsilon_m3_s": UNMET_DEMAND_RATE_EPSILON_M3_S,
        },
        "units": {
            "unmet_demand_volume_m3": "m^3",
            "required_demand_volume_m3": "m^3",
            "delivered_demand_volume_m3": "m^3",
            "tank_net_volume_loss_m3": "m^3",
            "pressure_violation_junction_hours": "junction-hours",
            "pressure_head_deficit_mh": "m*h",
            "mean_pressure_head_deficit_m": "m",
            "impact_factors": "dimensionless ratios in [0, 1]",
        },
        "default_weights": {name: float(weights[name]) for name in CPIS_FACTOR_NAMES},
        "weight_sensitivity": sensitivity,
        "concealment_control_mapping": control_mapping,
        "table_r5": rows,
    }


def _write_pda_report(
    report: Mapping[str, Any],
    output: str | Path,
) -> tuple[Path, Path, Path, Path]:
    output_path = Path(output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(report, indent=2, default=float, allow_nan=False) + "\n",
        encoding="utf-8",
    )

    table_rows = []
    for row in report["table_r5"]:
        baseline = row.get("pda_baseline") or {}
        incident = row.get("pda_incident") or {}
        factors = row.get("impact_factors") or {}
        table_rows.append({
            "attack_id": row["attack_id"],
            "attack_category": row["attack_category"],
            "simulation_mechanism": row["simulation_mechanism"],
            "simulation_success": row["simulation_success"],
            "simulation_status": row.get(
                "simulation_status",
                "simulated" if row["simulation_success"] else "failed",
            ),
            "simulation_failure_stage": row.get("simulation_failure_stage"),
            "simulation_failure_reason": row.get("simulation_failure_reason"),
            "cpis_score": row.get("cpis_score"),
            "cpis_severity": row.get("cpis_severity"),
            **{name: row.get(f"cpis_{name}") for name in CPIS_FACTOR_NAMES},
            **{f"impact_factor_{name}": factors.get(name) for name in CPIS_FACTOR_NAMES},
            "baseline_pressure_violation_junction_hours": baseline.get("pressure_violation_junction_hours"),
            "incident_pressure_violation_junction_hours": incident.get("pressure_violation_junction_hours"),
            "excess_pressure_violation_junction_hours": row.get("excess_pressure_violation_junction_hours"),
            "baseline_unmet_demand_volume_m3": baseline.get("unmet_demand_volume_m3"),
            "incident_unmet_demand_volume_m3": incident.get("unmet_demand_volume_m3"),
            "excess_unmet_demand_volume_m3": row.get("excess_unmet_demand_volume_m3"),
            "excess_tank_storage_loss_m3": row.get("excess_tank_storage_loss_m3"),
            "impacted_dma_zones": ";".join(map(str, row.get("impacted_dma_zones", []))),
            "dma_impacts_json": json.dumps(row.get("dma_impacts"), sort_keys=True),
        })
    table_path = output_path.with_name("cpis_simulation_table.csv")
    pd.DataFrame(table_rows).to_csv(table_path, index=False)
    mapping_path = output_path.with_name("cpis_concealment_control_mapping.csv")
    pd.DataFrame(report.get("concealment_control_mapping", [])).to_csv(mapping_path, index=False)
    timeseries_path = output_path.with_name("cpis_pda_timeseries.csv")
    timeseries_rows = []
    for row in report["table_r5"]:
        for sample in row.get("pda_timeseries", []):
            timeseries_rows.append({
                "attack_id": row["attack_id"],
                "simulation_mechanism": row["simulation_mechanism"],
                **sample,
            })
    pd.DataFrame(timeseries_rows).to_csv(timeseries_path, index=False)
    return output_path, table_path, mapping_path, timeseries_path


def main(argv: list[str] | None = None) -> None:
    import yaml

    root = Path(__file__).resolve().parents[2]
    parser = argparse.ArgumentParser(description="Run paired PDA physical-impact replays.")
    parser.add_argument("--output", type=Path, default=root / "results" / "cpis_simulation_report.json")
    parser.add_argument("--weight-samples", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--timestep-minutes", type=int, default=15)
    args = parser.parse_args(argv)
    config = yaml.safe_load((root / "configs" / "config.yaml").read_text(encoding="utf-8"))
    report = run_pda_attack_replays(
        root,
        config.get("impact", {}),
        weight_samples=args.weight_samples,
        random_seed=args.seed,
        timestep_minutes=args.timestep_minutes,
    )
    output, table, mapping, timeseries = _write_pda_report(report, args.output)
    print(
        f"Wrote {len(report['table_r5'])} attacks to {output}; summary {table}; "
        f"PLC mapping {mapping}; hydraulic time series {timeseries}",
        flush=True,
    )


if __name__ == "__main__":
    main()