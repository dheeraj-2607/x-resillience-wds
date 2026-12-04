"""Independent scenario generation and paired analysis for Method E."""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import wntr
from wntr.network.controls import Comparison, Control, ControlAction, SimTimeCondition

from src.root_cause.sensitivity_signatures import (
    START_OFFSETS_HOURS,
    _apply_asset_fault,
    _control_actions,
)

BASE_START = pd.Timestamp("2017-01-02 00:00:00")
SCENARIO_HORIZON_HOURS = 168
NORMAL_YEAR_HOURS = 365 * 24
DEMAND_VARIABILITY = (0.05, 0.10)
UNSEEN_START_HOURS = (3, 12, 24, 33, 45, 54, 66, 75, 87, 96)
UNSEEN_DURATIONS_HOURS = (6, 12, 24, 48, 72)
TANK_OFFSETS_METRES = (0.25, 0.75, 1.25)
REPO_ROOT = Path(__file__).resolve().parents[2]
METHODS_FOR_BOOTSTRAP = {
    "A": "A_raw_residual",
    "B": "B_shap_direct_no_graph",
    "E": "E_hydraulic_signature",
    "E2": "E2_signature_own_masked",
}


def sha256_file(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _portable_path(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(REPO_ROOT))
    except ValueError:
        return str(path)


def verify_frozen_signatures(path: str | Path, expected_sha256: str) -> str:
    actual = sha256_file(path)
    if actual.lower() != expected_sha256.lower():
        raise ValueError(
            "The frozen Method E signature file has changed: "
            f"expected SHA-256 {expected_sha256}, found {actual}."
        )
    return actual


def _assets_for_controls(network: Any, control_names: list[str]) -> list[str]:
    assets = []
    for control_name in control_names:
        if control_name not in network.control_name_list:
            continue
        control = network.get_control(control_name)
        for action in _control_actions(control):
            target = getattr(action, "_target_obj", None)
            if target is not None and target.name in network.link_name_list:
                kind = "Pump" if target.name in network.pump_name_list else "Valve"
                assets.append(f"{kind} {target.name}")
    return sorted(set(assets))


def _tank_rule_options(network: Any, tank_id: str) -> list[dict[str, Any]]:
    rules = []
    for control_name in network.control_name_list:
        control = network.get_control(control_name)
        condition = getattr(control, "_condition", None)
        source = getattr(condition, "_source_obj", None)
        if getattr(source, "name", None) != tank_id:
            continue
        relation = getattr(getattr(condition, "_relation", None), "name", "")
        if relation in {"lt", "le", "gt", "ge"}:
            rules.append({
                "control_name": control_name,
                "relation": relation,
                "threshold": float(condition._threshold),
            })
    return rules


def _scenario_timing(
    family_variant: str,
    rng: np.random.Generator,
    scenario_index: int,
) -> tuple[int, int]:
    if family_variant == "seen":
        return START_OFFSETS_HOURS[scenario_index % len(START_OFFSETS_HOURS)], 24
    duration = int(rng.choice(UNSEEN_DURATIONS_HOURS))
    start = int(rng.choice(UNSEEN_START_HOURS))
    if start + duration > SCENARIO_HORIZON_HOURS:
        raise ValueError(f"Unseen start/duration exceeds the scenario horizon: {start}+{duration}.")
    return start, duration


def generate_scenario_specs(
    network: Any,
    seed: int,
    minimum_unseen_scenarios: int = 50,
) -> list[dict[str, Any]]:
    """Create one seen replicate per asset/mode and three unseen variants per asset."""
    rng = np.random.default_rng(seed)
    assets = [
        *(f"Tank {name}" for name in sorted(network.tank_name_list)),
        *(f"Pump {name}" for name in sorted(network.pump_name_list)),
        *(f"Valve {name}" for name in sorted(network.valve_name_list)),
    ]
    specs: list[dict[str, Any]] = []

    def append_spec(
        family_variant: str,
        asset_id: str,
        fault_family: str,
        fault_parameters: dict[str, Any],
        attack_type: str,
    ) -> None:
        index = len(specs)
        start_hour, duration_hours = _scenario_timing(family_variant, rng, index)
        scenario_id = f"S4-{index + 1:04d}"
        asset_type, target_component = asset_id.split(" ", maxsplit=1)
        specs.append({
            "scenario_id": scenario_id,
            "attack_id": index + 1,
            "family_variant": family_variant,
            "asset_id": asset_id,
            "component_type": asset_type,
            "target_component": target_component,
            "fault_family": fault_family,
            "fault_parameters": fault_parameters,
            "attack_type": attack_type,
            "start_hour": start_hour,
            "duration_hours": duration_hours,
            "start_time": (BASE_START + pd.Timedelta(hours=start_hour)).isoformat(),
            "end_time": (
                BASE_START + pd.Timedelta(hours=start_hour + duration_hours - 1)
            ).isoformat(),
            "random_seed": int(seed),
        })

    for asset_id in assets:
        asset_type, target_id = asset_id.split(" ", maxsplit=1)
        if asset_type == "Pump":
            modes = ("force_on", "force_off")
            fault_family = "pump_status"
            attack_type = "Actuator Manipulation"
        elif asset_type == "Valve":
            modes = ("force_open", "force_closed")
            fault_family = "valve_status"
            attack_type = "Actuator Manipulation"
        else:
            modes = ("raise_low_thresholds", "lower_high_thresholds")
            fault_family = "tank_threshold_signature_form"
            attack_type = "Control-Threshold Tampering"
        for mode in modes:
            append_spec(
                "seen",
                asset_id,
                fault_family,
                {"mode": mode},
                attack_type,
            )

    for asset_id in assets:
        asset_type, target_id = asset_id.split(" ", maxsplit=1)
        if asset_type == "Pump":
            variants = (
                ("pump_speed_reduction", {"speed_fraction": 0.60}),
                ("intermittent_pump_operation", {"period_hours": int(rng.integers(2, 5))}),
                ("pump_speed_reduction", {"speed_fraction": 0.80}),
            )
            for family, parameters in variants:
                append_spec("unseen", asset_id, family, parameters, "Pump Fault")
        elif asset_type == "Valve":
            for setting_fraction in (0.30, 0.50, 0.70):
                append_spec(
                    "unseen",
                    asset_id,
                    "partial_valve_throttling",
                    {"setting_fraction": setting_fraction},
                    "Valve Fault",
                )
        else:
            rules = _tank_rule_options(network, target_id)
            for offset in TANK_OFFSETS_METRES:
                if rules:
                    rule = rules[int(rng.integers(0, len(rules)))]
                    parameters = {
                        "threshold_offset_m": offset,
                        "control_name": rule["control_name"],
                        "relation": rule["relation"],
                        "original_threshold": rule["threshold"],
                    }
                else:
                    parameters = {
                        "threshold_offset_m": offset,
                        "boundary": "min_level",
                    }
                append_spec(
                    "unseen",
                    asset_id,
                    "tank_threshold_offset",
                    parameters,
                    "Tank Threshold Fault",
                )

    for tank_id in sorted(network.tank_name_list):
        append_spec(
            "unseen",
            f"Tank {tank_id}",
            "sensor_concealment",
            {"sensor": f"L_{tank_id}", "replacement": "held_at_fault_start"},
            "Sensor Spoofing/Concealment",
        )

    unseen_count = sum(spec["family_variant"] == "unseen" for spec in specs)
    if unseen_count < minimum_unseen_scenarios:
        raise ValueError(
            f"Scenario design produced {unseen_count} unseen scenarios; "
            f"at least {minimum_unseen_scenarios} are required."
        )
    represented_assets = {spec["asset_id"] for spec in specs}
    if represented_assets != set(assets):
        raise ValueError("The scenario design does not represent every controllable asset.")
    return specs


def apply_seeded_demand_variability(
    network: Any,
    seed: int,
    hours: int = NORMAL_YEAR_HOURS,
    variability: tuple[float, float] = DEMAND_VARIABILITY,
) -> dict[str, Any]:
    """Attach reproducible annual demand patterns with bounded hourly perturbations."""
    low, high = variability
    if not (0 < low <= high < 1):
        raise ValueError("Demand variability bounds must satisfy 0 < low <= high < 1.")
    rng = np.random.default_rng(seed)
    pattern_map: dict[str, str] = {}
    pattern_stats = []
    for _, junction in network.junctions():
        for demand_index, demand in enumerate(junction.demand_timeseries_list):
            original_name = demand.pattern_name
            key = str(original_name) if original_name else f"constant_{junction.name}_{demand_index}"
            if key not in pattern_map:
                if original_name:
                    base = np.asarray(network.get_pattern(original_name).multipliers, dtype=float)
                else:
                    base = np.ones(1, dtype=float)
                base_year = np.resize(base, hours)
                magnitude = rng.uniform(low, high, size=hours)
                direction = rng.choice(np.asarray([-1.0, 1.0]), size=hours)
                perturbed = base_year * (1.0 + direction * magnitude)
                name = f"S4D{len(pattern_map):03d}"
                network.add_pattern(name, perturbed.tolist())
                pattern_map[key] = name
                pattern_stats.append({
                    "source_pattern": original_name,
                    "generated_pattern": name,
                    "noise_min_abs_pct": float(np.min(magnitude) * 100.0),
                    "noise_max_abs_pct": float(np.max(magnitude) * 100.0),
                    "noise_mean_abs_pct": float(np.mean(magnitude) * 100.0),
                })
            demand.pattern_name = pattern_map[key]
    return {
        "seed": int(seed),
        "hours": int(hours),
        "variability_fraction": [float(low), float(high)],
        "algorithm": "independent seeded hourly multiplicative perturbations with random sign",
        "patterns": pattern_stats,
    }


def configure_simulation(
    network: Any,
    duration_hours: int,
    pattern_start_hour: int = 0,
) -> None:
    network.options.time.duration = int(duration_hours) * 3600
    network.options.time.hydraulic_timestep = 900
    network.options.time.report_timestep = 3600
    network.options.time.pattern_timestep = 3600
    network.options.time.report_start = 0
    network.options.time.start_clocktime = float((pattern_start_hour % 24) * 3600)
    network.options.time.pattern_start = float(pattern_start_hour * 3600)
    network.options.hydraulic.demand_model = "PDA"
    network.options.hydraulic.minimum_pressure = 0.0
    network.options.hydraulic.required_pressure = 20.0


def sensor_frame(
    network: Any,
    results: Any,
    sensors: list[str],
    offset_hour: int = 0,
) -> pd.DataFrame:
    seconds = np.asarray(results.node["pressure"].index, dtype=float)
    frame = pd.DataFrame({
        "DATETIME": BASE_START + pd.Timedelta(hours=offset_hour)
        + pd.to_timedelta(seconds, unit="s")
    })
    for sensor in sensors:
        if sensor.startswith("P_"):
            values = results.node["pressure"][sensor[2:]].to_numpy(dtype=float)
        elif sensor.startswith("L_"):
            tank = network.get_node(sensor[2:])
            values = (
                results.node["head"][sensor[2:]].to_numpy(dtype=float)
                - float(tank.elevation)
            )
        elif sensor.startswith("F_"):
            values = results.link["flowrate"][sensor[2:]].to_numpy(dtype=float) * 1000.0
        elif sensor.startswith("S_"):
            values = results.link["status"][sensor[2:]].to_numpy(dtype=float)
        else:
            raise ValueError(f"Unsupported sensor channel {sensor!r}.")
        frame[sensor] = values
    return frame


def _set_network_state(network: Any, results: Any, row_index: int) -> None:
    for tank_id in network.tank_name_list:
        tank = network.get_node(tank_id)
        level = (
            float(results.node["head"][tank_id].iloc[row_index])
            - float(tank.elevation)
        )
        tank.init_level = float(np.clip(level, tank.min_level, tank.max_level))
    for link_id in network.link_name_list:
        status = float(results.link["status"][link_id].iloc[row_index])
        network.get_link(link_id).initial_status = (
            wntr.network.LinkStatus.Open
            if status >= 0.5
            else wntr.network.LinkStatus.Closed
        )


def _remove_asset_controls(network: Any, asset_id: str) -> list[str]:
    removed = []
    for control_name in list(network.control_name_list):
        control = network.get_control(control_name)
        if any(
            getattr(getattr(action, "_target_obj", None), "name", None) == asset_id
            for action in _control_actions(control)
        ):
            network.remove_control(control_name)
            removed.append(control_name)
    return removed


def _apply_unseen_tank_offset(
    network: Any,
    tank_id: str,
    parameters: dict[str, Any],
) -> dict[str, Any]:
    offset = float(parameters["threshold_offset_m"])
    tank = network.get_node(tank_id)
    control_name = parameters.get("control_name")
    if control_name:
        control = network.get_control(control_name)
        condition = getattr(control, "_condition", None)
        if condition is None or getattr(
            getattr(condition, "_source_obj", None), "name", None
        ) != tank_id:
            raise ValueError(
                f"Tank threshold control {control_name!r} no longer matches {tank_id}."
            )
        relation = getattr(getattr(condition, "_relation", None), "name", "")
        original = float(condition._threshold)
        if relation in {"lt", "le"}:
            updated = min(float(tank.max_level), original + offset)
        elif relation in {"gt", "ge"}:
            updated = max(float(tank.min_level), original - offset)
        else:
            raise ValueError(f"Unsupported tank control relation {relation!r}.")
        if updated == original:
            raise ValueError(f"Tank threshold {control_name!r} cannot be shifted within tank bounds.")
        condition._threshold = updated
        return {
            "changed_control": control_name,
            "threshold_before": original,
            "threshold_after": updated,
            "actual_offset_m": abs(updated - original),
        }

    original = float(tank.min_level)
    maximum_shift = max(0.0, (float(tank.init_level) - original) / 2.0)
    actual_shift = min(offset, maximum_shift)
    if actual_shift <= 0.0:
        raise ValueError(f"Tank {tank_id} has no safe level-boundary margin to shift.")
    tank.min_level = original + actual_shift
    tank.init_level = max(float(tank.init_level), float(tank.min_level))
    return {
        "changed_boundary": "min_level",
        "threshold_before": original,
        "threshold_after": float(tank.min_level),
        "actual_offset_m": actual_shift,
    }


def apply_scenario_fault(network: Any, spec: dict[str, Any]) -> dict[str, Any]:
    """Apply one predeclared fault; sensor concealment is handled at observation level."""
    asset_type = str(spec["component_type"])
    asset_id = str(spec["target_component"])
    family = str(spec["fault_family"])
    parameters = dict(spec["fault_parameters"])

    if spec["family_variant"] == "seen":
        return _apply_asset_fault(network, asset_type, asset_id, parameters["mode"])

    if family == "pump_speed_reduction":
        pump = network.get_link(asset_id)
        fraction = float(parameters["speed_fraction"])
        if not 0.60 <= fraction <= 0.80:
            raise ValueError(f"Pump speed fraction is outside the preregistered range: {fraction}.")
        previous = float(pump.base_speed)
        pump.base_speed = previous * fraction
        return {"base_speed_before": previous, "base_speed_after": float(pump.base_speed)}

    if family == "intermittent_pump_operation":
        period = int(parameters["period_hours"])
        if not 2 <= period <= 4:
            raise ValueError(f"Pump switching period is outside the preregistered range: {period}.")
        removed = _remove_asset_controls(network, asset_id)
        pump = network.get_link(asset_id)
        pump.initial_status = wntr.network.LinkStatus.Closed
        controls = []
        transition = period
        turn_on = True
        while transition < int(spec["duration_hours"]):
            name = f"S4_intermit_{spec['scenario_id']}_{len(controls)}"
            condition = SimTimeCondition(network, Comparison.eq, transition * 3600)
            status = wntr.network.LinkStatus.Open if turn_on else wntr.network.LinkStatus.Closed
            action = ControlAction(pump, "status", status)
            network.add_control(name, Control(condition, action, name=name))
            controls.append(name)
            transition += period
            turn_on = not turn_on
        if not controls:
            raise ValueError("Intermittent pump fault produced no WNTR switching controls.")
        return {"removed_controls": removed, "switching_period_hours": period, "controls": controls}

    if family == "partial_valve_throttling":
        valve = network.get_link(asset_id)
        fraction = float(parameters["setting_fraction"])
        if not 0.30 <= fraction <= 0.70:
            raise ValueError(f"Valve setting fraction is outside the preregistered range: {fraction}.")
        removed = _remove_asset_controls(network, asset_id)
        original = float(valve.initial_setting)
        valve.initial_setting = original * fraction
        valve.initial_status = wntr.network.LinkStatus.Active
        if not np.isfinite(float(valve.initial_setting)) or float(valve.initial_setting) <= 0:
            raise ValueError(f"Valve {asset_id} has an invalid throttling setting.")
        return {
            "valve_type": str(getattr(valve, "valve_type", type(valve).__name__)),
            "removed_controls": removed,
            "setting_before": original,
            "setting_after": float(valve.initial_setting),
            "setting_fraction": fraction,
        }

    if family == "tank_threshold_offset":
        return _apply_unseen_tank_offset(network, asset_id, parameters)

    if family == "sensor_concealment":
        return {
            "sensor": parameters["sensor"],
            "observation_change": "sensor reading held at its fault-start value",
        }

    raise ValueError(f"Unsupported synthetic fault family {family!r}.")


def _configure_input_network(
    inp_path: str | Path,
    demand_seed: int,
    demand_hours: int = NORMAL_YEAR_HOURS,
) -> tuple[Any, dict[str, Any]]:
    network = wntr.network.WaterNetworkModel(str(inp_path))
    demand_metadata = apply_seeded_demand_variability(
        network,
        demand_seed,
        hours=demand_hours,
    )
    return network, demand_metadata


def generate_normal_year(
    inp_path: str | Path,
    sensors: list[str],
    output_path: str | Path,
    metadata_path: str | Path,
    demand_seed: int,
    force: bool = False,
) -> dict[str, Any]:
    output_path = Path(output_path)
    metadata_path = Path(metadata_path)
    if (output_path.exists() or metadata_path.exists()) and not force:
        raise FileExistsError(
            f"Refusing to overwrite simulator dataset artifacts under {output_path.parent}; "
            "pass --force after reviewing existing outputs."
        )
    network, demand_metadata = _configure_input_network(inp_path, demand_seed)
    configure_simulation(network, NORMAL_YEAR_HOURS)
    results = wntr.sim.EpanetSimulator(network).run_sim()
    frame = sensor_frame(network, results, sensors).iloc[:NORMAL_YEAR_HOURS].copy()
    if len(frame) != NORMAL_YEAR_HOURS:
        raise ValueError(
            f"Normal simulator dataset has {len(frame)} rows, expected {NORMAL_YEAR_HOURS}."
        )
    if list(frame.columns[1:]) != sensors:
        raise ValueError("Simulator sensor order differs from the frozen 43-channel order.")
    values = frame[sensors].to_numpy(dtype=float)
    if values.shape != (NORMAL_YEAR_HOURS, len(sensors)) or not np.isfinite(values).all():
        raise ValueError("Simulator normal dataset contains missing or non-finite sensor values.")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    frame[sensors] = frame[sensors].astype(float).round(2)
    frame.to_csv(output_path, index=False, date_format="%d/%m/%y %H", float_format="%.2f")
    metadata = {
        "dataset": "sim-dataset03",
        "path": _portable_path(output_path),
        "rows": len(frame),
        "hours": NORMAL_YEAR_HOURS,
        "sensor_order": sensors,
        "labels": "none; this normal-only dataset contains no ATT_FLAG or other attack labels",
        "demand_generation": demand_metadata,
        "simulation": {
            "simulator": f"WNTR {wntr.__version__} / EPANET",
            "topology": "unaltered CTOWN.INP",
            "hydraulic_timestep_seconds": 900,
            "report_timestep_seconds": 3600,
            "demand_model": "PDA",
        },
        "ctown_sha256": sha256_file(inp_path),
        "dataset_sha256": sha256_file(output_path),
    }
    metadata_path.write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def _scenario_frame(
    base_network: Any,
    baseline_results: Any,
    spec: dict[str, Any],
    sensors: list[str],
) -> tuple[pd.DataFrame, dict[str, Any]]:
    start = int(spec["start_hour"])
    duration = int(spec["duration_hours"])
    end = start + duration
    baseline = sensor_frame(base_network, baseline_results, sensors)

    if spec["fault_family"] == "sensor_concealment":
        frame = baseline.copy()
        sensor = str(spec["fault_parameters"]["sensor"])
        held_value = float(frame.loc[start, sensor])
        frame.loc[start:end - 1, sensor] = held_value
        details = {
            "sensor": sensor,
            "held_value": held_value,
            "physical_network_modified": False,
        }
    else:
        fault_network = copy.deepcopy(base_network)
        _set_network_state(fault_network, baseline_results, start)
        configure_simulation(fault_network, duration, start)
        details = apply_scenario_fault(fault_network, spec)
        fault_results = wntr.sim.EpanetSimulator(fault_network).run_sim()
        fault_frame = sensor_frame(fault_network, fault_results, sensors, start)
        prefix = baseline.iloc[:start].copy()
        during_fault = fault_frame.iloc[:-1].copy()
        remainder = SCENARIO_HORIZON_HOURS - end
        suffix = pd.DataFrame(columns=["DATETIME", *sensors])
        if remainder:
            recovery_network = copy.deepcopy(base_network)
            _set_network_state(recovery_network, fault_results, -1)
            configure_simulation(recovery_network, remainder, end)
            recovery_results = wntr.sim.EpanetSimulator(recovery_network).run_sim()
            suffix = sensor_frame(recovery_network, recovery_results, sensors, end)
        frame = pd.concat([prefix, during_fault, suffix], ignore_index=True)
        frame = (
            frame.drop_duplicates("DATETIME", keep="last")
            .sort_values("DATETIME")
            .reset_index(drop=True)
        )

    frame["DATETIME"] = pd.to_datetime(frame["DATETIME"], errors="raise")
    frame = frame.iloc[:SCENARIO_HORIZON_HOURS].copy()
    frame[sensors] = frame[sensors].astype(float).round(2)
    frame["ATT_FLAG"] = (
        (frame["DATETIME"] >= BASE_START + pd.Timedelta(hours=start))
        & (frame["DATETIME"] < BASE_START + pd.Timedelta(hours=end))
    ).astype(np.int8)
    values = frame[sensors].to_numpy(dtype=float)
    if (
        len(frame) != SCENARIO_HORIZON_HOURS
        or not np.isfinite(values).all()
        or frame["ATT_FLAG"].sum() != duration
    ):
        raise ValueError("Scenario did not produce a complete, finite, correctly labelled week.")
    return frame, details


def generate_scenarios(
    inp_path: str | Path,
    sensors: list[str],
    output_dir: str | Path,
    seed: int,
    demand_seed: int,
    force: bool = False,
    minimum_unseen_scenarios: int = 50,
) -> tuple[pd.DataFrame, dict[str, Any]]:
    output_dir = Path(output_dir)
    scenarios_dir = output_dir / "scenarios"
    gt_path = output_dir / "synthetic_attack_ground_truth.csv"
    summary_path = output_dir / "scenario_simulation_summary.csv"
    if (scenarios_dir.exists() or gt_path.exists() or summary_path.exists()) and not force:
        raise FileExistsError(
            f"Refusing to overwrite existing scenario outputs under {output_dir}; "
            "pass --force after reviewing them."
        )
    scenarios_dir.mkdir(parents=True, exist_ok=True)
    network, demand_metadata = _configure_input_network(
        inp_path,
        demand_seed,
        demand_hours=NORMAL_YEAR_HOURS,
    )
    configure_simulation(network, SCENARIO_HORIZON_HOURS)
    baseline_results = wntr.sim.EpanetSimulator(network).run_sim()
    specs = generate_scenario_specs(network, seed, minimum_unseen_scenarios)
    rows = []
    for spec in specs:
        row = dict(spec)
        row["fault_parameters"] = json.dumps(spec["fault_parameters"], sort_keys=True)
        try:
            frame, details = _scenario_frame(network, baseline_results, spec, sensors)
            path = scenarios_dir / f"{spec['scenario_id']}.csv"
            frame.to_csv(
                path,
                index=False,
                date_format="%d/%m/%y %H",
                float_format="%.2f",
            )
            related_controls = details.get("changed_controls", [])
            if details.get("changed_control"):
                related_controls = [*related_controls, details["changed_control"]]
            affected_assets = [spec["asset_id"]]
            if spec["component_type"] == "Tank":
                affected_assets.extend(_assets_for_controls(network, related_controls))
            row.update({
                "simulation_success": True,
                "simulation_error": "",
                "scenario_csv": _portable_path(path),
                "scenario_sha256": sha256_file(path),
                "fault_details": json.dumps(details, sort_keys=True, default=float),
                "affected_components": ";".join(sorted(set(affected_assets))),
            })
        except Exception as exc:
            row.update({
                "simulation_success": False,
                "simulation_error": f"{type(exc).__name__}: {exc}",
                "scenario_csv": "",
                "scenario_sha256": "",
                "fault_details": "{}",
                "affected_components": spec["asset_id"],
            })
        rows.append(row)
        print(
            f"{spec['scenario_id']} {spec['family_variant']} {spec['fault_family']}: "
            f"{'ok' if row['simulation_success'] else row['simulation_error']}",
            flush=True,
        )

    ground_truth = pd.DataFrame(rows)
    ground_truth.to_csv(gt_path, index=False)
    summary_frame = ground_truth[[
        "scenario_id",
        "family_variant",
        "asset_id",
        "fault_family",
        "start_hour",
        "duration_hours",
        "simulation_success",
        "simulation_error",
    ]].copy()
    summary_frame.to_csv(summary_path, index=False)
    report = {
        "scenario_count": len(ground_truth),
        "successful_scenarios": int(ground_truth["simulation_success"].sum()),
        "failed_scenarios": int((~ground_truth["simulation_success"]).sum()),
        "unseen_scenarios": int((ground_truth["family_variant"] == "unseen").sum()),
        "successful_unseen_scenarios": int(
            ((ground_truth["family_variant"] == "unseen") & ground_truth["simulation_success"]).sum()
        ),
        "represented_assets": sorted(ground_truth["asset_id"].unique().tolist()),
        "variants": ground_truth["family_variant"].value_counts().to_dict(),
        "fault_families": ground_truth["fault_family"].value_counts().to_dict(),
        "scenario_seed": int(seed),
        "demand_seed": int(demand_seed),
        "demand_variability": demand_metadata,
        "ground_truth_path": _portable_path(gt_path),
        "summary_csv": _portable_path(summary_path),
    }
    (output_dir / "scenario_simulation_summary.json").write_text(
        json.dumps(report, indent=2, default=float) + "\n",
        encoding="utf-8",
    )
    return ground_truth, report


def paired_scenario_bootstrap(
    records: list[dict[str, Any]],
    method_a: str,
    method_b: str,
    metric: str,
    timing: str,
    n_resamples: int,
    seed: int,
) -> dict[str, Any]:
    """Use the shared paired bootstrap with scenario IDs as its resampling keys."""
    from src.evaluation.fair_localization import paired_attack_bootstrap

    normalized = []
    for row in records:
        if "scenario_id" not in row:
            raise ValueError("Scenario bootstrap record is missing scenario_id.")
        normalized.append({**row, "attack_id": str(row["scenario_id"])})
    result = paired_attack_bootstrap(
        normalized,
        method_a,
        method_b,
        metric=metric,
        timing=timing,
        n_resamples=n_resamples,
        seed=seed,
    )
    result["unit"] = "scenario_id; random-seed results averaged within each scenario first"
    result["n_scenarios"] = result["n_attacks"]
    result["n_unpaired_scenarios_a"] = result["n_unpaired_attacks_a"]
    result["n_unpaired_scenarios_b"] = result["n_unpaired_attacks_b"]
    return result
