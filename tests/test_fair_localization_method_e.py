from __future__ import annotations

import inspect

import networkx as nx
import numpy as np
import pandas as pd

import src.evaluation.fair_localization as fair_localization


def _benchmark_inputs(attack_metadata):
    graph = nx.DiGraph()
    graph.add_node("T1", type="tank")
    graph.add_nodes_from(["J1", "J2", "J3"])
    graph.add_edge("J1", "J2", type="pump", id="PU1", weight=1.0)
    graph.add_edge("J2", "J3", type="valve", id="V2", weight=1.0)
    sensors = ["L_T1", "F_PU1", "F_V2"]
    sensor_nodes = {"L_T1": {"T1"}, "F_PU1": {"J1", "J2"}, "F_V2": {"J2", "J3"}}
    timestamps = pd.Series([pd.Timestamp("2017-01-16 12:00")])
    windows = np.ones((1, 12, 3), dtype=np.float32)
    targets = np.zeros_like(windows)
    attack = {
        "dataset": "Test Dataset",
        "attack_id": 8,
        "attack_type": "Sensor Spoofing/Concealment",
        "start_time": "2017-01-16 00:00",
        "end_time": "2017-01-17 00:00",
        "target_component": "SECRET_TARGET",
        "component_type": "Secret",
        "affected_sensors": "L_T1",
        "concealed_sensor": "L_T1",
        **attack_metadata,
    }
    assets = ["Tank T1", "Pump PU1", "Valve V2"]
    signatures = {
        "signatures": np.array([[1.0, 0.2, 0.1], [0.1, 1.0, 0.2], [0.1, 0.2, 1.0]]),
        "asset_labels": assets,
        "sensors": sensors,
    }
    return {
        "predict_fn": lambda values: values * 0.5,
        "variance": np.ones((12, 3)),
        "threshold": 0.0,
        "calibration_windows": np.zeros((2, 12, 3), dtype=np.float32),
        "datasets": {"Test Dataset": (windows, targets, timestamps)},
        "attacks": pd.DataFrame([attack]),
        "sensors": sensors,
        "directed_graph": graph,
        "sensor_nodes": sensor_nodes,
        "dma_zones": {},
        "hydraulic_signatures": signatures,
        "seed": 42,
        "n_permutations": 1,
    }


def _rankings(records):
    ranking_fields = (
        "E_hydraulic_signature_top3_list",
        "E_hydraulic_cosine_scores",
        "E2_signature_own_masked_top3_list",
        "E2_hydraulic_cosine_scores",
        "E_masked_sensor_channels",
    )
    return [{field: record[field] for field in ranking_fields} for record in records]


def test_method_e_rankings_are_invariant_to_ground_truth_metadata(monkeypatch):
    assert "E_hydraulic_signature" in fair_localization.METHODS
    assert "E2_signature_own_masked" in fair_localization.METHODS

    calls = []
    original_e = fair_localization.signature_ranking
    original_e2 = fair_localization.signature_ranking_own_masked

    def observe_e(*args, **kwargs):
        calls.append(("E", args, kwargs))
        return original_e(*args, **kwargs)

    def observe_e2(*args, **kwargs):
        calls.append(("E2", args, kwargs))
        return original_e2(*args, **kwargs)

    monkeypatch.setattr(fair_localization, "signature_ranking", observe_e)
    monkeypatch.setattr(fair_localization, "signature_ranking_own_masked", observe_e2)

    original = fair_localization.evaluate_model(**_benchmark_inputs({}))
    shuffled = fair_localization.evaluate_model(**_benchmark_inputs({
        "attack_type": "Actuator Manipulation",
        "target_component": "DIFFERENT_TARGET",
        "component_type": "Different",
        "affected_sensors": "F_PU1",
        "concealed_sensor": "F_PU1",
    }))

    assert _rankings(original) == _rankings(shuffled)
    assert all(record["E_masked_sensor_channels"] == [] for record in original + shuffled)
    assert len(calls) == 8
    assert all(
        (name == "E" and kwargs == {"excluded_sensors": set()})
        or (name == "E2" and not kwargs)
        for name, _, kwargs in calls
    )
    assert all(
        "SECRET_TARGET" not in repr(args) and "DIFFERENT_TARGET" not in repr(args)
        for _, args, _ in calls
    )
    assert "target_component" not in inspect.signature(original_e).parameters
    assert "attack_type" not in inspect.signature(original_e).parameters
    assert "concealed_sensor" not in inspect.signature(original_e).parameters


def test_e_and_e2_use_the_same_interface_for_concealment_and_actuator_metadata():
    concealment = fair_localization.evaluate_model(**_benchmark_inputs({}))
    actuator = fair_localization.evaluate_model(**_benchmark_inputs({
        "attack_type": "Actuator Manipulation",
        "target_component": "PU1",
        "component_type": "Pump",
        "affected_sensors": "F_PU1",
        "concealed_sensor": None,
    }))

    assert _rankings(concealment) == _rankings(actuator)
    assert all(record["E_masked_sensor_channels"] == [] for record in concealment + actuator)


def test_detector_event_rankings_do_not_depend_on_ground_truth_intervals(monkeypatch):
    observed = []
    original_e = fair_localization.signature_ranking
    original_e2 = fair_localization.signature_ranking_own_masked

    def observe_e(*args, **kwargs):
        observed.append(("E", np.asarray(args[0]).copy(), kwargs))
        return original_e(*args, **kwargs)

    def observe_e2(*args, **kwargs):
        observed.append(("E2", np.asarray(args[0]).copy(), kwargs))
        return original_e2(*args, **kwargs)

    monkeypatch.setattr(fair_localization, "signature_ranking", observe_e)
    monkeypatch.setattr(fair_localization, "signature_ranking_own_masked", observe_e2)

    fair_localization.evaluate_model(**_benchmark_inputs({
        "start_time": "2017-01-16 00:00",
        "end_time": "2017-01-17 00:00",
    }))
    first_detector_inputs = observed[:2]
    observed.clear()
    fair_localization.evaluate_model(**_benchmark_inputs({
        "start_time": "2017-01-18 00:00",
        "end_time": "2017-01-19 00:00",
    }))
    second_detector_inputs = observed[:2]

    assert [call[0] for call in first_detector_inputs] == ["E", "E2"]
    assert [call[0] for call in second_detector_inputs] == ["E", "E2"]
    for first, second in zip(first_detector_inputs, second_detector_inputs):
        np.testing.assert_array_equal(first[1], second[1])
        assert first[2] == second[2]


def test_evaluate_model_uses_the_declared_pagerank_alpha(monkeypatch):
    observed = []
    original = fair_localization.rank_upstream_components

    def capture(*args, **kwargs):
        observed.append(kwargs["alpha"])
        return original(*args, **kwargs)

    monkeypatch.setattr(fair_localization, "rank_upstream_components", capture)
    records = fair_localization.evaluate_model(
        **_benchmark_inputs({}),
        pagerank_alpha=0.85,
        include_graph_methods=True,
    )

    assert "C_ppr_only_graph" not in fair_localization.METHODS
    assert "D_proposed_ppr_plus_shap" not in fair_localization.METHODS
    assert all(
        "C_ppr_only_graph_top3" in row
        and "D_proposed_ppr_plus_shap_top3" in row
        for row in records
    )
    assert observed
    assert set(observed) == {0.85}
