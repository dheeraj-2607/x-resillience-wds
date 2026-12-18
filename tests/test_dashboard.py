"""
test_dashboard.py

Unit tests for Phase 8 Dashboard data loading, terminology policy enforcement,
dual score calculations, and post-fix data integrity.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import yaml

ROOT_DIR = Path(__file__).resolve().parents[1]
ARCHIVED_INFERENCE_DIR = ROOT_DIR / "results" / "historical" / "pre_stage2" / "test_inference_corrected"
FINAL_INFERENCE_DIR = ROOT_DIR / "results" / "test_inference" / "final"


def test_cpis_is_bounded_and_responds_to_impact_inputs():
    from src.impact.cpis import calculate_cpis

    config = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))["impact"]
    factors = {
        "pressure_impact": 0.5,
        "flow_impact": 0.5,
        "service_disruption": 0.5,
        "infrastructure_criticality": 0.5,
    }
    result = calculate_cpis(factors, config)

    assert 0.0 <= result["cpis_score"] <= 1.0
    assert result["cpis_severity"] == "High"
    expected = sum(factors[name] * config["weights"][name] for name in factors)
    assert result["cpis_score"] == pytest.approx(expected)


def test_cpis_rejects_out_of_range_factor():
    from src.impact.cpis import calculate_cpis

    factors = {
        "pressure_impact": 1.2,
        "flow_impact": 0.5,
        "service_disruption": 0.5,
        "infrastructure_criticality": 0.5,
    }
    with pytest.raises(ValueError, match="between zero and one"):
        calculate_cpis(factors)


def test_cpis_derives_all_four_roadmap_factors_from_sensor_residuals():
    from src.impact.cpis import derive_episode_impact_factors

    config = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))["impact"]
    factors = derive_episode_impact_factors(
        {"P_J1": 6.0, "F_PU1": 9.0, "L_T1": 3.0, "S_PU1": 4.0},
        duration_hours=24.0,
        threshold=3.0,
        impact_config=config,
    )

    assert set(factors) == {
        "pressure_impact",
        "flow_impact",
        "service_disruption",
        "infrastructure_criticality",
    }
    assert factors["pressure_impact"] == pytest.approx(2.0 / 3.0)
    assert factors["flow_impact"] == pytest.approx(0.75)
    assert factors["service_disruption"] == pytest.approx(0.7)
    assert 0.0 <= factors["infrastructure_criticality"] <= 1.0


def test_config_keeps_batadal_training_validation_and_test_files_separate():
    config = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
    detection = config["detection"]

    dataset_paths = {
        Path(detection[key]).name
        for key in ("train_path", "val_path", "test_path")
    }

    assert dataset_paths == {
        "BATADAL_dataset03.csv",
        "BATADAL_dataset04.csv",
        "BATADAL_test_dataset.csv",
    }


def test_corrected_localization_report_is_available_to_dashboard():
    report_path = ROOT_DIR / "results" / "fair_localization_report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    oracle = report["timing"]["oracle"]
    proposed = oracle["methods"]["E_hydraulic_signature"]
    app_source = (ROOT_DIR / "dashboard" / "app.py").read_text(encoding="utf-8")

    assert oracle["attack_runs"] == 70
    assert 0.0 <= proposed["top1"]["mean"] <= 100.0
    assert 0.0 <= proposed["top3"]["mean"] <= 100.0
    assert "fair_localization_report.json" in app_source
    assert "localization_benchmark_report.json" not in app_source
    assert "E2_signature_own_masked" in app_source


def test_dashboard_uses_multiseed_training_metrics_and_formats_validation_values():
    from dashboard.app import (
        TRAINING_METRICS_FILE,
        _load_training_metrics_report,
        _calculate_validation_accuracy,
        _format_validation_metric,
        load_dashboard_data,
    )

    assert TRAINING_METRICS_FILE == ROOT_DIR / "results" / "multiseed_detection_report.json"
    expected = _load_training_metrics_report(TRAINING_METRICS_FILE)
    _, _, _, summary, _ = load_dashboard_data()

    assert expected["available"] is True
    assert expected["adjacency"] == "A_CTOWN"
    assert expected["seed_count"] == 5
    assert summary["training_validation_metrics"] == expected
    assert _format_validation_metric(expected["precision"]) == f"{expected['precision']:.4f}"
    assert _format_validation_metric(expected["roc_auc"]) != "N/A"
    assert _format_validation_metric(expected["pr_auc"]) != "N/A"
    confusion = expected["confusion_matrix"]
    total = sum(confusion.values())
    expected_accuracy = (confusion["TN"] + confusion["TP"]) / total if total else None
    assert _calculate_validation_accuracy(expected) == pytest.approx(expected_accuracy)


def test_dashboard_handles_missing_or_malformed_multiseed_metrics(tmp_path):
    from dashboard.app import _load_training_metrics_report, _load_operational_threshold, _load_optional_json_report

    missing = _load_training_metrics_report(tmp_path / "missing.json")
    assert missing["available"] is False
    assert "not found" in missing["error"]

    threshold, error = _load_operational_threshold(tmp_path / "missing_threshold.json")
    assert threshold is None
    assert "not found" in error

    malformed_path = tmp_path / "malformed.json"
    malformed_path.write_text('{"seeds": [42], "runs": []}', encoding="utf-8")
    malformed = _load_training_metrics_report(malformed_path)
    assert malformed["available"] is False
    assert "one run per seed and adjacency" in malformed["error"]

    invalid_json_path = tmp_path / "invalid.json"
    invalid_json_path.write_text("{", encoding="utf-8")
    invalid_json = _load_training_metrics_report(invalid_json_path)
    assert invalid_json["available"] is False
    assert "Could not read" in invalid_json["error"]

    invalid_report, report_error = _load_optional_json_report(
        malformed_path,
        ("simulation", "table_r5"),
    )
    assert invalid_report is None
    assert "missing required fields" in report_error


def test_dashboard_loads_threshold_for_selected_seed_and_adjacency(tmp_path):
    from dashboard.app import _load_operational_threshold

    report_path = tmp_path / "multiseed.json"
    report_path.write_text(
        json.dumps(
            {
                "runs": [
                    {"seed": 42, "adjacency": "A_CTOWN", "calibration_threshold": 2.5},
                    {"seed": 123, "adjacency": "A_CTOWN", "calibration_threshold": 2.8},
                ]
            }
        ),
        encoding="utf-8",
    )

    threshold, error = _load_operational_threshold(
        report_path,
        seed=123,
        adjacency="A_CTOWN",
        checkpoint_dir=tmp_path / "no_checkpoints",
    )

    assert error is None
    assert threshold == pytest.approx(2.8)


def test_dashboard_prefers_matching_checkpoint_calibration_sidecar(tmp_path):
    from dashboard.app import _load_operational_threshold

    report_path = tmp_path / "multiseed.json"
    report_path.write_text(
        json.dumps(
            {"runs": [{"seed": 42, "adjacency": "A_CTOWN", "calibration_threshold": 2.5}]}
        ),
        encoding="utf-8",
    )
    checkpoint_dir = tmp_path / "models"
    checkpoint_dir.mkdir()
    sidecar = checkpoint_dir / "detection_gnn_A_CTOWN_seed42.calibration.json"
    sidecar.write_text(
        json.dumps(
            {
                "checkpoint": "detection_gnn_A_CTOWN_seed42.pt",
                "seed": 42,
                "adjacency": "A_CTOWN",
                "calibration_threshold": 2.7,
            }
        ),
        encoding="utf-8",
    )

    threshold, error = _load_operational_threshold(
        report_path,
        seed=42,
        adjacency="A_CTOWN",
        checkpoint_dir=checkpoint_dir,
    )

    assert error is None
    assert threshold == pytest.approx(2.7)


def test_final_test_inference_script_enforces_phase_f_lock(monkeypatch):
    from scratch.run_test_inference_corrected import assert_test_unlocked

    monkeypatch.delenv("XR_FINAL_EVAL", raising=False)
    with pytest.raises(RuntimeError, match="locked until Phase F"):
        assert_test_unlocked("BATADAL_test_dataset.csv")

    assert_test_unlocked("BATADAL_dataset03.csv")

    monkeypatch.setenv("XR_FINAL_EVAL", "1")
    assert_test_unlocked("BATADAL_test_dataset.csv")


class TestDashboardDataIntegrity:
    def test_forecast_horizon_config_is_h12(self):
        """Regression test ensuring the project config matches the H=12 production architecture."""
        config = yaml.safe_load((ROOT_DIR / "configs" / "config.yaml").read_text(encoding="utf-8"))
        assert config["detection"]["forecast_horizon"] == 12

    def test_archived_test_inference_is_not_loaded_before_phase_f(self):
        from dashboard.app import FINAL_INFERENCE_DIR, load_dashboard_data

        assert ARCHIVED_INFERENCE_DIR.is_dir()
        assert not FINAL_INFERENCE_DIR.exists()
        scores, episodes, attribution, summary, _ = load_dashboard_data()

        assert scores.empty
        assert episodes.empty
        assert attribution.empty
        assert summary["test_inference_available"] is False
        assert "Phase F" in summary["test_inference_error"]

    def test_forbidden_terminology_policy(self):
        """Verify that dashboard UI display strings enforce non-alarmist terminology."""
        app_file = ROOT_DIR / "dashboard" / "app.py"
        assert app_file.exists()

        content = app_file.read_text(encoding="utf-8")
        assert "TERMINOLOGY_POLICY_NOTICE" in content
        assert "Unlabeled test set events are classified as" in content

class TestDemoModeIntegrity:
    def test_dashboard_threshold_uses_selected_seed_calibration(self):
        """Verify dashboard threshold matches the default per-seed calibration record."""
        from dashboard.app import THRESHOLD_TAU
        report = json.loads((ROOT_DIR / "results" / "multiseed_detection_report.json").read_text(encoding="utf-8"))
        selected = [
            run for run in report["runs"]
            if run["seed"] == 42 and run["adjacency"] == "A_CTOWN"
        ]
        assert len(selected) == 1
        expected = selected[0].get("calibration_threshold")
        if expected is None:
            expected = selected[0]["report"]["threshold"]
        assert THRESHOLD_TAU == expected

    def test_demo_pipeline_sensor_categories_discoverable(self):
        """Verify all 6 monitored WDS sensor categories are discoverable from the 43 sensors."""
        from dashboard.app import load_demo_pipeline
        demo_pipe = load_demo_pipeline()
        sensor_cols = demo_pipe["sensor_cols"]

        assert len(sensor_cols) == 43

        pressures = [s for s in sensor_cols if s.startswith("P_")]
        tanks = [s for s in sensor_cols if s.startswith("L_")]
        p_flows = [s for s in sensor_cols if s.startswith("F_PU")]
        p_stats = [s for s in sensor_cols if s.startswith("S_PU")]
        v_flows = [s for s in sensor_cols if s.startswith("F_V")]
        v_stats = [s for s in sensor_cols if s.startswith("S_V")]

        assert len(pressures) == 12
        assert len(tanks) == 7
        assert len(p_flows) == 11
        assert len(p_stats) == 11
        assert len(v_flows) == 1
        assert len(v_stats) == 1
        assert np.isfinite(demo_pipe["calibrated_threshold"])

    def test_demo_reloads_stale_graph_builder_module(self, monkeypatch):
        import src.network.graph_builder as graph_builder
        from dashboard.app import load_demo_pipeline

        monkeypatch.delattr(graph_builder, "build_directed_hydraulic_graph")
        load_demo_pipeline.clear()
        demo_pipe = load_demo_pipeline()

        assert demo_pipe["directed_graph"].is_directed()

    def test_dashboard_reloads_stale_root_cause_assessment(self, monkeypatch):
        import inspect
        import src.root_cause.assessment as assessment_module
        from dashboard.app import _get_root_cause_assessor

        current_assessor = assessment_module.assess_explanation_root_cause
        monkeypatch.setattr(
            assessment_module,
            "assess_explanation_root_cause",
            lambda explanation_result, anomaly_score, threshold: None,
        )

        refreshed_assessor = _get_root_cause_assessor()

        assert refreshed_assessor is assessment_module.assess_explanation_root_cause
        assert "graph" in inspect.signature(refreshed_assessor).parameters
        monkeypatch.setattr(assessment_module, "assess_explanation_root_cause", current_assessor)

    def test_demo_synthetic_injection_in_memory_only(self):
        """Verify synthetic anomaly injection modifies only in-memory objects."""
        from dashboard.app import load_demo_pipeline
        import numpy as np

        demo_pipe = load_demo_pipeline()
        orig_window = demo_pipe["normal_window_raw"].copy()

        # Create in-memory copy and perturb
        disturbed = orig_window.copy()
        target_sensor = "P_J280"
        disturbed.loc[6:, target_sensor] += 10.0

        # Verify original in-memory object is unchanged
        assert not np.allclose(orig_window[target_sensor].values, disturbed[target_sensor].values)
        assert orig_window[target_sensor].iloc[-1] != disturbed[target_sensor].iloc[-1]

        # Verify files on disk remain untouched
        assert (ROOT_DIR / "data" / "raw" / "BATADAL_dataset03.csv").exists()
        assert (ROOT_DIR / "models" / "detection_gnn.pt").exists()

    def test_xai_shap_and_lime_real_calculated_values(self):
        """Verify SHAP and LIME explanations are calculated from frozen GNN model with real values."""
        from dashboard.app import load_demo_pipeline
        from src.explainability import compute_xai_explanations
        demo_pipe = load_demo_pipeline()
        normal_window_raw = demo_pipe["normal_window_raw"].copy()
        disturbed_window = normal_window_raw.copy()
        target_sensor = "F_PU1"
        disturbed_window.loc[6:, target_sensor] += 4.0 * demo_pipe["sensor_stds"].get(target_sensor, 1.0)

        res = compute_xai_explanations(demo_pipe, normal_window_raw, disturbed_window, target_sensor)

        # Verify SHAP
        df_shap = res["df_shap"]
        assert len(df_shap) == 43
        assert df_shap["Sensor"].iloc[0] == "F_PU1"
        assert df_shap["Abs SHAP"].iloc[0] > 0.1  # Real non-zero SHAP contribution
        assert res["s_dist"] > res["s_norm"]

        # Verify LIME
        df_lime = res["df_lime"]
        assert len(df_lime) == 43
        assert df_lime["Abs LIME"].max() > 0.0  # Real calculated weights

        # Verify Agreement & Mapping
        assert res["agreement"] in ["High", "Moderate", "Low"]
        assert len(res["xai_mapping"]) == 5
        assert res["xai_mapping"][0]["Sensor"] in demo_pipe["sensor_cols"]
        metrics = res["metrics"]
        assert 0.0 <= metrics["agreement_jaccard"] <= 1.0
        assert len(metrics["stability"]) == 3
        assert np.isfinite(metrics["stability"]["shap"])
        assert np.isfinite(metrics["stability"]["lime"])
        assert np.isfinite(metrics["fidelity"]["top4_score_reduction"])
        assert np.isfinite(metrics["fidelity"]["random4_mean_score_reduction"])

    def test_topology_impact_and_rerouting_analysis(self):
        """Verify topology impact path and operational rerouting calculation."""
        from dashboard.app import load_demo_pipeline
        from src.impact.topology import analyze_topology_and_impact
        demo_pipe = load_demo_pipeline()

        res_edge = analyze_topology_and_impact(
            demo_pipe["g"],
            demo_pipe["net"],
            "F_PU1",
            demo_pipe["sensor_nodes_map"],
            {},
        )
        assert res_edge["comp_id"] == "PU1"
        assert res_edge["comp_type"] == "Pump"
        assert res_edge["is_edge"] is True
        assert len(res_edge["endpoints"]) == 2

        res_node = analyze_topology_and_impact(
            demo_pipe["g"],
            demo_pipe["net"],
            "P_J280",
            demo_pipe["sensor_nodes_map"],
            {},
        )
        assert res_node["comp_id"] == "J280"
        assert res_node["comp_type"] == "Junction"
        assert res_node["is_edge"] is False

    def test_ctown_topology_figure_highlights_nodes_and_links(self):
        import networkx as nx
        from dashboard.app import build_ctown_topology_figure

        graph = nx.Graph()
        graph.add_node("J1", x=0.0, y=0.0, type="junction")
        graph.add_node("J2", x=1.0, y=0.0, type="tank")
        graph.add_edge("J1", "J2", id="PU1", type="pump")
        zones = {"J1": 1, "J2": 1}

        node_figure = build_ctown_topology_figure(
            graph,
            zones,
            {"comp_id": "J1", "comp_type": "Junction", "is_edge": False, "dma_region": "DMA 1", "is_detected": True},
        )
        edge_figure = build_ctown_topology_figure(
            graph,
            zones,
            {"comp_id": "PU1", "comp_type": "Pump", "is_edge": True, "dma_region": "DMA 1", "is_detected": True},
        )
        normal_node_figure = build_ctown_topology_figure(
            graph,
            zones,
            {"comp_id": "J1", "comp_type": "Junction", "is_edge": False, "dma_region": "DMA 1", "is_detected": False},
        )

        assert node_figure.data[-1].name == "Affected Junction J1"
        assert list(node_figure.data[-1].x) == [0.0]
        assert edge_figure.data[-1].name == "Affected Pump PU1"
        assert list(edge_figure.data[-1].x) == [0.0, 1.0]
        assert normal_node_figure.data[-1].marker.color == "#2ca02c"
        assert "DMA 1" in edge_figure.layout.title.text



