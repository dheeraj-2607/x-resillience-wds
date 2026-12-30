from __future__ import annotations

import numpy as np
import pytest

from src.explainability.evaluate_explanations import (
    _evaluate_window,
    _jaccard,
    _sensor_coefficients,
)


def test_jaccard_overlap_for_top_five_sets():
    assert _jaccard({"P1", "P2", "P3"}, {"P2", "P3", "P4"}) == pytest.approx(0.5)
    assert _jaccard(set(), set()) == 1.0


def test_calibration_coefficients_reconstruct_channelwise_projection():
    reference = np.zeros((2, 2), dtype=float)
    attack = np.ones((2, 2), dtype=float)
    calibration = np.array([
        [[0.25, 0.5], [0.25, 0.5]],
        [[0.75, 0.1], [0.75, 0.1]],
    ])

    coefficients = _sensor_coefficients(calibration, reference, attack)
    assert np.allclose(coefficients, [[0.25, 0.5], [0.75, 0.1]])


def test_window_quality_returns_per_sensor_shap_and_lime_values():
    rng = np.random.default_rng(7)
    calibration = rng.normal(size=(8, 2, 5)).astype(np.float32)
    attack_window = rng.normal(size=(2, 5)).astype(np.float32)
    target = rng.normal(size=(2, 5)).astype(np.float32)

    def predict_fn(windows):
        repeated = windows.mean(axis=1)[:, None, :]
        return np.repeat(repeated, 2, axis=1)

    result = _evaluate_window(
        predict_fn=predict_fn,
        calibration_windows=calibration,
        attack_window=attack_window,
        attack_target=target,
        variance=np.ones((2, 5), dtype=float),
        sensors=["P_J1", "F_PU1", "L_T1", "P_J2", "L_T2"],
        seed=11,
        n_permutations=2,
        lime_samples=64,
    )

    assert set(result["shap_values"]) == {"P_J1", "F_PU1", "L_T1", "P_J2", "L_T2"}
    assert set(result["lime_values"]) == {"P_J1", "F_PU1", "L_T1", "P_J2", "L_T2"}
    assert all(np.isfinite(list(result["shap_values"].values())))
    assert all(np.isfinite(list(result["lime_values"].values())))


def test_dataset04_explanation_runner_refuses_final_eval_unlock(monkeypatch):
    from scripts.phase2_e1_dataset04 import run

    monkeypatch.setenv("XR_FINAL_EVAL", "1")

    with pytest.raises(RuntimeError, match="must run with XR_FINAL_EVAL unset"):
        run()