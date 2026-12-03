from __future__ import annotations

import inspect

import numpy as np
import pytest

from scripts.generate_synthetic_attacks import _select_detector_evidence


def test_synthetic_localization_uses_highest_scoring_predicted_alarm():
    scores = np.array([4.0, 3.0, 8.0])
    residuals = np.array([[1.0, 1.0], [2.0, 2.0], [3.0, 3.0]])
    predicted = np.array([True, False, True])

    index, evidence = _select_detector_evidence(scores, residuals, predicted)

    assert index == 2
    np.testing.assert_array_equal(evidence, residuals[2])
    assert {"attack_type", "target_component", "start_time", "end_time"}.isdisjoint(
        inspect.signature(_select_detector_evidence).parameters
    )


def test_synthetic_localization_returns_no_evidence_without_an_alarm():
    result = _select_detector_evidence(
        np.array([1.0, 2.0]),
        np.ones((2, 3)),
        np.array([False, False]),
    )

    assert result is None


def test_synthetic_localization_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="matching one-dimensional"):
        _select_detector_evidence(np.ones(2), np.ones((2, 3)), np.ones(1, dtype=bool))
