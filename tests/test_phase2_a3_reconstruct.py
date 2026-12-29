from __future__ import annotations

import numpy as np
import pytest

from scripts.phase2_a3_reconstruct import _aggregate, run


def test_aggregation_scores_match_mean_max_and_top_three():
    sensor_scores = np.asarray([
        [1.0, 3.0, 2.0, 4.0],
        [0.0, 6.0, 3.0, 9.0],
    ])

    scores = _aggregate(sensor_scores)

    assert scores["mean"].tolist() == pytest.approx([2.5, 4.5])
    assert scores["max"].tolist() == pytest.approx([4.0, 9.0])
    assert scores["top3"].tolist() == pytest.approx([3.0, 6.0])


def test_aggregation_rejects_too_few_sensors():
    with pytest.raises(ValueError, match="at least 3 sensors"):
        _aggregate(np.ones((2, 2)))


def test_reconstruction_refuses_final_eval_unlock(monkeypatch):
    monkeypatch.setenv("XR_FINAL_EVAL", "1")

    with pytest.raises(RuntimeError, match="before the final test-set unlock"):
        run()
