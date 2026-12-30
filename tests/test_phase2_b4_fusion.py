import numpy as np
import pytest

from scripts.phase2_b4_fusion import _or_flags, _unique_counts


def test_or_flags_combines_aligned_detector_alarms():
    actual = _or_flags(
        np.array([False, True, False]),
        np.array([False, False, True]),
    )

    np.testing.assert_array_equal(actual, [False, True, True])


def test_or_flags_rejects_misaligned_inputs():
    with pytest.raises(ValueError, match="equal lengths"):
        _or_flags(np.array([False]), np.array([False, True]))


def test_unique_counts_only_counts_exclusive_attack_detections():
    counts = _unique_counts({
        "B1": {"A1", "A2"},
        "B2": {"A2"},
        "GNN_mean": {"A3"},
    })

    assert counts == {"B1": 1, "B2": 0, "GNN_mean": 1}
