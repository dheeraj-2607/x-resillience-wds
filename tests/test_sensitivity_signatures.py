from __future__ import annotations

import numpy as np
import pytest

from src.root_cause.sensitivity_signatures import (
    signature_ranking,
    signature_ranking_own_masked,
)


def test_signature_ranking_uses_cosine_similarity_and_explicit_exclusions():
    sensors = ["L_T1", "F_PU1", "P_J1"]
    assets = ["Tank T1", "Pump PU1", "Valve V2"]
    signatures = np.array([
        [1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
        [1.0, 1.0, 0.0],
    ])

    unmasked = signature_ranking(np.array([1.0, 0.0, 0.0]), signatures, assets, sensors)
    assert unmasked[0][0] == "Tank T1"
    masked = signature_ranking(
        np.array([1.0, 0.0, 0.0]),
        signatures,
        assets,
        sensors,
        excluded_sensors={"L_T1"},
    )
    assert {asset for asset, _ in masked} == set(assets)
    assert all(score == 0.0 for _, score in masked)
    assert signature_ranking(
        np.array([1.0, 0.0, 0.0]),
        signatures,
        assets,
        sensors,
        excluded_sensors={"NOT_A_SENSOR"},
    ) == unmasked


def test_candidate_own_masked_ranking_excludes_only_each_candidates_channels():
    sensors = ["L_T1", "F_PU1", "P_J1", "UNKNOWN"]
    assets = ["Tank T1", "Pump PU1", "Valve V2"]
    signatures = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [1.0, 1.0, 0.0, 0.0],
    ])
    component = {"L_T1": "Tank T1", "F_PU1": "Pump PU1", "P_J1": None}.get

    ranking = signature_ranking_own_masked(
        np.array([1.0, 1.0, 0.0, 0.0]),
        signatures,
        assets,
        sensors,
        component,
    )

    assert ranking == [
        ("Valve V2", pytest.approx(1.0)),
        ("Pump PU1", 0.0),
        ("Tank T1", 0.0),
    ]


def test_signature_rankings_handle_zero_norms_and_break_ties_deterministically():
    sensors = ["L_T1", "F_PU1"]
    assets = ["Valve V2", "Tank T1", "Pump PU1"]
    signatures = np.zeros((3, 2))
    evidence = np.zeros(2)

    assert signature_ranking(evidence, signatures, assets, sensors) == [
        ("Pump PU1", 0.0),
        ("Tank T1", 0.0),
        ("Valve V2", 0.0),
    ]
    assert signature_ranking_own_masked(
        evidence, signatures, assets, sensors, lambda _: None
    ) == [
        ("Pump PU1", 0.0),
        ("Tank T1", 0.0),
        ("Valve V2", 0.0),
    ]


def test_signature_ranking_rejects_mismatched_shapes():
    with pytest.raises(ValueError, match="Evidence vector length"):
        signature_ranking(np.ones(2), np.ones((1, 3)), ["Tank T1"], ["L_T1", "P_J1", "F_PU1"])