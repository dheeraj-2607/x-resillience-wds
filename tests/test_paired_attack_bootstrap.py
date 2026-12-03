from __future__ import annotations

import numpy as np
import pytest

from src.evaluation.fair_localization import paired_attack_bootstrap


def _record(attack_id, seed, timing, a, b):
    return {
        "attack_id": attack_id,
        "dataset": "Test",
        "seed": seed,
        "timing": timing,
        "Method_A_top1": a,
        "Method_A_top3": a,
        "Method_B_top1": b,
        "Method_B_top3": b,
    }


def test_identical_methods_have_zero_difference():
    records = [
        _record(1, 42, "oracle", True, True),
        _record(2, 42, "oracle", False, False),
    ]
    result = paired_attack_bootstrap(
        records, "Method_A", "Method_A", metric="top3", n_resamples=100
    )
    assert result["point_difference_pct"] == 0.0
    assert result["ci95"][0] == 0.0
    assert result["ci95"][1] == 0.0


def test_fixed_seed_is_deterministic_and_ci_is_ordered():
    records = [
        _record(1, 42, "oracle", True, False),
        _record(1, 123, "oracle", True, False),
        _record(2, 42, "oracle", False, True),
        _record(2, 123, "oracle", False, True),
    ]
    first = paired_attack_bootstrap(
        records, "Method_A", "Method_B", metric="top3", n_resamples=500, seed=17
    )
    second = paired_attack_bootstrap(
        records, "Method_A", "Method_B", metric="top3", n_resamples=500, seed=17
    )
    assert first == second
    assert first["ci95"][0] <= first["ci95"][1]


def test_a_only_and_b_only_counts_are_correct():
    records = [
        _record(1, 42, "oracle", True, False),
        _record(2, 42, "oracle", False, True),
        _record(3, 42, "oracle", True, True),
    ]
    result = paired_attack_bootstrap(
        records, "Method_A", "Method_B", n_resamples=100, seed=3
    )
    assert result["a_only"] == 1
    assert result["b_only"] == 1
    assert result["n_attacks"] == 3
    assert result["point_difference_pct"] == 0.0


def test_multiple_seeds_are_averaged_at_attack_level():
    records = [
        _record(1, 42, "oracle", True, False),
        _record(1, 123, "oracle", False, False),
        _record(2, 42, "oracle", False, True),
        _record(2, 123, "oracle", False, True),
    ]
    result = paired_attack_bootstrap(
        records, "Method_A", "Method_B", n_resamples=100, seed=5
    )
    assert result["n_attacks"] == 2
    assert result["n_seeds"] == 2
    assert result["n_paired_runs"] == 4
    assert result["a_only"] == 1
    assert result["b_only"] == 2
    assert result["point_difference_pct"] == -25.0


def test_duplicate_attack_seed_records_are_averaged():
    records = [
        _record(1, 42, "oracle", True, True),
        _record(1, 42, "oracle", False, True),
    ]
    result = paired_attack_bootstrap(
        records, "Method_A", "Method_B", n_resamples=100, seed=5
    )
    assert result["n_attacks"] == 1
    assert result["n_seeds"] == 1
    assert result["n_paired_runs"] == 1
    assert result["a_only"] == 0
    assert result["b_only"] == 1
    assert result["point_difference_pct"] == pytest.approx(-50.0)


def test_missing_attacks_do_not_create_cross_attack_pairs():
    records = [
        _record(1, 42, "oracle", True, False),
        _record(3, 42, "oracle", False, True),
    ]
    result = paired_attack_bootstrap(
        records, "Method_A", "Method_B", n_resamples=100, seed=9
    )
    assert result["n_attacks"] == 2
    assert result["point_difference_pct"] == 0.0
    assert result["n_unpaired_attacks_a"] == 0
    assert result["n_unpaired_attacks_b"] == 0


def test_partial_method_records_fail_clearly():
    record = _record(3, 123, "oracle", True, False)
    del record["Method_B_top3"]
    with pytest.raises(ValueError, match="Incomplete paired record"):
        paired_attack_bootstrap(
            [_record(3, 42, "oracle", True, False), record],
            "Method_A",
            "Method_B",
            n_resamples=10,
        )


def test_incomplete_seed_coverage_fails_clearly():
    records = [
        _record(1, 42, "oracle", True, False),
        _record(1, 123, "oracle", True, False),
        _record(1, 999, "oracle", True, False),
    ]
    records[2]["Method_B_top3"] = None
    with pytest.raises(ValueError, match="Inconsistent seed coverage"):
        paired_attack_bootstrap(
            records, "Method_A", "Method_B", n_resamples=10, seed=1
        )


def test_missing_columns_zero_resamples_and_invalid_values_fail():
    records = [_record(1, 42, "oracle", True, False)]
    with pytest.raises(KeyError, match="Missing method column"):
        paired_attack_bootstrap(records, "Missing", "Method_B", n_resamples=10)
    with pytest.raises(ValueError, match="n_resamples"):
        paired_attack_bootstrap(records, "Method_A", "Method_B", n_resamples=0)

    records[0]["Method_A_top3"] = 2.0
    with pytest.raises(ValueError, match="Inconsistent Method_A_top3"):
        paired_attack_bootstrap(records, "Method_A", "Method_B", n_resamples=10)


def test_empty_records_fail_clearly():
    with pytest.raises(ValueError, match="No records found"):
        paired_attack_bootstrap([], "Method_A", "Method_B", n_resamples=10)


def test_bootstrap_uses_the_same_sample_indices_for_both_methods(monkeypatch):
    calls = []

    class FixedRng:
        def integers(self, low, high, size):
            calls.append(("sample", low, high, size))
            return np.array([0, 0])

    monkeypatch.setattr(
        "src.evaluation.fair_localization.np.random.default_rng",
        lambda seed: FixedRng(),
    )
    records = [
        _record(1, 42, "oracle", True, False),
        _record(2, 42, "oracle", False, True),
    ]
    result = paired_attack_bootstrap(
        records, "Method_A", "Method_B", n_resamples=1, seed=11
    )
    assert calls == [("sample", 0, 2, 2)]
    assert result["point_difference_pct"] == 0.0
