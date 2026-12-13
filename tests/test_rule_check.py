from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))

from src.detection.rule_check import (
    assert_test_unlocked,
    parse_control_rules,
    rule_episodes,
    rule_violations,
)


def test_control_rule_parsing_has_expected_assets():
    rules = parse_control_rules(ROOT_DIR / "data" / "raw" / "CTOWN.INP")

    assert [rule.asset for rule in rules] == [
        "PU1",
        "PU2",
        "V2",
        "PU4",
        "PU5",
        "PU6",
        "PU7",
        "PU8",
        "PU10",
        "PU11",
    ]
    assert len(rules) == 10


def test_zero_violations_on_dataset03():
    dataset_path = ROOT_DIR / "data" / "raw" / "BATADAL_dataset03.csv"
    assert_test_unlocked(dataset_path)

    df = pd.read_csv(dataset_path)
    df.columns = df.columns.str.strip()
    rules = parse_control_rules(ROOT_DIR / "data" / "raw" / "CTOWN.INP")
    violations = rule_violations(df, rules, tol=0.0)

    assert not violations.to_numpy().any()


def test_hand_made_pu7_low_level_is_violation():
    rules = parse_control_rules(ROOT_DIR / "data" / "raw" / "CTOWN.INP")
    df = pd.DataFrame(
        {
            "L_T4": [2.0],
            "S_PU7": [0],
        }
    )

    with pytest.warns(RuntimeWarning) as warning_records:
        violations = rule_violations(df, rules, tol=0.0)

    warning_text = " ".join(str(record.message) for record in warning_records)
    assert "PU1/T1" in warning_text
    assert "L_T1" in warning_text
    assert "S_PU1" in warning_text
    assert bool(violations.loc[0, "PU7"])


def test_no_evaluable_rule_raises_value_error():
    rules = parse_control_rules(ROOT_DIR / "data" / "raw" / "CTOWN.INP")
    df = pd.DataFrame({"unrelated": [1.0]})

    with pytest.warns(RuntimeWarning):
        with pytest.raises(
            ValueError,
            match="No control rule can be evaluated",
        ):
            rule_violations(df, rules, tol=0.0)


def test_rule_episodes_merge_gaps_of_two_hours():
    rules = parse_control_rules(ROOT_DIR / "data" / "raw" / "CTOWN.INP")
    pu7_rule = next(rule for rule in rules if rule.asset == "PU7")
    index = pd.date_range("2026-01-01", periods=4, freq="h")
    df = pd.DataFrame(
        {
            "L_T4": [2.0, 4.0, 2.0, 2.0],
            "S_PU7": [0, 1, 0, 0],
        },
        index=index,
    )

    viol = rule_violations(df, [pu7_rule], tol=0.0)
    episodes = rule_episodes(viol, max_gap_h=2)

    assert len(episodes) == 1
    assert episodes[0]["asset"] == "PU7"
    assert episodes[0]["tank"] == "T4"
    assert episodes[0]["hours"] == 3
    assert episodes[0]["start"] == index[0]
    assert episodes[0]["end"] == index[3]
