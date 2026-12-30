"""Control-rule checks for pump and valve states."""

from __future__ import annotations

import os
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Union

import pandas as pd


@dataclass
class ControlRule:
    asset: str
    tank: str
    on_below: float
    off_above: float


def assert_test_unlocked(path: Union[str, os.PathLike[str]]) -> None:
    """Reject access to the locked BATADAL test dataset unless explicitly unlocked."""
    if "test_dataset" in str(path) and os.environ.get("XR_FINAL_EVAL") != "1":
        raise RuntimeError(
            "Test set is locked until Phase F (set XR_FINAL_EVAL=1 only for the final run)."
        )


def parse_control_rules(inp_path: Union[str, os.PathLike[str]]) -> list[ControlRule]:
    """Parse LINK OPEN/CLOSED IF NODE tank rules from an EPANET [CONTROLS] section."""
    path = Path(inp_path)
    text = path.read_text(encoding="utf-8")

    section: list[str] = []
    in_controls = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("[") and stripped.endswith("]"):
            if stripped.upper() == "[CONTROLS]":
                in_controls = True
                continue
            if in_controls:
                break
        if in_controls:
            section.append(line)

    open_rules: dict[tuple[str, str], float] = {}
    closed_rules: dict[tuple[str, str], float] = {}
    pattern = re.compile(
        r"^\s*LINK\s+(?P<asset>\S+)\s+"
        r"(?:OPEN|CLOSED)\b.*?\bIF\s+NODE\s+(?P<tank>\S+)\s+"
        r"(BELOW|ABOVE)\s+(?P<threshold>[+-]?(?:\d+(?:\.\d*)?|\.\d+))",
        re.IGNORECASE,
    )

    for line in section:
        match = pattern.match(line)
        if not match:
            continue
        asset = match.group("asset")
        tank = match.group("tank")
        action = re.search(r"\b(OPEN|CLOSED)\b", line, re.IGNORECASE)
        if action is None:
            continue
        threshold = float(match.group("threshold"))
        key = (asset, tank)
        if action.group(1).upper() == "OPEN":
            open_rules[key] = threshold
        else:
            closed_rules[key] = threshold

    rules: list[ControlRule] = []
    for key in dict.fromkeys([*open_rules, *closed_rules]):
        asset, tank = key
        if key not in open_rules or key not in closed_rules:
            raise ValueError(
                f"Incomplete control rule for asset {asset} and tank {tank}: "
                "both OPEN/BELow and CLOSED/ABOVE are required"
            )
        rules.append(
            ControlRule(
                asset=asset,
                tank=tank,
                on_below=open_rules[key],
                off_above=closed_rules[key],
            )
        )
    return rules


def rule_violations(
    df: pd.DataFrame,
    rules: Iterable[ControlRule],
    tol: float = 0.0,
) -> pd.DataFrame:
    """Return one boolean violation column per controlled asset."""
    out = pd.DataFrame(index=df.index)
    level_columns: dict[str, pd.Series] = {}
    status_columns: dict[str, pd.Series] = {}
    rules = list(rules)
    evaluated = 0

    for rule in rules:
        level_col = f"L_{rule.tank}"
        status_col = f"S_{rule.asset}"
        missing = [col for col in (level_col, status_col) if col not in df.columns]
        if missing:
            warnings.warn(
                f"Control rule {rule.asset}/{rule.tank}: missing required column(s): "
                f"{', '.join(missing)}",
                RuntimeWarning,
                stacklevel=2,
            )
            continue

        level = pd.to_numeric(df[level_col], errors="coerce")
        status = pd.to_numeric(df[status_col], errors="coerce")
        out[rule.asset] = (
            ((level < rule.on_below - tol) & (status == 0))
            | ((level > rule.off_above + tol) & (status == 1))
        )
        level_columns[rule.asset] = level
        status_columns[rule.asset] = status
        evaluated += 1

    if evaluated == 0:
        raise ValueError("No control rule can be evaluated because required columns are missing")

    out.attrs["control_level_columns"] = level_columns
    out.attrs["control_status_columns"] = status_columns
    out.attrs["control_rules"] = {
        rule.asset: rule
        for rule in rules
        if rule.asset in out.columns
    }
    return out


def rule_episodes(
    viol: pd.DataFrame,
    max_gap_h: float = 2,
) -> list[dict]:
    """Build one episode per asset, merging violations separated by at most max_gap_h."""
    episodes: list[dict] = []
    level_columns = viol.attrs.get("control_level_columns", {})
    status_columns = viol.attrs.get("control_status_columns", {})
    control_rules = viol.attrs.get("control_rules", {})

    for asset in viol.columns:
        true_positions = list(viol.index[viol[asset].fillna(False).to_numpy()])
        if not true_positions:
            continue

        runs: list[list] = [[true_positions[0]]]
        for position in true_positions[1:]:
            previous = runs[-1][-1]
            gap = _hours_between(previous, position)
            if gap <= max_gap_h:
                runs[-1].append(position)
            else:
                runs.append([position])

        rule = control_rules.get(asset)
        level = level_columns.get(asset)
        status = status_columns.get(asset)

        for run in runs:
            reason = ""
            if rule is not None and level is not None and status is not None:
                first = run[0]
                tank_level = level.loc[first]
                asset_status = status.loc[first]
                if pd.notna(tank_level) and pd.notna(asset_status):
                    if tank_level < rule.on_below:
                        reason = (
                            f"{asset} OFF while {rule.tank} = {float(tank_level):.2f} m "
                            f"(< ON threshold {rule.on_below:.2f} m)"
                        )
                    elif tank_level > rule.off_above:
                        reason = (
                            f"{asset} ON while {rule.tank} = {float(tank_level):.2f} m "
                            f"(> OFF threshold {rule.off_above:.2f} m)"
                        )

            episode = {
                "start": run[0],
                "end": run[-1],
                "asset": asset,
                "tank": rule.tank if rule is not None else None,
                "hours": len(run),
            }
            episode["reason"] = reason
            episodes.append(episode)

    return episodes


def _hours_between(left: object, right: object) -> float:
    if isinstance(left, pd.Timestamp) and isinstance(right, pd.Timestamp):
        return (right - left).total_seconds() / 3600.0
    try:
        return float(right) - float(left)
    except (TypeError, ValueError):
        return 0.0
