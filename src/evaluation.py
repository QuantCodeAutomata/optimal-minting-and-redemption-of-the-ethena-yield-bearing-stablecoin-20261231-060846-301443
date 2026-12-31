"""Comparison of computed values with the values printed in the paper, and table output."""

from decimal import Decimal
from pathlib import Path

import pandas as pd

from src import config


def rounding_half_unit(printed: str) -> float:
    """Half a unit of the last digit of a number as printed, e.g. "0.002" -> 0.0005."""
    return 0.5 * 10.0 ** Decimal(printed).as_tuple().exponent


def relative_difference(computed: float, printed: str) -> float:
    """(computed - paper) / |paper|."""
    paper = float(printed)
    if paper == 0:
        raise ValueError("relative difference to zero is undefined")
    return (computed - paper) / abs(paper)


def verdict(computed: float, printed: str) -> str:
    """Classify a computed value against the number printed in the paper.

    "reproduced": within the rounding of the printed number, or within
    REPRODUCED_TOL with the same sign; "not reproduced": opposite sign or more than
    MATERIAL_TOL away; "partially reproduced" otherwise.
    """
    paper = float(printed)
    if abs(computed - paper) <= rounding_half_unit(printed):
        return "reproduced"
    difference = abs(relative_difference(computed, printed))
    if computed * paper <= 0 or difference > config.MATERIAL_TOL:
        return "not reproduced"
    return "reproduced" if difference <= config.REPRODUCED_TOL else "partially reproduced"


def comparison_table(rows: list[tuple[str, str, float]]) -> pd.DataFrame:
    """Table of (metric, paper value as printed, computed value) with verdicts."""
    return pd.DataFrame(
        [
            {
                "metric": metric,
                "paper": printed,
                "computed": computed,
                "relative_difference": relative_difference(computed, printed),
                "verdict": verdict(computed, printed),
            }
            for metric, printed, computed in rows
        ]
    )


def save_table(table: pd.DataFrame, name: str, results_dir: Path | None = None) -> Path:
    """Write a summary table as CSV to ``results_dir`` (default config.RESULTS_DIR)."""
    results_dir = config.RESULTS_DIR if results_dir is None else results_dir
    results_dir.mkdir(parents=True, exist_ok=True)
    path = results_dir / name
    table.to_csv(path, index=False, float_format="%.10g")
    return path
