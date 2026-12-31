import pytest

from src import evaluation


@pytest.mark.parametrize("printed, half_unit", [
    ("185.90", 0.005), ("2.67", 0.005), ("40200", 0.5), ("-2.5e-5", 5e-7), ("7e2", 50.0)])
def test_rounding_half_unit(printed, half_unit):
    assert evaluation.rounding_half_unit(printed) == pytest.approx(half_unit)


@pytest.mark.parametrize("computed, printed, expected", [
    (0.00231, "0.002", "reproduced"),
    (1.05, "1.00", "reproduced"),
    (1.20, "1.00", "partially reproduced"),
    (1.60, "1.00", "not reproduced"),
    (-1.00, "1.00", "not reproduced"),
])
def test_verdict_thresholds(computed, printed, expected):
    assert evaluation.verdict(computed, printed) == expected


def test_comparison_table_is_saved(tmp_path):
    table = evaluation.comparison_table([("x", "2.0", 2.2)])
    assert table.loc[0, "relative_difference"] == pytest.approx(0.1)
    path = evaluation.save_table(table, "x.csv", tmp_path)
    assert path.read_text().startswith("metric,paper,computed")


def test_zero_reference_is_rejected():
    with pytest.raises(ValueError):
        evaluation.relative_difference(1.0, "0")
