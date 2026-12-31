"""Each experiment workflow run end to end with its outputs written to a temporary folder."""

import pandas as pd
import pytest

from exp import exp1, exp2, exp3
from src import config


@pytest.fixture
def results_dir(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "RESULTS_DIR", tmp_path)
    return tmp_path


def test_exp1_recovers_the_printed_gains(results_dir):
    exp1.main()
    comparison = pd.read_csv(results_dir / "exp1_comparison.csv")
    assert set(comparison["verdict"]) == {"reproduced"}
    checks = pd.read_csv(results_dir / "exp1_checks.csv").set_index("check")
    assert checks.loc[["gamma_N", "gamma_D", "gamma_Z", "alpha_1"], "holds"].all()
    assert len(pd.read_csv(results_dir / "exp1_alpha.csv")) == 10


def test_exp2_saves_figure_and_aggregate_tables(results_dir, monkeypatch):
    monkeypatch.setattr(config, "N_REPLICATIONS_LARGE", 500)
    exp2.main()
    assert (results_dir / "exp2_figure1.png").stat().st_size > 0
    statistics = pd.read_csv(results_dir / "exp2_terminal_pnl.csv")
    assert list(statistics["n_paths"]) == [100, 100, 500]
    assert (statistics["fraction_positive"] == 1.0).all()
    behaviour = pd.read_csv(results_dir / "exp2_behaviour.csv").set_index("metric")["value"]
    assert behaviour["basis_gap_controlled_vs_uncontrolled_max"] < 0.002
    assert behaviour["rms_tracking_error_second_half"] < 2.0


def test_exp3_reproduces_the_stationary_statistics(results_dir):
    exp3.main()
    assert (results_dir / "exp3_figure2.png").stat().st_size > 0
    comparison = pd.read_csv(results_dir / "exp3_comparison.csv")
    assert set(comparison["verdict"]) == {"reproduced"}
    assert len(pd.read_csv(results_dir / "exp3_ellipses.csv")) == 9
