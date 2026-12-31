"""Simulation of the optimal closed-loop state paths and normalised P&L (Figure 1).

Run with ``python -m exp.exp2``.
"""

import numpy as np
import pandas as pd

from data.generate_synthetic import brownian_increments
from src import coefficients, config, simulation
from src.evaluation import comparison_table, save_table
from src.model import Gains, ModelParams, default_params, printed_gains
from src.plots import plot_figure1


def simulate(gains: Gains, p: ModelParams, n_paths: int, seed: int) -> dict[str, np.ndarray]:
    """Full paths of ``n_paths`` replications over the horizon."""
    rng = np.random.default_rng(seed)
    n_steps = simulation.n_time_steps(config.T_HORIZON, config.DT)
    dw, db = brownian_increments(rng, n_paths, n_steps, config.DT, p.eta)
    return simulation.simulate_closed_loop(gains, p, dw, db, config.DT)


def behaviour_table(
    sample: dict[str, np.ndarray], replications: dict[str, np.ndarray], p: ModelParams
) -> pd.DataFrame:
    """Numbers behind the qualitative statements about Figure 1."""
    t = sample["t"]
    late = t >= config.T_HORIZON / 2
    basis_gap = np.abs(replications["D"] - replications["D_uncontrolled"])
    tracking = replications["N"][:, late] - replications["Z"][:, late]
    checkpoints = np.linspace(0, t.size - 1, 11, dtype=int)[1:]
    mean_pnl = simulation.normalized_pnl(
        replications["X"][:, checkpoints], replications["N"][:, checkpoints]).mean(axis=0)
    rows = {
        "basis_gap_controlled_vs_uncontrolled_max": basis_gap.max(),
        "basis_gap_controlled_vs_uncontrolled_mean": basis_gap.mean(),
        "basis_std_across_replications_at_T": replications["D"][:, -1].std(ddof=1),
        "time_average_basis": replications["D"].mean(),
        "time_average_position": replications["N"].mean(),
        "sample_path_gap_closing_time": simulation.gap_closing_time(
            t, sample["N"][0], sample["Z"][0], config.GAP_THRESHOLD),
        "median_gap_closing_time": np.median([
            simulation.gap_closing_time(t, n, z, config.GAP_THRESHOLD)
            for n, z in zip(replications["N"], replications["Z"])]),
        "rms_tracking_error_second_half": np.sqrt(np.mean(tracking**2)),
        "std_target_at_T": replications["Z"][:, -1].std(ddof=1),
        "mean_pnl_increasing_over_tenths_of_horizon": float(np.all(np.diff(mean_pnl) > 0)),
        "sample_path_terminal_pnl": simulation.normalized_pnl(
            sample["X"][0, -1], sample["N"][0, -1]),
    }
    return pd.DataFrame({"metric": rows.keys(), "value": rows.values()})


def main() -> None:
    """Simulate the sample path and the replications, then save tables and Figure 1."""
    p = default_params()
    gains = coefficients.feedback_gains(coefficients.solve_newton(p), p)
    sample = simulate(gains, p, 1, config.SEED_SAMPLE_PATH)
    replications = simulate(gains, p, config.N_REPLICATIONS, config.SEED_REPLICATIONS)

    statistics = []
    for label, used, n_paths, seed in (
        ("solved", gains, config.N_REPLICATIONS, config.SEED_REPLICATIONS),
        ("rounded", printed_gains(), config.N_REPLICATIONS, config.SEED_REPLICATIONS),
        ("solved", gains, config.N_REPLICATIONS_LARGE, config.SEED_LARGE),
    ):
        terminal = simulation.simulate_terminal_pnl(used, p, n_paths, seed)
        statistics.append(
            {"coefficients": label, "seed": seed, **simulation.pnl_statistics(terminal)})
    statistics = pd.DataFrame(statistics)
    behaviour = behaviour_table(sample, replications, p)
    values = behaviour.set_index("metric")["value"]

    main_run = statistics.iloc[0]
    comparison = comparison_table([
        ("mean of X_T/(S N_T), 100 replications", "0.046", main_run["mean"]),
        ("std of X_T/(S N_T), 100 replications", "0.008", main_run["std"]),
        ("share of positive X_T/(S N_T)", "1.00", main_run["fraction_positive"]),
        ("crowded level m - beta N (time average)", "0.0055",
         p.m - p.beta * values["time_average_position"]),
        ("mu gamma_D", "0.019", p.mu * gains.gamma_d),
        ("X_T/(S N_T) of the single sample path", "0.045", values["sample_path_terminal_pnl"]),
    ])
    for name, table in (
        ("exp2_comparison.csv", comparison),
        ("exp2_terminal_pnl.csv", statistics),
        ("exp2_behaviour.csv", behaviour),
    ):
        save_table(table, name)
        print(f"\n{name}\n{table.to_string(index=False)}")
    plot_figure1(sample, config.RESULTS_DIR / "exp2_figure1.png")


if __name__ == "__main__":
    main()
