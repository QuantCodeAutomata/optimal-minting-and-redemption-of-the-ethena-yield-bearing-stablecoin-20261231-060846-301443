"""Stationary distribution of the closed loop and equilibrium analysis (Figure 2).

Run with ``python -m exp.exp3``.
"""

import numpy as np
import pandas as pd

from src import coefficients, config, stationary
from src.evaluation import comparison_table, save_table
from src.model import (
    Gains,
    ModelParams,
    default_params,
    drift_matrix,
    printed_gains,
)
from src.plots import plot_figure2


def analyse(gains: Gains, p: ModelParams) -> tuple[dict[str, float], np.ndarray]:
    """Equilibrium, eigenvalues and stationary moments for one set of coefficients."""
    drift = drift_matrix(gains, p)
    eigenvalues = np.linalg.eigvals(drift)
    if np.abs(eigenvalues.imag).max() > 0:
        raise ValueError("expected real eigenvalues")
    fastest, middle, slowest = np.sort(eigenvalues.real)
    sigma = stationary.stationary_covariance(drift, stationary.noise_covariance(p))
    lyapunov_error = drift @ sigma + sigma @ drift.T + stationary.noise_covariance(p)
    moments = stationary.stationary_statistics(sigma)
    results = {
        **stationary.equilibrium(gains, p),
        "eigenvalue_1": fastest,
        "eigenvalue_2": middle,
        "eigenvalue_3": slowest,
        "slow_time_scale": -1.0 / slowest,
        **moments,
        "sigma_N_over_sigma_E": moments["sigma_N"] / moments["sigma_E"],
        "beta_sigma_N": p.beta * moments["sigma_N"],
        "max_abs_lyapunov_residual": np.abs(lyapunov_error).max(),
    }
    return results, sigma


def ellipse_table(sigma: np.ndarray) -> pd.DataFrame:
    """Extents of the 1, 2 and 3 sigma ellipses of the three Figure 2 panels."""
    rows = []
    for panel in stationary.PANELS:
        cov = stationary.panel_covariance(sigma, panel)
        for level in config.ELLIPSE_LEVELS:
            distance = stationary.mahalanobis(stationary.ellipse_points(cov, level), cov)
            rows.append({
                "panel": panel,
                "level": level,
                **stationary.ellipse_geometry(cov, level),
                "max_abs_mahalanobis_error": np.abs(distance - level).max(),
            })
    return pd.DataFrame(rows)


def main() -> None:
    """Analyse the stationary distribution and save tables and Figure 2."""
    p = default_params()
    gains = coefficients.feedback_gains(coefficients.solve_newton(p), p)
    solved, sigma = analyse(gains, p)
    rounded, _ = analyse(printed_gains(), p)

    printed = [
        ("D*", "D_star", "-2"),
        ("N*", "N_star", "40200"),
        ("eigenvalue 1 of A", "eigenvalue_1", "-14.13"),
        ("eigenvalue 2 of A", "eigenvalue_2", "-2.00"),
        ("eigenvalue 3 of A", "eigenvalue_3", "-2.5e-5"),
        ("slow time scale", "slow_time_scale", "4e4"),
        ("sigma_N", "sigma_N", "706.93"),
        ("sigma_D", "sigma_D", "0.0367"),
        ("sigma_Z", "sigma_Z", "707.28"),
        ("Corr(N,D)", "corr_ND", "-0.962"),
        ("Corr(D,Z)", "corr_DZ", "-0.962"),
        ("Corr(N,Z)", "corr_NZ", "0.9999991"),
        ("sigma_E", "sigma_E", "1.01"),
        ("Corr(E,D)", "corr_ED", "0.36"),
        ("sigma_N / sigma_E", "sigma_N_over_sigma_E", "7e2"),
        ("beta sigma_N", "beta_sigma_N", "0.035"),
    ]
    comparison = comparison_table([(name, value, solved[key]) for name, key, value in printed])
    precision = pd.DataFrame({
        "quantity": solved.keys(),
        "solved_coefficients": solved.values(),
        "rounded_coefficients": [rounded[key] for key in solved],
    })
    for name, table in (
        ("exp3_comparison.csv", comparison),
        ("exp3_coefficient_precision.csv", precision),
        ("exp3_ellipses.csv", ellipse_table(sigma)),
        ("exp3_covariance.csv", pd.DataFrame(
            sigma, columns=["N", "D", "Z"]).assign(variable=["N", "D", "Z"])[
                ["variable", "N", "D", "Z"]]),
    ):
        save_table(table, name)
        print(f"\n{name}\n{table.to_string(index=False)}")
    plot_figure2(sigma, config.RESULTS_DIR / "exp3_figure2.png")


if __name__ == "__main__":
    main()
