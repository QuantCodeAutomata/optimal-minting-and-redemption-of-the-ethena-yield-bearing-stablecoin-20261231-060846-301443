"""Numerical solution of the coupled HJB coefficient system and feedback coefficients.

Run with ``python -m exp.exp1``.
"""

import numpy as np
import pandas as pd

from src import coefficients, config
from src.evaluation import comparison_table, save_table
from src.model import ModelParams, default_params, reduced_hjb_residual


def max_relative_hjb_residual(alpha: np.ndarray, p: ModelParams) -> float:
    """Largest relative residual of the reduced HJB (8) over random states."""
    rng = np.random.default_rng(config.SEED_MULTISTART)
    size = config.HJB_CHECK_POINTS
    d = rng.uniform(-config.HJB_CHECK_RANGE_D, config.HJB_CHECK_RANGE_D, size)
    n, z = rng.uniform(-config.HJB_CHECK_RANGE_N, config.HJB_CHECK_RANGE_N, (2, size))
    residual, scale = reduced_hjb_residual(alpha, d, n, z, p)
    return float(np.max(np.abs(residual) / scale))


def real_roots_table(p: ModelParams) -> pd.DataFrame:
    """Real solutions of the system under both forms of the nd equation."""
    rows = []
    for nd_equation in ("hjb", "printed"):
        for alpha in coefficients.find_real_solutions(p, nd_equation):
            gains = coefficients.feedback_gains(alpha, p)
            rows.append({
                "nd_equation": nd_equation,
                **gains._asdict(),
                "alpha_1": alpha[0],
                "alpha_8": alpha[7],
                "admissible": coefficients.is_admissible(alpha, p),
                "max_relative_hjb_residual": max_relative_hjb_residual(alpha, p),
            })
    return pd.DataFrame(rows).sort_values(["nd_equation", "gamma_d"], ignore_index=True)


def checks_table(alpha: np.ndarray, p: ModelParams) -> pd.DataFrame:
    """Sanity properties of the solution and cross-checks of the solver."""
    gains = coefficients.feedback_gains(alpha, p)
    decoupled = default_params(delta=0.0)
    hierarchical = coefficients.solve_decoupled(decoupled)
    joint = coefficients.solve_newton(decoupled, initial=1.05 * hierarchical)
    alpha8_roots = coefficients.alpha8_roots(gains.gamma_n, gains.gamma_d, p)
    checks = {
        "gamma_N": (gains.gamma_n, gains.gamma_n < 0),
        "gamma_D": (gains.gamma_d, gains.gamma_d > 0),
        "gamma_Z": (gains.gamma_z, gains.gamma_z > 0),
        "alpha_1": (alpha[0], alpha[0] < 0),
        "max_abs_equation_residual": (
            np.max(np.abs(coefficients.coefficient_residuals(alpha, p))), None),
        "max_relative_hjb_residual": (max_relative_hjb_residual(alpha, p), None),
        "max_abs_diff_reduced_vs_joint_solver": (
            np.max(np.abs(coefficients.solve_remark3(p) - alpha)), None),
        "max_abs_diff_delta0_cascade_vs_joint_solver": (
            np.max(np.abs(joint - hierarchical)), None),
        "alpha_8_admissible_root": (alpha8_roots[0], None),
        "alpha_8_other_root": (alpha8_roots[1], None),
    }
    return pd.DataFrame(
        [{"check": name, "value": value, "holds": "" if holds is None else str(bool(holds))}
         for name, (value, holds) in checks.items()]
    )


def main() -> None:
    """Solve the system at the Table 1 parameters and save all tables."""
    p = default_params()
    alpha = coefficients.solve_newton(p)
    gains = coefficients.feedback_gains(alpha, p)
    comparison = comparison_table([
        ("gamma_N", "-14.11", gains.gamma_n),
        ("gamma_D", "185.90", gains.gamma_d),
        ("gamma_Z", "14.11", gains.gamma_z),
        ("gamma_0", "2.67", gains.gamma_0),
        ("gamma_N + gamma_Z", "0.002", gains.gamma_n + gains.gamma_z),
    ])
    delta0 = default_params(delta=0.0)
    alpha_table = pd.DataFrame({
        "coefficient": coefficients.ALPHA_NAMES,
        "table1_parameters": alpha,
        "delta_0_control_case": coefficients.solve_decoupled(delta0),
    })
    for name, table in (
        ("exp1_comparison.csv", comparison),
        ("exp1_alpha.csv", alpha_table),
        ("exp1_checks.csv", checks_table(alpha, p)),
        ("exp1_real_solutions.csv", real_roots_table(p)),
    ):
        save_table(table, name)
        print(f"\n{name}\n{table.to_string(index=False)}")


if __name__ == "__main__":
    main()
