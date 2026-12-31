"""Solution of the coefficient cascade of the quadratic value function (Section 3).

``alpha`` is always the array (alpha_1, ..., alpha_10). The nd equation is available
in two forms: ``"hjb"``, obtained by substituting the ansatz (9)-(10) into the
reduced HJB (8), where the Phi^2 / (4 lambda) term contributes
gamma_N (alpha_2 - 2 mu alpha_5), and ``"printed"``, eq. (18) as typeset, which
has gamma_N without that factor.
"""

import numpy as np
from scipy.optimize import brentq, root

from src import config
from src.model import Gains, ModelParams, drift_matrix

ALPHA_NAMES = tuple(f"alpha_{i}" for i in range(1, 11))


class ConvergenceError(RuntimeError):
    """The Newton-type solver did not reach the requested residual tolerance."""


def feedback_gains(alpha: np.ndarray, p: ModelParams) -> Gains:
    """Feedback coefficients (gamma_N, gamma_D, gamma_Z, gamma_0), eq. (11)."""
    a1, a2, a3, a4, a5, a6, a7 = alpha[:7]
    two_lambda = 2 * p.lam
    return Gains(
        gamma_n=(p.mu * (1 - a2) + 2 * a1) / two_lambda,
        gamma_d=(a2 - 2 * p.mu * a5) / two_lambda,
        gamma_z=(a3 - p.mu * a6) / two_lambda,
        gamma_0=(a4 - p.mu * a7) / two_lambda,
    )


def coefficient_residuals(
    alpha: np.ndarray, p: ModelParams, nd_equation: str = "hjb"
) -> np.ndarray:
    """Left minus right hand sides of the ten coefficient equations.

    Order: eqs. (13), (18), (19), (24), (16), (20), (25), (27), (26), (28), so that
    entry i belongs to the monomial of alpha_{i+1}.
    """
    if nd_equation not in ("hjb", "printed"):
        raise ValueError("nd_equation must be 'hjb' or 'printed'")
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = alpha
    g_n, g_d, g_z, g_0 = feedback_gains(alpha, p)
    c_z = a3 - p.mu * a6
    c_0 = a4 - p.mu * a7
    nd_feedback = g_n * (a2 - 2 * p.mu * a5) if nd_equation == "hjb" else g_n
    return np.array([
        p.rho * a1 - (-p.phi + p.chi * p.beta * (1 - a2) + p.lam * g_n**2),
        (p.rho + p.chi) * a2
        - (p.q + p.chi + nd_feedback - 2 * p.chi * p.beta * a5 + p.delta * a3),
        p.rho * a3 + p.chi * p.beta * a6 - g_n * c_z - 2 * p.phi,
        p.rho * a4 + p.chi * p.beta * a7 - g_n * c_0
        - (p.r + p.chi * p.m * (a2 - 1) + p.nu * a3),
        (p.rho + 2 * p.chi) * a5 - p.delta * a6 - p.lam * g_d**2,
        (p.rho + p.chi) * a6 - g_d * c_z - 2 * p.delta * a8,
        (p.rho + p.chi) * a7 - g_d * c_0 - p.delta * a9 - p.nu * a6 - 2 * p.chi * p.m * a5,
        p.rho * a8 - (-p.phi + c_z**2 / (4 * p.lam)),
        p.rho * a9 - (p.chi * p.m * a6 + g_z * c_0 + 2 * p.nu * a8),
        p.rho * a10 - (p.chi * p.m * a7 + p.lam * g_0**2 + p.c**2 * a5
                       + p.sigma**2 * a8 + p.eta * p.c * p.sigma * a6 + p.nu * a9),
    ])


def alpha1_root(alpha2: float, p: ModelParams) -> float:
    """Admissible (concave in n) root of the alpha_1 quadratic, eq. (15)."""
    shift = p.lam * p.rho - p.mu * (1 - alpha2)
    disc = (shift**2 + 4 * p.lam * (p.phi - p.chi * p.beta * (1 - alpha2))
            - p.mu**2 * (1 - alpha2) ** 2)
    if disc < 0:
        raise ValueError("eq. (15) has no real root for this alpha_2")
    return (shift - np.sqrt(disc)) / 2


def block_two_determinant(gamma_n: float, gamma_d: float, p: ModelParams) -> float:
    """Determinant Delta_II of the 2x2 system (21)-(22)."""
    return ((p.rho - gamma_n) * (p.rho + p.chi + gamma_d * p.mu)
            + gamma_d * (gamma_n * p.mu + p.chi * p.beta))


def alpha8_roots(gamma_n: float, gamma_d: float, p: ModelParams) -> tuple[float, ...]:
    """Real roots of the alpha_8 quadratic obtained from (23) in (27), Remark 3.

    The first root is the admissible one: it is the root that stays finite and
    tends to the delta = 0 value as delta -> 0.
    """
    det = block_two_determinant(gamma_n, gamma_d, p)
    a = 2 * p.phi * (p.rho + p.chi)
    b = 2 * p.delta * (p.mu * p.rho + p.chi * p.beta)
    linear = 2 * a * b + 4 * p.lam * p.rho * det**2
    constant = a**2 - 4 * p.lam * p.phi * det**2
    if b == 0:
        return (constant / linear,)
    disc = linear**2 - 4 * b**2 * constant
    if disc < 0:
        raise ValueError("the alpha_8 quadratic has no real root")
    larger = linear + np.sqrt(disc)
    return (2 * constant / larger, larger / (2 * b**2))


def block_two(
    gamma_n: float, gamma_d: float, alpha8: float, p: ModelParams
) -> tuple[float, float]:
    """(alpha_3, alpha_6) from the linear system (21)-(22)."""
    matrix = np.array([
        [p.rho - gamma_n, gamma_n * p.mu + p.chi * p.beta],
        [-gamma_d, p.rho + p.chi + gamma_d * p.mu],
    ])
    alpha3, alpha6 = np.linalg.solve(matrix, [2 * p.phi, 2 * p.delta * alpha8])
    return float(alpha3), float(alpha6)


def complete_cascade(
    alpha1: float, alpha2: float, alpha3: float, alpha5: float, alpha6: float,
    alpha8: float, p: ModelParams,
) -> np.ndarray:
    """Add Block III, eqs. (24)-(26), and the constant, eq. (28), to Blocks I, II, IV."""
    g_n = (p.mu * (1 - alpha2) + 2 * alpha1) / (2 * p.lam)
    g_d = (alpha2 - 2 * p.mu * alpha5) / (2 * p.lam)
    g_z = (alpha3 - p.mu * alpha6) / (2 * p.lam)
    matrix = np.array([
        [p.rho - g_n, p.chi * p.beta + g_n * p.mu, 0.0],
        [-g_d, p.rho + p.chi + g_d * p.mu, -p.delta],
        [-g_z, g_z * p.mu, p.rho],
    ])
    rhs = np.array([
        p.r + p.chi * p.m * (alpha2 - 1) + p.nu * alpha3,
        2 * p.chi * p.m * alpha5 + p.nu * alpha6,
        p.chi * p.m * alpha6 + 2 * p.nu * alpha8,
    ])
    alpha4, alpha7, alpha9 = np.linalg.solve(matrix, rhs)
    g_0 = (alpha4 - p.mu * alpha7) / (2 * p.lam)
    alpha10 = (p.chi * p.m * alpha7 + p.lam * g_0**2 + p.c**2 * alpha5
               + p.sigma**2 * alpha8 + p.eta * p.c * p.sigma * alpha6
               + p.nu * alpha9) / p.rho
    return np.array([alpha1, alpha2, alpha3, alpha4, alpha5, alpha6, alpha7,
                     alpha8, alpha9, alpha10], dtype=float)


def _alpha5_decoupled(alpha2: float, p: ModelParams) -> float:
    """Admissible alpha_5 for delta = 0, eq. (17), in rationalised form."""
    chi_star = p.rho + 2 * p.chi
    linear = p.mu * alpha2 + p.lam * chi_star
    root_term = np.sqrt(p.lam * chi_star * (p.lam * chi_star + 2 * p.mu * alpha2))
    return alpha2**2 / (2 * (linear + root_term))


def solve_decoupled(p: ModelParams) -> np.ndarray:
    """Hierarchical cascade for delta = 0: scalar root in alpha_2, then closed forms."""
    if p.delta != 0:
        raise ValueError("the hierarchical cascade requires delta = 0")

    def nd_residual(alpha2: float) -> float:
        alpha1 = alpha1_root(alpha2, p)
        alpha5 = _alpha5_decoupled(alpha2, p)
        g_n = (p.mu * (1 - alpha2) + 2 * alpha1) / (2 * p.lam)
        return ((p.rho + p.chi) * alpha2 - (p.q + p.chi)
                - g_n * (alpha2 - 2 * p.mu * alpha5) + 2 * p.chi * p.beta * alpha5)

    alpha2 = brentq(nd_residual, 0.0, 1.0, xtol=1e-15)
    alpha1 = alpha1_root(alpha2, p)
    alpha5 = _alpha5_decoupled(alpha2, p)
    g_n = (p.mu * (1 - alpha2) + 2 * alpha1) / (2 * p.lam)
    g_d = (alpha2 - 2 * p.mu * alpha5) / (2 * p.lam)
    alpha8 = alpha8_roots(g_n, g_d, p)[0]
    alpha3, alpha6 = block_two(g_n, g_d, alpha8, p)
    return complete_cascade(alpha1, alpha2, alpha3, alpha5, alpha6, alpha8, p)


def solve_newton(
    p: ModelParams, initial: np.ndarray | None = None, nd_equation: str = "hjb"
) -> np.ndarray:
    """Solve all ten equations jointly by a Newton-type method (Section 5).

    The default initial guess is the hierarchical delta = 0 solution. Uses the
    Powell hybrid method of scipy.optimize.root.
    """
    if initial is None:
        initial = solve_decoupled(p._replace(delta=0.0))
    solution = root(coefficient_residuals, initial, args=(p, nd_equation),
                    method="hybr", options={"xtol": config.SOLVER_XTOL})
    error = np.max(np.abs(coefficient_residuals(solution.x, p, nd_equation)))
    if not error < config.RESIDUAL_TOL:
        raise ConvergenceError(f"max residual {error:.3e}: {solution.message}")
    return solution.x


def solve_remark3(p: ModelParams) -> np.ndarray:
    """Reduced scheme of Remark 3: unknowns (alpha_2, alpha_5) only.

    For each iterate alpha_1 follows from (15), alpha_8 from its scalar quadratic
    and (alpha_3, alpha_6) from (21)-(22); the residuals are eqs. (16) and (18).
    """
    def blocks(unknowns: np.ndarray) -> tuple[float, float, float, float, float, float]:
        alpha2, alpha5 = unknowns
        alpha1 = alpha1_root(alpha2, p)
        g_n = (p.mu * (1 - alpha2) + 2 * alpha1) / (2 * p.lam)
        g_d = (alpha2 - 2 * p.mu * alpha5) / (2 * p.lam)
        alpha8 = alpha8_roots(g_n, g_d, p)[0]
        alpha3, alpha6 = block_two(g_n, g_d, alpha8, p)
        return alpha1, alpha2, alpha3, alpha5, alpha6, alpha8

    def residual(unknowns: np.ndarray) -> np.ndarray:
        alpha1, alpha2, alpha3, alpha5, alpha6, alpha8 = blocks(unknowns)
        full = np.array([alpha1, alpha2, alpha3, 0, alpha5, alpha6, 0, alpha8, 0, 0])
        return coefficient_residuals(full, p)[[1, 4]]

    start = solve_decoupled(p._replace(delta=0.0))[[1, 4]]
    solution = root(residual, start, method="hybr", options={"xtol": config.SOLVER_XTOL})
    error = np.max(np.abs(residual(solution.x)))
    if not error < config.RESIDUAL_TOL:
        raise ConvergenceError(f"max residual {error:.3e}: {solution.message}")
    return complete_cascade(*blocks(solution.x), p)


def find_real_solutions(
    p: ModelParams, nd_equation: str = "hjb", n_starts: int = config.MULTISTART_COUNT,
    seed: int = config.SEED_MULTISTART,
) -> list[np.ndarray]:
    """Distinct real solutions reached by the Newton-type solver from random starts."""
    rng = np.random.default_rng(seed)
    solutions: list[np.ndarray] = []
    for i in range(n_starts):
        scale = config.MULTISTART_SCALES[i % len(config.MULTISTART_SCALES)]
        try:
            alpha = solve_newton(p, rng.normal(0.0, scale, 10), nd_equation)
        except ConvergenceError:
            continue
        if not any(np.allclose(alpha, other, rtol=1e-6, atol=1e-7) for other in solutions):
            solutions.append(alpha)
    return solutions


def is_admissible(alpha: np.ndarray, p: ModelParams) -> bool:
    """alpha_1 < 0 (concavity in n) and a stable closed loop.

    With delta = 0 the target is a random walk, so only the (N, D) block of the
    drift matrix is required to be stable.
    """
    matrix = drift_matrix(feedback_gains(alpha, p), p)
    if p.delta == 0:
        matrix = matrix[:2, :2]
    return bool(alpha[0] < 0 and np.linalg.eigvals(matrix).real.max() < 0)
