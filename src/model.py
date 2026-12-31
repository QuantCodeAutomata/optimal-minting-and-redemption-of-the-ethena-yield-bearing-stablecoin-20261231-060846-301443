"""Model parameters, quadratic value function and reduced HJB equation (Sections 2-3)."""

from typing import NamedTuple

import numpy as np

from src import config


class ModelParams(NamedTuple):
    """Parameters of the minting/redemption control problem (Table 1)."""

    rho: float
    chi: float
    m: float
    c: float
    q: float
    r: float
    mu: float
    lam: float
    phi: float
    beta: float
    nu: float
    delta: float
    sigma: float
    eta: float


def default_params(**overrides: float) -> ModelParams:
    """Table 1 parameters, optionally with some of them replaced."""
    params = ModelParams(
        rho=config.RHO, chi=config.CHI, m=config.M, c=config.C_BASIS, q=config.Q,
        r=config.R, mu=config.MU, lam=config.LAMBDA, phi=config.PHI,
        beta=config.BETA, nu=config.NU, delta=config.DELTA, sigma=config.SIGMA,
        eta=config.ETA,
    )._replace(**overrides)
    for name in ("rho", "chi", "c", "mu", "lam", "phi", "sigma"):
        if getattr(params, name) <= 0:
            raise ValueError(f"{name} must be positive")
    if params.delta < 0 or params.beta < 0 or not -1.0 < params.eta < 1.0:
        raise ValueError("delta, beta must be non-negative and eta in (-1, 1)")
    return params


class Gains(NamedTuple):
    """Feedback coefficients of gamma* = gamma_n n + gamma_d d + gamma_z z + gamma_0."""

    gamma_n: float
    gamma_d: float
    gamma_z: float
    gamma_0: float


def printed_gains() -> Gains:
    """Feedback coefficients rounded as printed in Section 5."""
    return Gains(config.GAMMA_N_PAPER, config.GAMMA_D_PAPER,
                 config.GAMMA_Z_PAPER, config.GAMMA_0_PAPER)


def optimal_rate(gains: Gains, d: np.ndarray, n: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Optimal trading rate, eq. (12)."""
    return gains.gamma_n * n + gains.gamma_d * d + gains.gamma_z * z + gains.gamma_0


def drift_matrix(gains: Gains, p: ModelParams) -> np.ndarray:
    """Closed-loop drift matrix A of the deviations ordered (N, D, Z), Section 5.1."""
    return np.array([
        [gains.gamma_n, gains.gamma_d, gains.gamma_z],
        [-(p.chi * p.beta + p.mu * gains.gamma_n), -(p.chi + p.mu * gains.gamma_d),
         -p.mu * gains.gamma_z],
        [0.0, p.delta, 0.0],
    ])


def value_function(
    alpha: np.ndarray, d: np.ndarray, n: np.ndarray, z: np.ndarray
) -> np.ndarray:
    """Quadratic ansatz V(d, n, z), eq. (9); ``alpha`` holds alpha_1..alpha_10."""
    a1, a2, a3, a4, a5, a6, a7, a8, a9, a10 = alpha
    return (a1 * n**2 + a2 * n * d + a3 * n * z + a4 * n + a5 * d**2
            + a6 * d * z + a7 * d + a8 * z**2 + a9 * z + a10)


def reduced_hjb_residual(
    alpha: np.ndarray, d: np.ndarray, n: np.ndarray, z: np.ndarray, p: ModelParams
) -> tuple[np.ndarray, np.ndarray]:
    """Residual (RHS - rho V) of the reduced HJB, eq. (8), and its term scale.

    The partial derivatives are those of eq. (10). The second return value is the
    sum of the absolute values of the terms, used to express the residual in
    relative units.
    """
    a1, a2, a3, a4, a5, a6, a7, a8, a9, _ = alpha
    v_d = a2 * n + 2 * a5 * d + a6 * z + a7
    v_n = 2 * a1 * n + a2 * d + a3 * z + a4
    v_z = a3 * n + a6 * d + 2 * a8 * z + a9
    big_phi = p.mu * n - p.mu * v_d + v_n
    terms = (
        ((p.q + p.chi) * d - p.chi * p.m + p.chi * p.beta * n + p.r) * n,
        -p.phi * (n - z) ** 2,
        big_phi**2 / (4 * p.lam),
        -p.chi * (d - p.m + p.beta * n) * v_d,
        (p.nu + p.delta * d) * v_z,
        np.full_like(d, 0.5 * p.c**2 * 2 * a5),
        np.full_like(d, 0.5 * p.sigma**2 * 2 * a8),
        np.full_like(d, p.eta * p.c * p.sigma * a6),
        -p.rho * value_function(alpha, d, n, z),
    )
    return sum(terms), sum(np.abs(term) for term in terms)
