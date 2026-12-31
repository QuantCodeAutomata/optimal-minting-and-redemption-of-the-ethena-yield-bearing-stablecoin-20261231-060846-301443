"""Equilibrium and stationary Gaussian distribution of the closed loop (Section 5.1)."""

import numpy as np
from scipy.linalg import solve_continuous_lyapunov

from src.model import Gains, ModelParams

PANELS = ("ND", "DZ", "ED")
# Linear maps from the deviations (N, D, Z) to the (x, y) coordinates of Figure 2.
PANEL_MAPS = {
    "ND": np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]),
    "DZ": np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]),
    "ED": np.array([[1.0, 0.0, -1.0], [0.0, 1.0, 0.0]]),
}


def equilibrium(gains: Gains, p: ModelParams) -> dict[str, float]:
    """Deterministic equilibrium of the mean dynamics, eqs. (30)-(31)."""
    if p.delta <= 0 or p.beta <= 0:
        raise ValueError("the equilibrium requires delta > 0 and beta > 0")
    d_star = -p.nu / p.delta
    n_star = (p.m + p.nu / p.delta) / p.beta
    z_star = -(gains.gamma_n * n_star + gains.gamma_d * d_star + gains.gamma_0) / gains.gamma_z
    return {"D_star": d_star, "N_star": n_star, "Z_star": z_star, "E_star": n_star - z_star}


def noise_matrix(p: ModelParams) -> np.ndarray:
    """Noise loading C of the deviations (N, D, Z) on (W, B)."""
    return np.array([[0.0, 0.0], [p.c, 0.0], [0.0, p.sigma]])


def noise_covariance(p: ModelParams) -> np.ndarray:
    """C R C^T with R the correlation matrix of (W, B)."""
    correlation = np.array([[1.0, p.eta], [p.eta, 1.0]])
    loading = noise_matrix(p)
    return loading @ correlation @ loading.T


def stationary_covariance(drift: np.ndarray, noise_cov: np.ndarray) -> np.ndarray:
    """Solve A Sigma + Sigma A^T + C R C^T = 0, eq. (32)."""
    if np.linalg.eigvals(drift).real.max() >= 0:
        raise ValueError("no stationary distribution: the drift matrix is not stable")
    sigma = solve_continuous_lyapunov(drift, -noise_cov)
    return (sigma + sigma.T) / 2


def stationary_statistics(sigma: np.ndarray) -> dict[str, float]:
    """Standard deviations and correlations of N, D, Z and the tracking error E = N - Z."""
    std_n, std_d, std_z = np.sqrt(np.diag(sigma))
    cov_ed = panel_covariance(sigma, "ED")
    std_e = np.sqrt(cov_ed[0, 0])
    return {
        "sigma_N": float(std_n),
        "sigma_D": float(std_d),
        "sigma_Z": float(std_z),
        "sigma_E": float(std_e),
        "corr_ND": float(sigma[0, 1] / (std_n * std_d)),
        "corr_DZ": float(sigma[1, 2] / (std_d * std_z)),
        "corr_NZ": float(sigma[0, 2] / (std_n * std_z)),
        "corr_ED": float(cov_ed[0, 1] / (std_e * std_d)),
    }


def panel_covariance(sigma: np.ndarray, panel: str) -> np.ndarray:
    """2x2 covariance of one Figure 2 panel: "ND", "DZ" or "ED"."""
    mapping = PANEL_MAPS[panel]
    return mapping @ sigma @ mapping.T


def mahalanobis(points: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """sqrt(x^T Sigma^+ x) of each row of ``points`` (Moore-Penrose pseudo-inverse)."""
    precision = np.linalg.pinv(cov)
    return np.sqrt(np.einsum("...i,ij,...j->...", points, precision, points))


def ellipse_points(cov: np.ndarray, level: float, n_points: int = 361) -> np.ndarray:
    """Boundary points of the ellipse at Mahalanobis distance ``level``."""
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    angles = np.linspace(0.0, 2 * np.pi, n_points)
    circle = np.column_stack([np.cos(angles), np.sin(angles)])
    return level * circle * np.sqrt(np.clip(eigenvalues, 0.0, None)) @ eigenvectors.T


def ellipse_geometry(cov: np.ndarray, level: float) -> dict[str, float]:
    """Half-widths along each axis and the end point of the major axis of an ellipse.

    The major-axis end point is reported on the side with non-negative x.
    """
    eigenvalues, eigenvectors = np.linalg.eigh(cov)
    major = level * np.sqrt(eigenvalues[-1]) * eigenvectors[:, -1]
    if major[0] < 0:
        major = -major
    return {
        "half_width_x": float(level * np.sqrt(cov[0, 0])),
        "half_width_y": float(level * np.sqrt(cov[1, 1])),
        "major_axis_end_x": float(major[0]),
        "major_axis_end_y": float(major[1]),
    }
