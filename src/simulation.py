"""Euler-Maruyama simulation of the closed-loop system (Section 5)."""

import numpy as np

from data.generate_synthetic import brownian_increments
from src import config
from src.model import Gains, ModelParams, optimal_rate

INITIAL_STATE = (config.D0, config.N0, config.Z0, config.X0)


def n_time_steps(horizon: float, dt: float) -> int:
    """Number of Euler-Maruyama steps covering [0, horizon]."""
    steps = round(horizon / dt)
    if steps < 1 or not np.isclose(steps * dt, horizon):
        raise ValueError("the horizon must be a positive multiple of dt")
    return steps


def simulate_closed_loop(
    gains: Gains, p: ModelParams, dw: np.ndarray, db: np.ndarray, dt: float,
    initial_state: tuple[float, float, float, float] = INITIAL_STATE,
) -> dict[str, np.ndarray]:
    """Simulate (D, N, Z, X) under gamma* and the uncontrolled basis on the same W.

    ``dw`` and ``db`` have shape (n_paths, n_steps). Returns "t" (n_steps + 1,) and
    "D", "N", "Z", "X", "D_uncontrolled" of shape (n_paths, n_steps + 1). The rate
    applied on [t, t + dt] is computed from the state at t.
    """
    if dw.ndim != 2 or dw.shape != db.shape:
        raise ValueError("dw and db must both have shape (n_paths, n_steps)")
    n_paths, n_steps = dw.shape
    shape = (n_paths, n_steps + 1)
    d, n, z, x, d_free = (np.empty(shape) for _ in range(5))
    d[:, 0], n[:, 0], z[:, 0], x[:, 0] = initial_state
    d_free[:, 0] = initial_state[0]
    for i in range(n_steps):
        rate = optimal_rate(gains, d[:, i], n[:, i], z[:, i])
        crowded_level = p.m - p.beta * n[:, i]
        d[:, i + 1] = (d[:, i] + (-p.chi * (d[:, i] - crowded_level) - p.mu * rate) * dt
                       + p.c * dw[:, i])
        d_free[:, i + 1] = (d_free[:, i] - p.chi * (d_free[:, i] - crowded_level) * dt
                            + p.c * dw[:, i])
        n[:, i + 1] = n[:, i] + rate * dt
        z[:, i + 1] = z[:, i] + (p.nu + p.delta * d[:, i]) * dt + p.sigma * db[:, i]
        carry = ((p.q + p.chi) * d[:, i] - p.chi * p.m + p.chi * p.beta * n[:, i]
                 + p.r + p.mu * rate)
        x[:, i + 1] = (x[:, i] + (carry * n[:, i] - p.lam * rate**2) * dt
                       - p.c * n[:, i] * dw[:, i])
    return {"t": dt * np.arange(n_steps + 1), "D": d, "N": n, "Z": z, "X": x,
            "D_uncontrolled": d_free}


def normalized_pnl(x: np.ndarray, n: np.ndarray, price: float = config.ETH_PRICE) -> np.ndarray:
    """Normalised P&L X / (S N)."""
    if np.any(n == 0) or price <= 0:
        raise ValueError("the position must be non-zero and the price positive")
    return x / (price * n)


def simulate_terminal_pnl(
    gains: Gains, p: ModelParams, n_paths: int, seed: int,
    horizon: float = config.T_HORIZON, dt: float = config.DT, chunk_size: int = 5000,
) -> np.ndarray:
    """Terminal normalised P&L of ``n_paths`` replications, simulated in chunks."""
    rng = np.random.default_rng(seed)
    n_steps = n_time_steps(horizon, dt)
    terminal = np.empty(n_paths)
    for start in range(0, n_paths, chunk_size):
        size = min(chunk_size, n_paths - start)
        dw, db = brownian_increments(rng, size, n_steps, dt, p.eta)
        paths = simulate_closed_loop(gains, p, dw, db, dt)
        terminal[start:start + size] = normalized_pnl(paths["X"][:, -1], paths["N"][:, -1])
    return terminal


def pnl_statistics(terminal: np.ndarray) -> dict[str, float]:
    """Sample moments, extremes and share of positive values of the terminal P&L."""
    if terminal.size < 2:
        raise ValueError("at least two replications are required")
    std = float(np.std(terminal, ddof=1))
    return {
        "n_paths": int(terminal.size),
        "mean": float(np.mean(terminal)),
        "std": std,
        "std_error_mean": std / np.sqrt(terminal.size),
        "min": float(np.min(terminal)),
        "max": float(np.max(terminal)),
        "fraction_positive": float(np.mean(terminal > 0)),
    }


def gap_closing_time(t: np.ndarray, n: np.ndarray, z: np.ndarray, threshold: float) -> float:
    """First time at which |N - Z| falls below ``threshold`` on one path."""
    inside = np.abs(n - z) < threshold
    if not inside.any():
        raise ValueError("the gap never closes within the horizon")
    return float(t[np.argmax(inside)])
