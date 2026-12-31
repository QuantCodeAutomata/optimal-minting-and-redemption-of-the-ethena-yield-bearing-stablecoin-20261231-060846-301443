"""Brownian increments driving the simulation of the closed-loop system."""

import numpy as np


def brownian_increments(
    rng: np.random.Generator, n_paths: int, n_steps: int, dt: float, eta: float
) -> tuple[np.ndarray, np.ndarray]:
    """Increments (dW, dB) of two Brownian motions with correlation ``eta``.

    Both arrays have shape (n_paths, n_steps).
    """
    if n_paths < 1 or n_steps < 1 or dt <= 0 or not -1.0 < eta < 1.0:
        raise ValueError("invalid simulation size, time step or correlation")
    shocks = rng.standard_normal((2, n_paths, n_steps)) * np.sqrt(dt)
    dw = shocks[0]
    db = eta * shocks[0] + np.sqrt(1.0 - eta**2) * shocks[1]
    return dw, db
