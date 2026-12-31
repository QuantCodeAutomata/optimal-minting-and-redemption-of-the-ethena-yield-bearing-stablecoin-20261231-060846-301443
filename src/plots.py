"""Static versions of Figures 1 and 2."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np

from src import config
from src.simulation import normalized_pnl
from src.stationary import ellipse_points, panel_covariance


def plot_figure1(paths: dict[str, np.ndarray], path: Path) -> None:
    """Basis, position versus target and normalised P&L of the first simulated path."""
    t = paths["t"]
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    axes[0].plot(t, paths["D"][0], color="tab:blue", label=r"controlled $D_t$")
    axes[0].plot(t, paths["D_uncontrolled"][0], "--", color="tab:red",
                 label=r"uncontrolled $D^0_t$")
    axes[0].set(title="Basis", ylabel="basis")
    axes[1].plot(t, paths["N"][0], color="tab:blue", label=r"position $N_t$")
    axes[1].plot(t, paths["Z"][0], "--", color="tab:red", label=r"target $Z_t$")
    axes[1].set(title="Position and target", ylabel="units of ETH")
    axes[2].plot(t, normalized_pnl(paths["X"][0], paths["N"][0]), color="tab:blue",
                 label=r"$X_t/(S N_t)$")
    axes[2].set(title="Normalised P&L", ylabel="P&L per unit held")
    for axis in axes:
        axis.set_xlabel("time t")
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_figure2(sigma: np.ndarray, path: Path) -> None:
    """1, 2 and 3 sigma ellipses of the three stationary marginals."""
    labels = {
        "ND": (r"$N - N^*$", r"$D - D^*$"),
        "DZ": (r"$D - D^*$", r"$Z - Z^*$"),
        "ED": (r"$E - E^*$", r"$D - D^*$"),
    }
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8))
    for axis, (panel, (x_label, y_label)) in zip(axes, labels.items()):
        cov = panel_covariance(sigma, panel)
        for level in sorted(config.ELLIPSE_LEVELS, reverse=True):
            points = ellipse_points(cov, level)
            axis.fill(points[:, 0], points[:, 1], color="tab:blue", alpha=0.25,
                      label=rf"${level:g}\sigma$")
        axis.plot(0, 0, "k+", markersize=12, label="mean")
        axis.set(xlabel=x_label, ylabel=y_label)
        axis.legend()
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
