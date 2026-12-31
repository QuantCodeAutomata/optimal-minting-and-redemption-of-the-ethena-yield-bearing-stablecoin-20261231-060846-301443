import numpy as np
import pytest

from data.generate_synthetic import brownian_increments
from src import simulation, stationary
from src.model import default_params, drift_matrix, optimal_rate


def increments(n_paths, n_steps, dt=1e-3, seed=0, eta=0.0):
    return brownian_increments(np.random.default_rng(seed), n_paths, n_steps, dt, eta)


def test_increments_have_brownian_moments_and_correlation():
    dw, db = increments(400, 500, dt=0.01, eta=0.5)
    assert dw.shape == db.shape == (400, 500)
    assert dw.var() == pytest.approx(0.01, rel=0.02)
    assert db.var() == pytest.approx(0.01, rel=0.02)
    assert np.corrcoef(dw.ravel(), db.ravel())[0, 1] == pytest.approx(0.5, abs=0.01)


@pytest.mark.parametrize("args", [(0, 10, 1e-3, 0.0), (1, 0, 1e-3, 0.0),
                                  (1, 10, 0.0, 0.0), (1, 10, 1e-3, 1.0)])
def test_increments_reject_invalid_arguments(args):
    with pytest.raises(ValueError):
        brownian_increments(np.random.default_rng(0), *args)


def test_single_euler_step_by_hand(gains, params):
    p, dt = params, 1e-3
    dw, db = np.array([[0.03]]), np.array([[-0.02]])
    paths = simulation.simulate_closed_loop(gains, p, dw, db, dt)
    d0, n0, z0 = 0.01, 90.0, 100.0
    rate = optimal_rate(gains, d0, n0, z0)
    assert rate > 0
    crowded = p.m - p.beta * n0
    assert paths["D"][0, 1] == pytest.approx(
        d0 + (-p.chi * (d0 - crowded) - p.mu * rate) * dt + p.c * 0.03)
    assert paths["D_uncontrolled"][0, 1] == pytest.approx(
        d0 - p.chi * (d0 - crowded) * dt + p.c * 0.03)
    assert paths["N"][0, 1] == pytest.approx(n0 + rate * dt)
    assert paths["Z"][0, 1] == pytest.approx(z0 + (p.nu + p.delta * d0) * dt - p.sigma * 0.02)
    carry = (p.q + p.chi) * d0 - p.chi * p.m + p.chi * p.beta * n0 + p.r + p.mu * rate
    assert paths["X"][0, 1] == pytest.approx(
        (carry * n0 - p.lam * rate**2) * dt - p.c * n0 * 0.03)


def test_paths_do_not_depend_on_later_increments(gains, params):
    dw, db = increments(3, 200)
    changed_w, changed_b = dw.copy(), db.copy()
    changed_w[:, 120:] *= -3.0
    changed_b[:, 120:] += 0.5
    base = simulation.simulate_closed_loop(gains, params, dw, db, 1e-3)
    other = simulation.simulate_closed_loop(gains, params, changed_w, changed_b, 1e-3)
    for key in ("D", "N", "Z", "X", "D_uncontrolled"):
        np.testing.assert_array_equal(base[key][:, :121], other[key][:, :121])
    assert not np.allclose(base["D"][:, 121:], other["D"][:, 121:])


def test_controlled_basis_equals_uncontrolled_without_permanent_impact(gains):
    p = default_params(mu=1e-12)
    paths = simulation.simulate_closed_loop(gains, p, *increments(2, 100), 1e-3)
    np.testing.assert_allclose(paths["D"], paths["D_uncontrolled"], atol=1e-9)


def test_terminal_pnl_matches_full_simulation_and_is_reproducible(gains, params):
    terminal = simulation.simulate_terminal_pnl(gains, params, 8, seed=5)
    full = simulation.simulate_closed_loop(gains, params, *increments(8, 1000, seed=5), 1e-3)
    np.testing.assert_allclose(terminal, full["X"][:, -1] / full["N"][:, -1])
    np.testing.assert_array_equal(
        terminal, simulation.simulate_terminal_pnl(gains, params, 8, seed=5))


def test_terminal_pnl_is_positive_with_the_reported_scale(gains, params):
    stats = simulation.pnl_statistics(
        simulation.simulate_terminal_pnl(gains, params, 2000, seed=11))
    assert stats["fraction_positive"] == 1.0
    assert stats["mean"] == pytest.approx(0.046, rel=0.05)
    assert stats["std"] == pytest.approx(0.008, rel=0.1)


def test_position_closes_the_initial_gap_and_tracks_the_target(gains, params):
    paths = simulation.simulate_closed_loop(gains, params, *increments(50, 1000, seed=2), 1e-3)
    gap = paths["N"] - paths["Z"]
    assert np.all(gap[:, 0] == -10.0)
    assert np.sqrt(np.mean(gap[:, 500:] ** 2)) < 2.0


def test_stationary_covariance_is_preserved_by_the_simulator(gains, params):
    sigma = stationary.stationary_covariance(
        drift_matrix(gains, params), stationary.noise_covariance(params))
    point = stationary.equilibrium(gains, params)
    rng = np.random.default_rng(4)
    n_paths = 20_000
    dev = rng.multivariate_normal(np.zeros(3), sigma, size=n_paths, method="eigh")
    start = (point["D_star"] + dev[:, 1], point["N_star"] + dev[:, 0],
             point["Z_star"] + dev[:, 2], np.zeros(n_paths))
    paths = simulation.simulate_closed_loop(
        gains, params, *increments(n_paths, 1000, seed=9), 1e-3, initial_state=start)
    error = paths["N"][:, -1] - paths["Z"][:, -1]
    basis = paths["D"][:, -1]
    stats = stationary.stationary_statistics(sigma)
    assert error.mean() == pytest.approx(point["E_star"], abs=0.05)
    assert error.std() == pytest.approx(stats["sigma_E"], rel=0.03)
    assert basis.std() == pytest.approx(stats["sigma_D"], rel=0.03)
    assert np.corrcoef(error, basis)[0, 1] == pytest.approx(stats["corr_ED"], abs=0.03)


def test_edge_cases_are_rejected(gains, params):
    with pytest.raises(ValueError):
        simulation.n_time_steps(1.0, 0.3)
    with pytest.raises(ValueError):
        simulation.simulate_closed_loop(gains, params, np.zeros(10), np.zeros(10), 1e-3)
    with pytest.raises(ValueError):
        simulation.normalized_pnl(np.array([1.0]), np.array([0.0]))
    with pytest.raises(ValueError):
        simulation.pnl_statistics(np.array([0.1]))
    with pytest.raises(ValueError):
        simulation.gap_closing_time(np.array([0.0]), np.array([0.0]), np.array([5.0]), 1.0)
