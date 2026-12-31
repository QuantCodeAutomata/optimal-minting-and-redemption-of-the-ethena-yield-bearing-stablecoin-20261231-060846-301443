import numpy as np
import pytest

from src import stationary
from src.model import default_params, drift_matrix


@pytest.fixture(scope="module")
def sigma(gains, params):
    return stationary.stationary_covariance(
        drift_matrix(gains, params), stationary.noise_covariance(params))


def test_equilibrium_stops_trading_and_flows(gains, params):
    point = stationary.equilibrium(gains, params)
    assert point["D_star"] == pytest.approx(-2.0)
    assert point["N_star"] == pytest.approx(40200.0)
    rate = (gains.gamma_n * point["N_star"] + gains.gamma_d * point["D_star"]
            + gains.gamma_z * point["Z_star"] + gains.gamma_0)
    assert rate == pytest.approx(0.0, abs=1e-6)
    assert params.m - params.beta * point["N_star"] == pytest.approx(point["D_star"])
    assert point["E_star"] == pytest.approx(point["N_star"] - point["Z_star"])


def test_eigenvalues_match_the_paper(gains, params):
    eigenvalues = np.sort(np.linalg.eigvals(drift_matrix(gains, params)).real)
    assert eigenvalues[0] == pytest.approx(-14.13, abs=5e-3)
    assert eigenvalues[1] == pytest.approx(-2.00, abs=5e-3)
    assert eigenvalues[2] == pytest.approx(-2.5e-5, abs=5e-7)


def test_moments_match_the_paper(sigma):
    stats = stationary.stationary_statistics(sigma)
    assert stats["sigma_N"] == pytest.approx(706.93, rel=1e-4)
    assert stats["sigma_D"] == pytest.approx(0.0367, abs=5e-5)
    assert stats["sigma_Z"] == pytest.approx(707.28, rel=1e-4)
    assert stats["sigma_E"] == pytest.approx(1.01, abs=5e-3)
    assert stats["corr_ND"] == pytest.approx(-0.962, abs=5e-4)
    assert stats["corr_DZ"] == pytest.approx(-0.962, abs=5e-4)
    assert stats["corr_NZ"] == pytest.approx(0.9999991, abs=5e-8)
    assert stats["corr_ED"] == pytest.approx(0.36, abs=5e-3)


def test_covariance_solves_lyapunov_and_is_positive(sigma, gains, params):
    drift = drift_matrix(gains, params)
    residual = drift @ sigma + sigma @ drift.T + stationary.noise_covariance(params)
    assert np.abs(residual).max() < 1e-6
    assert np.linalg.eigvalsh(sigma).min() > 0


def test_one_dimensional_ornstein_uhlenbeck_variance():
    sigma = stationary.stationary_covariance(np.array([[-2.0]]), np.array([[9.0]]))
    assert sigma[0, 0] == pytest.approx(9.0 / 4.0)


def test_unstable_drift_is_rejected():
    with pytest.raises(ValueError):
        stationary.stationary_covariance(np.array([[0.1]]), np.array([[1.0]]))


def test_correlated_noise_enters_off_diagonally():
    cov = stationary.noise_covariance(default_params(eta=0.5))
    assert cov[1, 2] == pytest.approx(0.5 * 0.02 * 5.0)
    assert cov[1, 1] == pytest.approx(0.02**2)


@pytest.mark.parametrize("panel", stationary.PANELS)
@pytest.mark.parametrize("level", [1.0, 2.0, 3.0])
def test_ellipse_points_sit_at_the_mahalanobis_level(sigma, panel, level):
    cov = stationary.panel_covariance(sigma, panel)
    points = stationary.ellipse_points(cov, level)
    np.testing.assert_allclose(stationary.mahalanobis(points, cov), level, rtol=1e-6)
    geometry = stationary.ellipse_geometry(cov, level)
    assert np.abs(points[:, 0]).max() == pytest.approx(geometry["half_width_x"], rel=1e-3)
    assert np.abs(points[:, 1]).max() == pytest.approx(geometry["half_width_y"], rel=1e-3)


def test_pseudo_inverse_handles_a_singular_covariance():
    cov = np.array([[1.0, 1.0], [1.0, 1.0]])
    assert stationary.mahalanobis(np.array([[1.0, 1.0]]), cov)[0] == pytest.approx(1.0)
    points = stationary.ellipse_points(cov, 1.0)
    np.testing.assert_allclose(points[:, 0], points[:, 1], atol=1e-7)
