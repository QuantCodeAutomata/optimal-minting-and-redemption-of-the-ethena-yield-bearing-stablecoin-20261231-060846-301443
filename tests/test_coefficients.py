import numpy as np
import pytest
from scipy.optimize import minimize_scalar

from src import coefficients
from src.model import default_params, optimal_rate, reduced_hjb_residual, value_function

PRINTED_GAINS = (-14.11, 185.90, 14.11, 2.67)


def unreduced_hamiltonian(rate, state, alpha, p, step=1e-3):
    """HJB expression built from the primitive dynamics with numerical derivatives of V."""
    d, n, z = state
    value = lambda dd, dn, dz: value_function(alpha, d + dd, n + dn, z + dz)
    v0 = value(0, 0, 0)
    v_d = (value(step, 0, 0) - value(-step, 0, 0)) / (2 * step)
    v_n = (value(0, step, 0) - value(0, -step, 0)) / (2 * step)
    v_z = (value(0, 0, step) - value(0, 0, -step)) / (2 * step)
    v_dd = (value(step, 0, 0) - 2 * v0 + value(-step, 0, 0)) / step**2
    v_zz = (value(0, 0, step) - 2 * v0 + value(0, 0, -step)) / step**2
    v_dz = (value(step, 0, step) - value(step, 0, -step) - value(-step, 0, step)
            + value(-step, 0, -step)) / (4 * step**2)
    reward = (((p.q + p.chi) * d - p.chi * p.m + p.chi * p.beta * n + p.r + p.mu * rate) * n
              - p.lam * rate**2 - p.phi * (n - z) ** 2)
    generator = ((-p.chi * (d - p.m + p.beta * n) - p.mu * rate) * v_d + rate * v_n
                 + (p.nu + p.delta * d) * v_z + 0.5 * p.c**2 * v_dd + 0.5 * p.sigma**2 * v_zz
                 + p.eta * p.c * p.sigma * v_dz)
    return reward + generator - p.rho * v0


def test_gains_match_values_printed_in_the_paper(gains):
    for computed, printed in zip(gains, PRINTED_GAINS):
        assert computed == pytest.approx(printed, abs=5e-3)


def test_gain_signs_concavity_and_residual_inventory_brake(alpha, gains):
    assert alpha[0] < 0
    assert gains.gamma_n < 0 < gains.gamma_d
    assert gains.gamma_z > 0
    assert gains.gamma_n + gains.gamma_z == pytest.approx(0.002, abs=5e-4)


def test_all_equations_hold(alpha, params):
    assert np.abs(coefficients.coefficient_residuals(alpha, params)).max() < 1e-10


@pytest.mark.parametrize("eta", [0.0, 0.6])
def test_solution_maximises_the_unreduced_hamiltonian_to_zero(eta):
    p = default_params(eta=eta)
    alpha = coefficients.solve_newton(p)
    gains = coefficients.feedback_gains(alpha, p)
    rng = np.random.default_rng(1)
    for _ in range(10):
        d, n, z = rng.uniform(-0.05, 0.05), rng.uniform(50, 150), rng.uniform(50, 150)
        best = minimize_scalar(
            lambda rate: -unreduced_hamiltonian(rate, (d, n, z), alpha, p), method="brent")
        assert best.x == pytest.approx(optimal_rate(gains, d, n, z), abs=0.05)
        assert -best.fun == pytest.approx(0.0, abs=2e-2)


def test_reduced_hjb_residual_vanishes_far_from_the_origin(alpha, params):
    rng = np.random.default_rng(3)
    d = rng.uniform(-1, 1, 200)
    n, z = rng.uniform(-1e4, 1e4, (2, 200))
    residual, scale = reduced_hjb_residual(alpha, d, n, z, params)
    assert np.max(np.abs(residual) / scale) < 1e-10


def test_typeset_nd_equation_does_not_solve_the_hjb(params):
    solutions = coefficients.find_real_solutions(params, "printed", n_starts=200)
    assert solutions
    for alpha in solutions:
        gains = coefficients.feedback_gains(alpha, params)
        assert not np.allclose(gains, PRINTED_GAINS, rtol=0.05)
        residual, scale = reduced_hjb_residual(
            alpha, np.array([0.05]), np.array([100.0]), np.array([80.0]), params)
        assert abs(residual[0]) / scale[0] > 1e-3


def test_only_one_hjb_solution_is_admissible(params):
    solutions = coefficients.find_real_solutions(params, n_starts=200)
    admissible = [a for a in solutions if coefficients.is_admissible(a, params)]
    assert len(admissible) == 1


def test_reduced_scheme_of_remark3_matches_joint_solver(alpha, params):
    np.testing.assert_allclose(coefficients.solve_remark3(params), alpha, rtol=1e-9)


def test_delta_zero_cascade_matches_joint_solver():
    p = default_params(delta=0.0)
    hierarchical = coefficients.solve_decoupled(p)
    joint = coefficients.solve_newton(p, initial=1.1 * hierarchical)
    np.testing.assert_allclose(joint, hierarchical, rtol=1e-8, atol=1e-10)
    assert np.abs(coefficients.coefficient_residuals(hierarchical, p)).max() < 1e-10
    with pytest.raises(ValueError):
        coefficients.solve_decoupled(default_params())


def test_admissible_alpha8_root_is_continuous_in_delta(gains, params):
    at_zero = coefficients.alpha8_roots(gains.gamma_n, gains.gamma_d, default_params(delta=0.0))
    near_zero = coefficients.alpha8_roots(
        gains.gamma_n, gains.gamma_d, default_params(delta=1e-8))
    assert near_zero[0] == pytest.approx(at_zero[0], rel=1e-6)
    assert abs(near_zero[1]) > 1e9


def test_alpha8_root_solves_the_block_iv_equation(gains, params):
    alpha8 = coefficients.alpha8_roots(gains.gamma_n, gains.gamma_d, params)[0]
    alpha3, alpha6 = coefficients.block_two(gains.gamma_n, gains.gamma_d, alpha8, params)
    c_z = alpha3 - params.mu * alpha6
    assert params.rho * alpha8 == pytest.approx(-params.phi + c_z**2 / (4 * params.lam))


def test_invalid_inputs_are_rejected(alpha, params):
    with pytest.raises(ValueError):
        default_params(lam=0.0)
    with pytest.raises(ValueError):
        default_params(eta=1.0)
    with pytest.raises(ValueError):
        coefficients.coefficient_residuals(alpha, params, "other")
