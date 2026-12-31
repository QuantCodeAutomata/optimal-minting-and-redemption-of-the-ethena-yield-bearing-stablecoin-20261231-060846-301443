import numpy as np
import pytest

from src import coefficients
from src.model import default_params


@pytest.fixture(scope="session")
def params():
    return default_params()


@pytest.fixture(scope="session")
def alpha(params) -> np.ndarray:
    return coefficients.solve_newton(params)


@pytest.fixture(scope="session")
def gains(alpha, params):
    return coefficients.feedback_gains(alpha, params)
