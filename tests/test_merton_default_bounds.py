import numpy as np
import pytest

from stochastic_inference_engine import (
    GBMCalibrator,
    GeometricBrownianMotion,
    MertonCalibrator,
    SimulationConfig,
    SyntheticDataGenerator,
)


def gbm_returns(mu, sigma, seed):
    dataset = SyntheticDataGenerator.generate(
        GeometricBrownianMotion(x0=100.0, mu=mu, sigma=sigma),
        SimulationConfig(
            horizon=1.0, steps=252, paths=1, seed=seed
        ),
    )

    return dataset.log_returns[:, 0], dataset.dt


@pytest.mark.parametrize(
    ("mu", "sigma"),
    [
        (0.08, 0.20),
        (3.0, 0.40),
        (0.10, 2.50),
        (0.02, 0.0009),
    ],
)
@pytest.mark.parametrize("seed", [0, 4, 7])
def test_merton_fits_at_least_as_well_as_gbm(mu, sigma, seed):
    # GBM is Merton with jump_lambda = 0, so the maximum
    # Merton likelihood cannot be below the GBM one.
    returns, dt = gbm_returns(mu, sigma, seed)

    gbm = GBMCalibrator.fit(returns, dt)
    merton = MertonCalibrator.fit(returns, dt)

    assert merton.log_likelihood >= gbm.log_likelihood - 1e-3


def test_default_bounds_used_for_typical_estimates():
    np.testing.assert_array_equal(
        MertonCalibrator._default_bounds(0.08, 0.20),
        MertonCalibrator.DEFAULT_BOUNDS,
    )


def test_explicit_bounds_are_respected():
    returns, dt = gbm_returns(3.0, 0.40, 0)

    result = MertonCalibrator.fit(
        returns,
        dt,
        n_starts=2,
        bounds=MertonCalibrator.DEFAULT_BOUNDS,
    )

    assert result.parameters["mu"] <= 2.0
