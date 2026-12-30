import numpy as np
import pytest

from stochastic_inference_engine import (
    GeometricBrownianMotion,
    MertonAssetPriceModel,
    SimulationConfig,
    SyntheticDataGenerator,
)


@pytest.mark.parametrize(
    ("horizon", "steps"),
    [(1.0, 252), (1.0, 12), (5.0, 260), (0.5, 126)],
)
def test_default_recovers_gbm_volatility(horizon, steps):
    dataset = SyntheticDataGenerator.generate(
        GeometricBrownianMotion(x0=100.0, mu=0.08, sigma=0.20),
        SimulationConfig(
            horizon=horizon, steps=steps, paths=5000, seed=42
        ),
    )

    assert dataset.annualized_volatility() == pytest.approx(
        0.20, rel=0.02
    )


def test_default_matches_merton_variance():
    model = MertonAssetPriceModel(
        x0=100.0,
        mu=0.08,
        sigma=0.20,
        jump_lambda=2.0,
        jump_mu=-0.05,
        jump_sigma=0.10,
    )
    dataset = SyntheticDataGenerator.generate(
        model,
        SimulationConfig(
            horizon=1.0, steps=12, paths=20_000, seed=42
        ),
    )
    _, yearly_variance = model.log_return_moments(1.0)

    assert dataset.annualized_volatility() == pytest.approx(
        np.sqrt(yearly_variance), rel=0.02
    )


def test_explicit_frequency_scales_step_volatility():
    dataset = SyntheticDataGenerator.generate(
        GeometricBrownianMotion(x0=100.0, mu=0.08, sigma=0.20),
        SimulationConfig(
            horizon=1.0, steps=12, paths=10, seed=42
        ),
    )

    assert dataset.annualized_volatility(252) == pytest.approx(
        np.sqrt(252 * dataset.variance_log_return())
    )

    with pytest.raises(ValueError):
        dataset.annualized_volatility(0)
