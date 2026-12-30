import numpy as np
import pytest

from stochastic_inference_engine import (
    GBMCalibrator,
    GeometricBrownianMotion,
    MCMCDiagnostics,
    SimulationConfig,
    StatisticalEvaluator,
    SyntheticDataGenerator,
)


# np.std of 100 copies of 0.001 rounds to about 2e-19, not 0.
CONSTANT = np.full(100, 0.001)


def test_gbm_fit_rejects_constant_returns():
    with pytest.raises(ValueError, match="constant returns"):
        GBMCalibrator.fit(CONSTANT, dt=1 / 252)


def test_gbm_fit_rejects_zero_volatility_simulation():
    dataset = SyntheticDataGenerator.generate(
        GeometricBrownianMotion(x0=100.0, mu=0.08, sigma=0.0),
        SimulationConfig(
            horizon=1.0, steps=252, paths=1, seed=1
        ),
    )

    with pytest.raises(ValueError, match="constant returns"):
        GBMCalibrator.fit(dataset.log_returns, dt=dataset.dt)


def test_gbm_fit_accepts_small_volatility():
    returns = np.random.default_rng(0).normal(
        0.0, 1e-8, size=5000
    )

    result = GBMCalibrator.fit(returns, dt=1.0)

    assert result.parameters["sigma"] == pytest.approx(
        1e-8, rel=0.05
    )


def test_summary_of_constant_returns():
    statistics = StatisticalEvaluator.summarize(CONSTANT)

    assert statistics.skewness == 0.0
    assert statistics.excess_kurtosis == 0.0


def test_autocorrelation_of_constant_returns():
    assert StatisticalEvaluator.autocorrelation(CONSTANT) == 0.0


def test_autocorrelation_ignores_constant_path():
    varying = np.random.default_rng(1).normal(size=100)

    assert StatisticalEvaluator.autocorrelation(
        np.column_stack([CONSTANT, varying])
    ) == pytest.approx(
        StatisticalEvaluator.autocorrelation(varying)
    )


def test_mcmc_diagnostics_reject_constant_chain():
    with pytest.raises(ValueError, match="constant chain"):
        MCMCDiagnostics.autocorrelation(CONSTANT, max_lag=3)

    with pytest.raises(ValueError, match="constant chain"):
        MCMCDiagnostics.effective_sample_size(CONSTANT)
