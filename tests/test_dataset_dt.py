import numpy as np
import pytest

from stochastic_inference_engine import (
    GBMCalibrator,
    GeometricBrownianMotion,
    SimulationConfig,
    SimulationResult,
    SyntheticDataGenerator,
    SyntheticDataset,
)


def make_dataset(times, values=None):
    if values is None:
        values = np.full((len(times), 1), 100.0)

    return SyntheticDataset(
        SimulationResult(np.asarray(times), values, "test"), {}
    )


def test_dt_ignores_start_time():
    assert make_dataset([1.0, 2.0, 3.0]).dt == pytest.approx(1.0)


def test_shifted_grid_gives_same_calibration():
    original = SyntheticDataGenerator.generate(
        GeometricBrownianMotion(x0=100.0, mu=0.08, sigma=0.2),
        SimulationConfig(
            horizon=1.0, steps=252, paths=5, seed=42
        ),
    )
    shifted = make_dataset(
        original.time_grid + 1.0, original.prices
    )

    expected = GBMCalibrator.fit(
        original.log_returns, original.dt
    )
    result = GBMCalibrator.fit(shifted.log_returns, shifted.dt)

    assert result.parameters["sigma"] == pytest.approx(
        expected.parameters["sigma"]
    )


def test_dt_rejects_uneven_grid():
    with pytest.raises(ValueError, match="equally spaced"):
        make_dataset([0.0, 1.0, 3.0]).dt


def test_dt_accepts_long_generated_grid():
    config = SimulationConfig(
        horizon=10.0, steps=100_000, paths=1, seed=1
    )
    dataset = make_dataset(config.time_grid)

    assert dataset.dt == pytest.approx(config.dt)
