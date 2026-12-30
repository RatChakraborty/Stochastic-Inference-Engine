import copy
import pickle

import numpy as np
import pytest

from stochastic_inference_engine import (
    GBMCalibrator,
    GeometricBrownianMotion,
    ModelComparator,
    SimulationConfig,
    SyntheticDataGenerator,
)


def round_trip(value):
    return pickle.loads(pickle.dumps(value))


@pytest.fixture
def dataset():
    return SyntheticDataGenerator.generate(
        GeometricBrownianMotion(x0=100.0, mu=0.08, sigma=0.2),
        SimulationConfig(
            horizon=1.0, steps=50, paths=2, seed=42
        ),
    )


@pytest.mark.parametrize("clone", [round_trip, copy.deepcopy])
def test_calibration_result(dataset, clone):
    result = GBMCalibrator.fit(dataset.log_returns, dataset.dt)
    restored = clone(result)

    assert restored == result
    assert restored.standard_errors == result.standard_errors

    with pytest.raises(TypeError):
        restored.parameters["mu"] = 0.0


@pytest.mark.parametrize("clone", [round_trip, copy.deepcopy])
def test_dataset(dataset, clone):
    restored = clone(dataset)

    np.testing.assert_array_equal(
        restored.prices, dataset.prices
    )
    assert restored.model_parameters == dataset.model_parameters
    assert not restored.simulation.values.flags.writeable
    assert not restored.simulation.time_grid.flags.writeable

    with pytest.raises(TypeError):
        restored.model_parameters["mu"] = 0.0


def test_comparison_result(dataset):
    comparison = ModelComparator.compare(
        dataset.log_returns[:, 0], dataset.dt, models=("gbm",)
    )

    assert round_trip(comparison) == comparison
