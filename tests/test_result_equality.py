import numpy as np

from stochastic_inference_engine import (
    GeometricBrownianMotion,
    SimulationConfig,
    SimulationResult,
    SyntheticDataGenerator,
)


def make_result(times=(0.0, 1.0), value=1.0, name="model"):
    times = np.asarray(times)

    return SimulationResult(
        time_grid=times,
        values=np.full((len(times), 2), value),
        model_name=name,
    )


def test_equal_results():
    assert make_result() == make_result()


def test_unequal_results():
    result = make_result()

    assert result != make_result(times=(0.0, 2.0))
    assert result != make_result(times=(0.0, 1.0, 2.0))
    assert result != make_result(value=2.0)
    assert result != make_result(name="other")
    assert result != "model"


def test_datasets_with_same_seed_are_equal():
    def generate(seed):
        return SyntheticDataGenerator.generate(
            GeometricBrownianMotion(
                x0=100.0, mu=0.08, sigma=0.2
            ),
            SimulationConfig(
                horizon=1.0, steps=10, paths=3, seed=seed
            ),
        )

    assert generate(1) == generate(1)
    assert generate(1) != generate(2)
