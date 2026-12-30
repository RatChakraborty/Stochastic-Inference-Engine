import numpy as np
import pytest

from stochastic_inference_engine import (
    EulerMaruyamaSimulator,
    JumpDiffusionModel,
    MertonJumpDiffusion,
    SimulationConfig,
    SimulationEngine,
)


def make_simulator():
    return MertonJumpDiffusion(
        mu_func=lambda x, t: 0.5,
        sigma_func=lambda x, t: 0.3,
        jump_lambda=2.0,
        jump_mu=-0.4,
        jump_sigma=0.2,
    )


def test_engine_matches_direct_simulation():
    config = SimulationConfig(
        horizon=1.0, steps=20, paths=5, seed=42
    )

    result = SimulationEngine.run(
        JumpDiffusionModel(make_simulator(), x0=1.0), config
    )

    np.testing.assert_array_equal(
        result.values,
        make_simulator().simulate(
            x0=1.0, horizon=1.0, steps=20, paths=5, seed=42
        ),
    )
    assert result.model_name == "JumpDiffusionModel"


def test_terminal_moments():
    horizon = 2.0
    result = SimulationEngine.run(
        JumpDiffusionModel(make_simulator(), x0=1.0),
        SimulationConfig(
            horizon=horizon, steps=20, paths=50_000, seed=42
        ),
    )

    # Constant coefficients give a compound Poisson process
    # with drift: E = x0 + (a + lambda * m) * T and
    # Var = (b**2 + lambda * (m**2 + s**2)) * T.
    mean = 1.0 + (0.5 - 2.0 * 0.4) * horizon
    variance = (0.3**2 + 2.0 * (0.4**2 + 0.2**2)) * horizon

    assert abs(result.terminal_mean() - mean) < (
        4 * result.terminal_standard_error()
    )
    assert result.variance_path()[-1] == pytest.approx(
        variance, rel=0.03
    )


def test_invalid_arguments():
    with pytest.raises(TypeError):
        JumpDiffusionModel(
            EulerMaruyamaSimulator(
                lambda x, t: 0.0, lambda x, t: 1.0
            ),
            x0=1.0,
        )

    with pytest.raises(ValueError):
        JumpDiffusionModel(make_simulator(), x0=np.nan)
