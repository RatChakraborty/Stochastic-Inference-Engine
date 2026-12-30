import numpy as np
import pytest
from scipy.signal import lfilter

from stochastic_inference_engine import MCMCDiagnostics


def ar1_chain(phi, n, seed):
    """Stationary AR(1) chain with autocorrelation phi**lag."""
    noise = np.random.default_rng(seed).standard_normal(n)
    noise[0] /= np.sqrt(1 - phi**2)

    return lfilter([1.0], [1.0, -phi], noise)


@pytest.mark.parametrize("phi", [0.5, 0.9, 0.99, 0.995])
def test_ess_matches_ar1_formula(phi):
    # For AR(1) the ESS tends to n * (1 - phi) / (1 + phi).
    n = 200_000
    expected = n * (1 - phi) / (1 + phi)

    estimates = [
        MCMCDiagnostics.effective_sample_size(
            ar1_chain(phi, n, seed)
        )
        for seed in range(10)
    ]

    assert np.mean(estimates) == pytest.approx(
        expected, rel=0.15
    )


def test_short_max_lag_warns():
    chain = ar1_chain(0.99, 20_000, seed=1)

    with pytest.warns(RuntimeWarning, match="max_lag=100"):
        short = MCMCDiagnostics.effective_sample_size(
            chain, max_lag=100
        )

    assert short > MCMCDiagnostics.effective_sample_size(chain)


@pytest.mark.filterwarnings("error")
def test_long_enough_max_lag_matches_default():
    chain = ar1_chain(0.5, 20_000, seed=2)

    assert MCMCDiagnostics.effective_sample_size(
        chain, max_lag=100
    ) == pytest.approx(
        MCMCDiagnostics.effective_sample_size(chain)
    )


@pytest.mark.parametrize("max_lag", [0, -1, 2.5, True])
def test_invalid_max_lag(max_lag):
    with pytest.raises(ValueError):
        MCMCDiagnostics.effective_sample_size(
            np.arange(10.0), max_lag=max_lag
        )
