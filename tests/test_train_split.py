from fractions import Fraction

import numpy as np
import pytest

from stochastic_inference_engine import ModelComparator


@pytest.mark.parametrize(
    ("size", "fraction"),
    [
        (100, "0.29"),
        (100, "0.57"),
        (100, "0.58"),
        (100, "0.8"),
        (101, "0.8"),
        (252, "0.75"),
        (11, "0.5"),
    ],
)
def test_split_matches_decimal_fraction(size, fraction):
    returns = np.random.default_rng(1).normal(
        0.0, 0.01, size=size
    )
    expected = int(size * Fraction(fraction))

    result = ModelComparator.compare(
        returns, 1 / 252, float(fraction), ("gbm",)
    )

    assert result.n_train == expected
    assert result.n_test == size - expected
