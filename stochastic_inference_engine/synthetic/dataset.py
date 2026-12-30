from dataclasses import dataclass
from types import MappingProxyType
from typing import Mapping

import numpy as np

from ..core.results import SimulationResult


@dataclass(frozen=True)
class SyntheticDataset:
    """Synthetic positive asset-price paths and return statistics.
    """

    simulation: SimulationResult
    model_parameters: Mapping[str, float]

    def __post_init__(self):
        if not isinstance(self.simulation, SimulationResult):
            raise TypeError(
                "simulation must be a SimulationResult."
            )

        if not isinstance(self.model_parameters, dict):
            raise TypeError(
                "model_parameters must be a dictionary."
            )

        if np.any(self.simulation.values <= 0):
            raise ValueError(
                "Synthetic asset prices must be positive."
            )

        object.__setattr__(
            self,
            "model_parameters",
            MappingProxyType(self.model_parameters.copy()),
        )

    def __reduce__(self):
        # MappingProxyType cannot be pickled, so rebuild the
        # dataset from a plain dictionary.
        return (
            type(self),
            (self.simulation, dict(self.model_parameters)),
        )

    @property
    def prices(self) -> np.ndarray:
        """Return simulated asset-price paths."""
        return self.simulation.values.copy()

    @property
    def time_grid(self) -> np.ndarray:
        return self.simulation.time_grid.copy()

    @property
    def model_name(self) -> str:
        return self.simulation.model_name

    @property
    def n_paths(self) -> int:
        return self.simulation.n_paths

    @property
    def n_steps(self) -> int:
        return self.simulation.n_steps

    @property
    def dt(self) -> float:
        """Time step of an equally spaced grid."""
        times = self.simulation.time_grid
        dt = float((times[-1] - times[0]) / self.n_steps)

        if not np.allclose(np.diff(times), dt, rtol=1e-6, atol=0.0):
            raise ValueError(
                "dt is undefined because the time grid "
                "is not equally spaced."
            )

        return dt

    @property
    def log_returns(self) -> np.ndarray:
        """Logarithmic returns along the time axis."""
        prices = self.simulation.values

        simple_returns = (
            (prices[1:] - prices[:-1]) / prices[:-1]
        )

        return np.log1p(simple_returns)

    @property
    def simple_returns(self) -> np.ndarray:
        """Simple returns along the time axis."""
        prices = self.simulation.values

        return (
            (prices[1:] - prices[:-1]) / prices[:-1]
        )

    @property
    def terminal_prices(self) -> np.ndarray:
        return self.simulation.terminal_values

    def mean_log_return(self) -> float:
        """Mean of all simulated log-return increments."""
        return float(np.mean(self.log_returns))

    def variance_log_return(self) -> float:
        """Pooled sample variance of log-return increments."""
        returns = self.log_returns.ravel()

        if len(returns) < 2:
            raise ValueError(
                "At least two returns are required."
            )

        return float(np.var(returns, ddof=1))

    def annualized_volatility(
        self,
        periods_per_year: int | None = None,
    ) -> float:
        """Annualized volatility of the log returns.

        By default the frequency comes from the dataset's own
        time step, with time measured in years. Pass
        periods_per_year to use a different frequency.
        """
        if periods_per_year is None:
            return float(
                np.sqrt(self.variance_log_return() / self.dt)
            )

        if (
            isinstance(periods_per_year, (bool, np.bool_))
            or not isinstance(
                periods_per_year, (int, np.integer)
            )
            or periods_per_year <= 0
        ):
            raise ValueError(
                "periods_per_year must be a positive integer."
            )

        return float(
            np.sqrt(self.variance_log_return())
            * np.sqrt(periods_per_year)
        )

    def terminal_summary(self) -> dict:
        """Summarize the terminal asset-price distribution."""
        terminal = self.terminal_prices

        return {
            "mean": float(np.mean(terminal)),
            "median": float(np.median(terminal)),
            "std": (
                float(np.std(terminal, ddof=1))
                if len(terminal) > 1
                else 0.0
            ),
            "min": float(np.min(terminal)),
            "max": float(np.max(terminal)),
            "q05": float(np.quantile(terminal, 0.05)),
            "q95": float(np.quantile(terminal, 0.95)),
        }

