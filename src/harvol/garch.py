"""GARCH-family benchmarks, estimated by quasi-maximum likelihood with the ``arch`` package."""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch import arch_model
from arch.utility.exceptions import ConvergenceWarning, StartingValueWarning
from numpy.typing import NDArray

SCALE = 100.0  # arch's optimizer is reliable when returns are in percent


class FitError(RuntimeError):
    """The likelihood optimizer did not converge."""


@dataclass(frozen=True)
class GARCHModel:
    """GARCH(1,1), or GJR-GARCH when ``gamma`` is non-zero.

    ``s2[t+1] = omega + (alpha + gamma * [e[t] < 0]) * e[t]^2 + beta * s2[t]``, in percent units.
    """

    mu: float
    omega: float
    alpha: float
    gamma: float
    beta: float
    initial_variance: float

    @classmethod
    def fit(cls, returns: pd.Series, *, asymmetric: bool = False, mean: bool = True) -> GARCHModel:
        """Fit to a history of returns, oldest first."""
        spec = arch_model(
            returns.to_numpy() * SCALE,
            mean="constant" if mean else "zero",
            vol="garch",
            p=1,
            o=int(asymmetric),
            q=1,
            rescale=False,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", StartingValueWarning)
            warnings.simplefilter("ignore", RuntimeWarning)
            result = spec.fit(disp="off", show_warning=False)
        params = result.params
        if result.convergence_flag != 0 or not np.isfinite(params).all():
            raise FitError(f"optimizer flag {result.convergence_flag}")
        return cls(
            mu=float(params.get("mu", 0.0)),
            omega=float(params["omega"]),
            alpha=float(params["alpha[1]"]),
            gamma=float(params.get("gamma[1]", 0.0)),
            beta=float(params["beta[1]"]),
            initial_variance=float(result.conditional_volatility[0] ** 2),
        )

    def predict(self, returns: pd.Series) -> pd.Series:
        """Variance forecast for the day after each date.

        ``returns`` must begin where the training sample began, so that the recursion starts from
        the fitted initial variance.
        """
        shock = returns.to_numpy() * SCALE - self.mu
        arch_term: NDArray[np.float64] = (self.alpha + self.gamma * (shock < 0)) * shock**2
        out = np.empty(len(shock))
        variance = self.initial_variance
        for t, news in enumerate(arch_term):
            variance = self.omega + news + self.beta * variance
            out[t] = variance
        return pd.Series(out / SCALE**2, index=returns.index)
