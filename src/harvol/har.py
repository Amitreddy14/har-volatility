"""Corsi's (2009) Heterogeneous Autoregressive model of volatility.

Tomorrow's log variance is regressed on three averages of past log variance::

    x[t+1] = b0 + b_d * x[t] + b_w * mean(x[t-4..t]) + b_m * mean(x[t-21..t]) + e[t+1]

The three terms stand for traders who react at daily, weekly and monthly horizons. Working in
logs stops a few crisis days from dominating least squares and keeps every forecast positive.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from numpy.typing import NDArray

WEEK = 5
MONTH = 22
TERMS = ("intercept", "daily", "weekly", "monthly")

Array = NDArray[np.float64]


def har_features(x: pd.Series) -> pd.DataFrame:
    """Daily, weekly and monthly averages known at the end of each day."""
    return pd.DataFrame(
        {
            "daily": x,
            "weekly": x.rolling(WEEK).mean(),
            "monthly": x.rolling(MONTH).mean(),
        }
    ).dropna()


def newey_west_covariance(design: Array, residuals: Array, lags: int) -> Array:
    """HAC covariance of OLS coefficients with Bartlett weights."""
    scores = design * residuals[:, None]
    meat = scores.T @ scores
    for lag in range(1, lags + 1):
        gamma = scores[lag:].T @ scores[:-lag]
        meat += (1 - lag / (lags + 1)) * (gamma + gamma.T)
    bread = np.linalg.inv(design.T @ design)
    return np.asarray(bread @ meat @ bread)


@dataclass(frozen=True)
class HARModel:
    """A fitted HAR regression. Build it with :meth:`fit`."""

    coefficients: Array
    standard_errors: Array
    residual_variance: float
    r_squared: float
    bounds: tuple[float, float]
    log: bool

    @classmethod
    def fit(cls, variance: pd.Series, *, log: bool = True) -> HARModel:
        """Fit by OLS on a history of daily variance, oldest first.

        ``log=False`` fits raw variance. It exists to show what the log transform buys.
        """
        if log and not (variance > 0).all():
            raise ValueError("log HAR needs strictly positive variance")
        x = np.log(variance) if log else variance
        features = har_features(x)
        design = np.column_stack([np.ones(len(features) - 1), features.to_numpy()[:-1]])
        target = x.loc[features.index].to_numpy()[1:]
        if len(target) <= 2 * MONTH:
            raise ValueError(f"need more than {3 * MONTH} days of variance to fit HAR")
        beta = np.linalg.lstsq(design, target, rcond=None)[0]
        residuals = target - design @ beta
        covariance = newey_west_covariance(design, residuals, lags=MONTH)
        return cls(
            coefficients=beta,
            standard_errors=np.sqrt(np.diag(covariance)),
            residual_variance=float(residuals @ residuals / (len(target) - len(beta))),
            r_squared=float(1 - residuals.var() / target.var()),
            bounds=(float(variance.min()), float(variance.max())),
            log=log,
        )

    def predict(self, variance: pd.Series) -> pd.Series:
        """Variance forecast for the day after each date, using data up to that date only.

        Exponentiating a log forecast gives the median, not the mean, so the log model adds the
        lognormal correction ``s^2 / 2``. The raw model can go negative, so it is clipped to the
        range seen in training.
        """
        features = har_features(np.log(variance) if self.log else variance)
        fitted = self.coefficients[0] + features @ self.coefficients[1:]
        if self.log:
            return np.exp(fitted + self.residual_variance / 2)
        return fitted.clip(*self.bounds)
