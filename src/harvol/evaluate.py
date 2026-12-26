"""Forecast losses and tests of whether a difference in loss is more than luck."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from arch.bootstrap import MCS
from scipy import stats

from harvol.volatility import annualized_vol


def qlike(outcome: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """QLIKE, ``log f + y/f``. Lower is better, and under-forecasting costs most.

    With squared error it is one of the few losses that rank forecasts correctly when the outcome
    is only a noisy proxy for true variance (Patton, 2011). This form allows ``y = 0``.
    """
    return forecasts.rdiv(outcome, axis=0) + np.log(forecasts)


def qlike_distance(outcome: pd.Series, forecasts: pd.DataFrame) -> pd.DataFrame:
    """QLIKE shifted so a perfect forecast scores zero. Needs ``y > 0``."""
    ratio = forecasts.rdiv(outcome, axis=0)
    return ratio - np.log(ratio) - 1


def vol_rmse(outcome: pd.Series, forecasts: pd.DataFrame) -> pd.Series:
    """Root mean squared error in annualized volatility points."""
    error = forecasts.apply(annualized_vol).sub(annualized_vol(outcome), axis=0)
    return 100 * np.sqrt((error**2).mean())


@dataclass(frozen=True)
class DieboldMariano:
    """Positive ``statistic`` means the first model had the lower loss."""

    statistic: float
    p_value: float


def diebold_mariano(loss: pd.Series, benchmark_loss: pd.Series) -> DieboldMariano:
    """Two-sided test of equal average loss with a Newey-West variance."""
    difference = (benchmark_loss - loss).to_numpy()
    n = len(difference)
    centred = difference - difference.mean()
    lags = int(4 * (n / 100) ** (2 / 9))
    long_run = centred @ centred / n
    for lag in range(1, lags + 1):
        long_run += 2 * (1 - lag / (lags + 1)) * (centred[lag:] @ centred[:-lag]) / n
    if long_run <= 0:
        return DieboldMariano(0.0, 1.0)
    statistic = float(difference.mean() / np.sqrt(long_run / n))
    return DieboldMariano(statistic, float(2 * stats.norm.sf(abs(statistic))))


def confidence_set(losses: pd.DataFrame, *, size: float = 0.10, seed: int = 0) -> list[str]:
    """Hansen, Lunde and Nason's model confidence set: models not distinguishable from the best."""
    test = MCS(losses, size=size, reps=1000, block_size=22, method="max", seed=seed)
    test.compute()
    return [name for name in losses.columns if name in set(test.included)]
