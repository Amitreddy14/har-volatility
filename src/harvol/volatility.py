"""Daily variance estimators. Every function returns *daily variance* in decimal units.

All of them measure the trading session only (open to close). The overnight gap is excluded, so
anything compared with them has to describe the same window.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def parkinson(bars: pd.DataFrame) -> pd.Series:
    """Parkinson (1980): ``ln(H/L)^2 / (4 ln 2)``.

    About five times more efficient than a squared return under driftless Brownian motion.
    """
    return (np.log(bars["high"] / bars["low"]) ** 2 / (4 * np.log(2))).rename("parkinson")


def garman_klass(bars: pd.DataFrame) -> pd.Series:
    """Garman-Klass (1980): adds open and close to the range."""
    high_low = np.log(bars["high"] / bars["low"])
    close_open = np.log(bars["close"] / bars["open"])
    return (0.5 * high_low**2 - (2 * np.log(2) - 1) * close_open**2).rename("garman_klass")


def session_return(bars: pd.DataFrame) -> pd.Series:
    """Open-to-close log return, covering the same window as the range estimators."""
    return np.log(bars["close"] / bars["open"]).rename("session_return")


def realized_variance(intraday: pd.DataFrame, *, min_bars: int = 70) -> pd.Series:
    """Sum of squared intraday log returns per session, including the first bar's own move.

    Sessions with fewer than ``min_bars`` bars (half days, missing data) are dropped. A full
    US session has 78 five-minute bars.
    """
    index = pd.DatetimeIndex(intraday.index)
    day = pd.DatetimeIndex(index.date, name="date")
    previous = intraday["close"].groupby(day).shift(1).fillna(intraday["open"])
    squared = np.log(intraday["close"] / previous) ** 2
    grouped = squared.groupby(day)
    return grouped.sum()[grouped.size() >= min_bars].rename("realized_variance")


def positive(variance: pd.Series) -> pd.Series:
    """Drop zero-range days, whose log is undefined (a stale quote, not a calm market)."""
    return variance[variance > 0]


def annualized_vol(variance: pd.Series) -> pd.Series:
    """Daily variance to annualized volatility."""
    return np.sqrt(variance * TRADING_DAYS)
