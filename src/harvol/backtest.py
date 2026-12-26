"""Walk-forward forecasts from every model on identical information.

Rows are indexed by *origin*: the forecast on row ``t`` is made after the close of day ``t`` for
day ``t+1``. Models are refitted every ``refit`` days on the trailing ``window`` days, and between
refits only their inputs move forward. The last row is the live forecast, with no outcome yet.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import pandas as pd

from harvol.garch import FitError, GARCHModel
from harvol.har import MONTH, HARModel
from harvol.volatility import parkinson, session_return

EWMA_DECAY = 0.94

#: Model name -> which volatility measure its forecast is expressed in.
MODELS = {
    "har": "range",
    "har_raw": "range",
    "range_garch": "range",
    "garch": "return",
    "gjr_garch": "return",
    "ewma": "return",
    "last_day": "range",
}


@dataclass(frozen=True)
class Backtest:
    """``range_target`` and ``return_target`` hold forecasts rescaled to each outcome's level."""

    range_target: pd.DataFrame
    return_target: pd.DataFrame
    outcomes: pd.DataFrame
    har: HARModel
    failed_fits: dict[str, int]


def prepare(bars: pd.DataFrame) -> pd.DataFrame:
    """Range variance and session returns, without the rare zero-range (stale) days."""
    frame = pd.DataFrame({"range": parkinson(bars), "return": session_return(bars)})
    return frame[frame["range"] > 0]


def walk_forward(bars: pd.DataFrame, *, window: int = 1000, refit: int = 5) -> Backtest:
    """Run every model through the sample. No value after day ``t`` can reach row ``t``."""
    data = prepare(bars)
    if len(data) <= window:
        raise ValueError(f"need more than {window} usable days, got {len(data)}")
    if window <= 3 * MONTH + 1:
        raise ValueError(f"window must exceed {3 * MONTH + 1} days")
    if refit < 1:
        raise ValueError("refit must be at least 1")

    squared = data["return"] ** 2
    # Signed so that the "return" squares to the range variance: GARCH on HAR's own information.
    range_return = np.sign(data["return"]).replace(0, 1) * np.sqrt(data["range"])
    fitters: dict[str, tuple[pd.Series, Callable[[pd.Series], GARCHModel]]] = {
        "garch": (data["return"], GARCHModel.fit),
        "gjr_garch": (data["return"], lambda r: GARCHModel.fit(r, asymmetric=True)),
        "range_garch": (range_return, lambda r: GARCHModel.fit(r, mean=False)),
    }

    fitted: dict[str, tuple[GARCHModel, int]] = {}
    failed = dict.fromkeys(fitters, 0)
    har = None
    blocks: dict[str, list[pd.DataFrame]] = {"range": [], "return": []}

    for origin in range(window - 1, len(data), refit):
        begin, end = origin - window + 1, min(origin + refit, len(data))
        train = data["range"].iloc[begin : origin + 1]
        seen = data["range"].iloc[begin:end]
        har = HARModel.fit(train)
        forecasts = {
            "har": har.predict(seen),
            "har_raw": HARModel.fit(train, log=False).predict(seen),
            "last_day": seen,
            "ewma": squared.iloc[begin:end].ewm(alpha=1 - EWMA_DECAY).mean(),
        }
        for name, (series, fit) in fitters.items():
            try:
                fitted[name] = (fit(series.iloc[begin : origin + 1]), begin)
            except FitError:
                failed[name] += 1
                if name not in fitted:
                    raise
            model, fitted_from = fitted[name]
            forecasts[name] = model.predict(series.iloc[fitted_from:end])

        block = pd.DataFrame(forecasts).loc[data.index[origin:end], list(MODELS)]
        # The two outcomes differ in average level, because a range observed in discrete trades
        # misses the true extremes. Rescale by the training ratio so no model gains or loses
        # merely from the units of the data it was fitted on.
        to_return = squared.iloc[begin : origin + 1].mean() / train.mean()
        scale = {
            "range": {m: 1.0 if unit == "range" else 1 / to_return for m, unit in MODELS.items()},
            "return": {m: 1.0 if unit == "return" else to_return for m, unit in MODELS.items()},
        }
        for target, factors in scale.items():
            blocks[target].append(block * pd.Series(factors))

    assert har is not None
    origins = data.index[window - 1 :]
    outcomes = pd.DataFrame({"range": data["range"], "return": squared}).shift(-1).loc[origins]
    return Backtest(
        range_target=pd.concat(blocks["range"]),
        return_target=pd.concat(blocks["return"]),
        outcomes=outcomes,
        har=har,
        failed_fits=failed,
    )
