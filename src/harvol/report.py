"""Turn backtests into the numbers and the static page that get published."""

from __future__ import annotations

import json
from dataclasses import asdict
from importlib.resources import files
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from harvol import evaluate
from harvol.backtest import Backtest, prepare
from harvol.har import TERMS, har_features
from harvol.volatility import annualized_vol, parkinson, realized_variance

CHART_DAYS = 756
CHART_MODELS = ("har", "garch")


def proxy_check(bars: pd.DataFrame, intraday: pd.DataFrame) -> dict[str, float]:
    """How closely the daily range tracks 5-minute realized variance on recent sessions."""
    both = pd.concat([parkinson(bars), realized_variance(intraday)], axis=1, join="inner")
    both = both[(both > 0).all(axis=1)]
    return {
        "sessions": len(both),
        "log_correlation": float(np.corrcoef(np.log(both.to_numpy()), rowvar=False)[0, 1]),
        "level_ratio": float(both.iloc[:, 0].mean() / both.iloc[:, 1].mean()),
    }


def summarize(symbol: str, bars: pd.DataFrame, result: Backtest) -> dict[str, Any]:
    """Out-of-sample scores, the live forecast and recent history for one symbol."""
    known = result.outcomes.dropna().index
    outcome = result.outcomes.loc[known]
    forecasts = result.range_target.loc[known]
    range_loss = evaluate.qlike_distance(outcome["range"], forecasts)
    return_loss = evaluate.qlike(outcome["return"], result.return_target.loc[known])
    rmse = evaluate.vol_rmse(outcome["range"], forecasts)
    not_rejected = evaluate.confidence_set(range_loss)

    scores = {}
    for name in range_loss.columns:
        score: dict[str, Any] = {
            "qlike": float(range_loss[name].mean()),
            "vol_rmse": float(rmse[name]),
            "in_confidence_set": name in not_rejected,
        }
        if name != "har":
            score["har_vs_model"] = asdict(
                evaluate.diebold_mariano(range_loss["har"], range_loss[name])
            )
            score["har_vs_model_on_returns"] = asdict(
                evaluate.diebold_mariano(return_loss["har"], return_loss[name])
            )
        scores[name] = score

    latest = result.range_target.iloc[-1]
    inputs = har_features(np.log(prepare(bars)["range"])).iloc[-1]
    recent = annualized_vol(prepare(bars)["range"]).iloc[-CHART_DAYS:]
    # A forecast made on day t is plotted on day t+1, the day it is about.
    lines = result.range_target.shift(1).reindex(recent.index)
    return {
        "symbol": symbol,
        "as_of": f"{result.range_target.index[-1]:%Y-%m-%d}",
        "test_start": f"{known[0]:%Y-%m-%d}",
        "test_days": len(known),
        "failed_fits": result.failed_fits,
        "next_session_vol": {m: float(np.sqrt(v * 252)) for m, v in latest.items()},
        "har": {
            "coefficients": dict(zip(TERMS, result.har.coefficients.tolist(), strict=True)),
            "standard_errors": dict(zip(TERMS, result.har.standard_errors.tolist(), strict=True)),
            "r_squared": result.har.r_squared,
            "input_vol": {k: float(np.sqrt(np.exp(v) * 252)) for k, v in inputs.items()},
        },
        "scores": scores,
        "history": {
            "date": [f"{d:%Y-%m-%d}" for d in recent.index],
            "observed": recent.round(4).tolist(),
            **{
                m: [None if np.isnan(v) else round(float(v), 4) for v in annualized_vol(lines[m])]
                for m in CHART_MODELS
            },
        },
    }


def write_site(summaries: list[dict[str, Any]], settings: dict[str, Any], out: Path) -> None:
    """Write ``results.json`` and a self-contained ``index.html``."""
    payload = {"settings": settings, "assets": summaries}
    text = json.dumps(payload, allow_nan=False)
    template = files("harvol").joinpath("dashboard.html").read_text(encoding="utf-8")
    out.mkdir(parents=True, exist_ok=True)
    (out / "results.json").write_text(json.dumps(payload, indent=1), encoding="utf-8")
    # "<" is escaped so that no string in the data can close the script element.
    page = template.replace("__DATA__", text.replace("<", "\\u003c"))
    (out / "index.html").write_text(page, encoding="utf-8")
