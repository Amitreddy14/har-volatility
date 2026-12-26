"""Price data from Yahoo Finance, with validation and an on-disk cache.

Yahoo's chart API is free and needs no key, but it is unofficial: it can rate-limit or change
shape. Downloads are therefore retried, validated before use, and cached.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

import pandas as pd

HOSTS = ("query1.finance.yahoo.com", "query2.finance.yahoo.com")
COLUMNS = ["open", "high", "low", "close"]


class DataError(RuntimeError):
    """The data source failed or returned something unusable."""


def _get_json(path: str, *, attempts: int = 4, backoff: float = 2.0) -> dict[str, Any]:
    error: Exception | None = None
    for attempt in range(attempts):
        host = HOSTS[attempt % len(HOSTS)]
        request = urllib.request.Request(
            f"https://{host}{path}", headers={"User-Agent": "Mozilla/5.0"}
        )
        try:
            with urllib.request.urlopen(request, timeout=30) as response:
                payload: dict[str, Any] = json.load(response)
                return payload
        except urllib.error.HTTPError as exc:
            if exc.code == 404:
                raise DataError(f"Yahoo has no data at {path}") from exc
            error = exc
        except (urllib.error.URLError, TimeoutError, json.JSONDecodeError) as exc:
            error = exc
        if attempt < attempts - 1:
            time.sleep(backoff * 2**attempt)
    raise DataError(f"download failed after {attempts} attempts: {error}") from error


def parse_chart(payload: dict[str, Any]) -> pd.DataFrame:
    """Turn a Yahoo chart payload into OHLC bars indexed by exchange-local timestamp."""
    try:
        result = payload["chart"]["result"][0]
        quote = result["indicators"]["quote"][0]
        zone = result["meta"]["exchangeTimezoneName"]
        index = pd.to_datetime(result["timestamp"], unit="s", utc=True).tz_convert(zone)
        frame = pd.DataFrame({c: quote[c] for c in COLUMNS}, index=index, dtype=float)
    except (KeyError, IndexError, TypeError) as exc:
        raise DataError("unexpected Yahoo response shape") from exc
    return frame.dropna()


def clean_daily(bars: pd.DataFrame) -> pd.DataFrame:
    """Drop bars that cannot be real: non-positive prices, or a high/low that excludes open/close.

    A tiny tolerance allows for Yahoo's float32 rounding.
    """
    tolerance = 1e-5
    body_high = bars[["open", "close"]].max(axis=1)
    body_low = bars[["open", "close"]].min(axis=1)
    valid = (
        (bars[COLUMNS] > 0).all(axis=1)
        & (bars["high"] >= body_high * (1 - tolerance))
        & (bars["low"] <= body_low * (1 + tolerance))
    )
    out = bars.loc[valid].copy()
    out["high"] = out[["open", "high", "close"]].max(axis=1)
    out["low"] = out[["open", "low", "close"]].min(axis=1)
    out = out[~out.index.duplicated(keep="last")].sort_index()
    if out.empty:
        raise DataError("no valid daily bars")
    return out


def fetch_daily(
    symbol: str, start: str = "2000-01-01", *, now: float | None = None
) -> pd.DataFrame:
    """Download completed daily bars. The bar of a session still in progress is dropped."""
    now = time.time() if now is None else now
    query = urllib.parse.urlencode(
        {
            "period1": int(pd.Timestamp(start, tz="UTC").timestamp()),
            "period2": int(now),
            "interval": "1d",
        }
    )
    payload = _get_json(f"/v8/finance/chart/{urllib.parse.quote(symbol)}?{query}")
    bars = parse_chart(payload)
    session = payload["chart"]["result"][0]["meta"].get("currentTradingPeriod", {}).get("regular")
    if session and not bars.empty:
        last_is_current = bars.index[-1].timestamp() >= session["start"]
        if last_is_current and now < session["end"]:
            bars = bars.iloc[:-1]
    bars.index = pd.DatetimeIndex(pd.DatetimeIndex(bars.index).date, name="date").as_unit("s")
    return clean_daily(bars)


def fetch_intraday(symbol: str, *, interval: str = "5m", days: int = 59) -> pd.DataFrame:
    """Download recent intraday bars. Yahoo keeps about 60 days of 5-minute history."""
    query = urllib.parse.urlencode({"range": f"{days}d", "interval": interval})
    return parse_chart(_get_json(f"/v8/finance/chart/{urllib.parse.quote(symbol)}?{query}"))


def load_daily(symbol: str, cache_dir: Path, *, refresh: bool = False) -> pd.DataFrame:
    """Read daily bars from the cache, downloading them when absent or when ``refresh`` is set."""
    path = cache_dir / f"{urllib.parse.quote(symbol, safe='')}.csv"
    if path.exists() and not refresh:
        bars = pd.read_csv(path, index_col="date", parse_dates=["date"])
        bars.index = pd.DatetimeIndex(bars.index).as_unit("s")
        return bars
    bars = fetch_daily(symbol)
    cache_dir.mkdir(parents=True, exist_ok=True)
    bars.to_csv(path)
    return bars
