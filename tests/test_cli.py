import json
import re

import pandas as pd
import pytest

from harvol import cli
from harvol.data import DataError
from harvol.report import proxy_check


@pytest.fixture
def cache(bars, tmp_path):
    """A price cache, so nothing is downloaded."""
    bars.to_csv(tmp_path / "SIM.csv")
    return tmp_path


def test_forecast(cache, capsys):
    assert cli.main(["forecast", "SIM", "--data", str(cache)]) == 0
    assert re.search(r"SIM: \d+\.\d% annualized", capsys.readouterr().out)


def test_backtest(cache, capsys):
    args = ["backtest", "SIM", "--data", str(cache), "--window", "600", "--refit", "100"]
    assert cli.main(args) == 0
    out = capsys.readouterr().out
    assert "SIM: 300 days" in out
    assert "range_garch" in out


def test_site_embeds_the_same_results_it_publishes(cache, bars, tmp_path, monkeypatch):
    def offline(symbol):
        raise DataError("offline")

    monkeypatch.setattr(cli, "fetch_intraday", offline)
    asset = cli._evaluate("SIM", data=cache, refresh=False, window=600, refit=100, intraday=True)
    assert asset["proxy_check"] is None
    assert asset["as_of"] == f"{bars.index[-1]:%Y-%m-%d}"
    asset["symbol"] = "</script><b>"
    cli.write_site([asset], {"window": 600, "refit": 100}, tmp_path / "site")
    page = (tmp_path / "site" / "index.html").read_text(encoding="utf-8")
    embedded = re.search(r'<script id="data" type="application/json">(.*?)</script>', page, re.S)
    results = json.loads((tmp_path / "site" / "results.json").read_text(encoding="utf-8"))
    assert json.loads(embedded[1]) == results


def test_chart_places_each_forecast_on_the_day_it_is_about(cache, bars):
    from harvol.backtest import walk_forward
    from harvol.volatility import annualized_vol

    result = walk_forward(bars, window=600, refit=100)
    history = cli.summarize("SIM", bars, result)["history"]
    plotted = pd.Series(history["har"], index=pd.to_datetime(history["date"]))
    made = annualized_vol(result.range_target["har"])
    assert plotted.loc[bars.index[700]] == pytest.approx(made.loc[bars.index[699]], abs=1e-4)


def test_errors_are_reported_not_raised(cache, capsys):
    assert cli.main(["forecast", "SIM", "--data", str(cache), "--window", "30"]) == 1
    assert "error:" in capsys.readouterr().err


def test_proxy_check_compares_the_same_sessions():
    index = pd.date_range("2024-01-02 09:30", periods=78, freq="5min", tz="America/New_York")
    days = [index + pd.Timedelta(days=d) for d in range(3)]
    frames, rows = [], []
    for stamps, size in zip(days, (0.001, 0.002, 0.004), strict=True):
        close = [100 * (1 + size * (i % 2)) for i in range(78)]
        frames.append(pd.DataFrame({"open": close, "close": close}, index=stamps))
        rows.append({"open": 100.0, "high": 100 * (1 + size), "low": 100.0, "close": 100.0})
    daily = pd.DataFrame(rows, index=pd.date_range("2024-01-02", periods=3))
    check = proxy_check(daily, pd.concat(frames))
    assert check["sessions"] == 3
    assert check["log_correlation"] == pytest.approx(1)
