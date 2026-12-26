import io
import json
import urllib.error

import pandas as pd
import pytest

from harvol import data


def payload(days=3, session_end=None):
    stamps = [1704205800 + 86400 * i for i in range(days)]  # 2024-01-02 09:30 New York
    meta = {"exchangeTimezoneName": "America/New_York"}
    if session_end:
        meta["currentTradingPeriod"] = {"regular": {"start": stamps[-1], "end": session_end}}
    quote = {
        "open": [100.0] * days,
        "high": [102.0] * days,
        "low": [99.0] * days,
        "close": [101.0] * days,
    }
    return {
        "chart": {"result": [{"meta": meta, "timestamp": stamps, "indicators": {"quote": [quote]}}]}
    }


def test_fetch_daily_drops_only_an_unfinished_session(monkeypatch):
    end = 1704205800 + 86400 * 2 + 23400
    monkeypatch.setattr(data, "_get_json", lambda path: payload(session_end=end))
    assert len(data.fetch_daily("SPY", now=end - 60)) == 2
    done = data.fetch_daily("SPY", now=end + 60)
    assert list(done.index) == list(pd.date_range("2024-01-02", periods=3))


def test_clean_daily_removes_impossible_bars():
    good = {"open": 100.0, "high": 102.0, "low": 99.0, "close": 101.0}
    rows = [good, good | {"high": 100.5}, good | {"low": -1.0}]
    bars = pd.DataFrame(rows, index=pd.date_range("2024-01-01", periods=3))
    assert len(data.clean_daily(bars)) == 1
    with pytest.raises(data.DataError):
        data.clean_daily(bars.iloc[1:])


def test_bad_payload_is_a_data_error():
    with pytest.raises(data.DataError):
        data.parse_chart({"chart": {"result": None}})


def test_download_retries_then_succeeds(monkeypatch):
    calls = []

    def urlopen(request, timeout):
        calls.append(request.host)
        if len(calls) == 1:
            raise urllib.error.HTTPError(request.full_url, 429, "slow down", None, None)
        return io.BytesIO(json.dumps({"ok": 1}).encode())

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    assert data._get_json("/x", backoff=0) == {"ok": 1}
    assert calls == list(data.HOSTS)


def test_download_gives_up_with_a_data_error(monkeypatch):
    def urlopen(request, timeout):
        raise urllib.error.URLError("down")

    monkeypatch.setattr(data.urllib.request, "urlopen", urlopen)
    with pytest.raises(data.DataError, match="after 2 attempts"):
        data._get_json("/x", attempts=2, backoff=0)


def test_load_daily_uses_the_cache(monkeypatch, tmp_path):
    monkeypatch.setattr(data, "_get_json", lambda path: payload())
    first = data.load_daily("^GSPC", tmp_path)
    monkeypatch.setattr(data, "_get_json", lambda path: pytest.fail("should not download"))
    pd.testing.assert_frame_equal(data.load_daily("^GSPC", tmp_path), first, check_freq=False)
