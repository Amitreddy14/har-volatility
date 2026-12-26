import numpy as np
import pandas as pd
import pytest

from harvol import volatility as v


def test_parkinson_matches_hand_calculation():
    bars = pd.DataFrame({"open": [100.0], "high": [102.0], "low": [99.0], "close": [101.0]})
    assert v.parkinson(bars).iloc[0] == pytest.approx(np.log(102 / 99) ** 2 / 2.772588722)


def test_range_estimators_recover_known_variance():
    rng = np.random.default_rng(0)
    path = np.hstack(
        [np.zeros((4000, 1)), (rng.standard_normal((4000, 2000)) * 0.01 / 2000**0.5).cumsum(1)]
    )
    bars = pd.DataFrame(
        {
            "open": 1.0,
            "high": np.exp(path.max(1)),
            "low": np.exp(path.min(1)),
            "close": np.exp(path[:, -1]),
        }
    )
    for estimator in (v.parkinson, v.garman_klass):
        # Sampling at 2,000 steps misses the true extremes, so both sit slightly below 1e-4.
        assert estimator(bars).mean() == pytest.approx(1e-4, rel=0.08)
    # The reason to prefer the range over a squared return: far less noise.
    assert v.parkinson(bars).var() < (v.session_return(bars) ** 2).var() / 3


def test_realized_variance_sums_within_a_session_and_ignores_the_overnight_gap():
    index = pd.DatetimeIndex(
        ["2024-01-02 09:30", "2024-01-02 09:35", "2024-01-03 09:30", "2024-01-03 09:35"],
        tz="America/New_York",
    )
    bars = pd.DataFrame({"open": [100, 101, 200, 202], "close": [101, 102, 202, 200]}, index=index)
    rv = v.realized_variance(bars.astype(float), min_bars=2)
    expected = np.log(1.01) ** 2 + np.log(102 / 101) ** 2
    assert rv.iloc[0] == pytest.approx(expected)
    assert rv.iloc[1] == pytest.approx(2 * np.log(1.01) ** 2)


def test_realized_variance_drops_short_sessions():
    index = pd.date_range("2024-01-02 09:30", periods=3, freq="5min", tz="America/New_York")
    bars = pd.DataFrame({"open": 1.0, "close": 1.0}, index=index)
    assert v.realized_variance(bars).empty


def test_positive_and_annualized():
    s = pd.Series([0.0, 1e-4])
    assert len(v.positive(s)) == 1
    assert v.annualized_vol(s).iloc[1] == pytest.approx(0.01 * 252**0.5)
