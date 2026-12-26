import numpy as np
import pandas as pd
import pytest

from harvol import backtest as bt
from harvol.garch import FitError, GARCHModel


@pytest.fixture
def result(bars):
    return bt.walk_forward(bars, window=500, refit=50)


def test_forecasts_are_complete_and_positive(bars, result):
    for frame in (result.range_target, result.return_target):
        assert list(frame.columns) == list(bt.MODELS)
        assert frame.index.equals(bars.index[499:])
        assert (frame > 0).all().all()
    assert result.failed_fits == {"garch": 0, "gjr_garch": 0, "range_garch": 0}


def test_outcome_is_the_next_day(bars, result):
    data = bt.prepare(bars)
    assert result.outcomes["range"].iloc[0] == data["range"].iloc[500]
    assert result.outcomes["return"].iloc[0] == data["return"].iloc[500] ** 2
    assert result.outcomes.iloc[-1].isna().all()
    assert result.outcomes.iloc[:-1].notna().all().all()


def test_no_model_sees_the_future(bars, result):
    """Rewrite every bar after a cut-off; forecasts made up to the cut-off must not move."""
    cut = 640
    altered = bars.copy()
    rng = np.random.default_rng(3)
    stretch = np.exp(rng.uniform(0.02, 0.1, len(bars) - cut - 1))
    altered.iloc[cut + 1 :, altered.columns.get_loc("high")] *= stretch
    altered.iloc[cut + 1 :, altered.columns.get_loc("close")] /= stretch
    altered["low"] = altered.min(axis=1)
    again = bt.walk_forward(altered, window=500, refit=50)
    date = bars.index[cut]
    for before, after in (
        (result.range_target, again.range_target),
        (result.return_target, again.return_target),
    ):
        pd.testing.assert_frame_equal(before.loc[:date], after.loc[:date])
        assert not np.allclose(before.loc[date:].iloc[1:], after.loc[date:].iloc[1:])


def test_har_beats_naive_forecast_on_persistent_volatility(result):
    outcome = result.outcomes["range"].iloc[:-1]
    error = np.log(result.range_target.iloc[:-1]).sub(np.log(outcome), axis=0) ** 2
    assert error["har"].mean() < error["last_day"].mean()


def test_a_failed_fit_reuses_the_previous_parameters(bars, monkeypatch):
    real, calls = GARCHModel.fit, []

    def flaky(returns, **kwargs):
        calls.append(kwargs)
        if len(calls) > 3:
            raise FitError("no convergence")
        return real(returns, **kwargs)

    monkeypatch.setattr(GARCHModel, "fit", flaky)
    result = bt.walk_forward(bars.iloc[:600], window=500, refit=50)
    assert result.failed_fits == {"garch": 2, "gjr_garch": 2, "range_garch": 2}
    assert result.range_target.notna().all().all()


@pytest.mark.parametrize("kwargs", [{"window": 900}, {"window": 50}, {"refit": 0, "window": 500}])
def test_bad_settings_are_rejected(bars, kwargs):
    with pytest.raises(ValueError, match=r"window|refit|usable"):
        bt.walk_forward(bars, **kwargs)


def test_zero_range_days_are_dropped(bars):
    bars.iloc[10] = 100.0
    assert len(bt.prepare(bars)) == len(bars) - 1
