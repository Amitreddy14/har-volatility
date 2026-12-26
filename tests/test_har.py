import numpy as np
import pandas as pd
import pytest

from harvol.har import MONTH, HARModel, har_features


def simulate(beta, n=20000, sigma=0.3, seed=1):
    rng = np.random.default_rng(seed)
    x = np.full(n, beta[0] / (1 - sum(beta[1:])))
    for t in range(MONTH, n):
        x[t] = (
            beta[0]
            + beta[1] * x[t - 1]
            + beta[2] * x[t - 5 : t].mean()
            + beta[3] * x[t - 22 : t].mean()
            + sigma * rng.standard_normal()
        )
    return pd.Series(np.exp(x))


def test_features_are_trailing_averages():
    x = pd.Series(np.arange(30.0))
    row = har_features(x).loc[25]
    assert row.tolist() == [25.0, 23.0, np.arange(4, 26).mean()]


def test_fit_recovers_known_coefficients():
    beta = [-0.5, 0.35, 0.35, 0.25]
    model = HARModel.fit(simulate(beta))
    assert np.abs((model.coefficients - beta) / model.standard_errors).max() < 3.5
    assert model.residual_variance == pytest.approx(0.09, rel=0.03)


def test_log_forecast_is_unbiased_for_the_mean():
    variance = simulate([-0.5, 0.35, 0.35, 0.25], sigma=0.6)
    model = HARModel.fit(variance)
    forecast = model.predict(variance)
    ratio = (variance.shift(-1) / forecast).mean()
    assert ratio == pytest.approx(1, abs=0.03)
    assert ratio * np.exp(model.residual_variance / 2) > 1.15  # what skipping it would cost


def test_forecasts_do_not_depend_on_the_future():
    variance = simulate([-0.5, 0.35, 0.35, 0.25], n=500)
    model = HARModel.fit(variance.iloc[:300])
    altered = variance.copy()
    altered.iloc[401:] *= 50
    before, after = model.predict(variance), model.predict(altered)
    pd.testing.assert_series_equal(before.loc[:400], after.loc[:400])
    assert not np.allclose(before.loc[401:], after.loc[401:])


def test_raw_model_never_forecasts_outside_training_range():
    variance = simulate([-0.5, 0.35, 0.35, 0.25], n=600, sigma=0.8)
    model = HARModel.fit(variance.iloc[:300], log=False)
    assert model.predict(variance * 100).max() <= variance.iloc[:300].max()


def test_fit_rejects_unusable_input():
    with pytest.raises(ValueError, match="positive"):
        HARModel.fit(pd.Series([0.0] * 200))
    with pytest.raises(ValueError, match="need more than"):
        HARModel.fit(pd.Series(np.ones(50)))
