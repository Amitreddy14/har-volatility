import numpy as np
import pandas as pd
import pytest

from harvol import evaluate as ev


def test_qlike_is_zero_for_a_perfect_forecast_and_punishes_under_forecasting():
    y = pd.Series([1.0, 2.0])
    loss = ev.qlike_distance(y, pd.DataFrame({"exact": y, "half": y / 2, "double": y * 2}))
    assert loss["exact"].abs().max() == pytest.approx(0)
    assert loss["half"].mean() > loss["double"].mean() > 0


def test_both_qlike_forms_give_the_same_loss_differences():
    rng = np.random.default_rng(0)
    y = pd.Series(rng.exponential(size=50))
    f = pd.DataFrame(rng.exponential(size=(50, 2)), columns=["a", "b"])
    one, two = ev.qlike(y, f), ev.qlike_distance(y, f)
    np.testing.assert_allclose(one["a"] - one["b"], two["a"] - two["b"])


def test_vol_rmse_is_in_annualized_points():
    y = pd.Series([0.01**2] * 3)
    rmse = ev.vol_rmse(y, pd.DataFrame({"f": [0.02**2] * 3}))
    assert rmse["f"] == pytest.approx(1 * 252**0.5)


def test_diebold_mariano_sign_and_size():
    rng = np.random.default_rng(2)
    base = pd.Series(rng.standard_normal(2000))
    better = ev.diebold_mariano(base - 0.2 + 0.5 * rng.standard_normal(2000), base)
    assert better.statistic > 5
    assert better.p_value < 1e-6
    assert ev.diebold_mariano(base, base).p_value == 1.0
    rejections = [
        ev.diebold_mariano(*(pd.Series(x) for x in rng.standard_normal((2, 400)))).p_value < 0.05
        for _ in range(400)
    ]
    assert 0.02 < np.mean(rejections) < 0.10


def test_confidence_set_drops_a_clearly_worse_model():
    rng = np.random.default_rng(1)
    common = rng.standard_normal(1000)
    losses = pd.DataFrame(
        {"a": common, "b": common + 0.1 * rng.standard_normal(1000), "bad": common + 1}
    )
    losses["bad"] += 0.1 * rng.standard_normal(1000)
    assert ev.confidence_set(losses) == ["a", "b"]
