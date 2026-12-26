import numpy as np
import pandas as pd
import pytest
from arch import arch_model

from harvol.garch import GARCHModel


@pytest.mark.parametrize("asymmetric", [False, True])
def test_recursion_matches_the_arch_package(asymmetric):
    rng = np.random.default_rng(5)
    e = np.empty(3000)
    variance = 1.0
    for t in range(3000):
        e[t] = np.sqrt(variance) * rng.standard_normal()
        variance = 0.05 + (0.05 + 0.08 * (e[t] < 0)) * e[t] ** 2 + 0.86 * variance
    returns = pd.Series(e / 100)
    model = GARCHModel.fit(returns, asymmetric=asymmetric)
    assert model.beta == pytest.approx(0.86, abs=0.05)

    result = arch_model(e, mean="constant", p=1, o=int(asymmetric), q=1, rescale=False).fit(
        disp="off"
    )
    reference = result.forecast(horizon=1).variance.iloc[-1, 0]
    ours = model.predict(returns) * 100**2
    assert ours.iloc[-1] == pytest.approx(reference, rel=1e-4)
    in_sample = result.conditional_volatility[1:] ** 2
    np.testing.assert_allclose(ours.iloc[:-1], in_sample, rtol=1e-3)
