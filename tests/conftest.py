import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def bars() -> pd.DataFrame:
    """Simulated daily OHLC whose log variance is persistent, as in real markets."""
    rng = np.random.default_rng(7)
    n, steps = 900, 78
    log_var = np.empty(n)
    log_var[0] = -9.5
    for t in range(1, n):
        log_var[t] = -9.5 + 0.97 * (log_var[t - 1] + 9.5) + 0.2 * rng.standard_normal()
    moves = rng.standard_normal((n, steps)) * np.exp(log_var / 2)[:, None] / np.sqrt(steps)
    path = np.hstack([np.zeros((n, 1)), moves.cumsum(axis=1)])
    start = 4.6 + np.concatenate([[0.0], path[:-1, -1].cumsum()])
    price = np.exp(start[:, None] + path)
    return pd.DataFrame(
        {
            "open": price[:, 0],
            "high": price.max(axis=1),
            "low": price.min(axis=1),
            "close": price[:, -1],
        },
        index=pd.bdate_range("2015-01-01", periods=n, name="date"),
    )
