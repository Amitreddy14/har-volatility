# har-volatility

[![CI](https://github.com/Amitreddy14/har-volatility/actions/workflows/ci.yml/badge.svg)](https://github.com/Amitreddy14/har-volatility/actions/workflows/ci.yml)
[**Live dashboard**](https://amitreddy14.github.io/har-volatility/)

Forecasts tomorrow's volatility from three averages of past volatility: the last day, the last week
and the last month. This is Corsi's (2009) HAR model, a plain linear regression, tested out of sample
against GARCH on more than 20 years of data.

## Result

HAR beats GARCH(1,1) on all six ETFs, by 4% to 13% in average QLIKE loss. **Most of that lead comes
from better data, not from a better model.** GARCH sees one return per day, while HAR sees the day's
high and low. Give GARCH the same high and low ("range GARCH") and the two are statistically tied.

How much lower HAR's average loss is, with the Diebold-Mariano p-value (forecasts to 24 Dec 2026):

| Asset | Test days | vs GARCH(1,1) | vs GJR-GARCH | vs range GARCH |
|---|---:|---:|---:|---:|
| SPY | 5,786 | 11.5% (p < 0.001) | 7.9% (p < 0.001) | −0.7% (p = 0.43) |
| QQQ | 5,786 | 8.1% (p < 0.001) | 4.4% (p = 0.13) | −1.8% (p = 0.27) |
| IWM | 5,685 | 12.3% (p < 0.001) | 8.1% (p < 0.001) | −1.4% (p = 0.07) |
| EEM | 4,963 | 12.5% (p < 0.001) | 11.5% (p < 0.001) | 0.9% (p = 0.47) |
| TLT | 5,142 | 9.6% (p < 0.001) | 9.7% (p < 0.001) | 1.1% (p = 0.50) |
| GLD | 4,560 | 4.4% (p = 0.001) | 6.3% (p < 0.001) | 0.5% (p = 0.61) |

A stricter joint test, the 90% model confidence set, is less decisive. It excludes GARCH(1,1) for SPY,
IWM and EEM, but not for QQQ, TLT and GLD.

## The model

```
log v[t+1] = b0 + b_d · log v[t] + b_w · mean(log v, 5 days) + b_m · mean(log v, 22 days) + error
```

The three terms stand for traders who react at daily, weekly and monthly horizons.

- **Volatility measure.** Free intraday history is short, so daily variance is the Parkinson range
  estimator, `ln(H/L)² / (4 ln 2)`. Over the latest 56 or 57 sessions its log correlates 0.73 to 0.85 with
  realized variance from 5-minute returns.
- **Logs.** A few crisis days would otherwise dominate least squares. The raw-variance version is
  scored too, as `har_raw`, and does worse on every asset. Turning a log forecast back into a variance needs
  the lognormal correction `exp(forecast + s²/2)`; without it, forecasts are biased low.

## How the test stays fair

- **No look-ahead.** Every forecast uses data up to the previous close. A test rewrites all later prices
  and checks that no earlier forecast moves.
- **Same terms for every model.** All use a rolling 1,000-day window, refitted every 5 days.
- **Same quantity.** Ranges cover the open-to-close session, so GARCH is fitted on open-to-close
  returns. Forecasts are rescaled by the training-window ratio of the two measures' averages.
- **Two outcomes.** Scoring against squared returns, GARCH's home ground, also favours HAR over
  GARCH(1,1) on all six assets. Those statistics are in `results.json`.
- **QLIKE loss.** It ranks forecasts correctly even when the outcome is a noisy proxy (Patton, 2011).

## Run it

Needs [uv](https://docs.astral.sh/uv/getting-started/installation/).

```
uv sync
uv run harvol forecast SPY QQQ      # next-session forecast
uv run harvol backtest SPY          # out-of-sample scores, one to two minutes
uv run harvol build --out site      # dashboard and results.json for all six
uv run pytest
```

Prices are cached in `data/`; add `--refresh` to download them again. `forecast` refits on the latest
data, while the dashboard follows the 5-day refit schedule, so the two can differ slightly.

| Module | Job |
|---|---|
| `data.py` | Download, validate and cache prices |
| `volatility.py` | Parkinson, Garman-Klass and 5-minute realized variance |
| `har.py` | The HAR regression, with Newey-West standard errors |
| `garch.py` | GARCH, GJR-GARCH and the range GARCH variant |
| `backtest.py` | Walk-forward forecasts |
| `evaluate.py` | QLIKE, Diebold-Mariano, model confidence set |
| `report.py`, `dashboard.html`, `cli.py` | Published results and commands |

## Deployment

GitHub Actions runs linting, type checks and tests on every push. After each US trading day a second
workflow downloads prices, reruns the whole backtest and publishes the dashboard to GitHub Pages. If a
download fails, the previous page stays online. GitHub pauses scheduled workflows in a public repo after
60 days without activity; re-enable it from the Actions tab.

## Limits

- The forecast covers the trading session, not the overnight gap.
- Yahoo Finance is free but unofficial, and can change or rate-limit without notice.
- The assets are six liquid US-listed ETFs. Results may differ for single stocks.

Educational project, not investment advice.

## References

- Corsi (2009), *A Simple Approximate Long-Memory Model of Realized Volatility*
- Parkinson (1980), *The Extreme Value Method for Estimating the Variance of the Rate of Return*
- Patton (2011), *Volatility Forecast Comparison Using Imperfect Volatility Proxies*
- Hansen, Lunde and Nason (2011), *The Model Confidence Set*
