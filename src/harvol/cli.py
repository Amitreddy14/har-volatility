"""Command line: ``harvol forecast``, ``harvol backtest`` and ``harvol build``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np

from harvol.backtest import prepare, walk_forward
from harvol.data import DataError, fetch_intraday, load_daily
from harvol.har import TERMS, HARModel
from harvol.report import proxy_check, summarize, write_site

SYMBOLS = ("SPY", "QQQ", "IWM", "EEM", "TLT", "GLD")


def _evaluate(
    symbol: str, *, data: Path, refresh: bool, window: int, refit: int, intraday: bool
) -> dict[str, Any]:
    bars = load_daily(symbol, data, refresh=refresh)
    summary = summarize(symbol, bars, walk_forward(bars, window=window, refit=refit))
    summary["proxy_check"] = None
    if intraday:
        try:
            summary["proxy_check"] = proxy_check(bars, fetch_intraday(symbol))
        except DataError as exc:  # a diagnostic only, so the forecasts still go out
            print(f"warning: no 5-minute check for {symbol}: {exc}", file=sys.stderr)
    return summary


def _run(args: argparse.Namespace, *, intraday: bool) -> list[dict[str, Any]]:
    job = partial(
        _evaluate,
        data=args.data,
        refresh=args.refresh,
        window=args.window,
        refit=args.refit,
        intraday=intraday,
    )
    with ProcessPoolExecutor() as pool:
        return list(pool.map(job, args.symbols))


def _forecast(args: argparse.Namespace) -> None:
    for symbol in args.symbols:
        variance = prepare(load_daily(symbol, args.data, refresh=args.refresh))["range"]
        variance = variance.iloc[-args.window :]
        model = HARModel.fit(variance)
        vol = np.sqrt(model.predict(variance).iloc[-1] * 252)
        weights = "  ".join(
            f"{name} {b:.2f} (se {se:.2f})"
            for name, b, se in zip(
                TERMS[1:], model.coefficients[1:], model.standard_errors[1:], strict=True
            )
        )
        print(f"{symbol}: {vol:.1%} annualized for the session after {variance.index[-1]:%Y-%m-%d}")
        print(f"  weights: {weights}")


def _backtest(args: argparse.Namespace) -> None:
    for asset in _run(args, intraday=False):
        print(f"\n{asset['symbol']}: {asset['test_days']} days from {asset['test_start']}")
        print(f"  {'model':<12}{'QLIKE':>8}{'vol RMSE':>10}{'HAR better by (t)':>19}{'p':>9}")
        for name, score in sorted(asset["scores"].items(), key=lambda kv: kv[1]["qlike"]):
            test = score.get("har_vs_model")
            tail = f"{test['statistic']:>19.2f}{test['p_value']:>9.4f}" if test else ""
            print(f"  {name:<12}{score['qlike']:>8.3f}{score['vol_rmse']:>10.2f}{tail}")


def _build(args: argparse.Namespace) -> None:
    write_site(_run(args, intraday=True), {"window": args.window, "refit": args.refit}, args.out)
    print(f"wrote {args.out / 'index.html'}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="harvol", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for name, run, text in (
        ("forecast", _forecast, "print the HAR forecast for the next session"),
        ("backtest", _backtest, "score every model out of sample"),
        ("build", _build, "write the dashboard and results.json"),
    ):
        command = commands.add_parser(name, help=text)
        command.set_defaults(run=run)
        command.add_argument("symbols", nargs="*", default=list(SYMBOLS), metavar="SYMBOL")
        command.add_argument("--data", type=Path, default=Path("data"), help="price cache folder")
        command.add_argument("--refresh", action="store_true", help="download prices again")
        command.add_argument("--window", type=int, default=1000, help="training days")
        if name != "forecast":
            command.add_argument("--refit", type=int, default=5, help="days between refits")
        if name == "build":
            command.add_argument("--out", type=Path, default=Path("site"))
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (DataError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
