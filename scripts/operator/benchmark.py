#!/usr/bin/env python3
"""
Honest buy-and-hold benchmark tool for the RDT operator.

Purpose
-------
A stateless operator cannot "make the bot profitable" without a truthful
yardstick. The only honest yardstick for a $25K discretionary-equity account is:
*Did the strategy beat simply holding SPY over the same window, net of costs?*

This tool fetches total-return (adjusted-close) buy-and-hold performance for one
or more symbols over a date window, using only the Python standard library
(urllib + json) so it has no dependency on yfinance / pandas and runs anywhere.

It caches every result to data/operator_journal/benchmark_cache.json so that a
future stateless run which hits a rate-limited network still has the last known
honest number instead of nothing.

Usage
-----
    python scripts/operator/benchmark.py                 # SPY, default window
    python scripts/operator/benchmark.py SPY QQQ         # multiple symbols
    python scripts/operator/benchmark.py SPY 2024-02-01 2025-11-30

Notes
-----
- Uses Yahoo Finance's public chart endpoint. It is rate-limited (HTTP 429);
  the tool retries with backoff and falls back to cache on failure.
- "total_return" uses adjusted close (dividends reinvested), the correct
  comparison for a buy-and-hold alternative.
- This tool makes NO trades and reads NO credentials. Safe to run anytime.
"""

import json
import sys
import time
import urllib.request
import datetime as dt
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
CACHE_PATH = PROJECT_ROOT / "data" / "operator_journal" / "benchmark_cache.json"

DEFAULT_START = "2024-02-01"   # matches the walk-forward V2 backtest window
DEFAULT_END = "2025-11-30"     # so bot backtest and benchmark are comparable


def _ts(date_str: str) -> int:
    return int(dt.datetime.strptime(date_str, "%Y-%m-%d").timestamp())


def fetch_total_return(symbol: str, start: str, end: str, retries: int = 4) -> dict:
    """Return {symbol, start, end, first, last, total_return_pct, annualized_pct,
    trading_days, source} using adjusted close. Raises on total failure."""
    url = (
        f"https://query1.finance.yahoo.com/v8/finance/chart/{symbol}"
        f"?period1={_ts(start)}&period2={_ts(end)}&interval=1d"
    )
    last_err = None
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            data = json.load(urllib.request.urlopen(req, timeout=20))
            res = data["chart"]["result"][0]
            adj = res["indicators"]["adjclose"][0]["adjclose"]
            closes = [c for c in adj if c is not None]
            ts = res["timestamp"]
            first, last = closes[0], closes[-1]
            d0 = dt.date.fromtimestamp(ts[0])
            d1 = dt.date.fromtimestamp(ts[-1])
            years = max((d1 - d0).days / 365.25, 1e-9)
            total = last / first - 1.0
            annualized = (1.0 + total) ** (1.0 / years) - 1.0
            return {
                "symbol": symbol,
                "start": str(d0),
                "end": str(d1),
                "first": round(first, 2),
                "last": round(last, 2),
                "total_return_pct": round(total * 100, 2),
                "annualized_pct": round(annualized * 100, 2),
                "trading_days": len(closes),
                "source": "yahoo_adjclose",
                "fetched_at": dt.datetime.utcnow().isoformat() + "Z",
            }
        except Exception as e:  # noqa: BLE001 - want any failure to trigger retry
            last_err = e
            time.sleep(6 * (attempt + 1))
    raise RuntimeError(f"fetch failed for {symbol}: {last_err}")


def load_cache() -> dict:
    try:
        return json.loads(CACHE_PATH.read_text())
    except Exception:
        return {}


def save_cache(cache: dict) -> None:
    CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
    CACHE_PATH.write_text(json.dumps(cache, indent=2, sort_keys=True))


def main(argv):
    args = [a for a in argv[1:]]
    # Parse: trailing two args that look like dates are the window.
    start, end = DEFAULT_START, DEFAULT_END
    if len(args) >= 2 and args[-1][:4].isdigit() and args[-2][:4].isdigit():
        start, end = args[-2], args[-1]
        args = args[:-2]
    symbols = args or ["SPY"]

    cache = load_cache()
    for sym in symbols:
        key = f"{sym}_{start}_{end}"
        try:
            result = fetch_total_return(sym, start, end)
            cache[key] = result
            flag = "LIVE"
        except Exception as e:
            result = cache.get(key)
            flag = "CACHED" if result else "FAILED"
            if not result:
                print(f"{sym}: FAILED ({e}) and no cached value", file=sys.stderr)
                continue
        print(
            f"[{flag}] {result['symbol']} {result['start']}..{result['end']}  "
            f"buy&hold total={result['total_return_pct']:+.1f}%  "
            f"annualized={result['annualized_pct']:+.1f}%  "
            f"({result['trading_days']} trading days)"
        )
    save_cache(cache)
    print(f"\ncache: {CACHE_PATH}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
