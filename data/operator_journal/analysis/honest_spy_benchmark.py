#!/usr/bin/env python3
"""
Honest backtest vs SPY buy-and-hold, with explicit trading costs.

Adds the two things the repo's own walk-forward tooling lacks:
  1. A SPY buy-and-hold benchmark over the IDENTICAL date span.
  2. An explicit trading-cost model (commission + slippage) with sensitivity tiers.

Reuses the project's real engines (EnhancedBacktestEngine = Baseline A,
RDTFilteredEngine = Config C) so the strategy numbers are the system's own,
not a reimplementation.
"""
import sys, json, time
from pathlib import Path
from datetime import date, timedelta

PROJECT_ROOT = Path("/home/user/rdt-trading-system")
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from loguru import logger
logger.remove(); logger.add(sys.stderr, level="ERROR")

from backtesting.engine_enhanced import EnhancedBacktestEngine
from backtesting.data_loader import DataLoader
from risk.models import RiskLimits

# Import the filtered engines + config straight from the walk-forward script
import importlib.util
spec = importlib.util.spec_from_file_location("wf2", str(PROJECT_ROOT / "scripts" / "run_walkforward_v2.py"))
wf2 = importlib.util.module_from_spec(spec)
# Prevent main() auto-run
sys.argv = ["wf2"]
spec.loader.exec_module(wf2)

WATCHLIST = wf2.WATCHLIST
SECTOR_ETFS = wf2.SECTOR_ETFS
BASE_ENGINE_CONFIG = wf2.BASE_ENGINE_CONFIG
INITIAL_CAPITAL = 25000.0

# ---------------------------------------------------------------------------
# Load data
# ---------------------------------------------------------------------------
loader = DataLoader(cache_dir=str(PROJECT_ROOT / "data" / "backtest_cache"))
end_date = date.today()
start_date = end_date - timedelta(days=730 + 250)

print(f"Loading data {start_date} -> {end_date} ...", flush=True)
spy_data = loader.load_spy_data(start_date, end_date, use_cache=True)
print(f"  SPY: {len(spy_data)} days", flush=True)

vix_data = None
try:
    vix_data = loader._load_symbol("^VIX", start_date, end_date, use_cache=True)
except Exception:
    pass

sector_etf_data = {}
for etf in SECTOR_ETFS:
    try:
        df = loader._load_symbol(etf, start_date, end_date, use_cache=True)
        if df is not None and len(df) > 20:
            sector_etf_data[etf] = df
    except Exception:
        pass
    time.sleep(0.15)
print(f"  Sector ETFs: {len(sector_etf_data)}/{len(SECTOR_ETFS)}", flush=True)

stock_data = {}
for i, sym in enumerate(WATCHLIST):
    try:
        df = loader._load_symbol(sym, start_date, end_date, use_cache=True)
        if df is not None and len(df) > 20:
            stock_data[sym] = df
    except Exception:
        pass
    if i % 5 == 4:
        time.sleep(0.3)
print(f"  Stocks: {len(stock_data)}/{len(WATCHLIST)}", flush=True)

all_dates = sorted(spy_data.index.date)
# Backtest span: skip 250-day warmup (for 200 SMA), run to latest
bt_start = all_dates[min(250, len(all_dates) - 1)]
bt_end = all_dates[-1]
print(f"\nBacktest span: {bt_start} -> {bt_end} ({ (bt_end-bt_start).days } calendar days)\n", flush=True)

# ---------------------------------------------------------------------------
# Run strategy engines (full span, single compounding run)
# ---------------------------------------------------------------------------
def run_baseline():
    eng = EnhancedBacktestEngine(**wf2.make_engine_kwargs(BASE_ENGINE_CONFIG))
    return eng.run(stock_data, spy_data, start_date=bt_start, end_date=bt_end)

def run_rdt():
    kw = wf2.make_engine_kwargs(BASE_ENGINE_CONFIG)
    kw["vix_data"] = vix_data
    kw["sector_etf_data"] = sector_etf_data
    eng = wf2.RDTFilteredEngine(**kw)
    r = eng.run(stock_data, spy_data, start_date=bt_start, end_date=bt_end)
    return r, eng

print("Running A) Baseline ...", flush=True)
t = time.time(); base = run_baseline(); print(f"  done {time.time()-t:.1f}s", flush=True)
print("Running C) RDT Filters ...", flush=True)
t = time.time(); rdt, rdt_eng = run_rdt(); print(f"  done {time.time()-t:.1f}s", flush=True)

# ---------------------------------------------------------------------------
# Cost model
# ---------------------------------------------------------------------------
COST_TIERS = {
    "zero (repo assumption)": dict(comm_per_sh=0.0,   slip_bps=0.0),
    "low":                    dict(comm_per_sh=0.0035, slip_bps=3.0),
    "realistic (IBKR+spread)":dict(comm_per_sh=0.005,  slip_bps=5.0),
    "stress (momentum gaps)": dict(comm_per_sh=0.005,  slip_bps=10.0),
}

def net_after_costs(trades, comm_per_sh, slip_bps):
    """First-order net P&L: subtract commission (both sides) + slippage on
    entry+exit notional. Approximation: ignores compounding feedback of lower
    capital on subsequent sizing (labeled as such)."""
    total_gross = 0.0
    total_cost = 0.0
    for t in trades:
        sh = t.shares
        exit_px = t.exit_price if t.exit_price else t.entry_price
        entry_notional = t.entry_price * sh
        exit_notional = exit_px * sh
        comm = max(1.0, sh * comm_per_sh) * 2  # entry + exit orders, $1 min each
        slip = (entry_notional + exit_notional) * (slip_bps / 10000.0)
        total_gross += t.pnl
        total_cost += comm + slip
    return total_gross, total_cost

def summarize(result, label):
    trades = result.trades
    out = {
        "label": label,
        "total_trades": result.total_trades,
        "win_rate_pct": round(result.win_rate * 100, 1),
        "profit_factor": round(result.profit_factor, 3),
        "gross_return_$": round(result.total_return, 2),
        "gross_return_pct": round(result.total_return_pct, 2),
        "max_drawdown_$": round(result.max_drawdown, 2),
        "sharpe": round(result.sharpe_ratio, 3),
        "cost_tiers": {},
    }
    for tier, p in COST_TIERS.items():
        gross, cost = net_after_costs(trades, **p)
        net = gross - cost
        out["cost_tiers"][tier] = {
            "total_cost_$": round(cost, 2),
            "net_return_$": round(net, 2),
            "net_return_pct": round(net / INITIAL_CAPITAL * 100, 2),
            "cost_per_trade_$": round(cost / max(1, result.total_trades), 2),
        }
    return out

# ---------------------------------------------------------------------------
# SPY buy-and-hold over identical span
# ---------------------------------------------------------------------------
close_col = 'Close' if 'Close' in spy_data.columns else 'close'
spy_span = spy_data[(spy_data.index.date >= bt_start) & (spy_data.index.date <= bt_end)]
spy_start_px = float(spy_span[close_col].iloc[0])
spy_end_px = float(spy_span[close_col].iloc[-1])
spy_bh_pct = (spy_end_px / spy_start_px - 1) * 100
spy_bh_dollar = INITIAL_CAPITAL * spy_bh_pct / 100
# annualized
years = (bt_end - bt_start).days / 365.25
spy_cagr = ((spy_end_px / spy_start_px) ** (1 / years) - 1) * 100

results = {
    "span": {"start": str(bt_start), "end": str(bt_end), "years": round(years, 2)},
    "spy_buy_hold": {
        "start_px": round(spy_start_px, 2), "end_px": round(spy_end_px, 2),
        "total_return_pct": round(spy_bh_pct, 2),
        "total_return_$_on_25k": round(spy_bh_dollar, 2),
        "cagr_pct": round(spy_cagr, 2),
    },
    "baseline_A": summarize(base, "A) Baseline (no filters)"),
    "rdt_C": summarize(rdt, "C) RDT Filters"),
}

print("\n" + "=" * 78)
print("HONEST COMPARISON: RDT STRATEGY vs SPY BUY-AND-HOLD")
print("=" * 78)
print(f"Span: {bt_start} -> {bt_end}  ({years:.2f} years)\n")
print(f"SPY buy & hold: {spy_bh_pct:+.2f}% total  (${spy_bh_dollar:+,.0f} on $25k)  |  CAGR {spy_cagr:+.2f}%/yr")
print(f"  SPY {spy_start_px:.2f} -> {spy_end_px:.2f}\n")

for key in ("baseline_A", "rdt_C"):
    s = results[key]
    print("-" * 78)
    print(f"{s['label']}:  {s['total_trades']} trades, WR {s['win_rate_pct']}%, PF {s['profit_factor']}")
    print(f"  GROSS: {s['gross_return_pct']:+.2f}%  (${s['gross_return_$']:+,.0f})   maxDD ${s['max_drawdown_$']:,.0f}  Sharpe {s['sharpe']}")
    for tier, c in s["cost_tiers"].items():
        beats = "BEATS SPY" if c["net_return_pct"] > spy_bh_pct else "loses to SPY"
        print(f"  net @ {tier:<26}: {c['net_return_pct']:+6.2f}%  (${c['net_return_$']:+,.0f})  cost ${c['total_cost_$']:,.0f}  [{beats}]")
    print()

outpath = str(Path(__file__).resolve().parent / "benchmark_results_latest.json")
with open(outpath, "w") as f:
    json.dump(results, f, indent=2)
print(f"JSON -> {outpath}")
