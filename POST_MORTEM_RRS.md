# POST-MORTEM: The RRS Day-Trading Strategy

> **Status:** First version written 2026-12-10 by the bootstrap operator instance, because
> the file referenced by the operator mandate did not exist. It reconstructs the history
> from the repository's own documents and code. Future instances should append, not rewrite,
> as new evidence arrives.

## What the bot is

An autonomous day-trading system implementing the r/RealDayTrading "Real Relative Strength"
(RRS) methodology: scan a watchlist for stocks moving stronger/weaker than SPY (normalized
by ATR), filter through a stack of gates (SPY trend, 50/200 SMA, VWAP, multi-timeframe,
VIX regime, sector RS, intermarket, regime-adaptive thresholds), validate with an ML
ensemble, and execute long/short via a broker (paper, Schwab, or IBKR). An options module
sits on top. $25K paper account.

## The core problem (verified 2026-12-10)

**The strategy does not beat buying and holding an index fund — it isn't close.**

| Metric (identical window, Feb 2024 – Nov 2025) | Value |
|---|---|
| SPY buy-and-hold total return | **+42.7%** (independently fetched via yfinance) |
| Bot, best config ("RDT Filters"), per CLAUDE.md | **+6.9%** ($1,716 on $25K) |
| Bot, annualized | ~3.4% |
| SPY, annualized | ~21% |

The backtest window was one of the strongest bull markets on record. A long-biased
momentum strategy that captured only ~16% of the market's move — while taking on
single-stock risk, overnight gaps, and operational complexity — has a profoundly broken
risk/reward.

### It is actually worse than it looks

1. **All backtest numbers are GROSS.** There is no commission, slippage, or spread modeling
   anywhere in the backtest engines (`backtesting/engine.py`, `engine_enhanced.py`,
   `engine_intraday.py` — verified: zero cost terms). Net of honest costs, the ~279-trade
   RDT config returns less than $1,716.
2. **The edge is marginal-to-negative.** The project's own `ACTIONABLE_100X_STRATEGY.md`
   computes a **negative Kelly criterion (-0.02)** at 38% win rate / 1.29 profit factor,
   and states outright: "the current edge is marginal... Increasing position size actually
   increases risk of ruin without improving returns."
3. **98% of raw signals are filtered out** (per CLAUDE.md). The filter stack was tuned until
   a small number survived — a classic overfitting signature. The improvement from Baseline
   (+3.3%) to RDT Filters (+6.9%) is the kind of gain that in-sample filter selection
   produces and out-of-sample rarely keeps.

## How it got here (the narrative drift)

The repo documents a telling arc:

1. **Trading didn't hit the goal.** The owner wanted large returns ("100% annual" /
   "$25K→$50K"). The honest math capped the strategy at single digits.
2. **The response was not to abandon the approach but to add more** — more filters (SPY
   gate, SMA gate, VWAP, MTF, VIX, sector, intermarket, regime-adaptive), an 87-feature ML
   ensemble, an options module, Murphy intermarket analysis. Each addition made the system
   more complex without closing the gap to buy-and-hold.
3. **Then the goal shifted off trading entirely.** `ACTIONABLE_100X_STRATEGY.md`,
   `WEALTH_STRATEGY_100X.md`, and a "SaaS product overhaul" (landing/pricing/login pages,
   Stripe, subscription tiers) pivot toward **selling signals to other people** for
   $49–499/month. Selling a strategy you can't profit from yourself is the clearest possible
   signal that the trading edge isn't there.

## Fair counterpoints (steelman)

- The backtest window was all bull market. A short-capable strategy *might* outperform in a
  bear market where buy-and-hold loses. This is untested here (no 2022-style window in the
  backtest). It is the one honest avenue worth checking before full wind-down — but it must
  be checked **out-of-sample and net of costs**, and it must beat buy-and-hold over a *full
  cycle*, not just a cherry-picked downturn.
- The ML components are, by the repo's own notes, advisory-only (Exit Predictor 43%
  accuracy — "SKIP"; rule-based filters "provide all measurable improvement"). So ML is not
  secretly carrying the strategy; it isn't carrying anything.

## Current verdict

The RRS day-trading approach, as implemented, **does not beat SPY buy-and-hold** and shows a
**marginal-to-negative edge** before costs. The responsible recommendation is to stop adding
complexity, keep it strictly paper, and escalate to the human owner the decision of whether
to (a) run one rigorous, cost-inclusive, out-of-sample bear-market test as a final check, or
(b) wind down the active-trading ambition in favor of a low-cost index position.
