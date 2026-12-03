# POST-MORTEM: The RRS Strategy — Why This Bot Is Where It Is

> **Provenance:** The operator protocol references this file as pre-existing
> history. It did **not** exist in the repo on 2026-12-03. This version was
> reconstructed by operator entry 001 **from evidence inside the repo** on that
> date (CLAUDE.md, the `*_100X.md` planning docs, signal data files, and a live
> SPY benchmark). It is an honest compilation, not a recovered original. If an
> earlier post-mortem surfaces, reconcile and supersede.

## The short version

The RDT system is a competent, security-hardened, feature-rich piece of
engineering wrapped around a **trading strategy that has never been shown to
have a tradeable edge.** Its best honest backtest loses badly to simply holding
SPY, its own math shows a negative Kelly criterion, and in live paper operation
it essentially does not measure its own outcomes.

## The numbers (all from in-repo evidence)

| Fact | Value | Source |
|---|---|---|
| Best backtest total return | **+6.9%** over ~22 months | `CLAUDE.md` walk-forward V2 table, Config C |
| Best backtest annualized | **~3.4%** | same |
| Backtest win rate | ~49.5% (docs elsewhere say 37-38%) | `CLAUDE.md` / `ACTIONABLE_100X_STRATEGY.md` |
| Profit factor | 1.12-1.29 | same |
| **Kelly criterion** | **-0.02 (NEGATIVE)** | `ACTIONABLE_100X_STRATEGY.md` |
| **SPY buy-and-hold, same window** | **+42.7%** total / +21.5% ann. | `scripts/operator/benchmark.py` (live, 2026-12-03) |
| Realized outcomes ever tracked | **2** (1 win, 1 loss) | `data/signals/signal_metrics.json` |
| Signals emitted | 120 (119 short, 1 long) | same |
| Signals logged (no outcomes) | 1,986 | `data/signals/signal_history.json` |

**The single most important line:** the bot's best configuration underperformed
a passive index fund by roughly **36 percentage points** over the test window,
and the system's own design documents admit the edge is mathematically marginal
(negative Kelly).

## How it got here (the pattern)

1. **Sophistication substituted for edge.** The codebase grew 87 ML features, a
   6-agent architecture, options, intermarket analysis, regime detection, and
   four sequential filter gates. None of this changed the core fact that the
   underlying RRS momentum signal has no demonstrated positive expectancy net of
   costs. Complexity accreted; edge did not.

2. **Backtests were read as success, not as warnings.** "+6.9% beat the baseline
   +3.3%" was treated as progress. The relevant comparison — *vs. buying SPY* —
   makes +6.9% a large failure. Relative-to-your-own-worse-version is not a bar.

3. **The reflex to the no-edge finding was to raise the target, not question
   the premise.** `ACTIONABLE_100X_STRATEGY.md` and `WEALTH_STRATEGY_100X.md`
   respond to a 3.4% strategy with a demand for **100%/yr (14.6x)**, to be
   bridged by leverage, crypto/futures, and — tellingly — **selling the signals
   to subscribers.** When the plan to make a trading bot profitable routes
   through charging other people for its picks, the trading edge has been
   conceded in all but name.

4. **The system stopped measuring itself.** 120 signals, 2 tracked outcomes.
   Whatever the live paper bot is doing, it is not building the one artifact that
   could settle the profitability question: an honest, cost-inclusive record of
   what each signal actually did. You cannot improve what you refuse to measure.

## What would actually change the verdict

- **Honest forward paper outcomes:** every emitted signal tracked to
  target/stop/time-exit with realistic slippage + commissions, aggregated into a
  P&L curve, compared to SPY over the identical period. Dozens-to-hundreds of
  tracked outcomes, not two.
- A **positive expectancy net of costs** on that record, with a **non-negative
  Kelly**, that **beats SPY** out-of-sample.

Until that exists, the honest status of the RRS strategy is: **unproven at best,
disproven at worst.** Treat new features as unjustified until the measurement
gap is closed.
