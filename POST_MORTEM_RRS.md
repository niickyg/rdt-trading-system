# POST-MORTEM: The RRS Strategy and How the Project Drifted

> **STATUS: RECONSTRUCTED 2026-12-11.** The scheduled operator task references a
> `POST_MORTEM_RRS.md` "history of why the bot is in its current state." That file
> did not exist in the repository on any branch. This is a good-faith
> reconstruction from the evidence actually present in the checkout: signal
> history/metrics files, trained-model metrics, the `*_100X` / `WEALTH_*`
> strategy documents, and `CLAUDE.md`. Where this is inference rather than fact, it
> says so. Correct it where it is wrong.

## What the system is

An autonomous day-trading bot built around **Real Relative Strength (RRS)**:
`RRS = (stock %chg − SPY %chg) / ATR`. It scans a watchlist, emits long/short
momentum signals when |RRS| clears a threshold, pushes them through a stack of
filter gates (SPY regime, 50/200 SMA, VWAP, multi-timeframe), and (in principle)
executes via a paper broker. There is an extensive ML/options/agent superstructure
layered on top. The guiding philosophy is r/RealDayTrading: trade stocks that are
strong/weak relative to the market, "market first," price action over news.

## The core finding: no demonstrated edge over SPY

The system's own best documented backtest (CLAUDE.md, 2-year walk-forward,
Feb 2024–Nov 2025, $25K) is:

| Metric | "RDT Filters" best case |
|---|---|
| Total return | **+6.9%** ($1,716) |
| Annualized | **+3.4%** |
| Win rate | 49.5% |
| Profit factor | 1.24 |

**SPY buy-and-hold over the identical window returned +42.7% (+21.5%
annualized)** — independently verified via yfinance on 2026-12-11
(473.70 → 676.10). So on the strategy's *own chosen, optimistic, in-sample*
window, simply holding SPY beat it by roughly **6x**. The mandate's success
criterion (beat SPY buy-and-hold net of costs) is not met — and that is before
honest transaction costs are subtracted from the strategy's thin edge.

Other backtest snapshots embedded in the project are worse and inconsistent with
the headline table: the `*_100X` docs cite **38% win rate, profit factor
1.29, ~215 trades/year** capping returns near 7%. The win-rate numbers quoted
across documents (38% vs 49.5%) do not agree, which itself signals that the
backtests are not a stable, trustworthy basis for any claim.

## The forward evidence is essentially nil

`data/signals/signal_metrics.json` (as of the last scan, 2026-03-05):
- 880 scans, 120 signals, but only **2 recorded trade outcomes** (1 target hit,
  1 stop-out). **A 50% win rate on n=2 means nothing.**
- The system has not scanned since **March 2026** (this post-mortem is written
  Dec 2026) — it has been effectively dormant for ~9 months.
- `signal_history.json` holds 1,986 historical signals (1,687 long / 299 short),
  but signals generated ≠ trades taken ≠ P&L realized. There is no persisted
  record of realized, cost-adjusted trading P&L anywhere in the checkout.

Translation: **we do not have evidence the bot is profitable. We have evidence it
produces signals.** Those are different things, and the gap between them is where
day-trading strategies usually die.

## Supporting systems are weak or unvalidated

- **Regime detector** (`models/training_metrics.json`): silhouette score
  **−0.087** (negative ⇒ clusters are not meaningful/overlapping), and the regime
  distribution is degenerate (1,030 "low_volatility" vs 1 "bull_trending" out of
  1,056 samples). This HMM is effectively not distinguishing regimes.
- **ML models** (per CLAUDE.md's own honest note): Exit Predictor 43.3% accuracy
  ("SKIP — barely above random"); the team concluded "Rule-based filters provide
  all measurable improvement; ML is advisory-only." The ML stack adds complexity
  and risk without demonstrated P&L contribution.
- **Documentation drift**: CLAUDE.md describes a `research/` factor-testing
  framework and a clean 3-way walk-forward result set. The `research/` directory
  **does not exist** in the checkout. CLAUDE.md should be read as partly
  aspirational, not as ground truth.

## How the project drifted (the real post-mortem)

The telling artifacts are `ACTIONABLE_100X_STRATEGY.md`,
`WEALTH_STRATEGY_100X.md`, `WEALTH_OPTIMIZATION.md`, `QUICK_START_100X.md`. They
open with an honest reality check (6.8% actual vs a 100%/year target, a "14.6x
gap") and then, instead of concluding the strategy lacks an edge, propose closing
the gap with:

1. **Leverage, margin, position concentration** ("capital efficiency"), and
2. **Non-trading revenue** — a "signal service," paid API access, education —
   explicitly budgeted at **$10k–15k of the $25k goal**.

This is the drift. Faced with a strategy that doesn't beat SPY, the project turned
toward (a) amplifying variance to manufacture returns and (b) *selling the signals
rather than trading them profitably*. Both abandon the actual mandate — making the
bot's trading profitable — while appearing to pursue the dollar target. The
superstructure (options module, agents, ML ensemble, 87 engineered features) grew
large while the core question — *is there an edge?* — stayed unanswered.

## What a disciplined path looks like from here

1. **Stop adding surface area.** No new indicators, strategies, or features until
   the core edge is proven or disproven.
2. **Build an honest, cost-aware backtest** and validate strictly out-of-sample.
   If it can't beat SPY net of costs OOS, that is the answer.
3. **Quarantine the `*_100X` / `WEALTH_*` docs** as a documented anti-pattern, not
   a roadmap.
4. **Be willing to conclude "no edge."** Per the mandate, recommending wind-down of
   an unprofitable strategy is a correct outcome, not a failure.

— Reconstructed by the cold-start operator instance, 2026-12-11.
