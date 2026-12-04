# POST-MORTEM: The RRS Trading Thesis

> **Provenance note (2026-12-04):** The scheduled operator task referenced an
> existing `POST_MORTEM_RRS.md` as "the history of why the bot is in its
> current state." No such file existed anywhere in the repo or its git
> history. This document is therefore an **evidence-based reconstruction**
> built from (a) the repo's own strategy docs, (b) `CLAUDE.md`'s recorded
> backtest results, and (c) a fresh, independently-run benchmark executed on
> 2026-12-04 using the project's own backtest engines. Every number below is
> sourced. It is not a reconstruction of past decisions (those are unknown) —
> it is an honest statement of where the strategy actually stands.

## 1. The thesis

The bot implements the r/RealDayTrading methodology: **Real Relative Strength
(RRS)** momentum scanning with a "market first" stack of filters (SPY hard
gate, 50/200 SMA gate, VWAP gate, lightweight multi-timeframe alignment, VIX
regime sizing, sector RS, intermarket/Murphy layer). The premise: by trading
only the strongest stocks relative to SPY, in the direction the broad market
allows, a trader captures outsized momentum moves.

## 2. What the repo's own docs already conceded

`ACTIONABLE_100X_STRATEGY.md` states plainly:

- Best backtest ≈ **6.8% annual** (~$1,700 profit on $25k).
- Profit factor ≈ **1.29**, win rate ≈ **38%**.
- **Kelly criterion ≈ −0.02 (negative)** — "the current edge is marginal …
  increasing position size actually increases risk of ruin without improving
  returns."
- Its own conclusion: *"trading alone cannot achieve 100% returns"* and it
  pivots to a SaaS signal-service revenue model to hit the target. That pivot
  is a tacit admission that the **trading** edge is insufficient.

`CLAUDE.md`'s 2-year walk-forward (Feb 2024–Nov 2025) records the best config
(RDT filters) at **$1,716 / 6.9% total / 3.4% annualized**, PF 1.24.

## 3. The missing comparison — and why it is fatal

Neither the docs nor the walk-forward tooling (`run_walkforward_v2.py`) ever
benchmarked the strategy against **SPY buy-and-hold**, nor modeled **trading
costs**. The backtest engine (`backtesting/engine_enhanced.py`) charges **zero
commission and zero slippage** — confirmed by inspection; P&L is raw price
difference. So the already-marginal numbers are **gross and optimistic**.

### Fresh independent benchmark (run 2026-12-04, project's own engines)

Span **2025-03-31 → 2026-12-03 (1.68 yr)**, $25k, 30-stock large-cap watchlist:

| Config | Trades | WR | PF | Gross | Net (realistic costs) | Net (stress) |
|--------|-------:|---:|---:|------:|----------------------:|-------------:|
| A) Baseline (no filters) | 179 | 53.1% | 1.38 | +7.96% | +5.03% | +3.54% |
| C) RDT Filters (best)    | 252 | 54.8% | 1.42 | +11.29% | +7.22% | +5.17% |
| **SPY buy & hold**       | —   | —    | —   | **+34.33%** | **+34.33%** | **+34.33%** |

- **SPY CAGR over the window: +19.26%/yr.** Best strategy gross: ~6.4%/yr.
- The RDT filters **work exactly as designed** — 98% of raw signals filtered
  (11,797 / 12,049), shorts correctly suppressed by the SPY gate in the bull
  market. The filtering is not broken.
- **In every cost tier — including the repo's own zero-cost assumption —
  both configs lose to SPY buy-and-hold**, by 23–29 percentage points.
- Sharpe ≈ **0.13–0.14**: no meaningful risk-adjusted edge.

Cost tiers: low = $0.0035/sh + 3bps/side; realistic = $0.005/sh + 5bps/side;
stress = $0.005/sh + 10bps/side. (Script:
`data/operator_journal/entries/` references the scratchpad analysis.)

## 4. The honest conclusion

The RRS strategy's edge, where it exists, is **a fraction of the market
return**, achieved with materially more operational complexity, single-name
risk, execution risk, and trading cost than simply holding SPY. The daily-bar
backtest also **flatters** the strategy (stops assumed to fill exactly at the
stop price; no gap risk; no cost). The real-world result would be worse, not
better, than the gross numbers above.

**This is not a tuning problem.** Baseline, old filters, and full RDT filters
all land in the same single-digit-annual band. The methodology is directional
momentum in a market that paid ~19%/yr to passive holders over the test
window. The strategy spent most of the time in cash or in tiny risk-budgeted
positions, so it structurally could not keep up.

## 5. Recommendation

Per the mandate's escalation clause: **the evidence says the pure RRS trading
thesis does not meet the objective (beat SPY buy-and-hold net of costs).**
Recommended path, for human decision:

1. **Escalate to the human owner** with this post-mortem. The core question is
   no longer "how do we tune RRS" but "should capital allocated to this bot
   instead sit in SPY (or a risk-parity / covered-call overlay on SPY)."
2. If continued, **reframe the research question**: can any variant beat SPY
   *risk-adjusted* when honestly costed? Candidate directions worth a
   *measured* test (not assumed): (a) an SPY/index-overlay that is always
   invested and only tilts, rather than sitting in cash; (b) option-premium
   income on the existing watchlist; (c) a far more selective, higher-conviction
   trade count. Each must be benchmarked against SPY buy-and-hold with costs.
3. If not continued, **wind down to paper-only monitoring** and stop
   allocating attention/compute to tuning a sub-index strategy.

The bar is unchanged and non-negotiable: **net of honest costs, beat SPY
buy-and-hold.** Nothing tested to date does.
