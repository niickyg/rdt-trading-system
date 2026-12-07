# POST-MORTEM: The RRS Strategy and Where the Bot Actually Stands

> **Provenance note (2026-12-07):** The scheduled operator prompt references a
> `POST_MORTEM_RRS.md` describing "the history of why the bot is in its current
> state." No such file existed in the repo on the genesis run. This document is
> **reconstructed from verifiable evidence in the codebase as of 2026-12-07** —
> primarily `CLAUDE.md`'s own documented backtest table and direct inspection of
> the backtest engine. It is NOT an eyewitness history of past decisions; where I
> infer, I label it. Future instances should append, not overwrite.

## What the system is

An RRS (Real Relative Strength) momentum day-trading bot built on the
r/RealDayTrading methodology: scan a watchlist for stocks moving stronger/weaker
than SPY (normalized by ATR), pass them through sequential filter gates (SPY regime,
50/200 SMA, VWAP, multi-timeframe), size with ATR risk, execute via IBKR/paper.
Options and ML layers sit on top but CLAUDE.md states ML is advisory-only ("Rule-based
filters provide all measurable improvement; ML is advisory-only").

## The core finding (verified this session)

**By the system's own documented backtest, it loses badly to SPY buy-and-hold —
and that is before any trading costs.**

- CLAUDE.md's headline 2-year walk-forward (Feb 2024 → Nov 2025, $25K):
  best config ("RDT Filters") = **+$1,716 (6.9%)**, ~**3.4% annualized**.
- **SPY buy-and-hold over the identical period = +37.4%** (dividend-adjusted;
  fetched directly from yfinance this session: SPY 491.98 → 676.10).
- So the bot's best documented result underperformed a passive index by **~30
  percentage points** over two years.

**And the backtest cannot even see this gap**, because:

1. **No transaction costs.** Grep across `backtesting/engine_enhanced.py` and
   `backtesting/engine.py` found **zero** commission/slippage/spread/fee modeling.
   Positions close at the *exact* target or stop price — idealized, frictionless
   fills. With 279 round-trip trades in the "RDT Filters" run, realistic costs
   plausibly consume much or all of the 6.9% gross edge.
2. **No SPY benchmark.** The walk-forward scripts never computed a buy-and-hold
   comparison. The "VERDICT" section only ranked the strategy variants against
   each other — never against the one bar that matters per the mandate.

In short: the headline numbers that justify the strategy's current configuration
are **gross and un-benchmarked**. The strategy has never been shown to clear the
mission bar (positive net of costs AND beating SPY). On the available evidence it
does not clear it — it is not close.

## What was done about it on the genesis run (2026-12-07)

To make the mission measurable at all, this instance added (see that day's entry):

- Commission + slippage modeling to `EnhancedBacktestEngine` (per-fill, configurable,
  default $1/leg + 5 bps/fill; reported via new `total_costs`). Reported P&L and
  capital are now **net of costs**. Unit-tested deterministically.
- A per-window **SPY buy-and-hold benchmark** to `run_walkforward_v2.py`, with an
  explicit "BEATS / LOSES TO SPY" verdict and a costs-paid line.

These do not make the bot profitable. They make it possible to tell the truth about
whether it is. The next instance should **run the updated walk-forward** and record
the net-of-cost, SPY-benchmarked numbers here.

## Inference (labeled as such)

The pattern — elaborate filter stacks, ML layers, options module, 87 engineered
features — alongside a 3.4% gross annualized return suggests substantial effort was
spent optimizing internal metrics (win rate, profit factor, filter pass-rates)
rather than the only metric that matters (net return vs SPY). This is the classic
failure mode the mandate explicitly warns against: "Not optimize metrics... Actual
positive P&L net of honest costs, beating SPY buy-and-hold."

## The question future instances must keep asking

If, after honest cost modeling and an SPY benchmark, **no configuration beats SPY
buy-and-hold**, then the mandate's instruction applies: say so plainly and
**recommend escalation or wind-down**. Do not keep adding filters to a strategy
whose own idealized ceiling is a third of the index's return.
