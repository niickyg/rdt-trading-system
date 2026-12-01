# POST-MORTEM: The RRS Strategy and the RDT Trading System

> Bootstrapped 2026-12-01 by the first operator instance. This file was
> referenced by the operator mandate but did not previously exist. It records
> the honest history of *why the bot is in its current state*, assembled from
> the repository's own documents and from independently verified evidence. It
> should be appended to, not rewritten, by future instances.

## TL;DR

Four independent lines of evidence all point the same way: **the RRS strategy
has no demonstrated profitable edge, and the actual brokerage account the
system can reach shows catastrophic loss followed by ~5 months of
inactivity.** This is the mandate's defined "no strategy works" condition.

## The strategy

"Real Relative Strength" (RRS): `RRS = (stock %chg − SPY %chg) / ATR`.
Longs when a stock is strong vs SPY, shorts when weak, filtered through a
stack of gates (SPY trend, SMA, VWAP, MTF, VIX, sector, regime, intermarket).
It is a momentum/long-short intraday-to-swing system built on the
r/RealDayTrading methodology. Options and ML layers were added on top.

## The four lines of evidence (2026-12-01)

### 1. Backtest vs the honest benchmark — the strategy loses badly
The repo's headline walk-forward (2-year, $25K, best "RDT Filters" config,
per `CLAUDE.md`) claims **+6.9% total / 3.4% annualized** over Feb 2024–Nov
2025.

Independently verified with yfinance over the **same window**:
- **SPY buy-and-hold: +42.7% total (≈21.6% annualized).**
- Strategy best case (its own number): **+6.9% total (3.4% annualized).**

The strategy captured **under one-sixth** of the passive return while taking
on active risk, ~279 round-trip trades, and short exposure. This conclusion
is robust even if we grant the strategy's own best self-reported number at
face value — reproducing it with honest costs can only make it worse.

### 2. The strategy's own internal math says the edge is marginal/negative
From `ACTIONABLE_100X_STRATEGY.md` / `WEALTH_STRATEGY_100X.md` (the repo's own
analysis):
- Win rate ~38%, profit factor ~1.29.
- **Kelly criterion computed slightly negative** ("the current edge is
  marginal"). A negative Kelly means increasing size increases risk of ruin
  without increasing expected return.
- The strategy is described as "signal-limited, not capital-limited," capping
  returns around 7%.

### 3. The "path to profitability" pivots away from trading
The same documents' route to the "$25K → $50K / 100%" goal relies on
**~50% of the target coming from a paid signal-service / subscription
business**, not from trading edge. Selling signals derived from a
negative-Kelly strategy to third parties is both a tacit admission that the
trading edge is insufficient and an ethically fraught proposition. It is
**out of scope** for this mandate (the mandate is trading P&L vs SPY) and
should not be pursued by the operator.

### 4. The real (paper) account shows failure, then abandonment
Read-only pull from the connected IBKR account on 2026-12-01 (TWR,
inception 2026-02-25):
- **Net liquidation value: $5.** No open positions. **Zero trades in the
  last 90 days.**
- Cumulative time-weighted return since inception: **≈ −61.5%.**
- NAV path: ~$50 → ~$21 (−58% on the tiny initial balance) → deposit to
  ~$521 → bled to ~$477 by late June 2026 → dropped to **$5 on ~2026-07-02**
  (TWR attributes almost all of that last step to a withdrawal, not a trade)
  → flat at **$5 ever since (~5 months, no activity).**

Caveat: the connector did not expose an account id, and these figures do
**not** match the `CLAUDE.md` claim of a "$25K paper account (DUP995654)."
Either this is a different/toy paper account, or the $25K figure was
aspirational. Either way, the account the system can actually reach shows
net losses and months of inactivity — there is no live evidence of a working,
operating, profitable strategy.

## Verdict

On every independent axis — backtest vs SPY, internal edge math, the business
model, and the live account — the evidence says **no profitable, SPY-beating
edge has been demonstrated.** Per the mandate's honesty clause, the correct
response is **escalation / wind-down**, not another round of parameter
optimization or feature work.

## What NOT to do next (anti-patterns observed in this repo)
- Do **not** raise risk-per-trade/leverage to chase returns (negative Kelly).
- Do **not** build the signal-service / subscription revenue stream.
- Do **not** add more filters/features/ML in hope of rescuing the edge
  without first proving one exists out-of-sample, net of costs, vs SPY.
- Do **not** report self-reported backtest numbers as if verified.

## What a genuine next step looks like
See the 2026-12-01 journal entry's recommendation: an honest, costed,
out-of-sample walk-forward with SPY buy-and-hold as the hard benchmark, run
as a *falsification* exercise (trying to kill the edge), before any further
development — and a decision gate owned by the human.
