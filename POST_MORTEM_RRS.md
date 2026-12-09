# POST-MORTEM: The RRS / RDT Strategy

> **STATUS: BOOTSTRAP RECONSTRUCTION (2026-12-09).**
> The scheduled operator task lists `POST_MORTEM_RRS.md` as a required read, but no
> such file existed in the repository. This is reconstructed from the committed
> evidence (strategy docs, `CLAUDE.md`, committed signal data, and real market data
> pulled 2026-12-09). Correct it where I have the history wrong.

## One-line summary

The Real Relative Strength (RRS) strategy, as implemented, has **no demonstrated
edge**. Its own planning documents compute a **negative Kelly criterion**, its best
backtest returns **~3.4%/yr** against a **~12%/yr SPY buy-and-hold**, and it has
**essentially no live track record** to even validate the backtest.

## The evidence, assembled 2026-12-09

### 1. The strategy's own math says the edge is marginal-to-negative

From `ACTIONABLE_100X_STRATEGY.md` (committed to the repo):

- Trades/year ~215, **win rate ~38%**, **profit factor ~1.29**, risk 1%/trade.
- Explicit Kelly calculation in that doc: `kelly = -0.02` — **NEGATIVE**.
  The author's own words: *"the current edge is marginal. Increasing position size
  actually increases risk of ruin without improving returns."*

A negative/zero Kelly is the mathematical statement that there is no edge to bet on.

### 2. Best backtest underperforms SPY by a wide margin

- `CLAUDE.md` walk-forward (2yr, $25K, best "RDT filters" config): **+6.9% over 2
  years = ~3.4%/yr**, profit factor 1.24, win rate 49.5%, 279 trades.
- `DEPLOYMENT_SUMMARY.md` "aggressive" config: **~6.84%/yr** claimed — but same doc
  admits returns **do not scale with risk** because the strategy is "signal-limited,"
  which is another way of saying the per-trade edge is too thin to compound.
- **SPY benchmark (real data, IBKR, pulled 2026-12-09):** SPY close 586.08 (Dec 2024)
  → 724.36 (Dec 2026) = **+23.6% price / ~+26% total return over 2 years ≈ ~12%/yr.**

**The bot's best backtest loses to SPY buy-and-hold by ~19 percentage points over two
years**, before honestly accounting for the fact that backtests flatter live results.

### 3. There is almost no live track record

Committed `data/signals/signal_metrics.json` (real operational data):

- 880 scans → 120 signals, but **only 2 signals ever reached a tracked outcome**
  (1 target hit, 1 stop-out). A 50% win rate on n=2 is statistically meaningless.
- **119 of 120 signals were SHORT, 1 long** — an implausible skew pointing to a
  period artifact or a bug, not a balanced strategy.
- **Last scan: 2026-03-05** — the system has produced no new signal data in ~9 months.

Live account (IBKR connector, read-only, 2026-12-09): **net liquidation $5, zero
positions, zero trades in 90 days.** Whatever account the bot was meant to trade
(`CLAUDE.md` cites paper account DUP995654, $25K), the account reachable from here is
empty and idle. There is no live P&L — positive or negative — to point to.

### 4. The project drifted from "find an edge" to "sell the signals"

`ACTIONABLE_100X_STRATEGY.md` and `WEALTH_STRATEGY_100X.md` openly pivot the revenue
plan: since trading "alone cannot achieve" the target, the plan is to earn
**$10k–20k/yr selling a signal service / API subscriptions** ($49–$499/mo tiers). The
most recent git commit is a *"SaaS product overhaul"* (landing/pricing/login/register,
onboarding). **Selling subscriptions to signals from a strategy whose own math shows no
edge is an integrity problem**, not a trading strategy. This is flagged for the human.

## Why RRS likely fails as implemented

- **Thin per-trade edge + real costs.** PF 1.29 before honest slippage/commissions on
  ~215 short-hold trades/yr is very easily erased by execution costs. RDT-style intraday
  relative-strength edges are real for discretionary traders reading tape and context;
  mechanizing them into a scanner threshold throws away most of that context.
- **Overfitting risk.** The "139% improvement" from parameter optimization
  (RRS 2.0→1.75, target 2.0x→1.5x ATR) is exactly the signature of curve-fitting a
  flat return surface. The walk-forward helps but the absolute numbers stayed tiny.
- **Signal-limited is a tell.** When adding risk doesn't add return, the honest reading
  is usually "the edge per opportunity is near zero," not "we just need more capital."

## Recommendation (see latest journal entry for the full version)

Do **not** deploy real capital. Do **not** market a signal service on these numbers.
Either (a) commit to finding and *out-of-sample validating* a genuinely different edge
with honest cost modeling and a live paper track record before any capital, or
(b) wind down the trading thesis and, if the software continues as a product, describe
it truthfully as educational tooling, not a market-beating system.
