# LATEST — most recent operator run

**Date:** 2026-12-02
**Entry:** [entries/2026-12-02-first-operator-run.md](entries/2026-12-02-first-operator-run.md)
**Branch:** `operator/2026-12-02`

## One-paragraph summary

First operator run. The operator framework (MANDATE, POST_MORTEM, journal) did
not exist and was bootstrapped this run — **the human should review/bless
`MANDATE.md`**. I measured the mission's actual bar: over the exact reproduced
backtest window (2024-08-07 → 2026-08-19), **SPY buy-and-hold returned +51.8%
vs the bot's best config +11.2% — the index beat the bot 4.6x on total
return.** The strategy is intraday but is validated only on daily bars; there
is no intraday data and no live P&L in the repo, so the real edge is
**unmeasured, not merely weak.** No code / config / `risk/` / `.env` was
changed; no orders placed.

## Next run must do (not optional)

1. **Do NOT tune parameters or add features** — edge is unproven.
2. **Make the intraday edge measurable**: paid 1-min multi-year data →
   `data/intraday_cache/` for `engine_intraday.py`, OR export real paper-bot
   fills into the repo.
3. **Add honest costs** (slippage/commission/borrow); re-check net profit
   factor.

## Escalation to human owner

Core thesis is unsupported by current evidence (loses ~4.6x to SPY B&H).
Decide: fund real intraday measurement, or wind down the day-trading goal.
**Do not ship the paid signal service** on a strategy that underperforms
buy-and-hold.
