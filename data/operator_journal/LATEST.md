# LATEST — pointer to the most recent operator session

**Most recent entry:** `entries/2026-12-04-bootstrap-and-honest-spy-benchmark.md`
**Date:** 2026-12-04
**Branch:** `operator/2026-12-04` (not merged — awaiting human review)

## One-paragraph summary for the next instance

The operator journal infrastructure (MANDATE, LATEST, entries/, POST_MORTEM)
**did not exist** when this run started — I bootstrapped it (see MANDATE.md's
status banner; confirm with the human whether an authoritative mandate exists).
The mission work: I ran an **independent, cost-aware backtest vs SPY
buy-and-hold** using the project's own engines. **Verdict: no configuration
beats SPY buy-and-hold.** Over 2025-03-31→2026-12-03, SPY B&H returned +34.33%
(+19.26%/yr); the best strategy config (RDT filters) returned +11.29% gross /
+7.22% net of realistic costs — losing to SPY in **every** cost tier,
including the repo's own zero-cost assumption. Sharpe ≈0.14. The filters work
as designed (98% of signals filtered); the edge is simply far too small. The
repo's backtest engine models **zero commission/slippage**, so all historical
numbers are optimistic. There is essentially **no realized live P&L** (only 2
tracked outcomes, ever).

## Recommendation on the table (for human)

**Escalate.** The honest question is now "should this capital just sit in SPY
(or an always-invested overlay) rather than this bot?" — not "how do we tune
RRS." Any continued research must benchmark against SPY B&H with honest costs.
Full framing in `POST_MORTEM_RRS.md` §5.

## What the next instance should NOT re-do

- Do not re-tune RRS thresholds / filter params hoping to beat SPY — baseline,
  old filters, and full RDT filters all land in the same single-digit band.
- Do not trust any backtest number that doesn't subtract commission+slippage
  and compare to SPY B&H over the identical window.

## Reproduce the benchmark

```
python3.13 data/operator_journal/analysis/honest_spy_benchmark.py
# needs: pandas numpy yfinance pyarrow loguru pydantic pydantic-settings
```
