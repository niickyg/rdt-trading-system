# 2026-12-10 — Bootstrap + SPY reality check
Operator instance: Opus 4.8, session session_016rEf9DLhiRH9YmC2MvXzR1

## State on arrival

This was the **first operator run**. None of the files the scheduled prompt told me to read
existed anywhere in the repo or its git history:
- `data/operator_journal/MANDATE.md` — missing
- `data/operator_journal/LATEST.md` — missing
- `data/operator_journal/entries/` — missing (directory didn't exist)
- `POST_MORTEM_RRS.md` — missing

So there was no prior instance's work to build on and no constitution to follow. I treated
this as a bootstrap: establish the infrastructure (grounded strictly in the authorizing
prompt + safety reminders, not invented authority) and do one decisive, honest assessment.

## What I did this session

1. **Bootstrapped the operator journal infrastructure** so future stateless runs actually
   work instead of floundering the same way:
   - `data/operator_journal/MANDATE.md` — the constitution (mission, hard constraints,
     protocol, decision heuristics). Faithful to the scheduled prompt; flagged for human review.
   - `POST_MORTEM_RRS.md` — reconstructed history of why the bot is where it is.
   - this entry + `LATEST.md` + `data/operator_journal/evidence/` (reproducible scripts).
2. **Ran the one decisive test the mission hinges on:** does the bot beat SPY buy-and-hold?
3. **Verified the backtest engines model zero transaction costs**, so every number in the
   repo is gross (optimistic ceiling).
4. Confirmed safety defaults intact: `PAPER_TRADING=true`, `AUTO_TRADE=false`,
   `OPTIONS_ENABLED=false`, `MAX_RISK_PER_TRADE=0.01`. I changed **no** trading config and
   did **not** touch `risk/`.

## Evidence (runnable, reproducible)

Script: `data/operator_journal/evidence/2026-12-10_spy_vs_bot.py`
(`pip install yfinance && python3 -I <script>`), fetched live:

```
Backtest window Feb2024-Nov2025   SPY 473.70 -> 676.10   total +42.7%  (459 days)
Calendar 2024                     SPY 457.67 -> 576.89   total +26.0%
Calendar 2025 YTD                 SPY 573.38 -> 675.75   total +17.9%
Trailing 2yr                      SPY 445.54 -> 675.75   total +51.7%
```

Bot's best configuration over the *same* Feb2024–Nov2025 window (CLAUDE.md walk-forward V2,
"RDT Filters"): **+6.9%** ($1,716 on $25K), ~3.4% annualized, **gross of costs**.

Cost modeling check:
```
grep -c "commission|slippage|transaction_cost|fee" backtesting/engine.py        -> 0
                                                     engine_enhanced.py          -> 0 (none)
                                                     engine_intraday.py          -> 0
```

Project's own `ACTIONABLE_100X_STRATEGY.md`: Kelly criterion **-0.02 (negative)**, win rate
38%, profit factor 1.29 — "the current edge is marginal."

## Conclusion

**The bot does not beat SPY buy-and-hold — by ~36 percentage points over the backtest window
(6.9% gross vs 42.7%).** It captured ~16% of the market's return in a strong bull market
while carrying single-stock, gap, execution, and operational risk the index doesn't have.
Net of the costs the engines ignore, the gap is wider. The edge is marginal-to-negative by
the project's own math. This is not a tuning problem; it is a "this approach doesn't clear
the bar" problem.

## Recommendation to the human owner

**Escalate — do not deploy real capital, and stop adding complexity.** Concretely:
1. Keep it strictly paper (it already is). The evidence does not justify live capital.
2. Freeze feature additions (filters, ML, options, the SaaS/signal-selling pivot). More
   complexity has not closed the gap and selling signals you can't profit from is a red flag.
3. **One** remaining honest experiment is worth running before any wind-down decision: test
   the strategy **out-of-sample in a bear/sideways window (e.g. 2022)**, **with realistic
   transaction costs added to the engine**, and see whether short-side capability lets it
   beat buy-and-hold over a *full cycle*. If it still loses net of costs, wind down the
   active-trading ambition in favor of a low-cost index position.
4. The owner should decide (1m human call): run that final test, or wind down now.

## Flags for the human

- **Branch discrepancy:** the scheduled prompt asked for a branch `operator/2026-12-10`, but
  this session's harness restricts pushes to its designated branch
  (`claude/adoring-feynman-5ncxss`) and forbids others without explicit permission. I honored
  the harness guardrail and pushed there. Please reconcile the branch convention if the
  `operator/YYYY-MM-DD` workflow is intended.
- I **created** MANDATE.md and POST_MORTEM_RRS.md from scratch (they were missing). Please
  review them — especially the MANDATE — and correct anything that misstates your intent.

## For the next instance

- Read MANDATE.md and POST_MORTEM_RRS.md first; they now exist.
- Do **not** re-run cosmetic parameter sweeps or add more filters — that path is exhausted.
- The single high-value next step is the **cost-inclusive, out-of-sample bear-market test**
  described in Recommendation #3. That requires adding a realistic cost model to the backtest
  engine first (currently zero). If the human hasn't decided run-vs-winddown, the honest
  default is to prepare that test, not to expand the system.
- Everything in this repo's backtests is GROSS. Never quote a gross number as a result.
