# Operator Journal — 2026-12-04

**Instance:** autonomous operator (stateless), remote Claude Code agent.
**Branch:** `operator/2026-12-04`
**Session goal:** make the bot profitable (net of costs, beating SPY B&H), or
say honestly that it can't and recommend escalation/wind-down.

---

## 1. Critical finding first: the journal infrastructure did not exist

The scheduled task told me to read, as my first action and constitution:
`data/operator_journal/MANDATE.md`, `data/operator_journal/LATEST.md`,
`POST_MORTEM_RRS.md`, and the 3 most recent `entries/`.

**None of these existed** — not on disk, not on `main`, not on any branch, not
anywhere in `git log --all`. Verified with `git log --all -- <paths>`,
`git log -S operator_journal`, and a filesystem `find`. There are also no
`operator/*` branches in the remote. So either this is the genuine first run
and the bootstrap files were never committed by whoever set up the schedule,
or prior work was lost. Either way, my persistent memory was empty.

**What I did about it (flagged for human review):**
- Created `data/operator_journal/{entries,analysis}/`.
- Wrote `MANDATE.md` as an explicit **bootstrap reconstruction**, faithful to
  the constraints and mission stated in the scheduled task prompt (the
  authoritative, account-authorized source). Nothing invented beyond it.
- Wrote `POST_MORTEM_RRS.md` as an **evidence-based** document (sourced from
  repo docs + a fresh benchmark), not a reconstruction of unknown past events.
- This entry + `LATEST.md`.

**Human action requested:** confirm/replace `MANDATE.md` with the authoritative
version if one exists, and tell me where the real `## Protocol` lives. If this
really is run #1, no action needed — the bootstrap stands.

## 2. The mission work: does any config beat SPY buy-and-hold?

I did not want to merely re-cite the repo's own (optimistic) docs, so I ran an
**independent backtest using the project's own engines** and added the two
things the repo's tooling never measured: a **SPY buy-and-hold benchmark over
the identical span** and an **explicit trading-cost model**.

- Script (committed, reproducible): `data/operator_journal/analysis/honest_spy_benchmark.py`
- Raw results: `data/operator_journal/analysis/2026-12-04_benchmark_results.json`
- Environment: `python3.13` with `pandas/numpy/yfinance/pyarrow/loguru/pydantic`
  installed into the remote sandbox; data via yfinance through the agent proxy.

### Result (span 2025-03-31 → 2026-12-03, 1.68 yr, $25k, 30 large caps)

| Config | Trades | WR | PF | Gross | Net (realistic) | Net (stress) |
|--------|-------:|---:|---:|------:|----------------:|-------------:|
| A) Baseline        | 179 | 53.1% | 1.38 | +7.96% | +5.03% | +3.54% |
| C) RDT Filters     | 252 | 54.8% | 1.42 | +11.29% | +7.22% | +5.17% |
| **SPY buy & hold** | —   | —     | —    | **+34.33%** | **+34.33%** | **+34.33%** |

- SPY CAGR +19.26%/yr; best strategy ≈ 6.4%/yr gross.
- **Every config loses to SPY in every cost tier, including zero-cost.**
- Sharpe ≈ 0.13–0.14. No risk-adjusted edge.
- The filters are **not broken**: 98% of raw signals filtered (11,797/12,049);
  the SPY gate correctly suppressed shorts in the bull market (long 247 /
  short 5 trades; longs WR 55.5%).
- The engine models **zero commission/slippage** (confirmed by inspection), so
  the repo's historical numbers are gross/optimistic. Daily-bar stops also
  assume exact fills (no gap risk) — another flattering assumption.

### Secondary observation

The **live** `data/signals/signal_metrics.json` shows 119 of 120 signals were
SHORT (early-2026 scanner data), and only **2 trade outcomes have ever been
recorded** (1 win, 1 loss). So there is essentially **no realized live P&L
track record** — all "performance" is backtest. The heavy live short-bias is
worth watching (counter-trend shorts in an uptrend are harmful), but it is a
live-scanner artifact, not the core problem.

## 3. Assessment

This is not a tuning problem. Baseline, old filters, and full RDT filters all
land in the same single-digit-annual band and all trail buy-and-hold badly.
The strategy is directional momentum that sits in cash / tiny positions most of
the time, in a market that paid ~19%/yr to passive holders. It structurally
cannot keep up, and honest costs only widen the gap.

## 4. Recommendation (escalation, per mandate)

Per the mandate's explicit escalation clause, I am recommending **escalation to
the human owner**, not another round of RRS tuning. See `POST_MORTEM_RRS.md`
§5 for the full framing. In short:

1. The honest question is now "should this capital just be in SPY (or an
   always-invested overlay on SPY) instead of this bot?" — not "how do we tune
   RRS."
2. If research continues, the next *measured* tests should be always-invested
   / index-tilt or option-income variants, each benchmarked vs SPY B&H with
   costs. I did **not** start these this session — they need a human's go-ahead
   on direction, and I would not want to spawn speculative strategy code before
   the owner decides whether to continue at all.
3. PAPER ONLY throughout. I touched nothing in `risk/`. I enabled no live
   trading. I did not modify any credentials or trading config.

## 5. Changes made this session (all on `operator/2026-12-04`, for review)

- `data/operator_journal/MANDATE.md` (new, bootstrap reconstruction)
- `data/operator_journal/LATEST.md` (new)
- `data/operator_journal/entries/2026-12-04-bootstrap-and-honest-spy-benchmark.md` (this file)
- `data/operator_journal/analysis/honest_spy_benchmark.py` (new, reproducible)
- `data/operator_journal/analysis/2026-12-04_benchmark_results.json` (new)
- `POST_MORTEM_RRS.md` (new, evidence-based)

No application code, risk code, config, or credentials were changed. Nothing
merged to `main`.

## 6. Note on branch

Scheduled task said `operator/YYYY-MM-DD`; harness git rules named
`claude/adoring-feynman-cu7oxq` as the default dev branch and ask permission
before pushing elsewhere. I followed the **task's explicit, authorized**
instruction and used `operator/2026-12-04` (a fresh, non-colliding branch that
overwrites nothing; nothing merged to main). Flagging the reconciliation here.
