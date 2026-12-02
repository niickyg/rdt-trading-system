# Operator Journal — 2026-12-02 — First Operator Run (bootstrap + honest baseline)

**Operator:** autonomous run (Claude Code, remote). **Branch:**
`operator/2026-12-02`. **Mode:** research/code/test/commit (no live infra
access). **Prior entry:** none — this is the first.

---

## 0. Headline

The operator framework the scheduled prompt depends on **did not exist** and
was bootstrapped this run. The bot, measured honestly, **does not meet its
mandate**: over the exact backtest window, **SPY buy-and-hold beat the bot's
best config 4.6x on total return** (+51.8% vs +11.2%). The strategy is
intraday but is validated only on daily bars, and there is **no intraday data
and no live P&L record** in the repo, so the real edge is **unmeasured, not
merely weak**. Recommendation: **stop tuning / stop the SaaS pivot; the next
unit of work must be to MEASURE the real net-of-cost intraday edge** — else
recommend wind-down of the trading thesis.

## 1. What I was asked to do

Run the operator protocol: read MANDATE / LATEST / POST_MORTEM / CLAUDE.md +
recent entries, assess, decide, execute, verify, journal. Objective: make the
bot profitable, beating SPY buy-and-hold net of costs.

## 2. What I found on arrival (assessment)

**2.1 The framework was missing.** None of `data/operator_journal/MANDATE.md`,
`data/operator_journal/LATEST.md`, `POST_MORTEM_RRS.md`, or
`data/operator_journal/entries/` existed — not in the working tree, not on
`main`, not anywhere in git history (`git log --all` empty for those paths).
The branch was `claude/adoring-feynman-7am3t0`, not the `operator/` convention.
Conclusion: this is effectively the **first** operator run; the bootstrap the
scheduled prompt assumed had happened never did. I reconstructed the framework
(see §4) transparently, marking provenance.

**2.2 No cached data, no live track record.** The repo ships trained ML
pickles but **zero** price data (no csv/parquet) and **zero** exported
trade/P&L. Every performance number in the repo is a backtest; none is a
realized (even paper) result. The live DB is on the owner's machine, which a
remote agent cannot reach.

**2.3 The backtest is on the wrong timeframe.** Headline numbers come from
`backtesting/engine_enhanced.py` on **daily bars**. RDT is an **intraday**
strategy. An intraday engine exists (`engine_intraday.py` +
`scripts/run_intraday_backtest.py`) but needs a `data/intraday_cache/*_1min
.parquet` set (~271 trading days) that **is not in the repo** and cannot be
rebuilt from free data (yfinance caps 1-min history at ~60 days). So the
intraday edge has never been validated over a meaningful span.

**2.4 Goal substitution.** When trading stalled at ~3–7%, the project produced
`ACTIONABLE_100X_STRATEGY.md` / `WEALTH_STRATEGY_100X.md` proposing to reach
"100% annual" partly by **selling signals** (40–60% of the target was "Signal
Service Revenue"), and the latest commit is a "SaaS product overhaul." Selling
signals from a strategy that loses to buy-and-hold is not the mission.

## 3. What I did (execute + verify)

**3.1 Measured the benchmark the mandate actually cares about.** Pulled SPY/QQQ
via yfinance and computed buy-and-hold total/annualized/max-DD. (Script:
scratchpad `spy_benchmark.py`.)

**3.2 Independently reproduced the walk-forward** by running
`scripts/run_walkforward_v2.py` from scratch (python3.13, pandas 3.0, live
pull). It ran clean. Window span is now 2024-08-07 → 2026-08-19 (510 trading
days — later than the documented window, so results are *more* favorable).

**3.3 Apples-to-apples over the identical reproduced span:**

| | Total | Annualized | Max DD | $25K → |
|---|---|---|---|---|
| **SPY buy-and-hold** | **+51.8%** | +22.8% | −18.8% | **$37,947 (+$12,947)** |
| QQQ buy-and-hold | +66.4% | +28.5% | −22.8% | $41,608 (+$16,608) |
| RDT bot — C) RDT Filters (best) | +11.23% | 5.6% | −2.8% ($694) | $27,808 (+$2,808) |
| RDT bot — A) Baseline | +8.35% | 4.1% | −3.1% ($764) | $27,087 |
| RDT bot — B) Old Filters | +6.69% | 3.3% | −3.9% ($967) | $26,672 |

**Verdict:** on the mandate's literal bar (beat SPY buy-and-hold total return),
the bot **FAILS by 4.6x**, even with its best reproduced config.

**3.4 The honest counterpoint (for completeness).** The bot's *backtested* max
drawdown is tiny (~2.8%) because it sits ~98% in cash. On return/max-DD it
scores 4.05 vs SPY ~2.76, and a ~15% SPY / 85% cash blend would roughly tie it.
So it is not clearly *risk-adjusted* worse. BUT that rests entirely on a
drawdown figure the daily-bar engine cannot be trusted to produce (no intraday
whipsaw, no gaps, no real costs) over one bull-market regime. Unverifiable with
current tooling.

## 4. Changes committed this run

- `data/operator_journal/MANDATE.md` — reconstructed constitution (hard
  constraints verbatim from the scheduled prompt; provisional Protocol). Marked
  as reconstructed; **asks the human to review/bless it.**
- `POST_MORTEM_RRS.md` — reconstructed history + the benchmark evidence above.
- `data/operator_journal/entries/2026-12-02-first-operator-run.md` — this file.
- `data/operator_journal/LATEST.md` — points here.

**No code, config, risk/, or strategy logic was changed.** Nothing in `risk/`
was touched. No `.env` or credential was touched. No order was placed. An IBKR
MCP connector is present in this environment; I did **not** use it for any
trade and used no live-order tool.

## 5. Recommendation

**For the next operator run:**
1. **Do not tune parameters or add features.** Edge is unproven; tuning is
   noise until it is measured on the correct timeframe with real costs.
2. **Make the intraday edge measurable.** Pick ONE: (a) stand up a paid
   multi-year 1-min data source and build `data/intraday_cache/` so
   `engine_intraday.py` runs a statistically powered walk-forward; or (b) get
   the owner to run the live paper bot and **export its real fills** into the
   repo. Without one of these, every future run is guessing.
3. **Add honest costs** (slippage + commission + short borrow) to whichever
   engine is used, and re-check profit factor net.

**For the human owner (escalation):**
- **The core thesis is not currently supported by evidence.** By the bot's own
  best numbers it loses to SPY buy-and-hold by ~4.6x. Please decide: fund real
  intraday data / a paper-trading measurement period, or **wind down the
  "day-trade past the S&P" goal.**
- **Do not ship the paid signal service** (the SaaS overhaul) on top of a
  strategy that underperforms buy-and-hold. That monetizes other people's hope
  and carries real reputational/regulatory risk.
- **Please review and bless `MANDATE.md`** — I authored a provisional version
  because the original was missing. Correct anything that misstates your intent.

## 6. Open risks / caveats

- Reproduction ran under pandas 3.0 / py3.13 (project targets 3.11). Results
  matched the documented methodology's shape and ran without error, but a
  faithful 3.11 + pinned-deps re-run would remove any doubt.
- My benchmark windows are close to, not identical to, the documented
  Feb2024–Nov2025 window; I reconciled by also computing B&H over the exact
  reproduced span (§3.3). Conclusion is robust across every window tried.
- The "no edge" conclusion is about the *measured/daily* evidence. The intraday
  edge is **unmeasured**, not proven absent. That is precisely why measuring it
  is the #1 recommendation rather than immediate wind-down.
