# POST-MORTEM: The RRS Strategy and How the Bot Got Here

> **Provenance note.** The scheduled operator prompt instructs each run to read
> a file named `POST_MORTEM_RRS.md` as "the history of why the bot is in its
> current state." **That file did not exist** in the repo or its git history as
> of 2026-12-02. This document was **reconstructed by the first operator run**
> from the codebase, `CLAUDE.md`, the in-repo strategy docs, and a freshly-run
> benchmark. Where it states history it could not verify, it says so. The human
> owner should correct anything misremembered here.

---

## TL;DR

The bot implements the r/RealDayTrading **Real Relative Strength (RRS)**
intraday momentum strategy, wrapped in an elaborate agent architecture, ML
layer, options module, and SaaS dashboard. After extensive development it has,
by its **own** published backtests, a profit factor of ~1.2 and a ~3–7%
annualized return.

**Over the same ~2-year window, SPY buy-and-hold returned ~21–23% annualized
and QQQ ~24–28%.** The bot therefore does **not** meet its mandate (beat SPY
buy-and-hold net of costs); it underperforms the index by roughly **4.6–6x on
total return** (depending on the exact window) while taking on all the risk and
effort of active day-trading. This holds even using the operator's own freshly
reproduced, more-favorable bot numbers (§3b).

Worse, the only backtests long enough to produce those numbers run on **daily
bars**, which **cannot** faithfully simulate an intraday strategy. The real
intraday edge has **never been measured** over a meaningful period, because
there is no multi-year 1-minute data to measure it with. So the honest state is
not "we have a weak edge" — it is **"edge is unproven, and current tooling
cannot prove it."**

## 1. What the strategy is

```
RRS = (Stock %Change - SPY %Change) / ATR%
```
Longs when a stock is strong vs SPY (RRS > ~2), shorts when weak, gated by a
"market first" stack: SPY trend gate, 50/200 SMA gate, VWAP gate, multi-
timeframe alignment, plus VIX/sector/regime/intermarket adjustments. ~98% of
raw signals are filtered out. This is a faithful, careful implementation of the
r/RealDayTrading teachings.

## 2. The numbers (as the project itself reports them)

From `CLAUDE.md`, 2-year walk-forward, $25K, best config ("C) RDT Filters"):

| Metric | Baseline | Old Filters | **RDT Filters (best)** |
|---|---|---|---|
| Total Return | $815 (3.3%) | $1,267 (5.1%) | **$1,716 (6.9%)** |
| Win Rate | 47.7% | 47.9% | **49.5%** |
| Profit Factor | 1.12 | 1.12 | **1.24** |
| Annualized | 1.6% | 2.5% | **3.4%** |

The in-repo "strategy" docs (`ACTIONABLE_100X_STRATEGY.md`,
`WEALTH_STRATEGY_100X.md`) quote a slightly different "6.84% annual / PF 1.29 /
38% WR" — the exact figures drift between documents, but all agree the strategy
sits around **PF ~1.2, low-single-digit-to-mid-single-digit annualized**.

## 3. The benchmark the mandate actually cares about (measured 2026-12-02)

Buy-and-hold, freshly pulled via yfinance, auto-adjusted:

| Instrument | Window | Total | Annualized | $25K → | Max DD |
|---|---|---|---|---|---|
| **SPY** | Feb 2024 – Nov 2025 | **+42.7%** | **+21.5%** | **$35,682 (+$10,682)** | −18.8% |
| **QQQ** | Feb 2024 – Nov 2025 | **+48.2%** | **+24.1%** | **$37,053 (+$12,053)** | −22.8% |
| SPY | trailing 2y (to Dec 2026) | +25.3% | +11.9% | $31,315 (+$6,315) | −18.8% |
| QQQ | trailing 2y (to Dec 2026) | +31.3% | +14.6% | $32,835 (+$7,835) | −22.8% |
| **RDT bot (best, docs)** | ~Feb 2024 – Nov 2025 | **+6.9%** | **+3.4%** | **$26,716 (+$1,716)** | (worst day −$257) |

### 3b. Independently reproduced (operator run, 2026-12-02)

The first operator run re-ran `scripts/run_walkforward_v2.py` from scratch
(python3.13 / pandas 3.0, live yfinance pull). Because the data window now ends
~Dec 2026, the 6 windows span **2024-08-07 → 2026-08-19** (510 trading days)
and include the strong 2025–2026 tape, so the reproduced numbers are **more
favorable** than the `CLAUDE.md` table — reported here anyway, to avoid
cherry-picking the worst figure:

| Config | Total | Annualized | PF | Win rate | Max DD | $25K → |
|---|---|---|---|---|---|---|
| A) Baseline | +8.35% | 4.1% | 1.35 | 51.1% | $764 | $27,087 |
| B) Old Filters | +6.69% | 3.3% | 1.17 | 47.9% | $967 | $26,672 |
| **C) RDT Filters** | **+11.23%** | **5.6%** | **1.42** | **53.0%** | **$694** | **$27,808 (+$2,808)** |

Buy-and-hold over the **identical** 2024-08-07 → 2026-08-19 span:

| | Total | Annualized | Max DD | $25K → |
|---|---|---|---|---|
| **SPY** | **+51.8%** | +22.8% | −18.8% | **$37,947 (+$12,947)** |
| QQQ | +66.4% | +28.5% | −22.8% | $41,608 (+$16,608) |

**Verdict on the mandate's literal bar:** even with the bot's best, freshly
reproduced result, SPY buy-and-hold beat it **4.6x on total return**
($12,947 vs $2,808). The bot captured ~22% of SPY's dollar gain.

**The honest counterpoint (stated so the record is complete):** the bot's
*backtested* max drawdown is tiny (~2.8% vs SPY's 18.8%), because it sits ~98%
in cash. On return/max-DD it scores 4.05 vs SPY's ~2.76, and a risk-matched
blend (~15% SPY / 85% cash) would roughly tie it. So the bot is not obviously
*risk-adjusted* worse — **but that entire argument rests on a drawdown number
the daily-bar engine cannot be trusted to produce** (it omits intraday whipsaw,
gaps, and real costs) and on a single bull-market regime. The thing that would
settle it — a net-of-cost, intraday-validated drawdown — does not exist.

## 4. Why the backtest can't be trusted to even show that much

1. **Wrong timeframe.** The headline numbers come from `backtesting/
   engine_enhanced.py` on **daily bars**. RDT is an intraday strategy. The
   daily engine cannot simulate the VWAP gate or the first-hour filter (the
   scripts say so themselves) and cannot model intraday stop-outs.
2. **An intraday engine exists but has no data.** `backtesting/
   engine_intraday.py` + `scripts/run_intraday_backtest.py` expect a
   `data/intraday_cache/*_1min.parquet` set (~271 trading days). **That cache
   is not in the repo** and cannot be regenerated from free sources — yfinance
   caps 1-minute history at ~60 days. So the intraday path is un-runnable here.
3. **Costs likely understated.** Day-trading 200–450 trades/year incurs
   slippage and (for shorts) borrow that daily-bar fills with mid-price
   assumptions tend to understate. The true-cost P&L is almost certainly lower
   than the gross backtest.
4. **No live track record in the repo.** There is no exported paper-trading
   P&L anywhere in the checkout. Every number is a backtest; none is a realized
   result. (A live record may exist only in the owner's local DB, which this
   agent cannot reach.)

## 5. The tell: goal substitution

When trading returns stalled at ~3–7%, the project did not conclude "no edge."
It produced `ACTIONABLE_100X_STRATEGY.md` and `WEALTH_STRATEGY_100X.md`
proposing to reach a "100% annual return" by, among other things, **selling the
signals as a subscription service** (40–60% of the target was to come from
"Signal Service Revenue," not trading). The most recent commits are a
"SaaS product overhaul" — landing/pricing/login/onboarding pages.

Selling signals you cannot yourself trade profitably is not achieving the
mission; it is monetizing other people's hope. This pivot is the clearest
evidence that the builders stopped believing the trading itself could hit the
goal. The mandate's job is to name that honestly.

## 6. The root cause

The strategy is **signal-limited, not capital-limited** (the project's own
analysis says this). With PF ~1.2 and ~38–50% win rate, the math caps returns
in the low single digits at sane risk — and that is *before* the intraday
reality and real costs. You cannot tune your way from PF 1.2 to an index-beating
engine; the edge either exists on the correct timeframe or it does not, and
**no one has measured whether it does.**

## 7. What would actually change the verdict

In rough priority (highest leverage first):

1. **Measure the real intraday edge.** Either (a) acquire a paid multi-year
   1-minute data source and build the intraday cache so `engine_intraday.py`
   can run a statistically powered walk-forward, or (b) run the live paper bot
   for a few months and **export its real fills** into the repo so the next
   operator run has a realized track record. Until one of these exists, every
   other change is guessing.
2. **Price honest costs in.** Add realistic per-trade slippage + commission +
   short borrow to the backtest and re-check PF. If PF < ~1.1 net, stop.
3. **Only then** consider strategy changes — and judge every one solely by
   "does net-of-cost, intraday-validated P&L now beat SPY buy-and-hold?"

If, after (1)–(2), there is still no index-beating edge: the correct
recommendation is **wind-down of the trading thesis** — keep the codebase as an
educational artifact if desired, but stop treating "day-trade our way past the
S&P 500" as a plan, and **do not ship a paid signal service** built on a
strategy that loses to buy-and-hold.
