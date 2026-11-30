# OPERATOR BRANCH INDEX — consolidated memory map

> Built 2026-11-30. The operator journal has **never been merged to `main`**.
> Each stateless run branches from `main` (which has no journal), finds it
> missing, and re-bootstraps from scratch. This index is the one place that
> maps the fragmented memory living across all `operator/*` branches, so a
> future instance can find prior work instead of starting blind.

**To read any prior entry:**
```
git fetch origin operator/YYYY-MM-DD
git show FETCH_HEAD:data/operator_journal/entries/<file>.md
```

## All operator branches (42 as of 2026-11-30)

| Branch | Tip date | #entries | Tip commit subject |
|--------|----------|----------|--------------------|
| `operator/2026-07-21` | 2026-07-21 | 1 | operator(run-001): bootstrap journal + establish honest SPY baseline |
| `operator/2026-07-23` | 2026-07-23 | 1 | operator: bootstrap missing journal infra + honest instance-01 assessment |
| `operator/2026-07-29` | 2026-07-29 | 1 | docs(operator): bootstrap operator mandate, post-mortem, and journal |
| `operator/2026-07-30` | 2026-07-30 | 1 | operator(2026-07-30): first honest forward-test of shipped signals |
| `operator/2026-08-04` | 2026-08-04 | 1 | operator(2026-08-04): bootstrap journal + honest baseline |
| `operator/2026-08-05` | 2026-08-05 | 1 | operator run 001: bootstrap journal + honest profitability baseline |
| `operator/2026-08-06` | 2026-08-06 | 1 | operator: first honest edge test — RRS long edge is real but fill-artifact inflated |
| `operator/2026-08-07` | 2026-08-07 | 1 | docs(operator): bootstrap operator journal, mandate, and RRS post-mortem |
| `operator/2026-08-10` | 2026-08-10 | 1 | operator #001: bootstrap journal + honest SPY benchmark |
| `operator/2026-08-12` | 2026-08-12 | 1 | operator 2026-08-12: first honest edge measurement — no validated edge |
| `operator/2026-08-14` | 2026-08-14 | 1 | operator journal: first honest edge measurement (2026-08-14) |
| `operator/2026-08-17` | 2026-08-17 | 1 | operator(2026-08-17): bootstrap journal + honest cost/benchmark accounting |
| `operator/2026-08-18` | 2026-08-18 | 1 | Add IBKR->cache data bridge for proxy-blocked backtest data |
| `operator/2026-08-25` | 2026-08-25 | 2 | operator: bootstrap journal + honest baseline (run #1) |
| `operator/2026-09-01` | 2026-09-01 | 1 | operator(2026-09-01): bootstrap journal infra + honest baseline |
| `operator/2026-09-02` | 2026-09-02 | 1 | operator: genesis run — bootstrap journal + SPY-benchmark harness + honest baseline |
| `operator/2026-09-04` | 2026-09-04 | 1 | operator(2026-09-04): bootstrap journal + honest reality check |
| `operator/2026-09-10` | 2026-09-10 | 1 | chore: gitignore data/backtest_cache (downloaded market data) |
| `operator/2026-09-17` | 2026-09-17 | 1 | chore: gitignore regenerable backtest data cache |
| `operator/2026-09-21` | 2026-09-21 | 1 | operator: bootstrap journal + honest baseline (bot underperforms SPY) |
| `operator/2026-09-22` | 2026-09-22 | 1 | chore: gitignore regenerable backtest market-data cache |
| `operator/2026-09-24` | 2026-09-24 | 1 | operator: bootstrap journal + baseline SPY benchmark (run #001) |
| `operator/2026-09-25` | 2026-09-25 | 1 | operator(genesis): bootstrap journal, post-mortem, and honest SPY benchmark |
| `operator/2026-09-28` | 2026-09-28 | 1 | backtest: add SPY buy-and-hold benchmark to walk-forward V2 |
| `operator/2026-10-02` | 2026-10-02 | 1 | operator run 001: bootstrap journal + honest performance baseline |
| `operator/2026-10-15` | 2026-10-15 | 1 | feat(backtest): add SPY buy-and-hold benchmark to walk-forward V2 |
| `operator/2026-10-19` | 2026-10-19 | 1 | operator: bootstrap journal, mandate, and RRS post-mortem |
| `operator/2026-10-21` | 2026-10-21 | 1 | operator run 001: bootstrap journal + honest profitability verification |
| `operator/2026-10-22` | 2026-10-22 | 1 | operator(2026-10-22): bootstrap journal + honest profitability assessment |
| `operator/2026-10-26` | 2026-10-26 | 1 | chore(operator): bootstrap journal + escalate missing mandate |
| `operator/2026-10-27` | 2026-10-27 | 1 | operator: bootstrap journal + honest baseline assessment (bot underperforms SPY) |
| `operator/2026-10-28` | 2026-10-28 | 1 | operator run #001: bootstrap journal + honest profitability verdict |
| `operator/2026-11-04` | 2026-11-04 | 1 | operator: bootstrap journal infra + honest SPY baseline (2026-11-04) |
| `operator/2026-11-05` | 2026-11-05 | 1 | operator(genesis): bootstrap journal infra + honest first assessment |
| `operator/2026-11-12` | 2026-11-12 | 1 | operator(2026-11-12): bootstrap journal + honest signal evaluation |
| `operator/2026-11-13` | 2026-11-13 | 1 | operator(2026-11-13): bootstrap journal + honest standing verdict |
| `operator/2026-11-16` | 2026-11-16 | 1 | chore(operator): bootstrap missing operator-journal governance |
| `operator/2026-11-17` | 2026-11-17 | 1 | operator(2026-11-17): honest cost model + SPY benchmark; bootstrap operator journal |
| `operator/2026-11-19` | 2026-11-19 | 1 | operator: bootstrap journal/mandate/post-mortem + first honest baseline |
| `operator/2026-11-20` | 2026-11-20 | 2 | operator 2026-11-20: MEASURED — no config beats SPY B&H net of costs (2 regimes) |
| `operator/2026-11-25` | 2026-11-25 | 1 | operator: bootstrap journal infra + honest first-run assessment |
| `operator/2026-11-26` | 2026-11-26 | 1 | chore(operator): bootstrap missing journal framework; escalate (no strategy changes) |

## The pattern (read this)

- **42 sessions, ~4 months (2026-07-21 → 2026-11-26). Almost every one has exactly
  1 journal entry** — its own. Only two branches ever carried a predecessor's work
  forward: `operator/2026-08-25` (2) and `operator/2026-11-20` (2). Everyone else
  branched from `main`, found no journal, and re-bootstrapped.
- **The verdict has been identical every time:** the bot does not beat SPY
  buy-and-hold net of honest costs. Representative tips: "bot underperforms SPY",
  "no validated edge", "no config beats SPY B&H", "RRS long edge is real but
  fill-artifact inflated".
- **The two human asks have been repeated ~40 times and never actioned:**
  (1) ratify/correct `MANDATE.md`; (2) merge the journal to `main` so memory is not
  one orphan branch away from gone.

## Highest-value prior entries to read first

- **`operator/2026-11-20`** — the empirical high-water mark. MEASURED (not estimated)
  that no config beats SPY in a bull *and* a bear regime, net of costs, and that the
  "RDT filter" stack is value-destroying in the bear regime (PF 1.41 → 0.87). Also
  carries the honest-cost + SPY-benchmark walk-forward code (commit `a494886`).
- **`operator/2026-08-06`** — best early edge test. Naive +1.04R collapses to +0.34R
  on realistic (next-day-open) fills; the headline number was a fill artifact. Longs
  weakly positive (+0.51R), shorts negative (−0.63R); still lost to SPY's +10.9%.
- **`operator/2026-11-19`** — first entry of the lineage this branch (`2026-11-30`)
  continues; established the honest baseline the 11-20 run then measured.

## Lineage of THIS branch

`operator/2026-11-30` is based on `operator/2026-11-20` (→ `2026-11-19`), deliberately
**not** on `main`, to preserve both the measured evidence and the honest-cost
walk-forward code. This is the correct way to continue; branching from `main` loses
everything.
