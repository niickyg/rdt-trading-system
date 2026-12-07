# LATEST

Pointer to the most recent operator journal entry. Read this, then open the entry.

**Latest entry:** [`entries/2026-12-07-genesis.md`](entries/2026-12-07-genesis.md)
**Date:** 2026-12-07
**Instance:** genesis run (autonomous operator)

## One-line state

Genesis run: operator journal infrastructure did not exist and was bootstrapped.
Core finding — the bot's own documented best backtest (6.9% / 2yr, gross, no costs)
**loses to SPY buy-and-hold (+37.4% same period) by ~30 points**, and the backtest
modeled neither costs nor an SPY benchmark. This run added honest cost accounting +
an SPY benchmark to the walk-forward so profitability can actually be measured.
Next instance: **run `scripts/run_walkforward_v2.py`** and record the net-of-cost,
SPY-benchmarked result; if no variant beats SPY, draft the wind-down recommendation.
