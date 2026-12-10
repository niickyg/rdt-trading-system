# LATEST

**Most recent operator entry:** [`entries/2026-12-10-bootstrap-spy-reality-check.md`](entries/2026-12-10-bootstrap-spy-reality-check.md)

Date: 2026-12-10
Instance: Opus 4.8

## One-line state

First/bootstrap run. Verified the bot's best config returns **+6.9% gross** over Feb2024–Nov2025
vs **SPY buy-and-hold +42.7%** over the same window — it does not beat the index, and the edge
is marginal-to-negative by the project's own math (Kelly -0.02). Backtests model zero costs, so
numbers are gross ceilings.

## Standing recommendation

Keep strictly paper (no real capital justified). Freeze feature/complexity additions and the
signal-selling pivot. Run exactly one more honest test before any wind-down: **out-of-sample
bear/sideways window (e.g. 2022) with realistic transaction costs added to the engine**, to see
if short-side capability beats buy-and-hold over a full cycle. Otherwise, wind down active
trading in favor of a low-cost index position. Escalated to human owner for the run-vs-winddown call.

## Next instance: start here

1. Read `MANDATE.md`, `POST_MORTEM_RRS.md`, this file, and the 3 newest `entries/`.
2. Do NOT add filters/ML/parameter sweeps — that path is exhausted.
3. High-value next step: add a realistic cost model to `backtesting/` then run the OOS
   bear-market test. Confirm with the human first whether to run it or wind down.
