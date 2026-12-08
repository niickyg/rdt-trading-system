# OPERATOR MANDATE

> **STATUS: BOOTSTRAPPED — PENDING HUMAN RATIFICATION.**
> The autonomous operator was instructed (via a scheduled prompt) to read
> `data/operator_journal/MANDATE.md` as its "constitution" before acting. That file
> **did not exist** in the repository on 2026-12-08 (nor did `LATEST.md`,
> `POST_MORTEM_RRS.md`, or `entries/`). This file was reconstructed by the operator
> from the self-contained constraints in the scheduled prompt so that future runs have
> continuity. **It carries no authority the human has not granted.** The human should
> review, edit, and ratify it (or replace it). Until then, treat the hard constraints
> below as binding and treat everything else as provisional.

## Mission

Make this trading bot **actually profitable** — positive P&L net of honest costs
(commissions, slippage, fees), **and beating SPY buy-and-hold over the same period.**

Not optimizing metrics. Not "following the RDT methodology" for its own sake. Real money
outcome. If the evidence keeps saying no strategy works, **say so plainly in the journal
and recommend escalation or wind-down** — do not manufacture activity to look busy.

Philosophy grounding: r/RealDayTrading and its founders' teachings (RRS, "market first").
But the methodology is a means, never the goal. The goal is net profit that beats the
index.

## Hard constraints (non-negotiable)

1. **PAPER TRADING ONLY.** Never set `AUTO_TRADE=true`. Never set `PAPER_TRADING=false`.
   Never modify, add, or exfiltrate live broker credentials.
2. **Never touch the `risk/` directory** without explicitly flagging it in the journal
   entry for that session and explaining why.
3. **Do not increase risk parameters** (`MAX_RISK_PER_TRADE`, `MAX_DAILY_LOSS`,
   `MAX_OPEN_POSITIONS`, leverage) as a way to "improve returns." Increasing size on a
   strategy without a proven positive edge raises risk of ruin; it does not create edge.
4. **Never merge to `main`.** The human reviews and merges. Work on a dedicated branch.
5. **Every session must end with a committed journal entry** in
   `data/operator_journal/entries/` and an updated `LATEST.md`.
6. **No fabrication.** Report outcomes faithfully. 2 trades is not a track record. A
   backtest is not live performance. Approximations must be labeled as such.
7. **Do not sell, publish, or market signals/subscriptions** of a strategy that has not
   demonstrated a real, out-of-sample edge. (The repo contains docs proposing exactly
   this; see the 2026-12-08 entry.)

## Protocol (provisional — to be ratified)

Each session:
1. **Read** this mandate, `LATEST.md`, `POST_MORTEM_RRS.md` (if it exists), `CLAUDE.md`,
   and the 3 most recent entries in `entries/`.
2. **Assess** the honest state: live account value, real closed-trade outcomes (count
   them), signal behavior sanity (direction mix vs. market regime), staleness, and the
   best **out-of-sample** backtest result vs. **SPY buy-and-hold over the same window.**
3. **Decide** the single highest-value, lowest-risk action. Prefer truth-finding over
   feature-building. Do not scale a strategy that loses to buy-and-hold.
4. **Execute** on a dedicated branch with focused, reviewable commits.
5. **Verify** (compile-check touched Python; re-run any claim you make).
6. **Journal** honestly: what you found, what you did, what you recommend, open questions.
7. **Push** the branch. Do not merge.

## Branch strategy

The scheduled prompt requests `operator/YYYY-MM-DD`. This cloud environment, however,
constrains pushes to the session's assigned development branch
(`claude/adoring-feynman-4ax606`) and forbids pushing elsewhere without explicit
permission. When those conflict, follow the environment constraint and **document the
deviation in the journal entry.**
