# The Planner That Remembers

A multi-agent financial planner for the Meko "Challenge 05" brief. Specialist agents (budget, debt,
savings, goals, tax, retirement, risk) share one financial context, remember the person across
sessions, replan when a life event happens, and explain every recommendation by pointing at the
memories and rules behind it. A what-if simulator shows outcomes as ranges.

> Education and demonstration only. Synthetic data. Not financial advice.

## What is built

| Area | Status |
|---|---|
| Deterministic engines: money, tax (US + India, simplified synthetic rules), amortization, debt payoff, emergency fund, Monte Carlo goals and retirement, forecasting, categorization, anomaly detection | Done, tested |
| Seven agents, orchestrator, plan versioning and diffs, conflict detection, ask-before-guess gaps | Done, tested |
| Typed memory (private to shared promotion), knowledge docs, decision traces, conversations, versioned artifacts | Done against an **in-memory fake** of Meko |
| Auth (bcrypt, JWT cookie), per-user isolation, advisor access, guest demo personas | Done, tested on SQLite |
| Web UI (overview, chat, what-if, memory, history, profile, Why? drawer) | Done, tested in a simulated DOM; **not visually reviewed in a browser** |
| Household simulator for what-if scenarios | Done, tested |
| **Real Meko client** | **Not built**: it needs Meko's MCP/REST docs. Everything Meko-specific lives in `app/meko/` behind `interfaces.py`, so only that folder and `deps.get_backend` change. |

## Quick start

```bash
python -m venv .venv && source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e ".[dev]"
cp .env.example .env                                      # defaults to SQLite
uvicorn app.main:app --reload                             # http://localhost:8000
pytest                                                    # 19 tests
```

Docker with Postgres (not tested in the build environment): `JWT_SECRET=$(openssl rand -hex 32) docker compose up --build`.

## Demo script (about 3 minutes)

Open the app, choose **Try a demo**, pick a persona. Six personas (3 US, 3 India) each have a scripted story:

1. **Session 1, "Give me a full plan"**: plan v1 from remembered goals and limits. Open **Why?** on a recommendation to see the memories and rules behind it.
2. **Session 2, memory check**: e.g. Jordan asks to put 85% in stocks and is blocked by the 70% limit remembered earlier; Sam's "all in on crypto" warns against the remembered rule.
3. **Session 3, life event** (Chat, "Add event"): plan v2. Open **History** to compare v1 and v2.
4. **What-if**: run "Lose your job in month 12" and read the range chart.
5. **Memory**: see what each agent learned and shared (for example income volatility discovered by the budget agent, reused by savings, goals and retirement).

## Honest evaluation notes

* Simulation results use synthetic assumptions. Tax and retirement rules are simplified illustrations, not real law.
* The what-if planner compares **rule-based strategies** in a simulator. A reinforcement-learning policy was trained (evolution strategies, numpy) and **did not beat the rule-based priority waterfall** on held-out households (see `docs/evaluation.md`), so no learned policy is shipped as the default. The code, evaluation harness and fallback remain in `app/rl/`.
* The categorizer's accuracy on unseen merchants is low by design; it flags low-confidence cases for the user to confirm and learns from corrections.
* Forecast intervals are calibrated by backtest: about 80% coverage for non-seasonal series, about 77% for seasonal ones.

## Layout

```
app/
  engine/    pure Python finance math (money, tax, debt, forecasts, Monte Carlo, ...)
  regions/   US and India packs (currency, tax rules, instruments, merchants, knowledge docs)
  context/   typed memory, ContextBus (agents' only I/O), conflicts, gaps
  meko/      backend interfaces + in-memory fake (real client goes here)
  agents/    seven agents, router, planner (plan + diff), orchestrator
  rl/        household simulator, projection (hard constraints), baselines, training, evaluation
  seed/      personas, synthetic data generator, scripted scenarios, knowledge docs
  db/ auth/  SQLAlchemy models, bcrypt + JWT, endpoints
  web/       service layer, JSON API, what-if, templates, static assets
tests/       pytest suite
scripts/     train_rl.py, eval_report.py
```

## Known limits and next steps

* Wire the real Meko client (memory, knowledge, artifacts, conversations, traces, context search).
* Add Alembic migrations, login rate limiting and lockout, and run the suite against Postgres.
* Review the UI visually on desktop and mobile; add a token/cost comparison view once real Meko traces exist.
* Free-text user rules (for example "no aggressive investing") can only be flagged for confirmation; numeric limits are enforced exactly.
