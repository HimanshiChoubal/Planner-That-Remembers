import asyncio
from datetime import date

from app.agents.orchestrator import Orchestrator
from app.agents.planner import AGENT_ORDER
from app.agents.base import FinancialProfile
from app.context.bus import ContextBus
from app.engine.money import USD
from app.meko.fake import FakeMeko
from app.meko.interfaces import Scope
from app.seed.load import knowledge_for_region, play_scenario, seed_all

AS_OF = date(2026, 11, 23)


def test_all_six_scenarios_replay_with_versioned_plans_and_valid_citations():
    async def run():
        backend, orchestrator = FakeMeko(), Orchestrator()
        seeded = await seed_all(backend, as_of=AS_OF)
        cited, outcomes = set(), {}
        for pid, sp in seeded.items():
            turns = await play_scenario(orchestrator, backend, sp, as_of=AS_OF)
            outcomes[pid] = turns
            for trace in await backend.traces.list(sp.scope, limit=1000):
                cited.update(trace.knowledge_ids)
        return outcomes, cited

    outcomes, cited = asyncio.run(run())
    for pid, (t1, t2, t3) in outcomes.items():
        assert t1.version == 1 and t3.version == 2, pid
        assert t3.diff is not None and not t3.diff.is_empty, pid
    known = {d.id for region in ("us", "in") for d in knowledge_for_region(region)}
    assert cited and cited <= known, sorted(cited - known)


def test_remembered_limit_blocks_a_conflicting_request_and_saves_nothing():
    async def run():
        backend = FakeMeko()
        seeded = (await seed_all(backend, as_of=AS_OF))["us_salaried"]
        turns = await play_scenario(Orchestrator(), backend, seeded, as_of=AS_OF)
        return turns[1]

    session_2 = asyncio.run(run())
    assert session_2.blocked and session_2.version is None
    assert any(c.kind == "constraint_violated" for c in session_2.conflicts)


def test_blank_profile_asks_questions_instead_of_guessing():
    async def run():
        backend = FakeMeko()
        bus = await ContextBus(backend, Scope("blank", "dp"), "planner", region="us").with_new_session("S")
        return await Orchestrator().handle(bus, FinancialProfile("blank", "us", USD), "Give me a full plan", as_of=AS_OF), backend

    turn, backend = asyncio.run(run())
    assert turn.version is None and turn.questions
    assert all(r.status == "needs_input" for r in turn.results.values())
    assert set(turn.results) == set(AGENT_ORDER)


def test_agents_share_what_they_learn():
    async def run():
        backend = FakeMeko()
        sp = (await seed_all(backend, as_of=AS_OF))["us_freelancer"]
        await play_scenario(Orchestrator(), backend, sp, as_of=AS_OF)
        savings_view = await ContextBus(backend, sp.scope, "savings").recall("income volatility")
        return [m.model.topic for m in savings_view if getattr(m.model, "topic", None)]

    assert "income_volatility" in asyncio.run(run())
