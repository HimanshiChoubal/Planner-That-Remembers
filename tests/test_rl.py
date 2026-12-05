import dataclasses
from datetime import date

import numpy as np
from gymnasium.utils.env_checker import check_env

from app.rl.baselines import BASELINES, run_episode, waterfall
from app.rl.env import HouseholdEnv
from app.rl.evaluate import persona_households
from app.rl.policy import MLPPolicy, load_or_fallback
from app.rl.train import sample_household

PARAMS = persona_households(date(2026, 11, 23))["us_student_debt"]


def test_environment_conforms_and_is_reproducible():
    check_env(HouseholdEnv(PARAMS), skip_render_check=True)
    a = run_episode(HouseholdEnv(PARAMS), BASELINES["waterfall"], seed=3)
    assert a == run_episode(HouseholdEnv(PARAMS), BASELINES["waterfall"], seed=3)


def test_reward_is_scale_invariant():
    k = 83.0
    scaled = dataclasses.replace(
        PARAMS, income=PARAMS.income * k, expenses=PARAMS.expenses * k, essential=PARAMS.essential * k, liquid=PARAMS.liquid * k,
        retirement=PARAMS.retirement * k,
        debts=tuple(dataclasses.replace(d, balance=d.balance * k, min_payment=d.min_payment * k) for d in PARAMS.debts),
        goals=tuple(dataclasses.replace(g, target=g.target * k, saved=g.saved * k) for g in PARAMS.goals))
    a, b = run_episode(HouseholdEnv(PARAMS), waterfall, seed=5), run_episode(HouseholdEnv(scaled), waterfall, seed=5)
    assert abs(a.total_reward - b.total_reward) < 1e-8


def test_equity_cap_is_enforced_whatever_the_policy_asks():
    env = HouseholdEnv(dataclasses.replace(PARAMS, max_equity=0.4), random_events=False)
    env.reset(seed=0)
    done = False
    while not done:
        _, _, done, _, info = env.step(np.array([0, 0.2, 0.4, 0.4, 1.0], dtype=np.float32))
        assert info["equity_share"] <= 0.4 + 1e-9


def test_residual_policy_starts_at_the_waterfall_and_fallback_works(tmp_path):
    rng = np.random.default_rng(0)
    policy = MLPPolicy.random((32, 32), rng, 0.1, residual=True)
    env = HouseholdEnv(sample_household(rng))
    env.reset(seed=0)
    assert np.allclose(policy(env), waterfall(env))
    path = tmp_path / "p.npz"
    policy.save(path)
    assert load_or_fallback(path)[1] is True and load_or_fallback(tmp_path / "missing.npz")[1] is False
