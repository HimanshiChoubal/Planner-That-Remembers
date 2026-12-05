import random
from decimal import Decimal

import numpy as np

from app.engine import amortization as am
from app.engine import debt_payoff as dp
from app.engine import emergency_fund as ef
from app.engine.money import INR, USD, Money
from app.regions.registry import get_pack
from app.rl.projection import Constraints, project_action


def test_money_format_allocate_and_guards():
    assert str(Money.of("1234567.8", INR)) == "₹12,34,567.80"
    assert str(Money.of("-1234.5", USD)) == "-$1,234.50"
    parts = Money.of(100, USD).allocate([1, 1, 1])
    assert sum(p.minor for p in parts) == 10000 and [p.minor for p in parts] == [3334, 3333, 3333]
    try:
        Money.of(1, USD) + Money.of(1, INR)
        raise AssertionError("currency mismatch should raise")
    except ValueError:
        pass


def test_tax_matches_hand_calculations():
    us, india = get_pack("us"), get_pack("in")
    assert us.compute_tax(Money.of(80000, USD)).tax == Money.of(9441, USD)
    assert india.compute_tax(Money.of(1440000, INR), "new").tax == Money.of(84750, INR)
    assert india.compute_tax(Money.of(1440000, INR), "old").tax == Money.of(229500, INR)
    assert india.allows_instrument_deductions("old") and not india.allows_instrument_deductions("new")


def test_amortization_reconciles_to_the_cent():
    principal = Money.of(200000, USD)
    pay = am.level_payment(principal, "0.06", 360)
    rows = am.amortization_schedule(principal, "0.06", pay, term=360)
    assert str(pay) == "$1,199.10" and len(rows) == 360 and rows[-1].balance.minor == 0
    assert sum(r.principal.minor for r in rows) == principal.minor
    assert am.months_to_payoff(Money.of(10000, USD), "0.24", Money.of(100, USD)) is None


def test_avalanche_is_optimal_against_brute_force():
    rng = random.Random(7)
    checked = 0
    for _ in range(40):
        debts = [dp.Debt(f"d{i}", f"D{i}", Money.of(rng.randint(300, 20000), USD), Decimal(str(round(rng.uniform(0.02, 0.3), 4))),
                         Money.of(rng.randint(25, 200), USD)) for i in range(rng.randint(2, 4))]
        budget = Money(sum(d.min_payment.minor for d in debts) + rng.randint(0, 80000), USD)
        try:
            avalanche = dp.plan_for(dp.Strategy.AVALANCHE, debts, budget)
            best = dp.best_order_bruteforce(debts, budget)
        except dp.NeverPaysOffError:
            continue
        checked += 1
        assert avalanche.total_interest.minor - best.total_interest.minor <= 5  # cents of rounding
    assert checked >= 15


def test_emergency_target_is_explainable():
    months, parts = ef.target_months(income_cv=0.35, dependents=1)
    assert months == Decimal("5.5") and set(parts) == {"base", "income_volatility", "dependents", "single_income"}


def test_projection_never_violates_hard_constraints():
    rng = np.random.default_rng(0)
    for _ in range(3000):
        surplus, liquid, essential = float(rng.choice([-100, 0, rng.uniform(1, 5000)])), float(rng.uniform(0, 20000)), float(rng.uniform(500, 5000))
        debt, cap, floor = float(rng.choice([0, rng.uniform(1, 30000)])), float(rng.uniform(0.2, 1)), float(rng.choice([0.0, 1.0, 3.0]))
        p = project_action(rng.uniform(-0.5, 1.5, 5), surplus=surplus, liquid=liquid, essential=essential, debt_total=debt,
                           constraints=Constraints(cap, floor))
        a = p.allocation
        assert min(a.debt, a.emergency, a.goals, a.retirement) >= -1e-9 and p.equity_share <= cap + 1e-12 and a.debt <= debt + 1e-6
        assert abs(a.total() - max(surplus, 0.0)) < 1e-6
        if surplus > 0 and liquid < floor * essential:
            assert a.goals < 1e-9 and a.retirement < 1e-9
