from datetime import date

from tests.conftest import register


def test_auth_flow_and_error_hygiene(client):
    register(client, "auth@example.com")
    assert client.get("/auth/me").json()["email"] == "auth@example.com"
    assert client.post("/auth/register", json={"email": "AUTH@example.com", "password": "correct-horse", "display_name": "x"}).status_code == 409
    assert client.post("/auth/register", json={"email": "b@example.com", "password": "short", "display_name": "B"}).status_code == 422
    client.post("/auth/logout")
    assert client.get("/auth/me").status_code == 401
    wrong = client.post("/auth/login", json={"email": "auth@example.com", "password": "wrong-password"})
    unknown = client.post("/auth/login", json={"email": "ghost@example.com", "password": "wrong-password"})
    assert wrong.status_code == unknown.status_code == 401 and wrong.json() == unknown.json()


def test_full_user_journey_with_why_memory_and_life_event(client):
    register(client, "journey@example.com")
    assert client.post("/api/chat", json={"text": "Give me a full plan"}).json()["version"] is None  # blank profile: asks first
    assert client.put("/api/profile", json={
        "age": 34, "retirement_age": 65, "monthly_gross_income": "6000", "monthly_expenses": "4300",
        "monthly_essential_expenses": "3000", "tax_regime": "standard", "insurance_covered": True,
        "assets": [{"name": "Savings", "kind": "savings", "value": "5000"}, {"name": "401k", "kind": "retirement", "value": "30000"}],
        "debts": [{"name": "Card", "balance": "3000", "apr": "0.2199", "min_payment": "100"}]}).status_code == 200
    assert client.post("/api/memories", json={"kind": "risk_profile", "tolerance": "medium", "max_equity_share": 0.6}).status_code == 201
    assert client.post("/api/memories", json={"kind": "constraint", "description": "No more than 40% in equities", "subject": "investing", "max_value": 0.4}).status_code == 201
    assert client.post("/api/memories", json={"kind": "goal", "name": "House", "target": "30000", "deadline": f"{date.today().year + 4}-06-01"}).status_code == 201

    first = client.post("/api/chat", json={"text": "Give me a full plan"}).json()
    assert first["version"] == 1 and first["recommendations"]
    assert client.post("/api/chat", json={"text": "Put 80% of my savings into stocks"}).json()["blocked"] is True

    why = client.get(f"/api/why/{first['recommendations'][0]['trace_id']}").json()
    assert why["reasoning"] and "memories" in why and client.get("/api/why/nope").status_code == 404

    event = {"event": "baby", "monthly_expense_delta": "900", "one_off_amount": "2000"}
    second = client.post("/api/chat", json={"text": "We're having a baby", "life_event": event}).json()
    assert second["version"] == 2 and second["diff"]["changes"]
    assert client.get("/api/profile").json()["dependents"] == 1  # the change persists for later sessions
    assert len(client.get("/api/plan/versions").json()) == 2 and client.get("/api/plan/diff?old=1&new=2").json()["changes"]


def test_users_cannot_see_each_others_context(client, app):
    from fastapi.testclient import TestClient

    register(client, "owner@example.com")
    client.put("/api/profile", json={"monthly_gross_income": "5000", "monthly_expenses": "3000", "monthly_essential_expenses": "2000",
                                     "age": 30, "retirement_age": 65, "assets": [{"name": "S", "kind": "savings", "value": "1000"}], "debts": []})
    plan = client.post("/api/chat", json={"text": "Give me a full plan"}).json()
    trace_id = plan["recommendations"][0]["trace_id"] if plan["recommendations"] else None
    other = TestClient(app)
    register(other, "stranger@example.com")
    assert other.get("/api/plan").status_code == 404
    assert other.get("/api/memories").json()["private"] == []
    if trace_id:
        assert other.get(f"/api/why/{trace_id}").status_code == 404
    assert other.get("/api/advisor/clients").status_code == 403
    assert TestClient(app).get("/api/plan").status_code == 401


def test_pages_and_security_headers(client):
    login = client.get("/login")
    assert login.status_code == 200 and "script-src 'self'" in login.headers["content-security-policy"]
    assert client.get("/app", follow_redirects=False).status_code == 303
    assert client.post("/auth/guest", json={"persona_id": "in_family"}).status_code == 200
    assert client.get("/app").status_code == 200 and client.get("/static/app.js").status_code == 200


def test_whatif_shows_a_job_loss_hurts(client):
    client.post("/auth/guest", json={"persona_id": "us_salaried"})
    result = client.post("/api/whatif", json={"scenarios": ["job_loss"], "episodes": 8}).json()
    waterfall = result["scenarios"]["job_loss"]["strategies"]["waterfall"]
    assert waterfall["impact_vs_baseline"]["net_worth_p50"] < 0 and len(waterfall["trajectory"]["p50"]) == result["horizon_months"] + 1
    assert client.post("/api/whatif", json={"scenarios": ["zzz"]}).status_code == 422
