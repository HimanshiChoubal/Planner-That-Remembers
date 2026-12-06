"""Tests the MCP client against a MOCK server (protocol, auth, schemas, error rules).

The mock encodes assumptions about the MCP protocol and Meko's documented error behaviour. It does
NOT prove anything about Meko's real tool schemas; use scripts/meko_probe.py for that.
"""

import asyncio
import json

import httpx
import pytest
from fastapi import FastAPI, Request, Response

from app.meko.client import MCPClient, MekoAuthError, MekoSchemaError, MekoToolError

TOOLS = [
    {"name": "echo", "description": "echo", "inputSchema": {"type": "object", "properties": {"text": {"type": "string"}, "agent_id": {"type": "string"}}, "required": ["text"]}},
    {"name": "quota", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "flaky", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "boom", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "streamed", "inputSchema": {"type": "object", "properties": {}}},
    {"name": "conversation_create", "inputSchema": {"type": "object", "properties": {"agent_id": {"type": "string"}}}},
]


def make_server(state: dict) -> FastAPI:
    app = FastAPI()

    @app.post("/mcp")
    async def mcp(request: Request) -> Response:
        if request.headers.get("API_KEY") != "secret":
            return Response(status_code=401)
        msg = await request.json()
        state.setdefault("seen_sessions", []).append(request.headers.get("mcp-session-id"))
        method, rid = msg.get("method"), msg.get("id")
        if method == "notifications/initialized":
            return Response(status_code=202)

        def ok(result, headers=None):
            return Response(json.dumps({"jsonrpc": "2.0", "id": rid, "result": result}), media_type="application/json", headers=headers or {})

        def text(obj, **extra):
            return ok({"content": [{"type": "text", "text": json.dumps(obj)}], **extra})

        if method == "initialize":
            return ok({"protocolVersion": "2025-03-26", "capabilities": {}}, {"Mcp-Session-Id": "sess-1"})
        if method == "tools/list":
            return ok({"tools": TOOLS})
        name, args = msg["params"]["name"], msg["params"]["arguments"]
        state.setdefault("calls", []).append((name, args))
        if name == "echo":
            return text({"results": [args]})
        if name == "quota":
            return text({"error": "free_tier_limit_reached"})
        if name == "flaky":
            state["flaky"] = state.get("flaky", 0) + 1
            return text({"error": "datapack_access_denied"} if state["flaky"] == 1 else {"results": ["recovered"]})
        if name == "boom":
            return text({"error": "kaput"}, isError=True)
        if name == "conversation_create":
            return text({"id": f"conv-{len(state['calls'])}"})
        body = "event: message\ndata: " + json.dumps({"jsonrpc": "2.0", "id": rid, "result": {"content": [{"type": "text", "text": json.dumps({"results": ["via sse"]})}]}}) + "\n\n"
        return Response(body, media_type="text/event-stream")

    return app


def client_for(state: dict, key: str = "secret") -> MCPClient:
    return MCPClient("http://meko.test/mcp", key, transport=httpx.ASGITransport(app=make_server(state)))


def run(coro):
    return asyncio.run(coro)


def test_connects_discovers_tools_and_keeps_the_session():
    state: dict = {}

    async def go():
        c = client_for(state)
        tools = await c.tools()
        out = await c.call("echo", {"text": "hi"})
        await c.close()
        return tools, out

    tools, out = run(go())
    assert "echo" in tools and out == {"results": [{"text": "hi"}]}
    assert "sess-1" in state["seen_sessions"]  # session id from initialize is sent on later requests


def test_bad_credentials_are_reported_clearly():
    with pytest.raises(MekoAuthError):
        run(client_for({}, key="wrong").connect())


def test_arguments_are_validated_against_the_server_schema():
    async def go():
        c = client_for({})
        await c.connect()
        assert c.supports("echo", "agent_id") and not c.supports("echo", "datapack_id")
        assert c.pick("echo", text="x", datapack_id="d", agent_id=None) == {"text": "x"}
        for bad in ({}, {"text": "x", "nope": 1}):
            with pytest.raises(MekoSchemaError):
                await c.call("echo", bad)
        with pytest.raises(MekoSchemaError):
            await c.call("missing_tool", {})
        await c.close()

    run(go())


def test_error_envelopes_fail_loudly_and_only_the_documented_one_is_retried():
    state: dict = {}

    async def go():
        c = client_for(state)
        with pytest.raises(MekoToolError) as quota:
            await c.call("quota", {})
        with pytest.raises(MekoToolError):
            await c.call("boom", {})
        recovered = await c.call("flaky", {})  # datapack_access_denied is retried once
        await c.close()
        return quota.value.code, recovered

    code, recovered = run(go())
    assert code == "free_tier_limit_reached" and recovered == {"results": ["recovered"]}
    assert [n for n, _ in state["calls"]].count("quota") == 1  # quota errors are never retried


def test_event_stream_responses_are_parsed():
    async def go():
        c = client_for({})
        out = await c.call("streamed", {})
        await c.close()
        return out

    assert run(go()) == {"results": ["via sse"]}


def test_conversation_is_created_once_per_agent():
    state: dict = {}

    async def go():
        c = client_for(state)
        a = await c.conversation_for("dp1", "budget")
        b = await c.conversation_for("dp1", "budget")
        other = await c.conversation_for("dp1", "debt")
        await c.close()
        return a, b, other

    a, b, other = run(go())
    assert a == b != other and [n for n, _ in state["calls"]].count("conversation_create") == 2