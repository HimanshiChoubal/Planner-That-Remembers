"""Minimal MCP client (Streamable HTTP) for Meko.

Protocol-level only: it connects, discovers the server's tools and their input schemas, and
calls tools with arguments validated against those schemas. It makes no assumption about any
Meko tool's parameters beyond what the server reports. The adapters that map the planner's
stores onto Meko tools are built on top of this once the real schemas are known
(see ``scripts/meko_probe.py``).

Rules taken from Meko's published tool guidance:
* an error envelope (``error`` or an error-shaped ``detail``) means the call FAILED, never "empty";
* quota and permission errors are not retried; only ``datapack_access_denied`` is retried once;
* ``conversation_create`` is not safe to retry.
"""

from __future__ import annotations

import asyncio
import json
from typing import Any

import httpx

PROTOCOL_VERSION = "2025-03-26"
CLIENT_INFO = {"name": "planner-that-remembers", "version": "0.1.0"}
RETRYABLE_ONCE = {"datapack_access_denied"}
NEVER_RETRY_TOOLS = {"conversation_create"}


class MekoError(RuntimeError):
    """Base class for Meko client errors."""


class MekoAuthError(MekoError):
    """The server rejected the credentials."""


class MekoProtocolError(MekoError):
    """Malformed or unexpected MCP/JSON-RPC response."""


class MekoSchemaError(MekoError):
    """A call doesn't match the tool's advertised input schema."""


class MekoToolError(MekoError):
    def __init__(self, tool: str, code: str | None, detail: Any) -> None:
        super().__init__(f"Meko tool '{tool}' failed: {code or 'error'}: {detail}")
        self.tool, self.code, self.detail = tool, code, detail


def _error_code(data: Any) -> str | None:
    if not isinstance(data, dict):
        return None
    err = data.get("error")
    if isinstance(err, str):
        return err
    if isinstance(err, dict):
        return err.get("code") or err.get("message")
    detail = data.get("detail")
    return detail.get("code") if isinstance(detail, dict) else None


def _is_error_envelope(data: Any) -> bool:
    return isinstance(data, dict) and "results" not in data and bool(data.get("error") or data.get("detail"))


def _sse_message(text: str, request_id: int) -> dict[str, Any]:
    """The JSON-RPC response with ``request_id`` from an event-stream body."""
    for event in text.replace("\r\n", "\n").split("\n\n"):
        payload = "\n".join(line[5:].lstrip() for line in event.split("\n") if line.startswith("data:"))
        if not payload:
            continue
        try:
            msg = json.loads(payload)
        except json.JSONDecodeError:
            continue
        if isinstance(msg, dict) and msg.get("id") == request_id:
            return msg
    raise MekoProtocolError("No JSON-RPC response for the request in the event stream")


class MCPClient:
    def __init__(
        self,
        url: str,
        api_key: str,
        *,
        auth_header: str = "API_KEY",
        timeout: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self.url = url
        self._auth = {auth_header: api_key}
        self._http = httpx.AsyncClient(timeout=timeout, transport=transport)
        self._session_id: str | None = None
        self._protocol: str = PROTOCOL_VERSION
        self._next_id = 0
        self._tools: dict[str, dict[str, Any]] | None = None
        self._lock = asyncio.Lock()
        self._conversations: dict[tuple[str, str], str] = {}

    # ------------------------------------------------------------ transport
    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream", **self._auth}
        if self._session_id:
            headers["Mcp-Session-Id"] = self._session_id
            headers["MCP-Protocol-Version"] = self._protocol
        return headers

    async def _post(self, payload: dict[str, Any], *, expect_response: bool = True) -> dict[str, Any]:
        resp = await self._http.post(self.url, json=payload, headers=self._headers())
        if resp.status_code in (401, 403):
            raise MekoAuthError(f"Meko rejected the credentials (HTTP {resp.status_code}). Check MEKO_URL and MEKO_API_KEY.")
        if not expect_response:
            if resp.status_code >= 400:
                raise MekoProtocolError(f"Notification failed with HTTP {resp.status_code}")
            return {}
        if resp.status_code >= 400:
            raise MekoProtocolError(f"HTTP {resp.status_code}: {resp.text[:300]}")
        if "mcp-session-id" in resp.headers:
            self._session_id = resp.headers["mcp-session-id"]
        kind = resp.headers.get("content-type", "")
        msg = _sse_message(resp.text, payload["id"]) if "text/event-stream" in kind else resp.json()
        if "error" in msg:
            raise MekoProtocolError(f"JSON-RPC error: {msg['error']}")
        return msg.get("result", {})

    async def _rpc(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._next_id += 1
        return await self._post({"jsonrpc": "2.0", "id": self._next_id, "method": method, "params": params or {}})

    async def connect(self) -> None:
        async with self._lock:
            if self._tools is not None:
                return
            init = await self._rpc("initialize", {"protocolVersion": PROTOCOL_VERSION, "capabilities": {}, "clientInfo": CLIENT_INFO})
            self._protocol = init.get("protocolVersion", PROTOCOL_VERSION)
            await self._post({"jsonrpc": "2.0", "method": "notifications/initialized"}, expect_response=False)
            tools: dict[str, dict[str, Any]] = {}
            cursor: str | None = None
            while True:
                page = await self._rpc("tools/list", {"cursor": cursor} if cursor else {})
                tools.update({t["name"]: t for t in page.get("tools", [])})
                cursor = page.get("nextCursor")
                if not cursor:
                    break
            self._tools = tools

    async def close(self) -> None:
        await self._http.aclose()

    # --------------------------------------------------------------- tools
    async def tools(self) -> dict[str, dict[str, Any]]:
        await self.connect()
        assert self._tools is not None
        return self._tools

    def _schema(self, tool: str) -> dict[str, Any]:
        if self._tools is None or tool not in self._tools:
            known = ", ".join(sorted(self._tools or {})) or "none (not connected)"
            raise MekoSchemaError(f"Unknown Meko tool '{tool}'. Server tools: {known}")
        return self._tools[tool].get("inputSchema", {}) or {}

    def supports(self, tool: str, arg: str) -> bool:
        return arg in (self._schema(tool).get("properties") or {})

    def pick(self, tool: str, **candidates: Any) -> dict[str, Any]:
        """Keep only the candidate arguments the tool actually accepts (None values dropped)."""
        props = self._schema(tool).get("properties") or {}
        return {k: v for k, v in candidates.items() if k in props and v is not None}

    async def require(self, *names: str) -> None:
        missing = [n for n in names if n not in await self.tools()]
        if missing:
            raise MekoSchemaError(f"Meko server is missing expected tools: {', '.join(missing)}")

    async def call(self, tool: str, args: dict[str, Any] | None = None) -> Any:
        await self.connect()
        args = args or {}
        schema = self._schema(tool)
        props, required = schema.get("properties") or {}, schema.get("required") or []
        unknown = [k for k in args if props and k not in props]
        missing = [k for k in required if k not in args]
        if unknown or missing:
            raise MekoSchemaError(
                f"'{tool}' arguments don't match its schema (unknown: {unknown or '-'}, missing required: {missing or '-'}). "
                f"Accepted: {sorted(props)}; required: {required}")
        attempts = 1 if tool in NEVER_RETRY_TOOLS else 2
        for attempt in range(attempts):
            data = self._parse(tool, await self._rpc("tools/call", {"name": tool, "arguments": args}))
            code = _error_code(data) if _is_error_envelope(data) else None
            if code in RETRYABLE_ONCE and attempt + 1 < attempts:
                await asyncio.sleep(0.5)
                continue
            if _is_error_envelope(data):
                raise MekoToolError(tool, code, data)
            return data
        raise AssertionError("unreachable")

    def _parse(self, tool: str, result: dict[str, Any]) -> Any:
        if result.get("structuredContent") is not None:
            data: Any = result["structuredContent"]
        else:
            text = "".join(b.get("text", "") for b in result.get("content", []) if b.get("type") == "text")
            try:
                data = json.loads(text)
            except json.JSONDecodeError:
                data = {"text": text}
        if result.get("isError"):
            raise MekoToolError(tool, _error_code(data), data)
        return data

    # ------------------------------------------------------- conversations
    async def conversation_for(self, datapack: str, agent_id: str, **extra: Any) -> str:
        """One Meko conversation per (datapack, agent), created lazily and cached.

        Created at most once per key (never retried), because a retry would create a second one.
        """
        key = (datapack, agent_id)
        if key not in self._conversations:
            await self.connect()
            args = self.pick("conversation_create", agent_id=agent_id, datapack_id=datapack, **extra)
            created = await self.call("conversation_create", args)
            conv_id = created.get("id") if isinstance(created, dict) else None
            if not conv_id:
                raise MekoProtocolError(f"conversation_create returned no id: {created}")
            self._conversations[key] = str(conv_id)
        return self._conversations[key]