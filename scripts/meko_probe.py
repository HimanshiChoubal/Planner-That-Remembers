"""Discover Meko's real tool schemas and response shapes.

    python scripts/meko_probe.py            # list tools and their parameters (read-only)
    python scripts/meko_probe.py --live     # also run a few harmless calls and record raw responses

Reads MEKO_URL and MEKO_API_KEY from the environment or .env. Writes meko_probe_output.json
(your API key is never written). Review the file, then share it so the adapters can be written
against the real schemas.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.config import get_settings  # noqa: E402
from app.meko.client import MCPClient, MekoError  # noqa: E402


from dotenv import load_dotenv
load_dotenv()


OUTPUT = Path("meko_probe_output.json")


def _summary(tool: dict[str, Any]) -> str:
    schema = tool.get("inputSchema") or {}
    required = set(schema.get("required") or [])
    params = [f"{name}{'*' if name in required else ''}:{spec.get('type', '?')}" for name, spec in (schema.get("properties") or {}).items()]
    return f"{tool['name']}({', '.join(params)})"


async def _try(report: dict[str, Any], label: str, coro: Any) -> Any:
    try:
        result = await coro
        report["live_calls"][label] = {"ok": True, "response": result}
        print(f"  ok    {label}")
        return result
    except MekoError as exc:
        report["live_calls"][label] = {"ok": False, "error": str(exc)}
        print(f"  FAIL  {label}: {exc}")
        return None


async def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--live", action="store_true", help="run a few harmless calls (creates one conversation)")
    args = parser.parse_args()
    settings = get_settings()
    if not (settings.meko_url and settings.meko_api_key):
        print("Set MEKO_URL and MEKO_API_KEY (environment or .env) first.")
        return 1

    client = MCPClient(settings.meko_url, settings.meko_api_key, timeout=settings.meko_timeout_seconds)
    report: dict[str, Any] = {"url": settings.meko_url, "tools": {}, "live_calls": {}}
    try:
        tools = await client.tools()
        print(f"Connected. {len(tools)} tools:\n")
        for name, tool in sorted(tools.items()):
            print("  " + _summary(tool))
            report["tools"][name] = {"description": tool.get("description"), "inputSchema": tool.get("inputSchema")}

        if args.live:
            print("\nLive calls:")
            conv = await _try(report, "conversation_create", client.call("conversation_create", client.pick(
                "conversation_create", agent_id="probe", title="probe")))
            conv_id = conv.get("id") if isinstance(conv, dict) else None
            if conv_id:
                await _try(report, "datapack_list", client.call("datapack_list", client.pick("datapack_list", conversation_id=conv_id)))
                await _try(report, "memory_get_all", client.call("memory_get_all", client.pick(
                    "memory_get_all", conversation_id=conv_id, agent_id="probe")))
                await _try(report, "memory_search", client.call("memory_search", client.pick(
                    "memory_search", query="probe", conversation_id=conv_id, agent_id="probe")))
                await _try(report, "context_search", client.call("context_search", client.pick(
                    "context_search", query="probe", conversation_id=conv_id, agent_id="probe")))
    except MekoError as exc:
        print(f"\nFailed: {exc}")
        return 1
    finally:
        await client.close()

    OUTPUT.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nWrote {OUTPUT}. Check it for anything private before sharing.")
    return 0


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))