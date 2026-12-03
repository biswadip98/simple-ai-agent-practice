"""MCP client: starts the servers in mcp_servers.json and exposes their tools to the graph.

One persistent session per server (e.g. one Docker container) for the whole agent run.
If a server can't start (Docker off, bad image), warn and carry on without its tools.
"""
import json
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_mcp_adapters.tools import load_mcp_tools

CONFIG = Path(__file__).resolve().parents[2] / "mcp_servers.json"


def load_config() -> dict:
    """Read mcpServers; keep only what the adapter needs, skip disabled servers."""
    if not CONFIG.exists():
        return {}
    servers = json.loads(CONFIG.read_text()).get("mcpServers", {})
    out = {}
    for name, s in servers.items():
        if s.get("disabled"):
            continue
        out[name] = {"transport": "stdio", "command": s["command"], "args": s.get("args", [])}
        if s.get("env"):
            out[name]["env"] = s["env"]
    return out


@asynccontextmanager
async def mcp_tools():
    servers = load_config()
    tools = []
    async with AsyncExitStack() as stack:
        client = MultiServerMCPClient(servers)
        for name in servers:
            try:
                session = await stack.enter_async_context(client.session(name))
                tools += await load_mcp_tools(session)
            except Exception as e:  # incl. ExceptionGroup from the stdio transport
                print(f"[mcp] {name} unavailable, continuing without it: {e}")
        yield tools
