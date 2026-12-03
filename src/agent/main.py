import argparse
import asyncio
import getpass
import re
import sys

from langchain_core.messages import HumanMessage

from agent import users
from agent.config import settings
from agent.graph import TOOLS, build_graph
from agent.guardrails import verify_passphrase
from agent.mcp_client import mcp_tools

EXIT = {"exit", "quit"}


async def ask(prompt: str = "\nYou: ") -> str | None:
    """Read a line; None on exit/EOF/Ctrl-C."""
    try:
        text = (await asyncio.to_thread(input, prompt)).strip()
    except (EOFError, KeyboardInterrupt):
        return None
    return None if text.lower() in EXIT else text


async def identify() -> tuple[dict | None, str | None]:
    """Conversational registration. Returns (user, first_request). A question asked before
    (or together with) the name is kept and answered once we know who we're talking to."""
    print("\nJarvis: Good day. Who do I have the pleasure of speaking with?")
    pending = None
    while True:
        raw = await ask()
        if raw is None:
            return None, None
        name, has_request = users.parse_intro(raw)
        if has_request:
            pending = users.strip_intro(raw)  # the latest request wins, minus 'I am <name>'
        if name:
            break
        if has_request:
            print("Jarvis: I'd be glad to help with that. First, may I have your name?")
        else:
            print("Jarvis: Forgive me, I didn't catch a name. Just your first name will do.")
    user = users.find(name)
    if user:
        print(f"Jarvis: Welcome back, {user['name']}. How may I help?")
    else:
        user = users.register(name)
        print(f"Jarvis: A pleasure, {user['name']}. You're registered, and I'll remember what you tell me.")
    return user, pending


async def founder_login() -> bool:
    """Passphrase check for the founder identity (3 tries, hidden input). Done here, not by the model."""
    for _ in range(3):
        try:
            pw = await asyncio.to_thread(getpass.getpass, "Jarvis: Founder access requires your passphrase: ")
        except (EOFError, KeyboardInterrupt):
            return False
        if verify_passphrase(pw, settings.founder_passphrase_hash):
            return True
        print("Jarvis: That isn't right.")
    return False


async def authenticate(user: dict) -> tuple[dict, bool]:
    """The founder identity needs the passphrase. Returns (session user, founder_verified)."""
    if not settings.founder_user_id or user["user_id"] != settings.founder_user_id:
        return user, False
    if not settings.founder_passphrase_hash:
        print("Jarvis: Founder access isn't configured (no passphrase set), so founder documents stay locked.")
        return user, False
    if await founder_login():
        print("Jarvis: Identity confirmed. The founder documents are open to you.")
        return user, True
    # typing the founder's name must not expose the founder's memories either
    print("Jarvis: I can't confirm that. We'll carry on as a guest: no memory and no founder documents.")
    return {"user_id": None, "name": "a guest"}, False


def check_llm_provider() -> None:
    """If Bedrock is selected but unusable, fall back to local Ollama (data stays on this machine)."""
    from agent.config import settings

    if settings.llm_provider != "bedrock":
        return
    try:
        if not settings.bedrock_model_id:
            raise ValueError("BEDROCK_MODEL_ID is not set")
        from agent.graph import make_llm

        make_llm(0).invoke("ping")
        print(f"[llm] using Amazon Bedrock ({settings.bedrock_model_id}): conversation text is processed by AWS")
    except Exception as e:
        print(f"[llm] Bedrock unavailable ({type(e).__name__}: {str(e)[:80]}); using local Ollama")
        object.__setattr__(settings, "llm_provider", "ollama")


async def amain(mcp_only=False):
    check_llm_provider()
    async with mcp_tools() as mcp:
        if mcp_only and not mcp:
            sys.exit("--mcp-only: no MCP tools loaded. Is Docker running? See the [mcp] warning above.")
        graph = build_graph(mcp, include_local=not mcp_only)
        names = [t.name for t in [*([] if mcp_only else TOOLS), *mcp]]
        mode = " (MCP only)" if mcp_only else ""
        print(f"Agent ready (model: {settings.model}){mode}. Tools: {', '.join(names)}")
        print("Type 'exit' to quit.")

        user, first_request = await identify()
        if user is None:
            return
        user, founder_verified = await authenticate(user)
        queue = [first_request] if first_request else []
        messages = []  # this session's history; long-term memory lives in Mem0
        while (text := queue.pop() if queue else await ask()) is not None:
            if not text:
                continue
            messages.append(HumanMessage(text))
            state = {"messages": messages, "user_id": user["user_id"], "user_name": user["name"],
                     "founder_verified": founder_verified}
            messages = (await graph.ainvoke(state))["messages"]
            reply = re.sub(r"(?i)^\s*\**jarvis\s*:\s*\**\s*", "", str(messages[-1].content))
            print(f"Jarvis: {reply}")


def run():
    ap = argparse.ArgumentParser(prog="agent")
    ap.add_argument("--mcp-only", action="store_true", help="use only MCP tools (AWS docs), not the local tools")
    asyncio.run(amain(ap.parse_args().mcp_only))


if __name__ == "__main__":
    run()
