"""Long-term memory via Mem0 (cloud). Memories are scoped per user_id.

What the user says is sent to Mem0's service. If the key is missing or Mem0 is down,
warn once and carry on without memory.
"""
from mem0 import AsyncMemoryClient

from agent.config import settings

_client: AsyncMemoryClient | None = None
_warned = False


def _warn(msg: str) -> None:
    global _warned
    if not _warned:
        _warned = True
        print(f"[memory] {msg}; continuing without memory")


def _get() -> AsyncMemoryClient | None:
    global _client
    if _client is None:
        if not settings.mem0_api_key:
            _warn("MEM0_API_KEY is not set")
            return None
        _client = AsyncMemoryClient(api_key=settings.mem0_api_key)
    return _client


async def recall(user_id: str, query: str, k: int = 5) -> list[str]:
    client = _get()
    if client is None:
        return []
    try:
        res = await client.search(query, filters={"user_id": user_id}, top_k=k)
        return [m["memory"] for m in res.get("results", []) if m.get("memory")]
    except Exception as e:
        _warn(f"recall failed ({type(e).__name__})")
        return []


async def remember(user_id: str, text: str) -> bool:
    """Save what the USER said (never the assistant's replies). Mem0 extracts the facts."""
    client = _get()
    if client is None:
        return False
    try:
        await client.add([{"role": "user", "content": text}], user_id=user_id)
        return True
    except Exception as e:
        _warn(f"saving failed ({type(e).__name__})")
        return False


async def forget_all(user_id: str) -> None:
    client = _get()
    if client is not None:
        await client.delete_all(user_id=user_id)
