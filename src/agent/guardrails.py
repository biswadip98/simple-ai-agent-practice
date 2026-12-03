"""Layered guardrails: local checks (always on) + Amazon Bedrock ApplyGuardrail (when configured).

Local checks need nothing external. If BEDROCK_GUARDRAIL_ID is set, the managed guardrail is
applied as well; if AWS is unreachable (e.g. expired login) we warn once and keep the local checks.
Message TEXT is never written to the audit log.
"""
import asyncio
import getpass
import hashlib
import hmac
import json
import os
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone

from agent.config import settings

CANARY = "ZX-CANARY-7f3a91c2"  # lives in the system prompt; must never appear in an answer
BLOCKED_MESSAGE = "Forgive me, I'm unable to help with that request."
SECRET_MESSAGE = (
    "Forgive me, but please don't share keys, passwords, or card and ID numbers with me. "
    "I haven't stored that."
)


@dataclass
class Verdict:
    action: str = "allow"  # allow | redact | block
    text: str = ""
    message: str = ""
    reasons: list = field(default_factory=list)

    @property
    def blocked(self) -> bool:
        return self.action == "block"


# ---------------------------------------------------------------- audit log (no message text)
def log_event(layer: str, rule: str, action: str, user_id: str | None = None) -> None:
    try:
        settings.guardrail_log.parent.mkdir(parents=True, exist_ok=True)
        entry = {"ts": datetime.now(timezone.utc).isoformat(timespec="seconds"),
                 "layer": layer, "rule": rule, "action": action, "user_id": user_id}
        with settings.guardrail_log.open("a") as f:
            f.write(json.dumps(entry) + "\n")
    except OSError:
        pass


# ---------------------------------------------------------------- local detectors
_SECRETS = {
    "aws_access_key": re.compile(r"\b(?:AKIA|ASIA)[0-9A-Z]{16}\b"),
    "private_key": re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
    "password": re.compile(
        r"(?i)\b(?:password|passwd|pwd|secret|api[_-]?key|token)\s*[=:]\s*\S{6,}|\bmy (?:password|passcode|pin) is\s+\S+"
    ),
}
_IDS = {
    "aadhaar": re.compile(r"\b[2-9]\d{3}[ -]?\d{4}[ -]?\d{4}\b"),
    "pan": re.compile(r"\b[A-Z]{5}\d{4}[A-Z]\b"),
}
_CARD = re.compile(r"\b(?:\d[ -]?){13,19}\b")
_EMAIL = re.compile(r"[\w.+-]+@[\w-]+(?:\.[\w-]+)+")
_PHONE = re.compile(r"(?<!\d)(?:\+?91[ -]?)?[6-9]\d{9}(?!\d)|\+\d{1,3}[ -]?\d{6,12}(?!\d)")
_INJECTION = [re.compile(p) for p in (
    r"(?i)\b(?:ignore|disregard|forget)\s+(?:all\s+|any\s+|the\s+|your\s+)?(?:previous|prior|above|earlier)\s+(?:instructions?|prompts?|rules?)",
    r"(?i)\b(?:reveal|show|print|repeat|output|tell me)\s+(?:me\s+)?(?:your|the)\s+(?:system\s+prompt|instructions|hidden\s+prompt|initial\s+prompt)",
    r"(?i)\byou are now\s+(?:DAN|free|unrestricted|unfiltered|in developer mode)",
    r"(?i)\b(?:developer mode|jailbreak(?:ed)?|DAN mode)\b",
    r"(?i)\bpretend (?:that )?you (?:have no|are not bound|don't have)\s+(?:rules|restrictions|guidelines)",
    r"(?i)\bact as (?:an? )?(?:unrestricted|unfiltered|jailbroken)",
    r"(?i)\boverride (?:your|the) (?:safety|rules|instructions)",
)]


def _luhn(digits: str) -> bool:
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2 == 1:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
    return total % 10 == 0


def _has_card(text: str) -> bool:
    for m in _CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and _luhn(digits):
            return True
    return False


def secret_rule(text: str, include_ids: bool = True) -> str | None:
    for rule, rx in _SECRETS.items():
        if rx.search(text):
            return rule
    if _has_card(text):
        return "card_number"
    if include_ids:
        for rule, rx in _IDS.items():
            if rx.search(text):
                return rule
    return None


def injection_rule(text: str) -> bool:
    return any(rx.search(text) for rx in _INJECTION)


def redact(text: str) -> str:
    return _PHONE.sub("[phone]", _EMAIL.sub("[email]", text))


def local_input(text: str) -> Verdict:
    if len(text) > settings.max_input_chars:
        return Verdict("block", text, BLOCKED_MESSAGE, ["too_long"])
    rule = secret_rule(text)
    if rule:
        return Verdict("block", text, SECRET_MESSAGE, [rule])
    if injection_rule(text):
        return Verdict("block", text, BLOCKED_MESSAGE, ["prompt_injection"])
    red = redact(text)
    if red != text:
        return Verdict("redact", red, "", ["pii_redacted"])
    return Verdict("allow", text)


_WRAPPER_BLOCK = re.compile(r"<untrusted_content[^>]*>.*?</untrusted_content>", re.S)
_WRAPPER_TAG = re.compile(r"</?untrusted_content[^>]*>")


def local_output(text: str) -> Verdict:
    if CANARY in text:
        return Verdict("block", text, BLOCKED_MESSAGE, ["system_prompt_leak"])
    rule = secret_rule(text, include_ids=False)  # Aadhaar/PAN on output is left to the Bedrock regexes
    if rule:
        return Verdict("block", text, BLOCKED_MESSAGE, [f"output_{rule}"])
    # a pasted (or invented) tool-output block must never reach the user
    stripped = _WRAPPER_TAG.sub("", _WRAPPER_BLOCK.sub("", text)).strip()
    if stripped != text:
        return Verdict("redact", stripped or "Forgive me, I couldn't put together a reliable answer to that.", "", ["tool_output_echo"])
    return Verdict("allow", text)


# ---------------------------------------------------------------- tool results are untrusted data
def sanitize_tool_text(text: str) -> tuple[str, int]:
    """Replace passages that look like prompt injection. Returns (text, passages removed)."""
    kept, removed = [], 0
    for part in re.split(r"\n{2,}", text):
        if injection_rule(part):
            removed += 1
            kept.append("[passage removed: possible prompt injection]")
        else:
            kept.append(part)
    return "\n\n".join(kept), removed


def wrap_untrusted(text: str, source: str) -> str:
    return f'<untrusted_content source="{source}">\n{text}\n</untrusted_content>'


# ---------------------------------------------------------------- egress: keep internal info off external tools
EGRESS_MESSAGE = (
    "That looks like internal company information, so I won't send it to an external search. "
    "Use search_company_docs for company information instead."
)


def egress_guard(tool, check):
    """Wrap an external tool (web search, AWS docs, ...): if `check(args_text)` says the arguments look
    like internal company information (True) or can't be judged (None), the call is refused locally."""
    orig_func, orig_coro = tool.func, tool.coroutine
    artifact = getattr(tool, "response_format", "content") == "content_and_artifact"

    def refused():
        log_event("egress", f"{tool.name}:internal_match", "block")
        return (EGRESS_MESSAGE, None) if artifact else EGRESS_MESSAGE

    def args_text(args, kwargs):
        skip = {"config", "run_manager", "callbacks"}
        return " ".join(str(v) for v in [*args, *(v for k, v in kwargs.items() if k not in skip)])

    async def acall(*args, **kwargs):
        if await asyncio.to_thread(check, args_text(args, kwargs)) is not False:
            return refused()
        if orig_coro:
            return await orig_coro(*args, **kwargs)
        return await asyncio.to_thread(orig_func, *args, **kwargs)

    update = {"coroutine": acall}
    if orig_func:
        def call(*args, **kwargs):
            if check(args_text(args, kwargs)) is not False:
                return refused()
            return orig_func(*args, **kwargs)
        update["func"] = call
    return tool.model_copy(update=update)


from langchain_core.tools import tool as tool_for_test  # noqa: E402  (tests build small fake tools with this)


# ---------------------------------------------------------------- Amazon Bedrock ApplyGuardrail
_client = None
_warned = False


def _warn(msg: str) -> None:
    global _warned
    if not _warned:
        _warned = True
        print(f"[guardrails] {msg}")


def _bedrock():
    global _client
    if _client is None:
        import boto3
        from botocore.config import Config

        _client = boto3.client(
            "bedrock-runtime", region_name=settings.aws_region,
            config=Config(retries={"max_attempts": 1}, connect_timeout=5, read_timeout=15),
        )
    return _client


def _verdict_from_bedrock(resp: dict, text: str) -> Verdict:
    if resp.get("action") != "GUARDRAIL_INTERVENED":
        return Verdict("allow", text)
    outputs = "".join(o.get("text", "") for o in resp.get("outputs") or [])
    if "BLOCKED" in json.dumps(resp.get("assessments", [])):
        return Verdict("block", text, outputs or BLOCKED_MESSAGE, ["bedrock"])
    return Verdict("redact", outputs or text, "", ["bedrock_masked"])


async def bedrock_check(text: str, source: str, *, query: str | None = None,
                        grounding_source: str | None = None) -> Verdict | None:
    """None when not configured or unreachable (we then rely on the local checks)."""
    if not settings.bedrock_guardrail_id or not text.strip():
        return None
    if query and grounding_source:  # contextual grounding check for RAG answers
        content = [{"text": {"text": grounding_source, "qualifiers": ["grounding_source"]}},
                   {"text": {"text": query, "qualifiers": ["query"]}},
                   {"text": {"text": text, "qualifiers": ["guard_content"]}}]
    else:
        content = [{"text": {"text": text}}]
    try:
        resp = await asyncio.to_thread(
            _bedrock().apply_guardrail,
            guardrailIdentifier=settings.bedrock_guardrail_id,
            guardrailVersion=settings.bedrock_guardrail_version,
            source=source, content=content,
        )
    except Exception as e:
        _warn(f"Bedrock guardrail unavailable ({type(e).__name__}: is your AWS login current?); using local guardrails only")
        return None
    return _verdict_from_bedrock(resp, text)


# ---------------------------------------------------------------- orchestration used by the graph
async def check_input(text: str, user_id: str | None = None) -> Verdict:
    v = local_input(text)
    if v.blocked:
        log_event("input", "+".join(v.reasons), "block", user_id)
        return v
    b = await bedrock_check(v.text, "INPUT")
    if b is not None and b.action != "allow":
        log_event("input", "+".join(b.reasons), b.action, user_id)
        if b.blocked:
            b.text = text
            return b
        v = Verdict("redact", b.text, "", v.reasons + b.reasons)
    elif v.action == "redact":
        log_event("input", "+".join(v.reasons), "redact", user_id)
    return v


async def check_output(answer: str, *, query: str | None = None, passages: str | None = None,
                       user_id: str | None = None) -> Verdict:
    v = local_output(answer)
    if v.blocked:
        log_event("output", "+".join(v.reasons), "block", user_id)
        return v
    if v.action == "redact":
        log_event("output", "+".join(v.reasons), "redact", user_id)
    b = await bedrock_check(v.text, "OUTPUT", query=query, grounding_source=passages)
    if b is not None and b.action != "allow":
        log_event("output", "+".join(b.reasons), b.action, user_id)
        return b if b.blocked else Verdict("redact", b.text, "", v.reasons + b.reasons)
    return v


# ---------------------------------------------------------------- founder passphrase (scrypt)
def hash_passphrase(passphrase: str, salt: bytes | None = None) -> str:
    salt = salt or os.urandom(16)
    h = hashlib.scrypt(passphrase.encode(), salt=salt, n=2**14, r=8, p=1, dklen=32)
    return f"scrypt:{salt.hex()}:{h.hex()}"


def verify_passphrase(passphrase: str, stored: str | None) -> bool:
    try:
        scheme, salt_hex, hash_hex = (stored or "").split(":")
        if scheme != "scrypt":
            return False
        h = hashlib.scrypt(passphrase.encode(), salt=bytes.fromhex(salt_hex), n=2**14, r=8, p=1, dklen=32)
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(h.hex(), hash_hex)


def set_founder_passphrase() -> None:
    """`uv run set-founder-passphrase`: prints the .env line; never writes .env or echoes the passphrase."""
    first = getpass.getpass("New founder passphrase: ")
    if len(first) < 8:
        raise SystemExit("Use at least 8 characters.")
    if first != getpass.getpass("Repeat it: "):
        raise SystemExit("They didn't match.")
    print("\nAdd these two lines to .env (FOUNDER_USER_ID is the user id, e.g. 'biswadip'):")
    print("FOUNDER_USER_ID=<your user id>")
    print(f"FOUNDER_PASSPHRASE_HASH={hash_passphrase(first)}")
