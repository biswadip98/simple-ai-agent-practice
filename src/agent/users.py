"""Tiny local user registry (data/users.json, gitignored). The user_id keys Mem0 memories."""
import json
import re
from datetime import datetime, timezone

from agent.config import settings


def _slug(name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "-", name.lower()).strip("-")


def _load() -> dict:
    try:
        return json.loads(settings.users_file.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return {}


def find(name: str) -> dict | None:
    return _load().get(_slug(name))


def register(name: str) -> dict:
    users = _load()
    uid = _slug(name)
    users[uid] = {
        "user_id": uid,
        "name": name,
        "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
    }
    settings.users_file.parent.mkdir(parents=True, exist_ok=True)
    settings.users_file.write_text(json.dumps(users, indent=2))
    return users[uid]


# Words that are never a name: grammar words, fillers, greetings, question words.
STOP = {
    "a", "an", "the", "not", "new", "here", "just", "fine", "good", "well", "great", "ok", "okay",
    "sure", "from", "in", "at", "on", "to", "with", "also", "still", "very", "so", "too", "about",
    "interested", "curious", "sorry", "back", "ready", "glad", "happy", "and", "or", "but",
    "please", "hello", "hi", "hey", "yes", "no", "thanks", "thank", "you", "help", "who", "what",
    "why", "how", "when", "where", "which", "is", "are", "can", "could", "do", "does", "my",
    "your", "our", "it", "this", "that",
}
INTRO = re.compile(r"(?i)\b(?:my name is|call me|i am|i'm|im|this is)\s+([A-Za-z][A-Za-z'\-]*)")


def _title(words: list[str]) -> str:
    return " ".join(w[:1].upper() + w[1:] for w in words)


def _strip_greeting(text: str) -> str:
    return re.sub(r"(?i)^\s*(hi|hello|hey)\b[,!.\s]*", "", text)


def _is_request(text: str) -> bool:
    return "?" in text or len(re.findall(r"[A-Za-z']+", text)) >= 4


def _intro_name(text: str) -> tuple[str, int, int] | None:
    """Find 'I am X' / 'my name is X' / 'call me X' anywhere. -> (name, start, end) of the clause."""
    for m in INTRO.finditer(text):
        first = m.group(1)
        if len(first) < 2 or first.lower() in STOP or first.lower().endswith("ing"):
            continue  # 'I am looking...', 'I'm the HR manager', ...
        words, rest = [first], text[m.end(1):]
        while len(words) < 3:  # surname: only capitalised words ("Priya Sharma")
            extra = re.match(r"\s+([A-Z][A-Za-z'\-]*)", rest)
            if not extra or extra.group(1).lower() in STOP:
                break
            words.append(extra.group(1))
            rest = rest[extra.end():]
        return _title(words), m.start(), len(text) - len(rest)
    return None


def parse_intro(text: str) -> tuple[str | None, bool]:
    """-> (name or None, has_request). Finds a name in a sentence and says whether the
    message also contains a request/question that should still be answered."""
    text = text.strip()
    hit = _intro_name(text)
    if hit:
        name, a, b = hit
        rest = re.sub(r"(?i)\b(by the way|btw)\b", "", text[:a] + " " + text[b:])
        return name, _is_request(_strip_greeting(rest))
    bare = _strip_greeting(text).strip(" .!,")
    words = bare.split()
    if 1 <= len(words) <= 3 and all(re.fullmatch(r"[A-Za-z][A-Za-z'\-]*", w) for w in words) \
            and not any(w.lower() in STOP for w in words):
        return _title(words), False
    return None, _is_request(_strip_greeting(text))


def strip_intro(text: str) -> str:
    """The message without the 'I am Rohan' part (we already know the name), so the model
    sees only the request. 'I am Rohan, can you tell me X?' -> 'can you tell me X?'"""
    text = text.strip()
    hit = _intro_name(text)
    if not hit:
        return text
    _, a, b = hit
    rest = re.sub(r"(?i)\b(by the way|btw)\b", "", text[:a] + " " + text[b:])
    rest = _strip_greeting(rest)
    rest = re.sub(r"\s+([,.?!])", r"\1", rest)
    rest = re.sub(r",\s*([.?!])", r"\1", rest)
    rest = re.sub(r"\s{2,}", " ", rest)
    return re.sub(r"^[\s,.;:-]+|[\s,;:-]+$", "", rest)
