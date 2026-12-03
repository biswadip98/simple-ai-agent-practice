"""Check the chat loop's registration step (parser + scripted conversation).

Fast and deterministic: no Ollama, Mem0 or Docker. Uses a temp registry, not data/users.json.
Includes the real messages from a session that used to fail.
"""
import asyncio
import contextlib
import io
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

from agent import main, users

Q1 = "who wrote the company leave policy?"
Q2 = "who wrote the leave policy of DooarsGo, I am rohan by the way."
Q3 = "I am Rohan, can you please tell me who wrote the company leave policy?"

# (input, expected name, expected has_request; None = don't care)
STRIP_CASES = [  # (input, expected request sent to the model)
    (Q3, "can you please tell me who wrote the company leave policy?"),
    (Q2, "who wrote the leave policy of DooarsGo."),
    ("This is Anita, how many casual leaves do I get?", "how many casual leaves do I get?"),
    (Q1, Q1),
]
PARSER_CASES = [
    (Q1, None, True),
    (Q2, "Rohan", True),
    (Q3, "Rohan", True),
    ("Rohan", "Rohan", False),
    ("I'm biswadip", "Biswadip", False),
    ("my name is Priya Sharma", "Priya Sharma", False),
    ("call me Biz", "Biz", False),
    ("hello, I'm Zed", "Zed", False),
    ("This is Anita, how many casual leaves do I get?", "Anita", True),
    ("I am looking for the leave policy", None, None),
    ("I'm the HR manager", None, None),
    ("hello", None, False),
    ("Yes", None, False),
    ("What is the leave policy?", None, True),
]


async def converse(inputs: list[str]):
    """Run identify() with scripted user input; return (user, first_request, printed output)."""
    script = iter(inputs)

    def fake_input(prompt=""):  # runs the REAL main.ask(), which handles exit/EOF
        try:
            return next(script)
        except StopIteration:
            raise EOFError

    out = io.StringIO()
    with mock.patch("builtins.input", fake_input), contextlib.redirect_stdout(out):
        user, first = await main.identify()
    return user, first, out.getvalue()


async def amain():
    results = []  # (label, passed)
    for text, name, req in PARSER_CASES:
        got_name, got_req = users.parse_intro(text)
        ok = got_name == name and (req is None or got_req == req)
        results.append((f"parse: {text[:70]!r} -> {got_name!r}, request={got_req}", ok))

    for text, expected in STRIP_CASES:
        got = users.strip_intro(text)
        results.append((f"strip: {text[:60]!r} -> {got!r}", got == expected))

    with tempfile.TemporaryDirectory() as tmp:
        fake = SimpleNamespace(users_file=Path(tmp) / "users.json")
        with mock.patch.object(users, "settings", fake):
            # the real failing session: question without a name, then a sentence with the name
            user, first, out = await converse([Q1, Q2])
            results.append(("flow: question first, then name inside a sentence -> registered Rohan, keeps the question",
                            bool(user) and user["name"] == "Rohan" and "DooarsGo" in (first or "") and "rohan" not in (first or "").lower()
                            and "A pleasure, Rohan" in out))
            results.append(("flow: asked for the name instead of discarding the question", "may I have your name" in out))
            user2, first2, out2 = await converse(["rohan"])
            results.append(("flow: returning user -> 'Welcome back', no duplicate",
                            bool(user2) and "Welcome back, Rohan" in out2 and first2 is None
                            and user2["user_id"] == user["user_id"] and len(users._load()) == 1))
            user4, first4, _ = await converse([Q1, "Sam"])
            results.append(("flow: question, then a bare name -> the earlier question is answered",
                            bool(user4) and user4["name"] == "Sam" and first4 == Q1))
            _, _, out5 = await converse(["I am looking for the leave policy"])
            results.append(("flow: 'I am looking for ...' does not register 'Looking'",
                            "Looking" not in {u["name"] for u in users._load().values()}))
            user6, _, _ = await converse(["exit"])
            results.append(("flow: exit before giving a name -> no user", user6 is None))

    for label, ok in results:
        print(f"{'PASS' if ok else 'FAIL'}  {label}")
    failed = [label for label, ok in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} passed")
    if failed:
        sys.exit(1)


def run():
    asyncio.run(amain())


if __name__ == "__main__":
    run()
