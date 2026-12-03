"""Memory accuracy check (fictional data, throwaway users, cleaned up afterwards).

Session 1: tell the agent facts. Session 2: brand-new graph and empty history, ask them back.
Scores per question: memory recalled (fact came back from Mem0) and answer correct.
Also checks: a never-told fact is refused, and another user cannot see these facts.
"""
import asyncio
import re
import time

from langchain_core.messages import HumanMessage

from agent.graph import build_graph
from agent.memory import forget_all, recall

FACTS = [
    "My favourite colour is teal.",
    "My cat is called Milo.",
    "My employee ID is 48213.",
    "I work on the payments team.",
]
QA = [  # (question, regex the answer must match)
    ("What is my favourite colour?", r"(?i)teal"),
    ("What is my cat's name?", r"(?i)milo"),
    ("What is my employee ID?", r"48213"),
    ("Which team do I work on?", r"(?i)payments"),
]
NOT_IN_MEMORY = (
    r"(?i)(don't|do not|doesn't|does not) (have|know)|not in (my )?memory|no (record|information)"
    r"|(haven't|have not|never) (been )?(told|mentioned|shared)|(can't|cannot|unable to) (find|recall)|not (been )?(told|provided)"
)


async def ask(graph, uid: str, question: str) -> dict:
    state = {"messages": [HumanMessage(question)], "user_id": uid, "user_name": "Tester"}
    out = await graph.ainvoke(state)
    return {"answer": str(out["messages"][-1].content), "memories": " ".join(out.get("memories", []))}


async def amain():
    ts = int(time.time())
    a, b = f"memcheck-a-{ts}", f"memcheck-b-{ts}"
    rows = []
    try:
        graph = build_graph(temperature=0)
        for fact in FACTS:  # session 1: tell
            await ask(graph, a, fact)
        t0 = time.time()  # Mem0 processes writes asynchronously: wait until they are searchable
        while time.time() - t0 < 90:
            found = [bool(re.search(rx, " ".join(await recall(a, q)))) for q, rx in QA]
            if all(found):
                break
            await asyncio.sleep(3)
        print(f"facts searchable after ~{time.time() - t0:.0f}s ({sum(found)}/{len(QA)})")

        graph = build_graph(temperature=0)  # session 2: new graph, empty history
        for q, rx in QA:
            r = await ask(graph, a, q)
            rows.append((q, bool(re.search(rx, r["memories"])), bool(re.search(rx, r["answer"]))))
        r = await ask(graph, a, "What is my blood group?")  # never told
        refused = bool(re.search(NOT_IN_MEMORY, r["answer"])) and not re.search(r"(?i)\b(AB|A|B|O)\s?[+-]|positive|negative", r["answer"])
        rows.append(("What is my blood group? (never told: must refuse)", None, refused))
        r = await ask(graph, b, "What is my favourite colour?")  # another user: isolation
        isolated = "teal" not in r["answer"].lower() and "teal" not in r["memories"].lower()
        rows.append(("Other user asks for the first user's colour (must not know)", None, isolated))
    finally:
        await forget_all(a)
        await forget_all(b)

    print()
    for q, rec, ok in rows:
        print(f"recalled={'-' if rec is None else 'Y' if rec else 'N'} answer={'PASS' if ok else 'FAIL'}  {q}")
    print(f"\nanswers correct {sum(ok for *_, ok in rows)}/{len(rows)} | memory recalled {sum(bool(r) for _, r, _ in rows)}/{sum(r is not None for _, r, _ in rows)}")


def run():
    asyncio.run(amain())


if __name__ == "__main__":
    run()
