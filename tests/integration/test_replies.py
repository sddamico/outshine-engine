"""Coding turns of recorded sessions, whose replies must stay the same to the letter.

After a change that is meant to alter replies, `--record` saves the new ones.
"""

import json
import lzma

import pytest

from benchmark import MODEL
from outshine import ROOT, Json, Server

EVERY = 4
RECORD = ROOT / "tests/fixtures/replies.json"


@pytest.fixture(scope="module")
def turns() -> dict[str, list[Json]]:
    """Every fourth turn of each session, which starts with the turns before it."""
    sessions: dict[str, list[Json]] = {}
    with lzma.open(ROOT / "docs/comparison/turns.jsonl.xz", "rt") as lines:
        for line in lines:
            turn = json.loads(line)
            sessions.setdefault(turn["task"], []).append(turn["body"])
    return {session: bodies[::EVERY] for session, bodies in sessions.items()}


def replay(server: Server, bodies: list[Json]) -> list[Json]:
    replies: list[Json] = []
    for body in bodies:
        shown = {"thinking": {"type": "adaptive", "display": "summarized"}}
        reply = server.ask({**body, **shown, "model": MODEL, "temperature": 0})
        # The ids are new each time, and a signature only repeats the reasoning.
        blocks = [
            {k: v for k, v in block.items() if k not in ("id", "signature")}
            for block in reply["content"]
        ]
        used = reply["usage"]
        # How much was cached depends on how far the copy to the host got between two requests.
        used["input_tokens"] += used.pop("cache_read_input_tokens")
        replies.append({"content": blocks, "stop_reason": reply["stop_reason"], "usage": used})
    return replies


def test_recorded_sessions(server: Server, turns: dict[str, list[Json]], *, record: bool) -> None:
    """One after the other on an empty server.

    What the server already holds decides in which pieces it reads a prompt, and the
    rounding of a piece depends on its size.
    """
    server.stop()
    server.cache.unlink(missing_ok=True)
    server.start()
    replies = {session: replay(server, bodies) for session, bodies in turns.items()}
    if record:
        RECORD.write_text(json.dumps(replies, indent=1) + "\n")
    recorded = json.loads(RECORD.read_text())
    for session, expected in recorded.items():
        assert replies[session] == expected, session
