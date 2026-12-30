"""parallel.py <label> [seconds] [most]: generation speed of several conversations at a time.

Recorded turns of different sessions and lengths are answered over and over at temperature 1, for
`seconds` (40) each: one, two, three and four at a time, and all eight sessions if `most` (4) is 8.
Every combination of a number gets the same time, and a reply counts with the share of its tokens
that falls in it. Then the first three go on while a prompt of 64K tokens arrives that nobody has
read.
"""

import json
import lzma
import sys
import threading
import time
import urllib.request
from typing import NamedTuple

from client import DATA, URL, Json, ask, input_tokens, model, save

label = sys.argv[1]
seconds = float(sys.argv[2]) if len(sys.argv) > 2 else 40
most = int(sys.argv[3]) if len(sys.argv) > 3 else 4
GROUPS = {
    1: [[0], [1], [2], [3]],
    2: [[0, 1], [2, 3]],
    3: [[0, 1, 2], [1, 2, 3]],
    4: [[0, 1, 2, 3]],
    8: [[0, 1, 2, 3, 4, 5, 6, 7]],
}
served = model()
with lzma.open(DATA.parent / "turns.jsonl.xz", "rt") as lines:
    turns: list[Json] = [json.loads(line) for line in lines]
sessions = sorted({turn["task"] for turn in turns})


class Reply(NamedTuple):
    start: float
    end: float
    tokens: int


def pick(session: str, share: float) -> Json:
    """Return the turn of a session so far into it."""
    own = [turn["body"] for turn in turns if turn["task"] == session]
    return own[int(share * (len(own) - 1))] | {
        "model": served,
        "temperature": 1.0,
        "top_p": 0.95,
        "top_k": 64,
    }


shares = (0.9, 0.2, 0.6, 0.4, 0.8, 0.3, 0.7, 0.5)[:most]
bodies = [pick(session, share) for session, share in zip(sessions, shares, strict=False)]


def answer(body: Json, replies: list[Reply], until: float) -> None:
    while time.perf_counter() < until:
        start = time.perf_counter()
        usage, _ = ask(body)
        replies.append(Reply(start, time.perf_counter(), usage["output_tokens"]))


def run(group: list[int], length: float) -> list[float]:
    """Return the tokens a second of each member during `length` seconds."""
    start = time.perf_counter()
    replies: list[list[Reply]] = [[] for _ in group]
    threads = [
        threading.Thread(target=answer, args=(bodies[i], r, start + length))
        for i, r in zip(group, replies, strict=True)
    ]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    def share(reply: Reply) -> float:
        end = min(reply.end, start + length)
        return reply.tokens * (end - reply.start) / (reply.end - reply.start)

    return [sum(map(share, r)) / length for r in replies]


def first_token(body: Json) -> float:
    request = urllib.request.Request(
        URL + "messages",
        json.dumps(body | {"stream": True}).encode(),
        {"content-type": "application/json"},
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as reply:
        for line in reply:
            if line.startswith(b"data:") and json.loads(line[5:])["type"] in (
                "content_block_start",
                "message_delta",
            ):
                return time.perf_counter() - start
    raise RuntimeError("the reply ended before its first token")


def fresh(mark: str) -> Json:
    lines = "".join(f"{mark} line {i}: value {i * i % 9973}\n" for i in range(4700))
    return {
        "model": served,
        "max_tokens": 8,
        "temperature": 0,
        "thinking": {"type": "disabled"},
        "messages": [{"role": "user", "content": mark + lines}],
    }


contexts = [input_tokens(ask(body, max_tokens=1)[0]) for body in bodies]
rows: list[Json] = [{"contexts": contexts}]
print(f"{label}: contexts {contexts}")
for n, groups in GROUPS.items():
    if n > most:
        break
    rates = [run(group, seconds / len(groups)) for group in groups]
    total = sum(map(sum, rates)) / len(groups)
    rows.append({"together": n, "rates": rates, "total": total})
    print(f"{n} at a time {total:6.1f} tok/s, {total / n:6.1f} each")

alone = first_token(fresh("a"))
during: list[float] = []
others = threading.Thread(target=lambda: during.extend(run([0, 1, 2], 20)))
others.start()
time.sleep(3)
beside = first_token(fresh("b"))
others.join()
rows.append(
    {
        "cold_alone": alone,
        "cold_beside": beside,
        "tokens": input_tokens(ask(fresh("b"))[0]),
        "rates": during,
    }
)
print(
    f"cold prompt of {rows[-1]['tokens']} tokens: {alone:.2f} s alone, "
    f"{beside:.2f} s beside three replies ({sum(during):.0f} tok/s over 20 s)"
)
save("parallel", label, rows)
