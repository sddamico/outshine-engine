"""Speed and memory against the last recorded measurements, which are of one RTX 5090.

`--record` saves new ones, after a change that is worth its cost or made it faster.
"""

import json
import lzma
import subprocess
import threading
from collections.abc import Generator
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from statistics import median

import pytest

from benchmark import MODEL, notes
from outshine import COLD, ROOT, Json, Server, question

RECORD = ROOT / "tests/fixtures/speed.json"
SLOWER = 0.05
"""The best of several trials differs by about 1% between runs of one build."""
TRIALS = 3
MORE_MIB = 64


def compare(name: str, value: float, limit: float, *, record: bool) -> None:
    """Fail when `value` is on the wrong side of the recorded one times `limit`."""
    recorded = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    if record:
        recorded[name] = round(value, 3)
        RECORD.write_text(json.dumps(recorded, indent=1, sort_keys=True) + "\n")
    bound = recorded[name] * limit
    print(f"{name}: {value:.3f}, recorded {recorded[name]}")
    assert value >= bound if limit < 1 else value <= bound


@pytest.fixture(scope="module")
def coding() -> list[Json]:
    """Four recorded coding turns of different sessions, each with a full reply."""
    with lzma.open(ROOT / "docs/comparison/turns.jsonl.xz", "rt") as lines:
        turns = [json.loads(line) for line in lines]
    bodies = {turn["task"]: turn["body"] for turn in turns if turn["turn"] < 40}
    options = {"model": MODEL, "temperature": 0}
    return [{**body, **options} for body in list(bodies.values())[:4]]


def decode_seconds(request: Json) -> float:
    return request["output_tokens"] / request["decode_tokens_per_second"]


def test_generation(server: Server, coding: list[Json], *, record: bool) -> None:
    """Tokens per second of a reply, once its prompt is read."""

    def measure() -> float:
        since = server.mark()
        for body in coding:
            server.ask(body)
        requests = server.completed(since, len(coding))
        return sum(r["output_tokens"] for r in requests) / sum(map(decode_seconds, requests))

    measure()
    best = max(measure() for _ in range(TRIALS))
    compare("generation_of_1", best, 1 - SLOWER, record=record)


def test_passes_of_four_conversations(server: Server, coding: list[Json], *, record: bool) -> None:
    """Milliseconds from one pass of a reply to its next beside three others.

    Side by side, rounding picks one of a few replies, and drafts fit some better. That
    decides how many passes a reply takes, but hardly how long one lasts.
    """

    def measure() -> float:
        since = server.mark()
        with ThreadPoolExecutor(len(coding)) as pool:
            list(pool.map(server.ask, coding))
        seconds = sum(map(decode_seconds, server.completed(since, len(coding))))
        return 1000 * seconds / server.passes(since, len(coding))

    measure()
    typical = median(measure() for _ in range(3 * TRIALS))
    compare("pass_of_4_milliseconds", typical, 1 + SLOWER, record=record)


def test_reading_a_long_prompt(server: Server, *, record: bool) -> None:
    def measure(trial: int) -> float:
        since = server.mark()
        server.ask(question(notes(f"speed-{trial}", 25_000), max_tokens=1))
        [request] = server.completed(since)
        assert request["reused_prompt_tokens"] < COLD
        return request["input_tokens"] / request["prefill_seconds"]

    best = max(measure(trial) for trial in range(TRIALS))
    compare("prompt", best, 1 - SLOWER, record=record)


def test_a_follow_up_starts_soon(server: Server, *, record: bool) -> None:
    document = notes("soon", 25_000)
    server.ask(question(document, max_tokens=1))

    def measure(trial: int) -> float:
        since = server.mark()
        server.ask(question(f"{document}\nWhat is on line {trial + 1}?", max_tokens=1))
        [request] = server.completed(since)
        return request["prefill_seconds"]

    best = min(measure(trial) for trial in range(TRIALS))
    compare("follow_up_seconds", best, 1.5, record=record)


@contextmanager
def peak_memory(server: Server) -> Generator[list[int]]:
    """Collect the MiB of GPU memory that the server holds, several times a second."""
    assert server.process
    process = str(server.process.pid)
    seen: list[int] = []
    done = threading.Event()

    def watch() -> None:
        query = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader"]
        while not done.wait(0.1):
            for line in subprocess.check_output(query, text=True).splitlines():
                pid, used = line.split(", ")
                if pid == process:
                    seen.append(int(used.split()[0]))

    thread = threading.Thread(target=watch)
    thread.start()
    try:
        yield seen
    finally:
        done.set()
        thread.join()


def test_memory(server: Server, coding: list[Json], media: dict[str, str], *, record: bool) -> None:
    """A video while the other conversations go on, which needs the most."""
    source = {"type": "base64", "media_type": "video/mp4", "data": media["video/mp4"]}
    video = question([{"type": "video", "source": source}, {"type": "text", "text": "Describe."}])
    with peak_memory(server) as seen, ThreadPoolExecutor(4) as pool:
        list(pool.map(server.ask, [*coding[:3], video]))
    assert seen
    recorded = json.loads(RECORD.read_text()) if RECORD.exists() else {}
    limit = 1 + MORE_MIB / recorded.get("memory_mib", max(seen))
    compare("memory_mib", max(seen), limit, record=record)
