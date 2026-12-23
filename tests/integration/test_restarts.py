"""The cache file, which carries conversations from one run of the server to the next."""

import json
import zlib
from collections.abc import Callable, Generator
from pathlib import Path

import pytest

from benchmark import notes
from outshine import COLD, Json, Server, question

END = 12  # length and checksum of the index


@pytest.fixture
def stopped(server: Server) -> Generator[Server]:
    """Return the server, which runs again after the test whatever happened."""
    yield server
    if server.process is None:
        server.start()


def body(name: str) -> Json:
    return question(notes(name, 6000) + "\nReply with only the first word of line 1.")


def test_conversations_outlive_the_server(stopped: Server) -> None:
    before = stopped.ask(body("restart"))
    stopped.stop()
    stopped.start()
    since = stopped.mark()
    after = stopped.ask(body("restart"))
    assert after["content"] == before["content"]
    [measured] = stopped.completed(since)
    assert measured["reused_prompt_tokens"] > 0.9 * measured["input_tokens"]


def cut_short(path: Path) -> None:
    with path.open("r+b") as file:
        file.truncate(path.stat().st_size // 2)


def change_a_page(path: Path) -> None:
    with path.open("r+b") as file:
        byte = file.read(1)
        file.seek(0)
        file.write(bytes([byte[0] ^ 1]))


def take_from_another_model(path: Path) -> None:
    """Rewrite the index as an intact file of a server with other weights has it."""
    with path.open("r+b") as file:
        file.seek(-END, 2)
        length = int.from_bytes(file.read(8), "little")
        file.seek(-END - length, 2)
        index = json.loads(file.read(length))
        index["key"] = index["key"].replace("model", "other")
        changed = json.dumps(index).encode()
        file.seek(-END - length, 2)
        file.write(changed)
        file.write(len(changed).to_bytes(8, "little") + zlib.crc32(changed).to_bytes(4, "little"))
        file.truncate()


@pytest.mark.parametrize(
    ("spoil", "reason"),
    [
        (cut_short, ""),  # what it takes for an index depends on the bytes at the cut
        (change_a_page, "page 0 is damaged"),
        (take_from_another_model, "the file belongs to another model or setup"),
    ],
)
def test_a_file_that_does_not_fit_is_ignored(
    stopped: Server, spoil: Callable[[Path], None], reason: str
) -> None:
    before = stopped.ask(body("spoiled"))
    stopped.stop()
    spoil(stopped.cache)
    since = stopped.mark()
    stopped.start()
    warning = next(line for line in stopped.logged(since).splitlines() if "WARN" in line)
    assert "starting without the cache file" in warning
    assert reason in warning
    since = stopped.mark()
    assert stopped.ask(body("spoiled"))["content"] == before["content"]
    [measured] = stopped.completed(since)
    assert measured["reused_prompt_tokens"] < COLD
