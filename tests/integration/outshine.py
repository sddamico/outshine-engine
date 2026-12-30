"""Runs a real server and talks to it, for the integration tests."""

import json
import os
import re
import signal
import socket
import subprocess
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from http.client import HTTPResponse
from pathlib import Path
from typing import IO, Any, NamedTuple

from benchmark import MODEL, parse_log_line

type Json = dict[str, Any]

ROOT = Path(__file__).resolve().parents[2]
MESSAGES = "/v1/messages"
RESPONSES = "/v1/responses"
COMPLETIONS = "/v1/chat/completions"
GEMINI_MODEL = f"/v1beta/models/{MODEL}"
GEMINI = f"{GEMINI_MODEL}:streamGenerateContent?alt=sse"
CONTEXT = 262_144
COLD = 256
"""Prompts that share no text still begin with up to this many equal tokens."""
THINKING = {"type": "adaptive", "display": "summarized"}
SETTINGS = {
    "OUTSHINE_CONVERSATIONS": "8",
    "OUTSHINE_SHARED_CONTEXT": str(3 * CONTEXT),
    "OUTSHINE_HOST_CACHE_MIB": "8192",
    "OUTSHINE_REASONING_GUARD": "1",
    "OUTSHINE_DEFAULT_TEMPERATURE": "0",
}


class Refusal(NamedTuple):
    status: int
    body: Json


class Server:
    """The engine with every feature on, set up like for eight coding agents."""

    def __init__(
        self, directory: Path, context: int = CONTEXT, settings: dict[str, str] | None = None
    ) -> None:
        self.binary = Path(os.environ.get("OUTSHINE_BINARY", ROOT / "target/outshine-engine"))
        checkpoint = os.environ.get("OUTSHINE_MODEL", ROOT / "models/Muse-Glimmer-1.5-30B-NVFP4")
        self.checkpoint = Path(checkpoint).resolve()
        self.context = context
        self.settings = SETTINGS | (settings or {})
        self.cache = directory / "conversations.cache"
        self.log = directory / "server.log"
        with socket.socket() as probe:
            probe.bind(("127.0.0.1", 0))
            self.port: int = probe.getsockname()[1]
        self.process: subprocess.Popen[bytes] | None = None

    def start(self) -> None:
        drafter = self.checkpoint.with_name(self.checkpoint.name + "-assistant")
        # Settings of the caller's shell must not change what is tested.
        env = {k: v for k, v in os.environ.items() if not k.startswith("OUTSHINE_")}
        env |= self.settings
        env |= {"OUTSHINE_DFLASH_DIR": str(drafter), "OUTSHINE_CACHE_FILE": str(self.cache)}
        command = [self.binary, "serve", self.checkpoint, str(self.port), str(self.context)]
        with self.log.open("ab") as log:
            self.process = subprocess.Popen(command, env=env, stdout=log, stderr=log)
        deadline = time.monotonic() + 120
        while not self.healthy():
            if self.process.poll() is not None or time.monotonic() > deadline:
                self.process.kill()
                raise RuntimeError(f"the server did not start:\n{self.log.read_text()[-2000:]}")
            time.sleep(0.2)

    def healthy(self) -> bool:
        try:
            return self.get("/health")["status"] == "ok"
        except urllib.error.URLError:
            return False

    def stop(self) -> None:
        if self.process:
            self.process.send_signal(signal.SIGTERM)
            code = self.process.wait(timeout=60)
            self.process = None
            assert code == 0, f"the server ended with {code}:\n{self.log.read_text()[-2000:]}"

    def get(self, path: str) -> Json:
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}{path}", timeout=5) as response:
            return json.load(response)

    def open(self, path: str, body: object, timeout: float = 240) -> HTTPResponse:
        return self.send(path, json.dumps(body).encode(), timeout)

    def send(
        self, path: str, body: bytes, timeout: float = 240, kind: str = "application/json"
    ) -> HTTPResponse:
        request = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}", body, {"Content-Type": kind}
        )
        return urllib.request.urlopen(request, timeout=timeout)

    def ask(self, body: Json, path: str = MESSAGES) -> Json:
        with self.open(path, {"model": MODEL, **body}) as response:
            return json.load(response)

    def events(self, body: Json, path: str = MESSAGES) -> list[Json]:
        body = {"model": MODEL, "stream": True, **body}
        with self.open(path, body) as response:
            return list(data(response))

    def refusal(self, body: object, path: str = MESSAGES) -> Refusal:
        try:
            with self.open(path, body) as response:
                raise AssertionError(f"accepted: {response.read()[:500]}")
        except urllib.error.HTTPError as error:
            with error:
                return Refusal(error.code, json.load(error))

    def mark(self) -> int:
        return self.log.stat().st_size

    def completed(self, since: int, count: int = 1) -> list[Json]:
        """Wait for `count` requests to end after `since` and return what the server measured."""
        return self.wait_for(
            lambda log: [fields for line in log.splitlines() if (fields := parse_log_line(line))],
            since,
            count,
        )

    def passes(self, since: int, count: int = 1) -> int:
        """Wait for `count` replies to end after `since` and return how many passes they took."""
        found = self.wait_for(lambda log: re.findall(r" verifies=(\d+)", log), since, count)
        return sum(map(int, found))

    def wait_for[T](self, find: Callable[[str], list[T]], since: int, count: int) -> list[T]:
        deadline = time.monotonic() + 10
        while len(found := find(self.logged(since))) < count:
            assert time.monotonic() < deadline, f"{len(found)} of {count} logged"
            time.sleep(0.05)
        return found

    def logged(self, since: int) -> str:
        with self.log.open("rb") as log:
            log.seek(since)
            return re.sub(r"\x1b\[[0-9;]*m", "", log.read().decode())


def assert_continued(first: Json, second: Json) -> None:
    """Check that the second request found the first one and its whole reply in the cache.

    A reply that comes back changed, say without its reasoning, would be read again.
    """
    held = first["input_tokens"] + first["output_tokens"]
    # The last token of a reply was never read, and one that ends the turn may be spelled anew.
    assert second["reused_prompt_tokens"] >= held - 2, (first, second)


def data(response: IO[bytes]) -> Iterator[Json]:
    for line in response:
        # Chat Completions ends its streams with a word.
        if line.startswith(b"data: ") and line != b"data: [DONE]\n":
            yield json.loads(line[6:])


def user(content: str | list[Json]) -> Json:
    return {"role": "user", "content": content}


def question(content: str | list[Json], **options: object) -> Json:
    """Build a Messages request with a short, visible answer."""
    return {
        "messages": [user(content)],
        "max_tokens": 256,
        "output_config": {"effort": "low"},
        **options,
    }


def text(reply: Json) -> str:
    return "".join(b["text"] for b in reply["content"] if b["type"] == "text").strip()
