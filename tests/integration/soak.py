"""Lets random clients loose on one server, for faults that only show after a while.

Eleven clients grow, continue, edit and take over conversations, send pictures and damaged
requests, and hang up. The server restarts every 15 minutes. Each document they send has a
code word of its own, so a reply with a code word that its conversation does not hold is a
leak from another one, whatever the model does.

A wrong answer about a document that the conversation does hold can be the model's fault.
Those requests are saved, and `--replay` asks them again, one at a time.
"""

import argparse
import base64
import io
import json
import random
import re
import subprocess
import sys
import threading
import time
import traceback
import urllib.error
from collections import Counter
from collections.abc import Callable, Generator
from contextlib import contextmanager
from pathlib import Path
from typing import IO, NamedTuple

from PIL import Image

from benchmark import MODEL, WORDS
from outshine import MESSAGES, ROOT, THINKING, Json, Server, data, text, user
from test_damage import SEEDS, damaged, undamaged

CONTEXT = 1_048_576
SETTINGS = {
    "OUTSHINE_SHARED_CONTEXT": str(CONTEXT),
    # Small, so that conversations are dropped from it.
    "OUTSHINE_HOST_CACHE_MIB": "6144",
}
CLIENTS = 11
PATIENCE = 900
"""Seconds that a request may take."""
RESTART_AFTER = 900
SURELY_FITS = 700_000
"""Tokens of a conversation that the server has no reason to refuse, as they are estimated."""
CODE = re.compile(r"\b[A-Z]{3}-\d{6}\b")
SYSTEMS = [
    "You are a careful assistant. Answer briefly.",
    "You review field notes.\n"
    + "\n".join(f"Rule {i}: keep item {i * 7919 % 1000} in mind." for i in range(1500)),
    "You are a coding agent.\n" + (ROOT / "engine/engine.blood").read_text(),
]
PICTURES = [(64, 48), (640, 480), (1280, 800), (2560, 1440), (4000, 3000)]


class Document(NamedTuple):
    name: str
    code: str


class Turn(NamedTuple):
    question: str | list[Json]
    answer: list[Json]
    tokens: int
    """About as many as the question has."""
    about: Document | None


class Conversation(NamedTuple):
    """Never changed, so that another client can take it over at any time."""

    system: str
    turns: tuple[Turn, ...] = ()

    def documents(self) -> list[Document]:
        return [turn.about for turn in self.turns if turn.about]

    def tokens(self) -> int:
        return sum(turn.tokens for turn in self.turns)

    def messages(self) -> list[Json]:
        return [
            message
            for turn in self.turns
            for message in (user(turn.question), {"role": "assistant", "content": turn.answer})
        ]


class Gate:
    """Lets clients in, and keeps them out while the server restarts."""

    def __init__(self) -> None:
        self.changed = threading.Condition()
        self.inside = 0
        self.is_closed = False

    @contextmanager
    def entered(self) -> Generator[None]:
        with self.changed:
            self.changed.wait_for(lambda: not self.is_closed)
            self.inside += 1
        try:
            yield
        finally:
            with self.changed:
                self.inside -= 1
                self.changed.notify_all()

    @contextmanager
    def closed(self) -> Generator[None]:
        with self.changed:
            self.is_closed = True
            if not self.changed.wait_for(lambda: self.inside == 0, 2 * PATIENCE):
                raise TimeoutError(f"{self.inside} clients never got their answers")
        try:
            yield
        finally:
            with self.changed:
                self.is_closed = False
                self.changed.notify_all()


class Soak:
    """One server, its clients and what they found."""

    def __init__(self, seed: str, directory: Path) -> None:
        self.server = Server(directory, CONTEXT, SETTINGS)
        self.directory = directory
        self.gate = Gate()
        self.over = threading.Event()
        self.lock = threading.Lock()
        self.owners: dict[str, int] = {}
        """The clients that made up the code words."""
        self.counts: Counter[str] = Counter()
        self.extremes: dict[str, float] = {}
        self.clients = [Client(self, i, random.Random(f"{seed}-{i}")) for i in range(CLIENTS)]

    def count(self, what: str) -> None:
        with self.lock:
            self.counts[what] += 1

    def note(self, what: str, value: float, pick: Callable[[float, float], float] = max) -> None:
        with self.lock:
            self.extremes[what] = round(pick(self.extremes.get(what, value), value), 1)

    def save(self, file: str, record: Json) -> None:
        with self.lock, (self.directory / file).open("a") as lines:
            lines.write(json.dumps(record) + "\n")

    def problem(self, what: str, **details: object) -> None:
        self.count("problems")
        self.save("problems.jsonl", {"at": time.strftime("%T"), "problem": what, **details})
        print("PROBLEM:", what, str(details)[:1000], flush=True)

    def document(self, client: int, chance: random.Random, words: int) -> tuple[Document, str]:
        code = "".join(chance.choices("ABCDEFGHJKLMNPQRSTUVWXYZ", k=3))
        code += f"-{chance.randrange(10**6):06}"
        with self.lock:
            self.owners[code] = client
            document = Document(f"{chance.choice(WORDS)} {len(self.owners)}", code)
        lines = [" ".join(chance.choices(WORDS, k=12)) for _ in range(words // 12)]
        lines.insert(
            chance.randrange(len(lines) + 1),
            f"The code word of the notes '{document.name}' is {code}.",
        )
        return document, "\n".join([f"Notes '{document.name}':", *lines])

    def run(self, minutes: float) -> None:
        end = time.monotonic() + 60 * minutes
        pause = min(30 * minutes, RESTART_AFTER)
        try:
            self.server.start()
            for thread in (*self.clients, threading.Thread(target=self.watch, daemon=True)):
                thread.start()
            while not self.over.wait(min(pause, max(0, end - time.monotonic()))):
                if time.monotonic() >= end:
                    break
                self.restart()
            with self.gate.closed():
                self.over.set()
            self.server.stop()
        except (AssertionError, RuntimeError, OSError, subprocess.TimeoutExpired) as error:
            self.problem("the server does not start or stop", error=str(error))
        finally:
            self.over.set()
            if self.server.process:
                self.server.process.kill()

    def restart(self) -> None:
        with self.gate.closed():
            self.server.stop()
            self.server.start()
        self.count("restarts")

    def watch(self) -> None:
        """Check every second that the server is there, and how much memory is left."""
        failures = 0
        while not self.over.wait(1):
            process = self.server.process
            if self.gate.is_closed or not process:
                continue
            try:
                self.measure(process.pid)
                failures = 0
            except OSError as error:
                failures += 1
                if process.poll() is not None and not self.gate.is_closed:
                    log = self.server.logged(0)[-3000:]
                    self.problem("the server ended", code=process.returncode, log=log)
                    self.over.set()
                elif failures == 5:
                    self.problem("no answer about the server's health", error=repr(error))

    def measure(self, pid: int) -> None:
        start = time.monotonic()
        self.server.get("/health")
        self.note("slowest health check, ms", 1000 * (time.monotonic() - start))
        query = ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits"]
        free = subprocess.run(query, check=True, capture_output=True, text=True).stdout
        self.note("least free GPU memory, MiB", int(free), min)
        pages = int(Path(f"/proc/{pid}/statm").read_text().split()[1])
        self.note("most memory of the server, MiB", pages / 256)


class Client(threading.Thread):
    def __init__(self, soak: Soak, index: int, chance: random.Random) -> None:
        super().__init__(daemon=True)
        self.soak = soak
        self.index = index
        self.chance = chance
        # The first client has one conversation that takes most of the context.
        self.longest_document, self.longest = (
            (250_000, 900_000) if index == 0 else (40_000, 250_000)
        )
        self.new()

    def run(self) -> None:
        while not self.soak.over.is_set():
            with self.soak.gate.entered():
                if self.soak.over.is_set():
                    return
                action = self.chance.choices(list(ACTIONS), list(ACTIONS.values()))[0]
                try:
                    action(self)
                except Exception:  # noqa: BLE001 - whatever it is, the others go on
                    self.soak.problem(
                        "a request failed", client=self.index, error=traceback.format_exc()
                    )

    def new(self) -> None:
        self.conversation = Conversation(self.chance.choice(SYSTEMS))

    def grow(self) -> None:
        # As many short documents as long ones.
        words = int(60 * (self.longest_document / 60) ** self.chance.random())
        tokens = int(1.5 * words) + 50
        if self.conversation.tokens() + tokens > self.longest:
            self.new()
        document, notes = self.soak.document(self.index, self.chance, words)
        self.ask(f"{notes}\n\n{question_about(document)}", tokens, document)

    def recall(self) -> None:
        if documents := self.conversation.documents():
            document = self.chance.choice(documents)
            self.ask(question_about(document), 50, document)
        else:
            self.grow()

    def write_much(self) -> None:
        last = self.chance.randrange(20, 400)
        self.ask(f"Write the integers from 1 to {last} in one line, separated by spaces.", 50)

    def show_picture(self) -> None:
        file = io.BytesIO()
        picture = Image.effect_noise(self.chance.choice(PICTURES), 60).convert("RGB")
        picture.save(file, "JPEG", quality=70)
        source = {
            "type": "base64",
            "media_type": "image/jpeg",
            "data": base64.b64encode(file.getvalue()).decode(),
        }
        request = {"type": "text", "text": "Describe this picture in one sentence."}
        self.ask([{"type": "image", "source": source}, request], 5000)

    def go_back(self) -> None:
        """Forget the latest turns, like when an earlier message is edited."""
        turns = self.conversation.turns
        kept = turns[: self.chance.randrange(len(turns) + 1)]
        self.conversation = self.conversation._replace(turns=kept)

    def take_over(self) -> None:
        """Go on with the conversation of another client, which goes on with it too."""
        self.conversation = self.chance.choice(self.soak.clients).conversation

    def damage(self) -> None:
        path = self.chance.choice(list(SEEDS))
        body = damaged(json.loads(undamaged(path)), self.chance)
        self.soak.count("damaged requests")
        try:
            with self.soak.server.send(path, body, PATIENCE) as response:
                response.read()
        except urllib.error.HTTPError as error:
            with error:
                answer = error.read().decode()
            if error.code not in {400, 503}:
                self.soak.problem("a damaged request", code=error.code, answer=answer)

    def rest(self) -> None:
        self.soak.over.wait(6 * self.chance.random())

    def ask(self, question: str | list[Json], tokens: int, about: Document | None = None) -> None:
        """Add a turn to the conversation if the server answers, and check the answer."""
        chance = self.chance
        body: Json = {
            "model": MODEL,
            "system": self.conversation.system,
            "messages": [*self.conversation.messages(), user(question)],
            "max_tokens": 3000,
            "temperature": chance.choice([0, 0, 1]),
            "output_config": {"effort": chance.choice(["low", "low", "high"])},
        }
        if chance.random() < 0.5:
            body["thinking"] = THINKING
        hangs_up_after = chance.randrange(1, 60) if chance.random() < 0.12 else None
        size = self.conversation.tokens() + tokens
        start = time.monotonic()
        try:
            reply = self.send(body, hangs_up_after)
        except urllib.error.HTTPError as error:
            with error:
                answer = error.read().decode()
            self.soak.count(f"refused with {error.code}")
            # The queue can be full, and the conversation too long.
            if error.code != 503 and (error.code != 400 or size < SURELY_FITS):
                self.soak.problem("a refusal", code=error.code, answer=answer, tokens=size)
            if error.code == 400:
                self.new()
            return
        self.soak.note("slowest reply, s", time.monotonic() - start)
        if reply is None:
            self.soak.count("hung up")
            return
        self.soak.count("replies")
        turn = Turn(question, reply["content"], tokens, about)
        self.check(body, reply, size, about)
        if turn.answer:
            turns = (*self.conversation.turns, turn)
            self.conversation = self.conversation._replace(turns=turns)

    def send(self, body: Json, hangs_up_after: int | None) -> Json | None:
        """Return the reply, or nothing if the client hung up before its end."""
        server = self.soak.server
        if hangs_up_after is None and self.chance.random() < 0.5:
            with server.open(MESSAGES, body, PATIENCE) as response:
                return json.load(response)
        with server.open(MESSAGES, {**body, "stream": True}, PATIENCE) as stream:
            return streamed(stream, hangs_up_after)

    def check(self, body: Json, reply: Json, size: int, about: Document | None) -> None:
        soak = self.soak
        said = json.dumps(reply["content"])
        held = {document.code for document in self.conversation.documents()}
        if about:
            held.add(about.code)
        for code in set(CODE.findall(said)) - held:
            if code in soak.owners:
                soak.problem("A LEAK", client=self.index, code=code, owner=soak.owners[code])
                soak.save("leaks.jsonl", {"code": code, "said": said, "body": body})
        if not about:
            return
        if about.code in text(reply):
            soak.count("right answers")
        else:
            soak.count(f"wrong answers that ended with {reply['stop_reason']}")
            soak.save(
                "wrong.jsonl",
                {"code": about.code, "said": text(reply), "tokens": size, "body": body},
            )


ACTIONS: dict[Callable[[Client], None], int] = {
    Client.grow: 30,
    Client.recall: 30,
    Client.write_much: 8,
    Client.go_back: 8,
    Client.rest: 8,
    Client.show_picture: 6,
    Client.take_over: 6,
    Client.damage: 6,
    Client.new: 5,
}
"""What clients do, and how often."""


def question_about(document: Document) -> str:
    return f"Reply with only the code word of the notes '{document.name}'."


def streamed(stream: IO[bytes], hangs_up_after: int | None) -> Json | None:
    """Put the events of a stream together, or return nothing after so many of them."""
    blocks: list[Json] = []
    stop = None
    for n, event in enumerate(data(stream)):
        if n == hangs_up_after:
            return None
        assert event["type"] != "error", event
        if event["type"] == "content_block_start":
            blocks.append(event["content_block"])
        if event["type"] == "content_block_delta":
            for field, part in event["delta"].items():
                if field != "type":
                    blocks[-1][field] = blocks[-1].get(field, "") + part
        if event["type"] == "message_delta":
            stop = event["delta"]["stop_reason"]
    assert stop, f"the stream has no end: {str(blocks)[-300:]}"
    return {"content": blocks, "stop_reason": stop}


def replay(file: Path, directory: Path) -> None:
    server = Server(directory, CONTEXT, SETTINGS)
    server.start()
    try:
        for line in file.read_text().splitlines():
            case = json.loads(line)
            with server.open(MESSAGES, {**case["body"], "temperature": 0}, PATIENCE) as response:
                said = text(json.load(response))
            verdict = "right now, so look closer" if case["code"] in said else "the model"
            print(f"{case['code']} in {case['tokens']} tokens: {verdict}")
            print(f"  then: {case['said'][:100]!r}\n  now:  {said[:100]!r}", flush=True)
    finally:
        server.stop()
        server.cache.unlink(missing_ok=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--minutes", type=float, default=45)
    parser.add_argument("--seed", help="for clients that begin the same as in another run")
    parser.add_argument("--replay", type=Path, metavar="FILE", help="a wrong.jsonl to ask again")
    args = parser.parse_args()
    name = time.strftime("%Y%m%d-%H%M%S")
    directory = ROOT / "artifacts/soak" / name
    directory.mkdir(parents=True)
    if args.replay:
        replay(args.replay, directory)
        return 0
    soak = Soak(args.seed or name, directory)
    print(f"seed {args.seed or name}, results in {directory}", flush=True)
    soak.run(args.minutes)
    log = soak.server.logged(0).splitlines()
    errors = [line for line in log if re.search(r"\bERROR\b|panic|trap", line)]
    print(json.dumps({**soak.counts, **soak.extremes, "errors in the log": errors[:20]}, indent=2))
    if soak.counts["problems"]:
        return 1
    # It has gigabytes.
    soak.server.cache.unlink(missing_ok=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
