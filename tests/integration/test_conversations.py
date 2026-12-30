"""Requests that share the server must not notice each other."""

import json
import socket
import time
import urllib.error
from concurrent.futures import ThreadPoolExecutor

from benchmark import MODEL, notes
from outshine import (
    COLD,
    MESSAGES,
    THINKING,
    Server,
    assert_continued,
    data,
    question,
    text,
    user,
)

COUNT = question(
    "Write the integers from 1 to 60 in one line, separated by spaces.", max_tokens=2000
)
COUNTED = " ".join(map(str, range(1, 61)))


def test_a_follow_up_reads_only_what_is_new(server: Server) -> None:
    history = [user(notes("follow-up", 6000) + "\nReply with only the first word of line 1.")]
    body = question("", messages=history, thinking=THINKING)
    since = server.mark()
    reply = server.ask(body)
    history += [
        {"role": "assistant", "content": reply["content"]},
        user("And of line 2?"),
    ]
    server.ask(body)
    first, second = server.completed(since, 2)
    assert first["reused_prompt_tokens"] < COLD
    assert_continued(first, second)


def test_a_conversation_returns_after_others_took_its_place(server: Server) -> None:
    documents = [notes(f"displaced-{i}", 6000) for i in range(10)]
    bodies = [question(f"{d}\nReply with only the first word of line 1.") for d in documents]
    first = server.ask(bodies[0])
    for body in bodies[1:]:
        server.ask(body)
    since = server.mark()
    again = server.ask(bodies[0])
    assert again["content"] == first["content"]
    [measured] = server.completed(since)
    assert measured["reused_prompt_tokens"] > 0.9 * measured["input_tokens"]


def test_four_at_once_keep_to_their_own_text(server: Server) -> None:
    """Copying leaves the model no choice, so that rounding can't change the replies."""
    pieces = [notes(f"copied-{i}", 1000).strip() for i in range(4)]
    task = "Repeat this text exactly, in one code block with nothing before or after it:"
    bodies = [question(f"{task}\n{piece}", max_tokens=4000) for piece in pieces]
    with ThreadPoolExecutor(len(bodies)) as pool:
        replies = [text(reply) for reply in pool.map(server.ask, bodies)]
    copies = ["\n".join(reply.splitlines()[1:-1]).strip() for reply in replies]
    assert copies == pieces


def test_clients_that_hang_up_free_their_places(server: Server) -> None:
    long = {
        "model": MODEL,
        "stream": True,
        **question("Write a story of 5,000 words.", max_tokens=20_000),
    }
    with ThreadPoolExecutor(1) as pool:
        since = server.mark()
        streams = [server.open(MESSAGES, long) for _ in range(3)]
        for stream in streams:
            events = data(stream)
            while next(events)["type"] != "content_block_delta":
                pass
        beside = pool.submit(server.ask, COUNT)
        for stream in streams:
            stream.close()
        assert text(beside.result()) == COUNTED
    deadline = time.monotonic() + 5
    while server.logged(since).count("client disconnected") < len(streams):
        assert time.monotonic() < deadline, server.logged(since)
        time.sleep(0.05)
    with ThreadPoolExecutor(4) as pool:
        assert [text(reply) for reply in pool.map(server.ask, [COUNT] * 4)] == [COUNTED] * 4


def test_clients_that_say_nothing_hold_up_no_one(server: Server) -> None:
    idle = [socket.create_connection(("127.0.0.1", server.port)) for _ in range(120)]
    try:
        assert server.healthy()
    finally:
        for client in idle:
            client.close()


def test_a_long_prompt_holds_up_no_one_and_waits_for_its_client(server: Server) -> None:
    body = question(notes("long", 100_000) + "\nReply with only the first word of line 1.")
    since = server.mark()
    with server.open(MESSAGES, {"model": MODEL, "stream": True, **body}) as stream:
        assert next(data(stream))["type"] == "message_start"
        assert text(server.ask(COUNT)) == COUNTED
        [short] = server.completed(since)
        assert short["input_tokens"] < COLD, "the long prompt was read first"
    deadline = time.monotonic() + 5
    while "client disconnected" not in server.logged(since):
        assert time.monotonic() < deadline, server.logged(since)
        time.sleep(0.05)
    since = server.mark()
    server.ask(body)
    [measured] = server.completed(since)
    assert measured["reused_prompt_tokens"] > 10_000


def test_a_full_queue_refuses_what_does_not_fit(server: Server) -> None:
    """32 requests can wait for the engine, and it lets more in as it gets to them."""

    def ask(_: int) -> str:
        try:
            return text(server.ask(COUNT))
        except urllib.error.HTTPError as error:
            with error:
                return f"{error.code} {json.load(error)['error']['message']}"

    with ThreadPoolExecutor(120) as pool:
        replies = list(pool.map(ask, range(120)))
    assert set(replies) == {COUNTED, "503 inference queue is full"}
    assert replies.count(COUNTED) >= 32
