"""Requests that arrive damaged. `tools/fuzz.sh` tries far more of them without the model."""

import base64
import json
import random
import re
import urllib.error
from collections.abc import Iterator
from typing import Any

import pytest

from outshine import COMPLETIONS, GEMINI, MESSAGES, RESPONSES, ROOT, Json, Server, question, text

SEEDS = {
    MESSAGES: "messages",
    RESPONSES: "responses",
    COMPLETIONS: "completions",
    GEMINI: "gemini",
}
VALUES = [None, True, -1, 2**64, 0.5, "", "<|eot|>", [], {}, [[]], {"type": "text"}]


def undamaged(path: str) -> bytes:
    """Return a request that uses most of what the API at `path` has."""
    image = base64.b64encode((ROOT / "fuzz/seeds/image/alpha.png").read_bytes())
    pdf = base64.b64encode((ROOT / "engine/testdata/pages.pdf").read_bytes())
    # The first byte is the API's number, and the images and PDFs are stubs.
    whole = (ROOT / "fuzz/seeds/request" / SEEDS[path]).read_bytes()[1:]
    for kind, file in ((b"image/png", image), (b"application/pdf", pdf)):
        whole = re.sub(kind + rb'(;base64,|","data":")YQ==', kind + rb"\g<1>" + file, whole)
    return whole


def places(value: Json | list[Any]) -> Iterator[tuple[Any, Any]]:
    """Walk over all fields and items, as the containers and their keys."""
    for key, inner in value.items() if isinstance(value, dict) else enumerate(value):
        yield value, key
        if isinstance(inner, dict | list):
            yield from places(inner)


def damaged(body: Json, chance: random.Random) -> bytes:
    """Change one value, or the bytes."""
    kind = chance.choice(["value", "value", "value", "missing", "cut", "byte"])
    if kind in {"value", "missing"}:
        container, key = chance.choice(list(places(body)))
        if kind == "value":
            container[key] = chance.choice(VALUES)
        else:
            del container[key]
    data = bytearray(json.dumps(body).encode())
    if kind == "cut":
        del data[chance.randrange(len(data)) :]
    if kind == "byte":
        data[chance.randrange(len(data))] = chance.randrange(256)
    return bytes(data)


@pytest.mark.parametrize("path", SEEDS)
def test_damaged_requests_are_answered_or_refused(server: Server, path: str) -> None:
    chance = random.Random(SEEDS[path])
    whole = undamaged(path)
    refused = 0
    requests = 150
    for _ in range(requests):
        body = damaged(json.loads(whole), chance)
        try:
            with server.send(path, body) as response:
                response.read()
        except urllib.error.HTTPError as error:
            with error:
                assert error.code == 400, (body, error.read())
            refused += 1
    assert 0 < refused < requests
    assert text(server.ask(question("What is 19 + 23? Reply with only the number."))) == "42"
