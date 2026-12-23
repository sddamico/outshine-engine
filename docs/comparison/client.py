"""A client for any server of the Messages API. `URL` names it, http://127.0.0.1:8001 unless set."""

import json
import os
import pathlib
import time
import urllib.request
from http.client import HTTPMessage
from typing import Any

type Json = dict[str, Any]

DATA = pathlib.Path(__file__).parent / "data"
URL = os.getenv("URL", "http://127.0.0.1:8001") + "/v1/"
INPUT = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def post(path: str, body: Json) -> tuple[Json, HTTPMessage, float]:
    """Return the reply, its headers and the seconds it took, the round trip included."""
    request = urllib.request.Request(
        URL + path, json.dumps(body).encode(), {"content-type": "application/json"}
    )
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as reply:
        value = json.load(reply)
    return value, reply.headers, time.perf_counter() - start


def model() -> str:
    with urllib.request.urlopen(URL + "models") as reply:
        return json.load(reply)["data"][0]["id"]


def ask(body: Json, **changes: object) -> tuple[Json, float]:
    """Return the token usage and seconds of a Messages request."""
    reply, _, seconds = post("messages", {**body, **changes})
    return reply["usage"], seconds


def input_tokens(usage: Json) -> int:
    return sum(usage.get(k) or 0 for k in INPUT)


def rate(rows: list[Json]) -> float:
    return sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)


def save(kind: str, label: str, rows: list[Json] | Json) -> pathlib.Path:
    path = DATA / kind / f"{label}.json"
    path.write_text(json.dumps(rows))
    return path
