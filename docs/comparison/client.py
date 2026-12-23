"""A client for any server of the Messages API. `URL` names it, http://127.0.0.1:8001 unless set."""
import json, os, pathlib, time, urllib.request

DATA = pathlib.Path(__file__).parent / "data"
URL = os.getenv("URL", "http://127.0.0.1:8001") + "/v1/"
INPUT = ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")


def post(path, body):
    """The reply, its headers and the seconds it took, the round trip included."""
    request = urllib.request.Request(URL + path, json.dumps(body).encode(), {"content-type": "application/json"})
    start = time.perf_counter()
    with urllib.request.urlopen(request, timeout=300) as reply:
        value = json.load(reply)
    return value, reply.headers, time.perf_counter() - start


def model():
    with urllib.request.urlopen(URL + "models") as reply:
        return json.load(reply)["data"][0]["id"]


def ask(body, **changes):
    """Token usage and seconds of a Messages request."""
    reply, _, seconds = post("messages", {**body, **changes})
    return reply["usage"], seconds


def input_tokens(usage):
    return sum(usage.get(k) or 0 for k in INPUT)


def rate(rows):
    return sum(r["tokens"] for r in rows) / sum(r["seconds"] for r in rows)


def save(kind, label, rows):
    path = DATA / kind / f"{label}.json"
    path.write_text(json.dumps(rows))
    return path
