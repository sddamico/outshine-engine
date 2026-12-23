"""Exercise visible answers, the sliding-window boundary, and decode stopping."""

import json
import time
import urllib.request
from typing import Any

type Json = dict[str, Any]


def generate(prompt: str, **options: object) -> tuple[str, Json]:
    body: Json = {
        "model": "muse-glimmer-1.5-30b",
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0,
        "output_config": {"effort": "low"},
        "max_tokens": 256,
    }
    body.update(options)
    request = urllib.request.Request(
        "http://127.0.0.1:8001/v1/messages",
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    start = time.monotonic()
    with urllib.request.urlopen(request, timeout=120) as response:
        result = json.load(response)
    text = "".join(block["text"] for block in result["content"] if block["type"] == "text")
    print(
        round(time.monotonic() - start, 3),
        result["usage"],
        result["stop_reason"],
        text[:80],
        flush=True,
    )
    return text.strip(), result


if __name__ == "__main__":
    for budget in (1, 2, 15, 16, 17):
        _, reply = generate("List every integer from 1 through 1000.", max_tokens=budget)
        assert reply["usage"]["output_tokens"] == budget and reply["stop_reason"] == "max_tokens"
    for length, code in [(0, "amber"), (1900, "teal"), (2600, "indigo"), (0, "violet")]:
        prompt = f"The access word is {code}.\n" + " filler" * length
        text, reply = generate(prompt + "\nWhat is the access word? Reply with only the word.")
        assert text.lower().strip(".") == code and reply["stop_reason"] == "end_turn", reply
        if length == 2600:
            assert reply["usage"]["input_tokens"] > 2048
    text, reply = generate("Reply with exactly: alpha beta gamma delta", stop_sequences=[" gamma"])
    assert text == "alpha beta" and reply["stop_reason"] == "stop_sequence", reply
    assert reply["stop_sequence"] == " gamma"
    text, reply = generate("What is 19 + 23? Reply with only the number.", temperature=0.7, top_k=1)
    assert text == "42" and reply["stop_reason"] == "end_turn", reply
