"""Exercise DFlash2 at the end of Glimmer's native context with a synthetic source prompt."""

import argparse
import json
import subprocess
import time
import urllib.error
import urllib.request
from typing import Any, Protocol

type Json = dict[str, Any]

LIMIT = 1_048_576
TARGET = LIMIT - 512


class Send(Protocol):
    def __call__(self, messages: list[Json], *, count: bool = False, budget: int = 256) -> Json: ...


def post(route: str, body: Json) -> Json:
    req = urllib.request.Request(
        "http://127.0.0.1:8012" + route,
        json.dumps(body).encode(),
        {"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=14400) as response:
        return json.load(response)


def request(messages: list[Json], *, count: bool = False, budget: int = 256) -> Json:
    route = "/v1/messages"
    if count:
        route += "/count_tokens"
    body = {
        "model": "muse-glimmer-1.5-30b",
        "messages": messages,
        "temperature": 0,
        "max_tokens": budget,
        "output_config": {"effort": "low"},
    }
    return post(route, body)


def llama_request(messages: list[Json], *, count: bool = False, budget: int = 256) -> Json:
    from glimmer_prompt import prompt_ids  # noqa: PLC0415 - only --llama needs its packages

    ids = prompt_ids(messages)
    if count:
        return {"input_tokens": len(ids)}
    result = post(
        "/completion", {"prompt": ids, "temperature": 0, "n_predict": budget, "cache_prompt": True}
    )
    assert not result["truncated"], "llama.cpp truncated the input"
    answer = result["content"].rsplit("<|message|>", 1)[-1].strip()
    return {
        "usage": {"input_tokens": len(ids), **result["timings"]},
        "content": [{"type": "text", "text": answer}],
    }


def source() -> str:
    files = ["kernels/engine.cu", "src/model.rs", "src/gpu.rs"]
    return "".join(
        f"File {path}\n"
        + subprocess.check_output(["git", "show", "9389c01:" + path], text=True)
        + "\n"
        for path in files
    )


def run(send: Send) -> None:
    code = source()
    probe = "\n// Deployment record\nconst int cedar_release_number = 739152;\n"
    text = code * 5 + probe + code * 17
    question = (
        "\nWhat is the value of cedar_release_number in the deployment record? "
        "Return only the integer."
    )
    messages = [{"role": "user", "content": text + question}]
    gap = TARGET - send(messages, count=True)["input_tokens"]
    assert gap > 0, gap
    messages[0]["content"] = text + "apple " * gap + question
    count = send(messages, count=True)["input_tokens"]
    print("input tokens", count, flush=True)
    assert TARGET <= count < LIMIT - 384
    if send is request:
        try:
            request(messages, budget=LIMIT - count + 1)
        except urllib.error.HTTPError as error:
            assert error.code == 400 and b"exceeds context limit" in error.read()
        else:
            raise AssertionError("oversized request was accepted")
    values: list[str] = []
    for _ in range(2):
        start = time.monotonic()
        result = send(messages)
        value = "".join(c["text"] for c in result["content"] if c["type"] == "text").strip()
        print(
            result["usage"], "seconds", time.monotonic() - start, "answer", value[:150], flush=True
        )
        values.append(value)
        if len(values) == 1:
            messages.extend(
                [
                    {"role": "assistant", "content": value},
                    {
                        "role": "user",
                        "content": "What is attention_max_atomic_heads? Only the integer.",
                    },
                ]
            )
    assert values == ["739152", "256"], values


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--llama", action="store_true", help="send rendered IDs to llama-server on port 8012"
    )
    run(llama_request if parser.parse_args().llama else request)
