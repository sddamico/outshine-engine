"""Exercise DFlash2 at the end of Glimmer's native context with a synthetic source prompt."""
import json
import subprocess
import time
import urllib.error
import urllib.request

LIMIT = 1_048_576
TARGET = LIMIT - 512


def request(messages, *, count=False, budget=256):
    route = "http://127.0.0.1:8012/v1/messages"
    if count:
        route += "/count_tokens"
    body = dict(model="muse-glimmer-1.5", messages=messages, temperature=0,
                max_tokens=budget, output_config={"effort": "low"})
    req = urllib.request.Request(route, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=10800) as response:
        return json.load(response)


def source():
    files = ["kernels/engine.cu", "src/model.rs", "src/gpu.rs"]
    return "".join(f"File {path}\n" + subprocess.check_output(
        ["git", "show", "9389c01:" + path], text=True) + "\n" for path in files)


def run():
    code = source()
    probe = "\n// Deployment record\nconst int cedar_release_number = 739152;\n"
    text = code * 5 + probe + code * 17
    question = "\nWhat is the value of cedar_release_number in the deployment record? Return only the integer."
    messages = [dict(role="user", content=text + question)]
    gap = TARGET - request(messages, count=True)["input_tokens"]
    assert gap > 0, gap
    messages[0]["content"] = text + "apple " * gap + question
    count = request(messages, count=True)["input_tokens"]
    print("input tokens", count, flush=True)
    assert TARGET <= count < LIMIT - 384
    try:
        request(messages, budget=LIMIT - count + 1)
    except urllib.error.HTTPError as error:
        assert error.code == 400 and b"exceeds context limit" in error.read()
    else:
        raise AssertionError("oversized request was accepted")
    values = []
    for _ in range(2):
        start = time.monotonic()
        result = request(messages)
        value = "".join(c["text"] for c in result["content"] if c["type"] == "text").strip()
        print(result["usage"], "seconds", time.monotonic() - start, "answer", value[:150], flush=True)
        values.append(value)
        if len(values) == 1:
            messages.extend([dict(role="assistant", content=value),
                             dict(role="user", content="What is attention_max_atomic_heads? Only the integer.")])
    assert values == ["739152", "256"], values


if __name__ == "__main__":
    run()
