"""Exercise a running native engine; no substitute backend or mocked generation."""

import base64
import json
import pathlib
import time
import urllib.request
from collections.abc import Callable
from http.client import HTTPResponse
from typing import Any

type Json = dict[str, Any]

ROOT = pathlib.Path(__file__).resolve().parents[1]
BASE = "http://127.0.0.1:8001"
evidence: list[Json] = []


def exchange[T](payload: Json, path: str, read: Callable[[HTTPResponse], T], *, stream: bool) -> T:
    payload = dict(
        model="muse-glimmer-1.5-30b",
        max_tokens=256,
        temperature=0,
        output_config={"effort": "low"},
        **payload,
    )
    payload["stream"] = stream
    if path.endswith("count_tokens"):
        payload.pop("max_tokens")
    started = time.monotonic()
    req = urllib.request.Request(
        BASE + path,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )
    with urllib.request.urlopen(req, timeout=240) as response:
        result = read(response)
    evidence.append(
        {"path": path, "seconds": time.monotonic() - started, "stream": stream, "result": result}
    )
    return result


def request(payload: Json, path: str = "/v1/messages") -> Json:
    return exchange(payload, path, json.load, stream=False)


def request_events(payload: Json) -> list[Json]:
    def read(response: HTTPResponse) -> list[Json]:
        return [json.loads(line[6:]) for line in response if line.startswith(b"data: ")]

    return exchange(payload, "/v1/messages", read, stream=True)


def text(response: Json) -> str:
    return "".join(block["text"] for block in response["content"] if block["type"] == "text")


with urllib.request.urlopen(BASE + "/health") as response:
    assert json.load(response)["status"] == "ok"

count = request(
    {"messages": [{"role": "user", "content": "What is 19 + 23? Reply with only the number."}]},
    "/v1/messages/count_tokens",
)
answer = request(
    {"messages": [{"role": "user", "content": "What is 19 + 23? Reply with only the number."}]}
)
assert text(answer).strip() == "42", answer
assert answer["stop_reason"] == "end_turn"
assert answer["usage"]["input_tokens"] == count["input_tokens"]
events = request_events(
    {"messages": [{"role": "user", "content": "Reply with exactly: streaming works"}]}
)
assert events[0]["type"] == "message_start" and events[-1]["type"] == "message_stop", events
assert not any(e["type"] == "error" for e in events), events
streamed = "".join(e["delta"].get("text", "") for e in events if e["type"] == "content_block_delta")
assert streamed.strip() == "streaming works", streamed
assert events[-2]["delta"]["stop_reason"] == "end_turn"

tools = [
    {
        "name": "lookup_order",
        "description": "Look up an order by its string code",
        "input_schema": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
            "additionalProperties": False,
        },
    }
]
history: list[Json] = [
    {
        "role": "user",
        "content": "Use lookup_order to look up order code 00123. Do not guess the result.",
    }
]
tool_answer = request({"messages": history, "tools": tools})
assert tool_answer["stop_reason"] == "tool_use", tool_answer
call = next(b for b in tool_answer["content"] if b["type"] == "tool_use")
assert call["name"] == "lookup_order" and call["input"] == {"code": "00123"}, call
history += [
    {"role": "assistant", "content": tool_answer["content"]},
    {
        "role": "user",
        "content": [
            {
                "type": "tool_result",
                "tool_use_id": call["id"],
                "content": "Order 00123 has shipped.",
            }
        ],
    },
]
followup = request({"messages": history, "tools": tools})
assert "shipped" in text(followup).lower(), followup

encoded = base64.b64encode((ROOT / "artifacts/shapes.png").read_bytes()).decode()
image_answer = request(
    {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "image",
                        "source": {"type": "base64", "media_type": "image/png", "data": encoded},
                    },
                    {
                        "type": "text",
                        "text": "Name the two colored shapes and their colors. Be brief.",
                    },
                ],
            }
        ]
    }
)
description = text(image_answer).lower()
assert "red" in description and "blue" in description and "rectang" in description, description

encoded_video = base64.b64encode((ROOT / "artifacts/moving-ball.mp4").read_bytes()).decode()
video_answer = request(
    {
        "messages": [
            {
                "role": "user",
                "content": [
                    {
                        "type": "video",
                        "source": {
                            "type": "base64",
                            "media_type": "video/mp4",
                            "data": encoded_video,
                        },
                    },
                    {
                        "type": "text",
                        "text": "What color is the moving object, and does it move left or right? "
                        "Be brief.",
                    },
                ],
            }
        ]
    }
)
motion = text(video_answer).lower()
assert "red" in motion and "right" in motion, motion

(ROOT / "artifacts/http-smoke.json").write_text(json.dumps(evidence, indent=2))
print(
    json.dumps(
        {
            "status": "passed",
            "arithmetic": text(answer),
            "streaming": streamed,
            "tool": call,
            "tool_result": text(followup),
            "image": text(image_answer),
            "video": text(video_answer),
            "request_seconds": [round(e["seconds"], 3) for e in evidence],
        },
        indent=2,
    )
)
