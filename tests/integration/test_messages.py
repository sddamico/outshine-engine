"""The Messages API, which Claude Code speaks."""

import json
import re
import urllib.error
from typing import Any

import pytest

from benchmark import MODEL
from outshine import MESSAGES, THINKING, Json, Server, assert_continued, question, text, user

SUM = "What is 19 + 23? Reply with only the number."
LOOKUP = {
    "name": "lookup_order",
    "description": "Look up an order by its string code",
    "input_schema": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
        "additionalProperties": False,
    },
}


def media_block(kind: str, media_type: str, data: str) -> Json:
    return {"type": kind, "source": {"type": "base64", "media_type": media_type, "data": data}}


def test_a_reply_ends_and_counts_its_tokens(server: Server) -> None:
    body = question(SUM)
    counted = server.ask(body, f"{MESSAGES}/count_tokens")
    since = server.mark()
    reply = server.ask(body)
    assert text(reply) == "42"
    assert (reply["type"], reply["role"], reply["model"]) == ("message", "assistant", MODEL)
    assert (reply["stop_reason"], reply["stop_sequence"]) == ("end_turn", None)
    [measured] = server.completed(since)
    assert reply["usage"]["input_tokens"] == counted["input_tokens"] == measured["input_tokens"]
    assert reply["usage"]["output_tokens"] == measured["output_tokens"]


def test_a_stream_carries_the_same_reply(server: Server) -> None:
    body = question(
        "Look up order 00123, after a sentence on what you do.", tools=[LOOKUP], thinking=THINKING
    )
    server.ask(body)  # Both of the next find the prompt read, and so round alike.
    whole = server.ask(body)
    events = server.events(body)

    assert events[0]["type"] == "message_start"
    assert [e["type"] for e in events[-2:]] == ["message_delta", "message_stop"]
    blocks: list[Json] = []
    opened = False
    for event in events[1:-2]:
        match event["type"]:
            case "content_block_start":
                assert not opened
                opened = True
                blocks.append(event["content_block"] | {"input_json": ""})
            case "content_block_delta":
                add(blocks[-1], event["delta"])
            case kind:
                assert kind == "content_block_stop"
                opened = False
        assert event["index"] == len(blocks) - 1
    assert not opened

    def visible(block: Json) -> list[Any]:
        return [block.get(k) for k in ("type", "text", "thinking", "signature", "name")]

    assert [visible(b) for b in blocks] == [visible(b) for b in whole["content"]]
    assert {b["type"] for b in blocks} >= {"thinking", "tool_use"}
    end = events[-2]
    assert end["delta"]["stop_reason"] == whole["stop_reason"] == "tool_use"
    assert end["usage"]["output_tokens"] == whole["usage"]["output_tokens"]


def add(block: Json, delta: Json) -> None:
    fields = {
        "text_delta": ("text", "text"),
        "thinking_delta": ("thinking", "thinking"),
        "signature_delta": ("signature", "signature"),
        "input_json_delta": ("input_json", "partial_json"),
    }
    field, source = fields[delta["type"]]
    block[field] += delta[source]


@pytest.mark.parametrize("budget", [1, 2, 15, 16, 17])
def test_a_reply_stops_at_max_tokens(server: Server, budget: int) -> None:
    reply = server.ask(question("List every integer from 1 through 1000.", max_tokens=budget))
    assert reply["stop_reason"] == "max_tokens"
    assert reply["usage"]["output_tokens"] == budget


def test_a_reply_stops_before_a_stop_sequence(server: Server) -> None:
    body = question("Reply with exactly: alpha beta gamma delta", stop_sequences=[" gamma"])
    reply = server.ask(body)
    assert text(reply) == "alpha beta"
    assert (reply["stop_reason"], reply["stop_sequence"]) == ("stop_sequence", " gamma")


def test_top_k_of_one_leaves_no_choice(server: Server) -> None:
    replies = [server.ask(question(SUM, temperature=t, top_k=1)) for t in (0, 1)]
    assert replies[0]["content"] == replies[1]["content"]


def test_a_reply_without_drafts(server: Server) -> None:
    """The drafter does not sample from more than 64 tokens."""
    body = question("Count from 1 to 5. Reply with only the numbers.", top_k=65, temperature=1)
    assert re.findall(r"\d+", text(server.ask(body))) == ["1", "2", "3", "4", "5"]


@pytest.mark.parametrize("fillers", [0, 1900, 2600, 30_000])
def test_a_prompt_is_read_to_its_beginning(server: Server, fillers: int) -> None:
    """Below, around and far above the 2,048 tokens that the windowed layers see."""
    code = f"amber-{fillers}"
    prompt = f"The access word is {code}.\n{' filler' * fillers}\n"
    ask = "What is the access word? Reply with only the word."
    reply = server.ask(question(prompt + ask, max_tokens=1000))
    assert text(reply).strip(".") == code
    assert reply["usage"]["input_tokens"] > fillers


def test_a_tool_call_and_its_result(server: Server) -> None:
    history = [user("Use lookup_order to look up order code 00123. Do not guess the result.")]
    body = question("", messages=history, tools=[LOOKUP], thinking=THINKING)
    since = server.mark()
    reply = server.ask(body)
    assert reply["stop_reason"] == "tool_use"
    [call] = [b for b in reply["content"] if b["type"] == "tool_use"]
    assert (call["name"], call["input"]) == ("lookup_order", {"code": "00123"})

    result = {"type": "tool_result", "tool_use_id": call["id"], "content": "It has shipped."}
    history += [{"role": "assistant", "content": reply["content"]}, user([result])]
    followup = server.ask(body)
    assert "shipped" in text(followup).lower()
    assert_continued(*server.completed(since, 2))


def test_no_tool_is_called_when_none_may_be(server: Server) -> None:
    body = question("Look up order 00123.", tools=[LOOKUP], tool_choice={"type": "none"})
    assert server.ask(body)["stop_reason"] != "tool_use"


def test_an_image_is_seen(server: Server, media: dict[str, str]) -> None:
    image = media_block("image", "image/png", media["image/png"])
    ask = {"type": "text", "text": "Name the two shapes and their colors. Be brief."}
    answer = text(server.ask(question([image, ask]))).lower()
    assert all(word in answer for word in ("red", "rectang", "blue", "circle")), answer


def test_a_video_is_seen(server: Server, media: dict[str, str]) -> None:
    video = media_block("video", "video/mp4", media["video/mp4"])
    ask = "What color is the moving object, and does it move left or right? Be brief."
    answer = text(server.ask(question([video, {"type": "text", "text": ask}]))).lower()
    assert "red" in answer
    assert "right" in answer


TOOL_RESULT = {"type": "tool_result", "tool_use_id": "nope", "content": "x"}


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model": "other"}, f"unknown model; use {MODEL}"),
        ({"messages": []}, "messages cannot be empty"),
        ({"max_tokens": 0}, "max_tokens must be positive"),
        ({"max_tokens": None}, "max_tokens"),
        ({"temperature": 1.5}, "temperature must be between 0 and 1"),
        ({"top_p": 0}, "top_p must be in (0,1]"),
        ({"top_k": 0}, "top_k must be positive"),
        ({"stop_sequences": [""]}, "stop sequences cannot be empty"),
        ({"tool_choice": {"type": "any"}}, "tool_choice currently supports auto and none"),
        ({"tools": [LOOKUP, LOOKUP]}, "duplicate tool name"),
        ({"messages": [user([TOOL_RESULT])]}, "tool_result has no preceding tool_use"),
        ({"messages": [user([media_block("image", "image/png", "AAAA")])]}, ""),
        ({"messages": [user(" filler" * 270_000)]}, ""),
    ],
)
def test_a_bad_request_is_refused(server: Server, change: Json, message: str) -> None:
    refusal = server.refusal({"model": MODEL, **question(SUM), **change})
    assert refusal.status == 400
    assert refusal.body["type"] == "error"
    assert refusal.body["error"]["type"] == "invalid_request_error"
    assert message in refusal.body["error"]["message"]
    assert refusal.body["error"]["message"]


def test_a_website_cannot_ask(server: Server) -> None:
    """Browsers send text to any address for a page, but ask the server before they send JSON."""
    body = json.dumps({"model": MODEL, **question(SUM)}).encode()
    with pytest.raises(urllib.error.HTTPError) as refused:
        server.send(MESSAGES, body, kind="text/plain;charset=UTF-8")
    with refused.value as error:
        assert error.code == 400


def test_the_model_is_listed(server: Server) -> None:
    assert [m["id"] for m in server.get("/v1/models")["data"]] == [MODEL]
