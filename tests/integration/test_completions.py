"""The Chat Completions API, which most open-source tools speak."""

import pytest

from benchmark import MODEL
from outshine import COMPLETIONS, CONTEXT, Json, Server, assert_continued, user

LOOKUP = {
    "type": "function",
    "function": {
        "name": "lookup_order",
        "description": "Look up an order by its string code",
        "parameters": {
            "type": "object",
            "properties": {"code": {"type": "string"}},
            "required": ["code"],
        },
    },
}


def request(content: str | list[Json], **options: object) -> Json:
    return {
        "messages": [user(content)],
        "max_completion_tokens": 256,
        "reasoning_effort": "low",
        **options,
    }


def added_up(chunks: list[Json]) -> Json:
    """Return the message that a client makes of a stream."""
    message: Json = {"role": "assistant", "content": ""}
    calls: list[Json] = []
    for chunk in chunks:
        delta = chunk["choices"][0]["delta"] if chunk["choices"] else {}
        for field in ("content", "reasoning_content"):
            if field in delta:
                message[field] = message.get(field, "") + delta[field]
        for call in delta.get("tool_calls", []):
            if "id" in call:
                assert call["index"] == len(calls)
                calls.append({k: v for k, v in call.items() if k != "index"})
            else:
                calls[call["index"]]["function"]["arguments"] += call["function"]["arguments"]
    return message | ({"tool_calls": calls} if calls else {})


def test_a_stream_adds_up_to_the_whole_reply(server: Server) -> None:
    body = request("Reply with exactly: streaming works")
    chunks = server.events(body | {"stream_options": {"include_usage": True}}, COMPLETIONS)
    assert len({chunk["id"] for chunk in chunks}) == 1
    assert chunks[-1]["choices"] == []
    ends = [chunk["choices"][0]["finish_reason"] for chunk in chunks[:-1]]
    assert ends == [None] * (len(ends) - 1) + ["stop"]
    streamed = added_up(chunks)
    assert streamed["content"].strip() == "streaming works"

    since = server.mark()
    whole = server.ask(body, COMPLETIONS)
    [choice] = whole["choices"]
    assert choice["finish_reason"] == "stop"
    assert choice["message"] == streamed | {"refusal": None}
    [measured] = server.completed(since)
    assert whole["usage"] == chunks[-1]["usage"] | {
        "prompt_tokens_details": {"cached_tokens": measured["reused_prompt_tokens"]}
    }


def test_each_chunk_can_have_the_usage_so_far(server: Server) -> None:
    options = {"include_usage": True, "continuous_usage_stats": True}
    body = request("Count from one to thirty in words.", stream_options=options)
    usages = [chunk["usage"] for chunk in server.events(body, COMPLETIONS)]
    counts = [usage["completion_tokens"] for usage in usages]
    assert counts == sorted(counts)
    assert counts[0] == 0
    # The last piece of text comes before the token that ends the reply.
    assert counts[-1] - 1 <= counts[-2] <= counts[-1]
    assert {usage["prompt_tokens"] for usage in usages} == {usages[-1]["prompt_tokens"]}


def test_a_stream_ends_with_done(server: Server) -> None:
    body = {"model": MODEL, "stream": True, **request("Reply with exactly: ok")}
    with server.open(COMPLETIONS, body) as response:
        assert response.read().endswith(b"\n\ndata: [DONE]\n\n")


@pytest.mark.parametrize(
    "choice", ["required", {"type": "function", "function": {"name": "lookup_order"}}]
)
def test_a_tool_is_called_when_one_has_to_be(server: Server, choice: str | Json) -> None:
    body = request("Say hello.", tools=[LOOKUP], tool_choice=choice, parallel_tool_calls=False)
    [reply] = server.ask(body, COMPLETIONS)["choices"]
    [call] = reply["message"]["tool_calls"]
    assert (call["function"]["name"], reply["finish_reason"]) == ("lookup_order", "tool_calls")


@pytest.mark.parametrize("stream", [True, False], ids=["stream", "whole"])
def test_a_tool_call_and_its_result(server: Server, *, stream: bool) -> None:
    body = request("Use lookup_order to look up order code 00123.", tools=[LOOKUP])
    since = server.mark()
    if stream:
        chunks = server.events(body, COMPLETIONS)
        end, message = chunks[-1]["choices"][0]["finish_reason"], added_up(chunks)
    else:
        [choice] = server.ask(body, COMPLETIONS)["choices"]
        end, message = choice["finish_reason"], choice["message"]
    [call] = message["tool_calls"]
    assert end == "tool_calls"
    assert call["function"] == {"name": "lookup_order", "arguments": '{"code":"00123"}'}

    result = {"role": "tool", "tool_call_id": call["id"], "content": "It has shipped."}
    body["messages"] += [message, result]
    answer = server.ask(body, COMPLETIONS)["choices"][0]["message"]["content"]
    assert "shipped" in answer.lower()
    assert_continued(*server.completed(since, 2))


def test_a_client_can_drop_the_reasoning(server: Server) -> None:
    body = request("What is 19 + 23? Reply with only the number.")
    answer = server.ask(body, COMPLETIONS)["choices"][0]["message"]["content"]
    assert answer.strip() == "42"
    body["messages"] += [
        {"role": "assistant", "content": answer},
        user("Add 1 to that. Reply with only the number."),
    ]
    assert server.ask(body, COMPLETIONS)["choices"][0]["message"]["content"].strip() == "43"


def test_a_cut_off_reply_says_so(server: Server) -> None:
    body = request("List every integer from 1 through 1000.", max_completion_tokens=20)
    reply = server.ask(body, COMPLETIONS)
    assert reply["choices"][0]["finish_reason"] == "length"
    assert reply["usage"]["completion_tokens"] == 20


def test_an_image_is_seen(server: Server, media: dict[str, str]) -> None:
    url = f"data:image/png;base64,{media['image/png']}"
    ask = {"type": "text", "text": "Name the two shapes and their colors. Be brief."}
    body = request([{"type": "image_url", "image_url": {"url": url}}, ask])
    seen = server.ask(body, COMPLETIONS)["choices"][0]["message"]["content"].lower()
    assert all(word in seen for word in ("red", "rectang", "blue", "circle")), seen


def test_a_seed_repeats_a_reply(server: Server) -> None:
    ask = "Make up a name for a village. Reply with only the name."

    def named(seed: int) -> str:
        reply = server.ask(request(ask, temperature=2, top_p=1, seed=seed), COMPLETIONS)
        return reply["choices"][0]["message"]["content"]

    # The first one reads the prompt, and the others find it in the cache.
    named(0)
    names = [named(seed) for seed in range(1, 5)]
    assert named(1) == names[0]
    assert len(set(names)) > 1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model": "other"}, f"unknown model; use {MODEL}"),
        ({"n": 2}, "n supports only 1"),
        ({"messages": [{"role": "user"}]}, "messages[0]: missing field `content`"),
    ],
)
def test_a_bad_request_is_refused(server: Server, change: Json, message: str) -> None:
    refusal = server.refusal({"model": MODEL, **request("Go"), **change}, COMPLETIONS)
    assert refusal.status == 400
    assert refusal.body == {
        "error": {"message": message, "type": "invalid_request_error", "param": None, "code": None}
    }


def test_a_full_context_has_the_code_that_clients_know(server: Server) -> None:
    body = {"model": MODEL, **request("Go", max_completion_tokens=CONTEXT)}
    refusal = server.refusal(body, COMPLETIONS)
    assert refusal.status == 400
    assert refusal.body["error"]["code"] == "context_length_exceeded"
