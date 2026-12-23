"""The Responses API, which Codex speaks."""

import pytest

from benchmark import MODEL
from outshine import RESPONSES, Json, Server, assert_continued

LOOKUP = {
    "type": "function",
    "name": "lookup_order",
    "description": "Look up an order by its string code",
    "parameters": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
}


def request(content: str, **options: object) -> Json:
    return {
        "input": [{"role": "user", "content": content}],
        "max_output_tokens": 256,
        "reasoning": {"effort": "low", "summary": "auto"},
        **options,
    }


def test_a_stream_ends_with_the_whole_response(server: Server) -> None:
    body = request("Reply with exactly: streaming works")
    events = server.events(body, RESPONSES)
    assert [e["sequence_number"] for e in events] == list(range(len(events)))
    assert [e["type"] for e in events[:2]] == ["response.created", "response.in_progress"]
    assert events[-1]["type"] == "response.completed"
    response = events[-1]["response"]
    done = [e["item"] for e in events if e["type"] == "response.output_item.done"]
    assert response["output"] == done
    streamed = "".join(e["delta"] for e in events if e["type"] == "response.output_text.delta")
    assert streamed.strip() == done[-1]["content"][0]["text"].strip() == "streaming works"

    whole = server.ask(body, RESPONSES)
    assert whole["output"][-1]["content"] == done[-1]["content"]
    assert whole["usage"] == response["usage"]


def test_a_tool_call_and_its_result(server: Server) -> None:
    body = request("Use lookup_order to look up order code 00123.", tools=[LOOKUP])
    since = server.mark()
    output = server.ask(body, RESPONSES)["output"]
    call = output[-1]
    assert (call["type"], call["name"]) == ("function_call", "lookup_order")
    assert call["arguments"] == '{"code":"00123"}'

    result = {"type": "function_call_output", "call_id": call["call_id"], "output": "It shipped."}
    body["input"] += [*output, result]
    answer = server.ask(body, RESPONSES)["output"][-1]["content"][0]["text"]
    assert "shipped" in answer.lower()
    assert_continued(*server.completed(since, 2))


def test_a_cut_off_reply_is_incomplete(server: Server) -> None:
    body = request("List every integer from 1 through 1000.", max_output_tokens=20)
    response = server.ask(body, RESPONSES)
    assert response["status"] == "incomplete"
    assert response["incomplete_details"] == {"reason": "max_output_tokens"}
    assert response["usage"]["output_tokens"] == 20


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"model": "other"}, f"unknown model; use {MODEL}"),
        ({"previous_response_id": "resp_1"}, "responses are not stored"),
        ({"text": {"format": {"type": "json_object"}}}, "text.format supports only text"),
        ({"input": [{"type": "computer_call"}]}, "input[0]: unknown variant `computer_call`"),
    ],
)
def test_a_bad_request_is_refused(server: Server, change: Json, message: str) -> None:
    refusal = server.refusal({"model": MODEL, **request("Go"), **change}, RESPONSES)
    assert refusal.status == 400
    assert message in refusal.body["error"]["message"]
