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

CANCEL = LOOKUP | {"name": "cancel_order", "description": "Cancel an order by its string code"}
SHOP = {"type": "namespace", "name": "shop", "description": "Orders", "tools": [LOOKUP, CANCEL]}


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

    since = server.mark()
    whole = server.ask(body, RESPONSES)
    assert whole["output"][-1]["content"] == done[-1]["content"]
    [measured] = server.completed(since)
    assert whole["usage"] == response["usage"] | {
        "input_tokens_details": {"cached_tokens": measured["reused_prompt_tokens"]}
    }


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


@pytest.mark.parametrize(
    ("choice", "names"),
    [
        ("required", {"lookup_order", "cancel_order"}),
        ({"type": "function", "namespace": "shop", "name": "cancel_order"}, {"cancel_order"}),
        (
            {
                "type": "allowed_tools",
                "mode": "required",
                "tools": [{"type": "function", "name": "shop.lookup_order"}],
            },
            {"lookup_order"},
        ),
    ],
    ids=["any", "named", "allowed"],
)
def test_a_tool_is_called_when_one_has_to_be(
    server: Server, choice: str | Json, names: set[str]
) -> None:
    body = request("Say hello.", tools=[SHOP], tool_choice=choice, parallel_tool_calls=False)
    output = server.ask(body, RESPONSES)["output"]
    [call] = [item for item in output if item["type"] == "function_call"]
    assert call == output[-1]
    assert (call["type"], call["namespace"]) == ("function_call", "shop")
    assert call["name"] in names


def test_a_pdf_is_read(server: Server, media: dict[str, str]) -> None:
    data = f"data:application/pdf;base64,{media['application/pdf']}"
    file = {"type": "input_file", "filename": "pages.pdf", "file_data": data}
    ask = "What is the access word? Reply with only the word."
    content = [file, {"type": "input_text", "text": ask}]
    body = request("", input=[{"role": "user", "content": content}])
    answer = server.ask(body, RESPONSES)["output"][-1]["content"][0]["text"]
    assert "amber" in answer.lower()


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
        ({"text": {"format": {"type": "grammar"}}}, "text.format: unknown variant `grammar`"),
        (
            {"tool_choice": {"type": "function", "name": "cancel_order"}},
            "tool_choice names the unknown tool cancel_order",
        ),
        ({"input": [{"type": "computer_call"}]}, "input[0]: unknown variant `computer_call`"),
    ],
)
def test_a_bad_request_is_refused(server: Server, change: Json, message: str) -> None:
    refusal = server.refusal({"model": MODEL, **request("Go"), **change}, RESPONSES)
    assert refusal.status == 400
    error = refusal.body["error"]
    assert message in error["message"]
    assert error["type"] == "invalid_request_error"
    assert "type" not in refusal.body
