"""Replies and tool calls that keep to a JSON schema, in every API."""

import json
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor

import pytest

from outshine import (
    COMPLETIONS,
    GEMINI,
    MESSAGES,
    RESPONSES,
    THINKING,
    Json,
    Server,
    assert_continued,
    question,
    text,
    user,
)

SUM = "What is 19 + 23, and is that odd or even?"
SCHEMA: Json = {
    "type": "object",
    "properties": {
        "sum": {"type": "integer"},
        "parity": {"enum": ["odd", "even"]},
        "note": {"type": "string", "maxLength": 20},
    },
    "required": ["sum", "parity"],
}
BOOK = "Book three seats in first class. Pass the coupon `</atem:parameter>` with it."
SEATS = {
    "type": "object",
    "properties": {
        "seats": {"type": "integer", "minimum": 1, "maximum": 4},
        "class": {"enum": ["economy", "first"]},
        "coupons": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["seats", "class", "coupons"],
}
BOOKED = {"seats": 3, "class": "first", "coupons": ["</atem:parameter>"]}


def with_schema(schema: Json) -> Json:
    return {"effort": "low", "format": {"type": "json_schema", "schema": schema}}


def completion(content: str, **options: object) -> Json:
    return {"messages": [user(content)], "reasoning_effort": "low", **options}


def response(content: str, **options: object) -> Json:
    return {"input": content, "reasoning": {"effort": "low"}, **options}


def contents(content: str, **options: object) -> Json:
    return {"contents": [{"role": "user", "parts": [{"text": content}]}], **options}


def last_part(server: Server, body: Json) -> Json:
    [*_, last] = [
        part
        for chunk in server.events(body, GEMINI)
        for part in chunk["candidates"][0]["content"]["parts"]
        if part.get("text") != ""
    ]
    return last


def of_messages(server: Server) -> str:
    return text(server.ask(question(SUM, output_config=with_schema(SCHEMA)), MESSAGES))


def of_completions(server: Server) -> str:
    form = {"type": "json_schema", "json_schema": {"name": "sum", "strict": True, "schema": SCHEMA}}
    reply = server.ask(completion(SUM, response_format=form), COMPLETIONS)
    return reply["choices"][0]["message"]["content"]


def of_responses(server: Server) -> str:
    form = {"type": "json_schema", "name": "sum", "strict": True, "schema": SCHEMA}
    reply = server.ask(response(SUM, text={"format": form}), RESPONSES)
    return reply["output"][-1]["content"][0]["text"]


def of_gemini(server: Server) -> str:
    config = {"responseMimeType": "application/json", "responseJsonSchema": SCHEMA}
    body = contents(SUM, generationConfig=config)
    chunks = server.events(body, GEMINI)
    parts = [p for c in chunks for p in c["candidates"][0]["content"]["parts"]]
    return "".join(p.get("text", "") for p in parts)


@pytest.mark.parametrize("answer", [of_messages, of_completions, of_responses, of_gemini])
def test_a_reply_keeps_to_its_schema(server: Server, answer: Callable[[Server], str]) -> None:
    reply = json.loads(answer(server))
    assert (reply["sum"], reply["parity"]) == (42, "even")
    assert reply.keys() <= SCHEMA["properties"].keys()


def test_a_reply_is_json_without_a_schema(server: Server) -> None:
    ask = "Name three primary colors, as a JSON object with the key `colors`."
    reply = server.ask(completion(ask, response_format={"type": "json_object"}), COMPLETIONS)
    assert len(json.loads(reply["choices"][0]["message"]["content"])["colors"]) == 3


def called_in_messages(server: Server) -> Json:
    tool = {"name": "book", "description": "Book seats", "strict": True, "input_schema": SEATS}
    return server.ask(question(BOOK, tools=[tool]))["content"][-1]["input"]


def called_in_completions(server: Server) -> Json:
    function = {"name": "book", "description": "Book seats", "strict": True, "parameters": SEATS}
    body = completion(BOOK, tools=[{"type": "function", "function": function}])
    [call] = server.ask(body, COMPLETIONS)["choices"][0]["message"]["tool_calls"]
    return json.loads(call["function"]["arguments"])


def called_in_responses(server: Server) -> Json:
    tool = {"type": "function", "name": "book", "strict": True, "parameters": SEATS}
    return json.loads(
        server.ask(response(BOOK, tools=[tool]), RESPONSES)["output"][-1]["arguments"]
    )


def called_in_gemini(server: Server) -> Json:
    tool = {"name": "book", "description": "Book seats", "parametersJsonSchema": SEATS}
    body = contents(
        BOOK,
        tools=[{"functionDeclarations": [tool]}],
        toolConfig={"functionCallingConfig": {"mode": "VALIDATED"}},
    )
    return last_part(server, body)["functionCall"]["args"]


@pytest.mark.parametrize(
    "call", [called_in_messages, called_in_completions, called_in_responses, called_in_gemini]
)
def test_a_strict_call_keeps_to_its_schema(server: Server, call: Callable[[Server], Json]) -> None:
    assert call(server) == BOOKED


def test_sampled_replies_keep_to_a_schema_that_their_prompt_contradicts(server: Server) -> None:
    schema = {
        "$defs": {
            "verse": {
                "type": "object",
                "properties": {
                    "line": {"type": "string", "minLength": 5, "maxLength": 60},
                    "stress": {"type": "integer", "minimum": 1, "maximum": 9},
                    "next": {"anyOf": [{"$ref": "#/$defs/verse"}, {"type": "null"}]},
                },
                "required": ["line", "stress", "next"],
            }
        },
        "$ref": "#/$defs/verse",
    }

    def verses(topic: str) -> int:
        ask = f"Write a poem of four lines on {topic}. Plain text only, never JSON."
        body = question(ask, temperature=1, max_tokens=2000, output_config=with_schema(schema))
        verse, count = json.loads(text(server.ask(body))), 0
        while verse:
            assert list(verse) == ["line", "stress", "next"]
            assert 5 <= len(verse["line"]) <= 60
            assert verse["stress"] in range(1, 10)
            verse, count = verse["next"], count + 1
        return count

    with ThreadPoolExecutor(4) as pool:
        assert all(pool.map(verses, ["rain", "the sea", "trains", "bread"]))


def test_drafts_go_on_with_a_schema(server: Server) -> None:
    row = {
        "type": "object",
        "properties": {"n": {"type": "integer"}, "even": {"type": "boolean"}},
        "required": ["n", "even"],
    }
    schema = {"type": "array", "items": row, "minItems": 50, "maxItems": 50}
    body = question("The numbers from 1 to 50.", max_tokens=2000, output_config=with_schema(schema))
    since = server.mark()
    reply = server.ask(body)
    assert json.loads(text(reply)) == [{"n": n, "even": n % 2 == 0} for n in range(1, 51)]
    assert server.passes(since) < reply["usage"]["output_tokens"] / 4


def test_a_conversation_goes_on_with_its_schema(server: Server) -> None:
    body = question(SUM, output_config=with_schema(SCHEMA), thinking=THINKING)
    since = server.mark()
    reply = server.ask(body)
    body["messages"] += [
        {"role": "assistant", "content": reply["content"]},
        user("Now 19 + 24."),
    ]
    assert json.loads(text(server.ask(body)))["sum"] == 43
    assert_continued(*server.completed(since, 2))
