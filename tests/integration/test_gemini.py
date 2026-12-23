"""The Gemini API, which Antigravity's CLI speaks."""

import pytest

from outshine import GEMINI, Json, Server, assert_continued

LOOKUP = {
    "name": "lookup_order",
    "description": "Look up an order by its string code",
    "parametersJsonSchema": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
}


def request(*parts: Json, **config: object) -> Json:
    return {
        "contents": [{"role": "user", "parts": list(parts)}],
        "generationConfig": {
            "maxOutputTokens": 256,
            "thinkingConfig": {"includeThoughts": True, "thinkingLevel": "LOW"},
            **config,
        },
    }


def parts(chunks: list[Json]) -> list[Json]:
    return [p for c in chunks for p in c["candidates"][0]["content"]["parts"]]


def answer(chunks: list[Json]) -> str:
    return "".join(p["text"] for p in parts(chunks) if "text" in p and not p.get("thought"))


def test_a_stream_says_how_it_ended(server: Server) -> None:
    since = server.mark()
    chunks = server.events(request({"text": "Reply with exactly: streaming works"}), GEMINI)
    assert answer(chunks).strip() == "streaming works"
    ends = [c["candidates"][0].get("finishReason") for c in chunks]
    assert ends == [None] * (len(chunks) - 1) + ["STOP"]
    [measured] = server.completed(since)
    assert chunks[-1]["usageMetadata"] == {
        "promptTokenCount": measured["input_tokens"],
        "candidatesTokenCount": measured["output_tokens"],
        "totalTokenCount": measured["input_tokens"] + measured["output_tokens"],
    }


def test_a_cut_off_reply_says_so(server: Server) -> None:
    body = request({"text": "List every integer from 1 through 1000."}, maxOutputTokens=20)
    chunks = server.events(body, GEMINI)
    assert chunks[-1]["candidates"][0]["finishReason"] == "MAX_TOKENS"


def test_a_tool_call_and_its_result(server: Server) -> None:
    body = request({"text": "Use lookup_order to look up order code 00123."})
    body["tools"] = [{"functionDeclarations": [LOOKUP]}]
    since = server.mark()
    reply = parts(server.events(body, GEMINI))
    [call] = [p["functionCall"] for p in reply if "functionCall" in p]
    assert (call["name"], call["args"]) == ("lookup_order", {"code": "00123"})

    result = {"id": call["id"], "name": call["name"], "response": {"output": "It has shipped."}}
    body["contents"] += [
        {"role": "model", "parts": reply},
        {"role": "user", "parts": [{"functionResponse": result}]},
    ]
    assert "shipped" in answer(server.events(body, GEMINI)).lower()
    assert_continued(*server.completed(since, 2))


def test_an_image_is_seen(server: Server, media: dict[str, str]) -> None:
    image = {"inlineData": {"mimeType": "image/png", "data": media["image/png"]}}
    ask = {"text": "Name the two shapes and their colors. Be brief."}
    seen = answer(server.events(request(image, ask), GEMINI)).lower()
    assert all(word in seen for word in ("red", "rectang", "blue", "circle")), seen


def test_a_bad_request_is_refused(server: Server) -> None:
    refusal = server.refusal(request({"fileData": {"fileUri": "gs://a/b"}}), GEMINI)
    assert refusal.status == 400
    assert refusal.body["error"] == {
        "code": 400,
        "message": "contents[0]: unsupported kind of part",
        "status": "INVALID_ARGUMENT",
    }


@pytest.mark.parametrize("method", ["generateContent", "countTokens"])
def test_other_methods_are_not_found(server: Server, method: str) -> None:
    path = GEMINI.replace("streamGenerateContent", method)
    refusal = server.refusal(request({"text": "Go"}), path)
    assert (refusal.status, refusal.body["error"]["status"]) == (404, "NOT_FOUND")
