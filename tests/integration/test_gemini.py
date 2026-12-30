"""The Gemini API, which Antigravity's CLI speaks."""

from outshine import CONTEXT, GEMINI, GEMINI_MODEL, Json, Server, assert_continued

LOOKUP = {
    "name": "lookup_order",
    "description": "Look up an order by its string code",
    "parametersJsonSchema": {
        "type": "object",
        "properties": {"code": {"type": "string"}},
        "required": ["code"],
    },
}

CANCEL = LOOKUP | {"name": "cancel_order", "description": "Cancel an order by its string code"}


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
        "cachedContentTokenCount": measured["reused_prompt_tokens"],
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


def test_a_tool_is_called_when_one_has_to_be(server: Server) -> None:
    body = request({"text": "Say hello."})
    body["tools"] = [{"functionDeclarations": [LOOKUP, CANCEL]}]
    calling = {"mode": "ANY", "allowedFunctionNames": ["cancel_order"]}
    body["toolConfig"] = {"functionCallingConfig": calling}
    chunks = server.events(body, GEMINI)
    assert answer(chunks) == ""
    called = {p["functionCall"]["name"] for p in parts(chunks) if "functionCall" in p}
    assert called == {"cancel_order"}


def test_an_image_is_seen(server: Server, media: dict[str, str]) -> None:
    image = {"inlineData": {"mimeType": "image/png", "data": media["image/png"]}}
    ask = {"text": "Name the two shapes and their colors. Be brief."}
    seen = answer(server.events(request(image, ask), GEMINI)).lower()
    assert all(word in seen for word in ("red", "rectang", "blue", "circle")), seen


def test_a_page_of_a_pdf_is_seen(server: Server, media: dict[str, str]) -> None:
    pdf = {
        "inlineData": {"mimeType": "application/pdf", "data": media["application/pdf"]},
        "documentMetadata": {"startPage": 2, "endPage": 2},
    }
    ask = {"text": "What color is the square? Reply with only the color."}
    assert "blue" in answer(server.events(request(pdf, ask), GEMINI)).lower()


def test_a_bad_request_is_refused(server: Server) -> None:
    refusal = server.refusal(request({"fileData": {"fileUri": "gs://a/b"}}), GEMINI)
    assert refusal.status == 400
    assert refusal.body["error"] == {
        "code": 400,
        "message": "contents[0]: fileData is not supported, as the server does not fetch files; "
        "send inlineData",
        "status": "INVALID_ARGUMENT",
    }


def test_a_conversation_without_streams(server: Server) -> None:
    path = f"{GEMINI_MODEL}:generateContent"
    body = request({"text": "Use lookup_order to look up order code 00123."})
    body["tools"] = [{"functionDeclarations": [LOOKUP]}]
    since = server.mark()
    reply = server.ask(body, path)
    assert reply["candidates"][0]["finishReason"] == "STOP"
    [call] = [p["functionCall"] for p in parts([reply]) if "functionCall" in p]
    assert (call["name"], call["args"]) == ("lookup_order", {"code": "00123"})

    result = {"id": call["id"], "name": call["name"], "response": {"output": "It has shipped."}}
    body["contents"] += [
        reply["candidates"][0]["content"],
        {"role": "user", "parts": [{"functionResponse": result}]},
    ]
    assert "shipped" in answer([server.ask(body, path)]).lower()
    assert_continued(*server.completed(since, 2))


def test_a_count_is_what_a_reply_reads(server: Server) -> None:
    body = request({"text": "Reply with exactly: counted"})
    body["systemInstruction"] = {"parts": [{"text": "Be brief."}]}
    count = f"{GEMINI_MODEL}:countTokens"
    reply = server.ask(body, f"{GEMINI_MODEL}:generateContent")
    expected = {"totalTokens": reply["usageMetadata"]["promptTokenCount"]}
    assert server.ask(body, count) == expected
    assert server.ask({"generateContentRequest": body}, count) == expected


def test_the_model_says_how_much_it_reads(server: Server) -> None:
    [model] = server.get("/v1beta/models")["models"]
    assert (f"/v1beta/{model['name']}", model["inputTokenLimit"]) == (GEMINI_MODEL, CONTEXT)
