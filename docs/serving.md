# Serving

```sh
OUTSHINE_DFLASH_DIR=models/Muse-Glimmer-1.5-30B-NVFP4-assistant ./target/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8001 262144
```

The positional arguments are the checkpoint's directory, the port and the context, which is the most tokens one conversation can have. They default to `models/Muse-Glimmer-1.5-30B-NVFP4`, 8001 and 8,192. The model ID is `muse-glimmer-1.5-30b`. SIGTERM and SIGINT stop the server and cut off running replies. If the GPU itself fails, the server exits with an error, so run it under a supervisor that restarts it.

## Settings

| Variable | Default | |
| --- | --- | --- |
| `OUTSHINE_DFLASH_DIR` | none | Directory of the [DFlash2](#dflash2) assistant. Without it replies are several times slower |
| `OUTSHINE_HOST` | `127.0.0.1` | Address to listen on. `0.0.0.0` opens the server to the network, without authentication |
| `OUTSHINE_CONVERSATIONS` | 1 | Requests answered [at a time](#several-conversations-at-once) |
| `OUTSHINE_SHARED_CONTEXT` | the context | Tokens that all conversations can hold together |
| `OUTSHINE_HOST_CACHE_MIB` | 8192 | Host memory for the [prompt cache](#prompt-cache). 0 turns it off |
| `OUTSHINE_CACHE_FILE` | none | File that keeps the prompt cache over a restart |
| `OUTSHINE_LOW_VRAM` | 0 | `1` or `embeddings` moves tables to host memory, for [very long contexts](#native-context-on-a-32-gib-rtx-5090) |
| `OUTSHINE_DEFAULT_TEMPERATURE` | 1 | Temperature from 0 to 1 for requests without one |
| `OUTSHINE_SEED` | random | Seed of the first request. Each later request adds 1 |
| `OUTSHINE_REASONING_GUARD` | 0 | `1` ends reasoning that [repeats itself](#claude-code) |
| `OUTSHINE_ESCAPES` | `control` | `template` breaks up more of the text that looks like [control tokens](#claude-code) |
| `OUTSHINE_PREFILL_CHUNK` | 1536 | Prompt tokens in a pass. At least 128 with DFlash2 |
| `OUTSHINE_LOG` | `info` | `debug` shows where a prompt departs from the last conversation |

## Claude Code

`tools/outshine-code serve` starts the server with DFlash2, and `tools/outshine-code claude`
starts Claude Code against it. Further arguments go to
[Claude Code](https://code.claude.com/docs/en/cli-reference).

The launcher sets the [Messages endpoint](https://code.claude.com/docs/en/llm-gateway)
to `http://127.0.0.1:8001` and routes the main, small and subagent model
names to `muse-glimmer-1.5-30b`. It supplies a dummy API key for the local
server. The client runs in the current directory with its usual tool
permissions.

The coding server reserves 262,144 tokens by default. This accommodates
the 32,000-token output budget that Claude Code 2.1.354 requested in our
tests. Both commands read `PORT` and `OUTSHINE_CONTEXT`. If you change
either, set it for both commands. For native context, also see [memory
settings](#native-context-on-a-32-gib-rtx-5090). Override `OUTSHINE_MODEL_DIR` or `OUTSHINE_DFLASH_DIR` on
the server to use other checkpoint locations.

To use the full context for text, set `OUTSHINE_CONTEXT=1048576` for both
commands. At that size the launcher gives Claude Code's [streaming idle watchdog](https://code.claude.com/docs/en/network-config#streaming-idle-watchdogs)
an hour for a cold prefill, unless `CLAUDE_STREAM_IDLE_TIMEOUT_MS` is set. The client
[uses the declared context](https://code.claude.com/docs/en/model-config#correct-the-window-for-a-gateway-or-custom-model-id)
and can still compact or decline a prompt based on its own token estimate.

The coding launcher loads DFlash2. When Claude Code omits sampling options,
the engine uses the checkpoint's temperature 1.0, top-p 0.95 and top-k 64.
Explicit options win. Set `OUTSHINE_DEFAULT_TEMPERATURE=0` on the server for
greedy decoding. The client asks for high reasoning effort unless `OUTSHINE_EFFORT`
names another.

For sampled turns the launcher enables a guard against repeated private
reasoning. Every 512 tokens it checks the last 2,048 private tokens. If
at least a quarter belong to 16-token sequences seen at least three times
in the last 8,192, it closes the private message. The model can still choose
a tool. A second attempt to reason goes directly to the answer. Control
tokens count against the output budget. Set `OUTSHINE_REASONING_GUARD=0`
on the server to disable this heuristic. The standalone server leaves it off.

Text from users, tools and earlier replies cannot introduce control tokens. The
server puts a space into strings that spell one, such as `<|eot|>`, and leaves
code such as `f <| x`, `a <|> b` and `<video>` as it is. The checkpoint's
template breaks up every `<|`, `<image>` and `<video>`, so the model sees files
that differ from the ones it edits. Set `OUTSHINE_ESCAPES=template` on the server
for that behavior.

## Codex

Add the server to `~/.codex/config.toml`, with the context it was started with:

```toml
model = "muse-glimmer-1.5-30b"
model_provider = "outshine"
model_context_window = 262144

[model_providers.outshine]
name = "Outshine"
base_url = "http://127.0.0.1:8001/v1"
wire_api = "responses"
```

## Antigravity

To use the server from Antigravity's CLI, export `GEMINI_API_KEY` with any value and `GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8001`, add the model to `~/.gemini/antigravity-cli/settings.json`, and start `agy --model Outshine`:

```json
{
  "modelProvider": "gemini",
  "customModelsConfig": {
    "customModels": {
      "outshine": {
        "modelName": "gemini-api://models/muse-glimmer-1.5-30b",
        "label": "Outshine",
        "maxTokens": 262144
      }
    }
  }
}
```

Set `maxTokens` to the context of the server. Without it the client assumes 512,000 tokens and lets a conversation outgrow the server.

## Several conversations at once

```sh
OUTSHINE_CONVERSATIONS=4 OUTSHINE_SHARED_CONTEXT=786432 ./target/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8001 262144
```

`OUTSHINE_CONVERSATIONS`, 1 by default, is how many requests the server answers at
a time. At least 32 more wait for their turn. `OUTSHINE_SHARED_CONTEXT` is how many tokens
all of them can hold together, by default the context limit. Each one can fill the limit
while the others leave room.

- With DFlash2, replies share their passes: the drafter fills in two blocks at a time and the
  target verifies the drafts of up to four in one pass of 128 rows. Without it, or with `top_k` over
  64, replies take turns of 16 tokens
- Images and videos are decoded before their request reaches the engine, four requests at a
  time. The engine then encodes them for about 50 ms between two rounds of the replies.
  Requests with media take turns with each image or pair of video frames
- While a prompt is read, one chunk of it and one round of the replies alternate. A chunk of
  1,536 tokens takes 60 ms at the start of a conversation and 0.6 s after a million tokens.
  While others wait for it, the server reads as many tokens as take 100 ms by its last
  measurement, but at least 128
- Of several prompts, the one with the fewest tokens left is read first. The oldest gets at
  least every fourth chunk
- A conversation that starts like another one on the GPU shares the pages of that beginning
  with it, so a fork of a long conversation takes only the room of what it adds. Parallel
  requests with the same system prompt, such as subagents, read it once
- When a prompt needs room, conversations without a request leave the GPU first, the one not
  used for longest before the others. The host cache keeps them, except for a last question
  and reply that the new prompt replaces. If the running ones fill the
  shared context, the request waits. A reply that finds no room ends with `max_tokens`
- Three or more slots share the sliding layers' memory of two. With four, these layers keep
  8,192 tokens each instead of 16,384, and a client can edit less far back without the host cache
- The size of a pass changes how it rounds, for prompts as for replies, so the same request
  and seed can give a different text beside other conversations than alone

## DFlash2

The assistant drafts tokens that the model then checks many at a time. [Design](design.md#speculative-decoding) explains how. It supports greedy decoding and sampling with `top_k` up to 64. For higher values, sampling runs on the target alone.

`OUTSHINE_SEED` seeds the first request's sampler, and each later request's one
higher. Logs report acceptance, tokens per verification and the copies drafted
and accepted. The prefill chunk and the context must be at least 128. Omit `OUTSHINE_DFLASH_DIR`
to run the target alone.

The standalone server defaults to temperature 1. Set `OUTSHINE_DEFAULT_TEMPERATURE` from 0 through 1 to choose a fallback for requests that omit temperature. Batched verification changes floating-point reduction order, so a target with and without the assistant can produce different text. Compare on your workload with [the benchmark](benchmarking.md).

## Prompt cache

A request computes only what follows the longest beginning it shares with a
conversation the server still holds, down to the token and including the
replies the model generated.

- The GPU holds the last conversation of each slot. Sliding layers keep up to 16,384 tokens
  instead of their 2,048-token window, so a client can edit or retry recent
  turns
- Between requests the server copies its keys and values to pinned host memory, from where
  they return after another conversation has taken its place. It copies about 100 MiB at a
  time and then looks for a request, and copies the last tokens after 200 ms without one. After a
  reply of more than about 13,000 tokens the copy from before the question stays,
  in case the client drops the reply. Conversations share the pages of a common
  beginning. The system prompt and tools are also kept on their own for
  new sessions and subagents. `OUTSHINE_HOST_CACHE_MIB` sets the limit (default
  8192, 0 turns it off), and it drops to what the host can pin if that is less.
  100K tokens take about 0.8 GiB
- An interrupted reply, or one with a malformed tool call, stays cached up to its
  last token. So does a prompt whose client hangs up while it is read
- `OUTSHINE_CACHE_FILE` names a file that keeps all of this over a restart. The
  server writes it when SIGTERM or SIGINT stops it, unless nothing has changed, and reads
  it before it serves. Only what is new since then is written, and the rest shared with
  the old file, if the file system can do that, as Btrfs and XFS can. One request after
  a start with 18 GB took 1.3 s to write. Others copy the whole file, so give the server time to stop.
  A crash loses what was cached since the last clean stop. The file is as large
  as the host cache in use and holds the text of the conversations, so only its
  owner can read it. A damaged file, one from other checkpoints or another
  memory mode, or one larger than `OUTSHINE_HOST_CACHE_MIB`, is ignored with a warning
- The template can spell a returned reply differently: it breaks control tokens in
  content, reformats JSON arguments and drops blank messages. The server recognises each
  finished message by its text in the next prompt and keeps the tokens the model
  sampled. A message with control tokens in its content is encoded again
- Claude Code adds default arguments to tool calls and a different billing
  header to every system prompt. The server restores the call the model wrote
  and drops the header

The `prompt cache` log line reports what each request reused. Run with
`OUTSHINE_LOG=debug` to see where a prompt departs from the
last conversation.

## Native context on a 32 GiB RTX 5090

Stop other GPU workloads first and run

```sh
OUTSHINE_CONVERSATIONS=4 OUTSHINE_DFLASH_DIR=models/Muse-Glimmer-1.5-30B-NVFP4-assistant target/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8012 1048576
```

Four conversations then share 1,048,576 tokens, and forks of a long one take only the room of what they add. The largest image still fits. The vision encoder keeps about two thirds of its layers in host memory there, which adds up to 75 ms to an image.

If other programs need GPU memory too, add `OUTSHINE_LOW_VRAM=1`. This maps the input embedding and draft lookup tables into about 1 GiB of pinned system RAM, and sliding layers keep 4,096 tokens. The keys and values stay on the GPU. The copies of scales and of the vocabulary head that speed up the MLP, attention and verification are left out, so prefill and decode are slower. Leave this mode off when the default fits.

On a dedicated 5090, try `OUTSHINE_LOW_VRAM=embeddings` to map just the 721 MiB input table. This keeps the scales and draft tables in VRAM. Use `1` for more headroom.

A smaller `OUTSHINE_PREFILL_CHUNK=512` reduces workspace use but can change generated tokens.

Run `python3 tests/native_context.py` from a checkout with commit `9389c01` available to exercise the limit, retrieval and a follow-up. A cold read of a million tokens takes about 250 s and a follow-up 0.4 s.

## Long waits

A cold prompt of a million tokens takes minutes to read, and longer beside other requests.

- Streams get a sign of life every 15 seconds: a `ping` in the Messages API, a `keepalive`
  event in the Responses API and an empty chunk in the Gemini API. In a test with a server
  that sent nothing else, Codex 0.179 and Antigravity's CLI waited for 16 minutes. Claude Code
  2.1.358 gave up after 12.6, for which `CLAUDE_STREAM_IDLE_TIMEOUT_MS` sets the limit
- A request without `"stream": true` gets its status after four minutes at the latest, then
  a line break every 15 seconds before the JSON. If it fails after that, the connection
  breaks off
- A client that gives up and asks again goes on where the server stopped reading
- On a machine with up to 16 cores, 190 clients can be connected. Others wait until one leaves.
  The server hangs up on one that sends nothing for ten minutes when a request is due

## Messages API

Use `"stream": true` for SSE. `output_config.effort` accepts `low`, `medium`, `high` and `xhigh`. The server maps Claude Code's `max` to `xhigh`, the highest level in Glimmer's template. That is also the default, or `low` for requests that disable `thinking`. Reasoning counts toward `max_tokens`. Requests that enable `thinking` get it back as a `thinking` block whose `signature` carries the text. Send the block back unchanged, as Claude Code does: the chat template keeps earlier reasoning in the prompt, and the prompt cache needs it to match. `"display": "omitted"` leaves the visible text empty. Use a sufficient token budget for reasoning-heavy requests.

- `POST /v1/messages`: text, image input, tool declarations, tool-use/result history, temperature/top-p/top-k, stop sequences, and streaming
- `POST /v1/messages/count_tokens`: the same input format without required `max_tokens`
- `GET /v1/models`: the served model
- `GET /health`: startup readiness

Images use the standard content block:

```json
{"type":"image","source":{"type":"base64","media_type":"image/png","data":"<base64>"}}
```

Video is an explicit Glimmer extension, because the Anthropic Messages schema has no native video block:

```json
{"type":"video","source":{"type":"base64","media_type":"video/mp4","data":"<base64>"}}
```

Videos are sampled uniformly at a target of 2 frames/second, at most 600 frames, grouped in pairs, and encoded with timestamps. The server rejects videos whose media embeddings exceed the configured context. An image takes up to 4,096 tokens of 28 × 28 pixels. A pair of frames takes up to 256 of 56 × 56 pixels, as Glimmer 1.5 averages every 2 × 2 patches of a video. Inputs are bounded by the 64 MiB HTTP body limit and the context budget. An image can have 67 megapixels, and one that is cut off is refused. `ffprobe` and `ffmpeg` get 30 seconds each for a video. An image that a conversation still holds is not encoded again when the client sends it with the next turn.

Tool choice supports `auto` and `none`. Forced tool choice returns an error. Tool calls produce `tool_use` content and `stop_reason: tool_use`. The server emits argument deltas after parsing the complete tool message. The client executes tools.

The adapter preserves in-conversation `system` and `developer` turns. It accepts tool additions in those turns or the top-level system prompt. A ToolSearch result can reference a deferred schema from the current request. A tool result can contain text blocks and base64 images.

The server does not implement URL media, hosted tools, Files API references, documents, cache-control billing semantics, or JSON-schema-constrained decoding.

## Responses API

`POST /v1/responses` translates to the Messages contract and back, so both share the prompt cache and its limits. It takes text and base64 images, function tools, function calls with their outputs, `instructions`, `reasoning`, `max_output_tokens` and streaming. A request without `max_output_tokens` can fill the context.

- The server stores no responses. Each request carries the whole conversation in `input`, and `previous_response_id` returns an error
- Reasoning comes back in `encrypted_content`, which is encoded but not encrypted. Send the item back unchanged. `reasoning.summary` adds the full reasoning as its summary
- Functions in a `namespace` reach the model in Glimmer's own format for them. Other tools, such as `web_search`, are left out of the prompt

## Gemini API

`POST /v1beta/models/muse-glimmer-1.5-30b:streamGenerateContent` translates to the Messages contract in the same way. It takes text, base64 images and video in `inlineData`, function declarations with `parametersJsonSchema`, function calls with their responses, `systemInstruction` and `generationConfig`. The other methods return 404.

- Thoughts come back in `thoughtSignature` of the next part, encoded but not encrypted. `thinkingConfig.includeThoughts` also shows them. Send the parts back unchanged
- `thinkingLevel` sets the effort. `thinkingBudget` has no effect
- Google's tools, such as `googleSearch`, are left out of the prompt
