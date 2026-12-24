# Outshine

Outshine is a Rust inference engine for Muse Glimmer 1.5 on the RTX 5090. It serves the Messages API for Claude Code, the Responses API for Codex and the Gemini API for Antigravity's CLI. CUDA kernels execute the model directly; serving does not use Python, llama.cpp, vLLM, or a remote inference backend.

On 160 turns recorded from Claude Code sessions it generates 580 tokens a second, against 409 for Infernix, 352 for Loopy and 260 for mengine on the same card. [Results](docs/results.md) has the other measurements, including the ones it loses.

By default the official ModelOpt checkpoint stays packed in GPU memory. Text MLPs use custom SM120a NVFP4 Tensor Core kernels for single-token decode and for up to 16 rows. Gate and up share one activation quantization pass. Single-token decode and 16-row gate/up share an extra 812 MB of five-bit scale deltas. Outliers use the original E4M3 scale, preserving all scale values exactly. Other batched MLP products use cuBLASLt. Attention projections and the output head use packed NVFP4/BF16 matrix-vector kernels. Vision loads its mixed NVFP4/MXFP8 weights and temporarily expands individual matrices for BF16 GEMM. The KV cache holds signed bytes of every key and value. The sliding layers and the latest tokens of the global ones also have them in BF16.

The default is one conversation with a context of 8,192 tokens; [several](#several-conversations-at-once) can run at once. Single-token decode uses split-KV attention and a single warp-level CUDA launch for query, gate, key and value projections. A second kernel normalizes and rotates the heads and writes the new cache entries while computing attention. Greedy decoding selects the next token on the GPU. Ordinary text retries can reuse the last prompt's first-token logits while its KV entries remain resident. DFlash2 is optional.

The ordinary text server builds optional GPU caches for single-token decode in this order, leaving 1 GiB free for CUDA allocations. DFlash2 needs none of them, and mapped-memory modes skip them all. The first media request releases them before loading the vision encoder. A context of 196,608 tokens or more leaves no room for the last one.

| Cache | Extra VRAM on this checkpoint |
| --- | ---: |
| Radix-15 tiled down weights | 3.17 GiB |
| Four-bit gate and up scales | 428 MiB |
| Compressed vocabulary head scales | 49.5 MiB |
| Radix-15 gate and up weights | 6.34 GiB |

The model keeps its original weights for prefill. During loading, the radix-15 packer decodes every word and compares it with the checkpoint. If the checkpoint uses both zero codes, down falls back to the 3.22 GiB tiled layout and gate and up can use the original weights. Each cache is validated independently.

DFlash2 verification ranks the next tokens of up to 32 rows by a 3-bit copy of the vocabulary head and computes exact logits for the best 512 of each, as [below](#dflash2). The logits are BF16 products of the checkpoint's weights. They can differ from single-token decode in the last bit, but round to the wrong BF16 value less often.

Prefill runs in chunks of 1,536 prompt tokens. Each chunk does one batched pass per layer. Attention quantizes the BF16 keys and values it reads to signed bytes and multiplies them on INT8 Tensor Cores. It keeps these bytes for the next pass. The global layers keep nothing else of older tokens, 1.7 GiB for 262,144 of them, so single-token decode reads the bytes there too. In the sliding layers it reads BF16, as do passes of up to 16 rows after fewer than 4,096 tokens. Up to 16 rows, the query, gate, key, value and output projections read packed W4A16 weights directly into Tensor Core tiles. Longer passes split the BF16 input of these projections into two NVFP4 terms, and one W4A4 kernel multiplies both and adds their products. The memory-saving modes instead expand one matrix at a time for BF16 cuBLAS GEMM. Image and video embeddings are placed in their chunk rows. In every chunk but the last of a prompt, the last layer only computes and stores its keys and values, as nothing reads its output. `OUTSHINE_PREFILL_CHUNK` sets the chunk size; `OUTSHINE_PREFILL_CHUNK=1` restores token-by-token prefill through the decode path. See [Prompt cache](#prompt-cache) for what a request can skip.

## Build and run

Requirements: Rust 1.100+, CUDA 13.5 at `/opt/cuda` (override with `CUDA_HOME`), an SM120 GPU, and FFmpeg/ffprobe for videos. The GPU must have room for the checkpoint; stop other model servers first.

```sh
python3 tools/download.py models/Muse-Glimmer-1.5-30B-NVFP4
cargo build --release --locked
./target/release/outshine-engine self-test
./target/release/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8001 8192
```

The positional arguments to `serve` are checkpoint directory, port, and context limit. It listens on `127.0.0.1`; `OUTSHINE_HOST=0.0.0.0` opens it to the network, without authentication. The model ID is `muse-glimmer-1.5-30b`.

```sh
curl http://127.0.0.1:8001/v1/messages -H 'content-type: application/json' -d '{"model":"muse-glimmer-1.5-30b","max_tokens":256,"temperature":0,"output_config":{"effort":"low"},"messages":[{"role":"user","content":"What is 19 + 23? Reply with only the number."}]}'
```

Use `"stream": true` for SSE. `output_config.effort` accepts `low`, `medium`, `high` and `xhigh`. The server maps Claude Code’s `max` to `xhigh`, the highest strength in Glimmer’s template and its default. Reasoning counts toward `max_tokens`. Requests that enable `thinking` get it back as a `thinking` block whose `signature` carries the text. Send the block back unchanged, as Claude Code does: the chat template keeps earlier reasoning in the prompt, and the prompt cache needs it to match. `"display": "omitted"` leaves the visible text empty. Use a sufficient token budget for reasoning-heavy requests.

## Claude Code

Follow [Build and run](#build-and-run) through the release build and download
the [DFlash2 assistant](#dflash2). With the GPU available, start the coding
server from the engine checkout.

```sh
./tools/outshine-code serve
```

In the project you want to edit, run the client with the path to this
checkout. Additional arguments go to [Claude Code](https://code.claude.com/docs/en/cli-reference).

```sh
/path/to/outshine-engine/tools/outshine-code claude
```

The launcher sets the [Messages endpoint](https://code.claude.com/docs/en/llm-gateway)
to `http://127.0.0.1:8001` and routes the main, small and subagent model
names to `muse-glimmer-1.5-30b`. It supplies a dummy API key for the local
server. The client runs in the current directory with its usual tool
permissions. The launcher leaves the active system service alone.

The coding server reserves 262,144 tokens by default. This accommodates
the 32,000-token output budget that Claude Code 2.1.354 requested in our
tests. Both commands read `PORT` and `OUTSHINE_CONTEXT`. If you change
either, set it for both commands. For native context, also see the memory
settings below. Override `OUTSHINE_MODEL_DIR` or `OUTSHINE_DFLASH_DIR` on
the server to use other checkpoint locations.

To use the full context for text, set `OUTSHINE_CONTEXT=1048576` for both
commands. At that size the launcher defaults to `OUTSHINE_LOW_VRAM=1` on
the server. It gives Claude Code's [streaming idle watchdog](https://code.claude.com/docs/en/network-config#streaming-idle-watchdogs)
an hour for a cold prefill. You can override either setting. The client
[uses the declared context](https://code.claude.com/docs/en/model-config#correct-the-window-for-a-gateway-or-custom-model-id)
and can still compact or decline a prompt based on its own token estimate.

The coding launcher loads DFlash2. When Claude Code omits sampling options,
the engine uses the checkpoint's temperature 1.0, top-p 0.95 and top-k 64.
Explicit options win. Set `OUTSHINE_DEFAULT_TEMPERATURE=0` on the server for
greedy decoding. Set `OUTSHINE_EFFORT` on the client to adjust reasoning effort.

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

### Client smoke test

For repeatable results, start the server with
`OUTSHINE_DEFAULT_TEMPERATURE=0 ./tools/outshine-code serve` and use `OUTSHINE_EFFORT=medium`
for the test. With the server running, use the installed native Claude Code CLI
on Linux. The test requires `bwrap`, `socat`, Git and Python 3. It uses an
isolated home and project, and a socket to the local model. It verifies
streamed tool calls, a real edit, independent unit tests, session resume
and ToolSearch. Add `--image` after preparing the media fixtures to test
reading a PNG. Use `--fff` to discover and invoke `mcp__fff__grep` with the
installed `fff-mcp` executable. Pass `--claude PATH` if the native Claude Code
executable is elsewhere.
With `--long`, a second session edits a file using about 145,000 tokens
of Rust and CUDA code from commit `9928cc9` and answers a follow-up
after resuming. See [coding benchmarks](docs/benchmarking.md#claude-code-on-the-local-hard12-tasks)
to run the two local ctxctl tasks in isolated containers.

With the native text server, use `OUTSHINE_CONTEXT=1048576 python3 tests/claude_code.py --native`
for the same edit with generated Rust page tables on both sides of the
source snapshot. This checks for at least a million input tokens on every
turn in the second session. Allow ten minutes for the first prefill.

```sh
python3 tests/claude_code.py
```

## Several conversations at once

```sh
OUTSHINE_CONVERSATIONS=4 OUTSHINE_SHARED_CONTEXT=786432 ./target/release/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8001 262144
```

`OUTSHINE_CONVERSATIONS`, 1 by default, is how many requests the server answers at
a time. At least 32 more wait for their turn. `OUTSHINE_SHARED_CONTEXT` is how many tokens
all of them can hold together, by default the context limit. Each one can fill the limit
while the others leave room.

- With DFlash2, replies share their passes: the drafter fills in two blocks at a time and the
  target verifies the drafts of up to four in one pass of 128 rows. Without it, or with `top_k` over
  64, replies take turns of 16 tokens
- While a prompt is read, one chunk of it and one round of the replies alternate. Of several
  prompts, one that ends with its next chunk goes first, then the oldest
- A conversation that starts like another one on the GPU copies that beginning. Parallel
  requests with the same system prompt, such as subagents, read it once
- When a prompt needs room, conversations without a request leave the GPU first, the one not
  used for longest before the others. The host cache keeps them, except for a last question
  and reply that the new prompt replaces. If the running ones fill the
  shared context, the request waits. A reply that finds no room ends with `max_tokens`
- Two to four slots share the memory of two, so sliding layers keep 8,192 tokens each with
  four instead of 16,384, and a client can edit less far back without the host cache
- Passes of other sizes round differently. The same request and seed can give another text
  beside others than alone

## DFlash2

Download the [NVFP4 assistant](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant/tree/29586efd3008f8df8f0c6fd573ec283e3cd85e43) into a separate directory and point the server at it. Both checkpoints are already present on this machine.

```sh
python3 tools/download.py --assistant models/Muse-Glimmer-1.5-30B-NVFP4-assistant
OUTSHINE_DFLASH_DIR=models/Muse-Glimmer-1.5-30B-NVFP4-assistant ./target/release/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8001 8192
```

The assistant supports greedy decoding and sampling with `top_k` up to 64. For
higher values, sampling runs on the target alone. The five-layer drafter scores
16 candidates for each of the next 15 tokens and every pair of neighbors among
them, and the host grows the 31 likeliest paths into a tree of drafts. The drafter runs on copies of its
weights with 3 bits in the MLP and 4 elsewhere, fitted when it loads: they draft
0.7% fewer accepted tokens and take 0.5 ms off a round. The candidates are the
best of the 256 tokens that a 1-bit copy of the vocabulary head scores highest,
by their exact logits. The target verifies the anchor and the tree in one
32-row pass: a row reads the context, its ancestors and itself, at the position
of its depth.

The target's own tokens need the best 64 logits of each row at most. A 3-bit copy
of the head scores every token, and the best 512 get their exact logits, which
takes 0.3 ms less than the whole head for 32 rows. The copy's scores also bound
what any other token's logit can be: in 5.4 billion scores of recorded replies
they missed by at most 0.075 of the hidden state's length, and the engine allows
for 0.08. Where a token beyond the 512 could change the draw, the whole head
scores the row and decides. That is 0.3% of the rows in chats and 1.9% in code
when sampling, and none when greedy.

The 1-bit copy takes 200 MiB and the 3-bit one 521 MiB. Each is fitted if 4.5 GiB
stay free after everything else is loaded, as at the default context; otherwise
the head scores every token. The memory-saving modes never fit them. The host
applies the model's soft cap, temperature and top-p to the requested top-k,
breaking ties by ascending token ID, and walks the tree by its draws: a draw that
was drafted after the current row moves to that row, and the first one that was
not becomes the next anchor. The walked rows' keys and values then move to the
front of the pass. Every token is therefore
drawn by the target's sampler from the target's logits after the tokens emitted
before it, one random draw per token, whatever was drafted. A draw takes the
token of the nucleus whose logit plus Gumbel noise is largest, which is a draw
from the nucleus's probabilities. The noise is fixed by the seed, the number of
the draw and the token, so the host adds it to the drafter's scores and the
tree leans to the tokens the next draws favor. In coding sessions trees of 16
rows yielded 4.0 tokens per pass where their greedy path alone yielded 3.1, and
4.3 with the noise. Trees of 32 rows yield 7% to 11% more than those.

A tree that is one chain is all the drafter is sure of for its 15 tokens, and
a round ends there however sure it is. Where the request's text and that chain
end in 8 tokens that occurred before, the 16 tokens that followed them there
are drafted after the chain, and the target verifies all of it as a chunk of
up to 32 rows. Of the latest 8 such places the one that shares most text is
copied. Tool calls repeat their wrapping, paths and the lines they edit:
replayed on the drafts of 19 recorded replies, copies save 8% of the rounds of
their tool calls, which makes those 1.06 times as fast. A chunk of 32 rows
takes 0.2 ms longer than one of 16 after 8K tokens and 0.5 ms after 64K. In
reasoning 1 round in 134 copies, and the replay takes the same time.
Where 64 tokens agree, as in a file written anew, the copy is 48 tokens long
and the chunk has 64 rows, which take 2 ms longer than 32 after 8K tokens and
2.5 ms after 64K.

`OUTSHINE_SEED` seeds the first request's sampler, and each later request's one
higher. Logs report acceptance, tokens per verification and the copies drafted
and accepted. The prefill chunk must be at least 128. Omit `OUTSHINE_DFLASH_DIR`
to run the target alone.

The standalone server defaults to temperature 1. Set `OUTSHINE_DEFAULT_TEMPERATURE` from 0 through 1 to choose a fallback for requests that omit temperature. Batched verification changes floating-point reduction order, so a target with and without the assistant can produce different text. Compare on your workload with [the benchmark](docs/benchmarking.md).

## Prompt cache

A request computes only what follows the longest beginning it shares with a
conversation the server still holds, down to the token and including the
replies the model generated.

- The GPU holds the last conversation of each slot. Sliding layers keep up to 16,384 tokens
  instead of their 2,048-token window, so a client can edit or retry recent
  turns
- After 200 ms without a request the server copies its keys and values to pinned
  host memory, from where they return after another conversation has taken its place. After a
  reply of more than about 13,000 tokens the copy from before the question stays,
  in case the client drops the reply. Conversations share the pages of a common
  beginning. The system prompt and tools are also kept on their own for
  new sessions and subagents. `OUTSHINE_HOST_CACHE_MIB` sets the limit (default
  8192, 0 turns it off), and it drops to what the host can pin if that is less.
  100K tokens take about 0.8 GiB
- An interrupted reply, or one with a malformed tool call, stays cached up to its
  last token
- `OUTSHINE_CACHE_FILE` names a file that keeps all of this over a restart. The
  server writes it when SIGTERM or SIGINT stops it, and reads it before it serves.
  A crash loses what was cached since the last clean stop. The file is as large
  as the host cache in use and holds the text of the conversations, so only its
  owner can read it. A damaged file, or one from other checkpoints, another
  context length, memory mode or number of conversations, or a larger `OUTSHINE_HOST_CACHE_MIB`, is ignored
  with a warning

SIGTERM and SIGINT cut off running replies.
- The template can spell a returned reply differently: it breaks control tokens in
  content, reformats JSON arguments and drops blank messages. The server recognises each
  finished message by its text in the next prompt and keeps the tokens the model
  sampled. A message with control tokens in its content is encoded again
- Claude Code adds default arguments to tool calls and a different billing
  header to every system prompt. The server restores the call the model wrote
  and drops the header

The `prompt cache` log line reports what each request reused. Run with
`RUST_LOG=info,outshine_engine=debug` to see where a prompt departs from the
last conversation.

## Native context on a 32 GiB RTX 5090

For text with DFlash2, stop other GPU workloads first and run

```sh
OUTSHINE_LOW_VRAM=1 OUTSHINE_DFLASH_DIR=models/Muse-Glimmer-1.5-30B-NVFP4-assistant target/release/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8012 1048576
```

The server keeps active BF16 keys and values on the GPU. It maps the input embedding and draft lookup tables into about 1 GiB of pinned system RAM, and sliding layers keep 4,096 tokens. It also skips the extra five-bit MLP scale layout, which can slow decode. Leave this mode off when the default fits.

On a dedicated 5090, try `OUTSHINE_LOW_VRAM=embeddings` to map just the 721 MiB input table. This retains the faster MLP scales and draft tables in VRAM. With the desktop moved off the GPU, 236 MiB remained after a 47K request at native capacity. Use `1` for more headroom.

With the desktop on the 5090 and the default 1,536-token prefill chunk, free VRAM can fall below 150 MiB. Desktop usage can prevent startup. Avoid vision at this capacity. A smaller `OUTSHINE_PREFILL_CHUNK=512` reduces workspace use but can change generated tokens.

Run `python3 tests/native_context.py` from a checkout with commit `9389c01` available to exercise the limit, retrieval and a follow-up. The cold request takes about 6.5 minutes and the follow-up 0.7 s.

## Messages contract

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

Videos are sampled uniformly at a target of 2 frames/second, at most 600 frames, grouped in pairs, and encoded with timestamps. The server rejects videos whose media embeddings exceed the configured context. An image takes up to 4,096 tokens of 28 × 28 pixels. A pair of frames takes up to 256 of 56 × 56 pixels, as Glimmer 1.5 averages every 2 × 2 patches of a video. Inputs are bounded by the 64 MiB HTTP body limit and the context budget.

Tool choice supports `auto` and `none`. Forced tool choice returns an error. Tool calls produce `tool_use` content and `stop_reason: tool_use`. The server emits argument deltas after parsing the complete tool message. The client executes tools.

The adapter preserves in-conversation `system` and `developer` turns. It accepts tool additions in those turns or the top-level system prompt. A ToolSearch result can reference a deferred schema from the current request. A tool result can contain text blocks and base64 images.

The server does not implement URL media, hosted tools, Files API references, documents, cache-control billing semantics, or JSON-schema-constrained decoding.

## Responses contract

`POST /v1/responses` translates to the Messages contract and back, so both share the prompt cache and its limits. It takes text and base64 images, function tools, function calls with their outputs, `instructions`, `reasoning`, `max_output_tokens` and streaming. A request without `max_output_tokens` can fill the context.

- The server stores no responses. Each request carries the whole conversation in `input`, and `previous_response_id` returns an error
- Reasoning comes back in `encrypted_content`, which is encoded but not encrypted. Send the item back unchanged. `reasoning.summary` adds the full reasoning as its summary
- Functions in a `namespace` reach the model in Glimmer's own format for them. Other tools, such as `web_search`, are left out of the prompt

To use it from Codex, set `wire_api` to `responses` and `base_url` to `http://127.0.0.1:8001/v1` for a model provider.

## Gemini contract

`POST /v1beta/models/muse-glimmer-1.5-30b:streamGenerateContent` translates to the Messages contract in the same way. It takes text, base64 images and video in `inlineData`, function declarations with `parametersJsonSchema`, function calls with their responses, `systemInstruction` and `generationConfig`. The other methods return 404.

- Thoughts come back in `thoughtSignature` of the next part, encoded but not encrypted. `thinkingConfig.includeThoughts` also shows them. Send the parts back unchanged
- `thinkingLevel` sets the effort. `thinkingBudget` has no effect
- Google's tools, such as `googleSearch`, are left out of the prompt

To use it from Antigravity's CLI, export `GEMINI_API_KEY` with any value and `GOOGLE_GEMINI_BASE_URL=http://127.0.0.1:8001`, add the model to `~/.gemini/antigravity-cli/settings.json`, and start `agy --model Outshine`:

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

## Validation

See [docs/results.md](docs/results.md) for measurements and transcripts, and [docs/comparison](docs/comparison/README.md) for the scripts and raw data behind the comparison with other engines. Three commands run all checks:

```sh
mise install                                 # the linters
git config core.hooksPath .githooks          # runs tools/check.sh before each push
PYTHON=~/.venv/bin/python tools/check.sh     # two minutes, no GPU
PYTHON=~/.venv/bin/python tools/gpu-tests.sh # thirteen minutes, needs the whole GPU
tools/fuzz.sh 600                            # as many seconds as you give it, no GPU
```

`tools/check.sh` runs everything that needs no GPU: Clippy, rustfmt and the unit tests, clang-tidy, clang-format and nvcc with warnings as errors for the kernels and benchmarks, Ruff and basedpyright, ShellCheck and shfmt, `cargo deny`, `cargo machete` and `typos`. The rules are strict and any finding fails the run. A rule that is off has its reason next to it, in `Cargo.toml`, `.clang-tidy`, `pyproject.toml`, `.shellcheckrc` or `deny.toml`. An exception in the code needs a reason too. It needs clang-tidy and clang-format from the system, and a Python with PyTorch and pytest in `PYTHON`. For the hook, set `PYTHON` in the shell or in `mise.local.toml`.

`tools/gpu-tests.sh` runs three suites. Give it a name to run only one. It builds to `target/tests`, so a server that runs from `target/release` keeps its binary.

- `integration` starts a server and talks to it over HTTP, in three minutes:
  - The three APIs: replies, streams, token counts, stop reasons, tool calls, images, video, and refused or damaged requests
  - 40 turns of recorded coding sessions, whose replies must stay the same to the letter
  - Four conversations at once, follow-ups that reuse the cache, clients that hang up, and a full queue
  - The cache file over a restart, and damaged or foreign ones
  - Claude Code, Codex and Antigravity's CLI, each of which fixes a function in a sandbox that reaches only the server. They have to be installed, with `bwrap` and `socat`
  - Speed and GPU memory, at most 5% slower and 64 MiB larger than recorded on an RTX 5090
- `kernels` compares CUDA outputs with independent eager calculations in PyTorch, including sliding-cache wraparound and full and window vision attention, and the whole vision encoder with Meta's
- `engine` runs the ignored Rust tests on the full checkpoint: the cache to the bit, drafts, sampling, conversations side by side, and random sessions of six clients that rewind, hang up and displace each other

After a change that is meant to alter replies or speed, `tools/gpu-tests.sh integration --record` saves the new ones in `tests/fixtures`, where the diff shows them. Other arguments go to pytest, such as `-k gemini`. The recorded sessions start on an empty server, one after the other: rounding depends on how many tokens are read at a time, so the cache and other conversations can turn a tie between two tokens. So can another program that holds GPU memory while the server starts: the server then leaves out copies of weights that decode faster, and what replaces them rounds differently.

Many unit tests are [properties](https://proptest-rs.github.io/proptest/) checked on random inputs. `PROPTEST_CASES=5000 cargo test reply` tries more of them. A failure prints the smallest input that shows it and saves its seed in `proptest-regressions`, which the next run tries first. Turn it into a plain test and delete the file.

`tools/fuzz.sh` searches for inputs that break the checks in `src/properties.rs`, guided by the code they reach. It covers what reads input from outside: `request` for the bodies of the three APIs, `reply` for any tokens the model could sample, `image` for image files and `safetensors` for headers of checkpoints. What it learns stays in `fuzz/corpus`. An input that fails goes to `fuzz/artifacts`, and `cargo fuzz run --sanitizer none TARGET FILE` repeats it.

Performance is measured with `tests/benchmark.py` against a running server and compared between commits; see [docs/benchmarking.md](docs/benchmarking.md) and the [optimization ledger](docs/optimization-ledger.md).

## Sources

- [Official checkpoint](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4), pinned to `10be8b0abc62ea899ac715f7d9ad29517b203604`
- [Quantization specification](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-NVFP4/blob/10be8b0abc62ea899ac715f7d9ad29517b203604/qat_quantization_spec.json)
- [Transformers reference architecture](https://github.com/huggingface/transformers/blob/be298fb8854d068d0f0eeeba29bbeedafb02b909/src/transformers/models/muse_glimmer/modeling_muse_glimmer.py)
- [cuBLASLt scale layout](https://docs.nvidia.com/cuda/cublas/index.html#d-block-scaling-factors-layout)
- [Messages streaming protocol](https://platform.claude.com/docs/en/build-with-claude/streaming)

Model weights and downloaded reference code are stored outside version control. The engine follows the architecture and preprocessing behavior in the Apache-2.0 Transformers reference. Model licensing remains with the checkpoint distribution.
