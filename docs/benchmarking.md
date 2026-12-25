# Benchmarking

`tests/benchmark.py` measures a running server over HTTP and judges a candidate commit against a baseline. Results go to `artifacts/bench/` (ignored by Git): `<label>.json` holds every request, `<label>.md` the summary table.

## Procedure

The GPU runs one server at a time, so baseline and candidate are measured one after the other with the same options.

1. Build the commit: `cargo build --release --locked`. A candidate that fails `tools/gpu-tests.sh integration` is rejected without benchmarking
2. Start the server with its log in a file: `./target/release/outshine-engine serve models/Muse-Glimmer-1.5-30B-NVFP4 8001 8192 > artifacts/server-<label>.log 2>&1 &`
3. Wait for `ready` in the log
4. Benchmark: `python3 tests/benchmark.py run --label <label> --commit <sha> --server-log artifacts/server-<label>.log`
5. Stop the server and repeat steps 1–4 for the other commit
6. Compare: `python3 tests/benchmark.py compare artifacts/bench/<baseline>.json artifacts/bench/<candidate>.json --out artifacts/bench/<candidate>-vs-<baseline>.md`
7. Record the verdict in [optimization-ledger.md](optimization-ledger.md)

Each run restarts the server, so both runs start from an empty prefix cache. Options default to cold lengths 128, 512 and 2,048 tokens, a 1,024-token warm prefix, 3 trials, `max_tokens` 128, temperature 0 and effort `low`. The defaults take roughly ten minutes at the baseline's prefill rate. Run the offline harness checks with `python3 tests/test_benchmark.py`; they use a stub server and say nothing about the engine.

## Workload

- **Warmup**: one short untimed request, so first-use costs stay out of the trials
- **Cold**: a unique prompt per length and trial, generated from a seed and calibrated with `count_tokens` to within 1% of the target. Only the chat template header before the user content can match the previous request; the server log reports the reused count, and prefill rate is computed over the remaining tokens
- **Warm**: a prime request with a unique document and one question, then the same document with a different question. The warm request is the one timed; the prime is stored but not summarized. A run warns when the server reused less than the prefix

Prompts depend only on the seed, length and trial, so two runs send byte-identical requests in the same order. Every request asks for a long list so that it uses the whole output budget; a run warns when a request stops early.

## Metrics

| Metric | Source | Meaning |
| --- | --- | --- |
| `prefill_tokens_per_second` | server log | `(input_tokens - reused_prompt_tokens) / prefill_seconds` |
| `decode_tokens_per_second` | server log | all generated tokens, including private reasoning, over the time after prefill |
| `ttft_public_s` | client | request sent to the first public `content_block_delta` |
| `total_s` | client | request sent to `message_stop` |
| `public_intertoken_median_s` | client | gap between public deltas; a gap can span tokens that produce no delta |
| `private_tokens_estimate` | both | `output_tokens` minus public deltas |

These requests leave `thinking` off, so the server sends no reasoning and `ttft_public_s` covers prefill and all private decode before the answer. It is the delay a user sees, not prefill time. `message_start` is sent before prefill and is recorded but not judged. Prefill and decode are taken from the server's `request completed` log line, which the harness matches to each request by its input token count. Server `prefill_seconds` starts when the engine thread takes the request, so it includes template rendering and tokenization. Without `--server-log` only client timings are available and the run says so.

Raw JSON stores the public response text and its hash for the correctness check. Markdown reports contain numbers only.

## Verdict

`compare` returns ACCEPT (exit 0), REJECT (exit 1) or NO-GAIN (exit 2). The rules, in order:

1. Both runs used the same options (lengths, warm prefix, trials, `max_tokens`, effort, seed, log on/off)
2. No request returned an error
3. Every request matches its baseline counterpart in prompt hash, input tokens, output tokens, stop reason and public text hash. Greedy decoding is deterministic, so any difference means the candidate changed numerics. Numerical changes are evaluated with the reference tests, not this benchmark
4. For each case and metric, the change in the median is compared with a noise band: the larger of `--tolerance` (default 3%) and each run's (max − min) / median across trials. Worse by more than the band in any metric rejects the candidate
5. Better by more than the band in a primary metric (`--primary`, default prefill rate, decode rate and public TTFT) accepts it; otherwise the result is NO-GAIN

To check the noise band on its own, benchmark the baseline twice and compare the runs; the result should be NO-GAIN.

## Prefill and quality without a server

```sh
./target/release/outshine-engine bench models/Muse-Glimmer-1.5-30B-NVFP4 code.txt 4096,32768,131072 32768 profile
```

The text file must hold 1,024 tokens more than the longest length. The run
prints one line of JSON:

- `cold`: time to read a prompt of each length
- `warm`: time for 16, 64, 400 and 1,024 more tokens at each length
- `score`: the negative log-likelihood and most likely token at every eighth of
  the given number of tokens. Kernels that change rounding are judged by the
  mean difference to an earlier run and its standard error
- `profile_*`: milliseconds per stage of one chunk, with the GPU synchronized
  after each

Prefill holds an RTX 5090 at its 600 W limit, which lowers the clock. A kernel
timed alone for a few milliseconds runs at a higher one, and gains that also
raise the power shrink to half in a whole prompt. Repeat the work of a layer for
seconds and compare the energy per pass, from NVML's
`nvmlDeviceGetTotalEnergyConsumption`, before trusting such a number. Each
length in `cold` is read once, so the first one includes loading kernels.

## Speculative rounds without a server

```sh
OUTSHINE_DFLASH_DIR=models/Muse-Glimmer-1.5-30B-NVFP4-assistant ./target/release/outshine-engine rounds models/Muse-Glimmer-1.5-30B-NVFP4 code.txt 8192,65536
```

The run prints one line of JSON. `rounds` holds, for each number of tokens
already read, in milliseconds:

- `plain_ms`: the median decode step without drafts
- `pass_ms`: the median verification pass by number of rows, from 1 to 64, with
  kept history codes if they fit
- `tree_ms`: the same for draft trees of 16 to 32 rows
- `round_ms`, `verify_ms`, `draft_ms` and `tokens_per_verify`: the means of 300
  tokens decoded with draft trees

`scores` holds what `bench` reports as `score`, for the 4,096 tokens after the
longest length, read once in passes of 16 rows and once in passes of 32.

## Comparing local decode against llama.cpp

Run from the release checkout with the GPU free. The Python environment needs
`jinja2` and `tokenizers`. Place the target, its `-assistant` sibling and its
`-GGUF` sibling with a `dflash/` subdirectory next to the checkout.

```sh
python tests/llama_compare.py
python tests/llama_compare.py --draft
python tests/llama_compare.py --engine
python tests/llama_compare.py --engine --draft
python tests/llama_compare.py --draft --complete
python tests/llama_compare.py --engine --draft --complete
python tests/llama_compare.py --draft --records
python tests/llama_compare.py --engine --draft --records
```

Each invocation starts one server on loopback port 8012 with 8192 context
slots, warms up once and measures three 64-token generations per prompt.
The script uses the target chat template for llama.cpp and the Messages API
for Glimmer. It checks the 152 and 536 token lengths and reports 63 decode
intervals per generation, excluding the first token produced by prefill.
Private reasoning counts toward the budget. Compare decode rates separately
from end-to-end latency because prefix reuse differs. GGUF and ModelOpt
can produce different tokens and different draft acceptance rates.

Add `--long` to any of the four decode commands for 2,048, 4,096 and
8,064 input tokens. It keeps the 152-token warmup and the same output
budget. Each length uses repeated "apple" padding and the original count
question. This isolates decode throughput as the cache grows. It does
not measure retrieval quality, coding ability or time to first token.
The default 8,192 slots leave room for generation at all three lengths.

With `--complete`, the script measures HTTP wall time, raises the output
budget to 1024 and checks the entire count from one through one hundred.
It disables llama.cpp prompt caching for this comparison with DFlash2.

With `--records`, the same wall clock includes prefill and generation for
a 619-token CSV conversion prompt. The script checks all 64 JSON pairs
against the source rows in order, including leading zeros in SKU strings.
It allows 2048 output tokens, skips one warmup and reports the median of
three complete requests. As with `--complete`, use DFlash2 on both servers
to avoid measuring Glimmer's ordinary prompt cache.

## Multi-turn tool history

Start a local DFlash2 server with room for the longest prompt plus 64
tokens. Run the following on each build with the same instruction and
recording. Each JSONL line is an array of two strings, the command and
its recorded output including any exit status. Keep private histories
outside version control.

```sh
python tests/replay_tools.py instruction.md commands.jsonl --port 8001
```

The client sends one request before the first tool call and one after
each recorded result. Each request allows up to 64 greedy output tokens.
The client never executes a command or feeds the model's predictions
back into the history. It prints wall time and token counts. Compare
`prefill_seconds` and `reused_prompt_tokens` in the server logs separately
from decoding. This measures inference on a fixed history. Live coding
requires a separate agent and grader.

## Verification attention microbenchmark

`tools/verify_attention_bench.cu` times one 16-row verify layer's attention and combine against the kernel from `071a578`, at sliding (2,048) and full (8,192) capacity, and sums 39 sliding and 13 full layers per pass. "hot" repeats a layer with its KV in L2; "cold" flushes L2 before each launch. Before timing it compares every output and split partial byte for byte, including partial blocks, ring wraparound, the unsplit path and prefill chunks, and exits nonzero on any difference.

```sh
/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/verify_attention_bench.cu -lcublasLt -lcublas -o artifacts/verify_attention_bench
./artifacts/verify_attention_bench 152 536 1024 2304
```

## Attention over long histories

`tools/history_attention_bench.cu` times one global layer over 8K to 1M tokens of random INT8 codes, for passes of 1 to 1,536 rows or for the lanes of one verify pass. It takes about 1.9 GiB of VRAM. Built with another version of `chunk_attention.cuh` as `BASELINE`, it times both by turns and counts the outputs that differ. Many rows run into the power limit, so compare the two columns of a run rather than runs.

```sh
/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a -DBASELINE='"/path/to/kernels/chunk_attention.cuh"' tools/history_attention_bench.cu -lcublasLt -lcublas -lnvidia-ml -o artifacts/history_attention_bench
./artifacts/history_attention_bench -r 1,64,1536 131072 1048576
./artifacts/history_attention_bench 32@262144+32@8192+32@8192
```

## Native context retrieval with llama.cpp

Use the same synthetic source prompt as the [Glimmer test](serving.md#native-context-on-a-32-gib-rtx-5090).
Run one server at a time on port 8012. Start with an empty slot. The
following uses the local NVFP4 GGUF, DFlash2 and the desktop preset's
per-layer cache types. The local llama.cpp build supports separate
sliding-window K/V types.

```sh
llama-server -m models/Muse-Glimmer-1.5-30B-NVFP4-GGUF/Muse-Glimmer-1.5-30B-NVFP4.gguf \
  -ngl all -fa on -c 1048576 -np 1 --port 8012 --spec-type draft-dflash2 \
  -md models/Muse-Glimmer-1.5-30B-NVFP4-GGUF/dflash/dflash-Muse-Glimmer-1.5-30B-NVFP4.gguf \
  --spec-draft-n-max 15 --spec-draft-ngl all --cache-type-k q4_1 --cache-type-v q4_1 \
  --cache-type-k-swa f16 --cache-type-v-swa f16 -b 2048 -ub 512 --timeout 14400 -t 8 -tb 16
```

In a second terminal run `python3 tests/native_context.py --llama`.
The client uses the same Jinja2 template and tokenizer as
`tests/llama_compare.py`. Client wall time includes local rendering and
tokenization for llama.cpp. Glimmer accepts messages and does that work
on the server. Check both answers and the reported prefix reuse before
comparing follow-up latency. A fresh server is necessary for cold timing.

## Single-token decode layer

`tools/decode_layer_bench.cu` measures a complete layer from residual
normalization through the tiled down projection. It rotates eight sets
of synthetic weights and KV caches to keep the working set larger than
L2. At positions 152 and 536 it compares the BF16 buffers after 32 steps
for the five-bit baseline, five-bit with weight prefetch, and four-bit
gate/up scales with prefetch. Timing rotates the three cases over seven
rounds with a 32-layer warm-up. The optional argument sets
the number of timed layer calls per round. This excludes the output head,
host work and request handling.

```sh
/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/decode_layer_bench.cu -lcublasLt -lcublas -o target/decode_layer_bench
./target/decode_layer_bench 128
```

## Single-token MLP scale compression microbenchmark

`tools/mlp_scale_bench.cu` verifies bit-identical BF16 output for both `n=1`
MLP shapes (`19968x6656` gate/up and `6656x19968` down) across narrow,
realistic (`62..126` with outliers and exact sentinel words), wide (`0..126`)
and extreme scale regimes before timing. It rotates through 16 copies (~1.28 GB
per shape, >13× L2) so every launch streams from GDDR7, reporting baseline
swizzled `gl_matmul4`, separate `gl_matmul4_packed`, fused
`gl_mlp_gate_up_packed`, per-layer `2x gate/up + down` totals and 52-layer
extra VRAM.

```sh
/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/mlp_scale_bench.cu -lcublasLt -lcublas -o artifacts/mlp_scale_bench
./artifacts/mlp_scale_bench
```

## Claude Code on two Hard12 tasks

Use [the coding server](serving.md#claude-code) with the native Claude
Code executable, Python 3.11+, Docker and `socat`. The harness uses the
`termenv-preserve-ansi-resets` and `sqlfmt-create-table-ddl-formatting` tasks
of Hard12, which is `ibragim-badertdinov/hard12` on Harbor Hub. `--dataset` names the
directory of a copy. The harness never pulls Docker images, so pull those of the two tasks
first. `--claude PATH` and `--port PORT` change where Claude Code and the server are.

```sh
python3 tests/claude_harbor.py --dataset hard12 --effort high --turns 45 --output artifacts/hard12-high
python3 tests/claude_harbor.py --dataset hard12 --effort medium --turns 45 --output artifacts/hard12-medium
```

These commands use the running server's sampling defaults. Record the
temperature, reasoning guard and draft settings with each result. Use
`OUTSHINE_DEFAULT_TEMPERATURE=0` when launching the coding server to
compare against greedy decoding. The client sends the same task at each
effort, and sampled runs can follow different paths.

Choose a fresh output directory for each run. Use `--task` to run just one
task and `--turns` to change the 100-turn limit. The client gets the original
instructions, the pinned checkout and six tools (Read, Edit, Write, Bash,
Glob and Grep). It runs in an offline container with only the local Messages
socket and read-only launcher, client and socket forwarding script mounted.
The verifier gets a fresh container and the binary Git diff from the specified
base commit to the agent's HEAD. Uncommitted edits do not count.

Every task directory contains the event stream, stderr, status, committed
patch, verifier log and `result.json`. A successful Claude Code exit means
the session finished. Only `reward: 1` means the task passed all required
tests. Client turns can include parallel tool calls. Use fixed request
replays when measuring inference changes in isolation.

## DFlash2 projection microbenchmark

Use the same CUDA toolkit as the Rust build. The benchmark compares the
candidate with the previous kernel before timing, over BF16 projections and
the FP32 head. Pass `--sweep` after the repetition count to compare draft
tile sizes.

```sh
/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/draft_gemm4_bench.cu -lcublasLt -lcublas -o artifacts/draft_gemm4_bench
./artifacts/draft_gemm4_bench 5 --sweep
```
