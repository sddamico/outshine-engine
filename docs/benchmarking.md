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

## Coding tasks

`tests/claude_harbor.py` lets Claude Code work on coding tasks in Harbor's format and grades each
patch with the task's hidden tests. It needs the native Claude Code executable, Python 3.12+, Docker
and `socat`. The harness never pulls images, so pull those of the tasks first:
`sed -n 's/^docker_image = "\(.*\)"/\1/p' deep-swe/tasks/*/task.toml | xargs -n1 docker pull`.

The client gets the task's instruction, the pinned checkout and six tools (Read, Edit, Write, Bash,
Glob and Grep). It runs in an offline container that reaches only the Messages API of the local
server. The grader gets a fresh container and the Git diff from the base commit to the client's
HEAD, so uncommitted edits do not count.

```sh
python3 tests/claude_harbor.py check --dataset deep-swe/tasks --output artifacts/check
python3 tests/claude_harbor.py run --dataset deep-swe/tasks --tasks tests/fixtures/deepswe.txt \
  --engine outshine --effort high --repeats 2 --output artifacts/coding/outshine
```

- `check` runs without a model. The reference solution of each task has to be graded 1 and an empty
  patch 0
- `run` takes a copy of the client with `--claude`, because Claude Code updates itself. Runs that
  are compared need the same one
- An attempt ends after 200 requests with tool calls (`--turns`) or 400,000 output tokens
  (`--output-tokens`), not after a time, so a slower server loses no tasks for its speed
- `<output>/<task>/<attempt>/` has the client's events, the committed patch, the grader's log and
  `result.json`. Only `reward: 1` means that all required tests passed
- An attempt without a grade has an `error` instead: the server failed or was gone, the image was
  missing, or the client or the grader hung. The same command repeats those and keeps the rest, also
  after an interruption
- `--jobs` and `--graders` are how many clients and graders run at a time. Containers start only
  while 25 GB of memory are available (`--reserve-gb`)

### Outshine against a reference engine

The question is whether the model solves as many tasks on Outshine as on an engine that serves the
same weights more exactly. This was written down before the first run. Only eight tasks had one
attempt per engine before, to time them and to compare the prompts, and those do not count.
The outcome is in [results](results.md#coding-tasks-against-infernix-at-4fe9811).

**Tasks.** [DeepSWE 1.1](https://github.com/datacurve-ai/deep-swe) at `0b9fabb`: features to add to
91 open source projects in Go, TypeScript, Python, JavaScript and Rust, written for the benchmark
and graded by hidden tests. All 113 are in `tests/fixtures/deepswe.txt`, because all passed `check`.
Their images take about 93 GB in Docker. Meta reports
[74.1%](https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B#benchmarks) for this model with
mini-swe-agent at effort `xhigh`, over four attempts per task
([method](https://research.meta.ai/static/muse-glimmer-1-5-evaluation-methodology)). Claude Code at
`high` is another setup, so only the two engines compare with each other. Epoch AI found that
[at least 23 tasks](https://epoch.ai/benchmarks/deepswe/review) can reject a correct patch, mostly
when it adds tests whose names collide with the hidden ones. That lowers both scores and adds noise,
but favors neither engine.

**Engines.** Both serve Meta's NVFP4 checkpoint, draft with DFlash2 and have four conversations at a
time.

| | Outshine | Infernix, the reference |
| --- | --- | --- |
| Keys and values of global layers | 8 bits | 16 bits, `--kv-dtype bf16`. Its default is 8 |
| Activations of attention in prompts | two 4-bit terms | 16 bits, `--reproducible` |
| Temperature, top-p, top-k | 1, 0.95, 64: the client sends none | the same defaults |
| Reasoning that repeats itself | `OUTSHINE_REASONING_GUARD=0` | `--reasoning-loop off`. The two guards measure differently |
| Part of the output reserved for the answer | none | `--no-thinking-answer-room` |
| End of the turn while reasoning | allowed | `--end-in-thinking allow` |
| Text that looks like control tokens | `OUTSHINE_ESCAPES=template` | the checkpoint's template |
| Earlier reasoning in the prompt | kept | kept |
| Current date in the system prompt | none, clients give it | the template's line is taken out |
| Context | 262,144 | 262,144 |

Claude Code's tool search is off, because Infernix shows the model the placeholder tool that it adds
and Outshine does not. With that, recorded sessions of up to 181 messages have the same number of
tokens on both engines, except after a failed tool call. Two differences stay:

- The result of a failed tool call begins with `Tool error: ` on Outshine and with `[tool_error]` on
  Infernix
- When the model writes a malformed tool call, Outshine fails the request and the client asks again,
  while Infernix returns the call as text, which ends the session. That favors Outshine, so the
  comparison counts repeated requests

```sh
export OUTSHINE_CONVERSATIONS=4 OUTSHINE_SHARED_CONTEXT=1048576 OUTSHINE_REASONING_GUARD=0 OUTSHINE_ESCAPES=template
bench() {
  python3 tests/claude_harbor.py run --dataset deep-swe/tasks --tasks tests/fixtures/deepswe.txt \
    --claude claude-2.1.358 --effort high --repeats 2 --engine "$1" --output "artifacts/coding/$1"
}
export -f bench
docs/comparison/serve/outshine.sh bash -c 'bench outshine'
INFERNIX=~/infernix docs/comparison/serve/infernix-reference.sh bash -c 'bench infernix'
python3 tests/harbor_compare.py artifacts/coding/infernix artifacts/coding/outshine
```

**Analysis.** `tests/harbor_compare.py` pairs the engines by task. The result is the mean difference
of the tasks' scores with a 95% interval from resampling the tasks. It is read once, after both runs
are complete. Attempts without a grade are left out, and a second line counts them as unsolved. The
first request of a task has to have the same number of tokens on both engines, or their prompts
differ.

**Size.** Two attempts per engine at every task. Simulated on the
[public attempts](https://deepswe.datacurve.ai/) of 33 setups that solve 60-75% of these
tasks, that gives a 95% interval of about ±6 points. A loss of 15 points is found in 99% of runs and
one of 10 points in 86%, but one of 5 points only in 34%. So a run that finds no difference rules
out a large loss and says little about one below 10 points. Finding 5 points in 80% of runs takes
seven attempts per engine. The eight timed tasks took 5 minutes per attempt on Outshine and 9 on the
reference, four at a time. That makes about 13 GPU hours for both engines, or 9 to 19 with the spread
between tasks.

## DFlash2 projection microbenchmark

Use the same CUDA toolkit as the Rust build. The benchmark compares the
candidate with the previous kernel before timing, over BF16 projections and
the FP32 head. Pass `--sweep` after the repetition count to compare draft
tile sizes.

```sh
/opt/cuda/bin/nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a tools/draft_gemm4_bench.cu -lcublasLt -lcublas -o artifacts/draft_gemm4_bench
./artifacts/draft_gemm4_bench 5 --sweep
```
