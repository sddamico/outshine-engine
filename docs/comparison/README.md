# Comparison with other engines

Scripts and raw data behind the comparisons in [results.md](../results.md), measured on
December 22 and 23, 2026, with llama.cpp on December 28 and with Basalt on December 30.

| Engine | Commit | Weights | Speculation |
| --- | --- | --- | --- |
| Outshine | `1185016`, `d02b4c6` against llama.cpp and `fca545f` against Basalt | Meta's NVFP4 | DFlash2, copies |
| [Loopy](https://github.com/itsthecsguy/loopy) | `a0be70d` | Meta's INT4 GGUF | DFlash2, lookup; its RTX 5090 preset |
| Infernix | `7cfd7cfae` | Meta's NVFP4, converted | DFlash2, n-grams |
| [mengine](https://github.com/satellitedown/mengine) | `6cc0510` | Meta's NVFP4 | DFlash2, lookup |
| [llama.cpp](https://github.com/ggml-org/llama.cpp) | `a4e65a860` with a patch | Unsloth's NVFP4 GGUF | DFlash2 |
| [Basalt](https://github.com/jesdga95/basalt) | `0ef033aee` | Meta's NVFP4, converted | DFlash2, copies |

The patch is [#35154](https://github.com/ggml-org/llama.cpp/pull/35154), which gives the sliding
layers their own types of keys and values. The merge of both is `f405ec246` in the names of the
data. It was built with `q4_1-q4_1` added to `GGML_CUDA_FA_QUANTS`.

## Running it

Each launcher starts one server, waits until it answers, runs the command and stops the
server. Nothing else may use the GPU, and a busy CPU costs up to 15%. To outrank other
programs of the same user, start `bench.slice` with a high weight and prefix the launcher with
`systemd-run --user --scope --slice=bench.slice`:

```sh
systemctl --user start bench.slice
systemctl --user set-property --runtime bench.slice CPUWeight=10000
```

```sh
cd docs/comparison
serve/outshine.sh python3 turns.py mine
INFERNIX=~/infernix serve/infernix.sh python3 turns.py infernix
MENGINE=~/mengine serve/mengine.sh python3 turns.py mengine
LOOPY=~/loopy GGUF=~/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf serve/loopy.sh 77824 python3 loopy.py loopy turns 77824
LLAMA=~/llama.cpp/build/bin/llama-server serve/llama.sh python3 turns.py llama
BASALT=~/basalt serve/basalt.sh 1 python3 turns.py basalt
python3 compare.py infernix mine
```

| Script | Measures |
| --- | --- |
| `turns.py` | Generation on 160 turns of eight recorded Claude Code sessions, prompts of 3K to 76K tokens |
| `suite.py` | Generation on Loopy's 120 prompts from MT-Bench, CanItEdit and CNN/DailyMail |
| `prompts.py` | Time to the first token, for new prompts and for turns that add 390 tokens |
| `parallel.py` | Generation for up to eight conversations at a time, and a new prompt beside three replies |
| `loopy.py` | The first two for Loopy, whose Messages route has no tools for Glimmer |
| `compare.py` | The speed ratio of two engines over the same turns |

The [grid of context lengths and requests](../results.md#context-lengths-and-requests-at-734e362) comes from
`llm_decode_bench.py` of [llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) 0.7.7,
unmodified:

```sh
python3 llm_decode_bench.py --host localhost --port 8000 --model muse-glimmer-1.5-30b \
  --contexts 0,4096,16384,32768 --concurrency 1,2,4,8 --duration 30 --max-tokens 8192 \
  --standalone-prefill --prefill-contexts 4096,8192,16384,32768 --display-mode plain --no-resume
```

Its rows from 64K on had `--contexts 65536,131072,262144 --concurrency 1,2,4 --max-tokens 4096` and the
same lengths as `--prefill-contexts`.

The [scores of the answers](../results.md#answers-at-734e362) are from [lmx](https://www.localmaxxing.com/benchmarks)
0.1.80. For Terminal-Bench, with `N` from 1 to 10 and four of them at a time:

```sh
lmx eval terminal run terminal-bench-2-1 --shard N --base-url http://localhost:8000 \
  --model meta-models/Muse-Glimmer-1.5-30B --served-model muse-glimmer-1.5-30b \
  --thinking-level high --max-turns 100 --run-dir run-N
```

[THIRD_PARTY.md](../../THIRD_PARTY.md) has the licenses of the projects that the recorded turns quote.
`turns.jsonl.xz` holds the requests of the recorded turns, `turns-rendered.jsonl.xz` the same as
the text the model reads. Two agent tasks, `termenv` and `sqlfmt`, were each solved four times.

Infernix ran with a chat template that differs from Meta's only in leaving code such as
`f <| x` as it is.

## Data

`data/<measurement>/<engine>-<commit>.json` holds one row per reply: `tokens` generated,
`seconds` until the client had the reply, and `first`, the seconds of the request for one token
before it. A `-2` or `-3` marks another run. `loopy-a0be70d-2` and `-3` of the suite alternated
with the two of `outshine-1185016`. `edits` are the suite's edits and summaries with up to 4,096 tokens. `parallel` holds the tokens a second of each
conversation, `matrix` the reports of llm-inference-bench as it wrote them, and `localmaxxing`
which problems each run of a benchmark solved. `prompts` and
`no-drafter` hold lists for each prompt length: seconds, prompt tokens and cached tokens, or
tokens a second and tokens.

`data/earlier-runs.tar.xz` has the results and validation logs of the builds in between. The [optimization ledger](../optimization-ledger.md) says what came of them.
