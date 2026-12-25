# Contributing

Outshine serves one model on one card, and is tuned for coding agents on it. Changes that make this faster, more exact or more reliable are welcome. A change for speed comes with measurements as in [benchmarking](docs/benchmarking.md) and a row in the [optimization ledger](docs/optimization-ledger.md), kept or not. If it follows another project, credit it in the file and in [NOTICE](NOTICE).

## Checks

Once, with [mise](https://mise.jdx.dev), clang-tidy and clang-format installed:

```sh
mise install                          # the other linters and cargo-fuzz
git config core.hooksPath .githooks   # runs tools/check.sh before each push
```

`PYTHON` has to name a Python 3.12 or later with the packages in `tests/requirements.txt`. The unit tests read the tokenizer, which `python3 tools/download.py --metadata-only models/Muse-Glimmer-1.5-30B-NVFP4` gets without the weights. `CUDA_HOME` is where CUDA is, if not in `/opt/cuda`. Set both in the shell or in `mise.local.toml`. Three commands then run all checks:

```sh
mise exec -- tools/check.sh      # four minutes, no GPU
tools/gpu-tests.sh               # thirteen minutes, needs the whole GPU
mise exec -- tools/fuzz.sh 600   # as many seconds as you give it, no GPU
```

GitHub runs `tools/check.sh` for each pull request. It covers everything that needs no GPU: Clippy, rustfmt and the unit tests, clang-tidy, clang-format and nvcc with warnings as errors for the kernels and benchmarks, Ruff and basedpyright, ShellCheck and shfmt, `cargo deny`, `cargo machete` and `typos`. The rules are strict and any finding fails the run. A rule that is off has its reason next to it, in `Cargo.toml`, `.clang-tidy`, `pyproject.toml`, `.shellcheckrc`, `typos.toml` or `deny.toml`. An exception in the code needs a reason too.

`tools/gpu-tests.sh` runs three suites. Give it a name to run only one. It builds to `target/tests`, so a server that runs from `target/release` keeps its binary.

- `integration` starts a server and talks to it over HTTP, in three minutes:
  - The three APIs: replies, streams, token counts, stop reasons, tool calls, images, video, and refused or damaged requests
  - 40 turns of recorded coding sessions, whose replies must stay the same to the letter
  - Four conversations at once, follow-ups that reuse the cache, clients that hang up, and a full queue
  - The cache file over a restart, and damaged or foreign ones
  - Claude Code, Codex and Antigravity's CLI, each of which fixes a function in a sandbox that reaches only the server. They have to be installed, with `bwrap` and `socat`
  - Speed and GPU memory, against what was recorded on an RTX 5090: at most 5% slower, 50% for a follow-up, and 64 MiB larger
- `kernels` compares CUDA outputs with independent eager calculations in PyTorch, including sliding-cache wraparound and full and window vision attention, and the whole vision encoder with Meta's
- `engine` runs the ignored Rust tests on the full checkpoint: the cache to the bit, drafts, sampling, conversations side by side, and random sessions of six clients that rewind, hang up and displace each other

After a change that is meant to alter replies or speed, `tools/gpu-tests.sh integration --record` saves the new ones in `tests/fixtures`, where the diff shows them. Other arguments go to pytest, such as `-k gemini`. The recorded sessions start on an empty server, one after the other: rounding depends on how many tokens are read at a time, so the cache and other conversations can turn a tie between two tokens. So can another program that holds GPU memory while the server starts: the server then leaves out copies of weights that decode faster, and what replaces them rounds differently.

Many unit tests are [properties](https://proptest-rs.github.io/proptest/) checked on random inputs. `PROPTEST_CASES=5000 cargo test reply` tries more of them. A failure prints the smallest input that shows it and saves its seed in `proptest-regressions`, which the next run tries first. Turn it into a plain test and delete the file.

`tools/fuzz.sh` searches for inputs that break the checks in `src/properties.rs`, guided by the code they reach. It covers what reads input from outside: `request` for the bodies of the three APIs, `reply` for any tokens the model could sample, `image` for image files and `safetensors` for headers of checkpoints. What it learns stays in `fuzz/corpus`. An input that fails goes to `fuzz/artifacts`, and `cargo fuzz run --sanitizer none TARGET FILE` repeats it.

Performance is measured with `tests/benchmark.py` against a running server and compared between commits; see [docs/benchmarking.md](docs/benchmarking.md) and the [optimization ledger](docs/optimization-ledger.md).

## Claude Code by hand

Start the server with `OUTSHINE_DEFAULT_TEMPERATURE=0 ./tools/outshine-code serve`, which makes results repeatable, then run

```sh
OUTSHINE_EFFORT=medium python3 tests/claude_code.py
```

It needs Claude Code, `bwrap`, `socat` and Git on Linux. Claude Code runs in an isolated home and project, with a socket to the server. The test checks streamed tool calls, a real edit, independent unit tests, session resume and ToolSearch. Its options:

- `--claude PATH` and `--port PORT`, if Claude Code or the server is elsewhere
- `--image` also reads a PNG, which `python3 tests/prepare_media.py` makes
- `--fff` also finds and calls `mcp__fff__grep`, with `fff-mcp` installed
- `--long` adds a session that edits a file using about 145,000 tokens of code from commit `9928cc9`, and answers a follow-up after resuming
- `--native` does the same with at least a million tokens in every turn. Set `OUTSHINE_CONTEXT=1048576` for the server and the test, and allow ten minutes for the first prefill

[Coding benchmarks](docs/benchmarking.md#claude-code-on-two-hard12-tasks) has two larger tasks in isolated containers.
