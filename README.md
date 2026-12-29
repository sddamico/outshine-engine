# Outshine Engine

Outshine is an inference engine in Blood and CUDA for one model on one card: Muse Glimmer 1.5 30B on the RTX 5090. It serves coding agents over the Messages API (Claude Code), the Responses API (Codex), the Gemini API (Antigravity's CLI) and the Chat Completions API (most other tools), with text, images, video and tool calls.

On 160 turns recorded from Claude Code sessions it generates 580 tokens a second. On the same card:

| | Loopy | Infernix | mengine | Outshine |
| --- | ---: | ---: | ---: | ---: |
| Coding turns, greedy | 352 tok/s | 409 tok/s | 260 tok/s | **580 tok/s** |
| 20 code edits | 528 tok/s | **599 tok/s** | 286 tok/s | 586 tok/s |
| New prompt of 32K tokens | 6.72 s | 2.30 s | 2.75 s | **2.05 s** |
| Turn of 390 tokens after 32K | 126 ms | 65 ms | 99 ms | **37 ms** |

These are from December 22 and 23, 2026. [Results](docs/results.md) has the rest and what differed between the engines. [docs/comparison](docs/comparison/README.md) has the scripts and raw data to repeat them. Outshine learned a lot from these projects: see the [credits](#credits).

## What it needs

- An RTX 5090 with 32 GB. The kernels are written for its architecture (SM120), and no other card has been tried
- Linux, and an NVIDIA driver for CUDA 13.5. Measurements ran on driver 620.85.02
- CUDA 13.5 at `/opt/cuda` or `/usr/local/cuda`, or elsewhere with `CUDA_HOME` set
- [Blood](https://github.com/anomalyco/blood) 0.0.26, which `mise install` gets, and Clang 16 or later. The language still changes from version to version, so use this one
- FFmpeg and ffprobe, only for videos, and poppler (`poppler-utils` on Debian and Ubuntu), only for PDFs
- 19 GB of disk for the two checkpoints, and 24 GiB of free GPU memory, or 25 GiB for large images. Stop other model servers first

## Start

```sh
python3 tools/download.py models/Muse-Glimmer-1.5-30B-NVFP4
python3 tools/download.py --assistant models/Muse-Glimmer-1.5-30B-NVFP4-assistant
tools/build.sh
./target/outshine-engine self-test
./tools/outshine-code serve
```

The last command keeps running and serves one conversation of up to 262,144 tokens on `127.0.0.1:8001`. In another terminal, go to the project you want to work on and start Claude Code against it:

```sh
/path/to/outshine-engine/tools/outshine-code claude
```

Or ask it something directly:

```sh
curl http://127.0.0.1:8001/v1/messages -H 'content-type: application/json' -d '{"model":"muse-glimmer-1.5-30b","max_tokens":256,"messages":[{"role":"user","content":"What is 19 + 23?"}]}'
```

[Serving](docs/serving.md) covers Codex and Antigravity, several conversations at once, the prompt cache, a context of a million tokens, all settings and what each API supports.

## Know before you use it

- The server listens on `127.0.0.1` unless `OUTSHINE_HOST` says otherwise, and serves every program that reaches it unless `OUTSHINE_API_KEY` sets a key
- The model's weights run as published, without further quantization. Only the drafter runs on 3-bit and 4-bit copies of its own, and the model checks what it drafts. The keys and values of the context are kept in 8 bits, and prompts round differently from single tokens. [Results](docs/results.md) has the effect on the likelihood of text; no benchmark has compared the quality of the engines' answers
- The same request can give a different text beside other conversations than alone, because the size of a pass changes how it rounds
- Images, videos and documents have to come with the request, as the server fetches nothing

## How it works

- [Design](docs/design.md): how the weights and the cache lie in memory, prefill, speculative decoding
- [Glossary](GLOSSARY.md): the terms used here
- [Optimization ledger](docs/optimization-ledger.md): every optimization that was tried, with what it gained or why it was dropped
- [Benchmarking](docs/benchmarking.md): how a change is measured
- [Contributing](CONTRIBUTING.md): the checks, and how to run them

## Credits

Outshine is fast in good part because others published how they made this model, and models like it, fast.

- [Infernix](https://github.com/Wallawalla47/Infernix), by Ian Ranson, is the largest influence. Five kernel files adapt its code: attention inputs as two NVFP4 terms, tiled copies in the background, and low-bit copies of matrices. It also showed what draft trees, noise shared between drafter and sampler, copied drafts, 8-bit keys and values, and a prompt cache that outlives a restart are worth on this model
- [NInfer](https://github.com/Neroued/ninfer), by Neroued, is what Infernix grew from, and where its tiled copies began
- [Loopy](https://github.com/itsthecsguy/loopy) had the idea of ranking tokens by a 1-bit copy of the vocabulary head, and showed what wider draft trees gain. Its benchmark suite is one of those used here
- [Basalt](https://github.com/jesdga95/basalt) introduced the head in two stages that Infernix, and through it Outshine, builds on
- [nvblink](https://github.com/jbellis/nvblink), by Jonathan Ellis, showed that the last layer has work to skip while a prompt is read
- [Strata](https://github.com/Niko1221/Strata) is where the test for reasoning that repeats itself comes from
- [vLLM](https://github.com/vllm-project/vllm) and [llama.cpp](https://github.com/ggml-org/llama.cpp) were the references for how the DFlash2 drafter works
- [Transformers](https://github.com/huggingface/transformers) was the reference for the model, and Outshine ports how it scales images and picks video frames
- [mengine](https://github.com/satellitedown/mengine) took part in the comparison
- Meta trained Muse Glimmer 1.5 and its drafter, and published both in the format that makes this possible

[NOTICE](NOTICE) lists the adapted files and their licenses. If your work is missing here, please open an issue.

## License

[Apache 2.0](LICENSE). The checkpoints are downloaded from Meta and have their own license.
