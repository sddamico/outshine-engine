# Results

Validated on December 19–30, 2026 with an RTX 5090 (32 GB), driver 620.85.02, CUDA 13.5, and Blood 0.0.23. Sections that name a commit up to `075adfe` measured the engine when it was written in Rust, with the same kernels. The checkpoint revision is pinned in [design](design.md#references). Tests use real checkpoint weights and GPU execution.

## Eight conversations at a time

Measured on December 30, 2026 with eight conversations of 115K tokens each, 1,048,576 tokens of shared
context and a host cache of 32 GiB. "Before" is `fca545f`. All eight clients send at once, and
the next step begins when the last one has its reply, so the server has no pause to back up in.

| Step | 4 slots, before | 8 slots, before | 8 slots |
| --- | ---: | ---: | ---: |
| Next turns, up to 300 tokens each | 5.34 s | 2.79 s | **2.63 s** |
| Turns that add 3,000 tokens | 7.33 s | 3.12 s | **3.08 s** |
| The same with those 3,000 tokens replaced | 7.10 s | 71.6 s | **0.96 s** |
| GPU memory left | 2,717 MiB | 2,405 MiB | 2,405 MiB |
| Least left while the largest image is read | 791 MiB | 771 MiB | 767 MiB |

- With eight slots a sliding layer keeps 4,096 tokens, enough to go back by 2,048. An edit of anything
  longer had all 921,816 tokens read again
- Now a request leaves a copy of where it started in host memory. An agent that sends
  its next request at once waits up to 2 ms longer for it, of 27 to 243 ms
- The first copy of a conversation takes all of it. Without a pause since its prompt was read, the
  first of these turns took 3.87 instead of 2.55 s for all eight

Later that day, one verify pass began to carry eight conversations instead of four. Recorded coding
turns at temperature 1, on a server with eight slots, two runs of 25 seconds for each number:

| Conversations at a time | Four in a pass | Eight in a pass |
| --- | ---: | ---: |
| 4 | 1,456 tok/s | 1,466 tok/s |
| 5 | 1,163 tok/s | **1,587 tok/s** |
| 6 | 1,272 tok/s | **1,722 tok/s** |
| 8 | 1,406 tok/s | **1,849 tok/s** |

Then the drafter did the same: it fills in the drafts of four conversations in one pass instead of
two. Measured the same way:

| Conversations at a time | Two in a draft pass | Four in a draft pass |
| --- | ---: | ---: |
| 3 | 1,325 tok/s | **1,408 tok/s** |
| 4 | 1,479 tok/s | **1,543 tok/s** |
| 6 | 1,704 tok/s | **1,788 tok/s** |
| 8 | 1,842 tok/s | **1,987 tok/s** |

## Context lengths and requests at `734e362`

[llm-inference-bench](https://github.com/local-inference-lab/llm-inference-bench) 0.7.7 on December 30,
2026, against the server set up for daily use: eight slots, high effort and temperature 1. All requests
of a cell send the same prompt, which is in the cache, and generate for 30 seconds. Tokens a second of
all requests together:

| Context | 1 request | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Empty | 251 | 459 | 699 | 1,066 |
| 4K | 257 | 457 | 761 | 1,118 |
| 16K | 265 | 567 | 745 | 1,083 |
| 32K | 236 | 472 | 703 | 1,024 |
| 64K | 253 | 469 | 720 | – |
| 128K | 244 | 452 | 647 | – |
| 256K | 235 | 390 | 617 | – |

The rows from 64K on are [a second run](https://www.localmaxxing.com/en/inference-benchmarks/cmyb38wtj00j1qv01b5jklf3s)
with replies of up to 4,096 tokens. With 128K tokens or more, eight requests and their
replies exceed the 1,048,576 tokens that all conversations share, so it has no more than four.

The first token comes after 27 to 38 ms on average with one request, and after 113 to 149 ms with eight.
A new prompt is read at 19,049 tok/s with 4K tokens, 18,684 with 8K, 18,399 with 16K, 17,436
with 32K, 16,032 with 64K and 13,630 with 128K. The tool reported no speed for 256K.

The rows up to 32K are [on LocalMaxxing](https://www.localmaxxing.com/en/inference-benchmarks/cmyb0bm530171pj01c0cvmfuv),
next to the [run of GENESIS](https://www.localmaxxing.com/en/inference-benchmarks/cmy6phwi70027m601emc9x0dq)
0.30.0-gold with the same version and settings of the tool. That was on another machine with an RTX 5090,
and its effort and temperature are not published. Its numbers:

| Context | 1 request | 2 | 4 | 8 |
| --- | ---: | ---: | ---: | ---: |
| Empty | 284 | 371 | 637 | 1,185 |
| 4K | 223 | 387 | 643 | 299, or about 1,127 |
| 16K | 207 | 384 | 563 | stopped, as the text repeated |
| 32K | 442, or about 247 | 339 | 454 | 438, or about 759 |

GENESIS reads new prompts at 16,860, 16,333, 15,318 and 13,739 tok/s.

- The second number of three cells is the published speed of each request times their count, which is
  within 5% of the total in all other cells. In these three a reply ended within the 30 seconds. If a server
  doesn't send `continuous_usage_stats`, the tool then takes the length of that reply for all that
  was generated. That this happened here is a guess from the numbers
- Each cell ran once and each engine wrote its own text, so differences of 5 to 10% can be chance
- The speed of each request in the raw data averages over replies of any length. A short second one
  makes it 764 tok/s with one request at 32K

## Answers at `734e362`

Scores of the answers on December 30 and 31, 2026, from [lmx](https://www.localmaxxing.com/benchmarks) 0.1.80,
which also ranks them among those that others submitted for any model. Places are those of the day of
submission:

| Benchmark | Solved | Place |
| --- | ---: | ---: |
| MBPP+ | 323 of 378 | 1st of 44 |
| HumanEval+ | 154 of 164 | 5th of 58, with another |
| CRUD-Bench | 37 of 40 | 5th of 16, with another |
| Terminal-Bench 2.1 | 73 of 89 | 1st of 31 |

- MBPP+ and HumanEval+ ran once with each of four settings, and the best of them was submitted: extra high
  effort at temperature 1. High and extra high effort at temperature 0 and 1 solved 473 to 477 of all 542, so
  the choice hardly matters. An answer has up to 32,768 tokens, and each problem one attempt
- CRUD-Bench ran with high effort at temperature 0, and with extra high at 1. Both solved the same 37
- Terminal-Bench ran with high effort at temperature 0 and lmx's own agent, first with its default of 50 turns,
  which solved 66, then with 100. Of the nine tasks that only the second run solved, three took more than 50
  turns. The rest, and two that only the first solved, show how much two runs differ
- In both runs of Terminal-Bench, `qemu-alpine-ssh` and `qemu-startup` count as failures without a test,
  because Debian's mirror no longer had the `curl` that the verifier installs. So does `build-pmars` in the
  second: the model called a tool that the request did not declare, and the server answered with an error.
  Since then the reply guard rules that out
- These scores are the model's more than the engine's. They show that the engine does not spoil its answers

## Against Basalt at `fca545f`

Both servers had the RTX 5090 to themselves on December 30, 2026, with Meta's NVFP4 weights, DFlash2
and keys and values in INT8. The turns are 160 from recorded Claude Code sessions, with up to 300
tokens each. [comparison](comparison/README.md) has the settings, scripts and raw data.

| Measurement | Basalt | Outshine |
| --- | ---: | ---: |
| 160 coding turns, greedy | 374 tok/s | **591 tok/s** |
| of them, 81 with a context of 3K to 32K tokens | 450 tok/s | **686 tok/s** |
| of them, 79 with 32K to 76K | 332 tok/s | **536 tok/s** |
| 160 coding turns, temperature 1 | 368 tok/s | **557 tok/s** |
| New prompt of 4K tokens | 292 ms | **230 ms** |
| New prompt of 32K | 2.35 s | **1.92 s** |
| New prompt of 100K | 10.2 s | **7.01 s** |
| Turn of 390 tokens after 4K | 50 ms | **32 ms** |
| Turn of 390 tokens after 32K | 92 ms | **36 ms** |
| Turn of 390 tokens after 100K | 128 ms | **46 ms** |
| Four conversations at a time, at `424c46d` | 792 tok/s | **1,267 tok/s** |
| Eight, at `424c46d` | 1,058 tok/s | **1,151 tok/s** |

Turn by turn, Outshine is 2.08 times as fast greedily (95% 1.94–2.24) and 1.73 times at temperature 1
(1.62–1.84).

- Each engine wrote its own replies, so their texts and lengths differ
- Basalt drafts long copies only when it serves one conversation at a time, as it did for all but
  the last two rows. For these, both servers had eight slots, and four conversations ran on them as well

## Against llama.cpp at `d02b4c6`

Both servers had the RTX 5090 to themselves on December 28, 2026, with NVFP4 weights and
DFlash2. The turns are 160 from recorded Claude Code sessions, answered greedily with up to 300
tokens. [comparison](comparison/README.md) has the settings, scripts and raw data.

| Measurement | llama.cpp | Outshine |
| --- | ---: | ---: |
| 160 coding turns | 229 tok/s | **565 tok/s** |
| of them, 81 with a context of 3K to 32K tokens | 272 tok/s | **656 tok/s** |
| of them, 79 with 32K to 76K | 205 tok/s | **510 tok/s** |
| New prompt of 4K tokens | 697 ms | **232 ms** |
| New prompt of 32K | 5.07 s | **1.94 s** |
| Turn of 390 tokens after 4K | 212 ms | **32.0 ms** |
| Turn of 390 tokens after 32K | 293 ms | **36.2 ms** |

Turn by turn, Outshine is 3.07 times as fast (95% 2.90–3.27). An earlier run of only the 79 long
turns gave 199 and 512 tok/s, 5.11 and 1.93 s for the new prompt, and 287 and 36.0 ms for the turn
after it.

- llama.cpp kept the keys and values of the global layers in Q4_1 and those of the sliding ones in
  FP16. Outshine keeps its history in INT8
- Each engine wrote its own replies, so their texts and lengths differ
- The build of Outshine from December 23 in the comparison with Loopy, Infernix and mengine made
  580 tok/s. Turn by turn this one is 1.01 times as fast (95% 0.97–1.04)

## Replies with a JSON schema

Four prompts (a list of 12 people, a code review, a table of 60 rows, a date with a pattern), three times each at low effort, on December 28, 2026. "Without" has the schema in the prompt only.

| Temperature | With a schema | Without |
|---|---|---|
| 0 | 792 tok/s | 828 tok/s |
| 1 | 761 tok/s | 740 tok/s |

The replies differ in length and wording, so a few percent either way mean nothing. All 24 replies with a schema were valid JSON.

- Reading a small schema takes 6 µs, and the guard 0.07 ms for each request. A schema with 5,000 fields takes 35 ms
- A question about one token takes 40 to 70 ns. Trying the whole vocabulary takes 0.3 ms at the start of an object, 1.2 ms after an item of a list, and 38 ms inside a text, where the likeliest tokens nearly always decide
- At temperature 0 no token needed the whole vocabulary. At temperature 1 it was 0 to 4% of a reply's tokens

## The engine in Blood against the one in Rust at `075adfe`

Measured on 2026-12-27 with the settings of a server for four conversations that share
1,048,576 tokens, after [rows 228 to 237](optimization-ledger.md) of the ledger. The kernels are the
same.

| | Rust | Blood |
| --- | ---: | ---: |
| Generation after 2,048 tokens (tokens/s, two runs) | 413.1, 410.8 | 412.0, 413.3 |
| Generation after 30,000 tokens (tokens/s, two runs) | 340.3, 340.4 | 340.3, 339.8 |
| Reading a new prompt of 30,000 tokens (tokens/s, two runs) | 17,689, 17,415 | 17,491, 17,311 |
| Next turn after 120,000 tokens, time to read what is new (tokens/s, two runs) | 1,863, 1,863 | 2,111, 2,106 |
| Next turn after 246,000 tokens until its first token (ms, two runs) | 19.4, 19.0 | 15.7, 15.8 |
| 16 more tokens after 4,096 and 32,768 (ms) | 12.2, 12.4 | 11.2, 11.4 |
| 1,024 more tokens after 4,096 and 32,768 (ms) | 59.4, 70.2 | 59.0, 70.1 |
| Start without a cache file, model in memory (s, two runs) | 9.2, 9.3 | 2.9, 2.7 |
| GPU memory (MiB) | 29,412 | 29,412 |

Host time for the next turn of a conversation of 1.17 million tokens, in ms:

| Step | Rust | Blood |
| --- | ---: | ---: |
| Read and prepare a request of the Messages API | 9.4 | 4.5 |
| Read and prepare one of the Responses API | 12.6 | 5.1 |
| Read and prepare one of the Gemini API | 12.1 | 6.0 |
| Render the template | 6.7 | 2.1 |
| Find the known tokens and encode what is new | 2.7 | 0.6 |
| Tokenize all of it, only for a new conversation | 126 | 9.4 |
| Index it for copies, only for a new conversation | 35 | 6.7 |

These are medians of five runs in turns. A [follow-up](../GLOSSARY.md) skips most of the first four
steps: what it adds is read and rendered in 0.5 ms.

- **Outputs**: the embeddings of a test image and a test video are the same bit for bit, and the
  mean loss over 512 tokens is the same to 16 digits
- **Tokenizer**: the same ids as the crate `tokenizers` for 135.7 MB of text
- **Template**: 2,600 of 2,600 random conversations render as with the crate `minijinja`
- **Replies**: 6,246 random replies parsed to the same events
- **Random clients**: seven on one server for 45 minutes with 824 questions, 82 damaged requests, 62
  hang-ups and 2 restarts. All 682 answers that could be checked were right, no reply held the code
  word of another client, and at least 603 MiB of GPU memory stayed free
- **Images**: 122 decoded to the same pixels. Truncated JPEGs and some other damaged files that the
  Rust engine showed the model are refused now, and so are images of more than 67 megapixels
- **Requests**: a key given twice in the input of a tool or a part of the Gemini API is refused.
  The last one counted before
- **Connections**: at most 190 at a time, where the Rust engine had no limit, and a client that
  sends nothing for ten minutes loses its place. A stop during a video ends `ffmpeg` at once
- **Errors**: a reply that fails names the cause, not only the step that failed
- **Cache file**: neither engine reads the file of the other, so each conversation is read once more
  after the change

## A night of random clients and fuzzing at `e3765cd`

Run on 2026-12-26 with the settings of a server for four conversations that share
1,048,576 tokens.

| Run | Amount | Found |
| --- | --- | --- |
| Seven random clients on one server, 135 minutes | 3,301 requests, 288 damaged requests, 212 hang-ups, 7 restarts | Nothing |
| Random sessions of six clients on the engine | 21 batches of 40 passed, 2 failed | A wrong rule in the test |
| Fuzzing request bodies, 4.8 hours | 170 million inputs | Nothing |
| Fuzzing checkpoint headers, 4.8 hours | 1.9 billion inputs | Nothing |
| Fuzzing replies, until the first finding after 4 hours | | A changed digit |
| Fuzzing images, until the first finding after 1.2 hours | | A slow image |

- **Random clients** asked for code words hidden in their own documents, up to 737K tokens
  into a conversation. No reply held the code word of another client, no request failed
  without a reason, and at least 643 MiB of GPU memory stayed free. 2,667 answers were right
  and 26 wrong. 18 of those asked for a document that the client itself had dropped, one for
  two documents of one name, and in two the model used up its tokens without an answer, which
  it also does without other clients. The other five were not saved
- **The wrong rule** expected a stored conversation of exactly 1,024 tokens to be restored,
  which saves one token too few
- **The changed digit** was the last of a number in the arguments of a tool: about one in ten
  numbers with 16 or 17 significant digits reached the client changed. Numbers of up to 12
  decimals did not
- **The slow image** is a JPEG of 906 bytes that says it has 65,495 by 2,018 pixels. It takes
  3.4 s on one CPU thread in a release build, as other images of that size, and passed the
  fuzzer's limit of 60 s only on the busy machine

## Native context at `e3765cd`

One RTX 5090, 1,048,576 tokens shared by four conversations, measured on 2026-12-25.

### One conversation

`outshine-engine` reads source code, then a turn of 400 or 1,024 more tokens. Measured
at `370d635`, whose kernels give the same bits for one conversation.

| Tokens | Cold read (s) | Next turn, 400 tokens (ms) | Next turn, 1,024 tokens (ms) |
| ---: | ---: | ---: | ---: |
| 131K | 9.5 | 47 | 108 |
| 262K | 24.9 | 66 | 159 |
| 524K | 74.7 | 105 | 264 |
| 786K | 151 | 149 | 380 |
| 1,040K | 250 | 191 | 492 |

Around the passes, a turn at 975K tokens now takes 33 instead of 565 ms from the request
to its first pass, and 0.39 instead of 0.90 s in all. A 6K prompt that arrives during a
cold read of 974K tokens starts its reply after 1.0 instead of 21.5 s.

### Four conversations

One run over the Messages API with a main conversation of 871K tokens.

| Request | Time until its reply is complete (s) |
| --- | ---: |
| Cold read of 871K tokens | 193.9 |
| 26K prompt during that read | 3.1 |
| Next turns of the long conversation | 0.37–0.40 |
| Four requests at once, two of them forks of the long one | 0.6, 1.1, 3.9, 4.6 |
| Image of 12 megapixels beside a turn | 5.0 |
| Cold read of 144K tokens, which takes the room of the forks | 11.1 |
| Long conversation after that | 0.40 |

At least 649 MiB of GPU memory stayed free, during the image, and 2.7 GiB at rest. A
browser that took 1.2 GiB in another run left 51 MiB.

### What the model still finds

96 questions, each for the value of one constant in the source code that fills the
context, answered without reasoning. The history of global attention is kept in 8 bits.
The other build is `7ae17a9`, which kept it in 16 and has no result at 1M.

| Tokens | Right, 8 bits | Right, 16 bits | Score of the right value, 8 minus 16 bits | Score of 8K tokens of code, 8 minus 16 bits |
| ---: | ---: | ---: | ---: | ---: |
| 131K | 92 | 91 | +0.003 ± 0.032 | +0.017 ± 0.015 |
| 262K | 82 | 82 | +0.042 ± 0.044 | −0.004 ± 0.006 |
| 524K | 71 | 68 | −0.071 ± 0.068 | −0.003 ± 0.002 |
| 1,044K | 69 | | | |

Scores are mean negative log-likelihoods, so lower is better, with standard errors. The
8 bits cost nothing that these questions show. The model finds less in a longer context
with either, wherever in the text the constant is.

## Coding tasks against Infernix at `4fe9811`

Claude Code on the 113 tasks of DeepSWE 1.1, two attempts per engine, run on 2026-12-26 and
27 as [written down before](benchmarking.md#outshine-against-a-reference-engine). The
reference is Infernix `7cfd7cfae` with 16-bit keys and values and exact activations.

| | Outshine | Reference |
| --- | ---: | ---: |
| Score, the mean over the tasks | 71.7% | 67.7% |
| Attempts solved | 162 of 225 | 153 of 225 |
| Tasks solved in both attempts, one, none | 67, 28, 18 | 63, 27, 23 |
| Two attempts at a task end differently | 25% | 24% |
| Median attempt (s) | 222 | 334 |
| Mean attempt (s) | 296 | 400 |
| Median output tokens | 40,327 | 38,809 |
| Requests repeated after a malformed tool call | 3 | 0 |

Outshine scores **4.0 points more, with a 95% interval of −1.8 to +9.7**. It is better at 21
tasks, worse at 11 and the same at 81. So the run finds no loss from Outshine's 8-bit history
and 4-bit activations, and does not show that Outshine is better either. An attempt takes 26%
less time (22 to 30%), including the client's own commands.

- **Malformed tool calls** favor Outshine, because its client asks again. With the three
  attempts that did so as unsolved, the difference is +2.7 points (−3.5 to +8.8)
- **No grade**: the tests of `pwntools-tube-multiplexing` ran into the task's limit of 30
  minutes for one patch of each engine, in every try. The other attempt of each engine at
  this task failed, so counting these two as unsolved changes nothing
- **An early look**: the difference was read once before the end, after 385 of the 452
  attempts, at +2.7 points. Nothing was changed after it
- First requests had the same number of tokens on both engines at all 113 tasks

## Against Loopy, Infernix and mengine at `1185016`

Every server had the RTX 5090 to itself. Infernix and mengine ran on December 22,
this engine and Loopy's 120 prompts on December 23. Coding turns are those of the
next section. The 120 prompts are Loopy's, answered greedily with up to 1,024
tokens; the edits and summaries among them ran again with up to 4,096.
[comparison](comparison/README.md) has the settings, scripts and raw data.

| Measurement | Loopy | Infernix | mengine | Outshine |
| --- | ---: | ---: | ---: | ---: |
| Coding turns, greedy | 351.7 tok/s | 409.4 tok/s | 259.7 tok/s | **579.8 tok/s** |
| Coding turns, sampled | | 379.2 tok/s | 217.5 tok/s | **542.1 tok/s** |
| 120 prompts | 433.3 tok/s | 405.2 tok/s | 239.1 tok/s | **465.0 tok/s** |
| of them, 80 chats | 378.7 tok/s | 332.3 tok/s | 203.7 tok/s | **387.1 tok/s** |
| 20 code edits | 528.4 tok/s | **598.8 tok/s** | 285.5 tok/s | 586.2 tok/s |
| 20 summaries | 684.1 tok/s | 861.4 tok/s | 469.4 tok/s | **1021.2 tok/s** |
| 20 code edits, 4,096 tokens | | 449.0 tok/s | | **496.3 tok/s** |
| 20 summaries, 4,096 tokens | | 711.3 tok/s | | **867.5 tok/s** |
| New prompt of 4K tokens | 725 ms | 254 ms | 424 ms | **240 ms** |
| New prompt of 32K | 6.72 s | 2.30 s | 2.75 s | **2.05 s** |
| New prompt of 131K | | 13.36 s | 17.31 s | **10.67 s** |
| Turn of 390 tokens after 4K | 82.4 ms | 50.9 ms | 174 ms | **32.7 ms** |
| Turn of 390 tokens after 32K | 126 ms | 64.5 ms | 98.6 ms | **36.7 ms** |
| Turn of 390 tokens after 131K | | 114.2 ms | 189 ms | **52.4 ms** |

Turn by turn, greedy replies are 2.05 times as fast as Loopy's (95% 1.92–2.19),
1.47 times Infernix's (1.41–1.53) and 2.51 times mengine's (2.38–2.64); sampled
ones 1.43 times Infernix's (1.35–1.54) and 2.54 times mengine's (2.35–2.74).

- The lead over Loopy on chats is 2%. Both engines answered the 120 prompts
  twice, by turns, and repeated their rates to within 0.1%
- Loopy falls behind on replies that copy from the conversation, such as tool
  calls and edits, and after long prompts. Its preset is tuned for a context of
  8,192 tokens; the coding turns need 77,824
- Loopy's coding turns and prompt times are the second of two runs on December
  22. Its runs and those of this engine had a higher CPU priority than other
  programs
- Loopy ran Meta's INT4 GGUF, the others Meta's NVFP4 checkpoint. It decodes
  Glimmer only greedily, and the largest context tried was 77,824
- Without a thinking budget, Infernix ends the reasoning of a reply of 1,024
  tokens after 768, so it writes more of the easily copied answers. The runs of
  4,096 tokens mostly avoid that

At the default 262,144 tokens a conversation of 254,158 tokens was read in 27.2 s
and came back from the host in 0.19 s. The largest image was answered correctly
next to it, with 1,616 MiB of VRAM free at the lowest point.

All 28 GPU tests, 52 unit tests, the kernel tests, Clippy and formatting
passed, and Claude Code read, edited and resumed a 145K-token session. Against
`3e56a05`, the mean negative log-likelihood of 4,096 tokens of code changed by
−0.0059 ± 0.0034 in passes of 16 rows and −0.0000 ± 0.0032 in passes of 32. The
target's tokens are now ranked by a low-bit copy of the head, whose error is
bounded by measurement and not by proof; see [DFlash2](design.md#speculative-decoding). No
coding benchmark has compared the quality of the engines' answers.

## Several conversations at once

Four recorded turns of different sessions, with prompts of 71K, 11K, 51K and 24K tokens,
answered over and over at temperature 1 for 40 s for each number of them. The server ran as the
coding profile does, with `OUTSHINE_CONVERSATIONS=4` and a shared context of 786,432 tokens.
`50b019f` answers one request after the other.

| At a time | `50b019f` | Now | Each |
| ---: | ---: | ---: | ---: |
| 1 | 604 tok/s | 576 tok/s | 576 tok/s |
| 2 | 416 tok/s | 1,011 tok/s | 505 tok/s |
| 3 | 506 tok/s | 1,370 tok/s | 457 tok/s |
| 4 | 460 tok/s | 1,443 tok/s | 361 tok/s |

- Replies differ in text, which moves the rates by several percent. In equal rounds one conversation
  is at most 0.4% slower than before
- A new prompt of 50K tokens beside three replies has its first token after 3.90 s, against 3.16 s
  alone. The replies go on at 1,111 tok/s together
- 4.5 GiB of VRAM stay free while text is served, and 1,072 MiB at the lowest point with the largest
  image and a video of 600 frames beside three replies. Encoding that video took most of a minute, in
  which the replies stood still
- Tokens in passes of 128 rows are as likely as in passes of 32: the mean negative log-likelihood of
  4,096 tokens of code differs by +0.0015 ± 0.0051

[parallel.py](comparison/parallel.py) measures this.

## Against Infernix at `4bbdd06`

Infernix `7cfd7cfae` ran with DFlash2, copy drafting and int8 KV, except for
the rates without a drafter. Each server had the GPU to itself, on the same
day. Coding turns are 160 turns recorded from Claude Code sessions, each
answered once greedily and three times sampled, up to 300 tokens. Their ratio
weighs every turn the same.

| Measurement | Infernix | This engine | Ratio |
| --- | ---: | ---: | ---: |
| Coding turns, greedy | 409.4 tok/s | 532.1 tok/s | 1.36 (95% 1.30–1.43) |
| Coding turns, sampled | 379.2 tok/s | 498.7 tok/s | 1.34 (95% 1.25–1.43) |
| Without a drafter after 4K tokens | 91.5 tok/s | 104.2 tok/s | 1.14 |
| Without a drafter after 32K | 86.6 tok/s | 103.2 tok/s | 1.19 |
| Without a drafter after 131K | 77.2 tok/s | 97.9 tok/s | 1.27 |
| New prompt of 4K tokens | 254 ms | 241 ms | 1.05 |
| New prompt of 32K | 2.30 s | 2.04 s | 1.13 |
| New prompt of 131K | 13.36 s | 10.64 s | 1.26 |
| Turn of 390 tokens after 4K | 50.9 ms | 31.5 ms | 1.62 |
| Turn of 390 tokens after 32K | 64.5 ms | 36.2 ms | 1.78 |
| Turn of 390 tokens after 131K | 114.2 ms | 52.6 ms | 2.17 |

The rates without a drafter are from `5c88e42`; later commits do not touch
that path. All 27 GPU tests, 50 unit tests, the kernel tests, Clippy and
formatting passed on `4bbdd06`, and Claude Code read, edited and resumed a
145K-token session on it. The scores of 4,096 tokens of code equal those
of the build before copy drafting.

After a restart with `OUTSHINE_CACHE_FILE`, the next turn of a 131K-token
conversation took 141 ms, where reading it again takes 10.5 s.

On `5c88e42`, at the default 262,144 tokens:

- A conversation of 254,158 tokens was read in 26.8 s and came back from the
  host in 0.19 s. The largest image was answered correctly next to it, with
  2,252 MiB of VRAM free at the lowest point
- Of the two hard coding tasks, `sqlfmt` was solved in 143 s (231–259 s in four
  earlier runs, three of them solved) and `termenv` passed 30 of its 35 new
  tests in 93 s (23–30 in 134–222 s, never solved). One run each
- A context of 1,048,576 read 1,048,065 tokens in 340 s and answered a
  follow-up in 0.56 s, both correctly, with 1,148 MiB free

## Claude Code via Messages at `483dfe5`

Claude Code 2.1.354 ran with an isolated home and project. On the 196,608
token server at temperature zero and medium effort it read and fixed
`square`, ran the unit test, and reported success in 2.998 s. A separate
test run passed with the original test file. Resume recalled the original
return statement in 472 ms. ToolSearch found TaskStop. A separate session
used ToolSearch and the installed FFF MCP server to find `72223` in
`config.rs`. Read identified a red rectangle and blue circle in a PNG.
The edit and resume also worked through an isolated copy of the local
Claude router with cloud access disabled.

| Local measurement | Before | After |
| --- | ---: | ---: |
| Streaming 1,024 code tokens | 56.20 ms | 0.99 ms |
| Streaming 4,096 code tokens | 811.83 ms | 3.28 ms |
| Streaming 8,192 code tokens | 3,092.83 ms | 7.59 ms |
| Tokenize a follow-up at 12,309 tokens | 10.55 ms | 0.07 ms |
| Tokenize a follow-up at 145,165 tokens | 148.73 ms | 0.21 ms |
| CLI edit starting at 145,219 tokens | 56.921 s | 56.744 s |
| CLI resume at 145,633 tokens | 770 ms | 642 ms |

The first three rows time CPU event generation before and after `5dbc69b`,
excluding inference and HTTP. Six output and event traces matched, including
two-stop runs. Tokenization medians over nine runs compare full encoding
with `f163937` on captured client follow-ups, excluding template rendering.
The last two rows are single end-to-end measurements on the same source
snapshot before and after prompt caching. The client edited two constants
correctly and retrieved `1073741824` without tools on resume.

Replaying 34 fixed tool requests from the two Hard12 tasks took 21.06 s
over HTTP. The server reused 504,832 of 568,177 input tokens and generated
2,168 tokens. Across the seven short workloads all 5,373 reference IDs
and 18 sets of draft counters matched. All 29 regular and nine GPU Rust
tests, 11 Python tests, CUDA and vision comparisons and the HTTP suites
with and without the assistant passed.

## Greedy pipeline, weight prefetch and DFlash2 head at `065ea2d`

With the display off the 5090, I ran two passes in opposite order, with
three measured requests per workload per pass. The table reports all six
samples as a median. Improvement compares throughput or elapsed time with
`c13194a`. Both ordinary rates remain just below the 10% goal. Both DFlash2
rates and all three completion times clear it.

| Workload | Baseline (`c13194a`) | Previous (`c310ec9`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 108.29 tok/s | 111.51 tok/s | 9.27% |
| Ordinary 536 | 101.20 tok/s | 108.10 tok/s | 110.52 tok/s | 9.21% |
| DFlash2 152 | 526.78 tok/s | 610.52 tok/s | 631.76 tok/s | 19.93% |
| DFlash2 536 | 260.37 tok/s | 298.89 tok/s | 306.20 tok/s | 17.60% |
| Count 152 | 597.16 ms | 528.58 ms | 516.93 ms | 13.44% |
| Count 536 | 656.56 ms | 587.00 ms | 572.36 ms | 12.83% |
| CSV to JSON 619 | 605.56 ms | 533.49 ms | 521.88 ms | 13.82% |

Separate paired tests isolated the changes. Feeding device IDs into the
next embedding raised ordinary rates from 110.97 to 111.26 and 109.67 to
109.93 tok/s. Alternating gate and up hints raised them from 111.20 to
111.47 and 109.84 to 110.44 in one process. All 9,472 IDs matched there.
Caching lane-ordered verification weights cut the 16-row head with argmax
from 1.134 to 0.854 ms and raised DFlash2 rates from 616.74 to 631.08 and
300.20 to 304.59 tok/s. See [experiments 121–128](optimization-ledger.md).

A separate replay matched all 5,373 reference IDs over 25 requests, including
draft, verification and acceptance counts. All six layer paths agreed on
72,704 BF16 values per length. All 17 regular and nine GPU Rust tests, 11
benchmark tests, Clippy, formatting, CUDA comparisons, and HTTP smoke and
greedy suites with and without DFlash2 passed.

## Lossless down projection at `c310ec9`

Eight server starts in ABBA BAAB order compared `cfdc31a` with
`c310ec9` on the same display configuration. Across twelve requests per
build and length, ordinary decode rose from 109.34 to 109.68 tok/s at
152 and from 107.92 to 108.33 at 536. The down cache reads 53,993,472
fewer bytes per token. The same packer checks every word on load.
The layer benchmark matched 72,704 BF16 values per length for all five
paths. Adding compressed down weights to compressed gate and up took
164.75 → 164.09 and 167.47 → 166.48 µs over seven rounds of 128 layers.

The separate seven-workload replay below ran with the 5090 display off.
There were six measured requests per workload across two passes in opposite
order. CPU contention varied between passes. At 152, ordinary decode
medians were 104.73 and 110.05 tok/s. The table includes both passes.
The two ordinary workloads still fall short of 10%.

| Workload | Baseline (`c13194a`) | Previous (`3be6fb3`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 109.42 tok/s | 108.29 tok/s | 6.12% |
| Ordinary 536 | 101.20 tok/s | 107.97 tok/s | 108.10 tok/s | 6.82% |
| DFlash2 152 | 526.78 tok/s | 617.57 tok/s | 610.52 tok/s | 15.90% |
| DFlash2 536 | 260.37 tok/s | 297.53 tok/s | 298.89 tok/s | 14.79% |
| Count 152 | 597.16 ms | 531.68 ms | 528.58 ms | 11.48% |
| Count 536 | 656.56 ms | 590.04 ms | 587.00 ms | 10.60% |
| CSV to JSON 619 | 605.56 ms | 534.23 ms | 533.49 ms | 11.90% |

All 5,373 generated IDs matched across 25 requests. Verification, draft
and acceptance counts matched. All 17 regular and seven GPU Rust tests,
Clippy, formatting, the CUDA kernel comparisons and both modes of the
HTTP smoke and greedy suites passed.

## Lossless gate, up and vocabulary caches at `3be6fb3`

Six measured requests per workload in two passes in opposite order.
The four ordinary-decode caches were active. DFlash2 used its usual
paths. Both speculative rates and all three completion latencies clear
10%. Ordinary decode needs another 2.6% at 152 and 3.1% at 536.

| Workload | Baseline (`c13194a`) | Previous (`36cc176`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 108.30 tok/s | 109.42 tok/s | 7.22% |
| Ordinary 536 | 101.20 tok/s | 106.71 tok/s | 107.97 tok/s | 6.69% |
| DFlash2 152 | 526.78 tok/s | 611.92 tok/s | 617.57 tok/s | 17.24% |
| DFlash2 536 | 260.37 tok/s | 293.85 tok/s | 297.53 tok/s | 14.27% |
| Count 152 | 597.16 ms | 531.45 ms | 531.68 ms | 10.97% |
| Count 536 | 656.56 ms | 589.33 ms | 590.04 ms | 10.13% |
| CSV to JSON 619 | 605.56 ms | 534.90 ms | 534.23 ms | 11.78% |

The checkpoint has fifteen E2M1 codes in the gate and up weights. Packing
each group of sixteen codes into 63 bits saves 107,986,944 bytes of reads
per token. Startup verifies every group against the original words before
using the cache. A failed round trip leaves the original layout active.
The four optional caches together cost 10.02 GiB on the pinned checkpoint.
They require another 1 GiB free and are released before loading vision.

Separate ABBA BAAB runs used twelve requests per build per length.
Refreshing 2 MiB of up weights during normalization and moving the
output projection's prefetch window raised ordinary decode from 108.22
to 108.45 and from 107.00 to 107.46 tok/s. Compressed vocabulary scales
alone raised it from 108.02 to 108.54 and from 106.82 to 107.20 tok/s.
Adding radix-15 weights to the new prefetch schedule raised it from
108.67 to 109.10 and from 107.30 to 107.69 tok/s.

The [layer benchmark](../tools/decode_layer_bench.cu) at `dadc1d9` matched
72,704 BF16 values per position for all four paths. Seven rounds of 128
layers gave 165.69 → 164.99 µs and 168.11 → 167.57 µs when adding radix-15
to four-bit scales. All 202,048 head logits matched on checkpoint weights.
A full-model replay matched hidden states and logits before caching, with
the caches and after release.

All 5,373 token IDs across 25 requests matched the reference. Draft,
verification and acceptance counts matched. All 17 regular and seven
GPU Rust tests, 11 benchmark tests, both CUDA comparison suites, formatting,
Clippy and HTTP smoke and greedy suites in both modes passed.

## Gate and up scales and tiled down prefetch at `36cc176`

Six measured requests per workload in two passes in opposite order.
Both DFlash2 rates and all three completion latencies meet the 10% goal.
Ordinary decode still needs 112.26 and 111.32 tok/s.

| Workload | Baseline (`c13194a`) | Previous (`5faabe5`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 107.42 tok/s | 108.30 tok/s | 6.12% |
| Ordinary 536 | 101.20 tok/s | 106.40 tok/s | 106.71 tok/s | 5.44% |
| DFlash2 152 | 526.78 tok/s | 617.22 tok/s | 611.92 tok/s | 16.16% |
| DFlash2 536 | 260.37 tok/s | 296.25 tok/s | 293.85 tok/s | 12.86% |
| Count 152 | 597.16 ms | 531.18 ms | 531.45 ms | 11.00% |
| Count 536 | 656.56 ms | 588.07 ms | 589.33 ms | 10.24% |
| CSV to JSON 619 | 605.56 ms | 533.71 ms | 534.90 ms | 11.67% |

The new layout stores four-bit scale deltas and records exceptions
separately. It preserves the original E4M3 codes. The GPU packer matched
the host encoder byte for byte, and gate and up outputs matched the
five-bit kernel on all 52 checkpoint layers. Rotating 12 layers for nine
rounds of 192 launches reduced median gate/up time from 87.59 to 87.03 µs.
An independent ABBA BAAB comparison with 12 requests per build and length
improved ordinary decode from 107.62 to 108.09 and 106.34 to 106.76 tok/s.

The scale cache costs 448,561,152 bytes, allocated only in device mode
without a draft model if 1 GiB of headroom remains. The first media request
releases both optional caches. When tiled down weights are resident,
SwiGLU also prefetches the first 96 slices in each row group.

All 5,373 generated IDs and draft, verification and acceptance counts
matched the reference across 25 requests. All 17 regular and five GPU
Rust tests, 11 Python benchmark tests, kernel comparisons, formatting,
Clippy and both HTTP smoke and greedy suites passed. The layer benchmark
matched 72,704 BF16 values per position with prefetch enabled and disabled.

## Query prefetch at `5faabe5`

Six measured requests per workload in two passes in opposite order.
Ordinary decode has improved by just over 5% at both lengths. Five
workloads meet the 10% target.

| Workload | Baseline (`c13194a`) | Previous (`fa12281`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 107.02 tok/s | 107.42 tok/s | 5.26% |
| Ordinary 536 | 101.20 tok/s | 105.89 tok/s | 106.40 tok/s | 5.13% |
| DFlash2 152 | 526.78 tok/s | 613.29 tok/s | 617.22 tok/s | 17.17% |
| DFlash2 536 | 260.37 tok/s | 296.70 tok/s | 296.25 tok/s | 13.78% |
| Count 152 | 597.16 ms | 533.36 ms | 531.18 ms | 11.05% |
| Count 536 | 656.56 ms | 585.48 ms | 588.07 ms | 10.43% |
| CSV to JSON 619 | 605.56 ms | 533.96 ms | 533.71 ms | 11.87% |

The first 96 down projection blocks prefetch 6 MiB of the next query
matrix. A separate ABBA BAAB run with 12 measured requests per length
per build improved ordinary decode from 107.18 to 107.74 and from
105.93 to 106.30 tok/s.

The [layer benchmark](../tools/decode_layer_bench.cu) matched all 72,704
BF16 values at each position after 32 steps. With both prefetches,
median time fell from 171.11 to 167.73 µs at position 152 and from
173.22 to 169.55 µs at 536 over seven rounds of 128 timed layer calls.

All 5,373 generated IDs across 25 requests matched the reference. Draft,
verification and acceptance counts matched too. All 17 regular and five
GPU Rust tests, 11 Python benchmark tests, CUDA comparisons, formatting,
Clippy and HTTP smoke and greedy checks in both modes passed.

## Prefetch MLP weights during the output projection at `fa12281`

Six measured requests per workload in two passes in opposite order.
The medians meet the 10% target on five workloads. Ordinary decode still
needs 112.26 and 111.32 tok/s.

| Workload | Baseline (`c13194a`) | Previous (`cae3d15`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 106.00 tok/s | 107.02 tok/s | 4.87% |
| Ordinary 536 | 101.20 tok/s | 104.39 tok/s | 105.89 tok/s | 4.63% |
| DFlash2 152 | 526.78 tok/s | 617.01 tok/s | 613.29 tok/s | 16.42% |
| DFlash2 536 | 260.37 tok/s | 295.32 tok/s | 296.70 tok/s | 13.95% |
| Count 152 | 597.16 ms | 533.83 ms | 533.36 ms | 10.68% |
| Count 536 | 656.56 ms | 588.22 ms | 585.48 ms | 10.83% |
| CSV to JSON 619 | 605.56 ms | 534.91 ms | 533.96 ms | 11.82% |

In a separate ABBA BAAB run with 12 measured requests per length per
build, ordinary decode improved from 105.81 to 107.22 and from 104.43
to 105.95 tok/s. The first 1,664 output projection blocks issue 64 KiB
L2 prefetch hints for the first 52 MiB of each MLP matrix, up then gate.
The arithmetic and the DFlash2 path are unchanged.

All 5,373 generated IDs across 25 requests matched the reference, including
draft and verification counts. All 17 regular and five GPU Rust tests,
11 Python benchmark tests, CUDA comparisons, formatting, Clippy and both
HTTP smoke runs passed, including image, video, streaming and tools.

## Coalesced gate and up weight reads at `cae3d15`

Six measured requests per workload across two passes in opposite order.
Five workloads cleared 10% against `c13194a`. Ordinary decode still needs
112.26 and 111.32 tok/s.

| Workload | Baseline | Previous (`9bcc886`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 105.62 tok/s | 106.00 tok/s | 3.86% |
| Ordinary 536 | 101.20 tok/s | 103.90 tok/s | 104.39 tok/s | 3.15% |
| DFlash2 152 | 526.78 tok/s | 617.48 tok/s | 617.01 tok/s | 17.13% |
| DFlash2 536 | 260.37 tok/s | 295.35 tok/s | 295.32 tok/s | 13.42% |
| Count 152 | 597.16 ms | 532.36 ms | 533.83 ms | 10.61% |
| Count 536 | 656.56 ms | 589.55 ms | 588.22 ms | 10.41% |
| CSV to JSON 619 | 605.56 ms | 536.07 ms | 534.91 ms | 11.67% |

In a separate ABBA BAAB comparison with 12 measured requests per length
per build, ordinary decode improved from 105.62 to 105.88 and from
104.22 to 104.52 tok/s. The change is small relative to request variation.
Each warp reads four full 32-byte sectors per instruction and exchanges
words between lanes eight apart to restore tensor core operand order.
The checkpoint layout and accumulation order are unchanged.

The [MLP benchmark](../tools/mlp_scale_bench.cu) now times the tiled down
projection separately. Splitting each tile into two contiguous halves
slowed it from 44.84–44.85 to 45.04–45.07 µs in the paired trials with
the selected gate/up mapping. The down layout stayed unchanged.

All 5,373 output IDs across 25 requests matched the reference, along with
draft and verification counts. All 17 regular and five GPU Rust tests,
11 Python benchmark tests, CUDA comparisons, formatting, Clippy and both
ordinary and DFlash2 HTTP smoke runs passed, including image and video.

### Gate scheduling experiments after `cae3d15`

The rotating attention benchmark measured the chain from residual
normalization through the output projection on the 5090. Times are
individual runs in µs per layer. These isolated experiments did not
advance to full-model validation.

| Schedule | 152 | 536 |
| --- | ---: | ---: |
| Current, one grid for Q/K/V and gate | 35.62 | 37.82 |
| Separate gate, 8 warps per block | 36.43 | 39.05 |
| Separate gate, preload 8 weight pairs | 37.50 | 40.26 |
| Separate only the last 1,024 gate rows | 37.55 | 37.84 |
| One grid with per-head readiness counters, 2 warps | 35.79 | 38.50 |

The 1,024-row split cut the incremental cost of attention at 536
from 5.37 to 1.09 µs. The rest of the chain rose from 32.45 to
36.76 µs, consuming the entire saving. The counter variant placed
K/V first and checked each head before waiting for the whole grid.
Increasing the block size to 4, 8 or 16 warps took at least 39.17 µs
at 536 on repeat runs. Individual timings varied, including a 39.75 µs
baseline sample at 152. All variants passed 1,046 standalone attention
checks. Those checks alone cannot establish ordering across launches.

## Short-context attention at `9bcc886`

The isolated two-pass run used six measured requests per workload. Five
medians cleared 10% against `c13194a`. Ordinary decode still needs
112.26 and 111.32 tok/s. DFlash2 bypasses this single-token change.

| Workload | Baseline | Previous (`7831ee2`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 105.43 tok/s | 105.62 tok/s | 3.50% |
| Ordinary 536 | 101.20 tok/s | 103.71 tok/s | 103.90 tok/s | 2.67% |
| DFlash2 152 | 526.78 tok/s | 612.30 tok/s | 617.48 tok/s | 17.22% |
| DFlash2 536 | 260.37 tok/s | 295.37 tok/s | 295.35 tok/s | 13.43% |
| Count 152 | 597.16 ms | 532.71 ms | 532.36 ms | 10.85% |
| Count 536 | 656.56 ms | 588.74 ms | 589.55 ms | 10.21% |
| CSV to JSON 619 | 605.56 ms | 534.59 ms | 536.07 ms | 11.48% |

In a separate ABBA BAAB comparison with 12 samples per build per length,
ordinary decode moved from 105.35 to 105.56 and 103.82 to 103.92 tok/s.
The difference is small relative to individual request variation.

For a contiguous cache, each stream in a fused split reads at most
eight tokens. The unrolled path keeps the original token order.
The [attention benchmark](../tools/decode_attention_bench.cu) with
`--rotate 152 536` cycles eight projection weight sets and runs the
fused residual norm. The chain took 35.66 and 37.81 µs per layer.
All 1,046 comparisons passed. An alternative that preloaded the entire
output projection row failed the new bitwise test with dependent launches
and was discarded.

All 5,373 generated IDs matched across 25 requests, as did draft,
acceptance and verification counts on the 18 speculative requests.
The 17 unit tests, five GPU tests, 11 benchmark tests, standalone CUDA
checks, formatting, Clippy and HTTP and greedy suites in both modes passed.

### Paired rotary preparation experiment

The isolated `sd-rope` build (`559bf03`) evaluated angles while the
projections ran and combined the two rotary halves before the block
barrier. It passed the CUDA suite and all 1,046 attention comparisons.
The rotating chain improved from 35.64 to 35.52 µs at 152 and 37.82 to
37.76 µs at 536. Full-model medians over 12 samples per build per
length in ABBA BAAB order were mixed, so the change stayed on its branch.

| Ordinary decode | `3ec6a4e` | `559bf03` | Change |
| --- | ---: | ---: | ---: |
| 152 | 105.45 tok/s | 105.64 tok/s | +0.18% |
| 536 | 104.25 tok/s | 104.02 tok/s | −0.22% |

## Ordinary decode bandwidth estimate

[NVIDIA rates the RTX 5090](https://www.nvidia.com/en-us/geforce/news/rtx-50-series-graphics-cards-gpu-laptop-announcements/)
at 1,792 GB/s. The local 2 GiB read sweep below peaked at 1,691 GB/s.
For one request and one generated token per pass, divide bandwidth by
bytes read per token. The model uses decimal GB in this calculation.

| Data | Bytes per token |
| --- | ---: |
| MLP weights and packed scales, 52 × 3 × 6,656 × 19,968 × 69/128 | 11,176,648,704 |
| Attention weights and scales, 52 × 6,656 × (3 × 4,096 + 512) × 72/128 | 2,492,006,400 |
| Vocabulary head, 202,048 × 6,656 × 72/128 | 756,467,712 |
| Total before KV | 14,425,122,816 |

Assume one read of each weight, scale and active K/V entry from VRAM.
At context length N, BF16 K/V adds 1,024 × (13N + 39 × min(N, 2,048))
bytes. This assumes perfect sharing of K/V between query heads.

| Context | GB per token | At 1,792 GB/s | At 1,691 GB/s |
| ---: | ---: | ---: | ---: |
| 152 | 14.433 | 124.2 tok/s | 117.2 tok/s |
| 536 | 14.454 | 124.0 tok/s | 117.0 tok/s |
| 8,192 | 14.616 | 122.6 tok/s | 115.7 tok/s |
| 131,072 | 16.252 | 110.3 tok/s | 104.1 tok/s |
| 1,048,576 | 28.466 | 63.0 tok/s | 59.4 tok/s |

These estimates omit scale bases and exceptions, intermediates, writes,
synchronization and compute time. Cache hits can reduce VRAM reads.
DFlash2 verifies multiple rows in one pass, so the table applies only
to ordinary decode. The million-token retrieval in this report used DFlash2.

### What 8-bit KV would change

For the same one-read estimate, INT8 or FP8 halves the KV payload before
scale metadata. These are modeled ordinary decode rates at peak bandwidth.
The current implementation uses BF16 KV.

| Context | BF16 KV | 8-bit KV | Relative increase |
| ---: | ---: | ---: | ---: |
| 536 | 124.0 tok/s | 124.1 tok/s | 0.10% |
| 8,192 | 122.6 tok/s | 123.4 tok/s | 0.66% |
| 131,072 | 110.3 tok/s | 116.8 tok/s | 5.95% |
| 262,144 | 99.6 tok/s | 110.5 tok/s | 11.02% |
| 1,048,576 | 63.0 tok/s | 83.6 tok/s | 32.74% |

At 234,660 positions, KV bytes equal 2/9 of the weight traffic and
halving KV raises the modeled rate by 10%. Quantizing only the 13
full-attention layers at native capacity would save 6.5 GiB before
scales. The 39 sliding caches together occupy 78 MiB. Conversion costs,
cache reuse and compute can change actual rates. Neither format guarantees
exact BF16 outputs. This estimate does not predict cold prefill time.

## Parallel draft selection and fused convolution at `c6e9fe0`

The isolated two-pass run measured six samples per workload. All five
DFlash2 medians cleared 10% against `c13194a`. The 536-token count
finished 2.17 ms inside the threshold. These changes only affect the
drafter. Ordinary decode still needs 112.26 and 111.32 tok/s.

| Workload | Baseline | Previous (`6108293`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 105.34 tok/s | 105.43 tok/s | 3.31% |
| Ordinary 536 | 101.20 tok/s | 103.67 tok/s | 103.71 tok/s | 2.48% |
| DFlash2 152 | 526.78 tok/s | 610.81 tok/s | 612.30 tok/s | 16.24% |
| DFlash2 536 | 260.37 tok/s | 294.91 tok/s | 295.37 tok/s | 13.44% |
| Count 152 | 597.16 ms | 536.36 ms | 532.71 ms | 10.79% |
| Count 536 | 656.56 ms | 593.74 ms | 588.74 ms | 10.33% |
| CSV to JSON 619 | 605.56 ms | 538.29 ms | 534.59 ms | 11.72% |

The selector scores possible predecessors concurrently, then follows
the same greedy path. It retained the original 16-lane sums and earliest
winner for ties. On 1,024 randomized blocks with GPU-resident codebooks,
the original took 56.5–61.9 µs per block and the parallel walk took
7.9–8.9 µs. Mapped codebooks retain the serial walk to limit PCIe reads.

The top-k benchmark took 24.84 µs versus
30.79 µs for 15 rows of 202,048 logits, matching every segment and
merged value and index. Output convolution now rounds to BF16 before
adding the residual in the same kernel. The pair dropped from 4.57–5.24
to 2.00–2.42 µs for 16 rows.

All 5,373 generated IDs matched the reference across 25 requests.
Drafted tokens, accepted tokens and verification counts matched on all
18 speculative requests. The standalone CUDA suite now checks selector
ties and serial equivalence at lengths 1–15, plus both convolution sides
at 1, 7 and 16 rows. It passed along with 17 unit tests, five GPU tests,
11 benchmark tests, formatting, Clippy and both server modes' HTTP and
greedy suites.

## Ordered activation loads at `6108293`

With 12 measured requests per input length and build in ABBA BAAB order,
overlapping tiled weight reads with SwiGLU improved ordinary decode from
104.99 to 105.43 tok/s at 152 and from 103.42 to 103.95 tok/s at 536.
The tiled kernel now uses explicit activation loads after the dependency
wait. DFlash2 skips this path.

The isolated two-pass run below used six measured requests per workload.
Four cleared 10% against `c13194a`. Ordinary decode needs 112.26 and
111.32 tok/s. The 536-token count crossed back over its 590.91 ms
threshold, missing by 2.84 ms.

| Workload | Baseline | Previous (`4b84a69`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 104.88 tok/s | 105.34 tok/s | 3.22% |
| Ordinary 536 | 101.20 tok/s | 103.53 tok/s | 103.67 tok/s | 2.44% |
| DFlash2 152 | 526.78 tok/s | 612.02 tok/s | 610.81 tok/s | 15.95% |
| DFlash2 536 | 260.37 tok/s | 293.06 tok/s | 294.91 tok/s | 13.27% |
| Count 152 | 597.16 ms | 534.07 ms | 536.36 ms | 10.18% |
| Count 536 | 656.56 ms | 589.91 ms | 593.74 ms | 9.57% |
| CSV to JSON 619 | 605.56 ms | 536.10 ms | 538.29 ms | 11.11% |

The [CUDA benchmark](../tools/mlp_scale_bench.cu) alternates two inputs
over 128 consecutive SwiGLU and down-projection launches. It compares
851,968 BF16 values against synchronized row-major projections.
Reinstating the original overlapping loads failed at trial 1, row 0.
The ordered loads passed, including all four standalone scale regimes.

All 5,373 generated token IDs across 25 requests matched the reference.
The 17 unit tests, five GPU checkpoint tests, 11 benchmark tests, CUDA
suite, formatting, Clippy and both modes of HTTP smoke and greedy tests
passed.

## Tiled ordinary decode at `4b84a69`

The isolated two-pass run used six measured requests per workload and
no concurrent builds. Five medians cleared 10% against `c13194a`.
Ordinary decode still needs 112.26 and 111.32 tok/s. DFlash2 skips
the cache. Its timing variation reflects repeat runs. With concurrent
builds the two count medians reached 539.10 and 593.39 ms, missing 10%.

| Workload | Baseline | Previous (`e2ed35f`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 104.19 tok/s | 104.88 tok/s | 2.77% |
| Ordinary 536 | 101.20 tok/s | 102.73 tok/s | 103.53 tok/s | 2.31% |
| DFlash2 152 | 526.78 tok/s | 610.10 tok/s | 612.02 tok/s | 16.18% |
| DFlash2 536 | 260.37 tok/s | 294.97 tok/s | 293.06 tok/s | 12.55% |
| Count 152 | 597.16 ms | 534.60 ms | 534.07 ms | 10.57% |
| Count 536 | 656.56 ms | 589.54 ms | 589.91 ms | 10.15% |
| CSV to JSON 619 | 605.56 ms | 536.23 ms | 536.10 ms | 11.47% |

A separate ABBA BAAB run with distinct builds compared 12 samples per
length. Tiling increased ordinary decode from 104.31 to 104.95 tok/s
at 152 and from 102.68 to 103.60 at 536. The server keeps 3.22 GiB of
extra NVFP4 weights only if 1 GiB remains free, and releases them before
loading vision. At 1,048,576 slots the guard skipped tiling and the
47,057-token source query returned `256` in 9.91 s. The million-token
timings below are from the earlier native test.

Overlapping the tiled kernel with SwiGLU passed standalone comparisons
on precomputed inputs but failed arithmetic and diverged at token two.
The accepted kernel waits for SwiGLU. The CUDA suite now exercises
consecutive launches. All 5,373 IDs across 25 requests matched the
reference. Both HTTP and greedy modes passed, along with 17 unit tests,
five GPU checkpoint tests, 11 benchmark tests, CUDA checks, formatting
and Clippy.

## DFlash2 attention at `1364f87`

The two-pass protocol below used six measured requests per workload.
Improvement compares the latest median with `c13194a`. Five workloads
cleared 10%. The 536-token count was only 1.37 ms inside the threshold
from the unrounded baseline. Ordinary decode still needs 112.26 and
111.32 tok/s. This change only targets batched attention.

| Workload | Baseline | Previous (`177f92e`) | Latest | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 104.36 tok/s | 104.19 tok/s | 2.10% |
| Ordinary 536 | 101.20 tok/s | 102.59 tok/s | 102.73 tok/s | 1.51% |
| DFlash2 152 | 526.78 tok/s | 609.73 tok/s | 610.10 tok/s | 15.82% |
| DFlash2 536 | 260.37 tok/s | 294.04 tok/s | 294.97 tok/s | 13.29% |
| Count 152 | 597.16 ms | 536.67 ms | 534.60 ms | 10.48% |
| Count 536 | 656.56 ms | 593.41 ms | 589.54 ms | 10.21% |
| CSV to JSON 619 | 605.56 ms | 539.84 ms | 536.23 ms | 11.45% |

For full 16-token blocks before ring wrap, the kernel specializes the
head counts and removes the circular indexing. The reduction specializes
split counts 2–16 while preserving the original addition order. With hot
KV and the gate disabled for both builds, attention plus reduction
dropped from 9.63 to 8.13 µs per layer at 152 and 9.88 to 8.46 µs at
536. The expanded benchmark compared gated split outputs and partials
against the reference. All 121 cases passed.

A separate instrumented build matched all 5,373 generated IDs from
`c13194a` across 25 requests. All 17 unit tests, five GPU checkpoint
tests, 11 benchmark tests, standalone CUDA checks, the CPU reference
self-test, formatting, Clippy and both ordinary and speculative HTTP
smoke and greedy suites passed.

## Partitioned verification selection at `177f92e`

The 16-row argmax took 6.29–6.36 µs versus 8.95 µs before, using
202,048 BF16 logits per row with tied maxima. The kernel now uses 128
blocks per row and merges their winners. Ordinary greedy selection
retains its 256 partitions.

Each column uses the two-pass protocol below with six samples per row.
Compilation overlapped the first measurement series. I repeated the
entire series after the builds finished. Improvement compares the idle
build results with `c13194a`. Four rows cleared 10% in that series.
The 152-token count crossed the threshold between runs. The kernel
saving is too small to explain the full variation in request times.

| Workload | Baseline | Builds overlapping | Builds idle | Improvement |
| --- | ---: | ---: | ---: | ---: |
| Ordinary 152 | 102.05 tok/s | 103.46 tok/s | 104.36 tok/s | 2.26% |
| Ordinary 536 | 101.20 tok/s | 102.29 tok/s | 102.59 tok/s | 1.38% |
| DFlash2 152 | 526.78 tok/s | 607.10 tok/s | 609.73 tok/s | 15.75% |
| DFlash2 536 | 260.37 tok/s | 293.51 tok/s | 294.04 tok/s | 12.93% |
| Count 152 | 597.16 ms | 538.86 ms | 536.67 ms | 10.13% |
| Count 536 | 656.56 ms | 595.85 ms | 593.41 ms | 9.62% |
| CSV to JSON 619 | 605.56 ms | 538.72 ms | 539.84 ms | 10.85% |

The instrumented build matched all 5,373 token IDs across 25 requests.
All 17 unit tests, five serial GPU tests, 11 benchmark tests, the CUDA
suite with a new tied verification row, CPU reference self-test, formatting
and Clippy passed. Both HTTP smoke and greedy suites passed with and
without DFlash2 after copying the image and MP4 fixtures into the worktree.

## Dedicated RTX 5090 recheck

After moving the desktop, I repeated the two-pass protocol below at
`aca2318` with default memory settings and six measured samples per row.
The baseline remains `c13194a`. Only three rows cleared 10% on this run.
The count completions were close enough to the threshold that the earlier
result did not repeat.

| Workload | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Ordinary decode, 152 input | 102.05 tok/s | 103.99 tok/s | 1.90% |
| Ordinary decode, 536 input | 101.20 tok/s | 102.65 tok/s | 1.44% |
| DFlash2 decode, 152 input | 526.78 tok/s | 610.30 tok/s | 15.86% |
| DFlash2 decode, 536 input | 260.37 tok/s | 294.19 tok/s | 12.99% |
| DFlash2 full count, 152 input | 597.16 ms | 537.77 ms | 9.95% |
| DFlash2 full count, 536 input | 656.56 ms | 594.99 ms | 9.38% |
| DFlash2 CSV to JSON, 619 input | 605.56 ms | 540.48 ms | 10.75% |

With `OUTSHINE_LOW_VRAM=1`, the same 25 requests including warmups matched
all 5,373 reference token IDs. The 34 fixed coding requests matched all
2,168 IDs and took 23.06 s versus 22.08 s for the earlier default run.
The HTTP smoke and greedy suites passed with and without DFlash2 in both
default and low VRAM modes. The CPU reference self-test and standalone
CUDA suite passed.

### Mapping just the input embeddings at `9f552b6`

With `OUTSHINE_LOW_VRAM=embeddings`, the 1,048,576-slot DFlash2 server
had 356 MiB free on startup and 236 MiB after the snapshot. It returned
`256` in 9.97 s on the same 47,057-token prompt and `64` in 0.53 s on
the follow-up. The actual million-token retrieval below used mode `1`.

One instrumented pass at 8,192 slots matched all 5,373 reference IDs.
Ordinary decode measured 103.93 and 102.75 tok/s. DFlash2 measured
608.83 and 294.55 tok/s. These three-sample medians are diagnostic.
All five GPU checkpoint tests passed, including bitwise equality of
restored logits and identical draft proposals across all three modes.
The DFlash2 HTTP smoke and greedy suites passed in embeddings mode,
including streaming, tools, image and MP4 video input. All 17 unit tests,
11 benchmark tests, formatting and Clippy passed during this round.

## RTX 5090 improvements at `8dc7ef1`

The baseline is the December 20 comparison recorded at `c13194a` below.
Both columns use medians of six measured requests per workload. We used
[the same prompts and scoring](benchmarking.md#comparing-local-decode-against-llamacpp)
with 8,192 context slots and one greedy request at a time. Each new pass
used four fresh Glimmer servers, one at a time, with one discarded warmup
per server. The second pass reversed the workload order. Decode counts
63 intervals for 64 generated tokens. Completion times include prompt
processing, generation and HTTP overhead. Percentages use unrounded medians.

| Workload | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Ordinary decode, 152 input | 102.05 tok/s | 104.46 tok/s | 2.35% higher throughput |
| Ordinary decode, 536 input | 101.20 tok/s | 103.19 tok/s | 1.97% higher throughput |
| DFlash2 decode, 152 input | 526.78 tok/s | 609.10 tok/s | 15.63% higher throughput |
| DFlash2 decode, 536 input | 260.37 tok/s | 298.48 tok/s | 14.64% higher throughput |
| DFlash2 full count, 152 input | 0.5972 s | 0.5338 s | 10.61% lower latency |
| DFlash2 full count, 536 input | 0.6566 s | 0.5885 s | 10.36% lower latency |
| DFlash2 CSV to JSON, 619 input | 0.6056 s | 0.5355 s | 11.57% lower latency |

All seven workloads are single-message requests. The draft prefix
checkpoint had no reuse opportunities. Both DFlash2 rates and all three
completion times cleared 10%. Ordinary decode remains below 112.26 and
111.32 tok/s. A separate trace of the 25 requests including warmups
matched all 5,373 token IDs from `c13194a`.

All 17 unit tests, five serial checkpoint tests, 11 benchmark tests,
formatting, Clippy with warnings denied and both HTTP smoke and greedy
suites passed. CUDA sources are unchanged from `23f4874`.

## Coding workloads and DFlash2 follow-ups at `8dc7ef1`

### Fixed tool histories

The [tool replay client](benchmarking.md#multi-turn-tool-history)
appends recorded shell commands and results from the first live runs below.
Each request generates up to 64 tokens. Both builds used a 131,072-token
context, greedy DFlash2, 1,024-token chunks and the same recorded inputs.
Each ran once on a fresh server with temporary token logging. Times are
sums of server timings across requests, excluding server startup and
tool execution.

| History | Requests | Prefill before | Prefill after | Total before | Total after |
| --- | ---: | ---: | ---: | ---: | ---: |
| termenv | 10 | 18.83 s | 4.23 s | 21.37 s | 6.78 s |
| sqlfmt | 24 | 70.25 s | 7.52 s | 78.02 s | 15.31 s |
| Both | 34 | 89.08 s | 11.74 s | 99.39 s | 22.08 s |

All 2,168 generated IDs matched `2674797` before output filtering. The
new build reused 504,832 of 568,177 input tokens and cut total server
time by 77.8%. The snapshot uses up to 118 MiB, including 78 MiB for
the target and 40 MiB for the draft. A GPU test changed the tail after
ring wraparound and matched every logit bit and the next draft proposal
against full prefill. A release run without token logging reproduced
the same reuse count in 22.05 s, including 11.73 s of prefill.

### Live coding

Two tasks of Hard12 used their original
instructions, pinned Docker images and separate offline graders. A local
Messages client gave Glimmer a shell inside each network-disabled
container, up to 40 rounds, 8,192 output tokens per request, low effort
and greedy DFlash2. The verifier applied the committed patch to a clean
container.

| Task | Prefix reuse | Agent time | New tests passed | Existing tests passed | Reward |
| --- | --- | ---: | ---: | ---: | ---: |
| termenv-preserve-ansi-resets | off | 64.8 s | 29/35 | 87/87 | 0 |
| termenv-preserve-ansi-resets | on | 39.3 s | 19/35 | 87/87 | 0 |
| sqlfmt-create-table-ddl-formatting | off | 147.7 s | 29/32 | 1,269/1,272 | 0 |
| sqlfmt-create-table-ddl-formatting | on | 76.7 s | 29/32 | 1,269/1,272 | 0 |

Neither task passed the full grader. The sqlfmt patches were byte-identical.
The termenv runs took different actions after the first shell result.
Live trajectories also include shell and build times, so use the fixed
replays above to compare inference speeds.

## Longer prompts on the RTX 5090

The `--long` comparison in `2674797` used the engine from `23f4874`.
Each rate is the median of three 64-token greedy generations in tok/s
after one 152-token warmup. All four modes had 8,192 context slots.
[Benchmark commands and scoring](benchmarking.md#comparing-local-decode-against-llamacpp)
also describe how the GGUF and NVFP4 runs can generate different tokens.

| Input tokens | Glimmer | llama.cpp | Glimmer DFlash2 | llama.cpp DFlash2 |
| ---: | ---: | ---: | ---: | ---: |
| 2,048 | 100.69 | 88.50 | 286.89 | 284.18 |
| 4,096 | 99.73 | 87.53 | 289.65 | 318.23 |
| 8,064 | 98.45 | 87.31 | 359.48 | 203.48 |

Ordinary decode lost 2.2% between 2,048 and 8,064 tokens. DFlash2
throughput varied with acceptance. At 4,096 tokens llama.cpp was faster
with DFlash2. These prompts contain repeated padding.

### Source retrieval at native capacity

The ordinary text server started with the checkpoint's native limit of
1,048,576 slots. Its 13 full-attention layers each store 1,024 bytes
per position for BF16 K/V. The 39 sliding layers each keep 2,048
positions. Together those buffers need 13 GiB plus 78 MiB. The system
reported only 229 MiB free at startup. This leaves little room for other
GPU clients or the vision encoder. DFlash2 was disabled.

A cold Messages request concatenated `kernels/engine.cu`, `src/model.rs`
and `src/gpu.rs` and asked for the value of `attention_max_atomic_heads`.
The model returned exactly `256` in 9.80 s, including 8.94 s prefill
(47,057 input and 75 generated tokens including private tokens).
This tests allocation at the native limit and retrieval at 47K.

### DFlash2 at one million tokens

With the default GPU-only layout, DFlash2 did not fit at native capacity
alongside the desktop. Mapping the sparse tables and omitting duplicate
MLP scales let it start, but saving a prefix at a 1,024-token chunk still
ran out of memory. Moving the 118 MiB snapshot to pinned RAM fixed that.
All active KV entries stayed BF16 in VRAM.

With `OUTSHINE_LOW_VRAM=1` and a 1,024-token chunk, the 47,057-token
source test returned `256` in 9.88 s. A 47,080-token follow-up returned
`64` in 0.53 s, reusing 46,080 tokens.

The [native test](../tests/native_context.py) repeated the three files from
`9389c01` 22 times, inserted a single deployment record after copy five,
then padded the prompt. The server rejected a budget exceeding 1,048,576
by one token. The following requests ran on the implementation in
`065a01f` before the upload refactor. Times are client wall time.
Decode rates use all generated tokens including the first.

| Request | Input | Reused | Output | Answer | Wall time | Decode |
| --- | ---: | ---: | ---: | --- | ---: | ---: |
| Deployment number | 1,048,065 | 0 | 40 | 739152 | 2,259.63 s | 49.43 tok/s |
| Attention constant | 1,048,088 | 1,047,552 | 62 | 256 | 4.62 s | 49.92 tok/s |

The desktop moved off the 5090 during cold prefill. Free VRAM rose from
118 to 1,488 MiB with the same server. Both answers were correct. This
checks retrieval on synthetic input. Code quality across a real repository
requires separate evaluation.

### Same million-token retrieval on llama.cpp

The [llama.cpp replay](benchmarking.md#native-context-retrieval-with-llamacpp)
used build 13492 (`f405ec246`), the NVFP4 GGUF, DFlash2, 1,048,576 slots,
Q4_1 global KV and FP16 sliding KV. Glimmer's run above used BF16 KV
and the ModelOpt weights. Both used a 256-token output budget with
greedy decoding. Each system ran once. Neither truncated the prompt.
Both returned `739152` and `256`.

| Measurement | Glimmer | llama.cpp |
| --- | ---: | ---: |
| Cold wall time, 1,048,065 input | 2,259.63 s | 689.80 s |
| Cold server prefill | 2,258.81 s | 687.00 s |
| Cold generated tokens | 40 | 48 |
| Follow-up wall time, 1,048,088 input | 4.62 s | 2.97 s |
| Follow-up reused tokens | 1,047,552 | 1,048,066 |
| Follow-up newly processed tokens | 536 | 22 |
| Follow-up generated tokens | 62 | 69 |

llama.cpp finished 3.28× faster cold and 1.56× faster on the follow-up.
Wall time includes Python tokenization for llama.cpp and server-side
tokenization for Glimmer. The desktop had already moved off the GPU for
llama.cpp. The different cache formats, attention implementations and
generated sequences prevent attributing the gap to quantization alone.
Glimmer restores a chunk-aligned prefix to preserve the original batched
arithmetic. This left 514 extra tokens to process on the follow-up.

## RTX 5090 improvements at `23f4874`

The baseline is the December 20 comparison recorded at `c13194a` below.
Both columns use medians of six measured requests per workload. We used
[the same prompts and scoring](benchmarking.md#comparing-local-decode-against-llamacpp)
with 8,192 context slots and one greedy request at a time. Each new pass
used four fresh Glimmer servers, one at a time, with one discarded warmup
per server. The second pass reversed the workload order. Decode counts
63 intervals for 64 generated tokens. Completion times include prompt
processing, generation and HTTP overhead. Percentages use unrounded medians.

| Workload | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Ordinary decode, 152 input | 102.05 tok/s | 104.76 tok/s | 2.66% higher throughput |
| Ordinary decode, 536 input | 101.20 tok/s | 103.19 tok/s | 1.97% higher throughput |
| DFlash2 decode, 152 input | 526.78 tok/s | 611.53 tok/s | 16.09% higher throughput |
| DFlash2 decode, 536 input | 260.37 tok/s | 298.63 tok/s | 14.69% higher throughput |
| DFlash2 full count, 152 input | 0.5972 s | 0.5331 s | 10.73% lower latency |
| DFlash2 full count, 536 input | 0.6566 s | 0.5892 s | 10.27% lower latency |
| DFlash2 CSV to JSON, 619 input | 0.6056 s | 0.5361 s | 11.47% lower latency |

DFlash2 reprocessed every prompt. Both DFlash2 rates and all three
completions cleared 10%. Ordinary decode fell short of 112.26 and
111.32 tok/s.

The current ordinary path reads about 14.425 GB of weights and scales
per token, assuming one pass through 52 layers and the output head.
That estimate uses 69 bits per 16 MLP weights and 72 bits per 16
attention and head weights. At 112.26 tok/s these reads alone require
1,619 GB/s. A separate 2 GiB streaming read benchmark peaked at
1,691 GB/s across 16 launch configurations. This comparison excludes
KV traffic, intermediate results and scale exceptions. It estimates
the bandwidth pressure under the current layout.

The final ordinary projection change uses FP16 for the exact product of
an E2M1 weight and an E4M3 scale. It retains FP32 global scaling, BF16
rounding and the original accumulation order. The previous revision
`3863138` measured 103.78 and 102.51 tok/s on the two ordinary workloads.

For a separate correctness check, temporary builds of both revisions
recorded token IDs before output filtering. All 5,373 IDs matched across
25 requests, including warmups and private reasoning. The timed release
build has no token logging. Both count prompts returned all 100 words.
The CSV response preserved every SKU and integer quantity in order.

The release build, formatting, Clippy with warnings denied, 17 unit tests,
four GPU checkpoint tests, CUDA self-test, PyTorch kernel comparisons
and all ten standalone CUDA benchmarks passed. Both server modes
passed streaming, tools and continuation, image, MP4, token-budget,
retrieval and stop-sequence checks.

Verification reuses the existing 812 MB of decode scale buffers. See the
[optimization ledger](optimization-ledger.md) for the kernel changes
and rejected variants.

## RTX 5090 improvements at `8fb1923`

The baseline is the December 20 comparison recorded at `d279f36` below.
Both columns use medians of six measured requests per workload. We used
[the same prompts and scoring](benchmarking.md#comparing-local-decode-against-llamacpp)
with 8,192 context slots and one greedy request at a time. Each new pass
used four fresh Glimmer servers, one at a time, with one discarded warmup
per server. The second pass reversed the workload order. Decode counts
63 intervals for 64 generated tokens. Completion times include prompt
processing, generation and HTTP overhead. Percentages use unrounded medians.

| Workload | Before | After | Improvement |
| --- | ---: | ---: | ---: |
| Ordinary decode, 152 input | 91.98 tok/s | 102.05 tok/s | 10.95% higher throughput |
| Ordinary decode, 536 input | 91.37 tok/s | 101.20 tok/s | 10.76% higher throughput |
| DFlash2 decode, 152 input | 451.16 tok/s | 526.78 tok/s | 16.76% higher throughput |
| DFlash2 decode, 536 input | 224.07 tok/s | 260.37 tok/s | 16.20% higher throughput |
| DFlash2 full count, 152 input | 0.7013 s | 0.5972 s | 14.85% lower latency |
| DFlash2 full count, 536 input | 0.7576 s | 0.6566 s | 13.33% lower latency |
| DFlash2 CSV to JSON, 619 input | 0.6869 s | 0.6056 s | 11.84% lower latency |

An initial timing run overlapped parallel Rust and CUDA builds and showed
large stalls in ordinary decode. We repeated the full comparison after
the builds finished. The table excludes that run.

For a separate correctness check, temporary builds of both revisions
recorded token IDs before output filtering. All 5,373 IDs matched across
25 requests, including warmups and private reasoning. The timed release
build has no token logging. Both count prompts returned all 100 words.
The CSV response preserved every SKU and integer quantity in order.

The release build, formatting, Clippy with warnings denied, 16 unit tests,
four GPU checkpoint tests, CUDA self-test, PyTorch kernel comparisons
and all seven standalone CUDA benchmarks passed. Both server modes
passed streaming, tools and continuation, image, MP4, token-budget,
retrieval and stop-sequence checks.

The extra decode scale buffers use 812 MB of VRAM. See the
[optimization ledger](optimization-ledger.md) for the kernel changes
and rejected variants.

## RTX 5090 comparison at e48071b

On December 20, Glimmer led llama.cpp build 13492 (`f405ec246`) on all
seven [comparison workloads](benchmarking.md#comparing-local-decode-against-llamacpp)
in both server orders. One server held the GPU at a time. Each pass started
fresh processes, discarded one warmup per invocation and measured three
requests per prompt. The table pools the six measurements per server and
reports their median. The two ordinary decode margins are small enough
that machine load could reverse them.

| Workload | Glimmer | llama.cpp | Glimmer advantage |
| --- | ---: | ---: | ---: |
| Ordinary decode, 152 input | 91.98 tok/s | 91.33 tok/s | 0.7% higher throughput |
| Ordinary decode, 536 input | 91.37 tok/s | 90.20 tok/s | 1.3% higher throughput |
| DFlash2 decode, 152 input | 451.16 tok/s | 217.79 tok/s | 107.2% higher throughput |
| DFlash2 decode, 536 input | 224.07 tok/s | 204.28 tok/s | 9.7% higher throughput |
| DFlash2 full count, 152 input | 0.701 s | 0.743 s | 5.7% lower latency |
| DFlash2 full count, 536 input | 0.758 s | 0.887 s | 14.6% lower latency |
| DFlash2 CSV to JSON, 619 input | 0.687 s | 0.834 s | 17.6% lower latency |

The first four rows time 63 decode intervals at a 64-token budget, including
private reasoning. Full responses include prefill, generation and HTTP
overhead. Both servers returned all 100 words and all 64 ordered SKU and
integer quantity pairs correctly. The GGUF and ModelOpt checkpoints can
generate different private tokens. Draft acceptance varies by prompt.
The comparison covers one greedy request at a time with 8192 context slots.

The standalone CUDA 13.5 projection benchmark matched all 65,536 query/gate
and 106,496 output BF16 elements. Verification attention produced identical
outputs and split partials on 53 cases. See the
[optimization ledger](optimization-ledger.md) for rejected kernels.

The release build, formatting, Clippy with warnings denied, 16 unit tests,
four GPU checkpoint tests, CUDA self-test and PyTorch comparisons passed.
Both server modes passed streaming, tool call and continuation, image,
base64 MP4, retrieval, token-budget and stop-sequence checks.

## DFlash2 draft kernels at afe259f

Three measured HTTP requests after warmup on the same RTX 5090. Each run
verified the full public answer, including all rows and integer quantities
in the CSV conversion. Counting baselines are from the preceding run below.

| Complete response | Before | Padded tiles and single-pass top-k | llama.cpp |
| --- | ---: | ---: | ---: |
| Count, 152 input tokens | 0.974 s | 0.919 s | 0.781 s |
| Count, 536 input tokens | 1.047 s | 0.986 s | 0.894 s |
| CSV to JSON, 619 input tokens | 0.940 s | 0.894 s | 0.821 s |

The CSV prompt used 31 verification passes for 488 generated tokens in
both Glimmer builds. Draft time fell from 169 to 124 ms on the last
request of the first paired runs. Verification still took 672 ms.
The 96-token cold benchmark at 2312 input tokens rose from 149.4 to
158.1 tok/s (`padtop`). That short budget produced only private reasoning.

All 16 unit tests and four checkpoint tests passed, as did the CUDA
self-test, PyTorch comparisons, greedy retrieval, stop sequences and HTTP
checks for streaming, tools, images and base64 MP4. The separate top-k
benchmark compared both the segment and final results byte for byte.

## Warp-level projections and verification at c7a2399

Medians of three requests after warmup, using the [comparison script](benchmarking.md#comparing-local-decode-against-llamacpp).
The llama.cpp decode figures are from the earlier run below. Both complete
answer timings were measured again on December 20.

| Workload | Glimmer | llama.cpp |
| --- | ---: | ---: |
| 152 input, ordinary decode | 71.2 tok/s | 89.7 tok/s |
| 536 input, ordinary decode | 70.7 tok/s | 83.5 tok/s |
| 152 input, DFlash2 | 324.7 tok/s | 216.7 tok/s |
| 536 input, DFlash2 | 161.8 tok/s | 211.2 tok/s |
| 152 input, DFlash2 full answer | 0.974 s | 0.781 s |
| 536 input, DFlash2 full answer | 1.047 s | 0.894 s |

The 64-token decode samples include private reasoning. The complete answer
check compared all 100 words in order. Both engines passed. The separate
96-token benchmark (`neonverified`) measured 149.4 tok/s at 2312 input
tokens, with no public output inside the budget.

The single-token projections matched all reference BF16 outputs. The
verification head matched the reference logits for all 202048 vocabulary
entries at 1, 4, 8, 12 and 16 tokens. Compute Sanitizer reported zero
memory errors and zero race hazards on the partial-tile tests.
The release build, formatting, Clippy, 16 unit tests, 4 full-model GPU tests,
CUDA self-test, Torch kernel suite, HTTP smoke and retrieval checks passed.

## SM120a verification at 7a1e86d

Eight warps per output tile reduced the time for each 16-row gate and up
projection from 59.7 to 51.1 µs. A separate 32-row cuBLASLt reference
verified both the 1-row and 16-row products on the two MLP shapes.
The complete count medians were 0.994 and 1.068 seconds respectively.
The 96-token benchmark (`mlpbatch`) measured 490.7, 142.4 and 146.0 tok/s
at 256, 768 and 2304 target input tokens. All 96 tokens were private.

## SM120a single-token MLP at fb9caee

The custom kernel reads the packed checkpoint weights directly. In a
four-layer rotation with 100 repetitions, one MLP took 150.0 µs against
177.9 µs for padded cuBLASLt. The prepacked experiment took 143.5 µs but
retaining both layouts for 52 layers would add 11.66 GB.

| Same comparison procedure as below | 152 input | 536 input |
| --- | ---: | ---: |
| Ordinary decode | 66.5 tok/s | 66.1 tok/s |
| DFlash2 decode | 311.9 tok/s | 156.5 tok/s |
| DFlash2 complete count | 1.020 s | 1.092 s |

Torch checked the activation codes and E4M3 scales exactly and compared
both real MLP shapes against cuBLASLt within BF16 tolerance. Batched
verification still uses cuBLASLt. Both modes passed the HTTP smoke and
retrieval checks. The four full-model GPU tests passed.

## RTX 5090 comparison at b41b6ac

Median of three requests after a warmup, one server at a time. Both used
8192 context slots and greedy decoding. The comparison uses the local
ModelOpt export and llama.cpp build 13492 (`f405ec246`) with its NVFP4 GGUF.
See [reproduction commands](benchmarking.md#comparing-local-decode-against-llamacpp).

| Workload | Glimmer | llama.cpp |
| --- | ---: | ---: |
| 152 input, ordinary decode | 56.7 tok/s | 89.7 tok/s |
| 536 input, ordinary decode | 56.5 tok/s | 83.5 tok/s |
| 152 input, DFlash2 | 305.2 tok/s | 216.7 tok/s |
| 536 input, DFlash2 | 154.5 tok/s | 211.2 tok/s |
| 152 input, DFlash2 full answer | 1.037 s | 0.756 s |
| 536 input, DFlash2 full answer | 1.107 s | 0.873 s |

The first four rows measure 63 decode intervals for a 64-token budget.
Glimmer spent this budget on private reasoning. The full-answer rows
include prefill and HTTP overhead. Both servers returned all 100 numbers
in order. The short decode win did not translate into lower completion
latency. Draft acceptance depends on the generated sequence and can change
with floating-point reduction order.

The 96-token benchmark at roughly 2312 input tokens increased from 76.1
to 128.6 tok/s with DFlash2, using the server log convention below.
The [ledger](optimization-ledger.md) records the individual trials.
All 16 Rust unit tests, four GPU tests, 11 Python benchmark tests, Torch
kernel comparisons and the CUDA self-test passed. Live checks with and without DFlash2
covered arithmetic, streaming, tool calls and results, image and MP4
input, stopping, token budgets and retrieval across ring wraparound.

## Earlier RTX 5090 baseline

| Workload | Original | Optimized target | With DFlash2 |
| --- | ---: | ---: | ---: |
| 152 input, 64 generated (tokens/s) | 25.2 | 57.6 | 69.1 |
| 536 input, 64 generated (tokens/s) | 16.8 | 57.4 | 111.2 |
| Arithmetic (s) | 6.022 | 0.725 | 0.473 |
| Streaming (s) | 1.364 | 0.516 | 0.402 |
| Tool call (s) | 33.029 | 1.761 | 0.825 |
| Tool result (s) | 7.507 | 0.503 | 0.399 |
| Image (s) | 9.845 | 1.662 | 1.327 |
| Video (s) | 11.497 | 1.421 | 0.861 |

Decode rates are medians of three requests including private tokens. They
exclude prefill. Wall times are individual end-to-end requests. Observed
GPU process memory with vision loaded was 18,426 MiB and 20,392 MiB
respectively. Both modes passed the functional checks. The video answer
used a comma with speculation and a semicolon without it. Some output
lengths also changed. These are functional comparisons, not token parity.

The separate 96-token benchmark at ~2,312 input tokens measured 56.7 and
76.1 decode tokens/s respectively across three trials. The target reused
149 tokens and processed the remaining prompt at 6,141 tokens/s. DFlash2
processed the entire prompt at 5,718 tokens/s. These requests exhausted
their budgets before displaying public text. Draft acceptance varies by
input, so the fixed-length measurements do not predict every workload.

## Intermediate optimization results

The combined build `e12a241` passed the same six live checks as the initial
implementation. Both measurements below used a fresh server, low effort,
temperature zero and the same sequence of requests.

| Request | Baseline (s) | Split-KV and 512-row prefill (s) |
| --- | ---: | ---: |
| Arithmetic | 6.022 | 1.212 |
| Streaming | 1.364 | 0.899 |
| Tool call | 33.029 | 2.879 |
| Tool result | 7.507 | 0.822 |
| Image | 9.845 | 2.515 |
| Video | 11.497 | 2.349 |

The tool request reused 30 of 662 input tokens. Prefill fell from 27.44 s
to 0.13 s. These are individual timings. See the [optimization ledger](optimization-ledger.md)
for repeated measurements and the trial setup.

`tests/greedy.py` checks output limits around a 16-token block boundary,
retrieval before and after sliding-window wrap, fresh requests after long
contexts, and stopping inside an answer. The baseline for speculative
decoding returned amber, teal, indigo, violet and stopped at `alpha beta`.

## Initial live Messages API baseline (5974ff0)

`python3 tests/http_smoke.py` passed against the native server on port 8001 with an 8,192-token context. The script saves complete responses and timings to `artifacts/http-smoke.json` (ignored by Git).

| Request | Observed public response | Wall time |
| --- | --- | ---: |
| Arithmetic | `42` | 6.022 s |
| Streaming text | `streaming works` | 1.372 s |
| Tool call | `lookup_order`, arguments `{"code":"00123"}` | 33.079 s |
| Tool result continuation | `Order 00123 has shipped.` | 7.462 s |
| Image | `Red rectangle, blue circle` | 8.191 s |
| Base64 MP4 video | `Red; moves right.` | 10.950 s |

Token counting agreed with the arithmetic response's input-token usage. The tool call preserved the leading zeros in its string argument. Image and video fixtures are generated by `tests/prepare_media.py`.

The streaming request reused 138 prompt tokens; the tool-result continuation reused 663. These are sequential smoke-test timings, not an independent benchmark. Decoder logs measured 15.3–26.4 generated tokens/second across these requests, including private reasoning tokens. Prefill remains sequential: the 662-token tool prompt took 27.50 seconds before decode. The process used 18,172 MiB after loading both text and vision models.

## Numerical and behavior checks

- Release build, formatting check, and Clippy with warnings denied passed
- Nine Rust tests cover template escaping, private-channel suppression, fragmented stop sequences, typed tool arguments, orphan tool-result rejection, image sizing, sampling, prefix-cache reuse boundaries, and flushing partial stop prefixes
- CUDA self-test compares packed FP4 GEMV and native NVFP4 Tensor Core multiplication against CPU calculations; the native FP4 test reported zero maximum error
- `tests/kernels.py` compares normalization, sliding attention through cache wraparound, and full/window vision attention against independent PyTorch calculations
- Full image-encoder comparison against the eager reference on the synthetic image measured cosine similarity 0.99879074 and RMS error 0.049164735 across 12 output tokens
- Checkpoint inspection validated 2,778 tensors

The vision result is approximate numerical agreement, not bitwise parity. These checks establish functional behavior on small examples; they do not establish broad model quality, long-context accuracy, throughput under concurrency, or complete Anthropic API compatibility.
