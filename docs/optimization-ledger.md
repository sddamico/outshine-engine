# Optimization ledger

One row per attempted optimization, accepted or not. Measure with the procedure in [benchmarking.md](benchmarking.md); the artifacts stay in `artifacts/bench/` on the measuring machine.

| ID | Commit | Hypothesis | Baseline | Verdict | Key changes (median) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `5974ff0` | Reference point: sequential prefill, single-request decode | — | baseline, not yet measured with this harness | — | PROOF.md smoke timings: 662-token prefill in 27.50 s, decode 15.3–26.4 tok/s including private tokens |
| 1 | `e2e1bed` + scale pointer fix | Cache cuBLASLt plans | 0 | dropped | 25.2 → 25.3 tok/s at 152 tokens, 16.8 → 17.4 at 536 | No consistent gain. First version failed heuristic selection |
| 2 | `cc0c922` | Parallelize attention over KV splits | 0 | kept | 31.8 tok/s at both lengths | Passed Torch comparisons including 32K and sliding wrap |
| 3 | `e3ab048` | Batch prefill across 512 tokens | 0 | kept | Tool prefill 27.44 → 0.14 s | Single observation, 632 uncached tokens |
| 4 | `e12a241` | Combine 2 and 3 | 0 | kept | Tool request 33.03 → 2.88 s | Six live checks passed with matching public answers |
| 5 | `bda6be9` | Increase chunk to 1024 | 4 | kept | Prefill +35.8% at 768, +15.7% at 2304 | Three trials, 96 generated tokens. 2048-row runs showed variable decode, dropped |
| 6 | `e21a609` | GPU greedy selection | 5 | kept | 33.3 tok/s at 536 | Skips full logits transfer and CPU softcap after first token |
| 7 | `7f810d9` | Stage packed GEMV data in shared memory | 6 | kept | 56.3 tok/s at 536 | Opus microbenchmark reported bitwise agreement on head and all projection shapes |
| 8 | `8babbdc` | Vectorize draft weight stores | 7 with DFlash2 | kept | 62 → 111 tok/s at 536 | Draft time fell from 47 to 6 ms per verification |
| 9 | `2452396` | Reuse draft GEMM for short target projections | 8 | dropped | 111 → 97 tok/s at 536 | Faster target passes, but 16 instead of 11 passes for the same budget |

The first four experiments used the same RTX 5090 and one server at a time.
Decode numbers use server logs for 64 output tokens, including private tokens.
After a warmup at 152 input tokens, three requests per length asked
`Count from 1 to 100 in English words.` with zero or 384 copies of `apple `
prepended, temperature zero and low effort. Reported rates are medians.
Tool timings come from the sequential HTTP smoke suite. Local logs are
`artifacts/{baseline,plans,attn,batch,combined}.log`. These are manual
functional decisions. Parallel reductions and batched projections change
rounding, so private token counts and greedy completions can vary.
Use the strict comparison below for changes expected to preserve outputs.

The chunk sweep and final runs used `--lengths 256,768,2304 --warm-tokens 512 --trials 3 --max-tokens 96`.
The 96-token runs spent their budget on private reasoning. They measure
throughput only. The smoke and retrieval suites separately check public
answers. The final runs use labels `finalnormal` and `finaldraft`.

## Recording an entry

- **Hypothesis**: what should get faster and why, in one line
- **Baseline**: the ledger ID or commit the candidate was compared against
- **Verdict**: the `compare` result, plus `smoke failed` if `tests/http_smoke.py` did not pass
- **Key changes**: the primary metrics that moved, e.g. `cold:2048 prefill +210%`, and any rejection reasons
- **Notes**: artifact labels and anything that limits the measurement, such as warnings from the run
