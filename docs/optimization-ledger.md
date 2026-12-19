# Optimization ledger

One row per attempted optimization, accepted or not. Measure with the procedure in [benchmarking.md](benchmarking.md); the artifacts stay in `artifacts/bench/` on the measuring machine.

| ID | Commit | Hypothesis | Baseline | Verdict | Key changes (median) | Notes |
| --- | --- | --- | --- | --- | --- | --- |
| 0 | `5974ff0` | Reference point: sequential prefill, single-request decode | — | baseline, not yet measured with this harness | — | PROOF.md smoke timings: 662-token prefill in 27.50 s, decode 15.3–26.4 tok/s including private tokens |

## Recording an entry

- **Hypothesis**: what should get faster and why, in one line
- **Baseline**: the ledger ID or commit the candidate was compared against
- **Verdict**: the `compare` result, plus `smoke failed` if `tests/http_smoke.py` did not pass
- **Key changes**: the primary metrics that moved, e.g. `cold:2048 prefill +210%`, and any rejection reasons
- **Notes**: artifact labels and anything that limits the measurement, such as warnings from the run
