"""turns.py <label> [samples]: generation speed on 160 turns recorded from Claude Code sessions.

Every turn is sent once for a single token, so the timed requests find its prompt cached. Then it
is answered greedily and `samples` times (3) at temperature 1, with up to 300 tokens.
"""

import json
import lzma
import sys

from client import DATA, Json, ask, input_tokens, model, rate, save

label = sys.argv[1]
samples = int(sys.argv[2]) if len(sys.argv) > 2 else 3
served = model()
rows: list[Json] = []
with lzma.open(DATA.parent / "turns.jsonl.xz", "rt") as lines:
    for line in lines:
        turn = json.loads(line)
        body = turn["body"] | {"model": served, "top_p": 0.95, "top_k": 64}
        usage, first = ask(body, max_tokens=1, temperature=0)
        for mode, temperature in [("greedy", 0), *[("sampled", 1.0)] * samples]:
            reply, seconds = ask(body, temperature=temperature)
            rows.append(
                {
                    "task": turn["task"],
                    "turn": turn["turn"],
                    "context": input_tokens(usage),
                    "mode": mode,
                    "tokens": reply["output_tokens"],
                    "seconds": seconds,
                    "first": first,
                }
            )
save("turns", label, rows)
for mode in ("greedy", "sampled"):
    if picked := [r for r in rows if r["mode"] == mode]:
        print(f"{label:20s} {mode:8s} {len(picked):3d} replies {rate(picked):6.1f} tok/s")
