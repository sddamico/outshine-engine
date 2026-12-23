"""suite.py <label> <prompts.json> [max tokens] [id prefix]: Loopy's 120 prompts, greedy.

`prompts.json` is what `bench/build_glimmer_eval_prompts.py` of Loopy writes from MT-Bench,
CanItEdit and CNN/DailyMail. A rate is all tokens over all time, a cached prompt included.
"""

import json
import sys
from pathlib import Path

from client import Json, ask, input_tokens, model, rate, save

label, prompts = sys.argv[1:3]
limit = int(sys.argv[3]) if len(sys.argv) > 3 else 1024
prefix = sys.argv[4] if len(sys.argv) > 4 else ""
body = {"model": model(), "temperature": 0, "output_config": {"effort": "xhigh"}}
ask(body, max_tokens=64, messages=[{"role": "user", "content": "Hello"}])
rows: list[Json] = []
for prompt in json.loads(Path(prompts).read_text())["prompts"]:
    if not prompt["id"].startswith(prefix):
        continue
    messages = [{"role": "user", "content": prompt["user_prompt"]}]
    _, first = ask(body, max_tokens=1, messages=messages)
    usage, seconds = ask(body, max_tokens=limit, messages=messages)
    rows.append(
        {
            "id": prompt["id"],
            "prompt": input_tokens(usage),
            "tokens": usage["output_tokens"],
            "seconds": seconds,
            "first": first,
        }
    )
save("suite" if limit == 1024 else "edits", label, rows)
for name in ("", "mt_", "edit_", "sum_"):
    if picked := [r for r in rows if r["id"].startswith(name)]:
        print(f"{label:20s} {name or 'all':6s} {len(picked):3d} prompts {rate(picked):6.1f} tok/s")
