"""loopy.py <label> turns|<prompts.json> [context]: greedy replies through Loopy's raw completions.

Loopy's Messages route drops tools for Glimmer, so it gets the text this engine renders for each
recorded turn, or the prompts of its own suite (see suite.py). Prompts that don't fit `context`
(8192) are skipped.
"""
import json, lzma, sys

from client import DATA, post, rate, save

label, source = sys.argv[1:3]
context = int(sys.argv[3]) if len(sys.argv) > 3 else 8192
if source == "turns":
    kind, limit = "turns", 300
    prompts = map(json.loads, lzma.open(DATA.parent / "turns-rendered.jsonl.xz", "rt"))
else:
    kind, limit = "suite", 1024
    prompts = (dict(id=p["id"], prompt=p["formatted_prompt"]) for p in json.load(open(source))["prompts"])
rows, skipped = [], 0
for row in prompts:
    if row.get("tokens", 0) + limit + 16 > context:
        skipped += 1
        continue
    # Loopy adds the first token itself.
    body = dict(prompt=row.pop("prompt").removeprefix("<|begin_of_text|>"), temperature=0)
    reply, _, first = post("completions", body | dict(max_tokens=1))
    read = reply["usage"]["prompt_tokens"]
    assert read == row.get("tokens", read), "Loopy read other tokens"
    reply, headers, seconds = post("completions", body | dict(max_tokens=limit))
    rows.append(row | dict(context=read, mode="greedy", tokens=reply["usage"]["completion_tokens"], seconds=seconds,
                           first=first, engine_rate=float(headers["x-loopy-decode-tok-s"])))
save(kind, label, rows)
print(f"{label:20s} {len(rows)} replies {rate(rows):.1f} tok/s, {skipped} skipped")
