"""prompts.py <label> [lengths]: time to the first token of cold prompts, then of turns that add to them.

Lengths are in tokens, 4096,32768,131072 unless given. Each prompt starts with a random number,
so no cache knows it. Requires the `tokenizers` package.
"""
import pathlib, random, statistics, sys

from tokenizers import Tokenizer

from client import ask, input_tokens, model, save

ROOT = pathlib.Path(__file__).parents[2]
label = sys.argv[1]
lengths = [int(n) for n in (sys.argv[2] if len(sys.argv) > 2 else "4096,32768,131072").split(",")]
tokenizer = Tokenizer.from_file(str(ROOT / "models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json"))
code = "\n".join(p.read_text() for p in sorted((ROOT / "src").rglob("*.rs"))).replace("<|", "< |")
ids = tokenizer.encode(code, add_special_tokens=False).ids
ids *= 400_000 // len(ids) + 1
body = dict(model=model(), max_tokens=1, temperature=0, output_config=dict(effort="low"))


def user(tokens):
    at = random.randrange(200_000)
    return dict(role="user", content=f"{random.getrandbits(64)}\n" + tokenizer.decode(ids[at : at + tokens]))


def timed(messages):
    usage, seconds = ask(body, messages=messages)
    return seconds, input_tokens(usage), usage.get("cache_read_input_tokens") or 0


ask(body, messages=[dict(role="user", content="Hello")])
rows = {}
for length in lengths:
    cold = []
    for _ in range(3 if length < 100_000 else 2):
        talk = [user(length)]
        cold.append(timed(talk))
    turns = []
    for _ in range(4):
        talk += [dict(role="assistant", content="Understood."), user(370)]
        turns.append(timed(talk))
    rows |= {f"cold {length}": cold, f"turn after {length}": turns}
save("prompts", label, rows)
for name, runs in rows.items():
    print(f"{label:20s} {name:18s} {1000 * statistics.median(r[0] for r in runs):8.1f} ms")
