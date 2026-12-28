"""prompts.py <label> [lengths]: time to the first token of cold prompts and of turns added to them.

Lengths are in tokens, 4096,32768,131072 unless given. Each prompt starts with a random number,
so no cache knows it. Requires the `tokenizers` package.
"""

import pathlib
import random
import statistics
import sys

from tokenizers import Tokenizer

from client import Json, ask, input_tokens, model, save

ROOT = pathlib.Path(__file__).parents[2]
label = sys.argv[1]
lengths = [int(n) for n in (sys.argv[2] if len(sys.argv) > 2 else "4096,32768,131072").split(",")]
tokenizer = Tokenizer.from_file(str(ROOT / "models/Muse-Glimmer-1.5-30B-NVFP4/tokenizer.json"))
sources = sorted((ROOT / "engine").glob("*.blood"))
code = "\n".join(p.read_text() for p in sources).replace("<|", "< |")
ids = tokenizer.encode(code, add_special_tokens=False).ids
ids *= 400_000 // len(ids) + 1
body = {"model": model(), "max_tokens": 1, "temperature": 0, "output_config": {"effort": "low"}}


def user(tokens: int) -> Json:
    at = random.randrange(200_000)
    return {
        "role": "user",
        "content": f"{random.getrandbits(64)}\n" + tokenizer.decode(ids[at : at + tokens]),
    }


def timed(messages: list[Json]) -> tuple[float, int, int]:
    usage, seconds = ask(body, messages=messages)
    return seconds, input_tokens(usage), usage.get("cache_read_input_tokens") or 0


ask(body, messages=[{"role": "user", "content": "Hello"}])
rows: dict[str, list[tuple[float, int, int]]] = {}
for length in lengths:
    cold: list[tuple[float, int, int]] = []
    talk: list[Json] = []
    for _ in range(3 if length < 100_000 else 2):
        talk = [user(length)]
        cold.append(timed(talk))
    turns: list[tuple[float, int, int]] = []
    for _ in range(4):
        talk += [{"role": "assistant", "content": "Understood."}, user(370)]
        turns.append(timed(talk))
    rows |= {f"cold {length}": cold, f"turn after {length}": turns}
save("prompts", label, rows)
for name, runs in rows.items():
    print(f"{label:20s} {name:18s} {1000 * statistics.median(r[0] for r in runs):8.1f} ms")
