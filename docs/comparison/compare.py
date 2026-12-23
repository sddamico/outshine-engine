"""compare.py <baseline> <candidate>: how much faster the candidate answers the same recorded turns.

Every turn weighs the same, whatever either engine wrote. The interval resamples the turns and the
replies within each.
"""

import json
import math
import random
import sys
from collections import defaultdict
from collections.abc import Callable

from client import DATA, Json, rate

type Turns = dict[tuple[str, int], list[Json]]


def turns(label: str, mode: str) -> Turns:
    by_turn: Turns = defaultdict(list)
    for row in json.loads((DATA / "turns" / f"{label}.json").read_text()):
        if row["mode"] == mode:
            by_turn[row["task"], row["turn"]].append(row)
    return by_turn


def mean(logs: list[float]) -> float:
    return math.exp(sum(logs) / len(logs))


def resample[T](rows: list[T]) -> list[T]:
    return random.choices(rows, k=len(rows))


def speedups(base: Turns, new: Turns, pick: Callable[[list[Json]], list[Json]]) -> list[float]:
    """Return the log of the speedup of each turn both have, by the replies `pick` takes of it."""
    return [
        math.log(rate(pick(new[k])) / rate(pick(base[k]))) for k in sorted(base.keys() & new.keys())
    ]


random.seed(1)
for mode in ("greedy", "sampled"):
    base, new = (turns(label, mode) for label in sys.argv[1:3])
    if not (logs := speedups(base, new, list)):
        continue
    ratios = sorted(mean(resample(speedups(base, new, resample))) for _ in range(4000))
    print(
        f"{mode:8s} {mean(logs):.2f}x (95% {ratios[100]:.2f}-{ratios[3900]:.2f}) "
        f"over {len(logs)} turns"
    )
