"""compare.py <baseline> <candidate>: how much faster the candidate answers the same recorded turns.

Every turn weighs the same, whatever either engine wrote. The interval resamples the turns and the
replies within each.
"""
import json, math, random, sys
from collections import defaultdict

from client import DATA, rate


def turns(label, mode):
    by_turn = defaultdict(list)
    for row in json.loads((DATA / "turns" / f"{label}.json").read_text()):
        if row["mode"] == mode:
            by_turn[row["task"], row["turn"]].append(row)
    return by_turn


def mean(logs):
    return math.exp(sum(logs) / len(logs))


random.seed(1)
resample = lambda rows: random.choices(rows, k=len(rows))
for mode in ("greedy", "sampled"):
    base, new = (turns(label, mode) for label in sys.argv[1:3])
    if not (shared := sorted(base.keys() & new.keys())):
        continue
    logs = lambda pick: [math.log(rate(pick(new[k])) / rate(pick(base[k]))) for k in shared]
    ratios = sorted(mean(resample(logs(resample))) for _ in range(4000))
    print(f"{mode:8s} {mean(logs(list)):.2f}x (95% {ratios[100]:.2f}-{ratios[3900]:.2f}) over {len(shared)} turns")
