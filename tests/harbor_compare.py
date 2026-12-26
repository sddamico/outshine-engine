"""harbor_compare.py <reference> <candidate>: compare two runs of claude_harbor.py on the same set.

A task's score is the share of its graded attempts that solved it, and every task weighs the same.
The interval resamples the tasks, so repeated attempts at one do not count as independent.
"""

import json
import random
import statistics
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path
from typing import Any

type Json = dict[str, Any]
type Scores = dict[str, float]

RESAMPLES = 10_000
LIMITS = ("max_turns", "max_output_tokens")


def load(directory: Path) -> tuple[Json, list[Json]]:
    settings = json.loads((directory / "run.json").read_text())
    results = [json.loads(path.read_text()) for path in sorted(directory.glob("*/*/result.json"))]
    return settings, results


def by_task(results: list[Json], *, failed: bool) -> dict[str, list[int]]:
    """Return the rewards of each task. `failed` counts attempts without a grade as unsolved."""
    rewards: dict[str, list[int]] = defaultdict(list)
    for result in results:
        if failed or "reward" in result:
            rewards[result["task"]].append(result.get("reward", 0))
    return rewards


def scores(rewards: dict[str, list[int]]) -> Scores:
    return {task: statistics.fmean(values) for task, values in rewards.items()}


def interval(differences: list[float]) -> tuple[float, float]:
    """Return the 95% bootstrap interval of the mean."""
    rng = random.Random(1)
    means = sorted(
        statistics.fmean(rng.choices(differences, k=len(differences))) for _ in range(RESAMPLES)
    )
    return means[RESAMPLES // 40], means[-RESAMPLES // 40 - 1]


def disagreement(rewards: dict[str, list[int]]) -> float | None:
    """Return how often two attempts of one engine at a task end differently: the noise."""
    pairs = [
        statistics.fmean(a != b for a, b in combinations(values, 2))
        for values in rewards.values()
        if len(values) > 1
    ]
    return statistics.fmean(pairs) if pairs else None


def describe(name: str, results: list[Json]) -> str:
    graded = [result for result in results if "reward" in result]
    rewards = by_task(results, failed=False)
    noise = disagreement(rewards)
    median = {
        key: statistics.median(result[key] for result in graded)
        for key in ("requests", "output_tokens", "seconds")
    }
    text = f"""\
{name}: {100 * statistics.fmean(scores(rewards).values()):.1f}% of {len(rewards)} tasks
  attempts: {len(graded)} graded, {len(results) - len(graded)} without a grade
  stopped by a limit: {sum(result["stop"] in LIMITS for result in graded)}
  without a commit: {sum(not result["patch_bytes"] for result in graded)}
  requests repeated after an error: {sum(result["retries"] for result in graded)}
  median attempt: {median["requests"]:.0f} requests, {median["output_tokens"]:.0f} output tokens, \
{median["seconds"]:.0f} s"""
    if noise is not None:
        text += f"\n  two attempts at a task end differently {100 * noise:.0f}% of the time"
    return text


def compare(reference: Scores, candidate: Scores) -> str:
    tasks = sorted(reference.keys() & candidate.keys())
    differences = [candidate[task] - reference[task] for task in tasks]
    low, high = interval(differences)
    better = sum(d > 0 for d in differences)
    worse = sum(d < 0 for d in differences)
    return (
        f"{100 * statistics.fmean(differences):+.1f} points "
        f"(95% {100 * low:+.1f} to {100 * high:+.1f}) over {len(tasks)} tasks: "
        f"{better} better, {worse} worse, {len(tasks) - better - worse} the same"
    )


def same_prompts(runs: list[list[Json]]) -> str:
    """Return at how many tasks both engines counted as many tokens in the first request."""
    first = [{r["task"]: r["first_prompt"] for r in results if "reward" in r} for results in runs]
    tasks = first[0].keys() & first[1].keys()
    same = sum(first[0][task] == first[1][task] for task in tasks)
    return f"first prompts with the same number of tokens: {same} of {len(tasks)} tasks"


def main() -> None:
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    runs = [load(Path(argument)) for argument in sys.argv[1:]]
    names = [settings.pop("engine") for settings, _ in runs]
    if runs[0][0] != runs[1][0]:
        sys.exit(f"the runs have different settings:\n{runs[0][0]}\n{runs[1][0]}")
    for name, (_, results) in zip(names, runs, strict=True):
        print(describe(name, results))
    print(same_prompts([results for _, results in runs]))
    graded, all_attempts = (
        [scores(by_task(results, failed=failed)) for _, results in runs] for failed in (False, True)
    )
    print(f"{names[1]} against {names[0]}: {compare(*graded)}")
    if graded != all_attempts:
        print(f"with attempts without a grade as unsolved: {compare(*all_attempts)}")


if __name__ == "__main__":
    main()
