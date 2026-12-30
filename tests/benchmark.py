"""Benchmark a running Outshine server and compare baseline/candidate runs.

  python3 tests/benchmark.py run --label baseline --server-log artifacts/server.log
  python3 tests/benchmark.py compare artifacts/bench/baseline.json artifacts/bench/candidate.json

Every request streams over SSE at temperature 0 with a fixed max_tokens. Prompts are
generated from a seed, so two runs send byte-identical requests in the same order and
public responses and token counts can be compared.

The server never streams private reasoning, so the first public text delta arrives after
prefill and after any private decode. Client-side TTFT is therefore reported as
`ttft_public_s`. Prefill time and decode speed (which include private tokens) come from
the server's `request completed` log line, read from --server-log.
"""

import argparse
import hashlib
import json
import pathlib
import platform
import random
import re
import statistics
import subprocess
import sys
import time
import urllib.request
from itertools import pairwise
from typing import Any

type Json = dict[str, Any]

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL = "muse-glimmer-1.5-30b"
SCHEMA = 1
WORDS = (
    "amber basalt cedar delta ember fjord granite harbor iris juniper kelp lantern meadow "
    "nickel orchard pewter quarry ridge saffron timber umber valley willow xenon yarrow "
    "zephyr anchor beacon canyon dune estuary falcon glacier heron inlet jasper kestrel "
    "lagoon marble nectar osprey prairie quartz raven summit tundra upland vessel walrus"
).split()
TASK = (
    "Using the field notes above, write a long numbered list of observations. "
    "Keep writing new items until you are stopped."
)
WARM_QUESTIONS = (
    (
        "Which three words appear most often in the field notes above? Then keep listing "
        "further observations until you are stopped."
    ),
    (
        "Describe the field notes above in a long numbered list, one item per line, "
        "and keep going until you are stopped."
    ),
)
# Metrics a candidate is judged on, and whether a larger value is better.
METRICS = {
    "prefill_tokens_per_second": True,
    "decode_tokens_per_second": True,
    "ttft_public_s": False,
    "total_s": False,
}
ANSI = re.compile(r"\x1b\[[0-9;]*m")
FIELD = re.compile(r"(\w+)=(\S+)")


def post(base: str, path: str, payload: Json) -> urllib.request.Request:
    return urllib.request.Request(
        base + path,
        json.dumps(payload).encode(),
        {"Content-Type": "application/json", "anthropic-version": "2023-06-01"},
    )


def count_tokens(base: str, content: str, effort: str) -> int:
    req = post(
        base,
        "/v1/messages/count_tokens",
        {
            "model": MODEL,
            "output_config": {"effort": effort},
            "messages": [{"role": "user", "content": content}],
        },
    )
    with urllib.request.urlopen(req, timeout=60) as response:
        return json.load(response)["input_tokens"]


def notes(seed: str, words: int) -> str:
    rng = random.Random(seed)
    lines = [
        f"{i // 12 + 1}. " + " ".join(rng.choice(WORDS) for _ in range(min(12, words - i)))
        for i in range(0, words, 12)
    ]
    return f"Field notes {seed}:\n" + "\n".join(lines)


def calibrate(base: str, seed: str, target: int, suffix: str, effort: str) -> tuple[str, int]:
    """Return the user content whose rendered prompt is closest to `target` input tokens."""
    words = max(12, target)
    overhead = count_tokens(base, suffix, effort)
    tried: list[tuple[str, int]] = []
    for _ in range(8):
        content = notes(seed, words) + "\n\n" + suffix
        tokens = count_tokens(base, content, effort)
        tried.append((content, tokens))
        if abs(tokens - target) <= max(4, target // 100):
            break
        per_word = max(tokens - overhead, 1) / words
        words = max(12, words + round((target - tokens) / per_word))
    return min(tried, key=lambda attempt: abs(attempt[1] - target))


def parse_log_line(line: str) -> Json | None:
    line = ANSI.sub("", line)
    if "request completed" not in line:
        return None
    fields: Json = {}
    for key, value in FIELD.findall(line.split("request completed", 1)[1]):
        try:
            fields[key] = float(value) if "." in value or "e" in value else int(value)
        except ValueError:
            fields[key] = value
    return fields


class ServerLog:
    """Tails the server log so each request is joined to its own `request completed` line."""

    def __init__(self, path: str | None) -> None:
        self.path = pathlib.Path(path) if path else None
        self.offset = self.path.stat().st_size if self.path else 0

    def mark(self) -> None:
        if self.path:
            self.offset = self.path.stat().st_size

    def wait_for_completion(self, input_tokens: int | None, timeout: float = 10.0) -> Json | None:
        if not self.path:
            return None
        deadline = time.monotonic() + timeout
        while True:
            with self.path.open("rb") as f:
                f.seek(self.offset)
                chunk = f.read().decode("utf-8", "replace")
            for line in chunk.splitlines():
                fields = parse_log_line(line)
                if fields and fields.get("input_tokens") == input_tokens:
                    return fields
            if time.monotonic() > deadline:
                return None
            time.sleep(0.05)


def stream(base: str, payload: Json, timeout: float) -> list[tuple[float, Json]]:
    """Send one streaming request and timestamp every SSE event relative to the send."""
    req = post(base, "/v1/messages", payload)
    started = time.monotonic()
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return [
            (time.monotonic() - started, json.loads(line[6:]))
            for line in response
            if line.startswith(b"data: ")
        ]


def summarize_events(events: list[tuple[float, Json]]) -> tuple[Json, str]:
    first: dict[str, float] = {}
    deltas: list[float] = []
    text: list[str] = []
    usage: Json = {}
    stop_reason = None
    errors: list[Any] = []
    for at, event in events:
        first.setdefault(event["type"], at)
        if event["type"] == "content_block_delta":
            deltas.append(at)
            text.append(event["delta"].get("text") or event["delta"].get("partial_json", ""))
        elif event["type"] == "message_start":
            usage.update(event["message"]["usage"])
        elif event["type"] == "message_delta":
            usage.update(event.get("usage", {}))
            stop_reason = event["delta"].get("stop_reason")
        elif event["type"] == "error":
            errors.append(event["error"])
    gaps = [b - a for a, b in pairwise(deltas)]
    public = "".join(text)
    return {
        "message_start_s": first.get("message_start"),
        "ttft_public_s": deltas[0] if deltas else None,
        "total_s": events[-1][0] if events else None,
        "public_deltas": len(deltas),
        "public_intertoken_median_s": statistics.median(gaps) if gaps else None,
        "public_intertoken_p90_s": quantile(gaps, 0.9),
        "public_decode_window_s": deltas[-1] - deltas[0] if len(deltas) > 1 else None,
        "input_tokens": prompt_tokens(usage),
        "output_tokens": usage.get("output_tokens"),
        "stop_reason": stop_reason,
        "public_sha256": hashlib.sha256(public.encode()).hexdigest(),
        "public_chars": len(public),
        "errors": errors,
    }, public


def prompt_tokens(usage: Json) -> int | None:
    """Return the tokens of the whole prompt, which `usage` splits by whether they were cached."""
    if "input_tokens" not in usage:
        return None
    return usage["input_tokens"] + usage.get("cache_read_input_tokens", 0)


def quantile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    return ordered[min(len(ordered) - 1, int(q * len(ordered)))]


def measure(base: str, log: ServerLog, case: Json, content: str, args: argparse.Namespace) -> Json:
    payload = {
        "model": MODEL,
        "max_tokens": args.max_tokens,
        "temperature": 0,
        "stream": True,
        "output_config": {"effort": args.effort},
        "messages": [{"role": "user", "content": content}],
    }
    log.mark()
    events = stream(base, payload, args.timeout)
    record, public = summarize_events(events)
    record.update(case)
    record["prompt_sha256"] = hashlib.sha256(content.encode()).hexdigest()
    record["public_text"] = public
    server = log.wait_for_completion(record["input_tokens"])
    record["server"] = server
    if server:
        prefill_tokens = server["input_tokens"] - server["reused_prompt_tokens"]
        record["reused_prompt_tokens"] = server["reused_prompt_tokens"]
        record["prefill_tokens"] = prefill_tokens
        record["prefill_s"] = server["prefill_seconds"]
        record["prefill_tokens_per_second"] = prefill_tokens / server["prefill_seconds"]
        record["decode_tokens_per_second"] = server["decode_tokens_per_second"]
        record["private_tokens_estimate"] = max(
            0, server["output_tokens"] - record["public_deltas"]
        )
    print(
        f"  {case['scenario']:<5} {case.get('role', ''):<5} target={case['target_tokens']:>5} "
        f"trial={case['trial']} in={record['input_tokens']} out={record['output_tokens']} "
        f"ttft={fmt(record['ttft_public_s'])}s total={fmt(record['total_s'])}s "
        f"prefill={fmt(record.get('prefill_tokens_per_second'))}tok/s "
        f"decode={fmt(record.get('decode_tokens_per_second'))}tok/s",
        file=sys.stderr,
    )
    return record


def fmt(value: float | None) -> str:
    return "-" if value is None else f"{value:.3f}"


def run(args: argparse.Namespace) -> int:
    base = args.base.rstrip("/")
    with urllib.request.urlopen(base + "/health", timeout=10) as response:
        assert json.load(response)["status"] == "ok"
    log = ServerLog(args.server_log)
    lengths = [int(x) for x in args.lengths.split(",")]
    requests: list[Json] = []
    # Untimed: first-use costs (cuBLASLt heuristics, allocator growth) stay out of the trials.
    warmup = notes(f"{args.seed}:warmup", 32) + "\n\n" + TASK
    measure(base, log, {"scenario": "warmup", "target_tokens": 0, "trial": 0}, warmup, args)
    for trial in range(args.trials):
        for target in lengths:
            content, _ = calibrate(
                base, f"{args.seed}:cold:{target}:{trial}", target, TASK, args.effort
            )
            requests.append(
                measure(
                    base,
                    log,
                    {"scenario": "cold", "target_tokens": target, "trial": trial},
                    content,
                    args,
                )
            )
        if args.warm_tokens:
            document, _ = calibrate(
                base,
                f"{args.seed}:warm:{args.warm_tokens}:{trial}",
                args.warm_tokens,
                WARM_QUESTIONS[0],
                args.effort,
            )
            document = document.rsplit("\n\n", 1)[0]
            for role, question in zip(("prime", "warm"), WARM_QUESTIONS, strict=True):
                requests.append(
                    measure(
                        base,
                        log,
                        {
                            "scenario": "warm",
                            "role": role,
                            "target_tokens": args.warm_tokens,
                            "trial": trial,
                        },
                        document + "\n\n" + question,
                        args,
                    )
                )
    result: Json = {
        "schema": SCHEMA,
        "label": args.label,
        "commit": args.commit or git_head(),
        "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "config": {
            "base": base,
            "lengths": lengths,
            "warm_tokens": args.warm_tokens,
            "trials": args.trials,
            "max_tokens": args.max_tokens,
            "effort": args.effort,
            "seed": args.seed,
            "server_log": bool(args.server_log),
        },
        "host": {"python": platform.python_version(), "gpu": gpu_info()},
        "requests": requests,
    }
    result["summary"] = summarize(requests)
    result["warnings"] = warnings(result)
    out = pathlib.Path(args.out or ROOT / "artifacts/bench" / f"{args.label}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    out.with_suffix(".md").write_text(report(result))
    print(report(result))
    print(f"raw results: {out}", file=sys.stderr)
    return 0 if not any(r["errors"] for r in requests) else 1


def git_head() -> str | None:
    try:
        return subprocess.run(
            ["git", "-C", str(ROOT), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def gpu_info() -> str | None:
    try:
        return subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,clocks.max.sm,power.limit",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            timeout=10,
            check=False,
        ).stdout.strip()
    except (OSError, subprocess.TimeoutExpired):
        return None


def group_key(record: Json) -> str:
    return f"{record['scenario']}:{record['target_tokens']}"


def summarize(requests: list[Json]) -> Json:
    groups: dict[str, list[Json]] = {}
    for record in requests:
        if record.get("role") == "prime":
            continue
        groups.setdefault(group_key(record), []).append(record)
    summary: Json = {}
    for key, records in groups.items():
        entry: Json = {"trials": len(records)}
        for metric in [
            *METRICS,
            "input_tokens",
            "output_tokens",
            "prefill_tokens",
            "reused_prompt_tokens",
            "prefill_s",
            "public_intertoken_median_s",
            "private_tokens_estimate",
        ]:
            values = [r[metric] for r in records if r.get(metric) is not None]
            if values:
                entry[metric] = {
                    "median": statistics.median(values),
                    "min": min(values),
                    "max": max(values),
                }
        summary[key] = entry
    return summary


def warnings(result: Json) -> list[str]:
    found: list[str] = []
    if not result["config"]["server_log"]:
        found.append(
            "no server log: prefill and decode rates are unavailable; "
            "only client timings are compared"
        )
    for record in result["requests"]:
        where = f"{record['scenario']} target={record['target_tokens']} trial={record['trial']}"
        if record["errors"]:
            found.append(f"{where}: server error {record['errors']}")
        if result["config"]["server_log"] and not record.get("server"):
            found.append(f"{where}: no matching 'request completed' log line")
        if (
            record["scenario"] == "warm"
            and record.get("role") == "warm"
            and record.get("server")
            and record["reused_prompt_tokens"] < 0.8 * record["target_tokens"]
        ):
            found.append(
                f"{where}: reused only {record['reused_prompt_tokens']} tokens; "
                "warm prefix was evicted"
            )
        if record["ttft_public_s"] is None:
            found.append(f"{where}: no public text; the output budget went to private reasoning")
        if record["stop_reason"] != "max_tokens":
            found.append(f"{where}: stopped by {record['stop_reason']} before the output budget")
    return found


def median(entry: Json, metric: str, digits: int = 2) -> str:
    value = entry.get(metric)
    return "-" if value is None else f"{value['median']:.{digits}f}"


def report(result: Json) -> str:
    lines = [
        f"# Benchmark {result['label']}",
        "",
        f"Commit `{result['commit']}`, started {result['started']}, GPU {result['host']['gpu']}",
        "",
        "Config: " + ", ".join(f"{k}={v}" for k, v in result["config"].items() if k != "base"),
        "",
        (
            "| Case | Trials | Input | Reused | Output | Prefill tok/s | Decode tok/s "
            "| TTFT public s | Total s |"
        ),
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for key, entry in result["summary"].items():
        lines.append(
            f"| {key} | {entry['trials']} | {median(entry, 'input_tokens', 0)} "
            f"| {median(entry, 'reused_prompt_tokens', 0)} | {median(entry, 'output_tokens', 0)} "
            f"| {median(entry, 'prefill_tokens_per_second')} "
            f"| {median(entry, 'decode_tokens_per_second')} "
            f"| {median(entry, 'ttft_public_s', 3)} | {median(entry, 'total_s', 3)} |"
        )
    lines += [
        "",
        (
            "Medians across trials. Output tokens include private reasoning; "
            "TTFT is to the first public delta."
        ),
        "Prefill and decode rates come from the server log.",
    ]
    if result["warnings"]:
        lines += ["", "Warnings:", "", *(f"- {w}" for w in result["warnings"])]
    return "\n".join(lines) + "\n"


def spread(entry: Json, metric: str) -> float:
    value = entry.get(metric)
    if not value or not value["median"]:
        return 0.0
    return (value["max"] - value["min"]) / abs(value["median"])


def options(result: Json) -> Json:
    return {k: v for k, v in result["config"].items() if k != "base"}


def key_for(record: Json) -> tuple[str, str | None, int]:
    return group_key(record), record.get("role"), record["trial"]


def request_faults(baseline: Json, candidate: Json) -> list[str]:
    """Return why the two runs' requests are not comparable or their greedy output differs."""
    faults = [
        f"{name} {group_key(record)} trial {record['trial']}: server error"
        for name, result in (("baseline", baseline), ("candidate", candidate))
        for record in result["requests"]
        if record["errors"]
    ]
    base_requests = {key_for(r): r for r in baseline["requests"]}
    if list(map(key_for, baseline["requests"])) != list(map(key_for, candidate["requests"])):
        faults.append("trial sets differ")
    for record in candidate["requests"]:
        key = key_for(record)
        other = base_requests.get(key)
        label = f"{key[0]}{':' + key[1] if key[1] else ''} trial {key[2]}"
        if other is None:
            faults.append(f"{label}: missing from baseline")
            continue
        if record["prompt_sha256"] != other["prompt_sha256"]:
            faults.append(f"{label}: prompts differ; runs are not comparable")
            continue
        for field in ("input_tokens", "output_tokens", "stop_reason", "public_sha256"):
            if record[field] != other[field]:
                faults.append(
                    f"{label}: greedy output changed ({field} {other[field]} -> {record[field]})"
                )
                break
    return faults


def compare_metrics(baseline: Json, candidate: Json, tolerance: float) -> list[Json]:
    rows: list[Json] = []
    for key, base_entry in baseline["summary"].items():
        cand_entry = candidate["summary"].get(key)
        if not cand_entry:
            continue
        for metric, higher in METRICS.items():
            if metric not in base_entry or metric not in cand_entry:
                continue
            before, after = base_entry[metric]["median"], cand_entry[metric]["median"]
            change = (after - before) / before if before else 0.0
            gain = change if higher else -change
            noise = max(tolerance, spread(base_entry, metric), spread(cand_entry, metric))
            status = "better" if gain > noise else "worse" if gain < -noise else "same"
            rows.append(
                {
                    "case": key,
                    "metric": metric,
                    "baseline": before,
                    "candidate": after,
                    "change": change,
                    "noise": noise,
                    "status": status,
                }
            )
    return rows


def compare(baseline: Json, candidate: Json, tolerance: float, primary: set[str]) -> Json:
    """Return a deterministic verdict, REJECT, NO-GAIN or ACCEPT, with the reasons behind it."""
    reasons: list[str] = []
    if options(baseline) != options(candidate):
        reasons.append("configs differ; rerun both with the same options")
    reasons += request_faults(baseline, candidate)
    improved: list[str] = []
    rows = compare_metrics(baseline, candidate, tolerance)
    for row in rows:
        name, change = f"{row['case']} {row['metric']}", f"{row['change']:+.1%}"
        if row["status"] == "worse":
            reasons.append(f"{name} regressed {change} (noise band {row['noise']:.1%})")
        elif row["status"] == "better" and row["metric"] in primary:
            improved.append(f"{name} {change}")
    verdict = "REJECT" if reasons else "ACCEPT" if improved else "NO-GAIN"
    return {"verdict": verdict, "reasons": reasons, "improved": improved, "rows": rows}


def compare_report(baseline: Json, candidate: Json, outcome: Json) -> str:
    lines = [
        f"# {candidate['label']} vs {baseline['label']}: {outcome['verdict']}",
        "",
        f"Baseline `{baseline['commit']}`, candidate `{candidate['commit']}`",
        "",
        "| Case | Metric | Baseline | Candidate | Change | Noise band | Status |",
        "| --- | --- | ---: | ---: | ---: | ---: | --- |",
    ]
    lines += [
        f"| {row['case']} | {row['metric']} | {row['baseline']:.3f} | {row['candidate']:.3f} "
        f"| {row['change']:+.1%} | {row['noise']:.1%} | {row['status']} |"
        for row in outcome["rows"]
    ]
    if outcome["reasons"]:
        lines += ["", "Rejected because:", "", *(f"- {r}" for r in outcome["reasons"])]
    if outcome["improved"]:
        lines += ["", "Improved primary metrics:", "", *(f"- {r}" for r in outcome["improved"])]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="benchmark a running server")
    r.add_argument("--base", default="http://127.0.0.1:8001")
    r.add_argument("--label", required=True)
    r.add_argument("--commit", help="engine commit being served (defaults to this checkout's HEAD)")
    r.add_argument(
        "--server-log", help="file receiving the server's stderr, for prefill/decode timings"
    )
    r.add_argument("--out", help="raw JSON path (default artifacts/bench/<label>.json)")
    r.add_argument("--lengths", default="128,512,2048", help="cold prompt input-token targets")
    r.add_argument("--warm-tokens", type=int, default=1024, help="shared prefix for the warm case")
    r.add_argument("--trials", type=int, default=3)
    r.add_argument("--max-tokens", type=int, default=128)
    r.add_argument("--effort", default="low")
    r.add_argument("--seed", default="glimmer-bench-v1")
    r.add_argument("--timeout", type=float, default=900)
    c = sub.add_parser("compare", help="judge a candidate run against a baseline run")
    c.add_argument("baseline")
    c.add_argument("candidate")
    c.add_argument(
        "--tolerance", type=float, default=0.03, help="minimum relative change treated as real"
    )
    c.add_argument(
        "--primary",
        default="prefill_tokens_per_second,decode_tokens_per_second,ttft_public_s",
        help="metrics whose improvement makes a candidate worth accepting",
    )
    c.add_argument("--out", help="markdown verdict path")
    args = parser.parse_args(argv)
    if args.command == "run":
        return run(args)
    baseline = json.loads(pathlib.Path(args.baseline).read_text())
    candidate = json.loads(pathlib.Path(args.candidate).read_text())
    outcome = compare(baseline, candidate, args.tolerance, set(args.primary.split(",")))
    text = compare_report(baseline, candidate, outcome)
    if args.out:
        pathlib.Path(args.out).write_text(text)
    print(text)
    return 0 if outcome["verdict"] == "ACCEPT" else 2 if outcome["verdict"] == "NO-GAIN" else 1


if __name__ == "__main__":
    sys.exit(main())
