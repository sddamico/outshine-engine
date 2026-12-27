r"""Run Claude Code on coding tasks in Harbor's format and grade each patch in a fresh container.

  python3 tests/claude_harbor.py check --dataset deep-swe/tasks --output artifacts/check
  python3 tests/claude_harbor.py run --dataset deep-swe/tasks --output artifacts/outshine \
      --engine outshine --effort high

`check` needs no model: the reference solution of a task has to be graded 1 and an empty patch 0.
`run` lets Claude Code work on every task against the server on --port. Each attempt has a directory
with a result.json. The same command goes on after an interruption: it keeps the attempts that have
a grade and repeats those that failed for another reason than the patch, which have an `error`.
tests/harbor_compare.py compares two runs.
"""

import argparse
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import tomllib
import urllib.request
from collections.abc import Callable, Generator
from concurrent.futures import ThreadPoolExecutor, as_completed
from contextlib import contextmanager
from functools import partial
from itertools import pairwise
from pathlib import Path
from typing import Any, NamedTuple

from claude_code import ROOT, Arg, add_client_args, bridge, native_client

type Json = dict[str, Any]

IMAGES = "public.ecr.aws/d3j8x8q7/swe-bench-202605:"
LABEL = f"claude-harbor={os.getpid()}"
TOOLS = "Read,Edit,Write,Bash,Glob,Grep"
# What can go wrong with an attempt apart from its patch.
INFRASTRUCTURE = (OSError, RuntimeError, ValueError, LookupError, subprocess.SubprocessError)


class Attempt(NamedTuple):
    task: Path
    name: str
    # Writes model.patch into a directory and returns what to report about it.
    solve: Callable[[Path, Json], Json]


def docker(*args: Arg) -> bytes:
    return subprocess.run(["docker", *args], check=True, capture_output=True).stdout


def remove(cid: str) -> None:
    subprocess.run(["docker", "rm", "-f", cid], check=False, capture_output=True)


def wait_for_memory(gigabytes: int) -> None:
    """Wait until other programs have left this much memory available."""
    while True:
        lines = Path("/proc/meminfo").read_text().splitlines()
        available = next(int(line.split()[1]) for line in lines if line.startswith("MemAvailable"))
        if available >= gigabytes << 20:
            return
        time.sleep(5)


@contextmanager
def container(spec: Json, *options: str) -> Generator[str]:
    env = spec["environment"]
    image = env["docker_image"]
    if not image.startswith(IMAGES):
        raise ValueError(f"expected a task image from {IMAGES}")
    # fmt: off
    cid = docker(
        "run", "--rm", "-d", "--pull=never", "--network=none", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", f"--cpus={env['cpus']}",
        f"--memory={env['memory_mb']}m", "--pids-limit=512", f"--label={LABEL}",
        "-w", "/app", *options, image, "sleep", "infinity",
    ).decode().strip()
    # fmt: on
    try:
        yield cid
    finally:
        remove(cid)


@contextmanager
def project(args: argparse.Namespace, spec: Json) -> Generator[str]:
    with tempfile.TemporaryDirectory() as tmp:
        socket = Path(tmp) / "messages"
        with bridge(socket, args.port):
            # The container UID differs from the host UID. The socket's
            # parent stays private on the host.
            socket.chmod(0o666)
            # fmt: off
            with container(
                spec,
                "-v", f"{socket}:/run/glimmer-api:ro",
                "-v", f"{args.claude}:/opt/claude:ro",
                "-v", f"{ROOT}/tools/outshine-code:/opt/outshine-code:ro",
                "-v", f"{ROOT}/tests/claude_forward.py:/opt/forward.py:ro",
                "-e", "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1",
                # A faster model would look at a background command more often before it ends.
                "-e", "CLAUDE_CODE_DISABLE_BACKGROUND_TASKS=1",
                # Engines differ in whether the model sees the placeholder tool that this would add.
                "-e", "ENABLE_TOOL_SEARCH=false",
                "-e", f"OUTSHINE_CONTEXT={args.context}",
                "-e", f"OUTSHINE_EFFORT={args.effort}",
            ) as cid:
                # fmt: on
                docker("exec", cid, "git", "config", "user.name", "Benchmark")
                docker("exec", cid, "git", "config", "user.email", "benchmark@localhost")
                docker("exec", "-d", cid, "python3", "/opt/forward.py")
                yield cid


def save_patch(cid: str, out: Path, spec: Json) -> int:
    """Write what was committed since the task's base commit, which is all that counts."""
    base = spec["metadata"]["base_commit_hash"]
    patch = docker("exec", cid, "git", "diff", "--binary", base, "HEAD")
    (out / "model.patch").write_bytes(patch)
    (out / "status.txt").write_bytes(docker("exec", cid, "git", "status", "--short"))
    return len(patch)


def failed_requests(marks: list[str]) -> int:
    """Count the replies that broke off and the requests that the client says it repeats.

    It reports only some of the broken replies, and those count once.
    """
    ends = ("message_delta", "api_retry")
    marks = [mark for mark in marks if mark in ("message_start", *ends)]
    return sum(
        mark == "api_retry" or (mark == "message_start" and following not in ends)
        for mark, following in pairwise([*marks, ""])
    )


def follow(client: subprocess.Popen[str], events: Path, limit: int) -> Json:
    """Log the client's events and stop it once its replies have more than `limit` tokens."""
    session: Json = {"stop": None, "requests": 0, "output_tokens": 0}
    prompts: list[int] = []
    marks: list[str] = []
    assert client.stdout
    with events.open("w") as log:
        for line in client.stdout:
            event = json.loads(line)
            if event["type"] == "stream_event":
                # Only these events tell the tokens of a whole reply, and that one broke off.
                marks.append(event["event"]["type"])
                if event["event"]["type"] == "message_delta":
                    session["requests"] += 1
                    session["output_tokens"] += event["event"]["usage"]["output_tokens"]
                if session["output_tokens"] > limit:
                    session["stop"] = "max_output_tokens"
                    client.kill()
                    break
                continue
            log.write(line)
            if event["type"] == "system":
                marks.append(event["subtype"])
            elif event["type"] == "assistant":
                usage = event["message"]["usage"].items()
                prompts.append(sum(n or 0 for name, n in usage if name.endswith("input_tokens")))
            elif event["type"] == "result":
                session["stop"] = event["terminal_reason"]
                if session["stop"] == "api_error":
                    raise RuntimeError(event["result"])
    if not session["stop"]:
        raise RuntimeError("Claude Code ended without a result")
    return {
        **session,
        "retries": failed_requests(marks),
        "first_prompt": prompts[0],
        "longest_prompt": max(prompts),
    }


def run_client(args: argparse.Namespace, task: Path, out: Path, spec: Json) -> Json:
    # A server that is gone fails the attempt now instead of after the client's retries.
    with urllib.request.urlopen(f"http://127.0.0.1:{args.port}/v1/models", timeout=30):
        pass
    with project(args, spec) as cid:
        base = spec["metadata"]["base_commit_hash"]
        # Some tasks abbreviate the hash.
        if not docker("exec", cid, "git", "rev-parse", "HEAD").decode().startswith(base):
            raise RuntimeError("task image does not match base commit")
        # fmt: off
        command = [
            "docker", "exec", "-i", cid,
            "bash", "-c", 'export PATH="/opt:$PATH"; exec outshine-code claude "$@"', "client",
            "-p", "--strict-mcp-config",
            "--setting-sources", "", "--no-session-persistence", "--max-turns", str(args.turns),
            "--tools", TOOLS, "--allowedTools", TOOLS,
            "--output-format", "stream-json", "--verbose", "--include-partial-messages",
        ]
        # fmt: on
        start = time.monotonic()
        with (
            (task / "instruction.md").open() as instruction,
            (out / "stderr.log").open("w") as err,
            subprocess.Popen(
                command, stdin=instruction, stdout=subprocess.PIPE, stderr=err, text=True
            ) as client,
        ):
            # Nothing but a hang takes this long: turns and tokens are what limits an attempt.
            timer = threading.Timer(args.hang_hours * 3600, client.kill)
            timer.start()
            try:
                session = follow(client, out / "events.jsonl", args.output_tokens)
            finally:
                timer.cancel()
                client.kill()
        seconds = round(time.monotonic() - start, 2)
        return {**session, "seconds": seconds, "patch_bytes": save_patch(cid, out, spec)}


def run_reference(task: Path, out: Path, spec: Json) -> Json:
    with container(spec) as cid:
        docker("cp", task / "solution", f"{cid}:/solution")
        docker("exec", cid, "bash", "/solution/solve.sh")
        return {"patch_bytes": save_patch(cid, out, spec)}


def run_nothing(out: Path, _spec: Json) -> Json:
    (out / "model.patch").touch()
    return {"patch_bytes": 0}


def grade(task: Path, out: Path, spec: Json) -> Json:
    shutil.rmtree(out / "verifier", ignore_errors=True)
    start = time.monotonic()
    with container(spec) as cid:
        docker("exec", cid, "mkdir", "-p", "/logs/artifacts", "/logs/verifier")
        docker("cp", task / "tests", f"{cid}:/tests")
        docker("cp", out / "model.patch", f"{cid}:/logs/artifacts/model.patch")
        with (out / "verify.log").open("w") as log:
            subprocess.run(
                ["docker", "exec", cid, "nice", "-n", "10", "bash", "/tests/test.sh"],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=spec["verifier"]["timeout_sec"],
                check=False,
            )
        docker("cp", f"{cid}:/logs/verifier", out / "verifier")
    reward = json.loads((out / "verifier/reward.json").read_text())
    return {**reward, "grading_seconds": round(time.monotonic() - start, 2)}


def read_json(path: Path) -> Json:
    return json.loads(path.read_text()) if path.exists() else {}


def write_json(path: Path, value: Json) -> None:
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value, indent=2) + "\n")
    part.replace(path)


class Runner:
    """Works on attempts side by side, with a limit each for those that solve and that grade."""

    def __init__(self, args: argparse.Namespace) -> None:
        self.output: Path = args.output
        self.reserve: int = args.reserve_gb
        self.solving = threading.Semaphore(args.jobs)
        self.grading = threading.Semaphore(args.graders)
        self.workers: int = args.jobs + args.graders

    def attempt(self, attempt: Attempt) -> Json:
        out = self.output / attempt.task.name / attempt.name
        result = read_json(out / "result.json")
        if "reward" in result:
            return result
        spec = tomllib.loads((attempt.task / "task.toml").read_text())
        errors: list[str] = result.get("errors", [])
        report: Json = {"task": attempt.task.name, "attempt": attempt.name}
        try:
            # The patch survives a failure of the grader, which then only grades again.
            if not (session := read_json(out / "session.json")):
                with self.solving:
                    shutil.rmtree(out, ignore_errors=True)
                    out.mkdir(parents=True)
                    wait_for_memory(self.reserve)
                    session = attempt.solve(out, spec)
                write_json(out / "session.json", session)
            report.update(session)
            with self.grading:
                wait_for_memory(self.reserve)
                report.update(grade(attempt.task, out, spec))
        except INFRASTRUCTURE as error:
            detail = getattr(error, "stderr", None)
            report["error"] = f"{error} {detail.decode() if detail else ''}".strip()
            errors = [*errors, report["error"]]
        report["errors"] = errors
        write_json(out / "result.json", report)
        return report

    def run(self, attempts: list[Attempt]) -> list[Json]:
        results: list[Json] = []
        with ThreadPoolExecutor(self.workers) as pool:
            futures = [pool.submit(self.attempt, attempt) for attempt in attempts]
            try:
                for future in as_completed(futures):
                    results.append(future.result())
                    sys.stdout.write(json.dumps(results[-1]) + "\n")
                    sys.stdout.flush()
            except BaseException:
                pool.shutdown(wait=False, cancel_futures=True)
                # An attempt ends with an error once its container is gone. Those that waited for
                # their turn still start one.
                while any(future.running() for future in futures):
                    for cid in docker("ps", "-q", f"--filter=label={LABEL}").decode().split():
                        remove(cid)
                    time.sleep(0.5)
                raise
        return results


def find_tasks(args: argparse.Namespace) -> list[Path]:
    names: list[str] = args.task or []
    if args.tasks:
        lines = [line.partition("#")[0].strip() for line in args.tasks.read_text().splitlines()]
        names += [line for line in lines if line]
    if not names:
        names = sorted(path.parent.name for path in args.dataset.glob("*/task.toml"))
    return [args.dataset / name for name in names]


def keep_settings(output: Path, settings: Json) -> None:
    """Refuse to go on with a run under other settings than those it began with."""
    before = read_json(output / "run.json")
    if before and before != settings:
        raise SystemExit(f"{output} was run with other settings: {before}")
    output.mkdir(parents=True, exist_ok=True)
    write_json(output / "run.json", settings)


def check(args: argparse.Namespace) -> int:
    attempts = [
        attempt
        for task in find_tasks(args)
        for attempt in (
            Attempt(task, "reference", partial(run_reference, task)),
            Attempt(task, "empty", run_nothing),
        )
    ]
    expected = {"reference": 1, "empty": 0}
    results = Runner(args).run(attempts)
    bad = [r for r in results if r.get("reward") != expected[r["attempt"]]]
    for r in sorted(bad, key=lambda r: r["task"]):
        reason = r.get("error") or f"reward {r['reward']}"
        sys.stdout.write(f"unfit: {r['task']}, {r['attempt']} patch: {reason}\n")
    return bool(bad)


def run(args: argparse.Namespace) -> int:
    with args.claude.open("rb") as binary:
        client = hashlib.file_digest(binary, "sha256").hexdigest()
    settings = {
        "engine": args.engine,
        "client_sha256": client,
        "tools": TOOLS,
        "effort": args.effort,
        "context": args.context,
        "turns": args.turns,
        "output_tokens": args.output_tokens,
    }
    keep_settings(args.output, settings)
    # The first attempt at every task comes before the second at any, so a run cut short is even.
    attempts = [
        Attempt(task, str(repeat), partial(run_client, args, task))
        for repeat in range(1, args.repeats + 1)
        for task in find_tasks(args)
    ]
    failed = sum("error" in result for result in Runner(args).run(attempts))
    if failed:
        sys.stdout.write(f"{failed} attempts have no grade. The same command repeats them.\n")
    return bool(failed)


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--dataset", type=Path, required=True, help="directory of the tasks")
    common.add_argument("--output", type=Path, required=True, help="directory of the results")
    common.add_argument("--tasks", type=Path, help="file with the names of the tasks to run")
    common.add_argument("--task", action="append", help="name of a task to run")
    common.add_argument("--jobs", type=int, default=4, help="attempts solved at a time")
    common.add_argument("--graders", type=int, default=4, help="patches graded at a time")
    common.add_argument(
        "--reserve-gb", type=int, default=25, help="memory to leave to other programs"
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check", parents=[common], help="grade reference and empty patches")
    solve = commands.add_parser("run", parents=[common], help="run Claude Code on the tasks")
    solve.add_argument("--engine", required=True, help="what serves the model, for the report")
    solve.add_argument("--effort", choices=("low", "medium", "high"), required=True)
    solve.add_argument("--repeats", type=int, default=1, help="attempts at each task")
    solve.add_argument("--context", type=int, default=262_144)
    solve.add_argument("--turns", type=int, default=200)
    solve.add_argument(
        "--output-tokens", type=int, default=400_000, help="limit for all replies of an attempt"
    )
    solve.add_argument("--hang-hours", type=float, default=3)
    add_client_args(solve)
    args = parser.parse_args()
    signal.signal(signal.SIGTERM, signal.default_int_handler)
    if args.command == "check":
        sys.exit(check(args))
    args.claude = native_client(parser, args.claude)
    sys.exit(run(args))


if __name__ == "__main__":
    main()
