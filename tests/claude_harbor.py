"""Run Claude Code on two local ctxctl Harbor tasks and grade each patch in a fresh container."""

import argparse
import json
import subprocess
import sys
import tempfile
import time
import tomllib
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from claude_code import ROOT, Arg, bridge, client_args

type Json = dict[str, Any]

TASKS = ("termenv-preserve-ansi-resets", "sqlfmt-create-table-ddl-formatting")
TOOLS = "Read,Edit,Write,Bash,Glob,Grep"


def docker(*args: Arg) -> bytes:
    return subprocess.check_output(["docker", *args])


@contextmanager
def container(spec: Json, *options: str) -> Generator[str]:
    env = spec["environment"]
    image = env["docker_image"]
    if not image.startswith("public.ecr.aws/d3j8x8q7/swe-bench-202605:"):
        raise ValueError("expected a local SWE-bench 202605 task image")
    # fmt: off
    cid = docker(
        "run", "--rm", "-d", "--pull=never", "--network=none", "--cap-drop=ALL",
        "--security-opt=no-new-privileges", f"--cpus={env['cpus']}",
        f"--memory={env['memory_mb']}m", "--pids-limit=512",
        "-w", "/app", *options, image, "sleep", "infinity",
    ).decode().strip()
    # fmt: on
    try:
        yield cid
    finally:
        docker("rm", "-f", cid)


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
                "-e", f"OUTSHINE_EFFORT={args.effort}",
            ) as cid:
                # fmt: on
                docker("exec", cid, "git", "config", "user.name", "Benchmark")
                docker("exec", cid, "git", "config", "user.email", "benchmark@localhost")
                docker("exec", "-d", cid, "python3", "/opt/forward.py")
                yield cid


def run_client(args: argparse.Namespace, task: Path, out: Path, spec: Json) -> Json:
    base = spec["metadata"]["base_commit_hash"]
    with project(args, spec) as cid:
        if docker("exec", cid, "git", "rev-parse", "HEAD").decode().strip() != base:
            raise RuntimeError("task image does not match base commit")
        # fmt: off
        command = [
            "docker", "exec", cid,
            "bash", "-c", 'export PATH="/opt:$PATH"; exec outshine-code claude "$@"', "client",
            "-p", (task / "instruction.md").read_text(), "--strict-mcp-config",
            "--setting-sources", "", "--no-session-persistence", "--max-turns", str(args.turns),
            "--tools", TOOLS, "--allowedTools", TOOLS,
            "--output-format", "stream-json", "--verbose",
        ]
        # fmt: on
        start = time.monotonic()
        with (out / "events.jsonl").open("w") as log, (out / "stderr.log").open("w") as err:
            result = subprocess.run(
                command,
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=err,
                timeout=spec["agent"]["timeout_sec"],
                check=False,
            )
        elapsed = time.monotonic() - start
        patch = docker("exec", cid, "git", "diff", "--binary", base, "HEAD")
        (out / "model.patch").write_bytes(patch)
        (out / "status.txt").write_bytes(docker("exec", cid, "git", "status", "--short"))
        return {"seconds": round(elapsed, 2), "exit": result.returncode, "patch_bytes": len(patch)}


def summarize(events: Path) -> Json:
    peak = 0
    summary: Json = {}
    with events.open() as lines:
        for line in lines:
            event = json.loads(line)
            if event["type"] == "system" and event["subtype"] == "init":
                summary["client_version"] = event.get("claude_code_version")
                summary["model"] = event["model"]
            elif event["type"] == "assistant":
                usage = event["message"].get("usage", {})
                peak = max(peak, usage.get("input_tokens", 0))
            elif event["type"] == "result":
                summary.update(
                    stop=event["subtype"],
                    turns=event.get("num_turns"),
                    output_tokens=event.get("usage", {}).get("output_tokens", 0),
                )
    return {"peak_input_tokens": peak, **summary}


def grade(task: Path, out: Path, spec: Json) -> Json:
    with container(spec) as cid:
        docker("exec", cid, "mkdir", "-p", "/logs/artifacts", "/logs/verifier")
        docker("cp", task / "tests", f"{cid}:/tests")
        docker("cp", out / "model.patch", f"{cid}:/logs/artifacts/model.patch")
        with (out / "verify.log").open("w") as log:
            subprocess.run(
                ["docker", "exec", cid, "bash", "/tests/test.sh"],
                stdout=log,
                stderr=subprocess.STDOUT,
                timeout=spec["verifier"]["timeout_sec"],
                check=False,
            )
        docker("cp", f"{cid}:/logs/verifier", out / "verifier")
    return json.loads((out / "verifier/reward.json").read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--dataset", type=Path, default=Path.home() / ".local/state/ctxctl/harbor-datasets/hard12"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="new directory for patches and logs"
    )
    parser.add_argument("--task", choices=TASKS, action="append")
    parser.add_argument("--effort", choices=("low", "medium", "high"), required=True)
    parser.add_argument("--turns", type=int, default=100)
    args = client_args(parser)
    if args.turns < 1:
        parser.error("--turns must be positive")
    args.output.mkdir(parents=True, exist_ok=False)
    for name in args.task or TASKS:
        task = args.dataset / name
        spec = tomllib.loads((task / "task.toml").read_text())
        out = args.output / name
        out.mkdir()
        report: Json = {"task": name, "effort": args.effort, "max_turns": args.turns}
        report.update(run_client(args, task, out, spec))
        report.update(summarize(out / "events.jsonl"))
        report.update(grade(task, out, spec))
        (out / "result.json").write_text(json.dumps(report, indent=2) + "\n")
        sys.stdout.write(json.dumps(report) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
