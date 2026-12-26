"""Exercise the installed Claude Code CLI against a running local coding server."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from collections.abc import Generator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any

type Arg = str | Path

ROOT = Path(__file__).resolve().parents[1]
UNIT_TEST = """import unittest
from units import square

class SquareTest(unittest.TestCase):
    def test_square(self):
        self.assertEqual(square(-3), 9)
        self.assertEqual(square(5), 25)
"""
TASK = (
    "The square function in units.py is broken. Read the file, fix the implementation "
    "with Edit, then run python3 -m unittest -v with Bash. Do not change the tests. "
    "Report the result."
)


@contextmanager
def bridge(socket: Path, port: int) -> Generator[None]:
    # Only the local Messages endpoint is reachable from the private network.
    with subprocess.Popen(
        ["socat", "-d0", f"UNIX-LISTEN:{socket},fork", f"TCP4:127.0.0.1:{port}"]
    ) as proxy:
        try:
            for _ in range(100):
                if socket.exists():
                    break
                if proxy.poll() is not None:
                    raise RuntimeError("socat exited before it bound the socket")
                time.sleep(0.02)
            else:
                raise TimeoutError("local bridge unavailable")
            yield
        finally:
            proxy.terminate()


def sandbox(root: Path, cli: Path, fff: Path | None = None) -> list[Arg]:
    # fmt: off
    return [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",  # noqa: S108 - a mount inside the sandbox
        "--bind", root / "work", "/work", "--chdir", "/work",
        "--bind", root / "home", "/home/test",
        "--ro-bind", cli, "/opt/claude",
        "--ro-bind", ROOT / "tools/outshine-code", "/opt/outshine-code",
        "--ro-bind", root / "api", "/run/api",
        *(["--ro-bind", fff, "/opt/fff-mcp"] if fff else []), "--",
    ]
    # fmt: on


def run(
    box: Sequence[Arg], *args: str, input_text: str | None = None, timeout: float = 180
) -> subprocess.CompletedProcess[str]:
    env = {
        "PATH": "/opt:/usr/bin:/bin",
        "HOME": "/home/test",
        "USER": "test",
        "SHELL": "/bin/bash",
        "LANG": "C.UTF-8",
        "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1",
    }
    for key in ("OUTSHINE_CONTEXT", "OUTSHINE_EFFORT"):
        if key in os.environ:
            env[key] = os.environ[key]
    return subprocess.run(
        [*box, *args],
        env=env,
        stdin=subprocess.DEVNULL if input_text is None else None,
        input=input_text,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def ask(
    box: Sequence[Arg],
    prompt: str,
    session: str | None = None,
    *,
    minimum_input: int = 0,
    fff: bool = False,
) -> tuple[str, str, list[str]]:
    allowed = "ToolSearch,Read,Edit,Bash(python3 -m unittest -v)"
    servers: list[str] = []
    if fff:
        box = [*box, "env", "ENABLE_TOOL_SEARCH=true"]
        allowed = "ToolSearch,mcp__fff__grep"
        config = {"mcpServers": {"fff": {"command": "/opt/fff-mcp"}}}
        servers = ["--mcp-config", json.dumps(config)]
    # fmt: off
    result = run(
        box, "bash", "-c",
        "socat TCP4-LISTEN:8001,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/run/api & "
        'exec outshine-code claude "$@"',
        "client", "-p", "--strict-mcp-config", *servers, "--setting-sources", "",
        "--max-turns", "8",
        "--allowedTools", allowed,
        "--output-format", "stream-json", "--verbose", "--include-partial-messages",
        *(["--resume", session] if session else []),
        input_text=prompt, timeout=5400 if minimum_input else 180,
    )
    # fmt: on
    if result.returncode:
        raise RuntimeError(result.stderr[-800:] + result.stdout[-1500:])
    events = [json.loads(line) for line in result.stdout.splitlines()]
    result = events[-1]
    assert result["type"] == "result" and result["subtype"] == "success", result
    assert not result["permission_denials"], result["permission_denials"]
    assert session is None or result["session_id"] == session
    stream = [e["event"] for e in events if e["type"] == "stream_event"]
    assert stream[0]["type"] == "message_start" and stream[-1]["type"] == "message_stop"
    stops = [e["delta"]["stop_reason"] for e in stream if e["type"] == "message_delta"]
    assert stops[-1] == "end_turn", stops
    inputs = [e["message"]["usage"]["input_tokens"] for e in stream if e["type"] == "message_start"]
    assert min(inputs) >= minimum_input, inputs
    calls: dict[str, str] = {}
    results: dict[str, Any] = {}
    for event in events:
        if event["type"] not in ("assistant", "user"):
            continue
        for block in event["message"]["content"]:
            if block["type"] == "tool_use":
                calls[block["id"]] = block["name"]
            if block["type"] == "tool_result":
                assert not block.get("is_error"), block
                results[block["tool_use_id"]] = block["content"]
    assert calls.keys() == results.keys(), (calls.keys(), results.keys())
    assert ("tool_use" in stops) == bool(calls), stops
    report: dict[str, Any] = {
        "ms": result["duration_ms"],
        "input_tokens": inputs,
        "stops": stops,
        "calls": list(calls.values()),
        "answer": result["result"],
    }
    json.dump(report, sys.stdout)
    sys.stdout.write("\n")
    return result["session_id"], report["answer"], list(calls.values())


def add_client_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8001")))
    parser.add_argument("--claude", type=Path, help="path to the native Claude Code binary")


def native_client(parser: argparse.ArgumentParser, chosen: Path | None) -> Path:
    cli = chosen or Path.home() / ".local/bin/claude"
    if not chosen and not cli.exists() and (found := shutil.which("claude")):
        cli = Path(found)
    if not cli.is_file():
        parser.error("provide a native Claude Code binary with --claude")
    return cli.resolve()


def page_table(start: int, count: int) -> str:
    # Each entry costs 14 Glimmer tokens. The page numbers never overlap the queried definitions.
    return "".join(f"const PAGE_{i}: u64 = {i * 4096};\n" for i in range(start, start + count))


def long_context(box: Sequence[Arg], work: Path, *, native: bool) -> None:
    # Send the snapshot on stdin so even the longest prompt fits through execve.
    revision = "9928cc9"
    files = subprocess.check_output(
        ["git", "ls-tree", "--name-only", "-r", revision, "src", "kernels"], cwd=ROOT, text=True
    ).splitlines()
    parts = ["Use the following source snapshot as reference material. The task follows the code."]
    minimum = 1_000_000 if native else 130_000
    entries = 30_550  # Two tables add 855,400 tokens to the 145K session.
    if native:
        parts.extend(["File pages_a.rs", page_table(100_000, entries)])
    for path in files:
        parts.append(f"File {path}")
        parts.append(
            subprocess.check_output(["git", "show", f"{revision}:{path}"], cwd=ROOT, text=True)
        )
    if native:
        parts.extend(["File pages_b.rs", page_table(100_000 + entries, entries)])
    parts.append(
        "Read limits.py and use Edit to synchronize both constants with the source snapshot above. "
        "Use attention_max_atomic_heads from kernels/engine.cu and steps_per_stage from "
        "kernels/verify_lane.cuh. Use integer literals. Nothing else needs to change."
    )
    (work / "limits.py").write_text("attention_max_atomic_heads = 0\nsteps_per_stage = 0\n")
    session, _, calls = ask(box, "\n".join(parts), minimum_input=minimum)
    assert {"Read", "Edit"} <= set(calls), calls
    run(
        box,
        "python3",
        "-c",
        "import limits; "
        "assert limits.attention_max_atomic_heads == 256 and limits.steps_per_stage == 13",
    ).check_returncode()
    _, answer, calls = ask(
        box,
        "From the same source snapshot, how many bytes is DECODE_CACHE_HEADROOM in src/model.rs? "
        "Without tools, reply with only the decimal number.",
        session,
        minimum_input=minimum,
    )
    assert not calls and answer.strip().replace(",", "") == str(1 << 30), answer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--image", action="store_true", help="also test Read with artifacts/shapes.png"
    )
    parser.add_argument(
        "--fff", action="store_true", help="also load and call the installed fff-mcp"
    )
    length = parser.add_mutually_exclusive_group()
    length.add_argument(
        "--long", action="store_true", help="also edit from a pinned source snapshot"
    )
    length.add_argument(
        "--native", action="store_true", help="pad the snapshot past one million input tokens"
    )
    add_client_args(parser)
    args = parser.parse_args()
    args.claude = native_client(parser, args.claude)
    fff = shutil.which("fff-mcp") if args.fff else None
    if args.fff and not fff:
        parser.error("--fff requires fff-mcp on PATH")
    if args.native and os.getenv("OUTSHINE_CONTEXT") != "1048576":
        parser.error("--native requires OUTSHINE_CONTEXT=1048576 for both client and server")
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        work = root / "work"
        work.mkdir()
        (root / "home").mkdir()
        (work / "units.py").write_text("def square(n):\n    return n + n\n")
        (work / "test_units.py").write_text(UNIT_TEST)
        if args.image:
            shutil.copyfile(ROOT / "artifacts/shapes.png", work / "shapes.png")
        with bridge(root / "api", args.port):
            box = sandbox(root, args.claude, Path(fff).resolve() if fff else None)
            run(box, "git", "init", "-q").check_returncode()
            session, _, calls = ask(box, TASK)
            assert {"Read", "Edit", "Bash"} <= set(calls), calls
            assert run(box, "cat", "test_units.py").stdout == UNIT_TEST
            test = run(box, "python3", "-m", "unittest", "-v")
            assert test.returncode == 0 and "test_square" in test.stderr, test.stderr
            _, original, calls = ask(
                box,
                "Without using tools, reply with just the exact original return statement "
                "before your change.",
                session,
            )
            assert "return n + n" in original and not calls, original
            _, schema, calls = ask(
                box,
                "Use ToolSearch with query select:TaskStop to look up the TaskStop tool. "
                "Do not invoke TaskStop. Tell me its parameter names.",
                session,
            )
            assert calls == ["ToolSearch"] and "task_id" in schema, schema
            if args.image:
                _, answer, calls = ask(
                    box,
                    "Read shapes.png with the Read tool, name the shapes and their colors. "
                    "No other tools.",
                    session,
                )
                assert (
                    calls == ["Read"]
                    and "red rectangle" in answer.lower()
                    and "blue circle" in answer.lower()
                ), answer
            if fff:
                (work / "config.rs").write_text("pub const CACHE_ROWS: usize = 72223;\n")
                run(box, "git", "add", "config.rs").check_returncode()
                _, answer, calls = ask(
                    box,
                    "Find the value of CACHE_ROWS in this project. Load mcp__fff__grep with "
                    "ToolSearch using select:mcp__fff__grep, then call it with output_mode set to "
                    "content. "
                    "No other tools. Reply with the number only.",
                    fff=True,
                )
                assert calls == ["ToolSearch", "mcp__fff__grep"] and "72223" in answer, (
                    calls,
                    answer,
                )
            if args.long or args.native:
                long_context(box, work, native=args.native)


if __name__ == "__main__":
    main()
