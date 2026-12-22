"""Exercise the installed Claude Code CLI against a running local coding server."""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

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
def bridge(socket, port):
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


def sandbox(root, cli):
    # fmt: off
    return [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",
        "--bind", root / "work", "/work", "--chdir", "/work",
        "--bind", root / "home", "/home/test",
        "--ro-bind", cli, "/opt/claude",
        "--ro-bind", ROOT / "tools/glimmer-code", "/opt/glimmer-code",
        "--ro-bind", root / "api", "/run/api", "--",
    ]
    # fmt: on


def run(box, *args, timeout=180):
    env = {
        "PATH": "/opt:/usr/bin:/bin",
        "HOME": "/home/test",
        "USER": "test",
        "SHELL": "/bin/bash",
        "LANG": "C.UTF-8",
        "CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL": "1",
    }
    for key in ("GLIMMER_CONTEXT", "GLIMMER_EFFORT"):
        if key in os.environ:
            env[key] = os.environ[key]
    return subprocess.run(
        [*box, *args],
        env=env,
        stdin=subprocess.DEVNULL,
        text=True,
        capture_output=True,
        timeout=timeout,
        check=False,
    )


def ask(box, prompt, session=None):
    # fmt: off
    result = run(
        box, "bash", "-c",
        'socat TCP4-LISTEN:8001,bind=127.0.0.1,reuseaddr,fork UNIX-CONNECT:/run/api & exec glimmer-code claude "$@"',
        "client", "-p", prompt, "--strict-mcp-config", "--setting-sources", "",
        "--max-turns", "8",
        "--allowedTools", "ToolSearch,Read,Edit,Bash(python3 -m unittest -v)",
        "--output-format", "stream-json", "--verbose", "--include-partial-messages",
        *(["--resume", session] if session else []),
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
    calls = {}
    results = {}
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
    report = {
        "ms": result["duration_ms"],
        "stops": stops,
        "calls": list(calls.values()),
        "answer": result["result"],
    }
    json.dump(report, sys.stdout)
    sys.stdout.write("\n")
    return result["session_id"], report["answer"], list(calls.values())


def client_args(parser):
    parser.add_argument("--port", type=int, default=int(os.getenv("PORT", "8001")))
    parser.add_argument("--claude", type=Path, help="path to the native Claude Code binary")
    args = parser.parse_args()
    cli = args.claude or Path.home() / ".local/bin/claude"
    if not args.claude and not cli.exists() and shutil.which("claude"):
        cli = Path(shutil.which("claude"))
    if not cli.is_file():
        parser.error("provide a native Claude Code binary with --claude")

    args.claude = cli.resolve()
    return args


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image", action="store_true", help="also test Read with artifacts/shapes.png")
    args = client_args(parser)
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
            box = sandbox(root, args.claude)
            run(box, "git", "init", "-q").check_returncode()
            session, _, calls = ask(box, TASK)
            assert {"Read", "Edit", "Bash"} <= set(calls), calls
            assert run(box, "cat", "test_units.py").stdout == UNIT_TEST
            test = run(box, "python3", "-m", "unittest", "-v")
            assert test.returncode == 0 and "test_square" in test.stderr, test.stderr
            _, original, calls = ask(
                box,
                "Without using tools, reply with just the exact original return statement before your change.",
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
                    "Read shapes.png with the Read tool, name the shapes and their colors. No other tools.",
                    session,
                )
                assert (
                    calls == ["Read"]
                    and "red rectangle" in answer.lower()
                    and "blue circle" in answer.lower()
                ), answer


if __name__ == "__main__":
    main()
