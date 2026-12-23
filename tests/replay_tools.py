"""Time an immutable tool history on a local Glimmer server without executing commands."""

import argparse
import json
import time
import urllib.request
from pathlib import Path
from typing import Any

SYSTEM = (
    "You are a coding agent with a shell. Complete the requested task by editing the actual "
    "repository. Inspect relevant files, implement and run tests. You have up to 40 tool rounds. "
    "Work efficiently. Use git add and commit all changes before your final answer."
)
SHELL = {
    "name": "shell",
    "description": (
        "Execute a bash command in /app. Files persist between calls. No network. "
        "Use cat with quoted heredocs or Python to write files. Output limited to 12000 characters."
    ),
    "input_schema": {
        "type": "object",
        "properties": {"command": {"type": "string"}},
        "required": ["command"],
    },
}


def replay(instruction: Path, recording: Path, port: int) -> None:
    messages: list[dict[str, Any]] = [{"role": "user", "content": instruction.read_text()}]
    rows = recording.read_text().splitlines()
    for turn in range(len(rows) + 1):
        body = {
            "model": "muse-glimmer-1.5-30b",
            "system": SYSTEM,
            "max_tokens": 64,
            "temperature": 0,
            "output_config": {"effort": "low"},
            "messages": messages,
            "tools": [SHELL],
        }
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}/v1/messages",
            json.dumps(body).encode(),
            {"Content-Type": "application/json"},
        )
        start = time.monotonic()
        with urllib.request.urlopen(request, timeout=500) as response:
            result = json.load(response)
        print(
            json.dumps(dict(turn=turn, seconds=time.monotonic() - start, **result["usage"])),
            flush=True,
        )
        if turn == len(rows):
            break
        # Use the recorded action even if the model sampled a different one.
        command, output = json.loads(rows[turn])
        call_id = f"run{turn}"
        messages.extend(
            [
                {
                    "role": "assistant",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": call_id,
                            "name": "shell",
                            "input": {"command": command},
                        }
                    ],
                },
                {
                    "role": "user",
                    "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}],
                },
            ]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("instruction", type=Path)
    parser.add_argument(
        "recording", type=Path, help="JSONL with one [command, output] pair per line"
    )
    parser.add_argument("--port", type=int, default=8001)
    args = parser.parse_args()
    replay(args.instruction, args.recording, args.port)
