"""The coding agents themselves, in a sandbox that reaches only the server.

Each gets the same small task: fix a function and run its tests.
"""

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import NamedTuple

import pytest

from benchmark import MODEL
from claude_code import UNIT_TEST, bridge
from outshine import CONTEXT, ROOT, Server, assert_continued

TASK = (
    "The square function in units.py is broken. Read the file, fix the implementation, then run "
    "python3 -m unittest -v. Do not change the tests. Report the result."
)
API = "http://127.0.0.1:8001"


class Client(NamedTuple):
    name: str
    arguments: list[str]
    environment: dict[str, str]
    files: dict[str, str]
    """What its home directory holds, by path."""


PROVIDER = {
    "model_provider": '"outshine"',
    "model_providers.outshine.name": '"outshine"',
    "model_providers.outshine.base_url": f'"{API}/v1"',
    "model_providers.outshine.wire_api": '"responses"',
    "model_context_window": str(CONTEXT),
}
CODEX = Client(
    "codex",
    [
        *("exec", "--skip-git-repo-check", "--dangerously-bypass-approvals-and-sandbox"),
        *("--model", MODEL),
        *(argument for key, value in PROVIDER.items() for argument in ("-c", f"{key}={value}")),
        TASK,
    ],
    {},
    {},
)
AGY_SETTINGS = {
    "modelProvider": "gemini",
    "customModelsConfig": {
        "customModels": {
            "outshine": {"modelName": f"gemini-api://models/{MODEL}", "label": "Outshine"}
        }
    },
}
AGY = Client(
    "agy",
    ["--no-server", "--dangerously-skip-permissions", "--model", "Outshine", "-p", TASK],
    {"GEMINI_API_KEY": "local", "GOOGLE_GEMINI_BASE_URL": API},
    {".gemini/antigravity-cli/settings.json": json.dumps(AGY_SETTINGS)},
)


def installed(name: str) -> Path:
    """Return the program itself, as a version manager's shim does not work in the sandbox."""
    found = shutil.which(name)
    if not found:
        pytest.fail(f"{name} is not installed")
    path = Path(found).resolve()
    if path.name == "mise":
        which = subprocess.run(["mise", "which", name], capture_output=True, text=True, check=True)
        path = Path(which.stdout.strip()).resolve()
    return path


def run(client: Client, root: Path, port: int) -> subprocess.CompletedProcess[str]:
    home, work = root / "home", root / "work"
    for name, content in client.files.items():
        (home / name).parent.mkdir(parents=True, exist_ok=True)
        (home / name).write_text(content)
    environment = {"PATH": "/opt:/usr/bin:/bin", "HOME": "/home/test", "TERM": "dumb"}
    certificates = "/etc/ssl/certs/ca-certificates.crt"
    listen = "TCP4-LISTEN:8001,bind=127.0.0.1,reuseaddr,fork"
    # fmt: off
    box = [
        "bwrap", "--die-with-parent", "--new-session", "--unshare-all",
        "--ro-bind", "/usr", "/usr", "--symlink", "usr/bin", "/bin",
        "--symlink", "usr/lib", "/lib", "--symlink", "usr/lib64", "/lib64",
        "--ro-bind", certificates, certificates,
        "--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp",  # noqa: S108 - a mount inside the sandbox
        "--bind", work, "/work", "--chdir", "/work", "--bind", home, "/home/test",
        "--ro-bind", installed(client.name), f"/opt/{client.name}",
    ]
    # fmt: on
    script = f'socat {listen} UNIX-CONNECT:/run/api & exec "$@"'
    command = ["bash", "-c", script, "client", client.name, *client.arguments]
    # The path of a socket can have 107 bytes, and that of a checkout can be longer.
    with tempfile.TemporaryDirectory() as short, bridge(api := Path(short) / "api", port):
        return subprocess.run(
            [*box, "--ro-bind", api, "/run/api", "--", *command],
            env=environment | client.environment,
            stdin=subprocess.DEVNULL,
            text=True,
            capture_output=True,
            timeout=180,
            check=False,
        )


@pytest.mark.parametrize("client", [CODEX, AGY], ids=lambda client: client.name)
def test_an_agent_fixes_a_function(server: Server, tmp_path: Path, client: Client) -> None:
    work = tmp_path / "work"
    work.mkdir()
    (tmp_path / "home").mkdir()
    (work / "units.py").write_text("def square(n):\n    return n + n\n")
    (work / "test_units.py").write_text(UNIT_TEST)
    since = server.mark()
    done = run(client, tmp_path, server.port)
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    assert (work / "test_units.py").read_text() == UNIT_TEST
    subprocess.run([sys.executable, "-m", "unittest"], cwd=work, check=True)

    # A client's history that comes back changed would be read again on every turn.
    requests = sorted(server.completed(since, 3), key=lambda r: r["input_tokens"])
    for earlier, later in zip(requests[-3:], requests[-2:], strict=False):
        assert_continued(earlier, later)


@pytest.mark.usefixtures("media")
def test_claude_code(server: Server) -> None:
    script = ROOT / "tests/claude_code.py"
    subprocess.run([sys.executable, script, "--image", "--port", str(server.port)], check=True)
