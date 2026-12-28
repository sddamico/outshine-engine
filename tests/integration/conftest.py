import base64
import subprocess
import sys
from collections.abc import Generator

import pytest

from outshine import ROOT, Server


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--record",
        action="store_true",
        help="save the replies and measurements as the ones to expect from now on",
    )


@pytest.fixture(scope="session")
def server(tmp_path_factory: pytest.TempPathFactory) -> Generator[Server]:
    """One server for all tests, as the GPU has room for one."""
    server = Server(tmp_path_factory.mktemp("server"))
    server.start()
    try:
        yield server
    finally:
        server.stop()


@pytest.fixture(scope="session")
def record(request: pytest.FixtureRequest) -> bool:
    return bool(request.config.getoption("--record"))


@pytest.fixture(scope="session")
def media() -> dict[str, str]:
    """Return the picture, the video and the PDF that the tests ask about, as base64."""
    subprocess.run([sys.executable, ROOT / "tests/prepare_media.py"], check=True)
    files = {
        "image/png": "artifacts/shapes.png",
        "video/mp4": "artifacts/moving-ball.mp4",
        "application/pdf": "engine/testdata/pages.pdf",
    }
    return {
        kind: base64.b64encode((ROOT / name).read_bytes()).decode() for kind, name in files.items()
    }
