# SPDX-License-Identifier: AGPL-3.0-or-later
"""The suite's isolation from the developer's machine (tests/conftest.py)."""
from __future__ import annotations

import os
from pathlib import Path

from dubadabidu.core.project import resolve
from tests.paths import REPO

PROBE = "DUBADABIDU_TEST_LEAK_PROBE"


def test_the_cli_never_finds_the_developers_dotenv(tmp_path: Path) -> None:
    """The project resolves to the real checkout, whose .env may hold real
    keys; the CLI must look for it somewhere only the test controls."""
    project = resolve(None, {}, REPO)
    assert project.root == REPO
    assert project.env_file == tmp_path / ".env"
    assert project.env_file != REPO / ".env"


# The two tests below run in file order: the first writes to os.environ the way
# the CLI's .env loader does (no monkeypatch), the second checks it is gone.
def test_leak_probe_write() -> None:
    os.environ.setdefault(PROBE, "1")
    assert os.environ[PROBE] == "1"


def test_leak_probe_is_gone() -> None:
    assert PROBE not in os.environ
