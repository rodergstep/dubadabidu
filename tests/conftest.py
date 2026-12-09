# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every test runs with the project root as its working directory.

That is what the CLI guarantees (it changes into the project before any stage
runs, and stages resolve work/, glossary/, ref/ and the configs from
there), so the suite behaves the same whichever directory pytest is started
from. A test that needs another directory still monkeypatches chdir itself.
"""
from __future__ import annotations

import os
from collections.abc import Iterator
from pathlib import Path

import pytest

from tests.paths import REPO


@pytest.fixture(autouse=True)
def _project_root_cwd(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(REPO)


class _NoSpawn:
    """Stands in for the reaper's Popen: a test must never start a real
    detached process that would later call the Vast API."""

    def __init__(self, *a: object, **k: object) -> None:
        raise AssertionError("a test tried to spawn the real remote reaper — "
                             "monkeypatch dubadabidu.infra.remote.reaper._popen")


@pytest.fixture(autouse=True)
def _no_real_reaper(monkeypatch: pytest.MonkeyPatch) -> None:
    from dubadabidu.infra.remote import reaper
    monkeypatch.setattr(reaper, "_popen", _NoSpawn)


@pytest.fixture(autouse=True)
def _no_real_dotenv(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[None]:
    """The suite never reads the developer's .env, and nothing a test writes to
    os.environ outlives it.

    The CLI loads <project>/.env with os.environ.setdefault, which monkeypatch
    does not undo. So the first test that ran the CLI put the real
    TRANSLATE_API_KEY into the environment for every later test, and doctor
    then called the translation endpoint with it — or, in an env without
    openai, failed on the import. Which tests passed depended on the order.
    A test that needs a .env writes one to tmp_path / ".env"."""
    from dubadabidu.core import project
    monkeypatch.setattr(project.Project, "env_file",
                        property(lambda self: tmp_path / ".env"))
    saved = dict(os.environ)
    yield
    os.environ.clear()
    os.environ.update(saved)
