# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dubbing contract as published in contract/: the schemas match the
models, and every shared fixture means what its case says. A host app runs
the same fixtures against its own code (contract/README.md), so a change
here that breaks a fixture breaks the host too: change both on purpose."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from dubadabidu.core import dub_api as A
from dubadabidu.core import job as J
from dubadabidu.core.languages import sources, targets
from tests.paths import REPO

CONTRACT = REPO / "contract"
FIX = CONTRACT / "fixtures"
CASES = json.loads((FIX / "jobs" / "cases.json").read_text(encoding="utf-8"))


def load(p: Path) -> object:
    return json.loads(p.read_text(encoding="utf-8"))


@pytest.mark.parametrize("name", sorted(A.schemas()))
def test_published_schemas_match_the_models(name: str) -> None:
    on_disk = load(CONTRACT / "schemas" / f"{name}.schema.json")
    assert on_disk == A.schemas()[name], \
        "run `python scripts/export_contract.py` and commit contract/schemas/"


def test_every_job_fixture_has_a_case() -> None:
    files = {f"jobs/{p.name}" for p in (FIX / "jobs").glob("*.json")} - {"jobs/cases.json"}
    assert files == {c["file"] for c in CASES}


@pytest.mark.parametrize("case", CASES, ids=[c["file"] for c in CASES])
def test_job_fixtures(case: dict) -> None:
    data = load(FIX / case["file"])
    if case["valid"]:
        J.parse(data)
    else:
        with pytest.raises(J.JobError) as e:
            J.parse(data)
        assert case["error"] in str(e.value)


@pytest.mark.parametrize("p", sorted((FIX / "results").glob("*.json")), ids=lambda p: p.name)
def test_result_fixtures(p: Path) -> None:
    A.Result.model_validate(load(p))


@pytest.mark.parametrize("p", sorted((FIX / "status").glob("*.json")), ids=lambda p: p.name)
def test_status_fixtures(p: Path) -> None:
    A.Status.model_validate(load(p))


@pytest.mark.parametrize("p", sorted((FIX / "capabilities").glob("*.json")), ids=lambda p: p.name)
def test_capabilities_fixtures(p: Path) -> None:
    A.Capabilities.model_validate(load(p))


@pytest.mark.parametrize("p", sorted((FIX / "errors").glob("*.json")), ids=lambda p: p.name)
def test_error_fixtures(p: Path) -> None:
    body = A.ErrorBody.model_validate(load(p))
    if isinstance(body.detail, dict):
        assert body.detail["status"] in A.ERROR_CODES


@pytest.mark.parametrize("p", sorted((FIX / "voices").glob("*.json")), ids=lambda p: p.name)
def test_owner_voice_fixtures(p: Path) -> None:
    A.OwnerVoiceRequest.model_validate(load(p))


def test_event_fixtures() -> None:
    for line in (FIX / "events" / "run.jsonl").read_text(encoding="utf-8").splitlines():
        A.Event.model_validate(json.loads(line))


def test_capabilities_say_what_this_build_does() -> None:
    caps = A.capabilities("9.9.9", 1024)
    assert caps.job_versions == [J.JOB_VERSION]
    assert caps.languages == {"source": list(sources()), "target": list(targets())}
    assert caps.api_version.split(".")[0] == "1"
    A.Capabilities.model_validate(caps.model_dump())


def test_the_fixture_capabilities_still_name_real_languages() -> None:
    """The host's tests treat contract/fixtures/capabilities/dubadabidu.json
    as this server: keep its languages a subset of the registry."""
    caps = load(FIX / "capabilities" / "dubadabidu.json")
    assert set(caps["languages"]["source"]) <= set(sources())
    assert set(caps["languages"]["target"]) <= set(targets())
    assert set(caps["features"]) <= set(A.FEATURES)
