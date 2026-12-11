# SPDX-License-Identifier: AGPL-3.0-or-later
"""The rest of the dubbing contract: what dubadabidu answers a host app.

core/job.py is what a host sends (the job). This module is everything that
comes back: result.json, the dub status of `serve`, the capabilities a host
reads before it sends anything, the progress events, and the error codes.
Together they are the contract, published as JSON Schema in contract/ (see
contract/README.md) so a host in another language can test against the same
files this repository tests against.

Versioning. Each document carries its own major version: a job says
`"version": 1`, result.json says `"version": 1`, and GET /v1/capabilities
lists the majors this build reads and writes. Inside a major, changes are
additive only: a new optional field, a new event, a new error code, a new
enum value in an answer. So:
- hosts ignore fields they do not know in anything dubadabidu sends;
- dubadabidu refuses fields it does not know in a job (extra="forbid"), and
  a host that wants to send a new field checks `features` first.
A breaking change is a new major, and a server keeps reading the previous
major for at least one release (capabilities lists both).

This module is pure: models and constants, no I/O.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from dubadabidu.core import job as J
from dubadabidu.core.languages import sources, targets


# The wire API's version (routes, headers, status, errors). Minor bumps are
# additive; hosts compare the major.
API_VERSION = "1.2"
RESULT_VERSION = 1
EVENTS_VERSION = 1
# The most clips an owner voice (POST /v1/voices/owner) may carry.
OWNER_VOICE_MAX_CLIPS = 12

# Fit verdicts. A host shows these to the reviewer; new ones may appear
# within a major, so a host treats an unknown verdict as "needs a look".
Fit = Literal["ok", "stretched", "shortened", "overflow"]

# Every `detail.status` dubadabidu answers with on an error. Stable: a host
# may branch on them. 422 validation errors answer a list instead (FastAPI /
# ElevenLabs shape: [{"loc", "msg", "type"}]).
ErrorCode = Literal[
    "unauthorized",          # 401: missing or wrong xi-api-key
    "forbidden",             # 403: Host or Origin not allowed
    "not_found",             # 404: no such dub, voice or route
    "not_ready",             # 404: the dub exists but has not produced it (yet)
    "bad_body",              # 422: not JSON / empty
    "body_too_large",        # 413
    "unknown_voice",         # 422: a voice_id not in the library
    "bad_path",              # 422: a path that must be absolute is not
    "media_not_found",       # 422: source.media / voice / background missing
    "bad_media",             # 422: source.media is not audio or video
    "bad_format",            # 422: transcript format_type not offered
    "idempotency_conflict",  # 409: same Idempotency-Key, different job
    "consent_rejected",      # 422: a voice's consent check failed
    "voice_rejected",        # 422: an owner voice's clip check failed
    "timeout",               # 504
    "internal",              # 500
]
ERROR_CODES: tuple[str, ...] = ErrorCode.__args__  # type: ignore[attr-defined]

# A dub's lifecycle, ElevenLabs' words. "dubbing" covers queued and running
# (queue_position tells them apart). A cancelled dub is deleted, not kept:
# after DELETE the dub answers 404.
DubState = Literal["dubbing", "dubbed", "failed"]


class _Out(BaseModel):
    """Answers: a host must ignore fields it does not know, so the schema
    allows them too (extra="allow"); dubadabidu itself never relies on that."""
    model_config = ConfigDict(extra="allow")


# ---- result.json -----------------------------------------------------------

class ResultSegment(_Out):
    id: str
    speaker: str | None = None
    fit: str                         # a Fit; open-ended within the major
    tempo: float | None = None
    spoken_text: str
    placed_start: float | None = None
    placed_end: float | None = None
    drift: float | None = None
    engine: str | None = None
    needs_review: bool


class ResultLanguage(_Out):
    # audio: the dub mixed over the background (m4a); vocals: the dub alone
    # (wav); subtitles: SRT timed to the dub. Absolute paths on the server's
    # machine; over HTTP, fetch them with the /audio and /transcript routes.
    files: dict[str, str]
    summary: dict[str, int]
    segments: list[ResultSegment]


class Result(_Out):
    version: int = Field(ge=1)
    job_id: str | None = None
    status: Literal["done"]
    source_language: str
    languages: dict[str, ResultLanguage]
    needs_review: int = Field(ge=0)


# ---- serve: status, progress, creation -------------------------------------

class Progress(_Out):
    """How far a running dub is: stages come from the job_start event."""
    stage: str | None = None
    stages_done: int = Field(default=0, ge=0)
    stages_total: int | None = Field(default=None, ge=1)


class MediaMetadata(_Out):
    content_type: Literal["audio", "video"]
    duration: float


class Status(_Out):
    dubbing_id: str
    name: str | None = None
    status: DubState
    source_language: str
    target_languages: list[str]
    created_at: str
    media_metadata: MediaMetadata
    error: str | None = None
    stage: str | None = None
    queue_position: int | None = None
    progress: Progress | None = None
    idempotency_key: str | None = None
    job_sha256: str | None = None


class Created(_Out):
    dubbing_id: str
    expected_duration_sec: float
    # true when an Idempotency-Key matched an earlier request: nothing new
    # was queued, this is that request's dub
    replayed: bool = False


class Capabilities(_Out):
    """GET /v1/capabilities: read before sending a job."""
    name: Literal["dubadabidu"] = "dubadabidu"
    server_version: str
    api_version: str
    # majors this build reads (jobs) and writes (results, events)
    job_versions: list[int]
    result_versions: list[int]
    events_versions: list[int]
    languages: dict[str, list[str]]       # {"source": [...], "target": [...]}
    features: list[str]
    limits: dict[str, float]


FEATURES = (
    "idempotency_key",     # Idempotency-Key on POST /v1/dubbing
    "progress",            # status.progress
    "speakers",            # job.speakers + segment.speaker
    "stems",               # source.voice / source.background
    "variants",            # targets[].variants
    "mux",                 # options.mux (video out)
    "compute",             # options.compute auto|local|remote
    "voice_library",       # /v1/voices with consent
    "owner_voices",        # POST /v1/voices/owner: the owner's voice, several clips
    "result_segments",     # per-segment fit report in result.json
)


def capabilities(server_version: str, max_body: int) -> Capabilities:
    return Capabilities(
        server_version=server_version, api_version=API_VERSION,
        job_versions=[J.JOB_VERSION], result_versions=[RESULT_VERSION],
        events_versions=[EVENTS_VERSION],
        languages={"source": list(sources()), "target": list(targets())},
        features=list(FEATURES),
        limits={"max_body_bytes": max_body, "id_max_len": 64,
                "concurrent_dubs": 1,
                "owner_voice_max_clips": OWNER_VOICE_MAX_CLIPS})


# ---- voices: what a host sends to save the owner's voice -------------------

class OwnerClip(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)
    file: str                          # wav/any audio, 6-12 s, absolute path
    text: str = Field(min_length=1)    # exactly what is said in it


class OwnerVoiceRequest(BaseModel):
    """What POST /v1/voices/owner (and `voices add-owner`) take: the project
    owner's own voice, from clips of their own recordings. clips[0] is the
    main clip; the rest are kept with the voice for the host to choose from."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1, max_length=80)
    language: str                      # the language spoken in the clips
    clips: list[OwnerClip] = Field(min_length=1, max_length=OWNER_VOICE_MAX_CLIPS)



# ---- events (dubadabidu dub --events) --------------------------------------

class Event(_Out):
    """One JSON line. Known events: job_start {job_id, langs, stages,
    segments, synthesis, separation}, stage_start {stage, where},
    stage_done {stage, seconds}, job_done {result, needs_review},
    job_failed {stage, error}. A host ignores events it does not know."""
    event: str
    ts: float | None = None
    stage: str | None = None


class ErrorBody(_Out):
    detail: dict[str, object] | list[dict[str, object]]


def schemas() -> dict[str, dict]:
    """The JSON Schemas published in contract/schemas/, by file stem."""
    return {
        "job.v1": J.Job.model_json_schema(),
        "result.v1": Result.model_json_schema(),
        "status.v1": Status.model_json_schema(),
        "created.v1": Created.model_json_schema(),
        "capabilities.v1": Capabilities.model_json_schema(),
        "event.v1": Event.model_json_schema(),
        "error.v1": ErrorBody.model_json_schema(),
        "owner-voice.v1": OwnerVoiceRequest.model_json_schema(),
    }
