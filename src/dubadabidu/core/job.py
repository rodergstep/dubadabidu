# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dub job contract: what another app hands dubadabidu to dub text it
already owns.

A host app (artvision-intl first) keeps the transcript and the translations,
versions them and puts them through human review. dubadabidu then only voices
them: s1 (separation, for the background bed), s4..s7, and s8 if asked. s2
and s3 never run on a job, so the dub speaks the approved text and nothing
else.

    {
      "version": 1,
      "job_id": "yt-dQw4w9WgXcQ",                  # optional; names work/<job_id>/
      "source": {"media": "/abs/lesson.m4a", "language": "uk",
                 "voice": "/abs/voice.wav",          # optional stems from the
                 "background": "/abs/music.wav"},    # editor; skip separation
      "voice": {"voice_id": "3f9a..."},           # optional; else tts.reference_wav
                                                  # (or reference_wav + reference_text)
      "speakers": {"guest": {"voice_id": "77b0..."}},   # optional, per speaker
      "segments": [{"id": "s1", "start": 0.0, "end": 2.4, "text": "Привіт"},
                   {"id": "s2", "start": 2.6, "end": 4.0, "text": "Добрий день",
                    "speaker": "guest"}],
      "targets": {"en": [{"id": "s1", "text": "Hi", "variants": ["Hi"]}]},
      "options": {"allow_llm_shorten": false, "mux": false,
                  "output_dir": "/abs/out", "compute": "auto",
                  "budget_usd": 5}
    }

`source.voice` and `source.background` are optional stems the creator
exported from their editor: speech only, and music + sound effects. With
`background`, s1 skips separation and the dub is mixed over that exact bed;
`voice` (else a denoised full mix) becomes the vocals s1 would have made.
Both must start at 0:00 and run the whole video.

`variants` are optional, progressively shorter rewrites the fitter may use
when the main text does not fit its slot; supply them already reviewed.
With `allow_llm_shorten: false` (the default) the fitter never asks an LLM for
new wording, and a segment that does not fit is flagged `overflow` instead.

This module is pure: parsing and validation only, no I/O beyond reading the
file. `workflows/job.py` runs it.
"""
from __future__ import annotations

import json
import re
from itertools import pairwise
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from dubadabidu.core.languages import sources, targets

JOB_VERSION = 1
# segment ids become file names (seg/<lang>/<id>_<hash>.wav), and job ids
# become a work/ directory, so both are restricted to a safe alphabet
SAFE_ID = re.compile(r"^[A-Za-z0-9_-]{1,64}$")


class _Model(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Source(_Model):
    media: str
    language: str
    voice: str | None = None         # clean speech stem
    background: str | None = None    # music + effects stem: no separation

    @model_validator(mode="after")
    def _known(self) -> Source:
        if self.language not in sources():
            raise ValueError(f"source.language {self.language!r} is not a "
                             f"source language ({', '.join(sources())})")
        return self


class Voice(_Model):
    """Whose voice the dub speaks in. Nothing: the project's configured voice
    (tts.reference_wav, the owner's). voice_id: a voice from the library,
    which holds that speaker's recorded consent (review/voices.py).
    reference_wav: a clip given directly, which skips the library."""
    voice_id: str | None = None
    reference_wav: str | None = None
    reference_text: str | None = None

    @model_validator(mode="after")
    def _one_source(self) -> Voice:
        if self.voice_id and self.reference_wav:
            raise ValueError("give voice.voice_id or voice.reference_wav, not both")
        return self


class Segment(_Model):
    id: str
    start: float = Field(ge=0)
    end: float
    text: str
    speaker: str | None = None     # a key of Job.speakers; None = Job.voice

    @model_validator(mode="after")
    def _shape(self) -> Segment:
        if not SAFE_ID.match(self.id):
            raise ValueError(f"segment id {self.id!r} must match {SAFE_ID.pattern}")
        if self.end <= self.start:
            raise ValueError(f"segment {self.id}: end {self.end} <= start {self.start}")
        return self


class TargetSegment(_Model):
    id: str
    text: str = Field(min_length=1)
    variants: list[str] = Field(default_factory=list)


class Options(_Model):
    allow_llm_shorten: bool = False
    mux: bool = False
    output_dir: str | None = None
    # where s4+s5 (synthesis) run. auto: this machine when it has a CUDA GPU
    # with gpu_min_vram_gb and every engine the job needs installed, else a
    # rented Vast.ai instance (needs VAST_API_KEY and config.gpu.yaml).
    compute: Literal["auto", "local", "remote"] = "auto"
    budget_usd: float | None = Field(default=None, gt=0)   # remote only


class Job(_Model):
    version: int
    job_id: str | None = None
    source: Source
    voice: Voice = Field(default_factory=Voice)
    # speaker label -> voice, for segments that name a speaker. Labels come
    # from the host's diarization; segments of different speakers still must
    # not overlap (the dub is one timeline), so the host splits crosstalk.
    speakers: dict[str, Voice] = Field(default_factory=dict)
    segments: list[Segment] = Field(min_length=1)
    targets: dict[str, list[TargetSegment]] = Field(min_length=1)
    options: Options = Field(default_factory=Options)

    @model_validator(mode="after")
    def _consistent(self) -> Job:
        if self.version != JOB_VERSION:
            raise ValueError(f"version {self.version} is not supported "
                             f"(this dubadabidu reads version {JOB_VERSION})")
        if self.job_id is not None and not SAFE_ID.match(self.job_id):
            raise ValueError(f"job_id {self.job_id!r} must match {SAFE_ID.pattern}")
        for label in self.speakers:
            if not SAFE_ID.match(label):
                raise ValueError(f"speaker {label!r} must match {SAFE_ID.pattern}")
        unknown = sorted({s.speaker for s in self.segments
                          if s.speaker is not None and s.speaker not in self.speakers})
        if unknown:
            raise ValueError(f"segments name speakers with no voice in "
                             f"speakers: {unknown}")
        ids = [s.id for s in self.segments]
        if len(set(ids)) != len(ids):
            raise ValueError("segment ids are not unique")
        for a, b in pairwise(self.segments):
            if b.start < a.start:
                raise ValueError(f"segments are not in time order ({a.id} "
                                 f"starts after {b.id})")
            if b.start < a.end:
                raise ValueError(f"segments {a.id} and {b.id} overlap")
        want = set(ids)
        for lang, rows in self.targets.items():
            if lang not in targets():
                raise ValueError(f"target {lang!r} is not a target language "
                                 f"({', '.join(targets())})")
            if lang == self.source.language:
                raise ValueError(f"target {lang!r} is the source language")
            got = [r.id for r in rows]
            if len(set(got)) != len(got):
                raise ValueError(f"targets.{lang}: segment ids are not unique")
            missing, extra = want - set(got), set(got) - want
            if missing or extra:
                raise ValueError(
                    f"targets.{lang} must translate every segment exactly: "
                    f"missing {sorted(missing)}, unknown {sorted(extra)}")
        return self

    def voice_ids(self) -> list[str]:
        """Every library voice the job uses."""
        return [v.voice_id for v in (self.voice, *self.speakers.values())
                if v.voice_id]

    @property
    def langs(self) -> list[str]:
        return list(self.targets)


class JobError(SystemExit):
    """A job file that does not parse or validate (a clean exit, like
    ConfigError), with every problem's path."""


def parse(data: dict) -> Job:
    try:
        return Job.model_validate(data)
    except ValidationError as e:
        lines = [f"  {'.'.join(str(p) for p in err['loc']) or '(job)'}: {err['msg']}"
                 for err in e.errors()]
        raise JobError("dub job does not validate:\n" + "\n".join(lines)) from None


def load(path: str | Path) -> Job:
    """Parse a job file. Relative paths inside it (source.media, .voice,
    .background, the
    reference_wav of voice and speakers, options.output_dir) are relative to
    the file."""
    path = Path(path)
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as e:
        raise JobError(f"cannot read dub job {path}: {e}") from None
    job = parse(data)
    base = path.resolve().parent

    def rel(p: str | None) -> str | None:
        return p if p is None or Path(p).is_absolute() else str(base / p)

    return job.model_copy(update={
        "source": job.source.model_copy(update={
            "media": rel(job.source.media), "voice": rel(job.source.voice),
            "background": rel(job.source.background)}),
        "voice": job.voice.model_copy(
            update={"reference_wav": rel(job.voice.reference_wav)}),
        "speakers": {k: v.model_copy(update={"reference_wav": rel(v.reference_wav)})
                     for k, v in job.speakers.items()},
        "options": job.options.model_copy(
            update={"output_dir": rel(job.options.output_dir)})})
