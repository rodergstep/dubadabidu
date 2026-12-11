# SPDX-License-Identifier: AGPL-3.0-or-later
"""The voice library, and the consent gate in front of it.

dubadabidu clones voices. For the project owner's own voice that is the
owner's call (tts.reference_wav). For anyone else's, a voice enters the
library only with that person's recorded consent, checked by machine:

  1. the speaker records a short sample to clone from (6-12 s, with its exact
     transcript: ESpeech needs both and caps the sample at 12 s), and
  2. the same speaker reads a consent statement naming themselves
     (`statement()`), recorded separately.

`add()` transcribes the consent recording and compares it with the
statement (WER), and compares the two recordings' speaker embeddings (ECAPA
cosine). Both must pass, or nothing is stored. What is stored, under
<project>/voices/<voice_id>/, is the two recordings, their SHA-256 and the
measurements, so the evidence travels with the voice. `resolve()` re-checks
the hashes every time a dub uses the voice.

Owner voices (`add_owner()`) are the project owner's own voice, saved once
and reused for every video: up to MAX_OWNER_CLIPS clips cut from the owner's
own recordings, the first one the main clip a dub clones from. They need no
consent recording, because the owner could already point a job at any clip
of their own (job.voice.reference_wav); what is checked is that every clip
sounds like the main one (ECAPA cosine), so a guest's line cut by mistake
does not end up in the owner's voice.

This is a guard against casual misuse (cloning someone from a YouTube clip),
not proof of identity: a person who can record the target saying the
statement can pass it. Deleting a voice deletes its recordings.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import shutil
import subprocess
import uuid
from dataclasses import dataclass
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field

from dubadabidu.core.config.schema import Config
from dubadabidu.core.dub_api import OWNER_VOICE_MAX_CLIPS, OwnerClip, OwnerVoiceRequest

VOICES_DIR = "voices"
SAMPLE_MIN_S, SAMPLE_MAX_S = 6.0, 12.0
MAX_CONSENT_WER = 0.25          # names and accents cost a few words, not a quarter
MIN_SPEAKER_SIM = 0.50          # ECAPA cosine; same speaker sits well above this

_STATEMENTS = {
    "uk": "Я, {name}, даю згоду на створення синтетичної копії мого голосу "
          "в dubadabidu для озвучення мого власного контенту.",
    "ru": "Я, {name}, даю согласие на создание синтетической копии моего "
          "голоса в dubadabidu для озвучивания моего собственного контента.",
    "en": "I, {name}, consent to dubadabidu creating a synthetic copy of my "
          "voice to dub my own content.",
}


def statement(name: str, language: str) -> str:
    """The sentence the speaker reads for the consent recording."""
    if language not in _STATEMENTS:
        raise ValueError(f"no consent statement in {language!r} "
                         f"(one of {', '.join(_STATEMENTS)})")
    return _STATEMENTS[language].format(name=name.strip())


class VoiceRequest(BaseModel):
    """What `voices add` and POST /v1/voices/add take."""
    model_config = ConfigDict(extra="forbid", frozen=True)
    name: str = Field(min_length=1, max_length=80)
    language: str                      # the consent statement's language
    sample: str                        # wav/any audio, 6-12 s, absolute path
    sample_text: str = Field(min_length=1)
    consent: str                       # the statement, read by the same speaker


MAX_OWNER_CLIPS = OWNER_VOICE_MAX_CLIPS


class Rejected(Exception):
    """The request did not pass the consent gate; `reasons` says why."""

    def __init__(self, reasons: list[str]) -> None:
        super().__init__("; ".join(reasons))
        self.reasons = reasons


@dataclass(frozen=True)
class Checks:
    """The measurements behind a decision (injectable for tests)."""
    duration: object        # (path) -> seconds
    transcribe: object      # (cfg, path, language) -> text
    wer: object             # (reference, hypothesis, language) -> float
    similarity: object      # (path_a, path_b) -> cosine


def _duration(path: str | Path) -> float:
    out = subprocess.run(["ffprobe", "-v", "error", "-show_entries",
                          "format=duration", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True)
    return float(out.stdout.strip() or 0.0)


def _transcribe(cfg: Config, path: str | Path, language: str) -> str:
    from dubadabidu.qc.backcheck import transcribe_wav
    return transcribe_wav(cfg, path, language)


def _wer(ref: str, hyp: str, language: str) -> float:
    from jiwer import wer
    from dubadabidu.qc.backcheck import _norm
    return float(wer(_norm(ref, language), _norm(hyp, language)))


def _similarity(a: str | Path, b: str | Path) -> float:
    from dubadabidu.qc.metrics import cosine, ecapa_embed
    return cosine(ecapa_embed(str(a)), ecapa_embed(str(b)))


REAL = Checks(_duration, _transcribe, _wer, _similarity)


def library(root: Path | str = ".") -> Path:
    return Path(root) / VOICES_DIR


def _sha256(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _to_wav(src: str, dst: Path) -> None:
    """Store recordings as 24 kHz mono PCM: what every engine reads."""
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", src,
                    "-ac", "1", "-ar", "24000", "-c:a", "pcm_s16le", str(dst)],
                   check=True)


def add(cfg: Config, req: VoiceRequest, root: Path | str = ".",
        checks: Checks = REAL) -> dict:
    """Check consent and store the voice; returns its record. Raises
    Rejected (nothing stored) when a check fails."""
    reasons: list[str] = []
    for label, p in (("sample", req.sample), ("consent", req.consent)):
        if not Path(p).is_file():
            reasons.append(f"{label} not found: {p}")
    try:
        want = statement(req.name, req.language)
    except ValueError as e:
        reasons.append(str(e))
    if reasons:
        raise Rejected(reasons)

    dur = float(checks.duration(req.sample))
    if not SAMPLE_MIN_S <= dur <= SAMPLE_MAX_S:
        reasons.append(f"sample is {dur:.1f} s; it must be {SAMPLE_MIN_S:.0f}-"
                       f"{SAMPLE_MAX_S:.0f} s")
    heard = str(checks.transcribe(cfg, req.consent, req.language))
    wer = float(checks.wer(want, heard, req.language))
    if wer > MAX_CONSENT_WER:
        reasons.append(f"the consent recording does not read the statement "
                       f"(WER {wer:.2f} > {MAX_CONSENT_WER}); heard: {heard[:200]!r}")
    sim = float(checks.similarity(req.sample, req.consent))
    if sim < MIN_SPEAKER_SIM:
        reasons.append(f"the sample and the consent recording do not sound like "
                       f"the same speaker (similarity {sim:.2f} < {MIN_SPEAKER_SIM})")
    if reasons:
        raise Rejected(reasons)

    voice_id = uuid.uuid4().hex[:16]
    d = library(root) / voice_id
    d.mkdir(parents=True)
    try:
        _to_wav(req.sample, d / "sample.wav")
        _to_wav(req.consent, d / "consent.wav")
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    record = {
        "voice_id": voice_id, "name": req.name, "category": "cloned",
        "language": req.language,
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "sample": {"file": "sample.wav", "text": req.sample_text,
                   "duration": round(dur, 2), "sha256": _sha256(d / "sample.wav")},
        "consent": {"file": "consent.wav", "statement": want, "heard": heard,
                    "wer": round(wer, 3), "speaker_similarity": round(sim, 3),
                    "sha256": _sha256(d / "consent.wav"),
                    "thresholds": {"max_wer": MAX_CONSENT_WER,
                                   "min_similarity": MIN_SPEAKER_SIM}},
    }
    (d / "voice.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    return record


def add_owner(cfg: Config, req: OwnerVoiceRequest, root: Path | str = ".",
              checks: Checks = REAL) -> dict:
    """Store the owner's own voice; returns its record. Raises Rejected
    (nothing stored) when a clip is missing, too short or too long, or does
    not sound like the main clip."""
    del cfg  # no transcription here; kept for the same shape as add()
    reasons: list[str] = []
    for i, c in enumerate(req.clips):
        if not Path(c.file).is_file():
            reasons.append(f"clip {i + 1} not found: {c.file}")
    if reasons:
        raise Rejected(reasons)
    durs = [float(checks.duration(c.file)) for c in req.clips]
    sims = [1.0] + [float(checks.similarity(req.clips[0].file, c.file))
                    for c in req.clips[1:]]
    for i, (dur, sim) in enumerate(zip(durs, sims, strict=True)):
        if not SAMPLE_MIN_S <= dur <= SAMPLE_MAX_S:
            reasons.append(f"clip {i + 1} is {dur:.1f} s; it must be "
                           f"{SAMPLE_MIN_S:.0f}-{SAMPLE_MAX_S:.0f} s")
        if sim < MIN_SPEAKER_SIM:
            reasons.append(f"clip {i + 1} does not sound like the main clip "
                           f"(similarity {sim:.2f} < {MIN_SPEAKER_SIM})")
    if reasons:
        raise Rejected(reasons)

    voice_id = uuid.uuid4().hex[:16]
    d = library(root) / voice_id
    d.mkdir(parents=True)
    clips = []
    try:
        for i, c in enumerate(req.clips):
            name = "sample.wav" if i == 0 else f"clip_{i:02d}.wav"
            _to_wav(c.file, d / name)
            clips.append({"file": name, "text": c.text, "duration": round(durs[i], 2),
                          "similarity": round(sims[i], 3), "sha256": _sha256(d / name)})
    except Exception:
        shutil.rmtree(d, ignore_errors=True)
        raise
    record = {
        "voice_id": voice_id, "name": req.name, "category": "owner",
        "language": req.language,
        "created_at": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "sample": clips[0], "clips": clips,
        "thresholds": {"min_similarity": MIN_SPEAKER_SIM},
    }
    (d / "voice.json").write_text(json.dumps(record, ensure_ascii=False, indent=2),
                                  encoding="utf-8")
    return record


_ID = re.compile(r"^[0-9a-f]{16}$")


def get(voice_id: str, root: Path | str = ".") -> dict | None:
    if not _ID.match(voice_id):
        return None
    p = library(root) / voice_id / "voice.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def all_voices(root: Path | str = ".") -> list[dict]:
    lib = library(root)
    if not lib.exists():
        return []
    out = [json.loads(p.read_text(encoding="utf-8"))
           for p in sorted(lib.glob("*/voice.json"))]
    return sorted(out, key=lambda v: v["created_at"])


def remove(voice_id: str, root: Path | str = ".") -> bool:
    if get(voice_id, root) is None:
        return False
    shutil.rmtree(library(root) / voice_id)
    return True


def resolve(voice_id: str, root: Path | str = ".") -> dict:
    """tts_overrides for a dub in this voice. Every engine clones from the
    voice's own sample: engine_reference is emptied, or an engine with its
    own configured clip (ESpeech) would speak in the project owner's voice."""
    v = get(voice_id, root)
    if v is None:
        raise SystemExit(f"voice {voice_id} is not in the library")
    d = library(root) / voice_id
    if v.get("category") == "owner":
        stored = [(f"clip {c['file']}", c) for c in v["clips"]]
    else:
        stored = [(part, v[part]) for part in ("sample", "consent")]
    for label, part in stored:
        f = d / part["file"]
        if not f.exists() or _sha256(f) != part["sha256"]:
            raise SystemExit(f"voice {voice_id}: {label} recording is missing or "
                             f"changed since it was checked; add it again")
    return {"reference_wav": str((d / v["sample"]["file"]).resolve()),
            "reference_text": v["sample"]["text"],
            "engine_reference": {}}


def own_reference_overrides(reference_wav: str, reference_text: str | None) -> dict:
    """tts_overrides for a job that names a reference clip directly."""
    return {"reference_wav": reference_wav,
            "reference_text": reference_text or "",
            "engine_reference": {}}


__all__ = ["OwnerClip", "OwnerVoiceRequest", "Rejected", "VoiceRequest",
           "add", "add_owner", "all_voices",
           "get", "remove", "resolve", "statement"]
