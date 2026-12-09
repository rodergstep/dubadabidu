# SPDX-License-Identifier: AGPL-3.0-or-later
"""`dubadabidu dub <job.json>`: voice text another app already approved.

The contract is core/job.py. This module turns a job into a manifest, runs
s1 + s4..s7 (+ s8 when asked) on it, and writes `result.json` plus the
per-language files into the output directory.

Progress is a stream of JSON lines, one event per line, for the host app to
read (`--events -` puts them on stdout and moves everything else, including
child processes, to stderr):

    {"event": "job_start", "job_id": ..., "langs": [...], "stages": [...]}
    {"event": "stage_start", "stage": "s4_synthesize"}
    {"event": "stage_done", "stage": "s4_synthesize", "seconds": 812.4}
    {"event": "job_done", "result": "/abs/out/result.json", "needs_review": 3}
    {"event": "job_failed", "stage": "s5_fit", "error": "..."}

Re-submitting a job with the same job_id reuses work/<job_id>/: segments
whose text did not change keep their takes (the content-hash cache), so
fixing three sentences re-synthesizes three sentences.
"""
from __future__ import annotations

import json
import logging
import os
import shutil
import subprocess
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import IO

from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import Config, derive
from dubadabidu.core.job import Job, Voice
from dubadabidu.review import voices
from dubadabidu.stages import (s1_extract, s4_synthesize, s5_fit, s6_mix,
                               s7_subtitles, s8_mux)

log = logging.getLogger("dubadabidu.job")

RESULT_VERSION = 1
# fit verdicts a human should hear before the track is published: the dub
# speaks a shorter variant, or did not fit its slot at all
_REVIEW_FITS = ("shortened", "overflow")

Stage = Callable[[Config, str, list[str]], None]
STAGES: dict[str, Stage] = {
    "s1_extract":    lambda c, v, l: s1_extract.run(c, v),
    "s4_synthesize": s4_synthesize.run,
    "s5_fit":        s5_fit.run,
    "s6_mix":        s6_mix.run,
    "s7_subtitles":  s7_subtitles.run,
    "s8_mux":        s8_mux.run,
}


class Events:
    """JSON-lines progress sink. A None stream drops events."""

    def __init__(self, stream: IO[str] | None) -> None:
        self.stream = stream

    def emit(self, event: str, **fields: object) -> None:
        if self.stream is None:
            return
        self.stream.write(json.dumps({"event": event, "ts": round(time.time(), 3),
                                      **fields}, ensure_ascii=False) + "\n")
        self.stream.flush()


def job_video(cfg: Config, job: Job) -> str:
    """The path the stages see as `video`. Without a job_id it is the media
    itself (work/<media stem>/, as for `run`). With one, a link named after
    the job, so work/<job_id>/ is the job's and re-submits find their cache."""
    media = Path(job.source.media).resolve()
    if job.job_id is None:
        return str(media)
    link_dir = Path(cfg.work_dir) / ".jobs"
    link_dir.mkdir(parents=True, exist_ok=True)
    link = link_dir / f"{job.job_id}{media.suffix}"
    if link.is_symlink() or link.exists():
        if link.resolve() != media:
            link.unlink()
    if not link.exists():
        link.symlink_to(media)
    return str(link)


def _duration(media: str) -> float:
    return float(subprocess.check_output(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "csv=p=0", media]).strip())


def build_manifest(job: Job, duration: float, old: dict | None) -> dict:
    """The manifest s4..s7 expect, as s2 + s3 would have left it. A target
    whose text and variants are unchanged since `old` keeps its whole entry
    (takes, fit, human verdicts); anything else starts fresh."""
    prev = {u["id"]: u for u in (old or {}).get("utterances", [])}
    speaker_overrides = {label: _overrides(v) for label, v in job.speakers.items()}
    utterances = []
    for seg in job.segments:
        p = prev.get(seg.id)
        same_src = p is not None and (p.get("start"), p.get("end"),
                                      p.get("text_src"), p.get("speaker")) \
            == (seg.start, seg.end, seg.text, seg.speaker)
        tr: dict[str, dict] = {}
        for lang, rows in job.targets.items():
            row = next(r for r in rows if r.id == seg.id)
            fresh = {"text": row.text, "variants": list(row.variants)}
            kept = (p or {}).get("tr", {}).get(lang) if same_src else None
            if kept and kept.get("text") == row.text \
                    and list(kept.get("variants") or []) == list(row.variants):
                tr[lang] = kept
            else:
                tr[lang] = fresh
        u = {"id": seg.id, "start": seg.start, "end": seg.end,
             "text_src": seg.text, "tr": tr}
        if seg.speaker is not None:
            u["speaker"] = seg.speaker
            u["tts_overrides"] = speaker_overrides[seg.speaker]
        utterances.append(u)
    man: dict = {"video": job.source.media, "duration": duration,
                 "stages": {"s2": "done", **{f"s3_{l}": "done" for l in job.langs}},
                 "utterances": utterances, "job_id": job.job_id}
    overrides = voice_overrides(job)
    if overrides:
        man["tts_overrides"] = overrides
    return man


def voice_overrides(job: Job, root: Path | str = ".") -> dict:
    """The job's voice as manifest tts_overrides."""
    return _overrides(job.voice, root)


def _overrides(v: Voice, root: Path | str = ".") -> dict:
    """A voice as tts_overrides. Both forms empty engine_reference: an engine
    with its own configured clip (ESpeech, in config.gpu.yaml) would
    otherwise speak in the project owner's voice."""
    if v.voice_id:
        return voices.resolve(v.voice_id, root)
    if v.reference_wav:
        return voices.own_reference_overrides(v.reference_wav, v.reference_text)
    return {}


def job_config(cfg: Config, job: Job) -> Config:
    """cfg with the job's source language and fit policy applied."""
    return cfg.model_copy(update={
        "source_language": job.source.language,
        "fit": derive(cfg.fit, llm_shorten=job.options.allow_llm_shorten)})


def output_dir(cfg: Config, job: Job, video: str) -> Path:
    if job.options.output_dir:
        return Path(job.options.output_dir).resolve()
    return M.video_workdir(cfg, video) / "out"


def collect(cfg: Config, job: Job, video: str, out: Path) -> dict:
    """Copy each language's files to `out` and describe them, per segment."""
    man = M.load(cfg, video)
    wd = M.video_workdir(cfg, video)
    out.mkdir(parents=True, exist_ok=True)
    langs: dict[str, dict] = {}
    needs_review = 0
    for lang in job.langs:
        files = {}
        for key, name in (("audio", f"dub_{lang}.m4a"),
                          ("vocals", f"dub_{lang}_vocals.wav"),
                          ("subtitles", f"subs_{lang}.srt")):
            src = wd / name
            if src.exists():
                shutil.copy2(src, out / name)
                files[key] = str(out / name)
        segs, summary = [], {"ok": 0, "stretched": 0, "shortened": 0, "overflow": 0}
        for u in man["utterances"]:
            tr = u["tr"][lang]
            fit = tr.get("fit", "ok")
            summary[fit] = summary.get(fit, 0) + 1
            review = fit in _REVIEW_FITS or bool(tr.get("drift_exceeded")) \
                or tr.get("fitted_text", tr["text"]) != tr["text"]
            needs_review += review
            segs.append({
                "id": u["id"], "speaker": u.get("speaker"), "fit": fit, "tempo": tr.get("tempo"),
                "spoken_text": tr.get("fitted_text", tr["text"]),
                "placed_start": tr.get("placed_start"),
                "placed_end": tr.get("placed_end"),
                "drift": tr.get("drift"),
                "engine": tr.get("synth_engine"),
                "needs_review": review})
        langs[lang] = {"files": files, "summary": summary, "segments": segs}
    return {"version": RESULT_VERSION, "job_id": job.job_id, "status": "done",
            "source_language": job.source.language, "languages": langs,
            "needs_review": needs_review}


def run(cfg: Config, job: Job, events: Events) -> Path:
    """Run the job; returns the result.json path. Raises on failure, after
    emitting job_failed."""
    media = job.source.media
    if not Path(media).exists():
        raise SystemExit(f"source.media not found: {media}")
    if job.options.mux and not _has_video(media):
        raise SystemExit("options.mux needs a video file; source.media has no "
                         "video stream")
    cfg = job_config(cfg, job)
    video = job_video(cfg, job)
    old = None
    mp = M.manifest_path(cfg, video)
    if mp.exists():
        old = json.loads(mp.read_text(encoding="utf-8"))
    M.save(cfg, video, build_manifest(job, _duration(media), old))

    names = [n for n in STAGES if n != "s8_mux" or job.options.mux]
    events.emit("job_start", job_id=job.job_id, langs=job.langs, stages=names,
                segments=len(job.segments))
    for name in names:
        events.emit("stage_start", stage=name)
        t0 = time.monotonic()
        try:
            STAGES[name](cfg, video, job.langs)
        except BaseException as e:
            events.emit("job_failed", stage=name, error=str(e) or type(e).__name__)
            raise
        events.emit("stage_done", stage=name,
                    seconds=round(time.monotonic() - t0, 1))

    out = output_dir(cfg, job, video)
    result = collect(cfg, job, video, out)
    path = out / "result.json"
    path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    events.emit("job_done", result=str(path), needs_review=result["needs_review"])
    return path


def _has_video(media: str) -> bool:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v", "-show_entries",
         "stream=index", "-of", "csv=p=0", media],
        capture_output=True, text=True)
    return bool(out.stdout.strip())


def events_to_stdout() -> IO[str]:
    """Keep the real stdout for events only. Everything else that writes to
    fd 1 from here on (stage print()s, ffmpeg, worker processes) lands on
    stderr, so the host app can parse stdout line by line."""
    sys.stdout.flush()
    stream = os.fdopen(os.dup(1), "w", encoding="utf-8", buffering=1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    return stream
