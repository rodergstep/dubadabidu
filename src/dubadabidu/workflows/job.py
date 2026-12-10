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

Synthesis (s4 + s5) runs where `options.compute` says (`plan_compute`):
locally when this machine can, else on a rented Vast.ai instance through
infra/remote, as `remote run` does. Then it is one step in the events:
`{"event": "stage_start", "stage": "s4_synthesize+s5_fit", "where": "remote"}`.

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
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import IO

from dubadabidu.core import dub_api
from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import Config, derive
from dubadabidu.core.job import Job, Voice
from dubadabidu.review import voices
from dubadabidu.stages import (s1_extract, s4_synthesize, s5_fit, s6_mix,
                               s7_subtitles, s8_mux)

log = logging.getLogger("dubadabidu.job")

GPU_MIN_VRAM_GB = 16            # the Vast offer search's floor (config.gpu.yaml)
POD_STAGES = ("s4_synthesize", "s5_fit")

RESULT_VERSION = dub_api.RESULT_VERSION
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
    result = {"version": RESULT_VERSION, "job_id": job.job_id, "status": "done",
              "source_language": job.source.language, "languages": langs,
              "needs_review": needs_review}
    # the contract (core/dub_api.Result) is what hosts test against: never
    # write a result.json that breaks it
    dub_api.Result.model_validate(result)
    return result


def _cuda_vram_gb() -> float:
    """Memory of the first CUDA GPU, 0 when there is none (or no torch)."""
    try:
        import torch
        if not torch.cuda.is_available():
            return 0.0
        return torch.cuda.get_device_properties(0).total_memory / 1024 ** 3
    except Exception:
        return 0.0


def local_synthesis(cfg: Config, job: Job, vram_gb: float | None = None) -> str | None:
    """None when this machine can synthesize the job, else why not."""
    from dubadabidu.engines.tts import engine_available
    t = cfg.tts
    engines = {M.resolve_engine(t, lang) for lang in job.langs}
    missing = sorted(e for e in engines if not engine_available(e, t))
    if missing:
        return f"engine(s) not installed here: {', '.join(missing)}"
    if engines <= {"edge"}:
        return None                      # a network service: no GPU needed
    vram = _cuda_vram_gb() if vram_gb is None else vram_gb
    if vram < GPU_MIN_VRAM_GB:
        return (f"no CUDA GPU with {GPU_MIN_VRAM_GB} GB here"
                + (f" (found {vram:.0f} GB)" if vram else ""))
    return None


def plan_compute(cfg: Config, job: Job, env: dict[str, str] | None = None,
                 vram_gb: float | None = None) -> str:
    """'local' or 'remote' for s4+s5, per options.compute. Raises SystemExit
    with the reason when the asked-for place cannot work."""
    env = dict(os.environ) if env is None else env
    want = job.options.compute
    why_not_local = local_synthesis(cfg, job, vram_gb) if want != "remote" else "asked"
    if want == "local":
        if why_not_local:
            raise SystemExit(f"options.compute is local, but {why_not_local}")
        return "local"
    if want == "auto" and not why_not_local:
        return "local"
    if not env.get("VAST_API_KEY"):
        raise SystemExit(
            ("cannot synthesize here (" + why_not_local + ") and "
             if want == "auto" else "options.compute is remote, but ")
            + "VAST_API_KEY is not set for a rented GPU")
    if not cfg.remote.engine_setup:
        raise SystemExit("remote synthesis needs the GPU profile: run with "
                         "--overlay config.gpu.yaml")
    if want == "auto":
        log.info("synthesis goes to a rented GPU: %s", why_not_local)
    return "remote"


def stage_stems(job: Job, wd: Path,
                run: Callable[[list[str]], object] = subprocess.check_call) -> bool:
    """Write the job's editor stems where s1 caches its separation
    (work/<job>/vocals.wav + background.wav), so s1 skips BS-RoFormer and s6
    mixes the dub over the creator's own music and effects. Rewritten on every
    submit, since the host may have replaced a stem. Returns whether it ran:
    without `source.background` s1 separates as usual."""
    src = job.source
    if not src.background:
        return False
    wd.mkdir(parents=True, exist_ok=True)
    ff = ["ffmpeg", "-y", "-v", "error", "-i"]
    # the formats s1 itself writes: 16 kHz mono vocals (for ASR), bed at 44.1k
    if src.voice:
        run([*ff, src.voice, "-vn", "-ac", "1", "-ar", "16000", str(wd / "vocals.wav")])
    else:
        run([*ff, src.media, "-vn", "-af", "afftdn=nf=-25", "-ac", "1",
             "-ar", "16000", str(wd / "vocals.wav")])
    run([*ff, src.background, "-vn", "-ar", "44100", str(wd / "background.wav")])
    return True


def stage_voices(man: dict, wd: Path) -> None:
    """Copy every reference clip the manifest names into work/<job>/voices/,
    named by content, and point the manifest at the copy. The GPU instance
    receives work/<job>/ but nothing else of this machine (not voices/, not
    an absolute path), and a content-named copy keeps cache keys stable."""
    import hashlib
    staged: dict[str, str] = {}

    def stage(over: dict | None) -> None:
        src = (over or {}).get("reference_wav")
        if not src:
            return
        if src not in staged:
            data = Path(src).read_bytes()
            dest = wd / "voices" / f"{hashlib.sha256(data).hexdigest()[:12]}{Path(src).suffix}"
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                dest.write_bytes(data)
            staged[src] = str(dest)
        over["reference_wav"] = staged[src]

    stage(man.get("tts_overrides"))
    for u in man["utterances"]:
        stage(u.get("tts_overrides"))


def job_overlay(cfg: Config, job: Job, wd: Path) -> str:
    """The job's config changes as an overlay file in work/<job>/, so the GPU
    instance (which reads files, not this process) applies them too."""
    import yaml
    p = wd / "job.overlay.yaml"
    p.write_text(yaml.safe_dump({"source_language": job.source.language,
                                 "fit": {"llm_shorten": job.options.allow_llm_shorten}}),
                 encoding="utf-8")
    try:                    # the pod resolves overlays against ITS project root
        return str(p.resolve().relative_to(Path.cwd().resolve()))
    except ValueError:
        return str(p)


def _remote_synthesis(cfg: Config, job: Job, video: str,
                      overlays: Sequence[str]) -> None:
    from dubadabidu.infra.remote import orchestrator
    wd = M.video_workdir(cfg, video)
    ok = orchestrator.remote_run(
        cfg, [video], job.langs, "run", job.options.budget_usd,
        overlays=[*overlays, job_overlay(cfg, job, wd)],
        stages=f"--from {POD_STAGES[0]} --to {POD_STAGES[-1]}")
    done = M.load(cfg, video).get("stages", {})
    unfinished = [f"{st.split('_')[0]}_{lang}" for st in POD_STAGES
                  for lang in job.langs
                  if done.get(f"{st.split('_')[0]}_{lang}") != "done"]
    if not ok or unfinished:
        raise SystemExit("remote synthesis did not finish"
                         + (f" ({', '.join(unfinished)})" if unfinished else "")
                         + "; re-submit to resume from the cache")


def run(cfg: Config, job: Job, events: Events,
        overlays: Sequence[str] = ()) -> Path:
    """Run the job; returns the result.json path. Raises on failure, after
    emitting job_failed. `overlays` are the caller's, forwarded to a GPU
    instance if synthesis goes there."""
    media = job.source.media
    for field, p in (("media", media), ("voice", job.source.voice),
                     ("background", job.source.background)):
        if p and not Path(p).exists():
            raise SystemExit(f"source.{field} not found: {p}")
    if job.options.mux and not _has_video(media):
        raise SystemExit("options.mux needs a video file; source.media has no "
                         "video stream")
    cfg = job_config(cfg, job)
    try:
        where = plan_compute(cfg, job)
    except SystemExit as e:      # the host reads why from the event stream
        events.emit("job_failed", stage="plan", error=str(e))
        raise
    video = job_video(cfg, job)
    old = None
    mp = M.manifest_path(cfg, video)
    if mp.exists():
        old = json.loads(mp.read_text(encoding="utf-8"))
    man = build_manifest(job, _duration(media), old)
    stage_voices(man, M.video_workdir(cfg, video))
    stems = stage_stems(job, M.video_workdir(cfg, video))
    M.save(cfg, video, man)

    names = [n for n in STAGES if n != "s8_mux" or job.options.mux]
    steps: list[tuple[str, Callable[[], None], str]] = []
    for name in names:
        if where == "remote" and name in POD_STAGES:
            if name == POD_STAGES[0]:
                steps.append(("+".join(POD_STAGES),
                              lambda: _remote_synthesis(cfg, job, video, overlays),
                              "remote"))
            continue
        steps.append((name, (lambda n=name: STAGES[n](cfg, video, job.langs)), "local"))

    events.emit("job_start", job_id=job.job_id, langs=job.langs, stages=names,
                segments=len(job.segments), synthesis=where,
                separation="stems" if stems else "auto")
    for name, step, at in steps:
        events.emit("stage_start", stage=name, where=at)
        t0 = time.monotonic()
        try:
            step()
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
