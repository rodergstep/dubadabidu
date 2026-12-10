# SPDX-License-Identifier: AGPL-3.0-or-later
"""`dubadabidu dub`: job -> manifest -> stages -> result.json, with the
stages faked (they have their own tests)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest

from dubadabidu.core import job as J
from dubadabidu.core import manifest as M
from dubadabidu.workflows import job as W
from tests.cfgs import settings
from tests.core.test_job import GOOD


def _job(tmp: Path, **over) -> J.Job:
    media = tmp / "lesson.m4a"
    media.write_bytes(b"not really audio")
    data = json.loads(json.dumps(GOOD))
    data["source"]["media"] = str(media)
    data.update(over)
    return J.parse(data)


def test_manifest_looks_like_s2_and_s3_ran(tmp_path: Path) -> None:
    job = _job(tmp_path, voice={"reference_wav": "/v/me.wav"})
    man = W.build_manifest(job, 5.0, None)
    assert man["stages"] == {"s2": "done", "s3_en": "done", "s3_ru": "done"}
    assert [u["id"] for u in man["utterances"]] == ["s1", "s2"]
    u2 = man["utterances"][1]
    assert u2["text_src"] == "Сьогодні пензлі"
    assert u2["tr"]["en"] == {"text": "Today, brushes", "variants": ["Brushes"]}
    assert man["duration"] == 5.0
    # engine_reference emptied: ESpeech's own configured clip is the owner's
    assert man["tts_overrides"] == {"reference_wav": "/v/me.wav",
                                    "reference_text": "", "engine_reference": {}}


def test_a_resubmit_keeps_unchanged_segments_and_resets_changed_ones(
        tmp_path: Path) -> None:
    job = _job(tmp_path)
    old = W.build_manifest(job, 5.0, None)
    for u in old["utterances"]:
        for tr in u["tr"].values():
            tr.update(takes=[{"path": "x"}], fit="ok", human_verdict="accept")
    data = json.loads(json.dumps(GOOD))
    data["source"]["media"] = job.source.media
    data["targets"]["en"][0]["text"] = "Hello"          # s1/en edited
    data["segments"][1]["end"] = 4.2                     # s2 retimed: all langs
    new = W.build_manifest(J.parse(data), 5.0, old)
    s1, s2 = new["utterances"]
    assert s1["tr"]["en"] == {"text": "Hello", "variants": []}
    assert s1["tr"]["ru"]["human_verdict"] == "accept"   # untouched, kept
    assert "takes" not in s2["tr"]["en"] and "takes" not in s2["tr"]["ru"]


def test_job_config_applies_source_language_and_fit_policy(tmp_path: Path) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    data = json.loads(json.dumps(GOOD))
    data["source"]["language"] = "ru"
    data["targets"].pop("ru")
    data["source"]["media"] = str(tmp_path / "m.wav")
    c = W.job_config(cfg, J.parse(data))
    assert c.source_language == "ru"
    assert c.fit.llm_shorten is False
    assert cfg.fit.llm_shorten is True                   # the CLI default is untouched


def test_job_id_names_the_work_dir_and_follows_the_media(tmp_path: Path) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    job = _job(tmp_path)
    video = W.job_video(cfg, job)
    assert M.video_workdir(cfg, video) == tmp_path / "work" / "yt-abc_1"
    assert Path(video).resolve() == Path(job.source.media).resolve()
    other = tmp_path / "other.m4a"
    other.write_bytes(b"x")
    moved = job.model_copy(update={"source": job.source.model_copy(
        update={"media": str(other)})})
    video2 = W.job_video(cfg, moved)
    assert Path(video2).resolve() == other.resolve()
    # no job_id: the media itself, as `run` would use it
    anon = job.model_copy(update={"job_id": None})
    assert W.job_video(cfg, anon) == str(Path(job.source.media).resolve())


def _fake_stages(monkeypatch, calls: list[str], fail: str | None = None) -> None:
    def make(name):
        def stage(cfg, video, langs):
            calls.append(name)
            if name == fail:
                raise RuntimeError("boom")
            if name == "s5_fit":
                man = M.load(cfg, video)
                for u in man["utterances"]:
                    for lang in langs:
                        tr = u["tr"][lang]
                        tr.update(fit="ok", tempo=1.0, fitted_text=tr["text"],
                                  placed_start=u["start"], placed_end=u["end"],
                                  drift=0.0, synth_engine="qwen")
                    if u["id"] == "s2":
                        tr = u["tr"]["en"]
                        tr.update(fit="shortened", fitted_text="Brushes")
                M.save(cfg, video, man)
            if name == "s6_mix":
                wd = M.video_workdir(cfg, video)
                for lang in langs:
                    (wd / f"dub_{lang}.m4a").write_bytes(b"m4a")
                    (wd / f"subs_{lang}.srt").write_text("1\n", encoding="utf-8")
        return stage
    monkeypatch.setattr(W, "STAGES", {n: make(n) for n in W.STAGES})
    monkeypatch.setattr(W, "_duration", lambda media: 5.0)


def test_run_emits_events_and_writes_the_result(tmp_path: Path, monkeypatch) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    calls: list[str] = []
    _fake_stages(monkeypatch, calls)
    sink = io.StringIO()
    path = W.run(cfg, _job(tmp_path), W.Events(sink))

    assert calls == ["s1_extract", "s4_synthesize", "s5_fit", "s6_mix", "s7_subtitles"]
    events = [json.loads(line) for line in sink.getvalue().splitlines()]
    assert [e["event"] for e in events][0] == "job_start"
    assert events[-1]["event"] == "job_done"
    assert sum(e["event"] == "stage_done" for e in events) == 5

    result = json.loads(path.read_text(encoding="utf-8"))
    assert path.parent == tmp_path / "work" / "yt-abc_1" / "out"
    en = result["languages"]["en"]
    assert en["summary"]["shortened"] == 1
    s2 = en["segments"][1]
    assert s2["needs_review"] is True and s2["spoken_text"] == "Brushes"
    assert result["needs_review"] == 1
    assert Path(en["files"]["audio"]).read_bytes() == b"m4a"


def test_mux_runs_only_when_asked(tmp_path: Path, monkeypatch) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    calls: list[str] = []
    _fake_stages(monkeypatch, calls)
    monkeypatch.setattr(W, "_has_video", lambda media: True)
    W.run(cfg, _job(tmp_path, options={"mux": True}), W.Events(None))
    assert calls[-1] == "s8_mux"


def test_mux_needs_a_video_stream(tmp_path: Path, monkeypatch) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    monkeypatch.setattr(W, "_has_video", lambda media: False)
    with pytest.raises(SystemExit, match="needs a video"):
        W.run(cfg, _job(tmp_path, options={"mux": True}), W.Events(None))


def test_a_failing_stage_is_reported_then_raised(tmp_path: Path, monkeypatch) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    calls: list[str] = []
    _fake_stages(monkeypatch, calls, fail="s4_synthesize")
    sink = io.StringIO()
    with pytest.raises(RuntimeError):
        W.run(cfg, _job(tmp_path), W.Events(sink))
    last = json.loads(sink.getvalue().splitlines()[-1])
    assert last == {**last, "event": "job_failed", "stage": "s4_synthesize",
                    "error": "boom"}


def test_a_library_voice_resolves_to_its_sample(tmp_path: Path, monkeypatch) -> None:
    from dubadabidu.review import voices
    seen = []
    monkeypatch.setattr(voices, "resolve", lambda vid, root=".": seen.append(vid)
                        or {"reference_wav": "/lib/x/sample.wav",
                            "reference_text": "t", "engine_reference": {}})
    job = _job(tmp_path, voice={"voice_id": "0123456789abcdef"})
    man = W.build_manifest(job, 5.0, None)
    assert seen == ["0123456789abcdef"]
    assert man["tts_overrides"]["reference_wav"] == "/lib/x/sample.wav"


def test_each_speaker_gets_its_own_voice(tmp_path: Path) -> None:
    data = json.loads(json.dumps(GOOD))
    data["source"]["media"] = str(tmp_path / "m.m4a")
    data["speakers"] = {"guest": {"reference_wav": "/v/guest.wav",
                                  "reference_text": "g"}}
    data["segments"][1]["speaker"] = "guest"
    man = W.build_manifest(J.parse(data), 5.0, None)
    host, guest = man["utterances"]
    assert "tts_overrides" not in host and "speaker" not in host
    assert guest["speaker"] == "guest"
    assert guest["tts_overrides"]["reference_wav"] == "/v/guest.wav"
    assert guest["tts_overrides"]["engine_reference"] == {}
    # re-assigning a segment to another speaker drops its takes
    for tr in guest["tr"].values():
        tr["takes"] = [{"path": "x"}]
    data["segments"][1].pop("speaker")
    again = W.build_manifest(J.parse(data), 5.0, man)
    assert "takes" not in again["utterances"][1]["tr"]["en"]
