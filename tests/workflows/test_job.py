# SPDX-License-Identifier: AGPL-3.0-or-later
"""`dubadabidu dub`: job -> manifest -> stages -> result.json, with the
stages faked (they have their own tests)."""
from __future__ import annotations

import io
import json
from pathlib import Path

import pytest
import yaml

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
    monkeypatch.setattr(W, "plan_compute", lambda cfg, job: "local")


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


# ---- where synthesis runs ----

def _cfg(tmp_path, engine="qwen", **remote):
    return settings({"work_dir": str(tmp_path / "work"),
                     "tts": {"engine": engine, "engine_by_lang": {"ru": engine}},
                     "remote": remote})


def _avail(monkeypatch, ok: bool) -> None:
    import dubadabidu.engines.tts as T
    monkeypatch.setattr(T, "engine_available", lambda e, t=None: ok)


def test_auto_stays_local_on_a_capable_machine(tmp_path, monkeypatch) -> None:
    _avail(monkeypatch, True)
    job = _job(tmp_path)
    assert W.plan_compute(_cfg(tmp_path), job, {}, vram_gb=24) == "local"


def test_auto_rents_a_gpu_when_this_machine_cannot(tmp_path, monkeypatch) -> None:
    _avail(monkeypatch, True)
    cfg = _cfg(tmp_path, engine_setup={"qwen": "pip install x"})
    job = _job(tmp_path)
    assert W.plan_compute(cfg, job, {"VAST_API_KEY": "k"}, vram_gb=8) == "remote"
    with pytest.raises(SystemExit, match="VAST_API_KEY"):
        W.plan_compute(cfg, job, {}, vram_gb=8)
    with pytest.raises(SystemExit, match="config.gpu.yaml"):
        W.plan_compute(_cfg(tmp_path), job, {"VAST_API_KEY": "k"}, vram_gb=8)


def test_missing_engines_mean_not_local(tmp_path, monkeypatch) -> None:
    _avail(monkeypatch, False)
    job = _job(tmp_path, options={"compute": "local"})
    with pytest.raises(SystemExit, match="not installed here"):
        W.plan_compute(_cfg(tmp_path), job, {}, vram_gb=80)


def test_edge_needs_no_gpu(tmp_path, monkeypatch) -> None:
    _avail(monkeypatch, True)
    job = _job(tmp_path)
    assert W.plan_compute(_cfg(tmp_path, "edge"), job, {}, vram_gb=0) == "local"


def test_voices_are_staged_into_the_job_dir(tmp_path: Path) -> None:
    clip = tmp_path / "guest.wav"
    clip.write_bytes(b"RIFF-guest")
    man = {"tts_overrides": {"reference_wav": str(clip)},
           "utterances": [{"id": "a", "tts_overrides": {"reference_wav": str(clip)}},
                          {"id": "b"}]}
    wd = tmp_path / "work" / "j"
    W.stage_voices(man, wd)
    staged = Path(man["tts_overrides"]["reference_wav"])
    assert staged.parent == wd / "voices" and staged.read_bytes() == b"RIFF-guest"
    assert man["utterances"][0]["tts_overrides"]["reference_wav"] == str(staged)


def test_remote_synthesis_hands_s4_s5_to_the_pod(tmp_path, monkeypatch) -> None:
    from dubadabidu.infra.remote import orchestrator
    cfg = settings({"work_dir": str(tmp_path / "work")})
    calls: list[str] = []
    _fake_stages(monkeypatch, calls)
    monkeypatch.setattr(W, "plan_compute", lambda cfg, job: "remote")
    seen = {}

    def fake_remote(cfg, videos, langs, task, budget, overlays, stages):
        seen.update(videos=videos, task=task, budget=budget,
                    overlays=overlays, stages=stages)
        man = M.load(cfg, videos[0])
        for st in ("s4", "s5"):
            for lang in langs:
                man["stages"][f"{st}_{lang}"] = "done"
        M.save(cfg, videos[0], man)
        W.STAGES["s5_fit"](cfg, videos[0], langs)   # what the pod's s5 writes
        return True

    monkeypatch.setattr(orchestrator, "remote_run", fake_remote)
    sink = io.StringIO()
    W.run(cfg, _job(tmp_path, options={"budget_usd": 3}), W.Events(sink),
          ["config.gpu.yaml"])
    assert seen["task"] == "run" and seen["budget"] == 3
    assert seen["stages"] == "--from s4_synthesize --to s5_fit"
    assert seen["overlays"][0] == "config.gpu.yaml"
    ov = yaml.safe_load(Path(seen["overlays"][1]).read_text())
    assert ov == {"source_language": "uk", "fit": {"llm_shorten": False}}
    assert calls == ["s1_extract", "s5_fit", "s6_mix", "s7_subtitles"]
    starts = [json.loads(x) for x in sink.getvalue().splitlines()
              if '"stage_start"' in x]
    assert {"stage": "s4_synthesize+s5_fit", "where": "remote"}.items() \
        <= starts[1].items()


def test_unfinished_remote_synthesis_fails_the_job(tmp_path, monkeypatch) -> None:
    from dubadabidu.infra.remote import orchestrator
    cfg = settings({"work_dir": str(tmp_path / "work")})
    _fake_stages(monkeypatch, [])
    monkeypatch.setattr(W, "plan_compute", lambda cfg, job: "remote")
    monkeypatch.setattr(orchestrator, "remote_run", lambda *a, **k: True)
    with pytest.raises(SystemExit, match="did not finish"):
        W.run(cfg, _job(tmp_path), W.Events(None))


def test_a_job_that_cannot_run_anywhere_says_why_in_the_events(
        tmp_path, monkeypatch) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    _avail(monkeypatch, False)
    monkeypatch.delenv("VAST_API_KEY", raising=False)
    sink = io.StringIO()
    with pytest.raises(SystemExit):
        W.run(cfg, _job(tmp_path), W.Events(sink))
    last = json.loads(sink.getvalue().splitlines()[-1])
    assert last["event"] == "job_failed" and last["stage"] == "plan"
    assert "VAST_API_KEY" in last["error"]


def test_editor_stems_replace_separation(tmp_path: Path) -> None:
    (tmp_path / "voice.wav").write_bytes(b"v")
    (tmp_path / "music.wav").write_bytes(b"m")
    job = _job(tmp_path, source={"media": str(tmp_path / "lesson.m4a"), "language": "uk",
                                 "voice": str(tmp_path / "voice.wav"),
                                 "background": str(tmp_path / "music.wav")})
    cmds: list[list[str]] = []
    wd = tmp_path / "work" / "yt-abc_1"
    assert W.stage_stems(job, wd, cmds.append) is True
    # exactly the two files s1 checks before it separates
    assert [c[5] for c in cmds] == [str(tmp_path / "voice.wav"), str(tmp_path / "music.wav")]
    assert [c[-1] for c in cmds] == [str(wd / "vocals.wav"), str(wd / "background.wav")]


def test_a_background_without_a_voice_stem_denoises_the_mix(tmp_path: Path) -> None:
    (tmp_path / "music.wav").write_bytes(b"m")
    job = _job(tmp_path, source={"media": str(tmp_path / "lesson.m4a"), "language": "uk",
                                 "background": str(tmp_path / "music.wav")})
    cmds: list[list[str]] = []
    W.stage_stems(job, tmp_path / "wd", cmds.append)
    assert cmds[0][5] == job.source.media and "afftdn=nf=-25" in cmds[0]


def test_no_background_stem_leaves_separation_to_s1(tmp_path: Path) -> None:
    cmds: list[list[str]] = []
    assert W.stage_stems(_job(tmp_path), tmp_path / "wd", cmds.append) is False
    assert cmds == []


def test_a_missing_stem_fails_before_any_stage(tmp_path: Path, monkeypatch) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    calls: list[str] = []
    _fake_stages(monkeypatch, calls)
    job = _job(tmp_path, source={"media": str(tmp_path / "lesson.m4a"), "language": "uk",
                                 "background": str(tmp_path / "gone.wav")})
    with pytest.raises(SystemExit, match="source.background not found"):
        W.run(cfg, job, W.Events(None))
    assert calls == []
