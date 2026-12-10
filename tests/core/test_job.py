# SPDX-License-Identifier: AGPL-3.0-or-later
"""The dub job contract (core/job.py): what it accepts and what it refuses."""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest

from dubadabidu.core import job as J

GOOD = {
    "version": 1,
    "job_id": "yt-abc_1",
    "source": {"media": "lesson.m4a", "language": "uk"},
    "segments": [
        {"id": "s1", "start": 0.0, "end": 2.0, "text": "Привіт"},
        {"id": "s2", "start": 2.5, "end": 4.0, "text": "Сьогодні пензлі"},
    ],
    "targets": {
        "en": [{"id": "s1", "text": "Hi"},
               {"id": "s2", "text": "Today, brushes", "variants": ["Brushes"]}],
        "ru": [{"id": "s1", "text": "Привет"}, {"id": "s2", "text": "Сегодня кисти"}],
    },
}


def bad(mut) -> str:
    data = copy.deepcopy(GOOD)
    mut(data)
    with pytest.raises(J.JobError) as e:
        J.parse(data)
    return str(e.value)


def test_a_good_job_parses_with_defaults() -> None:
    job = J.parse(GOOD)
    assert job.langs == ["en", "ru"]
    assert job.options.allow_llm_shorten is False
    assert job.options.mux is False
    assert job.voice.reference_wav is None


def test_every_target_must_translate_every_segment() -> None:
    msg = bad(lambda d: d["targets"]["en"].pop())
    assert "missing ['s2']" in msg


def test_unknown_segment_in_a_target_is_refused() -> None:
    msg = bad(lambda d: d["targets"]["ru"].append({"id": "s9", "text": "x"}))
    assert "unknown ['s9']" in msg


def test_the_source_language_is_never_a_target() -> None:
    def mut(d):
        d["targets"]["uk"] = [{"id": "s1", "text": "a"}, {"id": "s2", "text": "b"}]
    assert "is the source language" in bad(mut)


def test_languages_come_from_the_language_table() -> None:
    assert "not a source language" in bad(lambda d: d["source"].update(language="en"))
    def mut(d):
        d["targets"]["xx"] = d["targets"].pop("en")
    assert "not a target language" in bad(mut)


def test_segments_are_ordered_and_do_not_overlap() -> None:
    assert "overlap" in bad(lambda d: d["segments"][1].update(start=1.5))
    assert "end" in bad(lambda d: d["segments"][0].update(end=0.0))
    assert "not unique" in bad(lambda d: d["segments"][1].update(id="s1"))


def test_ids_must_be_file_name_safe() -> None:
    assert "must match" in bad(lambda d: d["segments"][0].update(id="../x"))
    assert "must match" in bad(lambda d: d.update(job_id="a b"))


def test_unknown_keys_and_versions_are_refused() -> None:
    assert "Extra inputs" in bad(lambda d: d.update(colour="red"))
    assert "not supported" in bad(lambda d: d.update(version=2))


def test_empty_translation_text_is_refused() -> None:
    bad(lambda d: d["targets"]["en"][0].update(text=""))


def test_load_resolves_paths_against_the_job_file(tmp_path: Path) -> None:
    data = copy.deepcopy(GOOD)
    data["voice"] = {"reference_wav": "voices/me.wav", "reference_text": "Я"}
    data["options"] = {"output_dir": "/abs/out"}
    p = tmp_path / "job.json"
    p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    job = J.load(p)
    assert job.source.media == str(tmp_path / "lesson.m4a")
    assert job.voice.reference_wav == str(tmp_path / "voices" / "me.wav")
    assert job.options.output_dir == "/abs/out"


def test_load_reports_an_unreadable_file(tmp_path: Path) -> None:
    p = tmp_path / "job.json"
    p.write_text("{not json", encoding="utf-8")
    with pytest.raises(J.JobError, match="cannot read"):
        J.load(p)


def test_a_voice_comes_from_the_library_or_a_clip_not_both() -> None:
    msg = bad(lambda d: d.update(voice={"voice_id": "abc", "reference_wav": "/x.wav"}))
    assert "not both" in msg


def test_segments_may_name_speakers_that_have_voices() -> None:
    data = copy.deepcopy(GOOD)
    data["speakers"] = {"guest": {"voice_id": "0123456789abcdef"}}
    data["segments"][1]["speaker"] = "guest"
    job = J.parse(data)
    assert job.segments[1].speaker == "guest"
    assert job.voice_ids() == ["0123456789abcdef"]
    data["segments"][0]["speaker"] = "host"
    with pytest.raises(J.JobError, match="no voice in speakers"):
        J.parse(data)


def test_stem_paths_are_relative_to_the_job_file(tmp_path: Path) -> None:
    data = copy.deepcopy(GOOD)
    data["source"].update(voice="stems/voice.wav", background="/abs/music.wav")
    f = tmp_path / "job.json"
    f.write_text(json.dumps(data), encoding="utf-8")
    job = J.load(f)
    assert job.source.voice == str(tmp_path / "stems" / "voice.wav")
    assert job.source.background == "/abs/music.wav"
