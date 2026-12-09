# SPDX-License-Identifier: AGPL-3.0-or-later
"""The consent gate (review/voices.py), with the measurements faked: what
passes, what is refused, and that nothing is stored on a refusal."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from dubadabidu.review import voices as V
from tests.cfgs import settings


def _tone(p: Path, seconds: float = 8.0) -> str:
    p.write_bytes(f"audio {p.name} {seconds}".encode())
    return str(p)


@pytest.fixture(autouse=True)
def _no_ffmpeg(monkeypatch):
    """CI has no ffmpeg; the stored copy's format is not what these test."""
    monkeypatch.setattr(V, "_to_wav", lambda src, dst: shutil.copy(src, dst))


def checks(dur=8.0, heard=None, wer=0.05, sim=0.8) -> V.Checks:
    return V.Checks(duration=lambda p: dur,
                    transcribe=lambda cfg, p, lang: heard or "statement",
                    wer=lambda ref, hyp, lang: wer,
                    similarity=lambda a, b: sim)


@pytest.fixture
def req(tmp_path: Path) -> V.VoiceRequest:
    return V.VoiceRequest(name="Olena", language="uk",
                          sample=_tone(tmp_path / "s.m4a"),
                          sample_text="Сьогодні ми малюємо натюрморт.",
                          consent=_tone(tmp_path / "c.m4a", 6.0))


def test_statement_names_the_speaker() -> None:
    assert "Olena" in V.statement("Olena", "uk")
    assert V.statement(" Ann ", "en").startswith("I, Ann, consent")
    with pytest.raises(ValueError):
        V.statement("x", "zz")


def test_a_consenting_voice_is_stored_with_its_evidence(tmp_path, req) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    rec = V.add(cfg, req, tmp_path, checks())
    d = tmp_path / "voices" / rec["voice_id"]
    assert (d / "sample.wav").exists() and (d / "consent.wav").exists()
    assert rec["consent"]["statement"] == V.statement("Olena", "uk")
    assert rec["consent"]["speaker_similarity"] == 0.8
    assert json.loads((d / "voice.json").read_text())["name"] == "Olena"
    assert [v["voice_id"] for v in V.all_voices(tmp_path)] == [rec["voice_id"]]

    over = V.resolve(rec["voice_id"], tmp_path)
    assert over == {"reference_wav": str((d / "sample.wav").resolve()),
                    "reference_text": "Сьогодні ми малюємо натюрморт.",
                    "engine_reference": {}}


@pytest.mark.parametrize("kw,reason", [
    ({"wer": 0.6}, "does not read the statement"),
    ({"sim": 0.2}, "same speaker"),
    ({"dur": 30.0}, "it must be 6-12 s"),
])
def test_a_failed_check_stores_nothing(tmp_path, req, kw, reason) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    with pytest.raises(V.Rejected) as e:
        V.add(cfg, req, tmp_path, checks(**kw))
    assert any(reason in r for r in e.value.reasons)
    assert V.all_voices(tmp_path) == []


def test_missing_files_and_unknown_languages_are_refused(tmp_path, req) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    bad = req.model_copy(update={"consent": str(tmp_path / "nope.wav"),
                                 "language": "zz"})
    with pytest.raises(V.Rejected) as e:
        V.add(cfg, bad, tmp_path, checks())
    assert len(e.value.reasons) == 2


def test_a_tampered_recording_blocks_the_voice(tmp_path, req) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    rec = V.add(cfg, req, tmp_path, checks())
    sample = tmp_path / "voices" / rec["voice_id"] / "sample.wav"
    sample.write_bytes(sample.read_bytes() + b"\0")
    with pytest.raises(SystemExit, match="changed since consent"):
        V.resolve(rec["voice_id"], tmp_path)


def test_remove_deletes_the_recordings(tmp_path, req) -> None:
    cfg = settings({"work_dir": str(tmp_path / "work")})
    rec = V.add(cfg, req, tmp_path, checks())
    assert V.remove(rec["voice_id"], tmp_path)
    assert not (tmp_path / "voices" / rec["voice_id"]).exists()
    assert not V.remove(rec["voice_id"], tmp_path)
    assert V.get("../../etc", tmp_path) is None
