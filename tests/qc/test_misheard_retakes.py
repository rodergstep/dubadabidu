# SPDX-License-Identifier: AGPL-3.0-or-later
"""Two retake levers driven by back-transcription, per word.

1. ESpeech ru: a word the previous take lost is retried without its RUAccent
   mark (qc.selection), except words the listener marked mis-stressed.
2. A word lost in EVERY take is the text's problem: the autopilot rewrites the
   line around it (workflows.autopilot._rephrase_systematic) instead of
   marking the segment stuck.
"""
from __future__ import annotations

import struct
import sys
import wave
from pathlib import Path

import pytest

from dubadabidu.core.config.schema import Config, Tts
from dubadabidu.core.text_norm import stress_key, unmark_stress
from dubadabidu.engines import tts as T
from dubadabidu.engines.tts import worker as W
from dubadabidu.qc import selection as SEL
from dubadabidu.qc.backcheck import misheard_words
from dubadabidu.stages import s3_translate as S3
from dubadabidu.workflows import autopilot as AP
from tests.cfgs import settings, tts

TCFG = {"engine": "edge", "best_of": 3, "rank_takes": True,
        "best_of_early_accept": False, "retake_mos_below": 0.0,
        "min_f0st": 0.0, "f0_reroll_max": 0, "reference_wav": ""}


def _wav(p: Path) -> None:
    with wave.open(str(p), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(16000)
        w.writeframes(struct.pack("<h", 1) * 1600)


# ── the word comparison ──────────────────────────────────────────────────

def test_misheard_words_in_norm_domain() -> None:
    got = misheard_words("Стой. Дальше каменоломня, а каменоломня — моя!",
                         "стой дальше каменоломни а моя", "ru")
    assert got == ["каменоломня"]                 # once, punctuation-free


def test_misheard_folds_yo_like_whisper() -> None:
    assert misheard_words("Жёлтая краска", "желтая краска", "ru") == []


def test_stress_key_matches_norm_domain() -> None:
    assert stress_key("Ещё́") == "еще"
    assert stress_key("край") == "край"           # й survives the round trip


# ── gem 2: per-word mark drop ────────────────────────────────────────────

def test_unmark_stress_only_named_words() -> None:
    text = "Да́льше каменоло́мня, а край моя́"
    assert unmark_stress(text, frozenset({"каменоломня"})) \
        == "Да́льше каменоломня, а край моя́"
    assert unmark_stress(text, frozenset()) == text


def test_espeech_prepare_text_honours_unmark(monkeypatch: pytest.MonkeyPatch) -> None:
    import dubadabidu.core.text_norm as TN
    monkeypatch.setattr(TN, "accent_ru",
                        lambda t: t.replace("дальше", "да́льше").replace("моя", "моя́"))
    assert W.prepare_text("espeech", "дальше моя", "ru", frozenset({"моя"})) \
        == "д+альше моя"


def _rig(monkeypatch: pytest.MonkeyPatch, misheard_by_take: list[list[str]],
         protected: frozenset[str] = frozenset()) -> list[tuple[str, ...]]:
    """Fake TTS + back-check; returns tts.stress_unmark as each take saw it."""
    import dubadabidu.qc.backcheck as BC
    import dubadabidu.qc.metrics as QM
    seen: list[tuple[str, ...]] = []

    def fake_synth(text: str, lang: str, out: Path, t: Tts, retries: int = 2) -> None:
        seen.append(t.stress_unmark)
        _wav(Path(out))

    def fake_check(cfg: Config, spoken: str, wav: Path, lang: str) -> tuple[float, list[str]]:
        return 0.5, misheard_by_take[len(seen) - 1]

    monkeypatch.setattr(T, "synthesize", fake_synth)
    monkeypatch.setattr(BC, "segment_check", fake_check)
    monkeypatch.setattr(QM, "mos_min_window", lambda p: 4.0)
    monkeypatch.setattr(SEL, "_f0_delivered", lambda p: 3.0)
    monkeypatch.setattr(SEL, "_never_unmark", lambda lang: protected)
    return seen


def test_wer_reroll_drops_marks_of_lost_words(tmp_path: Path,
                                              monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _rig(monkeypatch, [["каменоломня"], ["моя"], []])
    meta: list[dict] = []
    SEL.synth_best_of("дальше каменоломня моя", "ru", tmp_path / "u_h.wav",
                      tts(**TCFG), meta=meta, verify_cfg=settings(),
                      verify_text="дальше каменоломня моя")
    assert seen == [(), ("каменоломня",), ("каменоломня", "моя")]
    assert meta[0]["misheard"] == ["каменоломня"]
    assert "unmarked" not in meta[0] and meta[2]["unmarked"] == ["каменоломня", "моя"]


def test_listener_marked_words_keep_their_mark(tmp_path: Path,
                                               monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _rig(monkeypatch, [["замок"], ["замок"], []], protected=frozenset({"замок"}))
    SEL.synth_best_of("замок", "ru", tmp_path / "u_h.wav", tts(**TCFG),
                      verify_cfg=settings(), verify_text="замок")
    assert seen == [(), (), ()]


def test_no_unmarking_outside_espeech_ru(tmp_path: Path,
                                         monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _rig(monkeypatch, [["hello"], ["hello"], []])
    SEL.synth_best_of("hello", "en", tmp_path / "u_h.wav", tts(**TCFG),
                      verify_cfg=settings(), verify_text="hello")
    assert seen == [(), (), ()]


# ── gem 1: rewrite the line around a word every take loses ───────────────

def test_systematic_needs_every_take_and_two_of_them() -> None:
    tr = {"text": "Возьмите Каменоломню и моя",
          "takes": [{"misheard": ["каменоломню", "моя"]},
                    {"misheard": ["каменоломню"]}, {"mos_min": 4.0}]}
    assert AP.systematic_misheard(tr) == ["Каменоломню"]   # as written
    assert AP.systematic_misheard({"text": "x", "takes": [{"misheard": ["x"]}]}) == []


def _manifest(tr: dict) -> dict:
    return {"utterances": [{"id": "u1", "text_src": "src", "tr": {"en": tr}}]}


def _patch_manifest(monkeypatch: pytest.MonkeyPatch, man: dict) -> list[dict]:
    saved: list[dict] = []
    monkeypatch.setattr(AP.M, "load", lambda cfg, video: man)
    monkeypatch.setattr(AP.M, "save", lambda cfg, video, m: saved.append(m))
    return saved


def test_rephrase_rewrites_and_drops_stale_variants(monkeypatch: pytest.MonkeyPatch) -> None:
    tr = {"text": "Put on your mitts", "qc_wer": 0.5, "variants": ["mitts on"],
          "takes": [{"misheard": ["mitts"]}, {"misheard": ["mitts"]}]}
    man = _manifest(tr)
    saved = _patch_manifest(monkeypatch, man)
    asked: list[list[str]] = []

    def fake(cfg: Config, lang: str, src: str, text: str, avoid: list[str]) -> str:
        asked.append(avoid)
        return "Put on your mittens"

    monkeypatch.setattr(S3, "rephrase_avoiding", fake)
    assert AP._rephrase_systematic(settings(), "v.mp4", "en", ["u1"]) == ["u1"]
    assert asked == [["mitts"]] and saved
    assert tr["text"] == "Put on your mittens" and "variants" not in tr
    assert tr["rephrased"] == {"from": "Put on your mitts", "avoid": ["mitts"]}
    # once per segment
    assert AP._rephrase_systematic(settings(), "v.mp4", "en", ["u1"]) == []


def test_rephrase_off_when_rewrites_are_not_allowed(monkeypatch: pytest.MonkeyPatch) -> None:
    tr = {"text": "mitts", "qc_wer": 0.5,
          "takes": [{"misheard": ["mitts"]}, {"misheard": ["mitts"]}]}
    _patch_manifest(monkeypatch, _manifest(tr))
    monkeypatch.setattr(S3, "rephrase_avoiding",
                        lambda *a: pytest.fail("must not be asked"))
    cfg = settings({"fit": {"llm_shorten": False}})
    assert AP._rephrase_systematic(cfg, "v.mp4", "en", ["u1"]) == []
    assert tr["text"] == "mitts"


def test_rephrase_answer_still_containing_the_word_is_refused(
        monkeypatch: pytest.MonkeyPatch) -> None:
    cfg = settings()
    monkeypatch.setenv(cfg.translation.api_key_env, "test-key")
    # CI installs no openai; the client is never used once llm.chat is stubbed
    import types
    monkeypatch.setitem(sys.modules, "openai",
                        types.SimpleNamespace(OpenAI=lambda **k: None))
    answers = iter([{"text": "Put on your Mitts now"}, {"text": "Put on your mittens"}])
    monkeypatch.setattr(S3.llm, "chat", lambda *a, **k: next(answers))
    assert S3.rephrase_avoiding(cfg, "en", "src", "Put on your mitts", ["mitts"]) is None
    assert S3.rephrase_avoiding(cfg, "en", "src", "Put on your mitts", ["mitts"]) \
        == "Put on your mittens"
