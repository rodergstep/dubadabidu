# SPDX-License-Identifier: AGPL-3.0-or-later
"""The language registry is the only per-language table, and it reproduces
every table it replaced (s3 LANG_NAMES, tts QWEN_LANGS, s2 _GLOSSARY_LEAD,
stress_words STRESS_LANGS) and the ones config.yaml still carries."""
from __future__ import annotations

import typing

import yaml

from dubadabidu.core import languages as L
from dubadabidu.core.config.schema import Config
from tests.paths import REPO


def test_names_qwen_leads_and_stress_rows_are_what_the_code_used() -> None:
    assert {c: L.lang_name(c) for c in L.LANGUAGES} == {
        "en": "English", "fr": "French", "de": "German", "es": "Spanish",
        "ru": "Russian", "pl": "Polish", "uk": "Ukrainian"}
    assert {c: L.qwen_language(c) for c in ("en", "fr", "de", "es", "ru", "uk", "pl", "xx")} == {
        "en": "English", "fr": "French", "de": "German", "es": "Spanish",
        "ru": "Russian", "uk": "Auto", "pl": "Auto", "xx": "Auto"}
    assert (L.glossary_lead("uk"), L.glossary_lead("ru"), L.glossary_lead("en")) == (
        "Словник уроку: ", "Словарь урока: ", "")
    assert L.stress_marking() == ("ru", "uk")


def test_registry_matches_the_tables_config_yaml_ships() -> None:
    cfg = yaml.safe_load((REPO / "config.yaml").read_text(encoding="utf-8"))
    assert cfg["tts"]["edge_voices"] == L.edge_voices()
    assert cfg["mux"]["lang_tags"] == L.sub_tags()
    # ru/uk routing lives in the table (blind-test winners, FINDINGS §2.1u)
    assert L.forced_engines() == {"uk": "zonos3", "ru": "espeech"}
    assert cfg["tts"]["engine_by_lang"] == {}


def test_engine_by_lang_overrides_the_table() -> None:
    from dubadabidu.core.manifest import resolve_engine
    from tests.cfgs import toy_tts
    assert resolve_engine(toy_tts(engine="qwen"), "uk") == "zonos3"
    assert resolve_engine(toy_tts(engine="qwen"), "ru") == "espeech"
    assert resolve_engine(toy_tts(engine="qwen", engine_by_lang={"uk": "qwen"}), "uk") == "qwen"
    assert resolve_engine(toy_tts(engine="qwen", engine_by_lang=None), "en") == "qwen"


def test_a_bakeoff_candidate_is_its_engine_for_every_language() -> None:
    from dubadabidu.core.manifest import resolve_engine
    from dubadabidu.lab.bakeoff.variants import _engine_cfg
    from tests.cfgs import settings
    t = _engine_cfg(settings().tts, "qwen")
    assert [resolve_engine(t, x) for x in ("uk", "en", "ru")] == ["qwen"] * 3


def test_schema_sources_are_the_registry_sources() -> None:
    literal = typing.get_args(Config.model_fields["source_language"].annotation)
    assert set(literal) == set(L.sources())


def test_engine_flag_takes_over_forced_languages_it_can_speak(tmp_path) -> None:
    """`--engine edge` is the no-GPU fixture run: it must not send ru to
    ESpeech or uk to ZONOS3, which exist only on a pod. `--engine qwen` takes
    ru but leaves uk alone (qwen has no Ukrainian, FINDINGS §2.4)."""
    from dubadabidu.core.config.loader import load
    from dubadabidu.core.manifest import resolve_engine
    edge = load(REPO, REPO / "config.yaml", [], "edge").tts
    assert {resolve_engine(edge, x) for x in ("ru", "uk", "en")} == {"edge"}
    qwen = load(REPO, REPO / "config.yaml", [], "qwen").tts
    assert [resolve_engine(qwen, x) for x in ("ru", "uk")] == ["qwen", "zonos3"]
    plain = load(REPO, REPO / "config.yaml", []).tts
    assert [resolve_engine(plain, x) for x in ("ru", "uk", "en")] == ["espeech", "zonos3", "qwen"]


def test_engine_speaks() -> None:
    assert L.engine_speaks("edge", "uk") and L.engine_speaks("espeech", "ru")
    assert not L.engine_speaks("qwen", "uk") and not L.engine_speaks("espeech", "uk")
    assert not L.engine_speaks("edge", "xx")
