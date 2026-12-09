# SPDX-License-Identifier: AGPL-3.0-or-later
"""Pure-logic tests: config overlay merge, per-lang engine routing, cache-safe
hashing for the GPU phase."""


from dubadabidu.core.logic import deep_merge
from dubadabidu.core.manifest import resolve_engine, synth_hash
from tests.paths import REPO, config, source
from tests.cfgs import toy_tts

TTS = {"engine": "chatterbox", "reference_wav": "ref/r.wav",
       "cfg_weight": 0.0, "exaggeration": 0.55}


def test_deep_merge_nested_and_replace():
    base = {"tts": {"engine": "chatterbox", "best_of": 3}, "languages": ["en", "ru"]}
    over = {"tts": {"best_of": 5}, "languages": ["fr"]}
    out = deep_merge(base, over)
    assert out["tts"] == {"engine": "chatterbox", "best_of": 5}
    assert out["languages"] == ["fr"]          # lists replace, not merge
    assert base["tts"]["best_of"] == 3         # base untouched


def test_resolve_engine_default_and_override():
    assert resolve_engine(toy_tts(TTS), "en") == "chatterbox"
    t = toy_tts(TTS, engine_by_lang={"fr": "qwen"})
    assert resolve_engine(t, "fr") == "qwen"
    assert resolve_engine(t, "en") == "chatterbox"


def test_synth_hash_stable_without_new_features():
    # adding the empty engine_by_lang / reference_text keys must NOT change
    # hashes — existing seg caches stay valid
    old_style = synth_hash("hello", "en", toy_tts(TTS))
    new_style = synth_hash("hello", "en",
                           toy_tts(TTS, engine_by_lang={}, reference_text=""))
    assert old_style == new_style


def test_synth_hash_changes_with_engine_override():
    base = synth_hash("hello", "fr", toy_tts(TTS))
    routed = synth_hash("hello", "fr", toy_tts(TTS, engine_by_lang={"fr": "qwen"}))
    assert base != routed
    # reference_text reaches no surviving engine's key (the UA ref cannot be
    # tokenized by any of them), so it must not perturb a hash
    assert synth_hash("hello", "en", toy_tts(TTS, reference_text="x")) == \
        synth_hash("hello", "en", toy_tts(TTS))









def test_gpu_profile_actually_routes_production_to_the_chosen_engines():
    """bakeoff.engines drives only the BAKE-OFF's loop. A real `run` resolves
    through tts.engine, which config.gpu.yaml never set — so it inherited
    chatterbox from config.yaml and the first production run was minutes from
    synthesizing five languages with the wrong engine. Silently, since
    chatterbox installs in the base venv: wrong output, not a crash."""
    import yaml
    from dubadabidu.core.logic import deep_merge
    root = REPO
    cfg = deep_merge(yaml.safe_load((root / "config.yaml").read_text()),
                     yaml.safe_load(config("config.gpu.yaml").read_text()))
    from dubadabidu.core.config.schema import validate
    t = validate(cfg).tts
    from dubadabidu.core.languages import forced_engines
    for lang in cfg["languages"]:
        # qwen unless the language table forces the blind-test winner (§2.1u)
        assert resolve_engine(t, lang) == forced_engines().get(lang, "qwen"), (
            f"{lang} resolves to {resolve_engine(t, lang)}, not the engine the "
            f"bake-off selected — tts.engine and bakeoff.engines disagree")


def test_no_isolation_machinery_survives():
    """Per-engine venvs existed because four engines had colliding pins. Three
    are gone and chatterbox took its torch pin with it, so the isolation cost a
    SECOND ~2.5 GB torch download per pod and bought nothing. Removed
    2026-08-02 — this fails if it creeps back without the engines that
    justified it."""
    root = REPO
    for d in (root / "pipeline", root / "src" / "dubadabidu" / "engines"):
        assert not (d / "engine_client.py").exists()
        assert not (d / "engine_worker.py").exists()
    src = (source("dubadabidu.engines.tts")).read_text()
    assert "isolated_python" not in src and "engine_client" not in src
