# SPDX-License-Identifier: AGPL-3.0-or-later
"""What a bake-off compares: the incumbent and its adoption gate, the row key
of an engine as configured, and the tune-lite grids."""
from __future__ import annotations

from dubadabidu.core.config.schema import Bakeoff, Config, Tts, derive

INCUMBENT = "qwen"           # default; override with bakeoff.incumbent


def incumbent_of(bcfg: Bakeoff | None) -> str:
    """Which engine a challenger must beat. Configurable because the answer
    CHANGES: chatterbox was the incumbent while it was what we shipped, and
    qwen is now. Leaving it hardcoded is how the gate quietly died — with
    bakeoff.engines: [qwen] and INCUMBENT still 'chatterbox', beats_incumbent()
    never had a baseline and every run reported 'no incumbent baseline' while
    looking like it had adjudicated something."""
    return bcfg.incumbent if bcfg is not None else INCUMBENT


def beats_incumbent(challenger: dict, incumbent: dict,
                    sim_eps: float = 0.0, mos_eps: float = 0.0,
                    wer_eps: float = 0.02) -> bool:
    """The adoption gate. A challenger wins only if it beats the incumbent on
    BOTH sim-to-real and MOS AND does not regress intelligibility: WER is a VETO,
    not a win condition — a fluent, on-voice take that drops or invents words is
    still a bad dub, and sim/mos/f0 are all blind to it. pace is deliberately NOT
    gated (s5 retimes within limits; the ear/HTML page judges timing feel).
    sim/mos/wer_eps let a caller demand a margin. WER veto is skipped when either
    side lacks a `wer` key, so a partial/legacy scorecard still gates on sim+mos."""
    if (challenger.get("wer") is not None and incumbent.get("wer") is not None
            and challenger["wer"] > incumbent["wer"] + wer_eps):
        return False   # intelligibility regressed beyond tolerance -> disqualified
    return (challenger["sim"] >= incumbent["sim"] + sim_eps
            and challenger["mos"] >= incumbent["mos"] + mos_eps)


def variant_key(engine: str, t: Tts, lang: str) -> str:
    """Scorecard/audio key for an engine AS CONFIGURED.

    Rows were keyed on the engine NAME alone, so testing the same engine with a
    different capability enabled REPLACED the earlier row instead of sitting
    beside it — and overwrote its audio. That is right for re-running an
    identical config and wrong for a variant, which is exactly the comparison
    worth seeing: qwen's CUDA-graph decode path against its stock one.

    Only settings that materially change what the engine DOES earn a suffix."""
    from dubadabidu.core.manifest import resolve_engine
    eng = resolve_engine(t, lang)
    suffix = ""
    # qwen_fast swaps the decode implementation (CUDA graphs). The whole point
    # of the A/B is to see both rows AND keep both sets of audio for a listen —
    # without a suffix the second run overwrites the first, which is the exact
    # failure this function was written for.
    if t.qwen_fast and eng == "qwen":
        suffix = "+fast"
    # ICL clone (ref audio + its transcript in context) vs x_vector_only
    # (speaker embedding alone). Documented to improve speaker similarity —
    # our weakest metric — at the risk of source-accent bleed, so both rows
    # must survive for the ear to arbitrate.
    if eng == "qwen" and t.qwen_x_vector_only is False:
        suffix += "+icl"
    # RU lexical stress (RUAccent combining acutes) changes the TEXT the engine
    # is given, so it is a different variant in every sense that matters. Without
    # this suffix a stress run would overwrite the unaccented row AND its audio —
    # destroying the control it is being compared against, in the same run.
    if lang == "ru" and t.ru_stress:
        suffix += "+stress"
    # A non-default checkpoint (e.g. the ru-stress fine-tune, PLAN_v0.5 P4) is a
    # different model: without a suffix its row and audio would OVERWRITE the
    # base model's — the control it is being compared against.
    from dubadabidu.core.manifest import DEFAULT_QWEN_MODEL, resolve_qwen_model
    mdl = resolve_qwen_model(t, lang)
    if eng == "qwen" and mdl != DEFAULT_QWEN_MODEL:
        suffix += "+m:" + str(mdl).rstrip("/").rsplit("/", 1)[-1]
    # tts.variant_label — an arbitrary tag for a row that must NOT merge with an
    # identically-configured one. The use is a CONTROL run: synthesize the same
    # config twice and diff the scorecard, which is the only way to measure the
    # noise band that nearly every comparison here has landed inside. It changes
    # no synthesis input, so it is deliberately absent from synth_hash; the
    # bake-off writes takes under seg/<variant>/, so a distinct label is what
    # forces fresh takes rather than a cache hit.
    if t.variant_label:
        suffix += "+" + str(t.variant_label)
    return engine + suffix


def _engine_cfg(base_tts: Tts, engine: str) -> Tts:
    """tts config for one candidate: base (merged with the video's tts_overrides
    by the caller) + engine + that engine's defaults. The candidate is the
    engine for EVERY language, including ones the language table forces
    elsewhere (ru -> espeech, uk -> zonos3): a bake-off measures the engine it names."""
    from dubadabidu.core.languages import forced_engines
    return derive(base_tts, engine=engine,
                  engine_by_lang={lang: engine for lang in forced_engines()})


# Per-engine tune-lite grids. Only knobs that change a single take's OUTPUT
# belong here (they must be in manifest.synth_hash, or the cache would serve
# one grid point's audio for another). Take-SELECTION params (best_of,
# min_f0st, ...) are deliberately absent: the bake-off measures engines, not
# selection policy, and every engine gets the same selection downstream.
#
# Everything here is UA-REFERENCE SAFE. Modes needing a target-language ref
# transcript are excluded on purpose: qwen's full clone mode cannot tokenize a
# Ukrainian ref (see engines/tts), so sweeping it would only produce failures.
#
# A single-point grid means "already tuned, nothing to sweep" and costs nothing:
#   qwen — x_vector_only is forced by the UA ref; nothing left to sweep.
ENGINE_GRIDS: dict[str, dict[str, list]] = {
    "qwen": {},
    "edge": {},
}


def _grid_points(grid: dict[str, list]) -> list[dict]:
    """Grid -> list of override dicts (cartesian product). Empty grid -> one
    empty override, i.e. 'run at the configured defaults'."""
    import itertools
    keys = sorted(k for k, v in grid.items() if v)
    if not keys:
        return [{}]
    return [dict(zip(keys, combo, strict=True))
            for combo in itertools.product(*(grid[k] for k in keys))]


def _fmt_point(over: dict) -> str:
    return " ".join(f"{k}={v}" for k, v in sorted(over.items())) or "(defaults)"


def bakeoff_block(cfg: Config) -> Bakeoff:
    """The bakeoff block. Without one (no gpu overlay) the bake-off always ran
    the incumbent against qwen with the schema's counts; that is spelled out
    here, the one place it is decided."""
    if cfg.bakeoff is not None:
        return cfg.bakeoff
    return Bakeoff(engines=[INCUMBENT, "qwen"])
