# SPDX-License-Identifier: AGPL-3.0-or-later
"""Engine bake-off (IMPROVEMENT_PLAN Phase C, turnkey).

`dubadabidu bakeoff <video> --langs en` synthesizes the SAME subset of segments
with every candidate engine and scores them head-to-head, so the decision is
made by the harness, not by reputation. Output per language:
  work/<video>/bakeoff/bakeoff_<lang>.md    scorecard + PASS/FAIL vs incumbent
  work/<video>/bakeoff/bakeoff_<lang>.html  per-segment audio for ALL engines
                                            side by side + your real UA slice

Methodology — the honest cross-engine metric:
  Per-ref calibrated similarity is biased ACROSS refs/engines (evaluate.py), so
  the bake-off scores each take's ECAPA cosine against a COMMON anchor: the mean
  embedding of your REAL UA voice (ground truth). MOS and f0 are engine-
  independent. Two more dimensions, because sim/mos/f0 are all blind to them:
  wer (back-transcription vs the requested text — catches hallucination and
  dropped/invented words) and pace (synth_dur / source slot — natural speaking
  rate, the overflow/timing risk s5 has to stretch away). `takes` takes per
  segment are averaged to beat autoregressive take-to-take variance (same method
  that validated the ref A/B) — and the spread that averaging hides is itself
  reported: mos± (take-to-take MOS std = how much best_of an engine needs) and
  s/take (median synth wall-clock = engine speed/cost for the batch).

Tuning parity (IMPROVEMENT_PLAN Phase C: "tune-lite ... on BOTH engines"):
before the head-to-head, every engine runs a small parameter sweep and enters
the comparison at ITS OWN best point. Without this the incumbent arrived with a
tuned cfg_weight/exaggeration from a real tune run while every challenger got
library defaults — an untuned-vs-tuned comparison whose predictable "keep
incumbent" would have looked like evidence. Grids are config-driven
(bakeoff.grids); an engine whose grid is a single point costs nothing extra and
is reported as such, so the comparison stays auditable either way.

Decision gate (inherited invariant): a challenger wins a language only if it
beats the incumbent (bakeoff.incumbent, now qwen) on sim-to-real AND MOS, AND does not regress
wer (an intelligibility VETO) — or ties and wins the ear on the HTML page. pace
is reported, not gated (s5 retimes within limits). French additionally needs a
native-speaker listen.

Engines that aren't installed (qwen is a GPU-only git-clone dep)
are reported as unavailable and skipped, so a partial bake-off still runs.
"""
from __future__ import annotations
import html
import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import Bakeoff, BakeoffTune, Config, Tts, derive

log = logging.getLogger("dubadabidu.qc.bakeoff")

# Wall-clock attribution. A sweep point measured ~58 s for 12 takes while
# synthesis accounted for ~25 s and the three metrics for ~2 s — over half the
# run was unexplained, and guessing at it twice produced two wrong answers
# (first "scoring is half the cost", then a shrug). Cheap counters beat
# inference: whatever dominates shows up here on the next run.
PHASE: dict[str, float] = {"synth": 0.0, "sim": 0.0, "mos": 0.0,
                           "f0": 0.0, "wer": 0.0}


def _score_take(X, cfg, anchor, w, text, lang, slot) -> dict:
    """Every metric for ONE take. Kept as a single unit so it can be handed to a
    pool and overlapped with the next take's synthesis — the take is the natural
    boundary because nothing here depends on any other take.

    PHASE counters are incremented from worker threads. That is safe enough for
    what they are: `+=` on a float under the GIL can in principle lose an update
    on a preemption boundary, and these are diagnostics, not results — a lost
    fraction of a second does not change a percentage. Do NOT promote them to
    anything load-bearing without a lock."""
    import soundfile as sf
    from dubadabidu.qc.backcheck import segment_wer
    out = {}
    _t = time.perf_counter()
    out["sim"] = X.cosine(anchor, X.ecapa_embed(w))
    PHASE["sim"] += time.perf_counter() - _t
    _t = time.perf_counter()
    out["mos"] = X.mos_min_window(w)
    PHASE["mos"] += time.perf_counter() - _t
    _t = time.perf_counter()
    out["f0"] = X.f0_semitone_std(w)
    PHASE["f0"] += time.perf_counter() - _t
    # WER: back-transcribe and compare to the text we asked for — catches
    # hallucination/dropped words that sim/mos/f0 are all blind to.
    _t = time.perf_counter()
    out["wer"] = segment_wer(cfg, text, w, lang)
    PHASE["wer"] += time.perf_counter() - _t
    # pace: synth_dur / source slot (>1 = slower than source, overflow-prone;
    # s5 would have to stretch it to fit).
    out["pace"] = sf.info(str(w)).duration / slot
    return out


def log_phase_totals(where: str) -> None:
    total = sum(PHASE.values())
    if total <= 0:
        return
    parts = " ".join(f"{k}={v:.1f}s({100*v/total:.0f}%)"
                     for k, v in PHASE.items() if v > 0)
    log.info("phase totals [%s]: %s | accounted %.1f s", where, parts, total)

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


def _tune_engine(engine: str, base_t: Tts, subset: list[dict], lang: str,
                 anchor, seg_root, takes: int, grid: dict,
                 min_f0st: float = 0.0) -> tuple:
    """tune-lite for ONE engine: score every grid point on a small subset and
    return its best. Scored on cosine to the REAL UA voice, MOS, and f0
    liveliness.

    f0st was ADDED 2026-08-01. The score was sim+mos only — the adoption gate's
    two axes — which left tts.min_f0st, a production floor that take selection
    DOES enforce, invisible to the thing choosing what we ship. A tuned point
    could therefore be one s4 would later reject.

    The original justification was wrong and is corrected here so it is not
    repeated: the first reference sweep was accused of picking the most monotone
    clip we own (f0st 2.13 of 2.13-2.84). Re-running with f0st measured showed
    that clip produces the HIGHEST output liveliness (2.76) — reference f0st and
    output f0st are inversely ordered across our whole reference set, so
    "expressive reference -> expressive output" is false for this voice. The
    winner did not change under the new objective, and in that sweep no point
    fell under the floor at all.

    Two mechanisms, mirroring how take selection already treats f0:
      FLOOR   — points under min_f0st are disqualified, unless EVERY point is
                (then the floor is unreachable for this engine and ranking the
                unreachable set still beats returning nothing). Same
                `filtered or pool` shape as synth_best_of's gates.
      WEIGHT  — f0 enters the score, so among qualifying points the livelier
                one wins ties instead of losing them.

    Weights follow _take_rank's calibrated ordering (mos first, then f0 and
    sim) rather than the gate's two axes: the gate decides ADOPTION, but tuning
    decides what we ship, and what we ship has to clear the monotony floor too.

    WER is not scored during tuning (a Whisper pass per grid point per take is
    the expensive part of the run, and these knobs are samplers/styles, not text
    edits). The tuned point still faces the gate's WER veto afterwards.

    Returns (best_overrides, trial_rows, unavailable_or_None).
    """
    from dubadabidu.engines.tts import synthesize
    from dubadabidu.qc import metrics as X

    points = _grid_points(grid)
    trials = []
    last_err = None
    for i, over in enumerate(points):
        t = derive(base_t, **over)
        sims, moss, f0s = [], [], []
        failed = None
        for u in subset:
            text = u["tr"][lang].get("fitted_text") or u["tr"][lang]["text"]
            for k in range(takes):
                w = seg_root / f"p{i}_{u['id']}_t{k}.wav"
                try:
                    _t = time.perf_counter()
                    synthesize(text, lang, w, t, retries=1)
                    PHASE["synth"] += time.perf_counter() - _t
                except (FileNotFoundError, RuntimeError) as e:
                    # FileNotFoundError = package/venv missing (the documented
                    # engine-unavailable contract). RuntimeError = the worker died
                    # or synthesis failed every retry — a broken install, an OOM,
                    # a full disk, or a parameter this engine build rejects.
                    #
                    # Skip THIS GRID POINT and keep going: a grid exists to
                    # explore, so a single unsupported value must not disqualify
                    # the engine — otherwise widening a grid is a gamble and the
                    # safe move is never to widen it. The engine is only
                    # unavailable if EVERY point fails (checked after the loop).
                    failed = str(e).split(" — ")[0][:120]
                    last_err = failed
                    break
                _t = time.perf_counter()
                sims.append(X.cosine(anchor, X.ecapa_embed(w)))
                PHASE["sim"] += time.perf_counter() - _t
                _t = time.perf_counter()
                moss.append(X.mos_min_window(w))
                PHASE["mos"] += time.perf_counter() - _t
                _t = time.perf_counter()
                f0s.append(X.f0_semitone_std(w))
                PHASE["f0"] += time.perf_counter() - _t
            if failed:
                break
        if failed:
            log.warning("tune-lite %s/%s %s FAILED (%s) — skipping this point",
                        engine, lang, _fmt_point(over), failed)
            continue
        sim = sum(sims) / len(sims)
        mos = sum(moss) / len(moss)
        f0 = sum(f0s) / len(f0s)
        # f0 is NOT in the score — measured, then removed 2026-08-01. Two
        # control runs put its run-to-run band at 0.24 (ru) to 0.44 (en) on an
        # unchanged config, so a 0.25 weight injected ~0.015 of pure noise into
        # every tune score. The ru reference sweep was decided by 0.029, i.e.
        # under 2x its own injected noise. A term that cannot resolve itself
        # cannot rank anything.
        # The min_f0st FLOOR below stays: as a veto against a genuinely flat
        # take it costs nothing, and unlike ranking it does not need to resolve
        # small differences. It has never actually bound (24 sweep points, all
        # 2.27-3.27 against a 2.2 floor).
        # mos normalized 1..5 -> 0..1 so neither term dominates by scale alone.
        score = 0.5 * sim + 0.5 * max(0.0, min(1.0, (mos - 1.0) / 4.0))
        trials.append({"point": over, "sim": round(sim, 3),
                       "mos": round(mos, 3), "f0st": round(f0, 3),
                       "score": round(score, 4),
                       "under_floor": f0 < min_f0st})
        log.info("tune-lite %s/%s %s -> sim %.3f mos %.2f f0st %.2f "
                 "(score %.4f)%s", engine, lang, _fmt_point(over), sim, mos,
                 f0, score, "  UNDER min_f0st" if f0 < min_f0st else "")
    if not trials:      # every point failed -> the engine itself is unusable
        return {}, [], last_err or "no grid point produced audio"
    # monotony floor first, score second. Relaxed only if nothing clears it.
    eligible = [r for r in trials if not r["under_floor"]] or trials
    if len(eligible) < len(trials):
        log.info("tune-lite %s/%s: %d of %d points under min_f0st %.2f — "
                 "disqualified", engine, lang, len(trials) - len(eligible),
                 len(trials), min_f0st)
    elif min_f0st and len(eligible) == len(trials) == len(
            [r for r in trials if r["under_floor"]]):
        log.warning("tune-lite %s/%s: NO point clears min_f0st %.2f — ranking "
                    "the unreachable set; this engine may not be able to meet "
                    "the monotony floor", engine, lang, min_f0st)
    best = max(eligible, key=lambda r: r["score"])
    if len(trials) > 1:
        log.info("tune-lite %s/%s: %s wins %d points",
                 engine, lang, _fmt_point(best["point"]), len(trials))
    return best["point"], trials, None


def _mean_stat(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows]
    return round(sum(vals) / len(vals), 3) if vals else 0.0


def _bakeoff(cfg: Config) -> Bakeoff:
    """The bakeoff block. Without one (no gpu overlay) the bake-off always ran
    the incumbent against qwen with the schema's counts; that is spelled out
    here, the one place it is decided."""
    if cfg.bakeoff is not None:
        return cfg.bakeoff
    return Bakeoff(engines=[INCUMBENT, "qwen"])


def run(cfg: Config, video: str, langs: list[str]) -> None:
    import statistics
    import torch
    from dubadabidu.engines.tts import release_models, synthesize
    from dubadabidu.lab.tune import _subset
    from dubadabidu.qc import metrics as X
    from dubadabidu.qc.evaluate import _ua_slices
    from dubadabidu.review.review_page import _ua_slice

    bcfg = _bakeoff(cfg)
    incumbent = incumbent_of(bcfg)
    engines = list(bcfg.engines)
    takes = int(bcfg.takes)
    n = int(bcfg.subset_size)
    # tune-lite: per-engine grids, overridable per engine (a config grid
    # REPLACES the default for that engine — that is how you widen or close
    # one). Its subset/takes are separate and smaller: the sweep is
    # points x segments x takes, so it grows fastest.
    grids = {**ENGINE_GRIDS, **(bcfg.grids or {})}
    tcfg = bcfg.tune or BakeoffTune()
    tune_on = bool(tcfg.enabled)
    tune_n = int(tcfg.subset_size)
    tune_takes = int(tcfg.takes)

    man = M.load(cfg, video)
    wd = M.video_workdir(cfg, video)
    base_tts = derive(cfg.tts, **man.get("tts_overrides", {}))
    bo = wd / "bakeoff"
    bo.mkdir(parents=True, exist_ok=True)

    for lang in langs:
        subset = _subset([u for u in man["utterances"]
                          if u["tr"].get(lang, {}).get("text")], n)
        if not subset:
            raise SystemExit(f"no {lang} translations — run s3 first.")
        # The anchor IS the cross-engine metric (mean embedding of the speaker's
        # REAL voice), so unlike evaluate.calibration there is no sensible
        # fallback to degrade to — fail fast with something actionable instead of
        # torch's "stack expects a non-empty TensorList". _ua_slices skips spans
        # under 1s, so this fires when every sampled utterance is shorter.
        # Matters because it would otherwise surface AFTER the engine installs,
        # i.e. at the most expensive point of a billed pod run.
        embs = [X.ecapa_embed(w) for w in _ua_slices(wd, man["utterances"])]
        if not embs:
            raise SystemExit(
                f"no usable reference slices from {wd}/vocals.wav — every "
                f"sampled utterance is under 1s, so there is no real-voice "
                f"anchor to score engines against. Check this video's "
                f"segmentation in the manifest (over-split?) and re-run s2.")
        anchor = torch.stack(embs).mean(0)

        per_engine: dict[str, dict] = {}
        tuning: dict[str, dict] = {}
        seg_audio: dict[str, dict[str, str]] = {u["id"]: {} for u in subset}
        # bakeoff.scoring_workers: how many takes may be scored concurrently.
        # DEFAULT 1 — which still OVERLAPS scoring with the next take's
        # synthesis (the measured 40% win) but runs the scorers themselves
        # serially. Default 3 OOM'd faster-whisper on 2026-08-01: Distill-MOS
        # and faster-whisper both allocate on the SAME GPU already holding the
        # TTS model, so each extra scorer is VRAM, not just a thread.
        # The overlap is free; the parallelism is not.
        pool = ThreadPoolExecutor(
            max_workers=max(1, int(bcfg.scoring_workers)),
            thread_name_prefix="score")
        for engine in engines:
            t = _engine_cfg(base_tts, engine)
            # key rows AND audio by the configured variant, so an
            # emotion-enabled run sits beside the plain one instead
            # of replacing it (and keeps its own wavs)
            vkey = variant_key(engine, t, lang)
            seg_dir = bo / "seg" / vkey / lang
            seg_dir.mkdir(parents=True, exist_ok=True)
            rows, unavailable = [], None

            # tune-lite FIRST, so the comparison below runs this engine at its
            # own best point rather than at library defaults. Same worker/model
            # stays loaded for both phases; shutdown happens once, after.
            grid = grids.get(engine, {})
            points = _grid_points(grid)
            if tune_on and len(points) > 1:
                tune_dir = bo / "tune" / vkey / lang
                tune_dir.mkdir(parents=True, exist_ok=True)
                over, trials, unavailable = _tune_engine(
                    engine, t, _subset(subset, tune_n), lang, anchor,
                    tune_dir, tune_takes, grid,
                    # the SAME floor take selection enforces, so tuning cannot
                    # hand the comparison a point that s4 would then reject
                    min_f0st=float(t.min_f0st or 0.0))
                if not unavailable:
                    t = derive(t, **over)
                    tuning[vkey] = {"winner": over, "trials": trials,
                                      "n_points": len(points)}
            else:
                tuning[vkey] = {"winner": {}, "trials": [],
                                  "n_points": len(points),
                                  "skipped": "tuning off" if not tune_on
                                             else "single-point grid"}
            synth_secs = []   # raw wall-clock of every synth call (engine speed)
            for u in subset:
                if unavailable:   # tune-lite already proved it isn't installed
                    break
                # bakeoff.text_variant selects an ALTERNATIVE translation
                # stored alongside the shipped one (research/avoidance_ab.py writes
                # tr[lang].text_variants). Scoped to `bakeoff.` on purpose: a
                # tts.* key would look like it changed what production
                # synthesizes while only this loop read it, which is the exact
                # shape of qc.eval.weights ranking nothing and tts.engine
                # routing nothing. A segment with no such variant falls back to
                # the shipped text, so an A/B covers only where they differ.
                _tv = bcfg.text_variant
                text = ((u["tr"][lang].get("text_variants") or {}).get(_tv)
                        if _tv else None) \
                    or u["tr"][lang].get("fitted_text") or u["tr"][lang]["text"]
                # source speech slot: same text goes to every engine, so pace
                # DIFFERENCES between engines isolate the engine's speaking rate
                # (the shared translation-length bias cancels in the comparison).
                slot = max(u["end"] - u["start"], 0.1)
                tu = t
                first = None
                # OVERLAP scoring with the NEXT take's synthesis. Measured
                # 2026-08-01 on a pod: synth 60% of wall clock, scoring 40%
                # (mos 9%, f0 14%, wer 15%) — and the two alternated on one
                # thread, so the GPU idled through the 40% and the CPU through
                # the 60%. Each take's score depends only on that take, so the
                # work is trivially overlappable; futures keep take ORDER while
                # letting take k be scored while take k+1 is synthesized.
                # ThreadPool, not ProcessPool: the heavy parts (torch, librosa)
                # release the GIL, and the models must not be re-loaded per
                # process. `scoring_workers` also parallelises WITHIN a segment.
                def _synth_one(k: int):
                    w = seg_dir / f"{u['id']}_t{k}.wav"
                    t0 = time.perf_counter()
                    synthesize(text, lang, w, tu, retries=1)
                    _d = time.perf_counter() - t0
                    return w, _d

                futures = []
                # SYNTHESIS IS SERIAL. Takes share no state, so they were run
                # through a pool while each one went to its own worker PROCESS.
                # With the venvs merged (2026-08-02) synthesis happens in THIS
                # process against a single model held in module globals, which
                # is not thread-safe — two concurrent takes would drive one
                # model. Scoring below is still overlapped, which is where the
                # measured 40% was anyway.
                try:
                    done = [_synth_one(k) for k in range(takes)]
                except (FileNotFoundError, RuntimeError) as e:
                    # see _tune_engine: a dead worker / failed synth must
                    # disqualify THIS engine, not the whole comparison
                    unavailable = str(e).split(" — ")[0][:120]
                    done = []
                for w, _d in done:
                    synth_secs.append(_d)
                    PHASE["synth"] += _d
                    first = first or w
                    futures.append(pool.submit(_score_take, X, cfg, anchor,
                                               w, text, lang, slot))
                # gather in submission order so takes stay aligned
                scored = [f.result() for f in futures]
                sims = [r["sim"] for r in scored]
                moss = [r["mos"] for r in scored]
                f0s = [r["f0"] for r in scored]
                wers = [r["wer"] for r in scored]
                paces = [r["pace"] for r in scored]
                if unavailable:
                    break
                # relative to bo/ (where the .html lives), not wd/
                seg_audio[u["id"]][vkey] = str(first.relative_to(bo))
                rows.append({"id": u["id"],   # kept so the report can show WHICH
                                              # segments are weak, not just means
                             "sim": sum(sims) / len(sims),
                             "mos": sum(moss) / len(moss),
                             "f0": sum(f0s) / len(f0s),
                             "wer": sum(wers) / len(wers),
                             "pace": sum(paces) / len(paces),
                             # take-to-take MOS spread for THIS segment: how much a
                             # single roll's quality is a dice-throw (drives how much
                             # best_of the engine needs). 0 when takes==1.
                             "mos_sd": statistics.stdev(moss) if len(moss) > 1
                                       else 0.0})
            # free this engine before the next loads: drop the in-process
            # singletons + CUDA cache, or engines pile up in VRAM and a 16 GB
            # card OOMs. qc models (ECAPA/MOS/whisper) stay resident. This was
            # paired with engine_client.shutdown() until the venvs merged.
            release_models()
            if unavailable:
                per_engine[vkey] = {"unavailable": unavailable}
                log.warning("%s unavailable: %s", engine, unavailable)
                continue
            per_engine[vkey] = {"sim": _mean_stat(rows, "sim"),
                                  "mos": _mean_stat(rows, "mos"),
                                  "f0": _mean_stat(rows, "f0"),
                                  "wer": _mean_stat(rows, "wer"),
                                  "pace": _mean_stat(rows, "pace"),
                                  "mos_sd": _mean_stat(rows, "mos_sd"),
                                  # MEDIAN synth wall-clock per take — median so the
                                  # one-time model load on the first call (and any
                                  # occasional slow roll) doesn't skew steady-state
                                  # engine speed.
                                  "s_take": round(statistics.median(synth_secs), 2)
                                            if synth_secs else 0.0,
                                  "segs": len(rows),
                                  # per-segment detail: the means hide WHICH
                                  # segments drag an engine down, and a 4-of-6
                                  # sample is only obvious if you can see the gaps
                                  "per_seg": {r["id"]: {k: round(r[k], 3)
                                                        for k in ("sim", "mos", "f0",
                                                                  "wer", "pace")}
                                              for r in rows}}
            log.info("%s/%s: %s", vkey, lang,
                     {k: v for k, v in per_engine[vkey].items()
                      if k != "per_seg"})

        # MERGE with earlier runs before rendering. Engines are now tested one per
        # run (each needs its own pod-sized disk), so without this every run
        # overwrote the previous engine's scorecard and the page could never show
        # two engines side by side — which defeats the point of a bake-off.
        merged, merged_tuning = _merge_results(bo, lang, per_engine, tuning)
        # attribution for THIS language, before the next one resets nothing —
        # the counters are cumulative, so a multi-language run shows the
        # running total and the final line is the whole run.
        pool.shutdown(wait=True)
        log_phase_totals(f"{Path(video).stem}/{lang}")
        _write_reports(bo, video, lang, subset, merged,
                       _audio_on_disk(bo, lang, merged, subset), wd,
                       _ua_slice, merged_tuning, incumbent)
        # A BAKE-OFF THAT MEASURED NOTHING IS NOT A SUCCESS. Every engine in
        # THIS run being unavailable used to exit 0, so remote_run recorded
        # ok=True and the ledger row for 2026-08-13 reads as a clean run —
        # 11.6 min of billed bootstrap producing zero rows, indistinguishable
        # from a good result until someone opened the scorecard. Earlier
        # engines merged in from previous runs do not count: they are not
        # evidence that THIS pod did anything.
        if per_engine and all("unavailable" in v for v in per_engine.values()):
            raise SystemExit(
                f"bake-off measured NOTHING for {lang}: every engine in this "
                f"run was unavailable — "
                + "; ".join(f"{k}: {v['unavailable'][:80]}"
                            for k, v in per_engine.items()))


def _verdict(engine: str, stats: dict, inc: dict | None,
             incumbent: str = INCUMBENT) -> str:
    if "unavailable" in stats:
        # SAY WHICH FAILURE. This used to read "n/a (not installed)" for every
        # cause, and on 2026-08-13 that sent a diagnosis in exactly the wrong
        # direction: the install had printed "qwen ok", the import worked, and
        # what actually failed was the ~4 GB weights fetch ("An error happened
        # while trying to locate the file on the Hub"). 11.6 minutes of
        # bootstrap were spent to be told the package was missing when it was
        # not. The reason is already captured — print it.
        why = str(stats.get("unavailable") or "").strip()
        low = why.lower()
        if "hub" in low or "cache" in low or "connect" in low:
            return f"n/a (weights download failed: {why[:60]})"
        if "not importable" in low or "no module" in low:
            return f"n/a (not installed: {why[:60]})"
        return f"n/a ({why[:70]})" if why else "n/a (unavailable)"
    if engine == incumbent:
        return f"incumbent ({incumbent})"
    if not inc or "unavailable" in inc:
        # say ADVISORY out loud. The old wording ("no incumbent baseline") read
        # like a neutral note in a column of verdicts, so a run where the gate
        # never executed looked the same as one where it passed.
        return f"ADVISORY — {incumbent} not in this run, gate did NOT run"
    return "ADOPT" if beats_incumbent(stats, inc) else "keep incumbent"


RESULTS = "results_{lang}.json"      # accumulated across runs, next to the reports


def _merge_results(bo: Path, lang: str, per_engine: dict,
                   tuning: dict) -> tuple[dict, dict]:
    """Fold this run's engines into the accumulated results and persist them.

    Engines are tested one per run (each wants the whole container disk for its
    own torch), so a run only ever holds one row. Rendering from just that row
    overwrote the previous engine's scorecard every time — the audio survived on
    disk but the comparison page could never show two engines together, which is
    the one thing a bake-off is for. This run's numbers WIN for the engines it
    measured (a re-test supersedes an older one) and every other engine is
    carried forward untouched.
    """
    p = bo / RESULTS.format(lang=lang)
    prev, prev_tune = {}, {}
    if p.exists():
        try:
            saved = json.loads(p.read_text(encoding="utf-8"))
            prev = saved.get("engines", {})
            prev_tune = saved.get("tuning", {})
        except json.JSONDecodeError:
            log.warning("%s unreadable — starting a fresh scorecard", p)
    merged = {**prev, **per_engine}
    merged_tuning = {**prev_tune, **tuning}
    p.write_text(json.dumps({"engines": merged, "tuning": merged_tuning},
                            indent=2, ensure_ascii=False), encoding="utf-8")
    fresh = sorted(per_engine)
    carried = sorted(set(merged) - set(per_engine))
    log.info("scorecard: measured %s this run%s", fresh,
             f", carried forward {carried}" if carried else "")
    return merged, merged_tuning


def _audio_on_disk(bo: Path, lang: str, merged: dict,
                   subset: list[dict]) -> dict:
    """{segment_id: {engine: relpath}} for every engine whose audio is still on
    disk — including engines measured by EARLIER runs, so the listening page can
    A/B them. Derived from the filesystem rather than this run's bookkeeping,
    which only knows about the engine it just tested."""
    out: dict[str, dict[str, str]] = {u["id"]: {} for u in subset}
    for engine in merged:
        for u in subset:
            w = bo / "seg" / engine / lang / f"{u['id']}_t0.wav"
            if w.exists():
                out[u["id"]][engine] = str(w.relative_to(bo))
    return out


def _per_segment_section(merged: dict, engines: list) -> list[str]:
    """Per-segment metrics. The means alone hide which segments drag an engine
    down, and hide a partial sample: qwen scored on 4 of 6 segments and the only
    way to see that is a table with gaps in it."""
    have = [e for e in engines if merged.get(e, {}).get("per_seg")]
    if not have:
        return []
    ids = sorted({sid for e in have for sid in merged[e]["per_seg"]})
    out = ["", "## per-segment metrics", "",
           "Means hide which segments are weak, and hide a PARTIAL sample — a "
           "blank cell means that engine produced no usable take for that "
           "segment, so its column average is over fewer segments than the "
           "others. Compare columns only where both have a value.", ""]
    for metric, label in [("sim", "sim→real"), ("mos", "mos"),
                          ("f0", "f0st"), ("wer", "wer"), ("pace", "pace")]:
        out += ["", f"**{label}**", "",
                "| segment | " + " | ".join(have) + " |",
                "|---" * (len(have) + 1) + "|"]
        for sid in ids:
            cells = [str(merged[e]["per_seg"].get(sid, {}).get(metric, "—"))
                     for e in have]
            out.append(f"| {sid} | " + " | ".join(cells) + " |")
    return out


def _tuning_section(tuning: dict, engines: list) -> list[str]:
    """What each engine was tuned to, and what it beat. The adoption decision
    has to be reproducible from the report alone — a scorecard that hides which
    settings produced it is exactly the untuned-vs-tuned trap this pass fixes."""
    if not tuning:
        return []
    out = ["", "## tune-lite — each engine at its own best point", "",
           "Every engine sweeps its own grid (bakeoff.grids) BEFORE the "
           "comparison and enters at its winner, scored on 0.5*sim→real + "
           "0.5*normalized mos, with points under tts.min_f0st disqualified "
           "outright. f0st is deliberately NOT in the score: control runs put "
           "its run-to-run band at 0.24-0.44 on an unchanged config, so "
           "weighting it injected noise rather than signal. Scores are means "
           "over a small subset — compare the spread against the measured "
           "noise floor (sim ±0.010, mos ±0.008) before believing an "
           "ordering. A single-point grid means 'already tuned, nothing to "
           "sweep' and costs nothing.", "",
           "| engine | points | ran at | sim→real | mos | f0st |",
           "|---|---|---|---|---|---|"]
    for e in engines:
        tn = tuning.get(e)
        if not tn:
            out.append(f"| {e} | - | (not reached) | - | - | - |")
            continue
        win = next((r for r in tn["trials"] if r["point"] == tn["winner"]), None)
        note = f" — {tn['skipped']}" if tn.get("skipped") else ""
        out.append(f"| {e} | {tn['n_points']}{note} | "
                   f"{_fmt_point(tn['winner'])} | "
                   f"{win['sim'] if win else '-'} | {win['mos'] if win else '-'} "
                   f"| {win.get('f0st', '-') if win else '-'} |")
    losers = [(e, r) for e in engines for r in tuning.get(e, {}).get("trials", [])
              if r["point"] != tuning[e]["winner"]]
    if losers:
        out += ["", "<details><summary>grid points that lost</summary>", "",
                "| engine | point | sim→real | mos | f0st | score |",
                "|---|---|---|---|---|---|"]
        out += [f"| {e} | {_fmt_point(r['point'])} | {r['sim']} | {r['mos']} "
                f"| {r.get('f0st', '-')}{' (under floor)' if r.get('under_floor') else ''} "
                f"| {r['score']} |" for e, r in losers]
        out += ["", "</details>"]
    return out


def _write_reports(bo, video, lang, subset, per_engine, seg_audio, wd,
                   ua_slice_fn, tuning=None, incumbent=INCUMBENT) -> None:
    import os
    name = Path(video).stem
    inc = per_engine.get(incumbent)
    engines = list(per_engine)

    lines = [f"# bake-off — {name} / {lang}", "",
             "sim = ECAPA cosine to your REAL UA voice (higher=more like you); "
             "mos = windowed Distill-MOS; f0st = pitch liveliness (anti-monotony); "
             "wer = back-transcription WER, LOWER=fewer hallucinations/dropped "
             "words; pace = synth_dur / source-slot, >1 = speaks slower than the "
             "source (overflow-prone; same text per engine, so it's the engine); "
             "mos± = take-to-take MOS std (reliability — LOWER = a single roll is "
             "less of a dice-throw, needs less best_of); s/take = median seconds "
             "per synthesis (engine speed/cost, model-load excluded via median). "
             f"Averaged over takes on {len(subset)} segments.", "",
             "| engine | sim→real | mos | f0st | wer | pace | mos± | s/take "
             "| verdict |",
             "|---|---|---|---|---|---|---|---|---|"]
    for e in engines:
        s = per_engine[e]
        if "unavailable" in s:
            lines.append(f"| {e} | - | - | - | - | - | - | - "
                         f"| {_verdict(e, s, inc, incumbent)} |")
        else:
            lines.append(f"| {e} | {s['sim']} | {s['mos']} | {s['f0']} "
                         f"| {s['wer']} | {s['pace']} | {s['mos_sd']} "
                         f"| {s['s_take']} | {_verdict(e, s, inc, incumbent)} |")
    lines += ["", f"Adoption gate: a challenger must beat {incumbent} on sim→real "
              "AND mos, AND not regress wer beyond tolerance (intelligibility "
              "veto), or tie and win the ear on the .html page. pace, mos± and "
              "s/take are informational (timing feel / reliability / cost) — they "
              "inform the choice but do not gate it. Then set "
              "`tts.engine_by_lang: {" + lang + ": <winner>}` — AND the winning "
              "engine's tuned parameters from the table below, or production "
              "will run it at defaults the bake-off did not measure."]
    lines += _tuning_section(tuning or {}, engines)
    lines += _per_segment_section(per_engine, engines)
    (bo / f"bakeoff_{lang}.md").write_text("\n".join(lines) + "\n",
                                           encoding="utf-8")

    # side-by-side listening page (the ear test)
    avail = [e for e in engines if "unavailable" not in per_engine[e]]
    segs_html = []
    for u in subset:
        ua = os.path.relpath(ua_slice_fn(wd, u), bo)   # e.g. ../qc_ua/u0001.wav
        players = "".join(
            f'<div><b>{e}</b><br><audio controls preload="none" '
            f'src="{seg_audio[u["id"]].get(e, "")}"></audio></div>'
            for e in avail)
        segs_html.append(
            f'<div class="seg"><div class="txt">{u["id"]}: '
            f'{html.escape((u["tr"][lang].get("fitted_text") or u["tr"][lang]["text"]))}'
            f'</div><div class="row">{players}'
            f'<div><b>you (UA)</b><br><audio controls preload="none" '
            f'src="{ua}"></audio></div></div></div>')
    css = ("body{font:14px/1.5 -apple-system,sans-serif;max-width:1000px;"
           "margin:2rem auto;background:#111;color:#ddd}.seg{border:1px solid "
           "#333;border-radius:8px;padding:.8rem;margin:.8rem 0}.row{display:"
           "flex;gap:1rem;flex-wrap:wrap}.txt{color:#aaa;margin-bottom:.5rem}"
           "audio{height:2rem;max-width:220px}")
    page = (f"<!doctype html><meta charset='utf-8'><title>bakeoff {name} "
            f"{lang}</title><style>{css}</style><body>"
            f"<h1>bake-off — {name} / {lang}</h1>"
            f"<pre>{html.escape(chr(10).join(lines))}</pre>"
            f"{''.join(segs_html)}")
    (bo / f"bakeoff_{lang}.html").write_text(page, encoding="utf-8")
    print("\n".join(lines))
    print(f"\n[bakeoff] listen: {bo / f'bakeoff_{lang}.html'}")
