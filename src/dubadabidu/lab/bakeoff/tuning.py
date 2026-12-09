# SPDX-License-Identifier: AGPL-3.0-or-later
"""tune-lite: each engine enters the comparison at its own best grid point."""
from __future__ import annotations

import logging
import time

from dubadabidu.core.config.schema import Tts, derive
from dubadabidu.lab.bakeoff.scoring import PHASE
from dubadabidu.lab.bakeoff.variants import _fmt_point, _grid_points

log = logging.getLogger("dubadabidu.qc.bakeoff")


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
