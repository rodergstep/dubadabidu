# SPDX-License-Identifier: AGPL-3.0-or-later
"""`run`: tune each engine, synthesize and score the subset, write the reports."""
from __future__ import annotations

import logging
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import BakeoffTune, Config, derive
from dubadabidu.lab.bakeoff.scorecard import _audio_on_disk, _merge_results, _write_reports
from dubadabidu.lab.bakeoff.scoring import PHASE, _mean_stat, _score_take, log_phase_totals
from dubadabidu.lab.bakeoff.tuning import _tune_engine
from dubadabidu.lab.bakeoff.variants import (
    ENGINE_GRIDS,
    _engine_cfg,
    _grid_points,
    bakeoff_block,
    incumbent_of,
    variant_key,
)

log = logging.getLogger("dubadabidu.qc.bakeoff")


def run(cfg: Config, video: str, langs: list[str]) -> None:
    import statistics
    import torch
    from dubadabidu.engines.tts import release_models, synthesize
    from dubadabidu.lab.tune import _subset
    from dubadabidu.qc import metrics as X
    from dubadabidu.qc.evaluate import _ua_slices
    from dubadabidu.review.review_page import _ua_slice

    bcfg = bakeoff_block(cfg)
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
