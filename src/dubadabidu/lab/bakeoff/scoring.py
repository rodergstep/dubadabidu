# SPDX-License-Identifier: AGPL-3.0-or-later
"""Per-take scoring and the wall-clock phase counters."""
from __future__ import annotations

import logging
import time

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


def _mean_stat(rows: list[dict], key: str) -> float:
    vals = [r[key] for r in rows]
    return round(sum(vals) / len(vals), 3) if vals else 0.0
