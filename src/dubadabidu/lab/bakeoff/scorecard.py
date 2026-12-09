# SPDX-License-Identifier: AGPL-3.0-or-later
"""Results accumulated across runs, and the scorecard (.md) and listening
page (.html) rendered from them."""
from __future__ import annotations

import html
import json
import logging
from pathlib import Path

from dubadabidu.lab.bakeoff.variants import INCUMBENT, _fmt_point, beats_incumbent

log = logging.getLogger("dubadabidu.qc.bakeoff")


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
