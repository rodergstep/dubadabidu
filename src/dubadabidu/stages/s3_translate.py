# SPDX-License-Identifier: AGPL-3.0-or-later
"""s3: LLM translation via OpenAI-compatible endpoint (DeepSeek / Ollama / OpenAI)
with retry+backoff, per-batch checkpointing, isometric constraint, glossary,
and n-best shorter variants. See dubadabidu/prompts/translate_system.md."""
from __future__ import annotations
import threading
from concurrent.futures import ThreadPoolExecutor
import csv, json, logging, os
from importlib.resources import files
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from openai import OpenAI
from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import Config, Translation
from dubadabidu.core.languages import lang_name
from dubadabidu.engines import llm

log = logging.getLogger("dubadabidu.s3")

# Strict schemas for the {"type":"json_schema"} response_format (LM Studio /
# OpenAI structured outputs). One per pass — draft/adapt emit translations,
# reflect emits critiques, terms emits the terminology base.
def _segments_schema(props: dict, required: list) -> dict:
    return {"type": "object",
            "properties": {"segments": {"type": "array", "items": {
                "type": "object", "properties": props, "required": required}}},
            "required": ["segments"]}


_JSON_SCHEMA = _segments_schema(
    {"id": {"type": "string"}, "text": {"type": "string"},
     "variants": {"type": "array", "items": {"type": "string"}}},
    ["id", "text", "variants"])
_REFLECT_SCHEMA = _segments_schema(
    {"id": {"type": "string"}, "issues": {"type": "string"}}, ["id", "issues"])
_ADEQUACY_SCHEMA = _segments_schema(
    {"id": {"type": "string"}, "score": {"type": "integer"},
     "issue": {"type": "string"}}, ["id", "score", "issue"])
_TERMS_SCHEMA = {
    "type": "object",
    "properties": {"terms": {"type": "array", "items": {
        "type": "object",
        "properties": {"src": {"type": "string"}, "tr": {"type": "string"}},
        "required": ["src", "tr"]}}},
    "required": ["terms"],
}
_SHORTEN_SCHEMA = {
    "type": "object",
    "properties": {"variants": {"type": "array", "items": {"type": "string"}}},
    "required": ["variants"],
}


def _glossary(src: str, lang: str) -> str:
    """glossary/<source>/<target>.csv: `source term,target term` rows."""
    p = Path("glossary") / src / f"{lang}.csv"
    if not p.exists():
        return ""
    with p.open(encoding="utf-8") as fh:
        rows = [f"  {r[0]} -> {r[1]}" for r in csv.reader(fh)
                if len(r) >= 2 and not r[0].startswith("#")]
    return (f"Mandatory terminology ({lang_name(src)} -> target):\n"
            + "\n".join(rows)) if rows else ""


def _prompt(src: str, lang: str, tol: float, n_var: int,
            name: str = "translate_system") -> str:
    # package data (src/dubadabidu/prompts/), so an installed wheel has them
    tpl = files("dubadabidu").joinpath("prompts", f"{name}.md").read_text(encoding="utf-8")
    return (tpl.replace("{SRC}", lang_name(src))
               .replace("{LANG}", lang_name(lang))
               .replace("{TOL}", str(int(tol * 100)))
               .replace("{NVAR}", str(n_var)))


def load_terms(cfg: Config, video: str, lang: str) -> list[dict] | None:
    """The cached terms_<lang>.json, or None before extraction. Caches written
    before the source language became configurable key the source term "uk";
    it is "src" now."""
    cache = M.video_workdir(cfg, video) / f"terms_{lang}.json"
    if not cache.exists():
        return None
    terms = json.loads(cache.read_text(encoding="utf-8"))["terms"]
    for t in terms:
        if "uk" in t and "src" not in t:
            t["src"] = t.pop("uk")
    return terms


def terms_block(cfg: Config, terms: list[dict]) -> str:
    if not terms:
        return ""
    return (f"Video-specific terminology ({lang_name(cfg.source_language)}"
            f" -> target, mandatory):\n"
            + "\n".join(f"  {t['src']} -> {t['tr']}" for t in terms))


def _terms(client: OpenAI, tcfg: Translation, cfg: Config, video: str, man: dict, lang: str) -> str:
    """Video-specific terminology base, extracted once per video+lang (cached).
    Injected next to the static glossary so every batch translates domain terms
    and proper nouns identically — the document-level consistency lever."""
    terms = load_terms(cfg, video, lang)
    if terms is None:
        cache = M.video_workdir(cfg, video) / f"terms_{lang}.json"
        transcript = "\n".join(u["text_src"] for u in man["utterances"])
        src = lang_name(cfg.source_language)
        data = llm.chat(client, tcfg,
                     f"From this {src} art-course transcript, extract up to "
                     f"30 domain terms and proper nouns whose {lang_name(lang)} "
                     f"translation must stay consistent throughout the course. "
                     f"Give your best dubbing-appropriate translation for each. "
                     f'Output STRICT JSON: {{"terms":[{{"src":"...","tr":"..."}}]}}',
                     transcript, schema=_TERMS_SCHEMA)
        terms = data.get("terms", [])
        cache.write_text(json.dumps({"terms": terms}, ensure_ascii=False,
                                    indent=2), encoding="utf-8")
        log.info("%s: %d terms extracted -> %s", lang, len(terms), cache.name)
    return terms_block(cfg, terms)


def _avoid_block(cfg: Config, lang: str, mandatory: str) -> str:
    """Prompt section asking the model to route around words the TTS mis-stresses.

    THE ONE REMEDIATION THAT NEEDS NO NEW CAPABILITY. Automated Russian stress
    detection is closed (FINDINGS 2.1f-2.1h: four detectors, all at or under the
    AUC that WER already gives free) and so is selection (2.1i/2.1j: consensus
    is ANTI-correlated, because for some words qwen is reliably wrong and the
    majority placement is the wrong one). What is left is per-word control, and
    the cheapest form of it is not saying the word: the translation layer is
    ours, it already takes a mandatory glossary, and most of the marked words
    are ordinary vocabulary with ordinary synonyms.

    Measured against the first real review pass (46 ru segments, 13 marks):
    avoidance has a plausible synonym for 6-7 of the 9 marked words, where
    respelling reaches 4 and the `ё` lever reaches 0 (no marked word is missing
    a `ё`; the one that has it was mis-stressed anyway).

    A PREFERENCE, NOT A BAN, and the wording matters. A word with no natural
    synonym must survive untouched — otherwise this trades a stress error for a
    paraphrase nobody asked for, in a course where `натюрморт` is the subject.
    That trade is unmeasured: there is no evidence yet that the listener prefers
    a correctly-stressed synonym to a mis-stressed exact word, so the prompt is
    written to lose gracefully.

    PRECEDENCE IS STATED because the two sections contradict each other by
    construction: the glossary and the terms base both say "mandatory", and a
    mandatory term can also be mis-stressed. Terminology wins — consistency
    across a 20-video course outranks one word's stress — and a collision is
    logged rather than silently resolved.
    """
    tcfg = cfg.translation
    if not tcfg.avoid_mis_stressed:
        return ""
    from dubadabidu.qc.stress_words import load_avoid_list
    words = load_avoid_list(lang, int(tcfg.avoid_min_marks))
    if not words:
        return ""
    log.info("%s: avoidance list active — %d word(s) from stress_lexicon_%s.json",
             lang, len(words), lang)
    # STEM-PREFIX, not substring, and the direction matters. The lexicon holds
    # inflected forms (`натюрморте`) while the glossary and terms base hold
    # dictionary forms (`натюрморт`), so `w in mandatory` asks whether the
    # LONGER string appears in the shorter one and always fails — which is how
    # the course's own subject term ended up routed around. Compare on a stem
    # instead: a mandatory term protects every form built on it.
    mand_low = mandatory.lower()
    import re as _re
    mand_words = set(_re.findall(r"[^\W\d_]+", mand_low, _re.UNICODE))
    def _protected(w: str) -> bool:
        wl = w.lower()
        return any(wl.startswith(m) or m.startswith(wl)
                   for m in mand_words if len(m) >= 4)
    clash = sorted({w for w, _ in words if _protected(w)})
    if clash:
        log.info("%s: %d avoid-list word(s) are mandatory terminology — "
                 "terminology wins, they will not be routed around: %s",
                 lang, len(clash), ", ".join(clash))
    listed = ", ".join(f"{w} ({n}x)" for w, n in words)
    # The three clauses below are not hedging — each one is a failure mode
    # MEASURED on a live A/B against these exact segments (2026-08-11):
    #   - it inflected instead of substituting: `натюрморте` -> `натюрморта`,
    #     `белилам` -> `белилами`. A different case of the same word is stressed
    #     on the same syllable, so that is not avoidance at all, it is the same
    #     defect wearing a different ending.
    #   - it DELETED the noun: "разместить самые светлые цвета" came back as
    #     "разместить самые светлые". Avoiding a word by dropping it is a
    #     content loss the adequacy judge might well pass, since nothing was
    #     mistranslated.
    #   - it rewrote words that were never on the list (`участков` -> `зон`),
    #     which is churn the reviewer has to re-read for no benefit.
    return (
        "Words the TTS voice mis-stresses (marked by a native listener; the "
        "count is how often).\n"
        "PREFER a natural synonym or rephrasing where one exists. This is a "
        "preference, not a rule:\n"
        "  - use a DIFFERENT WORD or restructure the phrase. Putting the same "
        "word in another case, number or tense is NOT a substitute — it is "
        "pronounced the same way;\n"
        "  - never drop the word without carrying its meaning, and never "
        "change the meaning, drop an instruction or invent terminology;\n"
        "  - if the mandatory terminology above fixes a word, KEEP IT — "
        "terminology wins;\n"
        "  - if no natural alternative exists, keep the word. An exact word "
        "beats an awkward paraphrase;\n"
        "  - change nothing else. Words not listed here must be translated "
        "exactly as you otherwise would.\n"
        f"  {listed}")


def _measured_cps(cfg: Config, lang: str, min_samples: int = 10) -> float | None:
    """Median TTS speaking rate (chars/second) measured from past synths of
    this language across all work/*/manifest.json. The prompt's char bound is
    relative to SOURCE length (uk or ru) — a poor proxy for how long the
    TARGET text takes to speak (German runs long, English short). A measured budget lets
    the LLM aim at the actual slot instead of guessing.

    Samples are filtered to the engine that will synthesize THIS run (edge
    voices pace differently from qwen — Mac edge prototyping must not skew
    GPU qwen budgets). Legacy samples with no engine tag are used
    only as a fallback when the engine-matched pool is too small."""
    import statistics
    from dubadabidu.core.manifest import resolve_engine
    engine = resolve_engine(cfg.tts, lang)
    rates, legacy = [], []
    for mp in Path(cfg.work_dir).glob("*/manifest.json"):
        try:
            m = json.loads(mp.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        for u in m.get("utterances", []):
            tr = u.get("tr", {}).get(lang, {})
            dur, text = tr.get("synth_dur"), tr.get("text", "")
            if dur and dur > 0.5 and len(text) >= 20:  # skip trivial segments
                se = tr.get("synth_engine")
                (rates if se == engine else legacy if se is None else []
                 ).append(len(text) / dur)
    if len(rates) < min_samples:
        rates += legacy
    if len(rates) < min_samples:
        return None
    return statistics.median(rates)


def shorten(cfg: Config, lang: str, text_src: str, text: str, max_chars: int,
            n: int = 2) -> list[str]:
    """Emergency rewrite for s5 overflow: the pre-generated variants were all
    too long, so ask the LLM for n candidates under a HARD char budget derived
    from the measured synth duration. Returns [] when the endpoint is
    unavailable (no key / offline) — s5 then degrades to the overflow flag."""
    tcfg = cfg.translation
    key = os.environ.get(tcfg.api_key_env)
    if not key:
        log.warning("%s not set — cannot request emergency shorter variants",
                    tcfg.api_key_env)
        return []
    from openai import OpenAI
    client = OpenAI(base_url=tcfg.base_url, api_key=key)
    sysmsg = (
        f"You shorten dubbing lines for a painting course voice-over.\n"
        f"Rewrite the given {lang_name(lang)} line so it keeps the exact "
        f"instructional meaning of the {lang_name(cfg.source_language)} "
        f"source but fits a tighter "
        f"time slot. Produce {n} candidates, EACH AT MOST {max_chars} "
        f"characters, progressively shorter. Drop filler and pleasantries "
        f"before dropping instruction. Natural spoken {lang_name(lang)}.\n"
        f'Output STRICT JSON: {{"variants":["...","..."]}}')
    user = json.dumps({"source": text_src, "current": text,
                       "max_chars": max_chars}, ensure_ascii=False)
    try:
        data = llm.chat(client, tcfg, sysmsg, user, retries=1,
                     schema=_SHORTEN_SCHEMA)
        return [v.strip() for v in data.get("variants", []) if v.strip()]
    except Exception as e:
        log.warning("emergency shorten failed (%s); keeping overflow", e)
        return []


_REPHRASE_SCHEMA = {
    "type": "object",
    "properties": {"text": {"type": "string"}},
    "required": ["text"],
}


def rephrase_avoiding(cfg: Config, lang: str, text_src: str, text: str,
                      avoid: list[str]) -> str | None:
    """Rewrite one line so it no longer contains the words in `avoid`, or None.

    The text-side fix for a word back-transcription loses in EVERY take
    (workflows.autopilot). Fresh takes cannot reach it: when Whisper hears the
    same wrong thing each time, the word itself is hard to hear in that voice,
    and a listener will miss it too. Same idea as _avoid_block, but per segment
    and driven by ASR rather than by a listener's marks.

    None when the endpoint is unavailable, the call fails, or the answer still
    contains an avoided word — the caller then keeps the line and escalates."""
    from dubadabidu.core.text_norm import stress_key
    from dubadabidu.qc.stress_words import tokenize
    tcfg = cfg.translation
    key = os.environ.get(tcfg.api_key_env)
    if not key:
        log.warning("%s not set — cannot rephrase around misheard words",
                    tcfg.api_key_env)
        return None
    from openai import OpenAI
    client = OpenAI(base_url=tcfg.base_url, api_key=key)
    sysmsg = (
        f"You fix dubbing lines for a painting course voice-over.\n"
        f"Speech recognition keeps mishearing some words of this "
        f"{lang_name(lang)} line in the synthetic voice, so a viewer may "
        f"mishear them too. Rewrite the line so none of the listed words "
        f"appears: use a DIFFERENT, clearly audible word or restructure the "
        f"phrase. Another case or number of the same word does not count. "
        f"Keep the exact instructional meaning of the "
        f"{lang_name(cfg.source_language)} source, keep about the same "
        f"length, and change nothing else. Natural spoken {lang_name(lang)}.\n"
        f'Output STRICT JSON: {{"text":"..."}}')
    user = json.dumps({"source": text_src, "current": text, "avoid": avoid},
                      ensure_ascii=False)
    try:
        data = llm.chat(client, tcfg, sysmsg, user, retries=1,
                        schema=_REPHRASE_SCHEMA)
    except Exception as e:
        log.warning("rephrase failed (%s); keeping the line", e)
        return None
    new = str(data.get("text", "")).strip()
    banned = {stress_key(w) for w in avoid}
    if not new or new == text or banned & {stress_key(w) for w in tokenize(new)}:
        log.warning("rephrase did not remove %s; keeping the line", avoid)
        return None
    return new


def _adequacy(ask, shared: str, batch: list, src: str, lang: str, flag: int,
              tcfg: Translation) -> None:
    """LLM-judge each FINAL translation against its source; store
    {score 1-5, issue} in tr[lang]['adequacy'] and log sub-threshold segments.
    Never fatal — a judge failure must not abort a translated batch."""
    sysmsg = (
        f"You are a bilingual QA judge for {lang_name(src)} -> {lang_name(lang)} "
        f"dubbing of a painting course. For each segment, compare the "
        f"{lang_name(lang)} translation ('tr') against the {lang_name(src)} "
        f"source ('src') and rate FAITHFULNESS 1-5 (5 = complete, accurate, natural "
        f"dubbing; 3 = minor drift; 1 = wrong meaning or a dropped "
        f"instruction). Weigh mistranslation, omitted instructions, wrong "
        f"terminology, invented content — NOT length or word choice for timing. "
        f"'issue' = a short reason, or 'ok' when the score is 5.\n"
        f'Output STRICT JSON: {{"segments":[{{"id":"..","score":5,"issue":"ok"}}]}}'
        + (("\n\n" + shared) if shared else ""))
    payload = [{"id": u["id"], "src": u["text_src"], "tr": u["tr"][lang]["text"]}
               for u in batch]
    try:
        scored = ask(sysmsg, payload, schema=_ADEQUACY_SCHEMA,
                     model=tcfg.adequacy_model)
    except Exception as e:                     # judge is best-effort
        log.warning("%s: adequacy judge failed (%s); skipping batch", lang, e)
        return
    flagged = []
    for u in batch:
        s = scored.get(u["id"])
        if not s:
            continue
        score = int(s.get("score", 0))
        u["tr"][lang]["adequacy"] = {"score": score,
                                     "issue": s.get("issue", "").strip()}
        if score < flag:
            flagged.append((u["id"], score, s.get("issue", "")))
    if flagged:
        log.warning("%s: %d/%d below adequacy %d: %s", lang, len(flagged),
                    len(batch), flag,
                    ", ".join(f"{i}({sc}:{iss[:40]})" for i, sc, iss in flagged))


def _ordered(d: dict, before: list[str], new: list[str]) -> dict:
    """`d` with its keys in the order a sequential run leaves them: the keys it
    had before this run, then the ones added for each language in `langs`
    order, then anything else as it stands."""
    keys = [k for k in before if k in d]
    keys += [k for k in new if k in d and k not in keys]
    keys += [k for k in d if k not in keys]
    return {k: d[k] for k in keys}


def run(cfg: Config, video: str, langs: list[str]) -> None:
    from openai import OpenAI
    tcfg = cfg.translation
    key = os.environ.get(tcfg.api_key_env)
    if not key:
        raise SystemExit(f"Set {tcfg.api_key_env} in your environment "
                         f"(export {tcfg.api_key_env}=sk-...).")
    client = OpenAI(base_url=tcfg.base_url, api_key=key)
    man = M.load(cfg, video)

    passes = int(tcfg.passes)
    # LANGUAGES RUN CONCURRENTLY. Measured 2026-08-01 on a 62-utterance lesson:
    # 32 minutes elapsed for 1.3 languages while the process used 3.5 SECONDS of
    # CPU — it is round-trip latency almost end to end, so five languages
    # sequentially is ~5x longer than it needs to be for no extra work done.
    # Threads, not processes: the work is I/O, and a second process would load
    # its own copy of `man` and clobber the first on save.
    # Each language writes only u["tr"][<its own lang>], so the segment data is
    # disjoint; `man["stages"]` and the save itself are NOT, hence _save_lock.
    # API calls stay OUTSIDE the lock or this would be sequential again.
    save_lock = threading.Lock()
    # Threads add tr[<lang>], stages["s3_<lang>"] and translation_models[<lang>]
    # in whichever order they finish, so the manifest's bytes depended on
    # timing. Each save writes a copy in the order one language at a time
    # produces (ARCHITECTURE_PLAN.md §10.2). A copy, not an in-place reorder:
    # _adequacy writes into these dicts outside the lock.
    before_tr = [list(u["tr"]) for u in man["utterances"]]
    before_stages = list(man["stages"])
    before_models = list(man.get("translation_models", {}))

    def _save() -> None:
        out = dict(man)
        out["utterances"] = [dict(u, tr=_ordered(u["tr"], before_tr[i], langs))
                             for i, u in enumerate(man["utterances"])]
        out["stages"] = _ordered(man["stages"], before_stages,
                                 [f"s3_{lang}" for lang in langs])
        if "translation_models" in man:
            out["translation_models"] = _ordered(man["translation_models"],
                                                 before_models, langs)
        M.save(cfg, video, out)

    def _one_lang(lang: str) -> None:
        todo = [u for u in man["utterances"] if "text" not in u["tr"].get(lang, {})]
        if not todo:
            log.info("%s: cached", lang)
            return
        tol, nvar = tcfg.isometric_tolerance, tcfg.n_short_variants
        src = cfg.source_language
        terms = _terms(client, tcfg, cfg, video, man, lang)
        transcript = "\n".join(u["text_src"] for u in man["utterances"])
        # local servers (LM Studio / Ollama) have small context windows; a 1h
        # transcript in the system prompt of every batch overflows them
        # silently. Remote providers (DeepSeek 1M + context caching) keep the
        # full transcript — that shape is what makes cached batches ~free.
        local = any(h in tcfg.base_url for h in ("127.0.0.1", "localhost"))
        max_ctx = int(tcfg.max_context_chars)
        if local and len(transcript) > max_ctx:
            log.warning("local endpoint: transcript context capped "
                        "%d -> %d chars", len(transcript), max_ctx)
            transcript = transcript[:max_ctx] + "\n[... transcript truncated]"
        context = ("Full source transcript (context only, translate ONLY the "
                   "segments in the request):\n" + transcript)
        cps = _measured_cps(cfg, lang)
        pace = ""
        if cps:
            pace = (f"Measured speaking pace of the TTS voice in "
                    f"{lang_name(lang)}: ~{cps:.1f} characters per second. "
                    f"Hard duration budget: keep each segment's \"text\" under "
                    f"seconds × {cps:.1f} characters; make each variant "
                    f"progressively shorter than that.")
            log.info("%s: measured TTS pace %.1f chars/s -> duration budget "
                     "in prompt", lang, cps)
        # adequacy judge sees terminology only (built here so the avoid block
        # can check it for collisions before the prompts are assembled)
        adeq_shared = "\n\n".join(x for x in [_glossary(src, lang), terms] if x)
        # words the TTS mis-stresses — ru/uk only, and deliberately NOT part of
        # adeq_shared: the judge grades faithfulness, and knowing which words we
        # would rather avoid could bias it toward approving a paraphrase.
        avoid = _avoid_block(cfg, lang, adeq_shared)
        # pace goes BEFORE the long transcript context so it isn't buried
        shared = "\n\n".join(x for x in [_glossary(src, lang), terms, avoid, pace,
                                         context] if x)
        sys_draft = _prompt(src, lang, tol, nvar) + "\n\n" + shared
        sys_reflect = (_prompt(src, lang, tol, nvar, "translate_reflect")
                       + "\n\n" + shared)
        sys_adapt = (_prompt(src, lang, tol, nvar, "translate_adapt")
                     + "\n\n" + shared)
        # (adeq_shared is built above, before the avoid block, because that
        # block needs it to detect terminology collisions. The judge still sees
        # terminology only — not the transcript, the pace budget or the avoid
        # list — because it grades faithfulness, not length or word choice.)
        flag = int(tcfg.adequacy_flag)

        answered: set[str] = set()

        def _ask(sysmsg, payload, schema=_JSON_SCHEMA, model=None):
            data = llm.chat(client, tcfg, sysmsg,
                         json.dumps({"segments": payload}, ensure_ascii=False),
                         schema=schema, model=model, seen=answered)
            by_id = {s["id"]: s for s in data.get("segments", [])}
            dropped = [p for p in payload if p["id"] not in by_id]
            if dropped:  # small models drop segments; a singleton request is
                # near-impossible to drop — rescue instead of failing the run
                log.warning("LLM dropped %d segments (%s); retrying one by one",
                            len(dropped), [p["id"] for p in dropped])
                for p in dropped:
                    data = llm.chat(client, tcfg, sysmsg,
                                 json.dumps({"segments": [p]}, ensure_ascii=False),
                                 schema=schema, model=model, seen=answered)
                    by_id.update({s["id"]: s for s in data.get("segments", [])})
            missing = [p["id"] for p in payload if p["id"] not in by_id]
            if missing:
                raise RuntimeError(f"LLM dropped segments {missing}; re-run s3.")
            return by_id

        bs = tcfg.batch_size
        for i in range(0, len(todo), bs):
            batch = todo[i:i + bs]
            payload = [{"id": u["id"], "src": u["text_src"], "chars": len(u["text_src"]),
                        "seconds": round(u["end"] - u["start"], 1)} for u in batch]
            final = _ask(sys_draft, payload)
            if passes >= 3:  # translate -> reflect -> adapt
                drafted = [dict(p, draft=final[p["id"]]["text"]) for p in payload]
                # a stronger critic on the reflect pass only (~1/3 of tokens) is
                # the cheapest known quality lever; unset => same model
                critique = _ask(sys_reflect, drafted, schema=_REFLECT_SCHEMA,
                                model=tcfg.reflect_model)
                adapted = [dict(d, issues=critique[d["id"]]["issues"])
                           for d in drafted]
                n_ok = sum(1 for d in adapted if d["issues"].strip().lower() == "ok")
                log.info("%s: reflect pass — %d/%d drafts clean",
                         lang, n_ok, len(adapted))
                final = _ask(sys_adapt, adapted)
            # Build every value first, then splice under the lock. The mutation
            # is `u["tr"][lang] = ...`, i.e. an INSERT into a dict that another
            # language's thread may be inside json.dumps() over. The lock only
            # ever covered the save, not the writes it serialises against.
            # I could not force a failure in 400 attempts, so this is a hazard
            # rather than an observed bug — but it is unsynchronised access on a
            # 32-minute paid path, and doing it correctly costs nothing.
            done = {u["id"]: {
                "text": final[u["id"]]["text"].strip(),
                "variants": [v.strip()
                             for v in final[u["id"]].get("variants", [])]}
                for u in batch}
            with save_lock:
                for u in batch:
                    u["tr"].setdefault(lang, {}).update(done[u["id"]])
            # adequacy gate: judge the FINAL text against the source. QC only
            # ever checked the AUDIO (WER/sim/MOS) — a mistranslation passes all
            # of those and only a human reading the review page caught it. Here
            # a cheap LLM-judge flags unfaithful segments BEFORE synthesis.
            # OUTSIDE the lock: it is an API round trip, and holding the lock
            # across it would serialise the languages this function exists to
            # overlap. It writes tr[lang]["adequacy"] into a key this thread
            # already created above, so no new insert races a concurrent save.
            if tcfg.adequacy_check:
                _adequacy(_ask, adeq_shared, batch, src, lang, flag, tcfg)
            with save_lock:
                man["stages"][f"s3_{lang}"] = f"{min(i+bs, len(todo))}/{len(todo)}"
                _save()
            log.info("%s: %d/%d", lang, min(i + bs, len(todo)), len(todo))
        with save_lock:
            man["stages"][f"s3_{lang}"] = "done"
            # which checkpoint(s) actually answered, merged across resumed runs
            prev = man.setdefault("translation_models", {}).get(lang, [])
            man["translation_models"][lang] = sorted(set(prev) | answered)
            _save()

    # one worker per language unless translation.lang_workers says otherwise
    workers = max(1, int(tcfg.lang_workers if tcfg.lang_workers is not None
                         else len(langs)))
    if workers > 1 and len(langs) > 1:
        with ThreadPoolExecutor(max_workers=min(workers, len(langs)),
                                thread_name_prefix="tr") as ex:
            # list() so an exception in any language surfaces here rather than
            # being swallowed by the context manager
            list(ex.map(_one_lang, langs))
    else:
        for lang in langs:
            _one_lang(lang)
