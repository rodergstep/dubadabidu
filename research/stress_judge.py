# SPDX-License-Identifier: AGPL-3.0-or-later
"""Offline gate for an open audio-LLM Russian stress detector.

OPEN MODELS ONLY (the owner's rule, 2026-12-09: no Google or Microsoft
service in this loop). The judge is Qwen3-Omni-30B-A3B-Instruct (Apache-2.0,
Russian among its 19 speech-input languages), served by vLLM on a rented GPU
pod; this script talks to that server's OpenAI-compatible endpoint, so nothing
leaves the machines we rent.

WHY THIS ONE. Four detectors failed the gate, each for its own reason
(FINDINGS §2.1f-§2.1i). §2.1h showed the deepest problem: every one of them
needed a context-free oracle (RUAccent) for where stress SHOULD land, and that
oracle errs on real words (`пе́ред`) and cannot settle homographs
(`цве́та`/`цвета́`). An audio language model reads the sentence and hears the
take at once, so it decides the intended reading from context, the thing all
four lacked. Published evidence is split, and all of it is for closed models:
EmergentTTS-Eval reports Gemini judges near human agreement on pronunciation
(stress included), and a 2026 study (arXiv 2608.09930) finds such judges catch word-level errors only
selectively and depend on the prompt. Hence this gate, before any wiring.

LABELS (both already collected; nothing new is asked of the listener):
  shipped     the 46 shipped ru takes of the "Organising" lesson. The listener
              marked the mis-stressed WORDS on 2026-08-11 (manifest
              tr.ru.stress_words, 13 marks over 10 takes; FINDINGS §2.1k).
              A take with no mark counts as clean.
  ft-control  the production arm of the 2026-11-24 fine-tune blind test
              (compare_ruruft, axis "WORD STRESS"). A clip marked unusable is a
              stress error: identity was never in question for production.
              Take-level only, no word marks.
CONTROL THAT CAN FAIL: Silero v5_ru reading the same 46 texts. It places
stress with its own stress model (homographs included), so its takes are
close to error-free; a judge that flags many words there is reporting its own
noise, not qwen's errors. Its weights are CC BY-NC: a test instrument only,
never a voice in a shipped dub. They download from models.silero.ai, which
this Mac could not reach on 2026-12-09; the pod can generate them instead.

THE GATE, fixed before the first scored run (2026-12-09). PASS needs ALL of:
  1. shipped take-level AUC >= 0.80 (WER gives 0.647 free, MFA reached 0.641)
  2. one-sided permutation p < 0.05 for that AUC
  3. word recall >= 0.50 on the 13 marked words (a flag that lands on the
     wrong word cannot drive a re-roll of the right take, nor the lexicon)
  4. Silero control: <= 20% of takes carry any flag
ft-control AUC and repeat self-agreement are reported as corroboration only.
One model, chosen before the run; the prompt is not tuned against the labels.
A change of design is a new, separately recorded run.

Run (needs `--extra judge` for Silero):
  on the pod:  vllm serve Qwen/Qwen3-Omni-30B-A3B-Instruct --port 8901
  then:        python -m research.stress_judge --model Qwen/Qwen3-Omni-30B-A3B-Instruct \
                   --base-url http://127.0.0.1:8901/v1      (via an ssh tunnel)
  --dry-run loads and counts the labels with no model at all.
Writes ledger/stress_judge_validation.json. Raw answers are cached under
work/.stress_judge/ so a re-run re-scores without asking the model again.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import random
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, TypedDict

from dubadabidu.core import ledger

if TYPE_CHECKING:
    from openai import OpenAI
    from openai.types.chat import ChatCompletionMessageParam

VIDEO = "Organising the colour palette and materials"
FT_VARIANT = "qwen+fast+control"
LOCAL_URL = "http://127.0.0.1:8901/v1"
CACHE = Path("work/.stress_judge")
SILERO_MODEL = "v5_ru"
SILERO_SPEAKER = "aidar"     # male, like the speaker
SILERO_SR = 48000

GATE_AUC = 0.80
GATE_P = 0.05
GATE_RECALL = 0.50
GATE_CONTROL_FLAG_RATE = 0.20
MIN_CONTROL_COVERAGE = 0.80     # below this share of control clips: no verdict

SYSTEM = """You are a native Russian speaker and a phonetician checking a \
synthesized voice-over for LEXICAL STRESS errors only.

You get the exact Russian text that was synthesized and the audio. For every \
word, decide which syllable the speaker actually stressed, and compare it with \
the correct stress for that word IN THIS SENTENCE (use the context to choose \
between homographs and between case forms).

Report only words whose stress is on the wrong syllable. Do NOT report accent, \
vowel quality without a stress shift, pace, intonation, audio quality, or \
words you cannot hear clearly. A sentence with no stress error is common; \
return an empty list then.

Answer with JSON only:
{"errors": [{"word": "<word exactly as in the text>",
             "heard": "<the word with the stressed vowel in UPPER case>",
             "expected": "<the word with the correct stressed vowel in UPPER case>"}]}"""


class JudgedError(TypedDict):
    word: str
    heard: str
    expected: str


class CacheEntry(TypedDict):
    model: str
    answered_by: str
    errors: list[JudgedError]
    parsed: bool
    raw: str


@dataclass(frozen=True)
class Item:
    """One take to judge, with what the listener said about it."""
    key: str
    source: str              # shipped | ft-control | control
    seg: str
    wav: Path
    text: str
    error: bool | None       # None = no label (the Silero control)
    marked: tuple[str, ...] = ()


@dataclass
class Judged:
    item: Item
    runs: list[list[JudgedError]] = field(default_factory=list)

    def flags(self) -> float:
        """Mean number of flagged words over the repeats: the take score."""
        return sum(len(r) for r in self.runs) / len(self.runs) if self.runs else 0.0

    def flagged_words(self, run: int) -> set[str]:
        return {norm_word(e["word"]) for e in self.runs[run]}


# ---------------------------------------------------------------- loading
def norm_word(w: str) -> str:
    """Compare words the way a listener means them: case, ё/е, stress marks and
    punctuation do not make a different word."""
    w = unicodedata.normalize("NFD", w.lower())
    w = "".join(c for c in w if unicodedata.category(c) != "Mn")   # drops U+0301, ё's diaeresis
    return re.sub(r"[^\w-]", "", w).strip("-")


def load_shipped(work_dir: Path, lang: str = "ru") -> list[Item]:
    man = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    items: list[Item] = []
    for u in man["utterances"]:
        tr = (u.get("tr") or {}).get(lang) or {}
        if not tr.get("fitted"):
            continue
        marked = tuple(tr.get("stress_words") or ())
        items.append(Item(key=f"shipped:{u['id']}", source="shipped", seg=u["id"],
                          wav=work_dir / tr["fitted"],
                          text=tr.get("fitted_text") or tr["text"],
                          error=bool(marked), marked=marked))
    return items


def load_ft_control(work_dir: Path, lang: str = "ru") -> list[Item]:
    """The production clips of the stress-axis blind test, labelled by the
    export's `bad` lists."""
    bake = work_dir / "bakeoff"
    truth = json.loads((bake / "compare_ruruft_truth.json").read_text(encoding="utf-8"))
    export = json.loads((bake / "compare" / "compare_ruruft_export.json")
                        .read_text(encoding="utf-8"))
    man = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    text_of = {u["id"]: ((u.get("tr") or {}).get(lang) or {}).get("text") for u in man["utterances"]}
    bad = {c for g in export.values() for c in g.get("bad", [])}
    items: list[Item] = []
    for cid, meta in sorted(truth.items()):
        if cid.startswith("_") or meta["variant"] != FT_VARIANT:
            continue
        group = cid.split("c")[0]
        if group not in export:          # group never rated
            continue
        text = text_of.get(meta["seg"])
        if not text:
            continue
        items.append(Item(key=f"ft-control:{cid}", source="ft-control", seg=meta["seg"],
                          wav=bake / meta["path"], text=text, error=cid in bad))
    return items


def control_wav(it: Item) -> Path:
    h = hashlib.sha1(f"{SILERO_MODEL}/{SILERO_SPEAKER}\n{it.text}".encode()).hexdigest()[:10]
    return CACHE / "silero" / f"{it.seg}_{h}.wav"


def control_items(shipped: list[Item], synthesize: bool = True) -> list[Item]:
    """The same texts read by Silero v5_ru (cached). Texts that could not be
    synthesized are left out; summarize() refuses a verdict on a thin control.
    With synthesize=False only already-cached clips are used (the judge run on
    the Mac picks up clips the pod made)."""
    todo = [it for it in shipped if not control_wav(it).exists()]
    if todo and synthesize:
        import soundfile as sf
        from silero import silero_tts

        from dubadabidu.core.text_norm import localize_numbers
        try:
            model, _ = silero_tts(language="ru", speaker=SILERO_MODEL)
        except OSError as e:          # models.silero.ai unreachable
            print(f"  Silero weights unavailable ({e}); control is thin",
                  file=sys.stderr)
        else:
            for it in todo:
                wav = control_wav(it)
                wav.parent.mkdir(parents=True, exist_ok=True)
                audio = model.apply_tts(text=localize_numbers(it.text, "ru"),
                                        speaker=SILERO_SPEAKER, sample_rate=SILERO_SR)
                sf.write(str(wav), audio.numpy(), SILERO_SR)
    return [Item(key=f"control:{it.seg}", source="control", seg=it.seg,
                 wav=control_wav(it), text=it.text, error=None)
            for it in shipped if control_wav(it).exists()]


# ---------------------------------------------------------------- judging
def messages(text: str, wav_bytes: bytes) -> list[ChatCompletionMessageParam]:
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": [
            {"type": "text", "text": f"Text:\n{text}"},
            {"type": "input_audio", "input_audio": {
                "data": base64.b64encode(wav_bytes).decode("ascii"), "format": "wav"}},
        ]},
    ]


def _json_payload(content: str) -> object:
    """The answer's JSON: whole, fenced, or the last {...} after a reasoning
    preamble (a thinking model may not honour JSON mode)."""
    s = re.sub(r"<think>.*?</think>", "", content, flags=re.S).strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        for start in [m.start() for m in re.finditer(r"\{", s)][::-1]:
            try:
                return json.loads(s[start:s.rindex("}") + 1])
            except (json.JSONDecodeError, ValueError):
                continue
        raise


def parse_errors(content: str) -> list[JudgedError]:
    """Tolerant: fenced JSON, a bare list, a reasoning preamble, missing fields."""
    data = _json_payload(content)
    if not isinstance(data, (list, dict)):
        return []
    raw = data if isinstance(data, list) else data.get("errors", [])
    out: list[JudgedError] = []
    for e in raw:
        if isinstance(e, dict) and str(e.get("word", "")).strip():
            out.append(JudgedError(word=str(e["word"]), heard=str(e.get("heard", "")),
                                   expected=str(e.get("expected", ""))))
    return out


def prompt_hash() -> str:
    return hashlib.sha1(SYSTEM.encode()).hexdigest()[:8]


def cache_path(model: str, item: Item, run: int) -> Path:
    audio = hashlib.sha1(item.wav.read_bytes()).hexdigest()[:10]
    safe = re.sub(r"[^\w.-]", "_", model)
    return CACHE / safe / prompt_hash() / f"{item.key.replace(':', '__')}_{audio}_r{run}.json"


def judge_one(client: OpenAI, model: str, item: Item, run: int,
              json_mode: bool = True) -> list[JudgedError]:
    """One answer, cached. An unparseable answer counts as no flags and is
    kept verbatim (`raw`, `parsed: false`) so the share can be reported."""
    p = cache_path(model, item, run)
    if p.exists():
        entry: CacheEntry = json.loads(p.read_text(encoding="utf-8"))
        return entry["errors"]
    resp = client.chat.completions.create(
        model=model, temperature=0.0, timeout=600, max_tokens=4096,
        **({"response_format": {"type": "json_object"}} if json_mode else {}),
        messages=messages(item.text, item.wav.read_bytes()))
    raw = resp.choices[0].message.content or ""
    try:
        errors, parsed = parse_errors(raw), True
    except (json.JSONDecodeError, ValueError):
        errors, parsed = [], False
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(CacheEntry(model=model, answered_by=str(resp.model or model),
                                       errors=errors, parsed=parsed, raw=raw),
                            ensure_ascii=False, indent=1), encoding="utf-8")
    return errors


# ---------------------------------------------------------------- statistics
def auc(pos: list[float], neg: list[float]) -> float:
    """P(a random error take scores higher than a random clean one); ties 0.5."""
    if not pos or not neg:
        return float("nan")
    wins = sum((a > b) + 0.5 * (a == b) for a in pos for b in neg)
    return wins / (len(pos) * len(neg))


def auc_perm_p(scores: list[float], labels: list[bool], n: int = 5000,
               seed: int = 0) -> float:
    """One-sided: how often shuffled labels reach the observed AUC."""
    def labelled_auc(lab: list[bool]) -> float:
        pairs = list(zip(scores, lab, strict=True))
        return auc([s for s, y in pairs if y], [s for s, y in pairs if not y])

    rng = random.Random(seed)
    obs = labelled_auc(list(labels))
    lab = list(labels)
    hits = 0
    for _ in range(n):
        rng.shuffle(lab)
        hits += labelled_auc(lab) >= obs
    return (hits + 1) / (n + 1)


class WordStats(TypedDict):
    marked: int
    recalled: float          # mean over repeats
    flags_total: float       # mean over repeats, all shipped takes
    flags_on_marked: float   # flags that land on a marked word


def word_stats(judged: list[Judged]) -> WordStats:
    runs = len(judged[0].runs) if judged else 0
    marked = sum(len({norm_word(w) for w in j.item.marked}) for j in judged)
    rec = tot = hit = 0.0
    for r in range(runs):
        for j in judged:
            want = {norm_word(w) for w in j.item.marked}
            got = j.flagged_words(r)
            rec += len(want & got)
            tot += len(got)
            hit += len(want & got)
    return WordStats(marked=marked,
                     recalled=round(rec / runs / marked, 3) if runs and marked else 0.0,
                     flags_total=round(tot / runs, 2) if runs else 0.0,
                     flags_on_marked=round(hit / runs, 2) if runs else 0.0)


def self_agreement(judged: list[Judged]) -> float:
    """Share of takes whose flagged-word set is identical across repeats."""
    multi = [j for j in judged if len(j.runs) > 1]
    if not multi:
        return float("nan")
    same = sum(all(j.flagged_words(r) == j.flagged_words(0) for r in range(len(j.runs)))
               for j in multi)
    return round(same / len(multi), 3)


class Summary(TypedDict):
    model: str
    prompt: str
    repeats: int
    shipped_auc: float
    shipped_p: float
    shipped_n: list[int]
    word: WordStats
    control_flag_rate: float
    control_n: int
    ft_control_auc: float
    ft_control_n: list[int]
    self_agreement: float
    gate: dict[str, bool]
    verdict: str
    unparsed: int            # answers that were not JSON, scored as no flags


def summarize(model: str, repeats: int, shipped: list[Judged], control: list[Judged],
              ft: list[Judged], unparsed: int = 0) -> Summary:
    def split(js: list[Judged]) -> tuple[list[float], list[float]]:
        return ([j.flags() for j in js if j.item.error], [j.flags() for j in js if not j.item.error])
    sp, sn = split(shipped)
    fp, fn = split(ft)
    s_auc = round(auc(sp, sn), 3)
    s_p = round(auc_perm_p([j.flags() for j in shipped], [bool(j.item.error) for j in shipped]), 4)
    ws = word_stats(shipped)
    control_rate = round(sum(j.flags() > 0 for j in control) / len(control), 3) if control else float("nan")
    gate = {"auc": s_auc >= GATE_AUC, "p": s_p < GATE_P,
            "recall": ws["recalled"] >= GATE_RECALL,
            "control": bool(control) and control_rate <= GATE_CONTROL_FLAG_RATE}
    covered = len(control) >= MIN_CONTROL_COVERAGE * len(shipped)
    others_pass = all(v for k, v in gate.items() if k != "control")
    # a judge already failing on the labels needs no control to be refuted;
    # one passing them cannot be declared a PASS without its control
    verdict = ("PASS" if all(gate.values()) and covered else
               "INCOMPLETE" if others_pass and not covered else "FAIL")
    return Summary(model=model, prompt=prompt_hash(), repeats=repeats,
                   shipped_auc=s_auc, shipped_p=s_p, shipped_n=[len(sp), len(sn)],
                   word=ws, control_flag_rate=control_rate, control_n=len(control),
                   ft_control_auc=round(auc(fp, fn), 3), ft_control_n=[len(fp), len(fn)],
                   self_agreement=self_agreement(shipped + control + ft),
                   gate=gate, verdict=verdict, unparsed=unparsed)


# ---------------------------------------------------------------- CLI
def _load_env(env_file: Path = Path(".env")) -> None:
    """Same contract as the CLI: KEY=VALUE lines, the environment wins."""
    if env_file.exists():
        for line in env_file.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, _, v = line.partition("=")
                os.environ.setdefault(k.strip(), v.strip())


def _print_rows(name: str, js: list[Judged]) -> None:
    print(f"\n{name}")
    for j in js:
        lab = {True: "ERROR", False: "clean", None: "-"}[j.item.error]
        words = sorted({norm_word(e["word"]) for r in j.runs for e in r})
        marked = ",".join(j.item.marked)
        print(f"  {j.item.key:24s} {lab:5s} flags={j.flags():.1f} "
              f"judge={','.join(words) or '-'}" + (f"  listener={marked}" if marked else ""))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--model", help="audio-capable model id served at --base-url")
    ap.add_argument("--base-url", default=LOCAL_URL,
                    help="the self-hosted vLLM server (default: a tunnel on this machine)")
    ap.add_argument("--key-env", default="JUDGE_API_KEY",
                    help="only if the server was started with --api-key")
    ap.add_argument("--make-control", action="store_true",
                    help="only synthesize the Silero control clips, then exit")
    ap.add_argument("--export-control-texts", metavar="JSON",
                    help="write {clip file name: text} for the Silero clips still missing "
                         "(research.silero_batch makes them where Silero's host is reachable)")
    ap.add_argument("--no-json-mode", dest="json_mode", action="store_false",
                    help="do not request JSON mode (thinking models)")
    ap.add_argument("--workers", type=int, default=8, help="concurrent requests")
    ap.add_argument("--repeats", type=int, default=2)
    ap.add_argument("--work", default=f"work/{VIDEO}")
    ap.add_argument("--limit", type=int, default=0, help="judge only the first N per set (smoke)")
    ap.add_argument("--dry-run", action="store_true", help="load and count, no API calls")
    ap.add_argument("--out", default=str(ledger.path("stress_judge_validation.json")))
    a = ap.parse_args()

    work = Path(a.work)
    shipped = load_shipped(work)
    ft = load_ft_control(work)
    missing = [i.wav for i in shipped + ft if not i.wav.exists()]
    if missing:
        raise SystemExit(f"{len(missing)} labelled takes missing, e.g. {missing[0]}")
    marks = sum(len(i.marked) for i in shipped)
    print(f"shipped: {len(shipped)} takes, {sum(bool(i.error) for i in shipped)} marked, "
          f"{marks} marked words | ft-control: {len(ft)} clips, "
          f"{sum(bool(i.error) for i in ft)} unusable")
    if a.dry_run:
        return 0
    if a.export_control_texts:
        from dubadabidu.core.text_norm import localize_numbers
        todo = {control_wav(it).name: localize_numbers(it.text, "ru")
                for it in shipped if not control_wav(it).exists()}
        Path(a.export_control_texts).write_text(
            json.dumps(todo, ensure_ascii=False, indent=1), encoding="utf-8")
        print(f"{len(todo)} control texts -> {a.export_control_texts}")
        return 0
    if a.make_control:
        made = control_items(shipped)
        print(f"Silero control: {len(made)}/{len(shipped)} clips in {CACHE / 'silero'}")
        return 0
    if not a.model:
        raise SystemExit("--model is required (the id the vLLM server lists)")

    _load_env()
    from openai import OpenAI
    # a local vLLM server accepts any key unless it was started with --api-key
    client = OpenAI(base_url=a.base_url, api_key=os.environ.get(a.key_env) or "local")
    served = {m.id for m in client.models.list().data}
    if a.model not in served:
        raise SystemExit(f"{a.model} is not served here. Served: {', '.join(sorted(served))}")

    control = control_items(shipped, synthesize=False)

    def run(items: list[Item]) -> list[Judged]:
        from concurrent.futures import ThreadPoolExecutor
        items = items[: a.limit] if a.limit else items

        def one(it: Item) -> Judged:
            return Judged(it, [judge_one(client, a.model, it, r, a.json_mode)
                               for r in range(a.repeats)])

        with ThreadPoolExecutor(max_workers=max(1, a.workers)) as ex:
            out = list(ex.map(one, items))
        print(f"  {items[0].source if items else '-'}: {len(out)} judged", file=sys.stderr)
        return out

    js, jc, jf = run(shipped), run(control), run(ft)
    for name, group in (("shipped", js), ("Silero control", jc), ("ft-control", jf)):
        _print_rows(name, group)
    unparsed = 0
    for j in js + jc + jf:
        for r in range(a.repeats):
            entry: CacheEntry = json.loads(cache_path(a.model, j.item, r).read_text(encoding="utf-8"))
            unparsed += not entry.get("parsed", True)
    s = summarize(a.model, a.repeats, js, jc, jf, unparsed=unparsed)
    print("\n" + json.dumps(s, ensure_ascii=False, indent=1))
    if not a.limit:          # a smoke run is never recorded as the verdict
        out = Path(a.out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(s, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"-> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
