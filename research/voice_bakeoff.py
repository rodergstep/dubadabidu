# SPDX-License-Identifier: AGPL-3.0-or-later
"""Open cloning voices vs production, judged blind by ear.

  ru  production qwen (the shipped control arm)  vs  ESpeech-TTS-1  vs  ZONOS3-Mini
  uk  edge-tts OstapNeural (production)          vs  mova-tts      vs  ZONOS3-Mini

Every arm clones the SAME reference production uses (config.gpu.yaml:
ref/sketch_ref_08.trim12s.wav, 12 s), with its whisper transcript, and reads
the same sentences the shipped ru track reads (uk: the source transcript of
the same segments). So a page holds one sentence per group, and the only
thing that differs inside a group is the voice.

  python -m research.voice_bakeoff export    # jobs for the pod (no network)
  python -m research.voice_bakeoff ingest    # pulled clips -> blind pages
"""
from __future__ import annotations

import argparse
import json
import shutil
import unicodedata
from pathlib import Path

from research.voices._common import Job, Line

VIDEO = "Organising the colour palette and materials"
WORK = Path("work") / VIDEO
CACHE = Path("work/.voice_bakeoff")
REF_WAV = Path("ref/sketch_ref_08.trim12s.wav")
# configs/experiments/config.exp.ru-icl-stress.yaml, acutes removed
REF_TEXT_MARKED = ("Насту́пна ста́дія присвя́чується більш дета́льній проце́сі ме́нших форм. "
                   "Ме́нші фо́рми в на́шому етю́ді – це де́рево,")
PRODUCTION_RU = "qwen+fast+control"
# job name -> (generator script, lang, bake-off variant)
ARMS: dict[str, tuple[str, str, str]] = {
    "espeech_ru": ("espeech_gen.py", "ru", "espeech"),
    "mova_uk": ("mova_gen.py", "uk", "mova"),
    "zonos_ru": ("zonos_gen.py", "ru", "zonos3"),
    "zonos_uk": ("zonos_gen.py", "uk", "zonos3"),
}
AXIS = {"ru": "overall — the voice you would ship; wrong stress counts against it",
        "uk": "overall — the voice you would ship for the Ukrainian track"}


def strip_acutes(text: str) -> str:
    return unicodedata.normalize("NFC", "".join(
        c for c in unicodedata.normalize("NFD", text) if c != "́"))


def lines(work_dir: Path, lang: str) -> list[Line]:
    """ru: what the shipped track reads; uk: the source sentence of each of
    those segments."""
    man = json.loads((work_dir / "manifest.json").read_text(encoding="utf-8"))
    out: list[Line] = []
    for u in man["utterances"]:
        tr = (u.get("tr") or {}).get("ru") or {}
        if not tr.get("fitted"):
            continue
        text = (tr.get("fitted_text") or tr["text"]) if lang == "ru" else u.get("text_uk", "")
        if text.strip():
            out.append({"seg": u["id"], "text": text.strip()})
    return out


def export(work_dir: Path = WORK, cache: Path = CACHE) -> list[Path]:
    cache.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(REF_WAV, cache / "ref.wav")
    paths = []
    for name, (_script, lang, _variant) in ARMS.items():
        job: Job = {"lang": lang, "ref_wav": "ref.wav", "ref_text": strip_acutes(REF_TEXT_MARKED),
                    "lines": lines(work_dir, lang)}
        p = cache / f"{name}.json"
        p.write_text(json.dumps(job, ensure_ascii=False, indent=1), encoding="utf-8")
        paths.append(p)
        print(f"{p}: {len(job['lines'])} lines ({lang})")
    return paths


def edge_baseline(work_dir: Path, cache: Path) -> int:
    """The current uk voice, made here (it is a CPU web service). A failure
    only drops this arm from the uk page."""
    import asyncio

    import edge_tts

    from dubadabidu.core.languages import edge_voices
    out = cache / "out" / "edge_uk"
    out.mkdir(parents=True, exist_ok=True)
    made = 0
    for line in lines(work_dir, "uk"):
        wav = out / f"{line['seg']}.wav"
        if wav.exists():
            made += 1
            continue
        mp3 = wav.with_suffix(".mp3")
        try:
            asyncio.run(edge_tts.Communicate(line["text"], edge_voices()["uk"]).save(str(mp3)))
            import subprocess
            subprocess.run(["ffmpeg", "-loglevel", "error", "-y", "-i", str(mp3), str(wav)],
                           check=True)
            mp3.unlink()
            made += 1
        except Exception as e:                       # noqa: BLE001 — service-side outages
            print(f"edge {line['seg']}: {type(e).__name__}: {e}")
    return made


def ingest(work_dir: Path = WORK, cache: Path = CACHE, edge: bool = True) -> list[Path]:
    """Copy each arm's clips to bakeoff/seg/<variant>/<lang>/<seg>_t0.wav (the
    layout review.compare reads), then build one blind page per language."""
    from dubadabidu.review import compare
    bo = work_dir / "bakeoff" / "seg"
    pulled = {name: (lang, variant) for name, (_s, lang, variant) in ARMS.items()}
    if edge and edge_baseline(work_dir, cache):
        pulled["edge_uk"] = ("uk", "edge")
    variants: dict[str, list[str]] = {"ru": [PRODUCTION_RU], "uk": []}
    for name, (lang, variant) in pulled.items():
        src = cache / "out" / name
        clips = sorted(src.glob("u*.wav")) if src.is_dir() else []
        if not clips:
            print(f"{name}: no clips — left out of the {lang} page")
            continue
        dst = bo / variant / lang
        dst.mkdir(parents=True, exist_ok=True)
        for c in clips:
            shutil.copyfile(c, dst / f"{c.stem}_t0.wav")
        variants[lang].append(variant)
        print(f"{name}: {len(clips)} clips -> {dst}")
    pages = []
    for lang, vs in variants.items():
        if len(vs) < 2:
            print(f"{lang}: fewer than two voices, no page")
            continue
        pages.append(compare.build(work_dir, lang, vs, axis=AXIS[lang], max_groups=20,
                                   tag="_voices"))
        print(f"{lang} page: {pages[-1]}  ({', '.join(vs)})")
    return pages


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["export", "ingest"])
    ap.add_argument("--no-edge", action="store_true", help="ingest without the edge uk arm")
    a = ap.parse_args()
    if a.step == "export":
        export()
    else:
        ingest(edge=not a.no_edge)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
