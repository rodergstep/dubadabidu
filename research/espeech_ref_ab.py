# SPDX-License-Identifier: AGPL-3.0-or-later
"""ESpeech: does a brighter, cleaner voice sample fix "dull"?

§2.1v ruled out settings (more steps, EQ): inaudible. ESpeech copies its
reference's recording closely, and the production sample
(sketch_ref_08.trim12s) is the darkest of the speaker's clips: presence
(2-4 kHz re 0.5-1 kHz) -21.9 dB, where the samples cut from the colour-palette
lesson sit at -11.6 to -16.7. Four arms, nothing else varied (nfe 32, production
master, same seed per sentence, RMS-matched):

  cur    sketch_ref_08.trim12s (production)          12.0 s
  ref02  palette ref_02, cut at a pause              8.9 s  brightest
  ref03  palette ref_03, cut at a pause              10.6 s cleanest (-54 dB floor)
  ref04  palette ref_04, whole                       10.0 s transcript already checked

Each transcript is whisper large-v3 on the TRIMMED clip, hand-corrected where
whisper misheard (ref04 "на тюрморті" -> "в натюрморті").

  python -m research.espeech_ref_ab --python work/.venvs/espeech/bin/python
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf

from dubadabidu.core.config.loader import load as load_config
from dubadabidu.engines.tts import worker as W
from research.espeech_ab import REF_TEXT, WORK, master, rms_match

REFS = WORK / "refs"
ARMS: dict[str, tuple[Path, str]] = {
    "cur": (Path("ref/sketch_ref_08.trim12s.wav"), REF_TEXT),
    "ref02": (REFS / "ref02.wav", "Таким чином зараз ми маємо практично всі кольори. "
                                  "І я хотів ще сказати, що в цьому спектрі,"),
    "ref03": (REFS / "ref03.wav", "Це фарба хромкобальт синьо-зелений. Це цікава фарба. "
                                  "Вона добре змішується з теплими кольорами."),
    "ref04": (REFS / "ref04.wav", "Я передусім видавлю ультрамарин, який потрібний для "
                                  "холодних партій в натюрморті."),
}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True, help="the ESpeech environment's python")
    a = ap.parse_args()

    prod = load_config(Path("."), Path("config.yaml"), []).mix.master
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    raw = WORK / "refab_raw"
    raw.mkdir(exist_ok=True)
    # absolute(), not resolve(): a venv's python is a symlink to the base interpreter
    w = W._Worker("espeech", W.SPECS["espeech"], str(Path(a.python).absolute()))
    try:
        for arm, (ref, ref_text) in ARMS.items():
            for i, u in enumerate(man["utterances"]):
                out = raw / f"{arm}_{u['id']}.wav"
                if out.exists():
                    continue
                tr = u["tr"]["ru"]
                text = W.prepare_text("espeech", tr.get("fitted_text") or tr["text"], "ru")
                w.call({"text": text, "lang": "ru", "out": str(out.resolve()),
                        "ref_wav": str(ref.resolve()), "ref_text": ref_text,
                        "nfe_step": 32, "seed": 1000 + i})
                print(f"{arm} {u['id']} done", flush=True)
    finally:
        w.stop()

    seg = WORK / "bakeoff" / "seg"
    for arm in ARMS:
        d = seg / f"sample-{arm}" / "ru"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for u in man["utterances"]:
            x, sr = sf.read(raw / f"{arm}_{u['id']}.wav")
            x = x if x.ndim == 1 else x.mean(1)
            sf.write(d / f"{u['id']}_t0.wav", rms_match(master(x, sr, prod)), sr)
    from dubadabidu.review import compare
    page = compare.build(WORK, "ru", [f"sample-{a}" for a in ARMS], min_seconds=0.0,
                         axis="sound quality AND your voice — clear, not dull, "
                              "no noises, sounds like you", tag="_espeech_refs")
    print(f"page: {page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
