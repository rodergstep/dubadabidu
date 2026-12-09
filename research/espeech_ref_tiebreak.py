# SPDX-License-Identifier: AGPL-3.0-or-later
"""Tie-break for §2.1w: palette ref_02 vs ref_03 as ESpeech's voice sample.

Both won 2/5 in the four-way page. Fifteen NEW sentences from the same lesson
(none of the first five): all seven whose shipped takes carry listener stress
marks, plus the eight longest of the rest. Same recipe as the four-way (nfe 32,
production master, same seed per sentence, RMS-matched), two clips per group.

  python -m research.espeech_ref_tiebreak --python work/.venvs/espeech/bin/python
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import soundfile as sf

from dubadabidu.core.config.loader import load as load_config
from dubadabidu.engines.tts import worker as W
from research.espeech_ab import WORK, master, rms_match
from research.espeech_ref_ab import ARMS as ALL_ARMS

SOURCE = Path("work/Organising the colour palette and materials/manifest.json")
SEGS = ["u0015", "u0020", "u0023", "u0027", "u0029", "u0030", "u0031",       # stress-marked
        "u0002", "u0003", "u0004", "u0005", "u0014", "u0022", "u0025", "u0026"]
ARMS = {k: ALL_ARMS[k] for k in ("ref02", "ref03")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True, help="the ESpeech environment's python")
    a = ap.parse_args()

    prod = load_config(Path("."), Path("config.yaml"), []).mix.master
    utts = {u["id"]: u for u in json.loads(SOURCE.read_text(encoding="utf-8"))["utterances"]}
    raw = WORK / "tiebreak_raw"
    raw.mkdir(exist_ok=True)
    # absolute(), not resolve(): a venv's python is a symlink to the base interpreter
    w = W._Worker("espeech", W.SPECS["espeech"], str(Path(a.python).absolute()))
    try:
        for i, seg in enumerate(SEGS):
            tr = utts[seg]["tr"]["ru"]
            text = W.prepare_text("espeech", tr.get("fitted_text") or tr["text"], "ru")
            for arm, (ref, ref_text) in ARMS.items():
                out = raw / f"{arm}_{seg}.wav"
                if not out.exists():
                    w.call({"text": text, "lang": "ru", "out": str(out.resolve()),
                            "ref_wav": str(ref.resolve()), "ref_text": ref_text,
                            "nfe_step": 32, "seed": 2000 + i})
            print(f"{seg} done ({i + 1}/{len(SEGS)})", flush=True)
    finally:
        w.stop()

    seg_dir = WORK / "bakeoff" / "seg"
    for arm in ARMS:
        d = seg_dir / f"tb-{arm}" / "ru"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for seg in SEGS:
            x, sr = sf.read(raw / f"{arm}_{seg}.wav")
            x = x if x.ndim == 1 else x.mean(1)
            sf.write(d / f"{seg}_t0.wav", rms_match(master(x, sr, prod)), sr)
    from dubadabidu.review import compare
    page = compare.build(WORK, "ru", [f"tb-{a}" for a in ARMS], min_seconds=0.0,
                         axis="sound quality AND your voice — clear, not dull, "
                              "no noises, sounds like you", tag="_espeech_tiebreak")
    print(f"page: {page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
