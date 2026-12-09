# SPDX-License-Identifier: AGPL-3.0-or-later
"""ESpeech: is it duller and noisier than it has to be? (listener, 2026-12-09:
"better as the AI cloning, but technically it sounds dull, some noises time
to time".)

Measured first: against the speaker's own reference, ESpeech has ~4 dB less
presence (2-4 kHz) and 6-9 dB less air (>6 kHz); neither the Mac (~1 dB) nor
fitting (~0.5 dB) explains it, so it is the model's 24 kHz vocoder, made a
little worse by the master's -2 dB de-ess shelf at 7 kHz.

Four arms, same 5 sentences, same seed per sentence (so the sampling noise is
identical across arms and only the setting differs):
  A  nfe 32, production master                 (what ships)
  B  nfe 64, production master                 (more flow steps: fewer artifacts)
  C  nfe 32, presence/air EQ, no de-ess cut
  D  nfe 64, presence/air EQ, no de-ess cut
Every clip is RMS-matched over its speech frames, so the brighter arms cannot
win by sounding louder. Runs locally (ESpeech on Apple MPS) through the same
worker the pipeline uses; costs nothing.

  python -m research.espeech_ab --python work/.venvs/espeech/bin/python
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import soundfile as sf

from dubadabidu.core.config.loader import load as load_config
from dubadabidu.core.config.schema import Master, derive
from dubadabidu.engines.tts import worker as W

WORK = Path("work/espeech_mac_test")
REF_WAV = Path("ref/sketch_ref_08.trim12s.wav")
REF_TEXT = ("Наступна стадія присвячується більш детальній процесі менших форм. "
            "Менші форми в нашому етюді – це дерево,")
PRESENCE_HZ, PRESENCE_DB, PRESENCE_Q = 3000.0, 3.0, 0.8
AIR_HZ, AIR_DB = 6000.0, 4.0
TARGET_DBFS = -20.0
ARMS = {"A-nfe32": (32, False), "B-nfe64": (64, False),
        "C-nfe32-bright": (32, True), "D-nfe64-bright": (64, True)}


def brighten(audio: np.ndarray, sr: int) -> np.ndarray:
    from pedalboard import HighShelfFilter, PeakFilter, Pedalboard
    board = Pedalboard([PeakFilter(cutoff_frequency_hz=PRESENCE_HZ, gain_db=PRESENCE_DB,
                                   q=PRESENCE_Q),
                        HighShelfFilter(cutoff_frequency_hz=AIR_HZ, gain_db=AIR_DB)])
    return board(audio.astype(np.float32)[None, :], sr)[0]


def master(audio: np.ndarray, sr: int, m: Master) -> np.ndarray:
    """The production chain (stages/s6_mix._master), in memory."""
    from pedalboard import Compressor, HighpassFilter, HighShelfFilter, Limiter, Pedalboard
    board = Pedalboard([
        HighpassFilter(cutoff_frequency_hz=m.hpf_hz),
        Compressor(threshold_db=m.comp_threshold_db, ratio=m.comp_ratio,
                   attack_ms=m.comp_attack_ms, release_ms=m.comp_release_ms),
        HighShelfFilter(cutoff_frequency_hz=m.deess_hz, gain_db=m.deess_gain_db),
        Limiter(threshold_db=m.limiter_db)])
    return board(audio.astype(np.float32)[None, :], sr)[0]


def rms_match(audio: np.ndarray) -> np.ndarray:
    frame = 1024
    n = len(audio) // frame
    rms = np.sqrt((audio[:n * frame].reshape(n, frame) ** 2).mean(1) + 1e-12)
    speech = rms[rms > np.percentile(rms, 50)]
    gain = 10 ** (TARGET_DBFS / 20) / float(np.sqrt((speech ** 2).mean()))
    return np.clip(audio * gain, -0.99, 0.99)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--python", required=True, help="the ESpeech environment's python")
    a = ap.parse_args()

    cfg = load_config(Path("."), Path("config.yaml"), [])
    prod = cfg.mix.master
    bright_master = derive(prod, deess_gain_db=0.0)
    man = json.loads((WORK / "manifest.json").read_text(encoding="utf-8"))
    raw = WORK / "ab_raw"
    raw.mkdir(exist_ok=True)
    # absolute(), not resolve(): a venv's python is a symlink to the base
    # interpreter, and resolving it drops the venv's packages
    w = W._Worker("espeech", W.SPECS["espeech"], str(Path(a.python).absolute()))
    try:
        for nfe in sorted({n for n, _ in ARMS.values()}):
            for i, u in enumerate(man["utterances"]):
                tr = u["tr"]["ru"]
                out = raw / f"{u['id']}_nfe{nfe}.wav"
                if out.exists():
                    continue
                text = W.prepare_text("espeech", tr.get("fitted_text") or tr["text"], "ru")
                w.call({"text": text, "lang": "ru", "out": str(out.resolve()),
                        "ref_wav": str(REF_WAV.resolve()), "ref_text": REF_TEXT,
                        "nfe_step": nfe, "seed": 1000 + i})
                print(f"nfe {nfe} {u['id']} done", flush=True)
    finally:
        w.stop()

    seg = WORK / "bakeoff" / "seg"
    for arm, (nfe, bright) in ARMS.items():
        d = seg / arm / "ru"
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for u in man["utterances"]:
            x, sr = sf.read(raw / f"{u['id']}_nfe{nfe}.wav")
            x = x if x.ndim == 1 else x.mean(1)
            if bright:
                x = master(brighten(x, sr), sr, bright_master)
            else:
                x = master(x, sr, prod)
            sf.write(d / f"{u['id']}_t0.wav", rms_match(x), sr)
    from dubadabidu.review import compare
    page = compare.build(WORK, "ru", list(ARMS), min_seconds=0.0,
                         axis="sound quality — clarity, brightness, no noises "
                              "(same voice, same words)", tag="_espeech_ab")
    print(f"page: {page}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
