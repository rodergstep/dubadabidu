# SPDX-License-Identifier: AGPL-3.0-or-later
"""ESpeech-TTS-1 RL-V2 worker (F5-TTS, Russian, Apache-2.0).

Won the 2026-12-09 blind test 16/20 against production qwen, never marked
unusable (FINDINGS §2.1u). The text arrives already stress-marked in this
model's own "+" notation (engines/tts/worker.py does RUAccent in the main
venv), so this venv needs only f5-tts. The reference must be <= 12 s with its
exact transcript; the client checks both before the first request."""
from __future__ import annotations

from _protocol import Request, serve

REPO = "ESpeech/ESpeech-TTS-1_RL-V2"
CKPT = "espeech_tts_rlv2.pt"
VOCAB_REPO = "ESpeech/ESpeech-TTS-1_podcaster"   # the authors' demo loads every variant's vocab here
MODEL_CFG = {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512,
             "conv_layers": 4}
# the vocab has і but not є ї ґ, and the reference transcript is Ukrainian
UK_TO_VOCAB = str.maketrans("єїґЄЇҐ", "еігЕІГ")


def _device() -> str:
    """cuda on the pod; Apple's mps or cpu when run on a Mac (slow, but the
    same model and the same output)."""
    import torch
    if torch.cuda.is_available():
        return "cuda"
    return "mps" if torch.backends.mps.is_available() else "cpu"


def load():
    import soundfile as sf
    from f5_tts.infer.utils_infer import (infer_process, load_model, load_vocoder,
                                          preprocess_ref_audio_text)
    from f5_tts.model import DiT
    from huggingface_hub import hf_hub_download

    device = _device()
    print(f"espeech on {device}", flush=True)
    model = load_model(DiT, MODEL_CFG, hf_hub_download(REPO, CKPT),
                       vocab_file=hf_hub_download(VOCAB_REPO, "vocab.txt"), device=device)
    vocoder = load_vocoder(device=device)
    refs: dict[tuple[str, str], tuple[str, str]] = {}

    def synth(r: Request) -> int:
        key = (r["ref_wav"], r["ref_text"])
        if key not in refs:
            refs[key] = preprocess_ref_audio_text(
                r["ref_wav"], r["ref_text"].translate(UK_TO_VOCAB), show_info=print)
        ref_audio, ref_text = refs[key]
        if "seed" in r:
            import torch
            torch.manual_seed(int(r["seed"]))
        wave, sr, _ = infer_process(ref_audio, ref_text, r["text"], model, vocoder,
                                    cross_fade_duration=0.15,
                                    nfe_step=int(r.get("nfe_step", 32)), speed=1.0,
                                    show_info=print, device=device)
        sf.write(r["out"], wave, sr)
        return int(sr)

    return synth


if __name__ == "__main__":
    serve(load)
