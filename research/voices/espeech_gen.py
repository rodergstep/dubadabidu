# SPDX-License-Identifier: AGPL-3.0-or-later
"""ESpeech-TTS-1 (F5-TTS, Russian, Apache-2.0), cloned from the project
reference. Stress comes from RUAccent in "+" notation, which this model was
trained on (a "+" immediately BEFORE the stressed vowel) — the same marks the
production path converts to acutes for qwen. Pod-side; own venv:
  pip install f5-tts ruaccent huggingface_hub soundfile
Reference must be <= 12 s (longer breaks the model, per its demo app)."""
from __future__ import annotations

import re
from pathlib import Path

from _common import Job, cli, run_lines

REPO = "ESpeech/ESpeech-TTS-1_RL-V2"          # RL tune of the 256K SFT checkpoint
CKPT = "espeech_tts_rlv2.pt"
VOCAB_REPO = "ESpeech/ESpeech-TTS-1_podcaster"  # the demo app's vocab source for every variant
MODEL_CFG = {"dim": 1024, "depth": 22, "heads": 16, "ff_mult": 2, "text_dim": 512,
             "conv_layers": 4}
UK_TO_VOCAB = str.maketrans("єїґЄЇҐ", "еіг" + "ЕІГ")
_TITLE_RU =re.compile(r"\b[А-ЯЁ][а-яё]*\b")   # as core/text_norm.lower_title_ru


def main(job: Job, out_dir: str) -> int:
    import soundfile as sf
    from f5_tts.infer.utils_infer import (infer_process, load_model, load_vocoder,
                                          preprocess_ref_audio_text)
    from f5_tts.model import DiT
    from huggingface_hub import hf_hub_download
    from ruaccent import RUAccent

    model = load_model(DiT, MODEL_CFG, hf_hub_download(REPO, CKPT),
                       vocab_file=hf_hub_download(VOCAB_REPO, "vocab.txt"), device="cuda")
    vocoder = load_vocoder(device="cuda")
    accent = RUAccent()
    accent.load(omograph_model_size="turbo3.1", use_dictionary=True, tiny_mode=False)
    # the reference is Ukrainian; the vocab has і but not є ї ґ
    ref_text = job["ref_text"].translate(UK_TO_VOCAB)
    ref_audio, ref_text = preprocess_ref_audio_text(job["ref_wav"], ref_text, show_info=print)

    def synth(text: str, path: Path) -> None:
        marked = accent.process_all(_TITLE_RU.sub(lambda m: m.group(0).lower(), text))
        print("  ", marked, flush=True)
        wave, sr, _ = infer_process(ref_audio, ref_text, marked, model, vocoder,
                                    cross_fade_duration=0.15, nfe_step=32, speed=1.0,
                                    show_info=print)
        sf.write(str(path), wave, sr)

    return run_lines(job, out_dir, synth)


if __name__ == "__main__":
    cli(main)
