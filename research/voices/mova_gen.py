# SPDX-License-Identifier: AGPL-3.0-or-later
"""mova-tts (NeuTTS-Air fine-tune, Ukrainian, Apache-2.0), cloned from the
project reference. Stress from its own naholos front-end. Pod-side; own venv:
  pip install mova-tts
Needs the GATED neuphonic/neucodec weights: the driver copies them from the
Mac's Hugging Face cache, so no token ever reaches the pod."""
from __future__ import annotations

from pathlib import Path

from _common import Job, cli, run_lines


def main(job: Job, out_dir: str) -> int:
    from mova_tts import MovaTTS

    tts = MovaTTS(device="cuda", seed=0)
    voice = tts.voice(job["ref_wav"], job["ref_text"])

    def synth(text: str, path: Path) -> None:
        tts.save(tts.synthesize(text, voice), str(path))

    return run_lines(job, out_dir, synth)


if __name__ == "__main__":
    cli(main)
