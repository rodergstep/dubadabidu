# SPDX-License-Identifier: AGPL-3.0-or-later
"""ZONOS3-Mini (Zyphra, 0.9B, Apache-2.0 weights), cloned from the reference
audio alone (no transcript). Runs inside the ZONOS3 checkout:
  uv run --locked --package zonos3-sgl python zonos_gen.py JOB OUT
The documented offline API does not name a language argument; it is passed
only if generate() accepts one, and the run log says which happened."""
from __future__ import annotations

import inspect
from pathlib import Path

from _common import Job, cli, run_lines

MODEL = "hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini"


def main(job: Job, out_dir: str) -> int:
    from zonos3_sgl.tts import TTSLLM, TTSSamplingParams

    tts = TTSLLM(model_path=MODEL, attention_backend="fa", cache_type="naive",
                 memory_ratio=0.5)
    params = inspect.signature(tts.generate).parameters
    lang_kw = {"language": job["lang"]} if "language" in params else {}
    print("generate() params:", list(params), "| language passed:", bool(lang_kw), flush=True)

    def synth(text: str, path: Path) -> None:
        (res,) = tts.generate([text], TTSSamplingParams(seed=42),
                              speaker_reference_audio=job["ref_wav"], **lang_kw)
        tts.save_audio(res["audio"] if isinstance(res, dict) else res, str(path))

    return run_lines(job, out_dir, synth)


if __name__ == "__main__":
    cli(main)
