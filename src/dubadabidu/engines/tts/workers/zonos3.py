# SPDX-License-Identifier: AGPL-3.0-or-later
"""ZONOS3-Mini worker (Zyphra, 0.9B, Apache-2.0 weights), cloned from the
reference audio alone — no transcript.

Won the 2026-12-09 blind test 19/19 on Ukrainian against edge-tts, which the
listener marked unusable 20/20 (FINDINGS §2.1u). On Russian it lost to ESpeech
and to qwen, so it is routed to uk only. Runs with the python of the ZONOS3
checkout's own uv environment (see remote.engine_setup.zonos3)."""
from __future__ import annotations

from _protocol import Request, serve

MODEL = "hf://Zyphra/ZONOS3-Mini/lm/zonos3_mini"
SR = 44100                          # the model card's output rate


def load():
    from zonos3_sgl.tts import TTSLLM, TTSSamplingParams

    tts = TTSLLM(model_path=MODEL, attention_backend="fa", cache_type="naive",
                 memory_ratio=0.5)

    def synth(r: Request) -> int:
        (res,) = tts.generate([r["text"]], TTSSamplingParams(seed=42),
                              speaker_reference_audio=r["ref_wav"], language=r["lang"])
        tts.save_audio(res["audio"] if isinstance(res, dict) else res, r["out"])
        return SR

    return synth


if __name__ == "__main__":
    serve(load)
