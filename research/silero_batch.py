# SPDX-License-Identifier: AGPL-3.0-or-later
"""Read a {file name: text} JSON and write one Silero v5_ru WAV per entry.

Standalone on purpose (no dubadabidu import): it runs on the GPU pod inside the
judge's vLLM environment, because models.silero.ai is not reachable from every
network (the Mac could not reach it on 2026-12-09). Numbers in the texts are
already spelled out by research.stress_judge --export-control-texts.

  python silero_batch.py texts.json out_dir/
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

MODEL = "v5_ru"
SPEAKER = "aidar"
SR = 48000


def main(texts_json: str, out_dir: str) -> int:
    import soundfile as sf
    from silero import silero_tts

    texts: dict[str, str] = json.loads(Path(texts_json).read_text(encoding="utf-8"))
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    model, _ = silero_tts(language="ru", speaker=MODEL)
    failed = 0
    for name, text in texts.items():
        try:
            audio = model.apply_tts(text=text, speaker=SPEAKER, sample_rate=SR)
            sf.write(str(out / name), audio.numpy(), SR)
        except Exception as e:     # one bad text must not cost the whole control
            failed += 1
            print(f"silero failed on {name}: {e}", file=sys.stderr)
    print(f"silero: {len(texts) - failed}/{len(texts)} clips -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
