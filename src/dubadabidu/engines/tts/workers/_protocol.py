# SPDX-License-Identifier: AGPL-3.0-or-later
"""The worker side of engines/tts/worker.py: one JSON request per stdin line,
one JSON reply per line on the ORIGINAL stdout.

Runs inside an engine's own venv, so it imports nothing from dubadabidu (the
package is not installed there) — workers are started as plain scripts and
find this file next to them.

stdout is the protocol channel and engine libraries print freely (F5's
progress, SGLang's logs), so the real stdout fd is moved aside before any
engine import and fd 1 is pointed at stderr: a stray print lands in the pod
log instead of corrupting a reply."""
from __future__ import annotations

import json
import os
import sys
import traceback
from collections.abc import Callable
from typing import TypedDict


class _Required(TypedDict):
    text: str
    lang: str
    out: str
    ref_wav: str
    ref_text: str


class Request(_Required, total=False):
    nfe_step: int        # ESpeech: flow-matching steps (default 32)
    seed: int            # fixes the sampling noise, for A/B listening


class Reply(TypedDict, total=False):
    ok: bool
    sr: int
    error: str


def serve(load: Callable[[], Callable[[Request], int]]) -> None:
    """Load the engine once, then answer requests until stdin closes.
    `load` returns synth(request) -> sample rate of the wav it wrote."""
    reply_fd = os.dup(1)
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    replies = os.fdopen(reply_fd, "w", buffering=1, encoding="utf-8")

    def send(r: Reply) -> None:
        replies.write(json.dumps(r) + "\n")
        replies.flush()

    try:
        synth = load()
    except Exception as e:                       # noqa: BLE001 — reported to the client
        traceback.print_exc()
        for _ in sys.stdin:                      # fail every request, loudly
            send({"ok": False, "error": f"engine failed to load: {type(e).__name__}: {e}"})
        return
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            send({"ok": True, "sr": int(synth(json.loads(line)))})
        except Exception as e:                   # noqa: BLE001 — per-request
            traceback.print_exc()
            send({"ok": False, "error": f"{type(e).__name__}: {e}"[:500]})
