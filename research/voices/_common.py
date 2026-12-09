# SPDX-License-Identifier: AGPL-3.0-or-later
"""Shared by the pod-side voice generators. Standard library only: each
generator runs in its own venv (their dependencies conflict), and this file is
copied next to them, so it must import nothing from the project."""
from __future__ import annotations

import json
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import TypedDict


class Line(TypedDict):
    seg: str
    text: str


class Job(TypedDict):
    lang: str
    ref_wav: str
    ref_text: str
    lines: list[Line]


class Outcome(TypedDict):
    seg: str
    ok: bool
    seconds: float
    error: str


def load_job(path: str) -> Job:
    """ref_wav is relative to the job file, so a generator may run from any
    directory (ZONOS3 runs inside its own checkout)."""
    job: Job = json.loads(Path(path).read_text(encoding="utf-8"))
    job["ref_wav"] = str((Path(path).resolve().parent / job["ref_wav"]).resolve())
    return job


def run_lines(job: Job, out_dir: str, synth: Callable[[str, Path], None]) -> int:
    """Synthesize every line to out_dir/<seg>.wav; one failure never stops the
    rest. Writes out_dir/status.json and returns the number of clips made."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    results: list[Outcome] = []
    for line in job["lines"]:
        t0 = time.time()
        try:
            synth(line["text"], out / f"{line['seg']}.wav")
            results.append({"seg": line["seg"], "ok": True,
                            "seconds": round(time.time() - t0, 2), "error": ""})
        except Exception as e:                       # noqa: BLE001 — logged, per line
            traceback.print_exc()
            results.append({"seg": line["seg"], "ok": False,
                            "seconds": round(time.time() - t0, 2),
                            "error": f"{type(e).__name__}: {e}"[:300]})
        print(f"{line['seg']}: {'ok' if results[-1]['ok'] else 'FAILED'} "
              f"{results[-1]['seconds']}s", flush=True)
    (out / "status.json").write_text(json.dumps(results, ensure_ascii=False, indent=1),
                                     encoding="utf-8")
    made = sum(r["ok"] for r in results)
    print(f"made {made}/{len(results)} -> {out}", flush=True)
    return made


def cli(main: Callable[[Job, str], int]) -> None:
    if len(sys.argv) != 3:
        raise SystemExit(f"usage: {sys.argv[0]} JOB.json OUT_DIR")
    raise SystemExit(0 if main(load_job(sys.argv[1]), sys.argv[2]) else 1)
