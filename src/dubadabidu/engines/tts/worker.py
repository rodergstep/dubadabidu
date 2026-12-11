# SPDX-License-Identifier: AGPL-3.0-or-later
"""Engines that live in their OWN environment, driven over a pipe.

ESpeech (ru) and ZONOS3 (uk) won the 2026-12-09 blind test (FINDINGS §2.1u),
and neither fits the main venv: qwen-tts pins transformers==4.57.3, F5-TTS
brings its own stack, and ZONOS3 is a uv-locked workspace with SGLang. So each
is installed into its own environment on the GPU instance (remote.engine_setup) and
runs as one persistent worker process: the model loads once, every take after
that is one JSON line each way (workers/_protocol.py).

The worker writes the engine's native rate; this side resamples to
tts.sample_rate, as the edge adapter does, so nothing downstream can tell the
engines apart by rate.
"""
from __future__ import annotations

import atexit
import json
import logging
import re
import subprocess
import threading
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from dubadabidu.core.config.schema import Tts

log = logging.getLogger("dubadabidu.tts")

WORKERS = Path(__file__).resolve().parent / "workers"


@dataclass(frozen=True)
class WorkerSpec:
    python: str          # the engine environment's interpreter (on the pod)
    script: str          # workers/<script>
    prelude: str = ""    # shell run before exec, e.g. the engine's env.sh (pod only)
    needs_ref_text: bool = False
    max_ref_s: float | None = None
    model: str = ""      # salts the synthesis cache key


SPECS: dict[str, WorkerSpec] = {
    "espeech": WorkerSpec(python="/root/venvs/espeech/bin/python", script="espeech.py",
                          needs_ref_text=True, max_ref_s=12.0,
                          model="ESpeech/ESpeech-TTS-1_RL-V2"),
    "zonos3": WorkerSpec(python="/root/zonos3/.venv/bin/python", script="zonos3.py",
                         prelude="cd /root/zonos3 && . servers/sgl/scripts/env.sh && ",
                         model="Zyphra/ZONOS3-Mini"),
}


def python_for(engine: str, t: Tts | None = None) -> str:
    """tts.engine_python wins over the pod path, so an engine can run off-pod."""
    return ((t.engine_python if t is not None else None) or {}).get(engine) \
        or SPECS[engine].python


def available(engine: str, t: Tts | None = None) -> bool:
    """Is the engine's environment here? A path check only — nothing starts."""
    if engine not in SPECS:
        return False
    try:
        return Path(python_for(engine, t)).exists()
    except PermissionError:   # /root is 0700 to a non-root user: not ours to run
        return False


# ── ESpeech's stress notation ─────────────────────────────────────────────
ACUTE = "́"
_ACUTE_AFTER = re.compile(r"(.)" + ACUTE)


def acute_to_plus(text: str) -> str:
    """core.text_norm marks stress with a combining acute AFTER the vowel;
    ESpeech was trained on a "+" BEFORE it (прив+ет)."""
    return _ACUTE_AFTER.sub(r"+\1", unicodedata.normalize("NFD", text))


def strip_acutes(text: str) -> str:
    return unicodedata.normalize("NFC", unicodedata.normalize("NFD", text).replace(ACUTE, ""))


def prepare_text(engine: str, text: str, lang: str,
                 unmark: frozenset[str] = frozenset()) -> str:
    """ESpeech gets RUAccent's marks ALWAYS, not behind tts.ru_stress: it was
    trained on them, and they are what won the blind test. Any marks already
    present (tts.ru_stress on) are replaced, never doubled. Words in `unmark`
    (tts.stress_unmark, set by a WER re-roll) go without theirs."""
    if engine == "espeech" and lang == "ru":
        from dubadabidu.core.text_norm import accent_ru, unmark_stress
        marked = unmark_stress(accent_ru(strip_acutes(text)), unmark)
        return unicodedata.normalize("NFC", acute_to_plus(marked))
    return text


# ── the worker process ────────────────────────────────────────────────────
class _Worker:
    def __init__(self, engine: str, spec: WorkerSpec, python: str):
        self.engine, self.spec, self.python = engine, spec, python
        self.lock = threading.Lock()      # one request in flight per worker
        self.proc: subprocess.Popen[str] | None = None

    def _spawn(self) -> subprocess.Popen[str]:
        prelude = self.spec.prelude if self.python == self.spec.python else ""
        cmd = ["bash", "-c", f'{prelude}exec "$0" "$1"',
               self.python, str(WORKERS / self.spec.script)]
        log.info("starting %s worker (%s)", self.engine, self.python)
        # stderr is inherited: the engine's logs and tracebacks land in the run log
        return subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                text=True, bufsize=1, encoding="utf-8")

    def call(self, req: dict[str, str]) -> int:
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                if self.proc is not None:
                    log.warning("%s worker gone (rc=%s); restarting",
                                self.engine, self.proc.returncode)
                self.proc = self._spawn()
            assert self.proc.stdin and self.proc.stdout
            try:
                self.proc.stdin.write(json.dumps(req, ensure_ascii=False) + "\n")
                self.proc.stdin.flush()
                line = self.proc.stdout.readline()
            except (BrokenPipeError, OSError) as e:
                raise RuntimeError(f"{self.engine} worker pipe broke: {e}") from e
            if not line:
                # reap it, so the next call sees it dead and starts a fresh one
                # instead of writing into a pipe that is still closing
                try:
                    self.proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    self.proc.kill()
                    self.proc.wait()
                raise RuntimeError(f"{self.engine} worker exited (rc={self.proc.poll()}) "
                                   f"mid-request — its traceback is in the log above")
            reply = json.loads(line)
            if not reply.get("ok"):
                raise RuntimeError(f"{self.engine}: {reply.get('error', 'unknown error')}")
            return int(reply["sr"])

    def stop(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            try:
                assert self.proc.stdin
                self.proc.stdin.close()        # EOF ends the worker's loop
                self.proc.wait(timeout=30)
            except Exception:                  # noqa: BLE001 — shutting down anyway
                self.proc.kill()
        self.proc = None


_workers: dict[str, _Worker] = {}
_workers_lock = threading.Lock()


def _worker(engine: str, python: str) -> _Worker:
    with _workers_lock:
        if engine not in _workers or _workers[engine].python != python:
            if engine in _workers:
                _workers[engine].stop()
            _workers[engine] = _Worker(engine, SPECS[engine], python)
        return _workers[engine]


def release() -> None:
    """Stop every worker, freeing its VRAM (the bake-off switches engines)."""
    with _workers_lock:
        for w in _workers.values():
            w.stop()
        _workers.clear()


atexit.register(release)


def _check_reference(engine: str, spec: WorkerSpec, t: Tts) -> None:
    if not available(engine, t):
        # FileNotFoundError: synthesize() re-raises it without retrying, and
        # s5 reads it as "this engine is not installed here"
        raise FileNotFoundError(
            f"{engine} is not installed here ({python_for(engine, t)} missing) — it "
            f"runs on a pod, installed by remote.engine_setup.{engine} in "
            f"config.gpu.yaml, or point tts.engine_python.{engine} at a local install")
    ref_wav, ref_text = t.reference(engine)
    if spec.needs_ref_text and not ref_text.strip():
        raise RuntimeError(f"{engine} clones from the reference AND its transcript: set "
                           f"tts.engine_reference.{engine}.text (or tts.reference_text) "
                           f"to exactly what {ref_wav} says")
    if spec.max_ref_s:
        import soundfile as sf
        info = sf.info(ref_wav)
        dur = info.frames / info.samplerate
        if dur > spec.max_ref_s + 0.05:
            raise RuntimeError(f"{engine} breaks on references over {spec.max_ref_s:.0f} s; "
                               f"{ref_wav} is {dur:.1f} s")


def synth(engine: str, text: str, lang: str, out: Path, t: Tts) -> None:
    """The engine adapter synthesize() calls, same signature as qwen/edge."""
    spec = SPECS[engine]
    _check_reference(engine, spec, t)
    native = out.with_name(out.stem + f".{engine}.wav")
    ref_wav, ref_text = t.reference(engine)
    sr = _worker(engine, python_for(engine, t)).call({
        "text": prepare_text(engine, text, lang, frozenset(t.stress_unmark)), "lang": lang, "out": str(native.resolve()),
        "ref_wav": str(Path(ref_wav).resolve()),
        "ref_text": strip_acutes(ref_text)})
    log.debug("%s wrote %s at %d Hz", engine, native.name, sr)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(native),
                    "-ar", str(t.sample_rate), "-ac", "1", str(out)], check=True)
    native.unlink(missing_ok=True)
