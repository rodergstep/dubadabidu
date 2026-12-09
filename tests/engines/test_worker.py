# SPDX-License-Identifier: AGPL-3.0-or-later
"""The out-of-process engines (ESpeech ru, ZONOS3 uk; FINDINGS §2.1u), driven
here by a stand-in worker that uses the real protocol file. No GPU, no model."""
from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
import yaml

from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import EngineReference
from dubadabidu.engines import tts as T
from dubadabidu.engines.tts import worker as W
from tests.cfgs import toy_tts
from tests.paths import config

# The worker resamples each take with ffmpeg; CI has none (Q13: the audio
# stack runs on the dev Mac).
needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")

FAKE = '''
import sys
import numpy as np, soundfile as sf
print("library noise on stdout")            # must not corrupt the protocol
from _protocol import serve

def load():
    def synth(r):
        if r["text"] == "boom":
            raise ValueError("bad text")
        if r["text"] == "die":
            sys.exit(3)
        with open(r["out"] + ".ref", "w", encoding="utf-8") as f:
            f.write(r["ref_wav"] + "|" + r["ref_text"])
        sf.write(r["out"], np.zeros(4410), 44100)
        print("more noise")
        return 44100
    return synth

serve(load)
'''


@pytest.fixture
def fake_engine(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    wdir = tmp_path / "workers"
    wdir.mkdir()
    shutil.copy(W.WORKERS / "_protocol.py", wdir)
    (wdir / "fake.py").write_text(FAKE, encoding="utf-8")
    monkeypatch.setattr(W, "WORKERS", wdir)
    monkeypatch.setitem(W.SPECS, "fake", W.WorkerSpec(python=sys.executable, script="fake.py",
                                                      needs_ref_text=True, max_ref_s=12.0))
    ref = tmp_path / "ref.wav"
    sf.write(ref, np.zeros(16000 * 3), 16000)
    yield ref
    W.release()


def _t(ref: Path, **kw: object):
    return toy_tts({"engine": "qwen", "reference_wav": str(ref), "reference_text": "текст",
                    "sample_rate": 24000, **kw})


@needs_ffmpeg
def test_worker_round_trip_resamples_and_survives_noise(fake_engine: Path, tmp_path: Path) -> None:
    out = tmp_path / "take.wav"
    W.synth("fake", "Привет.", "ru", out, _t(fake_engine))
    assert sf.info(out).samplerate == 24000
    assert not list(tmp_path.glob("*.fake.wav"))          # native file cleaned up
    W.synth("fake", "Ещё.", "ru", tmp_path / "t2.wav", _t(fake_engine))   # same process


@needs_ffmpeg
def test_an_engine_error_is_reported_and_the_worker_lives_on(fake_engine: Path,
                                                             tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="bad text"):
        W.synth("fake", "boom", "ru", tmp_path / "x.wav", _t(fake_engine))
    W.synth("fake", "ok", "ru", tmp_path / "y.wav", _t(fake_engine))


@needs_ffmpeg
def test_a_dead_worker_is_restarted_on_the_next_call(fake_engine: Path, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="exited"):
        W.synth("fake", "die", "ru", tmp_path / "x.wav", _t(fake_engine))
    W.synth("fake", "ok", "ru", tmp_path / "y.wav", _t(fake_engine))
    assert (tmp_path / "y.wav").exists()


def test_reference_checks_fail_before_any_gpu_time(fake_engine: Path, tmp_path: Path) -> None:
    with pytest.raises(RuntimeError, match="reference_text"):
        W.synth("fake", "x", "ru", tmp_path / "x.wav", _t(fake_engine, reference_text=""))
    long = tmp_path / "long.wav"
    sf.write(long, np.zeros(16000 * 15), 16000)
    with pytest.raises(RuntimeError, match="12 s"):
        W.synth("fake", "x", "ru", tmp_path / "x.wav", _t(long))


def test_an_engine_not_installed_here_is_a_file_not_found() -> None:
    """synthesize() re-raises FileNotFoundError without retrying, and s5 reads
    it as "run this on a pod" (engine_available)."""
    assert not T.engine_available("espeech") and not T.engine_available("zonos3")
    with pytest.raises(FileNotFoundError, match="engine_setup.espeech"):
        W.synth("espeech", "x", "ru", Path("x.wav"), _t(Path("r.wav")))


def test_synthesize_routes_ru_and_uk_to_the_workers(monkeypatch: pytest.MonkeyPatch,
                                                    tmp_path: Path) -> None:
    seen: list[tuple[str, str]] = []
    monkeypatch.setattr(W, "synth", lambda e, text, lang, out, t: (
        seen.append((e, lang)), out.write_bytes(b"x")))
    t = toy_tts({"engine": "qwen", "engine_by_lang": {}, "reference_wav": "r.wav",
                 "ru_stress": False})
    T.synthesize("Привет.", "ru", tmp_path / "a.wav", t, retries=0)
    T.synthesize("Привіт.", "uk", tmp_path / "b.wav", t, retries=0)
    assert seen == [("espeech", "ru"), ("zonos3", "uk")]


def test_espeech_gets_plus_marks_never_doubled(monkeypatch: pytest.MonkeyPatch) -> None:
    import dubadabidu.core.text_norm as TN
    got: list[str] = []

    def fake_accent(text: str) -> str:
        got.append(text)
        return text.replace("привет", "приве́т")

    monkeypatch.setattr(TN, "accent_ru", fake_accent)
    assert W.prepare_text("espeech", "привет", "ru") == "прив+ет"
    assert W.prepare_text("espeech", "приве́т", "ru") == "прив+ет"   # ru_stress already on
    assert got[-1] == "привет"                                          # stripped before RUAccent
    assert W.prepare_text("zonos3", "привіт", "uk") == "привіт"


def test_acute_to_plus() -> None:
    assert W.acute_to_plus("за́мок") == "з+амок"
    assert W.strip_acutes("за́мо́к") == "замок"


def test_espeech_cache_key_follows_its_reference_transcript() -> None:
    a = toy_tts({"engine": "qwen", "engine_by_lang": {}, "reference_wav": "r.wav",
                 "reference_text": "один"})
    b = toy_tts({"engine": "qwen", "engine_by_lang": {}, "reference_wav": "r.wav",
                 "reference_text": "два"})
    assert M.synth_hash("т", "ru", a) != M.synth_hash("т", "ru", b)       # espeech reads it
    assert M.synth_hash("t", "en", a) == M.synth_hash("t", "en", b)       # qwen x-vector does not


@needs_ffmpeg
def test_an_engine_with_its_own_reference_clones_from_it(fake_engine: Path,
                                                         tmp_path: Path) -> None:
    own = tmp_path / "own.wav"
    sf.write(own, np.zeros(16000 * 2), 16000)
    t = _t(fake_engine, engine_reference={"fake": EngineReference(wav=str(own), text="своє")})
    out = tmp_path / "o.wav"
    W.synth("fake", "привіт", "uk", out, t)
    sent = (tmp_path / "o.fake.wav.ref").read_text(encoding="utf-8")
    assert sent == f"{own.resolve()}|своє"
    assert t.reference("qwen") == (str(fake_engine), "текст")   # everyone else keeps theirs


def test_the_cache_key_follows_an_engines_own_reference() -> None:
    base = {"engine": "qwen", "engine_by_lang": {}, "reference_wav": "r.wav",
            "reference_text": "один"}
    a = toy_tts(base)
    b = toy_tts({**base, "engine_reference": {"espeech": EngineReference(wav="e.wav", text="два")}})
    assert M.synth_hash("т", "ru", a) != M.synth_hash("т", "ru", b)       # espeech moved
    assert M.synth_hash("t", "en", a) == M.synth_hash("t", "en", b)       # qwen did not


def test_pod_install_snippets_parse_and_agree_with_the_adapter() -> None:
    from dubadabidu.infra.remote.bootstrap import ENGINE_PYTHON
    setup = yaml.safe_load(config("config.gpu.yaml").read_text(encoding="utf-8"))
    snippets = setup["remote"]["engine_setup"]
    for engine, spec in W.SPECS.items():
        if engine == "fake":
            continue
        assert subprocess.run(["bash", "-n", "-c", snippets[engine]]).returncode == 0
        assert spec.python in snippets[engine] or spec.python.rsplit("/.venv", 1)[0] in snippets[engine]
        assert ENGINE_PYTHON[engine] == spec.python
        assert (W.WORKERS / spec.script).is_file()


def test_the_shipped_espeech_reference_fits_it() -> None:
    gpu = yaml.safe_load(config("config.gpu.yaml").read_text(encoding="utf-8"))["tts"]
    own = gpu["engine_reference"]["espeech"]
    assert own["text"].strip()
    if not Path(own["wav"]).exists():          # ref/ is a local asset, not in git
        pytest.skip(f"{own['wav']} not on this machine")
    info = sf.info(own["wav"])
    assert info.frames / info.samplerate <= W.SPECS["espeech"].max_ref_s + 0.05


def test_an_unreadable_pod_path_is_not_installed(monkeypatch: pytest.MonkeyPatch) -> None:
    """A non-root user (CI's runner, a Vast/Mac shell) cannot stat inside /root:
    that is "not installed here", not a crash."""
    def denied(self: Path, *a: object, **k: object) -> bool:
        raise PermissionError(13, "Permission denied", str(self))
    monkeypatch.setattr(Path, "exists", denied)
    assert not W.available("espeech")
