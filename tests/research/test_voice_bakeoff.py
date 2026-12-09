# SPDX-License-Identifier: AGPL-3.0-or-later
"""The open-voice bake-off: job export, the pod script, per-line tolerance and
the blind pages built from pulled clips. No GPU, no network."""
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from research import voice_bakeoff as vb
from research.voice_bakeoff_pod import pod_script
from research.voices._common import load_job, run_lines


def _work(tmp: Path, n: int = 3) -> Path:
    wd = tmp / "work"
    utts = [{"id": f"u000{i}", "text_uk": f"Речення {i}.",
             "tr": {"ru": {"fitted": f"f{i}.wav", "text": f"Предложение {i}."}}} for i in range(1, n + 1)]
    utts.append({"id": "u0099", "text_uk": "без перекладу", "tr": {}})   # never shipped
    wd.mkdir()
    (wd / "manifest.json").write_text(json.dumps({"utterances": utts}, ensure_ascii=False),
                                      encoding="utf-8")
    return wd


def test_strip_acutes_keeps_letters() -> None:
    assert vb.strip_acutes("Насту́пна ста́дія й ї") == "Наступна стадія й ї"


def test_lines_follow_the_shipped_ru_track(tmp_path: Path) -> None:
    wd = _work(tmp_path)
    assert [x["seg"] for x in vb.lines(wd, "ru")] == ["u0001", "u0002", "u0003"]
    assert vb.lines(wd, "uk")[0]["text"] == "Речення 1."


def test_export_writes_one_job_per_arm(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    wd = _work(tmp_path)
    ref = tmp_path / "ref.wav"
    sf.write(ref, np.zeros(1600), 16000)
    monkeypatch.setattr(vb, "REF_WAV", ref)
    paths = vb.export(wd, tmp_path / "cache")
    assert {p.stem for p in paths} == set(vb.ARMS)
    job = load_job(str(tmp_path / "cache" / "zonos_uk.json"))
    assert job["lang"] == "uk" and Path(job["ref_wav"]).is_file()
    assert "́" not in job["ref_text"]


def test_one_failing_line_does_not_stop_the_rest(tmp_path: Path) -> None:
    job = {"lang": "ru", "ref_wav": "", "ref_text": "",
           "lines": [{"seg": "a", "text": "ok"}, {"seg": "b", "text": "boom"}]}

    def synth(text: str, path: Path) -> None:
        if text == "boom":
            raise RuntimeError("bad")
        path.write_bytes(b"x")

    assert run_lines(job, str(tmp_path), synth) == 1
    status = json.loads((tmp_path / "status.json").read_text())
    assert [s["ok"] for s in status] == [True, False] and "bad" in status[1]["error"]


def test_pod_script_parses_and_gates_mova(tmp_path: Path) -> None:
    for with_mova in (True, False):
        s = pod_script(with_mova)
        f = tmp_path / "pod.sh"
        f.write_text(s)
        assert subprocess.run(["bash", "-n", str(f)]).returncode == 0
        assert ("=== arm mova" in s) is with_mova
        assert s.index("arm espeech") < s.index("arm zonos")       # heaviest last
        assert "HF_TOKEN" not in s


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg")
def test_ingest_builds_blind_pages(tmp_path: Path) -> None:
    wd = _work(tmp_path)
    cache = tmp_path / "cache"
    tone = np.sin(np.linspace(0, 2000, 16000 * 6)) * 0.1          # 6 s, above MIN_SECONDS
    prod = wd / "bakeoff" / "seg" / vb.PRODUCTION_RU / "ru"
    prod.mkdir(parents=True)
    for i in (1, 2, 3):
        sf.write(prod / f"u000{i}_t0.wav", tone, 16000)
        for arm in ("espeech_ru", "zonos_uk", "mova_uk"):
            (cache / "out" / arm).mkdir(parents=True, exist_ok=True)
            sf.write(cache / "out" / arm / f"u000{i}.wav", tone, 16000)
    pages = vb.ingest(wd, cache, edge=False)
    assert sorted(p.name for p in pages) == ["compare_ru_voices.html", "compare_uk_voices.html"]
    html = pages[0].read_text()
    assert "espeech" not in html and "zonos3" not in html            # blind


def test_a_refused_gated_download_is_not_weights(tmp_path: Path) -> None:
    from research.voice_bakeoff_pod import has_weights
    snap = tmp_path / "models--x--y" / "snapshots" / "abc"
    snap.mkdir(parents=True)
    (snap / "README.md").write_text("gated")
    assert not has_weights(tmp_path / "models--x--y")
    (snap / "model.safetensors").write_bytes(b"0")
    assert has_weights(tmp_path / "models--x--y")
