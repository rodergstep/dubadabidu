# SPDX-License-Identifier: AGPL-3.0-or-later
"""`dubadabidu serve`: the ElevenLabs-shaped local API, against a fake
`dub` process (the dub itself has its own tests)."""
from __future__ import annotations

import json
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path

import pytest

from dubadabidu.cli import server as S
from tests.core.test_job import GOOD

KEY = "test-key"

FAKE_DUB = r'''
import json, sys, time
from pathlib import Path
if sys.argv[1] == "voices":
    req = json.loads(Path(sys.argv[3]).read_text())
    if req["name"] == "Bad":
        print(json.dumps({"rejected": ["does not read the statement"]}))
        sys.exit(2)
    if req["name"] == "Guest":
        print(json.dumps({"rejected": ["clip 2 does not sound like the main clip"]}))
        sys.exit(2)
    d = Path("voices") / "0123456789abcdef"
    d.mkdir(parents=True)
    rec = {"voice_id": "0123456789abcdef", "name": req["name"],
           "category": "owner" if sys.argv[2] == "add-owner" else "cloned",
           "created_at": "1"}
    (d / "voice.json").write_text(json.dumps(rec))
    print(json.dumps(rec))
    sys.exit(0)
job_path, events = sys.argv[2], sys.argv[4]
job = json.loads(Path(job_path).read_text())
def ev(**e):
    with open(events, "a") as f:
        f.write(json.dumps(e) + "\n")
ev(event="job_start")
ev(event="stage_start", stage="s4_synthesize")
if job["source"]["media"].endswith("slow.m4a"):
    time.sleep(30)
if job["source"]["media"].endswith("fail.m4a"):
    ev(event="job_failed", stage="s4_synthesize", error="engine exploded")
    sys.exit(1)
out = Path(job["options"]["output_dir"]); out.mkdir(parents=True, exist_ok=True)
for lang in job["targets"]:
    (out / f"dub_{lang}.m4a").write_bytes(b"AUDIO-" + lang.encode())
    (out / f"subs_{lang}.srt").write_text("1\n00:00:00,000 --> 00:00:01,000\nHi\n")
(out / "result.json").write_text(json.dumps({"version": 1, "needs_review": 0}))
ev(event="job_done", result=str(out / "result.json"), needs_review=0)
'''


@pytest.fixture
def api(tmp_path: Path, monkeypatch):
    monkeypatch.chdir(tmp_path)          # the server runs in the project root
    fake = tmp_path / "fake_dub.py"
    fake.write_text(FAKE_DUB, encoding="utf-8")
    monkeypatch.setattr(S, "_probe", lambda media: {"content_type": "audio",
                                                    "duration": 10.0})
    store = S.Store(tmp_path / "work" / ".api" / "dubbing")
    runner = S.Runner(store, [sys.executable, str(fake)])
    a = S.Api(store, runner, KEY, origins=["tauri://localhost"])
    httpd = ThreadingHTTPServer(("127.0.0.1", 0), S.make_handler(a))
    runner.start()
    t = threading.Thread(target=httpd.serve_forever, daemon=True)
    t.start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}", tmp_path
    runner.stop()
    httpd.shutdown()
    httpd.server_close()


def call(base: str, method: str, path: str, body: object = None,
         headers: dict[str, str] | None = None) -> tuple[int, bytes, dict]:
    data = json.dumps(body).encode() if body is not None else None
    h = {"xi-api-key": KEY, "Content-Type": "application/json", **(headers or {})}
    req = urllib.request.Request(base + path, data=data, method=method, headers=h)
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, r.read(), dict(r.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read(), dict(e.headers)


def job(tmp: Path, name: str = "lesson.m4a") -> dict:
    media = tmp / name
    media.write_bytes(b"x")
    data = json.loads(json.dumps(GOOD))
    data["source"]["media"] = str(media)
    data.pop("job_id")
    return data


def wait(base: str, dub_id: str, until: str = "dubbing") -> dict:
    for _ in range(200):
        _, body, _ = call(base, "GET", f"/v1/dubbing/{dub_id}")
        st = json.loads(body)
        if st["status"] != until:
            return st
        time.sleep(0.05)
    raise AssertionError(f"still {until}: {st}")


def test_a_dub_round_trip(api) -> None:
    base, tmp = api
    code, body, _ = call(base, "POST", "/v1/dubbing", job(tmp))
    assert code == 200, body
    created = json.loads(body)
    assert created["expected_duration_sec"] == 20.0      # 10 s x 2 languages
    st = wait(base, created["dubbing_id"])
    assert st["status"] == "dubbed", st
    assert st["target_languages"] == ["en", "ru"]
    assert st["source_language"] == "uk"
    assert st["media_metadata"] == {"content_type": "audio", "duration": 10.0}

    dub = created["dubbing_id"]
    code, audio, headers = call(base, "GET", f"/v1/dubbing/{dub}/audio/en")
    assert (code, audio, headers["Content-Type"]) == (200, b"AUDIO-en", "audio/mp4")
    code, srt, _ = call(base, "GET", f"/v1/dubbing/{dub}/transcript/ru?format_type=srt")
    assert code == 200 and b"Hi" in srt
    code, res, _ = call(base, "GET", f"/v1/dubbing/{dub}/result")
    assert json.loads(res)["needs_review"] == 0
    _, listing, _ = call(base, "GET", "/v1/dubbing")
    assert [d["dubbing_id"] for d in json.loads(listing)["dubs"]] == [dub]


def test_the_job_id_defaults_to_the_dub_id(api) -> None:
    base, tmp = api
    _, body, _ = call(base, "POST", "/v1/dubbing", job(tmp))
    dub = json.loads(body)["dubbing_id"]
    wait(base, dub)
    saved = json.loads((tmp / "work/.api/dubbing" / dub / "job.json").read_text())
    assert saved["job_id"] == dub
    assert saved["options"]["output_dir"].endswith(f"{dub}/out")


def test_a_failed_dub_reports_its_stage_and_error(api) -> None:
    base, tmp = api
    _, body, _ = call(base, "POST", "/v1/dubbing", job(tmp, "fail.m4a"))
    st = wait(base, json.loads(body)["dubbing_id"])
    assert st["status"] == "failed"
    assert st["error"] == "engine exploded" and st["stage"] == "s4_synthesize"


def test_an_invalid_job_is_a_422_with_locations(api) -> None:
    base, tmp = api
    bad = job(tmp)
    bad["targets"]["en"].pop()
    code, body, _ = call(base, "POST", "/v1/dubbing", bad)
    assert code == 422
    assert "missing ['s2']" in json.loads(body)["detail"][0]["msg"]
    rel = job(tmp)
    rel["source"]["media"] = "lesson.m4a"
    code, body, _ = call(base, "POST", "/v1/dubbing", rel)
    assert code == 422 and b"absolute" in body


def test_delete_cancels_a_running_dub(api) -> None:
    base, tmp = api
    _, body, _ = call(base, "POST", "/v1/dubbing", job(tmp, "slow.m4a"))
    dub = json.loads(body)["dubbing_id"]
    for _ in range(100):                                 # until it is running
        st = json.loads(call(base, "GET", f"/v1/dubbing/{dub}")[1])
        if st.get("stage") == "s4_synthesize":
            break
        time.sleep(0.05)
    assert st["queue_position"] == 0
    assert call(base, "DELETE", f"/v1/dubbing/{dub}")[0] == 200
    assert call(base, "GET", f"/v1/dubbing/{dub}")[0] == 404
    # the next dub is not stuck behind the cancelled one
    _, body, _ = call(base, "POST", "/v1/dubbing", job(tmp))
    assert wait(base, json.loads(body)["dubbing_id"])["status"] == "dubbed"


def test_requests_need_the_key(api) -> None:
    base, _ = api
    assert call(base, "GET", "/v1/dubbing", headers={"xi-api-key": "nope"})[0] == 401


def test_browser_origins_are_refused_unless_allowed(api) -> None:
    base, _ = api
    assert call(base, "GET", "/v1/dubbing",
                headers={"Origin": "https://evil.example"})[0] == 403
    code, _, headers = call(base, "GET", "/v1/dubbing",
                            headers={"Origin": "tauri://localhost"})
    assert code == 200
    assert headers["Access-Control-Allow-Origin"] == "tauri://localhost"


def test_a_foreign_host_header_is_refused(api) -> None:
    base, _ = api
    assert call(base, "GET", "/v1/dubbing",
                headers={"Host": "attacker.example:8765"})[0] == 403


def test_unknown_ids_and_routes_are_404(api) -> None:
    base, _ = api
    assert call(base, "GET", "/v1/dubbing/../../etc")[0] == 404
    assert call(base, "GET", "/v1/dubbing/nope")[0] == 404
    assert call(base, "GET", "/v2/anything")[0] == 404


def test_a_restarted_server_requeues_unfinished_dubs(tmp_path: Path) -> None:
    store = S.Store(tmp_path / "dubbing")
    d = store.dir("abc")
    d.mkdir(parents=True)
    store.put_status("abc", dubbing_id="abc", status="dubbing", created_at="1")
    runner = S.Runner(store, [sys.executable, "-c", "import sys; sys.exit(3)"])
    runner.start()
    for _ in range(100):
        if store.status("abc")["status"] != "dubbing":
            break
        time.sleep(0.05)
    runner.stop()
    st = store.status("abc")
    assert st["status"] == "failed" and "code 3" in st["error"]


def test_the_api_key_is_generated_once_and_private(tmp_path: Path) -> None:
    k1 = S.api_key(tmp_path, {})
    assert S.api_key(tmp_path, {}) == k1
    assert (tmp_path / ".api_key").stat().st_mode & 0o077 == 0
    assert S.api_key(tmp_path, {S.KEY_ENV: "from-env"}) == "from-env"


def _voice_req(tmp: Path, name: str = "Olena") -> dict:
    for f in ("s.wav", "c.wav"):
        (tmp / f).write_bytes(b"x")
    return {"name": name, "language": "uk", "sample": str(tmp / "s.wav"),
            "sample_text": "текст", "consent": str(tmp / "c.wav")}


def test_voices_add_list_use_and_delete(api) -> None:
    base, tmp = api
    code, body, _ = call(base, "GET", "/v1/voices/statement?name=Olena&language=uk")
    assert code == 200 and "Olena" in json.loads(body)["text"]
    code, body, _ = call(base, "POST", "/v1/voices/add", _voice_req(tmp))
    assert code == 200, body
    vid = json.loads(body)["voice_id"]
    assert [v["voice_id"] for v in json.loads(call(base, "GET", "/v1/voices")[1])
            ["voices"]] == [vid]
    assert call(base, "GET", f"/v1/voices/{vid}")[0] == 200

    j = job(tmp)
    j["voice"] = {"voice_id": vid}
    assert call(base, "POST", "/v1/dubbing", j)[0] == 200
    assert call(base, "DELETE", f"/v1/voices/{vid}")[0] == 200
    assert call(base, "GET", f"/v1/voices/{vid}")[0] == 404
    code, body, _ = call(base, "POST", "/v1/dubbing", j)
    assert code == 422 and b"not in the library" in body


def test_a_refused_consent_is_a_422_with_reasons(api) -> None:
    base, tmp = api
    code, body, _ = call(base, "POST", "/v1/voices/add", _voice_req(tmp, "Bad"))
    assert code == 422
    assert json.loads(body)["detail"] == {"status": "consent_rejected",
                                          "reasons": ["does not read the statement"]}


def _owner_req(tmp: Path, name: str = "Roman") -> dict:
    clips = []
    for i in range(2):
        (tmp / f"o{i}.wav").write_bytes(b"x")
        clips.append({"file": str(tmp / f"o{i}.wav"), "text": f"речення {i}"})
    return {"name": name, "language": "uk", "clips": clips}


def test_an_owner_voice_needs_no_consent_recording(api) -> None:
    base, tmp = api
    code, body, _ = call(base, "POST", "/v1/voices/owner", _owner_req(tmp))
    assert code == 200, body
    assert json.loads(body)["category"] == "owner"


def test_an_owner_voice_refusal_and_bad_requests(api) -> None:
    base, tmp = api
    code, body, _ = call(base, "POST", "/v1/voices/owner", _owner_req(tmp, "Guest"))
    assert code == 422
    assert json.loads(body)["detail"]["status"] == "voice_rejected"
    rel = _owner_req(tmp)
    rel["clips"][1]["file"] = "o1.wav"
    code, body, _ = call(base, "POST", "/v1/voices/owner", rel)
    assert code == 422 and json.loads(body)["detail"]["status"] == "bad_path"
    code, _, _ = call(base, "POST", "/v1/voices/owner",
                      {"name": "R", "language": "uk", "clips": []})
    assert code == 422


# ---- contract 1.1: capabilities, idempotency, error codes, progress ----

def test_capabilities_answer_the_contract(api) -> None:
    from dubadabidu.core import dub_api as A
    base, _ = api
    code, body, _ = call(base, "GET", "/v1/capabilities")
    assert code == 200
    caps = A.Capabilities.model_validate(json.loads(body))
    assert caps.job_versions == [1] and "idempotency_key" in caps.features


def test_an_idempotency_key_replays_the_same_dub(api) -> None:
    base, tmp = api
    data = job(tmp)
    h = {"Idempotency-Key": "dub_abc"}
    code, body, _ = call(base, "POST", "/v1/dubbing", data, h)
    first = json.loads(body)
    assert code == 200 and first["replayed"] is False
    # same job, keys in another order: still the same request
    again = json.loads(json.dumps(data, sort_keys=True))
    code, body, _ = call(base, "POST", "/v1/dubbing", again, h)
    second = json.loads(body)
    assert code == 200 and second["replayed"] is True
    assert second["dubbing_id"] == first["dubbing_id"]
    _, listing, _ = call(base, "GET", "/v1/dubbing")
    assert len(json.loads(listing)["dubs"]) == 1
    st = wait(base, first["dubbing_id"])
    assert st["idempotency_key"] == "dub_abc" and len(st["job_sha256"]) == 64


def test_an_idempotency_key_reused_for_another_job_is_a_conflict(api) -> None:
    base, tmp = api
    h = {"Idempotency-Key": "dub_abc"}
    assert call(base, "POST", "/v1/dubbing", job(tmp), h)[0] == 200
    other = job(tmp)
    other["targets"]["en"][0]["text"] = "Hello"
    code, body, _ = call(base, "POST", "/v1/dubbing", other, h)
    assert code == 409
    assert json.loads(body)["detail"]["status"] == "idempotency_conflict"


def test_a_deleted_dub_frees_its_key(api) -> None:
    base, tmp = api
    h = {"Idempotency-Key": "k1"}
    first = json.loads(call(base, "POST", "/v1/dubbing", job(tmp), h)[1])["dubbing_id"]
    wait(base, first)
    assert call(base, "DELETE", f"/v1/dubbing/{first}")[0] == 200
    code, body, _ = call(base, "POST", "/v1/dubbing", job(tmp), h)
    assert code == 200 and json.loads(body)["dubbing_id"] != first


@pytest.mark.parametrize(("path", "code", "status"), [
    ("/v1/dubbing/nope", 404, "not_found"),
    ("/v1/nothing", 404, "not_found"),
    ("/v1/voices/nope", 404, "not_found"),
])
def test_errors_carry_a_stable_code(api, path: str, code: int, status: str) -> None:
    base, _ = api
    got, body, _ = call(base, "GET", path)
    assert got == code
    assert json.loads(body)["detail"]["status"] == status


def test_a_missing_key_is_unauthorized(api) -> None:
    base, _ = api
    req = urllib.request.Request(base + "/v1/dubbing", method="GET")
    with pytest.raises(urllib.error.HTTPError) as e:
        urllib.request.urlopen(req, timeout=5)
    assert e.value.code == 401
    assert json.loads(e.value.read())["detail"]["status"] == "unauthorized"


def test_a_missing_media_file_is_media_not_found(api) -> None:
    base, tmp = api
    data = job(tmp)
    data["source"]["media"] = str(tmp / "gone.m4a")
    code, body, _ = call(base, "POST", "/v1/dubbing", data)
    assert code == 422
    assert json.loads(body)["detail"]["status"] == "media_not_found"


def test_a_file_not_produced_yet_is_not_ready(api) -> None:
    base, tmp = api
    dub = json.loads(call(base, "POST", "/v1/dubbing", job(tmp, "slow.m4a"))[1])["dubbing_id"]
    code, body, _ = call(base, "GET", f"/v1/dubbing/{dub}/audio/en")
    assert code == 404 and json.loads(body)["detail"]["status"] == "not_ready"
    call(base, "DELETE", f"/v1/dubbing/{dub}")


def test_progress_counts_stages_from_the_events(tmp_path: Path) -> None:
    from tests.paths import REPO
    p = REPO / "contract/fixtures/events/run.jsonl"
    # 5 stages, s1 done, then one remote step covering s4 and s5
    assert S._progress(p) == {"stage": "s4_synthesize+s5_fit", "stages_done": 3,
                              "stages_total": 5}
    assert S._progress(tmp_path / "none.jsonl") is None


def test_status_answers_validate_against_the_contract(api) -> None:
    from dubadabidu.core import dub_api as A
    base, tmp = api
    dub = json.loads(call(base, "POST", "/v1/dubbing", job(tmp))[1])["dubbing_id"]
    st = wait(base, dub)
    A.Status.model_validate(st)
    assert st["progress"]["stage"] == "s4_synthesize"


def test_cancel_stops_the_whole_process_group(api) -> None:
    base, tmp = api
    dub = json.loads(call(base, "POST", "/v1/dubbing", job(tmp, "slow.m4a"))[1])["dubbing_id"]
    for _ in range(100):
        if json.loads(call(base, "GET", f"/v1/dubbing/{dub}")[1]).get("stage") == "s4_synthesize":
            break
        time.sleep(0.05)
    t0 = time.monotonic()
    assert call(base, "DELETE", f"/v1/dubbing/{dub}")[0] == 200
    assert time.monotonic() - t0 < 2          # does not wait for the grace period
    assert call(base, "GET", f"/v1/dubbing/{dub}")[0] == 404
