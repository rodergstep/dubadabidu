# SPDX-License-Identifier: AGPL-3.0-or-later
"""`dubadabidu serve`: a local HTTP API shaped like ElevenLabs' dubbing API.

A host app (artvision-intl first) talks to this instead of spawning the CLI
itself. The routes and field names follow ElevenLabs where they mean the same
thing, so a client written against one is easy to point at the other:

    GET    /v1/capabilities                  -> versions, languages, features, limits
                                             (core/dub_api.Capabilities); read first
    POST   /v1/dubbing                       body: a dub job (core/job.py), JSON
                                             header Idempotency-Key: optional
                                             -> {"dubbing_id", "expected_duration_sec",
                                                 "replayed"}
    GET    /v1/dubbing                       -> {"dubs": [status, ...]}
    GET    /v1/dubbing/{id}                  -> status (below)
    GET    /v1/dubbing/{id}/audio/{lang}     -> the dubbed track, audio/mp4 (m4a)
    GET    /v1/dubbing/{id}/transcript/{lang}?format_type=srt
    GET    /v1/dubbing/{id}/result           -> result.json (per-segment fit, needs_review)
    GET    /v1/dubbing/{id}/events           -> the JSON-lines progress so far
    DELETE /v1/dubbing/{id}                  cancel (if running) and forget

    GET    /v1/voices                        -> {"voices": [record, ...]}
    GET    /v1/voices/statement?name=&language=  -> {"text": what to read for consent}
    GET    /v1/voices/{voice_id}             -> record
    POST   /v1/voices/add                    body: review/voices.VoiceRequest, JSON
                                             -> record, or 422 with the reasons
    POST   /v1/voices/owner                  body: review/voices.OwnerVoiceRequest:
                                             the owner's own voice, 1-12 clips
                                             -> record, or 422 voice_rejected
    DELETE /v1/voices/{voice_id}             forget the voice and its recordings

    status = {"dubbing_id", "name", "status": "dubbing" | "dubbed" | "failed",
              "source_language", "target_languages", "created_at",
              "media_metadata": {"content_type", "duration"}, "error",
              "stage", "queue_position",
              "progress": {"stage", "stages_done", "stages_total"},
              "idempotency_key", "job_sha256"}

    errors = {"detail": {"status": <code>, "message"}}, code from
             core/dub_api.ErrorCode; 422 validation errors answer
             {"detail": [{"loc", "msg", "type"}]} instead

The answers and result.json are published as JSON Schema in contract/
(core/dub_api.py); hosts ignore fields they do not know.

Idempotency. A host sends `Idempotency-Key: <its own id for this dub>` with
POST /v1/dubbing. Sending the same key with the same job again (the answer
was lost, the host restarted) returns the first dub with "replayed": true
and queues nothing; the same key with a different job is a 409
idempotency_conflict. Keys live as long as their dub (DELETE forgets both).

Differences from ElevenLabs, on purpose:
- The body is the job contract, not a multipart upload: the host owns the
  transcript and translations (ElevenLabs' closest equivalent is its CSV
  "manual" mode), and the media is a path on this machine, never uploaded.
- One dub runs at a time; the rest queue (one GPU). Dubs are kept on disk
  under work/.api/, so a restarted server re-queues unfinished ones.

Each dub runs as its own `dubadabidu dub` process: a crash, an out-of-memory
kill or a cancel cannot take the server down with it.

Security. The server binds 127.0.0.1 by default and every request needs the
key in an `xi-api-key` header (ElevenLabs' header name): $DUBADABIDU_API_KEY,
else a random key generated once into <project>/.api_key (mode 0600). A web
page in the user's browser can reach localhost too, so requests carrying an
Origin header are refused unless that origin was allowed with
--allow-origin, and the Host header must name this machine (DNS rebinding).
"""
from __future__ import annotations

import datetime as dt
import hashlib
import hmac
import json
import logging
import os
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import uuid
from collections.abc import Sequence
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlsplit

from pydantic import ValidationError

from dubadabidu.core import dub_api as A
from dubadabidu.core import job as J
from dubadabidu.review import voices

log = logging.getLogger("dubadabidu.serve")

KEY_ENV = "DUBADABIDU_API_KEY"
KEY_FILE = ".api_key"
MAX_BODY = 32 * 1024 * 1024          # a long lesson's job is a few MB of text
VOICE_ADD_TIMEOUT_S = 900            # first use downloads Whisper and ECAPA
_LOCAL_HOSTS = {"127.0.0.1", "localhost", "[::1]", "::1"}
IDEMPOTENCY_KEY_MAX = 255


def server_version() -> str:
    try:
        from importlib.metadata import version
        return version("dubadabidu")
    except Exception:
        return "unknown"


def job_sha256(data: object) -> str:
    """The job as the host sent it, canonically: same job, same hash,
    whatever the key order or spacing."""
    canon = json.dumps(data, ensure_ascii=False, sort_keys=True,
                       separators=(",", ":"))
    return hashlib.sha256(canon.encode()).hexdigest()


def api_key(project_root: Path, env: dict[str, str]) -> str:
    """The key requests must carry: the env var, else <project>/.api_key,
    created on first use."""
    if env.get(KEY_ENV):
        return env[KEY_ENV]
    p = project_root / KEY_FILE
    if p.exists():
        return p.read_text(encoding="utf-8").strip()
    key = secrets.token_urlsafe(32)
    fd = os.open(p, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(key + "\n")
    return key


def _now() -> str:
    return dt.datetime.now(dt.UTC).isoformat(timespec="seconds")


def _probe(media: str) -> dict:
    """{"content_type", "duration"} of a media file, via ffprobe."""
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration,format_name",
         "-show_entries", "stream=codec_type", "-of", "json", media],
        capture_output=True, text=True, check=True)
    info = json.loads(out.stdout or "{}")
    kinds = {s.get("codec_type") for s in info.get("streams", [])}
    return {"content_type": "video" if "video" in kinds else "audio",
            "duration": float(info.get("format", {}).get("duration") or 0.0)}


class Store:
    """Dubs on disk: work/.api/dubbing/<id>/{job.json,status.json,
    events.jsonl,log.txt,out/}. status.json is the source of truth."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def dir(self, dub_id: str) -> Path:
        return self.root / dub_id

    def exists(self, dub_id: str) -> bool:
        return J.SAFE_ID.match(dub_id) is not None \
            and (self.dir(dub_id) / "status.json").exists()

    def status(self, dub_id: str) -> dict:
        return json.loads((self.dir(dub_id) / "status.json").read_text(encoding="utf-8"))

    def put_status(self, dub_id: str, **fields: object) -> dict:
        with self._lock:
            p = self.dir(dub_id) / "status.json"
            st = json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
            st.update(fields)
            tmp = p.with_suffix(".tmp")
            tmp.write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
            tmp.replace(p)
            return st

    def create(self, job: J.Job, media: dict, idempotency_key: str | None = None,
               sha256: str | None = None) -> str:
        dub_id = uuid.uuid4().hex[:20]
        d = self.dir(dub_id)
        d.mkdir(parents=True)
        # the server decides where outputs go, so it can serve them; the job
        # keeps its own job_id (its work/ cache), else it takes the dub's id
        job = job.model_copy(update={
            "job_id": job.job_id or dub_id,
            "options": job.options.model_copy(update={"output_dir": str(d / "out")})})
        (d / "job.json").write_text(job.model_dump_json(indent=2), encoding="utf-8")
        self.put_status(
            dub_id, dubbing_id=dub_id, name=job.job_id, status="dubbing",
            source_language=job.source.language, target_languages=job.langs,
            created_at=_now(), media_metadata=media, error=None, stage="queued",
            idempotency_key=idempotency_key, job_sha256=sha256)
        return dub_id

    def by_key(self, key: str) -> dict | None:
        return next((s for s in self.all() if s.get("idempotency_key") == key), None)

    def all(self) -> list[dict]:
        out = []
        for d in self.root.iterdir():
            if (d / "status.json").exists():
                out.append(self.status(d.name))
        return sorted(out, key=lambda s: s.get("created_at", ""))

    def delete(self, dub_id: str) -> None:
        shutil.rmtree(self.dir(dub_id), ignore_errors=True)


class Runner:
    """One dub at a time, FIFO, each in its own `dubadabidu dub` process."""

    def __init__(self, store: Store, cli: Sequence[str]) -> None:
        self.store = store
        self.cli = list(cli)               # argv prefix up to (not incl.) "dub"
        self._queue: list[str] = []
        self._cv = threading.Condition()
        self._current: tuple[str, subprocess.Popen] | None = None
        self._cancelled: set[str] = set()
        self._stop = False
        self._thread = threading.Thread(target=self._loop, name="dub-runner",
                                        daemon=True)

    def start(self) -> None:
        # a server that stopped mid-dub left it "dubbing": run it again (the
        # work/ cache keeps whatever was already synthesized)
        for st in self.store.all():
            if st.get("status") == "dubbing":
                self.store.put_status(st["dubbing_id"], stage="queued")
                self._queue.append(st["dubbing_id"])
        self._thread.start()

    def stop(self) -> None:
        with self._cv:
            self._stop = True
            self._cv.notify_all()

    def submit(self, dub_id: str) -> None:
        with self._cv:
            self._queue.append(dub_id)
            self._cv.notify_all()

    def position(self, dub_id: str) -> int | None:
        with self._cv:
            if self._current and self._current[0] == dub_id:
                return 0
            return self._queue.index(dub_id) + 1 if dub_id in self._queue else None

    def cancel(self, dub_id: str) -> None:
        with self._cv:
            self._cancelled.add(dub_id)
            if dub_id in self._queue:
                self._queue.remove(dub_id)
            if self._current and self._current[0] == dub_id:
                _kill_tree(self._current[1])

    def _loop(self) -> None:
        while True:
            with self._cv:
                while not self._queue and not self._stop:
                    self._cv.wait()
                if self._stop:
                    return
                dub_id = self._queue.pop(0)
            self._run(dub_id)

    def _run(self, dub_id: str) -> None:
        d = self.store.dir(dub_id)
        if dub_id in self._cancelled or not d.exists():
            return
        argv = [*self.cli, "dub", str(d / "job.json"),
                "--events", str(d / "events.jsonl")]
        self.store.put_status(dub_id, stage="starting")
        with (d / "log.txt").open("ab") as logf:
            # its own process group, so a cancel also stops the TTS workers
            # and ffmpeg it started, not just the parent
            proc = subprocess.Popen(argv, stdout=logf, stderr=subprocess.STDOUT,
                                    stdin=subprocess.DEVNULL,
                                    start_new_session=os.name == "posix")
            with self._cv:
                self._current = (dub_id, proc)
            rc = proc.wait()
            with self._cv:
                self._current = None
        if dub_id in self._cancelled:      # DELETE: the dying process may
            self.store.delete(dub_id)      # have written into it again
            return
        last = _last_event(d / "events.jsonl")
        if rc == 0 and last.get("event") == "job_done":
            self.store.put_status(dub_id, status="dubbed", stage="done")
        else:
            err = last.get("error") if last.get("event") == "job_failed" \
                else f"dub process exited with code {rc}; see log.txt"
            self.store.put_status(dub_id, status="failed", error=err,
                                  stage=last.get("stage"))


CANCEL_GRACE_S = 30.0


def _kill_tree(proc: subprocess.Popen, grace_s: float = CANCEL_GRACE_S) -> None:
    """Stop a dub process and everything it started, without blocking.
    SIGTERM first, so `dub` runs its finally blocks (a rented GPU instance is
    destroyed there; the reaper only acts at its deadline), then SIGKILL to
    the whole group after `grace_s`."""
    if os.name != "posix":
        proc.kill()
        return
    import signal

    def group(sig: int) -> None:
        try:
            os.killpg(proc.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass

    group(signal.SIGTERM)

    def escalate() -> None:
        try:
            proc.wait(timeout=grace_s)
        except subprocess.TimeoutExpired:
            pass
        group(signal.SIGKILL)       # leftovers of the group, or a hung parent

    threading.Thread(target=escalate, name="dub-cancel", daemon=True).start()


def _last_event(p: Path) -> dict:
    if not p.exists():
        return {}
    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    try:
        return json.loads(lines[-1]) if lines else {}
    except json.JSONDecodeError:
        return {}


def _progress(p: Path) -> dict | None:
    """stages_done / stages_total from the event stream. A remote step
    ("s4_synthesize+s5_fit") counts as the stages it covers."""
    if not p.exists():
        return None
    total, done, stage = None, 0, None
    for line in p.read_text(encoding="utf-8").splitlines():
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        kind = ev.get("event")
        if kind == "job_start" and isinstance(ev.get("stages"), list):
            total, done = len(ev["stages"]) or None, 0
        elif kind == "stage_start":
            stage = ev.get("stage")
        elif kind == "stage_done":
            done += len(str(ev.get("stage", "")).split("+"))
    if total is None and stage is None:
        return None
    return {"stage": stage, "stages_done": min(done, total or done),
            "stages_total": total}


def _current_stage(p: Path) -> str | None:
    for line in reversed(p.read_text(encoding="utf-8").splitlines() if p.exists() else []):
        try:
            ev = json.loads(line)
        except json.JSONDecodeError:
            continue
        if ev.get("event") in ("stage_start", "stage_done"):
            return ev["stage"]
    return None


class Api:
    """Everything a request handler needs; one per server."""

    def __init__(self, store: Store, runner: Runner, key: str,
                 origins: Sequence[str] = (), host: str = "127.0.0.1") -> None:
        self.store, self.runner, self.key = store, runner, key
        self.origins = set(origins)
        self.hosts = _LOCAL_HOSTS | {host}
        # one POST at a time between "is this key known" and "create it"
        self.create_lock = threading.Lock()

    def status(self, dub_id: str) -> dict:
        st = self.store.status(dub_id)
        events = self.store.dir(dub_id) / "events.jsonl"
        if st.get("status") == "dubbing":
            st["queue_position"] = self.runner.position(dub_id)
            st["stage"] = _current_stage(events) or st.get("stage")
        st["progress"] = _progress(events)
        return st


def _validation_detail(e: ValidationError) -> list[dict]:
    return [{"loc": list(err["loc"]), "msg": err["msg"], "type": err["type"]}
            for err in e.errors()]


def make_handler(api: Api) -> type[BaseHTTPRequestHandler]:

    class Handler(BaseHTTPRequestHandler):
        server_version = "dubadabidu"
        protocol_version = "HTTP/1.1"

        def log_message(self, fmt: str, *args: object) -> None:
            log.info("%s %s", self.address_string(), fmt % args)

        # ---- plumbing ----
        def _send(self, code: int, body: bytes, ctype: str,
                  extra: dict[str, str] | None = None) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            for k, v in (extra or {}).items():
                self.send_header(k, v)
            origin = self.headers.get("Origin")
            if origin and origin in api.origins:
                self.send_header("Access-Control-Allow-Origin", origin)
                self.send_header("Vary", "Origin")
            self.end_headers()
            if self.command != "HEAD":
                self.wfile.write(body)

        def _json(self, code: int, obj: object) -> None:
            self._send(code, json.dumps(obj, ensure_ascii=False).encode(),
                       "application/json")

        def _error(self, code: int, msg: str, status: str | None = None) -> None:
            """status: a core/dub_api.ErrorCode; else the HTTP phrase."""
            status = status or HTTPStatus(code).phrase.lower().replace(" ", "_")
            self._json(code, {"detail": {"status": status, "message": msg}})

        def _file(self, p: Path, ctype: str) -> None:
            if not p.exists():
                return self._error(404, "not produced (yet)", "not_ready")
            self._send(200, p.read_bytes(), ctype,
                       {"Content-Disposition": f'attachment; filename="{p.name}"'})

        def _guard(self) -> bool:
            host = (self.headers.get("Host") or "").rsplit(":", 1)[0]
            if host not in api.hosts:
                self._error(403, "Host must be this machine", "forbidden")
                return False
            origin = self.headers.get("Origin")
            if origin and origin not in api.origins:
                self._error(403, f"origin {origin} is not allowed (--allow-origin)",
                            "forbidden")
                return False
            got = self.headers.get("xi-api-key") or ""
            if not hmac.compare_digest(got.encode(), api.key.encode()):
                self._error(401, "missing or wrong xi-api-key", "unauthorized")
                return False
            return True

        def _route(self) -> tuple[list[str], dict[str, list[str]]]:
            u = urlsplit(self.path)
            return [p for p in u.path.split("/") if p], parse_qs(u.query)

        # ---- verbs ----
        def do_OPTIONS(self) -> None:          # CORS preflight for allowed origins
            origin = self.headers.get("Origin")
            if not origin or origin not in api.origins:
                return self._error(403, "origin not allowed", "forbidden")
            self.send_response(204)
            self.send_header("Access-Control-Allow-Origin", origin)
            self.send_header("Access-Control-Allow-Methods", "GET, POST, DELETE")
            self.send_header("Access-Control-Allow-Headers", "xi-api-key, content-type, idempotency-key")
            self.send_header("Content-Length", "0")
            self.end_headers()

        def do_GET(self) -> None:
            if not self._guard():
                return
            parts, query = self._route()
            if parts == ["v1", "capabilities"]:
                return self._json(200, A.capabilities(server_version(), MAX_BODY)
                                  .model_dump())
            if parts[:2] == ["v1", "voices"]:
                return self._get_voices(parts[2:], query)
            if parts == ["v1", "dubbing"]:
                return self._json(200, {"dubs": [api.status(s["dubbing_id"])
                                                 for s in api.store.all()]})
            if len(parts) < 3 or parts[:2] != ["v1", "dubbing"] \
                    or not api.store.exists(parts[2]):
                return self._error(404, "no such dub", "not_found")
            dub_id, rest = parts[2], parts[3:]
            d = api.store.dir(dub_id)
            if not rest:
                return self._json(200, api.status(dub_id))
            if rest == ["result"]:
                return self._file(d / "out" / "result.json", "application/json")
            if rest == ["events"]:
                return self._file(d / "events.jsonl", "application/x-ndjson")
            if len(rest) == 2 and rest[0] == "audio":
                return self._file(d / "out" / f"dub_{rest[1]}.m4a", "audio/mp4")
            if len(rest) == 2 and rest[0] == "transcript":
                fmt = (query.get("format_type") or ["srt"])[0]
                if fmt != "srt":
                    return self._error(422, "format_type must be srt", "bad_format")
                return self._file(d / "out" / f"subs_{rest[1]}.srt",
                                  "application/x-subrip; charset=utf-8")
            return self._error(404, "no such route", "not_found")

        def _get_voices(self, rest: list[str], query: dict) -> None:
            if not rest:
                return self._json(200, {"voices": voices.all_voices()})
            if rest == ["statement"]:
                try:
                    text = voices.statement((query.get("name") or [""])[0],
                                            (query.get("language") or [""])[0])
                except ValueError as e:
                    return self._error(422, str(e), "bad_body")
                return self._json(200, {"text": text})
            v = voices.get(rest[0]) if len(rest) == 1 else None
            return self._json(200, v) if v else self._error(404, "no such voice", "not_found")

        def _body(self) -> object | None:
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                self._error(413 if n else 422, "body must be JSON",
                            "body_too_large" if n else "bad_body")
                return None
            try:
                return json.loads(self.rfile.read(n))
            except json.JSONDecodeError as e:
                self._error(422, f"body is not JSON: {e}", "bad_body")
                return None

        def _add_voice(self, owner: bool = False) -> None:
            data = self._body()
            if data is None:
                return
            model = voices.OwnerVoiceRequest if owner else voices.VoiceRequest
            try:
                req = model.model_validate(data)
            except ValidationError as e:
                return self._json(422, {"detail": _validation_detail(e)})
            paths = ([c.file for c in req.clips] if owner
                     else [req.sample, req.consent])
            if not all(Path(p).is_absolute() for p in paths):
                return self._error(422, "clips, sample and consent must be "
                                   "absolute paths", "bad_path")
            # the checks load Whisper and ECAPA: in their own process, like a dub
            with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False,
                                             encoding="utf-8") as fh:
                fh.write(req.model_dump_json())
            try:
                out = subprocess.run([*api.runner.cli, "voices",
                                      "add-owner" if owner else "add", fh.name],
                                     capture_output=True, text=True,
                                     timeout=VOICE_ADD_TIMEOUT_S)
            except subprocess.TimeoutExpired:
                return self._error(504, "the voice check timed out", "timeout")
            finally:
                os.unlink(fh.name)
            try:
                res = json.loads(out.stdout)
            except json.JSONDecodeError:
                res = None
            if out.returncode == 0 and isinstance(res, dict):
                return self._json(200, res)
            if out.returncode == 2 and isinstance(res, dict):
                code = "voice_rejected" if owner else "consent_rejected"
                return self._json(422, {"detail": {"status": code,
                                                   "reasons": res["rejected"]}})
            return self._error(500, "the voice check failed: "
                               + (out.stderr or out.stdout)[-800:], "internal")

        def do_POST(self) -> None:
            if not self._guard():
                return
            parts, _ = self._route()
            if parts == ["v1", "voices", "add"]:
                return self._add_voice()
            if parts == ["v1", "voices", "owner"]:
                return self._add_voice(owner=True)
            if parts != ["v1", "dubbing"]:
                return self._error(404, "no such route", "not_found")
            key = self.headers.get("Idempotency-Key")
            if key is not None and not 0 < len(key) <= IDEMPOTENCY_KEY_MAX:
                return self._error(422, "Idempotency-Key must be 1.."
                                   f"{IDEMPOTENCY_KEY_MAX} characters", "bad_body")
            data = self._body()
            if data is None:
                return
            try:
                job = J.Job.model_validate(data)
            except ValidationError as e:
                return self._json(422, {"detail": _validation_detail(e)})
            sha = job_sha256(data)
            with api.create_lock:
                return self._create(job, key, sha)

        def _create(self, job: J.Job, key: str | None, sha: str) -> None:
            if key is not None:
                prior = api.store.by_key(key)
                if prior is not None:
                    if prior.get("job_sha256") != sha:
                        return self._error(409, "this Idempotency-Key was used for "
                                           "a different job", "idempotency_conflict")
                    media = prior.get("media_metadata") or {}
                    return self._json(200, A.Created(
                        dubbing_id=prior["dubbing_id"], replayed=True,
                        expected_duration_sec=round(float(media.get("duration", 0))
                                                    * len(job.langs), 1)).model_dump())
            for vid in job.voice_ids():
                if voices.get(vid) is None:
                    return self._error(422, f"voice {vid} is not in the "
                                            "library (POST /v1/voices/add)",
                                       "unknown_voice")
            paths = [job.source.media, job.source.voice, job.source.background,
                     job.voice.reference_wav,
                     *(v.reference_wav for v in job.speakers.values())]
            if any(p and not Path(p).is_absolute() for p in paths):
                return self._error(422, "source.media, source.voice, source.background "
                                        "and voice.reference_wav must be absolute "
                                        "paths on this machine", "bad_path")
            for field in ("media", "voice", "background"):
                p = getattr(job.source, field)
                if p and not Path(p).is_file():
                    return self._error(422, f"source.{field} not found: {p}",
                                       "media_not_found")
            try:
                media = _probe(job.source.media)
            except (subprocess.CalledProcessError, ValueError):
                return self._error(422, "source.media is not audio or video",
                                   "bad_media")
            dub_id = api.store.create(job, media, key, sha)
            api.runner.submit(dub_id)
            # a rough hint, not a promise: synthesis is the long pole and
            # scales with speech per language
            self._json(200, A.Created(
                dubbing_id=dub_id,
                expected_duration_sec=round(media["duration"] * len(job.langs), 1))
                .model_dump())

        def do_DELETE(self) -> None:
            if not self._guard():
                return
            parts, _ = self._route()
            if len(parts) == 3 and parts[:2] == ["v1", "voices"]:
                if not voices.remove(parts[2]):
                    return self._error(404, "no such voice", "not_found")
                return self._json(200, {"status": "ok"})
            if len(parts) != 3 or parts[:2] != ["v1", "dubbing"] \
                    or not api.store.exists(parts[2]):
                return self._error(404, "no such dub", "not_found")
            api.runner.cancel(parts[2])    # first: kills a running dub
            api.store.delete(parts[2])
            self._json(200, {"status": "ok"})

    return Handler


def serve(project_root: Path, work_dir: str, cli: Sequence[str], host: str,
          port: int, origins: Sequence[str]) -> None:
    store = Store(Path(work_dir) / ".api" / "dubbing")
    runner = Runner(store, cli)
    key = api_key(project_root, dict(os.environ))
    api = Api(store, runner, key, origins, host)
    httpd = ThreadingHTTPServer((host, port), make_handler(api))
    runner.start()
    where = "$" + KEY_ENV if os.environ.get(KEY_ENV) else str(project_root / KEY_FILE)
    print(f"[serve] http://{host}:{httpd.server_address[1]}/v1/dubbing  "
          f"(xi-api-key from {where})", file=sys.stderr, flush=True)
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        runner.stop()
        httpd.server_close()
