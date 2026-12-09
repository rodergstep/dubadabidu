# SPDX-License-Identifier: AGPL-3.0-or-later
"""What `remote run` DOES, recorded call by call.

Each scenario drives the real lifecycle against fakes at seams no refactor
should move: the Vast REST API (urllib.request.urlopen), every ssh / rsync
invocation (subprocess.run), the local reaper's spawn (reaper._popen), the
clock (each infra module's `time`), and the files it leaves (the state file,
the run ledger). The recorded call log — every REST call with its body, every
argv, every state-file version, the ledger row — is compared with
golden_remote_calls.json. A change that moves one byte of an instance-side
command, the order of the lifecycle, or what is written where, fails here.

Every search returns an offer ABOVE the price cap first; no scenario may
ever accept it.

  fresh_ok          search -> accept -> track -> reaper -> ssh key -> wait
                    -> arm -> apt -> sync -> setup -> install -> task ok
                    -> sync back -> ledger -> destroy
  task_fail_hold    the task fails on a working instance: held for a hotfix
  keep_alive_bake   --keep-alive bake-off: the instance stays up, disk reclaimed
  reuse_live        --reuse attaches to a live, verified instance: no setup
  reuse_none        --reuse with nothing to attach to: provisions
  capacity_retry    the cheapest offer is already gone (HTTP 410)
  no_direct_ssh     a host with no public port 22: destroyed, host avoided
  missing_snippet   no engine_setup: refused before anything is rented

Regenerate ONLY for an intended change:  DUB_REGEN_GOLDEN=1 pytest tests/infra
"""
from __future__ import annotations

import io
import json
import os
import subprocess
import urllib.error
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import pytest

from tests.cfgs import settings
from tests.infra import remote_api as api

GOLDEN = Path(__file__).resolve().parent / "golden_remote_calls.json"
STATE = Path("work/.remote_active.json")


class Clock:
    def __init__(self) -> None:
        self.now = 1_800_000_000.0

    def time(self) -> float:
        self.now += 0.5
        return self.now

    def sleep(self, s: float) -> None:
        self.now += float(s)

    def perf_counter(self) -> float:
        return self.time()


OFFERS: list[dict[str, object]] = [
    # the server is asked to sort and cap by price; this one ignores both
    {"id": 9000, "machine_id": 90, "gpu_name": "RTX 4090", "dph_total": 0.95,
     "cuda_max_good": 13.0, "compute_cap": 860, "storage_cost": 0.15, "inet_down_cost": 0.0,
     "inet_up_cost": 0.0},
    # cheapest effective price: 0.21 with free bandwidth
    {"id": 1001, "machine_id": 11, "gpu_name": "RTX A4000", "dph_total": 0.21,
     "cuda_max_good": 13.0, "compute_cap": 860, "storage_cost": 0.1, "inet_down_cost": 0.0,
     "inet_up_cost": 0.0},
    # cheaper per hour than 1002 but its bandwidth bill ranks it last
    {"id": 1004, "machine_id": 14, "gpu_name": "RTX 3090", "dph_total": 0.22,
     "cuda_max_good": 13.1, "compute_cap": 860, "storage_cost": 0.1, "inet_down_cost": 0.02,
     "inet_up_cost": 0.02},
    {"id": 1002, "machine_id": 12, "gpu_name": "RTX 4000Ada", "dph_total": 0.25,
     "cuda_max_good": 13.0, "compute_cap": 860, "storage_cost": 0.1, "inet_down_cost": 0.001,
     "inet_up_cost": 0.001},
    {"id": 1003, "machine_id": 13, "gpu_name": "RTX A5000", "dph_total": 0.31,
     "cuda_max_good": 12.8, "compute_cap": 860, "storage_cost": 0.1, "inet_down_cost": 0.0,
     "inet_up_cost": 0.0},
]


@dataclass
class World:
    """The fake Vast account for one scenario."""
    task_rc: int = 0
    gone_offers: set[int] = field(default_factory=set)    # offers answering 410
    proxy_only: set[int] = field(default_factory=set)     # machines with no port 22
    verify_rc: int = 0
    insts: dict[str, dict[str, object]] = field(default_factory=dict)
    reapers: set[str] = field(default_factory=set)
    log: list[object] = field(default_factory=list)
    n: int = 0
    last_state: str | None = None

    def _state(self) -> None:
        cur = STATE.read_text(encoding="utf-8") if STATE.exists() else None
        if cur != self.last_state:
            self.log.append(["state", json.loads(cur) if cur else None])
            self.last_state = cur

    def inst_view(self, iid: str) -> dict[str, object]:
        i = self.insts[iid]
        i["gets"] = int(str(i.get("gets", 0))) + 1
        offer = next(o for o in OFFERS if o["id"] == i["offer"])
        view: dict[str, object] = {
            "id": int(iid), "label": "dubadabidu", "gpu_name": offer["gpu_name"],
            "dph_total": offer["dph_total"], "cpu_cores_effective": 8.0,
            "cpu_ram": 32768, "instance": {"diskHour": 0.011},
            # the image is still pulling on the first look
            "actual_status": "loading" if i["gets"] == 1 else "running",
            "public_ipaddr": "203.0.113.9\n"}
        if view["actual_status"] == "running" and offer["machine_id"] not in self.proxy_only:
            view["ports"] = {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "22122"}]}
        return view

    # --- the REST seam ---------------------------------------------------------
    def urlopen(self, req: object, timeout: float = 60) -> io.BytesIO:
        method = req.get_method()                              # type: ignore[attr-defined]
        path = req.full_url.split("/api", 1)[1]                # type: ignore[attr-defined]
        body = json.loads(req.data) if req.data else None      # type: ignore[attr-defined]
        self._state()
        self.log.append(["rest", method, path, body])

        def http(code: int, msg: str) -> urllib.error.HTTPError:
            return urllib.error.HTTPError(req.full_url, code, msg, {},  # type: ignore[attr-defined,arg-type]
                                          io.BytesIO(msg.encode()))
        out: object = {}
        parts = path.split("?")[0].strip("/").split("/")
        if method == "POST" and parts == ["v0", "bundles"]:
            out = {"offers": OFFERS}
        elif method == "PUT" and parts[:2] == ["v0", "asks"]:
            oid = int(parts[2])
            if oid in self.gone_offers:
                raise http(410, "offer no longer available")
            self.n += 1
            iid = str(7000 + self.n)
            self.insts[iid] = {"offer": oid, "alive": True}
            out = {"success": True, "new_contract": int(iid)}
        elif method == "POST" and parts[-1] == "ssh":
            out = {"success": True}
        elif method == "GET" and parts == ["v1", "instances"]:
            out = {"instances": [self.inst_view(i) for i in self.insts
                                 if self.insts[i]["alive"]], "next_token": None}
        elif method == "GET" and parts[:2] == ["v0", "instances"]:
            iid = parts[2]
            if iid not in self.insts or not self.insts[iid]["alive"]:
                raise http(404, "Instance not found")
            out = {"instances": self.inst_view(iid)}
        elif method == "DELETE":
            iid = parts[2]
            if iid not in self.insts or not self.insts[iid]["alive"]:
                raise http(404, "Instance not found")
            self.insts[iid]["alive"] = False
            out = {"success": True}
        self._state()
        return io.BytesIO(json.dumps(out).encode())

    # --- the local reaper -----------------------------------------------------
    def popen(self, args: list[str], *a: object, **k: object) -> object:
        self._state()
        self.log.append(["spawn", [str(x) for x in args[1:]],
                         {"start_new_session": k.get("start_new_session")}])
        self.reapers.add(str(args[-1]))

        class _P:
            pid = 4242
        return _P()

    # --- the process seam ------------------------------------------------------
    def run(self, args: list[str], *a: object, **k: object) -> subprocess.CompletedProcess[str]:
        argv = [str(x) for x in args]
        self._state()
        self.log.append(["run", argv])
        rc, out = 0, ""
        cmd = argv[-1]
        if argv[0] == "ssh":
            if "timeout " in cmd and ".venv/bin/activate; export TRANSLATE_API_KEY" in cmd:
                rc = self.task_rc
            elif cmd.startswith("test -x "):
                rc = self.verify_rc
            elif cmd.startswith("df --output=pcent"):
                out = "88"
        self._state()
        return subprocess.CompletedProcess(argv, rc, stdout=out, stderr="")


def _project(tmp: Path) -> list[str]:
    """Two videos with the stems remote_run checks for, in a throwaway project."""
    vids = []
    for name in ("lesson a", "lesson_b"):
        wd = tmp / "work" / name
        wd.mkdir(parents=True)
        (wd / "manifest.json").write_text(json.dumps({
            "video": f"input/{name}.mp4", "duration": 90.0, "stages": {},
            "utterances": [{"id": "u0001", "start": 0, "end": 2, "text_src": "x",
                            "tr": {}}]}), encoding="utf-8")
        (wd / "vocals.wav").write_bytes(b"RIFF")
        vids.append(f"input/{name}.mp4")
    return vids


SCENARIOS: dict[str, tuple[dict[str, object], dict[str, object], Callable[[World], None]]] = {
    # name: (World kwargs, remote_run kwargs, setup)
    "fresh_ok": ({}, {"task": "run"}, lambda w: None),
    "task_fail_hold": ({"task_rc": 1}, {"task": "run"}, lambda w: None),
    "keep_alive_bake": ({}, {"task": "bakeoff", "keep_alive": True, "one": True},
                        lambda w: None),
    "reuse_live": ({}, {"task": "run", "reuse": True}, lambda w: (
        w.insts.__setitem__("6999", {"offer": 1001, "alive": True, "gets": 1}),
        STATE.parent.mkdir(parents=True, exist_ok=True),
        STATE.write_text(json.dumps({"provider": "vast", "instance_id": "6999",
                                     "created_at": 1.0, "deadline": 2e9}),
                         encoding="utf-8"))),
    "reuse_none": ({}, {"task": "run", "reuse": True}, lambda w: None),
    "capacity_retry": ({"gone_offers": {1001}}, {"task": "run"}, lambda w: None),
    "no_direct_ssh": ({"proxy_only": {11}}, {"task": "run"}, lambda w: None),
    "missing_snippet": ({}, {"task": "run", "no_snippet": True}, lambda w: None),
}


def _play(name: str, tmp: Path, monkeypatch: pytest.MonkeyPatch) -> list[object]:
    world_kw, run_kw, setup = SCENARIOS[name]
    monkeypatch.chdir(tmp)
    monkeypatch.setenv("VAST_API_KEY", "vk-test")
    monkeypatch.setenv("TRANSLATE_API_KEY", "tk-test")
    w = World(**world_kw)                                     # type: ignore[arg-type]
    clock = Clock()
    monkeypatch.setattr("urllib.request.urlopen", w.urlopen)
    monkeypatch.setattr(subprocess, "run", w.run)
    from dubadabidu.infra.remote import reaper
    monkeypatch.setattr(reaper, "_popen", w.popen)
    monkeypatch.setattr(reaper, "_running_for", lambda iid: iid in w.reapers)
    for mod in api.time_users():
        monkeypatch.setattr(mod, "time", clock)
    vids = _project(tmp)
    setup(w)
    w._state()
    key = tmp / "k"
    (tmp / "k.pub").write_text("ssh-ed25519 AAAAtest golden\n", encoding="utf-8")
    patch: dict[str, object] = {"work_dir": "work", "remote": {"ssh_key": str(key)}}
    if run_kw.get("no_snippet"):
        # an EMPTY snippet: a {} patch would deep-merge into the overlay's
        patch["remote"] = {"ssh_key": str(key), "engine_setup": {"qwen": ""}}
    cfg = settings(patch, "config.gpu.yaml")
    task = str(run_kw["task"])
    videos: str | list[str] = vids[0] if run_kw.get("one") or task != "run" else vids
    try:
        ok: object = api.remote_run(cfg, videos, ["en", "ru"], task, 2.0,
                                    keep_alive=bool(run_kw.get("keep_alive")),
                                    reuse=bool(run_kw.get("reuse")),
                                    overlays=["config.gpu.yaml", "config.exp.icl.yaml"],
                                    stages="--from s4_synthesize --to s5_fit")
    except SystemExit as e:
        ok = f"SystemExit: {str(e)[:120]}"
    w._state()      # whatever the lifecycle wrote after its last call
    ledger = Path("ledger/runs.jsonl")
    rows = [json.loads(x) for x in ledger.read_text().splitlines()] if ledger.exists() else []
    for r in rows:
        r.pop("ts", None)
    home = os.path.expanduser("~")
    text = json.dumps({"result": ok, "log": w.log, "ledger": rows})
    return json.loads(text.replace(home, "~").replace(str(tmp), "<TMP>"))


@pytest.mark.parametrize("name", list(SCENARIOS))
def test_remote_lifecycle_is_unchanged(name: str, tmp_path: Path,
                                       monkeypatch: pytest.MonkeyPatch) -> None:
    got = _play(name, tmp_path, monkeypatch)
    golden = json.loads(GOLDEN.read_text(encoding="utf-8")) if GOLDEN.exists() else {}
    if os.environ.get("DUB_REGEN_GOLDEN") == "1":
        golden[name] = got
        GOLDEN.write_text(json.dumps(golden, indent=1, ensure_ascii=False, sort_keys=True)
                          + "\n", encoding="utf-8")
        return
    want = golden[name]
    if got != want:
        for i, (g, x) in enumerate(zip(got["log"], want["log"], strict=False)):
            if g != x:
                pytest.fail(f"{name}: call {i} moved\n  was: {str(x)[:400]}\n  now: {str(g)[:400]}")
        assert got == want
