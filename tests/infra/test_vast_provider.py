# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vast.ai: offer search and cost ranking, create, response shapes, the four
kill layers, and the `remote status` leak check — against a fake HTTP layer
(urllib.request.urlopen) or a fake _req, never the real API."""
from __future__ import annotations

import io
import json
import time
import urllib.error
from collections.abc import Callable
from pathlib import Path

import pytest
import yaml

from dubadabidu.core.config.schema import (PRICE_CAP_PER_HR, Remote, derive,
                                           validate)
from dubadabidu.infra.remote import provider, reaper, state, vast
from tests.paths import config

JSON = dict[str, object]
Call = tuple[str, str, JSON | None]


def _offer(oid: int, dph: float, *, machine: int = 0, cuda: float = 13.0,
           down: float = 0.0, up: float = 0.0, gpu: str = "RTX A4000",
           cc: int = 860) -> JSON:
    return {"id": oid, "machine_id": machine or oid, "gpu_name": gpu,
            "dph_total": dph, "cuda_max_good": cuda, "compute_cap": cc,
            "storage_cost": 0.1, "inet_down_cost": down, "inet_up_cost": up}


class FakeReq:
    """Stands in for vast._req: records calls, answers from a handler."""

    def __init__(self, handler: Callable[[str, str, JSON | None], JSON]) -> None:
        self.calls: list[Call] = []
        self.handler = handler

    def __call__(self, method: str, path: str, body: JSON | None = None,
                 query: dict[str, str] | None = None) -> JSON:
        self.calls.append((method, path, body))
        return self.handler(method, path, body)


def _gpu_remote() -> Remote:
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    from dubadabidu.core.logic import deep_merge
    cfg = deep_merge(cfg, yaml.safe_load(config("config.gpu.yaml").read_text(encoding="utf-8")))
    return validate(cfg).remote


# --- the search: cost-bounded at the layer that now decides it ---------------

def test_offer_query_is_cost_bounded() -> None:
    """Never silently land on the expensive card: the price cap is a FILTER
    sent to the API and the sort key, not a guess."""
    q = vast.offer_query(_gpu_remote())
    assert q["dph_total"] == {"lte": PRICE_CAP_PER_HR}
    assert q["order"] == [["dph_total", "asc"]]
    assert q["type"] == "ondemand" and q["num_gpus"] == {"eq": 1}


def test_search_filters_driver_disk_and_bandwidth_cost() -> None:
    rmt = _gpu_remote()
    q = vast.offer_query(rmt)
    assert q["cuda_max_good"] == {"gte": float(rmt.vast.min_cuda)} == {"gte": 13.0}
    # CUDA 13 dropped Pascal/Volta; qwen's bf16 wants Ampere (live: P40 and
    # V100 topped the offers before this filter existed)
    assert q["compute_cap"] == {"gte": 800}
    assert q["disk_space"] == {"gte": 80} and q["allocated_storage"] == 80, (
        "the espeech + zonos3 environments need 80 GB, and the price must include it")
    assert q["inet_down_cost"] == {"lte": rmt.vast.max_inet_cost_per_gb}
    assert q["inet_up_cost"] == {"lte": rmt.vast.max_inet_cost_per_gb}
    assert q["direct_port_count"] == {"gte": 1}
    assert q["verified"] == {"eq": True}


def test_the_schema_refuses_a_price_cap_above_the_owners_ceiling() -> None:
    from dubadabidu.core.config.schema import ConfigError
    cfg = yaml.safe_load(open("config.yaml", encoding="utf-8"))
    cfg["remote"] = {"max_price_per_hr": 0.71}
    with pytest.raises(ConfigError, match="max_price_per_hr"):
        validate(cfg)


def test_rank_drops_over_cap_and_old_drivers_and_counts_bandwidth() -> None:
    """The server filtered already; rank() re-checks, because a filter that
    silently stops applying would otherwise go unnoticed."""
    rmt = Remote()
    ranked = vast.rank([
        _offer(1, 0.95),                       # over the cap: dropped
        _offer(2, 0.30, cuda=12.8),            # driver too old for cu130: dropped
        _offer(5, 0.10, cc=610),               # Tesla P40: CUDA 13 has no Pascal
        _offer(6, 0.11, cc=750),               # Turing: bf16 only emulated
        _offer(3, 0.20, down=0.02, up=0.02),   # 0.20 + (20*0.02 + 1*0.02) = 0.62
        _offer(4, 0.25),                       # 0.25
    ], rmt)
    assert [o.id for o in ranked] == ["4", "3"]
    assert ranked[1].effective_per_hr == pytest.approx(0.62)
    assert ranked[0].storage_per_hr == pytest.approx(0.1 * 80 / 730)


def test_bandwidth_cost_is_read_from_either_documented_field() -> None:
    o = {"internet_down_cost_per_tb": 20.0, "inet_up_cost": 0.005}
    assert vast._per_gb(o, "down") == pytest.approx(0.02)
    assert vast._per_gb(o, "up") == pytest.approx(0.005)


# --- create -----------------------------------------------------------------

def test_create_persists_new_contract_not_offer_id(monkeypatch: pytest.MonkeyPatch) -> None:
    """Destroying the OFFER id does nothing and the instance bills on."""
    def handler(method: str, path: str, body: JSON | None) -> JSON:
        if path == "/v0/bundles/":
            return {"offers": [_offer(555, 0.2)]}
        return {"success": True, "new_contract": 98765}
    monkeypatch.setattr(vast, "_req", FakeReq(handler))
    c = vast.create(Remote(), frozenset(), 3600)
    assert c.id == "98765" and c.pool == "555" and c.price_per_hr == 0.2


def test_gone_offers_fall_through_and_other_errors_do_not(monkeypatch: pytest.MonkeyPatch) -> None:
    tried: list[str] = []

    def handler(method: str, path: str, body: JSON | None) -> JSON:
        if path == "/v0/bundles/":
            return {"offers": [_offer(1, 0.1), _offer(2, 0.2), _offer(3, 0.3)]}
        tried.append(path)
        if len(tried) < 3:
            raise vast.HttpError("offer no longer available", 410)
        return {"new_contract": 7}
    monkeypatch.setattr(vast, "_req", FakeReq(handler))
    assert vast.create(Remote(), frozenset(), 3600).id == "7"
    assert tried == ["/v0/asks/1/", "/v0/asks/2/", "/v0/asks/3/"]

    tried.clear()

    def denied(method: str, path: str, body: JSON | None) -> JSON:
        if path == "/v0/bundles/":
            return {"offers": [_offer(1, 0.1), _offer(2, 0.2)]}
        tried.append(path)
        raise vast.HttpError("invalid key", 401)
    monkeypatch.setattr(vast, "_req", FakeReq(denied))
    with pytest.raises(vast.HttpError, match="invalid key"):
        vast.create(Remote(), frozenset(), 3600)
    assert tried == ["/v0/asks/1/"], "an auth error must not be retried per offer"


def test_avoided_hosts_are_skipped(monkeypatch: pytest.MonkeyPatch) -> None:
    fake = FakeReq(lambda m, p, b: {"offers": [_offer(1, 0.1), _offer(2, 0.2)]}
                   if p == "/v0/bundles/" else {"new_contract": 9})
    monkeypatch.setattr(vast, "_req", fake)
    vast.create(Remote(), frozenset({"1"}), 3600)
    assert fake.calls[-1][1] == "/v0/asks/2/"


def test_no_offer_waits_and_searches_again(monkeypatch: pytest.MonkeyPatch) -> None:
    searches: list[int] = []
    sleeps: list[float] = []

    def handler(method: str, path: str, body: JSON | None) -> JSON:
        if path == "/v0/bundles/":
            searches.append(1)
            return {"offers": [] if len(searches) < 3 else [_offer(1, 0.1)]}
        return {"new_contract": 3}
    monkeypatch.setattr(vast, "_req", FakeReq(handler))
    monkeypatch.setattr(vast.time, "sleep", sleeps.append)
    rmt = Remote(capacity_wait_min=10, capacity_retry_s=60)
    assert vast.create(rmt, frozenset(), 3600).id == "3"
    assert sleeps == [60, 60]
    monkeypatch.setattr(vast, "_req", FakeReq(lambda m, p, b: {"offers": []}))
    with pytest.raises(provider.ProviderError, match="no Vast offer"):
        vast.create(derive(rmt, capacity_wait_min=0), frozenset(), 3600)


def test_no_secret_in_the_create_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    """Vast puts env on the instance object; nothing secret goes there. The
    translation key is exported over SSH at task time; the account key never
    leaves this machine."""
    monkeypatch.setenv("TRANSLATE_API_KEY", "tk-SECRET")
    monkeypatch.setenv("VAST_API_KEY", "vk-SECRET")
    body = vast.create_body(_gpu_remote(), 3600)
    assert "env" not in body
    assert "SECRET" not in json.dumps(body)
    assert body["runtype"] == "ssh_direct" and body["cancel_unavail"] is True
    assert len(str(body["onstart"])) < 4048, "Vast caps onstart at 4048 chars"


# --- response shapes --------------------------------------------------------

def test_ssh_target_reads_the_direct_port_mapping() -> None:
    inst = {"public_ipaddr": "198.51.100.7\n",
            "ports": {"22/tcp": [{"HostIp": "0.0.0.0", "HostPort": "40122"}]}}
    assert vast.ssh_target(inst) == ("198.51.100.7", 40122)


@pytest.mark.parametrize("inst", [
    {},
    {"public_ipaddr": "1.2.3.4"},
    {"public_ipaddr": "1.2.3.4", "ports": [8080, 8081]},          # show-instance's documented shape
    {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": None}},
    {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": ["22"]}},
    {"public_ipaddr": "1.2.3.4", "ports": {"22/tcp": [{"HostPort": "x"}]}},
    {"public_ipaddr": "", "ports": {"22/tcp": [{"HostPort": "1"}]}},
    {"ssh_host": "ssh5.vast.ai", "ssh_port": 12345},              # proxy only
])
def test_ssh_target_never_crashes_on_an_unexpected_shape(inst: JSON) -> None:
    """A crash here once leaked a billing box."""
    assert vast.ssh_target(inst) is None


@pytest.mark.parametrize(("inst", "want"), [
    ({"actual_status": None}, provider.STARTING),
    ({"actual_status": "loading"}, provider.STARTING),
    ({"actual_status": "running"}, provider.RUNNING),
    ({"actual_status": "exited"}, provider.EXITED),
    ({"actual_status": "offline"}, provider.FAILED),
    ({"actual_status": "loading", "status_msg": "Error response from daemon: pull"},
     provider.FAILED),
])
def test_status_maps_onto_the_neutral_states(inst: JSON, want: str) -> None:
    assert vast.status(inst) == want


def test_bill_separates_running_from_what_a_stopped_box_still_costs() -> None:
    b = vast.bill({"dph_total": 0.31, "instance": {"diskHour": 0.011}})
    assert (b.running_per_hr, b.stopped_per_hr) == (0.31, 0.011)


# --- the HTTP layer ----------------------------------------------------------

class FakeHttp:
    def __init__(self, answers: list[tuple[int, object]]) -> None:
        self.answers = answers
        self.seen: list[tuple[str, str, str]] = []

    def __call__(self, req: object, timeout: float = 60) -> io.BytesIO:
        self.seen.append((req.get_method(), req.full_url,               # type: ignore[attr-defined]
                          req.get_header("Authorization")))             # type: ignore[attr-defined]
        code, body = self.answers.pop(0)
        if code != 200:
            raise urllib.error.HTTPError(req.full_url, code, "x", {},   # type: ignore[attr-defined,arg-type]
                                         io.BytesIO(str(body).encode()))
        return io.BytesIO(json.dumps(body).encode())


def test_rate_limits_are_retried_and_auth_is_bearer(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAST_API_KEY", "vk-test")
    http = FakeHttp([(429, "API requests too frequent"), (200, {"instances": {"id": 5}})])
    monkeypatch.setattr("urllib.request.urlopen", http)
    monkeypatch.setattr(vast.time, "sleep", lambda s: None)
    assert vast.get_instance("5") == {"id": 5}
    assert http.seen[-1] == ("GET", "https://console.vast.ai/api/v0/instances/5",
                             "Bearer vk-test")


def test_a_missing_instance_is_gone(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAST_API_KEY", "vk-test")
    monkeypatch.setattr("urllib.request.urlopen",
                        FakeHttp([(404, {"error": "not_found"}), (200, {"instances": None})]))
    with pytest.raises(provider.Gone):
        vast.get_instance("5")
    with pytest.raises(provider.Gone):
        vast.get_instance("5")


def test_list_follows_the_keyset_cursor(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("VAST_API_KEY", "vk-test")
    http = FakeHttp([(200, {"instances": [{"id": 1}], "next_token": "t1"}),
                     (200, {"instances": [{"id": 2}], "next_token": None})])
    monkeypatch.setattr("urllib.request.urlopen", http)
    assert [i["id"] for i in vast.list_instances()] == [1, 2]
    assert "after_token=t1" in http.seen[1][1]
    assert http.seen[0][1].startswith("https://console.vast.ai/api/v1/instances?")


# --- L1: destroy, verified ---------------------------------------------------

class FakeProvider:
    """Just enough of a Provider for the state-file protocol."""
    name = "vast"

    def __init__(self, after_destroy: str = provider.GONE) -> None:
        self.after_destroy = after_destroy
        self.destroyed: list[str] = []

    def destroy(self, iid: str) -> None:
        self.destroyed.append(iid)

    def get(self, iid: str) -> JSON:
        if self.after_destroy == provider.GONE:
            raise provider.Gone(iid)
        return {"actual_status": "exited"}

    def status(self, inst: JSON) -> str:
        return self.after_destroy


def test_a_stopped_instance_is_not_counted_as_destroyed(monkeypatch: pytest.MonkeyPatch) -> None:
    """On Vast a stopped instance keeps billing its disk: only GONE is done."""
    monkeypatch.setattr(state.time, "sleep", lambda s: None)
    stays = FakeProvider(after_destroy=provider.EXITED)
    monkeypatch.setattr(provider, "active", lambda name="vast": stays)
    assert state.terminate("9", "vast", retries=3) is False
    assert stays.destroyed == ["9", "9", "9"]
    gone = FakeProvider()
    monkeypatch.setattr(provider, "active", lambda name="vast": gone)
    assert state.terminate("9", "vast") is True


def test_state_file_records_the_provider(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """An id is only ever handed to the API that issued it."""
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "s.json")
    state.track("42", "vast", 123.0)
    d = json.loads((tmp_path / "s.json").read_text())
    assert (d["provider"], d["instance_id"], d["deadline"]) == ("vast", "42", 123.0)


def test_an_unknown_provider_in_the_state_file_is_never_destroyed_blind(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "s.json")
    state.track("pod1", "runpod", 1.0)
    state._terminate_tracked()
    assert state.tracked_id() == "pod1", "the record must be KEPT, not cleared"


# --- L2: the local reaper ----------------------------------------------------

def test_reaper_is_detached_from_the_parent_session(tmp_path: Path,
                                                    monkeypatch: pytest.MonkeyPatch) -> None:
    """L2 is only a backstop if it outlives SIGKILL of the CLI."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "work" / "s.json")
    state.track("42", "vast", time.time() + 60)
    spawned: list[tuple[list[str], dict[str, object]]] = []

    class P:
        pid = 999999

    def popen(args: list[str], **k: object) -> P:
        spawned.append((args, k))
        return P()
    monkeypatch.setattr(reaper, "_popen", popen)
    monkeypatch.setattr(reaper, "REAPER_PID", tmp_path / "work" / "r.pid")
    monkeypatch.setattr(reaper, "REAPER_LOG", tmp_path / "work" / "r.log")
    reaper.ensure()
    args, kw = spawned[0]
    assert kw["start_new_session"] is True
    assert args[-3:] == ["-m", "dubadabidu.infra.remote.reaper", "42"]


def test_reaper_destroys_at_the_deadline_and_follows_a_moved_one(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "s.json")
    now = [1000.0]
    slept: list[float] = []

    class Clock:
        @staticmethod
        def time() -> float:
            return now[0]

        @staticmethod
        def sleep(s: float) -> None:
            slept.append(s)
            now[0] += s
            if len(slept) == 1:            # a --reuse run re-arms meanwhile
                state.set_deadline(1200.0)
    monkeypatch.setattr(reaper, "time", Clock)
    killed: list[str] = []
    monkeypatch.setattr(state, "_terminate_tracked",
                        lambda: (killed.append(str(state.tracked_id())), state._clear_state()))
    state.track("42", "vast", 1030.0)
    assert reaper.watch("42") == 0
    assert killed == ["42"]
    assert sum(slept) == pytest.approx(200.0), "it must honour the moved deadline"


def test_reaper_exits_when_the_instance_is_no_longer_tracked(
        tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "s.json")
    state.track("43", "vast", 1e12)
    assert reaper.watch("42") == 0


# --- L3: the on-box self-destruct ----------------------------------------------

def test_watchdog_kills_the_previous_sleeper_and_uses_only_the_instance_key() -> None:
    cmd = vast.watchdog_command(3600)
    assert f"kill \"$(cat {vast.WATCHDOG_PID})\"" in cmd
    assert cmd.index("kill") < cmd.index("nohup"), "kill the old one FIRST"
    assert f"echo $! > {vast.WATCHDOG_PID}" in cmd
    assert "sleep 3600" in cmd
    assert "$CONTAINER_API_KEY" in cmd and "VAST_API_KEY" not in cmd
    assert "-X DELETE" in cmd and "/v0/instances/$CONTAINER_ID" in cmd


def test_onstart_saves_the_instance_key_where_ssh_sessions_can_read_it() -> None:
    """CONTAINER_API_KEY is visible to onstart but not to SSH sessions, so the
    SSH-armed watchdog sources it from a root-only file."""
    s = vast.onstart_script(600)
    assert s.startswith("umask 077;")
    assert s.index(vast.SELF_FILE) < s.index("nohup")
    assert f". {vast.SELF_FILE}" in s


# --- L4: `remote status` is a hard check ----------------------------------------

def test_status_fails_on_an_untracked_instance(tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
                                              capsys: pytest.CaptureFixture[str]) -> None:
    from dubadabidu.infra.remote import diagnostics
    monkeypatch.setattr(state, "STATE_FILE", tmp_path / "s.json")
    monkeypatch.setattr(state, "RUNPOD_STATE_FILE", tmp_path / "none.json")
    insts = [{"id": 1, "actual_status": "running", "dph_total": 0.25, "gpu_name": "A4000"},
             {"id": 2, "actual_status": "exited", "dph_total": 0.3,
              "instance": {"diskHour": 0.012}, "gpu_name": "3090"}]
    monkeypatch.setattr(vast, "list_instances", lambda: insts)
    cfg = validate(yaml.safe_load(open("config.yaml", encoding="utf-8")))
    state.track("1", "vast", time.time() + 600)
    assert diagnostics.status(cfg) == 1
    out = capsys.readouterr().out
    assert "untracked instance 2" in out and "remote destroy 2" in out
    assert "$0.250/h running" in out and "$0.012/h disk" in out
    insts.pop()
    assert diagnostics.status(cfg) == 0
