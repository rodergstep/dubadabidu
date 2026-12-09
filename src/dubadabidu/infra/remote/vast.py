# SPDX-License-Identifier: AGPL-3.0-or-later
"""Vast.ai: the REST client, offer search and ranking, the create body, the
on-instance self-destruct, and VastProvider.

API reference: https://docs.vast.ai/api-reference/ (checked 2026-12-09).
Paths are mixed on purpose: everything is /api/v0 except the instance list,
which is only documented as /api/v1/instances.

Vast is a marketplace: we search offers and accept one. Price is therefore a
FILTER (dph_total <= max_price_per_hr) and a sort key, not a guess. Vast
bills three things, all set by the host: $/h while running (dph_total, which
includes the allocated disk), disk $/h that keeps billing after the container
stops, and bandwidth $/GB in both directions."""
from __future__ import annotations

import json
import logging
import os
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from dubadabidu.core.config.schema import PRICE_CAP_PER_HR, Remote
from dubadabidu.infra.remote import transport
from dubadabidu.infra.remote.provider import (EXITED, FAILED, RUNNING,
                                              STARTING, Bill, Created, Gone,
                                              Instance, ProviderError)

log = logging.getLogger("dubadabidu.remote")

BASE = "https://console.vast.ai/api"
KEY_ENV = "VAST_API_KEY"
RATE_LIMIT_RETRIES = 5           # 429s: Vast enforces a minimum interval per endpoint

JSON = dict[str, object]


class HttpError(ProviderError):
    def __init__(self, msg: str, code: int) -> None:
        super().__init__(msg)
        self.code = code


# ---------------- REST client ----------------

def _key() -> str:
    k = os.environ.get(KEY_ENV)
    if not k:
        raise SystemExit(f"{KEY_ENV} not set (add it to .env). Needed only "
                         f"for the `remote` commands.")
    return k


def _req(method: str, path: str, body: JSON | None = None,
         query: dict[str, str] | None = None) -> JSON:
    """One API call. Retries 429 (Vast sends no Retry-After, so back off
    ourselves); any other HTTP error raises HttpError with its code."""
    url = BASE + path + ("?" + urllib.parse.urlencode(query) if query else "")
    data = json.dumps(body).encode() if body is not None else None
    for attempt in range(RATE_LIMIT_RETRIES):
        req = urllib.request.Request(
            url, data=data, method=method,
            headers={"Authorization": "Bearer " + _key(),
                     "Content-Type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                txt = r.read().decode()
        except urllib.error.HTTPError as e:
            detail = e.read().decode()[:300]
            if e.code == 429 and attempt + 1 < RATE_LIMIT_RETRIES:
                time.sleep(2.0 * (attempt + 1))
                continue
            raise HttpError(f"Vast {method} {path} -> HTTP {e.code}: {detail}",
                            e.code) from e
        out = json.loads(txt) if txt.strip() else {}
        return out if isinstance(out, dict) else {"result": out}
    raise HttpError(f"Vast {method} {path} -> HTTP 429 after "
                    f"{RATE_LIMIT_RETRIES} tries", 429)


# ---------------- offers ----------------

def _num(o: JSON, key: str) -> float | None:
    v = o.get(key)
    try:
        return None if v is None else float(str(v))
    except ValueError:
        return None


def _per_gb(o: JSON, direction: str) -> float:
    """Bandwidth $/GB. The search docs name inet_<dir>_cost ($/GB); their
    example response carries internet_<dir>_cost_per_tb instead. Read either."""
    v = _num(o, f"inet_{direction}_cost")
    if v is None:
        tb = _num(o, f"internet_{direction}_cost_per_tb")
        v = None if tb is None else tb / 1000
    return v or 0.0


def offer_query(cfg: Remote) -> JSON:
    """The search body. Every cost and capability filter is sent, so the
    server never returns an offer we could not use or afford."""
    v = cfg.vast
    q: JSON = {
        "rentable": {"eq": True},
        "rented": {"eq": False},
        "type": "ondemand",                       # no bid/interruptible boxes
        "num_gpus": {"eq": 1},
        # MB in the REST API. 1000, not 1024: a 16 GB card reports ~16300 MB.
        "gpu_ram": {"gte": float(v.min_gpu_ram_gb) * 1000},
        "cuda_max_good": {"gte": float(v.min_cuda)},
        "compute_cap": {"gte": v.min_compute_cap},
        "disk_space": {"gte": cfg.disk_gb},
        # prices the offer WITH this disk, so dph_total is GPU + disk
        "allocated_storage": cfg.disk_gb,
        "reliability": {"gte": v.min_reliability},
        "inet_down": {"gte": v.min_inet_down_mbps},
        "inet_down_cost": {"lte": v.max_inet_cost_per_gb},
        "inet_up_cost": {"lte": v.max_inet_cost_per_gb},
        # direct SSH: the proxy route is far too slow for the rsyncs
        "direct_port_count": {"gte": 1},
        "dph_total": {"lte": float(cfg.max_price_per_hr)},
        "order": [["dph_total", "asc"]],
        "limit": v.offer_limit,
    }
    if v.verified_only:
        q["verified"] = {"eq": True}
    return q


@dataclass(frozen=True)
class Offer:
    id: str
    machine: str
    gpu: str
    dph_total: float
    storage_per_hr: float
    inet_down_per_gb: float
    inet_up_per_gb: float
    effective_per_hr: float      # dph_total + expected bandwidth bill / est_hours
    cuda: float
    compute_cap: int


def _storage_per_hr(o: JSON, disk_gb: int) -> float:
    """Disk $/h. Offers state storage_cost in $/GB/month (search docs)."""
    month = _num(o, "storage_cost") or 0.0
    return month * disk_gb / 730


def rank(raw: list[JSON], cfg: Remote) -> list[Offer]:
    """Cheapest EFFECTIVE price first. The server already filtered; this
    re-checks the price cap and the CUDA floor locally, because a filter
    that silently stops applying would put us on an expensive or unusable
    card with nothing else to notice."""
    v = cfg.vast
    cap = min(float(cfg.max_price_per_hr), PRICE_CAP_PER_HR)
    out: list[Offer] = []
    for o in raw:
        dph = _num(o, "dph_total")
        cuda = _num(o, "cuda_max_good") or 0.0
        cc = int(_num(o, "compute_cap") or 0)
        if (dph is None or dph > cap or cuda < float(v.min_cuda)
                or cc < v.min_compute_cap or o.get("id") is None):
            continue
        down, up = _per_gb(o, "down"), _per_gb(o, "up")
        bw = float(v.est_download_gb) * down + float(v.est_upload_gb) * up
        out.append(Offer(
            id=str(o["id"]), machine=str(o.get("machine_id") or ""),
            gpu=str(o.get("gpu_name") or "?"), dph_total=dph,
            storage_per_hr=_storage_per_hr(o, cfg.disk_gb),
            inet_down_per_gb=down, inet_up_per_gb=up,
            effective_per_hr=dph + bw / max(float(v.est_hours), 0.1), cuda=cuda,
            compute_cap=cc))
    return sorted(out, key=lambda x: (x.effective_per_hr, x.dph_total))


def search(cfg: Remote) -> list[Offer]:
    r = _req("POST", "/v0/bundles/", offer_query(cfg))
    raw = r.get("offers")
    return rank([o for o in raw if isinstance(o, dict)]
                if isinstance(raw, list) else [], cfg)


# ---------------- on-instance self-destruct (kill layer L3) ----------------
#
# Vast has no server-side TTL or scheduled destroy. What it does have is a
# per-instance key, CONTAINER_API_KEY, injected into every instance together
# with CONTAINER_ID, that can start, stop or destroy THAT instance only. So
# the box can delete itself without our account key ever reaching it.
# Those variables are visible to the onstart script but not to SSH sessions,
# so onstart copies them to a root-only file the SSH-armed watchdog sources.

SELF_FILE = "/root/.dubadabidu_self"
WATCHDOG_PID = "/tmp/dubadabidu_watchdog.pid"


def watchdog_command(seconds: float) -> str:
    """Arm (or RE-arm) the on-box self-destruct `seconds` from now.

    Re-armable, and that is load-bearing for --reuse: every run recomputes
    its own deadline, so the previous sleeper (its pid parked at
    WATCHDOG_PID) is killed before a new one starts. `kill` targets the
    `sh -c` parent, so the pending DELETE never runs even though the orphaned
    `sleep` lives out its timer.

    The DELETE is retried; if it never succeeds, `kill -9 -1` stops every
    process in the container. That ends the work but NOT the billing, so it
    is a last resort, and the local reaper and `remote status` still apply."""
    secs = max(60, int(seconds))
    delete = (f"curl -fsS -m 30 -X DELETE -H \"Authorization: Bearer "
              f"$CONTAINER_API_KEY\" {BASE}/v0/instances/$CONTAINER_ID")
    return (f"[ -f {WATCHDOG_PID} ] && kill \"$(cat {WATCHDOG_PID})\" 2>/dev/null; "
            f"nohup sh -c 'sleep {secs}; . {SELF_FILE}; "
            f"for i in 1 2 3 4 5; do {delete} && exit 0; sleep 20; done; "
            f"kill -9 -1' </dev/null >/tmp/watchdog.log 2>&1 & "
            f"echo $! > {WATCHDOG_PID}")


def onstart_script(seconds: float) -> str:
    """Runs at container start (before any SSH): saves the per-instance key
    for the watchdog and arms it, so even a client that dies between create
    and SSH leaves a box that deletes itself."""
    return (f"umask 077; printf 'export CONTAINER_API_KEY=%s CONTAINER_ID=%s\\n' "
            f"\"$CONTAINER_API_KEY\" \"$CONTAINER_ID\" > {SELF_FILE}; "
            + watchdog_command(seconds))


def create_body(cfg: Remote, halt_after_s: float) -> JSON:
    """PUT /asks/{offer} body. No env and no secrets: TRANSLATE_API_KEY is
    exported inline over SSH at task time, and the account key stays local."""
    return {"image": cfg.image, "disk": cfg.disk_gb, "runtype": "ssh_direct",
            "label": cfg.name, "onstart": onstart_script(halt_after_s),
            "cancel_unavail": True, "target_state": "running"}


def create(cfg: Remote, avoid: frozenset[str], halt_after_s: float) -> Created:
    """Search, then accept the cheapest offer that is still there.

    A stale offer answers 404/410 (cancel_unavail): try the next one. When
    none of the top offer_attempts can be rented, wait and search again —
    renting nothing costs nothing."""
    v = cfg.vast
    give_up = time.time() + float(cfg.capacity_wait_min) * 60
    every = float(cfg.capacity_retry_s)
    last = "no offer matched the filters"
    sweep = 0
    while True:
        sweep += 1
        offers = [o for o in search(cfg) if o.machine not in avoid]
        for o in offers[:v.offer_attempts]:
            if o.dph_total > PRICE_CAP_PER_HR:          # rank() already drops these
                raise ProviderError(f"offer {o.id} at ${o.dph_total}/h is over the cap")
            try:
                r = _req("PUT", f"/v0/asks/{o.id}/", create_body(cfg, halt_after_s))
            except HttpError as e:
                if e.code in (404, 410):
                    log.info("offer %s (%s) is gone: %s", o.id, o.gpu, str(e)[:160])
                    last = str(e)
                    continue
                raise
            # THE id to persist and later DELETE is new_contract (the
            # instance), NOT the offer id we PUT to: destroying an offer id
            # does nothing and the instance bills until someone notices.
            iid = r.get("new_contract")
            if not iid:
                raise ProviderError(f"no new_contract in create response: {str(r)[:200]}")
            return Created(id=str(iid), pool=o.machine, gpu=o.gpu,
                           price_per_hr=o.dph_total, storage_per_hr=o.storage_per_hr,
                           inet_down_per_gb=o.inet_down_per_gb,
                           inet_up_per_gb=o.inet_up_per_gb)
        if time.time() + every > give_up:
            break
        log.warning("no rentable offer at <= $%.2f/h (search %d) — searching "
                    "again in %.0f s (gives up in %.0f min)", cfg.max_price_per_hr,
                    sweep, every, (give_up - time.time()) / 60)
        time.sleep(every)
    raise ProviderError(f"no Vast offer could be rented at <= "
                        f"${cfg.max_price_per_hr}/h: {last}")


# ---------------- instance objects ----------------

def get_instance(iid: str) -> Instance:
    try:
        r = _req("GET", f"/v0/instances/{iid}")
    except HttpError as e:
        if e.code == 404:
            raise Gone(str(e)) from e
        raise
    inst = r.get("instances")
    if isinstance(inst, list):
        inst = inst[0] if inst else None
    if not isinstance(inst, dict) or not inst:
        raise Gone(f"Vast instance {iid} not found")
    return inst


def list_instances() -> list[Instance]:
    """Every instance on the account (v1, keyset pagination, 25 per page)."""
    out: list[Instance] = []
    token: str | None = None
    while True:
        q = {"limit": "25"}
        if token:
            q["after_token"] = token
        page = _req("GET", "/v1/instances", query=q)
        rows = page.get("instances")
        if isinstance(rows, list):
            out.extend(x for x in rows if isinstance(x, dict))
        nxt = page.get("next_token")
        if not nxt:
            return out
        token = str(nxt)


def ssh_target(inst: Instance) -> tuple[str, int] | None:
    """(public_ip, host_port) of the DIRECT mapping of port 22, else None.
    Never raises on an unexpected shape: a crash here once leaked a box."""
    ip = str(inst.get("public_ipaddr") or "").strip()
    ports = inst.get("ports")
    if not ip or not isinstance(ports, dict):
        return None
    m = ports.get("22/tcp")
    if not isinstance(m, list):
        return None
    for b in m:
        if isinstance(b, dict) and b.get("HostPort"):
            try:
                return ip, int(str(b["HostPort"]))
            except ValueError:
                continue
    return None


def status(inst: Instance) -> str:
    a = str(inst.get("actual_status") or "").lower()
    if a == "running":
        return RUNNING
    if a in ("exited", "stopped"):
        return EXITED
    if a == "offline" or str(inst.get("status_msg") or "").lower().startswith("error"):
        return FAILED
    return STARTING                     # null, created, loading, scheduling, unknown


def bill(inst: Instance) -> Bill:
    """dph_total while running (it includes the disk); the disk alone after a
    stop, from the instance's own cost breakdown when the API gives one."""
    disk: float | None = None
    for k in ("instance", "search"):
        part = inst.get(k)
        if isinstance(part, dict) and _num(part, "diskHour") is not None:
            disk = _num(part, "diskHour")
            break
    return Bill(running_per_hr=_num(inst, "dph_total"), stopped_per_hr=disk)


def authorize_ssh(cfg: Remote, iid: str) -> None:
    """Attach the PUBLIC half of our key to the instance (Docker instances
    accept keys after create), so SSH does not depend on account settings."""
    pub = Path(str(cfg.ssh_key) + ".pub").expanduser()
    if not pub.exists():
        log.warning("%s missing — SSH works only if the account has a key", pub)
        return
    _req("POST", f"/v0/instances/{iid}/ssh",
         {"ssh_key": pub.read_text(encoding="utf-8").strip()})


class VastProvider:
    name = "vast"
    key_env = KEY_ENV

    def create(self, cfg: Remote, avoid: frozenset[str],
               halt_after_s: float) -> Created:
        return create(cfg, avoid, halt_after_s)

    def authorize_ssh(self, cfg: Remote, iid: str) -> None:
        authorize_ssh(cfg, iid)

    def get(self, iid: str) -> Instance:
        return get_instance(iid)

    def destroy(self, iid: str) -> None:
        try:
            _req("DELETE", f"/v0/instances/{iid}")
        except HttpError as e:
            if e.code == 404:
                raise Gone(str(e)) from e
            raise

    def list_all(self) -> list[Instance]:
        return list_instances()

    def instance_id(self, inst: Instance) -> str:
        return str(inst.get("id") or "")

    def label(self, inst: Instance) -> str:
        return f"{inst.get('gpu_name') or '?'} {inst.get('label') or ''}".strip()

    def status(self, inst: Instance) -> str:
        return status(inst)

    def container_started(self, inst: Instance) -> bool:
        return status(inst) == RUNNING

    def ssh_target(self, inst: Instance) -> tuple[str, int] | None:
        return ssh_target(inst)

    def bill(self, inst: Instance) -> Bill:
        return bill(inst)

    def vcpu(self, inst: Instance) -> float | None:
        return _num(inst, "cpu_cores_effective")

    def ram_gb(self, inst: Instance) -> float | None:
        mb = _num(inst, "cpu_ram")
        return None if mb is None else round(mb / 1024, 1)

    def arm_watchdog(self, cfg: Remote, host: str, port: int,
                     seconds: float) -> None:
        try:
            transport.ssh_exec(cfg, host, port, watchdog_command(seconds), timeout=30)
            log.info("on-box self-destruct re-armed (~%.0f min)", max(60, seconds) / 60)
        except Exception as e:      # noqa: BLE001 — onstart's watchdog still stands
            log.warning("could not re-arm the on-box watchdog (%s) — the onstart "
                        "one and the local reaper still apply", e)
