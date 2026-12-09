# SPDX-License-Identifier: AGPL-3.0-or-later
"""The state-file protocol: what must be killed is what the state file
says, not a return value (see orchestrator's SAFETY notes).

The file records the provider, the instance id and the deadline. The
provider is there so an id is only ever handed to the API that issued it;
the deadline is what the detached local reaper (reaper.py) enforces."""
from __future__ import annotations
import json
import logging
import time
from pathlib import Path

from dubadabidu.infra.remote import provider

log = logging.getLogger("dubadabidu.remote")


STATE_FILE = Path("work/.remote_active.json")
# Written by the RunPod code this project used until 2026-12-09. Never read
# for termination (no RunPod client exists any more); `remote status` and
# doctor only warn while it is present, since its pod may still be billing.
RUNPOD_STATE_FILE = Path("work/.runpod_active.json")

State = dict[str, object]


def terminate(iid: str, provider_name: str, retries: int = 6) -> bool:
    """DESTROY the instance and CONFIRM it is gone. Returns True only when
    the provider says the instance no longer exists. This is the one call
    that must not fail silently — a dropped destroy leaks a billing box — so
    it retries and then GETs the instance to check. A stopped instance is
    NOT gone: on Vast its disk keeps billing until it is destroyed."""
    p = provider.active(provider_name)
    for attempt in range(retries):
        try:
            p.destroy(iid)
        except provider.Gone:
            log.info("instance %s already absent", iid)
            return True
        except provider.ProviderError as e:
            log.warning("destroy %s attempt %d/%d failed: %s",
                        iid, attempt + 1, retries, e)
            time.sleep(5)
            continue
        try:
            st = p.status(p.get(iid))
        except provider.Gone:
            log.info("destroyed instance %s (confirmed)", iid)
            return True
        except provider.ProviderError as e:
            st = f"unverified ({e})"
        if st == provider.GONE:
            log.info("destroyed instance %s", iid)
            return True
        log.warning("instance %s still %s after destroy; retrying", iid, st)
        time.sleep(5)
    return False


# ---------------- state file (leak protection) ----------------

def read() -> State | None:
    try:
        d = json.loads(STATE_FILE.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return d if isinstance(d, dict) else None


def _save_state(d: State) -> None:
    STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    STATE_FILE.write_text(json.dumps(d, indent=2), encoding="utf-8")


def track(iid: str, provider_name: str, deadline: float, **extra: object) -> None:
    """Persist the instance the instant it exists, BEFORE anything else."""
    _save_state({"provider": provider_name, "instance_id": iid,
                 "created_at": time.time(), "deadline": deadline, **extra})


def set_deadline(deadline: float, **extra: object) -> None:
    """Move the tracked instance's deadline (re-arm). The reaper re-reads it."""
    d = read()
    if d and d.get("instance_id"):
        d.update({"deadline": deadline, **extra})
        _save_state(d)


def tracked_id() -> str | None:
    d = read()
    iid = d.get("instance_id") if d else None
    return str(iid) if iid else None


def _held_instance() -> str | None:
    """Instance id the state file marks as held for a hotfix, else None."""
    d = read()
    return tracked_id() if d and d.get("held_for_hotfix") else None


def _clear_state() -> None:
    STATE_FILE.unlink(missing_ok=True)


def _terminate_tracked() -> None:
    """THE single cleanup path: destroy + clear whatever instance the state
    file records. Idempotent and crash-safe — because the id is persisted on
    create, this cleans up even when provisioning dies mid-flight (a local
    variable is useless then). Every finally block, the orphan sweep and the
    reaper call this, so termination never depends on a return value."""
    if not STATE_FILE.exists():
        return
    d = read()
    iid = tracked_id()
    if not d or not iid:
        _clear_state()
        return
    name = str(d.get("provider") or "")
    try:
        provider.active(name)
    except SystemExit:
        log.error("state file tracks instance %s on provider %r, which this "
                  "code cannot reach — destroy it in that provider's console, "
                  "then delete %s", iid, name, STATE_FILE)
        return
    # Clear the state file ONLY when termination is confirmed. If it failed,
    # KEEP the id so the next `remote` call (or `remote kill`) retries —
    # clearing it here would erase the only record of a billing instance.
    if terminate(iid, name):
        _clear_state()
    else:
        log.error("could NOT confirm destruction of %s — state file KEPT for "
                  "retry. Run `dubadabidu remote kill` or destroy it in the "
                  "%s console.", iid, name)


def sweep_orphans() -> None:
    """Clean up an instance left in the state file by a prior run. Called at
    the start of every `remote` command and exposed as `remote kill`."""
    if STATE_FILE.exists():
        log.warning("state file present — destroying the tracked instance "
                    "before start")
    _terminate_tracked()


def _live_instance() -> tuple[str, str, int] | None:
    """(instance_id, host, port) for the tracked instance when it is still up
    and reachable, else None. Used by --reuse to attach to an instance a
    previous --keep-alive run left running, instead of paying another
    bootstrap.

    Deliberately conservative: any doubt (no state file, API error, not
    RUNNING, no SSH mapping) returns None and the caller provisions fresh.
    Reusing a half-dead box would be worse than paying for a new one."""
    d = read()
    iid = tracked_id()
    if not d or not iid:
        return None
    try:
        p = provider.active(str(d.get("provider") or ""))
        inst = p.get(iid)
        st = p.status(inst)
        if st != provider.RUNNING:
            log.info("state-file instance %s is %s, not RUNNING", iid, st)
            return None
        target = p.ssh_target(inst)
        if not target:
            return None
        return iid, target[0], target[1]
    except (provider.ProviderError, SystemExit) as e:
        log.info("could not reuse the state-file instance (%s)", e)
        return None
