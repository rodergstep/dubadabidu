# SPDX-License-Identifier: AGPL-3.0-or-later
"""The seam between the provider-neutral lifecycle (orchestrator, state,
reaper, diagnostics) and one GPU rental provider. Everything above this file
speaks the neutral vocabulary below; a provider module translates its API
into it."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from dubadabidu.core.config.schema import Remote

Instance = dict[str, object]     # the provider's instance object, as its API returns it

# Neutral instance states every provider maps its own strings onto.
STARTING = "STARTING"            # accepted, image pulling, container not up yet
RUNNING = "RUNNING"              # container up (billing at the full rate)
EXITED = "EXITED"                # container stopped; the instance may still bill
FAILED = "FAILED"                # the provider reports an error for it
GONE = "GONE"                    # destroyed: nothing bills any more


class ProviderError(RuntimeError):
    """An API call failed."""


class Gone(ProviderError):
    """The instance does not exist (destroyed, or never did)."""


class NoDirectSsh(RuntimeError):
    """The host gave the instance no public SSH mapping — a property of the
    HOST, so the remedy is a different host, not a longer wait. `pool` names
    what to avoid next time."""

    def __init__(self, msg: str, pool: str = "") -> None:
        super().__init__(msg)
        self.pool = pool


@dataclass(frozen=True)
class Created:
    """What create() rented. The id is persisted to the state file BEFORE
    anything else happens, so it must be the id destroy() takes."""
    id: str
    pool: str                    # host/pool key, for NoDirectSsh avoidance
    gpu: str                     # card name, logged next to the price
    price_per_hr: float          # $/h billed while running (GPU + disk)
    storage_per_hr: float        # $/h billed even when stopped (disk)
    inet_down_per_gb: float      # $/GB into the instance
    inet_up_per_gb: float        # $/GB out of the instance


@dataclass(frozen=True)
class Bill:
    """What an instance bills right now, from its own API object."""
    running_per_hr: float | None     # $/h while running
    stopped_per_hr: float | None     # $/h after it stops (storage)


class Provider(Protocol):
    name: str                    # "vast" — recorded in the state file
    key_env: str                 # read locally, NEVER sent to the instance

    def create(self, cfg: Remote, avoid: frozenset[str],
               halt_after_s: float) -> Created: ...
    def authorize_ssh(self, cfg: Remote, iid: str) -> None: ...
    def get(self, iid: str) -> Instance: ...          # raises Gone
    def destroy(self, iid: str) -> None: ...          # raises Gone / ProviderError
    def list_all(self) -> list[Instance]: ...
    def instance_id(self, inst: Instance) -> str: ...
    def label(self, inst: Instance) -> str: ...
    def status(self, inst: Instance) -> str: ...      # one of the states above
    def container_started(self, inst: Instance) -> bool: ...
    def ssh_target(self, inst: Instance) -> tuple[str, int] | None: ...
    def bill(self, inst: Instance) -> Bill: ...
    def vcpu(self, inst: Instance) -> float | None: ...
    def ram_gb(self, inst: Instance) -> float | None: ...
    def arm_watchdog(self, cfg: Remote, host: str, port: int,
                     seconds: float) -> None: ...


def active(name: str = "vast") -> Provider:
    """The provider for `remote.provider` (or a state file's `provider`)."""
    if name == "vast":
        from dubadabidu.infra.remote.vast import VastProvider
        return VastProvider()
    raise SystemExit(f"unknown remote provider {name!r} (known: vast)")
