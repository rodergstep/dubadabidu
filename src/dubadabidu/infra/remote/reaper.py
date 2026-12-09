# SPDX-License-Identifier: AGPL-3.0-or-later
"""Kill layer L2: a detached LOCAL process that destroys the tracked
instance at its deadline.

Vast has no server-side self-destruct, so this is what covers the CLI dying
(SIGKILL, Ctrl-C twice, the terminal closing) before its finally block runs.
It is started in its own session, so it outlives the CLI and the shell that
started it. It does NOT outlive the laptop shutting down — the on-box
watchdog (vast.watchdog_command) and `remote status` cover that.

It holds no state of its own: every minute it re-reads the state file. A
cleared file, or one tracking a different instance, means the normal path
already cleaned up and it exits. A moved deadline (re-arm on --reuse, the
hotfix hold) is simply the new deadline."""
from __future__ import annotations

import logging
import os
import subprocess
import sys
import time
from pathlib import Path

from dubadabidu.infra.remote import state

log = logging.getLogger("dubadabidu.remote")

REAPER_LOG = Path("work/.reaper.log")
REAPER_PID = Path("work/.reaper.pid")
POLL_S = 60.0

_popen = subprocess.Popen        # the one process-spawning seam (tests replace it)


def _running_for(iid: str) -> bool:
    """Is a reaper for THIS instance already alive?"""
    try:
        pid_s, who = REAPER_PID.read_text(encoding="utf-8").split()
        if who != iid:
            return False
        os.kill(int(pid_s), 0)
        return True
    except (OSError, ValueError):
        return False


def ensure() -> None:
    """Start a reaper for the tracked instance unless one already runs.
    Called after every state change that sets a deadline."""
    iid = state.tracked_id()
    if not iid or _running_for(iid):
        return
    REAPER_LOG.parent.mkdir(parents=True, exist_ok=True)
    with open(REAPER_LOG, "a", encoding="utf-8") as out:
        proc = _popen([sys.executable, "-m", "dubadabidu.infra.remote.reaper", iid],
                      cwd=os.getcwd(), env=dict(os.environ),
                      stdin=subprocess.DEVNULL, stdout=out, stderr=subprocess.STDOUT,
                      start_new_session=True)
    REAPER_PID.write_text(f"{proc.pid} {iid}", encoding="utf-8")
    log.info("local reaper %d armed for instance %s (log: %s)",
             proc.pid, iid, REAPER_LOG)


def watch(iid: str) -> int:
    """Sleep to the state file's deadline, then destroy. Exit when the
    instance is no longer the tracked one."""
    while True:
        d = state.read()
        if not d or str(d.get("instance_id")) != iid:
            log.info("instance %s no longer tracked — reaper exits", iid)
            return 0
        left = float(str(d.get("deadline") or 0)) - time.time()
        if left > 0:
            time.sleep(min(POLL_S, left))
            continue
        log.warning("deadline passed for instance %s — destroying it", iid)
        state._terminate_tracked()
        if state.tracked_id() != iid:
            return 0
        time.sleep(POLL_S)          # destroy unconfirmed: the file was kept, retry


def main(argv: list[str]) -> int:
    logging.basicConfig(level=logging.INFO,
                        format="%(asctime)s reaper %(levelname)s %(message)s")
    if len(argv) != 1:
        print("usage: python -m dubadabidu.infra.remote.reaper <instance_id>")
        return 2
    return watch(argv[0])


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
