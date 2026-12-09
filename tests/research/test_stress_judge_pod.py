# SPDX-License-Identifier: AGPL-3.0-or-later
"""The pod-side server switch, run locally with a stand-in server.

Pins the 2026-12-09 failure: stopping the old server by NAME matched the
command line doing the stopping and killed it, so no arm ever started."""
import subprocess
import time
from pathlib import Path

from research.stress_judge_pod import _serve_cmd, _status_cmd


def _sh(cmd: str) -> str:
    return subprocess.run(["bash", "-c", cmd], capture_output=True, text=True,
                          timeout=60).stdout.strip()


def _alive(pid: str) -> bool:
    return _sh(f"kill -0 {pid} 2>/dev/null && echo y") == "y"


def test_switching_servers_stops_the_old_one_and_starts_the_next(tmp_path: Path) -> None:
    fake = tmp_path / "server.sh"
    fake.write_text("#!/bin/sh\necho \"serving $*\"\nexec sleep 120\n", encoding="utf-8")
    fake.chmod(0o755)
    pidfile, log = tmp_path / "pid", tmp_path / "log"
    kw = {"server": str(fake), "pidfile": str(pidfile), "logfile": str(log)}

    assert _sh(_serve_cmd("modelA", [], **kw)) == "started"
    time.sleep(0.5)
    a = pidfile.read_text().strip()
    assert _alive(a)
    assert _sh(_status_cmd(str(pidfile))) == "WAIT"      # alive, no HTTP yet

    assert _sh(_serve_cmd("modelB", ["--reasoning-parser", "qwen3"], **kw)) == "started"
    time.sleep(0.5)
    b = pidfile.read_text().strip()
    assert b != a and not _alive(a) and _alive(b)
    assert "serving modelB" in log.read_text() and "qwen3" in log.read_text()

    _sh(f"kill {b}")
    time.sleep(0.5)
    assert _sh(_status_cmd(str(pidfile))) == "DEAD"
