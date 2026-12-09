# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every arm of the open stress-judge gate on ONE pod, then terminate it.

Batched on purpose (owner, 2026-12-09: "initialize one, do all tests"): a pod
bootstrap costs more than an extra arm. In order:
  1. install vLLM + Silero into one venv on the pod
  2. Silero control clips (models.silero.ai is reachable from the pod)
  3. arm A  Qwen3-Omni-30B-A3B-Instruct  (the pre-registered judge)
  4. arm B  Qwen3-Omni-30B-A3B-Thinking  (separately recorded; downloaded while
            A runs). Two models were tried, so a PASS needs p < 0.025 (Bonferroni)
Each arm is served by vLLM on the pod and judged from this Mac through an SSH
tunnel by research.stress_judge, so the scoring code and the labels never move.
The pod is terminated in `finally`, and a pod-side watchdog removes it at the
budget deadline even if this process dies.

  python -m research.stress_judge_pod --budget 5
"""
from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import time
from pathlib import Path

from dubadabidu.core.config.loader import load as load_config
from dubadabidu.core.config.schema import Runpod, derive
from dubadabidu.infra.remote import provider, state, transport
from dubadabidu.infra.remote.orchestrator import _deadline, provision
from research.stress_judge import _load_env

log = logging.getLogger("dubadabidu.stress_judge_pod")

ARMS: list[tuple[str, str, list[str], bool]] = [
    # (label, model id, extra vllm args, json mode)
    ("instruct", "Qwen/Qwen3-Omni-30B-A3B-Instruct", [], True),
    ("thinking", "Qwen/Qwen3-Omni-30B-A3B-Thinking", ["--reasoning-parser", "qwen3"], False),
]
# 80-96 GB cards, cheapest first (SECURE catalog prices 2026-12-09)
GPUS = ["NVIDIA RTX PRO 6000 Blackwell Max-Q Workstation Edition",
        "NVIDIA A100 80GB PCIe", "NVIDIA A100-SXM4-80GB",
        "NVIDIA RTX PRO 6000 Blackwell Server Edition",
        "NVIDIA RTX PRO 6000 Blackwell Workstation Edition"]
PORT = 8901
RD = "/root/sj"
PY = "/root/vv/bin/python"
LOCAL_CACHE = Path("work/.stress_judge")

SETUP = f"""set -euo pipefail
cd {RD}
export HF_HOME=/root/hf
python3 -m pip install -q --break-system-packages uv
python3 -m uv venv /root/vv --python 3.12 -q
python3 -m uv pip install -q --python {PY} 'vllm[audio]' silero soundfile
{PY} -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"
{PY} silero_batch.py control_texts.json silero || echo 'SILERO FAILED'
{PY} -c "from huggingface_hub import snapshot_download as d; print('weights', d('{ARMS[0][1]}'))"
nohup sh -c "{PY} -c \\"from huggingface_hub import snapshot_download as d; d('{ARMS[1][1]}')\\" && touch /root/dlB.done" < /dev/null > /root/dlB.log 2>&1 &
touch /root/setup.done
echo SETUP-OK
"""


PIDFILE = "/root/serve.pid"
SERVE_LOG = "/root/serve.log"


def _serve_cmd(model: str, extra: list[str], server: str = "/root/vv/bin/vllm serve",
               pidfile: str = PIDFILE, logfile: str = SERVE_LOG) -> str:
    """Stop the previous server BY PID, wait for it to exit, start the next.
    Never by name: on 2026-12-09 `pkill -f 'vllm serve'` matched this very
    command line (it contains the words) and killed the shell before the
    server started, failing both arms in seconds."""
    args = " ".join([f"--port {PORT}", "--host 127.0.0.1", "--max-model-len 16384",
                     "--gpu-memory-utilization 0.90",
                     "--limit-mm-per-prompt '{\"audio\":1,\"image\":0,\"video\":0}'", *extra])
    return (f"if [ -f {pidfile} ]; then old=$(cat {pidfile}); kill $old 2>/dev/null; "
            f"for i in $(seq 60); do kill -0 $old 2>/dev/null || break; sleep 2; done; "
            f"kill -9 $old 2>/dev/null; sleep 5; fi; "
            f"export HF_HOME=/root/hf; "
            f"nohup {server} {model} {args} < /dev/null > {logfile} 2>&1 & "
            f"echo $! > {pidfile}; echo started")


def _status_cmd(pidfile: str = PIDFILE) -> str:
    return (f"curl -sf localhost:{PORT}/v1/models >/dev/null && echo READY || "
            f"(kill -0 $(cat {pidfile} 2>/dev/null) 2>/dev/null && echo WAIT || echo DEAD)")


def _wait_ready(rp: Runpod, host: str, port: int, until: float) -> bool:
    while time.time() < until:
        out = transport.ssh_capture(rp, host, port, _status_cmd())
        if "READY" in out:
            return True
        if "DEAD" in out:
            print(transport.ssh_capture(rp, host, port, f"tail -40 {SERVE_LOG}"))
            return False
        time.sleep(20)
    return False


def _run_arm(rp: Runpod, host: str, port: int, label: str, model: str,
             extra: list[str], json_mode: bool, until: float) -> int:
    print(f"\n=== arm {label}: {model}", flush=True)
    if label != ARMS[0][0]:
        while time.time() < until and "yes" not in transport.ssh_capture(
                rp, host, port, "test -f /root/dlB.done && echo yes || echo no"):
            time.sleep(20)
    transport.ssh_exec(rp, host, port, _serve_cmd(model, extra), timeout=60)
    if not _wait_ready(rp, host, port, until):
        if extra:                                   # e.g. an unknown reasoning parser
            print(f"arm {label}: retrying without {extra}", flush=True)
            transport.ssh_exec(rp, host, port, _serve_cmd(model, []), timeout=60)
            if not _wait_ready(rp, host, port, until):
                return 1
        else:
            return 1
    ssh = transport._ssh_base(rp, host, port)
    tunnel = subprocess.Popen(ssh[:-1] + ["-N", "-L", f"{PORT}:127.0.0.1:{PORT}", ssh[-1]])
    try:
        time.sleep(5)
        cmd = [sys.executable, "-m", "research.stress_judge", "--model", model,
               "--base-url", f"http://127.0.0.1:{PORT}/v1",
               "--out", f"ledger/stress_judge_validation_{label}.json"]
        if not json_mode:
            cmd.append("--no-json-mode")
        return subprocess.run(cmd, timeout=max(60, int(until - time.time()))).returncode
    finally:
        tunnel.terminate()


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--budget", type=float, default=5.0, help="hard USD cap")
    ap.add_argument("--attach", metavar="POD_ID",
                    help="rejoin a held pod; setup is skipped if it completed there")
    ap.add_argument("--hold-min", type=float, default=15.0,
                    help="if an arm fails, keep the pod this long for a fix + --attach")
    a = ap.parse_args()
    _load_env()               # RUNPOD_API_KEY; the CLI's .env contract

    root = Path(".")
    cfg = load_config(root, root / "config.yaml", ["config.gpu.yaml"])
    rp = derive(cfg.runpod, name="dubadabidu-stress-judge", gpu_type_ids=GPUS,
                container_disk_gb=200, assumed_price_per_hr=2.79, max_runtime_hours=2.0)
    deadline = _deadline(rp, a.budget)

    texts = LOCAL_CACHE / "control_texts.json"
    LOCAL_CACHE.mkdir(parents=True, exist_ok=True)
    subprocess.run([sys.executable, "-m", "research.stress_judge",
                    "--export-control-texts", str(texts)], check=True)

    if a.attach:
        pid = a.attach
        target = provider.active().ssh_target(provider.active().get(pid))
        if not target:
            raise SystemExit(f"pod {pid} has no SSH target (gone?)")
        host, port = target
    else:
        pid, host, port = provision(rp, deadline)
    t0 = time.time()
    results: dict[str, int] = {}
    hold = False
    try:
        provider.active().arm_watchdog(rp, host, port, deadline - time.time())
        if "yes" in transport.ssh_capture(rp, host, port,
                                          "test -f /root/setup.done && echo yes || echo no"):
            print("setup already done on this pod", flush=True)
        else:
            _setup(rp, host, port, texts, deadline)
        for label, model, extra, json_mode in ARMS:
            results[label] = _run_arm(rp, host, port, label, model, extra, json_mode, deadline)
        hold = any(results.values())
    except Exception as e:
        print(f"FAILED: {type(e).__name__}: {e}", flush=True)
        hold = True
    finally:
        if hold and a.hold_min > 0 and time.time() + a.hold_min * 60 < deadline:
            print(f"HOLD: pod {pid} kept {a.hold_min:.0f} min; fix, then kill this process "
                  f"(kill -9) and rerun with --attach {pid}", flush=True)
            time.sleep(a.hold_min * 60)
        ok = state.terminate_pod(pid)
        state._clear_state() if ok else None
        print(f"\npod {pid} terminated={ok}; {(time.time() - t0) / 60:.1f} min this session",
              flush=True)
    print(json.dumps({"arms": results}))
    return 0 if ok else 2


def _setup(rp: Runpod, host: str, port: int, texts: Path, deadline: float) -> None:
    transport.ssh_exec(rp, host, port, f"mkdir -p {RD}", timeout=60)
    transport.rsync(rp, port, "research/silero_batch.py", f"root@{host}:{RD}/")
    transport.rsync(rp, port, str(texts), f"root@{host}:{RD}/control_texts.json")
    setup = LOCAL_CACHE / "setup.sh"
    setup.write_text(SETUP, encoding="utf-8")
    transport.rsync(rp, port, str(setup), f"root@{host}:{RD}/setup.sh")
    if transport.ssh_exec(rp, host, port, f"bash {RD}/setup.sh",
                          timeout=int(deadline - time.time())) != 0:
        raise RuntimeError("pod setup failed")
    transport.rsync(rp, port, f"root@{host}:{RD}/silero/", str(LOCAL_CACHE / "silero") + "/",
                    check=False)


if __name__ == "__main__":
    raise SystemExit(main())
