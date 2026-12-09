# SPDX-License-Identifier: AGPL-3.0-or-later
"""Every open-voice arm on ONE cheap pod, then terminate it.

Owner's rules (2026-12-09): one pod for all tests, and never above $0.70/h.
The GPU list is config.gpu.yaml's (24 GB class, cheapest first); the REAL
price is read once SSH is up, and a pod above the cap is terminated before
anything is installed.

On the pod, each arm gets its own venv (their pins conflict) and runs under a
time limit; a failing arm is logged and the next one starts:
  1. ESpeech-TTS-1 RL-V2   ru
  2. mova-tts              uk   (needs the gated NeuCodec weights, copied from
                                 this Mac's Hugging Face cache: no token on the pod)
  3. ZONOS3-Mini           ru + uk   (heaviest install, so last)
The clips come back to work/.voice_bakeoff/out/, then the pod is terminated
and the blind pages are built here (research.voice_bakeoff ingest).

  python -m research.voice_bakeoff_pod --check     # what would run; no pod
  python -m research.voice_bakeoff_pod --budget 1
"""
from __future__ import annotations

import argparse
import logging
import subprocess
import sys
import time
from pathlib import Path

from dubadabidu.core.config.loader import load as load_config
from dubadabidu.core.config.schema import derive
from dubadabidu.infra.remote import provider, state, transport
from dubadabidu.infra.remote.orchestrator import _deadline, provision
from research.stress_judge import _load_env
from research.voice_bakeoff import ARMS, CACHE, export

log = logging.getLogger("dubadabidu.voice_bakeoff_pod")

PRICE_CAP = 0.70                     # USD/h, owner's hard ceiling
RD = "/root/vb"
GATED = ("neuphonic/neucodec", "neuphonic/neucodec-onnx-decoder")
ARM_MINUTES = {"espeech": 35, "mova": 30, "zonos": 45}
ZONOS_GIT = "https://github.com/Zyphra/ZONOS3-Mini.git"
# 24 GB cards only, cheapest first: ZONOS3's CUDA server wants ~9 GB of weights
# plus half the card for its KV cache, which a 16 GB card cannot hold.
GPUS = ["NVIDIA L4", "NVIDIA RTX A5000", "NVIDIA GeForce RTX 3090",
        "NVIDIA GeForce RTX 3090 Ti", "NVIDIA GeForce RTX 4090"]


def gated_cache_dirs() -> list[Path]:
    """This Mac's cached copies of the gated NeuCodec repos (empty if absent)."""
    from huggingface_hub.constants import HF_HUB_CACHE
    dirs = [Path(HF_HUB_CACHE) / f"models--{r.replace('/', '--')}" for r in GATED]
    return [d for d in dirs if has_weights(d)]


WEIGHT_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".ckpt", ".onnx")


def has_weights(repo_dir: Path) -> bool:
    """A refused (gated) download still leaves README.md in snapshots/, so
    "the folder exists" is not "the model is here"."""
    snaps = repo_dir / "snapshots"
    return snaps.is_dir() and any(f.suffix in WEIGHT_SUFFIXES for f in snaps.rglob("*"))


def _arm(name: str, minutes: int, body: str) -> str:
    """One arm as a subshell: its failure is printed, never fatal."""
    return (f"echo '=== arm {name}'\n"
            f"( set -e\n{body}\n) && echo 'ARM-OK {name}' || echo 'ARM-FAILED {name}'\n")


def pod_script(with_mova: bool) -> str:
    jobs = {name: job for name, job in ((n, f"{RD}/{n}.json") for n in ARMS)}
    run = f"timeout {{m}}m {{py}} {RD}/{{gen}} {{job}} {RD}/out/{{name}}"
    parts = [f"""set -u
cd {RD}
export HF_HOME=/root/hf
python3 -m pip install -q --break-system-packages uv
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
"""]
    parts.append(_arm("espeech", ARM_MINUTES["espeech"], """
python3 -m uv venv /root/ve --python 3.12 -q
python3 -m uv pip install -q --python /root/ve/bin/python f5-tts ruaccent huggingface_hub soundfile
""" + run.format(m=ARM_MINUTES["espeech"], py="/root/ve/bin/python", gen="espeech_gen.py",
                 job=jobs["espeech_ru"], name="espeech_ru")))
    if with_mova:
        parts.append(_arm("mova", ARM_MINUTES["mova"], """
python3 -m uv venv /root/vm --python 3.12 -q
python3 -m uv pip install -q --python /root/vm/bin/python mova-tts
""" + run.format(m=ARM_MINUTES["mova"], py="/root/vm/bin/python", gen="mova_gen.py",
                 job=jobs["mova_uk"], name="mova_uk")))
    zrun = (f"timeout {ARM_MINUTES['zonos']}m uv run --locked --package zonos3-sgl python "
            f"{RD}/zonos_gen.py {{job}} {RD}/out/{{name}}")
    parts.append(_arm("zonos", ARM_MINUTES["zonos"], f"""
export PATH="$HOME/.local/bin:$PATH" CUDA_HOME=${{CUDA_HOME:-/usr/local/cuda}}
python3 -m pip install -q --break-system-packages --user uv
git clone -q --recurse-submodules {ZONOS_GIT} /root/zonos3
cd /root/zonos3
uv sync --locked --all-packages -q
source servers/sgl/scripts/env.sh
{zrun.format(job=jobs["zonos_ru"], name="zonos_ru")} || echo 'zonos ru FAILED'
{zrun.format(job=jobs["zonos_uk"], name="zonos_uk")}"""))
    parts.append("echo POD-DONE\n")
    return "".join(parts)


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--budget", type=float, default=1.0, help="hard USD cap")
    ap.add_argument("--check", action="store_true", help="show the plan; rent nothing")
    ap.add_argument("--no-mova", action="store_true", help="leave the mova arm out")
    a = ap.parse_args()
    _load_env()

    jobs = export()
    gated = [] if a.no_mova else gated_cache_dirs()
    with_mova = len(gated) == len(GATED)
    print(f"mova arm: {'ON' if with_mova else 'OFF — NeuCodec not in the local HF cache'}")
    script = pod_script(with_mova)
    (CACHE / "pod.sh").write_text(script, encoding="utf-8")

    root = Path(".")
    cfg = load_config(root, root / "config.yaml", ["config.gpu.yaml"])
    rp = derive(cfg.runpod, name="dubadabidu-voice-bakeoff", gpu_type_ids=GPUS,
                container_disk_gb=80,
                assumed_price_per_hr=PRICE_CAP, max_runtime_hours=2.0)
    print(f"GPUs (cheapest first): {rp.gpu_type_ids}\nprice cap ${PRICE_CAP}/h, "
          f"budget ${a.budget}")
    if a.check:
        print(f"pod script: {CACHE / 'pod.sh'}")
        return 0

    deadline = _deadline(rp, a.budget)
    pid, host, port = provision(rp, deadline)
    t0 = time.time()
    ok = False
    try:
        price = provider.active().price(provider.active().get(pid))
        if price is None or float(price) > PRICE_CAP:
            print(f"PRICE ${price}/h is over the ${PRICE_CAP}/h cap (or unknown) — "
                  f"terminating before any work", flush=True)
            return 3
        provider.active().arm_watchdog(rp, host, port, deadline - time.time())
        transport.ssh_exec(rp, host, port, f"mkdir -p {RD}/out /root/hf/hub", timeout=60)
        for f in [*Path("research/voices").glob("*.py"), CACHE / "ref.wav", CACHE / "pod.sh",
                  *jobs]:
            transport.rsync(rp, port, str(f), f"root@{host}:{RD}/")
        for d in gated:
            transport.rsync(rp, port, str(d), f"root@{host}:/root/hf/hub/")
        transport.ssh_exec(rp, host, port, f"bash {RD}/pod.sh 2>&1",
                           timeout=max(60, int(deadline - time.time())))
        transport.rsync(rp, port, f"root@{host}:{RD}/out/", str(CACHE / "out") + "/",
                        check=False)
    finally:
        ok = state.terminate_pod(pid)
        state._clear_state() if ok else None
        print(f"\npod {pid} terminated={ok}; {(time.time() - t0) / 60:.1f} min after SSH",
              flush=True)
    subprocess.run([sys.executable, "-m", "research.voice_bakeoff", "ingest"], check=False)
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
