# SPDX-License-Identifier: AGPL-3.0-or-later
"""`remote smoke | setup-check | status | offers`."""
from __future__ import annotations
import json
import logging
import time

from dubadabidu.core.config.schema import Config
from dubadabidu.infra.remote import bootstrap
from dubadabidu.infra.remote import orchestrator
from dubadabidu.infra.remote import provider
from dubadabidu.infra.remote import state
from dubadabidu.infra.remote import transport

log = logging.getLogger("dubadabidu.remote")


# ---------------- entry points / diagnostics ----------------

def smoke_test(cfg: Config) -> bool:
    """Cheapest possible lifecycle validation (~$0.02): provision -> print the
    raw instance JSON (to learn field shapes) + nvidia-smi over SSH ->
    destroy. Run this ONCE before trusting the full remote_run path."""
    rmt = cfg.remote
    state.sweep_orphans()
    deadline = time.time() + rmt.provision_timeout_s + 120
    try:
        iid, host, port = orchestrator.provision(rmt, deadline)
        print(f"[smoke] instance {iid} reachable at {host}:{port}")
        print("[smoke] raw instance object (field-shape reference):")
        print(json.dumps(provider.active(rmt.provider).get(iid), indent=2)[:3000])
        rc = transport.ssh_exec(rmt, host, port,
                      "nvidia-smi --query-gpu=name,memory.total "
                      "--format=csv,noheader", timeout=60)
        print(f"[smoke] nvidia-smi rc={rc}")
        return rc == 0
    finally:
        state._terminate_tracked()   # state-file driven: fires even if provision crashed
        print("[smoke] cleanup done (instance destroyed, state cleared)")


_OVERLAY_HINT = ("The bakeoff/remote sections live in config.gpu.yaml, and "
                 "setup_check reads them from the LOCAL config — unlike "
                 "run/bakeoff/autopilot, whose REMOTE_TASK templates inject the "
                 "overlay into the pod-side command. Pass it explicitly:\n"
                 "  dubadabidu remote setup-check --overlay config.gpu.yaml")


def _require_something_to_validate(engines: list, probe_engines: list) -> None:
    """Refuse BEFORE provisioning when the config gives setup-check nothing to
    check. Without this, `remote setup-check` with no --overlay falls back to
    DEFAULTS (engine_setup: {}) and would provision a pod, install no
    challengers, probe none, and still return True because the incumbent
    imports — a paid run that teaches nothing and reports no error. Silent
    success is the failure mode worth spending three checks on."""
    if not engines:
        raise SystemExit("no bakeoff.engines configured — nothing for "
                         "setup-check to validate.\n" + _OVERLAY_HINT)
    if not probe_engines:
        raise SystemExit(
            f"bakeoff.engines is {engines} — only the incumbent, which "
            f"REMOTE_SETUP installs on every run anyway. setup-check exists to "
            f"validate the git-clone CHALLENGER (qwen); add it to "
            f"bakeoff.engines first.")
    if not any(has_snippet for _, _, has_snippet in probe_engines):
        missing = [e for e, _, has_snippet in probe_engines if not has_snippet]
        raise SystemExit(
            f"no remote.engine_setup snippet for any challenger ({missing}) — "
            f"_install_engines would install nothing, so every probe would FAIL "
            f"for a reason that is not repo drift.\n" + _OVERLAY_HINT)


def setup_check(cfg: Config, budget_usd: float | None = None) -> bool:
    """Dry-run the install path on ONE cheap pod, then report which engines
    actually import — WITHOUT running a comparison. Provisions, installs the
    same base deps + every engine_setup snippet a real run would (into the ONE
    shared .venv since 2026-08-02), probes torch/CUDA and each engine module,
    and terminates. ~$0.30 and ~15 min to surface unpinned-repo drift, a wrong
    checkpoint id, or a dependency conflict BEFORE a full billing run hits them.
    Returns True iff CUDA is available AND every snippet-backed engine imports.
    Terminates on every path (state-file driven)."""
    rmt = cfg.remote
    budget = float(budget_usd if budget_usd is not None else rmt.budget_usd)
    # No overlay forwarding here (remote_run has it): setup-check builds no
    # pod-side dub command — it runs REMOTE_SETUP + an import probe, both driven
    # by the LOCAL merged cfg. It read an undefined `overlays` until 2026-08-02.
    engines = bootstrap.bakeoff_engines(cfg)
    # engines are probed by importing their module in the venv — the exact
    # thing a real synth call needs. (engine, module, has_snippet)
    probe_engines = [(e, bootstrap.ENGINE_MODULE[e], bool(rmt.engine_setup.get(e)))
                     for e in engines if e in bootstrap.ENGINE_MODULE]
    _require_something_to_validate(engines, probe_engines)
    state.sweep_orphans()
    remote = rmt.remote_dir
    deadline = orchestrator._deadline(rmt, budget)
    try:
        _iid, host, port = orchestrator.provision(rmt, deadline)
        # rsync only: setup-check probes imports, it never invokes ffmpeg
        if transport.ssh_exec(rmt, host, port, bootstrap.apt_setup(False), timeout=600) != 0:
            raise RuntimeError("apt rsync/ffmpeg install failed")
        # code + ref only — no work/ needed for an install check (skip the upload)
        transport.rsync(rmt, port, "./", f"{rmt.ssh_user}@{host}:{remote}/",
              extra_excludes=("input", "output", "work"))
        if transport.ssh_exec(rmt, host, port, bootstrap.REMOTE_SETUP.format(dir=remote),
                    timeout=1800) != 0:
            raise RuntimeError("remote setup failed: dependency install error OR "
                               "CUDA unavailable (check the log's CUDA: line)")
        orchestrator._install_engines(rmt, host, port, remote, engines,
                         "will report FAIL in the probe below")
        # import probe: one line per engine so the scorecard is skimmable.
        # ONE VENV since 2026-08-02 — engines install into .venv, so this
        # imports them directly instead of subprocessing into venvs/<engine>.
        # The chatterbox branch went with chatterbox; the exit code now comes
        # from CUDA plus every snippet-backed engine importing.
        probe = (
            "import sys\n"
            "import torch\n"
            "print('[probe] venv: torch', torch.__version__, '| cuda', "
            "torch.cuda.is_available())\n"
            "ok = torch.cuda.is_available()\n"
            "if not ok:\n"
            "    print('[probe] FAIL torch has no CUDA — the silent failure "
            "that cost a week of 126 s/take runs')\n"
            f"for eng, mod, has_snip in {probe_engines!r}:\n"
            "    if not has_snip:\n"
            "        print('[probe] SKIP', eng, '(no engine_setup snippet)')\n"
            "        continue\n"
            "    try:\n"
            "        __import__(mod)\n"
            "        print('[probe] OK  ', eng)\n"
            "    except Exception as e:\n"
            "        ok = False\n"
            "        print('[probe] FAIL', eng, '->', repr(e)[:140])\n"
            "sys.exit(0 if ok else 1)")
        cmd = (f"cd {remote}; . .venv/bin/activate; "
               f"python3 - <<'PYEOF'\n{probe}\nPYEOF")
        rc = transport.ssh_exec(rmt, host, port, cmd, timeout=600)
        print(f"[setup-check] probe rc={rc} "
              f"({'all engines import + CUDA OK' if rc == 0 else 'BROKEN'})")
        print("[setup-check] read the [probe] lines above: an engine marked FAIL "
              "would be skipped (unavailable) in a real bake-off.")
        return rc == 0
    finally:
        state._terminate_tracked()
        print("[setup-check] cleanup done (instance destroyed, state cleared)")


def _money(v: float | None) -> str:
    return "?" if v is None else f"${v:.3f}"


def leaks(cfg: Config) -> list[str]:
    """Kill layer L4: every instance on the account that the state file does
    not track. Nothing reaps those, so they bill until someone looks."""
    p = provider.active(cfg.remote.provider)
    tracked = state.tracked_id()
    return [p.instance_id(i) for i in p.list_all()
            if p.instance_id(i) and p.instance_id(i) != tracked]


def status(cfg: Config) -> int:
    """State file + every instance on the account, with what each bills.
    Exit status 1 when any instance is not tracked by the state file (a leak),
    with the command that destroys it."""
    st = state.read()
    if st and st.get("created_at"):
        age = (time.time() - float(str(st["created_at"]))) / 60
        left = (float(str(st.get("deadline") or 0)) - time.time()) / 60
        print(f"state file: {st.get('provider')} instance {st.get('instance_id')} "
              f"(tracked {age:.0f} min, deadline in {left:.0f} min)"
              + ("  [held for a hotfix]" if st.get("held_for_hotfix") else ""))
    else:
        print("state file: (none)")
    if state.RUNPOD_STATE_FILE.exists():
        print(f"!! {state.RUNPOD_STATE_FILE} exists: a RunPod pod may still be "
              f"billing. Check the RunPod console, then delete that file.")
    p = provider.active(cfg.remote.provider)
    try:
        insts = p.list_all()
    except provider.ProviderError as e:
        print("could not list instances:", e)
        return 1
    tracked = state.tracked_id()
    running = stopped = 0.0
    print(f"instances on the {p.name} account: {len(insts)}")
    for i in insts:
        iid, b, s = p.instance_id(i), p.bill(i), p.status(i)
        if s == provider.RUNNING:
            running += b.running_per_hr or 0.0
        else:
            stopped += b.stopped_per_hr or 0.0
        print(f"  {iid}  {p.label(i)}  {s}  {_money(b.running_per_hr)}/h running, "
              f"{_money(b.stopped_per_hr)}/h disk"
              + ("" if iid == tracked else "  !! NOT TRACKED"))
    if insts:
        print(f"burning now: ~${running:.3f}/h running + ~${stopped:.4f}/h disk "
              f"on stopped instances (disk bills until destroyed)")
    leaked = [p.instance_id(i) for i in insts if p.instance_id(i) != tracked]
    for iid in leaked:
        print(f"!! untracked instance {iid} — destroy it:  "
              f"dubadabidu remote destroy {iid}")
    return 1 if leaked else 0


def destroy(cfg: Config, iid: str) -> bool:
    """Destroy one instance by id (the fix `status` prints for a leak)."""
    ok = state.terminate(iid, cfg.remote.provider)
    if ok and state.tracked_id() == iid:
        state._clear_state()
    print(f"[remote] instance {iid} " + ("destroyed" if ok else "NOT confirmed destroyed"))
    return ok


def offers(cfg: Config, n: int = 10) -> int:
    """Free: the offers a run would try, cheapest effective price first.
    Rents nothing. Effective = $/h (GPU + disk) + the expected bandwidth bill
    spread over remote.vast.est_hours."""
    from dubadabidu.infra.remote import vast
    rmt = cfg.remote
    ranked = vast.search(rmt)
    v = rmt.vast
    print(f"offers at <= ${rmt.max_price_per_hr}/h, CUDA >= {v.min_cuda}, "
          f"compute cap >= {v.min_compute_cap}, >= {v.min_gpu_ram_gb} GB VRAM, "
          f">= {rmt.disk_gb} GB disk "
          f"({len(ranked)} found):")
    print(f"  {'offer':>10}  {'gpu':<24} {'$/h':>7} {'eff $/h':>8} "
          f"{'disk $/h':>9} {'$/GB dn':>8} {'$/GB up':>8} {'cuda':>5} {'cc':>4}")
    for o in ranked[:n]:
        print(f"  {o.id:>10}  {o.gpu[:24]:<24} {o.dph_total:7.3f} "
              f"{o.effective_per_hr:8.3f} {o.storage_per_hr:9.4f} "
              f"{o.inet_down_per_gb:8.4f} {o.inet_up_per_gb:8.4f} {o.cuda:5.1f} "
              f"{o.compute_cap:4d}")
    return 0 if ranked else 1
