# SPDX-License-Identifier: AGPL-3.0-or-later
"""M2 — remote GPU lifecycle (docs/AUTOPILOT.md infra agent).

Rent a GPU instance -> rsync the project up -> run a task remotely -> rsync
results back -> ALWAYS destroy. The instance is cattle; all state returns to
this repo. The provider (Vast.ai) is behind provider.Provider.

SAFETY — four kill layers, because Vast has no server-side self-destruct:
  L1 client-side destroy. The instance id is persisted to the state file the
     instant it exists, BEFORE anything else — the state file, not a return
     value, is the source of truth for what must be killed. remote_run()
     destroys in a finally block on every path; provision() destroys on any
     exception. Both go through state.terminate(), which RETRIES and VERIFIES
     the instance is gone. The state file is cleared ONLY on confirmation,
     and every `remote` command first sweeps it.
  L2 a detached local reaper (reaper.py) destroys the instance at the
     deadline even if THIS process is killed.
  L3 the instance deletes itself at the deadline with its own per-instance
     key (vast.watchdog_command), armed by onstart before SSH exists and
     re-armed over SSH on every deadline change.
  L4 `remote status` (and doctor) list every instance on the account and
     fail on one the state file does not track.
  A wall-clock DEADLINE (budget / $ per hour, capped by max_runtime_hours)
  bounds the run; the remote command is also wrapped in `timeout`.
  - VAST_API_KEY is read from env/.env; NEVER sent to the instance (rsync
    excludes .env) and never logged. Only the low-privilege TRANSLATE_API_KEY
    reaches it, exported inline over SSH at task time.
"""
from __future__ import annotations
import json
import logging
import os
import shlex
import time
from pathlib import Path

from dubadabidu.core import manifest as M
from dubadabidu.core.config.schema import Config, Remote
from dubadabidu.infra.remote import bootstrap
from dubadabidu.infra.remote import provider
from dubadabidu.infra.remote import reaper
from dubadabidu.infra.remote import state
from dubadabidu.infra.remote import transport

log = logging.getLogger("dubadabidu.remote")

# Constants, not config.
PROVISION_ATTEMPTS = 3       # hosts tried after a proxy-only one
DIRECT_SSH_WAIT_S = 150.0    # RUNNING with no direct ssh this long => proxy-only


# Filled by provision() with the instance's REAL price and shape, read by
# remote_run when it writes the run ledger. A module global rather than a
# return value so the safety-critical provision() signature stays small.
_LAST_RUN: dict[str, object] = {}


# ---------------- provisioning + orchestration ----------------

def _deadline(rmt: Remote, budget_usd: float) -> float:
    """Provisional deadline, at the most any accepted offer can cost. It is
    tightened to the real price once the instance exists (remote_run)."""
    hours = min(budget_usd / max(float(rmt.max_price_per_hr), 0.01),
                rmt.max_runtime_hours)
    return time.time() + hours * 3600


def bandwidth_usd_est(rmt: Remote, created: provider.Created) -> float:
    """What a fresh bootstrap is expected to spend on bandwidth: Vast bills
    $/GB both ways, and the bootstrap pulls ~est_download_gb."""
    v = rmt.vast
    return round(float(v.est_download_gb) * created.inet_down_per_gb
                 + float(v.est_upload_gb) * created.inet_up_per_gb, 4)


def _arm(rmt: Remote, host: str, port: int, deadline: float,
         **extra: object) -> None:
    """Move every kill layer to `deadline`: the state file (which the local
    reaper re-reads), the reaper itself, and the on-box watchdog."""
    state.set_deadline(deadline, **extra)
    reaper.ensure()
    provider.active(rmt.provider).arm_watchdog(rmt, host, port,
                                               deadline - time.time())


def _provision_once(rmt: Remote, deadline: float,
                    avoid: frozenset[str]) -> tuple[str, str, int, provider.Created]:
    """One create + wait. Returns (instance_id, host, port, created).
    Destroys the instance (via the state file) on ANY failure."""
    p = provider.active(rmt.provider)
    created = p.create(rmt, avoid, deadline - time.time())
    iid = created.id
    state.track(iid, p.name, deadline)
    reaper.ensure()
    log.info("instance %s created (%s, $%.3f/h); waiting for RUNNING + SSH ...",
             iid, created.gpu, created.price_per_hr)
    try:
        p.authorize_ssh(rmt, iid)
        end = min(deadline, time.time() + rmt.provision_timeout_s)
        running_since: float | None = None
        target = None
        while time.time() < end:
            inst = p.get(iid)
            status = p.status(inst)
            target = p.ssh_target(inst)
            if target:
                break
            if status in (provider.EXITED, provider.FAILED, provider.GONE):
                raise RuntimeError(f"instance entered {status} before SSH came up")
            # The image pull happens inside STARTING, so the proxy-only clock
            # starts only once the container is up: a host that runs the
            # container but maps no public port 22 will never get one.
            if status == provider.RUNNING and p.container_started(inst):
                running_since = running_since or time.time()
                if time.time() - running_since > DIRECT_SSH_WAIT_S:
                    raise provider.NoDirectSsh(
                        f"instance {iid} ({created.gpu}) RUNNING "
                        f"{DIRECT_SSH_WAIT_S:.0f}s with no public SSH mapping",
                        pool=created.pool)
            time.sleep(10)
        if not target:
            raise RuntimeError("instance did not expose SSH within provision_timeout_s")
        host, port = target
        if not transport.wait_ssh(rmt, host, port, min(deadline, time.time() + 240)):
            raise RuntimeError("SSH never became reachable")
    except BaseException:
        state._terminate_tracked()   # crash-safe: reads the id from state, not a local var
        raise
    return iid, host, port, created


def provision(rmt: Remote, deadline: float) -> tuple[str, str, int]:
    """Rent an instance and wait for SSH. Returns (instance_id, host, port).

    A proxy-only host is avoided on the next attempt, up to
    PROVISION_ATTEMPTS; every failed attempt's instance is destroyed before
    the next is created."""
    avoid: set[str] = set()
    for attempt in range(1, PROVISION_ATTEMPTS + 1):
        try:
            iid, host, port, created = _provision_once(rmt, deadline,
                                                       frozenset(avoid))
            break
        except provider.NoDirectSsh as e:
            if attempt == PROVISION_ATTEMPTS or time.time() >= deadline:
                raise
            avoid.add(e.pool)
            log.warning("%s — retrying (%d/%d) on another host",
                        e, attempt + 1, PROVISION_ATTEMPTS)
    # WHAT ARE WE PAYING? Logged and stamped for the ledger: the card, the
    # hourly rate (GPU + disk), what keeps billing after a stop (disk) and
    # the expected bandwidth bill. A week once went unnoticed on a 4090 at
    # 7% utilisation because none of this was visible.
    bw = bandwidth_usd_est(rmt, created)
    p = provider.active(rmt.provider)
    _LAST_RUN.update({"provider": p.name, "instance_id": iid, "gpu": created.gpu,
                      "price_per_hr": created.price_per_hr,
                      "storage_per_hr": round(created.storage_per_hr, 5),
                      "inet_down_per_gb": created.inet_down_per_gb,
                      "inet_up_per_gb": created.inet_up_per_gb,
                      "bandwidth_usd_est": bw})
    try:
        info = p.get(iid)
        _LAST_RUN.update({"vcpu": p.vcpu(info), "ram_gb": p.ram_gb(info)})
    except provider.ProviderError as e:      # never fail a run over a log line
        log.info("instance shape unknown: %s", e)
    log.info("instance %s SSH ready at %s:%d — %s at $%.3f/h (incl. disk; "
             "$%.4f/h disk keeps billing until destroyed) + ~$%.2f bandwidth, "
             "%s vCPU, %s GB RAM", iid, host, port, created.gpu,
             created.price_per_hr, created.storage_per_hr, bw,
             _LAST_RUN.get("vcpu"), _LAST_RUN.get("ram_gb"))
    return iid, host, port


def _install_engines(rmt: Remote, host: str, port: int, remote: str,
                     needed: list[str], fail_note: str) -> None:
    """Run each engine's engine_setup snippet on the pod, in the main venv.
    edge has no snippet and is skipped. A failure is non-fatal — the caller
    decides what an unavailable engine means (bake-off skips it; a run's s4
    raises)."""
    for eng in needed:
        snip = rmt.engine_setup.get(eng)
        if not snip:
            continue
        log.info("installing engine on the instance: %s", eng)
        if transport.ssh_exec(rmt, host, port, bootstrap.engine_install_cmd(remote, eng, snip),
                              timeout=2400) != 0:
            log.warning("engine %s setup failed — %s", eng, fail_note)


def remote_run(cfg: Config, video: str | list[str], langs: list[str], task: str,
               budget_usd: float | None = None,
               keep_alive: bool = False, reuse: bool = False,
               overlays: list[str] | None = None,
               stages: str | None = None) -> bool:
    """Full lifecycle: sweep -> provision -> sync up -> run -> sync back ->
    ALWAYS terminate. Returns True on remote task success.

    `overlays` are the --overlay paths the CALLER was invoked with. They must be
    forwarded into the pod-side command: REMOTE_TASK hardcodes
    `--overlay config.gpu.yaml`, so before this existed any extra overlay shaped
    the LOCAL config (provisioning decisions) and was silently dropped on the
    pod. An experiment overlay therefore ran as a plain re-run of the base
    config — measured 2026-08-01, ~10 min of pod time spent re-sweeping
    references while believing an ICL test was running."""
    rmt = cfg.remote
    budget = float(budget_usd if budget_usd is not None else rmt.budget_usd)
    # config.gpu.yaml is already in REMOTE_TASK; forward only the extras, in
    # the caller's order, so "later overlay wins" holds on the pod as locally.
    extra_overlays = [o for o in (overlays or [])
                      if Path(o).name != "config.gpu.yaml"]
    # NOTE: the orphan sweep must run AFTER the reuse decision. sweep_orphans()
    # terminates whatever the state file tracks, which is exactly the pod a
    # previous --keep-alive run deliberately left up — so sweeping first made
    # --reuse impossible: it killed the instance ~30 lines before _live_instance() looked
    # for it (measured 2026-07-30, destroying a validated indextts install).
    # Without --reuse the behaviour is unchanged: sweep before anything starts.
    held = None if reuse else state._held_instance()
    if held:
        # a failed run left this pod up for exactly this: retry on it.
        # _live_instance() still proves it is RUNNING + reachable, else a
        # fresh instance is provisioned (and the held one is swept below).
        log.info("instance %s is held from a failed run — reusing it (hotfix)", held)
        reuse = True
    if not reuse:
        state.sweep_orphans()
    if task not in bootstrap.REMOTE_TASK:
        raise SystemExit(f"unknown remote task {task!r} (choose "
                         f"{list(bootstrap.REMOTE_TASK)})")
    # `run` takes several videos and does them in ONE pod-side process, so
    # the models load once (~30 s each time: qwen 7 s, the clone prompt 8.5 s,
    # ECAPA, MOS, whisper — measured 2026-11-24) instead of once per video.
    videos = [video] if isinstance(video, str) else list(video)
    if not videos:
        raise SystemExit("remote_run: no video given")
    if len(videos) > 1 and task != "run":
        raise SystemExit(f"remote {task} takes one video, got {len(videos)}")
    video = videos[0]
    # the pod gets work/ + ref/ + code, NOT the source video — so s1/s2 must be
    # done locally first (their cached stems live in work/). Fail fast with a
    # clear message instead of wasting a pod.
    for v in videos:
        if not M.manifest_path(cfg, v).exists():
            raise SystemExit(
                f"{v}: no cached manifest — run s1+s2 locally first "
                f"(`dubadabidu preamble {v}`). The GPU pod never receives the "
                f"source video; it works from work/<video>/ audio stems.")
        if not (M.video_workdir(cfg, v) / "vocals.wav").exists():
            raise SystemExit(f"{v}: work/{Path(v).stem}/vocals.wav missing — "
                             f"run s1 locally first.")
    # FAIL BEFORE PROVISIONING IF THE POD COULD NOT POSSIBLY DO THE WORK.
    # remote.engine_setup lives in config.gpu.yaml, and the overlay stack is
    # asymmetric: REMOTE_TASK hardcodes `--overlay config.gpu.yaml` for the POD
    # command, so the pod always gets it — but the LOCAL cfg only has it if the
    # caller passed it too, and that half is what supplies engine_setup for the
    # installer. Omit it locally and everything looks fine: the pod provisions,
    # bootstraps, installs NOTHING, and the bake-off dutifully reports "engine
    # unavailable" over zero measurements. That exact run is already recorded in
    # this file's history ("two ICL arms provisioned their own pod and both
    # produced empty scorecards"), and it happened again on 2026-08-13 — ~10
    # minutes of billing for a result that could not exist.
    #
    # The check is cheap and it is BEFORE the money starts: a GPU engine with no
    # install snippet cannot be installed, so refuse rather than discover it
    # after the bootstrap.
    _needed_pre = bootstrap.engines_for_task(cfg, task, langs)
    _no_snippet = [e for e in _needed_pre
                   if e != "edge" and not (rmt.engine_setup or {}).get(e)]
    if _no_snippet:
        msg = (f"remote.engine_setup has no install command for "
               f"{_no_snippet} — the pod cannot install {'them' if len(_no_snippet) > 1 else 'it'}, "
               f"so this run would provision, bootstrap and measure nothing.\n"
               f"Almost always the cause is a missing LOCAL overlay: pass\n"
               f"  --overlay config.gpu.yaml\n"
               f"in addition to any experiment overlay. (The pod-side command "
               f"already has it; the local side is what feeds the installer.)")
        if reuse:
            log.warning("%s\n  --reuse: continuing, since a live pod may "
                        "already have it installed.", msg)
        else:
            raise SystemExit(msg)

    deadline = _deadline(rmt, budget)
    remote = rmt.remote_dir
    hours = (deadline - time.time()) / 3600
    log.info("budget $%.2f -> auto-terminate in %.1f h", budget, hours)

    # WHICH ENGINES this pod must have — resolved ONCE, before the reuse
    # decision, and shared by the probe and the installer (see engines_for_task).
    needed = bootstrap.engines_for_task(cfg, task, langs)

    _t0 = time.time()
    _LAST_RUN.clear()          # this run's instance, not the previous one's
    pid = None
    _boot_s = None   # None distinguishes "died before the task" from "0 s"
    rc = None   # bound before the finally can read it: a failure during
                # provision/bootstrap never reaches the task, and an unbound
                # local would raise UnboundLocalError inside the cleanup
    try:
        alive = state._live_instance() if reuse else None
        if reuse and not alive:
            # nothing reusable: do not leave a tracked-but-dead pod behind
            state.sweep_orphans()
        if alive:
            # REUSE a pod left up by a previous --keep-alive run: skip provision,
            # watchdog-arm and apt, all of which are already done. The saving is
            # the BOOTSTRAP, and it is far bigger than it first looks: the torch
            # download is 4-6 GB and its wall-clock depends entirely on the pod's
            # route to PyPI. Measured 2026-07-30: ~4 min on a good draw, but
            # ~1.5 MB/s (40-60 min) on a bad one, and one run died on a bare
            # ReadTimeoutError. Reuse converts that lottery into a one-off.
            pid, host, port = alive
            log.info("reusing pod %s at %s:%d — skipping provision/apt",
                     pid, host, port)
            # The ledger's price comes from provision(), which a reused run
            # skips — so every --reuse run recorded price_per_hr 0.00 and cost
            # $0.000. That is silent UNDER-reporting of exactly the runs
            # --keep-alive exists to encourage: two real A/B arms on 2026-08-09
            # billed ~20 min of pod time and landed in runs.jsonl as free.
            # cost_per_video_hour then averages the zeros in. Re-stamp it here.
            try:
                p = provider.active(rmt.provider)
                info = p.get(pid)
                _LAST_RUN.update({"provider": p.name, "instance_id": pid,
                                  "price_per_hr": p.bill(info).running_per_hr,
                                  "vcpu": p.vcpu(info), "ram_gb": p.ram_gb(info),
                                  "bandwidth_usd_est": 0.0, "reused": True})
            except provider.ProviderError as e:   # never fail a run over a ledger field
                log.info("reused instance price unknown: %s", e)
            # RE-ARM against THIS run's deadline. The pod is still counting
            # down from the deadline of the run that created it; a course of
            # twenty videos on one pod would otherwise be killed partway
            # through by video 1's timer while this process believed it had
            # hours left. The on-box watchdog kills its old sleeper first.
            _arm(rmt, host, port, deadline)
        else:
            if reuse:
                log.info("--reuse: no live pod to attach to; sweeping then "
                         "provisioning")
                state.sweep_orphans()   # deferred from the top; a stale state-file
                                        # instance must still never be left billing
            pid, host, port = provision(rmt, deadline)
            # RE-DERIVE THE DEADLINE FROM WHAT THIS INSTANCE ACTUALLY COSTS.
            # _deadline() divides the budget by the price CAP, so it is the
            # shortest run --budget could buy. The cap is on TIME, so the real
            # rate is used the moment the instance exists — and only ever to
            # SHORTEN, never to extend past what was asked for.
            # The expected bandwidth bill comes off the budget first: it is
            # spent whatever the run's length.
            actual = float(str(_LAST_RUN.get("price_per_hr") or 0))
            if actual > 0:
                left = max(budget - float(str(_LAST_RUN.get("bandwidth_usd_est") or 0)), 0.0)
                hrs = min(left / actual, rmt.max_runtime_hours)
                tighter = time.time() + hrs * 3600
                if tighter < deadline:
                    log.info("instance costs $%.3f/h (cap $%.2f) — deadline set "
                             "to %.1f h so $%.2f stays $%.2f", actual,
                             rmt.max_price_per_hr, hrs, budget, budget)
                    deadline = tighter
            # move every kill layer to the real deadline FIRST — before the
            # long install — so a crash during setup can't leave a billing box
            _arm(rmt, host, port, deadline)
        # 0. base image lacks rsync/ffmpeg — install BEFORE the project sync
        # (rsync-over-ssh needs rsync on the pod). A bake-off never invokes the
        # ffmpeg binary, so it skips ffmpeg and dodges the runtime-upgrade that
        # kills sshd; run/autopilot need s5/s6 and still take it. See apt_setup.
        # ffmpeg is needed only by stages that actually shell out to it — s5's
        # atempo/rubberband, s6's loudnorm, _synth_edge. If the pod is running a
        # NARROWED range that excludes them (e.g. s4 only, with fit/mix done
        # locally), skip it: the apt tree behind ffmpeg upgrades the C runtime
        # and has killed sshd mid-run before. Do not "work around" that by
        # retrying — just do not install what is not used.
        needs_ffmpeg = task != "bakeoff" and not (
            stages and "s4_synthesize" in stages and "s5" not in stages
            and "s6" not in stages and "s7" not in stages)
        if not alive and transport.ssh_exec(rmt, host, port, bootstrap.apt_setup(needs_ffmpeg),
                                  timeout=600) != 0:
            raise RuntimeError("could not install rsync/ffmpeg on the pod after "
                               "retries (see log for the apt error)")
        # 1. project up — EXCLUDE input/ (the 4K source video is never needed on
        # the pod) and output/. The pod works from the synced work/ audio stems.
        #
        # A BAKE-OFF reads only three things out of work/<video>: manifest.json
        # (the translations), vocals.wav (the real-voice anchor) and qc_ua/ (the
        # side-by-side slices). Measured on sketch60 that is 3.5 MB against 238 MB
        # for the whole tree — the rest is old seg/, seg_old/, demucs/, tune/ and
        # previous dubs, none of which a bake-off opens. The full sync took ~8 min
        # of BILLED pod time, and testing engines one at a time multiplies that by
        # the number of runs, so send the code without work/ and then just the
        # three paths (-R keeps their layout).
        up = f"{rmt.ssh_user}@{host}:{remote}/"
        if task == "bakeoff":
            transport.rsync(rmt, port, "./", up, extra_excludes=("input", "output", "work"))
            wd = M.video_workdir(cfg, video)
            # results_*.json carries the engines measured by EARLIER runs.
            # Without it the pod merges into an empty dict and the sync-back
            # overwrites the local scorecard — which silently discarded the
            # voxcpm+qwen comparison twice before this was spotted.
            # NOT `needed` — that name holds the ENGINE list computed at the top
            # of this function and used further down by _verify_ready and
            # _install_engines. Reusing it here clobbered the engines with file
            # paths, so `_install_engines` looked up engine_setup["…/vocals.wav"],
            # found nothing, and installed NOTHING — silently, because a missing
            # snippet is a legitimate skip (edge has none).
            # Every `remote bakeoff` on a FRESH pod therefore came up with
            # "qwen unavailable" and measured zero engines. It went unnoticed
            # because bake-offs are normally run with --reuse against a pod some
            # earlier `run` had already installed qwen on; on 2026-08-09 two ICL
            # arms provisioned their own pod and both produced empty scorecards.
            bake_paths = [str(wd / n) for n in ("manifest.json", "vocals.wav",
                                                "qc_ua", "bakeoff")
                          if (wd / n).exists()]
            transport._rsync_paths(rmt, port, bake_paths, up)
        else:
            # code + THESE videos' work dirs only. Sending all of work/ uploaded
            # every other lesson too (2.3 GB for a 339 MB video) and was most
            # of a 22.6 min bootstrap on 2026-11-24.
            transport.rsync(rmt, port, "./", up, extra_excludes=("input", "output", "work"))
            transport._rsync_paths(rmt, port, [str(M.video_workdir(cfg, v))
                                    for v in videos], up)
        # 2. install + verify CUDA (fails fast if CUDA is unavailable).
        # SKIPPED on a reused pod that PROVES it is already set up. The
        # experiment queue runs 6 bake-offs back to back against one pod, and
        # re-running setup + engine install per experiment cost ~50 s each -
        # roughly a third of the queue's wall clock spent re-confirming what the
        # first run established. The probe is the proof, not an assumption: it
        # imports the engine module and asserts CUDA inside the engine's OWN
        # venv, which is exactly what setup exists to guarantee. Anything less
        # certain re-runs setup.
        setup_ok = False
        if alive:
            setup_ok = transport._verify_ready(rmt, host, port, remote, needed)
            if setup_ok:
                log.info("reused pod already provisioned (venv + %s import + "
                         "CUDA all verified) — skipping setup and engine install",
                         "/".join(needed) or "engines")
        if not setup_ok and transport.ssh_exec(
                rmt, host, port, bootstrap.REMOTE_SETUP.format(dir=remote),
                timeout=1800) != 0:
            raise RuntimeError("remote setup failed: dependency install error "
                               "OR CUDA unavailable (check the log's CUDA: line)")
        # 2.5 the git-clone engine (qwen) must be installed on the pod before
        # the task runs (`needed`, computed once above and shared with the reuse
        # probe). edge needs no snippet and is skipped. A failure is non-fatal:
        # the bake-off marks the engine unavailable, and for a run s4 raises an
        # actionable error for the langs that needed it.
        if not setup_ok:
            _install_engines(rmt, host, port, remote, needed,
                             "bake-off will mark it unavailable"
                             if task == "bakeoff"
                             else "s4 will fail for langs routed to it")
        # 3. run the task, self-capped by remote `timeout` to the deadline.
        # Pass the (low-privilege) translation key inline — an SSH session may
        # not inherit the pod's container env, and s3 needs it. Not logged.
        secs = max(60, int(deadline - time.time()))
        # shlex.quote: the video path reaches a REMOTE SHELL, so a filename
        # with spaces ("Organising the colour palette and materials.mp4" —
        # exactly how a real lesson is named) would be split into several
        # arguments and the run would fail after provisioning. _rsync_paths is
        # already safe: it passes a list to subprocess, never a shell.
        cmd = bootstrap.REMOTE_TASK[task].format(
            video=" ".join(shlex.quote(v) for v in videos),
            langs=",".join(langs),
            # s5, not s7 — see dub._remote_stages. Only s4 needs the GPU; s6/s7
            # are CPU work on already-synced files, and s6 needs the [master]
            # extra that pods do not install (it failed a full run 2026-08-09).
            stages=stages or "--to s5_fit")
        # extras AFTER the hardcoded config.gpu.yaml so they win, matching the
        # local merge order. The files themselves ship with the project rsync.
        for ov in extra_overlays:
            cmd += f" --overlay {ov}"
        if extra_overlays:
            log.info("forwarding overlays to the pod: %s",
                     " ".join(extra_overlays))
        # (shlex is imported at module scope — a local `import shlex` HERE made
        # the name function-local for the whole of remote_run, so the earlier
        # shlex.quote(video) raised UnboundLocalError before this line ever ran.)
        tk = shlex.quote(os.environ.get("TRANSLATE_API_KEY", ""))
        full = (f"cd {remote}; . .venv/bin/activate; "
                f"export TRANSLATE_API_KEY={tk}; "
                f"timeout {secs} {cmd}")
        # Everything up to here is BOOTSTRAP: provision, apt, project rsync,
        # the ~2.5 GB torch install and the engine setup. runlog.py has always
        # subtracted `bootstrap_s` to separate fixed cost from real work — and
        # nothing ever wrote it, so 15 of 17 ledger rows carry 0 and
        # `usd_per_video_hour_per_language` has silently been billing setup as
        # synthesis. Measure it, so "is batching worth it" is answerable from
        # the ledger instead of from memory.
        _boot_s = round(time.time() - _t0, 1)
        log.info("bootstrap took %.1f min; task starts now", _boot_s / 60)
        rc = transport.ssh_exec(rmt, host, port, full, timeout=secs + 120)
        if rc != 0:   # a marketplace host can drop mid-run — name it clearly
            try:
                p = provider.active(rmt.provider)
                st = p.status(p.get(pid))
            except provider.ProviderError:
                st = "UNREACHABLE"
            if st in (provider.EXITED, provider.FAILED, provider.GONE, "UNREACHABLE"):
                log.warning("task rc=%d and the instance is %s — the HOST was "
                            "lost. Re-run to resume from the content-hash cache "
                            "(only un-synthesized segments recompute).", rc, st)
        # 4. results back — only work/ (dubbed audio, subs, manifest, QC). No
        # output/ from the pod; the mux happens locally next. Always attempt it,
        # even on failure, so partial progress is cached for a resumed run.
        transport.rsync(rmt, port, f"{rmt.ssh_user}@{host}:{remote}/work/",
              "./work/", check=False)
        # 5. mux LOCALLY: the source video is here, muxing is a cheap stream-copy.
        # Both run and autopilot skip the mux on the pod (--to s7 / --no-mux).
        # `run` does s6..s8 locally in dub.py (_remote_plan): muxing here
        # would pack whatever stale dub_<lang>.m4a an older mix left behind.
        if task == "autopilot" and rc == 0:
            from dubadabidu.stages import s8_mux
            try:
                s8_mux.run(cfg, video, langs)
                log.info("local mux -> output/%s_multi.mp4",
                         Path(video).stem)
            except Exception as e:
                log.warning("local mux failed (%s); audio is in work/", e)
        log.info("remote task %s exited rc=%d; results synced back", task, rc)
        return rc == 0
    finally:
        # RECORD WHAT THIS COST, before anything can throw. Written on every
        # path including failure — a run that died after 30 min of bootstrap is
        # exactly the data point that never survives in a log file. See
        # runlog.py for why this is not hand-maintained.
        try:
            from dubadabidu.core import runlog
            vid_min = segs = None
            for v in videos:
                man_p = M.manifest_path(cfg, v)
                if man_p.exists():
                    _m = json.loads(man_p.read_text(encoding="utf-8"))
                    vid_min = (vid_min or 0) + float(_m.get("duration") or 0) / 60
                    segs = (segs or 0) + len(_m.get("utterances") or [])
            vid_min = round(vid_min, 3) if vid_min else None
            runlog.append({
                "video": ",".join(Path(v).stem for v in videos), "task": task, "langs": list(langs),
                "stages": stages or None, "reuse": bool(reuse),
                "ok": rc == 0, "rc": rc,
                "wall_s": round(time.time() - _t0, 1),
                "bootstrap_s": _boot_s,
                "video_minutes": vid_min, "utterances": segs,
                "engines": needed,
                **{k: v for k, v in _LAST_RUN.items()},
            })
        except Exception as e:                               # noqa: BLE001
            log.debug("run ledger skipped (%s)", e)
        # keep_alive: leave the pod UP so an install recipe can be debugged IN
        # PLACE. Without it every attempt paid ~4 min of bootstrap (apt, rsync,
        # the torch install the qc metrics need) just to learn one error message,
        # then discarded the environment — so a build bug needing three tries cost
        # three full bootstraps and three pods. Iterating over SSH costs one.
        #
        # This is the ONLY path that skips the client-side terminate, and it is
        # still bounded: the reaper and the on-box watchdog are armed before any
        # install and fires at the deadline even if this process dies, and the
        # state file is deliberately LEFT IN PLACE so `remote kill` (and the
        # sweep at the start of the next remote command) will collect it.
        hold_min = float(rmt.hold_on_failure_min or 0)
        st_hold = None
        if not keep_alive and pid and rc not in (None, 0) and hold_min > 0:
            try:
                p = provider.active(rmt.provider)
                st_hold = p.ssh_target(p.get(pid))
            except provider.ProviderError:
                st_hold = None
        if st_hold:
            # the task ran and failed on a working pod: HOLD it for a hotfix.
            # Bounded by the re-armed kill layers, so walking away costs
            # at most hold_on_failure_min of pod time.
            secs = min(hold_min * 60, max(deadline - time.time(), 60))
            _arm(rmt, st_hold[0], st_hold[1], time.time() + secs,
                 held_for_hotfix=True)
            log.warning("task FAILED (rc=%s) — instance %s HELD for a hotfix, "
                        "destroyed in ~%.0f min (billing meanwhile).",
                        rc, pid, secs / 60)
            log.warning("  fix the code locally, then re-run the SAME command: "
                        "it reuses this pod (rsyncs only changed files, skips "
                        "setup).")
            log.warning("  give up instead:  dubadabidu remote kill")
        elif keep_alive and pid:
            try:
                p = provider.active(rmt.provider)
                st = p.ssh_target(p.get(pid))
            except provider.ProviderError:
                st = None
            # free this run's engine venv so a --reuse run does not inherit
            # a disk already full of the previous challenger's torch
            # Only reclaim disk when the run SUCCEEDED. On failure the whole
            # point of --keep-alive is to inspect the broken venv, and wiping
            # it here made the two features cancel out (measured: the indextts
            # venv was gone before it could be debugged).
            if st and task == "bakeoff" and rc == 0:
                for eng in (cfg.bakeoff.engines if cfg.bakeoff else []):
                    transport.free_engine(rmt, st[0], st[1], remote, eng)
            log.warning("keep-alive: instance %s LEFT RUNNING (billing!)", pid)
            if st:
                log.warning("  ssh -i %s -p %d %s@%s   # cd %s",
                            rmt.ssh_key, st[1], rmt.ssh_user, st[0], remote)
            log.warning("  dubadabidu remote kill --overlay config.gpu.yaml"
                        "   # when done")
            log.warning("  the reaper and on-box watchdog destroy it in ~%.0f min regardless",
                        (deadline - time.time()) / 60)
        else:
            state._terminate_tracked()  # state-file driven: fires even if provision crashed
