# SPDX-License-Identifier: AGPL-3.0-or-later
"""Dependency contract: pyproject.toml declares, uv.lock pins, requirements.txt
is EXPORTED from the lock (`uv export`), never hand-written.

requirements.txt exists only because `doctor` and the README hand a human one
copy-pasteable file. Hand-mirroring it already went wrong once, badly: the
chatterbox-era file outlived the engine's removal (2026-08-02) and its hard pin
would have DOWNGRADED torch. Since v0.5 it is generated, and these tests check
it is the current export of the current lock.
"""
import re
import shutil
import subprocess
import tomllib

import pytest
from tests.cfgs import settings
from tests.paths import REPO, config, source, remote_source

ROOT = REPO
EXPORT_CMD = ["uv", "export", "--frozen", "--no-hashes", "--no-emit-project",
              "--extra", "dev"]
CU_INDEX_LINE = "--extra-index-url https://download.pytorch.org/whl/cu130"


def _norm(name: str) -> str:
    return name.strip().lower().replace("_", "-")


def _pyproject() -> dict:
    with open(ROOT / "pyproject.toml", "rb") as fh:
        return tomllib.load(fh)


def _pyproject_core() -> dict[str, str | None]:
    """Core `dependencies` -> {name: exact pin or None}."""
    out: dict[str, str | None] = {}
    for spec in _pyproject()["project"]["dependencies"]:
        m = re.match(r"^([A-Za-z0-9._-]+)\s*(?:==\s*([^\s;,]+))?", spec)
        if m:
            out[_norm(m.group(1))] = m.group(2)
    return out


def _lock_versions() -> dict[str, set[str]]:
    with open(ROOT / "uv.lock", "rb") as fh:
        lock = tomllib.load(fh)
    out: dict[str, set[str]] = {}
    for pkg in lock["package"]:
        out.setdefault(_norm(pkg["name"]), set()).add(pkg["version"])
    return out


def test_every_exact_pin_is_what_the_lock_holds():
    """A pin edited in pyproject without `uv lock` leaves the lock stale."""
    lock = _lock_versions()
    drift = {}
    for name, pin in _pyproject_core().items():
        if pin is None:
            continue
        held = {v.split("+", 1)[0] for v in lock.get(name, set())}
        if pin not in held:
            drift[name] = (pin, sorted(held))
    assert not drift, f"(pyproject pin, lock versions): {drift} — run `uv lock`"


def test_requirements_txt_is_the_current_lock_export():
    if shutil.which("uv") is None:
        pytest.skip("uv not installed")
    want = subprocess.run(EXPORT_CMD, cwd=ROOT, check=True, capture_output=True,
                          text=True).stdout
    have = (ROOT / "requirements.txt").read_text()
    assert CU_INDEX_LINE in have, (
        "requirements.txt lost the cu130 index line — `pip install -r` on Linux "
        "could not find torch==2.14.1+cu130")
    body = have.split(CU_INDEX_LINE, 1)[1].lstrip("\n")
    assert body == want, (
        "requirements.txt is not the current export of uv.lock — regenerate:\n"
        "  scripts/export_requirements.sh")


def test_torch_is_pinned_and_linux_resolves_the_cu130_build():
    """The pin moved here from the pod bootstrap in v0.5. On Linux the wheel
    MUST be a cuXYZ build no newer than the oldest driver the host filter
    admits (cu130 under a 13.0 floor).

    torchaudio is no longer version-locked to torch: 2.11.1 ships py3-none
    (stable-ABI) wheels requiring only torch>=2.11, from PyPI on both
    platforms, so it carries no +cu suffix in the lock. But its Linux wheel
    links libcudart.so.13, so Linux torch must be a cu13x build: a cu126
    torch installed cleanly and then failed `import torchaudio` (via qwen)
    on a pod, 2026-11-25. Nothing on the Mac can catch that, so this does."""
    core = _pyproject_core()
    assert core.get("torch") == "2.14.1"
    assert core.get("torchaudio") == "2.11.1"
    lock = _lock_versions()
    linux_torch = {v for v in lock["torch"] if "+cu" in v}
    assert linux_torch == {"2.14.1+cu130"}, (
        f"Linux torch is {linux_torch}; torchaudio 2.11.1 needs a cu13x torch "
        "— check [tool.uv.sources]")
    assert lock["torchaudio"] == {"2.11.1"}, (
        "torchaudio should resolve to the single PyPI py3-none build")


def test_removed_engines_stay_removed():
    """The failure this file exists for: requirements.txt kept installing an
    engine the repo had deleted, and its transitive pin downgraded torch."""
    text = (ROOT / "requirements.txt").read_text()
    body = "\n".join(ln.split("#", 1)[0] for ln in text.splitlines())
    for gone in ("chatterbox", "cosyvoice", "voxcpm", "indextts"):
        assert gone not in body.lower(), (
            f"{gone} was removed from this repo but requirements.txt still "
            f"installs it")


# --- FINDINGS.md / runs.jsonl: the knowledge ledger --------------------------

def test_findings_entries_carry_evidence_and_a_verdict():
    """FINDINGS.md is only worth having if every claim is falsifiable. An entry
    without EVIDENCE is an opinion; one without a VERDICT is an open loop that
    reads as settled. Both failure modes already happened in this repo's
    comments — four claims this week asserted behaviour nobody had checked."""
    text = (ROOT / "ledger" / "FINDINGS.md").read_text(encoding="utf-8")
    claims = text.count("**CLAIM**")
    verdicts = text.count("**VERDICT**")
    evidence = text.count("**EVIDENCE**")
    assert claims >= 8, f"only {claims} claims — findings are drifting elsewhere"
    assert verdicts >= claims, (
        f"{claims} CLAIM vs {verdicts} VERDICT — a claim without a verdict reads "
        f"as settled when it is not")
    assert evidence >= claims - 1, (
        f"{claims} CLAIM vs {evidence} EVIDENCE — an entry without numbers is an "
        f"opinion, and this file exists because opinions were re-derived as fact")
    for word in ("CONFIRMED", "REFUTED", "OPEN"):
        assert word in text, f"verdict vocabulary lost: {word}"


def test_findings_leads_with_the_noise_floor():
    """Every measurement in the file is unreadable without it — two prior
    results were retroactively invalidated once the floor was known."""
    text = (ROOT / "ledger" / "FINDINGS.md").read_text(encoding="utf-8")
    head = text[:text.index("## 1.")]
    assert "noise floor" in head.lower(), "the noise floor must come first"
    for band in ("sim ±0.010", "mos ±0.007", "f0st ±0.438"):
        assert band in head, f"missing measured band: {band}"


def test_run_ledger_is_machine_written_not_hand_maintained():
    """runs.jsonl must be appended by the code that spends the money. A
    hand-kept stats file rots, which is how 'what does an hour cost' got three
    different answers in one day."""
    src = remote_source()
    assert "runlog.append" in src, (
        "remote_run no longer records the run — the ledger will silently stop "
        "reflecting reality")
    i = src.index("runlog.append")
    assert "finally" in src[:i].rsplit("def remote_run", 1)[-1], (
        "the ledger write must sit in the finally block: a run that dies after "
        "30 min of bootstrap is exactly the data point that never survives")


def test_ledger_cost_helper_ignores_runs_with_no_audio():
    """A setup-check has no video to divide by; including it would silently
    inflate $/video-hour."""
    from dubadabidu.core.runlog import cost_per_video_hour
    rows = [{"task": "setup-check", "wall_s": 200, "price_per_hr": 0.28,
             "langs": []},
            {"task": "run", "wall_s": 2466, "price_per_hr": 0.28,
             "video_minutes": 8.13, "langs": ["en", "ru"], "bootstrap_s": 396}]
    out = cost_per_video_hour(rows)
    assert out["runs"] == 1, "setup-check must not count as a dubbing run"
    assert abs(out["total_cost_usd"] - 0.192) < 0.002


def test_declared_pins_satisfy_the_engine_that_installs_later():
    """qwen installs from remote.engine_setup, AFTER `pip install -e '.[dev]'`,
    so anything this project declares must already satisfy it or the engine
    install cannot be resolved.

    This is not hypothetical: ruaccent declares `transformers` unpinned, and
    adding it on 2026-08-03 let pip pull 5.14.1 into .[dev]. faster-qwen3-tts
    needs <5, so the pod came up with `qwen unavailable` and a whole ru-stress
    A/B measured nothing."""
    proj = _pyproject_core()
    tf = proj.get("transformers")
    assert tf, ("transformers must be pinned here — ruaccent pulls it unpinned "
                "and will resolve past the engine's <5 ceiling")
    major, minor = (int(x) for x in tf.split(".")[:2])
    assert (major, minor) >= (4, 57), f"faster-qwen3-tts needs >=4.57, got {tf}"
    assert major < 5, f"faster-qwen3-tts needs <5, got {tf}"


def test_ruaccent_is_declared_where_synthesis_runs():
    """It is used at the synthesis boundary, and synthesis runs on the pod,
    which installs `.[dev]` only — an extra would never be present there."""
    proj = _pyproject_core()
    assert "ruaccent" in proj, (
        "ruaccent moved out of core: tts.ru_stress would silently no-op on the "
        "pod, because normalize_for_tts swallows the ImportError by design")


def test_reused_pods_reach_the_ledger_with_a_price():
    """--reuse skips provision(), which is where the ledger's price_per_hr is
    stamped. Without a re-stamp every reused run costs $0.000 in runs.jsonl —
    silent UNDER-reporting of precisely the runs --keep-alive encourages, and
    cost_per_video_hour averages the zeros in. Measured 2026-08-09: two real
    A/B arms billed ~20 min of pod time and recorded as free."""
    src = remote_source()
    body = src.split("alive = state._live_instance() if reuse else None", 1)[1]
    branch = body.split("else:", 1)[0]
    assert "_LAST_RUN.update" in branch, (
        "the --reuse branch does not stamp _LAST_RUN, so its runs land in "
        "runs.jsonl with price_per_hr 0 and cost $0.000")
    assert "p.bill(info).running_per_hr" in branch, (
        "the reuse branch must read the REAL rate from the API, not the "
        "price cap (the worst case)")


def test_ru_icl_arms_differ_in_exactly_one_axis():
    """Arm B (marked) and arm C (unmarked) exist to isolate the stress marks
    from ICL itself. That only works if the reference, the trim and the
    transcript are identical apart from the acutes — the mistake
    config.exp.ru-stress.yaml originally shipped with was a reference pinned
    from a different experiment, which measured the reference, not the axis."""
    import yaml
    b = yaml.safe_load(config("config.exp.ru-icl-stress.yaml").read_text(
        encoding="utf-8"))["tts"]
    c = yaml.safe_load(config("config.exp.ru-icl-plain.yaml").read_text(
        encoding="utf-8"))["tts"]
    for k in ("reference_wav", "reference_max_s", "qwen_x_vector_only"):
        assert b[k] == c[k], f"arms differ in {k}: {b[k]!r} vs {c[k]!r}"
    assert b["ru_stress"] is True and c["ru_stress"] is False
    acute = "́"
    assert acute in b["reference_text"], "arm B's reference must be MARKED"
    assert acute not in c["reference_text"], "arm C's reference must be PLAIN"
    assert b["reference_text"].replace(acute, "") == c["reference_text"], (
        "the two transcripts must be the same text apart from the acutes, or "
        "the comparison measures the transcript rather than the marks")
    # ICL needs a transcript; x_vector_only true would silently ignore it and
    # the whole experiment would degrade into the already-refuted test.
    assert b["qwen_x_vector_only"] is False, (
        "ICL off means ref_text is dropped — that is the REFUTED configuration")


def test_eval_weights_sum_to_one_and_sim_stays_out():
    """sim was measured to be noise against 226 ratings (en p 0.42, ru p 0.15)
    and removed 2026-08-09. Re-adding it needs new evidence, not a tidy-up: it
    has failed to predict this listener five separate times, including an ICL
    round it won by 17x the noise band and the ear rated 15/18 unusable."""
    import yaml
    w = yaml.safe_load((ROOT / "config.yaml").read_text(
        encoding="utf-8"))["qc"]["eval"]["weights"]
    assert abs(sum(w.values()) - 1.0) < 1e-9, f"weights must sum to 1: {w}"
    assert w["sim"] == 0.0, (
        "sim is back in the TAKE-SELECTION objective — it does not predict the "
        "listener in either language. (Reference SELECTION is a different "
        "question and now has its own block: see the consumer tests below.)")
    assert w["f0"] > 0, (
        "f0st is the only feature significant in BOTH languages (en p 0.0016, "
        "ru p 0.0386); bakeoff excludes it for RUN-level ranking, which is a "
        "different comparison with a different noise floor")


def test_each_weight_block_has_exactly_one_consumer():
    """WHICH CONSUMER READS WHICH KEY — the assertion the sim==0.0 guard above
    cannot make on its own.

    That guard pins a VALUE. It passed unchanged through the whole failure it
    was written to prevent: dropping sim to 0.0 was right for take ranking and
    silently rewired REFERENCE selection, because tune._score_trial read the
    same block. A reference that sounds nothing like the speaker then beat one
    that does (0.715 vs 0.662, on six tenths of a semitone of f0), and preamble
    wrote it into the manifest unattended.

    This is the third instance of one config key driving two consumers with
    different meanings — after `tts.engine` (bakeoff.engines vs the production
    path) and `qc.eval.weights` itself (tune vs a hardcoded copy in
    _take_rank). Pinning the WIRING is what closes the class instead of the
    instance.
    """
    tune_src = (source("dubadabidu.lab.tune")).read_text(encoding="utf-8")
    assert "tn.r1_weights" in tune_src, "tune lost its own objective block"
    assert "eval.weights" not in tune_src.replace("qc.eval.weights here", ""), (
        "tune is reading qc.eval.weights again — that block ranks TAKES of one "
        "segment; tune R1 picks the CLONE SOURCE, where similarity is the "
        "whole question")

    r1 = settings().tune.r1_weights          # the shipped, validated value
    assert r1.sim > 0, (
        "reference selection has no identity term — R1 would rank clone "
        "sources without measuring whether they sound like the speaker")


def test_tempo_means_the_same_thing_wherever_it_is_read():
    """`tempo` is a PENALTY in composite_score and a REWARD in _take_rank.

    composite_score subtracts it (a stretched segment scores lower);
    _take_rank uses it as a positive weight on a pace-MATCH term inside a
    renormalised average. refit fits the key through composite_score only, so
    an adopted value silently re-weights something it never measured.

    Measured, with the shipped weights:
        composite_score  unstretched 0.578 -> stretched 0.428   (subtracted)
        _take_rank       on-pace     0.700 -> rushed    0.550   (rewarded)

    Until they are split, this test documents the collision so nobody "tidies"
    one of them into agreement with the other by accident.
    """
    from dubadabidu.qc.selection import _take_rank
    from dubadabidu.core.config.schema import EvalWeights
    from dubadabidu.qc.metrics import composite_score
    w = EvalWeights(**{"sim": 0.0, "mos": 0.55, "f0": 0.30, "tempo": 0.15})
    # penalty direction: more stretch -> lower score
    wd = w.model_dump()                     # composite_score takes a plain dict
    assert composite_score(0.5, 4.0, 1.0, wd, 2.2) < \
        composite_score(0.5, 4.0, 0.0, wd, 2.2)
    # reward direction: closer to the source pace -> higher rank
    on_pace = {"mos_min": 3.8, "f0st": 2.2, "sim": 0.5, "dur": 4.0}
    rushed = {"mos_min": 3.8, "f0st": 2.2, "sim": 0.5, "dur": 2.6}
    assert _take_rank(on_pace, 4.0, w) > _take_rank(rushed, 4.0, w), (
        "the pace term stopped rewarding on-pace takes — if `tempo` was "
        "unified into a single penalty, update this test deliberately rather "
        "than deleting it")


def test_per_video_reference_override_matches_the_findings_verdict():
    """FINDINGS 2.2 records "ENCODED — the reference is now a config default,
    not a per-video override". Only the root cause was fixed; preamble kept
    writing man["tts_overrides"] on every video and s4/s5/evaluate/bakeoff all
    merge it, so the refuted mechanism stayed live. The code says it now."""
    from dubadabidu.core.config.schema import Tune
    assert Tune.model_fields["per_video_ref_override"].default is False
    enabled = settings().tune.per_video_ref_override   # shipped config, validated
    assert enabled is False, (
        "per-video reference overrides are back on. FINDINGS 2.2 refuted them: "
        "source quality varies per lesson, and that lesson's own ref_04 was "
        "rated 12-of-18 unusable. Re-enable only with a margin over the "
        "curated default AND an ear check.")


def test_take_ranking_actually_reads_the_configured_weights():
    """qc.eval.weights was read ONLY by tune.py, while qc.selection._take_rank
    hardcoded its own copy — so editing the weights changed the reference-sweep
    objective and nothing about which take ships. refit gated on a formula the
    pipeline never ran, and dropping sim to 0.0 left it at an effective 0.2 in
    selection. Wired up 2026-08-09; this keeps them connected."""
    from dubadabidu.qc.selection import _take_rank
    from dubadabidu.core.config.schema import EvalWeights
    m_hi_sim = {"mos_min": 3.0, "f0st": 2.0, "sim": 0.9}
    m_lo_sim = {"mos_min": 3.0, "f0st": 2.0, "sim": 0.1}
    sim_heavy = EvalWeights(**{"sim": 1.0, "mos": 0.0, "f0": 0.0, "tempo": 0.0})
    no_sim = EvalWeights(**{"sim": 0.0, "mos": 1.0, "f0": 0.0, "tempo": 0.0})
    # with all weight on sim the high-sim take must win
    assert _take_rank(m_hi_sim, None, sim_heavy) > _take_rank(m_lo_sim, None, sim_heavy)
    # with sim at zero the two must tie — otherwise sim still leaks in
    assert _take_rank(m_hi_sim, None, no_sim) == _take_rank(m_lo_sim, None, no_sim)


def test_zero_weights_do_not_disable_best_of():
    """If every applicable weight is 0 the rank must not become a constant —
    `max` would then return the FIRST take every time and best_of would quietly
    stop selecting at all."""
    from dubadabidu.qc.selection import _take_rank
    from dubadabidu.core.config.schema import EvalWeights
    zero = EvalWeights(**{"sim": 0.0, "mos": 0.0, "f0": 0.0, "tempo": 0.0})
    better = {"mos_min": 4.0, "f0st": 2.0, "sim": 0.5}
    worse = {"mos_min": 2.0, "f0st": 2.0, "sim": 0.5}
    assert _take_rank(better, None, zero) > _take_rank(worse, None, zero)


def test_s4_and_s5_pass_the_weights_through():
    """The engine takes a TTS-config dict and the weights live under qc, so the
    lookup has to happen at the call site. If a caller forgets, that language
    silently reverts to DEFAULT_RANK_W."""
    for mod in ("s4_synthesize", "s5_fit"):
        src = source(f"dubadabidu.stages.{mod}").read_text(encoding="utf-8")
        assert "rank_weights=" in src, f"{mod} does not pass rank_weights"


def test_the_closed_list_survives_and_stays_near_the_top():
    """FINDINGS opens with a CLOSED list because this project has re-derived the
    same answers more than once — "what does an hour cost" got three numbers in
    one day, and a refuted hypothesis was re-proposed twice. It only works if it
    is the first thing read, so it must stay above the detail sections."""
    text = (ROOT / "ledger" / "FINDINGS.md").read_text(encoding="utf-8")
    assert "## CLOSED — do not re-attempt" in text
    assert text.index("## CLOSED") < text.index("## 1. ASR"), (
        "the closed list moved below the detail — it is an index, and an index "
        "nobody reaches first is not one")
    # the expensive dead ends, by the words a future session would search for
    for closed in ("Spot instances", "consensus", "RUAccent marks",
                   "Reference choice as a quality lever"):
        assert closed in text, f"{closed!r} dropped out of the closed list"


def test_russian_ships_as_is_is_recorded_as_a_DECISION():
    """A known defect that is shipped on purpose has to be written down, or the
    next session reads ~29% wrong stress as a bug to chase — which is what four
    failed experiments already cost."""
    text = (ROOT / "ledger" / "FINDINGS.md").read_text(encoding="utf-8")
    assert "ru ships with the defect" in text
    assert "SYSTEMATIC" in text, (
        "the REASON must survive alongside the decision: the errors are partly "
        "systematic, so no selection rule can reach them")


def test_no_comment_states_a_stale_runtime_cap():
    """Comments that assert a value the code no longer has are this project's
    most repeated bug — early_accept_mos calibrated for a dead engine, the
    adoption gate with no incumbent, production routed to chatterbox, and three
    comments still claiming max_runtime_hours "caps a run at 3 h" after it was
    raised to 6.0 on 2026-08-02.

    Deliberately narrow: it matches PRESENT-TENSE claims of a cap value
    ("caps a run at N h", "capped at ... = N h"). Historical notes phrased as
    "the old 3.0 h watchdog" are legitimate and must keep working, so they are
    not matched.
    """
    import re
    import yaml
    text = config("config.gpu.yaml").read_text(encoding="utf-8")
    actual = yaml.safe_load(text)["remote"]["max_runtime_hours"]
    claims = re.findall(r"(?:caps? a run at|capped at[^\n]*?=)\s*([\d.]+)\s*h",
                        text)
    bad = [c for c in claims if abs(float(c) - float(actual)) > 1e-9]
    assert not bad, (
        f"comment(s) claim a runtime cap of {bad} h while "
        f"max_runtime_hours is {actual}")


def _doctor_lines(monkeypatch, *, device, remote_key):
    """Run doctor with a faked torch device / env and capture what it printed."""
    import io
    import contextlib
    from dubadabidu.cli import health as dub
    monkeypatch.setattr(dub, "torch_device", lambda: device)
    if remote_key:
        monkeypatch.setenv("VAST_API_KEY", "x")
    else:
        monkeypatch.delenv("VAST_API_KEY", raising=False)
    # the leak check (L4) would call the Vast API: an empty account here
    from dubadabidu.infra.remote import diagnostics
    monkeypatch.setattr(diagnostics, "leaks", lambda cfg: [])
    # with a translation key in the shell, doctor would ask the real endpoint
    # for its model list
    monkeypatch.setattr(dub, "_check_translation_models", lambda tcfg, check: None)
    import yaml
    from dubadabidu.core.logic import deep_merge
    cfg = deep_merge(yaml.safe_load((ROOT / "config.yaml").read_text()),
                     yaml.safe_load(config("config.gpu.yaml").read_text()))
    from dubadabidu.core.config.schema import validate
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = dub.doctor(validate(cfg))
    return rc, buf.getvalue()


def test_doctor_does_not_fail_over_a_pod_side_engine_on_a_non_cuda_box(monkeypatch):
    """qwen missing on a Mac is CORRECT: only s4 runs on the pod, which installs
    it from remote.engine_setup. Failing for it ended every local run in
    "doctor: fix items above" over a thing nobody should fix — and a check that
    reports non-problems is one people stop reading."""
    rc, out = _doctor_lines(monkeypatch, device="mps", remote_key=True)
    assert "[!!] python: qwen_tts" not in out
    assert "not installed locally" in out


def test_doctor_still_fails_when_there_is_nowhere_to_synthesize(monkeypatch):
    """No CUDA and no remote configured means synthesis cannot happen anywhere.
    That is a real fault and must stay loud — otherwise this fix has just
    replaced a false alarm with a silent one."""
    rc, out = _doctor_lines(monkeypatch, device="mps", remote_key=False)
    assert "[!!] python: qwen_tts" in out and rc != 0


def test_doctor_still_fails_on_a_cuda_box(monkeypatch):
    """On a GPU machine the engine really is required."""
    rc, out = _doctor_lines(monkeypatch, device="cuda", remote_key=True)
    assert "[!!] python: qwen_tts" in out and rc != 0


def test_doctor_warns_without_failing_when_pedalboard_is_missing(monkeypatch):
    """mix.master.enabled is on by default but pedalboard is the opt-in
    `.[master]` extra: doctor must say so (s6 would stop) without failing a
    setup that is otherwise fine."""
    import builtins
    real_import = builtins.__import__

    def fake_import(name, *a, **k):
        if name == "pedalboard":
            raise ImportError("no pedalboard")
        return real_import(name, *a, **k)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    rc_missing, out = _doctor_lines(monkeypatch, device="mps", remote_key=True)
    assert "[w ] python: pedalboard missing" in out
    assert "uv sync --extra master" in out
    monkeypatch.setattr(builtins, "__import__", real_import)
    rc_present, _ = _doctor_lines(monkeypatch, device="mps", remote_key=True)
    assert rc_missing == rc_present


def test_doctor_warns_when_ffmpeg_lacks_rubberband(monkeypatch):
    import subprocess
    import shutil
    from dubadabidu.cli import health as dub

    class _P:
        stdout = " ... atempo  A->A  Adjust audio tempo.\n"

    monkeypatch.setattr(shutil, "which", lambda name: f"/usr/bin/{name}")
    real_run = subprocess.run
    monkeypatch.setattr(dub.subprocess, "run", lambda cmd, **k: _P()
                        if cmd[:2] == ["ffmpeg", "-hide_banner"] else real_run(cmd, **k))
    _, out = _doctor_lines(monkeypatch, device="mps", remote_key=True)
    assert "[w ] ffmpeg: no rubberband filter" in out
    assert "falls back to atempo" in out


def test_doctor_fails_on_an_untracked_remote_instance(monkeypatch):
    """Kill layer L4: Vast has no server-side self-destruct, so an instance
    nobody tracks bills until someone looks. doctor is where people look."""
    from dubadabidu.infra.remote import diagnostics
    rc, out = _doctor_lines(monkeypatch, device="mps", remote_key=True)
    assert "[OK] remote: no untracked instances" in out
    monkeypatch.setattr(diagnostics, "leaks", lambda cfg: ["31337"])
    import io
    import contextlib
    import yaml
    from dubadabidu.cli import health
    from dubadabidu.core.logic import deep_merge
    from dubadabidu.core.config.schema import validate
    cfg = deep_merge(yaml.safe_load((ROOT / "config.yaml").read_text()),
                     yaml.safe_load(config("config.gpu.yaml").read_text()))
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        assert health.doctor(validate(cfg)) != 0
    assert "['31337'] billing and untracked" in buf.getvalue()
