# SPDX-License-Identifier: AGPL-3.0-or-later
"""Typed schema for the merged config (PLAN_v0.5 P7).

The CI header lists "a config key that never existed" among the bugs that
shipped: a misspelled key in YAML is silently ignored by `cfg.get(...)`, so the
code runs on its default and nobody notices. Every block here is
`extra="forbid"`, and `validate()` runs on the MERGED config (base + overlays)
in dub.py, so a typo fails at load with its full path.

`validate()` returns the typed, frozen Config the CLI hands to every stage
(ARCHITECTURE_PLAN.md §3). Defaults live here and nowhere else; whether a
key was SET (rather than defaulted) is `model_fields_set`.

Adding a config key: declare it here (with its type) in the same change.
"""
from __future__ import annotations

from typing import Literal, TypeVar

from pydantic import BaseModel, ConfigDict, Field, ValidationError

Number = float | int


class _Block(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


class Asr(_Block):
    model: str
    device: str = "auto"
    backend: Literal["auto", "faster", "mlx"] = "auto"
    mlx_model: str | None = None
    vad_filter: bool = True
    max_chars: int
    max_seconds: Number
    pause_split_s: Number
    glossary_prompt: bool = True
    initial_prompt: str = ""


class Separation(_Block):
    enabled: bool = True
    backend: Literal["roformer", "demucs"] = "roformer"
    device: str | None = None
    roformer_model: str
    demucs_model: str


class Translation(_Block):
    base_url: str
    model: str
    reflect_model: str | None = None
    adequacy_model: str | None = None
    api_key_env: str
    response_format: Literal["json_object", "json_schema", "text"] = "json_object"
    batch_size: int
    max_context_chars: int = 12000
    passes: Literal[1, 3] = 1
    adequacy_check: bool = True
    adequacy_flag: int = 3
    avoid_mis_stressed: bool = True    # s3_translate reads .get(..., True)
    avoid_min_marks: int = 1
    isometric_tolerance: Number
    n_short_variants: int
    lang_workers: int | None = None


EngineName = Literal["qwen", "edge", "espeech", "zonos3"]


class EngineReference(_Block):
    wav: str
    text: str = ""   # exactly what `wav` says; engines that clone from both need it


class Tts(_Block):
    engine: EngineName
    engine_by_lang: dict[str, EngineName] = Field(default_factory=dict)
    qwen_model_dir: str | None = None
    qwen_model_dir_by_lang: dict[str, str] = Field(default_factory=dict)
    qwen_x_vector_only: bool = True
    qwen_fast: bool = False   # the loader's default (engines/tts/qwen._load_qwen)
    qwen_flash_attn: bool = False
    qwen_warmup_len: int = 100   # CUDA-graph warmup prefill (faster-qwen3-tts)
    qwen_max_audio_s: Number = 60
    qwen_gen_kwargs: dict[str, Number | bool] = Field(default_factory=dict)
    allow_cpu_fallback: bool = False
    reference_wav: str
    reference_text: str = ""
    reference_max_s: Number | None = None
    ru_stress: bool = False
    ru_stress_force: bool = False
    # stress_key()s of words ESpeech reads WITHOUT their RUAccent mark. Set per
    # take by qc.selection on a WER re-roll, never in a config file; synth_hash
    # does not key on it because the take it shapes is never cached under it.
    stress_unmark: tuple[str, ...] = ()
    variant_label: str | None = None
    best_of: int
    rank_takes: bool = True
    min_f0st: Number = 0.0
    f0_reroll_max: int = 0
    retake_mos_below: Number
    best_of_early_accept: bool = True
    early_accept_mos: Number
    early_accept_sim: Number
    sample_rate: int
    edge_voices: dict[str, str]
    # engine -> the interpreter of its own environment, where it is not at the
    # pod path (engines/tts/worker.SPECS): e.g. ESpeech installed on a Mac
    engine_python: dict[str, str] = Field(default_factory=dict)
    # engine -> its own voice sample, for engines that clone better from a
    # different clip than reference_wav (FINDINGS §2.1w: ESpeech copies the
    # sample's recording AND pace)
    engine_reference: dict[str, EngineReference] = Field(default_factory=dict)
    # chatterbox-era knobs: no engine reads them; synth_hash keys on their
    # defaults. Declared so old experiment overlays still validate.
    cfg_weight: Number | None = None
    exaggeration: Number | None = None

    def reference(self, engine: str) -> tuple[str, str]:
        """(wav, transcript) the engine clones from."""
        own = self.engine_reference.get(engine)
        return (own.wav, own.text) if own else (self.reference_wav, self.reference_text)


class Fit(_Block):
    max_tempo: Number
    soft_tempo: Number
    stretcher: Literal["auto", "rubberband", "atempo"] = "auto"
    drift_max_s: Number
    min_gap_s: Number
    # s5's emergency rescue asks the translation LLM for NEW, shorter wording
    # when no supplied variant fits. A dub job (core/job.py) turns it off by
    # default: there the text is human-approved upstream, and an unreviewed
    # rewrite must not reach the audio. The segment is flagged overflow instead.
    llm_shorten: bool = True


class SegmentNorm(_Block):
    enabled: bool = True
    target_dbfs: Number = -20.0


class Master(_Block):
    enabled: bool = True
    hpf_hz: Number
    comp_threshold_db: Number
    comp_ratio: Number
    comp_attack_ms: Number
    comp_release_ms: Number
    deess_hz: Number
    deess_gain_db: Number
    reverb_wet: Number
    reverb_room: Number
    limiter_db: Number


class Mix(_Block):
    bg_gain_db: Number
    lufs: Number
    duck: bool = True
    duck_threshold: Number
    duck_ratio: Number
    duck_attack_ms: Number
    duck_release_ms: Number
    segment_norm: SegmentNorm
    master: Master


class Mux(_Block):
    subtitle_codec: str
    lang_tags: dict[str, str]
    per_language: bool = True


class EvalWeights(_Block):
    sim: Number
    mos: Number
    f0: Number
    tempo: Number


class QcEval(_Block):
    weights: EvalWeights
    score_flag: Number
    sim_floor_default: Number


class QcRefit(_Block):
    min_rows: int
    step: Number
    folds: int
    min_rho: Number
    max_p: Number
    permutations: int
    adopt_margin: Number


class Qc(_Block):
    wer_flag_threshold: Number
    metrics_device: Literal["cpu", "cuda", "auto"] = "cpu"
    eval: QcEval
    refit: QcRefit


class Prep(_Block):
    """`dubadabidu prep` (comments moved from prep.PREP_DEFAULTS)."""
    min_s: Number
    max_s: Number
    n_refs: int             # keep the pool WIDE — tune R1 makes the real call
    max_candidates: int     # cap gated spans (each = a cut + MOS/f0 pass)
    # quality GATE (reject broken spans only — deliberately lenient so a good
    # ref is never filtered out; tune R1 does the actual selecting):
    clip_peak: Number       # peak at/above this = clipped, rejected
    min_voiced: Number      # <25% voiced = mostly silence, rejected
    min_mos: Number         # DistillMOS below this = noisy/artifacty, rejected


class R1Weights(_Block):
    sim: Number
    mos: Number
    f0: Number


class Tune(_Block):
    """`dubadabidu tune`: the reference sweep (comments moved from tune.DEFAULTS)."""
    subset_size: int
    refs_glob: str
    best_of: int
    rounds: list[Literal["R1", "R2", "R3"]] = Field(   # subset for tune-lite, e.g. ["R1"]
        default_factory=lambda: ["R1", "R2", "R3"])
    # ---- tune's OWN objective. NOT qc.eval.weights, and that is the fix. ----
    # qc.eval.weights ranks TAKES of one segment. It dropped sim to 0.0 on
    # 2026-08-09 because sim does not predict this listener's per-take judgement
    # (en rho -0.075 p 0.42, ru -0.136 p 0.15). Correct there — and silently
    # catastrophic here, because tune R1 selects the CLONE SOURCE, where
    # similarity is the entire question. Measured with the shipped weights:
    #     ref A  sim_cal .80  mos 4.0  f0 2.0  -> 0.662
    #     ref B  sim_cal .10  mos 4.0  f0 2.6  -> 0.715   <- wins
    # A reference that sounds nothing like the speaker beat one that does, on
    # six tenths of a semitone, and `preamble` wrote that winner into the
    # manifest with no human in the loop.
    #
    # UNVALIDATED, and labelled so on purpose. sim_raw + mos is less degenerate
    # than an objective with no identity term at all; it is NOT calibrated
    # against the ear. The one blind test run picked the LOWEST-sim reference
    # (FINDINGS 2.2, 2026-08-04) and the 42-judgement comparison came back
    # 21-21. Treat R1 as a shortlist generator, not an arbiter — the ear
    # decides, which is why the override gate below defaults to off.
    r1_weights: R1Weights
    # Take-to-take spread here is mos +/-0.24-0.49 and f0st +/-0.438 (measured
    # 2026-08-01 by running one config twice). Scoring a reference on ONE roll
    # per segment therefore ranks the dice; qc/listen.py says so in as many
    # words. Average this many rolls per point instead. Cost is
    # refs x subset_size x this, and it is the one place in the project where
    # paying for more samples buys a decision rather than a number.
    r1_takes: int = 3
    # ---- per-video reference override: OFF, matching FINDINGS 2.2 ----------
    # FINDINGS 2.2 records the verdict as "ENCODED — the reference is now a
    # config default, not a per-video override", because source quality varies
    # per lesson and a bad lesson yields a bad reference (its ref_04 was rated
    # 12-of-18 unusable). Only the ROOT CAUSE was fixed (refs_glob was widened
    # so R1 can at least see the curated pool); `preamble` still wrote
    # man["tts_overrides"] on every video, and s4/s5/evaluate/bakeoff all merge
    # it. The refuted mechanism was still live and regenerating itself.
    # true + a margin re-enables it, gated: see dub.preamble.
    per_video_ref_override: bool = False
    override_margin: Number = 0.05


class BakeoffTune(_Block):
    enabled: bool = True
    subset_size: int = 3    # tune-lite's own subset (cost = points x segs x takes)
    takes: int = 2


class Bakeoff(_Block):
    engines: list[EngineName]
    incumbent: EngineName = "qwen"
    subset_size: int = 6      # comparison segments, stratified by length
    takes: int = 3            # averaged per segment to beat take variance
    scoring_workers: int = 1
    text_variant: str | None = None
    tune: BakeoffTune | None = None
    grids: dict[str, dict[str, list[str | Number]]] = Field(default_factory=dict)


# The hard ceiling on what any rented box may cost per hour (GPU + disk), set
# by the project owner. A config asking for more fails validation, so no
# overlay or experiment can quietly widen the search.
PRICE_CAP_PER_HR = 0.70


class VastSearch(_Block):
    """How `remote` picks a Vast.ai offer (POST /api/v0/bundles). Every
    filter here is sent to the API; the ranking is done locally on the
    EFFECTIVE price, which adds the expected bandwidth bill to dph_total."""
    # CUDA driver floor. MUST move with the torch wheel in uv.lock: cu130
    # needs a 13.0 driver, and an older one installs fine and then reports
    # CUDA: False (tests/infra/test_cuda_pins.py).
    min_cuda: str = "13.0"
    # GPU architecture floor, as Vast's compute_cap (compute capability x 100,
    # checked live 2026-12-09). CUDA 13 dropped Maxwell, Pascal and Volta, so
    # a cu130 torch cannot run on a P40 (610) or V100 (700) although their
    # driver passes min_cuda — both topped `remote offers` before this filter.
    # 800 (Ampere), not 750: qwen loads in bfloat16, which Turing only
    # emulates, and every validated run was on Ampere or newer.
    min_compute_cap: int = 800
    min_gpu_ram_gb: Number = 16          # measured peak ~12 GB
    min_reliability: Number = 0.98
    verified_only: bool = True
    # host download bandwidth as Vast reports it (inet_down). The bootstrap
    # pulls ~20 GB, so a slow host turns minutes into an hour of billing.
    min_inet_down_mbps: Number = 500
    # $/GB in each direction. Vast bills bandwidth per host; a fresh
    # bootstrap downloads est_download_gb, so this is a real cost line.
    max_inet_cost_per_gb: Number = 0.02
    est_download_gb: Number = 20        # torch + qwen + espeech + zonos3 weights
    est_upload_gb: Number = 1           # work/ synced back
    est_hours: Number = 1.0             # spreads the bandwidth bill for ranking
    offer_limit: int = 20               # offers fetched per search
    offer_attempts: int = 3             # offers tried per search before waiting


class Remote(_Block):
    """`dubadabidu remote`. Every field has a default, so `remote status`,
    `remote kill`, doctor and --reuse work without the gpu overlay."""
    provider: Literal["vast"] = "vast"
    name: str = "dubadabidu"            # instance label
    # Ubuntu 24.04 => python3.12 (the old py3.10 image capped numpy at 2.2.6);
    # cu129 base image; the torch in the venv is cu130 and needs a 13.0 driver
    # (vast.min_cuda). Verified present on Docker Hub 2026-08-02 (stable, not
    # an -rc tag). A plain Docker Hub image: Vast runs it under ssh_direct.
    image: str = "runpod/pytorch:1.1.0-cu1290-torch291-ubuntu2404"
    # GB of disk. The offer must have at least this free (search filter) and
    # the instance is created with exactly this. qwen peaks ~26 GB; the
    # espeech and zonos3 environments add ~40 GB. A full disk kills the
    # container and looks like a network fault (FINDINGS §4).
    disk_gb: int = 80
    # $/h cap on dph_total (GPU + this disk). Offers above it are never
    # considered; the deadline is first computed at this price, then
    # tightened to what the accepted offer really costs.
    max_price_per_hr: Number = Field(default=PRICE_CAP_PER_HR, gt=0,
                                     le=PRICE_CAP_PER_HR)
    budget_usd: Number = 10.0           # hard session cap (overridden by --budget / spec)
    max_runtime_hours: Number = 3.0     # absolute ceiling regardless of budget
    ssh_key: str = "~/.ssh/id_ed25519"  # its .pub is attached to each instance
    ssh_user: str = "root"
    remote_dir: str = "~/dubadabidu"
    provision_timeout_s: int = 900      # create -> RUNNING + SSH, image pull included
    # HOTFIX HOLD: when the task fails on a box that bootstrapped, keep it up
    # this many minutes (every kill layer re-armed to it) instead of
    # terminating, so the fix is tested on the same box with no new bootstrap.
    # The next `remote` command reuses it automatically. 0 = terminate always.
    hold_on_failure_min: Number = 30
    # no offer could be rented: search again every capacity_retry_s for up to
    # capacity_wait_min before failing (renting nothing costs nothing)
    capacity_wait_min: Number = 15
    capacity_retry_s: Number = 60
    # per-engine install snippets (git-clone engines — THIRD_PARTY.md), run
    # on the instance by engine_install_cmd (qwen into .venv; espeech and
    # zonos3 into their own environments); empty => that engine is marked
    # unavailable and skipped. Fill with PINNED commands once validated.
    engine_setup: dict[str, str] = Field(default_factory=dict)
    vast: VastSearch = Field(default_factory=VastSearch)


class Config(_Block):
    work_dir: str
    output_dir: str
    languages: list[str]
    source_language: Literal["uk", "ru"]
    asr: Asr
    separation: Separation
    translation: Translation
    tts: Tts
    fit: Fit
    mix: Mix
    mux: Mux
    qc: Qc
    prep: Prep
    tune: Tune
    bakeoff: Bakeoff | None = None
    remote: Remote = Field(default_factory=Remote)



class ConfigError(SystemExit):
    """Raised (as a clean exit) when the merged config does not validate."""


def validate(cfg: dict) -> Config:
    """Validate the MERGED config; exit with every bad key's dotted path."""
    try:
        model = Config.model_validate(cfg)
    except ValidationError as e:
        lines = [f"  {'.'.join(str(p) for p in err['loc'])}: {err['msg']}"
                 for err in e.errors()]
        raise ConfigError("config does not validate (a typo, or a key this "
                          "schema does not declare — pipeline/config_schema.py):\n"
                          + "\n".join(lines)) from None
    return model


B = TypeVar("B", bound=_Block)


def derive(block: B, **updates: object) -> B:
    """`block` with some fields replaced — for the tts block a manifest's
    tts_overrides or a bake-off grid point produce. As with model_copy, the
    updates are not re-validated."""
    return block.model_copy(update=updates)
