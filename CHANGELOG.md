# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project uses
[Semantic Versioning](https://semver.org/spec/v2.0.0.html) from 1.0.0 on.

Measured results and refuted ideas live in `ledger/FINDINGS.md`; per-run costs
live in `ledger/runs.jsonl`. This file records what changed in the software.

## [Unreleased]

### Added
- The dubbing contract is published and tested from both sides
  (`contract/`, `core/dub_api.py`): JSON Schemas for the job, result.json,
  status, capabilities, events and errors, plus shared fixtures a host app
  runs against its own code. `result.json` is validated against its schema
  before it is written.
- `serve` API 1.1: `GET /v1/capabilities` (supported versions, languages,
  features, limits); `Idempotency-Key` on `POST /v1/dubbing` (a repeated
  request returns the first dub, a reused key with another job is a 409);
  `status.progress` (stages done / total); a stable `detail.status` code on
  every error.
- `serve` API 1.2: owner voices. `POST /v1/voices/owner` (and
  `dubadabidu voices add-owner`) saves the project owner's own voice from
  1-12 clips of their recordings, no consent recording; every clip must
  sound like the first (ECAPA), else `422 voice_rejected`. A dub clones from
  the first clip. Capabilities list `owner_voices` and
  `limits.owner_voice_max_clips`; the request is published as
  `contract/schemas/owner-voice.v1.schema.json`.

### Changed
- Cancelling a dub (`DELETE /v1/dubbing/{id}`) stops its whole process group
  with SIGTERM, then SIGKILL after 30 s, and `dub` turns SIGTERM into a clean
  exit, so a rented GPU is destroyed at once instead of at the reaper's
  deadline, and TTS workers no longer outlive a cancel.
- Dub jobs choose where synthesis runs (`options.compute`: auto, local or
  remote). auto stays on this machine when it has a 16 GB CUDA GPU and the
  job's engines, and otherwise rents a Vast.ai instance for s4+s5 (with
  `options.budget_usd`). Job voices are staged into `work/<job_id>/voices/`
  and the job's config changes travel as `work/<job_id>/job.overlay.yaml`,
  so the pod synthesizes exactly what a local run would.
- Multi-speaker dub jobs: `speakers` maps a label to a voice and each segment
  may name its `speaker`. s4 and s5 synthesize a segment with its own
  `tts_overrides` (the cache key includes the voice), and `result.json`
  reports each segment's speaker.
- A consent-gated voice library (`review/voices.py`, `dubadabidu voices`,
  `/v1/voices`): a voice is stored only when Whisper hears the speaker read a
  consent statement naming themselves and ECAPA matches that recording to the
  sample. Jobs use it by `voice.voice_id`; the recordings' hashes are
  re-checked on every dub.
- Per-word back-transcription on WER re-rolls: each verified take records
  the words Whisper could not find (`tr.takes[].misheard`). On ESpeech ru the
  next take drops the RUAccent mark from those words (`tr.takes[].unmarked`),
  never from words in `stress_lexicon_ru.json`. When every take of a re-roll
  loses the same word, the autopilot rewrites that line around it once
  (`s3_translate.rephrase_avoiding`, recorded as `tr.rephrased`) and gives it
  another round instead of marking it stuck; off where `fit.llm_shorten` is.
  Neither lever has been checked by ear yet.

### Fixed
- A job or voice with its own reference clip now empties
  `tts.engine_reference`, so ESpeech no longer clones the project owner's
  configured clip instead of the requested voice.
- `dubadabidu serve`: a local HTTP API shaped like ElevenLabs' dubbing API
  (`POST /v1/dubbing`, status, `audio/{lang}`, `transcript/{lang}`, plus
  `result` and `events`) over dub jobs. One dub at a time, each in its own
  process; dubs persist under `work/.api/`. Requests need an `xi-api-key`;
  browser origins are refused unless allowed with `--allow-origin`.
- `dubadabidu dub <job.json>`: voices transcript and translations that a host
  app already approved (contract: `core/job.py`). Runs s1 and s4 to s7 (s8 with
  `options.mux`), never s2 or s3; writes `result.json` with per-segment fit,
  spoken text and a `needs_review` flag; `--events -` streams JSON-lines
  progress on stdout. A re-submit with the same `job_id` re-synthesizes only
  changed segments.
- `fit.llm_shorten` (default true): off, s5 flags a segment that no variant
  fits as overflow instead of asking the LLM for new wording. A dub job turns
  it off unless `options.allow_llm_shorten` is set.
- Russian input: `source_language: uk | ru` (the schema rejects anything else)
  and the `config.source-ru.yaml` overlay. The translation prompts, the terms
  extraction, the shortening step and the adequacy judge name the configured
  source instead of assuming Ukrainian.
- Open cloning voices for Russian and Ukrainian, the blind-test winners
  (FINDINGS §2.1u): ru is voiced by ESpeech-TTS-1, which reads RUAccent stress
  marks (picked best in 16/20 against qwen and ZONOS3), and uk, new as a target
  language, by ZONOS3-Mini (19/19 over edge-tts). Both run as persistent worker processes in their own
  environments (`engines/tts/worker.py`), installed on the GPU instance by
  `remote.engine_setup`. `tts.engine_reference` gives an engine its own voice
  sample (ESpeech clones from a separate clip and its transcript, §2.1w), and
  `tts.engine_python` runs an engine off the GPU instance.
- A video is never dubbed into its own language.
- `dubadabidu migrate [video...] [--apply]` rewrites manifests, `refs.json` and
  `terms_*.json` that still use `text_uk` / `uk`. Dry run by default; never
  touches `ledger/`. `doctor` mentions files still waiting for it.
- `--project DIR` and `$DUBADABIDU_HOME` choose the project directory; without
  them it is the nearest directory above the cwd that holds `config.yaml`, so
  an installed wheel works outside the clone. `doctor` prints which was used.
  `python -m dubadabidu` runs the CLI.
- `docs/ARCHITECTURE.md`: the layers, where things live, and the checks that
  prove a refactor changes no output.
- Four kill layers for `dubadabidu remote`, since Vast.ai has no server-side
  self-destruct: the verified client-side destroy, a detached local reaper
  (`infra/remote/reaper.py`), an on-instance watchdog that deletes the
  instance with its own per-instance key, and `remote status` / `doctor`
  failing on any instance the state file does not track.
- `remote offers` (free: what a run would rent, with every cost line) and
  `remote destroy <id>`. Ledger rows record disk $/h, bandwidth $/GB and an
  estimated bandwidth bill.

### Changed
- Python 3.12 to 3.14 (`requires-python = ">=3.12,<3.15"`, was `>=3.11,<3.13`).
  The Mac venv moves to 3.14 and gets the same numpy 2.5.4, scipy 1.18.1 and
  networkx 3.7 as the GPU instance, which stays on its image's 3.12 with an
  unchanged package set. CI runs both 3.12 and 3.14. pydub imports `audioop`,
  which Python 3.13 removed, so `audioop-lts` is a direct dependency on 3.13+;
  three `standard-*` stdlib back-ports also arrive there through librosa's
  dependencies. `.python-version` pins the local venv to 3.14. Python 3.11 is
  no longer supported.
- `dubadabidu remote` rents on **Vast.ai** instead of RunPod. The config
  block is `remote:` (was `runpod:`), with the offer search under
  `remote.vast:`; the key is `VAST_API_KEY` (was `RUNPOD_API_KEY`). Offers are
  filtered to `dph_total` <= `remote.max_price_per_hr` (GPU + 80 GB disk,
  capped at $0.70 by the schema), a CUDA 13.0 driver, compute capability 8.0
  or higher, 80 GB of free disk, direct SSH and a bandwidth price cap, then
  ranked by effective $/h including the expected bandwidth bill. The state
  file is `work/.remote_active.json` and records the provider and the
  deadline. The SSH key is `~/.ssh/id_ed25519` unless `remote.ssh_key` names
  another.
- torch 2.11.0 → 2.14.1 and torchaudio 2.11.0 → 2.11.1. torchaudio is no longer
  version-locked to torch, but its Linux wheel is a CUDA 13 build, so Linux
  torch now comes from the cu130 index and the GPU driver floor rises from
  CUDA 12.8 to 13.0 (`remote.vast.min_cuda`). ECAPA and Distill-MOS scores are
  bit-identical to 2.11 on CPU; CUDA graphs (faster-qwen3-tts) and the CUDA qc
  metrics were checked on a GPU.
  The lock moves only torch, torchaudio, torchvision, triton and the CUDA
  runtime wheels (nvidia-*-cu12 → their CUDA 13 counterparts).
- Restructured into one package, `src/dubadabidu/`, in layers (cli, workflows,
  lab, infra, review, stages, qc, engines, core); `tests/test_layers.py`
  rejects upward imports. No output changes: manifests, audio, subtitles, QC
  scores, cache keys, prompts and GPU-side commands are byte-identical, checked
  by the neutrality harness and golden tests added for the purpose. `dub.py`
  is now `dubadabidu.cli`; the research tools moved to `research/`.
- Files moved; every reference was updated, and `--overlay` still takes a bare
  file name: overlays to `configs/` and `configs/experiments/`; the evidence
  ledger (`FINDINGS.md`, `runs.jsonl`, ratings, comparisons, judge validation,
  stress lexicon) to `ledger/`; `experiments.yaml` to `specs/`; `AUTOPILOT.md`
  and `MIGRATION_VAST.md` to `docs/`; the prompts into the package.
- Config is a typed, frozen object read by attribute; the schema is the only
  place a default lives (each code default that disagreed was resolved as
  recorded in `docs/ARCHITECTURE_PLAN.md` §3.3). The remote defaults live in
  the schema too, so `remote status`/`kill` and doctor read the same values
  without the gpu overlay, and a partial `remote:` block in an overlay
  validates.
- The remote code is split by concern under `infra/remote/`, with the
  provider behind a `Provider` protocol (Vast.ai implements it); the
  lifecycle is pinned by recorded scenarios.
- One language table (`core/languages.py`) replaces four per-language tables.
- Per-language engine routing (ru → espeech, uk → zonos3) is a property of the
  language table, not a line in `config.yaml`, so an overlay cannot drop it by
  replacing `tts.engine_by_lang`. An explicit `engine_by_lang` entry still wins, and a
  bake-off still measures the engine it names on every language.
- The manifest transcript field is `text_src` (was `text_uk`). Manifests,
  `refs.json` and cached `terms_<lang>.json` written before are renamed on
  read, so existing work and ratings still load.
- Glossaries moved to `glossary/<source>/<target>.csv`; the ASR initial prompt
  reads only the source language's glossary.
- Edge output keeps the `_EDGE-PLUMBING-ONLY` name and the review banner only
  when edge stands in for the configured engine; a language routed to edge on
  purpose (`tts.engine_by_lang`) is the real dub. Verdict ingestion still refuses every edge
  language.
- `lab/bakeoff.py` (824 lines) is a package, `lab/bakeoff/`: `variants`
  (incumbent, gate, row keys, grids), `scoring`, `tuning` (tune-lite),
  `scorecard` (results and reports) and `runner` (`run`). No behaviour change;
  `dubadabidu bakeoff` and its reports are unchanged.

### Removed
- The RunPod provider, `docker/Dockerfile` and the GHCR image workflow
  (`.github/workflows/image.yml`), and the prebuilt-venv branch of the
  bootstrap that only that image used.

### Fixed
- `s5_fit` no longer reports qwen as "not installed" on a machine that has
  `qwen_tts` but not `faster_qwen3_tts` when `tts.qwen_fast` is off or unset.
  The availability check demanded the fast package whenever `qwen_fast` was not
  explicitly false; the loader only uses it when `qwen_fast` is true.
- s3 writes the same manifest bytes however its language threads finish: each
  line's translations, `stages` and `translation_models` are saved in language
  order. Before, two runs of the same translation could differ in key order.

## [1.0.0] — 2026-11-25

Release cleanup. No pipeline logic, default config values or model choices
changed; the only locked-version changes are PyAV 18.1.0 → 18.1.1 and edge-tts
7.2.8 → 7.3.1 (below).

### Added
- `doctor` warns, without failing, when `pedalboard` is missing while
  `mix.master.enabled` is on (s6 would stop) and when ffmpeg has no
  `rubberband` filter (s5 falls back to atempo).
- `CHANGELOG.md`; a Roadmap section in the README.
- `SPDX-License-Identifier: AGPL-3.0-or-later` header on every Python file.
- Type annotations on every public function (no `Any`).

### Changed
- `AUTOPILOT.md` trimmed to the current design.
- `config.gemini.yaml`: the "hybrid" block now describes the existing
  `translation.reflect_model`; the Gemini model id is marked unverified.
- `qc.stress_mfa` requires `DUB_MFA_SCRATCH`; `qc.stress_detect` and
  `qc.stress_mfa` take the compare export path as an argument;
  `qc.axis_check` / `qc.stress_var` find the repo relative to themselves.
  (Research tools only; they previously had one machine's paths baked in.)
- The s8 EDGE-fallback warning goes through logging; the pedalboard install
  hint says `uv sync --extra master`.
- Config schema: `translation.avoid_mis_stressed` declares the default the code
  actually uses (`true`); the docstring no longer claims stages receive
  `model_dump()`.

### Removed
- `IMPROVEMENT_PLAN.md`, `PLAN_v0.5.md` (open items moved to the README
  Roadmap; `git show d7ffdc6:<file>` for the originals).
- `qc/stress_wer.py` (no entry point or importer; `git show d7ffdc6:qc/stress_wer.py`).
- Dead code: `text_norm.marked_words`, `stress_consensus.status_quo`, and tune's
  unreachable chatterbox-era R2 parameter sweep (`tune.rounds: [R2]` is still
  accepted and logged as skipped).
- `FIXES.md` is no longer tracked: it is the autopilot's runtime log.

### Fixed
- `av<19` is now also a `[project]` dependency, so an install from the wheel
  carries it: `[tool.uv]` constraints do not travel in package metadata, and an
  unlocked install resolved PyAV 19.0.2 on Linux/Python 3.12 (the 0.5.0 ASR
  crash).
- PyAV locked at 18.1.1: 18.1.0 was yanked upstream (double free when decoding
  audio with custom channel layouts). 18.1.1 is newer than the global
  `exclude-newer` date, so `[tool.uv] exclude-newer-package` exempts av alone.
- edge-tts 7.3.1: the service now answers 7.2.8 with HTTP 403 for every voice,
  which broke `--engine edge` and the s8 EDGE fallback.
- Stale comments: chatterbox/CosyVoice references in `device.py`, `prep.py`,
  `tune.py`, `s3_translate.py`; the Python range in the CI workflow; FINDINGS §5
  item 1 marked closed, duplicate paragraph removed.

## [0.5.0] — 2026-11-24

Review release. `pyproject.toml` still said 0.4.0 at the time.

### Added
- `uv.lock` pins the whole stack (torch/torchaudio 2.11.0, `+cu128` on Linux);
  `requirements.txt` is generated from it; ruff and `uv lock --check` in CI.
- Typed config (`pipeline/config_schema.py`, pydantic, `extra="forbid"`) and
  manifest TypedDicts.
- Prebuilt pod image (`docker/Dockerfile`, `.github/workflows/image.yml`), used
  only when its lock stamp matches.
- `doctor` checks that the translation endpoint still serves the configured
  models; s3 records the model that answered.
- `remote run` over several videos shares one pod and one pod-side process.
- Per-language qwen checkpoint (`tts.qwen_model_dir_by_lang`) and the ru-stress
  fine-tune A/B arms (`experiments.yaml` `ru-ft-*`), refuted (FINDINGS §2.1r).
- `qc/judge.py`: Audiobox Aesthetics validated against 72 rated groups,
  refuted (FINDINGS §2.1s).

### Changed
- RunPod client moved to REST v2 (v1 retired 2026-11-15).
- Translation model `deepseek-flash` (`deepseek-v4-flash` retired).
- Licensed under AGPL-3.0-or-later.

### Fixed
- `remote run` works end to end as a Mac → RunPod → Mac loop.
- `av<19` constraint: PyAV 19 broke faster-whisper on the pod's Python 3.12.

## [0.4.x] — 2026-07-10 to 2026-08-13

Unreleased series (version stayed 0.4.0). Highlights, oldest first:

### Added
- Soft-anchor timeline (s5/s6/s7): dubs may drift up to `fit.drift_max_s`.
- Composite take ranking (windowed MOS + f0 + speaker similarity), verdict
  flywheel (`dubadabidu verdicts`, `ratings_<lang>.json`), `dubadabidu refit`.
- RunPod lifecycle automation (`dubadabidu remote`): provision → run → always
  terminate, budget cap, pod-side watchdog, `--reuse` / `--keep-alive`.
- Stackable `--overlay` configs and provider overlays.
- Engine bake-off (`dubadabidu bakeoff`), tune-lite, listening, blind-rating
  and same-sentence comparison pages.
- `python -m pipeline.course` (many videos, one pod) and
  `python -m pipeline.experiments` (queue experiments on one pod).
- qwen fast path (`tts.qwen_fast`, CUDA graphs), reference trim and runaway guard.
- BS-RoFormer separation (demucs kept as the fallback, `.[sep]` extra);
  mlx-whisper ASR on Apple Silicon (`.[mac]`); s6 mastering chain (`.[master]`).
- `FINDINGS.md` + `runs.jsonl` knowledge ledger; CI with a config/stage audit.

### Changed
- Engine roster cut to qwen (Qwen3-TTS 1.7B Base) for all five languages;
  per-engine venvs merged into one.
- Python 3.12 pod image, torch 2.11, numpy 2.

### Removed
- chatterbox, cosyvoice, voxcpm, indextts engines; the 0.6B qwen variant.
- Russian stress marks in production, reduction respelling, and lexical
  avoidance (each refuted, FINDINGS CLOSED table).

### Fixed
- Many correctness fixes found by audit: production routed to the wrong engine,
  a config key that never existed, every dub track encoded at 96 kHz, six audio
  tracks flagged default, Whisper repetition loops, WER normalisation of numbers
  and ё, and remote-run bugs (shell quoting, port mapping, budget units).

## [0.3.0] — 2026-07-09

Initial commit: Ukrainian → multilingual dubbing pipeline (s1–s8 + QC), plus
autopilot M1 (spec-driven loop, batch report, `.env` contract).

## [0.2.0] — before the repository

Console command `dubadabidu`, `doctor`, `report`, device auto-detection, unified
TTS module with retries, `--engine edge`, LLM translation with retry and
checkpointing, first unit tests.

[1.0.0]: https://github.com/rodergstep/dubadabidu/compare/d7ffdc6...v1.0.0
