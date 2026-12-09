# Architecture

How the code is laid out and the rules that keep it that way. The plan that
produced this layout, with the reasoning behind each decision, is
[`ARCHITECTURE_PLAN.md`](ARCHITECTURE_PLAN.md).

## Layers

Everything that ships is one package, `src/dubadabidu/`. A module may import
from its own layer and the layers below it, never above:

```
cli          argument parsing, doctor, report, the remote commands, the
             local API (server.py)
workflows    multi-step flows: preamble, autopilot, course, migrate, job (dub)
lab          experiments: bakeoff, tune, prep, the experiment queue
infra        the remote GPU lifecycle (infra/remote/)
review       human-facing pages and verdict ingestion, refit
stages       s1_extract … s8_mux, one module per stage
qc           metrics, back-transcription, take selection, evaluation
engines      asr, llm (the chat client), tts/ (qwen, edge, and the worker
             client for espeech and zonos3)
core         config, manifest, languages, project root, ledger paths, logic
```

`lab` and `infra` sit side by side: neither imports the other.

`research/` holds one-off analysis tools. They may import the product;
the product never imports them.

`tests/test_layers.py` builds the import graph from the source, lazy imports
inside functions included, and fails on any upward edge. Its allowlist of
exceptions is empty.

## Where things live

| Path | What |
|---|---|
| `config.yaml` | the base config (project root) |
| `configs/` | provider and profile overlays (`config.gpu.yaml`, `config.deepseek.yaml`, …) |
| `configs/experiments/` | experiment arms (`config.exp.*.yaml`) |
| `ledger/` | the evidence: `FINDINGS.md`, `runs.jsonl`, ratings, comparisons, judge validation, the stress lexicon. Append-only by convention; code reaches it through `core/ledger.py` |
| `specs/` | `experiments.yaml` (the experiment queue), `batch.yaml` (the autopilot batch spec) |
| `ref/` | reference voice clips; `ref/engine/` holds per-engine samples (`tts.engine_reference`) |
| `work/<video>/` | everything a run writes: manifest, audio, subtitles, reports, bake-offs |
| `glossary/<source>/<target>.csv` | translation glossaries |
| `src/dubadabidu/prompts/` | the s3 prompt templates (package data) |
| `pipeline/`, `qc/` (root) | clone-only shims so `python -m pipeline.course` and `python -m qc.blind` keep working; not in the wheel |

## Project root

The CLI works on a project directory (config, glossary, ref/, work/, .env).
It is found in this order: `--project DIR`, then `$DUBADABIDU_HOME`, then the
nearest directory at or above the cwd that holds `config.yaml`, then the
checkout the package was imported from (`core/project.py`). `doctor` prints
which one was used. An installed wheel therefore runs anywhere with
`dubadabidu --project <dir> …`.

`--overlay NAME` looks in the project root, then `configs/`, then
`configs/experiments/`, so overlays are named by file name alone
(`core/config/loader.py`). A file name may exist in only one of those
directories (`tests/core/test_config_layout.py`).

## Config

`core/config/schema.py` is the only place a config default lives. The loader
deep-merges `config.yaml` and the overlays, then validates the merged result
into a frozen, typed `Config`. Every block forbids unknown keys, so a typo
fails at load time with its dotted path. Code reads attributes
(`cfg.tts.best_of`), never dict keys. `derive(block, **updates)` produces a
modified copy, for manifest overrides and bake-off grid points.

`scripts/scan_config_reads.py` lists every raw dict read of a config. The
checked-in inventory (`tests/config/reads_inventory.json`) is empty, and
`tests/config/` fails if a raw read or a default that disagrees with the
schema comes back.

## Languages

`core/languages.py` has one row per language: prompt name, Whisper code, Qwen
name, edge voice, subtitle tag, roles, forced engine, glossary lead-in, stress
marking. Adding a language is one row, plus a glossary file if wanted.

## TTS engines (`engines/tts/`)

Every take, first synthesis in s4 and the s5 retries alike, goes through
`synthesize()` in `engines/tts/__init__.py`, so caching and device handling live
in one place. The engine for a language is, in order of precedence:
`tts.engine_by_lang`, then the language table's forced engine (ru → `espeech`,
uk → `zonos3`), then `tts.engine` (`qwen`, which serves en, fr, de and es).

| Module | Engine | Runs |
|---|---|---|
| `qwen.py` | Qwen3-TTS 1.7B, through faster-qwen3-tts on CUDA | in-process, main venv |
| `edge.py` | edge-tts: free, no cloning, the local plumbing check | in-process, main venv |
| `worker.py` + `workers/espeech.py` | ESpeech-TTS-1 RL-V2 (F5-TTS) | its own environment |
| `worker.py` + `workers/zonos3.py` | ZONOS3-Mini | its own environment |

ESpeech and ZONOS3 cannot share the main venv's pins, so `worker.py` starts each
as one persistent process in its own environment: the model loads once, and
every take is one JSON line each way (`workers/_protocol.py`). The scripts in
`workers/` run as plain scripts inside that environment and import nothing from
`dubadabidu`, which is not installed there. The interpreter is the GPU
instance's path from `worker.SPECS` (installed by `remote.engine_setup`), unless
`tts.engine_python.<engine>` points somewhere else, such as a local install.
Worker audio is resampled to `tts.sample_rate`, so nothing downstream can tell
the engines apart. An engine that clones better from a different clip than
`tts.reference_wav` gets its own under `tts.engine_reference.<engine>`.

## Remote GPU (`infra/remote/`)

| Module | Holds |
|---|---|
| `provider.py` | the `Provider` protocol and its neutral vocabulary: `Created`, `Bill`, the states (STARTING/RUNNING/EXITED/FAILED/GONE), `Gone`, `NoDirectSsh`; `active(name)` |
| `vast.py` | `VastProvider`: the Vast.ai REST client, offer search and cost ranking, create body, the on-instance self-destruct; the only Vast-specific module |
| `orchestrator.py` | `provision` and `remote_run`: deadline, reuse, hotfix hold, ledger row, destroy |
| `state.py` | the state file (provider, instance id, deadline): what must be killed is what it records; the retry-then-verify `terminate` |
| `reaper.py` | the detached local process that destroys the tracked instance at its deadline |
| `transport.py` | ssh and rsync |
| `bootstrap.py` | what runs on the instance: setup script, apt step, task commands, engine installs |
| `diagnostics.py` | `remote smoke`, `setup-check`, `status` (the leak check), `offers`, `destroy` |

The provider-neutral modules reach Vast only through `provider.active()`.
Vast has no server-side self-destruct, so four kill layers stand in for it:
the client-side destroy (L1), the local reaper (L2), the on-instance watchdog
that deletes the instance with its own per-instance key (L3), and `remote
status` / `doctor` failing on any instance the state file does not track (L4).

## What proves a change is neutral

| Check | Pins |
|---|---|
| `tests/neutrality/` | the local pipeline end to end on a committed 6-second clip, with fakes at the third-party boundaries: manifest, audio and subtitle bytes, recorded LLM requests. The full mode, which runs when the ECAPA weights are in `work/.models/ecapa`, uses the real ECAPA and Distill-MOS models, so QC scores must match bit for bit. `scripts/neutrality_diff.py BASE [--full]` compares two revisions |
| `tests/golden/` | every `synth_hash` cache key across the config matrix, rendered prompts, instance-side commands, the create body and the offer search, CLI parsing and `--help` |
| `tests/infra/test_remote_characterization.py` | eight `remote run` scenarios against fake REST, ssh and clock: every call, state-file version and ledger row |
| `tests/config/` | config round trip, raw-read inventory, drift ledger |
| `tests/test_comment_census.py` | load-bearing comments (dates, FINDINGS references, measurements) survive moves |
