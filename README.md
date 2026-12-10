# dubadabidu — Ukrainian/Russian → multilingual AI dubbing

dubadabidu turns a lesson video spoken in Ukrainian or Russian into one MP4 with
dubbed audio tracks and soft subtitles in other languages, **in your own cloned
voice**.

`input/lesson01.mp4` → `output/lesson01_multi.mp4` (the video stream copied,
plus one audio track and one subtitle track per language), and one
`output/lesson01_<lang>.mp4` per language as well (`mux.per_language`).

It is built for voice-over content with loose sync: a dub may drift a little
against the source (`fit.drift_max_s`) rather than being squeezed to fit.

## Languages and voices

| Language | Source | Target | Voice (all clone you) |
|---|---|---|---|
| Ukrainian (uk) | yes (default) | yes | ZONOS3-Mini |
| Russian (ru) | yes | yes | ESpeech-TTS-1, reading RUAccent stress marks |
| English, French, German, Spanish (en, fr, de, es) | no | yes | Qwen3-TTS 1.7B |

- **How the voices were chosen:** the ru and uk voices won blind listening
  tests on 2026-12-09 (`ledger/FINDINGS.md` §2.1u). For Russian, ESpeech was
  picked best in 16 of 20 sentences against the previous voice (Qwen3-TTS) and
  ZONOS3, and was never marked unusable. For Ukrainian, ZONOS3 was picked best
  in 19 of 19 against the previous voice (edge-tts, which does not clone).
- **Where routing lives:** the table is `src/dubadabidu/core/languages.py`.
  `tts.engine_by_lang` or `--engine` overrides it.
- **Choosing targets:** the default target list is `languages: [en, fr, de,
  es, ru]` in `config.yaml`. A video is never dubbed into its own language.
- **Russian input:** stack `--overlay config.source-ru.yaml`, and name the
  targets you want, since Ukrainian is not in the default list. For example,
  `--langs en,fr,de,es,uk`.
- **Not yet tested on a full video:** neither ESpeech nor ZONOS3 has dubbed a
  complete video yet (see Roadmap).

## How it runs

Your computer drives everything, and only speech synthesis needs an NVIDIA GPU.
`dubadabidu remote run` rents a GPU instance on [Vast.ai](https://vast.ai) for
that step, then destroys it. The source video never leaves your machine. The
right-hand column below shows where `remote run` runs each stage; a plain
`dubadabidu run` runs all of them on your machine.

```
s1_extract     ffmpeg audio + BS-RoFormer vocal/background separation   local
               (separation.backend: demucs is the fallback)
s2_transcribe  Whisper large-v3: mlx-whisper on Apple Silicon,          local
               faster-whisper elsewhere → utterance manifest
s3_translate   LLM translation (any OpenAI-compatible endpoint):        local
               glossary, draft → reflect → adapt, sized to each
               segment's time slot, shorter variants for s5
s4_synthesize  voice cloning per the table above, best-of-N takes;      GPU
               ESpeech and ZONOS3 run as worker processes in their
               own Python environments
s5_fit         soft-anchor timeline; per segment: as-is → stretch       GPU
               ≤ 1.12× (rubberband, else atempo) → a shorter variant
               → an LLM emergency shorten → flagged as overflow
s6_mix         per-segment level match, mastering, ducked background,  local
               loudness normalised to -16 LUFS
s7_subtitles   one SRT per language from the placed dub timing          local
s8_mux         one MP4: video copy + audio tracks + mov_text subtitles  local
```

`dubadabidu qc` checks the result afterwards. It back-transcribes every dub to
catch dropped or invented words (WER), and scores each segment for speaker
similarity, MOS and pitch variation.

`work/<video>/manifest.json` holds everything about a video in one editable
JSON file. Fix a transcript or a translation there and re-run from s4: a
content-hash cache re-synthesizes only the segments that changed.

## Requirements

- **The machine you run it from:** an Apple Silicon Mac or Linux x86_64, with
  Python 3.12 to 3.14 (the GPU instance runs 3.12; 3.14 is what the Mac
  setup is tested on).
- **Tools:** [uv](https://docs.astral.sh/uv/), and `ffmpeg` 7.x on `PATH`. An
  ffmpeg built with librubberband stretches more cleanly; without it s5 uses
  atempo, and `doctor` tells you which you have.
- **Translation:** an API key for an OpenAI-compatible chat endpoint. DeepSeek
  is the default; OpenAI, LM Studio and Ollama also work (see Configuration).
- **Cloned voices:** a Vast.ai account with credit, its API key, and an SSH key
  pair. You don't choose the GPU yourself: `configs/config.gpu.yaml` searches
  for an offer that meets all of these, cheapest first:
  - at most $0.70/h, including disk;
  - at least 16 GB of GPU memory and compute capability 8.0 or higher;
  - a CUDA 13.0 or newer driver;
  - 80 GB of disk.
- **Your voice:** a few clean voice clips (see "Reference voice").

## Quickstart

### 1. Install

```bash
git clone https://github.com/rodergstep/dubadabidu && cd dubadabidu
```

```bash
uv sync --extra dev --extra sep --extra mac --extra master
```

```bash
brew install ffmpeg
```

```bash
cp .env.example .env
```

Put your keys in `.env`: `TRANSLATE_API_KEY` for translation and
`VAST_API_KEY` for remote runs.

The extras:
- `sep`: RoFormer/demucs vocal separation.
- `mac`: mlx-whisper.
- `master`: the s6 mastering chain. It uses pedalboard (GPLv3) and is on by
  default in `config.yaml`; without the extra, set `mix.master.enabled: false`.
- `judge`: offline research judges, not needed for dubbing.

On Linux, drop `--extra mac` and install ffmpeg with
`apt install --no-install-recommends ffmpeg`.

```bash
uv run dubadabidu doctor
```

`doctor` checks:
- ffmpeg and the compute device;
- the Python packages and the reference clip;
- the translation key, and that the endpoint serves the configured models;
- with `VAST_API_KEY` set, the SSH key, plus any GPU instance on your account
  that dubadabidu isn't tracking.

### 2. Local run: plumbing check, no GPU, no cloning

Put a video at `input/lesson01.mp4`, then:

```bash
uv run dubadabidu run input/lesson01.mp4 --engine edge --langs en
```

This runs every stage with free Microsoft Edge voices instead of cloning.
`--engine edge` takes over every language, ru and uk included. The output is
deliberately named `output/lesson01_multi_EDGE-PLUMBING-ONLY.mp4`: it checks
the chain (separation, transcription, translation, fitting, mixing, muxing),
not the voice.

### 3. Remote run: your cloned voice on a Vast.ai GPU

The instances are reached over SSH with `~/.ssh/id_ed25519`; its `.pub` is
attached to each instance. To use a different key, set `remote.ssh_key` in
`configs/config.gpu.yaml`. If you have no key yet, create one:

```bash
ssh-keygen -t ed25519
```

Transcribe locally, then **hand-review the source text** (`text_src`) in
`work/lesson01/manifest.json`. One fix there carries into every language:

```bash
uv run dubadabidu run input/lesson01.mp4 --to s2_transcribe
```

See what a run would rent. This is free and rents nothing:

```bash
uv run dubadabidu remote offers --overlay config.gpu.yaml
```

Then run it. Translation runs locally, synthesis and fitting run on the GPU
instance, and mixing, subtitles and the mux run locally again:

```bash
uv run dubadabidu remote run input/lesson01.mp4 --overlay config.gpu.yaml --budget 5
```

`--budget` is a hard dollar cap: the instance is destroyed when it is reached.
Vast.ai has no server-side self-destruct, so three more layers back that cap
up:
- a detached local reaper process;
- an on-instance watchdog that deletes the instance with that instance's own
  key (your account key never reaches it);
- `remote status`, which exits non-zero and prints the destroy command for any
  instance dubadabidu isn't tracking.

Several videos in one command share one instance. Check that nothing is left
running:

```bash
uv run dubadabidu remote status
```

Then score the result:

```bash
uv run dubadabidu qc input/lesson01.mp4
```

Edit the flagged segments in the manifest and re-run with
`--from s4_synthesize`. For a closer look:
- `dubadabidu evaluate` scores every segment;
- `dubadabidu review` builds worst-first review pages
  (`work/<video>/review_<lang>.html`);
- `dubadabidu verdicts <video> <export.json>` writes your accept/reject calls
  back into the manifest and the ratings ledger (`ledger/ratings_<lang>.json`).

## Commands

```
dubadabidu doctor                          check the environment
dubadabidu run <video...>                  all stages (--from/--to, --langs, --engine, --force, --keep-going)
dubadabidu stage <stage> <video...>        one stage
dubadabidu preamble <video>                pass 1: s1 + s2 + reference candidates, then a pause to review text_src;
                                           pass 2: s3 for one language + reference pick (synthesizes)
dubadabidu qc | report | evaluate | review <video>
dubadabidu verdicts <video> <export.json>  write review-page verdicts back
dubadabidu dub <job.json> [--events -]     voice text another app already approved (see below)
dubadabidu serve [--port 8765]             the same, as a local HTTP API shaped like ElevenLabs'
dubadabidu voices list | add <req.json> | rm <id> | statement <name> <lang>
                                           the consent-gated voice library (see below)
dubadabidu batch [video...]                per-video × per-language matrix
dubadabidu autopilot <video...>            spec-driven accept/fix loop (docs/AUTOPILOT.md)
dubadabidu refit                           propose qc weights from your ratings (never applies them)
dubadabidu migrate [video...] [--apply]    rename text_uk → text_src in old work files (dry run by default)
dubadabidu bakeoff | tune | prep <video>   engine and reference experiments
dubadabidu remote status | offers | kill | destroy <id> | smoke | setup-check
dubadabidu remote run | bakeoff | autopilot | preamble <video...>
python -m pipeline.course <dir|videos...>  a whole course on one GPU instance (from a clone)
python -m pipeline.experiments ...         queue experiments (specs/experiments.yaml) on one instance
```

`remote` subcommands:

| Subcommand | What it does |
|---|---|
| `status` | the tracked instance and every instance on the account, with what each bills |
| `offers` | free: the offers a run would try, cheapest first |
| `kill` | destroys the tracked instance |
| `destroy <id>` | destroys an untracked instance (the fix `status` prints) |
| `smoke` | rents one instance, runs `nvidia-smi`, destroys it |
| `setup-check` | installs every engine on one instance and reports which ones import |

`remote` flags:
- `--budget USD`: the hard cap; the default is `remote.budget_usd`.
- `--keep-alive`: leave the instance up to debug over SSH. The reaper and
  watchdog still fire at the deadline.
- `--reuse`: attach to the instance a `--keep-alive` run left behind.

Every command works on a **project directory**, which holds `config.yaml`,
`glossary/`, `ref/`, `.env` and `work/`. A clone of this repository is one.
dubadabidu picks the directory in this order:
1. `--project DIR`;
2. `$DUBADABIDU_HOME`;
3. the nearest directory above the current one that holds `config.yaml`.

`doctor` prints which one it used. `python -m dubadabidu` is the same CLI.

## Dubbing approved text from another app

`dubadabidu dub job.json` is the entry point for a host app that owns the
transcript and the translations and has already put them through review
(artvision-intl is the first). It never transcribes or translates: it runs s1
for the background bed, then s4 to s7 (s8 only with `options.mux`), so the dub
speaks the approved text and nothing else.

```json
{
  "version": 1,
  "job_id": "yt-dQw4w9WgXcQ",
  "source": {"media": "/abs/lesson.m4a", "language": "uk"},
  "voice": {"reference_wav": "/abs/me.wav", "reference_text": "..."},
  "segments": [{"id": "s1", "start": 0.0, "end": 2.4, "text": "Привіт"}],
  "targets": {"en": [{"id": "s1", "text": "Hi", "variants": []}]},
  "options": {"allow_llm_shorten": false, "mux": false, "output_dir": "/abs/out"}
}
```

- **The contract** is `src/dubadabidu/core/job.py`. Every target must
  translate every segment; segments are in time order and do not overlap;
  unknown keys fail. Relative paths are relative to the job file.
- **Wording stays approved:** with `allow_llm_shorten: false`, the default, a
  segment that does not fit its slot even with its `variants` is flagged
  `overflow` instead of being rewritten by an LLM.
- **Several speakers:** `"speakers": {"guest": {"voice_id": "..."}}` maps a
  speaker label to a voice, and a segment names its label in `"speaker"`.
  Segments without a speaker use `voice`. The labels come from the host's
  diarization. Segments still must not overlap, so the host splits crosstalk
  into turns.
- **Where synthesis runs:** `options.compute` is `auto` by default. Synthesis
  runs on this machine when it has a CUDA GPU with at least 16 GB and every
  engine the job needs installed; otherwise it goes to a rented Vast.ai
  instance, the same way `remote run` does: s4 and s5 run on the pod, and
  everything else runs here. Remote synthesis needs `VAST_API_KEY` and
  `--overlay config.gpu.yaml`. `options.budget_usd` caps the rental, and
  defaults to `remote.budget_usd`. `local` and `remote` force one or the
  other. The job's voices are copied into `work/<job_id>/voices/` so the pod
  receives them.
- **Re-submits are incremental:** the same `job_id` reuses `work/<job_id>/`,
  so only segments whose text or timing changed are synthesized again.
- **Progress:** `--events -` writes one JSON object per line to stdout
  (`job_start`, `stage_start`, `stage_done`, `job_done`, `job_failed`) and moves
  every other output to stderr. `--events FILE` appends them to a file.
- **Result:** `result.json` in the output directory (default
  `work/<job_id>/out/`) lists each language's files (`dub_<lang>.m4a`, the
  vocals-only WAV, the SRT) and, per segment, the fit verdict, the text actually
  spoken, the placed timing and `needs_review`, which is set when the dub speaks
  a shorter variant, overflowed, or drifted past its budget.

### The local API

`dubadabidu serve` puts the same jobs behind a local HTTP API whose routes and
field names follow ElevenLabs' dubbing API, so a client can switch between the
two with little change:

| Route | What it does |
|---|---|
| `POST /v1/dubbing` | queue a dub; the body is the job JSON above, with absolute paths. Returns `dubbing_id` and `expected_duration_sec` (a rough hint) |
| `GET /v1/dubbing/{id}` | `status` is `dubbing`, `dubbed` or `failed`, plus `stage`, `queue_position`, `error` and `media_metadata` |
| `GET /v1/dubbing/{id}/audio/{lang}` | the dubbed track (m4a) |
| `GET /v1/dubbing/{id}/transcript/{lang}?format_type=srt` | the subtitles |
| `GET /v1/dubbing/{id}/result` | `result.json`, with per-segment `needs_review` |
| `GET /v1/dubbing/{id}/events` | the progress events so far |
| `GET /v1/dubbing` | every dub |
| `DELETE /v1/dubbing/{id}` | cancel and forget |

- **One dub at a time:** the rest queue, and each dub runs as its own
  `dubadabidu dub` process. Dubs live under `work/.api/`, and a restarted server
  re-queues unfinished ones.
- **Security:** it binds `127.0.0.1`, and every request needs an `xi-api-key`
  header: `$DUBADABIDU_API_KEY`, else a key generated once into `.api_key`
  in the project (git ignores it). Requests from a browser page (an `Origin`
  header) are refused unless that origin is allowed with `--allow-origin`,
  for example `--allow-origin tauri://localhost`.
- **Settings:** `--overlay`, `--engine`, `--config` and `--project` given to
  `serve` apply to every dub it runs.

### Other people's voices: the consent gate

The configured voice (`tts.reference_wav`) is the project owner's. Anyone
else's voice enters the library, `voices/` in the project (git ignores it),
only with a recorded consent from that person:

1. They record a **sample** of 6 to 12 seconds, and you write down its exact
   transcript. One clip serves every engine; ESpeech caps it at 12 s.
2. They read the **consent statement** aloud, recorded separately.
   `dubadabidu voices statement "Olena" uk` prints it (uk, ru or en):
   > Я, Olena, даю згоду на створення синтетичної копії мого голосу в dubadabidu для озвучення мого власного контенту.
3. `dubadabidu voices add req.json`, where `req.json` is
   `{"name", "language", "sample", "sample_text", "consent"}`. Whisper checks
   the consent recording says the statement (WER at most 0.25), and ECAPA checks
   that both recordings are the same speaker (cosine at least 0.50). If either
   fails, nothing is stored and the reasons are printed. If both pass, the
   recordings, their SHA-256 and the scores are stored with the voice.

A job then names `"voice": {"voice_id": "..."}`. Each dub re-checks the
recordings' hashes, and every engine clones from the voice's own sample: a
configured `tts.engine_reference` is ignored, so ESpeech can't fall back to
the owner's clip. The API has the same operations under `/v1/voices`.

This stops casual misuse, such as cloning someone from a downloaded clip. It
does not prove identity: someone who can record the person reading the
statement passes it.

## Configuration

`config.yaml` is the base, and overlays are deep-merged over it, left to right.
`--overlay NAME` looks for NAME in the project root, then `configs/`, then
`configs/experiments/`, so you can give an overlay's file name alone:

| File | What it sets |
|---|---|
| `config.yaml` | every setting, with defaults for local runs |
| `configs/config.gpu.yaml` | the GPU profile: engine settings, takes, the voice references, the Vast.ai offer search (price cap, CUDA floor, disk), engine installs, budget, runtime cap |
| `configs/config.source-ru.yaml` | Russian input (`source_language: ru`) |
| `configs/config.deepseek.yaml` | translation via DeepSeek; the remote `run`, `autopilot` and `preamble` tasks add it on the instance |
| `configs/config.gemini.yaml` | translation via Google Gemini's OpenAI-compatible endpoint. Its model id is **unverified**: run `doctor` before using it |
| `configs/experiments/config.exp.*.yaml` | experiment arms, the record behind `ledger/FINDINGS.md` |

```bash
uv run dubadabidu run input/lesson01.mp4 --overlay config.gpu.yaml --overlay config.gemini.yaml
```

Every key is checked against `src/dubadabidu/core/config/schema.py`, the only
place a default lives, so a typo fails with its dotted path instead of being
ignored.

### Translation backend

s3 talks to any OpenAI-compatible chat endpoint, configured under
`translation:`. The key comes from the environment variable that
`translation.api_key_env` names (`TRANSLATE_API_KEY`).

| Provider | `base_url` | `model` | `response_format` | key |
|---|---|---|---|---|
| **DeepSeek (default)** | `https://api.deepseek.com` | `deepseek-flash` | `json_object` | real key |
| OpenAI | `https://api.openai.com/v1` | e.g. `gpt-5-mini` | `json_object` | real key |
| LM Studio (local) | `http://127.0.0.1:1234/v1` | e.g. `google/gemma-4-e4b` | `json_schema` | any non-empty string |
| Ollama (local) | `http://localhost:11434/v1` | e.g. `qwen3:32b` | `json_object` | any non-empty string |

Notes:
- `translation.reflect_model` runs only the critic pass on a stronger model.
- Small local models can drop segments. If you see
  `LLM dropped segments … re-run s3`, lower `translation.batch_size`.
- For local endpoints, `translation.max_context_chars` caps the transcript
  context.
- A wrong `response_format` produces errors like
  `'response_format.type' must be 'json_schema' or 'text'`.

### Reference voice

Record 2–4 clean clips of your voice, 15–20 s each: a quiet room, no music, a
natural teaching tone. `ref/README.txt` has the checklist. Put them in `ref/`,
which git ignores, and set `tts.reference_wav`.

- **Pick one, don't sweep:** `dubadabidu tune` and `dubadabidu prep` help you
  choose a reference, but the reference is a curated asset. Per-video
  references measured worse (FINDINGS §2.2).
- **Length:** `tts.reference_max_s` trims the clip; for Qwen3-TTS, quality
  climbs up to about 15 s and then degrades.

Each engine clones from something different:

| Engine | Clones from |
|---|---|
| Qwen3-TTS (en, fr, de, es) | `tts.reference_wav`, as a speaker embedding only |
| ZONOS3-Mini (uk) | `tts.reference_wav`, audio only |
| ESpeech-TTS-1 (ru) | its own sample, **audio plus its exact transcript**, at most 12 s |

ESpeech copies the recording quality and pace of its sample, so it gets its own:
`tts.engine_reference.espeech` in `configs/config.gpu.yaml` names a WAV under
`ref/engine/` and its transcript.
- **Pick a bright clip:** in a blind tie-break a bright 8.9 s clip won 13 of 15
  against the next best (FINDINGS §2.1w).
- **Transcribe it exactly:** record your own clip and transcribe it word for
  word. A transcript that doesn't match the audio corrupts every take. The
  same applies to `tts.reference_text`, which goes with `tts.reference_wav`.

The GPU profile installs ESpeech and ZONOS3 on the instance. To run either one
on another machine, point `tts.engine_python.<engine>` at its Python
interpreter.

## Cost

- **Measured cost:** about **$1.10–1.22 per hour of video for 5 target
  languages** (~$0.22 per language), plus a few minutes of fixed setup per GPU
  instance. This comes from `ledger/runs.jsonl` and was measured on the
  previous GPU provider, before the move to Vast.ai.
- **What Vast.ai bills,** set by each host:
  - an hourly price while the instance runs (GPU plus disk, capped at $0.70);
  - disk by the hour, which continues after a stop until the instance is
    destroyed;
  - bandwidth per GB, both ways. A fresh instance downloads about 20 GB.

  `remote offers` shows all three, and each run's ledger row records them with
  an estimated bandwidth bill.
- **Translation:** DeepSeek costs well under $1 per video.

Re-derive the number from your own runs instead of quoting it:

```bash
uv run python -c "from dubadabidu.core.runlog import cost_per_video_hour as c; print(c())"
```

Always cap a run with `--budget` and check `remote status` afterwards.

## Development

```bash
uv run pytest -q
```

```bash
uvx ruff check .
```

The code is one package, `src/dubadabidu/`, in layers:
- cli
- workflows
- lab and infra
- review
- stages
- qc
- engines
- core

`tests/` mirrors the layers, and `tests/test_layers.py` rejects an import that
reaches upward. `docs/ARCHITECTURE.md` has the map, the config rules and the
checks that prove a refactor changes no output. `research/` holds the one-off
experiments behind FINDINGS and is not shipped.

To use a built wheel instead of the clone, install it into any environment and
point it at a project directory:

```bash
uv build && uv pip install dist/dubadabidu-1.0.0-py3-none-any.whl
```

```bash
dubadabidu --project ~/dubbing doctor
```

After changing a dependency in `pyproject.toml`, run `uv lock` and then
`scripts/export_requirements.sh`. `requirements.txt` is the generated Linux
export used on the GPU instance, with `+cu130` torch, and CI checks that it is
current.

Pinned versions that matter, and the reasons, are commented in
`pyproject.toml`:
- `transformers==4.57.3`;
- `av<19`;
- torch 2.14.1 from the cu130 index on Linux;
- torchaudio 2.11.1.

Glossaries live in `glossary/<source>/<target>.csv`. Measured results and
closed questions are in `ledger/FINDINGS.md`. Read its CLOSED table before
paying for a GPU.

## Roadmap

Open work, in order. Everything else from the earlier planning documents is
done, or closed by evidence (`ledger/FINDINGS.md`, CLOSED table).

**Next**
1. **Validate Vast.ai live** (`docs/MIGRATION_VAST.md` §8), cheapest first:
   - `remote status` and `remote offers`;
   - `remote smoke`;
   - the kill-switch drill;
   - `remote setup-check`.
2. **One full ~1 h lesson end-to-end** in all 5 target languages
   (`python -m pipeline.course`), with wall clock and cost recorded in
   `ledger/runs.jsonl`.
   - It is also the first full video for ESpeech (ru) and ZONOS3 (uk). Their
     takes ran 25–35% longer than the previous voices', so fitting them to the
     timeline is untested (FINDINGS §2.1u), and a listener should hear the
     finished tracks.
   - Re-test `tts.best_of: 2` on it: how often is the shipped take marked
     unusable?
3. **The 20-video batch** (~15 min of review per video on worst-first pages),
   then publish per-language audio: YouTube multi-language audio, with the
   per-language MP4s as the fallback.
4. **Widen the batch languages:** change `specs/batch.yaml` `policy.langs` from
   `[en]` to all five targets. This is a human edit.

**Deferred, each with its trigger**
- Enhancement / bandwidth pass: when 24 kHz dullness is audible through real
  speakers. For ESpeech, more steps and an EQ were inaudible (FINDINGS §2.1v);
  the reference clip mattered more (§2.1w).
- RVC timbre training: when voice-fidelity complaints return at scale.
- WhisperX re-cut of the subtitles to dubbed timing: when there are
  subtitle-timing complaints.
- Gradio UI / multi-GPU s4: if this becomes a product.
- Cross-model ASR consensus (catches silent omissions) and f0/wer scoring on
  the GPU: FINDINGS §5.
- `pyright --basic` in CI on `src/`.

Comments tagged `PLAN_v0.5 Pn` or `IMPROVEMENT_PLAN Phase X` refer to planning
documents retired in 1.0.0. Read them with `git show d7ffdc6:PLAN_v0.5.md`
and `git show d7ffdc6:IMPROVEMENT_PLAN.md`.

## License

dubadabidu is licensed under the **GNU Affero General Public License v3.0 or
later** (AGPL-3.0-or-later); see [`LICENSE`](LICENSE). If you run a modified
version as a network service, you must offer its source to that service's users.

The licence covers this code only. Model weights and third-party engines keep
their own licences, and the audio this pipeline produces is not covered by the
AGPL. `THIRD_PARTY.md` lists the engine stack and its obligations:

- Qwen3-TTS (en, fr, de, es): Apache-2.0, no watermark.
- ESpeech-TTS-1 (ru) and ZONOS3-Mini (uk): the weights are Apache-2.0 and the
  ZONOS3 code is MIT. `espeak-ng` (GPL) is not installed, because ZONOS3's
  phonemizer group is opt-in.
- edge-tts (`--engine edge`, the plumbing check) uses Microsoft's online
  voices. It is not used for a real dub.
- `pedalboard` (s6 mastering) is GPLv3 and opt-in (`--extra master`). It only
  processes audio, so its output is not a derivative work.
- XTTS-v2 (Coqui CPML, non-commercial) and Fish-Speech (CC-BY-NC weights) are
  deliberately not wired in.

Release history: `CHANGELOG.md`.
