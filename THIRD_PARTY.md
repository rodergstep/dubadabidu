# Third-party TTS engines

Three engines clone the voice, one per language group:

| engine | languages | where it runs |
|---|---|---|
| Qwen3-TTS 1.7B (+ faster-qwen3-tts) | en, fr, de, es | the main venv (`.venv`) |
| ESpeech-TTS-1 RL-V2 | ru | its own environment, behind a worker process |
| ZONOS3-Mini | uk | its own environment, behind a worker process |

edge-tts (`--engine edge`) is the free, non-cloning plumbing check.

Qwen and everything else share ONE venv. Per-engine venvs once existed because
four engines had colliding pins — chatterbox hard-pinned torch 2.6.0 + numpy<2,
voxcpm wanted its own torch, cosyvoice needed setuptools<80 and a `.pth` hack.
Those three engines are gone, and chatterbox took its pin with it (2026-08-02).
ESpeech and ZONOS3 (2026-12-09) cannot share the main venv's pins, so they run
in their own environments instead (see their section below). The main venv's
constraint sets agree:

| package | qwen needs | locked in uv.lock |
|---|---|---|
| torch | `>=2.5.1` (faster-qwen3-tts) | `2.14.1` (`+cu130` on Linux) |
| transformers | `==4.57.3` (qwen-tts) | `4.57.3` (declared in pyproject) |
| huggingface-hub | `>=0.36,<1.0` | `>=0.36,<1.0` (declared in pyproject) |

### The main venv's stack

- **torch 2.14.1 / torchaudio 2.11.1**, declared in `pyproject.toml` and pinned
  in `uv.lock`. On Linux torch resolves from the **cu130** index
  (`[tool.uv.sources]`). torchaudio is no longer version-locked to torch: 2.11.1
  ships py3-none (stable-ABI) wheels requiring only `torch>=2.11`, from PyPI on
  both platforms. But "py3-none" is not CUDA-agnostic: the Linux wheel links
  `libcudart.so.13`, and no cu12x build of 2.11.1 exists (the pytorch indexes
  carry cu12x torchaudio only up to 2.11.0). So Linux torch must be cu13x; a
  cu126 torch failed `import torchaudio` on a GPU instance (2026-11-25). 2.15 exists only
  as cu132 (13.2 drivers). torchaudio cannot be dropped (speechbrain, distillmos,
  audiobox-aesthetics and Qwen3-TTS import it); the repo's own only call is
  `functional.resample`.
- **Host driver floor:** `remote.vast.min_cuda: "13.0"` (the offer search's
  `cuda_max_good >= 13.0`) must be at least torch's cu-build (13.0).
  History: a default-scheduled host once had a CUDA 12.4 driver, which is why
  torch sat at 2.6.0 until 2026-08-02; the filter fixed the HOST, not the pin.
- **The GPU instance installs the lock** (`uv sync --frozen` in `REMOTE_SETUP`),
  then each engine's `remote.engine_setup` snippet: qwen into the main venv,
  ESpeech and ZONOS3 into their own environments.
- Kept from the 2.6 era, still true: qc reads audio via **soundfile**, never
  `torchaudio.load` (it delegates to torchcodec from 2.9; a static test forbids
  it), and ECAPA + Distill-MOS scores are bit-identical across 2.6, 2.11 and
  2.14.1 (CPU; 2.11.0 vs 2.14.1 re-checked 2026-11-25 on 8 takes: embeddings,
  similarity, MOS and the resampled waveforms all equal to the bit), so
  historical scorecards stay comparable.

**PINNED 2026-07-31.** `config.gpu.yaml` checks out qwen at a fixed SHA and
installs `faster-qwen3-tts==0.3.2`, so a bake-off verdict is reproducible. These
repos move fast and their inference APIs drift; `engines/tts/qwen.py` targets
the APIs noted here.

## Removed engines — cosyvoice, voxcpm, indextts, chatterbox

Both adapters, install recipes, config blocks and tests were deleted. Git
history has everything, including CosyVoice's full seven-cause failure log and
the validated-but-unused install recipe: `git show <this commit>^:THIRD_PARTY.md`.

- **Chatterbox** (removed 2026-08-02) — the original incumbent. Dropped from
  the bake-off roster on 2026-07-30 for cost, then kept as an unused fallback
  until it was routed around entirely. CAVEAT, and it is the significant one:
  chatterbox and qwen were NEVER A/B'd head to head by ear. The bake-off
  selected qwen among CHALLENGERS while the incumbent sat outside the
  comparison, so "qwen is better than chatterbox" is not something this project
  measured. If the shipped audio disappoints, this is the first thing to
  revisit — `git revert` restores the adapter, and it took the RU acute-stress
  normalisation (`normalize_for_tts`) with it, which was chatterbox-only and
  never validated on any other engine.
- **CosyVoice 2/3** — installed and imported cleanly after six attempts at the
  build recipe, then never produced a single take in seven runs. Removed because
  three working engines existed and it had consumed more GPU time than all of
  them combined.
- **IndexTTS-2** — the best measured mos on the roster (2.739 with per-segment
  emotion transfer, vs qwen+fast's 2.112). Removed anyway: en/zh ONLY, so it
  could never serve four of the five targets, and ~2x qwen's cost with no cheap
  fix — [index-tts-vllm](https://github.com/Ksuriuri/index-tts-vllm) reports no
  acceleration for IndexTTS-2's GPT and is a vLLM server rather than a library,
  and [Faster IndexTTS-2](https://arxiv.org/html/2607.21042v1) (TensorRT-LLM) is
  a paper, not a package. Its `emotion_from_source` machinery
  (`with_source_emotion`, the `emo/` slice cutter, the GPU-side pre-cut) went
  with it — that was IndexTTS-2-only. CAVEAT: the measured "+0.346 mos from
  emotion transfer" was never actually verified, because `seg/indextts/` and
  `seg/indextts+emo/` turned out to hold identical files. Emotion transfer may
  have been worth more, or nothing; we shipped without finding out.
- **VoxCPM2** — worked well and was the ear's pick on 2026-07-30 (sim→real 0.804,
  the best of any engine). Removed because qwen+fast beat it on both speed
  (2.36 vs 2.92 s/take) and cost once qwen's kernel-launch bottleneck was fixed.
  CAVEAT worth recording: voxcpm's similarity lead (0.804 vs qwen's 0.614) was
  the one gap wider than the noise floor, and it was never settled by ear against
  qwen+fast before the cut. If cloned-voice identity later looks weak, this
  removal is the first thing to revisit.

## Qwen3-TTS — en, fr, de, es; 3 s clone (Apache-2.0)

Alibaba's open-weights TTS (0.6B/1.7B), ~4 GB VRAM, released 2026-01-22.
git-clone install. Covers en/de/fr/es/ru (+ zh/ja/ko/pt/it); since 2026-12-09
Russian is routed to ESpeech instead. Ukrainian is not a supported language,
and the reference clip is Ukrainian, so:
- **x_vector_only_mode** (`tts.qwen_x_vector_only: true`, default) clones from
  the reference's speaker embedding ALONE — no ref transcript, the UA-ref path.
  Full clone (ref audio + `reference_text`) is opt-in for a target-lang ref.
- the reusable clone prompt is built ONCE per reference and cached in the
  adapter (a full video is hundreds of segments off one ref).

```bash
# from the project root, into the MAIN venv
. .venv/bin/activate
pip install -U 'huggingface-hub<1.0'      # faster-qwen3-tts needs <1.0
git clone https://github.com/QwenLM/Qwen3-TTS third_party/Qwen3-TTS
git -C third_party/Qwen3-TTS checkout 022e286b98fbec7e1e916cb940cdf532cd9f488e
pip install -e third_party/Qwen3-TTS
pip install faster-qwen3-tts==0.3.2      # the CUDA-graph path (tts.qwen_fast)
# flash-attn is CUDA-only and a heavy build — install it separately and set
# tts.qwen_flash_attn: true only if you want it; the model runs without it:
#   pip install -U flash-attn --no-build-isolation
```

Config (`config.gpu.yaml` → `tts`): `qwen_model_dir` (HF id
`Qwen/Qwen3-TTS-12Hz-1.7B-Base` auto-downloads, or `-0.6B-Base` / a local dir),
`qwen_x_vector_only` (default true), `qwen_flash_attn` (default false).

API used: `Qwen3TTSModel.from_pretrained(model_id, device_map=, dtype=)`,
`create_voice_clone_prompt(ref_audio=, x_vector_only_mode=[, ref_text=])`,
`generate_voice_clone(text=, language=, voice_clone_prompt=)` → `(wavs, sr)`,
`wavs[0]` numpy. Verify on the pinned commit; adjust `_synth_qwen` if the API
differs.

Pinned commit: **`022e286b98fbec7e1e916cb940cdf532cd9f488e`** (2026-03-17, HEAD of
`main` at validation — upstream had not moved in four months).
faster-qwen3-tts: **`0.3.2`**.

### SPEED: qwen is kernel-launch bound (`tts.qwen_fast`)

Measured on a 4090, 2026-07-31, after fixing a CPU-only torch in `venvs/qwen`
(126 -> 14.0 s/take). The remaining cost is NOT the model:

| axis | wall/audio | conclusion |
|---|---|---|
| bf16 / fp16 / fp32 | 1.42 / 1.35 / 1.39 | dtype irrelevant |
| sdpa vs eager | 1.42 / 1.57 | attention impl ~10% |
| **1.7B vs 0.6B** | **1.42 / 1.38** | **3x smaller = no speedup** |

Model size not mattering rules out compute. Upstream confirms why: each decode
step dispatches ~500 tiny GPU ops from a Python loop, so the card idles at
10-12% utilisation between kernel launches. flash-attn does NOT fix this.

[faster-qwen3-tts](https://github.com/andimarafioti/faster-qwen3-tts) (MIT)
wraps the same weights in CUDA Graphs + `StaticCache` + a vectorized repetition
penalty — no custom kernels. Upstream measures 4.1x on a 4090 (0.75 -> 0.18
wall/audio) and 7.1x on an H100.

**MEASURED HERE 2026-07-31: 14.01 -> 2.36 s/take, a 5.9x win** — better than
upstream's 4.1x, and qwen is now the fastest engine on the roster. 5-language
cost for a 1 h video drops $14.02 -> $2.36. Output is NOT bit-identical to the
stock decode loop (mos 1.942 -> 2.112, f0st 2.591 -> 2.874, sim flat at 0.614);
every shift sits inside qwen's take-to-take mos+- of 0.322 at n=4, so read it as
different takes, not better ones.

```bash
pip install faster-qwen3-tts     # installed alongside the stock clone so the
                                 # A/B needs no reinstall
```
`tts.qwen_fast: true` selects it. API differences handled in `_load_qwen` /
`_qwen_clone_prompt`: `from_pretrained(model_id)` takes NO device/dtype kwargs,
`create_voice_clone_prompt` lives at `.model`, and `warmup(prefill_len=)`
captures the graphs up front (without it early calls pay capture cost lazily —
upstream reports 1.49 vs 0.73 wall/audio on the same setup unwarmed vs warmed).

STATUS: **validated, and the production default.** `qwen_fast` is salted into
`synth_hash` so an A/B re-synthesizes instead of scoring stock-decoded cache. Note that once dispatch overhead is gone the model
becomes genuinely compute-bound, which REOPENS 0.6B vs 1.7B (0.6B scored mos
2.697 vs 2.411 in the dtype probe — inside the noise floor, not worse).

Not adopted: [vLLM-Omni](https://vllm.ai/blog/2026-06-23-vllm-omni-tts) serves
Qwen3-TTS with continuous batching, which suits our throughput-bound workload
(~1200 independent generations per video-hour), but it is a server architecture
and would mean rewriting the qwen adapter around a client. Its Code2Wav stage also still
serializes per request upstream (vllm-omni#3163).

## ESpeech-TTS-1 (ru) and ZONOS3-Mini (uk) — blind-test winners, 2026-12-09

Chosen by ear, not by the bake-off scorecard (FINDINGS §2.1u): ESpeech beat
production qwen on Russian 16/20 and was never marked unusable; ZONOS3 beat
edge-tts on Ukrainian 19/19. The language table routes ru -> `espeech` and
uk -> `zonos3`; `tts.engine_by_lang` or `--engine` still override it.

Neither fits the main venv, so each lives in its OWN environment and runs as
one persistent worker process (`engines/tts/worker.py`, workers in
`engines/tts/workers/`): the model loads once, each take is one JSON line each
way, and audio is resampled to `tts.sample_rate`. On the GPU instance
`remote.engine_setup.{espeech,zonos3}` installs them:

- **ESpeech-TTS-1 RL-V2** (`ESpeech/ESpeech-TTS-1_RL-V2`, F5-TTS) — Apache-2.0.
  `/root/venvs/espeech`, `f5-tts==1.2.0`. Clones from a reference clip AND its
  exact transcript, at most 12 s: its own sample from
  `tts.engine_reference.espeech` (FINDINGS §2.1w), else `tts.reference_wav` +
  `tts.reference_text`. Always reads RUAccent's stress marks in its own "+"
  notation.
- **ZONOS3-Mini** (`Zyphra/ZONOS3-Mini`, 0.9B) — weights Apache-2.0, runtime
  repo MIT. `/root/zonos3`, a uv-locked checkout pinned at 77a3baf; ~9 GB of
  weights on first use. Clones from `tts.reference_wav` alone. Its install
  asserts CUDA. `espeak-ng` (GPL) is NOT installed: its phonemizer group is
  opt-in.

Off the GPU instance, `tts.engine_python.<engine>` points at a local install's
interpreter (ESpeech has run on a Mac on MPS, FINDINGS §2.1u); without one the
engine reports itself not installed, and `--engine edge` is the local plumbing
check.

## Running the bake-off

```bash
# translations must exist first (s3)
dubadabidu bakeoff input/sketch60/sketch60.mp4 --langs en --overlay config.gpu.yaml
dubadabidu remote bakeoff input/sketch60/sketch60.mp4 --langs en   # on a Vast.ai GPU instance
```

On a GPU instance, `remote.engine_setup` (config.gpu.yaml) installs each engine in
`bakeoff.engines` first; an engine whose snippet is empty or fails is reported
unavailable and skipped. Writes
`work/<video>/bakeoff/bakeoff_<lang>.md` (scorecard + ADOPT/keep verdict vs
`bakeoff.incumbent`) and `bakeoff_<lang>.html` (side by side + the real UA slice,
for the ear). A non-default checkpoint gets its own row (`+m:<name>`).

## License hygiene

Qwen3-TTS is Apache-2.0; faster-qwen3-tts is MIT (commercial OK). ESpeech-TTS-1
and ZONOS3-Mini weights are Apache-2.0; the ZONOS3 runtime repo is MIT.
XTTS-v2 (CPML) and Fish-Speech weights (CC-BY-NC) stay OUT. Verify any new
candidate's license before first use.
