# SPDX-License-Identifier: AGPL-3.0-or-later
"""Engine bake-off (IMPROVEMENT_PLAN Phase C, turnkey).

`dubadabidu bakeoff <video> --langs en` synthesizes the SAME subset of segments
with every candidate engine and scores them head-to-head, so the decision is
made by the harness, not by reputation. Output per language:
  work/<video>/bakeoff/bakeoff_<lang>.md    scorecard + PASS/FAIL vs incumbent
  work/<video>/bakeoff/bakeoff_<lang>.html  per-segment audio for ALL engines
                                            side by side + your real UA slice

Methodology — the honest cross-engine metric:
  Per-ref calibrated similarity is biased ACROSS refs/engines (evaluate.py), so
  the bake-off scores each take's ECAPA cosine against a COMMON anchor: the mean
  embedding of your REAL UA voice (ground truth). MOS and f0 are engine-
  independent. Two more dimensions, because sim/mos/f0 are all blind to them:
  wer (back-transcription vs the requested text — catches hallucination and
  dropped/invented words) and pace (synth_dur / source slot — natural speaking
  rate, the overflow/timing risk s5 has to stretch away). `takes` takes per
  segment are averaged to beat autoregressive take-to-take variance (same method
  that validated the ref A/B) — and the spread that averaging hides is itself
  reported: mos± (take-to-take MOS std = how much best_of an engine needs) and
  s/take (median synth wall-clock = engine speed/cost for the batch).

Tuning parity (IMPROVEMENT_PLAN Phase C: "tune-lite ... on BOTH engines"):
before the head-to-head, every engine runs a small parameter sweep and enters
the comparison at ITS OWN best point. Without this the incumbent arrived with a
tuned cfg_weight/exaggeration from a real tune run while every challenger got
library defaults — an untuned-vs-tuned comparison whose predictable "keep
incumbent" would have looked like evidence. Grids are config-driven
(bakeoff.grids); an engine whose grid is a single point costs nothing extra and
is reported as such, so the comparison stays auditable either way.

Decision gate (inherited invariant): a challenger wins a language only if it
beats the incumbent (bakeoff.incumbent, now qwen) on sim-to-real AND MOS, AND does not regress
wer (an intelligibility VETO) — or ties and wins the ear on the HTML page. pace
is reported, not gated (s5 retimes within limits). French additionally needs a
native-speaker listen.

Engines that aren't installed (qwen is a GPU-only git-clone dep)
are reported as unavailable and skipped, so a partial bake-off still runs.

Layout: `variants` (what is compared: incumbent, gate, row keys, grids),
`scoring` (per-take metrics, phase timers), `tuning` (tune-lite), `scorecard`
(merged results and the .md/.html reports), `runner` (`run`).
"""
from __future__ import annotations

from dubadabidu.lab.bakeoff.runner import run
from dubadabidu.lab.bakeoff.variants import (
    INCUMBENT,
    beats_incumbent,
    incumbent_of,
    variant_key,
)

__all__ = ["INCUMBENT", "beats_incumbent", "incumbent_of", "run", "variant_key"]
