# SPDX-License-Identifier: AGPL-3.0-or-later
"""research/stress_judge.py: the scoring and the gate, not the model."""
import json
from pathlib import Path

from research.stress_judge import (
    GATE_AUC, Item, JudgedError, Judged, auc, auc_perm_p, load_ft_control,
    load_shipped, messages, norm_word, parse_errors, self_agreement, summarize,
    word_stats)


def _err(word: str) -> JudgedError:
    return JudgedError(word=word, heard="", expected="")


def _item(key: str, error: bool | None, marked: tuple[str, ...] = (),
          source: str = "shipped") -> Item:
    return Item(key=key, source=source, seg=key, wav=Path("x.wav"), text="t",
                error=error, marked=marked)


def test_norm_word_ignores_case_stress_marks_yo_and_punctuation() -> None:
    """The listener's mark and the judge's answer name the same word in
    different spellings; all of these must meet."""
    assert norm_word("Цвета́,") == norm_word("цвета") == "цвета"
    assert norm_word("тёмным") == norm_word("ТЕМНЫМ")
    assert norm_word("«натюрморте»") == "натюрморте"


def test_parse_errors_tolerates_fences_bare_lists_and_junk_rows() -> None:
    fenced = '```json\n{"errors": [{"word": "цвета", "heard": "цвЕта"}]}\n```'
    assert [e["word"] for e in parse_errors(fenced)] == ["цвета"]
    assert [e["word"] for e in parse_errors('[{"word": "хватит"}]')] == ["хватит"]
    assert parse_errors('{"errors": [{"word": ""}, "x", {"heard": "a"}]}') == []
    assert parse_errors('{"errors": []}') == []


def test_messages_carry_the_text_and_the_audio_as_wav() -> None:
    m = messages("Привет.", b"RIFF")
    user = m[1]["content"]
    assert user[0]["text"].endswith("Привет.")
    assert user[1]["input_audio"]["format"] == "wav"
    assert user[1]["input_audio"]["data"] == "UklGRg=="


def test_auc_is_one_for_perfect_separation_and_half_for_ties() -> None:
    assert auc([2.0, 3.0], [0.0, 1.0]) == 1.0
    assert auc([1.0], [1.0]) == 0.5
    assert auc([0.0], [1.0]) == 0.0


def test_permutation_p_is_small_only_when_the_separation_is_real() -> None:
    scores = [3.0, 3.0, 3.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
    labels = [True] * 3 + [False] * 7
    assert auc_perm_p(scores, labels, n=2000) < 0.05
    assert auc_perm_p([1.0] * 10, labels, n=2000) > 0.5     # a constant judge


def test_word_recall_counts_only_flags_on_the_marked_word() -> None:
    """A flag on the wrong word in an error take must not count: it cannot
    drive the lexicon or point a re-roll at the right reason."""
    right = Judged(_item("a", True, ("цвета",)), [[_err("Цвета")], [_err("цвета")]])
    wrong = Judged(_item("b", True, ("белилам",)), [[_err("краски")], []])
    clean = Judged(_item("c", False), [[], [_err("палитра")]])
    ws = word_stats([right, wrong, clean])
    assert ws["marked"] == 2
    assert ws["recalled"] == 0.5
    assert ws["flags_on_marked"] == 1.0
    assert ws["flags_total"] == 2.0          # (2 + 2) flags over 2 repeats


def test_self_agreement_compares_word_sets_across_repeats() -> None:
    same = Judged(_item("a", True), [[_err("цвета")], [_err("Цвета́")]])
    diff = Judged(_item("b", False), [[], [_err("цвета")]])
    assert self_agreement([same, diff]) == 0.5


def test_the_gate_needs_every_condition() -> None:
    """A judge that separates takes but flags the Silero control everywhere is
    reporting its own noise; it must fail even with a perfect AUC."""
    shipped = ([Judged(_item(f"e{i}", True, ("цвета",)), [[_err("цвета")]]) for i in range(4)]
               + [Judged(_item(f"c{i}", False), [[]]) for i in range(12)])
    quiet = [Judged(_item(f"x{i}", None, source="control"), [[]]) for i in range(16)]
    noisy = [Judged(_item(f"x{i}", None, source="control"), [[_err("w")]]) for i in range(16)]
    ok = summarize("m", 1, shipped, quiet, [])
    assert ok["shipped_auc"] >= GATE_AUC and ok["verdict"] == "PASS"
    bad = summarize("m", 1, shipped, noisy, [])
    assert bad["gate"]["control"] is False and bad["verdict"] == "FAIL"


def test_no_pass_without_the_control_and_no_rescue_for_a_failing_judge() -> None:
    """The Silero weights host can be unreachable. A judge that passes the labels but
    lost its control is INCOMPLETE, never PASS; one that fails the labels is
    FAIL whatever happened to the control."""
    good = ([Judged(_item(f"e{i}", True, ("цвета",)), [[_err("цвета")]]) for i in range(4)]
            + [Judged(_item(f"c{i}", False), [[]]) for i in range(12)])
    thin = [Judged(_item("x0", None, source="control"), [[]])]
    assert summarize("m", 1, good, thin, [])["verdict"] == "INCOMPLETE"
    blind = [Judged(j.item, [[]]) for j in good]
    assert summarize("m", 1, blind, [], [])["verdict"] == "FAIL"


def _work(tmp_path: Path) -> Path:
    w = tmp_path / "v"
    (w / "bakeoff" / "compare").mkdir(parents=True)
    man = {"utterances": [
        {"id": "u1", "tr": {"ru": {"text": "a", "fitted": "seg/ru/u1.wav",
                                   "fitted_text": "Цвета.", "stress_words": ["цвета"]}}},
        {"id": "u2", "tr": {"ru": {"text": "Б.", "fitted": "seg/ru/u2.wav"}}},
        {"id": "u3", "tr": {"ru": {"text": "unsynthesized"}}},
    ]}
    (w / "manifest.json").write_text(json.dumps(man), encoding="utf-8")
    truth = {"_axis": "WORD STRESS",
             "g00c0": {"seg": "u1", "variant": "ft", "path": "seg/ft/ru/u1_t0.wav"},
             "g00c1": {"seg": "u1", "variant": "qwen+fast+control", "path": "seg/c/ru/u1_t0.wav"},
             "g01c0": {"seg": "u2", "variant": "qwen+fast+control", "path": "seg/c/ru/u2_t0.wav"},
             "g02c0": {"seg": "u2", "variant": "qwen+fast+control", "path": "seg/c/ru/u2_t1.wav"}}
    (w / "bakeoff" / "compare_ruruft_truth.json").write_text(json.dumps(truth), encoding="utf-8")
    export = {"g00": {"bad": ["g00c1"]}, "g01": {"best": "g01c0"}}     # g02 never rated
    (w / "bakeoff" / "compare" / "compare_ruruft_export.json").write_text(
        json.dumps(export), encoding="utf-8")
    return w


def test_load_shipped_labels_takes_by_the_listener_marks(tmp_path: Path) -> None:
    items = load_shipped(_work(tmp_path))
    assert [(i.seg, i.error, i.marked, i.text) for i in items] == [
        ("u1", True, ("цвета",), "Цвета."), ("u2", False, (), "Б.")]


def test_load_ft_control_keeps_only_rated_production_clips(tmp_path: Path) -> None:
    items = load_ft_control(_work(tmp_path))
    assert [(i.key, i.error) for i in items] == [
        ("ft-control:g00c1", True), ("ft-control:g01c0", False)]


def test_control_uses_only_cached_clips_when_told_not_to_synthesize(
        tmp_path: Path, monkeypatch) -> None:
    """The pod makes the Silero clips; the Mac run must pick those up and never
    try to download weights it cannot reach."""
    import research.stress_judge as sj
    monkeypatch.setattr(sj, "CACHE", tmp_path)
    a, b = _item("u1", True), _item("u2", False)
    sj.control_wav(a).parent.mkdir(parents=True)
    sj.control_wav(a).write_bytes(b"RIFF")
    got = sj.control_items([a, b], synthesize=False)
    assert [(i.key, i.source, i.error) for i in got] == [("control:u1", "control", None)]
