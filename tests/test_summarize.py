import importlib.util
import json
from pathlib import Path

import pytest

from dialog_act import train

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "summarize_results.py"
spec = importlib.util.spec_from_file_location("summarize_results", SCRIPT)
summarize_results = importlib.util.module_from_spec(spec)
spec.loader.exec_module(summarize_results)


def fake_result(correct_per_run, **options):
    """A result file with two test dialogues of 10 utterances and the given correct counts per run."""
    args = {"encoder": "lstm", "pooling": "attention", "context": "lstm", "graph": False, "decoder": "crf", **options}
    runs = []
    for first, second in correct_per_run:
        dialogues = [{"id": "a", "n": 10, "correct": first}, {"id": "b", "n": 10, "correct": second}]
        scores = {"accuracy": (first + second) / 20, "macro_f1": 0.5, "dialogues": dialogues}
        runs.append(
            {"best_epoch": 3, "test": {"best": scores, "last": scores}, "val": {"best": scores, "last": scores}}
        )
    return {"args": args, "runs": runs}


def test_describe_names_every_variant():
    describe = summarize_results.describe
    base = fake_result([])["args"]
    assert describe(base) == "BiLSTM + dialogue BiLSTM + CRF"
    assert describe({**base, "decoder": "softmax", "context": "none"}) == "BiLSTM + no context + softmax"
    assert describe({**base, "graph": True}) == "BiLSTM + dialogue BiLSTM + GCN + CRF"
    assert describe({**base, "pooling": "last"}) == "BiLSTM, last-state pooling + dialogue BiLSTM + CRF"
    transformer = {**base, "encoder": "transformer", "transformer_name": "distilroberta-base"}
    assert describe(transformer) == "distilroberta-base + dialogue BiLSTM + CRF"


def test_mean_std():
    assert summarize_results.mean_std([0.70, 0.72]) == "71.0 ± 1.4"
    assert summarize_results.mean_std([0.5]) == "50.0"  # a single run has no spread
    assert summarize_results.mean_std([None]) == "–"  # a score that the run does not have


def test_a_language_model_gets_a_row_and_is_compared_once_it_has_test_scores():
    reference = fake_result([(5, 6)])
    language_model = fake_result([(7, 8)], encoder="llm", model="anthropic/claude-opus-5.5")
    run = language_model["runs"][0]
    del run["best_epoch"], run["test"]["last"], run["val"]
    assert summarize_results.describe(language_model["args"]) == "claude-opus-5.5, not trained, whole dialogue"
    row = summarize_results.results_table([reference, language_model]).splitlines()[-1]
    assert row == "| claude-opus-5.5, not trained, whole dialogue | 75.0 | 50.0 | – | – | – | 1 |"
    assert "+20.0" in summarize_results.comparison_table([reference, language_model], reference)

    del run["test"]  # only the validation split is labelled so far
    assert "| – | – | – | – | – | 1 |" in summarize_results.results_table([language_model])
    assert "claude" not in summarize_results.comparison_table([reference, language_model], reference)


def test_paired_bootstrap_of_a_model_that_is_better_on_every_dialogue():
    reference = fake_result([(5, 6), (5, 6)])
    better = fake_result([(7, 8), (8, 7)])
    difference, low, high, ahead = summarize_results.paired_bootstrap(better, reference)
    assert difference == pytest.approx(0.2)  # 15 against 11 correct of 20, averaged over the runs
    assert 0 < low <= difference <= high
    assert ahead == 1.0

    difference, low, high, ahead = summarize_results.paired_bootstrap(reference, reference)
    assert (difference, low, high, ahead) == (0.0, 0.0, 0.0, 0.0)


def test_paired_bootstrap_needs_the_same_dialogues():
    other = fake_result([(5, 6)])
    other["runs"][0]["test"]["best"]["dialogues"][0]["id"] = "c"
    with pytest.raises(ValueError):
        summarize_results.paired_bootstrap(other, fake_result([(5, 6)]))


def test_tables_from_files_written_by_the_command_line(data_dir, tmp_path, capsys):
    options = ["--data-dir", str(data_dir), "--min-count", "1", "--epochs", "2", "--utterance-hidden", "4"]
    options += ["--dialogue-hidden", "4", "--seeds", "0-1"]
    train.main([*options, "--output", str(tmp_path / "crf.json")])
    train.main([*options, "--decoder", "softmax", "--output", str(tmp_path / "softmax.json")])
    assert len(json.loads((tmp_path / "crf.json").read_text())["runs"]) == 2

    capsys.readouterr()
    paths = [str(tmp_path / "crf.json"), str(tmp_path / "softmax.json")]
    summarize_results.main([*paths, "--reference", paths[0], "--labels", "3"])
    lines = capsys.readouterr().out.splitlines()

    assert lines[0].startswith("| Model | Test accuracy | Test macro F1 |")
    assert lines[2].startswith("| BiLSTM + dialogue BiLSTM + CRF | ") and lines[2].endswith(" | 2 |")
    assert lines[3].startswith("| BiLSTM + dialogue BiLSTM + softmax | ")
    assert "Compared with BiLSTM + dialogue BiLSTM + CRF:" in lines
    comparison = [
        line for line in lines if line.startswith("| BiLSTM + dialogue BiLSTM + softmax | ") and " to " in line
    ]
    assert len(comparison) == 1
    label_rows = [line for line in lines if line.startswith("| `")]
    assert len(label_rows) == 3
