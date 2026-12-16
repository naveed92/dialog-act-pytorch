"""Print the tables of the README from the JSON files written by ``dialog_act.train``.

    python scripts/summarize_results.py results/*.json
    python scripts/summarize_results.py results/*.json --reference results/bilstm_crf.json --labels 12

The first table has one row per file: mean and standard deviation over its runs. With
``--reference`` a second table compares every other file with that one by a paired bootstrap
over the test dialogues, and ``--labels N`` adds the scores of its N most frequent labels.
"""

from __future__ import annotations

import argparse
import json
import statistics
from pathlib import Path

import numpy as np

N_RESAMPLES = 10_000

# Names of the most frequent SWBD-DAMSL tags, from the coders' manual of Jurafsky et al. (1997).
# The corpus files use "%" for both abandoned and uninterpretable utterances.
TAG_NAMES = {
    "sd": "Statement-non-opinion",
    "b": "Acknowledge (Backchannel)",
    "sv": "Statement-opinion",
    "%": "Abandoned or Turn-Exit, Uninterpretable",
    "aa": "Agree/Accept",
    "ba": "Appreciation",
    "qy": "Yes-No-Question",
    "ny": "Yes answers",
    "fc": "Conventional-closing",
    "qw": "Wh-Question",
    "nn": "No answers",
    "bk": "Response Acknowledgement",
    "h": "Hedge",
    "qy^d": "Declarative Yes-No-Question",
}


def describe(args):
    """A short name of the model that a set of command-line arguments selects."""
    if args["encoder"] == "llm":
        return f"{args['model'].split('/')[-1]}, not trained, whole dialogue"
    if args["encoder"] == "transformer":
        encoder = args["transformer_name"]
    else:
        encoder = "BiLSTM" if args["pooling"] == "attention" else "BiLSTM, last-state pooling"
    parts = [encoder]
    parts.append("dialogue BiLSTM" if args["context"] == "lstm" else "no context")
    if args["graph"]:
        parts.append("GCN")
    parts.append("CRF" if args["decoder"] == "crf" else "softmax")
    return " + ".join(parts)


def mean_std(values, scale=100.0, digits=1):
    """Mean and standard deviation in percent, or the value alone when there is a single run.

    A dash when a run has no such score: a language model that is not trained has no last
    epoch, and a split that it has not labelled has no scores.
    """
    if None in values:
        return "–"
    if len(values) == 1:
        return f"{scale * values[0]:.{digits}f}"
    return f"{scale * statistics.mean(values):.{digits}f} ± {scale * statistics.stdev(values):.{digits}f}"


def table(header, rows):
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join(" --- " for _ in header) + "|"]
    lines += ["| " + " | ".join(row) + " |" for row in rows]
    return "\n".join(lines)


def get_score(run, split, which, metric):
    """A score of a run, or None if the run does not have it."""
    return run.get(split, {}).get(which, {}).get(metric)


def results_table(results):
    header = ("Model", "Test accuracy", "Test macro F1", "Test accuracy, last epoch", "Validation accuracy")
    header += ("Best epoch", "Runs")
    rows = []
    for result in results:
        runs = result["runs"]
        epochs = [run["best_epoch"] for run in runs if "best_epoch" in run]
        rows.append(
            (
                describe(result["args"]),
                mean_std([get_score(run, "test", "best", "accuracy") for run in runs]),
                mean_std([get_score(run, "test", "best", "macro_f1") for run in runs]),
                mean_std([get_score(run, "test", "last", "accuracy") for run in runs]),
                mean_std([get_score(run, "val", "best", "accuracy") for run in runs]),
                f"{statistics.mean(epochs):.1f}" if epochs else "–",
                str(len(runs)),
            )
        )
    return table(header, rows)


def correct_per_dialogue(result):
    """For every test dialogue, its length and the number of correct labels averaged over the runs."""
    sizes, correct = {}, {}
    for run in result["runs"]:
        for dialogue in run["test"]["best"]["dialogues"]:
            sizes[dialogue["id"]] = dialogue["n"]
            correct.setdefault(dialogue["id"], []).append(dialogue["correct"])
    return sizes, {key: statistics.mean(values) for key, values in correct.items()}


def paired_bootstrap(result, reference, n_resamples=N_RESAMPLES, seed=0):
    """Difference in test accuracy, ``result`` minus ``reference``, with a 95% interval.

    The test dialogues are resampled with replacement, the same sample for both models, and
    the difference in accuracy is recomputed each time. The interval shows how much the
    difference depends on which dialogues happen to be in the test split. It does not cover
    the variation between training runs, which the standard deviations show.
    """
    sizes, correct = correct_per_dialogue(result)
    reference_sizes, reference_correct = correct_per_dialogue(reference)
    if sizes != reference_sizes:
        raise ValueError("the two result files were not evaluated on the same dialogues")

    ids = sorted(sizes)
    n = np.array([sizes[i] for i in ids], dtype=np.float64)
    gain = np.array([correct[i] - reference_correct[i] for i in ids])
    rng = np.random.default_rng(seed)
    sample = rng.integers(len(ids), size=(n_resamples, len(ids)))
    differences = gain[sample].sum(axis=1) / n[sample].sum(axis=1)
    low, high = np.percentile(differences, [2.5, 97.5])
    return gain.sum() / n.sum(), low, high, float((differences > 0).mean())


def comparison_table(results, reference):
    header = ("Model", "Accuracy difference", "95% interval", "Resamples in which it is ahead")
    rows = []
    for result in results:
        if result is reference or not all("test" in run for run in result["runs"]):
            continue
        difference, low, high, ahead = paired_bootstrap(result, reference)
        rows.append(
            (
                describe(result["args"]),
                f"{100 * difference:+.1f}",
                f"{100 * low:+.1f} to {100 * high:+.1f}",
                f"{100 * ahead:.0f}%",
            )
        )
    return table(header, rows)


def label_table(result, n_labels):
    """Scores of the most frequent labels of the test split, averaged over the runs."""
    labels = result["labels"]
    per_run = [run["test"]["best"]["per_label"] for run in result["runs"]]
    support = per_run[0]["support"]
    order = sorted(range(len(labels)), key=lambda i: -support[i])[:n_labels]
    total = sum(support)
    rows = []
    for i in order:
        scores = [
            f"{100 * statistics.mean(run[name][i] for run in per_run):.1f}" for name in ("precision", "recall", "f1")
        ]
        name = TAG_NAMES.get(labels[i], "")
        rows.append((f"`{labels[i]}`", name, f"{support[i]:,}", f"{100 * support[i] / total:.1f}%", *scores))
    return table(("Label", "Name", "Test utterances", "Share", "Precision", "Recall", "F1"), rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("paths", nargs="+", help="result files of dialog_act.train")
    parser.add_argument("--reference", help="result file to compare the others with")
    parser.add_argument("--labels", type=int, default=0, help="show the scores of this many labels of the reference")
    args = parser.parse_args(argv)

    paths = [Path(path) for path in args.paths]
    results = [json.loads(path.read_text(encoding="utf-8")) for path in paths]
    print(results_table(results))

    if args.reference:
        reference = results[[path.resolve() for path in paths].index(Path(args.reference).resolve())]
        print(f"\nCompared with {describe(reference['args'])}:\n")
        print(comparison_table(results, reference))
        if args.labels:
            print(f"\nLabels of {describe(reference['args'])}:\n")
            print(label_table(reference, args.labels))


if __name__ == "__main__":
    main()
