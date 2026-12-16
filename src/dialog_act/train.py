"""Train and evaluate a dialogue act tagger on the Switchboard Dialog Act Corpus.

The options select the variant of the model::

    python -m dialog_act.train                                  # BiLSTM-CRF, the main model
    python -m dialog_act.train --decoder softmax                # BiLSTM with a softmax layer
    python -m dialog_act.train --pooling last                   # last-state pooling
    python -m dialog_act.train --graph                          # with the speaker-graph GCN
    python -m dialog_act.train --context none --decoder softmax # every utterance on its own

Each seed is one training run. The epoch is chosen on the validation split and the test
split is evaluated once training has ended. ``--output`` writes all scores to a JSON file,
and ``--resume`` keeps the runs that file already holds and trains the remaining seeds only.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import time
from pathlib import Path

import torch

from dialog_act.data import (
    GLOVE_DIR,
    GLOVE_FILE,
    SPLITS,
    LabelSet,
    Vocabulary,
    load_glove,
    random_embeddings,
    read_split,
)
from dialog_act.dataloader import DialogueDataset, make_loader
from dialog_act.models.components import POOLINGS
from dialog_act.models.tagger import CONTEXTS, DECODERS
from dialog_act.predict import MODEL_OPTIONS, Predictor, build_model, build_text_encoder
from dialog_act.trainer import Trainer
from dialog_act.utils import get_device, set_seed

logger = logging.getLogger("dialog_act.train")

SUMMARY_METRICS = ("accuracy", "macro_f1")

# Options that may differ between a job and the one that --resume continues: they select the
# seeds, the files and the machine, not the model or the way it is trained.
RESUME_IGNORED = ("seeds", "output", "save", "resume", "device", "data_dir", "glove_path")


def parse_seeds(spec):
    """Parse ``"3"``, ``"0-4"`` or ``"0,2,5"`` into a list of seeds."""
    seeds = []
    for part in spec.split(","):
        first, _, last = part.partition("-")
        seeds.extend(range(int(first), int(last or first) + 1))
    if not seeds:
        raise argparse.ArgumentTypeError(f"no seeds in {spec!r}")
    return seeds


def build_parser():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default="data")

    model = parser.add_argument_group("model")
    model.add_argument("--pooling", choices=POOLINGS, default="attention", help="words to utterance vector")
    model.add_argument("--context", choices=CONTEXTS, default="lstm", help="dialogue BiLSTM, or none")
    model.add_argument("--graph", action="store_true", help="add the speaker-graph GCN")
    model.add_argument("--decoder", choices=DECODERS, default="crf")
    model.add_argument("--utterance-hidden", type=int, default=100, help="hidden size of the word BiLSTM")
    model.add_argument("--dialogue-hidden", type=int, default=200, help="hidden size of the dialogue BiLSTM")
    model.add_argument("--dropout", type=float, default=0.2)
    model.add_argument("--encoder", choices=("lstm", "transformer"), default="lstm", help="utterance encoder")
    model.add_argument("--transformer-name", default="distilroberta-base", help="model of --encoder transformer")

    words = parser.add_argument_group("words")
    words.add_argument("--embeddings", choices=("glove", "random"), default="glove", help="initial word vectors")
    words.add_argument("--glove-path", help="GloVe text file; default <data-dir>/glove/glove.6B.300d.txt")
    words.add_argument("--freeze-embeddings", action="store_true", help="keep the word vectors fixed")
    words.add_argument("--min-count", type=int, default=2, help="rarer training words become the unknown word")
    words.add_argument("--max-utterance-len", type=int, help="tokens kept per utterance; default: all (64 subwords)")

    training = parser.add_argument_group("training")
    training.add_argument("--epochs", type=int, default=30, help="upper limit of epochs")
    training.add_argument("--patience", type=int, default=5, help="stop after this many epochs without improvement")
    training.add_argument("--batch-size", type=int, default=16, help="dialogues per batch")
    training.add_argument("--lr", type=float, default=1e-3)
    training.add_argument("--encoder-lr", type=float, default=2e-5, help="learning rate of a transformer encoder")
    training.add_argument("--seeds", type=parse_seeds, default=[0], help="one run per seed, e.g. 0, 0-4 or 0,2,5")
    training.add_argument("--device", default="auto", help="auto, cpu, cuda or mps")

    parser.add_argument("--output", help="write the results to this JSON file")
    parser.add_argument("--resume", action="store_true", help="keep the runs already in --output, skip their seeds")
    parser.add_argument("--save", help="save the model of the last seed to this file, for dialog_act.predict")
    return parser


def model_config(args):
    """The options that define the model, as stored in a checkpoint."""
    config = {name: getattr(args, name) for name in MODEL_OPTIONS}
    config["encoder"] = args.encoder
    config["max_utterance_len"] = args.max_utterance_len
    if args.encoder == "transformer":
        config["transformer_name"] = args.transformer_name
        config["max_utterance_len"] = args.max_utterance_len or 64
    return config


def load_data(args, config):
    """Read the corpus and build the text encoder, label set and embedding matrix."""
    dialogues = {split: read_split(args.data_dir, split) for split in SPLITS}
    label_set = LabelSet.build(dialogues["train"])
    info = {f"n_{split}": len(dialogues[split]) for split in SPLITS}
    info["n_labels"] = len(label_set)

    emb_matrix = None
    if args.encoder == "transformer":
        text_encoder = build_text_encoder(config)
    else:
        text_encoder = Vocabulary.build(dialogues["train"], args.min_count)
        info["vocabulary"] = len(text_encoder)
        if args.embeddings == "glove":
            path = args.glove_path or Path(args.data_dir) / GLOVE_DIR / GLOVE_FILE
            emb_matrix, info["words_with_vector"] = load_glove(path, text_encoder)
        else:
            emb_matrix = random_embeddings(text_encoder)

    datasets = {
        split: DialogueDataset(dialogues[split], text_encoder, label_set, config["max_utterance_len"])
        for split in SPLITS
    }
    return datasets, text_encoder, label_set, emb_matrix, info


def build_optimizer(model, args):
    """Adam. A transformer encoder gets its own, smaller learning rate."""
    if args.encoder != "transformer":
        return torch.optim.Adam(model.parameters(), lr=args.lr)
    encoder = list(model.utterance_encoder.parameters())
    encoder_ids = {id(p) for p in encoder}
    rest = [p for p in model.parameters() if id(p) not in encoder_ids]
    return torch.optim.AdamW([{"params": encoder, "lr": args.encoder_lr}, {"params": rest, "lr": args.lr}])


def run_seed(seed, args, config, datasets, label_set, emb_matrix, device):
    """Train one model. Returns its scores and the trained model."""
    set_seed(seed)
    model = build_model(config, len(label_set), emb_matrix)
    trainer = Trainer(model, build_optimizer(model, args), device)
    train = make_loader(datasets["train"], args.batch_size, shuffle=True, seed=seed)
    val = make_loader(datasets["val"], args.batch_size)
    test = make_loader(datasets["test"], args.batch_size)

    start = time.time()
    result = trainer.fit(train, val, test, epochs=args.epochs, patience=args.patience)
    result = {"seed": seed, "seconds": time.time() - start, **result}
    logger.info(
        "seed %d: best epoch %d, test accuracy %.4f, test macro F1 %.4f (last epoch: %.4f, %.4f)",
        seed,
        result["best_epoch"],
        result["test"]["best"]["accuracy"],
        result["test"]["best"]["macro_f1"],
        result["test"]["last"]["accuracy"],
        result["test"]["last"]["macro_f1"],
    )
    return result, model


def summarize(runs):
    """Mean and standard deviation over the runs of every score of the validation and test splits."""
    summary = {}
    for split in ("val", "test"):
        for which in ("best", "last"):
            for metric in SUMMARY_METRICS:
                values = [run[split][which][metric] for run in runs]
                summary[f"{split}_{which}_{metric}"] = {
                    "mean": statistics.mean(values),
                    "std": statistics.stdev(values) if len(values) > 1 else 0.0,
                }
    return summary


def load_runs(path, args):
    """The finished runs in the result file ``path``, for ``--resume``. Empty if there is no file.

    The file must come from a job with the same settings: every option outside
    `RESUME_IGNORED` has to match, so that all runs of a file are runs of one experiment.
    """
    path = Path(path)
    if not path.exists():
        return []
    payload = json.loads(path.read_text(encoding="utf-8"))
    stored = payload["args"]
    changed = sorted(
        name for name, value in vars(args).items() if name not in RESUME_IGNORED and stored.get(name) != value
    )
    if changed:
        details = ", ".join(
            f"{name}: {stored.get(name)!r} in the file, {getattr(args, name)!r} now" for name in changed
        )
        raise SystemExit(f"cannot resume {path}: it was written with other settings ({details})")
    return payload["runs"]


def write_results(path, args, info, label_set, runs):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "data": info,
        "labels": label_set.labels,
        "summary": summarize(runs),
        "runs": runs,
    }
    Path(path).write_text(json.dumps(payload, indent=1) + "\n", encoding="utf-8")


def main(argv=None):
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.resume and not args.output:
        parser.error("--resume needs --output")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    runs = load_runs(args.output, args) if args.resume else []
    finished = {run["seed"] for run in runs}
    device = get_device(args.device)
    config = model_config(args)

    datasets, text_encoder, label_set, emb_matrix, info = load_data(args, config)
    logger.info("%s on %s", info, device)

    model = None
    for seed in args.seeds:
        if seed in finished:
            logger.info("seed %d: already in %s, skipped", seed, args.output)
            continue
        result, model = run_seed(seed, args, config, datasets, label_set, emb_matrix, device)
        runs.append(result)
        runs.sort(key=lambda run: run["seed"])
        if args.output:  # after every seed, so that an interrupted job keeps its finished runs
            write_results(args.output, args, info, label_set, runs)

    for name, value in summarize(runs).items():
        logger.info("%-22s %.4f ± %.4f", name, value["mean"], value["std"])
    if args.save and model is None:
        logger.warning("no seed was trained, %s not written", args.save)
    elif args.save:
        Predictor(model, text_encoder, label_set, config).save(args.save)
        logger.info("Saved %s", args.save)
    return runs


if __name__ == "__main__":
    main()
