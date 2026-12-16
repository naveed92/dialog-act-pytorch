import json

import pytest
import torch

from conftest import write_corpus
from dialog_act import predict, train
from dialog_act.data import LabelSet, Vocabulary, random_embeddings, read_split
from dialog_act.dataloader import DialogueDataset, make_loader
from dialog_act.metrics import evaluate
from dialog_act.models import DialogActTagger
from dialog_act.predict import Predictor
from dialog_act.trainer import Trainer

# pooling, context, graph, decoder: the rows of the README plus the softmax model with a graph
EXPERIMENTS = [
    ("attention", "lstm", False, "softmax"),
    ("attention", "lstm", False, "crf"),
    ("last", "lstm", False, "crf"),
    ("attention", "lstm", True, "crf"),
    ("attention", "none", False, "softmax"),
    ("attention", "none", True, "softmax"),
]


def make_trainer(corpus, pooling="attention", context="lstm", graph=False, decoder="crf", lr=0.02, seed=0):
    torch.manual_seed(seed)
    n_labels = len(corpus["label_set"])
    model = DialogActTagger(corpus["emb_matrix"], n_labels, pooling, context, graph, decoder, 12, 12, dropout=0.0)
    return Trainer(model, torch.optim.Adam(model.parameters(), lr=lr))


def loaders(corpus, batch_size=4):
    datasets = corpus["datasets"]
    train_loader = make_loader(datasets["train"], batch_size, shuffle=True, seed=0)
    return train_loader, make_loader(datasets["val"], batch_size), make_loader(datasets["test"], batch_size)


@pytest.mark.parametrize("pooling, context, graph, decoder", EXPERIMENTS)
def test_every_variant_can_fit_a_tiny_corpus(corpus, pooling, context, graph, decoder):
    trainer = make_trainer(corpus, pooling, context, graph, decoder)
    train_loader, _, _ = loaders(corpus)
    first_loss = trainer.train_epoch(train_loader)
    for _ in range(25):
        last_loss = trainer.train_epoch(train_loader)
    assert last_loss < first_loss / 5
    assert trainer.evaluate(train_loader)["accuracy"] > 0.98
    assert trainer.evaluate(make_loader(corpus["datasets"]["test"]))["accuracy"] > 0.95


def test_the_dialogue_encoder_learns_a_label_that_needs_context(tmp_path):
    write_corpus(tmp_path, contextual=True)  # an answer reads like a statement but follows a question
    dialogues = read_split(tmp_path, "train")
    vocab, label_set = Vocabulary.build(dialogues, 1), LabelSet.build(dialogues)
    assert "a" in label_set.labels
    corpus = {
        "label_set": label_set,
        "emb_matrix": random_embeddings(vocab, 8),
        "datasets": {"train": DialogueDataset(dialogues, vocab, label_set)},
    }
    loader = make_loader(corpus["datasets"]["train"], 4, shuffle=True)

    def train_accuracy(context):
        # A softmax layer for both: a CRF would learn that an answer follows a question.
        trainer = make_trainer(corpus, context=context, decoder="softmax")
        for _ in range(40):
            trainer.train_epoch(loader)
        return trainer.evaluate(loader)["accuracy"]

    # Without context the best a model can do is to call every answer a statement.
    n_utterances = sum(len(d) for d in dialogues)
    n_answers = sum(d.labels.count("a") for d in dialogues)
    assert n_answers > 0
    assert train_accuracy("lstm") > 0.98
    assert train_accuracy("none") <= 1 - n_answers / n_utterances


@pytest.mark.parametrize("decoder", ["crf", "softmax"])
def test_evaluation_covers_every_batch(corpus, decoder):
    trainer = make_trainer(corpus, decoder=decoder)
    dataset = corpus["datasets"]["train"]
    whole = trainer.evaluate(make_loader(dataset, batch_size=len(dataset)))
    assert whole["n_utterances"] == sum(len(d) for d in corpus["dialogues"]["train"])

    for batch_size in (1, 5):
        batched = trainer.evaluate(make_loader(dataset, batch_size=batch_size))
        assert batched["n_utterances"] == whole["n_utterances"]
        assert batched["accuracy"] == pytest.approx(whole["accuracy"])
        assert batched["macro_f1"] == pytest.approx(whole["macro_f1"])
        assert batched["loss"] == pytest.approx(whole["loss"], abs=1e-5)


def test_evaluation_matches_the_predictions(corpus):
    trainer = make_trainer(corpus)
    loader = make_loader(corpus["datasets"]["val"], batch_size=3)
    ids, predictions, gold, loss = trainer.predict(loader)
    assert ids == [d.id for d in corpus["dialogues"]["val"]]
    assert gold == [corpus["label_set"].encode(d.labels) for d in corpus["dialogues"]["val"]]

    result = trainer.evaluate(loader, detail=True)
    assert result["accuracy"] == evaluate(gold, predictions, len(corpus["label_set"]))["accuracy"]
    assert result["loss"] == loss
    assert [d["id"] for d in result["dialogues"]] == ids
    assert sum(d["correct"] for d in result["dialogues"]) == round(result["accuracy"] * result["n_utterances"])
    assert sum(result["per_label"]["support"]) == result["n_utterances"]


def test_predict_without_labels(corpus):
    trainer = make_trainer(corpus)
    unlabelled = DialogueDataset(corpus["dialogues"]["val"], corpus["vocab"])
    ids, predictions, gold, loss = trainer.predict(make_loader(unlabelled, 2))
    assert len(predictions) == len(ids) == 4
    assert gold is None and loss is None


def test_fit_restores_the_weights_of_the_best_epoch(corpus):
    trainer = make_trainer(corpus)
    snapshots = {}
    train_epoch = trainer.train_epoch

    def train_then_break(loader):
        """Learn for two epochs, then spoil the output layer so that later epochs score worse."""
        loss = train_epoch(loader)
        epoch = len(snapshots) + 1
        if epoch > 2:
            with torch.no_grad():
                trainer.model.output.weight.zero_()
                trainer.model.output.bias.zero_()
                trainer.model.output.bias[1] = 10.0  # always the closing label
        snapshots[epoch] = {name: value.clone() for name, value in trainer.model.state_dict().items()}
        return loss

    trainer.train_epoch = train_then_break
    result = trainer.fit(*loaders(corpus), epochs=10, patience=3)

    best = result["best_epoch"]
    assert best in (1, 2)
    assert result["epochs_run"] == best + 3  # stopped by patience, well before 10 epochs
    for name, value in trainer.model.state_dict().items():
        torch.testing.assert_close(value, snapshots[best][name])

    history = result["history"]
    assert result["val"]["best"]["accuracy"] == history[best - 1]["accuracy"] == max(h["accuracy"] for h in history)
    assert result["val"]["last"]["accuracy"] == history[-1]["accuracy"] < result["val"]["best"]["accuracy"]
    assert result["test"]["last"]["accuracy"] < result["test"]["best"]["accuracy"]
    assert trainer.evaluate(make_loader(corpus["datasets"]["test"]))["accuracy"] == result["test"]["best"]["accuracy"]


def test_fit_runs_all_epochs_while_the_model_improves(corpus):
    trainer = make_trainer(corpus, lr=0.001)
    result = trainer.fit(*loaders(corpus)[:2], epochs=3, patience=5)
    assert result["epochs_run"] == 3
    assert [h["epoch"] for h in result["history"]] == [1, 2, 3]
    assert "test" not in result
    assert set(result["val"]) == {"best", "last"}


def test_a_saved_model_gives_the_same_labels_after_loading(corpus, tmp_path):
    trainer = make_trainer(corpus, graph=True)
    trainer.train_epoch(loaders(corpus)[0])
    config = {"encoder": "lstm", "pooling": "attention", "context": "lstm", "graph": True, "decoder": "crf"}
    config.update(utterance_hidden=12, dialogue_hidden=12, dropout=0.0, max_utterance_len=None)
    predictor = Predictor(trainer.model, corpus["vocab"], corpus["label_set"], config)
    predictor.save(tmp_path / "save" / "tagger.pt")

    loaded = Predictor.load(tmp_path / "save" / "tagger.pt")
    dialogues = corpus["dialogues"]["test"]
    assert loaded.predict_dialogues(dialogues) == predictor.predict_dialogues(dialogues)
    assert loaded.label_set.labels == corpus["label_set"].labels
    assert loaded.text_encoder.words == corpus["vocab"].words

    conversation = [("A", "Do you like dogs?"), ("B", "Uh-huh."), ("B", "A word never seen before."), ("A", "")]
    labels = loaded.predict(conversation)
    assert len(labels) == 4 and set(labels) <= set(corpus["label_set"].labels)
    assert labels == predictor.predict(conversation)


def test_parse_seeds():
    assert train.parse_seeds("3") == [3]
    assert train.parse_seeds("0-4") == [0, 1, 2, 3, 4]
    assert train.parse_seeds("0,2,5-6") == [0, 2, 5, 6]


def test_command_line_trains_writes_results_and_labels_a_conversation(data_dir, tmp_path, capsys):
    output = tmp_path / "out" / "result.json"
    checkpoint = tmp_path / "tagger.pt"
    options = ["--data-dir", str(data_dir), "--min-count", "1", "--utterance-hidden", "8", "--dialogue-hidden", "8"]
    options += ["--epochs", "4", "--lr", "0.02", "--batch-size", "4", "--seeds", "0-1", "--graph"]
    runs = train.main([*options, "--output", str(output), "--save", str(checkpoint)])

    result = json.loads(output.read_text())
    assert [run["seed"] for run in result["runs"]] == [0, 1] == [run["seed"] for run in runs]
    assert result["args"]["graph"] is True and result["args"]["decoder"] == "crf"
    n_words = len(Vocabulary.build(read_split(data_dir, "train"), min_count=1))
    assert result["data"] == {"n_train": 12, "n_val": 4, "n_test": 4, "n_labels": 4, "vocabulary": n_words} | {
        "words_with_vector": n_words - 4  # two special words, and two that the vector file leaves out
    }
    assert result["labels"] == ["b", "fc", "q", "s"]
    for run in result["runs"]:
        assert 1 <= run["best_epoch"] <= run["epochs_run"] <= 4
        assert len(run["test"]["best"]["dialogues"]) == 4
        assert len(run["test"]["best"]["per_label"]["f1"]) == 4
        assert set(run["test"]) == set(run["val"]) == {"best", "last"}
    summary = result["summary"]["test_best_accuracy"]
    accuracies = [run["test"]["best"]["accuracy"] for run in result["runs"]]
    assert summary["mean"] == pytest.approx(sum(accuracies) / 2)

    conversation = tmp_path / "conversation.txt"
    conversation.write_text("A|Where do you live?\nB|We live in the city.\nA|Uh-huh.\n")
    capsys.readouterr()
    predict.main(["--checkpoint", str(checkpoint), str(conversation)])
    lines = capsys.readouterr().out.splitlines()
    assert [line.rsplit("|", 1)[0] for line in lines] == conversation.read_text().splitlines()
    assert all(line.rsplit("|", 1)[1] in result["labels"] for line in lines)


def test_resume_keeps_finished_runs_and_trains_the_other_seeds(data_dir, tmp_path, monkeypatch):
    output = tmp_path / "result.json"
    options = ["--data-dir", str(data_dir), "--min-count", "1", "--epochs", "2", "--utterance-hidden", "4"]
    options += ["--output", str(output)]
    train.main([*options, "--seeds", "1"])
    first = json.loads(output.read_text())["runs"]

    trained = []
    run_seed = train.run_seed
    monkeypatch.setattr(train, "run_seed", lambda seed, *rest: trained.append(seed) or run_seed(seed, *rest))
    runs = train.main([*options, "--seeds", "0-2", "--resume"])
    assert trained == [0, 2]
    result = json.loads(output.read_text())
    assert [run["seed"] for run in result["runs"]] == [0, 1, 2] == [run["seed"] for run in runs]
    assert result["runs"][1] == first[0]
    assert result["args"]["seeds"] == [0, 1, 2]
    accuracies = [run["test"]["best"]["accuracy"] for run in result["runs"]]
    assert result["summary"]["test_best_accuracy"]["mean"] == pytest.approx(sum(accuracies) / 3)

    # Without --resume the file is replaced, and with every seed finished nothing is trained.
    trained.clear()
    assert len(train.main([*options, "--seeds", "0-2", "--resume", "--save", str(tmp_path / "tagger.pt")])) == 3
    assert trained == [] and not (tmp_path / "tagger.pt").exists()
    assert [run["seed"] for run in train.main([*options, "--seeds", "2"])] == [2] == trained


def test_resume_refuses_a_file_written_with_other_settings(data_dir, tmp_path):
    output = tmp_path / "result.json"
    options = ["--data-dir", str(data_dir), "--min-count", "1", "--epochs", "1", "--output", str(output)]
    assert len(train.main([*options, "--resume"])) == 1  # no file yet: an ordinary run
    before = output.read_text()
    with pytest.raises(SystemExit, match="decoder: 'crf' in the file, 'softmax' now"):
        train.main([*options, "--resume", "--seeds", "1", "--decoder", "softmax"])
    assert output.read_text() == before
    with pytest.raises(SystemExit):
        train.main(["--data-dir", str(data_dir), "--resume"])  # needs --output


def test_command_line_with_random_embeddings_and_other_options(data_dir):
    options = ["--data-dir", str(data_dir), "--embeddings", "random", "--min-count", "1", "--epochs", "1"]
    options += ["--decoder", "softmax", "--context", "none", "--pooling", "last", "--freeze-embeddings"]
    runs = train.main([*options, "--utterance-hidden", "4", "--max-utterance-len", "3"])
    assert len(runs) == 1 and runs[0]["epochs_run"] == 1


def test_runs_with_the_same_seed_are_identical(data_dir):
    options = ["--data-dir", str(data_dir), "--min-count", "1", "--epochs", "2", "--utterance-hidden", "4"]
    first = train.main([*options, "--seeds", "3"])[0]
    second = train.main([*options, "--seeds", "3"])[0]
    assert first["test"]["best"] == second["test"]["best"]
    assert [h["train_loss"] for h in first["history"]] == [h["train_loss"] for h in second["history"]]
