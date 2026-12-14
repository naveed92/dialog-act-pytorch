"""A tiny synthetic corpus written in the same file formats as the real one."""

import numpy as np
import pytest

from dialog_act.data import GLOVE_DIR, GLOVE_FILE, SWDA_DIR, LabelSet, Vocabulary, random_embeddings, read_split
from dialog_act.dataloader import DialogueDataset

QUESTIONS = ["Do you like dogs?", "Where do you live?", "Is it far?", "What do you think?"]
STATEMENTS = ["I like dogs a lot.", "We live in the city.", "It's not far.", "I don't know about that."]
BACKCHANNELS = ["Uh-huh.", "Yeah.", "Right."]
CLOSINGS = ["Bye-bye.", "Well, good-bye."]
DIM = 8


def make_dialogues(n=12, seed=0, contextual=False):
    """Dialogues as lists of ``(speaker, utterance, label)``.

    The label follows from the words of the utterance. With ``contextual`` a statement that
    comes right after a question is labelled as an answer instead, which the words alone do
    not show.
    """
    rng = np.random.default_rng(seed)
    dialogues = []
    for _ in range(n):
        lines, speaker, previous = [], "A", None
        for _ in range(int(rng.integers(4, 10))):
            if rng.random() < 0.6:
                speaker = "B" if speaker == "A" else "A"
            kind = ["q", "s", "b"][int(rng.integers(3))]
            if kind == "q":
                line = (speaker, str(rng.choice(QUESTIONS)), "q")
            elif kind == "s":
                line = (speaker, str(rng.choice(STATEMENTS)), "a" if contextual and previous == "q" else "s")
            else:
                line = (speaker, str(rng.choice(BACKCHANNELS)), "b")
            lines.append(line)
            previous = line[2]
        lines.append((speaker, str(rng.choice(CLOSINGS)), "fc"))
        dialogues.append(lines)
    return dialogues


def write_split(split_dir, dialogues, first_id=1000):
    split_dir.mkdir(parents=True)
    for i, lines in enumerate(dialogues):
        text = "\n".join("|".join(line) for line in lines) + "\n"
        (split_dir / f"{first_id + i}.txt").write_text(text, encoding="utf-8")


def write_corpus(root, contextual=False):
    write_split(root / SWDA_DIR / "train", make_dialogues(12, 0, contextual), 1000)
    write_split(root / SWDA_DIR / "val", make_dialogues(4, 1, contextual), 2000)
    write_split(root / SWDA_DIR / "test", make_dialogues(4, 2, contextual), 3000)


@pytest.fixture
def data_dir(tmp_path):
    """A data directory with 12 training, 4 validation and 4 test dialogues and word vectors."""
    write_corpus(tmp_path)
    vocab = Vocabulary.build(read_split(tmp_path, "train"), min_count=1)
    rng = np.random.default_rng(3)
    lines = [word + " " + " ".join(f"{x:.4f}" for x in rng.normal(size=DIM)) for word in vocab.words[2:-2]]
    (tmp_path / GLOVE_DIR).mkdir()
    (tmp_path / GLOVE_DIR / GLOVE_FILE).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return tmp_path


@pytest.fixture
def corpus(data_dir):
    """The parsed splits with vocabulary, label set, embedding matrix and encoded datasets."""
    dialogues = {split: read_split(data_dir, split) for split in ("train", "val", "test")}
    vocab = Vocabulary.build(dialogues["train"], min_count=1)
    label_set = LabelSet.build(dialogues["train"])
    datasets = {split: DialogueDataset(items, vocab, label_set) for split, items in dialogues.items()}
    return {
        "dialogues": dialogues,
        "vocab": vocab,
        "label_set": label_set,
        "emb_matrix": random_embeddings(vocab, DIM),
        "datasets": datasets,
    }
