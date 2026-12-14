"""Corpus parser, tokenizer, vocabulary, label set and word vectors.

The corpus is one text file per dialogue with one utterance per line::

    A|Do you have any pets?|qy
    B|Uh-huh.|ny

`read_split` returns a list of `Dialogue` objects, `Vocabulary.build` and `LabelSet.build`
turn the training split into word and label ids, and `load_glove` builds the embedding matrix.
"""

from __future__ import annotations

import logging
import re
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")
SWDA_DIR = "swda"
GLOVE_DIR = "glove"
GLOVE_FILE = "glove.6B.300d.txt"

PAD = "<pad>"
UNK = "<unk>"
PAD_ID = 0
UNK_ID = 1


@dataclass(frozen=True)
class Dialogue:
    """A conversation: one speaker, one text and, when annotated, one label per utterance."""

    id: str
    speakers: tuple[str, ...]
    utterances: tuple[str, ...]
    labels: tuple[str, ...] | None = None

    def __post_init__(self):
        if len(self.speakers) != len(self.utterances):
            raise ValueError(f"dialogue {self.id}: {len(self.speakers)} speakers, {len(self.utterances)} utterances")
        if self.labels is not None and len(self.labels) != len(self.utterances):
            raise ValueError(f"dialogue {self.id}: {len(self.labels)} labels, {len(self.utterances)} utterances")
        if not self.utterances:
            raise ValueError(f"dialogue {self.id} is empty")

    def __len__(self):
        return len(self.utterances)


def parse_dialogue(lines, dialogue_id="", labelled=True):
    """Build a `Dialogue` from ``speaker|utterance|label`` lines, or ``speaker|utterance`` lines.

    The speaker ends at the first ``|`` and the label starts after the last one, so the
    utterance itself may contain the separator. Blank lines are skipped.
    """
    speakers, utterances, labels = [], [], []
    for number, line in enumerate(lines, start=1):
        line = line.strip()
        if not line:
            continue
        speaker, separator, rest = line.partition("|")
        if labelled:
            rest, separator, label = rest.rpartition("|")
            labels.append(label.strip())
        if not separator or not speaker.strip() or (labelled and not labels[-1]):
            expected = "speaker|utterance|label" if labelled else "speaker|utterance"
            raise ValueError(f"dialogue {dialogue_id!r}, line {number}: expected {expected}, got {line!r}")
        speakers.append(speaker.strip())
        utterances.append(rest.strip())
    return Dialogue(dialogue_id, tuple(speakers), tuple(utterances), tuple(labels) if labelled else None)


def read_dialogue(path, labelled=True):
    path = Path(path)
    return parse_dialogue(path.read_text(encoding="utf-8").splitlines(), path.stem, labelled)


def read_split(data_dir, split):
    """The dialogues of ``<data_dir>/swda/<split>/``, in the order of their file names."""
    split_dir = Path(data_dir) / SWDA_DIR / split
    paths = sorted(split_dir.glob("*.txt"), key=lambda p: p.name)
    if not paths:
        raise FileNotFoundError(f"No dialogues in {split_dir}. Run `python -m dialog_act.download` first.")
    return [read_dialogue(path) for path in paths]


_TOKEN = re.compile(
    r"n't\b"  # the negation of "do n't", "ca n't"
    r"|(?<=\w)'(?:s|re|ve|ll|d|m)\b"  # clitics: "it 's", "we 're", "i 'm"
    r"|\w+?(?=n't\b)"  # the stem before a negation
    r"|\w+(?:-\w+)*"  # words, with inner hyphens kept: "uh-huh"
    r"|-+"  # a dash of any length
    r"|[^\w\s]"  # any other punctuation mark on its own
)


def tokenize(text):
    """Lowercase ``text`` and split it the way the GloVe vocabulary is split.

    Punctuation is kept, each mark as its own token, and contractions are split as in the
    Penn Treebank: ``"Don't you think it's odd?"`` gives ``do n't you think it 's odd ?``.
    """
    return _TOKEN.findall(text.lower())


class Vocabulary:
    """Word ids. Id 0 is padding and id 1 stands for every word outside the vocabulary."""

    pad_id = PAD_ID

    def __init__(self, words):
        self.words = [PAD, UNK, *words]
        self.index = {word: i for i, word in enumerate(self.words)}
        if len(self.index) != len(self.words):
            raise ValueError("the vocabulary contains a word twice")

    @classmethod
    def build(cls, dialogues, min_count=2):
        """Collect the words that occur at least ``min_count`` times, in alphabetical order.

        Rarer words are left to the unknown-word id. With ``min_count=1`` no training word
        would ever map to it, and its vector would reach the test data untrained.
        """
        counts = Counter(token for dialogue in dialogues for text in dialogue.utterances for token in tokenize(text))
        return cls(sorted(word for word, count in counts.items() if count >= min_count))

    def __len__(self):
        return len(self.words)

    def __contains__(self, word):
        return word in self.index

    def encode(self, text):
        """Word ids of an utterance. An utterance without tokens becomes one unknown word."""
        ids = [self.index.get(token, UNK_ID) for token in tokenize(text)]
        return ids or [UNK_ID]


class LabelSet:
    """Label ids, in alphabetical order of the labels so that they are the same on every run."""

    def __init__(self, labels):
        self.labels = sorted(set(labels))
        self.index = {label: i for i, label in enumerate(self.labels)}

    @classmethod
    def build(cls, dialogues):
        return cls(label for dialogue in dialogues for label in dialogue.labels)

    def __len__(self):
        return len(self.labels)

    def encode(self, labels):
        try:
            return [self.index[label] for label in labels]
        except KeyError as error:
            raise ValueError(f"label {error.args[0]!r} is not in the label set") from None

    def decode(self, ids):
        return [self.labels[i] for i in ids]


def random_embeddings(vocab, dim=300, seed=0):
    """An embedding matrix with small random vectors and a zero vector for padding."""
    rng = np.random.default_rng(seed)
    matrix = rng.uniform(-0.25, 0.25, size=(len(vocab), dim)).astype(np.float32)
    matrix[PAD_ID] = 0.0
    return matrix


def load_glove(path, vocab, seed=0):
    """Build the embedding matrix of ``vocab`` from a GloVe text file.

    Words without a pre-trained vector, the unknown word among them, keep a small random
    vector. Returns the matrix and the number of vocabulary words that were found.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `python -m dialog_act.download` first.")

    vectors = {}
    with open(path, encoding="utf-8") as f:
        for line in f:
            word, _, rest = line.partition(" ")
            if word in vocab.index and word not in vectors:
                vectors[word] = np.asarray(rest.split(), dtype=np.float32)
    if not vectors:
        raise ValueError(f"{path} holds no vector for any word of the vocabulary")

    dim = len(next(iter(vectors.values())))
    matrix = random_embeddings(vocab, dim, seed)
    for word, vector in vectors.items():
        matrix[vocab.index[word]] = vector
    logger.info("%d of %d vocabulary words have a pre-trained vector", len(vectors), len(vocab) - 2)
    return matrix, len(vectors)
