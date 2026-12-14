"""Label a conversation with a saved model.

The input has one utterance per line, ``speaker|utterance``; the output adds the label::

    python -m dialog_act.predict --checkpoint save/tagger.pt conversation.txt

A checkpoint is written by ``python -m dialog_act.train --save``. From Python::

    predictor = Predictor.load("save/tagger.pt")
    predictor.predict([("A", "Do you have any pets?"), ("B", "Uh-huh.")])
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

from dialog_act.data import Dialogue, LabelSet, Vocabulary, parse_dialogue
from dialog_act.dataloader import DialogueDataset, make_loader
from dialog_act.models import DialogActTagger

MODEL_OPTIONS = (
    "pooling",
    "context",
    "graph",
    "decoder",
    "utterance_hidden",
    "dialogue_hidden",
    "dropout",
    "freeze_embeddings",
)


def build_text_encoder(config, words=None):
    """The `Vocabulary` of a word-level model, or the subword tokenizer of a transformer model."""
    if config["encoder"] == "transformer":
        from dialog_act.models.transformer import TransformerTextEncoder

        return TransformerTextEncoder(config["transformer_name"], config["max_utterance_len"])
    return Vocabulary(words)


def build_model(config, n_labels, emb_matrix=None):
    """Create a `DialogActTagger` from a configuration dict, as stored in a checkpoint.

    ``config`` holds the options of the tagger plus ``encoder`` (``"lstm"`` or ``"transformer"``)
    and, for a transformer, ``transformer_name``.
    """
    options = {name: config[name] for name in MODEL_OPTIONS if name in config}
    utterance_encoder = None
    if config["encoder"] == "transformer":
        from dialog_act.models.transformer import TransformerUtteranceEncoder

        utterance_encoder = TransformerUtteranceEncoder(config["transformer_name"])
    return DialogActTagger(emb_matrix, n_labels, utterance_encoder=utterance_encoder, **options)


class Predictor:
    """A trained tagger together with everything needed to apply it to text."""

    def __init__(self, model, text_encoder, label_set, config, device="cpu"):
        self.device = torch.device(device)
        self.model = model.to(self.device).eval()
        self.text_encoder = text_encoder
        self.label_set = label_set
        self.config = dict(config)

    def predict(self, conversation, batch_size=16):
        """Label one conversation, a list of ``(speaker, utterance)`` pairs.

        Returns one label per utterance. `predict_dialogues` labels several conversations.
        """
        speakers, utterances = zip(*conversation)
        return self.predict_dialogues([Dialogue("", tuple(speakers), tuple(utterances))], batch_size)[0]

    @torch.no_grad()
    def predict_dialogues(self, dialogues, batch_size=16):
        """Label `dialog_act.data.Dialogue` objects. Returns one list of labels per dialogue."""
        dataset = DialogueDataset(dialogues, self.text_encoder, max_utterance_len=self.config.get("max_utterance_len"))
        labels = []
        for batch in make_loader(dataset, batch_size):
            for ids in self.model.predict(batch.to(self.device)):
                labels.append(self.label_set.decode(ids))
        return labels

    def save(self, path):
        """Write the weights, the vocabulary, the labels and the configuration to one file."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        checkpoint = {
            "config": self.config,
            "labels": self.label_set.labels,
            "words": getattr(self.text_encoder, "words", [None, None])[2:],
            "state_dict": {name: value.cpu() for name, value in self.model.state_dict().items()},
        }
        torch.save(checkpoint, path)

    @classmethod
    def load(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        config = checkpoint["config"]
        label_set = LabelSet(checkpoint["labels"])
        text_encoder = build_text_encoder(config, checkpoint["words"])
        emb_matrix = None
        if config["encoder"] != "transformer":
            emb_matrix = np.zeros(
                checkpoint["state_dict"]["utterance_encoder.embedding.weight"].shape, dtype=np.float32
            )
        model = build_model(config, len(label_set), emb_matrix)
        model.load_state_dict(checkpoint["state_dict"])
        return cls(model, text_encoder, label_set, config, device)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("input", nargs="?", help="file with one `speaker|utterance` line per utterance; default: stdin")
    parser.add_argument("--checkpoint", required=True, help="file written by `python -m dialog_act.train --save`")
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args(argv)

    text = Path(args.input).read_text(encoding="utf-8") if args.input else sys.stdin.read()
    dialogue = parse_dialogue(text.splitlines(), labelled=False)
    labels = Predictor.load(args.checkpoint, args.device).predict_dialogues([dialogue])[0]
    for speaker, utterance, label in zip(dialogue.speakers, dialogue.utterances, labels):
        print(f"{speaker}|{utterance}|{label}")


if __name__ == "__main__":
    main()
