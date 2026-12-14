"""`DialogActTagger`: a hierarchical encoder with a CRF or softmax output layer."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchcrf import CRF

from dialog_act.models.components import DialogueEncoder, UtteranceEncoder
from dialog_act.models.gcn import GCNLayer
from dialog_act.utils import lengths_to_mask

CONTEXTS = ("lstm", "none")
DECODERS = ("crf", "softmax")


class DialogActTagger(nn.Module):
    """Labels every utterance of a dialogue with a dialogue act.

    An utterance encoder turns the words of each utterance into a vector, a dialogue encoder
    reads those vectors in order, and an output layer scores the labels. The variants of the
    model are options of this one class:

    Args:
        emb_matrix: word vectors, ``(vocabulary size, dim)``. Unused with ``utterance_encoder``.
        n_labels: size of the label set.
        pooling: how the word states of an utterance become one vector, ``"attention"`` or
            ``"last"``. See `dialog_act.models.components.UtteranceEncoder`.
        context: ``"lstm"`` runs a BiLSTM over the utterance vectors of a dialogue; ``"none"``
            classifies every utterance from its own vector.
        graph: add a graph convolution over the speaker graph, in which every utterance is
            linked to the most recent utterance of the other speaker. Its output is joined to
            the output of the dialogue encoder.
        decoder: ``"crf"`` learns label transitions and decodes the best label sequence with
            Viterbi; ``"softmax"`` picks the best label of each utterance independently.
        utterance_hidden, dialogue_hidden: hidden sizes of the two BiLSTMs, per direction.
        dropout: drop probability, applied to the utterance vectors and the context vectors.
        freeze_embeddings: keep the word vectors fixed.
        utterance_encoder: a module to use in place of the word-level BiLSTM. It is called with
            ``(tokens, token_lengths)``, returns one vector per utterance and has an
            ``output_dim``. See `dialog_act.models.transformer`.
    """

    def __init__(
        self,
        emb_matrix,
        n_labels,
        pooling="attention",
        context="lstm",
        graph=False,
        decoder="crf",
        utterance_hidden=100,
        dialogue_hidden=200,
        dropout=0.2,
        freeze_embeddings=False,
        utterance_encoder=None,
    ):
        super().__init__()
        if context not in CONTEXTS:
            raise ValueError(f"context must be one of {CONTEXTS}, got {context!r}")
        if decoder not in DECODERS:
            raise ValueError(f"decoder must be one of {DECODERS}, got {decoder!r}")

        self.n_labels = n_labels
        self.utterance_encoder = utterance_encoder or UtteranceEncoder(
            emb_matrix, utterance_hidden, pooling, freeze_embeddings
        )
        utterance_dim = self.utterance_encoder.output_dim
        self.dropout = nn.Dropout(dropout)

        feature_dim = utterance_dim
        self.dialogue_encoder = None
        if context == "lstm":
            self.dialogue_encoder = DialogueEncoder(utterance_dim, dialogue_hidden)
            feature_dim = self.dialogue_encoder.output_dim
        self.gcn = None
        if graph:
            self.gcn = GCNLayer(utterance_dim, dialogue_hidden)
            feature_dim += dialogue_hidden

        self.output = nn.Linear(feature_dim, n_labels)
        self.crf = CRF(n_labels, batch_first=True) if decoder == "crf" else None

    def forward(self, batch):
        """Label scores of shape ``(batch, max_dialogue_len, n_labels)``.

        With a CRF these are its emission scores, otherwise the logits of the softmax.
        Positions beyond the length of a dialogue hold scores of zero vectors; `loss` and
        `predict` ignore them.
        """
        mask = lengths_to_mask(batch.dialogue_lengths)
        vectors = self.utterance_encoder(batch.tokens, batch.token_lengths)  # (n_utterances, dim)

        utterances = vectors.new_zeros(*mask.shape, vectors.size(1))
        utterances[mask] = self.dropout(vectors)
        features = utterances
        if self.dialogue_encoder is not None:
            features = self.dropout(self.dialogue_encoder(utterances, batch.dialogue_lengths))
        if self.gcn is not None:
            neighbours = vectors.new_zeros(*mask.shape, self.gcn.bias.size(0))
            neighbours[mask] = self.dropout(torch.relu(self.gcn(vectors, batch.edge_index)))
            features = torch.cat([features, neighbours], dim=2)
        return self.output(features)

    def loss(self, batch, scores=None):
        """Mean negative log-likelihood per utterance of the labels in ``batch``."""
        if scores is None:
            scores = self(batch)
        mask = lengths_to_mask(batch.dialogue_lengths)
        if self.crf is not None:
            total = -self.crf(scores, batch.labels, mask=mask, reduction="sum")
        else:
            total = F.cross_entropy(scores[mask], batch.labels[mask], reduction="sum")
        return total / mask.sum()

    @torch.no_grad()
    def predict(self, batch, scores=None):
        """Predicted label ids: one list per dialogue, as long as the dialogue."""
        if scores is None:
            scores = self(batch)
        if self.crf is not None:
            return self.crf.decode(scores, mask=lengths_to_mask(batch.dialogue_lengths))
        best = scores.argmax(dim=2).tolist()
        return [row[:length] for row, length in zip(best, batch.dialogue_lengths.tolist())]
