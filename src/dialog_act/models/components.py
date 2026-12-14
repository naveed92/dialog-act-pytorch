"""Building blocks of the tagger: BiLSTM, utterance encoder, pooling and dialogue encoder."""

from __future__ import annotations

import torch
import torch.nn as nn

from dialog_act.utils import lengths_to_mask

POOLINGS = ("attention", "last")


class BiLSTM(nn.Module):
    """A bidirectional LSTM over padded sequences of different lengths.

    It computes what ``nn.LSTM(bidirectional=True)`` computes for a packed sequence, with two
    one-directional LSTMs and no packing: the backward LSTM reads every sequence reversed
    within its own length, so it starts at the last real element and never sees padding.
    On a CPU this is several times faster than a packed sequence, whose backward pass
    allocates a buffer the size of the whole input for every time step.
    """

    def __init__(self, input_dim, hidden):
        super().__init__()
        self.forward_lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.backward_lstm = nn.LSTM(input_dim, hidden, batch_first=True)
        self.output_dim = 2 * hidden

    def forward(self, inputs, lengths):
        """``inputs`` is ``(n, max_len, input_dim)`` and ``lengths`` is ``(n,)``, each at least 1.

        Returns ``(states, final)``. ``states`` is ``(n, max_len, 2 * hidden)``, the forward and
        backward states at every position, zero beyond the length of a sequence. ``final`` is
        ``(n, 2 * hidden)``: the forward state at the last element of each sequence joined with
        the backward state at its first.
        """
        mask = lengths_to_mask(lengths, inputs.size(1))
        positions = torch.arange(inputs.size(1), device=inputs.device).unsqueeze(0)
        # Position p of a sequence of length n maps to n - 1 - p; padded positions map to 0.
        flip = (lengths.unsqueeze(1) - 1 - positions).clamp(min=0).unsqueeze(-1)

        forward, _ = self.forward_lstm(inputs)
        backward, _ = self.backward_lstm(inputs.gather(1, flip.expand_as(inputs)))
        backward = backward.gather(1, flip.expand_as(backward))

        last = (lengths - 1).view(-1, 1, 1).expand(-1, 1, forward.size(2))
        final = torch.cat([forward.gather(1, last).squeeze(1), backward[:, 0]], dim=1)
        states = torch.cat([forward, backward], dim=2) * mask.unsqueeze(-1)
        return states, final


class AttentionPooling(nn.Module):
    """Additive attention over the states of a sequence (Yang et al., 2016).

    Each state gets a score ``v . tanh(W h + b)``; the result is the average of the states
    weighted by the softmax of the scores over the real positions.
    """

    def __init__(self, dim):
        super().__init__()
        self.projection = nn.Linear(dim, dim)
        self.score = nn.Linear(dim, 1, bias=False)

    def forward(self, states, mask):
        """``states`` is ``(n, max_len, dim)`` and ``mask`` is ``(n, max_len)``, True at real positions."""
        scores = self.score(torch.tanh(self.projection(states))).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~mask, float("-inf")), dim=1)
        return (weights.unsqueeze(-1) * states).sum(dim=1)


def encode_in_chunks(encode, tokens, lengths, chunk_size):
    """Apply ``encode(tokens, lengths)`` to chunks of utterances of similar length.

    A batch of dialogues holds a few long utterances among thousands of short ones, and
    encoding them together would spend most of the time on padding. The utterances are
    therefore sorted by length and encoded ``chunk_size`` at a time, each chunk padded only
    to its own longest utterance. The result is the same as for a single call.
    """
    vectors = None
    for chunk in torch.argsort(lengths).split(chunk_size):
        chunk_lengths = lengths[chunk]
        encoded = encode(tokens[chunk, : int(chunk_lengths.max())], chunk_lengths)
        if vectors is None:
            vectors = encoded.new_zeros(tokens.size(0), encoded.size(1))
        vectors[chunk] = encoded
    return vectors


class UtteranceEncoder(nn.Module):
    """Word embeddings and a BiLSTM over the words, pooled into one vector per utterance.

    ``pooling="last"`` joins the two final states of the LSTM: the forward state after the
    last word and the backward state after the first. ``pooling="attention"`` takes an
    attention-weighted average of the states at every word.
    """

    def __init__(self, emb_matrix, hidden=100, pooling="attention", freeze_embeddings=False, chunk_size=256):
        super().__init__()
        if pooling not in POOLINGS:
            raise ValueError(f"pooling must be one of {POOLINGS}, got {pooling!r}")
        weights = torch.as_tensor(emb_matrix, dtype=torch.float)
        self.embedding = nn.Embedding.from_pretrained(weights, freeze=freeze_embeddings, padding_idx=0)
        self.lstm = BiLSTM(weights.size(1), hidden)
        self.pooling = pooling
        self.attention = AttentionPooling(2 * hidden) if pooling == "attention" else None
        self.output_dim = 2 * hidden
        self.chunk_size = chunk_size

    def forward(self, tokens, lengths):
        """``tokens`` is ``(n_utterances, max_len)`` and ``lengths`` is ``(n_utterances,)``; returns
        ``(n_utterances, output_dim)``."""
        return encode_in_chunks(self._encode, tokens, lengths, self.chunk_size)

    def _encode(self, tokens, lengths):
        states, final = self.lstm(self.embedding(tokens), lengths)
        if self.pooling == "last":
            return final
        return self.attention(states, lengths_to_mask(lengths, tokens.size(1)))


class DialogueEncoder(nn.Module):
    """A BiLSTM over the utterance vectors of each dialogue."""

    def __init__(self, input_dim, hidden=200):
        super().__init__()
        self.lstm = BiLSTM(input_dim, hidden)
        self.output_dim = 2 * hidden

    def forward(self, utterances, lengths):
        """``utterances`` is ``(batch, max_dialogue_len, input_dim)`` and ``lengths`` is ``(batch,)``;
        returns ``(batch, max_dialogue_len, output_dim)``."""
        return self.lstm(utterances, lengths)[0]
