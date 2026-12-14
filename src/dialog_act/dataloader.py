"""Dataset, collate function and loaders that turn dialogues into padded batches."""

from __future__ import annotations

from dataclasses import dataclass, fields

import torch
from torch.utils.data import DataLoader, Dataset

from dialog_act.models.gcn import speaker_edges


@dataclass
class Batch:
    """A batch of dialogues.

    The utterances of all dialogues are stacked, dialogue after dialogue, so no padded
    utterance is ever encoded: with ``n`` utterances in total, ``tokens`` is ``(n, max_words)``
    and ``token_lengths`` is ``(n,)``. ``dialogue_lengths`` is ``(batch,)`` and says how the
    stack divides into dialogues. ``labels`` is ``(batch, max_dialogue_len)``, padded with 0,
    or None for unlabelled dialogues. ``edge_index`` is ``(2, n_edges)`` and holds the speaker
    graphs of all dialogues, numbered by position in the stack.
    """

    tokens: torch.Tensor
    token_lengths: torch.Tensor
    dialogue_lengths: torch.Tensor
    edge_index: torch.Tensor
    labels: torch.Tensor | None = None
    ids: tuple[str, ...] = ()

    def to(self, device):
        moved = {
            f.name: value.to(device) if isinstance(value := getattr(self, f.name), torch.Tensor) else value
            for f in fields(self)
        }
        return Batch(**moved)

    def __len__(self):
        return len(self.dialogue_lengths)


class DialogueDataset(Dataset):
    """Dialogues encoded as word ids, label ids and speaker-graph edges.

    ``text_encoder`` turns the text of an utterance into ids: a `dialog_act.data.Vocabulary`
    or any object with an ``encode(text)`` method and a ``pad_id``. ``label_set`` may be None
    for dialogues without labels. Utterances are cut after ``max_utterance_len`` ids.
    """

    def __init__(self, dialogues, text_encoder, label_set=None, max_utterance_len=None):
        self.pad_id = text_encoder.pad_id
        self.items = []
        for dialogue in dialogues:
            tokens = [text_encoder.encode(text)[:max_utterance_len] for text in dialogue.utterances]
            labels = label_set.encode(dialogue.labels) if label_set is not None and dialogue.labels else None
            self.items.append((dialogue.id, tokens, labels, speaker_edges(dialogue.speakers)))

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        return self.items[i]

    def collate(self, items):
        utterances = [tokens for _, dialogue, _, _ in items for tokens in dialogue]
        token_lengths = torch.tensor([len(tokens) for tokens in utterances])
        tokens = torch.full((len(utterances), int(token_lengths.max())), self.pad_id, dtype=torch.long)
        for row, ids in enumerate(utterances):
            tokens[row, : len(ids)] = torch.tensor(ids)

        dialogue_lengths = torch.tensor([len(dialogue) for _, dialogue, _, _ in items])
        offsets = [0, *torch.cumsum(dialogue_lengths, 0).tolist()]
        edges = [
            (source + offset, target + offset) for offset, item in zip(offsets, items) for source, target in item[3]
        ]
        edge_index = torch.tensor(edges, dtype=torch.long).reshape(-1, 2).t().contiguous()

        labels = None
        if all(item[2] is not None for item in items):
            labels = torch.zeros((len(items), int(dialogue_lengths.max())), dtype=torch.long)
            for row, item in enumerate(items):
                labels[row, : len(item[2])] = torch.tensor(item[2])

        return Batch(tokens, token_lengths, dialogue_lengths, edge_index, labels, tuple(item[0] for item in items))


def make_loader(dataset, batch_size=16, shuffle=False, seed=0):
    """A `DataLoader` over whole dialogues. Shuffling is seeded, so runs are repeatable."""
    generator = torch.Generator().manual_seed(seed) if shuffle else None
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=dataset.collate, generator=generator)
