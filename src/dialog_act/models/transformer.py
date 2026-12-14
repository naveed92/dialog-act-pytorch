"""A pre-trained transformer as utterance encoder. Needs the optional ``transformers`` package::

pip install -e ".[transformer]"
"""

from __future__ import annotations

import torch.nn as nn

from dialog_act.models.components import encode_in_chunks
from dialog_act.utils import lengths_to_mask

DEFAULT_MODEL = "distilroberta-base"


def _transformers():
    try:
        import transformers
    except ImportError as error:
        raise ImportError('The transformer encoder needs `pip install -e ".[transformer]"`') from error
    return transformers


class TransformerTextEncoder:
    """Turns the text of an utterance into the subword ids of a pre-trained model.

    It stands in for `dialog_act.data.Vocabulary` in `dialog_act.dataloader.DialogueDataset`.
    """

    def __init__(self, name=DEFAULT_MODEL, max_len=64):
        self.tokenizer = _transformers().AutoTokenizer.from_pretrained(name)
        self.pad_id = self.tokenizer.pad_token_id
        self.max_len = max_len

    def encode(self, text):
        return self.tokenizer.encode(text, truncation=True, max_length=self.max_len)


class TransformerUtteranceEncoder(nn.Module):
    """Encodes every utterance on its own and averages the states of its subwords."""

    def __init__(self, name=DEFAULT_MODEL, chunk_size=128):
        super().__init__()
        self.model = _transformers().AutoModel.from_pretrained(name)
        self.output_dim = self.model.config.hidden_size
        self.chunk_size = chunk_size

    def forward(self, tokens, lengths):
        """``tokens`` is ``(n_utterances, max_len)`` and ``lengths`` is ``(n_utterances,)``; returns
        ``(n_utterances, output_dim)``."""
        return encode_in_chunks(self._encode, tokens, lengths, self.chunk_size)

    def _encode(self, tokens, lengths):
        mask = lengths_to_mask(lengths, tokens.size(1))
        states = self.model(input_ids=tokens, attention_mask=mask).last_hidden_state
        return (states * mask.unsqueeze(-1)).sum(dim=1) / lengths.unsqueeze(-1)
