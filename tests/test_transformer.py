"""Tests of the optional transformer encoder, with a tiny untrained model and no download."""

import pytest
import torch

transformers = pytest.importorskip("transformers")

from dialog_act.data import Dialogue, LabelSet  # noqa: E402
from dialog_act.dataloader import DialogueDataset  # noqa: E402
from dialog_act.models import DialogActTagger  # noqa: E402
from dialog_act.models.transformer import TransformerTextEncoder, TransformerUtteranceEncoder  # noqa: E402

WORDS = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", "do", "you", "like", "dogs", "?", "yes", "i", "a", "lot", "."]


@pytest.fixture
def model_dir(tmp_path):
    """A two-layer BERT with random weights and a 15-word vocabulary, saved like a hub model."""
    torch.manual_seed(0)
    (tmp_path / "vocab.txt").write_text("\n".join(WORDS) + "\n")
    transformers.BertTokenizer(str(tmp_path / "vocab.txt")).save_pretrained(tmp_path)
    config = transformers.BertConfig(
        vocab_size=len(WORDS), hidden_size=16, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32
    )
    transformers.BertModel(config).save_pretrained(tmp_path)
    return str(tmp_path)


def test_text_encoder_produces_subword_ids(model_dir):
    encoder = TransformerTextEncoder(model_dir, max_len=5)
    assert encoder.pad_id == 0
    assert encoder.encode("Do you like dogs?") == [2, 5, 6, 7, 3]  # cut to 5 ids, [CLS] and [SEP] kept
    assert encoder.encode("yes") == [2, 10, 3]


def test_utterance_vectors_do_not_depend_on_padding(model_dir):
    encoder = TransformerUtteranceEncoder(model_dir).eval()
    assert encoder.output_dim == 16
    alone = encoder(torch.tensor([[2, 10, 3]]), torch.tensor([3]))
    padded = encoder(torch.tensor([[2, 10, 3, 0, 0, 0], [2, 5, 6, 7, 8, 3]]), torch.tensor([3, 6]))
    torch.testing.assert_close(padded[0], alone[0], atol=1e-5, rtol=0)


@pytest.mark.parametrize("context, decoder", [("none", "softmax"), ("lstm", "crf")])
def test_tagger_trains_with_a_transformer_encoder(model_dir, context, decoder):
    dialogues = [
        Dialogue("1", ("A", "B", "B"), ("Do you like dogs?", "Yes.", "I like dogs a lot."), ("q", "s", "s")),
        Dialogue("2", ("A", "B"), ("Yes.", "Do you?"), ("s", "q")),
    ]
    dataset = DialogueDataset(dialogues, TransformerTextEncoder(model_dir), LabelSet(["q", "s"]))
    batch = dataset.collate([dataset[0], dataset[1]])

    encoder = TransformerUtteranceEncoder(model_dir)
    model = DialogActTagger(None, 2, context=context, decoder=decoder, dialogue_hidden=8, utterance_encoder=encoder)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    losses = []
    for _ in range(15):
        optimizer.zero_grad()
        loss = model.loss(batch)
        loss.backward()
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] / 2
    assert [len(p) for p in model.eval().predict(batch)] == [3, 2]
