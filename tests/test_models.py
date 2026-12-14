import itertools

import pytest
import torch
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence

from dialog_act.data import Dialogue, LabelSet, Vocabulary, random_embeddings
from dialog_act.dataloader import DialogueDataset
from dialog_act.models import AttentionPooling, BiLSTM, DialogActTagger, GCNLayer, UtteranceEncoder, speaker_edges

VARIANTS = list(itertools.product(("attention", "last"), ("lstm", "none"), (False, True), ("crf", "softmax")))


def make_tagger(corpus, pooling="attention", context="lstm", graph=False, decoder="crf", seed=0):
    torch.manual_seed(seed)
    n_labels = len(corpus["label_set"])
    return DialogActTagger(corpus["emb_matrix"], n_labels, pooling, context, graph, decoder, 6, 7)


def collate(corpus, indices, split="train"):
    dataset = corpus["datasets"][split]
    return dataset.collate([dataset[i] for i in indices])


# Utterance encoder


def packed_reference(bilstm, inputs, lengths):
    """States and final states of ``nn.LSTM(bidirectional=True)`` with the weights of ``bilstm``."""
    reference = torch.nn.LSTM(inputs.size(2), bilstm.output_dim // 2, bidirectional=True, batch_first=True)
    with torch.no_grad():
        for lstm, suffix in ((bilstm.forward_lstm, ""), (bilstm.backward_lstm, "_reverse")):
            for name in ("weight_ih_l0", "weight_hh_l0", "bias_ih_l0", "bias_hh_l0"):
                getattr(reference, name + suffix).copy_(getattr(lstm, name))
    packed = pack_padded_sequence(inputs, lengths, batch_first=True, enforce_sorted=False)
    output, (final, _) = reference(packed)
    states, _ = pad_packed_sequence(output, batch_first=True, total_length=inputs.size(1))
    return states, torch.cat([final[0], final[1]], dim=1)


def test_bilstm_matches_a_packed_bidirectional_lstm():
    torch.manual_seed(0)
    bilstm = BiLSTM(4, 5)
    inputs = torch.randn(4, 6, 4)
    lengths = torch.tensor([6, 1, 3, 5])
    states, final = bilstm(inputs, lengths)

    expected_states, expected_final = packed_reference(bilstm, inputs, lengths)
    torch.testing.assert_close(states, expected_states, atol=1e-6, rtol=0)
    torch.testing.assert_close(final, expected_final, atol=1e-6, rtol=0)
    assert not states[1, 1:].any() and not states[2, 3:].any()  # zero beyond the length


def test_bilstm_ignores_the_content_of_padding():
    torch.manual_seed(0)
    bilstm = BiLSTM(4, 5)
    inputs = torch.randn(3, 6, 4)
    lengths = torch.tensor([2, 6, 4])
    states, final = bilstm(inputs, lengths)

    changed = inputs.clone()
    changed[0, 2:] = 50.0
    changed[2, 4:] = -50.0
    changed_states, changed_final = bilstm(changed, lengths)
    torch.testing.assert_close(changed_states, states)
    torch.testing.assert_close(changed_final, final)


def test_last_state_pooling_joins_the_final_states_of_both_directions(corpus):
    torch.manual_seed(0)
    encoder = UtteranceEncoder(corpus["emb_matrix"], hidden=5, pooling="last")
    tokens = torch.tensor([[4, 7, 5, 9, 3]])
    vector = encoder(tokens, torch.tensor([5]))[0]

    embedded = encoder.embedding(tokens)
    forward, _ = encoder.lstm.forward_lstm(embedded)
    backward, _ = encoder.lstm.backward_lstm(embedded.flip(1))  # reads the words from last to first
    torch.testing.assert_close(vector[:5], forward[0, -1])  # forward LSTM after the last word
    torch.testing.assert_close(vector[5:], backward[0, -1])  # backward LSTM after the first word
    assert not torch.allclose(vector[5:], backward[0, 0])  # not its state after a single word

    _, expected = packed_reference(encoder.lstm, embedded, torch.tensor([5]))
    torch.testing.assert_close(vector, expected[0], atol=1e-6, rtol=0)


@pytest.mark.parametrize("pooling", ["last", "attention"])
def test_utterance_vectors_do_not_depend_on_padding(corpus, pooling):
    torch.manual_seed(0)
    encoder = UtteranceEncoder(corpus["emb_matrix"], hidden=5, pooling=pooling)
    alone = encoder(torch.tensor([[4, 7, 5]]), torch.tensor([3]))[0]

    padded = torch.tensor([[4, 7, 5, 0, 0, 0], [3, 9, 8, 6, 2, 4], [6, 0, 0, 0, 0, 0]])
    batch = encoder(padded, torch.tensor([3, 6, 1]))
    torch.testing.assert_close(batch[0], alone)


@pytest.mark.parametrize("pooling", ["last", "attention"])
def test_utterance_vectors_do_not_depend_on_the_chunks(corpus, pooling):
    batch = collate(corpus, range(6))
    torch.manual_seed(0)
    whole = UtteranceEncoder(corpus["emb_matrix"], hidden=5, pooling=pooling, chunk_size=10_000)
    torch.manual_seed(0)
    chunked = UtteranceEncoder(corpus["emb_matrix"], hidden=5, pooling=pooling, chunk_size=3)
    expected = whole(batch.tokens, batch.token_lengths)
    torch.testing.assert_close(chunked(batch.tokens, batch.token_lengths), expected, atol=1e-6, rtol=0)


def test_attention_pooling_ignores_padded_positions():
    torch.manual_seed(0)
    pooling = AttentionPooling(4)
    states = torch.randn(2, 5, 4)
    mask = torch.tensor([[True, True, False, False, False], [True] * 5])
    changed = states.clone()
    changed[0, 2:] = 100.0
    torch.testing.assert_close(pooling(states, mask)[0], pooling(changed, mask)[0])

    one_word = pooling(states, torch.tensor([[True, False, False, False, False]] * 2))
    torch.testing.assert_close(one_word, states[:, 0])


def test_unknown_pooling_is_rejected(corpus):
    with pytest.raises(ValueError, match="pooling"):
        UtteranceEncoder(corpus["emb_matrix"], pooling="mean")


# Speaker graph


def test_speaker_edges_match_a_hand_worked_example():
    #          0    1    2    3    4    5    6
    speakers = ["A", "A", "B", "B", "A", "B", "B"]
    # 0 and 1: no other speaker yet. 2 and 3 answer A's last utterance, 1. 4 answers 3. 5 and 6 answer 4.
    assert speaker_edges(speakers) == [(1, 2), (1, 3), (3, 4), (4, 5), (4, 6)]


def test_speaker_edges_special_cases():
    assert speaker_edges(["A"]) == []
    assert speaker_edges(["A", "A", "A"]) == []
    assert speaker_edges(["A", "B", "A", "B"]) == [(0, 1), (1, 2), (2, 3)]
    assert speaker_edges(["A", "B", "C"]) == [(0, 1), (1, 2)]  # more than two speakers: the previous other speaker


def test_gcn_layer_matches_the_normalised_adjacency_matrix():
    torch.manual_seed(0)
    layer = GCNLayer(3, 2)
    layer.bias.data = torch.tensor([0.5, -0.5])
    x = torch.randn(4, 3)
    edges = torch.tensor([[0, 1], [0, 2], [2, 3]]).t()  # node 0 feeds 1 and 2, node 2 feeds 3

    adjacency = torch.eye(4)  # adjacency[target, source], with self-loops
    for source, target in edges.t().tolist():
        adjacency[target, source] = 1.0
    degree = adjacency.sum(dim=1)  # incoming edges: 1, 2, 2, 2
    assert degree.tolist() == [1.0, 2.0, 2.0, 2.0]
    normalised = adjacency / (degree.unsqueeze(1) * degree.unsqueeze(0)).sqrt()

    expected = normalised @ layer.linear(x) + layer.bias
    torch.testing.assert_close(layer(x, edges), expected)


def test_gcn_layer_without_edges_is_a_linear_layer():
    torch.manual_seed(0)
    layer = GCNLayer(3, 2)
    x = torch.randn(4, 3)
    torch.testing.assert_close(layer(x, torch.zeros((2, 0), dtype=torch.long)), layer.linear(x) + layer.bias)


# Tagger


@pytest.mark.parametrize("pooling, context, graph, decoder", VARIANTS)
def test_a_dialogue_is_labelled_the_same_alone_and_in_a_padded_batch(corpus, pooling, context, graph, decoder):
    model = make_tagger(corpus, pooling, context, graph, decoder).eval()
    indices = [0, 1, 2, 3, 4]
    together = collate(corpus, indices)
    assert len(set(together.dialogue_lengths.tolist())) > 1  # the batch needs padding
    scores = model(together)
    predictions = model.predict(together)

    for row, index in enumerate(indices):
        alone = collate(corpus, [index])
        length = int(alone.dialogue_lengths[0])
        torch.testing.assert_close(model(alone)[0], scores[row, :length], atol=1e-5, rtol=0)
        assert model.predict(alone)[0] == predictions[row]


@pytest.mark.parametrize("decoder", ["crf", "softmax"])
def test_predict_returns_one_list_per_dialogue(corpus, decoder):
    model = make_tagger(corpus, decoder=decoder).eval()
    batch = collate(corpus, range(12))
    predictions = model.predict(batch)
    assert [len(p) for p in predictions] == batch.dialogue_lengths.tolist()
    assert all(0 <= label < len(corpus["label_set"]) for p in predictions for label in p)


@pytest.mark.parametrize("decoder", ["crf", "softmax"])
def test_loss_ignores_the_padding_of_the_labels(corpus, decoder):
    model = make_tagger(corpus, decoder=decoder).eval()
    batch = collate(corpus, [0, 1, 2])
    loss = model.loss(batch)

    mask = torch.arange(batch.labels.size(1)).unsqueeze(0) < batch.dialogue_lengths.unsqueeze(1)
    batch.labels[~mask] = len(corpus["label_set"]) - 1
    torch.testing.assert_close(model.loss(batch), loss)


@pytest.mark.parametrize("decoder", ["crf", "softmax"])
def test_loss_is_the_mean_over_utterances(corpus, decoder):
    model = make_tagger(corpus, decoder=decoder).eval()
    first, second = collate(corpus, [0]), collate(corpus, [1])
    n_first, n_second = int(first.dialogue_lengths[0]), int(second.dialogue_lengths[0])
    expected = (model.loss(first) * n_first + model.loss(second) * n_second) / (n_first + n_second)
    torch.testing.assert_close(model.loss(collate(corpus, [0, 1])), expected, atol=1e-5, rtol=0)


def test_dialogues_in_a_batch_do_not_share_edges(corpus):
    model = make_tagger(corpus, graph=True).eval()
    batch = collate(corpus, [0, 1])
    other = collate(corpus, [0, 2])
    n = int(batch.dialogue_lengths[0])
    torch.testing.assert_close(model(batch)[0, :n], model(other)[0, :n], atol=1e-5, rtol=0)


def test_graph_changes_the_scores_only_through_the_edges(corpus):
    model = make_tagger(corpus, graph=True).eval()
    batch = collate(corpus, [0])
    scores = model(batch)
    batch.edge_index = batch.edge_index[:, 1:]
    assert not torch.allclose(model(batch), scores)


def test_every_parameter_receives_a_gradient(corpus):
    model = make_tagger(corpus, graph=True)
    model.loss(collate(corpus, range(4))).backward()
    missing = [name for name, p in model.named_parameters() if p.grad is None or not p.grad.abs().sum() > 0]
    assert missing == []


def test_the_unknown_word_vector_is_trained():
    dialogues = [Dialogue("1", ("A", "B"), ("the dog saw the cat", "the dog ran"), ("s", "s"))]
    vocab = Vocabulary.build(dialogues, min_count=2)  # "saw", "cat" and "ran" become the unknown word
    dataset = DialogueDataset(dialogues, vocab, LabelSet(["q", "s"]))
    model = DialogActTagger(random_embeddings(vocab, 8), 2, utterance_hidden=4, dialogue_hidden=4)
    model.loss(dataset.collate([dataset[0]])).backward()
    gradient = model.utterance_encoder.embedding.weight.grad
    assert gradient[1].abs().sum() > 0  # unknown word
    assert gradient[0].abs().sum() == 0  # padding


def test_frozen_embeddings_are_not_parameters_to_train(corpus):
    model = DialogActTagger(corpus["emb_matrix"], 4, freeze_embeddings=True)
    assert not model.utterance_encoder.embedding.weight.requires_grad


def test_options_shape_the_model(corpus):
    plain = make_tagger(corpus, context="none", decoder="softmax")
    assert plain.dialogue_encoder is None and plain.gcn is None and plain.crf is None
    assert plain.output.in_features == 12

    full = make_tagger(corpus, graph=True)
    assert full.output.in_features == 2 * 7 + 7
    assert full.crf is not None


@pytest.mark.parametrize("option", [{"context": "cnn"}, {"decoder": "ctc"}, {"pooling": "max"}])
def test_unknown_options_are_rejected(corpus, option):
    with pytest.raises(ValueError):
        DialogActTagger(corpus["emb_matrix"], 4, **option)


def test_a_custom_utterance_encoder_replaces_the_word_lstm(corpus):
    class BagOfWords(torch.nn.Module):
        output_dim = 3

        def __init__(self):
            super().__init__()
            self.embedding = torch.nn.Embedding(len(corpus["vocab"]), 3, padding_idx=0)

        def forward(self, tokens, lengths):
            return self.embedding(tokens).sum(dim=1) / lengths.unsqueeze(1)

    model = DialogActTagger(None, 4, context="none", decoder="softmax", utterance_encoder=BagOfWords())
    assert model.output.in_features == 3
    batch = collate(corpus, [0, 1])
    assert model(batch).shape == (2, int(batch.dialogue_lengths.max()), 4)
