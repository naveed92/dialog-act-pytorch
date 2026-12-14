import torch

from dialog_act.data import Dialogue, LabelSet, Vocabulary
from dialog_act.dataloader import DialogueDataset, make_loader


def small_dataset(max_utterance_len=None):
    dialogues = [
        Dialogue("d1", ("A", "B", "A"), ("how are you ?", "fine", "good to hear"), ("q", "s", "s")),
        Dialogue(
            "d2", ("A", "A", "B", "A", "B"), ("hi", "you there ?", "yes", "good", "bye"), ("s", "q", "s", "s", "s")
        ),
    ]
    vocab = Vocabulary.build(dialogues, min_count=1)
    return DialogueDataset(dialogues, vocab, LabelSet(["q", "s"]), max_utterance_len), vocab


def test_collate_stacks_the_real_utterances_only():
    dataset, vocab = small_dataset()
    batch = dataset.collate([dataset[0], dataset[1]])

    assert len(batch) == 2
    assert batch.ids == ("d1", "d2")
    assert batch.dialogue_lengths.tolist() == [3, 5]
    assert batch.token_lengths.tolist() == [4, 1, 3, 1, 3, 1, 1, 1]
    assert batch.tokens.shape == (8, 4)
    assert batch.tokens[0].tolist() == vocab.encode("how are you ?")
    assert batch.tokens[1].tolist() == [vocab.index["fine"], 0, 0, 0]


def test_collate_pads_labels_per_dialogue():
    dataset, _ = small_dataset()
    batch = dataset.collate([dataset[0], dataset[1]])
    assert batch.labels.tolist() == [[0, 1, 1, 0, 0], [1, 0, 1, 1, 1]]


def test_collate_keeps_the_edges_of_each_dialogue_apart():
    dataset, _ = small_dataset()
    batch = dataset.collate([dataset[0], dataset[1]])
    # d1 has edges (0, 1), (1, 2); d2 has (1, 2), (2, 3), (3, 4), moved by the 3 utterances of d1
    assert batch.edge_index.t().tolist() == [[0, 1], [1, 2], [4, 5], [5, 6], [6, 7]]
    first = batch.edge_index < 3
    assert (first[0] == first[1]).all()  # no edge joins the two dialogues


def test_collate_handles_a_dialogue_without_edges():
    dialogue = Dialogue("solo", ("A", "A"), ("one", "two"), ("s", "s"))
    dataset = DialogueDataset([dialogue], Vocabulary(["one", "two"]), LabelSet(["s"]))
    batch = dataset.collate([dataset[0]])
    assert batch.edge_index.shape == (2, 0)
    assert batch.edge_index.dtype == torch.long


def test_unlabelled_dialogues_give_no_label_tensor():
    dialogue = Dialogue("u", ("A", "B"), ("one", "two"))
    dataset = DialogueDataset([dialogue], Vocabulary(["one", "two"]))
    assert dataset.collate([dataset[0]]).labels is None


def test_long_utterances_are_cut():
    dataset, _ = small_dataset(max_utterance_len=2)
    batch = dataset.collate([dataset[0]])
    assert batch.token_lengths.tolist() == [2, 1, 2]
    assert batch.tokens.shape == (3, 2)


def test_loader_covers_every_dialogue_and_shuffles_repeatably(corpus):
    dataset = corpus["datasets"]["train"]
    in_order = [i for batch in make_loader(dataset, batch_size=5) for i in batch.ids]
    assert in_order == [d.id for d in corpus["dialogues"]["train"]]

    def shuffled(seed):
        return [i for batch in make_loader(dataset, 5, shuffle=True, seed=seed) for i in batch.ids]

    assert shuffled(1) == shuffled(1)
    assert shuffled(1) != in_order
    assert sorted(shuffled(1)) == sorted(in_order)


def test_batch_moves_to_a_device():
    dataset, _ = small_dataset()
    batch = dataset.collate([dataset[0]]).to("cpu")
    assert batch.tokens.device.type == "cpu"
    assert batch.ids == ("d1",)
