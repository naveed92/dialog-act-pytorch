import numpy as np
import pytest

from dialog_act.data import (
    GLOVE_DIR,
    GLOVE_FILE,
    PAD_ID,
    UNK_ID,
    Dialogue,
    LabelSet,
    Vocabulary,
    load_glove,
    parse_dialogue,
    random_embeddings,
    read_split,
    tokenize,
)


def test_parse_dialogue_reads_three_fields():
    dialogue = parse_dialogue(["A|Do you have any pets?|qy", "", "B|Uh-huh.|ny"], "4321")
    assert dialogue.id == "4321"
    assert dialogue.speakers == ("A", "B")
    assert dialogue.utterances == ("Do you have any pets?", "Uh-huh.")
    assert dialogue.labels == ("qy", "ny")
    assert len(dialogue) == 2


def test_parse_dialogue_keeps_a_separator_inside_the_utterance():
    dialogue = parse_dialogue(["A|either this | or that|sd"])
    assert dialogue.utterances == ("either this | or that",)
    assert dialogue.labels == ("sd",)


def test_parse_dialogue_without_labels():
    dialogue = parse_dialogue(["A|Hello.", "B|Hi there."], labelled=False)
    assert dialogue.labels is None
    assert dialogue.utterances == ("Hello.", "Hi there.")


@pytest.mark.parametrize("line", ["no separator at all", "A|utterance without a label", "|missing speaker|sd"])
def test_parse_dialogue_rejects_malformed_lines(line):
    with pytest.raises(ValueError, match="line 1"):
        parse_dialogue([line])


def test_dialogue_checks_its_lengths():
    with pytest.raises(ValueError):
        Dialogue("x", ("A", "B"), ("only one",))
    with pytest.raises(ValueError):
        Dialogue("x", (), ())


def test_read_split_orders_dialogues_by_file_name(data_dir):
    train = read_split(data_dir, "train")
    assert [d.id for d in train] == [str(1000 + i) for i in range(12)]
    assert all(d.labels is not None for d in train)


def test_read_split_names_the_download_command_when_data_is_missing(tmp_path):
    with pytest.raises(FileNotFoundError, match="dialog_act.download"):
        read_split(tmp_path, "train")


def test_tokenize_keeps_punctuation_and_one_letter_words():
    assert tokenize("Do I know?") == ["do", "i", "know", "?"]
    assert tokenize("Well, a dog.") == ["well", ",", "a", "dog", "."]


def test_tokenize_lowercases():
    assert tokenize("Texas IS big") == ["texas", "is", "big"]


def test_tokenize_splits_contractions_like_glove():
    assert tokenize("Don't you think it's odd?") == ["do", "n't", "you", "think", "it", "'s", "odd", "?"]
    assert tokenize("I can't, we're late and I'm sure they'd say they'll've") == [
        *["i", "ca", "n't", ",", "we", "'re", "late", "and", "i", "'m", "sure"],
        *["they", "'d", "say", "they", "'ll", "'ve"],
    ]


def test_tokenize_keeps_hyphenated_words_and_dashes():
    assert tokenize("Uh-huh -- twenty-five.") == ["uh-huh", "--", "twenty-five", "."]
    assert tokenize("the parents' car") == ["the", "parents", "'", "car"]


def test_vocabulary_maps_rare_and_unseen_words_to_unk():
    dialogues = [Dialogue("1", ("A", "B"), ("the dog saw the cat", "the dog ran"))]
    vocab = Vocabulary.build(dialogues, min_count=2)
    assert vocab.words == ["<pad>", "<unk>", "dog", "the"]
    assert vocab.encode("the cat") == [vocab.index["the"], UNK_ID]  # "cat" occurs once in training
    assert vocab.encode("a zebra") == [UNK_ID, UNK_ID]
    assert "dog" in vocab and "cat" not in vocab
    assert len(vocab) == 4


def test_vocabulary_ids_do_not_depend_on_the_order_of_the_data():
    first = Dialogue("1", ("A",), ("b a c",))
    second = Dialogue("2", ("A",), ("c d a",))
    assert Vocabulary.build([first, second], 1).words == Vocabulary.build([second, first], 1).words


def test_vocabulary_encodes_an_empty_utterance_as_one_unknown_word():
    assert Vocabulary(["a"]).encode("   ") == [UNK_ID]


def test_vocabulary_rejects_duplicates():
    with pytest.raises(ValueError):
        Vocabulary(["a", "a"])


def test_label_ids_are_sorted_and_stable():
    assert LabelSet(["sv", "b", "sd", "b"]).labels == ["b", "sd", "sv"]
    assert LabelSet(["sd", "sv", "b"]).index == LabelSet(["b", "sv", "sd"]).index


def test_label_set_has_no_padding_label(corpus):
    label_set = corpus["label_set"]
    assert label_set.labels == ["b", "fc", "q", "s"]
    assert label_set.decode(label_set.encode(["q", "b"])) == ["q", "b"]


def test_label_set_rejects_unknown_labels():
    with pytest.raises(ValueError, match="'zz'"):
        LabelSet(["a"]).encode(["zz"])


def test_load_glove_pairs_words_with_their_vectors(data_dir):
    vocab = Vocabulary.build(read_split(data_dir, "train"), min_count=1)
    path = data_dir / GLOVE_DIR / GLOVE_FILE
    matrix, found = load_glove(path, vocab)

    stored = {line.split()[0]: np.array(line.split()[1:], dtype=np.float32) for line in path.read_text().splitlines()}
    assert found == len(stored) == len(vocab) - 4
    assert matrix.shape == (len(vocab), 8)
    for word, vector in stored.items():
        np.testing.assert_allclose(matrix[vocab.index[word]], vector)
    assert not matrix[PAD_ID].any()
    assert matrix[UNK_ID].any()  # no pre-trained vector: small random values
    assert matrix[len(vocab) - 1].any()
    assert np.abs(matrix[UNK_ID]).max() <= 0.25


def test_load_glove_errors(data_dir, tmp_path):
    vocab = Vocabulary(["zebra"])
    with pytest.raises(FileNotFoundError, match="dialog_act.download"):
        load_glove(tmp_path / "missing.txt", vocab)
    with pytest.raises(ValueError):
        load_glove(data_dir / GLOVE_DIR / GLOVE_FILE, vocab)


def test_random_embeddings_are_repeatable():
    vocab = Vocabulary(["a", "b"])
    np.testing.assert_array_equal(random_embeddings(vocab, 5, seed=1), random_embeddings(vocab, 5, seed=1))
    assert not random_embeddings(vocab, 5)[PAD_ID].any()
