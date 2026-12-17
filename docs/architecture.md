# Architecture

This guide walks through `DialogActTagger` from the words of a conversation to its labels:
what each part computes, why it is there, and the shape of every tensor on the way. The
[README](../README.md#results) has the measurements of what each part is worth, and the
[API reference](https://naveed92.github.io/dialog-act-pytorch/) has the signatures.

![The hierarchical tagger: utterance encoder, dialogue encoder and output layer](images/architecture.svg)

The model has two levels. The lower level reads one utterance at a time and turns its words
into one vector. The upper level reads those vectors in the order of the conversation. An
output layer then gives every utterance a label. All variants are options of the one class:

```python
from dialog_act.models import DialogActTagger

model = DialogActTagger(
    emb_matrix,            # word vectors, (vocabulary size, 300)
    n_labels=41,
    pooling="attention",   # or "last"
    context="lstm",        # or "none"
    graph=False,           # True adds the speaker-graph GCN
    decoder="crf",         # or "softmax"
)
```

## Shapes used in this guide

| Symbol | Meaning | In the example |
| --- | --- | --- |
| `B` | dialogues in the batch | 2 |
| `T` | utterances in the longest dialogue of the batch | 330 |
| `N` | utterances in the batch, all dialogues together | 566 |
| `L` | words in the longest utterance | 66 |

The example is the batch of the first two test dialogues, which have 236 and 330 utterances.
The numbers below were read from a forward pass over it, with the default sizes: word vectors
of 300 numbers, 100 units per direction in the word BiLSTM, 200 in the dialogue BiLSTM and 41
labels.

## The batch

A `Batch` does not pad dialogues to a rectangle of utterances. It stacks the utterances of
all its dialogues, dialogue after dialogue, so no padded utterance is ever encoded:

| Field | Shape | Content |
| --- | --- | --- |
| `tokens` | `(N, L)` = `(566, 66)` | word ids, padded with 0 |
| `token_lengths` | `(N,)` | words per utterance |
| `dialogue_lengths` | `(B,)` = `[236, 330]` | how the stack divides into dialogues |
| `edge_index` | `(2, E)` = `(2, 563)` | edges of the speaker graphs, numbered by position in the stack |
| `labels` | `(B, T)` = `(2, 330)` | label ids, padded with 0 |

The lower level works on the stack of `N` utterances. Before the upper level, the vectors are
placed into a `(B, T, ·)` tensor, where the positions beyond the end of a dialogue stay zero
and are ignored by the loss and by prediction.

## Step 1: from words to an utterance vector

`UtteranceEncoder` in [`components.py`](../src/dialog_act/models/components.py).

| Stage | Output shape | In the example |
| --- | --- | --- |
| word ids | `(N, L)` | `(566, 66)` |
| word vectors | `(N, L, 300)` | `(566, 66, 300)` |
| word BiLSTM, a state per word | `(N, L, 200)` | `(566, 66, 200)` |
| pooling | `(N, 200)` | `(566, 200)` |

**Word vectors.** Each word is looked up in a table of 300-dimensional GloVe vectors. The
table is trained further with the rest of the model unless `freeze_embeddings` is set. The
vocabulary holds the 12,549 words that occur at least twice in the training split, plus a
padding vector and one vector for every other word. Because rarer training words share that
last vector, it is trained, and unknown words at test time get a vector that means something.

**Word BiLSTM.** A bidirectional LSTM with 100 units per direction reads the words. Its
state at a word joins what the forward LSTM has read up to that word with what the backward
LSTM has read from the end back to it, 200 numbers in all. This gives every word a
representation that depends on the rest of the utterance, which word vectors alone do not.

The `BiLSTM` module computes what `nn.LSTM(bidirectional=True)` computes for a packed
sequence, with two one-directional LSTMs and no packing: the backward LSTM reads every
sequence reversed within its own length, so it starts at the last real word and never sees
padding. On a CPU this is several times faster than a packed sequence.

**Pooling** turns the states of the words into one vector for the utterance:

- `attention` scores every state `h` with `v · tanh(W h + b)`, takes the softmax of the
  scores over the real words and returns the average of the states weighted by it, as in
  the hierarchical attention network of Yang et al. (2016). The model can learn to give a
  question mark or a "yeah" more weight than the words around it.
- `last` joins the two final states of the LSTM: the forward state after the last word and
  the backward state after the first word. Each of them has read the whole utterance.
  Reading both directions at the last word would be a mistake, because the backward LSTM
  has seen a single word there.

**Chunks of similar length.** A batch holds a few long utterances among hundreds of short
ones, and encoding them together would spend most of the time on padding. The utterances
are therefore sorted by length and encoded 256 at a time, each chunk padded to its own
longest utterance. In the example the three chunks are `(256, 5)`, `(256, 19)` and
`(54, 66)` instead of one tensor of `(566, 66)`. The result is the same.

## Step 2: from utterance vectors to context

`DialogueEncoder` in [`components.py`](../src/dialog_act/models/components.py).

| Stage | Output shape | In the example |
| --- | --- | --- |
| utterance vectors, with dropout | `(N, 200)` | `(566, 200)` |
| placed per dialogue | `(B, T, 200)` | `(2, 330, 200)` |
| dialogue BiLSTM, with dropout | `(B, T, 400)` | `(2, 330, 400)` |

A second BiLSTM, with 200 units per direction, reads the utterance vectors of a dialogue in
order. After it, the representation of an utterance depends on everything said before and
after it. This is the part that can tell an "Uh-huh." that answers a question from one that
only shows the listener is following: their own vectors are identical, but their
neighbours are not.

Because this BiLSTM reads in both directions, the model labels a finished conversation. It
is not built to label utterances as they arrive.

With `context="none"` this level is left out, and the features of an utterance are its own
vector, `(B, T, 200)`.

## Step 3, optional: the speaker graph

`speaker_edges` and `GCNLayer` in [`gcn.py`](../src/dialog_act/models/gcn.py).

The dialogue BiLSTM treats a conversation as one sequence and does not know who is
speaking. With `graph=True` this information enters as a graph: every utterance receives
one edge, from the most recent utterance of the other speaker, which is the utterance it
most plausibly responds to.

![The speaker graph of a six-utterance conversation](images/speaker-graph.svg)

| Stage | Output shape | In the example |
| --- | --- | --- |
| utterance vectors, without dropout | `(N, 200)` | `(566, 200)` |
| edges | `(2, E)` | `(2, 563)` |
| graph convolution, ReLU, dropout | `(N, 200)` | `(566, 200)` |
| placed per dialogue | `(B, T, 200)` | `(2, 330, 200)` |
| joined to the output of step 2 | `(B, T, 600)` | `(2, 330, 600)` |

One graph convolution layer (Kipf and Welling, 2017) runs over the graph. Every utterance
also gets an edge to itself, and a message along an edge from `j` to `i` is weighted by
`1 / sqrt(deg(j) · deg(i))`, where `deg` counts incoming edges, the self-loop included:

```
out_i = b + Σ_j  W x_j / sqrt(deg(j) · deg(i))        j = i and the utterance i responds to
```

Since an utterance has one incoming edge at most, the layer comes down to roughly averaging
a linear projection of the utterance with the same projection of the utterance it responds
to. Its input is the utterance vectors of step 1, so it sits beside the dialogue BiLSTM and
not after it.

This part is an experiment of the project and not a published model. Over five runs it did
not improve on the model without it, see the [results](../README.md#results).

## Step 4: the output layer

`DialogActTagger` in [`tagger.py`](../src/dialog_act/models/tagger.py).

| Stage | Output shape | In the example |
| --- | --- | --- |
| features | `(B, T, 400)`, or 600 with the graph, or 200 without context | `(2, 330, 400)` |
| linear layer | `(B, T, 41)` | `(2, 330, 41)` |
| labels | `B` lists, each as long as its dialogue | lists of 236 and 330 labels |

A linear layer turns the features of every utterance into 41 scores, one per label. The two
decoders differ in how they use them.

**Softmax.** Each utterance takes the label with its highest score, independently of the
labels chosen for its neighbours. The loss is the cross-entropy of the correct label.

**CRF.** A conditional random field adds three tables of scores that are learned with the
rest of the model: how well each label follows each other label, `(41, 41)`, and how well
each label starts and ends a conversation, `(41,)` each. The score of a sequence of labels
`y` is the sum of all of these along the conversation:

```
score(y) = start[y_1] + Σ_t scores[t, y_t] + Σ_t transition[y_(t-1), y_t] + end[y_T]
```

Training raises the probability of the correct sequence among all possible ones: the loss
is `log Σ_y' exp(score(y')) − score(y)`, where the sum over all sequences is computed by
the forward algorithm. At prediction time the Viterbi algorithm finds the sequence with the
highest score. The CRF is the one of [pytorch-crf](https://github.com/kmkurn/pytorch-crf).

What the CRF can add is narrow. The dialogue BiLSTM already sees the words of the
neighbouring utterances. The CRF adds a dependence on the labels chosen for them, so that,
for instance, an answer is preferred after a question. In the measurements here it made no
clear difference.

For both decoders the loss of a batch is divided by its number of utterances.

## A pre-trained encoder in place of step 1

`TransformerUtteranceEncoder` in [`transformer.py`](../src/dialog_act/models/transformer.py).

The word-level BiLSTM can be replaced by any module that takes `(tokens, token_lengths)` and
returns one vector per utterance. With `--encoder transformer` this is DistilRoBERTa:

| Stage | Output shape | In the example |
| --- | --- | --- |
| subword ids, at most 64 per utterance | `(N, L)` | `(566, 64)` |
| DistilRoBERTa, a state per subword | `(N, L, 768)` | `(566, 64, 768)` |
| mean over the real subwords | `(N, 768)` | `(566, 768)` |
| dialogue BiLSTM | `(B, T, 400)` | `(2, 330, 400)` |
| linear layer | `(B, T, 41)` | `(2, 330, 41)` |

Each utterance is encoded on its own, so the transformer never sees a neighbouring
utterance: context still comes from the dialogue BiLSTM alone. The utterances are encoded in
chunks of similar length here too, 128 at a time, in the example `(128, 4)`, `(128, 7)`,
`(128, 12)`, `(128, 22)` and `(54, 64)`. Without context the linear layer reads the 768
numbers directly.

The encoder is fine-tuned with a learning rate of 2e-5 and the layers above it with 1e-3.
All utterances of a batch pass through the transformer in one computation graph, which is
why these models train with 2 dialogues per batch.

## Sizes

Parameters of every variant, with the default sizes and the vocabulary of the corpus:

| Model | Parameters |
| --- | --- |
| BiLSTM + no context + softmax | 4,135,541 |
| BiLSTM, last-state pooling + dialogue BiLSTM + CRF | 4,748,304 |
| BiLSTM + dialogue BiLSTM + softmax | 4,786,941 |
| BiLSTM + dialogue BiLSTM + CRF | 4,788,704 |
| BiLSTM + dialogue BiLSTM + GCN + CRF | 4,837,104 |
| distilroberta-base + no context + softmax | 82,149,929 |
| distilroberta-base + dialogue BiLSTM + CRF | 83,688,604 |

Where the 4.8 million parameters of the BiLSTM-CRF are:

| Part | Parameters |
| --- | --- |
| word vectors, 12,551 × 300 | 3,765,300 |
| word BiLSTM | 321,600 |
| attention pooling | 40,400 |
| dialogue BiLSTM | 643,200 |
| linear layer | 16,441 |
| CRF, 41 × 41 + 2 × 41 | 1,763 |

The graph convolution adds 40,200 parameters and widens the linear layer to 24,641.
DistilRoBERTa has 82,118,400 parameters, and the dialogue BiLSTM on top of its 768 numbers
has 1,552,000.

## Training

- **Dropout** of 0.2 is applied to the utterance vectors, to the output of the dialogue
  BiLSTM and to the output of the graph convolution.
- **Optimizer.** Adam with a learning rate of 1e-3 for the BiLSTM models. With a
  transformer, AdamW with 2e-5 for the encoder and 1e-3 for the other layers. The gradient
  norm is clipped to 5.
- **Early stopping.** After every epoch the model is evaluated on the whole validation
  split. Training stops after 5 epochs without a better validation accuracy, and the
  weights of the best epoch are restored.

The [evaluation protocol](../README.md#evaluation-protocol) in the README has the rest.

## References

- Harshit Kumar et al. [Dialogue Act Sequence Labeling using Hierarchical encoder with CRF](https://arxiv.org/abs/1709.04250). AAAI 2018.
- Zichao Yang et al. [Hierarchical Attention Networks for Document Classification](https://aclanthology.org/N16-1174/). NAACL 2016.
- Thomas N. Kipf and Max Welling. [Semi-Supervised Classification with Graph Convolutional Networks](https://arxiv.org/abs/1609.02907). ICLR 2017.
- Jeffrey Pennington, Richard Socher and Christopher Manning. [GloVe: Global Vectors for Word Representation](https://aclanthology.org/D14-1162/). EMNLP 2014.
