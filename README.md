# Dialog Act Classification in Pytorch

[![CI](https://github.com/naveed92/dialog-act-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/naveed92/dialog-act-pytorch/actions/workflows/ci.yml)
[![Docs](https://github.com/naveed92/dialog-act-pytorch/actions/workflows/docs.yml/badge.svg)](https://naveed92.github.io/dialog-act-pytorch/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A PyTorch library for **dialogue act classification** with a hierarchical BiLSTM-CRF, with
data loading for the Switchboard Dialog Act Corpus, a command line that runs each experiment
over several seeds, and measured results for the model, its ablations and, as a reference
point, a large language model that is not trained at all.

Dialogue act classification labels every utterance of a conversation with its function:
a statement, a question, an answer, an acknowledgement. The label depends on the
conversation as well as on the words. In the example below the same "Uh-huh." is an answer
in one place and a sign of listening in another.

```
A  Do you have any pets?                 qy   yes-no question
B  Uh-huh.                               ny   yes answer
B  We have two cats.                     sd   statement
A  Uh-huh.                               b    backchannel
B  I think cats are easier than dogs.    sv   opinion
A  Oh, definitely.                       aa   agreement
```

## Models

The model is the hierarchical BiLSTM-CRF of
[Kumar et al. (2018)](https://arxiv.org/abs/1709.04250): a BiLSTM reads the words of each
utterance, a second BiLSTM reads the resulting utterance vectors in order, and a
conditional random field (CRF) picks the best sequence of labels for the whole conversation.

```
words ──► word BiLSTM ──► pooling ──► utterance vector ──► dialogue BiLSTM ──┬──► linear ──► CRF ──► labels
                                              │                              │
                                              └────► speaker-graph GCN ──────┘   (optional)
```

Every variant is an option of one class, `DialogActTagger`:

| Option | Values | What it changes |
| --- | --- | --- |
| `pooling` | `attention`, `last` | How the word states of an utterance become one vector: an attention-weighted average ([Yang et al., 2016](https://aclanthology.org/N16-1174/)), or the final states of the two LSTM directions |
| `context` | `lstm`, `none` | The dialogue BiLSTM, or none, so that every utterance is classified from its own words |
| `graph` | `False`, `True` | Adds a graph convolution ([Kipf and Welling, 2017](https://arxiv.org/abs/1609.02907)) over the speaker graph, in which every utterance is linked to the most recent utterance of the other speaker |
| `decoder` | `crf`, `softmax` | A CRF that scores label transitions and decodes with Viterbi, or an independent softmax per utterance |
| `utterance_encoder` | a module | Replaces the word-level BiLSTM, for example with a pre-trained transformer (`--encoder transformer`) |

These are independent implementations, not the authors' code. The speaker-graph GCN is an
experiment of this project and not a published model. It is a much simpler relative of graph
models of conversation such as [DialogueGCN](https://aclanthology.org/D19-1015/).

## Results

Every BiLSTM row is five runs, with seeds 0 to 4, and every DistilRoBERTa row three, with seeds
0 to 2, all with the default settings. The table gives the mean and the standard deviation
over the runs. All numbers are percentages on the Switchboard Dialog Act Corpus and come from
the files in [`results/`](results), through `scripts/summarize_results.py`.

| Model | Test accuracy | Test macro F1 | Test accuracy, last epoch | Validation accuracy | Best epoch | Runs |
| --- | --- | --- | --- | --- | --- | --- |
| BiLSTM + dialogue BiLSTM + softmax | 75.4 ± 0.9 | 39.7 ± 5.2 | 75.3 ± 0.5 | 78.5 ± 0.6 | 7.0 | 5 |
| BiLSTM + dialogue BiLSTM + CRF | 75.7 ± 0.5 | 43.8 ± 2.6 | 75.3 ± 0.3 | 78.5 ± 0.4 | 8.2 | 5 |
| BiLSTM, last-state pooling + dialogue BiLSTM + CRF | 75.9 ± 0.4 | 41.5 ± 3.0 | 75.6 ± 0.7 | 78.6 ± 0.6 | 8.6 | 5 |
| BiLSTM + dialogue BiLSTM + GCN + CRF | 76.0 ± 0.8 | 45.8 ± 3.8 | 75.4 ± 1.2 | 78.8 ± 0.4 | 8.6 | 5 |
| BiLSTM + no context + softmax | 72.5 ± 0.3 | 32.8 ± 1.8 | 72.2 ± 0.3 | 76.2 ± 0.3 | 7.2 | 5 |
| distilroberta-base + no context + softmax | 76.1 ± 0.5 | 46.1 ± 0.5 | 76.1 ± 0.5 | 79.2 ± 0.3 | 2.7 | 3 |
| distilroberta-base + dialogue BiLSTM + CRF | 79.3 ± 0.7 | 53.8 ± 1.3 | 78.7 ± 1.7 | 82.1 ± 0.2 | 2.3 | 3 |
| claude-opus-5.5, not trained, whole dialogue | 79.8 | 59.0 | – | 81.3 | – | 1 |

The last row is a reference point and not a model of this library: Claude Opus 5.5 labels
every dialogue from a description of the 41 labels, without any training, see
[A language model as a reference point](#a-language-model-as-a-reference-point). It is one
pass without epochs, hence the dashes and the missing standard deviation.

Difference in test accuracy to the BiLSTM-CRF in the second row, with an interval from a
paired bootstrap over the 19 test dialogues. The correct labels of a dialogue are averaged
over the runs of a model first:

| Model | Accuracy difference | 95% interval | Resamples in which it is ahead |
| --- | --- | --- | --- |
| BiLSTM + dialogue BiLSTM + softmax | -0.3 | -0.7 to +0.1 | 11% |
| BiLSTM, last-state pooling + dialogue BiLSTM + CRF | +0.2 | -0.2 to +0.6 | 87% |
| BiLSTM + dialogue BiLSTM + GCN + CRF | +0.3 | -0.2 to +0.9 | 87% |
| BiLSTM + no context + softmax | -3.2 | -4.3 to -2.0 | 0% |
| distilroberta-base + no context + softmax | +0.4 | -1.0 to +1.8 | 73% |
| distilroberta-base + dialogue BiLSTM + CRF | +3.6 | +2.5 to +4.7 | 100% |
| claude-opus-5.5, not trained, whole dialogue | +4.2 | +2.4 to +6.0 | 100% |

How to read these:

- **Two kinds of spread.** The standard deviations show how much the runs of a model differ.
  The bootstrap intervals show how much a difference depends on which dialogues are in the
  test split. Between runs, accuracy moves by 0.3 to 0.9 points and the macro F1 of the BiLSTM
  rows by 2 to 5 points, so a few points of macro F1 between two BiLSTM rows are noise.
- **Dialogue context is the clear effect.** Without the dialogue BiLSTM, accuracy is 3.2
  points lower (interval 2.0 to 4.3) and macro F1 11 points lower. The models without context
  find almost no yes answer: their F1 on `ny` is below 1, against 75 with context.
- **The CRF does not improve accuracy here**: 75.7 with it and 75.4 with a softmax layer, a
  difference of 0.3 with an interval from -0.1 to +0.7. Kumar et al. report a gain of 5
  points from the CRF on their version of the corpus, 74.1 to 79.2. These runs do not show
  such a gain. The softmax runs differ more from each other, most of all in macro F1.
- **Attention and last-state pooling** give the same accuracy, 75.7 and 75.9.
- **The speaker-graph GCN does not hold up.** In its first run it was 1.2 points ahead of the
  BiLSTM-CRF, with an interval from 0.2 to 2.3. That was its best run. Over five runs it is
  at 76.0 against 75.7, a difference of 0.3 with an interval from -0.2 to +0.9, and its
  macro F1 of 45.8 ± 3.8 against 43.8 ± 2.6 is inside the spread of the runs.
- **DistilRoBERTa without context reaches the level of the BiLSTM models with context**,
  76.1.
- **Context helps a pre-trained encoder too.** With the dialogue BiLSTM and the CRF on top,
  DistilRoBERTa reaches 79.3, the best trained row of the table: 3.2 points above
  DistilRoBERTa without context (interval 2.2 to 4.2) and almost 8 points above it in macro
  F1.
- **A language model without training is level with the best trained model.** Claude Opus
  5.5 reaches 79.8, which is 0.6 points above the mean of DistilRoBERTa with context, with an
  interval from -1.1 to +2.2: no clear difference in accuracy, and one of the three
  DistilRoBERTa runs is above it at 80.1. In macro F1 it is 5 points ahead, 59.0 against
  53.8, because it finds rare labels from their description alone. Declarative yes-no
  questions (`qy^d`) have an F1 of 59 with it, 29 with DistilRoBERTa and context and 8 with
  the BiLSTM-CRF; reformulations (`bf`) 39, 3 and 2. On labels that follow conventions of
  the corpus it is behind the trained DistilRoBERTa: 76 against 82 for abandoned utterances
  (`%`) and 49 against 61 for response acknowledgements (`bk`). The comparison is not like
  for like: the model is far larger, its size is not published, and the corpus has been
  public for decades, so the model may have seen these dialogues with their labels.
- **Validation accuracy is 2.7 to 3.7 points above test accuracy** for every trained model.
  Duran et al. (2023) also find validation above test on these files, by about 2 points for
  RoBERTa. The language model, for which nothing is selected on the validation split, is 1.4
  points higher there too, so a good part of the gap is that the test dialogues are harder.
- **Macro F1 is far below accuracy** because many labels are rare and hard. The table below
  shows it: declarative questions (`qy^d`), which have the words of a statement, are almost
  never found.

**Against published numbers.**
[Duran et al. (2023)](https://doi.org/10.1017/S1351324921000310) prepared the files used
here and work with the same 41 labels and the same split. Their models classify every
utterance on its own. They report a mean test accuracy over 10 runs of 73.06 for an LSTM and
76.22 for RoBERTa; the two rows without context here are at 72.5 and 76.1, the second with the smaller DistilRoBERTa. Kumar et al. (2018) report 79.2 for their hierarchical BiLSTM-CRF, with 42
labels, a different preparation of the corpus and a validation split taken from the training
dialogues, so their number and the ones here are not directly comparable.

Scores of the 12 most frequent labels for the BiLSTM-CRF, averaged over its five runs:

| Label | Name | Test utterances | Share | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- | --- |
| `sd` | Statement-non-opinion | 1,317 | 32.3% | 77.7 | 85.7 | 81.4 |
| `b` | Acknowledge (Backchannel) | 764 | 18.7% | 83.0 | 90.4 | 86.5 |
| `sv` | Statement-opinion | 718 | 17.6% | 68.8 | 64.1 | 66.2 |
| `%` | Abandoned or Turn-Exit, Uninterpretable | 349 | 8.6% | 78.6 | 79.3 | 78.9 |
| `aa` | Agree/Accept | 207 | 5.1% | 63.2 | 58.6 | 60.6 |
| `qy` | Yes-No-Question | 84 | 2.1% | 65.8 | 80.0 | 72.1 |
| `fc` | Conventional-closing | 81 | 2.0% | 87.1 | 97.3 | 91.9 |
| `ba` | Appreciation | 76 | 1.9% | 69.0 | 82.1 | 74.9 |
| `ny` | Yes answers | 73 | 1.8% | 82.7 | 69.3 | 75.4 |
| `qw` | Wh-Question | 55 | 1.3% | 70.7 | 74.9 | 72.6 |
| `qy^d` | Declarative Yes-No-Question | 36 | 0.9% | 43.5 | 4.4 | 7.6 |
| `bk` | Response Acknowledgement | 28 | 0.7% | 63.5 | 45.0 | 52.5 |

## Quick start

```bash
git clone https://github.com/naveed92/dialog-act-pytorch.git
cd dialog-act-pytorch
pip install -e .

python -m dialog_act.download      # corpus (23 MB) and GloVe vectors (862 MB)
python -m dialog_act.train         # one run of the BiLSTM-CRF
```

Python 3.10 or newer and PyTorch are required. A GPU is not: on a 10-core laptop
CPU an epoch of the BiLSTM-CRF takes about a minute, and a run stops after 8 to 17 epochs.

To try the code without the large word-vector download, fetch only the corpus and start
from random word vectors:

```bash
python -m dialog_act.download --only swda
python -m dialog_act.train --embeddings random --epochs 3
```

## Running experiments

The rows of the results table are these commands, with `--seeds 0-4` added for the BiLSTM rows
and `--seeds 0-2` for the transformer rows. With `--resume` as well, a job that was
interrupted keeps its finished runs:

```bash
python -m dialog_act.train --decoder softmax                  --output results/bilstm_softmax.json
python -m dialog_act.train                                    --output results/bilstm_crf.json
python -m dialog_act.train --pooling last                     --output results/bilstm_crf_last.json
python -m dialog_act.train --graph                            --output results/bilstm_crf_gcn.json
python -m dialog_act.train --context none --decoder softmax   --output results/utterance_softmax.json

pip install -e ".[transformer]"
python -m dialog_act.train --encoder transformer --context none --decoder softmax \
    --batch-size 2 --epochs 3 --device mps                    --output results/distilroberta_softmax.json
python -m dialog_act.train --encoder transformer \
    --batch-size 2 --epochs 3 --device mps                    --output results/distilroberta_bilstm_crf.json

python scripts/summarize_results.py results/*.json --reference results/bilstm_crf.json --labels 12
```

After `pip install`, `dialog-act-train`, `dialog-act-download` and `dialog-act-predict` are
available as commands too.

### A language model as a reference point

`dialog_act.llm` asks a hosted language model for the labels. It trains nothing. Every
request holds a guide to the 41 labels, with the name and the example of the coders' manual
and a short description for each, and one whole dialogue as numbered lines; the answer is one
label per utterance. The requests go to [OpenRouter](https://openrouter.ai) and need a key in the
environment variable `OPENROUTER_API_KEY` or in a `.env` file:

```bash
python -m dialog_act.llm --dry-run --splits val test     # requests, tokens and cost; sends nothing
python -m dialog_act.llm --splits val test --max-cost 2  --output results/llm_opus.json
```

- **It costs money and sends corpus text to a third party.** The row above cost 1.53 US
  dollars for the 40 dialogues of the validation and test splits: 207,000 input and 35,000
  output tokens with `anthropic/claude-opus-5.5`. Check the terms of the corpus before
  sending it anywhere, see [Data and licences](#data-and-licences). A run stops before the
  request that could take it above `--max-cost`.
- **Interrupted runs continue.** The labels of every finished dialogue are stored in the
  output file, with the prompt, and a later run with the same model and prompt asks for the
  missing dialogues only.
- **Settings of the row.** The default prompt of `dialog_act/llm.py`, written before any
  request and not changed afterwards; it was tried on two validation dialogues first.
  Reasoning effort `minimal`, the lowest that this model accepts; the answers report no
  reasoning tokens. Every utterance of the two splits received a valid label. An utterance
  without one would count as an error.
- `--model` takes any model id of OpenRouter, `--limit N` labels the first N dialogues of a
  split, and `--reasoning-effort` goes from `none` to `high`.

| Option | Default | Meaning |
| --- | --- | --- |
| `--pooling` | `attention` | `attention` or `last` |
| `--context` | `lstm` | `lstm` for the dialogue BiLSTM, `none` to classify every utterance on its own |
| `--graph` | off | Add the speaker-graph GCN |
| `--decoder` | `crf` | `crf` or `softmax` |
| `--encoder` | `lstm` | `lstm` for word vectors and a BiLSTM, `transformer` for a pre-trained model (needs `pip install -e ".[transformer]"`) |
| `--transformer-name` | `distilroberta-base` | Model of `--encoder transformer` |
| `--utterance-hidden`, `--dialogue-hidden` | 100, 200 | Hidden sizes of the two BiLSTMs, per direction |
| `--dropout` | 0.2 | Applied to the utterance vectors and the context vectors |
| `--embeddings` | `glove` | `glove`, or `random` to start from random word vectors |
| `--freeze-embeddings` | off | Keep the word vectors fixed |
| `--min-count` | 2 | Training words rarer than this share the unknown-word vector |
| `--max-utterance-len` | none | Tokens kept per utterance; 64 subwords for a transformer |
| `--epochs`, `--patience` | 30, 5 | Upper limit of epochs, and epochs without a better validation accuracy before stopping |
| `--batch-size`, `--lr` | 16, 1e-3 | Dialogues per batch and learning rate of Adam |
| `--encoder-lr` | 2e-5 | Learning rate of a transformer encoder; the other layers use `--lr` |
| `--seeds` | `0` | One run per seed, such as `0`, `0-4` or `0,2,5` |
| `--device` | `auto` | `auto` uses CUDA when available, otherwise the CPU; `mps` works too |
| `--output` | | Write all scores to a JSON file |
| `--resume` | off | Keep the runs that the `--output` file already holds and train the other seeds only; the settings must be the same |
| `--save` | | Save the model of the last seed for `dialog_act.predict` |

## Labelling a conversation

Train with `--save`, then pass a file with one `speaker|utterance` line per utterance:

```bash
python -m dialog_act.train --save save/tagger.pt
python -m dialog_act.predict --checkpoint save/tagger.pt conversation.txt
```

For the conversation at the top of this page, a model trained with the first command prints

```
A|Do you have any pets?|qy
B|Uh-huh.|ny
B|We have two cats.|sd
A|Uh-huh.|b
B|I think cats are easier than dogs.|sv
A|Oh, definitely.|aa
```

Trained weights are not part of this repository; see [Data and licences](#data-and-licences).

## Using the library

```python
import torch

from dialog_act.data import LabelSet, Vocabulary, load_glove, read_split
from dialog_act.dataloader import DialogueDataset, make_loader
from dialog_act.models import DialogActTagger
from dialog_act.predict import Predictor
from dialog_act.trainer import Trainer

train, val, test = (read_split("data", split) for split in ("train", "val", "test"))
vocab, labels = Vocabulary.build(train), LabelSet.build(train)  # from the training split only
emb_matrix, _ = load_glove("data/glove/glove.6B.300d.txt", vocab)
train_loader, val_loader, test_loader = (
    make_loader(DialogueDataset(split, vocab, labels), batch_size=16, shuffle=split is train)
    for split in (train, val, test)
)

model = DialogActTagger(emb_matrix, len(labels), pooling="attention", context="lstm", graph=False, decoder="crf")
trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=1e-3))
result = trainer.fit(train_loader, val_loader, test_loader, epochs=30, patience=5)
print(result["best_epoch"], result["test"]["best"]["accuracy"])

config = {"encoder": "lstm", "pooling": "attention", "context": "lstm", "graph": False, "decoder": "crf"}
predictor = Predictor(model, vocab, labels, config)
predictor.predict([("A", "Do you have any pets?"), ("B", "Uh-huh."), ("B", "We have two cats.")])
```

- A `Dialogue` holds the speakers, texts and labels of one conversation. Any corpus with one
  label per utterance fits; the tokenizer and GloVe vectors are for English.
- A `Batch` stacks the utterances of all its dialogues, so no padded utterance is encoded.
  `model(batch)` returns label scores, `model.loss(batch)` the training loss and
  `model.predict(batch)` one list of label ids per dialogue, whatever their lengths.
- `Trainer.fit` evaluates the whole validation split after every epoch, stops early and
  restores the best weights before it returns.

The [API reference](https://naveed92.github.io/dialog-act-pytorch/) documents every module and
is rebuilt from the docstrings on each push to `main`.

## Data and licences

The [Switchboard Dialog Act Corpus](https://web.stanford.edu/~jurafsky/ws97/manual.august1.html)
(SwDA) annotates 1,155 telephone conversations with dialogue acts. It is downloaded from
[NathanDuran/Switchboard-Corpus](https://github.com/NathanDuran/Switchboard-Corpus) at a pinned
commit, and the [GloVe](https://github.com/stanfordnlp/GloVe) 6B word vectors from the
Stanford NLP mirror on Hugging Face, both with checksum verification. No data is stored in
this repository. [data/README.md](data/README.md) describes the files and their statistics.

|  | train | val | test |
| --- | --- | --- | --- |
| Dialogues | 1,115 | 21 | 19 |
| Utterances | 192,390 | 3,272 | 4,078 |
| Labels that occur | 41 | 35 | 38 |
| Share of the most frequent label | 37.7% | 38.8% | 32.3% |

This version of the corpus has **41 labels**, because its author removed non-verbal
utterances and joined interrupted utterances to the ones they continue. Papers often report
42 or 43.

The MIT licence of this repository covers the code only:

- The SwDA dataset card on Hugging Face gives the licence of the annotations as
  CC BY-NC-SA 3.0, which does not allow commercial use.
- The repository the files are downloaded from is under GPL-3.0. No code from it is used here.
- The underlying Switchboard-1 corpus is distributed by the Linguistic Data Consortium
  ([LDC97S62](https://catalog.ldc.upenn.edu/LDC97S62)).
- The GloVe vectors are made available under the Public Domain Dedication and License.

Trained weights are not part of this release, since a model trained on the corpus may fall
under the corpus terms.

## Evaluation protocol

- **Splits.** The training and test dialogues are the lists commonly used for SwDA, and the
  validation split is the 21 dialogues in neither. Vocabulary and label set come from the
  training split.
- **Model selection.** After every epoch the model is evaluated on the whole validation
  split. Training stops after 30 epochs or after 5 epochs without a better validation
  accuracy, and the weights of the best epoch are restored. The test split is evaluated only
  after training has ended. The results also give the test scores of the last epoch, which
  involve no selection at all.
- **Accuracy** is the share of utterances with the correct label, the usual SwDA metric.
- **Macro F1** is the unweighted mean F1 over the labels that occur in the evaluated split:
  35 labels on validation and 38 on test. The three labels absent from the test split have no
  recall there and are left out instead of counted as zero.
- **Seeds.** A seed fixes the initial weights, dropout and batch order. With several seeds
  the tables show the mean and standard deviation over the runs. A seed repeats a run
  exactly only on the same machine with the same number of CPU threads, because the order of
  floating-point sums changes with the thread count. The runs in `results/` used one thread
  each (`OMP_NUM_THREADS=1`).
- **Paired bootstrap.** The test split has 19 dialogues, and utterances of one dialogue are
  not independent. To see how much a difference between two models depends on which dialogues
  are in the test split, the dialogues are resampled with replacement 10,000 times, the same
  sample for both models, and the accuracy difference is recomputed each time.
- **Language model.** The row of the language model involves no training and no selection:
  one prompt, one pass over the validation split and one over the test split. Its accuracy
  and macro F1 are computed as for the other rows, and it enters the paired bootstrap with
  its correct labels per test dialogue.
- **Settings.** All BiLSTM rows share one setting: hidden sizes of 100 and 200, dropout 0.2,
  Adam with a learning rate of 1e-3, 16 dialogues per batch, GloVe vectors that are trained
  further. A check of 8 dialogues per batch and of dropout 0.4 with the BiLSTM-CRF showed no
  clear difference in validation accuracy, so the starting values were kept. The transformer rows fine-tune `distilroberta-base` for 3
  epochs with AdamW, a learning rate of 2e-5 for the encoder and 1e-3 for the other layers,
  2 dialogues per batch and at most 64 subwords per utterance. No setting was chosen on the
  test split.
- **Memory on Apple silicon.** With `--device mps` the transformer rows hold about 1.3 GB of
  tensors, but PyTorch keeps freed memory of every batch shape and the process grows to 14 GB
  within minutes. `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` and
  `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7` keep it near 10 GB on a 24 GB machine at the same
  speed, about 11 minutes per epoch.

## Status

The code, the tests and the measurements are in place. Done and still to do:

- [x] **Remaining seeds.** Five runs for every BiLSTM row and three for every transformer
  row, with means and standard deviations in the table.
- [x] **DistilRoBERTa with the dialogue BiLSTM and CRF.** The first run is in the table. The
  14 GB of an earlier attempt were cached memory and not the batch size, see
  [Evaluation protocol](#evaluation-protocol).
- [x] **An LLM baseline.** Claude Opus 5.5 labels whole dialogues from the descriptions of
  the 41 labels, see [A language model as a reference point](#a-language-model-as-a-reference-point).
  The size of the model is not published. Still open: an open model that runs locally, which
  needs no key, sends no corpus text to a third party and has a known size.
- [ ] **Documentation of the architectures.** A guide that explains each part of the model
  and why it is there: the word BiLSTM and the two kinds of pooling, the dialogue BiLSTM, the
  CRF and what its transitions add over a softmax layer, the speaker graph and its
  convolution, and the transformer encoder, with diagrams and the tensor shapes at each step.
- [ ] **A Japanese corpus.** The project began on Japanese data, and a public Japanese
  corpus with one label per utterance is the next target.

## Project layout

```
src/dialog_act/
├── data.py            corpus parser, tokenizer, vocabulary, label set, word vectors
├── download.py        fetches corpus and word vectors (python -m dialog_act.download)
├── dataloader.py      DialogueDataset, Batch, make_loader
├── models/
│   ├── components.py  utterance encoder, attention pooling, dialogue encoder
│   ├── gcn.py         speaker graph and graph convolution layer
│   ├── tagger.py      DialogActTagger
│   └── transformer.py pre-trained transformer as utterance encoder (optional)
├── metrics.py         accuracy, macro F1, per-label scores
├── trainer.py         training loop, early stopping, best-weight restore
├── train.py           experiments (python -m dialog_act.train)
├── llm.py             a language model that is not trained, as a reference (python -m dialog_act.llm)
└── predict.py         Predictor, checkpoints (python -m dialog_act.predict)
data/                  downloads land here; nothing is stored in the repository
results/               JSON output of the runs reported above
scripts/               summarize_results.py
tests/                 unit tests and small end-to-end training tests
```

## Development

```bash
pip install -e ".[dev]"
pytest          # runs in a few seconds on a synthetic corpus, no download needed
ruff check . && ruff format --check .
```

The tests of the transformer encoder are skipped unless `transformers` is installed. To
preview the API reference locally, run `pip install -e ".[docs]"` and then
`pdoc dialog_act --docformat google`.

## History

The project began in 2020 as dialogue act classification on private Japanese data. This
repository is a rewrite with a fresh history: the models were reimplemented as one class with
options, and all experiments were rerun on a public corpus. The original data, labels and
notebooks are not part of it.

The rewrite fixed defects that affect results, so numbers from the earlier code are not
comparable with the ones above. Each is now covered by a test:

- Early stopping looked at the validation loss of the last batch only, and the best weights
  were never restored.
- Last-state pooling read both LSTM directions at the last word, where the backward LSTM has
  seen a single word.
- The tokenizer dropped punctuation, question marks included, and one-letter words such as
  "I". It kept capital letters, for which the lowercase GloVe vectors have no entry.
- The unknown-word vector was never trained, because every training word was in the
  vocabulary.
- Padding was a label the model could predict, and label ids changed from run to run.
- Prediction failed on batches of dialogues with different lengths.

A sister repository, [ecpe-pytorch](https://github.com/naveed92/ecpe-pytorch), applies the
same kind of hierarchical encoder to emotion-cause pair extraction.

## Citation

If you use this code, please cite the papers behind the model and the corpus.

```bibtex
@inproceedings{kumar-etal-2018-dialogue,
    title = "Dialogue Act Sequence Labeling using Hierarchical encoder with {CRF}",
    author = "Kumar, Harshit and Agarwal, Arvind and Dasgupta, Riddhiman and Joshi, Sachindra and Kumar, Arun",
    booktitle = "Proceedings of the Thirty-Second AAAI Conference on Artificial Intelligence",
    year = "2018",
    note = "arXiv:1709.04250"
}

@article{stolcke-etal-2000-dialogue,
    title = "Dialogue Act Modeling for Automatic Tagging and Recognition of Conversational Speech",
    author = "Stolcke, Andreas and Ries, Klaus and Coccaro, Noah and Shriberg, Elizabeth and Bates, Rebecca and Jurafsky, Daniel and Taylor, Paul and Martin, Rachel and Van Ess-Dykema, Carol and Meteer, Marie",
    journal = "Computational Linguistics",
    volume = "26",
    number = "3",
    year = "2000",
    pages = "339--374",
    url = "https://aclanthology.org/J00-3003/"
}

@techreport{jurafsky-etal-1997-switchboard,
    title = "Switchboard {SWBD-DAMSL} Shallow-Discourse-Function Annotation Coders Manual, Draft 13",
    author = "Jurafsky, Dan and Shriberg, Liz and Biasca, Debra",
    institution = "University of Colorado, Boulder, Institute of Cognitive Science",
    number = "97-02",
    year = "1997"
}

@inproceedings{pennington-etal-2014-glove,
    title = "{G}lo{V}e: Global Vectors for Word Representation",
    author = "Pennington, Jeffrey and Socher, Richard and Manning, Christopher",
    booktitle = "Proceedings of the 2014 Conference on Empirical Methods in Natural Language Processing",
    year = "2014",
    pages = "1532--1543",
    url = "https://aclanthology.org/D14-1162/"
}
```

## License

The code is released under the [MIT License](LICENSE). The corpus and the word vectors are
not covered by it; see [Data and licences](#data-and-licences).
