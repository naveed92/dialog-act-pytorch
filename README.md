# Dialog Act Classification in Pytorch

[![CI](https://github.com/naveed92/dialog-act-pytorch/actions/workflows/ci.yml/badge.svg)](https://github.com/naveed92/dialog-act-pytorch/actions/workflows/ci.yml)
[![Docs](https://github.com/naveed92/dialog-act-pytorch/actions/workflows/docs.yml/badge.svg)](https://naveed92.github.io/dialog-act-pytorch/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A PyTorch library for **dialogue act classification** with a hierarchical BiLSTM-CRF: data
loading for the Switchboard Dialog Act Corpus, a command line that runs each experiment over
several seeds, and measured results for the model, its ablations and a large language model
that is not trained.

Dialogue act classification labels every utterance of a conversation with its function. The
label depends on the conversation as well as on the words: below, the same "Uh-huh." is an
answer in one place and a sign of listening in another.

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
utterance, a second BiLSTM reads the utterance vectors in order, and a conditional random
field (CRF) picks the best sequence of labels for the conversation.
[docs/architecture.md](docs/architecture.md) explains each step, with the tensor shapes.

```
words ──► word BiLSTM ──► pooling ──► utterance vector ──► dialogue BiLSTM ──┬──► linear ──► CRF ──► labels
                                              │                              │
                                              └────► speaker-graph GCN ──────┘   (optional)
```

Every variant is an option of one class, `DialogActTagger`:

| Option | Values | What it changes |
| --- | --- | --- |
| `pooling` | `attention`, `last` | Word states to one utterance vector: an attention-weighted average ([Yang et al., 2016](https://aclanthology.org/N16-1174/)) or the final LSTM states |
| `context` | `lstm`, `none` | The dialogue BiLSTM, or every utterance classified from its own words |
| `graph` | `False`, `True` | Adds a graph convolution ([Kipf and Welling, 2017](https://arxiv.org/abs/1609.02907)) over links from every utterance to the most recent one of the other speaker |
| `decoder` | `crf`, `softmax` | A CRF over label transitions, or an independent softmax per utterance |
| `utterance_encoder` | a module | Replaces the word BiLSTM, for example with a pre-trained transformer |

These are independent implementations, not the authors' code. The speaker-graph GCN is an
experiment of this project and not a published model.

## Results

Mean and standard deviation in percent on the Switchboard Dialog Act Corpus: five runs for
every BiLSTM row, three for every DistilRoBERTa row, default settings. The last column is the
difference in test accuracy to the BiLSTM-CRF, with a 95% interval from a paired bootstrap
over the 19 test dialogues. All numbers come from [`results/`](results) through
`scripts/summarize_results.py`.

| Model | Test accuracy | Test macro F1 | Validation accuracy | Difference to the BiLSTM-CRF |
| --- | --- | --- | --- | --- |
| BiLSTM + dialogue BiLSTM + softmax | 75.4 ± 0.9 | 39.7 ± 5.2 | 78.5 ± 0.6 | -0.3 (-0.7 to +0.1) |
| BiLSTM + dialogue BiLSTM + CRF | 75.7 ± 0.5 | 43.8 ± 2.6 | 78.5 ± 0.4 | reference |
| BiLSTM, last-state pooling + dialogue BiLSTM + CRF | 75.9 ± 0.4 | 41.5 ± 3.0 | 78.6 ± 0.6 | +0.2 (-0.2 to +0.6) |
| BiLSTM + dialogue BiLSTM + GCN + CRF | 76.0 ± 0.8 | 45.8 ± 3.8 | 78.8 ± 0.4 | +0.3 (-0.2 to +0.9) |
| BiLSTM + no context + softmax | 72.5 ± 0.3 | 32.8 ± 1.8 | 76.2 ± 0.3 | -3.2 (-4.3 to -2.0) |
| distilroberta-base + no context + softmax | 76.1 ± 0.5 | 46.1 ± 0.5 | 79.2 ± 0.3 | +0.4 (-1.0 to +1.8) |
| distilroberta-base + dialogue BiLSTM + CRF | 79.3 ± 0.7 | 53.8 ± 1.3 | 82.1 ± 0.2 | +3.6 (+2.5 to +4.7) |
| claude-opus-5.5, not trained, whole dialogue | 79.8 | 59.0 | 81.3 | +4.2 (+2.4 to +6.0) |

The last row is a reference point and not a model of this library, see
[A language model as a reference point](#a-language-model-as-a-reference-point).

- **Two kinds of spread.** The standard deviations show how much the runs of a model differ,
  the intervals how much a difference depends on the test dialogues. The macro F1 of the
  BiLSTM rows moves by 2 to 5 points between runs, so a few points between two of them are
  noise.
- **Dialogue context is the clear effect.** Without the dialogue BiLSTM, accuracy is 3.2
  points lower and macro F1 11 points lower. The models without context find almost no yes
  answer (`ny`): their F1 is below 1, against 75 with context.
- **The CRF, the pooling and the speaker-graph GCN make no clear difference.** The four
  BiLSTM rows with context are within 0.6 points of each other. Kumar et al. report a gain of
  5 points from the CRF on their version of the corpus. The GCN was 1.2 points ahead in its
  first run, which was its best.
- **Context helps a pre-trained encoder too.** DistilRoBERTa without context is level with
  the BiLSTM rows with context. With the dialogue BiLSTM and the CRF it is the best trained
  row, 3.2 points higher (interval 2.2 to 4.2).
- **The language model is level with the best trained model in accuracy**: 0.6 points above
  DistilRoBERTa with context (interval -1.1 to +2.2). In macro F1 it is 5 points ahead,
  because it finds rare labels from their description: declarative questions (`qy^d`) have
  an F1 of 59 with it, 29 with DistilRoBERTa and 8 with the BiLSTM-CRF. On conventions of
  the corpus it is behind: 76 against 82 for abandoned utterances (`%`). The comparison is
  not like for like: the model is far larger, and it may have seen this public corpus with
  its labels.
- **Validation accuracy is 2.7 to 3.7 points above test accuracy** for every trained row. It
  is 1.4 points higher for the language model too, for which nothing is selected on the
  validation split, so a good part of the gap is that the test dialogues are harder.

**Against published numbers.**
[Duran et al. (2023)](https://doi.org/10.1017/S1351324921000310) prepared the files used
here and classify every utterance on its own, with the same 41 labels and split. They report
73.06 for an LSTM and 76.22 for RoBERTa; the two rows without context here are at 72.5 and
76.1, the second with the smaller DistilRoBERTa. Kumar et al. (2018) report 79.2 for their
hierarchical BiLSTM-CRF, with 42 labels and a different preparation and split, so that number
is not directly comparable.

Macro F1 is far below accuracy because many labels are rare and hard. Scores of the 12 most
frequent labels for the BiLSTM-CRF, averaged over its five runs:

| Label | Name | Test utterances | Precision | Recall | F1 |
| --- | --- | --- | --- | --- | --- |
| `sd` | Statement-non-opinion | 1,317 | 77.7 | 85.7 | 81.4 |
| `b` | Acknowledge (Backchannel) | 764 | 83.0 | 90.4 | 86.5 |
| `sv` | Statement-opinion | 718 | 68.8 | 64.1 | 66.2 |
| `%` | Abandoned or Turn-Exit, Uninterpretable | 349 | 78.6 | 79.3 | 78.9 |
| `aa` | Agree/Accept | 207 | 63.2 | 58.6 | 60.6 |
| `qy` | Yes-No-Question | 84 | 65.8 | 80.0 | 72.1 |
| `fc` | Conventional-closing | 81 | 87.1 | 97.3 | 91.9 |
| `ba` | Appreciation | 76 | 69.0 | 82.1 | 74.9 |
| `ny` | Yes answers | 73 | 82.7 | 69.3 | 75.4 |
| `qw` | Wh-Question | 55 | 70.7 | 74.9 | 72.6 |
| `qy^d` | Declarative Yes-No-Question | 36 | 43.5 | 4.4 | 7.6 |
| `bk` | Response Acknowledgement | 28 | 63.5 | 45.0 | 52.5 |

## Quick start

```bash
git clone https://github.com/naveed92/dialog-act-pytorch.git
cd dialog-act-pytorch
pip install -e .

python -m dialog_act.download      # corpus (23 MB) and GloVe vectors (862 MB)
python -m dialog_act.train         # one run of the BiLSTM-CRF
```

Python 3.10 or newer and PyTorch are required. A GPU is not: on a 10-core laptop CPU an
epoch of the BiLSTM-CRF takes about a minute, and a run stops after 8 to 17 epochs.

To try the code without the large word-vector download:

```bash
python -m dialog_act.download --only swda
python -m dialog_act.train --embeddings random --epochs 3
```

## Running experiments

The rows of the results table are these commands, with `--seeds 0-4` added for the BiLSTM
rows and `--seeds 0-2` for the transformer rows. `--resume` keeps the finished runs of an
interrupted job.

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

The other options, with their defaults (`--help` lists all of them):

| Option | Default | Meaning |
| --- | --- | --- |
| `--utterance-hidden`, `--dialogue-hidden` | 100, 200 | Hidden sizes of the two BiLSTMs, per direction |
| `--dropout` | 0.2 | Applied to the utterance vectors and the context vectors |
| `--embeddings` | `glove` | `random` starts from random word vectors; `--freeze-embeddings` keeps them fixed |
| `--epochs`, `--patience` | 30, 5 | Upper limit of epochs, and epochs without a better validation accuracy before stopping |
| `--batch-size`, `--lr` | 16, 1e-3 | Dialogues per batch and learning rate; a transformer encoder uses `--encoder-lr`, 2e-5 |
| `--seeds` | `0` | One run per seed, such as `0`, `0-4` or `0,2,5` |
| `--device` | `auto` | CUDA when available, otherwise the CPU; `mps` works too |
| `--save` | | Save the model of the last seed for `dialog_act.predict` |

### A language model as a reference point

`dialog_act.llm` asks a hosted language model for the labels and trains nothing. Every
request holds a guide to the 41 labels, with a name, a description and an example for each,
and one whole dialogue; the answer is one label per utterance. The requests go to
[OpenRouter](https://openrouter.ai) and need a key in `OPENROUTER_API_KEY` or in a `.env`
file:

```bash
python -m dialog_act.llm --dry-run --splits val test     # requests, tokens and cost; sends nothing
python -m dialog_act.llm --splits val test --max-cost 2  --output results/llm_opus.json
```

- **It costs money and sends corpus text to a third party.** The row of the table cost 1.53
  US dollars for the 40 validation and test dialogues. Check the terms of the corpus first,
  see [Data and licences](#data-and-licences). A run stops before the request that could
  take it above `--max-cost`.
- **Interrupted runs continue.** Finished dialogues are stored in the output file and are
  not requested again.
- **Settings of the row.** `anthropic/claude-opus-5.5` with the default prompt, which was
  tried on two validation dialogues and not changed afterwards, and reasoning effort
  `minimal`, the lowest that this model accepts. Every utterance received a valid label; one
  without would count as an error.

## Labelling a conversation

Train with `--save`, then pass a file with one `speaker|utterance` line per utterance. Every
line is printed with its label, such as `B|Uh-huh.|ny`:

```bash
python -m dialog_act.train --save save/tagger.pt
python -m dialog_act.predict --checkpoint save/tagger.pt conversation.txt
```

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

A `Batch` stacks the utterances of all its dialogues, so no padded utterance is encoded, and
`model.predict(batch)` returns one list of label ids per dialogue. Any corpus with one label
per utterance fits; the tokenizer and the GloVe vectors are for English. The
[API reference](https://naveed92.github.io/dialog-act-pytorch/) documents every module.

## Data and licences

The [Switchboard Dialog Act Corpus](https://web.stanford.edu/~jurafsky/ws97/manual.august1.html)
(SwDA) annotates 1,155 telephone conversations with dialogue acts: 1,115 for training, 21
for validation and 19 for testing, with 192,390, 3,272 and 4,078 utterances. It is
downloaded from [NathanDuran/Switchboard-Corpus](https://github.com/NathanDuran/Switchboard-Corpus)
at a pinned commit, and the [GloVe](https://github.com/stanfordnlp/GloVe) 6B word vectors
from the Stanford NLP mirror on Hugging Face, both with checksum verification. No data is
stored in this repository. [data/README.md](data/README.md) has the files and statistics.

This version of the corpus has **41 labels**, because its author removed non-verbal
utterances and joined interrupted utterances to the ones they continue. Papers often report
42 or 43.

The MIT licence of this repository covers the code only:

- The SwDA dataset card on Hugging Face gives the licence of the annotations as
  CC BY-NC-SA 3.0, which does not allow commercial use.
- The repository the files are downloaded from is under GPL-3.0. No code from it is used here.
- The underlying Switchboard-1 corpus is distributed by the Linguistic Data Consortium
  ([LDC97S62](https://catalog.ldc.upenn.edu/LDC97S62)).
- The GloVe vectors are under the Public Domain Dedication and License.

Trained weights are not part of this release, since a model trained on the corpus may fall
under the corpus terms.

## Evaluation protocol

- **Splits.** The training and test dialogues are the lists commonly used for SwDA, and the
  validation split is the 21 dialogues in neither. Vocabulary and label set come from the
  training split.
- **Model selection.** The model is evaluated on the whole validation split after every
  epoch. Training stops after 30 epochs or after 5 without a better validation accuracy, and
  the weights of the best epoch are restored. The test split is evaluated only after
  training has ended, and no setting was chosen on it.
- **Metrics.** Accuracy is the share of utterances with the correct label. Macro F1 is the
  unweighted mean F1 over the labels that occur in the evaluated split, 35 on validation and
  38 on test.
- **Seeds.** A seed fixes the initial weights, dropout and batch order. It repeats a run
  exactly only on the same machine with the same number of CPU threads; the runs in
  `results/` used one thread each (`OMP_NUM_THREADS=1`).
- **Paired bootstrap.** Utterances of one dialogue are not independent, so the 19 test
  dialogues are resampled with replacement 10,000 times, the same sample for both models,
  and the accuracy difference is recomputed each time. The correct labels of a dialogue are
  averaged over the runs of a model first.
- **Settings.** The BiLSTM rows use the defaults above, with GloVe vectors that are trained
  further. A check of 8 dialogues per batch and of dropout 0.4 showed no clear difference in
  validation accuracy, so the defaults were kept. The transformer rows fine-tune `distilroberta-base` for 3 epochs with AdamW, a
  learning rate of 2e-5 for the encoder and 1e-3 for the other layers, 2 dialogues per batch
  and at most 64 subwords per utterance.
- **Language model.** No training and no selection: one prompt and one pass over each split,
  scored like the other rows.
- **Memory on Apple silicon.** With `--device mps` the transformer rows hold about 1.3 GB of
  tensors, but PyTorch keeps freed memory and the process grows to 14 GB.
  `PYTORCH_MPS_LOW_WATERMARK_RATIO=0.4` and `PYTORCH_MPS_HIGH_WATERMARK_RATIO=0.7` keep it
  near 10 GB at the same speed, about 11 minutes per epoch.

## Status

The code, the tests, the measurements and the
[architecture guide](docs/architecture.md) are in place. Still open:

- [ ] **An open language model that runs locally**, which needs no key, sends no corpus text
  to a third party and has a known size.
- [ ] **A Japanese corpus.** A public Japanese corpus with one label per utterance is the
  next target.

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
docs/                  architecture.md, a guide to the model with tensor shapes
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
preview the API reference, run `pip install -e ".[docs]"` and `pdoc dialog_act --docformat google`.

## History

This repository is a rewrite of code first written in 2020, with a fresh history. The
rewrite fixed defects that affect results, each now covered by a test:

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
