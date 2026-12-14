# Data

Nothing in this directory is stored in the repository. The corpus and the word vectors are
downloaded with

```bash
python -m dialog_act.download              # or: dialog-act-download --only swda
```

which leaves the directory looking like this:

```
data/
├── swda/
│   ├── train/   1,115 dialogues, one .txt file each   (downloaded, 11 MB in all)
│   ├── val/     21 dialogues
│   └── test/    19 dialogues
└── glove/
    └── glove.6B.300d.txt   word vectors   (downloaded as an 862 MB archive, 1 GB unpacked)
```

The corpus is taken from a pinned commit and both downloads are checked against SHA-256
digests, see [`src/dialog_act/download.py`](../src/dialog_act/download.py). The corpus digests
are taken over the content of each split, because GitHub does not promise that the bytes of a
generated archive stay the same.

## Switchboard Dialog Act Corpus

The Switchboard Dialog Act Corpus (SwDA) annotates telephone conversations between strangers
from the Switchboard-1 corpus with dialogue acts from the SWBD-DAMSL tag set
([Jurafsky et al., 1997][manual]; [Stolcke et al., 2000][stolcke]). This project reads the
version prepared by Nathan Duran, [NathanDuran/Switchboard-Corpus][duran], at commit
`2aec5da98f15808d578c83328b871907b9d31f05`.

Each dialogue is a text file with one utterance per line, `speaker|utterance|label`:

```
A|Okay, uh,|fo_o_fw_"_by_bc
A|could you tell me what you think contributes most to, uh, air pollution?|qw
B|Well, it's hard to say.|^h
```

|                                  | train     | val    | test   |
| -------------------------------- | --------- | ------ | ------ |
| Dialogues                        | 1,115     | 21     | 19     |
| Utterances                       | 192,390   | 3,272  | 4,078  |
| Labels that occur                | 41        | 35     | 38     |
| Share of the most frequent label | 37.7%     | 38.8%  | 32.3%  |
| Utterances per dialogue, average | 172.5     | 155.8  | 214.6  |
| Utterances per dialogue, range   | 34 to 457 | 82 to 299 | 91 to 330 |
| Tokens per utterance, average    | 9.4       | 9.8    | 9.2    |
| Tokens per utterance, at most    | 131       | 74     | 94     |
| Tokens outside the vocabulary    | 0.4%      | 1.1%   | 0.8%   |

Token counts use the tokenizer of this project, `dialog_act.data.tokenize`. The vocabulary
holds the 12,549 words that occur at least twice in the training split, out of 19,313; GloVe
has a vector for 12,459 of them. The most frequent label in every split is `sd`, a statement
that is not an opinion.

Three things to know when comparing with other work:

- **41 labels, not 42 or 43.** The source repository removes non-verbal utterances (tag `x`,
  such as laughter) and joins interrupted utterances (tag `+`) to the utterance they continue.
  It also removes the disfluency markup. Papers that keep `x` or `+` report 42 or 43 labels.
- **The split.** Training and test dialogues are the lists of the 1997 workshop that first
  used the corpus, 1,115 and 19 dialogues. The validation split is the 21 dialogues that are in
  neither list. Papers that follow Lee and Dernoncourt (2016) take their validation dialogues
  out of the 1,115 instead and train on fewer.
- **The test split is small**: 19 dialogues. Three labels do not occur in it (`^g`,
  `oo_co_cc`, `t3`).

## Word vectors

[GloVe][glove] 6B, 300 dimensions: 400,000 lowercase words, trained on Wikipedia 2014 and Gigaword 5
([Pennington et al., 2014][glove-paper]). The archive is fetched from the Stanford NLP
mirror on Hugging Face, [stanfordnlp/glove][glove-hf], and only the 300-dimensional file is
kept.

## Licences

The MIT licence of this repository covers the code only.

- The dataset card of SwDA on Hugging Face, [cgpotts/swda][swda-hf], gives the licence of the
  annotations as CC BY-NC-SA 3.0, which does not allow commercial use.
- The repository the files are downloaded from is under GPL-3.0. No code from it is used here.
- The underlying recordings and transcripts, Switchboard-1, are distributed by the Linguistic
  Data Consortium as [LDC97S62][ldc].
- The GloVe vectors are made available under the Public Domain Dedication and License, as the
  README of [stanfordnlp/GloVe][glove-repo] states.

Check these terms before using the data, and anything trained on it, outside research.

[manual]: https://web.stanford.edu/~jurafsky/ws97/manual.august1.html
[stolcke]: https://aclanthology.org/J00-3003/
[duran]: https://github.com/NathanDuran/Switchboard-Corpus
[glove]: https://nlp.stanford.edu/projects/glove/
[glove-repo]: https://github.com/stanfordnlp/GloVe
[glove-paper]: https://aclanthology.org/D14-1162/
[glove-hf]: https://huggingface.co/stanfordnlp/glove
[swda-hf]: https://huggingface.co/datasets/cgpotts/swda
[ldc]: https://catalog.ldc.upenn.edu/LDC97S62
