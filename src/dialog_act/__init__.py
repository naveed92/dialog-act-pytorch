"""Dialogue act classification with a hierarchical BiLSTM-CRF in PyTorch.

A dialogue act tagger labels every utterance of a conversation with its function: a
statement, a question, an acknowledgement and so on. `dialog_act.models.DialogActTagger`
is the model, with its variants as options. `dialog_act.data` reads the corpus,
`dialog_act.dataloader` turns dialogues into batches and `dialog_act.trainer.Trainer`
trains and evaluates:

```python
import torch

from dialog_act.data import LabelSet, Vocabulary, load_glove, read_split
from dialog_act.dataloader import DialogueDataset, make_loader
from dialog_act.models import DialogActTagger
from dialog_act.trainer import Trainer

train, val, test = (read_split("data", split) for split in ("train", "val", "test"))
vocab, labels = Vocabulary.build(train), LabelSet.build(train)
emb_matrix, _ = load_glove("data/glove/glove.6B.300d.txt", vocab)
train_loader, val_loader, test_loader = (
    make_loader(DialogueDataset(split, vocab, labels), batch_size=16, shuffle=split is train)
    for split in (train, val, test)
)

model = DialogActTagger(emb_matrix, len(labels), pooling="attention", decoder="crf")
trainer = Trainer(model, torch.optim.Adam(model.parameters(), lr=1e-3))
result = trainer.fit(train_loader, val_loader, test_loader, epochs=30, patience=5)
```

The corpus and word vectors are fetched with `python -m dialog_act.download`, whole
experiments are run with `python -m dialog_act.train`, and `dialog_act.predict` labels new
conversations with a saved model. Installation, results and the evaluation protocol are
described in the [README](https://github.com/naveed92/dialog-act-pytorch#readme).
"""

__version__ = "0.1.0"
