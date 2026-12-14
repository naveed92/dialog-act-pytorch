"""Training loop with early stopping on a validation split and restoring of the best weights."""

from __future__ import annotations

import copy
import logging
import time

import torch

from dialog_act.metrics import evaluate

logger = logging.getLogger(__name__)


class Trainer:
    """Trains a `dialog_act.models.DialogActTagger` and evaluates it.

    Args:
        model: the tagger.
        optimizer: an optimizer over its parameters.
        device: where to train.
        grad_clip: clip the gradient norm to this value; None turns clipping off.
    """

    def __init__(self, model, optimizer, device="cpu", grad_clip=5.0):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.optimizer = optimizer
        self.grad_clip = grad_clip

    def train_epoch(self, loader):
        """One pass over ``loader``. Returns the mean loss per utterance."""
        self.model.train()
        total, n_utterances = 0.0, 0
        for batch in loader:
            batch = batch.to(self.device)
            self.optimizer.zero_grad()
            loss = self.model.loss(batch)
            loss.backward()
            if self.grad_clip is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
            n = int(batch.dialogue_lengths.sum())
            total += loss.item() * n
            n_utterances += n
        return total / n_utterances

    @torch.no_grad()
    def predict(self, loader):
        """Predictions for every dialogue of ``loader``.

        Returns ``(ids, predictions, gold, loss)``: the dialogue ids, a list of predicted label
        ids per dialogue, the gold label ids in the same shape, and the mean loss per utterance.
        ``gold`` and ``loss`` are None when the dialogues carry no labels.
        """
        self.model.eval()
        ids, predictions, gold = [], [], []
        total, n_utterances = 0.0, 0
        for batch in loader:
            batch = batch.to(self.device)
            scores = self.model(batch)
            predictions.extend(self.model.predict(batch, scores))
            ids.extend(batch.ids)
            if batch.labels is not None:
                lengths = batch.dialogue_lengths.tolist()
                gold.extend(row[:length] for row, length in zip(batch.labels.tolist(), lengths))
                total += self.model.loss(batch, scores).item() * sum(lengths)
                n_utterances += sum(lengths)
        if len(gold) != len(predictions):
            return ids, predictions, None, None
        return ids, predictions, gold, total / n_utterances

    def evaluate(self, loader, detail=False):
        """Loss, accuracy and macro F1 over all of ``loader``.

        With ``detail`` the result also holds the scores of every label and, under
        ``"dialogues"``, the number of utterances and of correct predictions per dialogue.
        """
        ids, predictions, gold, loss = self.predict(loader)
        scores = evaluate(gold, predictions, self.model.n_labels)
        per_label = scores.pop("per_label")
        result = {"loss": loss, **scores}
        if detail:
            result["per_label"] = {name: values.tolist() for name, values in per_label.items()}
            result["dialogues"] = [
                {"id": i, "n": len(g), "correct": sum(a == b for a, b in zip(g, p))}
                for i, g, p in zip(ids, gold, predictions)
            ]
        return result

    def fit(self, train_loader, val_loader, test_loader=None, epochs=30, patience=5, metric="accuracy"):
        """Train with early stopping and leave the model with its best weights.

        After every epoch the model is evaluated on the whole of ``val_loader``. Training
        stops after ``epochs`` epochs or when ``metric`` has not improved for ``patience``
        epochs. The weights of the best epoch are then restored.

        If ``test_loader`` is given it is evaluated twice after training, never during it:
        with the weights of the last epoch, which involves no model selection, and with the
        restored best weights.

        Returns a dict with ``best_epoch``, ``epochs_run``, ``history`` (one entry per epoch)
        and, for ``val`` and ``test``, the scores under ``best`` and ``last``.
        """
        best_score, best_epoch, best_state = float("-inf"), 0, None
        history = []
        for epoch in range(1, epochs + 1):
            start = time.time()
            train_loss = self.train_epoch(train_loader)
            val = self.evaluate(val_loader)
            history.append({"epoch": epoch, "train_loss": train_loss, "seconds": time.time() - start, **val})
            logger.info(
                "epoch %2d  train loss %.4f  val loss %.4f  val accuracy %.4f  val macro F1 %.4f  (%.0f s)",
                epoch,
                train_loss,
                val["loss"],
                val["accuracy"],
                val["macro_f1"],
                history[-1]["seconds"],
            )
            if val[metric] > best_score:
                best_score, best_epoch = val[metric], epoch
                best_state = copy.deepcopy(self.model.state_dict())
            elif epoch - best_epoch >= patience:
                logger.info("no improvement for %d epochs, stopping", patience)
                break

        result = {"best_epoch": best_epoch, "epochs_run": len(history), "history": history}
        last = {"val": self.evaluate(val_loader)}
        if test_loader is not None:
            last["test"] = self.evaluate(test_loader, detail=True)

        self.model.load_state_dict(best_state)
        best = {"val": self.evaluate(val_loader)}
        if test_loader is not None:
            best["test"] = self.evaluate(test_loader, detail=True)

        for split in best:
            result[split] = {"best": best[split], "last": last[split]}
        return result
