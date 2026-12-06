"""Training loop and per-epoch bookkeeping."""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch import nn
from torch.utils.data import DataLoader


@dataclass
class History:
    """Per-epoch training metrics. ``weight_means`` / ``grad_means`` map a parameter name
    to its per-epoch value (mean over elements, averaged over batches); only filled when
    ``track_params=True``."""
    loss: list[float] = field(default_factory=list)
    accuracy: list[float] = field(default_factory=list)
    auc: list[float] = field(default_factory=list)
    seconds: list[float] = field(default_factory=list)
    weight_means: dict[str, list[float]] = field(default_factory=dict)
    grad_means: dict[str, list[float]] = field(default_factory=dict)

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: str | Path) -> "History":
        return cls(**json.loads(Path(path).read_text()))


class Trainer:
    """Owns the model, loss and optimiser, and runs training epochs.

    Metrics are computed from the same forward pass used for the gradient step, i.e. with
    the pre-update weights (and dropout active, if any).
    """

    def __init__(self, model: nn.Module, lr: float = 1e-3, optimizer_cls=torch.optim.Adam,
                 loss_fn: nn.Module | None = None, device: str | torch.device = "cpu",
                 **optimizer_kwargs):
        self.device = torch.device(device)
        self.model = model.to(self.device)
        self.loss_fn = loss_fn or nn.BCELoss()  # model already ends in a sigmoid
        self.optimizer = optimizer_cls(self.model.parameters(), lr=lr, **optimizer_kwargs)

    def train_epoch(self, loader: DataLoader, track_params: bool = False) -> dict:
        self.model.train()
        total_loss, n_seen = 0.0, 0
        probs, targets = [], []
        sums_w: dict[str, float] = {}
        sums_g: dict[str, float] = {}
        n_batches = 0

        for x, y in loader:
            x, y = x.to(self.device), y.to(self.device)
            self.optimizer.zero_grad(set_to_none=True)
            pred = self.model(x)
            loss = self.loss_fn(pred, y)
            loss.backward()
            self.optimizer.step()

            total_loss += loss.item() * len(x)
            n_seen += len(x)
            probs.append(pred.detach().cpu())
            targets.append(y.cpu())
            if track_params:
                n_batches += 1
                for name, p in self.model.named_parameters():
                    sums_w[name] = sums_w.get(name, 0.0) + p.detach().mean().item()
                    sums_g[name] = sums_g.get(name, 0.0) + p.grad.mean().item()

        probs = torch.cat(probs).numpy().ravel()
        targets = torch.cat(targets).numpy().ravel()
        stats = {
            "loss": total_loss / n_seen,
            "accuracy": float(((probs >= 0.5) == targets).mean()),
            "auc": float(roc_auc_score(targets, probs)) if len(np.unique(targets)) > 1 else float("nan"),
        }
        if track_params:
            stats["weight_means"] = {k: v / n_batches for k, v in sums_w.items()}
            stats["grad_means"] = {k: v / n_batches for k, v in sums_g.items()}
        return stats

    def fit(self, loader: DataLoader, epochs: int = 50, log_every: int = 5,
            track_params: bool = False, verbose: bool = True) -> History:
        history = History()
        start = time.time()
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            s = self.train_epoch(loader, track_params=track_params)
            history.loss.append(s["loss"])
            history.accuracy.append(s["accuracy"])
            history.auc.append(s["auc"])
            history.seconds.append(time.time() - t0)
            for key, store in (("weight_means", history.weight_means), ("grad_means", history.grad_means)):
                for name, value in s.get(key, {}).items():
                    store.setdefault(name, []).append(value)
            if verbose and (epoch % log_every == 0 or epoch == epochs or epoch == 1):
                print(f"Epoch {epoch:>3}/{epochs}  loss {s['loss']:.4f}  "
                      f"acc {s['accuracy']:.4f}  AUC {s['auc']:.4f}")
        if verbose:
            print(f"Training time: {time.time() - start:.1f} s")
        return history
