"""Prediction, ROC/AUC, and repeated-subsample uncertainty estimates."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, roc_curve
from torch import nn
from torch.utils.data import DataLoader


@torch.no_grad()
def predict(model: nn.Module, loader: DataLoader, device: str | torch.device = "cpu"
            ) -> tuple[np.ndarray, np.ndarray]:
    """Return (y_true, p_class1) as flat arrays. Puts the model in eval mode."""
    device = torch.device(device)
    model.to(device).eval()
    y_true, y_prob = [], []
    for x, y in loader:
        y_prob.append(model(x.to(device)).cpu())
        y_true.append(y)
    return torch.cat(y_true).numpy().ravel(), torch.cat(y_prob).numpy().ravel()


def roc_from_predictions(y_true: np.ndarray, y_prob: np.ndarray):
    """Return (auc, fpr, tpr, thresholds)."""
    fpr, tpr, thr = roc_curve(y_true, y_prob)
    return roc_auc_score(y_true, y_prob), fpr, tpr, thr


def interpolate_roc(fpr_list, tpr_list, num_points: int = 100):
    """Resample ROC curves onto a common FPR grid. Returns (grid, array[n_curves, num_points])."""
    grid = np.linspace(0, 1, num_points)
    return grid, np.array([np.interp(grid, f, t) for f, t in zip(fpr_list, tpr_list)])


@dataclass
class SubsampleROC:
    mean_fpr: np.ndarray
    mean_tpr: np.ndarray
    std_tpr: np.ndarray
    aucs: np.ndarray

    @property
    def mean_auc(self) -> float:
        return float(self.aucs.mean())

    @property
    def std_auc(self) -> float:
        return float(self.aucs.std())

    def save(self, path) -> None:
        np.savez(path, mean_fpr=self.mean_fpr, mean_tpr=self.mean_tpr,
                 std_tpr=self.std_tpr, aucs=self.aucs)

    @classmethod
    def load(cls, path) -> "SubsampleROC":
        d = np.load(path)
        return cls(d["mean_fpr"], d["mean_tpr"], d["std_tpr"], d["aucs"])


def subsample_roc(y_true: np.ndarray, y_prob: np.ndarray, n_rounds: int = 1000,
                  fraction: float = 0.1, num_points: int = 100, seed: int | None = None
                  ) -> SubsampleROC:
    """Mean ROC curve and AUC spread over repeated random subsets of the test set.

    Predictions are computed once; each round draws ``fraction`` of the test set without
    replacement and computes AUC/ROC on it. (Equivalent to re-running the network on each
    subset, but ~n_rounds times cheaper.) The spread reflects test-set sampling
    variability, not training variability.
    """
    rng = np.random.default_rng(seed)
    n = max(2, int(len(y_true) * fraction))
    fprs, tprs, aucs = [], [], []
    while len(aucs) < n_rounds:
        idx = rng.choice(len(y_true), size=n, replace=False)
        if len(np.unique(y_true[idx])) < 2:  # AUC undefined; redraw
            continue
        auc, fpr, tpr, _ = roc_from_predictions(y_true[idx], y_prob[idx])
        fprs.append(fpr); tprs.append(tpr); aucs.append(auc)
    grid, interp = interpolate_roc(fprs, tprs, num_points)
    return SubsampleROC(grid, interp.mean(axis=0), interp.std(axis=0), np.array(aucs))
