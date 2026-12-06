"""Plotting helpers. Every function returns a matplotlib Figure and never calls plt.show(),
so they work in notebooks (figure displays automatically) and in scripts (fig.savefig)."""

from __future__ import annotations

from typing import Mapping

import matplotlib.pyplot as plt
import numpy as np
import torch

from .data import CLASS_NAMES
from .evaluation import SubsampleROC


def plot_waveform_grid(X: np.ndarray, y_onehot: np.ndarray, n: int = 16, seed: int | None = None,
                       xlim: tuple[int, int] = (200, 1000)):
    """Random training waveforms in a grid, titled with their one-hot label."""
    rng = np.random.default_rng(seed)
    rows = int(np.ceil(n / 4))
    fig, axes = plt.subplots(rows, 4, figsize=(14, 2 * rows + 1))
    for ax, j in zip(axes.ravel(), rng.integers(0, len(X), n)):
        ax.plot(X[j], color="xkcd:darkblue", lw=1)
        ax.set_title(f"Label: {y_onehot[j]}")
        ax.set_xlim(*xlim)
    fig.tight_layout()
    return fig


def plot_class_summaries(X: np.ndarray, y_onehot: np.ndarray, seed: int | None = None):
    """Mean waveform, central-68% band and one example per class (cf. Fig. 3 of the reference)."""
    rng = np.random.default_rng(seed)
    labels = y_onehot[:, 0]
    figs = []
    for label in np.unique(labels):
        wf = X[labels == label]
        mean = wf.mean(axis=0)
        lo, hi = np.percentile(wf, [16, 84], axis=0)
        fig, ax = plt.subplots(figsize=(10, 6))
        ax.plot(mean, color="blue", label="Mean waveform")
        ax.fill_between(range(len(mean)), lo, hi, color="blue", alpha=0.2, label="Central 68% interval")
        ax.plot(wf[rng.integers(len(wf))], color="blue", alpha=0.35, label="Example waveform")
        ax.set(title=f"{CLASS_NAMES[int(label)]} waveforms (label {int(label)})",
               xlabel="Sample", ylabel="Amplitude")
        ax.legend(); ax.grid(True)
        figs.append(fig)
    return figs


def plot_training_curves(history):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
    for ax, (values, title) in zip(axes, ((history.loss, "Training loss"),
                                          (history.accuracy, "Training accuracy"),
                                          (history.auc, "Training AUC"))):
        ax.plot(range(1, len(values) + 1), values)
        ax.set(title=title, xlabel="Epoch")
        ax.grid(True)
    fig.tight_layout()
    return fig


def plot_param_traces(history):
    """Per-epoch mean weight and mean gradient of every parameter tensor (needs track_params=True)."""
    names = list(history.weight_means)
    if not names:
        raise ValueError("History has no parameter traces; train with track_params=True.")
    fig, axes = plt.subplots(len(names), 2, figsize=(12, 2.4 * len(names)), squeeze=False)
    for row, name in zip(axes, names):
        row[0].plot(history.weight_means[name]); row[0].set_title(name)
        row[1].plot(history.grad_means[name]); row[1].set_title(f"grad of {name}")
        for ax in row:
            ax.set(xlabel="Epoch", ylabel="Mean value")
    fig.tight_layout()
    return fig


@torch.no_grad()
def plot_feature_maps(model, waveform: np.ndarray, title: str = ""):
    """|feature map| per conv layer, each filter min-max normalised. One figure per conv layer."""
    model.eval()
    device = next(model.parameters()).device
    x = torch.from_numpy(waveform).float().view(1, 1, -1).to(device)
    _, maps = model(x, return_feature_maps=True)
    figs = []
    for i, fmap in enumerate(maps, start=1):
        a = fmap.squeeze(0).abs().cpu().numpy()
        lo, hi = a.min(axis=1, keepdims=True), a.max(axis=1, keepdims=True)
        a = (a - lo) / (hi - lo + 1e-8)
        fig, ax = plt.subplots(figsize=(12, 5))
        im = ax.imshow(a, aspect="auto", cmap="inferno", interpolation="nearest")
        ax.set(xlabel="Sample", ylabel="Filter", title=f"{title} conv layer {i}".strip())
        fig.colorbar(im, ax=ax)
        fig.tight_layout()
        figs.append(fig)
    return figs


def plot_roc(curves: Mapping[str, SubsampleROC], xlim=(0.0, 1.0), ylim=(0.0, 1.05)):
    """ROC curves with 1-sigma bands, one per entry in ``curves``."""
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, c in curves.items():
        (line,) = ax.plot(c.mean_fpr, c.mean_tpr, label=f"{name} (AUC = {c.mean_auc:.4f})")
        ax.fill_between(c.mean_fpr, c.mean_tpr - c.std_tpr, c.mean_tpr + c.std_tpr,
                        color=line.get_color(), alpha=0.15)
    ax.plot([0, 1], [0, 1], color="gray", ls="--")
    ax.set(xlim=xlim, ylim=ylim, xlabel="False positive rate", ylabel="True positive rate",
           title="ROC (mean over test-set subsamples, 1σ band)")
    ax.legend(loc="best"); ax.grid(True)
    return fig


def plot_score_distribution(y_true: np.ndarray, y_prob: np.ndarray, bins: int = 50):
    """Histogram of the model output P(ES) for each true class."""
    fig, ax = plt.subplots(figsize=(8, 5))
    for label in (0, 1):
        ax.hist(y_prob[y_true == label], bins=bins, range=(0, 1), alpha=0.6,
                label=f"true {CLASS_NAMES[label]}")
    ax.set(xlabel="Model output P(ES)", ylabel="Waveforms", yscale="log",
           title="Model output by class")
    ax.legend(); ax.grid(True)
    return fig


def save_computation_graph(model, path: str, input_length: int = 1000) -> str:
    """Render the autograd graph with torchviz (optional dependency: pip install '.[viz]'
    plus the Graphviz system package). ``path`` has no extension; returns the PNG path."""
    from torchviz import make_dot  # lazy: optional dependency

    was_training = model.training
    model.eval()
    out = model(torch.randn(1, 1, input_length, device=next(model.parameters()).device))
    model.train(was_training)
    return make_dot(out, params=dict(model.named_parameters())).render(path, format="png")
