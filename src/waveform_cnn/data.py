"""Dataset and dataloader helpers.

Expected files in the data directory (NumPy arrays):
    x_train.npy (N, 1000) float   y_train.npy (N, 2) one-hot
    x_test.npy  (M, 1000) float   y_test.npy  (M, 2) one-hot

One-hot [1, 0] = ES (electron scintillation), [0, 1] = NS (nuclear scintillation).
We use the first column as the scalar label, so ES -> 1 and NS -> 0.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

CLASS_NAMES = {0: "NS", 1: "ES"}


class Waveforms1D(Dataset):
    """Waveforms as (1, length) float tensors with a (1,) float target (first one-hot column)."""

    def __init__(self, X: np.ndarray, y: np.ndarray):
        if X.ndim != 2:
            raise ValueError(f"X must be 2D (waveforms, samples); got shape {X.shape}.")
        if y.ndim != 2 or y.shape[1] != 2 or len(y) != len(X):
            raise ValueError(f"y must be one-hot with shape ({len(X)}, 2); got {y.shape}.")
        self.X = torch.from_numpy(X).float().unsqueeze(1)
        self.y = torch.from_numpy(y).float()[:, 0].unsqueeze(1)

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, index):
        return self.X[index], self.y[index]


def load_arrays(data_dir: str | Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (x_train, y_train, x_test, y_test)."""
    data_dir = Path(data_dir)
    names = ("x_train", "y_train", "x_test", "y_test")
    missing = [n for n in names if not (data_dir / f"{n}.npy").exists()]
    if missing:
        raise FileNotFoundError(f"Missing {[m + '.npy' for m in missing]} in {data_dir.resolve()}")
    return tuple(np.load(data_dir / f"{n}.npy") for n in names)


def make_loaders(data_dir: str | Path, batch_size: int = 256, num_workers: int = 0,
                 ) -> tuple[DataLoader, DataLoader, Waveforms1D, Waveforms1D]:
    """Build (train_loader, test_loader, train_set, test_set)."""
    x_tr, y_tr, x_te, y_te = load_arrays(data_dir)
    train_set, test_set = Waveforms1D(x_tr, y_tr), Waveforms1D(x_te, y_te)
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    test_loader = DataLoader(test_set, batch_size=batch_size, shuffle=False, num_workers=num_workers)
    return train_loader, test_loader, train_set, test_set
