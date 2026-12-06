"""Toy waveform generator for smoke tests and CI -- NOT the real dataset.

ES-like: one fast pulse near sample 250 with a short decay.
NS-like: a train of smaller pulses over several hundred samples with decaying amplitude.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


def make_synthetic_waveforms(n: int, length: int = 1000, seed: int | None = 0):
    rng = np.random.default_rng(seed)
    X = rng.normal(0, 0.3, size=(n, length)).astype(np.float32)
    labels = rng.integers(0, 2, size=n)  # 1 = ES, 0 = NS
    t = np.arange(length)
    for i, is_es in enumerate(labels):
        if is_es:
            X[i] += rng.uniform(20, 60) * np.exp(-np.clip(t - 250, 0, None) / 8.0) * (t >= 250)
        else:
            for pos in np.sort(rng.integers(250, 800, size=rng.integers(8, 25))):
                amp = rng.uniform(1, 4) * np.exp(-(pos - 250) / 300.0)
                X[i] += amp * np.exp(-np.clip(t - pos, 0, None) / 4.0) * (t >= pos)
    Y = np.stack([labels, 1 - labels], axis=1).astype(np.float32)  # ES=[1,0], NS=[0,1]
    return X, Y


def write_synthetic_dataset(out_dir: str | Path, n_train: int = 2000, n_test: int = 1000, seed: int = 0):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    x_tr, y_tr = make_synthetic_waveforms(n_train, seed=seed)
    x_te, y_te = make_synthetic_waveforms(n_test, seed=seed + 1)
    for name, arr in (("x_train", x_tr), ("y_train", y_tr), ("x_test", x_te), ("y_test", y_te)):
        np.save(out / f"{name}.npy", arr)
    return out
