import numpy as np
import pytest
import torch

from waveform_cnn import (Trainer, Waveforms1D, build_model, load_arrays, make_loaders, predict,
                          roc_from_predictions, subsample_roc)
from waveform_cnn.cli import main
from waveform_cnn.utils import set_seed


def test_dataset_labels_and_shapes():
    X = np.random.randn(5, 1000)
    y = np.array([[1, 0], [0, 1], [1, 0], [0, 1], [1, 0]], dtype=float)
    ds = Waveforms1D(X, y)
    f, t = ds[1]
    assert f.shape == (1, 1000) and t.shape == (1,) and t.item() == 0.0  # NS -> 0
    assert ds[0][1].item() == 1.0                                       # ES -> 1
    with pytest.raises(ValueError):
        Waveforms1D(X, y[:, :1])


def test_missing_data_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="x_train"):
        load_arrays(tmp_path)


def test_training_learns_synthetic_task(synthetic_dir):
    set_seed(0)
    train_loader, test_loader, _, _ = make_loaders(synthetic_dir, batch_size=64)
    model = build_model("model_1")
    hist = Trainer(model, lr=1e-3).fit(train_loader, epochs=8, verbose=False, track_params=True)
    assert hist.loss[-1] < hist.loss[0]
    assert len(hist.loss) == len(hist.auc) == 8
    assert set(hist.weight_means) == set(hist.grad_means) == {n for n, _ in model.named_parameters()}
    y, p = predict(model, test_loader)
    auc, *_ = roc_from_predictions(y, p)
    assert auc > 0.95


def test_predict_matches_manual_forward(synthetic_dir):
    _, test_loader, _, test_set = make_loaders(synthetic_dir, batch_size=64)
    model = build_model("reference")
    y, p = predict(model, test_loader)
    with torch.no_grad():
        expected = model.eval()(test_set.X).numpy().ravel()
    np.testing.assert_allclose(p, expected, rtol=1e-4, atol=1e-5)
    np.testing.assert_array_equal(y, test_set.y.numpy().ravel())


def test_subsample_roc_is_reproducible_and_sane():
    rng = np.random.default_rng(1)
    y = rng.integers(0, 2, 2000).astype(float)
    p = np.clip(y * 0.6 + rng.normal(0.2, 0.2, 2000), 0, 1)
    a = subsample_roc(y, p, n_rounds=50, seed=3)
    b = subsample_roc(y, p, n_rounds=50, seed=3)
    np.testing.assert_array_equal(a.aucs, b.aucs)
    full_auc, *_ = roc_from_predictions(y, p)
    assert abs(a.mean_auc - full_auc) < 0.02 and a.std_auc > 0
    assert a.mean_fpr.shape == a.mean_tpr.shape == (100,)


def test_cli_train_then_evaluate_legacy_style(synthetic_dir, tmp_path):
    run = tmp_path / "run"
    main(["train", "--model", "model_1", "--data-dir", str(synthetic_dir), "--epochs", "2",
          "--rounds", "10", "--out", str(run)])
    for f in ("checkpoint.pth", "history.json", "metrics.json", "roc.npz", "roc.png",
              "training_curves.png", "score_distribution.png"):
        assert (run / f).exists(), f
    ev = tmp_path / "ev"
    main(["evaluate", "--model", "model_1", "--checkpoint", str(run / "checkpoint.pth"),
          "--data-dir", str(synthetic_dir), "--rounds", "10", "--out", str(ev)])
    main(["compare", str(run), str(ev), "--out", str(tmp_path / "cmp.png")])
    assert (tmp_path / "cmp.png").exists()


def test_random_labels_give_chance_level_auc():
    """Sanity check from the original notebook: nothing to learn -> test AUC ~ 0.5."""
    from torch.utils.data import DataLoader
    set_seed(0)
    X = np.random.randn(400, 1000).astype("float32")
    lab = np.random.randint(0, 2, 400)
    Y = np.stack([lab, 1 - lab], 1).astype("float32")
    tr = DataLoader(Waveforms1D(X[:300], Y[:300]), batch_size=64, shuffle=True)
    te = DataLoader(Waveforms1D(X[300:], Y[300:]), batch_size=64)
    model = build_model("model_1")
    Trainer(model).fit(tr, epochs=5, verbose=False)
    auc, *_ = roc_from_predictions(*predict(model, te))
    assert 0.3 < auc < 0.7
