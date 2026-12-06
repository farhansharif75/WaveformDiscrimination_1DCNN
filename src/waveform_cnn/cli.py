"""Command line interface:  wfcnn train | evaluate | compare   (or python -m waveform_cnn)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

from . import visualization as viz
from .checkpoint import load_checkpoint, save_checkpoint
from .configs import MODEL_CONFIGS, build_model
from .data import make_loaders
from .evaluation import SubsampleROC, predict, subsample_roc
from .training import Trainer
from .utils import get_device, set_seed


def _evaluate(model, test_loader, device, out: Path, rounds: int, seed: int) -> SubsampleROC:
    y_true, y_prob = predict(model, test_loader, device)
    roc = subsample_roc(y_true, y_prob, n_rounds=rounds, seed=seed)
    roc.save(out / "roc.npz")
    (out / "metrics.json").write_text(json.dumps(
        {"mean_auc": roc.mean_auc, "std_auc": roc.std_auc, "n_rounds": rounds}, indent=2))
    viz.plot_roc({out.name: roc}).savefig(out / "roc.png", dpi=150)
    viz.plot_score_distribution(y_true, y_prob).savefig(out / "score_distribution.png", dpi=150)
    print(f"Test AUC (mean ± std over {rounds} subsamples): {roc.mean_auc:.4f} ± {roc.std_auc:.4f}")
    return roc


def cmd_train(a):
    matplotlib.use("Agg")
    set_seed(a.seed)
    device = get_device(a.device)
    out = Path(a.out or f"runs/{a.model}"); out.mkdir(parents=True, exist_ok=True)
    train_loader, test_loader, _, _ = make_loaders(a.data_dir, a.batch_size, a.num_workers)
    model = build_model(a.model, dropout_prob=a.dropout)
    print(f"Model '{a.model}':\n{model.summary()}\nDevice: {device}")
    trainer = Trainer(model, lr=a.lr, device=device)
    history = trainer.fit(train_loader, epochs=a.epochs, track_params=True)
    history.save(out / "history.json")
    viz.plot_training_curves(history).savefig(out / "training_curves.png", dpi=150)
    save_checkpoint(out / "checkpoint.pth", model, trainer.optimizer, config=MODEL_CONFIGS[a.model],
                    meta={"seed": a.seed, "epochs": a.epochs, "lr": a.lr, "batch_size": a.batch_size})
    _evaluate(model, test_loader, device, out, a.rounds, a.seed)
    print(f"Saved run to {out}/")


def cmd_evaluate(a):
    matplotlib.use("Agg")
    device = get_device(a.device)
    out = Path(a.out or f"runs/{a.model}_eval"); out.mkdir(parents=True, exist_ok=True)
    _, test_loader, _, _ = make_loaders(a.data_dir, a.batch_size, a.num_workers)
    model = build_model(a.model)
    load_checkpoint(a.checkpoint, model)
    _evaluate(model, test_loader, device, out, a.rounds, a.seed)


def cmd_compare(a):
    matplotlib.use("Agg")
    curves = {Path(d).name: SubsampleROC.load(Path(d) / "roc.npz") for d in a.runs}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    viz.plot_roc(curves, xlim=(0, 0.1), ylim=(0.4, 1.0)).savefig(out, dpi=150)
    print("| Run | Mean AUC | Std AUC |\n|---|---|---|")
    for name, c in curves.items():
        print(f"| {name} | {c.mean_auc:.4f} | {c.std_auc:.4f} |")


def main(argv=None):
    p = argparse.ArgumentParser(prog="wfcnn", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp):
        sp.add_argument("--data-dir", default="data")
        sp.add_argument("--batch-size", type=int, default=256)
        sp.add_argument("--num-workers", type=int, default=0)
        sp.add_argument("--device", default="auto")
        sp.add_argument("--rounds", type=int, default=1000, help="test-set subsamples for the AUC spread")
        sp.add_argument("--seed", type=int, default=0)
        sp.add_argument("--out", default=None)

    t = sub.add_parser("train", help="train a model, then evaluate it")
    common(t)
    t.add_argument("--model", choices=sorted(MODEL_CONFIGS), default="reference")
    t.add_argument("--epochs", type=int, default=50)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--dropout", type=float, default=0.5)
    t.set_defaults(func=cmd_train)

    e = sub.add_parser("evaluate", help="evaluate a saved checkpoint (new or legacy format)")
    common(e)
    e.add_argument("--model", choices=sorted(MODEL_CONFIGS), required=True)
    e.add_argument("--checkpoint", required=True)
    e.set_defaults(func=cmd_evaluate)

    c = sub.add_parser("compare", help="overlay ROC curves from several run directories")
    c.add_argument("runs", nargs="+")
    c.add_argument("--out", default="runs/roc_comparison.png")
    c.set_defaults(func=cmd_compare)

    a = p.parse_args(argv)
    a.func(a)


if __name__ == "__main__":
    main()
