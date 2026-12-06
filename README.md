# Waveform discrimination with a 1D CNN

Classifies digitised scintillator waveforms as **ES** (electron scintillation, fast PVT pulses, label 1) or
**NS** (nuclear scintillation from neutrons in ZnS(Ag), long trains of decaying pulses, label 0), re-implementing and
extending the model of [Griffiths et al. (2020)](https://iopscience.iop.org/article/10.1088/2632-2153/abb781)
(preprint: [arXiv:1807.06853](https://arxiv.org/abs/1807.06853)).

Original results (50 epochs, batch 256, Adam lr 1e-3; mean ± std over 1000 random 10% test subsets):

| Model | Description | Test AUC |
|---|---|---|
| `reference` | architecture from the paper | 0.9953 ± 0.0027 |
| `model_2` | one extra conv+pool block, kernel 5 | 0.9968 ± 0.0021 |

`model_1` and `model_3` are defined in `src/waveform_cnn/configs.py`; their numbers are in the analysis notebook.

## Install

```bash
python -m venv .venv && source .venv/bin/activate
pip install -e ".[dev,notebook]"      # add ",viz" for computation-graph rendering (needs Graphviz)
pytest                                # ~7 s, uses synthetic data
```

## Data

Place four NumPy files in `data/` (not tracked by git):

| File | Shape | Content |
|---|---|---|
| `x_train.npy`, `x_test.npy` | (N, 1000) | waveforms, pulse starting near sample 250 |
| `y_train.npy`, `y_test.npy` | (N, 2) | one-hot labels: `[1, 0]` = ES, `[0, 1]` = NS |

To try the pipeline without the real data: `python -c "from waveform_cnn.synthetic import write_synthetic_dataset as w; w('data')"`
(toy waveforms for smoke-testing only; results are meaningless).

## Usage

```bash
wfcnn train --model model_2 --data-dir data --epochs 50 --seed 0      # writes runs/model_2/
wfcnn evaluate --model reference --checkpoint checkpoints/model_base_checkpoint.pth
wfcnn compare runs/reference runs/model_1 runs/model_2 runs/model_3
```

Each run directory contains `checkpoint.pth`, `history.json`, `metrics.json`, `roc.npz`, and the ROC / training-curve /
score-distribution plots. `evaluate` also reads the **legacy** checkpoints from the original notebook.

From Python:

```python
from waveform_cnn import build_model, make_loaders, Trainer, predict, subsample_roc

train_loader, test_loader, *_ = make_loaders("data", batch_size=256)
model = build_model("model_2")
Trainer(model, lr=1e-3).fit(train_loader, epochs=50)
roc = subsample_roc(*predict(model, test_loader), n_rounds=1000, seed=0)
print(roc.mean_auc, roc.std_auc)
```

Custom architectures are plain dicts (`layers_config`, `fc_layers_config`); see `WaveformCNN` for the schema.
`model.summary()` prints the tensor length after every layer.

## Layout

```
src/waveform_cnn/
  shapes.py          conv/pool output-length arithmetic
  model.py           WaveformCNN: config-driven 1D CNN (model only, no training logic)
  configs.py         named architectures: reference, model_1, model_2, model_3
  data.py            Waveforms1D dataset, loaders
  training.py        Trainer, History
  evaluation.py      predict, ROC/AUC, subsampling uncertainty
  visualization.py   all plots (return Figures, never call plt.show)
  checkpoint.py      save/load, incl. legacy notebook format
  cli.py             `wfcnn` command
notebooks/analysis.ipynb   narrative analysis that drives the package
tests/                     unit tests + regression test against the original implementation
assets/                    network sketch / schematic
checkpoints/               trained weights
```

## Reference

Griffiths, J., Kleinegesse, S., Saunders, D., Taylor, R., & Vacheret, A. (2020). Pulse shape discrimination and exploration
of scintillation signals using convolutional neural networks. *Machine Learning: Science and Technology*, 1(4), 045006.
https://doi.org/10.1088/2632-2153/abb781

## Note
The original repo contained work that I had submitted for an assignment. In the latest commits, I have refactored the old repo using Claude to ensure it follows the best practices for production quality code.
