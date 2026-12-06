# Refactor notes
The refactoring of the old repo and the notes presented here were generated with the help of Claude.

## Where things went

| Original notebook | Now |
|---|---|
| `L_out`, `layer_L_out` | `shapes.py` (`conv_output_length`, `layer_output_length`) |
| `Waveforms1D`, data loading | `data.py` |
| `WF1D_CNN` (model) | `model.py` → `WaveformCNN` |
| `WF1D_CNN` (`set_loss_fn`, `set_optimizer`, `train_step`, `train_epoch`) | `training.py` → `Trainer` |
| `WF1D_CNN.evaluate_auc`, `randomized_subset`, `interpolate_roc` | `evaluation.py` |
| plotting code inside `forward` and in cells | `visualization.py` |
| Model 1/2/3 cells, `exe()` | `configs.py`, `wfcnn train` |
| `torch.save(...)` cells | `checkpoint.py` |

## Behaviour that is identical (verified by `tests/test_model.py`)

The original classes are copied verbatim into `tests/legacy_reference.py`. For all four architectures the new model has
the same state-dict keys and shapes, and gives the same outputs once the weights are copied across, so existing `.pth`
checkpoints load unchanged.

## Behaviour that changed on purpose

1. **Metrics come from the training forward pass.** The notebook ran a *second* forward pass after each optimiser step to
   compute accuracy/AUC, so those were measured with post-update weights and a fresh dropout mask. Training accuracy/AUC
   will read marginally lower than the original curves. Loss is now sample-weighted rather than a mean of batch means.
2. **Weight/gradient traces are per epoch.** The notebook plotted per-*batch* values from the last epoch under an "Epoch"
   axis label. `History.weight_means` / `grad_means` now hold one value per epoch (averaged over batches).
3. **Test uncertainty is ~1000× cheaper.** Predictions are computed once, then subsampled. Same statistic, different random
   draws, so the third decimal can differ from the original. Use `--seed` for reproducibility.
4. **`'act_fn'` in configs is honoured** (it used to be silently ignored; only `'activation_fn'` was read).
5. **`device` actually works.** The old code moved batches to the device but never the model.
6. Seeding added; `matplotlib`/`seaborn`/`torchviz` are no longer required to train (seaborn dropped; torchviz optional).

## Things I noticed but deliberately did not change

* **The reference model has no activation or dropout after its 64-unit layer.** With one entry in `fc_layers_config`, the
  last configured layer is skipped for activation/dropout, so the head is Linear → Linear → Sigmoid. The notebook text says
  dropout 0.5 is used; for this model it never is. Default kept so published numbers stay reproducible;
  `build_model("reference", activate_last_hidden=True)` gives a conventional head. Worth re-running and comparing.
* `model_3` has **three** FC layers (64 → 32 → 16); the notebook describes it as "one extra FC layer with 32 neurons".
* All architecture choices were compared on the **test set** (there is no validation split), so the test AUCs are mildly
  optimistic for the winner.
* The assignment brief asks for a plot of the model output per class; the original notebook had none.
  `plot_score_distribution` adds it.

## Moving the existing repo files

```bash
git mv Farhan_Sharif_01876355_Assessment4.ipynb notebooks/original_notebook.ipynb   # or delete once happy
mkdir -p assets checkpoints
git mv Network_sketch.jpg assets/network_sketch.jpg
git mv network_schematic.png assets/network_schematic.png
git rm network_schematic                      # extensionless Graphviz source, regenerable
git mv model_base_checkpoint.pth checkpoints/model_base_checkpoint.pth
git mv model_1_checkpoint.pth model_2_checkpoint.pth model_3_checkpoint.pth checkpoints/
```
