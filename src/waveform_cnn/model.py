"""Configurable 1D CNN for binary waveform classification."""

from __future__ import annotations

import warnings
from typing import Callable, Sequence

import torch
from torch import nn

from .shapes import layer_output_length

ActivationFactory = Callable[[], nn.Module]


def _require(cfg: dict, keys: Sequence[str], index: int) -> None:
    for key in keys:
        if key not in cfg:
            raise ValueError(f"Layer {index}: missing key '{key}' in {cfg}.")


class WaveformCNN(nn.Module):
    """1D CNN built from plain config dicts. Output is P(label == 1) (sigmoid).

    ``layers_config`` -- list of dicts, in order:
        {'type': 'conv', 'in_channels', 'out_channels', 'kernel_size', ['stride', 'padding', 'activation_fn']}
        {'type': 'pool', 'kernel_size', ['stride', 'padding']}
    ``fc_layers_config`` -- list of {'out_features': int, ['activation_fn']}; the input
        size of the first layer is inferred. A final Linear(.., 1) + Sigmoid is always appended.

    Notes
    -----
    * Layer ordering inside ``cp_layers`` / ``fc_layers`` is part of the checkpoint
      format (state-dict keys); do not reorder without migrating checkpoints.
    * ``activate_last_hidden=False`` (default) reproduces the original notebook, in which
      the *last* entry of ``fc_layers_config`` gets neither an activation nor dropout.
      Set it to True to treat every configured FC layer as a normal hidden layer.
    * Feature maps are taken directly after each Conv1d (before BatchNorm/activation).
    """

    def __init__(self, input_length: int, layers_config: list[dict], fc_layers_config: list[dict],
                 activation_fn: ActivationFactory = nn.ReLU, dropout_prob: float = 0.5,
                 batch_norm: bool = False, activate_last_hidden: bool = False):
        super().__init__()
        if not (isinstance(layers_config, list) and all(isinstance(c, dict) for c in layers_config)):
            raise ValueError("layers_config must be a list of dictionaries.")
        if not (isinstance(fc_layers_config, list) and fc_layers_config
                and all(isinstance(c, dict) for c in fc_layers_config)):
            raise ValueError("fc_layers_config must be a non-empty list of dictionaries.")
        if not callable(activation_fn):
            raise ValueError("activation_fn must be callable (e.g. nn.ReLU).")

        self.cp_layers = nn.ModuleList()  # conv / norm / activation / pool
        self.fc_layers = nn.ModuleList()  # linear / activation / dropout
        self.length_trace: list[tuple[str, int]] = [("input", input_length)]

        length, channels = input_length, None
        for i, cfg in enumerate(layers_config):
            kind = cfg.get("type")
            if kind == "conv":
                _require(cfg, ("in_channels", "out_channels", "kernel_size"), i)
                if channels is not None and cfg["in_channels"] != channels:
                    warnings.warn(
                        f"Layer {i}: in_channels={cfg['in_channels']} does not match the previous "
                        f"conv's out_channels={channels}; using {channels}.", stacklevel=2)
                in_ch = cfg["in_channels"] if channels is None else channels
                self.cp_layers.append(nn.Conv1d(in_ch, cfg["out_channels"], cfg["kernel_size"],
                                                stride=cfg.get("stride", 1),
                                                padding=cfg.get("padding", 0)))
                if batch_norm:
                    self.cp_layers.append(nn.BatchNorm1d(cfg["out_channels"]))
                act = cfg.get("activation_fn", cfg.get("act_fn", activation_fn))
                self.cp_layers.append(act())
                channels = cfg["out_channels"]
            elif kind == "pool":
                _require(cfg, ("kernel_size",), i)
                self.cp_layers.append(nn.MaxPool1d(cfg["kernel_size"],
                                                   stride=cfg.get("stride", cfg["kernel_size"]),
                                                   padding=cfg.get("padding", 0)))
            else:
                raise ValueError(f"Layer {i}: invalid type {kind!r}; expected 'conv' or 'pool'.")
            length = layer_output_length(length, cfg)
            self.length_trace.append((f"{kind}{i}", length))

        if channels is None:
            raise ValueError("At least one conv layer is required.")

        features = length * channels
        for i, cfg in enumerate(fc_layers_config):
            _require(cfg, ("out_features",), i)
            self.fc_layers.append(nn.Linear(features, cfg["out_features"]))
            features = cfg["out_features"]
            if i < len(fc_layers_config) - 1 or activate_last_hidden:
                act = cfg.get("activation_fn", cfg.get("act_fn", activation_fn))
                self.fc_layers.append(act())
                self.fc_layers.append(nn.Dropout(dropout_prob))
        self.fc_layers.append(nn.Linear(features, 1))
        self.fc_layers.append(nn.Sigmoid())

    def forward(self, x: torch.Tensor, return_feature_maps: bool = False):
        """x: (batch, 1, length). Returns (batch, 1) probabilities, plus the list of
        conv feature maps when ``return_feature_maps`` is True."""
        maps = []
        for layer in self.cp_layers:
            x = layer(x)
            if return_feature_maps and isinstance(layer, nn.Conv1d):
                maps.append(x)
        x = x.flatten(1)
        for layer in self.fc_layers:
            x = layer(x)
        return (x, maps) if return_feature_maps else x

    def summary(self) -> str:
        """Tensor length after each conv/pool layer, plus parameter count."""
        trace = "\n".join(f"  {name:<8} length={n}" for name, n in self.length_trace)
        n_params = sum(p.numel() for p in self.parameters())
        return f"{trace}\n  trainable parameters: {n_params:,}"
