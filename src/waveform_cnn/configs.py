"""Named architectures explored in the project."""

from __future__ import annotations

from copy import deepcopy

from .model import WaveformCNN

INPUT_LENGTH = 1000

MODEL_CONFIGS: dict[str, dict] = {
    # Architecture of Griffiths et al. (2020), as best we could reconstruct it.
    "reference": {
        "layers_config": [
            {"type": "conv", "in_channels": 1, "out_channels": 7, "kernel_size": 10, "padding": 4},
            {"type": "pool", "kernel_size": 2},
            {"type": "conv", "in_channels": 7, "out_channels": 14, "kernel_size": 10, "padding": 4},
            {"type": "pool", "kernel_size": 2},
        ],
        "fc_layers_config": [{"out_features": 64}],
    },
    # One conv+pool block fewer; kernel 5 / padding 2 keeps length through each conv.
    "model_1": {
        "layers_config": [
            {"type": "conv", "in_channels": 1, "out_channels": 7, "kernel_size": 5, "padding": 2},
            {"type": "pool", "kernel_size": 2},
        ],
        "fc_layers_config": [{"out_features": 64}],
    },
    # One conv+pool block extra, smaller kernels.
    "model_2": {
        "layers_config": [
            {"type": "conv", "in_channels": 1, "out_channels": 7, "kernel_size": 5, "padding": 2},
            {"type": "pool", "kernel_size": 2},
            {"type": "conv", "in_channels": 7, "out_channels": 14, "kernel_size": 5, "padding": 2},
            {"type": "pool", "kernel_size": 2},
            {"type": "conv", "in_channels": 14, "out_channels": 28, "kernel_size": 5, "padding": 2},
            {"type": "pool", "kernel_size": 2},
        ],
        "fc_layers_config": [{"out_features": 64}],
    },
    # Deeper FC head: 64 -> 32 -> 16 (three configured FC layers, not one extra).
    "model_3": {
        "layers_config": [
            {"type": "conv", "in_channels": 1, "out_channels": 7, "kernel_size": 5, "padding": 2},
            {"type": "pool", "kernel_size": 2},
            {"type": "conv", "in_channels": 7, "out_channels": 14, "kernel_size": 5, "padding": 2},
            {"type": "pool", "kernel_size": 2},
        ],
        "fc_layers_config": [{"out_features": 64}, {"out_features": 32}, {"out_features": 16}],
    },
}


def build_model(name_or_config: str | dict, input_length: int = INPUT_LENGTH, **kwargs) -> WaveformCNN:
    """Build a model from a name in ``MODEL_CONFIGS`` or from a config dict.
    Extra kwargs (dropout_prob, batch_norm, ...) go to ``WaveformCNN``."""
    if isinstance(name_or_config, str):
        if name_or_config not in MODEL_CONFIGS:
            raise KeyError(f"Unknown model {name_or_config!r}; choose from {sorted(MODEL_CONFIGS)}.")
        cfg = MODEL_CONFIGS[name_or_config]
    else:
        cfg = name_or_config
    cfg = deepcopy(cfg)
    return WaveformCNN(input_length, cfg["layers_config"], cfg["fc_layers_config"], **kwargs)
