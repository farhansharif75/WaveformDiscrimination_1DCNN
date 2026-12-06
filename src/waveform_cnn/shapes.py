"""Output-length arithmetic for 1D conv / pool layers.

    L_out = floor((L_in + 2*padding - dilation*(kernel_size - 1) - 1) / stride) + 1
"""

from __future__ import annotations

from typing import Mapping


def conv_output_length(length: int, kernel_size: int, stride: int = 1,
                       padding: int = 0, dilation: int = 1) -> int:
    """Length of a 1D tensor after a conv/pool op (PyTorch's formula)."""
    if length <= 0 or kernel_size <= 0 or stride <= 0 or dilation <= 0:
        raise ValueError("length, kernel_size, stride and dilation must be positive integers.")
    if kernel_size > length + 2 * padding:
        raise ValueError(
            f"Kernel size {kernel_size} is too large for input length {length} "
            f"with padding {padding}."
        )
    return (length + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1


def layer_output_length(length: int, layer: Mapping) -> int:
    """Output length after a layer described by a config dict.

    ``layer`` needs ``type`` ('conv' or 'pool') and ``kernel_size``; ``stride`` and
    ``padding`` are optional. As in PyTorch, stride defaults to 1 for conv and to
    ``kernel_size`` for pooling.
    """
    kind = layer.get("type")
    if kind not in {"conv", "pool"}:
        raise ValueError(f"Invalid layer type: {kind!r}. Expected 'conv' or 'pool'.")
    kernel_size = layer.get("kernel_size")
    if kernel_size is None:
        raise ValueError("Layer configuration must include 'kernel_size'.")
    stride = layer.get("stride", 1 if kind == "conv" else kernel_size)
    return conv_output_length(length, kernel_size, stride, layer.get("padding", 0))
