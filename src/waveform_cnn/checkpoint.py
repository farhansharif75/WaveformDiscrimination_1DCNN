"""Checkpoint IO, including the notebook's legacy format.

New format keys:    model_state_dict, optimizer_state_dict, [config], [meta]
Legacy notebook:    model_<name>_state_dict, optimizer_<name>_state_dict
"""

from __future__ import annotations

from pathlib import Path

import torch


def save_checkpoint(path: str | Path, model, optimizer=None, config: dict | None = None,
                    meta: dict | None = None) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    payload = {"model_state_dict": model.state_dict()}
    if optimizer is not None:
        payload["optimizer_state_dict"] = optimizer.state_dict()
    if config is not None:
        payload["config"] = config
    if meta is not None:
        payload["meta"] = meta
    torch.save(payload, path)


def _find(payload: dict, prefix: str) -> str | None:
    if f"{prefix}_state_dict" in payload:
        return f"{prefix}_state_dict"
    legacy = [k for k in payload if k.startswith(f"{prefix}_") and k.endswith("_state_dict")]
    return legacy[0] if legacy else None


def load_checkpoint(path: str | Path, model, optimizer=None, map_location="cpu") -> dict:
    """Load weights (and optimiser state if given) in place; returns the raw payload."""
    payload = torch.load(path, map_location=map_location, weights_only=True)
    key = _find(payload, "model")
    if key is None:
        raise KeyError(f"No model state dict in {path}; keys: {list(payload)}")
    model.load_state_dict(payload[key])
    if optimizer is not None:
        okey = _find(payload, "optimizer")
        if okey is None:
            raise KeyError(f"No optimizer state in {path}; keys: {list(payload)}")
        optimizer.load_state_dict(payload[okey])
    return payload
