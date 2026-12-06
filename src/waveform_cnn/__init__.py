"""1D CNN pulse-shape discrimination of scintillator waveforms (ES vs NS)."""

from .checkpoint import load_checkpoint, save_checkpoint
from .configs import MODEL_CONFIGS, build_model
from .data import CLASS_NAMES, Waveforms1D, load_arrays, make_loaders
from .evaluation import predict, roc_from_predictions, subsample_roc
from .model import WaveformCNN
from .training import History, Trainer

__all__ = [
    "CLASS_NAMES", "MODEL_CONFIGS", "History", "Trainer", "WaveformCNN",
    "Waveforms1D", "build_model", "load_arrays", "load_checkpoint",
    "make_loaders", "predict", "roc_from_predictions", "save_checkpoint",
    "subsample_roc",
]
__version__ = "0.1.0"
