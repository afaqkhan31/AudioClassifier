
"""Inference API used by the demo and by the noise experiments.

Owner: Hamdan
"""
from __future__ import annotations

import numpy as np

from . import SR

def load_model(path: str = "models/best.pt"):
    raise NotImplementedError


def predict_batch(waveforms: list[np.ndarray], sr: int = SR, model=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels[N] int in {0,1,2}, probs[N, 3])."""
    raise NotImplementedError


def predict_file(path: str, model=None) -> dict:
    """Load a wav, classify (clip-wise majority/mean-prob), return {"label", "probs"}."""
    raise NotImplementedError
