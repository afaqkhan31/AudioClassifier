
"""Feature assembly: concatenates every module's clip-level features.

Owner: Hamdan
"""
from __future__ import annotations

import numpy as np

from . import SR

def extract_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Concatenate time_features + spectral_features + mfcc_features + pitch_features -> 1-D vector."""
    raise NotImplementedError


def feature_names() -> list[str]:
    raise NotImplementedError


def log_mel(x: np.ndarray, sr: int = SR, n_mels: int = 64) -> np.ndarray:
    """Log-mel spectrogram (n_mels, T) used by the CNN."""
    raise NotImplementedError
