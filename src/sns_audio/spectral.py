
"""Spectral descriptors: centroid, bandwidth, roll-off, flatness.

Owner: Hamna
"""
from __future__ import annotations

import numpy as np

from . import SR

def spectral_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level vector (mean/std of centroid, bandwidth, 85% roll-off, flatness). 1-D float array."""
    raise NotImplementedError


SPECTRAL_FEATURE_NAMES: list[str] = []
