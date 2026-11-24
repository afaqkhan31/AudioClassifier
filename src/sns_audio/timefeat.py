
"""Time-domain features: zero-crossing rate, RMS, short-time energy.

Owner: Afaq
"""
from __future__ import annotations

import numpy as np

from . import SR

def zcr(frames: np.ndarray) -> np.ndarray:
    """Zero-crossing rate per frame (crossings / frame_len). frames: (n_frames, frame_len)."""
    raise NotImplementedError


def rms(frames: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def energy(frames: np.ndarray) -> np.ndarray:
    raise NotImplementedError


def time_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level vector: mean/std/max of ZCR, RMS, energy + low-energy-frame ratio. 1-D float array."""
    raise NotImplementedError


TIME_FEATURE_NAMES: list[str] = []   # keep in the same order as time_features()
