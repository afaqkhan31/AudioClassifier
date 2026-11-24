
"""Digital filters (Butterworth IIR zero-phase, FIR alternative).

Owner: Afaq
"""
from __future__ import annotations

import numpy as np

from . import SR

def lowpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    raise NotImplementedError


def highpass(x: np.ndarray, sr: int, cutoff_hz: float, order: int = 4) -> np.ndarray:
    raise NotImplementedError


def bandpass(x: np.ndarray, sr: int, low_hz: float, high_hz: float, order: int = 4) -> np.ndarray:
    raise NotImplementedError


def preprocess(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Default pre-filter used by the whole pipeline (document the cut-offs you chose)."""
    raise NotImplementedError
