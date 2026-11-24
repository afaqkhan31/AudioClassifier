
"""Pitch (f0) detection and pitch shifting - implemented from scratch with NumPy.

Owner: Hamna
"""
from __future__ import annotations

import numpy as np

from . import SR

def pitch_acf(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0) -> tuple[float, float]:
    """Autocorrelation method. Returns (f0_hz, confidence in [0, 1]); f0 = 0.0 if unvoiced."""
    raise NotImplementedError


def pitch_amdf(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0) -> tuple[float, float]:
    raise NotImplementedError


def pitch_cepstrum(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0) -> tuple[float, float]:
    raise NotImplementedError


def pitch_yin(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0,
              threshold: float = 0.15) -> tuple[float, float]:
    raise NotImplementedError


def track_pitch(x: np.ndarray, sr: int = SR, method: str = "yin", fmin: float = 50.0, fmax: float = 1000.0,
                frame_ms: float = 40.0, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame-wise pitch track. Returns (f0[T] in Hz (0 = unvoiced), voiced[T] bool, confidence[T])."""
    raise NotImplementedError


def pitch_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level pitch descriptors (voiced ratio, mean/std/range of f0, mean |delta f0|, ...).

    Must always return finite numbers (zeros if there are no voiced frames)."""
    raise NotImplementedError


PITCH_FEATURE_NAMES: list[str] = []


def pitch_shift(x: np.ndarray, sr: int, n_semitones: float) -> np.ndarray:
    """Shift pitch by n_semitones keeping the duration (phase vocoder + resampling)."""
    raise NotImplementedError
