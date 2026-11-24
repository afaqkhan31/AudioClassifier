
"""MFCC implemented from scratch (verify against librosa).

Owner: Hamna
"""
from __future__ import annotations

import numpy as np

from . import SR

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR, n_fft: int = 512, n_mels: int = 40, fmin: float = 0.0,
                   fmax: float | None = None) -> np.ndarray:
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1)."""
    raise NotImplementedError


def mfcc(x: np.ndarray, sr: int = SR, n_mfcc: int = 13, n_mels: int = 40, frame_ms: float = 25.0,
         hop_ms: float = 10.0, n_fft: int = 512, preemph: float = 0.97) -> np.ndarray:
    """Return MFCC matrix of shape (n_mfcc, n_frames)."""
    raise NotImplementedError


def mfcc_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level vector: mean and std of MFCC 1..13 (+ delta). 1-D float array."""
    raise NotImplementedError


MFCC_FEATURE_NAMES: list[str] = []
