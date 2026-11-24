
"""Data augmentation (training split only!).

Owner: Afaq
"""
from __future__ import annotations

import numpy as np

from . import SR

def random_gain(x: np.ndarray, rng: np.random.Generator, db_range=(-6.0, 6.0)) -> np.ndarray:
    raise NotImplementedError


def random_shift(x: np.ndarray, rng: np.random.Generator, max_seconds: float = 0.5, sr: int = SR) -> np.ndarray:
    raise NotImplementedError


def random_time_stretch(x: np.ndarray, rng: np.random.Generator, rate_range=(0.9, 1.1)) -> np.ndarray:
    raise NotImplementedError


def random_pitch_shift(x: np.ndarray, rng: np.random.Generator, max_semitones: float = 2.0, sr: int = SR) -> np.ndarray:
    """Uses sns_audio.pitch.pitch_shift (Hamna)."""
    raise NotImplementedError


def augment(x: np.ndarray, rng: np.random.Generator, sr: int = SR) -> np.ndarray:
    """Apply a random subset of the augmentations above."""
    raise NotImplementedError
