
"""Audio loading and clip preparation.

Owner: Afaq
"""
from __future__ import annotations

import numpy as np

from . import SR

def load_audio(path: str, sr: int = SR, mono: bool = True) -> np.ndarray:
    """Load a wav/flac file, convert to mono, resample to `sr`, peak-normalise to 1.0.

    Returns a float32 array in [-1, 1].
    """
    raise NotImplementedError


def make_clips(x: np.ndarray, sr: int = SR, clip_seconds: float = 3.0,
               min_seconds: float = 1.0) -> list[np.ndarray]:
    """Cut a long signal into non-overlapping fixed-length clips.

    The last piece is zero-padded if it is at least `min_seconds` long, else dropped.
    """
    raise NotImplementedError
