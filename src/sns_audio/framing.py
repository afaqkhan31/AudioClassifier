
"""Frame a signal into overlapping windows (shared by everyone).

Owner: Afaq
"""
from __future__ import annotations

import numpy as np

from . import SR

def frame_signal(x: np.ndarray, frame_len: int, hop: int, window: str | None = None) -> np.ndarray:
    """Return array of shape (n_frames, frame_len). Pads the end with zeros so no sample is lost.

    window: None | "hamming" | "hann".
    """
    raise NotImplementedError
