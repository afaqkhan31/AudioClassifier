"""Split a signal into frames. Owner: Afaq"""
from __future__ import annotations

import math

import numpy as np


def frame_signal(x, frame_len, hop, window=None):
    """Return (n_frames, frame_len). End is zero-padded. window: None/'hamming'/'hann'."""
    x = np.asarray(x)
    if x.ndim != 1:
        raise ValueError("x must be 1-D")
    if frame_len <= 0 or hop <= 0:
        raise ValueError("frame_len and hop must be > 0")
    n = len(x)
    if n == 0:
        return np.zeros((0, frame_len), dtype=x.dtype)

    nf = 1 if n <= frame_len else 1 + math.ceil((n - frame_len) / hop)
    pad = np.zeros((nf - 1) * hop + frame_len, dtype=x.dtype)
    pad[:n] = x

    idx = np.arange(frame_len)[None, :] + hop * np.arange(nf)[:, None]
    f = pad[idx]

    if window is None:
        return f
    if window == "hamming":
        w = np.hamming(frame_len)
    elif window in ("hann", "hanning"):
        w = np.hanning(frame_len)
    else:
        raise ValueError("window must be None, 'hamming' or 'hann'")
    return (f * w).astype(x.dtype, copy=False)
