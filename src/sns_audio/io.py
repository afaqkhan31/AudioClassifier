"""Load audio and cut clips. Owner: Afaq"""
from __future__ import annotations

import math

import numpy as np
from scipy.signal import resample_poly

from . import SR


def load_audio(path, sr=SR, mono=True):
    """Read wav/flac, make mono, resample to sr, peak-normalise to 1."""
    import soundfile as sf

    x, sr0 = sf.read(path, dtype="float32", always_2d=True)
    if mono:
        x = x.mean(axis=1)
    if sr0 != sr:
        g = math.gcd(int(sr0), int(sr))
        x = resample_poly(x, int(sr) // g, int(sr0) // g, axis=0)
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 0:
        x = x / peak
    return np.asarray(x, dtype=np.float32)


def make_clips(x, sr=SR, clip_seconds=3.0, min_seconds=1.0):
    """Cut into fixed clips. Last piece is padded if >= min_seconds, else dropped."""
    x = np.asarray(x, dtype=np.float32)
    n = int(round(sr * clip_seconds))
    m = int(round(sr * min_seconds))
    if n <= 0:
        raise ValueError("clip_seconds must be > 0")

    k = len(x) // n
    clips = [x[i * n:(i + 1) * n].copy() for i in range(k)]
    rest = x[k * n:]
    if len(rest) >= max(m, 1):
        last = np.zeros(n, dtype=np.float32)
        last[:len(rest)] = rest
        clips.append(last)
    return clips
