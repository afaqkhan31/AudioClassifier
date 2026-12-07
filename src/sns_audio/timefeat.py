"""ZCR, RMS and energy features. Owner: Afaq"""
from __future__ import annotations

import numpy as np

from . import FRAME_MS, HOP_MS, SR
from .framing import frame_signal


def zcr(frames):
    """Zero crossings per sample, for each frame."""
    s = np.where(frames >= 0, 1, -1)                      # sign, zero counts as +
    return np.abs(np.diff(s, axis=1)).sum(axis=1) / (2.0 * frames.shape[1])


def rms(frames):
    return np.sqrt(np.mean(frames ** 2, axis=1))


def energy(frames):
    return np.sum(frames ** 2, axis=1)


_NAMES = ["zcr", "rms", "energy"]
TIME_FEATURE_NAMES = [f"{n}_{s}" for n in _NAMES for s in ("mean", "std", "max")]
TIME_FEATURE_NAMES.append("low_energy_ratio")


def time_features(x, sr=SR):
    """1-D vector: mean/std/max of zcr, rms, energy + low-energy frame ratio."""
    x = np.asarray(x, dtype=np.float64)
    fl = int(sr * FRAME_MS / 1000)
    hop = int(sr * HOP_MS / 1000)
    f = frame_signal(x, fl, hop)
    if len(f) == 0:
        return np.zeros(len(TIME_FEATURE_NAMES))
    e = energy(f)
    out = []
    for v in (zcr(f), rms(f), e):
        out += [v.mean(), v.std(), v.max()]
    out.append(np.mean(e < 0.5 * e.mean()))
    return np.array(out)
