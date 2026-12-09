"""Spectral descriptors: centroid, bandwidth, roll-off, flatness.

Owner: Hamna
"""
from __future__ import annotations

import numpy as np

from . import SR
from .framing import frame_signal

_STATS = ["centroid", "bandwidth", "rolloff", "flatness"]
SPECTRAL_FEATURE_NAMES: list[str] = [f"spectral_{n}_{s}" for n in _STATS for s in ("mean", "std")]

ROLLOFF_FRACTION = 0.85       # roll-off = frequency below which 85 % of the energy lies
SILENCE_RMS = 1e-3            # frames quieter than this are skipped (their spectrum is just round-off)


def spectral_frames(x: np.ndarray, sr: int = SR, frame_ms: float = 25.0, hop_ms: float = 10.0,
                    n_fft: int = 512) -> np.ndarray:
    """Per-frame [centroid, bandwidth, rolloff, flatness], shape (n_frames, 4); centroid etc. in Hz."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    frames = frame_signal(x, int(sr * frame_ms / 1000), int(sr * hop_ms / 1000))
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    frames = frames[rms > SILENCE_RMS]                       # drop (near) silent frames
    if len(frames) == 0:
        return np.zeros((0, 4))

    # magnitude and power spectrum of each Hamming-windowed frame
    mag = np.abs(np.fft.rfft(frames * np.hamming(frames.shape[1]), n_fft, axis=1))
    power = mag ** 2
    f = np.linspace(0.0, sr / 2, mag.shape[1])

    # centroid: the "centre of mass" of the power spectrum; bandwidth: its spread around the centroid
    # (power, not magnitude: the window's weak side lobes then barely move the centroid)
    total = power.sum(axis=1)
    centroid = (power * f).sum(axis=1) / total
    bandwidth = np.sqrt((power * (f - centroid[:, None]) ** 2).sum(axis=1) / total)

    # roll-off: first frequency where the cumulative energy reaches 85 %
    cum = np.cumsum(power, axis=1)
    idx = (cum < ROLLOFF_FRACTION * cum[:, -1:]).sum(axis=1)
    rolloff = f[np.minimum(idx, len(f) - 1)]

    # flatness: geometric mean / arithmetic mean of the power (1 = noise-like, 0 = one sharp peak)
    p = power + 1e-12
    flatness = np.exp(np.log(p).mean(axis=1)) / p.mean(axis=1)

    return np.stack([centroid, bandwidth, rolloff, flatness], axis=1)


def spectral_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level vector (mean/std of centroid, bandwidth, 85% roll-off, flatness). 1-D float array."""
    out = np.zeros(len(SPECTRAL_FEATURE_NAMES))
    s = spectral_frames(x, sr)
    if len(s) == 0:
        return out
    out[0::2] = s.mean(axis=0)
    out[1::2] = s.std(axis=0)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
