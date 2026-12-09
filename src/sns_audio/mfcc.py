
"""MFCC implemented from scratch (verify against librosa).

Owner: Hamna
"""
from __future__ import annotations

import numpy as np

from . import SR
from .framing import frame_signal

def hz_to_mel(f):
    return 2595.0 * np.log10(1.0 + np.asarray(f) / 700.0)


def mel_to_hz(m):
    return 700.0 * (10.0 ** (np.asarray(m) / 2595.0) - 1.0)


def mel_filterbank(sr: int = SR, n_fft: int = 512, n_mels: int = 40, fmin: float = 0.0,
                   fmax: float | None = None) -> np.ndarray:
    """Triangular mel filterbank, shape (n_mels, n_fft // 2 + 1)."""
    fmax = sr / 2 if fmax is None else fmax

    # n_mels + 2 points equally spaced on the mel scale, converted back to Hz
    mel_pts = np.linspace(hz_to_mel(fmin), hz_to_mel(fmax), n_mels + 2)
    hz_pts = mel_to_hz(mel_pts)
    freqs = np.linspace(0.0, sr / 2, n_fft // 2 + 1)       # centre frequency of each FFT bin

    # one triangle per filter: rises from left to centre, falls from centre to right
    fb = np.zeros((n_mels, len(freqs)))
    for m in range(n_mels):
        left, centre, right = hz_pts[m], hz_pts[m + 1], hz_pts[m + 2]
        up = (freqs - left) / (centre - left)
        down = (right - freqs) / (right - centre)
        fb[m] = np.maximum(0.0, np.minimum(up, down))
    return fb


def dct_matrix(n_out: int, n_in: int) -> np.ndarray:
    """Orthonormal DCT-II matrix, shape (n_out, n_in)."""
    k = np.arange(n_out)[:, None]
    n = np.arange(n_in)[None, :]
    C = np.sqrt(2.0 / n_in) * np.cos(np.pi * k * (2 * n + 1) / (2 * n_in))
    C[0] /= np.sqrt(2.0)
    return C


def mfcc(x: np.ndarray, sr: int = SR, n_mfcc: int = 13, n_mels: int = 40, frame_ms: float = 25.0,
         hop_ms: float = 10.0, n_fft: int = 512, preemph: float = 0.97) -> np.ndarray:
    """Return MFCC matrix of shape (n_mfcc, n_frames)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64))

    # 1. pre-emphasis: boost high frequencies
    y = np.append(x[:1], x[1:] - preemph * x[:-1])

    # 2. frames (25 ms, hop 10 ms) with a Hamming window
    frame_len = int(sr * frame_ms / 1000)
    hop = int(sr * hop_ms / 1000)
    frames = frame_signal(y, frame_len, hop, "hamming")

    # 3. power spectrum
    power = np.abs(np.fft.rfft(frames, n_fft, axis=1)) ** 2

    # 4. mel filterbank energies, then log
    energies = power @ mel_filterbank(sr, n_fft, n_mels, 0.0, sr / 2).T
    log_e = np.log(np.maximum(energies, 1e-10))      # floor keeps digital silence finite

    # 5. DCT-II, keep the first n_mfcc coefficients
    return (log_e @ dct_matrix(n_mfcc, n_mels).T).T


def delta(m: np.ndarray, width: int = 2) -> np.ndarray:
    """Delta (slope over time) of a (n_coef, T) matrix, regression over +-width frames."""
    pad = np.pad(m, ((0, 0), (width, width)), mode="edge")
    T = m.shape[1]
    num = sum(n * (pad[:, width + n:width + n + T] - pad[:, width - n:width - n + T])
              for n in range(1, width + 1))
    return num / (2.0 * sum(n * n for n in range(1, width + 1)))


N_FEAT_MFCC = 12                              # MFCC 1..12 (c0 is only the overall level)
MFCC_FEATURE_NAMES: list[str] = (
    [f"mfcc{k}_{s}" for s in ("mean", "std") for k in range(1, N_FEAT_MFCC + 1)]
    + [f"dmfcc{k}_{s}" for s in ("mean", "std") for k in range(1, N_FEAT_MFCC + 1)]
)


def mfcc_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level vector: mean and std of MFCC 1..12 and of their deltas (48 numbers). 1-D float array."""
    m = mfcc(x, sr, n_mfcc=N_FEAT_MFCC + 1)[1:]              # drop c0
    d = delta(m)
    out = np.concatenate([m.mean(axis=1), m.std(axis=1), d.mean(axis=1), d.std(axis=1)])
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)
