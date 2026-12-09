
"""Pitch (f0) detection and pitch shifting - implemented from scratch with NumPy.

Owner: Hamna
"""
from __future__ import annotations

import numpy as np

from . import SR

ACF_VOICED_THRESHOLD = 0.3     # below this the frame counts as unvoiced
AMDF_VOICED_THRESHOLD = 0.3
CEP_VOICED_THRESHOLD = 0.14    # height of the cepstral peak

def _lag_range(sr: int, fmin: float, fmax: float) -> tuple[int, int]:
    """Smallest and largest lag (in samples) we search: f0 = sr / lag."""
    return int(sr / fmax), int(sr / fmin)


def pitch_acf(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0) -> tuple[float, float]:
    """Autocorrelation method. Returns (f0_hz, confidence in [0, 1]); f0 = 0.0 if unvoiced."""
    x = np.asarray(frame, dtype=np.float64)
    n = len(x)
    lo, hi = _lag_range(sr, fmin, fmax)
    hi = min(hi, n - 2)
    if n < 4 or lo < 1 or lo >= hi:
        return 0.0, 0.0
    x = x - x.mean()                          # remove DC offset

    # autocorrelation through the FFT (zero-pad to 2N)
    X = np.fft.rfft(x, 2 * n)
    r = np.fft.irfft(np.abs(X) ** 2)[:n]
    if r[0] < 1e-10:                          # silence
        return 0.0, 0.0

    # skip the first lobe: r stays high until it first drops below zero
    neg = np.where(r[1:hi + 1] <= 0)[0]
    if len(neg) == 0:
        return 0.0, 0.0
    start = max(lo, int(neg[0]) + 1)
    if start >= hi:
        return 0.0, 0.0

    # highest peak after that, inside the lag range
    tau = start + int(np.argmax(r[start:hi + 1]))
    conf = float(np.clip(r[tau] / r[0], 0.0, 1.0))

    # parabolic interpolation around the peak
    a, b, c = r[tau - 1], r[tau], r[tau + 1]
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / den if den != 0 else 0.0
    lag = tau + shift

    if conf < ACF_VOICED_THRESHOLD:           # too weak -> unvoiced
        return 0.0, conf
    return float(sr / lag), conf


def pitch_amdf(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0) -> tuple[float, float]:
    """AMDF method: the pitch lag is the deepest valley of mean |x[n] - x[n+tau]|."""
    x = np.asarray(frame, dtype=np.float64)
    n = len(x)
    lo, hi = _lag_range(sr, fmin, fmax)
    hi = min(hi, n - 2)
    if n < 4 or lo < 1 or lo >= hi:
        return 0.0, 0.0
    x = x - x.mean()                          # remove DC offset
    if np.max(np.abs(x)) < 1e-10:             # silence
        return 0.0, 0.0

    # average magnitude difference for every lag in range
    lags = np.arange(lo - 1, hi + 2)
    d = np.array([np.mean(np.abs(x[:n - t] - x[t:])) for t in lags])
    dm = d[1:-1]                              # d for lo..hi (neighbours kept for interpolation)
    dmin, dmean = dm.min(), dm.mean()
    conf = float(np.clip(1.0 - dmin / dmean, 0.0, 1.0))
    if conf < AMDF_VOICED_THRESHOLD:
        return 0.0, conf

    # first valley that is almost as deep as the deepest one (avoids 2*period)
    near = np.where(dm <= dmin + 0.1 * (dmean - dmin))[0][0]
    while near + 1 < len(dm) and dm[near + 1] < dm[near]:
        near += 1                             # walk down to the valley bottom
    k = near + 1                              # index inside d

    # parabolic interpolation around the valley
    a, b, c = d[k - 1], d[k], d[k + 1]
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / den if den != 0 else 0.0
    lag = lags[k] + shift
    return float(sr / lag), conf


def pitch_cepstrum(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0) -> tuple[float, float]:
    """Cepstrum method: harmonics make a ripple in the log spectrum, the cepstrum turns it into a peak
    at the period. Needs harmonics, so a pure sine is not detected. Confidence = height of the peak."""
    x = np.asarray(frame, dtype=np.float64)
    n = len(x)
    lo, hi = _lag_range(sr, fmin, fmax)
    hi = min(hi, n - 2)
    if n < 4 or lo < 1 or lo >= hi:
        return 0.0, 0.0
    x = x - x.mean()                          # remove DC offset
    if np.max(np.abs(x)) < 1e-10:             # silence
        return 0.0, 0.0

    # real cepstrum: ifft of the log magnitude spectrum (Hamming window)
    n_fft = 1 << int(np.ceil(np.log2(max(n, 2 * hi + 2))))
    X = np.fft.rfft(x * np.hamming(n), n_fft)
    c = np.fft.irfft(np.log(np.abs(X) + 1e-10))

    # highest peak in the quefrency range
    q = lo + int(np.argmax(c[lo:hi + 1]))
    conf = float(np.clip(c[q], 0.0, 1.0))
    if conf < CEP_VOICED_THRESHOLD:
        return 0.0, conf

    # parabolic interpolation around the peak
    a, b, d = c[q - 1], c[q], c[q + 1]
    den = a - 2 * b + d
    shift = 0.5 * (a - d) / den if den != 0 else 0.0
    return float(sr / (q + shift)), conf


def pitch_yin(frame: np.ndarray, sr: int = SR, fmin: float = 50.0, fmax: float = 1000.0,
              threshold: float = 0.15) -> tuple[float, float]:
    """YIN (de Cheveigne & Kawahara, 2002). Returns (f0_hz, confidence = 1 - d'[tau]); f0 = 0.0 if unvoiced."""
    x = np.asarray(frame, dtype=np.float64)
    n = len(x)
    lo, hi = _lag_range(sr, fmin, fmax)
    hi = min(hi, n // 2)                      # keep a window of at least n/2 samples
    if n < 8 or lo < 1 or lo >= hi:
        return 0.0, 0.0
    x = x - x.mean()                          # remove DC offset
    if np.max(np.abs(x)) < 1e-10:             # silence
        return 0.0, 0.0

    # step 1: difference function d[tau] on a fixed window
    w = n - hi - 1
    d = np.zeros(hi + 2)
    for tau in range(1, hi + 2):
        diff = x[:w] - x[tau:tau + w]
        d[tau] = np.dot(diff, diff)

    # step 2: cumulative mean normalised difference, d'[0] = 1
    dn = np.ones_like(d)
    dn[1:] = d[1:] * np.arange(1, len(d)) / np.maximum(np.cumsum(d[1:]), 1e-12)

    # step 3: first tau below the threshold, then walk down to the local minimum
    below = np.where(dn[lo:hi + 1] < threshold)[0]
    if len(below) == 0:
        return 0.0, float(np.clip(1.0 - dn[lo:hi + 1].min(), 0.0, 1.0))   # no clear dip -> unvoiced
    tau = lo + int(below[0])
    while tau + 1 <= hi and dn[tau + 1] < dn[tau]:
        tau += 1
    conf = float(np.clip(1.0 - dn[tau], 0.0, 1.0))

    # step 4: parabolic interpolation around the minimum
    a, b, c = dn[tau - 1], dn[tau], dn[tau + 1]
    den = a - 2 * b + c
    shift = 0.5 * (a - c) / den if den != 0 else 0.0
    return float(sr / (tau + shift)), conf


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
