
"""Pitch (f0) detection and pitch shifting - implemented from scratch with NumPy.

Owner: Hamna
"""
from __future__ import annotations

from fractions import Fraction

import numpy as np
from scipy.signal import resample_poly

from . import SR
from .framing import frame_signal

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

    # step 1: difference function d[tau] on a fixed window (cross-term through the FFT)
    w = n - hi - 1
    m = 1 << int(np.ceil(np.log2(n + w)))
    cross = np.fft.irfft(np.conj(np.fft.rfft(x[:w], m)) * np.fft.rfft(x, m), m)[:hi + 2]
    csq = np.concatenate(([0.0], np.cumsum(x ** 2)))
    taus = np.arange(hi + 2)
    d = csq[w] + (csq[taus + w] - csq[taus]) - 2 * cross
    d[0] = 0.0
    d = np.maximum(d, 0.0)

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


def _yin_loose(frame, sr=SR, fmin=50.0, fmax=1000.0):
    """YIN with a looser threshold (0.35): copes with noisier frames, but calls more noise 'voiced'."""
    return pitch_yin(frame, sr, fmin, fmax, threshold=0.35)


_DETECTORS = {"acf": pitch_acf, "amdf": pitch_amdf, "cepstrum": pitch_cepstrum, "yin": pitch_yin,
              "yin_loose": _yin_loose}


def track_pitch(x: np.ndarray, sr: int = SR, method: str = "yin", fmin: float = 50.0, fmax: float = 1000.0,
                frame_ms: float = 40.0, hop_ms: float = 10.0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Frame-wise pitch track. Returns (f0[T] in Hz (0 = unvoiced), voiced[T] bool, confidence[T])."""
    if method not in _DETECTORS:
        raise ValueError(f"method must be one of {list(_DETECTORS)}")
    detect = _DETECTORS[method]
    x = np.asarray(x, dtype=np.float64)
    frames = frame_signal(x, int(sr * frame_ms / 1000), int(sr * hop_ms / 1000))
    T = len(frames)
    if T == 0:
        return np.zeros(0), np.zeros(0, dtype=bool), np.zeros(0)

    # detect every frame
    f0 = np.zeros(T)
    conf = np.zeros(T)
    for t in range(T):
        f0[t], conf[t] = detect(frames[t], sr, fmin, fmax)

    # voicing: detector says voiced AND the frame is not nearly silent
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    gate = max(0.05 * rms.max(), 1e-4)
    voiced = (f0 > 0) & (rms > gate)
    f0 = np.where(voiced, f0, 0.0)

    # 5-frame median filter over the voiced neighbours (removes octave jumps)
    out = f0.copy()
    for t in np.where(voiced)[0]:
        win = f0[max(0, t - 2):t + 3]
        out[t] = np.median(win[win > 0])
    return out, voiced, conf


PITCH_FEATURE_NAMES: list[str] = [
    "voiced_ratio", "f0_mean", "f0_std", "f0_median", "f0_range",
    "mean_abs_delta_st", "stable_fraction",
]


def summarize_track(f0: np.ndarray, voiced: np.ndarray) -> np.ndarray:
    """Turn a pitch track (f0[T], voiced[T]) into the clip-level vector of PITCH_FEATURE_NAMES."""
    out = np.zeros(len(PITCH_FEATURE_NAMES))
    if len(f0) == 0:
        return out
    out[0] = voiced.mean()
    if not voiced.any():
        return out
    v = f0[voiced]
    out[1] = v.mean()
    out[2] = v.std()
    out[3] = np.median(v)
    out[4] = np.percentile(v, 90) - np.percentile(v, 10)

    # change between neighbouring voiced frames, in semitones
    both = voiced[1:] & voiced[:-1]
    if both.any():
        st = 12.0 * np.abs(np.log2(f0[1:][both] / f0[:-1][both]))
        out[5] = st.mean()
        out[6] = np.mean(st < 0.5)
    return out


def pitch_features(x: np.ndarray, sr: int = SR) -> np.ndarray:
    """Clip-level pitch descriptors (voiced ratio, mean/std/range of f0, mean |delta f0|, ...).

    Must always return finite numbers (zeros if there are no voiced frames)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if len(x) < sr // 10:                     # too short to analyse
        return np.zeros(len(PITCH_FEATURE_NAMES))
    f0, voiced, _ = track_pitch(x, sr)
    return summarize_track(f0, voiced)


def _stft(x: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """STFT with a Hann window, shape (n_fft // 2 + 1, n_frames). The signal is padded by n_fft // 2."""
    xp = np.pad(x, (n_fft // 2, n_fft // 2), mode="reflect")
    n_frames = 1 + (len(xp) - n_fft) // hop
    idx = np.arange(n_fft)[None, :] + hop * np.arange(n_frames)[:, None]
    return np.fft.rfft(xp[idx] * np.hanning(n_fft), axis=1).T


def _istft(D: np.ndarray, n_fft: int, hop: int) -> np.ndarray:
    """Inverse of _stft by windowed overlap-add."""
    n_frames = D.shape[1]
    win = np.hanning(n_fft)
    y = np.zeros(n_fft + hop * (n_frames - 1))
    wsum = np.zeros_like(y)
    frames = np.fft.irfft(D.T, n_fft, axis=1) * win
    for t in range(n_frames):
        y[t * hop:t * hop + n_fft] += frames[t]
        wsum[t * hop:t * hop + n_fft] += win ** 2
    y = y / np.maximum(wsum, 1e-8)
    return y[n_fft // 2: len(y) - n_fft // 2]


def phase_vocoder_stretch(x: np.ndarray, rate: float, n_fft: int = 2048, hop: int = 512) -> np.ndarray:
    """Change the duration by 1 / rate (rate < 1 = longer) without changing the pitch.

    Magnitudes are read at fractional frame positions, phases are advanced with the measured
    instantaneous frequency of each bin so that the sinusoids stay coherent from frame to frame."""
    D = _stft(x, n_fft, hop)
    bins = D.shape[0]
    omega = 2 * np.pi * hop * np.arange(bins) / n_fft         # expected phase advance per hop
    steps = np.arange(0, D.shape[1], rate)                    # analysis positions (frames)
    D = np.pad(D, ((0, 0), (0, 2)))

    out = np.zeros((bins, len(steps)), dtype=np.complex128)
    phase = np.angle(D[:, 0])
    for k, step in enumerate(steps):
        a, b = D[:, int(step)], D[:, int(step) + 1]
        frac = step - int(step)
        out[:, k] = ((1 - frac) * np.abs(a) + frac * np.abs(b)) * np.exp(1j * phase)
        # deviation of the measured phase advance from the expected one, wrapped to [-pi, pi]
        dev = np.angle(b) - np.angle(a) - omega
        dev -= 2 * np.pi * np.round(dev / (2 * np.pi))
        phase += omega + dev
    return _istft(out, n_fft, hop)


def pitch_shift(x: np.ndarray, sr: int, n_semitones: float) -> np.ndarray:
    """Shift pitch by n_semitones keeping the duration (phase vocoder + resampling)."""
    x = np.nan_to_num(np.asarray(x, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    n = len(x)
    out_dtype = np.float32
    if n == 0 or n_semitones == 0:
        return x.astype(out_dtype)

    r = 2.0 ** (n_semitones / 12.0)                  # every frequency is multiplied by r

    # 1. stretch the duration by r (pitch unchanged), 2. play it back r times faster:
    #    the duration returns to the original and every frequency is multiplied by r
    y = phase_vocoder_stretch(x, rate=1.0 / r)
    frac = Fraction(r).limit_denominator(1000)       # r as a ratio of small integers
    y = resample_poly(y, frac.denominator, frac.numerator)

    # same length as the input
    y = y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))
    return np.clip(y, -1.0, 1.0).astype(out_dtype)
