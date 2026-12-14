"""Feature assembly: concatenates every module's clip-level features.

Owner: Hamdan

Feature families (``use=`` picks any subset, order is fixed so vectors stay comparable):
    time      Afaq   zcr / rms / energy statistics
    spectral  Hamna  centroid, bandwidth, roll-off, flatness
    mfcc      Hamna  mean/std of MFCCs (+ delta)
    pitch     Hamna  voiced ratio, f0 statistics

A family whose module is still a stub raises a clear error instead of silently dropping out,
so an ablation can never quietly run on fewer features than it claims.
"""
from __future__ import annotations

import importlib

import numpy as np

from . import SR

FAMILIES = ("time", "spectral", "mfcc", "pitch")

# family -> (module, feature function, names attribute)
_SPEC = {
    "time": ("timefeat", "time_features", "TIME_FEATURE_NAMES"),
    "spectral": ("spectral", "spectral_features", "SPECTRAL_FEATURE_NAMES"),
    "mfcc": ("mfcc", "mfcc_features", "MFCC_FEATURE_NAMES"),
    "pitch": ("pitch", "pitch_features", "PITCH_FEATURE_NAMES"),
}


def _use(use) -> tuple[str, ...]:
    if use is None or use == "all":
        use = FAMILIES
    use = tuple(use)
    bad = [u for u in use if u not in FAMILIES]
    if bad:
        raise ValueError(f"unknown feature family {bad}; choose from {FAMILIES}")
    return tuple(f for f in FAMILIES if f in use)       # canonical order


def _module(family):
    return importlib.import_module(f".{_SPEC[family][0]}", __package__)


def feature_names(use=None) -> list[str]:
    """Names matching extract_features(x, use=use), prefixed with the family."""
    out = []
    for fam in _use(use):
        names = getattr(_module(fam), _SPEC[fam][2])
        if not names:
            raise NotImplementedError(f"'{fam}' features are not implemented yet (no feature names)")
        out += [f"{fam}.{n}" for n in names]
    return out


def extract_features(x: np.ndarray, sr: int = SR, use=None) -> np.ndarray:
    """Concatenate the chosen families -> 1-D float64 vector (finite values only)."""
    x = np.asarray(x, dtype=np.float32)
    parts = []
    for fam in _use(use):
        try:
            v = getattr(_module(fam), _SPEC[fam][1])(x, sr)
        except NotImplementedError as e:
            raise NotImplementedError(f"'{fam}' features are not implemented yet") from e
        parts.append(np.asarray(v, dtype=np.float64).ravel())
    return np.concatenate(parts)


def log_mel(x: np.ndarray, sr: int = SR, n_mels: int = 64) -> np.ndarray:
    """Log-mel spectrogram (n_mels, T) in dB, input of the CNN.

    Uses librosa for the mel filterbank (Hamna's from-scratch MFCC is a separate graded piece);
    25 ms window, 10 ms hop like the other features.
    """
    import librosa
    x = np.asarray(x, dtype=np.float32)
    n_fft = 512
    S = librosa.feature.melspectrogram(y=x, sr=sr, n_fft=n_fft, hop_length=int(sr * 0.010),
                                       win_length=int(sr * 0.025), n_mels=n_mels, power=2.0)
    return librosa.power_to_db(S, ref=1.0, top_db=80.0).astype(np.float32)


def log_mel_normalized(x: np.ndarray, sr: int = SR, n_mels: int = 64) -> np.ndarray:
    """Log-mel normalised per clip (zero mean, unit variance): the exact CNN input.

    Per-clip normalisation removes the overall loudness, so the CNN has to use spectral shape. The same
    function is used for caching (extract_all --mel) and for inference (predict), so they cannot drift apart.
    """
    m = log_mel(x, sr, n_mels)
    return ((m - m.mean()) / (m.std() + 1e-6)).astype(np.float32)
