"""Data augmentation (training split only!). Owner: Afaq"""
from __future__ import annotations

import numpy as np

from . import SR
from .noise import add_awgn


def _fit(y, n):
    """Cut or zero-pad y to length n."""
    y = np.asarray(y, dtype=np.float32)
    return y[:n] if len(y) >= n else np.pad(y, (0, n - len(y)))


def random_gain(x, rng, db_range=(-6.0, 6.0)):
    """Scale by a random gain in dB."""
    g = 10 ** (rng.uniform(*db_range) / 20)
    return (x * g).astype(np.float32)


def random_shift(x, rng, max_seconds=0.5, sr=SR):
    """Circular shift by up to max_seconds."""
    k = int(rng.integers(-int(max_seconds * sr), int(max_seconds * sr) + 1))
    return np.roll(x, k)


def random_time_stretch(x, rng, rate_range=(0.9, 1.1)):
    """Speed up / slow down without changing pitch (librosa), same length."""
    import librosa
    y = librosa.effects.time_stretch(np.asarray(x, dtype=np.float32), rate=rng.uniform(*rate_range))
    return _fit(y, len(x))


def random_pitch_shift(x, rng, max_semitones=2.0, sr=SR):
    """Shift pitch by up to +-max_semitones. librosa for now; swap in Hamna's pitch_shift later."""
    import librosa
    y = librosa.effects.pitch_shift(np.asarray(x, dtype=np.float32), sr=sr,
                                    n_steps=rng.uniform(-max_semitones, max_semitones))
    return _fit(y, len(x))


def random_noise(x, rng, snr_range=(5.0, 30.0)):
    """Add white noise at a random SNR."""
    return add_awgn(x, rng.uniform(*snr_range), rng).astype(np.float32)


def augment(x, rng, sr=SR):
    """Apply a random subset (each with p=0.5, at least one) in a random order."""
    x = np.asarray(x, dtype=np.float32)
    steps = [random_gain, random_shift, random_time_stretch, random_pitch_shift, random_noise]
    pick = [f for f in steps if rng.random() < 0.5] or [steps[int(rng.integers(len(steps)))]]
    rng.shuffle(pick)
    for f in pick:
        x = f(x, rng, sr=sr) if f in (random_shift, random_pitch_shift) else f(x, rng)
    return _fit(x, len(x))
