"""Noise models: AWGN, Rayleigh, Nakagami-m. Owner: Afaq"""
from __future__ import annotations

import numpy as np

from . import SR


def snr_db(signal, noise):
    """Measured SNR in dB."""
    ps = np.mean(np.asarray(signal, dtype=np.float64) ** 2)
    pn = np.mean(np.asarray(noise, dtype=np.float64) ** 2)
    if pn == 0:
        return float("inf")
    return float(10 * np.log10(ps / pn))


def raw_awgn(n, rng):
    return rng.normal(0.0, 1.0, n)


def raw_rayleigh(n, rng):
    """Rayleigh amplitude with a random sign."""
    return rng.choice([-1.0, 1.0], n) * rng.rayleigh(1.0, n)


def raw_nakagami(n, m, rng, omega=1.0):
    """Nakagami-m amplitude, sqrt of Gamma(m, omega/m), random sign."""
    if m < 0.5:
        raise ValueError("m must be >= 0.5")
    r = np.sqrt(rng.gamma(shape=m, scale=omega / m, size=n))
    return rng.choice([-1.0, 1.0], n) * r


def _mix(x, n0, snr):
    """Scale n0 so that x + n has the target SNR."""
    x = np.asarray(x, dtype=np.float64)
    px = np.mean(x ** 2)
    p0 = np.mean(n0 ** 2)
    if px == 0 or p0 == 0:
        return x.astype(np.float32)
    n = n0 * np.sqrt(px / 10 ** (snr / 10) / p0)
    return (x + n).astype(np.float32)


def add_awgn(x, snr_db, rng):
    return _mix(x, raw_awgn(len(x), rng), snr_db)


def add_rayleigh_noise(x, snr_db, rng):
    return _mix(x, raw_rayleigh(len(x), rng), snr_db)


def add_nakagami_noise(x, snr_db, m, rng, omega=1.0):
    return _mix(x, raw_nakagami(len(x), m, rng, omega), snr_db)


def apply_fading(x, kind, m, snr_db, rng, sr=SR, coherence_ms=20.0):
    """Block fading y = h*x + AWGN. kind: 'rayleigh' or 'nakagami'. E[h^2] = 1."""
    x = np.asarray(x, dtype=np.float64)
    blk = max(1, int(sr * coherence_ms / 1000))
    nb = -(-len(x) // blk)                              # ceil
    if kind == "rayleigh":
        h = rng.rayleigh(1 / np.sqrt(2), nb)
    elif kind == "nakagami":
        h = np.sqrt(rng.gamma(shape=m, scale=1.0 / m, size=nb))
    else:
        raise ValueError("kind must be 'rayleigh' or 'nakagami'")
    y = x * np.repeat(h, blk)[:len(x)]
    px = np.mean(x ** 2)
    n = rng.normal(0.0, 1.0, len(x)) * np.sqrt(px / 10 ** (snr_db / 10))
    return (y + n).astype(np.float32)
