"""Butterworth filters. Owner: Afaq"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

from . import SR


def _run(x, sr, wn, kind, order):
    w = np.atleast_1d(wn)
    if np.any(w <= 0) or np.any(w >= sr / 2):
        raise ValueError("cutoff must be between 0 and sr/2")
    sos = butter(order, wn, btype=kind, fs=sr, output="sos")
    y = sosfiltfilt(sos, np.asarray(x, dtype=np.float64))   # zero phase
    return y.astype(np.float32)


def lowpass(x, sr, cutoff_hz, order=4):
    return _run(x, sr, cutoff_hz, "lowpass", order)


def highpass(x, sr, cutoff_hz, order=4):
    return _run(x, sr, cutoff_hz, "highpass", order)


def bandpass(x, sr, low_hz, high_hz, order=4):
    if low_hz >= high_hz:
        raise ValueError("low_hz must be below high_hz")
    return _run(x, sr, [low_hz, high_hz], "bandpass", order)


def preprocess(x, sr=SR):
    """Default pre-filter: high-pass 50 Hz (DC, rumble) then low-pass 7 kHz."""
    y = highpass(x, sr, 50.0)
    return lowpass(y, sr, min(7000.0, 0.45 * sr))
