
"""Noise models for robustness testing (AWGN, Rayleigh, Nakagami-m).

Owner: Afaq
"""
from __future__ import annotations

import numpy as np

from . import SR

def snr_db(signal: np.ndarray, noise: np.ndarray) -> float:
    """Measured SNR in dB = 10 log10(P_signal / P_noise)."""
    raise NotImplementedError


def add_awgn(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    raise NotImplementedError


def add_rayleigh_noise(x: np.ndarray, snr_db: float, rng: np.random.Generator) -> np.ndarray:
    """Additive noise whose amplitude is Rayleigh distributed (random sign), scaled to the target SNR."""
    raise NotImplementedError


def add_nakagami_noise(x: np.ndarray, snr_db: float, m: float, rng: np.random.Generator,
                       omega: float = 1.0) -> np.ndarray:
    """Additive noise with Nakagami-m amplitude: sqrt(Gamma(shape=m, scale=omega/m)), random sign.

    m = 1 reduces to Rayleigh; m = 0.5 is one-sided Gaussian; large m -> constant amplitude.
    """
    raise NotImplementedError


def apply_fading(x: np.ndarray, kind: str, m: float, snr_db: float, rng: np.random.Generator,
                 sr: int = SR, coherence_ms: float = 20.0) -> np.ndarray:
    """(Optional, 2nd interpretation) block-fading channel y = h*x + AWGN, h Rayleigh/Nakagami envelope."""
    raise NotImplementedError
