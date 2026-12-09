"""Tests for the spectral descriptors."""
import numpy as np
import pytest

from sns_audio import SR
from sns_audio.spectral import SPECTRAL_FEATURE_NAMES, spectral_features


def feats(x):
    return dict(zip(SPECTRAL_FEATURE_NAMES, spectral_features(x)))


def tone(f0, seconds=2):
    t = np.arange(int(seconds * SR)) / SR
    return np.sin(2 * np.pi * f0 * t)


def noise(seconds=2, seed=0):
    return np.random.default_rng(seed).standard_normal(int(seconds * SR))


def test_names_and_length():
    v = spectral_features(noise())
    assert v.shape == (len(SPECTRAL_FEATURE_NAMES),) == (8,)


def test_tone_centroid_at_tone_frequency():
    d = feats(tone(1000))
    assert d["spectral_centroid_mean"] == pytest.approx(1000, rel=0.03)
    assert d["spectral_bandwidth_mean"] < 300         # one narrow peak


def test_white_noise_is_spread_over_all_frequencies():
    d = feats(noise())
    assert d["spectral_centroid_mean"] == pytest.approx(4000, rel=0.05)     # middle of 0-8 kHz
    assert d["spectral_rolloff_mean"] == pytest.approx(0.85 * 8000, rel=0.05)


def test_flatness_tone_low_noise_high():
    assert feats(tone(440))["spectral_flatness_mean"] < 0.05
    assert feats(noise())["spectral_flatness_mean"] > 0.4


def test_higher_tone_higher_centroid_and_rolloff():
    lo, hi = feats(tone(500)), feats(tone(3000))
    assert hi["spectral_centroid_mean"] > lo["spectral_centroid_mean"]
    assert hi["spectral_rolloff_mean"] > lo["spectral_rolloff_mean"]


def test_silence_returns_zeros():
    assert np.all(spectral_features(np.zeros(3 * SR)) == 0)


@pytest.mark.parametrize("n", [SR, 3 * SR, 5 * SR])
def test_fixed_length_any_clip_length(n):
    v = spectral_features(noise(n / SR))
    assert v.shape == (8,) and np.all(np.isfinite(v))


@pytest.mark.parametrize("kind", ["tiny", "nan", "inf"])
def test_always_finite(kind):
    x = {"tiny": np.ones(50), "nan": np.full(SR, np.nan), "inf": np.full(SR, np.inf)}[kind]
    v = spectral_features(x)
    assert v.shape == (8,) and np.all(np.isfinite(v))
