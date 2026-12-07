import numpy as np
import pytest

from sns_audio import SR
from sns_audio import augment as A

pytest.importorskip("librosa")
X = np.random.default_rng(0).normal(0, 0.1, 3 * SR).astype(np.float32)


def rng(s=0):
    return np.random.default_rng(s)


def test_gain_range():
    for s in range(20):
        r = np.std(A.random_gain(X, rng(s))) / np.std(X)
        assert 10 ** (-6 / 20) - 1e-3 <= r <= 10 ** (6 / 20) + 1e-3


def test_shift_keeps_samples():
    y = A.random_shift(X, rng(1))
    assert np.allclose(np.sort(y), np.sort(X))


def test_stretch_and_pitch_keep_length():
    assert len(A.random_time_stretch(X, rng(2))) == len(X)
    assert len(A.random_pitch_shift(X, rng(3))) == len(X)


def test_noise_snr():
    y = A.random_noise(X, rng(4), snr_range=(10, 10))
    snr = 10 * np.log10(np.mean(X**2) / np.mean((y - X) ** 2))
    assert abs(snr - 10) < 0.5


def test_augment_shape_and_finite():
    for s in range(10):
        y = A.augment(X, rng(s))
        assert y.shape == X.shape and y.dtype == np.float32 and np.isfinite(y).all()


def test_augment_seeded_and_changes_signal():
    assert np.array_equal(A.augment(X, rng(5)), A.augment(X, rng(5)))
    assert not np.array_equal(A.augment(X, rng(5)), X)
