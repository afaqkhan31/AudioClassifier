import numpy as np
import pytest
from scipy import stats

from sns_audio import SR
from sns_audio.noise import (add_awgn, add_nakagami_noise, add_rayleigh_noise,
                             apply_fading, raw_awgn, raw_nakagami, raw_rayleigh, snr_db)

X = np.sin(2 * np.pi * 440 * np.arange(SR * 3) / SR).astype(np.float32)


def rng():
    return np.random.default_rng(0)


@pytest.mark.parametrize("target", [-5, 0, 10, 30])
def test_snr_awgn(target):
    y = add_awgn(X, target, rng())
    assert abs(snr_db(X, y - X) - target) < 0.1


def test_snr_rayleigh_nakagami():
    assert abs(snr_db(X, add_rayleigh_noise(X, 10, rng()) - X) - 10) < 0.1
    assert abs(snr_db(X, add_nakagami_noise(X, 10, 2.0, rng()) - X) - 10) < 0.1


def test_awgn_is_gaussian():
    assert stats.kstest(raw_awgn(20000, rng()), "norm").pvalue > 0.01


def test_rayleigh_ks():
    n = raw_rayleigh(20000, rng())
    assert stats.kstest(np.abs(n), stats.rayleigh(scale=1).cdf).pvalue > 0.01


@pytest.mark.parametrize("m", [0.5, 1.0, 2.0, 5.0])
def test_nakagami_ks(m):
    n = raw_nakagami(20000, m, rng(), omega=1.0)
    assert stats.kstest(np.abs(n), stats.nakagami(m, scale=1.0).cdf).pvalue > 0.01


def test_nakagami_m1_is_rayleigh():
    n = raw_nakagami(20000, 1.0, rng(), omega=2.0)
    assert stats.kstest(np.abs(n), stats.rayleigh(scale=1).cdf).pvalue > 0.01


def test_random_sign_zero_mean():
    n = raw_rayleigh(50000, rng())
    assert abs(n.mean()) < 0.05


def test_same_seed_same_output():
    a = add_nakagami_noise(X, 5, 2.0, np.random.default_rng(7))
    b = add_nakagami_noise(X, 5, 2.0, np.random.default_rng(7))
    assert np.array_equal(a, b)


def test_silence_and_dtype():
    z = np.zeros(1000, dtype=np.float32)
    assert np.all(add_awgn(z, 10, rng()) == 0)
    assert add_awgn(X, 10, rng()).dtype == np.float32


def test_bad_m():
    with pytest.raises(ValueError):
        raw_nakagami(10, 0.2, rng())


def test_fading_gain_and_shape():
    ones = np.ones(SR * 60, dtype=np.float32)
    y = apply_fading(ones, "rayleigh", 1.0, 60, rng())
    assert y.shape == ones.shape
    assert abs(np.mean(y ** 2) - 1.0) < 0.1                 # E[h^2] = 1
    y2 = apply_fading(ones, "nakagami", 3.0, 60, rng())
    assert abs(np.mean(y2 ** 2) - 1.0) < 0.1
    with pytest.raises(ValueError):
        apply_fading(ones, "bad", 1.0, 10, rng())
