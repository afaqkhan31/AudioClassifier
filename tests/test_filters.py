import numpy as np
import pytest

from sns_audio import SR
from sns_audio.filters import bandpass, highpass, lowpass, preprocess

t = np.arange(SR * 2) / SR


def tone(f):
    return np.sin(2 * np.pi * f * t)


def amp(x, f):
    """Amplitude of the f Hz component (middle part, edges skipped)."""
    x = x[SR // 2: -SR // 2]
    tt = t[SR // 2: -SR // 2]
    c = np.exp(-2j * np.pi * f * tt)
    return 2 * abs(np.mean(x * c))


def test_lowpass():
    y = lowpass(tone(100) + tone(5000), SR, 1000)
    assert amp(y, 100) > 0.95 and amp(y, 5000) < 0.01


def test_highpass():
    y = highpass(tone(100) + tone(5000), SR, 1000)
    assert amp(y, 5000) > 0.95 and amp(y, 100) < 0.01


def test_bandpass():
    y = bandpass(tone(100) + tone(1000) + tone(6000), SR, 500, 2000)
    assert amp(y, 1000) > 0.95 and amp(y, 100) < 0.02 and amp(y, 6000) < 0.02


def test_zero_phase():
    x = tone(200)
    y = lowpass(x, SR, 2000)
    assert np.max(np.abs(x[SR // 2: -SR // 2] - y[SR // 2: -SR // 2])) < 0.02


def test_shape_dtype():
    y = lowpass(tone(100), SR, 1000)
    assert y.shape == t.shape and y.dtype == np.float32


def test_bad_cutoff():
    with pytest.raises(ValueError):
        lowpass(tone(100), SR, SR / 2)
    with pytest.raises(ValueError):
        bandpass(tone(100), SR, 2000, 500)


def test_preprocess_removes_dc():
    x = 0.5 + 0.1 * tone(440)
    y = preprocess(x, SR)
    assert abs(np.mean(y[SR // 2: -SR // 2])) < 0.01
    assert amp(y, 440) > 0.09
