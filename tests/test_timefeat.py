import numpy as np

from sns_audio import SR
from sns_audio.framing import frame_signal
from sns_audio.timefeat import (TIME_FEATURE_NAMES, energy, rms, time_features, zcr)


def frames_of(x):
    return frame_signal(x, 400, 160)


def test_zcr_sine():
    t = np.arange(SR) / SR
    z = zcr(frames_of(np.sin(2 * np.pi * 1000 * t)))
    assert np.allclose(z[:-2], 2 * 1000 / SR, atol=0.01)       # 2f/sr = 0.125


def test_zcr_silence_and_dc():
    assert np.all(zcr(frames_of(np.zeros(4000))) == 0)
    assert np.all(zcr(frames_of(np.ones(4000))) == 0)


def test_rms_energy():
    t = np.arange(SR) / SR
    f = frames_of(0.5 * np.sin(2 * np.pi * 50 * t))
    assert np.isclose(rms(f)[10], 0.5 / np.sqrt(2), atol=0.02)
    assert np.allclose(energy(np.ones((3, 400))), 400)


def test_time_features_shape_and_finite():
    rng = np.random.default_rng(0)
    v = time_features(rng.standard_normal(SR * 3))
    assert v.ndim == 1 and len(v) == len(TIME_FEATURE_NAMES) == 10
    assert np.all(np.isfinite(v))


def test_time_features_silence():
    v = time_features(np.zeros(SR * 3))
    assert np.all(np.isfinite(v)) and np.all(v == 0)


def test_pauses_raise_low_energy_ratio():
    rng = np.random.default_rng(1)
    steady = rng.standard_normal(SR * 3)
    gappy = steady.copy()
    gappy[SR // 2: SR] = 0
    gappy[2 * SR: 5 * SR // 2] = 0
    i = TIME_FEATURE_NAMES.index("low_energy_ratio")
    assert time_features(gappy)[i] > time_features(steady)[i]
