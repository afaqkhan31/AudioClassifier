"""Tests for the from-scratch MFCC."""
import numpy as np
import pytest
from scipy.fft import dct

from sns_audio import SR
from sns_audio.mfcc import dct_matrix, hz_to_mel, mel_filterbank, mel_to_hz, mfcc


def test_mel_roundtrip():
    f = np.array([0.0, 100.0, 1000.0, 8000.0])
    assert mel_to_hz(hz_to_mel(f)) == pytest.approx(f)


def test_filterbank_shape_and_range():
    fb = mel_filterbank(SR, 512, 40)
    assert fb.shape == (40, 257)
    assert fb.min() >= 0 and fb.max() <= 1.0 + 1e-9
    assert np.all(fb.sum(axis=1) > 0)          # every filter catches at least one bin


def test_filterbank_widths_grow_with_frequency():
    fb = mel_filterbank(SR, 512, 40)
    width = (fb > 0).sum(axis=1)
    assert width[-1] > width[0]                # mel scale: wider filters at high frequency


def test_dct_matrix_matches_scipy():
    a = np.random.default_rng(0).standard_normal((5, 40))
    ours = a @ dct_matrix(13, 40).T
    ref = dct(a, type=2, norm="ortho", axis=1)[:, :13]
    assert ours == pytest.approx(ref)


def test_mfcc_shape_and_finite():
    x = np.random.default_rng(0).standard_normal(SR)
    m = mfcc(x)
    assert m.shape[0] == 13 and m.shape[1] > 90
    assert np.all(np.isfinite(m))


def test_mfcc_silence_finite():
    assert np.all(np.isfinite(mfcc(np.zeros(SR))))


def test_mfcc_matches_librosa_correlation():
    librosa = pytest.importorskip("librosa")
    rng = np.random.default_rng(1)
    t = np.arange(2 * SR) / SR
    x = (np.sin(2 * np.pi * 220 * t) * (1 + 0.5 * np.sin(2 * np.pi * 3 * t))
         + 0.5 * np.sin(2 * np.pi * 1500 * t * (1 + 0.1 * t)) + 0.1 * rng.standard_normal(len(t)))
    ours = mfcc(x)
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])
    # librosa centres the 400-sample window inside the 512-sample FFT frame, we start it at the frame
    # start, so shift librosa by (512 - 400) / 2 = 56 samples to line the frames up
    y = np.concatenate([np.zeros(56), y])
    ref = librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=512, hop_length=160, win_length=400,
                               window=np.hamming(400), center=False, n_mels=40, fmin=0, fmax=8000,
                               htk=True, norm=None)
    T = min(ours.shape[1], ref.shape[1])
    # librosa works in dB (10*log10), we use ln: the scale differs, so compare correlation
    for k in range(13):
        r = np.corrcoef(ours[k, :T], ref[k, :T])[0, 1]
        assert r > 0.999, f"coefficient {k}: r = {r:.5f}"


# ---------- clip-level features ----------
from sns_audio.mfcc import MFCC_FEATURE_NAMES, delta, mfcc_features   # noqa: E402


def test_delta_of_ramp_is_constant():
    m = np.tile(np.arange(20.0), (3, 1))        # slope 1 per frame
    d = delta(m)
    assert d[:, 3:-3] == pytest.approx(1.0)


@pytest.mark.parametrize("n", [SR, 2 * SR, 3 * SR, 5 * SR])
def test_features_fixed_length(n):
    x = np.random.default_rng(0).standard_normal(n)
    v = mfcc_features(x)
    assert v.shape == (len(MFCC_FEATURE_NAMES),) == (48,)
    assert np.all(np.isfinite(v))


@pytest.mark.parametrize("kind", ["silence", "tiny", "nan"])
def test_features_finite_edge_cases(kind):
    x = {"silence": np.zeros(3 * SR), "tiny": np.ones(50), "nan": np.full(SR, np.nan)}[kind]
    v = mfcc_features(x)
    assert v.shape == (48,) and np.all(np.isfinite(v))


def test_features_differ_between_tone_and_noise():
    t = np.arange(2 * SR) / SR
    tone = mfcc_features(np.sin(2 * np.pi * 440 * t))
    noise = mfcc_features(np.random.default_rng(0).standard_normal(2 * SR))
    assert np.linalg.norm(tone - noise) > 1.0
