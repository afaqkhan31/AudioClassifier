"""Tests for the pitch detectors (synthetic tones with known f0)."""
import numpy as np
import pytest

from sns_audio import SR
from sns_audio.pitch import (PITCH_FEATURE_NAMES, pitch_acf, pitch_amdf, pitch_cepstrum, pitch_features,
                            pitch_yin, summarize_track, track_pitch)

N = int(0.04 * SR)          # one 40 ms frame (640 samples)


def sine(f0, n=N, sr=SR):
    t = np.arange(n) / sr
    return np.sin(2 * np.pi * f0 * t)


def harmonic(f0, n=N, sr=SR, k=5):
    t = np.arange(n) / sr
    return sum(np.sin(2 * np.pi * h * f0 * t) / h for h in range(1, k + 1))


def chirp(f_start, f_end, n=N, sr=SR):
    t = np.arange(n) / sr
    ph = 2 * np.pi * (f_start * t + 0.5 * (f_end - f_start) / t[-1] * t ** 2)
    return np.sin(ph)


@pytest.mark.parametrize("f0", [100, 150, 220, 440, 880])
def test_acf_sine(f0):
    f, conf = pitch_acf(sine(f0))
    assert f == pytest.approx(f0, rel=0.02)
    assert conf > 0.3


@pytest.mark.parametrize("f0", [100, 220, 440])
def test_acf_harmonic_no_octave_error(f0):
    f, _ = pitch_acf(harmonic(f0))
    assert f == pytest.approx(f0, rel=0.02)


def test_acf_chirp_in_range():
    f, _ = pitch_acf(chirp(200, 240))
    assert 200 * 0.9 < f < 240 * 1.1


def test_acf_silence_unvoiced():
    f, conf = pitch_acf(np.zeros(N))
    assert f == 0.0 and conf == 0.0


def test_acf_noise_unvoiced():
    x = np.random.default_rng(0).standard_normal(N)
    f, _ = pitch_acf(x)
    assert f == 0.0


# ---------- AMDF ----------
@pytest.mark.parametrize("f0", [100, 150, 220, 440, 880])
def test_amdf_sine(f0):
    f, conf = pitch_amdf(sine(f0))
    assert f == pytest.approx(f0, rel=0.02)
    assert conf > 0.3


@pytest.mark.parametrize("f0", [100, 220, 440])
def test_amdf_harmonic_no_octave_error(f0):
    f, _ = pitch_amdf(harmonic(f0))
    assert f == pytest.approx(f0, rel=0.02)


def test_amdf_chirp_in_range():
    f, _ = pitch_amdf(chirp(200, 240))
    assert 200 * 0.9 < f < 240 * 1.1


def test_amdf_silence_unvoiced():
    f, conf = pitch_amdf(np.zeros(N))
    assert f == 0.0 and conf == 0.0


def test_amdf_noise_unvoiced():
    x = np.random.default_rng(0).standard_normal(N)
    f, _ = pitch_amdf(x)
    assert f == 0.0


# ---------- cepstrum (needs harmonics, so no pure-sine test) ----------
@pytest.mark.parametrize("f0", [150, 220, 440, 880])
def test_cepstrum_harmonic(f0):
    f, conf = pitch_cepstrum(harmonic(f0))
    assert f == pytest.approx(f0, rel=0.02)
    assert conf > 0.14


def test_cepstrum_chirp_in_range():
    t = np.arange(N) / SR
    ph = 2 * np.pi * (400 * t + 0.5 * 40 / t[-1] * t ** 2)
    x = sum(np.sin(h * ph) / h for h in range(1, 6))
    f, _ = pitch_cepstrum(x)
    assert 400 * 0.9 < f < 440 * 1.1


def test_cepstrum_silence_unvoiced():
    f, conf = pitch_cepstrum(np.zeros(N))
    assert f == 0.0 and conf == 0.0


def test_cepstrum_noise_unvoiced():
    x = np.random.default_rng(0).standard_normal(N)
    f, _ = pitch_cepstrum(x)
    assert f == 0.0


# ---------- YIN ----------
@pytest.mark.parametrize("f0", [100, 150, 220, 440, 880])
def test_yin_sine(f0):
    f, conf = pitch_yin(sine(f0))
    assert f == pytest.approx(f0, rel=0.02)
    assert conf > 0.8


@pytest.mark.parametrize("f0", [100, 220, 440])
def test_yin_harmonic(f0):
    f, _ = pitch_yin(harmonic(f0))
    assert f == pytest.approx(f0, rel=0.02)


def test_yin_octave_error():
    # weak fundamental, strong 2nd harmonic: a naive peak picker may report 2*f0
    t = np.arange(N) / SR
    x = 0.4 * np.sin(2 * np.pi * 150 * t) + np.sin(2 * np.pi * 300 * t) + 0.3 * np.sin(2 * np.pi * 450 * t)
    f, _ = pitch_yin(x)
    assert f == pytest.approx(150, rel=0.02)


def test_yin_chirp_in_range():
    f, _ = pitch_yin(chirp(200, 240))
    assert 200 * 0.9 < f < 240 * 1.1


def test_yin_silence_unvoiced():
    f, conf = pitch_yin(np.zeros(N))
    assert f == 0.0 and conf == 0.0


def test_yin_noise_unvoiced():
    x = np.random.default_rng(0).standard_normal(N)
    f, _ = pitch_yin(x)
    assert f == 0.0


# ---------- tracker and clip-level features ----------
def test_track_sine():
    x = sine(220, n=SR)                       # 1 s
    f0, voiced, conf = track_pitch(x)
    assert len(f0) == len(voiced) == len(conf)
    assert voiced.mean() > 0.9
    assert np.median(f0[voiced]) == pytest.approx(220, rel=0.02)


def test_track_silence_unvoiced():
    f0, voiced, _ = track_pitch(np.zeros(SR))
    assert not voiced.any() and np.all(f0 == 0)


def test_track_all_methods_run():
    x = harmonic(220, n=SR // 2)
    for m in ("acf", "amdf", "cepstrum", "yin"):
        f0, voiced, _ = track_pitch(x, method=m)
        assert voiced.any()


def test_track_bad_method():
    with pytest.raises(ValueError):
        track_pitch(sine(220), method="nope")


def test_features_sine():
    v = pitch_features(sine(220, n=2 * SR))
    assert v.shape == (len(PITCH_FEATURE_NAMES),)
    d = dict(zip(PITCH_FEATURE_NAMES, v))
    assert d["voiced_ratio"] > 0.9
    assert d["f0_mean"] == pytest.approx(220, rel=0.02)
    assert d["stable_fraction"] > 0.9


def test_features_glide_less_stable_than_tone():
    t = np.arange(2 * SR) / SR
    glide = np.sin(2 * np.pi * (150 * t + 0.5 * 100 * t ** 2))      # 150 -> 550 Hz in 2 s
    d_glide = dict(zip(PITCH_FEATURE_NAMES, pitch_features(glide)))
    d_tone = dict(zip(PITCH_FEATURE_NAMES, pitch_features(sine(220, n=2 * SR))))
    assert d_glide["mean_abs_delta_st"] > d_tone["mean_abs_delta_st"]


@pytest.mark.parametrize("kind", ["silence", "noise", "tiny", "nan"])
def test_features_always_finite_fixed_length(kind):
    rng = np.random.default_rng(0)
    x = {"silence": np.zeros(3 * SR), "noise": rng.standard_normal(3 * SR),
         "tiny": np.ones(10), "nan": np.full(SR, np.nan)}[kind]
    v = pitch_features(x)
    assert v.shape == (len(PITCH_FEATURE_NAMES),)
    assert np.all(np.isfinite(v))


def test_features_silence_all_zero():
    assert np.all(pitch_features(np.zeros(3 * SR)) == 0)


def test_track_yin_loose_runs():
    f0, voiced, _ = track_pitch(harmonic(220, n=SR // 2), method="yin_loose")
    assert voiced.mean() > 0.9


def test_summarize_track_matches_pitch_features():
    x = sine(220, n=2 * SR)
    f0, voiced, _ = track_pitch(x)
    assert summarize_track(f0, voiced) == pytest.approx(pitch_features(x))


def test_summarize_track_empty_and_unvoiced():
    assert np.all(summarize_track(np.zeros(0), np.zeros(0, dtype=bool)) == 0)
    assert np.all(summarize_track(np.zeros(5), np.zeros(5, dtype=bool)) == 0)
