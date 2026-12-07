import numpy as np
import pytest

from sns_audio import SR
from sns_audio.io import load_audio, make_clips

sf = pytest.importorskip("soundfile")


def _tone(freq, sr, seconds, amp=0.3):
    t = np.arange(int(sr * seconds)) / sr
    return (amp * np.sin(2 * np.pi * freq * t)).astype(np.float32)


def test_load_audio_resamples_and_peak_normalises(tmp_path):
    p = tmp_path / "a.wav"
    sf.write(p, _tone(440, 22050, 1.0), 22050)
    x = load_audio(str(p))
    assert x.dtype == np.float32 and x.ndim == 1
    assert len(x) == SR                          # 1 s at 22.05 kHz -> 16000 samples
    assert np.isclose(np.max(np.abs(x)), 1.0, atol=1e-6)


def test_load_audio_stereo_to_mono(tmp_path):
    p = tmp_path / "s.wav"
    left, right = _tone(300, SR, 0.5), _tone(300, SR, 0.5)
    sf.write(p, np.stack([left, right], axis=1), SR)
    x = load_audio(str(p))
    assert x.ndim == 1 and len(x) == SR // 2


def test_load_audio_keeps_frequency(tmp_path):
    p = tmp_path / "f.wav"
    sf.write(p, _tone(1000, 44100, 1.0), 44100)
    x = load_audio(str(p))
    spec = np.abs(np.fft.rfft(x))
    assert abs(np.argmax(spec) * SR / len(x) - 1000) < 2.0


def test_load_audio_silence_is_not_nan(tmp_path):
    p = tmp_path / "z.wav"
    sf.write(p, np.zeros(8000, dtype=np.float32), 8000)
    x = load_audio(str(p))
    assert np.all(x == 0) and len(x) == 16000


def test_make_clips_counts_and_padding():
    x = np.ones(int(SR * 7.5), dtype=np.float32)           # 7.5 s -> 2 full + 1.5 s rest
    clips = make_clips(x, SR, 3.0, 1.0)
    assert len(clips) == 3
    assert all(len(c) == 3 * SR for c in clips)
    assert clips[-1][int(1.5 * SR) - 1] == 1 and clips[-1][int(1.5 * SR)] == 0   # padded tail


def test_make_clips_drops_short_rest():
    x = np.ones(int(SR * 6.5), dtype=np.float32)           # 2 full + 0.5 s rest (< 1 s)
    assert len(make_clips(x, SR, 3.0, 1.0)) == 2


def test_make_clips_short_input():
    assert make_clips(np.ones(SR // 2), SR) == []           # 0.5 s -> dropped
    assert len(make_clips(np.ones(int(SR * 1.2)), SR)) == 1  # 1.2 s -> one padded clip
