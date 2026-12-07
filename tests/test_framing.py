import numpy as np
import pytest

from sns_audio.framing import frame_signal


def test_shape_exact_fit():
    x = np.arange(10, dtype=np.float32)
    f = frame_signal(x, frame_len=4, hop=2)
    assert f.shape == (4, 4)                      # starts 0,2,4,6
    assert np.array_equal(f[0], [0, 1, 2, 3])
    assert np.array_equal(f[3], [6, 7, 8, 9])


def test_pads_end_and_loses_no_sample():
    x = np.arange(11, dtype=np.float32)
    f = frame_signal(x, frame_len=4, hop=3)
    assert f.shape == (4, 4)                      # last frame starts at 9 -> [9, 10, 0, 0]
    assert np.array_equal(f[-1], [9, 10, 0, 0])
    assert set(x) <= set(f.ravel())               # every sample appears in some frame


def test_short_signal_gives_one_padded_frame():
    f = frame_signal(np.array([1.0, 2.0]), frame_len=5, hop=2)
    assert f.shape == (1, 5)
    assert np.array_equal(f[0], [1, 2, 0, 0, 0])


def test_empty_signal():
    assert frame_signal(np.array([]), 400, 160).shape == (0, 400)


def test_speech_frames_25ms_10ms_at_16k():
    x = np.zeros(48000, dtype=np.float32)         # 3 s
    f = frame_signal(x, 400, 160)
    assert f.shape[1] == 400
    assert f.shape[0] == 1 + int(np.ceil((48000 - 400) / 160))


@pytest.mark.parametrize("name, ref", [("hamming", np.hamming), ("hann", np.hanning)])
def test_windows(name, ref):
    f = frame_signal(np.ones(8), frame_len=4, hop=4, window=name)
    assert np.allclose(f[0], ref(4))


def test_bad_arguments():
    with pytest.raises(ValueError):
        frame_signal(np.zeros((2, 2)), 4, 2)
    with pytest.raises(ValueError):
        frame_signal(np.zeros(8), 0, 2)
    with pytest.raises(ValueError):
        frame_signal(np.zeros(8), 4, 2, window="boxcar")
