import importlib.util
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")
spec = importlib.util.spec_from_file_location(
    "ff", Path(__file__).resolve().parents[1] / "scripts" / "filter_figures.py")
ff = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ff)


def test_response_shapes():
    f, d = ff.response("lowpass", 3000, 4)
    assert abs(d[0]) < 0.1                                   # passband ~ 0 dB
    assert d[np.argmin(abs(f - 3000))] == pytest.approx(-6.02, abs=0.2)   # -3 dB twice
    assert d[np.argmin(abs(f - 7000))] < -30                 # stopband


def test_highpass_blocks_low():
    f, d = ff.response("highpass", 500, 4)
    assert d[np.argmin(abs(f - 50))] < -40
    assert abs(d[np.argmin(abs(f - 4000))]) < 0.1


def test_fig_response_saved(tmp_path):
    p = tmp_path / "r.png"
    ff.fig_response(p)
    assert p.stat().st_size > 1000
