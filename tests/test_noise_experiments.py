import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")
from sns_audio import CLASSES, SR  # noqa: E402

spec = importlib.util.spec_from_file_location(
    "rne", Path(__file__).resolve().parents[1] / "scripts" / "run_noise_experiments.py")
rne = importlib.util.module_from_spec(spec)
spec.loader.exec_module(rne)


@pytest.fixture(scope="module")
def man(tmp_path_factory):
    d = tmp_path_factory.mktemp("m")
    rng = np.random.default_rng(0)
    t = np.arange(3 * SR) / SR
    rows = []
    for sp, n in (("train", 8), ("test", 4)):
        for lab in CLASSES:
            for i in range(n):
                if lab == "speech":      # bursty low tone
                    x = np.sin(2 * np.pi * 150 * t) * (np.sin(2 * np.pi * 3 * t) > 0)
                elif lab == "music":     # steady tone
                    x = np.sin(2 * np.pi * 440 * t)
                else:                    # white noise
                    x = rng.normal(0, 0.3, len(t))
                p = d / f"{sp}_{lab}_{i}.wav"
                sf.write(p, 0.5 * x / (np.abs(x).max() + 1e-9), SR, subtype="PCM_16")
                rows.append(dict(clip_path=str(p), label=lab, source_dataset="t",
                                 group_id=f"{sp}{lab}{i}", split=sp))
    m = d / "manifest.csv"
    with open(m, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return m


def test_load_split(man):
    X, y = rne.load_split(man, "test", root="/")
    assert len(X) == 12 and set(y) == {0, 1, 2}


def test_sweep_shape_and_range(man):
    X, y = rne.load_split(man, "test", root="/")
    pred = rne.make_baseline(man, root="/")
    rows = rne.sweep(pred, X, y, snrs=[0, 30])
    assert len(rows) == 1 + 2 * len(rne.CONDS)
    assert all(0 <= r["acc"] <= 1 for r in rows)
    assert rows[0]["acc"] > 0.9                         # clean toy data is easy


def test_more_snr_not_worse_for_awgn(man):
    X, y = rne.load_split(man, "test", root="/")
    pred = rne.make_baseline(man, root="/")
    rows = rne.sweep(pred, X, y, conds={"awgn": rne.CONDS["awgn"]}, snrs=[-5, 30])
    lo, hi = [r["acc"] for r in rows[1:]]
    assert hi >= lo


def test_sweep_seeded(man):
    X, y = rne.load_split(man, "test", root="/")
    pred = rne.make_baseline(man, root="/")
    a = rne.sweep(pred, X, y, snrs=[5], seed=3)
    b = rne.sweep(pred, X, y, snrs=[5], seed=3)
    assert a == b
