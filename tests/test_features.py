import csv
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from sns_audio import CLIP_SAMPLES, SR
from sns_audio.features import extract_features, feature_names, log_mel
from sns_audio.timefeat import TIME_FEATURE_NAMES

ROOT = Path(__file__).resolve().parents[1]


def _tone(f=220.0, n=CLIP_SAMPLES, seed=0):
    t = np.arange(n) / SR
    rng = np.random.default_rng(seed)
    return (0.5 * np.sin(2 * np.pi * f * t) + 0.01 * rng.standard_normal(n)).astype(np.float32)


def test_time_only_vector_matches_names():
    v = extract_features(_tone(), SR, use=["time"])
    assert v.ndim == 1 and np.all(np.isfinite(v))
    assert len(v) == len(feature_names(["time"])) == len(TIME_FEATURE_NAMES)
    assert feature_names(["time"])[0] == "time.zcr_mean"


def test_family_order_is_canonical():
    assert extract_features(_tone(), SR, use=["time"]).shape == extract_features(_tone(), SR, use="time".split()).shape


def test_unknown_family_rejected():
    with pytest.raises(ValueError):
        extract_features(_tone(), SR, use=["bogus"])


def test_unimplemented_family_fails_loudly():
    from sns_audio import spectral
    if spectral.SPECTRAL_FEATURE_NAMES:
        pytest.skip("spectral features already implemented")
    with pytest.raises(NotImplementedError):
        extract_features(_tone(), SR, use=["time", "spectral"])
    with pytest.raises(NotImplementedError):
        feature_names(["spectral"])


def test_log_mel_shape_and_finite():
    m = log_mel(_tone(), SR, n_mels=64)
    assert m.shape[0] == 64 and 295 <= m.shape[1] <= 305      # 3 s at 10 ms hop
    assert m.dtype == np.float32 and np.all(np.isfinite(m))


def test_extract_all_quick_on_tiny_manifest(tmp_path):
    import soundfile as sf
    rows = []
    for split in ("train", "val", "test"):
        for k, label in enumerate(("speech", "music", "noise")):
            p = tmp_path / "clips" / f"{split}_{label}.wav"
            p.parent.mkdir(exist_ok=True)
            sf.write(p, _tone(150 + 100 * k, seed=k), SR)
            rows.append(dict(clip_path=str(p.relative_to(tmp_path)), label=label,
                             source_dataset="synth", group_id=f"{split}{k}", split=split))
    man = tmp_path / "manifest.csv"
    with open(man, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    sys.path.insert(0, str(ROOT / "scripts"))
    import extract_all
    arrays = extract_all.build(extract_all.select(extract_all.read_manifest(man)), ["time"], False, root=tmp_path,
                               verbose=False)
    assert arrays["X_train"].shape == (3, len(TIME_FEATURE_NAMES))
    assert arrays["y_test"].tolist() == [0, 1, 2]
    mel = extract_all.build(extract_all.select(extract_all.read_manifest(man)), None, True, root=tmp_path,
                            verbose=False)
    assert mel["X_val"].shape[:2] == (3, 64)
