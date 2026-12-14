"""End-to-end check on synthetic audio: extract -> train -> select best.pt -> predict (MLP and CNN)."""
import csv
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("soundfile")
pytest.importorskip("librosa")

from sns_audio import CLIP_SAMPLES, SR  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def _clip(k, seed):
    """0 = speech-like (harmonic, ~150 Hz, amplitude modulated), 1 = music-like (chord), 2 = noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(CLIP_SAMPLES) / SR
    if k == 0:
        x = sum(np.sin(2 * np.pi * 150 * h * t) / h for h in (1, 2, 3, 4)) * (0.6 + 0.4 * np.sin(2 * np.pi * 4 * t))
    elif k == 1:
        x = sum(np.sin(2 * np.pi * f * t) for f in (261.6, 329.6, 392.0, 523.3))
    else:
        x = rng.standard_normal(CLIP_SAMPLES)
    x = x / np.max(np.abs(x))
    return (0.8 * x + 0.02 * rng.standard_normal(CLIP_SAMPLES)).astype(np.float32)


@pytest.fixture(scope="module")
def workdir(tmp_path_factory):
    import soundfile as sf
    d = tmp_path_factory.mktemp("proj")
    rows, n = [], 0
    for split, per in (("train", 12), ("val", 5), ("test", 5)):
        for k, label in enumerate(("speech", "music", "noise")):
            for j in range(per):
                p = d / "data/processed" / f"{split}_{label}_{j}.wav"
                p.parent.mkdir(parents=True, exist_ok=True)
                sf.write(p, _clip(k, n), SR)
                rows.append(dict(clip_path=str(p.relative_to(d)).replace("\\", "/"), label=label,
                                 source_dataset="synth", group_id=f"{split}{label}{j}", split=split))
                n += 1
    with open(d / "data/processed/manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return d


def test_extract_train_predict(workdir):
    """Run the real scripts against a scratch copy of the project layout."""
    import sns_audio.features as F
    sys.path.insert(0, str(ROOT / "scripts"))
    import extract_all
    import run_experiments

    rows = extract_all.read_manifest(workdir / "data/processed/manifest.csv")
    sel = extract_all.select(rows)
    feats = workdir / "data/features/features.npz"
    feats.parent.mkdir(parents=True, exist_ok=True)
    arr = extract_all.build(sel, None, False, root=workdir, verbose=False)
    arr["feature_names"] = np.array(F.feature_names())
    np.savez_compressed(feats, **arr)
    mel = extract_all.build(sel, None, True, root=workdir, verbose=False)
    np.savez_compressed(workdir / "data/features/logmel.npz", **mel)
    aug = extract_all.build(sel, None, False, root=workdir, verbose=False, augment=1)
    assert aug["X_train"].shape[0] == 2 * arr["X_train"].shape[0]          # train doubled ...
    assert aug["X_val"].shape == arr["X_val"].shape                          # ... val untouched
    assert aug["X_test"].shape == arr["X_test"].shape

    # ablation subset really contains only the chosen families
    n = run_experiments.subset_npz(feats, ("time", "mfcc"), workdir / "sub.npz")
    names = [str(x) for x in np.load(workdir / "sub.npz", allow_pickle=True)["feature_names"]]
    assert n == len(names) and {x.split(".")[0] for x in names} == {"time", "mfcc"}

    # train an MLP and a CNN, then predict through the public API
    from sns_audio.predict import load_model, predict_batch, predict_file
    from sns_audio.train import train_model
    for model_type, path in (("mlp", feats), ("cnn", workdir / "data/features/logmel.npz")):
        out = workdir / f"models_{model_type}"
        r = train_model(dict(features_path=str(path), model=model_type, max_epochs=40, patience=8, out_dir=str(out),
                             tables_dir=str(out), figures_dir=str(out), verbose=False))
        assert r["test"]["accuracy"] > 0.9, (model_type, r["test"]["accuracy"])      # trivially separable data
        m = load_model(str(out / "best.pt"))
        assert m.kind == model_type
        waves = [_clip(k, 1000 + k) for k in (0, 1, 2)]
        labels, probs = predict_batch(waves, SR, m)
        assert labels.tolist() == [0, 1, 2] and probs.shape == (3, 3) and np.allclose(probs.sum(1), 1, atol=1e-5)
        labels8k, _ = predict_batch([w[::2] for w in waves], SR // 2, m)             # resampling path runs
        assert labels8k.shape == (3,)
        import soundfile as sf
        wav = workdir / "demo.wav"
        sf.write(wav, np.concatenate([_clip(2, 7), _clip(2, 8)]), SR)
        res = predict_file(str(wav), m)
        assert res["label"] == "noise" and res["n_clips"] == 2


def test_load_model_missing_file_is_clear():
    from sns_audio.predict import load_model
    with pytest.raises(FileNotFoundError):
        load_model("models/does_not_exist.pt")
