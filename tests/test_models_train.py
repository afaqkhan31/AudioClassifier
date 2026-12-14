import numpy as np
import pytest

from sns_audio.scaling import Standardizer

# ----------------------------------------------------------------------------- torch tests (skipped without torch)
torch = pytest.importorskip("torch")


def test_mlp_and_cnn_shapes_and_size():
    from sns_audio.models import build_cnn, build_mlp, count_parameters

    mlp = build_mlp(40).eval()
    assert mlp(torch.randn(8, 40)).shape == (8, 3)
    cnn = build_cnn(64).eval()
    assert cnn(torch.randn(4, 1, 64, 300)).shape == (4, 3)
    assert cnn(torch.randn(2, 1, 64, 123)).shape == (2, 3)          # any number of frames
    assert count_parameters(cnn) < 30_000


def _blobs(tmp_path, n=(840, 180, 180), d=20, seed=0):
    rng = np.random.default_rng(seed)
    centers = rng.normal(0, 2.0, size=(3, d))
    out = {}
    for split, k in zip(("train", "val", "test"), n):
        y = np.arange(k) % 3
        out[f"X_{split}"] = (centers[y] + rng.normal(0, 1.0, size=(k, d))).astype(np.float32)
        out[f"y_{split}"] = y
    out["feature_names"] = np.array([f"f{i}" for i in range(d)])
    path = tmp_path / "features.npz"
    np.savez(path, **out)
    return str(path)


def _cfg(tmp_path, **kw):
    return dict(features_path=_blobs(tmp_path), out_dir=str(tmp_path / "models"), tables_dir=str(tmp_path / "tables"),
                figures_dir=str(tmp_path / "figures"), max_epochs=40, patience=5, verbose=False, **kw)


def test_train_mlp_on_separable_data_and_checkpoint_roundtrip(tmp_path):
    from sns_audio.models import load_checkpoint
    from sns_audio.train import train_model

    res = train_model(_cfg(tmp_path))
    assert res["test"]["accuracy"] > 0.95
    assert (tmp_path / "models" / "best.pt").exists() and (tmp_path / "models" / "best_scaler.json").exists()
    assert (tmp_path / "tables" / "best_history.csv").exists() and (tmp_path / "tables" / "best_metrics.json").exists()
    model, meta = load_checkpoint(str(tmp_path / "models" / "best.pt"))
    assert meta["classes"] == ["speech", "music", "noise"] and meta["scaler"] is not None
    d = np.load(_cfg(tmp_path)["features_path"])
    sc = Standardizer.from_dict(meta["scaler"])
    with torch.no_grad():
        pred = model(torch.from_numpy(sc.transform(d["X_test"]))).argmax(1).numpy()
    assert (pred == d["y_test"]).mean() == pytest.approx(res["test"]["accuracy"])


def test_training_is_reproducible_with_same_seed(tmp_path):
    from sns_audio.train import train_model

    runs = []
    for name in ("a", "b"):
        d = tmp_path / name
        d.mkdir()
        runs.append(train_model({**_cfg(d), "seed": 7}))
    assert runs[0]["best_epoch"] == runs[1]["best_epoch"]
    assert runs[0]["test"]["confusion_matrix"] == runs[1]["test"]["confusion_matrix"]


def test_early_stopping_stops_before_max_epochs(tmp_path):
    from sns_audio.train import train_model

    res = train_model({**_cfg(tmp_path), "max_epochs": 200, "patience": 3})
    assert res["epochs_run"] < 200 and res["best_epoch"] <= res["epochs_run"]


def test_train_cnn_runs_on_tiny_logmel_data(tmp_path):
    from sns_audio.train import train_model

    rng = np.random.default_rng(1)
    d = {}
    for split, k in (("train", 60), ("val", 30), ("test", 30)):
        y = np.arange(k) % 3
        x = rng.normal(0, 1, size=(k, 32, 40)).astype(np.float32)
        x[y == 1, :8, :] += 2.0                               # class-dependent low-band energy
        x[y == 2, 24:, :] += 2.0
        d[f"X_{split}"], d[f"y_{split}"] = x, y
    np.savez(tmp_path / "mel.npz", **d)
    res = train_model(dict(features_path=str(tmp_path / "mel.npz"), model="cnn", out_dir=str(tmp_path / "m"),
                           tables_dir=str(tmp_path / "t"), figures_dir=str(tmp_path / "f"), max_epochs=15,
                           patience=15, batch_size=16, verbose=False))
    assert res["model"] == "cnn" and res["test"]["accuracy"] > 0.6
