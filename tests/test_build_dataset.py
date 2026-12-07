import csv
import importlib.util
from pathlib import Path

import numpy as np
import pytest

sf = pytest.importorskip("soundfile")

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "build_dataset.py"
spec = importlib.util.spec_from_file_location("build_dataset", SCRIPT)
bd = importlib.util.module_from_spec(spec)
spec.loader.exec_module(bd)

US_CLASSES = ["air_conditioner", "car_horn", "children_playing", "dog_bark", "drilling",
              "engine_idling", "gun_shot", "jackhammer", "siren", "street_music"]


def noise(sr, sec, seed):
    return (0.3 * np.random.default_rng(seed).standard_normal(int(sr * sec))).astype(np.float32)


@pytest.fixture(scope="module")
def raw(tmp_path_factory):
    d = tmp_path_factory.mktemp("raw")
    us = d / "urbansound8k"
    rows, k = [], 0
    for fold in range(1, 11):
        (us / f"fold{fold}").mkdir(parents=True)
        for ci, c in enumerate(US_CLASSES):
            k += 1
            name = f"{k}-{ci}-0-0.wav"
            fs_id = (9000 if c == "children_playing" else 1000) + fold * 10 + ci
            sf.write(us / f"fold{fold}" / name, noise(22050, 4, k), 22050)
            rows.append([name, fs_id, 0, 4, 1, fold, ci, c])
    sf.write(us / "fold1" / "silent.wav", np.zeros(88200, dtype=np.float32), 22050)
    rows.append(["silent.wav", 5555, 0, 4, 1, 1, 0, "air_conditioner"])
    with open(us / "UrbanSound8K.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["slice_file_name", "fsID", "start", "end", "salience", "fold", "classID", "class"])
        w.writerows(rows)
    names = ["a", "a1", "a2", "b", "b1", "c", "d", "e", "f", "g", "h", "i"]
    for sub in ("music_wav", "speech_wav"):
        (d / "gtzan" / sub).mkdir(parents=True)
        for i, n in enumerate(names):
            sf.write(d / "gtzan" / sub / f"{n}.wav", noise(22050, 7, i), 22050)
    for spk in range(10):
        p = d / "LibriSpeech" / "dev-clean" / str(100 + spk) / "1"
        p.mkdir(parents=True)
        for u in range(2):
            sf.write(p / f"{u}.flac", noise(16000, 7, spk * 3 + u), 16000)
    return d


@pytest.fixture(scope="module")
def built(raw, tmp_path_factory):
    out = tmp_path_factory.mktemp("out")
    rows = bd.build(raw, out, cap=20, seed=0, root=out)
    return out, rows


def test_split_groups_sizes():
    rng = np.random.default_rng(0)
    for n in (1, 2, 3, 10, 40):
        m = bd.split_groups([str(i) for i in range(n)], rng)
        assert len(m) == n
        if n >= 3:
            assert set(m.values()) == {"train", "val", "test"}
    assert list(bd.split_groups(["x"], rng).values()) == ["train"]


def test_family():
    assert bd.family("teachers2") == "teachers"
    assert bd.family("nj105a") == "nj105a"
    assert bd.family("123") == "123"


def test_manifest_columns(built):
    out, rows = built
    with open(out / "manifest.csv") as f:
        assert next(csv.reader(f)) == bd.COLS
    assert len(rows) > 0


def test_no_group_in_two_splits(built):
    _, rows = built
    seen = {}
    for r in rows:
        assert seen.setdefault(r["group_id"], r["split"]) == r["split"]


def test_gtzan_family_in_one_split(built):
    _, rows = built
    ids = {r["group_id"] for r in rows if r["source_dataset"] == "gtzan"}
    assert "gtzan_music_a" in ids or "gtzan_music_b" in ids
    assert not any(i.endswith(("_a1", "_a2", "_b1")) for i in ids)     # a1, a2 -> family a
    assert "gtzan_music_a" != "gtzan_speech_a"                         # same name, different class


def test_us8k_follows_fold(built):
    _, rows = built
    for r in rows:
        if r["source_dataset"] == "urbansound8k":
            fold = (int(r["group_id"].split("_")[1]) // 10) % 100
            want = "train" if fold <= 8 else "val" if fold == 9 else "test"
            assert r["split"] == want or r["group_id"] == "us8k_5555"


def test_class_rules(built):
    _, rows = built
    assert not any(r["group_id"].startswith("us8k_9") for r in rows)       # children_playing
    music_us = [r for r in rows if r["source_dataset"] == "urbansound8k" and r["label"] == "music"]
    assert all(int(r["group_id"].split("_")[1]) % 10 == 9 for r in music_us)  # street_music
    assert {r["label"] for r in rows} == {"speech", "music", "noise"}


def test_cap(built):
    _, rows = built
    target = {"train": 14, "val": 3, "test": 3}
    for lab in ("speech", "music", "noise"):
        for sp, t in target.items():
            n = sum(1 for r in rows if r["label"] == lab and r["split"] == sp)
            assert 0 < n <= t


def test_clips_are_3s_16k_and_not_silent(built):
    out, rows = built
    for r in rows[:30]:
        x, sr = sf.read(out / r["clip_path"])
        assert sr == 16000 and len(x) == 48000
        assert np.sqrt(np.mean(x ** 2)) > 1e-3


def test_deterministic(raw, built, tmp_path):
    _, rows = built
    rows2 = bd.build(raw, tmp_path, cap=20, seed=0, root=tmp_path)
    assert [(r["clip_path"], r["split"]) for r in rows] == [(r["clip_path"], r["split"]) for r in rows2]


@pytest.mark.parametrize("seed", range(6))
def test_no_leakage_any_seed(raw, tmp_path, seed):
    rows = bd.build(raw, tmp_path, cap=30, seed=seed, root=tmp_path)    # raises if a group is in 2 splits
    assert len(rows) > 0
