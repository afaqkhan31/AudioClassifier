"""Compute and cache feature arrays for every clip in the manifest -> data/features/.   Owner: Hamdan

  python scripts/extract_all.py                      # all families (needs Hamna's modules)
  python scripts/extract_all.py --use time           # only what exists today
  python scripts/extract_all.py --mel                # log-mel arrays for the CNN
  python scripts/extract_all.py --quick              # 20 clips per class and split, for smoke tests

Output npz keys: X_train/y_train, X_val/y_val, X_test/y_test, feature_names, plus ids_<split>
(clip paths).  The split column of the manifest is used as is; nothing is re-split.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sns_audio import CLASSES, SR                         # noqa: E402
from sns_audio.features import extract_features, feature_names, log_mel   # noqa: E402

SPLITS = ("train", "val", "test")


def read_manifest(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def select(rows, per_class=None):
    """Rows grouped by split, optionally capped per (split, class)."""
    out = {s: [] for s in SPLITS}
    seen = {}
    for r in rows:
        s = r["split"]
        if s not in out:
            raise ValueError(f"unknown split '{s}' in manifest")
        if per_class:
            k = (s, r["label"])
            if seen.get(k, 0) >= per_class:
                continue
            seen[k] = seen.get(k, 0) + 1
        out[s].append(r)
    return out


def build(rows, use, mel, root=ROOT, verbose=True):
    import soundfile as sf
    arrays = {}
    for split, rs in select(rows).items() if isinstance(rows, list) else rows.items():
        X, y = [], []
        for i, r in enumerate(rs):
            x, sr = sf.read(Path(root) / r["clip_path"], dtype="float32")
            if sr != SR:
                raise ValueError(f"{r['clip_path']}: sample rate {sr}, expected {SR}")
            X.append(log_mel(x, SR) if mel else extract_features(x, SR, use=use))
            y.append(CLASSES.index(r["label"]))
            if verbose and (i + 1) % 500 == 0:
                print(f"  {split}: {i + 1}/{len(rs)}")
        arrays[f"X_{split}"] = np.stack(X).astype(np.float32) if X else np.zeros((0, 0), np.float32)
        arrays[f"y_{split}"] = np.array(y, dtype=np.int64)
        arrays[f"ids_{split}"] = np.array([r["clip_path"] for r in rs])
    return arrays


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--use", nargs="+", default=None, help="families: time spectral mfcc pitch (default all)")
    ap.add_argument("--mel", action="store_true", help="log-mel arrays (N, n_mels, T) for the CNN")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()

    rows = read_manifest(ROOT / a.manifest)
    sel = select(rows, per_class=20 if a.quick else None)
    tag = "logmel" if a.mel else ("features" if not a.use else "features_" + "_".join(a.use))
    out = ROOT / (a.out or f"data/features/{tag}{'_quick' if a.quick else ''}.npz")
    print(f"{sum(len(v) for v in sel.values())} clips -> {out.name}")
    arrays = build(sel, a.use, a.mel)
    if not a.mel:
        arrays["feature_names"] = np.array(feature_names(a.use))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, **arrays)
    for s in SPLITS:
        print(f"  {s}: X{arrays[f'X_{s}'].shape}  classes {np.bincount(arrays[f'y_{s}'], minlength=3).tolist()}")


if __name__ == "__main__":
    main()
