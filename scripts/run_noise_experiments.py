"""SNR sweeps for AWGN / Rayleigh / Nakagami-m  -> results/tables + results/figures.   Owner: Afaq

  python scripts/run_noise_experiments.py --model baseline   # stand-in classifier
  python scripts/run_noise_experiments.py --model best       # Hamdan's models/best.pt
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sns_audio import CLASSES, SR                          # noqa: E402
from sns_audio.noise import (add_awgn, add_nakagami_noise,  # noqa: E402
                             add_rayleigh_noise, apply_fading)
from sns_audio.timefeat import time_features               # noqa: E402

SNRS = [-5, 0, 5, 10, 15, 20, 30]

# name -> f(x, snr, rng)
CONDS = {
    "awgn": lambda x, s, r: add_awgn(x, s, r),
    "rayleigh": lambda x, s, r: add_rayleigh_noise(x, s, r),
    "nakagami_m0.5": lambda x, s, r: add_nakagami_noise(x, s, 0.5, r),
    "nakagami_m3": lambda x, s, r: add_nakagami_noise(x, s, 3.0, r),
    "fade_rayleigh": lambda x, s, r: apply_fading(x, "rayleigh", 1, s, r),
    "fade_nakagami_m3": lambda x, s, r: apply_fading(x, "nakagami", 3.0, s, r),
}


def load_split(manifest, split, per_class=None, root=ROOT):
    """Waveforms and int labels of one split."""
    import soundfile as sf
    X, y, seen = [], [], {}
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] != split:
                continue
            k = CLASSES.index(r["label"])
            if per_class and seen.get(k, 0) >= per_class:
                continue
            seen[k] = seen.get(k, 0) + 1
            x, _ = sf.read(Path(root) / r["clip_path"], dtype="float32")
            X.append(x)
            y.append(k)
    return X, np.array(y)


def make_baseline(manifest, root=ROOT):
    """Stand-in: nearest centroid on z-scored time features (fit on train)."""
    X, y = load_split(manifest, "train", root=root)
    F = np.array([time_features(x, SR) for x in X])
    mu, sd = F.mean(0), F.std(0) + 1e-9
    C = np.array([((F[y == k] - mu) / sd).mean(0) for k in range(len(CLASSES))])

    def predict(waves):
        G = (np.array([time_features(x, SR) for x in waves]) - mu) / sd
        return np.argmin(((G[:, None] - C[None]) ** 2).sum(-1), axis=1)
    return predict


def recalls(y, p):
    return [float(np.mean(p[y == k] == k)) for k in range(len(CLASSES))]


def sweep(predict, X, y, conds=CONDS, snrs=SNRS, seed=0):
    """One row per (condition, snr): accuracy + per-class recall."""
    rows = []
    p = predict(X)
    rows.append(dict(cond="clean", snr="inf", acc=float(np.mean(p == y)), **dict(zip(CLASSES, recalls(y, p)))))
    for ci, (name, f) in enumerate(conds.items()):
        for si, s in enumerate(snrs):
            rng = np.random.default_rng([seed, ci, si])
            p = predict([f(x, s, rng) for x in X])
            rows.append(dict(cond=name, snr=s, acc=float(np.mean(p == y)),
                             **dict(zip(CLASSES, recalls(y, p)))))
    return rows


def save_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def plot(rows, path, title):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    clean = rows[0]["acc"]
    plt.figure(figsize=(7, 4.5))
    for name in dict.fromkeys(r["cond"] for r in rows[1:]):
        rr = [r for r in rows if r["cond"] == name]
        plt.plot([r["snr"] for r in rr], [r["acc"] for r in rr], marker="o", label=name)
    plt.axhline(clean, color="gray", ls="--", label="clean")
    plt.xlabel("SNR (dB)")
    plt.ylabel("accuracy")
    plt.title(title)
    plt.ylim(0, 1.02)
    plt.grid(alpha=0.3)
    plt.legend(fontsize=8)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    ap.add_argument("--model", choices=["baseline", "best"], default="baseline")
    ap.add_argument("--per-class", type=int, default=None, help="limit test clips per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    man = ROOT / a.manifest
    if a.model == "best":
        from sns_audio.predict import load_model, predict_batch
        m = load_model()
        predict = lambda w: np.asarray(predict_batch(w, SR, m)[0])      # noqa: E731
    else:
        predict = make_baseline(man)
    X, y = load_split(man, "test", a.per_class)
    rows = sweep(predict, X, y, seed=a.seed)
    tag = a.model
    save_csv(rows, ROOT / f"results/tables/noise_sweep_{tag}.csv")
    plot(rows, ROOT / f"results/figures/noise_sweep_{tag}.png", f"Accuracy vs SNR ({tag})")
    print(f"test clips: {len(y)}   clean acc: {rows[0]['acc']:.3f}")
    for r in rows[1:]:
        if r["snr"] in (0, 10, 30):
            print(f"  {r['cond']:18s} snr {r['snr']:>3}  acc {r['acc']:.3f}")


if __name__ == "__main__":
    main()
