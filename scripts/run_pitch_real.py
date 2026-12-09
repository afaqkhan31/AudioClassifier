"""Pitch methods on real clips: which one should feed the features?   Owner: Hamna

  python scripts/run_pitch_real.py --per-class 50
Runs the detectors on N test-split clips per class and saves
  results/figures/pitch_real_contours.png      f0 contours of one example clip per class
  results/figures/pitch_real_voiced_hist.png   voiced-ratio histograms by class
  results/tables/pitch_real_clips.csv          per method and class: voiced ratio, median f0, run time
  results/tables/pitch_real_decision.csv       3-class accuracy (nearest centroid, grouped 5-fold CV) on the
                                               7 pitch features computed with each method
"""
import argparse
import csv
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib                                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402

from run_pitch_benchmark import METHODS, run_method         # noqa: E402
from sns_audio import CLASSES, SR                           # noqa: E402
from sns_audio.io import load_audio                         # noqa: E402
from sns_audio.pitch import PITCH_FEATURE_NAMES, summarize_track   # noqa: E402


def pick(manifest, n, seed):
    """n test-split clips per class: list of (label, group_id, path)."""
    rng = np.random.default_rng(seed)
    rows = list(csv.DictReader(open(manifest, newline="")))
    out = []
    for c in CLASSES:
        pool = [r for r in rows if r["label"] == c and r["split"] == "test"]
        for i in rng.choice(len(pool), size=min(n, len(pool)), replace=False):
            out.append((c, pool[i]["group_id"], pool[i]["clip_path"]))
    return out


def grouped_cv_accuracy(X, y, groups, k=5, seed=0):
    """Nearest-centroid accuracy with z-scored features; whole groups (recordings) go to one fold."""
    rng = np.random.default_rng(seed)
    ug = np.array(sorted(set(groups)))
    rng.shuffle(ug)
    fold_of = {g: i % k for i, g in enumerate(ug)}
    fold = np.array([fold_of[g] for g in groups])
    correct = 0
    for f in range(k):
        tr, te = fold != f, fold == f
        mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-9
        Z = (X - mu) / sd
        cent = np.stack([Z[tr & (y == c)].mean(0) for c in range(len(CLASSES))])
        d = ((Z[te][:, None, :] - cent[None]) ** 2).sum(-1)
        correct += int((d.argmin(1) == y[te]).sum())
    return correct / len(y)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/processed/manifest.csv"))
    ap.add_argument("--root", default=str(ROOT), help="clip_path in the manifest is relative to this")
    ap.add_argument("--per-class", type=int, default=50)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    clips = pick(a.manifest, a.per_class, a.seed)
    y = np.array([CLASSES.index(c) for c, _, _ in clips])
    groups = [g for _, g, _ in clips]
    waves = [load_audio(Path(a.root) / p, SR).astype(np.float64) for _, _, p in clips]
    print(f"{len(clips)} clips ({a.per_class} per class)")

    feats = {m: np.zeros((len(clips), len(PITCH_FEATURE_NAMES))) for m in METHODS}
    runtime = {m: 0.0 for m in METHODS}
    tracks = {}
    for m in METHODS:
        for i, x in enumerate(waves):
            t0 = time.perf_counter()
            f0, voiced, _ = run_method(x, m)
            runtime[m] += time.perf_counter() - t0
            feats[m][i] = summarize_track(f0, voiced)
            tracks[m, i] = (f0, voiced)
        print("done", m)

    tabdir, figdir = ROOT / "results/tables", ROOT / "results/figures"
    tabdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    # table 1: per method and class
    vr = PITCH_FEATURE_NAMES.index("voiced_ratio")
    med = PITCH_FEATURE_NAMES.index("f0_median")
    with open(tabdir / "pitch_real_clips.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "class", "n_clips", "voiced_ratio_mean", "voiced_ratio_std",
                    "f0_median_hz_mean", "ms_per_clip"])
        for m in METHODS:
            for ci, c in enumerate(CLASSES):
                s = feats[m][y == ci]
                w.writerow([m, c, len(s), f"{s[:, vr].mean():.3f}", f"{s[:, vr].std():.3f}",
                            f"{s[:, med].mean():.1f}", f"{1000 * runtime[m] / len(clips):.1f}"])

    # table 2: which method gives the most useful features?
    acc = {m: grouped_cv_accuracy(feats[m], y, groups) for m in METHODS}
    with open(tabdir / "pitch_real_decision.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["method", "cv_accuracy_3class", "ms_per_clip"])
        for m in METHODS:
            w.writerow([m, f"{acc[m]:.3f}", f"{1000 * runtime[m] / len(clips):.1f}"])
    for m in METHODS:
        means = [feats[m][y == ci][:, vr].mean() for ci in range(3)]
        print(f"{m:9s} voiced ratio speech/music/noise = " + " / ".join(f"{v:.2f}" for v in means)
              + f"   3-class acc = {acc[m]:.3f}   {1000 * runtime[m] / len(clips):.0f} ms/clip")

    # figure: voiced-ratio histograms
    fig, axs = plt.subplots(2, 3, figsize=(10, 5), sharex=True)
    for ax, m in zip(axs.ravel(), METHODS):
        for ci, c in enumerate(CLASSES):
            ax.hist(feats[m][y == ci][:, vr], bins=np.linspace(0, 1, 11), alpha=0.55, label=c)
        ax.set_title(m, fontsize=10)
        ax.grid(alpha=0.3)
    axs[0, 0].legend(fontsize=8)
    for ax in axs[1]:
        ax.set_xlabel("voiced-frame ratio")
    for ax in axs[:, 0]:
        ax.set_ylabel("clips")
    fig.suptitle(f"Voiced-frame ratio by class ({a.per_class} test clips per class)")
    fig.tight_layout()
    fig.savefig(figdir / "pitch_real_voiced_hist.png", dpi=150)
    plt.close(fig)

    # figure: f0 contours of one example clip per class (the clip with median voiced ratio under YIN)
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.6), sharey=True)
    for ci, (ax, c) in enumerate(zip(axs, CLASSES)):
        idx = np.where(y == ci)[0]
        order = idx[np.argsort(feats["yin"][idx, vr])]
        i = order[len(order) // 2]
        for m, st in zip(METHODS, ["o", "s", "^", "d", "v", "x"]):
            f0, voiced = tracks[m, i]
            t = (np.arange(len(f0)) * 160 + (0 if m == "pyin" else 320)) / SR
            ax.plot(t[voiced], f0[voiced], st, ms=2.5, label=m)
        ax.set(title=f"{c}: {Path(clips[i][2]).name}", xlabel="time (s)", ylim=(40, 1000))
        ax.set_yscale("log")
        ax.grid(alpha=0.3, which="both")
    axs[0].set_ylabel("f0 (Hz)")
    axs[0].legend(fontsize=7, markerscale=2)
    fig.tight_layout()
    fig.savefig(figdir / "pitch_real_contours.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    main()
