"""Check our MFCC against librosa on real clips -> results/figures + results/tables.   Owner: Hamna

  python scripts/mfcc_verify.py --n 5
Fig 1: the mel filterbank.  Fig 2: correlation with librosa for every coefficient.
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import matplotlib                                           # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                             # noqa: E402

from sns_audio import CLASSES, SR                           # noqa: E402
from sns_audio.framing import frame_signal                  # noqa: E402
from sns_audio.io import load_audio                         # noqa: E402
from sns_audio.mfcc import mel_filterbank, mfcc             # noqa: E402


def librosa_mfcc(x):
    """librosa MFCC with the same settings as ours (pre-emphasis done by hand, frames lined up)."""
    import librosa
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])
    y = np.concatenate([np.zeros(56), y])        # librosa centres the 400-sample window in 512
    return librosa.feature.mfcc(y=y, sr=SR, n_mfcc=13, n_fft=512, hop_length=160, win_length=400,
                                window=np.hamming(400), center=False, n_mels=40, fmin=0, fmax=8000,
                                htk=True, norm=None)


def coef_corr(x):
    """Correlation with librosa for MFCC 0..12 on the frames that are not (near) digital silence.

    In silent frames the mel energies are ~1e-10 and librosa's float32 round-off dominates the log,
    so those frames say nothing about the algorithm."""
    ours, ref = mfcc(x), librosa_mfcc(x)
    y = np.append(x[0], x[1:] - 0.97 * x[:-1])
    rms = np.sqrt(np.mean(frame_signal(y, 400, 160) ** 2, axis=1))
    T = min(ours.shape[1], ref.shape[1])
    keep = rms[:T] > 1e-3
    if keep.sum() < 10:
        return None
    return [np.corrcoef(ours[k, :T][keep], ref[k, :T][keep])[0, 1] for k in range(13)]


def pick_clips(manifest, root, n, seed):
    """n test-split clips per class, chosen with a fixed seed."""
    rng = np.random.default_rng(seed)
    rows = list(csv.DictReader(open(manifest, newline="")))
    paths = []
    for c in CLASSES:
        pool = [r["clip_path"] for r in rows if r["label"] == c and r["split"] == "test"]
        if not pool:
            pool = [r["clip_path"] for r in rows if r["label"] == c]
        idx = rng.choice(len(pool), size=min(n, len(pool)), replace=False)
        paths += [(c, root / pool[i]) for i in idx]
    return paths


def plot_filterbank(out):
    fb = mel_filterbank(SR, 512, 40)
    f = np.linspace(0, SR / 2, fb.shape[1])
    fig, ax = plt.subplots(figsize=(7, 3))
    for row in fb:
        ax.plot(f, row, lw=0.8)
    ax.set(xlabel="Frequency (Hz)", ylabel="Weight", title="Mel filterbank (40 triangular filters, 0-8 kHz)")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(out, dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/processed/manifest.csv"))
    ap.add_argument("--root", default=str(ROOT), help="clip_path in the manifest is relative to this")
    ap.add_argument("--n", type=int, default=5, help="clips per class")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    figdir, tabdir = ROOT / "results/figures", ROOT / "results/tables"
    figdir.mkdir(parents=True, exist_ok=True)
    tabdir.mkdir(parents=True, exist_ok=True)
    plot_filterbank(figdir / "mel_filterbank.png")

    # correlation per coefficient, per clip
    corr = []
    for label, path in pick_clips(a.manifest, Path(a.root), a.n, a.seed):
        c = coef_corr(load_audio(path, SR).astype(np.float64))
        if c is not None:
            corr.append(c)
    corr = np.nan_to_num(np.array(corr))
    mean, low = corr.mean(axis=0), corr.min(axis=0)

    with open(tabdir / "mfcc_vs_librosa.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["coefficient", "mean_corr", "min_corr"])
        for k in range(13):
            w.writerow([k, f"{mean[k]:.5f}", f"{low[k]:.5f}"])

    fig, ax = plt.subplots(figsize=(7, 3))
    ax.bar(range(13), mean, label="mean over clips")
    ax.plot(range(13), low, "ko", ms=4, label="worst clip")
    ax.set(xlabel="MFCC coefficient", ylabel="Correlation with librosa", ylim=(0.9, 1.002),
           title=f"Our MFCC vs librosa ({len(corr)} real clips)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(figdir / "mfcc_vs_librosa.png", dpi=150)
    plt.close(fig)
    print(f"{len(corr)} clips, min correlation {low.min():.5f}, mean {mean.mean():.5f}")


if __name__ == "__main__":
    main()
