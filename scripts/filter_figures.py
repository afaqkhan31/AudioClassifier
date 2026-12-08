"""Filter study figures -> results/figures + results/tables.   Owner: Afaq

  python scripts/filter_figures.py
Fig 1: frequency response of the filters.  Fig 2: clip spectra before / after preprocess.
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
from scipy.signal import butter, sosfreqz, welch            # noqa: E402

from sns_audio import CLASSES, SR                           # noqa: E402
from sns_audio.filters import preprocess                    # noqa: E402
from sns_audio.timefeat import time_features, TIME_FEATURE_NAMES  # noqa: E402


def response(kind, wn, order, sr=SR):
    """Magnitude in dB of the filter run forward + backward (filtfilt): |H|^2."""
    sos = butter(order, wn, btype=kind, fs=sr, output="sos")
    f, h = sosfreqz(sos, worN=4096, fs=sr)
    return f, 40 * np.log10(np.maximum(np.abs(h), 1e-8))


def fig_response(path):
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for kind, wn, lab in (("lowpass", 3000, "low-pass 3 kHz"),
                          ("highpass", 500, "high-pass 500 Hz"),
                          ("bandpass", [300, 3400], "band-pass 300-3400 Hz")):
        f, d = response(kind, wn, 4)
        ax[0].plot(f, d, label=lab)
    ax[0].set(title="Filters, order 4", xlabel="frequency (Hz)", ylabel="gain (dB)", ylim=(-80, 5))
    for n in (2, 4, 8):
        f, d = response("lowpass", 3000, n)
        ax[1].plot(f, d, label=f"order {n}")
    ax[1].set(title="Low-pass 3 kHz, effect of order", xlabel="frequency (Hz)", ylim=(-80, 5))
    for a in ax:
        a.axhline(-6, color="gray", ls=":", lw=1)       # -3 dB per pass, -6 dB after filtfilt
        a.grid(alpha=0.3)
        a.legend(fontsize=8)
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=150)
    plt.close()


def first_clips(manifest, root):
    """First test clip of each class."""
    import soundfile as sf
    out = {}
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and r["label"] not in out:
                out[r["label"]] = sf.read(Path(root) / r["clip_path"], dtype="float32")[0]
    return out


def fig_effect(clips, path):
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8), sharey=True)
    for a, lab in zip(ax, CLASSES):
        x = clips[lab]
        for sig, name in ((x, "original"), (preprocess(x, SR), "preprocessed")):
            f, p = welch(sig, SR, nperseg=1024)
            a.semilogx(f[1:], 10 * np.log10(p[1:] + 1e-12), label=name)
        a.set(title=lab, xlabel="frequency (Hz)")
        a.grid(alpha=0.3)
    ax[0].set_ylabel("PSD (dB)")
    ax[0].legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def table_effect(manifest, root, path, per_class=100):
    """Mean time features per class, before and after preprocess."""
    import soundfile as sf
    got = {k: [] for k in CLASSES}
    with open(manifest, newline="") as f:
        for r in csv.DictReader(f):
            if r["split"] == "test" and len(got[r["label"]]) < per_class:
                got[r["label"]].append(sf.read(Path(root) / r["clip_path"], dtype="float32")[0])
    rows = []
    for lab, xs in got.items():
        a = np.mean([time_features(x, SR) for x in xs], axis=0)
        b = np.mean([time_features(preprocess(x, SR), SR) for x in xs], axis=0)
        for i, n in enumerate(TIME_FEATURE_NAMES):
            rows.append(dict(cls=lab, feature=n, before=float(a[i]), after=float(b[i])))
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/processed/manifest.csv")
    a = ap.parse_args()
    fig_response(ROOT / "results/figures/filter_response.png")
    print("saved filter_response.png")
    man = ROOT / a.manifest
    if man.exists():
        fig_effect(first_clips(man, ROOT), ROOT / "results/figures/filter_effect.png")
        table_effect(man, ROOT, ROOT / "results/tables/filter_effect.csv")
        print("saved filter_effect.png and filter_effect.csv")
    else:
        print("no manifest, skipped the clip figures")


if __name__ == "__main__":
    main()
