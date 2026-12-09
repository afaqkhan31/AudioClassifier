"""Check pitch_shift against known targets and against librosa.effects.pitch_shift   Owner: Hamna

  python scripts/pitch_shift_check.py
  python scripts/pitch_shift_check.py --save-wavs     # also writes data/samples/shift_*.wav to listen to
Table : results/tables/pitch_shift_accuracy.csv   (our YIN measures the f0 of the shifted tones / a speech clip)
Figure: results/figures/pitch_shift_check.png     (spectrograms: original, ours, librosa; measured vs target f0)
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

from sns_audio import SR                                    # noqa: E402
from sns_audio.io import load_audio                         # noqa: E402
from sns_audio.pitch import pitch_shift, track_pitch        # noqa: E402

SHIFTS = [-12, -5, 3, 7, 12]


def tone(f0, harmonics, seconds=2.0):
    t = np.arange(int(SR * seconds)) / SR
    x = sum(np.sin(2 * np.pi * h * f0 * t) / h for h in range(1, harmonics + 1))
    return (x / np.abs(x).max()).astype(np.float32)


def median_f0(x):
    f0, voiced, _ = track_pitch(x, SR)                      # our own YIN tracker
    return float(np.median(f0[voiced])) if voiced.any() else float("nan")


def median_ratio(x_orig, x_shift):
    """Median over frames (voiced in both) of f0_shifted / f0_original: the frequency ratio really applied."""
    f1, v1, _ = track_pitch(x_orig, SR)
    f2, v2, _ = track_pitch(x_shift, SR)
    both = v1 & v2
    return float(np.median(f2[both] / f1[both])) if both.any() else float("nan")


def librosa_shift(x, st):
    import librosa
    return librosa.effects.pitch_shift(x, sr=SR, n_steps=st)


def find_speech_clip(manifest, root):
    """First test-split speech clip that is clearly voiced (so its f0 can be measured)."""
    for r in csv.DictReader(open(manifest, newline="")):
        if r["label"] == "speech" and r["split"] == "test":
            x = load_audio(Path(root) / r["clip_path"], SR)
            f0, voiced, _ = track_pitch(x, SR)
            if voiced.mean() > 0.4:
                return r["clip_path"], x
    raise SystemExit("no voiced speech clip found")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(ROOT / "data/processed/manifest.csv"))
    ap.add_argument("--root", default=str(ROOT), help="clip_path in the manifest is relative to this")
    ap.add_argument("--st", type=float, default=4.0, help="semitones for the speech spectrograms")
    ap.add_argument("--save-wavs", action="store_true")
    a = ap.parse_args()

    tabdir, figdir = ROOT / "results/tables", ROOT / "results/figures"
    tabdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)

    rows = []
    # 1. tones: 220 Hz sine and 5-harmonic tone, known targets
    for name, x in [("sine 220 Hz", tone(220, 1)), ("harmonic 220 Hz", tone(220, 5))]:
        f_orig = median_f0(x)
        for st in SHIFTS:
            target = f_orig * 2 ** (st / 12)
            t0 = time.perf_counter()
            ours = median_f0(pitch_shift(x, SR, st))
            t_ours = time.perf_counter() - t0
            t0 = time.perf_counter()
            ref = median_f0(librosa_shift(x, st))
            t_ref = time.perf_counter() - t0
            rows.append([name, st, f"{target:.2f}", f"{ours:.2f}", f"{100 * (ours / target - 1):+.2f}",
                         f"{ref:.2f}", f"{100 * (ref / target - 1):+.2f}",
                         f"{1000 * t_ours:.0f}", f"{1000 * t_ref:.0f}"])
    # 2. a real speech clip
    path, sp = find_speech_clip(a.manifest, a.root)
    f_orig = median_f0(sp)
    sp_ours, sp_ref = pitch_shift(sp, SR, a.st), librosa_shift(sp, a.st)
    target = f_orig * 2 ** (a.st / 12)
    o = f_orig * median_ratio(sp, sp_ours)                  # speech glides, so compare frame by frame
    r = f_orig * median_ratio(sp, sp_ref)
    rows.append([f"speech ({Path(path).name})", a.st, f"{target:.2f}", f"{o:.2f}", f"{100 * (o / target - 1):+.2f}",
                 f"{r:.2f}", f"{100 * (r / target - 1):+.2f}", "", ""])

    header = ["signal", "semitones", "target_f0_hz", "ours_f0_hz", "ours_err_pct", "librosa_f0_hz",
              "librosa_err_pct", "ours_ms", "librosa_ms"]
    with open(tabdir / "pitch_shift_accuracy.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    for row in rows:
        print("  ".join(str(c) for c in row))

    # figure: spectrograms of the speech clip + measured vs target f0 of the tones
    fig = plt.figure(figsize=(11, 6))
    gs = fig.add_gridspec(2, 3)
    for k, (title, sig) in enumerate([("original", sp), (f"ours, +{a.st:g} st", sp_ours),
                                      (f"librosa, +{a.st:g} st", sp_ref)]):
        ax = fig.add_subplot(gs[0, k])
        ax.specgram(sig, NFFT=512, Fs=SR, noverlap=384, cmap="magma", vmin=-110)
        ax.set(title=title, xlabel="time (s)", ylim=(0, 4000))
        if k == 0:
            ax.set_ylabel("frequency (Hz)")
    ax = fig.add_subplot(gs[1, :])
    tone_rows = [r for r in rows if r[0].startswith(("sine", "harmonic"))]
    for name, mk in [("sine 220 Hz", "o"), ("harmonic 220 Hz", "s")]:
        sub = [r for r in tone_rows if r[0] == name]
        ax.plot([float(r[1]) for r in sub], [float(r[3]) for r in sub], mk, label=f"ours, {name}")
        ax.plot([float(r[1]) for r in sub], [float(r[5]) for r in sub], mk, mfc="none", ms=9,
                label=f"librosa, {name}")
    xs = np.linspace(-13, 13, 100)
    ax.plot(xs, 220 * 2 ** (xs / 12), "k--", lw=1, label="target")
    ax.set(xlabel="shift (semitones)", ylabel="measured f0 (Hz)", yscale="log",
           title="f0 after shifting (measured with our YIN)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, ncol=3)
    fig.tight_layout()
    fig.savefig(figdir / "pitch_shift_check.png", dpi=150)
    plt.close(fig)

    if a.save_wavs:
        import soundfile as sf
        out = ROOT / "data/samples"
        out.mkdir(parents=True, exist_ok=True)
        for name, sig in [("original", sp), ("ours", sp_ours), ("librosa", sp_ref)]:
            sf.write(out / f"shift_{name}.wav", sig, SR)
        print("wrote", out)


if __name__ == "__main__":
    main()
