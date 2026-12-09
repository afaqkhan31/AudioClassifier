"""Pitch benchmark on synthetic signals with known f0   Owner: Hamna

  python scripts/run_pitch_benchmark.py
Four detectors (ACF, AMDF, cepstrum, YIN; plus YIN with threshold 0.35) and librosa.pyin as the reference, on sines, 5-harmonic tones and
chirps at 100-880 Hz, with AWGN at SNR = inf, 20, 10, 5, 0 dB. Unvoiced truth = white-noise clips.
Metrics: RMSE in cents (non-gross frames), gross-pitch-error rate (> 20 % off, or missed), voiced/unvoiced
balanced accuracy and run time. Output: results/tables/pitch_benchmark_synthetic.csv and
results/figures/pitch_benchmark_snr.png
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
from sns_audio.noise import add_awgn                        # noqa: E402
from sns_audio.pitch import track_pitch                     # noqa: E402

F0S = [100, 150, 220, 440, 880]
KINDS = ["sine", "harmonic", "chirp"]
SNRS = [np.inf, 20, 10, 5, 0]
METHODS = ["acf", "amdf", "cepstrum", "yin", "yin_loose", "pyin"]
FRAME, HOP = 640, 160                                       # 40 ms / 10 ms
SECONDS = 1.0


def make_signal(kind, f0, sr=SR, seconds=SECONDS):
    """Return (signal, f0_at(t) function). The chirp glides from f0 to 1.1 * f0."""
    t = np.arange(int(sr * seconds)) / sr
    if kind == "sine":
        return np.sin(2 * np.pi * f0 * t), lambda tt: np.full_like(tt, f0, dtype=float)
    if kind == "harmonic":
        x = sum(np.sin(2 * np.pi * h * f0 * t) / h for h in range(1, 6))
        return x / np.abs(x).max(), lambda tt: np.full_like(tt, f0, dtype=float)
    k = 0.1 * f0 / seconds
    return np.sin(2 * np.pi * (f0 * t + 0.5 * k * t ** 2)), lambda tt: f0 + k * tt


def run_method(x, method, sr=SR):
    """Return (f0 per frame, voiced per frame, frame centre times)."""
    if method == "pyin":
        import librosa
        f0, vf, _ = librosa.pyin(x, fmin=50, fmax=1000, sr=sr, frame_length=2048, hop_length=HOP)
        voiced = vf & np.isfinite(f0)
        centres = np.arange(len(f0)) * HOP / sr
        return np.nan_to_num(f0), voiced, centres
    f0, voiced, _ = track_pitch(x, sr, method=method)
    centres = (np.arange(len(f0)) * HOP + FRAME / 2) / sr
    return f0, voiced, centres


def score(f0, voiced, centres, f0_true):
    """Frame counts for one clip: (n_frames, n_gross, cents errors of fine frames, n_voiced_found)."""
    truth = f0_true(centres)
    ok = voiced & (f0 > 0)
    rel = np.abs(f0 - truth) / truth
    gross = ~ok | (rel > 0.2)
    fine = ok & ~gross
    cents = 1200 * np.log2(f0[fine] / truth[fine])
    return len(f0), int(gross.sum()), cents, int(ok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=3, help="noise realisations per noisy condition")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-pyin", action="store_true")
    a = ap.parse_args()
    methods = [m for m in METHODS if not (a.no_pyin and m == "pyin")]
    rng = np.random.default_rng(a.seed)

    # false-voiced rate on white noise (truth: unvoiced), measured once per method
    noise_clips = [np.random.default_rng(100 + i).standard_normal(int(SR * SECONDS)) * 0.3 for i in range(5)]
    false_voiced = {}
    for m in methods:
        n_f = n_v = 0
        for x in noise_clips:
            _, v, _ = run_method(x, m)
            n_f, n_v = n_f + len(v), n_v + int(v.sum())
        false_voiced[m] = n_v / n_f

    # collect frame counts per (method, kind, snr), then pool them
    stats = {}
    for m in methods:
        for snr in SNRS:
            for kind in KINDS:
                st = {"frames": 0, "gross": 0, "found": 0, "cents": [], "time": 0.0, "clips": 0}
                for f0 in F0S:
                    clean, f0_true = make_signal(kind, f0)
                    for _ in range(1 if np.isinf(snr) else a.reps):
                        x = clean if np.isinf(snr) else add_awgn(clean, snr, rng)
                        t0 = time.perf_counter()
                        f, v, c = run_method(x, m)
                        st["time"] += time.perf_counter() - t0
                        nf, ng, ce, nv = score(f, v, c, f0_true)
                        st["frames"] += nf
                        st["gross"] += ng
                        st["found"] += nv
                        st["cents"].append(ce)
                        st["clips"] += 1
                stats[m, kind, snr] = st

    def row(m, kind, snr, sts):
        frames = sum(s["frames"] for s in sts)
        cents = np.concatenate([np.concatenate(s["cents"]) for s in sts])
        found = sum(s["found"] for s in sts)
        return {
            "method": m, "signal": kind, "snr_db": "inf" if np.isinf(snr) else int(snr),
            "rmse_cents": float(np.sqrt(np.mean(cents ** 2))) if len(cents) else float("nan"),
            "gross_error_rate": sum(s["gross"] for s in sts) / frames,
            "vuv_balanced_acc": 0.5 * (found / frames + (1 - false_voiced[m])),
            "ms_per_1s_clip": 1000 * sum(s["time"] for s in sts) / sum(s["clips"] for s in sts),
        }

    rows = []
    for m in methods:
        for snr in SNRS:
            rows.append(row(m, "all", snr, [stats[m, k, snr] for k in KINDS]))
            for kind in KINDS:
                rows.append(row(m, kind, snr, [stats[m, kind, snr]]))
    for r in rows:
        if r["signal"] == "all":
            print(f"{r['method']:9s} snr={r['snr_db']!s:>3}  rmse={r['rmse_cents']:7.1f} cents  "
                  f"gross={r['gross_error_rate']:.3f}  vuv={r['vuv_balanced_acc']:.3f}  "
                  f"{r['ms_per_1s_clip']:.1f} ms")
    print("false-voiced rate on white noise:", {m: round(v, 3) for m, v in false_voiced.items()})

    tabdir, figdir = ROOT / "results/tables", ROOT / "results/figures"
    tabdir.mkdir(parents=True, exist_ok=True)
    figdir.mkdir(parents=True, exist_ok=True)
    with open(tabdir / "pitch_benchmark_synthetic.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        for r in rows:
            w.writerow({k: (f"{v:.4f}" if isinstance(v, float) else v) for k, v in r.items()})

    # figure: error vs SNR, one line per method
    labels = ["clean" if s == np.inf else str(int(s)) for s in SNRS]
    xs = np.arange(len(labels))
    fig, axs = plt.subplots(1, 2, figsize=(10, 3.8))
    for m, style in zip(methods, ["o-", "s-", "^-", "d-", "v-", "k--"]):
        sub = [r for r in rows if r["method"] == m and r["signal"] == "all"]
        axs[0].plot(xs, [100 * r["gross_error_rate"] for r in sub], style, label=m, ms=5)
        axs[1].plot(xs, [r["rmse_cents"] for r in sub], style, label=m, ms=5)
    for ax, yl in zip(axs, ["Gross pitch error rate (%)", "RMSE of fine frames (cents)"]):
        ax.set_xticks(xs)
        ax.set_xticklabels(labels)
        ax.set(xlabel="SNR (dB)", ylabel=yl)
        ax.grid(alpha=0.3)
    axs[0].legend(loc='center left', fontsize=8)
    fig.suptitle("Pitch detectors on synthetic signals with AWGN (lower is better)")
    fig.tight_layout()
    fig.savefig(figdir / "pitch_benchmark_snr.png", dpi=150)
    plt.close(fig)
    print("saved", tabdir / "pitch_benchmark_synthetic.csv")


if __name__ == "__main__":
    main()
