"""Train, ablate, compare and pick the final model.   Owner: Hamdan

Needs the cached features from scripts/extract_all.py:
    python scripts/extract_all.py            -> data/features/features.npz   (all families)
    python scripts/extract_all.py --mel      -> data/features/logmel.npz     (CNN input)
    python scripts/extract_all.py --augment 1 --use time spectral mfcc pitch   (optional, noise-robust MLP)

Then:
    python scripts/run_experiments.py                 # everything (ablation x3 seeds, MLP, CNN, selection)
    python scripts/run_experiments.py --skip-cnn      # MLP + ablation only
    python scripts/run_experiments.py --quick         # 1 seed, few epochs (smoke test)

Outputs
    results/tables/ablation_runs.csv, ablation_summary.csv, model_comparison.csv
    results/tables/<model>_best_{history.csv,metrics.json}, results/figures/<model>_best_confusion_test.png
    results/figures/ablation.png
    models/best.pt   <- winner by VALIDATION macro-F1 (test is only reported, never used to choose)
"""
import argparse
import csv
import shutil
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from sns_audio.train import train_model        # noqa: E402

FAMILIES = ("time", "spectral", "mfcc", "pitch")


def ablation_sets():
    """Cumulative sets (time-only ... all) and leave-one-family-out sets."""
    sets = []
    for k in range(1, len(FAMILIES) + 1):
        fams = FAMILIES[:k]
        sets.append(("+".join(fams) if k > 1 else "time only", "cumulative", fams))
    for f in FAMILIES:
        sets.append((f"all minus {f}", "leave-one-out", tuple(x for x in FAMILIES if x != f)))
    return sets


def subset_npz(src, fams, dst):
    """Write an npz with only the columns of the chosen families (same rows, same splits)."""
    d = np.load(src, allow_pickle=True)
    names = [str(n) for n in d["feature_names"]]
    cols = [i for i, n in enumerate(names) if n.split(".")[0] in fams]
    out = {k: d[k] for k in d.files if k != "feature_names" and not k.startswith("X_")}
    for s in ("train", "val", "test"):
        out[f"X_{s}"] = d[f"X_{s}"][:, cols]
    out["feature_names"] = np.array([names[i] for i in cols])
    np.savez_compressed(dst, **out)
    return len(cols)


def quiet_train(cfg):
    """One training run whose files go to a scratch directory; returns the summary dict."""
    with tempfile.TemporaryDirectory() as tmp:
        return train_model({**cfg, "out_dir": tmp, "tables_dir": tmp, "figures_dir": tmp, "verbose": False})


def row(name, kind, seed, n_feat, r):
    return dict(set=name, kind=kind, seed=seed, n_features=n_feat,
                val_acc=r["val"]["accuracy"], val_macro_f1=r["val"]["macro_f1"],
                test_acc=r["test"]["accuracy"], test_macro_f1=r["test"]["macro_f1"], best_epoch=r["best_epoch"])


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarise(runs):
    out = []
    for name in dict.fromkeys(r["set"] for r in runs):
        rs = [r for r in runs if r["set"] == name]
        s = dict(set=name, kind=rs[0]["kind"], n_features=rs[0]["n_features"], n_seeds=len(rs))
        for m in ("val_acc", "test_acc", "test_macro_f1"):
            v = np.array([r[m] for r in rs])
            s[m + "_mean"], s[m + "_std"] = float(v.mean()), float(v.std())
        out.append(s)
    return out


def plot_ablation(summary, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(8, 4.2))
    labels = [s["set"] for s in summary]
    ax.barh(range(len(summary)), [s["test_acc_mean"] for s in summary], xerr=[s["test_acc_std"] for s in summary],
            color=["#4c78a8" if s["kind"] == "cumulative" else "#e39c4a" for s in summary], capsize=3)
    ax.set_yticks(range(len(summary)))
    ax.set_yticklabels(labels, fontsize=8)
    ax.invert_yaxis()
    ax.set_xlabel("test accuracy (mean +- std over seeds)")
    ax.set_xlim(0, 1.02)
    ax.grid(axis="x", alpha=0.3)
    ax.set_title("Feature ablation (blue: cumulative, orange: leave-one-family-out)")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=150)
    plt.close(fig)


def final_run(cfg, name, seeds):
    """Train every seed, keep the one with the best VALIDATION macro-F1 as models/<name>.pt (+ its tables)."""
    best = None
    for seed in seeds:
        r = quiet_train({**cfg, "seed": seed})
        key = (r["val"]["macro_f1"], r["val"]["accuracy"])
        print(f"   {name} seed {seed}: val F1 {key[0]:.3f}  test acc {r['test']['accuracy']:.3f}")
        if best is None or key > best[0]:
            best = (key, seed)
    seed = best[1]
    r = train_model({**cfg, "seed": seed, "checkpoint_name": f"{name}.pt", "out_dir": str(ROOT / "models"),
                     "tables_dir": str(ROOT / "results/tables"), "figures_dir": str(ROOT / "results/figures"),
                     "verbose": False})
    return seed, r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features/features.npz")
    ap.add_argument("--logmel", default="data/features/logmel.npz")
    ap.add_argument("--aug-features", default="data/features/features_aug.npz",
                    help="optional: features of the augmented training set (noise-robust MLP)")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--cnn-seeds", type=int, nargs="+", default=[42])
    ap.add_argument("--skip-cnn", action="store_true")
    ap.add_argument("--skip-ablation", action="store_true")
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()

    epochs, patience = (3, 2) if a.quick else (100, 10)
    seeds = a.seeds[:1] if a.quick else a.seeds
    feats = ROOT / a.features
    if not feats.exists():
        raise SystemExit(f"{feats} not found - run: python scripts/extract_all.py")
    mlp_cfg = dict(features_path=str(feats), model="mlp", max_epochs=epochs, patience=patience)

    # 1) ablation ------------------------------------------------------------------------------------------
    if not a.skip_ablation:
        print("== ablation ==")
        runs = []
        with tempfile.TemporaryDirectory() as tmp:
            for name, kind, fams in ablation_sets():
                path = Path(tmp) / "subset.npz"
                n_feat = subset_npz(feats, fams, path)
                for seed in seeds:
                    r = quiet_train({**mlp_cfg, "features_path": str(path), "seed": seed})
                    runs.append(row(name, kind, seed, n_feat, r))
                s = [x for x in runs if x["set"] == name]
                print(f"  {name:28s} ({n_feat:2d} feats)  test acc {np.mean([x['test_acc'] for x in s]):.3f}")
        write_csv(runs, ROOT / "results/tables/ablation_runs.csv")
        summary = summarise(runs)
        write_csv(summary, ROOT / "results/tables/ablation_summary.csv")
        plot_ablation(summary, ROOT / "results/figures/ablation.png")

    # 2) final models --------------------------------------------------------------------------------------
    print("== final models (seed chosen on validation) ==")
    cands = {}
    seed, r = final_run(mlp_cfg, "mlp_best", seeds)
    cands["mlp_best"] = (seed, r, "MLP, all features")
    if not a.skip_cnn:
        lm = ROOT / a.logmel
        if lm.exists():
            cnn_cfg = dict(features_path=str(lm), model="cnn", max_epochs=epochs if a.quick else 40,
                           patience=patience if a.quick else 8)
            seed, r = final_run(cnn_cfg, "cnn_best", a.cnn_seeds[:1] if a.quick else a.cnn_seeds)
            cands["cnn_best"] = (seed, r, "CNN, log-mel")
        else:
            print(f"  (no {lm.name}: run extract_all.py --mel to include the CNN)")
    aug = ROOT / a.aug_features
    aug_row = None
    if aug.exists():
        seed, r = final_run({**mlp_cfg, "features_path": str(aug)}, "mlp_aug_best", seeds)
        aug_row = ("mlp_aug_best", seed, r, "MLP, all features, noise-augmented training set")

    # 3) pick the winner by validation macro-F1 and publish it as models/best.pt ------------------------------
    winner = max(cands, key=lambda k: (cands[k][1]["val"]["macro_f1"], cands[k][1]["val"]["accuracy"]))
    shutil.copyfile(ROOT / "models" / f"{winner}.pt", ROOT / "models" / "best.pt")
    rows = []
    for k, (seed, r, desc) in cands.items():
        rows.append(dict(model=k, description=desc, seed=seed, n_params=r["n_params"], val_acc=r["val"]["accuracy"],
                         val_macro_f1=r["val"]["macro_f1"], test_acc=r["test"]["accuracy"],
                         test_macro_f1=r["test"]["macro_f1"], selected=(k == winner)))
    if aug_row:
        k, seed, r, desc = aug_row
        rows.append(dict(model=k, description=desc, seed=seed, n_params=r["n_params"], val_acc=r["val"]["accuracy"],
                         val_macro_f1=r["val"]["macro_f1"], test_acc=r["test"]["accuracy"],
                         test_macro_f1=r["test"]["macro_f1"], selected=False))
    write_csv(rows, ROOT / "results/tables/model_comparison.csv")
    print("\nmodel               val F1  test acc  test F1  params")
    for x in rows:
        print(f"{x['model']:18s}  {x['val_macro_f1']:.3f}   {x['test_acc']:.3f}    {x['test_macro_f1']:.3f}   "
              f"{x['n_params']}{'   <- models/best.pt' if x['selected'] else ''}")
    print("\nNext: python scripts/run_noise_experiments.py --model best")


if __name__ == "__main__":
    main()
