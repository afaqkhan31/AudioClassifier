"""Build 3-class clips + data/processed/manifest.csv.  Owner: Afaq

Run from the repo root:
    python scripts/build_dataset.py --raw data/raw --out data/processed
manifest columns: clip_path, label, source_dataset, group_id, split
clip_path is relative to the repo root (forward slashes).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from sns_audio import CLASSES, CLIP_SECONDS, SR          # noqa: E402
from sns_audio.io import load_audio, make_clips            # noqa: E402

NOISE = {"air_conditioner", "car_horn", "dog_bark", "drilling",
         "engine_idling", "gun_shot", "jackhammer", "siren"}
FRAC = {"train": 0.70, "val": 0.15, "test": 0.15}
FOLD_SPLIT = {**{f: "train" for f in range(1, 9)}, 9: "val", 10: "test"}
COLS = ["clip_path", "label", "source_dataset", "group_id", "split"]


def rec(path, label, source, group, split, key):
    return dict(path=Path(path), label=label, source=source,
                group=group, split=split, key=key)


def split_groups(groups, rng):
    """Map each group id to train/val/test (about 70/15/15), by group, never by clip."""
    g = sorted(set(groups))
    rng.shuffle(g)
    n = len(g)
    ntr, nva = max(1, round(FRAC["train"] * n)), 0
    if n >= 3:
        nva = max(1, round(FRAC["val"] * n))
        ntr = min(ntr, n - nva - 1)
    return {x: ("train" if i < ntr else "val" if i < ntr + nva else "test")
            for i, x in enumerate(g)}


def family(stem):
    """GTZAN: 'teachers1', 'teachers2' -> 'teachers' (same source, same split)."""
    return re.sub(r"\d+$", "", stem) or stem


def scan_us8k(raw):
    d = raw / "urbansound8k"
    csv_path = next(d.rglob("UrbanSound8K.csv"))
    out = []
    with open(csv_path, newline="") as f:
        for r in csv.DictReader(f):
            c, fold = r["class"], int(r["fold"])
            if c in NOISE:
                lab = "noise"
            elif c == "street_music":
                lab = "music"
            else:
                continue                      # children_playing has voices
            p = d / f"fold{fold}" / r["slice_file_name"]
            if not p.exists():
                p = d / "audio" / f"fold{fold}" / r["slice_file_name"]
            out.append(rec(p, lab, "urbansound8k", "us8k_" + r["fsID"],
                           FOLD_SPLIT[fold], "us8k_" + c))
    # a few fsIDs sit in 2 folds: keep only the split holding most of them
    cnt = {}
    for r in out:
        k = (r["group"], r["split"])
        cnt[k] = cnt.get(k, 0) + 1
    best = {}
    for (g, sp), n in sorted(cnt.items()):
        if g not in best or n > cnt[(g, best[g])]:
            best[g] = sp
    return [r for r in out if r["split"] == best[r["group"]]]


def scan_gtzan(raw, rng):
    out = []
    for lab, sub in (("music", "music_wav"), ("speech", "speech_wav")):
        files = sorted((raw / "gtzan" / sub).glob("*.wav"))
        sp = split_groups([family(p.stem) for p in files], rng)
        for p in files:
            fam = family(p.stem)
            out.append(rec(p, lab, "gtzan", f"gtzan_{lab}_{fam}", sp[fam], "gtzan_" + lab))
    return out


def scan_libri(raw, rng):
    root = raw / "LibriSpeech" / "dev-clean"
    files = sorted(root.rglob("*.flac"))
    spk = {p: p.relative_to(root).parts[0] for p in files}
    sp = split_groups(spk.values(), rng)
    return [rec(p, "speech", "librispeech", "lib_" + spk[p], sp[spk[p]], "librispeech")
            for p in files]


def interleave(pool, rng):
    """Mix the sources (and UrbanSound classes) in turn so no one dominates."""
    by = defaultdict(list)
    for r in pool:
        by[r["key"]].append(r)
    for k in by:
        rng.shuffle(by[k])
    out = []
    while any(by.values()):
        for k in sorted(by):
            if by[k]:
                out.append(by[k].pop())
    return out


def check_leakage(rows):
    seen = defaultdict(set)
    for r in rows:
        seen[r["group_id"]].add(r["split"])
    bad = [g for g, s in seen.items() if len(s) > 1]
    if bad:
        raise RuntimeError(f"group in more than one split: {bad[:5]}")


def build(raw, out, cap=1200, seed=0, limit=None, root=ROOT):
    import soundfile as sf

    raw, out = Path(raw), Path(out)
    rng = np.random.default_rng(seed)
    recs = scan_us8k(raw) + scan_gtzan(raw, rng) + scan_libri(raw, rng)
    target = {s: int(round(cap * f)) for s, f in FRAC.items()}
    rows, bad_files, silent = [], 0, 0

    for lab in CLASSES:
        for sp in FRAC:
            pool = [r for r in recs if r["label"] == lab and r["split"] == sp]
            queue = interleave(pool, rng)
            if limit:
                queue = queue[:limit]
            n = 0
            for r in queue:
                if n >= target[sp]:
                    break
                try:
                    x = load_audio(str(r["path"]))
                except Exception as e:             # corrupt file: skip it
                    print("skip", r["path"].name, e)
                    bad_files += 1
                    continue
                for i, c in enumerate(make_clips(x, SR, CLIP_SECONDS)):
                    if n >= target[sp]:
                        break
                    if np.sqrt(np.mean(c ** 2)) < 1e-3:   # silent clip
                        silent += 1
                        continue
                    p = out / "clips" / lab / f"{r['source']}_{r['path'].stem}_{i}.wav"
                    p.parent.mkdir(parents=True, exist_ok=True)
                    sf.write(str(p), c, SR, subtype="PCM_16")
                    rel = os.path.relpath(p, root).replace("\\", "/")
                    rows.append(dict(clip_path=rel, label=lab, source_dataset=r["source"],
                                     group_id=r["group"], split=sp))
                    n += 1

    check_leakage(rows)
    rows.sort(key=lambda r: r["clip_path"])
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "manifest.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS)
        w.writeheader()
        w.writerows(rows)
    summary(rows, bad_files, silent)
    return rows


def summary(rows, bad_files=0, silent=0):
    print("\nclips per class and split")
    for lab in CLASSES:
        c = Counter(r["split"] for r in rows if r["label"] == lab)
        print(f"  {lab:7s}", {s: c[s] for s in FRAC}, "total", sum(c.values()))
    print("clips per source:", dict(Counter((r["label"], r["source_dataset"]) for r in rows)))
    print(f"groups: {len({r['group_id'] for r in rows})}  skipped files: {bad_files}  silent clips: {silent}")


def plot_balance(rows, path):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        print("matplotlib missing, no plot")
        return
    fig, ax = plt.subplots(figsize=(6, 3.5))
    w = 0.25
    for i, lab in enumerate(CLASSES):
        c = Counter(r["split"] for r in rows if r["label"] == lab)
        ax.bar([j + i * w for j in range(3)], [c[s] for s in FRAC], w, label=lab)
    ax.set_xticks([j + w for j in range(3)])
    ax.set_xticklabels(list(FRAC))
    ax.set_ylabel("clips")
    ax.set_title("Class balance per split")
    ax.legend()
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    print("saved", path)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("--raw", default=ROOT / "data" / "raw")
    a.add_argument("--out", default=ROOT / "data" / "processed")
    a.add_argument("--cap", type=int, default=1200, help="clips per class")
    a.add_argument("--seed", type=int, default=0)
    a.add_argument("--limit", type=int, default=None, help="max files per class/split (quick test)")
    a = a.parse_args()
    rows = build(a.raw, a.out, a.cap, a.seed, a.limit)
    plot_balance(rows, ROOT / "results" / "figures" / "class_balance.png")


if __name__ == "__main__":
    main()
