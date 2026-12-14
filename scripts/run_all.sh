#!/usr/bin/env bash
# One command that reproduces everything.  Owner: Hamdan.
#
#   bash scripts/run_all.sh            full run (needs data/processed/manifest.csv, about 15-30 min on a laptop CPU)
#   bash scripts/run_all.sh --quick    smoke test on a few clips; everything is written to a scratch folder,
#                                      so your real results/ and models/best.pt are never touched
#
# Steps: dataset check -> teammates' studies (filters, pitch, MFCC) -> feature extraction -> ablation + models
#        -> models/best.pt -> noise-robustness sweeps on best.pt
set -euo pipefail

QUICK=0
[ "${1:-}" = "--quick" ] && QUICK=1
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PY="${PYTHON:-python}"; command -v "$PY" >/dev/null 2>&1 || PY=python3
cd "$REPO"

if [ ! -f data/processed/manifest.csv ]; then
  if [ -d data/raw ]; then
    echo "== build dataset =="; "$PY" scripts/build_dataset.py --raw data/raw --out data/processed
  else
    echo "data/processed/manifest.csv not found. Unzip the dataset into data/processed (or put the raw"
    echo "downloads in data/raw, see data/README.md) and run this again."; exit 1
  fi
fi

if [ "$QUICK" = 1 ]; then
  WORK="$(mktemp -d)"
  mkdir -p "$WORK/data" "$WORK/models" "$WORK/results/tables" "$WORK/results/figures"
  cp -r src scripts "$WORK"/
  ln -s "$REPO/data/processed" "$WORK/data/processed" 2>/dev/null || cp -r data/processed "$WORK/data/processed"
  cd "$WORK"
  echo "quick mode: outputs go to $WORK (the repo is untouched)"
  EXTRA="--quick"; PITCH="--reps 2"; N=5
else
  EXTRA=""; PITCH=""; N=50
fi
export PYTHONPATH="$PWD/src"
OUT() { [ "$QUICK" = 1 ] && echo "--out data/features/$1" || true; }

echo "== teammates' studies: filters, pitch, MFCC =="
"$PY" scripts/filter_figures.py
"$PY" scripts/run_pitch_benchmark.py $PITCH
"$PY" scripts/run_pitch_real.py --per-class "$N"
"$PY" scripts/mfcc_verify.py --n "$N"
"$PY" scripts/pitch_shift_check.py

echo "== features =="
"$PY" scripts/extract_all.py $EXTRA $(OUT features.npz)
"$PY" scripts/extract_all.py --mel $EXTRA $(OUT logmel.npz)
"$PY" scripts/extract_all.py --augment 1 $EXTRA $(OUT features_aug.npz)

echo "== ablation, models, selection =="
if [ "$QUICK" = 1 ]; then "$PY" scripts/run_experiments.py --quick; else "$PY" scripts/run_experiments.py; fi

echo "== noise robustness (AWGN / Rayleigh / Nakagami-m) =="
LIMIT=""; [ "$QUICK" = 1 ] && LIMIT="--per-class 10"
"$PY" scripts/run_noise_experiments.py --model baseline $LIMIT
"$PY" scripts/run_noise_experiments.py --model best $LIMIT

echo "Done. Tables: results/tables   Figures: results/figures   Model: models/best.pt"
