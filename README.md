# SNS Audio Classification (Signals & Systems Lab, Fall 2026)

Classify short audio clips into **Speech / Music / Noise** using classical signal processing
(filtering, ZCR/RMS/energy, pitch detection, MFCC) + a neural network, and test how robust it is
under AWGN, Rayleigh and Nakagami-m noise.

* Course: Signals and Systems Lab, NUST CEME, 46-CE
* **Deadline: Tuesday 15 Dec 2026 (no late submissions).  Our internal target: Monday 14 Dec.**
* Submission: printed report + soft copy + zipped source on LMS

## Team and ownership

| Member | Owns | Main folders / files |
|---|---|---|
| **Hamdan** | Neural-network classifier, feature assembly, integration, repo & submission | `features.py`, `models.py`, `train.py`, `evaluate.py`, `predict.py`, `scripts/run_all.sh` |
| **Afaq** | Dataset, preprocessing/filters, time-domain features, augmentation, noise models & robustness tests | `io.py`, `framing.py`, `filters.py`, `timefeat.py`, `augment.py`, `noise.py`, `scripts/build_dataset.py`, `scripts/run_noise_experiments.py` |
| **Hamna** | Literature review, pitch detection (ACF/AMDF/cepstrum/YIN), pitch shifting, MFCC, spectral features, report editor | `pitch.py`, `mfcc.py`, `spectral.py`, `scripts/run_pitch_benchmark.py` |

Full plans: `docs/guides/` (one PDF per person) and `docs/PLAN.md`. Function signatures every
module must keep: `docs/INTERFACES.md`.

## Quick start

```bash
git clone <repo-url> && cd sns-audio-classification
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
pytest -q                                              # smoke tests
```

Datasets are **not** stored in git. See `data/README.md` for download instructions.

## Pipeline

```
raw audio -> load/resample/normalise -> band-pass filter -> framing
          -> time-domain (ZCR, RMS, energy) + pitch + MFCC + spectral -> feature vector
          -> neural network -> {Speech, Music, Noise}
          -> stress test with AWGN / Rayleigh / Nakagami-m noise at several SNRs
```

## Reproduce the results

```bash
# data/processed/manifest.csv must exist (unzip the dataset there, see data/README.md)
bash scripts/run_all.sh --quick     # smoke test, writes to a scratch folder, repo untouched
bash scripts/run_all.sh             # full run: features, ablation, CNN vs MLP, models/best.pt, noise sweeps
python scripts/demo.py some_clip.wav   # classify a file with models/best.pt
```

Pieces, if you want them one at a time: `scripts/extract_all.py` (cache features), `scripts/run_experiments.py`
(ablation, models, picks `models/best.pt` by validation macro-F1), `scripts/run_noise_experiments.py --model best`.

## Working agreement (short version – full version in CONTRIBUTING.md)

1. One branch per task (`feat/<module>-<what>`), pull request into `main`, one teammate reviews.
2. **Commit small and often, on the days you actually do the work.** No single giant commit.
3. Never commit datasets, model checkpoints > 50 MB, or secrets.
4. Do not rewrite history on `main`; do not fake commit dates.
