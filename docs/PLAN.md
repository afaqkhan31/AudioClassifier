# SNS Audio Classification - Team plan

Deadline: **Tue 15 Dec 2026** (no late submissions). Internal submission target: **Mon 14 Dec**.

Per-person guides (with step-by-step instructions): `docs/guides/*.pdf`.

## Calendar

| Date | Phase | Team milestone |
|---|---|---|
| Wed 25 Nov | Kickoff | Repo live, collaborators invited, environments ready, datasets downloading |
| Thu 26 Nov | Build 1 | Each module v0: signatures match INTERFACES.md |
| Fri 27 Nov | Build 2 | Core algorithms working on synthetic data |
| Sat 28 Nov | Build 3 | First real-data manifest; MFCC + pitch tracker in progress |
| Sun 29 Nov | Build 4 | Manifest merged; time features + MFCC merged |
| Mon 30 Nov | Integrate 1 | Features extracted for all clips; first baseline |
| Tue 01 Dec | Integrate 2 | All feature families merged; baseline confusion matrix |
| Wed 02 Dec | CHECKPOINT 1 | End-to-end pipeline runs on every laptop (run_all.sh --quick). Tag v0.1-checkpoint1. Teach-back #1 |
| Thu 03 Dec | BUFFER 1 | Catch-up day: fix reviews, failing tests, late PRs. No new features |
| Fri 04 Dec | Experiments 1 | Tuning, ablations, noise sweep, pitch comparison on real data |
| Sat 05 Dec | Experiments 2 | CNN vs MLP, filter study, MFCC study |
| Sun 06 Dec | Experiments 3 | Error analysis, figure polish, report drafts start |
| Mon 07 Dec | Final results | Final model trained, all numbers frozen; report section drafts |
| Tue 08 Dec | BUFFER 2 + FREEZE | Merge all PRs. Tag v1.0-code-freeze at end of day. Bug fixes only afterwards |
| Wed 09 Dec | Report 1 | Master report assembled (sections merged, figures numbered) |
| Thu 10 Dec | Report 2 | Report draft 2 complete, peer-reviewed, clean-machine run test |
| Fri 11 Dec | Viva prep | Viva rehearsal #1; demo set ready |
| Sat 12 Dec | Finalise | Final report PDF + submission.zip built |
| Sun 13 Dec | Print | Hard copy printed and bound; viva rehearsal #2; zip tested on another laptop |
| Mon 14 Dec | BUFFER 3 / SUBMIT | SUBMIT hard copy + upload to LMS (one day early) |
| Tue 15 Dec | DEADLINE | Emergency only - no submissions are accepted after today |

## Ownership

### Hamdan - Neural-Network Classifier, Integration & Repository Lead

Owns: `features.py`, `models.py`, `train.py`, `evaluate.py`, `predict.py`, `scripts/extract_all.py`, `scripts/run_all.sh`, `CI, issues, tags, submission.zip`

Workload points: Feature assembly, scaler, integration (2), MLP classifier (3), CNN classifier (log-mel) (3), Training, grouped CV, ablations (4), Inference API + demo CLI (2), Repo, CI, issues, run_all.sh, submission zip (3), Report: architecture, classifier, results, conclusion (3) = **20**

### Afaq - Data, Preprocessing & Robustness Lead

Owns: `io.py`, `framing.py`, `filters.py`, `timefeat.py`, `augment.py`, `noise.py`, `scripts/build_dataset.py`, `scripts/run_noise_experiments.py`, `data/README.md`

Workload points: Dataset builder (3 classes, manifest, leak-free splits) (4), Audio loading + clipping (1), Digital filters + frequency-response study (3), Time-domain features (ZCR, RMS, energy) (2), Data augmentation (2), Noise models (AWGN, Rayleigh, Nakagami-m) (3), Robustness experiments (SNR sweeps) (3), Report: dataset, filters, noise, robustness (2) = **20**

### Hamna - Signal Analysis Lead: Pitch Detection, Pitch Shifting, MFCC & Report Editor

Owns: `pitch.py`, `mfcc.py`, `spectral.py`, `scripts/run_pitch_benchmark.py`, `docs/lit-notes.md`, `report/ (editor)`, `matlab/ (optional)`

Workload points: Literature review (audio, pitch, MFCC) (2), Pitch: autocorrelation + AMDF (2), Pitch: cepstrum + YIN (3), Pitch tracker + clip-level pitch features (2), Pitch benchmark (synthetic + real) (2), Pitch shifting (phase vocoder) (3), MFCC from scratch + verification (3), Spectral features (1), Report editor: merge, format, references (2) = **20**

## Commit rule

Commit real work on the days it is done, small and often, one branch + PR per task, reviewer rotation Hamdan -> Hamna -> Afaq -> Hamdan (author -> reviewer: Hamdan's PRs by Hamna, Hamna's by Afaq, Afaq's by Hamdan). See `CONTRIBUTING.md`.
