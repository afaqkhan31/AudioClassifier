# Module interfaces (the contract between teammates)

Constants (`sns_audio/__init__.py`): `SR = 16000`, `CLIP_SECONDS = 3.0`, `CLASSES = ("speech","music","noise")`.
All signals are 1-D `float32` NumPy arrays in [-1, 1]. Labels: speech = 0, music = 1, noise = 2.

| Module | Owner | Public functions |
|---|---|---|
| `io` | Afaq | `load_audio(path, sr)`, `make_clips(x, sr, clip_seconds, min_seconds)` |
| `framing` | Afaq | `frame_signal(x, frame_len, hop, window)` -> (n_frames, frame_len) |
| `filters` | Afaq | `lowpass`, `highpass`, `bandpass`, `preprocess(x, sr)` |
| `timefeat` | Afaq | `zcr`, `rms`, `energy`, `time_features(x, sr)` + `TIME_FEATURE_NAMES` |
| `augment` | Afaq | `augment(x, rng, sr)` (+ the individual transforms) |
| `noise` | Afaq | `add_awgn`, `add_rayleigh_noise`, `add_nakagami_noise`, `snr_db`, `apply_fading` |
| `pitch` | Hamna | `pitch_acf/amdf/cepstrum/yin(frame, sr, fmin, fmax)`, `track_pitch`, `pitch_features`, `pitch_shift` |
| `mfcc` | Hamna | `mel_filterbank`, `mfcc(x, sr, ...)` -> (n_mfcc, T), `mfcc_features(x, sr)` |
| `spectral` | Hamna | `spectral_features(x, sr)` |
| `features` | Hamdan | `extract_features(x, sr)`, `feature_names()`, `log_mel(x, sr)` |
| `models` / `train` / `evaluate` | Hamdan | `build_mlp`, `build_cnn`, `train_model(config)`, `evaluate(y_true, y_pred)` |
| `predict` | Hamdan | `load_model`, `predict_batch(waveforms, sr)` -> (labels, probs), `predict_file(path)` |

Rules
1. Changing a signature = open an issue + tell the others first.
2. Every `*_features(x, sr)` returns a **1-D float array with finite values** (no NaN/inf), same length every call,
   and a `*_FEATURE_NAMES` list in the same order.
3. Clip-level feature functions take a clip of any length >= 1 s.
4. Feature scaling (z-score) is fitted on the **train split only** (Hamdan's `features`/`train`).
