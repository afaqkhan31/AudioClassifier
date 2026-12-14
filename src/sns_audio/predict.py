"""Inference API used by the demo and by the noise experiments.

Owner: Hamdan

    model = load_model()                                  # models/best.pt (MLP or CNN, read from the checkpoint)
    labels, probs = predict_batch(waveforms, sr, model)   # labels[N] in {0,1,2}, probs[N, 3]
    predict_file("some.wav", model)                       # {"label": "speech", "probs": {...}, ...}

The checkpoint stores everything needed (model type, scaler, feature names), so callers never need to know
whether the best model is the MLP or the CNN.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from . import CLASSES, SR

ROOT = Path(__file__).resolve().parents[2]


class Predictor:
    """A loaded checkpoint: network + preprocessing, ready to classify waveforms."""

    def __init__(self, model, meta: dict):
        from .scaling import Standardizer

        self.model, self.meta = model, meta
        self.kind = meta["model"]
        self.scaler = Standardizer.from_dict(meta["scaler"]) if meta.get("scaler") else None
        names = meta.get("feature_names")
        # feature names look like "mfcc.mfcc_1_mean": the prefixes tell which families the model was trained on
        self.families = list(dict.fromkeys(str(n).split(".")[0] for n in names)) if names else None
        self.n_mels = int(meta.get("n_mels", 64))

    def _inputs(self, waveforms, sr):
        import torch

        from .features import extract_features, log_mel_normalized

        xs = []
        for w in waveforms:
            w = np.asarray(w, dtype=np.float32)
            if sr != SR:
                g = math.gcd(int(sr), SR)
                from scipy.signal import resample_poly
                w = resample_poly(w, SR // g, int(sr) // g).astype(np.float32)
            xs.append(w)
        if self.kind == "cnn":
            m = np.stack([log_mel_normalized(w, SR, self.n_mels) for w in xs])
            return torch.from_numpy(m).unsqueeze(1)
        F = np.stack([np.nan_to_num(extract_features(w, SR, use=self.families)) for w in xs])
        return torch.from_numpy(self.scaler.transform(F))

    def predict_proba(self, waveforms, sr: int = SR, batch_size: int = 128) -> np.ndarray:
        import torch

        out = []
        with torch.no_grad():
            for i in range(0, len(waveforms), batch_size):
                logits = self.model(self._inputs(waveforms[i:i + batch_size], sr))
                out.append(torch.softmax(logits, dim=1).numpy())
        return np.concatenate(out) if out else np.zeros((0, len(CLASSES)))


def _resolve(path) -> Path:
    p = Path(path)
    if p.is_absolute() or p.exists():
        return p
    return ROOT / p                                  # works from any working directory


def load_model(path: str = "models/best.pt", device: str = "cpu") -> Predictor:
    from .models import load_checkpoint

    p = _resolve(path)
    if not p.exists():
        raise FileNotFoundError(f"{p} not found - train first (python scripts/run_experiments.py)")
    model, meta = load_checkpoint(str(p), device)
    return Predictor(model, meta)


def predict_batch(waveforms: list[np.ndarray], sr: int = SR, model=None) -> tuple[np.ndarray, np.ndarray]:
    """Return (labels[N] int in {0,1,2}, probs[N, 3])."""
    if model is None:
        model = load_model()
    probs = model.predict_proba(list(waveforms), sr)
    return probs.argmax(axis=1).astype(int), probs


def predict_file(path: str, model=None) -> dict:
    """Load a wav, cut it into 3 s clips, average the clip probabilities and return the decision."""
    from .io import load_audio, make_clips

    if model is None:
        model = load_model()
    x = load_audio(path, SR)
    clips = make_clips(x, SR) or [np.pad(x, (0, max(0, SR - len(x))))]   # very short file: one padded clip
    _, probs = predict_batch(clips, SR, model)
    mean = probs.mean(axis=0)
    k = int(mean.argmax())
    return {"label": CLASSES[k], "label_id": k, "probs": {c: float(p) for c, p in zip(CLASSES, mean)},
            "n_clips": len(clips)}
