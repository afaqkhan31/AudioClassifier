"""Feature standardisation (z-score) fitted on the TRAINING split only.

Owner: Hamdan

Fitting the scaler on validation/test data would leak information about them into training.
"""
from __future__ import annotations

import json

import numpy as np


class Standardizer:
    """x -> (x - mean) / std, per feature. Constant features (std ~ 0) are only centred."""

    def __init__(self, mean: np.ndarray | None = None, std: np.ndarray | None = None):
        self.mean = mean
        self.std = std

    def fit(self, x: np.ndarray) -> "Standardizer":
        x = np.asarray(x, dtype=np.float64)
        self.mean = x.mean(axis=0)
        std = x.std(axis=0)
        self.std = np.where(std < 1e-8, 1.0, std)
        return self

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean is None:
            raise RuntimeError("Standardizer is not fitted")
        return ((np.asarray(x, dtype=np.float64) - self.mean) / self.std).astype(np.float32)

    def fit_transform(self, x: np.ndarray) -> np.ndarray:
        return self.fit(x).transform(x)

    def to_dict(self) -> dict:
        return {"mean": np.asarray(self.mean).tolist(), "std": np.asarray(self.std).tolist()}

    @classmethod
    def from_dict(cls, d: dict) -> "Standardizer":
        return cls(np.asarray(d["mean"], dtype=np.float64), np.asarray(d["std"], dtype=np.float64))

    def save(self, path: str, feature_names: list[str] | None = None) -> None:
        d = self.to_dict()
        if feature_names is not None:
            d["feature_names"] = list(feature_names)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(d, f)

    @classmethod
    def load(cls, path: str) -> "Standardizer":
        with open(path, encoding="utf-8") as f:
            return cls.from_dict(json.load(f))
