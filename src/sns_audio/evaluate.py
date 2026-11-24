
"""Metrics, confusion matrices, ablations.

Owner: Hamdan
"""
from __future__ import annotations

import numpy as np

from . import SR

def evaluate(y_true, y_pred, class_names=("speech", "music", "noise")) -> dict:
    """accuracy, per-class precision/recall/F1, macro-F1, confusion matrix."""
    raise NotImplementedError
