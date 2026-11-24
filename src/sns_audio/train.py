
"""Training loop: seeded, early stopping, grouped splits.

Owner: Hamdan
"""
from __future__ import annotations

import numpy as np

from . import SR

def train_model(config: dict) -> dict:
    """Train and save a checkpoint to models/. Returns metrics dict."""
    raise NotImplementedError
