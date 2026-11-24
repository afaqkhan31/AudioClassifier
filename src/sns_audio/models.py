
"""Neural-network classifiers (PyTorch).

Owner: Hamdan
"""
from __future__ import annotations

import numpy as np

from . import SR

def build_mlp(in_dim: int, n_classes: int = 3, hidden=(128, 64), dropout: float = 0.3):
    """MLP on the hand-crafted feature vector. Import torch inside the function (keeps CI light)."""
    raise NotImplementedError


def build_cnn(n_mels: int = 64, n_classes: int = 3):
    """Small CNN on log-mel spectrograms."""
    raise NotImplementedError
