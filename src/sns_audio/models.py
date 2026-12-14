"""Neural-network classifiers (PyTorch).

Owner: Hamdan

Two models, compared in the report:

* ``build_mlp``  - MLP on the hand-crafted clip-level feature vector (time + spectral + MFCC + pitch).
* ``build_cnn``  - small CNN on log-mel spectrograms, input shape (N, 1, n_mels, T).

torch is imported inside the functions so that ``import sns_audio.models`` works in the light CI
environment (numpy/scipy only).
"""
from __future__ import annotations

from . import CLASSES


def build_mlp(in_dim: int, n_classes: int = len(CLASSES), hidden=(128, 64), dropout: float = 0.3):
    """MLP: [Linear -> BatchNorm -> ReLU -> Dropout] x len(hidden) -> Linear(n_classes).

    Returns raw logits (apply softmax outside; CrossEntropyLoss expects logits).
    """
    import torch.nn as nn

    layers: list = []
    d = in_dim
    for h in hidden:
        layers += [nn.Linear(d, h), nn.BatchNorm1d(h), nn.ReLU(), nn.Dropout(dropout)]
        d = h
    layers.append(nn.Linear(d, n_classes))
    return nn.Sequential(*layers)


def build_cnn(n_mels: int = 64, n_classes: int = len(CLASSES), channels=(16, 32, 64)):
    """Small CNN: [Conv3x3 -> BatchNorm -> ReLU -> MaxPool2] x len(channels) -> global avg pool -> Linear.

    Input (N, 1, n_mels, T). Global average pooling makes the network independent of the number of
    time frames T (and of n_mels, which is kept in the signature for documentation/checkpoints).
    """
    import torch.nn as nn

    blocks: list = []
    c_in = 1
    for c in channels:
        blocks += [nn.Conv2d(c_in, c, kernel_size=3, padding=1), nn.BatchNorm2d(c), nn.ReLU(), nn.MaxPool2d(2)]
        c_in = c
    return nn.Sequential(*blocks, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(c_in, n_classes))


def count_parameters(model) -> int:
    """Number of trainable parameters."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_from_meta(meta: dict):
    """Rebuild an (untrained) model from the ``meta`` dict stored in a checkpoint."""
    if meta["model"] == "mlp":
        return build_mlp(meta["in_dim"], meta["n_classes"], tuple(meta["hidden"]), meta["dropout"])
    if meta["model"] == "cnn":
        return build_cnn(meta.get("n_mels", 64), meta["n_classes"])
    raise ValueError(f"unknown model type: {meta['model']!r}")


def load_checkpoint(path: str, device: str = "cpu"):
    """Load a checkpoint written by ``train.train_model``.

    Returns ``(model_in_eval_mode, meta)``. ``meta`` contains the model description, the class names
    and (for the MLP) the feature scaler as ``meta["scaler"] = {"mean": [...], "std": [...]}``.
    """
    import torch

    ck = torch.load(path, map_location=device, weights_only=False)
    model = build_from_meta(ck["meta"])
    model.load_state_dict(ck["state_dict"])
    model.to(device).eval()
    return model, ck["meta"]
