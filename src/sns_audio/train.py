"""Training loop: seeded, early stopping on validation loss, leak-free scaling.

Owner: Hamdan

Input is a cached feature file (``.npz``) written by ``scripts/extract_all.py`` with the arrays

    X_train, y_train, X_val, y_val, X_test, y_test      (+ optional feature_names)

built from the ``split`` column of ``data/processed/manifest.csv`` - we never re-split here.
MLP: X has shape (N, D).  CNN: X has shape (N, n_mels, T) (log-mel, already normalised per clip).
"""
from __future__ import annotations

import csv
import os
import random
import time

import numpy as np

from . import CLASSES
from .evaluate import evaluate, plot_confusion_matrix, save_metrics
from .scaling import Standardizer

DEFAULTS: dict = dict(
    features_path="data/features/features.npz",
    model="mlp",                # "mlp" | "cnn"
    hidden=(128, 64),
    dropout=0.3,
    lr=1e-3,
    weight_decay=1e-4,
    batch_size=64,
    max_epochs=100,
    patience=10,                # early stopping on validation loss
    seed=42,
    class_weights=False,        # inverse-frequency weights in the loss (only if classes are imbalanced)
    out_dir="models",
    tables_dir="results/tables",
    figures_dir="results/figures",
    checkpoint_name="best.pt",  # use a different name for ablation / tuning runs
    device="cpu",
    verbose=True,
)


def set_seed(seed: int) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _to_tensor_inputs(x: np.ndarray, model: str):
    import torch

    t = torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32))
    return t.unsqueeze(1) if model == "cnn" else t       # CNN wants (N, 1, n_mels, T)


def _epoch_eval(model, x, y, criterion, batch_size):
    """Mean loss, accuracy and predictions on (x, y) in eval mode."""
    import torch

    model.eval()
    losses, preds = [], []
    with torch.no_grad():
        for i in range(0, len(x), batch_size):
            logits = model(x[i:i + batch_size])
            losses.append(criterion(logits, y[i:i + batch_size]).item() * len(logits))
            preds.append(logits.argmax(1))
    pred = torch.cat(preds)
    return sum(losses) / len(x), float((pred == y).float().mean()), pred.numpy()


def train_model(config: dict | None = None) -> dict:
    """Train, keep the best-validation-loss weights, evaluate on val and test, write artefacts.

    Writes ``<out_dir>/<checkpoint_name>`` (weights + meta + scaler, everything ``predict`` needs),
    ``<tables_dir>/<stem>_history.csv``, ``<stem>_metrics.json`` and a confusion-matrix PNG.
    Returns a dict with val/test metrics, best epoch, parameter count and training time.
    """
    import torch
    import torch.nn as nn

    from .models import build_cnn, build_mlp, count_parameters

    cfg = {**DEFAULTS, **(config or {})}
    set_seed(cfg["seed"])
    stem = os.path.splitext(cfg["checkpoint_name"])[0]
    for d in (cfg["out_dir"], cfg["tables_dir"], cfg["figures_dir"]):
        os.makedirs(d, exist_ok=True)

    data = np.load(cfg["features_path"], allow_pickle=True)
    X = {s: data[f"X_{s}"] for s in ("train", "val", "test")}
    Y = {s: data[f"y_{s}"].astype(np.int64) for s in ("train", "val", "test")}
    names = list(data["feature_names"]) if "feature_names" in data.files else None

    scaler = None
    if cfg["model"] == "mlp":
        scaler = Standardizer().fit(X["train"])           # TRAIN split only
        X = {s: scaler.transform(v) for s, v in X.items()}
        meta = dict(model="mlp", in_dim=int(X["train"].shape[1]), n_classes=len(CLASSES),
                    hidden=list(cfg["hidden"]), dropout=cfg["dropout"])
        model = build_mlp(meta["in_dim"], meta["n_classes"], tuple(cfg["hidden"]), cfg["dropout"])
    elif cfg["model"] == "cnn":
        meta = dict(model="cnn", n_mels=int(X["train"].shape[1]), n_classes=len(CLASSES))
        model = build_cnn(meta["n_mels"], meta["n_classes"])
    else:
        raise ValueError(f"unknown model {cfg['model']!r}")
    meta.update(classes=list(CLASSES), seed=cfg["seed"], feature_names=names,
                scaler=scaler.to_dict() if scaler is not None else None)

    xt = {s: _to_tensor_inputs(v, cfg["model"]) for s, v in X.items()}
    yt = {s: torch.from_numpy(v) for s, v in Y.items()}
    model.to(cfg["device"])

    weight = None
    if cfg["class_weights"]:
        counts = np.bincount(Y["train"], minlength=len(CLASSES)).astype(np.float32)
        weight = torch.from_numpy(counts.sum() / (len(CLASSES) * np.maximum(counts, 1)))
    criterion = nn.CrossEntropyLoss(weight=weight)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=cfg["weight_decay"])
    gen = torch.Generator().manual_seed(cfg["seed"])

    history, best_loss, best_epoch, best_state, bad = [], float("inf"), -1, None, 0
    t0 = time.time()
    n = len(xt["train"])
    for epoch in range(1, cfg["max_epochs"] + 1):
        model.train()
        perm = torch.randperm(n, generator=gen)
        run_loss = 0.0
        for i in range(0, n, cfg["batch_size"]):
            idx = perm[i:i + cfg["batch_size"]]
            if len(idx) < 2:                      # BatchNorm cannot train on a single sample
                continue
            opt.zero_grad()
            loss = criterion(model(xt["train"][idx]), yt["train"][idx])
            loss.backward()
            opt.step()
            run_loss += loss.item() * len(idx)
        tr_loss = run_loss / n
        _, tr_acc, _ = _epoch_eval(model, xt["train"], yt["train"], criterion, cfg["batch_size"])
        va_loss, va_acc, _ = _epoch_eval(model, xt["val"], yt["val"], criterion, cfg["batch_size"])
        history.append(dict(epoch=epoch, train_loss=tr_loss, train_acc=tr_acc, val_loss=va_loss, val_acc=va_acc))
        if cfg["verbose"] and (epoch == 1 or epoch % 5 == 0):
            print(f"epoch {epoch:3d}  train {tr_loss:.4f}/{tr_acc:.3f}  val {va_loss:.4f}/{va_acc:.3f}")
        if va_loss < best_loss - 1e-6:
            best_loss, best_epoch, bad = va_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= cfg["patience"]:
                break
    train_seconds = time.time() - t0

    model.load_state_dict(best_state)
    results = {}
    for s in ("val", "test"):
        _, _, pred = _epoch_eval(model, xt[s], yt[s], criterion, cfg["batch_size"])
        results[s] = evaluate(Y[s], pred, CLASSES)

    ckpt_path = os.path.join(cfg["out_dir"], cfg["checkpoint_name"])
    torch.save({"state_dict": model.state_dict(), "meta": meta, "config": {k: (list(v) if isinstance(v, tuple) else v) for k, v in cfg.items()}}, ckpt_path)
    if scaler is not None:
        scaler.save(os.path.join(cfg["out_dir"], f"{stem}_scaler.json"), names)
    with open(os.path.join(cfg["tables_dir"], f"{stem}_history.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        w.writeheader()
        w.writerows(history)
    summary = dict(model=cfg["model"], seed=cfg["seed"], best_epoch=best_epoch, epochs_run=len(history),
                   n_params=count_parameters(model), train_seconds=round(train_seconds, 2),
                   val=results["val"], test=results["test"], checkpoint=ckpt_path)
    save_metrics(summary, os.path.join(cfg["tables_dir"], f"{stem}_metrics.json"))
    try:
        plot_confusion_matrix(results["test"]["confusion_matrix"], list(CLASSES),
                              os.path.join(cfg["figures_dir"], f"{stem}_confusion_test.png"),
                              title=f"{cfg['model'].upper()} - test split")
    except ImportError:
        pass
    if cfg["verbose"]:
        print(f"best epoch {best_epoch}  val acc {results['val']['accuracy']:.3f}  test acc {results['test']['accuracy']:.3f}  "
              f"macro-F1 {results['test']['macro_f1']:.3f}  params {summary['n_params']}")
    return summary
