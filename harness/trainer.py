"""Training loop and evaluation for the MLP on digits."""
from __future__ import annotations

import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from . import data as data_mod
from .model import MLP
from .repro import dataloader_generator, set_seed, set_threads


def accuracy(y_true, y_pred) -> float:
    """Fraction of matching predictions. (Ref check: [1,2,3,3] vs [1,2,3,4] -> 0.75.)"""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    return float(np.mean(y_true == y_pred))


def make_loaders(split, X, y, batch_size, seed):
    train_idx = split["train"]
    val_idx = split["val"]

    train_ds = TensorDataset(torch.from_numpy(X[train_idx]), torch.from_numpy(y[train_idx]))
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=True,
        generator=dataloader_generator(seed),
        num_workers=0,
    )

    val_ds = TensorDataset(torch.from_numpy(X[val_idx]), torch.from_numpy(y[val_idx]))
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, num_workers=0)

    return train_loader, val_loader


def make_loader(indices, X, y, batch_size):
    ds = TensorDataset(torch.from_numpy(X[indices]), torch.from_numpy(y[indices]))
    return DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0)


@torch.no_grad()
def _evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0.0
    n = 0
    correct = 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        logits = model(xb)
        total_loss += criterion(logits, yb).item() * len(yb)
        n += len(yb)
        correct += (logits.argmax(dim=1) == yb).sum().item()
    return total_loss / n, correct / n


@torch.no_grad()
def _predict(model, loader, device):
    model.eval()
    trues, preds = [], []
    for xb, yb in loader:
        xb = xb.to(device)
        logits = model(xb)
        preds.append(logits.argmax(dim=1).cpu())
        trues.append(yb)
    return torch.cat(trues).numpy(), torch.cat(preds).numpy()


def train_and_evaluate(run, on_epoch=None) -> dict:
    """Train the model for ``run.config`` and write all run files.

    ``on_epoch(epoch, val_acc)`` is called after each epoch; it may raise
    ``optuna.TrialPruned`` to abort early. On success the run is marked
    ``completed`` and the metrics dict is returned. Exceptions propagate to
    the caller, which is responsible for marking the run as failed/pruned.
    """
    cfg = run.config
    seed = cfg["seed"]
    model_cfg = cfg["model"]
    train_cfg = cfg["train"]
    runtime = cfg["runtime"]

    device = torch.device(runtime["device"])
    set_threads(runtime["num_threads"])
    set_seed(seed)

    X, y = data_mod.load_arrays()
    split = data_mod.load_split()

    model = MLP(
        input_dim=64,
        n_layers=model_cfg["n_layers"],
        hidden=model_cfg["hidden"],
        dropout=model_cfg["dropout"],
        n_classes=10,
    ).to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(
        model.parameters(), lr=train_cfg["lr"], weight_decay=train_cfg["weight_decay"]
    )

    train_loader, val_loader = make_loaders(
        split, X, y, train_cfg["batch_size"], seed
    )

    for epoch in range(1, train_cfg["epochs"] + 1):
        t_epoch = time.perf_counter()

        model.train()
        total_loss = 0.0
        n_samples = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            logits = model(xb)
            loss = criterion(logits, yb)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(yb)
            n_samples += len(yb)
        train_loss = total_loss / n_samples

        val_loss, val_acc = _evaluate(model, val_loader, criterion, device)
        epoch_time = time.perf_counter() - t_epoch

        run.log_epoch(epoch, train_loss, val_loss, val_acc, epoch_time)

        if on_epoch is not None:
            on_epoch(epoch, val_acc)

    # Predictions: val always; test only with --eval-test.
    _, val_preds = _predict(model, val_loader, device)
    val_trues = y[split["val"]]
    run.log_predictions("val", split["val"], val_trues, val_preds)

    if run.eval_test:
        test_loader = make_loader(split["test"], X, y, train_cfg["batch_size"])
        _, test_preds = _predict(model, test_loader, device)
        test_trues = y[split["test"]]
        run.log_predictions("test", split["test"], test_trues, test_preds)

    return run.finish("completed")
