"""MLP-модель и примитивы обучения для ЛР0."""
from __future__ import annotations

import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from harness import load_split, set_seed


class MLP(nn.Module):
    """64 входа -> n_layers скрытых слоёв по `hidden` нейронов (ReLU, dropout) -> 10 выходов."""

    def __init__(self, n_features=64, n_classes=10, n_layers=1, hidden=64, dropout=0.0):
        super().__init__()
        layers = []
        in_dim = n_features
        for _ in range(int(n_layers)):
            layers.append(nn.Linear(in_dim, int(hidden)))
            layers.append(nn.ReLU())
            if float(dropout) > 0.0:
                layers.append(nn.Dropout(float(dropout)))
            in_dim = int(hidden)
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


def build_model(params: dict) -> MLP:
    m = params["model"]
    return MLP(
        n_features=64,
        n_classes=10,
        n_layers=int(m["n_layers"]),
        hidden=int(m["hidden"]),
        dropout=float(m["dropout"]),
    )


def load_xy():
    """Загружает load_digits и делит признаки на 16 (масштаб известен заранее)."""
    from sklearn.datasets import load_digits

    X, y = load_digits(return_X_y=True)
    X = X.astype("float32") / 16.0
    y = y.astype("int64")
    return X, y


def make_loaders(params: dict, seed: int):
    X, y = load_xy()
    split = load_split()
    bs = int(params["train"]["batch_size"])
    g = torch.Generator()
    g.manual_seed(seed)
    loaders = {}
    for part in ("train", "val", "test"):
        idx = split[part]
        loaders[part] = DataLoader(
            TensorDataset(torch.from_numpy(X[idx]), torch.from_numpy(y[idx])),
            batch_size=bs,
            shuffle=(part == "train"),
            num_workers=0,
            generator=g if part == "train" else None,
        )
    return loaders, X, y


def train_one_epoch(model, optimizer, loss_fn, loader, device) -> float:
    model.train()
    total, n = 0.0, 0
    for xb, yb in loader:
        xb, yb = xb.to(device), yb.to(device)
        optimizer.zero_grad()
        loss = loss_fn(model(xb), yb)
        loss.backward()
        optimizer.step()
        total += loss.item() * len(yb)
        n += len(yb)
    return total / n


def evaluate(model, loss_fn, loader, device):
    model.eval()
    total, correct, n = 0.0, 0, 0
    with torch.no_grad():
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            out = model(xb)
            loss = loss_fn(out, yb)
            total += loss.item() * len(yb)
            correct += (out.argmax(dim=1) == yb).sum().item()
            n += len(yb)
    return total / n, correct / n


def predict(model, loader, device):
    model.eval()
    preds = []
    with torch.no_grad():
        for xb, _ in loader:
            preds.append(model(xb.to(device)).argmax(dim=1).cpu())
    return torch.cat(preds).numpy()


def train_epochs(params: dict, seed: int = 0, epochs: int | None = None, state: dict | None = None):
    """Единая функция обучения.

    Генератор: собирает данные и модель, обучает и после каждой эпохи выдаёт
    (epoch, train_loss, val_loss, val_acc, epoch_time). По завершении, если передан
    `state`, кладёт в него обученную модель, данные и загрузчики.
    """
    device = torch.device(params.get("runtime", {}).get("device", "cpu"))
    num_threads = int(params.get("runtime", {}).get("num_threads", 1))
    torch.set_num_threads(num_threads)
    epochs = int(epochs if epochs is not None else params["train"]["epochs"])

    set_seed(seed)
    loaders, X, y = make_loaders(params, seed)
    model = build_model(params).to(device)

    t = params["train"]
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(t["lr"]), weight_decay=float(t["weight_decay"])
    )
    loss_fn = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        t0 = time.perf_counter()
        train_loss = train_one_epoch(model, optimizer, loss_fn, loaders["train"], device)
        val_loss, val_acc = evaluate(model, loss_fn, loaders["val"], device)
        epoch_time = time.perf_counter() - t0
        yield epoch, train_loss, val_loss, val_acc, epoch_time

    if state is not None:
        state["model"] = model
        state["X"] = X
        state["y"] = y
        state["loaders"] = loaders
