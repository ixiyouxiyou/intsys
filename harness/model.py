"""Multi-layer perceptron for digit classification."""
from __future__ import annotations

from torch import nn


class MLP(nn.Module):
    """64 inputs -> n_layers hidden layers (ReLU + dropout) -> 10 logits."""

    def __init__(self, input_dim=64, n_layers=1, hidden=64, dropout=0.0, n_classes=10):
        super().__init__()
        layers = []
        in_dim = input_dim
        for _ in range(n_layers):
            layers.append(nn.Linear(in_dim, hidden))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            in_dim = hidden
        layers.append(nn.Linear(in_dim, n_classes))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
