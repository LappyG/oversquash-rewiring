"""Training / evaluation loop with strict seed control.

Ring-Transfer is a tiny deterministic C-way classification on a single graph
(the C source labellings). We full-batch train the ReLU GNN and report accuracy
over all C examples. Seeds control only the model initialisation, so variation
across seeds reflects optimisation/init noise -- exactly what we average over.
"""

from __future__ import annotations

import os
import random

import numpy as np
import torch

from config import ModelConfig, TrainConfig
from graphs import Graph
from model import GNN
from tasks import ring_transfer_in_dim, ring_transfer_samples


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, Torch and enable deterministic algorithms."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    # Deterministic algorithms; CPU path supports this cleanly.
    try:
        torch.use_deterministic_algorithms(True)
    except Exception:
        pass


def train_ring_transfer(g: Graph, source: int, readout: int, num_classes: int,
                        layers: int, model_cfg: ModelConfig,
                        train_cfg: TrainConfig, seed: int,
                        device: str = "cpu") -> dict:
    """Train the ReLU GNN on one Ring-Transfer graph; return metrics.

    Returns {"test_acc": float, "train_loss": float}. Train == test set here
    (the C deterministic labellings); the question is representational/optimisation
    capacity under the bottleneck, not generalisation.
    """
    set_global_seed(seed)
    dev = torch.device(device)

    # Float32 for training speed/stability; diagnostics use float64 separately.
    a_norm = g.normalized_adjacency(dtype=torch.float32).to(dev)
    xs, ys = ring_transfer_samples(g, source, num_classes, dtype=torch.float32)
    xs, ys = xs.to(dev), ys.to(dev)

    in_dim = ring_transfer_in_dim(num_classes)
    model = GNN(in_dim, model_cfg.hidden_dim, num_classes, layers,
                model_cfg.activation).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=train_cfg.lr,
                           weight_decay=train_cfg.weight_decay)
    loss_fn = torch.nn.CrossEntropyLoss()

    last_loss = float("nan")
    for _ in range(train_cfg.epochs):
        model.train()
        opt.zero_grad()
        logits = torch.stack([model(xs[c], a_norm, readout)
                              for c in range(num_classes)])
        loss = loss_fn(logits, ys)
        loss.backward()
        opt.step()
        last_loss = float(loss.item())

    acc = _evaluate(model, xs, ys, a_norm, readout, num_classes)
    return {"test_acc": acc, "train_loss": last_loss}


def untrained_accuracy(g: Graph, source: int, readout: int, num_classes: int,
                       layers: int, model_cfg: ModelConfig, seed: int,
                       device: str = "cpu") -> float:
    """Accuracy of a freshly-initialised (untrained) model -- chance sanity."""
    set_global_seed(seed)
    dev = torch.device(device)
    a_norm = g.normalized_adjacency(dtype=torch.float32).to(dev)
    xs, ys = ring_transfer_samples(g, source, num_classes, dtype=torch.float32)
    xs, ys = xs.to(dev), ys.to(dev)
    in_dim = ring_transfer_in_dim(num_classes)
    model = GNN(in_dim, model_cfg.hidden_dim, num_classes, layers,
                model_cfg.activation).to(dev)
    return _evaluate(model, xs, ys, a_norm, readout, num_classes)


@torch.no_grad()
def _evaluate(model: GNN, xs: torch.Tensor, ys: torch.Tensor,
              a_norm: torch.Tensor, readout: int, num_classes: int) -> float:
    model.eval()
    logits = torch.stack([model(xs[c], a_norm, readout)
                          for c in range(num_classes)])
    pred = logits.argmax(dim=1)
    return float((pred == ys).float().mean().item())
