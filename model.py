"""Plain-PyTorch GNN (no PyTorch Geometric).

Message passing is a dense normalized-adjacency matmul:

    H_{l+1} = act(A_norm @ (H_l @ W_l))

* ``GNN`` (act = ReLU) is the trained model for Ring-Transfer.
* The linear sensitivity probe lives in ``diagnostics.py`` and deliberately uses
  identity weights so the Jacobian reflects topology only -- it does not reuse
  this module's random weights.

Readout: take the readout node's final embedding -> linear head -> logits.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class GNN(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, num_classes: int,
                 layers: int, activation: str = "relu"):
        super().__init__()
        self.layers = layers
        dims = [in_dim] + [hidden_dim] * layers
        self.weights = nn.ModuleList(
            nn.Linear(dims[l], dims[l + 1], bias=True) for l in range(layers)
        )
        self.head = nn.Linear(hidden_dim, num_classes)
        if activation == "relu":
            self.act = nn.ReLU()
        else:
            raise ValueError(f"unsupported activation: {activation}")

    def forward(self, x: torch.Tensor, a_norm: torch.Tensor,
                readout: int) -> torch.Tensor:
        """x: [n, in_dim], a_norm: [n, n] -> logits for the readout node [C]."""
        h = x
        for l in range(self.layers):
            h = self.act(a_norm @ self.weights[l](h))
        return self.head(h[readout])
