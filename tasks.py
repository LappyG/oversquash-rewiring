"""Task generators.

Primary: Ring-Transfer (Di Giovanni et al. 2023 / Bodnar et al. style).
A source node holds a one-of-C class label in its features; the diametrically
opposite readout node must output that label. Information must traverse half the
ring, so the bottleneck severity grows with ring size.

Feature layout per node (in_dim = C + 1):
    [ one-hot(class) over C dims , is_source flag ]
Only the source carries a non-zero class one-hot; all other nodes are zeros with
flag 0. This is a deterministic C-way classification: the dataset for one graph
is exactly the C labellings of the source.

Auxiliary: barbell -- used only by the training-free sensitivity probe, so no
feature/label generation is needed for it here.
"""

from __future__ import annotations

import torch

from graphs import Graph


def ring_transfer_in_dim(num_classes: int) -> int:
    return num_classes + 1


def ring_transfer_samples(g: Graph, source: int, num_classes: int,
                          dtype=torch.float64) -> tuple[torch.Tensor, torch.Tensor]:
    """All C labelled inputs for one graph.

    Returns (X, y) where X is [C, n, in_dim] (one input graph per class label)
    and y is [C] the integer labels. Deterministic -- no randomness.
    """
    n = g.n
    in_dim = ring_transfer_in_dim(num_classes)
    xs = torch.zeros((num_classes, n, in_dim), dtype=dtype)
    ys = torch.arange(num_classes, dtype=torch.long)
    for c in range(num_classes):
        xs[c, source, c] = 1.0          # one-hot class on the source
        xs[c, source, num_classes] = 1.0  # is_source flag
    return xs, ys
