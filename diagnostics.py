"""Structural diagnostics of oversquashing.

Three measures, computed per (graph, condition):

1. Jacobian sensitivity  ||d h_readout / d x_source||_F  on a *linear* GNN.
   This is the primary structural signal: how much the readout embedding can
   respond to a perturbation of the source features. It decays as the bottleneck
   tightens -> the definition of oversquashing.

2. Effective resistance R_eff(s, t) = (e_s - e_t)^T L^+ (e_s - e_t), from the
   Moore-Penrose pseudoinverse of the combinatorial Laplacian L = D - A. A
   rigorous, cheap, monotone proxy for oversquashing (higher resistance = harder
   to pass information).

3. Spectral gap lambda_2 of the symmetric normalized Laplacian. Reported for
   completeness; smaller gap = worse bottleneck.

All three are deterministic functions of the graph (the linear-GNN weights for
the Jacobian are fixed to identity-like maps, so the sensitivity reflects the
*topology*, not random init).
"""

from __future__ import annotations

import numpy as np
import torch

from graphs import Graph


def jacobian_sensitivity(g: Graph, source: int, readout: int, layers: int,
                         hidden_dim: int = 1) -> float:
    """||d h_readout / d x_source||_F on a linear GNN with fixed weights.

    The linear GNN computes H_{l+1} = A_norm @ H_l (weights = identity), so the
    map x -> h_readout is exactly A_norm^L. The Frobenius norm of the
    source->readout block of A_norm^L is the structural sensitivity. We compute
    it via autograd to mirror the trained-model code path exactly.
    """
    a_norm = g.normalized_adjacency(dtype=torch.float64)
    # Single-feature-channel probe; identity weights => map is A_norm^L.
    x = torch.zeros((g.n, 1), dtype=torch.float64, requires_grad=True)
    h = x
    for _ in range(layers):
        h = a_norm @ h
    # d h[readout] / d x  -> the readout row of A_norm^L. We want the entry at
    # the source column; grad of h[readout] wrt x gives the whole row.
    grad = torch.autograd.grad(h[readout, 0], x, retain_graph=False)[0]
    sens = grad[source, 0].abs().item()
    return float(sens)


def effective_resistance(g: Graph, source: int, readout: int) -> float:
    """R_eff(s, t) from the Laplacian pseudoinverse (combinatorial L = D - A)."""
    a = g.adjacency(dtype=torch.float64).numpy()
    deg = a.sum(axis=1)
    lap = np.diag(deg) - a
    l_pinv = np.linalg.pinv(lap, hermitian=True)
    e = np.zeros(g.n)
    e[source] = 1.0
    e[readout] = -1.0
    r = float(e @ l_pinv @ e)
    return r


def spectral_gap(g: Graph) -> float:
    """lambda_2 of the symmetric normalized Laplacian L_sym = I - A_norm(no loop).

    Uses the standard normalized Laplacian (no self-loops) so that the smallest
    eigenvalue is 0 and lambda_2 is the algebraic connectivity proxy.
    """
    a = g.adjacency(dtype=torch.float64).numpy()
    deg = a.sum(axis=1)
    # Guard isolated nodes.
    d_inv_sqrt = np.where(deg > 0, deg ** -0.5, 0.0)
    l_sym = np.eye(g.n) - (d_inv_sqrt[:, None] * a * d_inv_sqrt[None, :])
    # Symmetrize for numerical safety.
    l_sym = 0.5 * (l_sym + l_sym.T)
    eigvals = np.linalg.eigvalsh(l_sym)
    eigvals = np.sort(eigvals)
    return float(eigvals[1]) if len(eigvals) > 1 else 0.0


def all_diagnostics(g: Graph, source: int, readout: int, layers: int) -> dict:
    return {
        "sensitivity": jacobian_sensitivity(g, source, readout, layers),
        "resistance": effective_resistance(g, source, readout),
        "spectral_gap": spectral_gap(g),
    }
