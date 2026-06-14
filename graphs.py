"""Graph builders and rewiring operators.

A graph is represented immutably as a frozen ``Graph`` holding:
* ``n``: number of nodes
* ``edges``: a frozenset of undirected edges as sorted ``(i, j)`` tuples (i < j)

All rewiring operators return a *new* ``Graph`` -- nothing is mutated in place.
Adjacency / normalized-adjacency tensors are derived on demand.

The four rewiring conditions live here (``random`` and ``oracle``); the
principled ``curvature`` condition is delegated to ``curvature.py`` to keep the
SDRF formula isolated and well-cited.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable

import numpy as np
import torch


Edge = tuple[int, int]


def _norm_edge(i: int, j: int) -> Edge:
    """Canonical undirected edge with i < j (no self-loops allowed)."""
    if i == j:
        raise ValueError(f"self-loop not allowed: ({i}, {j})")
    return (i, j) if i < j else (j, i)


@dataclass(frozen=True)
class Graph:
    """Immutable simple undirected graph."""

    n: int
    edges: frozenset[Edge]

    # ---- construction helpers -------------------------------------------
    @staticmethod
    def from_edges(n: int, edges: Iterable[Edge]) -> "Graph":
        norm = frozenset(_norm_edge(i, j) for (i, j) in edges)
        return Graph(n=n, edges=norm)

    def add_edges(self, new_edges: Iterable[Edge]) -> "Graph":
        """Return a new graph with extra edges (immutable update)."""
        added = frozenset(_norm_edge(i, j) for (i, j) in new_edges)
        return Graph(n=self.n, edges=self.edges | added)

    def has_edge(self, i: int, j: int) -> bool:
        return _norm_edge(i, j) in self.edges

    def neighbors(self, i: int) -> set[int]:
        out: set[int] = set()
        for (a, b) in self.edges:
            if a == i:
                out.add(b)
            elif b == i:
                out.add(a)
        return out

    def non_edges(self) -> list[Edge]:
        """All candidate (non-existing, non-self) edges."""
        out: list[Edge] = []
        for i in range(self.n):
            for j in range(i + 1, self.n):
                if (i, j) not in self.edges:
                    out.append((i, j))
        return out

    # ---- tensor / matrix views ------------------------------------------
    def adjacency(self, dtype=torch.float64) -> torch.Tensor:
        """Dense adjacency (no self-loops), symmetric, 0/1."""
        a = torch.zeros((self.n, self.n), dtype=dtype)
        for (i, j) in self.edges:
            a[i, j] = 1.0
            a[j, i] = 1.0
        return a

    def normalized_adjacency(self, dtype=torch.float64) -> torch.Tensor:
        """Symmetric normalized adjacency with self-loops.

        A_norm = D^{-1/2} (A + I) D^{-1/2}, where D is the degree of (A + I).
        Used by the GNN message-passing layer.
        """
        a = self.adjacency(dtype=dtype)
        a_hat = a + torch.eye(self.n, dtype=dtype)
        deg = a_hat.sum(dim=1)
        d_inv_sqrt = torch.diag(deg.pow(-0.5))
        return d_inv_sqrt @ a_hat @ d_inv_sqrt

    def degrees(self) -> np.ndarray:
        a = self.adjacency().numpy()
        return a.sum(axis=1).astype(np.int64)


# ---------------------------------------------------------------------------
# Base graph builders
# ---------------------------------------------------------------------------
def ring(n: int) -> Graph:
    """A simple cycle on n nodes: 0-1-2-...-(n-1)-0."""
    edges = [(i, (i + 1) % n) for i in range(n)]
    return Graph.from_edges(n, edges)


def ring_source_readout(n: int) -> tuple[int, int]:
    """Source = node 0, readout = diametrically opposite node n//2."""
    if n % 2 != 0:
        raise ValueError("ring size must be even for a clean diametric readout")
    return 0, n // 2


def barbell(m: int) -> tuple[Graph, int, int]:
    """Two K_m cliques joined by a single bridge edge.

    Returns (graph, source, readout). Source is a corner of cluster 1, readout
    is the far corner of cluster 2. The single bridge is the bottleneck.
    """
    edges: list[Edge] = []
    # cluster 1: nodes [0, m)
    for i in range(m):
        for j in range(i + 1, m):
            edges.append((i, j))
    # cluster 2: nodes [m, 2m)
    for i in range(m, 2 * m):
        for j in range(i + 1, 2 * m):
            edges.append((i, j))
    # bridge between the two innermost nodes
    bridge_a, bridge_b = m - 1, m
    edges.append((bridge_a, bridge_b))
    g = Graph.from_edges(2 * m, edges)
    source, readout = 0, 2 * m - 1
    return g, source, readout


# ---------------------------------------------------------------------------
# Rewiring conditions (random / oracle here; curvature in curvature.py)
# ---------------------------------------------------------------------------
def shortest_path(g: Graph, source: int, readout: int) -> list[int]:
    """BFS shortest path source -> readout (list of node ids inclusive)."""
    from collections import deque

    prev: dict[int, int] = {source: source}
    q = deque([source])
    while q:
        u = q.popleft()
        if u == readout:
            break
        for v in sorted(g.neighbors(u)):
            if v not in prev:
                prev[v] = u
                q.append(v)
    if readout not in prev:
        return []
    path = [readout]
    while path[-1] != source:
        path.append(prev[path[-1]])
    path.reverse()
    return path


def add_random_edges(g: Graph, k: int, rng: np.random.Generator) -> Graph:
    """Add K random non-edges (uniform without replacement)."""
    candidates = g.non_edges()
    if not candidates:
        return g
    k = min(k, len(candidates))
    idx = rng.choice(len(candidates), size=k, replace=False)
    chosen = [candidates[int(t)] for t in np.atleast_1d(idx)]
    return g.add_edges(chosen)


def add_oracle_edges(g: Graph, source: int, readout: int, k: int) -> Graph:
    """Upper-bound reference: add K chords directly on the source->readout path.

    We connect ``source`` to the nodes on the shortest path that are farthest
    along it (closest to the readout but not already adjacent). The first oracle
    edge is source<->readout itself (distance 1), which maximally short-circuits
    the bottleneck. Subsequent edges bisect the remaining path.
    """
    path = shortest_path(g, source, readout)
    if len(path) < 3:
        return g  # already adjacent or trivial

    added: list[Edge] = []
    out = g
    # 1st edge: directly connect source <-> readout.
    targets: list[int] = [readout]
    # Further edges: bisect remaining gaps along the original path to spread
    # short-circuits (still all on the source->readout geodesic).
    interior = path[1:-1]
    while len(targets) < k and interior:
        mid = interior[len(interior) // 2]
        if mid not in targets and mid != source:
            targets.append(mid)
        interior = [x for x in interior if x != mid]

    for t in targets[:k]:
        if t != source and not out.has_edge(source, t):
            out = out.add_edges([(source, t)])
            added.append((source, t))
    return out
