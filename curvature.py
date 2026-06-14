"""Balanced Forman curvature and SDRF-style rewiring.

Reference
---------
Topping, Di Giovanni, Chamberlain, Dong, Bronstein (2022),
"Understanding over-squashing and bottlenecks on graphs via curvature"
(ICLR 2022). See Eq. (3) / Definition 1 for the balanced Forman curvature and
Algorithm 1 (SDRF) for the stochastic-discrete-Ricci-flow rewiring we adapt.

Balanced Forman curvature of an existing edge (i, j) with degrees d_i, d_j:

    Ric(i, j) =
        2/d_i + 2/d_j - 2
        + 2 * |#_triangles| / max(d_i, d_j)
        + |#_triangles| / min(d_i, d_j)
        + (gamma_max)^{-1} * (|#_4cycles_i| + |#_4cycles_j|)

where
    #_triangles(i, j) = common neighbours of i and j (nodes forming a 3-cycle),
    #_4cycles_k       = neighbours of k (other than the shared triangle nodes
                        and the other endpoint) that close a 4-cycle through the
                        edge without being part of a triangle,
    gamma_max         = the maximal number of 4-cycles based at i or j sharing a
                        common node (the normalising constant from Def. 1).

This is the *balanced* form; with no triangles or 4-cycles it reduces to
2/d_i + 2/d_j - 2, which is strongly negative for long chains/rings -> exactly
the bottleneck signature we want to relieve.

We implement it exactly (correctness over speed; graphs here are tiny) and use
it for SDRF-style rewiring at a matched edge budget K.
"""

from __future__ import annotations

import numpy as np

from graphs import Graph


def _neighbor_sets(g: Graph) -> list[set[int]]:
    nbrs: list[set[int]] = [set() for _ in range(g.n)]
    for (a, b) in g.edges:
        nbrs[a].add(b)
        nbrs[b].add(a)
    return nbrs


def balanced_forman_curvature(g: Graph, i: int, j: int,
                              nbrs: list[set[int]] | None = None) -> float:
    """Balanced Forman curvature of edge (i, j). Requires (i, j) in graph."""
    if nbrs is None:
        nbrs = _neighbor_sets(g)
    if j not in nbrs[i]:
        raise ValueError(f"({i}, {j}) is not an edge")

    d_i = len(nbrs[i])
    d_j = len(nbrs[j])
    if d_i <= 1 or d_j <= 1:
        # Degenerate endpoint: only the base term is well defined.
        return 2.0 / d_i + 2.0 / d_j - 2.0

    # Triangles: common neighbours of i and j.
    triangles = (nbrs[i] & nbrs[j]) - {i, j}
    num_tri = len(triangles)

    d_max = max(d_i, d_j)
    d_min = min(d_i, d_j)

    # 4-cycle neighbours: neighbours of i (resp. j), excluding the other
    # endpoint and the triangle nodes, that connect to a neighbour of j (resp.
    # i) without themselves being shared (i.e. form a genuine 4-cycle).
    def four_cycle_nodes(a: int, b: int) -> set[int]:
        out: set[int] = set()
        for k in nbrs[a]:
            if k == b or k in triangles or k == a:
                continue
            # k closes a 4-cycle i-?-?-j if k has a neighbour (other than a)
            # that is also a neighbour of b and is not a triangle node.
            for w in nbrs[k]:
                if w == a or w == b:
                    continue
                if w in nbrs[b] and w not in triangles:
                    out.add(k)
                    break
        return out

    four_i = four_cycle_nodes(i, j)
    four_j = four_cycle_nodes(j, i)

    # gamma_max: maximal number of 4-cycles sharing a common node (Def. 1).
    # Count, for each candidate "w" bridging the 4-cycle, how many such cycles
    # pass through it; take the max. Falls back to 1 to avoid division by zero.
    bridge_counts: dict[int, int] = {}
    for k in four_i:
        for w in nbrs[k]:
            if w in nbrs[j] and w not in triangles and w not in (i, j):
                bridge_counts[w] = bridge_counts.get(w, 0) + 1
    for k in four_j:
        for w in nbrs[k]:
            if w in nbrs[i] and w not in triangles and w not in (i, j):
                bridge_counts[w] = bridge_counts.get(w, 0) + 1
    gamma_max = max(bridge_counts.values()) if bridge_counts else 1
    gamma_max = max(gamma_max, 1)

    ric = (
        2.0 / d_i
        + 2.0 / d_j
        - 2.0
        + 2.0 * num_tri / d_max
        + (num_tri / d_min if d_min > 0 else 0.0)
        + (len(four_i) + len(four_j)) / gamma_max
    )
    return float(ric)


def all_edge_curvatures(g: Graph) -> dict[tuple[int, int], float]:
    nbrs = _neighbor_sets(g)
    return {
        (i, j): balanced_forman_curvature(g, i, j, nbrs)
        for (i, j) in g.edges
    }


def min_curvature(g: Graph) -> float:
    cur = all_edge_curvatures(g)
    return min(cur.values()) if cur else 0.0


def sdrf_rewire(g: Graph, k: int) -> Graph:
    """SDRF-style rewiring at matched budget K (deterministic, greedy).

    Algorithm 1 of Topping et al. (2022), made deterministic for reproducibility:

    Repeat K times:
      1. Find the edge (i, j) with the most negative balanced-Forman curvature
         (the worst bottleneck).
      2. Among candidate non-edges connecting a neighbour of i to a neighbour of
         j (the "support" edges that can flatten that bottleneck), add the one
         that maximally increases the minimal curvature over the whole graph.
      3. Recompute and repeat.

    We pick the candidate maximising the post-add minimum curvature (a global
    improvement proxy), breaking ties by smaller (a, b) for determinism.
    """
    out = g
    for _ in range(k):
        cur = all_edge_curvatures(out)
        if not cur:
            break
        # 1. worst (most negative) edge.
        (i, j) = min(cur.items(), key=lambda kv: (kv[1], kv[0]))[0]
        nbrs = _neighbor_sets(out)

        # 2. candidate support edges: neighbour of i to neighbour of j.
        candidates: set[tuple[int, int]] = set()
        for u in nbrs[i] | {i}:
            for v in nbrs[j] | {j}:
                if u == v:
                    continue
                a, b = (u, v) if u < v else (v, u)
                if not out.has_edge(a, b):
                    candidates.add((a, b))

        if not candidates:
            # No support edge available; fall back to global min-curvature add.
            candidates = set(out.non_edges())
            if not candidates:
                break

        best_edge = None
        best_score = -np.inf
        for (a, b) in sorted(candidates):
            trial = out.add_edges([(a, b)])
            score = min_curvature(trial)
            if score > best_score:
                best_score = score
                best_edge = (a, b)

        if best_edge is None:
            break
        out = out.add_edges([best_edge])
    return out
