"""Orchestrates the full synthetic grid and writes results/.

Outputs (tidy long format CSVs):
    results/sensitivity.csv       graph,size,condition,K,L,seed,value
    results/resistance.csv        graph,size,condition,K,L,seed,value
    results/trained_accuracy.csv  graph,size,condition,K,L,seed,value

Structural diagnostics (sensitivity, resistance, spectral gap) are training-free
and deterministic. Trained accuracy averages over >=5 model seeds.

The condition-builders and row-generators are importable so selfcheck.py can
recompute them for the determinism check without duplicating logic.
"""

from __future__ import annotations

import argparse
import csv
import os
from dataclasses import replace

import numpy as np

from config import CONDITIONS, ExperimentConfig
from diagnostics import effective_resistance, jacobian_sensitivity, spectral_gap
from graphs import (Graph, add_oracle_edges, add_random_edges, barbell, ring,
                    ring_source_readout)
from curvature import sdrf_rewire
from train import train_ring_transfer, untrained_accuracy


# ---------------------------------------------------------------------------
# Condition builders
# ---------------------------------------------------------------------------
def random_placement_seed(master: int, size: int, L: int, K: int,
                          repeat: int) -> int:
    """Stable per-placement seed so random rewiring is reproducible."""
    return int(np.array([master, size, L, K, repeat]) @ np.array(
        [1_000_003, 10_007, 101, 13, 1]) % (2**31 - 1))


def build_condition_graph(base: Graph, source: int, readout: int,
                          condition: str, k: int,
                          rng: np.random.Generator | None) -> Graph:
    """Return the rewired graph for a condition at budget k (immutable)."""
    if condition == "none":
        return base
    if condition == "oracle":
        return add_oracle_edges(base, source, readout, k)
    if condition == "curvature":
        return sdrf_rewire(base, k)
    if condition == "random":
        assert rng is not None, "random condition needs an rng"
        return add_random_edges(base, k, rng)
    raise ValueError(f"unknown condition: {condition}")


# ---------------------------------------------------------------------------
# Structural diagnostics rows (training-free)
# ---------------------------------------------------------------------------
def structural_rows(cfg: ExperimentConfig
                    ) -> tuple[list[dict], list[dict], list[dict]]:
    """Return (sensitivity, resistance, spectral_gap) rows for rings + barbell.

    Structural diagnostics are depth-independent (resistance, spectral) or use a
    single FIXED probe depth (sensitivity, see ModelConfig.probe_depth), so we do
    NOT loop over the model's training layers here. The ``L`` column records the
    probe depth for sensitivity and is set to the same constant for resistance /
    spectral so the tidy schema stays uniform.

    For random conditions we emit one row per placement repeat (seed = repeat
    index). Deterministic conditions use seed = -1.
    """
    D = cfg.model.probe_depth
    sens_rows: list[dict] = []
    res_rows: list[dict] = []
    spec_rows: list[dict] = []

    def emit(graph_kind: str, size: int, source: int, readout: int):
        for K in cfg.rewire.budgets:
            base = _base_graph(graph_kind, size)
            for cond in CONDITIONS:
                if cond == "random":
                    for r in range(cfg.rewire.random_repeats):
                        seed = random_placement_seed(cfg.master_seed, size, D,
                                                     K, r)
                        rng = np.random.default_rng(seed)
                        g = build_condition_graph(base, source, readout, cond,
                                                  K, rng)
                        _append_struct(sens_rows, res_rows, spec_rows,
                                       graph_kind, size, cond, K, D, r, g,
                                       source, readout)
                else:
                    g = build_condition_graph(base, source, readout, cond, K,
                                              None)
                    _append_struct(sens_rows, res_rows, spec_rows, graph_kind,
                                   size, cond, K, D, -1, g, source, readout)

    # Ring-Transfer graphs.
    for n in cfg.task.ring_sizes:
        s, t = ring_source_readout(n)
        emit("ring", n, s, t)
    # Barbell graphs (auxiliary structural probe).
    for m in cfg.task.barbell_sizes:
        _, bs, bt = barbell(m)
        emit("barbell", m, bs, bt)

    return sens_rows, res_rows, spec_rows


def _base_graph(graph_kind: str, size: int) -> Graph:
    if graph_kind == "ring":
        return ring(size)
    if graph_kind == "barbell":
        g, _, _ = barbell(size)
        return g
    raise ValueError(graph_kind)


def _append_struct(sens_rows, res_rows, spec_rows, graph_kind, size, cond, K, D,
                   seed, g, source, readout):
    sens = jacobian_sensitivity(g, source, readout, D)
    res = effective_resistance(g, source, readout)
    gap = spectral_gap(g)
    base = dict(graph=graph_kind, size=size, condition=cond, K=K, L=D, seed=seed)
    sens_rows.append({**base, "metric": "sensitivity", "value": sens})
    res_rows.append({**base, "metric": "resistance", "value": res})
    spec_rows.append({**base, "metric": "spectral_gap", "value": gap})


# ---------------------------------------------------------------------------
# Trained accuracy rows
# ---------------------------------------------------------------------------
def trained_rows(cfg: ExperimentConfig) -> list[dict]:
    rows: list[dict] = []
    for n in cfg.task.ring_sizes:
        s, t = ring_source_readout(n)
        for L in cfg.model.layers:
            for K in cfg.rewire.budgets:
                base = ring(n)
                for cond in CONDITIONS:
                    for seed in cfg.seeds:
                        rng = None
                        if cond == "random":
                            pseed = random_placement_seed(cfg.master_seed, n, L,
                                                          K, seed)
                            rng = np.random.default_rng(pseed)
                        g = build_condition_graph(base, s, t, cond, K, rng)
                        out = train_ring_transfer(
                            g, s, t, cfg.task.num_classes, L, cfg.model,
                            cfg.train, seed, cfg.device)
                        rows.append(dict(graph="ring", size=n, condition=cond,
                                         K=K, L=L, seed=seed,
                                         metric="test_accuracy",
                                         value=out["test_acc"]))
                # Untrained chance-sanity rows (raw ring).
                for seed in cfg.seeds:
                    acc = untrained_accuracy(ring(n), s, t,
                                             cfg.task.num_classes, L, cfg.model,
                                             seed, cfg.device)
                    rows.append(dict(graph="ring", size=n, condition="untrained",
                                     K=0, L=L, seed=seed,
                                     metric="test_accuracy", value=acc))
    return rows


# ---------------------------------------------------------------------------
# IO
# ---------------------------------------------------------------------------
_FIELDS = ["graph", "size", "condition", "K", "L", "seed", "metric", "value"]


def write_csv(path: str, rows: list[dict]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=_FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def _compact_table(rows: list[dict], title: str, max_rows: int = 12) -> str:
    head = f"\n[{title}] showing up to {max_rows} rows:\n"
    head += "  " + " | ".join(_FIELDS) + "\n"
    for r in rows[:max_rows]:
        head += "  " + " | ".join(f"{r[k]:.4g}" if isinstance(r[k], float)
                                  else str(r[k]) for k in _FIELDS) + "\n"
    return head


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["synthetic", "benchmark"],
                    default="synthetic")
    ap.add_argument("--device", choices=["cpu", "mps"], default="cpu")
    ap.add_argument("--seeds", type=int, nargs="+", default=None)
    ap.add_argument("--master-seed", type=int, default=0)
    args = ap.parse_args()

    if args.mode == "benchmark":
        raise SystemExit(
            "benchmark mode is the RunPod stage; not part of the synthetic "
            "harness. See README / requirements-benchmark.txt.")

    cfg = ExperimentConfig(mode="synthetic", device=args.device,
                           master_seed=args.master_seed)
    if args.seeds is not None:
        cfg = replace(cfg, seeds=tuple(args.seeds))

    print(f"== oversquash-rewiring | mode={cfg.mode} device={cfg.device} "
          f"seeds={cfg.seeds} ==")

    print("[1/3] structural diagnostics (sensitivity, resistance, spectral) ...")
    sens_rows, res_rows, spec_rows = structural_rows(cfg)
    write_csv(os.path.join(cfg.results_dir, "sensitivity.csv"), sens_rows)
    write_csv(os.path.join(cfg.results_dir, "resistance.csv"), res_rows)
    write_csv(os.path.join(cfg.results_dir, "spectral_gap.csv"), spec_rows)
    print(_compact_table([r for r in sens_rows if r["graph"] == "ring"
                          and r["condition"] == "none" and r["K"] == 1],
                         f"ring none sensitivity (probe depth L={cfg.model.probe_depth})"))

    print("[2/3] trained Ring-Transfer accuracy ...")
    tr_rows = trained_rows(cfg)
    write_csv(os.path.join(cfg.results_dir, "trained_accuracy.csv"), tr_rows)

    # Compact trained summary: mean acc at largest n, L=2, K=1 per condition.
    big_n = max(cfg.task.ring_sizes)
    summary = {}
    for r in tr_rows:
        if r["size"] == big_n and r["L"] == 2 and r["K"] in (0, 1):
            summary.setdefault(r["condition"], []).append(r["value"])
    print(f"\n  mean test acc at n={big_n}, L=2, K=1 (chance={1/cfg.task.num_classes:.2f}):")
    for cond in ["untrained", "none", "random", "curvature", "oracle"]:
        if cond in summary:
            vals = summary[cond]
            print(f"    {cond:10s} {np.mean(vals):.3f} +/- {np.std(vals):.3f}")

    print("\n[3/3] wrote results/{sensitivity,resistance,trained_accuracy}.csv")
    print("Next: python selfcheck.py && python plots.py")


if __name__ == "__main__":
    main()
