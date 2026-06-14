"""Figures -- light, calm, restrained.

Three core figures, light background, soft low-contrast palette, thin gridlines:
  1. Sensitivity vs graph size (log-y), one line per condition.
  2. Effective resistance vs graph size, one line per condition.
  3. Trained Ring-Transfer accuracy vs ring size, one line per condition, with
     +/-sd shaded bands and a dashed chance line at 1/C.
"""

from __future__ import annotations

import csv
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from config import ExperimentConfig

RESULTS_DIR = "results"
FIG_DIR = os.path.join(RESULTS_DIR, "figures")

# Soft, low-contrast palette (calm, light theme).
PALETTE = {
    "none": "#9aa3ad",       # muted grey
    "random": "#c9a36b",     # soft ochre
    "curvature": "#6b8fb5",  # soft blue
    "oracle": "#7faa86",     # soft green
}
ORDER = ["none", "random", "curvature", "oracle"]


def _style():
    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.edgecolor": "#cccccc",
        "axes.linewidth": 0.8,
        "axes.grid": True,
        "grid.color": "#e8e8e8",
        "grid.linewidth": 0.6,
        "font.size": 10,
        "axes.titlesize": 11,
        "axes.titleweight": "normal",
        "legend.frameon": False,
        "figure.dpi": 130,
    })


def load_csv(name):
    rows = []
    with open(os.path.join(RESULTS_DIR, name), newline="") as f:
        for r in csv.DictReader(f):
            rows.append(dict(graph=r["graph"], size=int(r["size"]),
                             condition=r["condition"], K=int(r["K"]),
                             L=int(r["L"]), seed=int(r["seed"]),
                             value=float(r["value"])))
    return rows


def _series(rows, graph, condition, K):
    sel = [r for r in rows if r["graph"] == graph and r["condition"] == condition
           and r["K"] == K]
    by_size = {}
    for r in sel:
        by_size.setdefault(r["size"], []).append(r["value"])
    sizes = sorted(by_size)
    means = [float(np.mean(by_size[s])) for s in sizes]
    sds = [float(np.std(by_size[s])) for s in sizes]
    return np.array(sizes), np.array(means), np.array(sds)


def fig_structural(rows, ylabel, fname, logy, title, K=1):
    _style()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    for cond in ORDER:
        x, m, _ = _series(rows, "ring", cond, K)
        if len(x) == 0:
            continue
        ax.plot(x, m, "-o", color=PALETTE[cond], label=cond, linewidth=1.6,
                markersize=4)
    if logy:
        ax.set_yscale("log")
    ax.set_xlabel("ring size n")
    ax.set_ylabel(ylabel)
    ax.set_title(title)
    ax.legend(title=f"condition (K={K})")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, fname))
    plt.close(fig)


def fig_trained(rows, num_classes, fname, K=1, L=2):
    _style()
    fig, ax = plt.subplots(figsize=(5.6, 3.8))
    rows = [r for r in rows if r["L"] == L]
    for cond in ORDER:
        x, m, sd = _series(rows, "ring", cond, K)
        if len(x) == 0:
            continue
        ax.plot(x, m, "-o", color=PALETTE[cond], label=cond, linewidth=1.6,
                markersize=4)
        ax.fill_between(x, m - sd, m + sd, color=PALETTE[cond], alpha=0.15,
                        linewidth=0)
    chance = 1.0 / num_classes
    ax.axhline(chance, linestyle="--", color="#bbbbbb", linewidth=1.0,
               label=f"chance (1/{num_classes})")
    ax.set_xlabel("ring size n")
    ax.set_ylabel("test accuracy")
    ax.set_ylim(-0.02, 1.02)
    ax.set_title(f"Trained Ring-Transfer accuracy (L={L}, K={K})")
    ax.legend(title="condition")
    fig.tight_layout()
    os.makedirs(FIG_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG_DIR, fname))
    plt.close(fig)


def main():
    cfg = ExperimentConfig()
    sens = load_csv("sensitivity.csv")
    res = load_csv("resistance.csv")
    trained = load_csv("trained_accuracy.csv")

    fig_structural(sens, "Jacobian sensitivity  ||dh_t/dx_s||  (log)",
                   "sensitivity_vs_size.png", logy=True,
                   title="Sensitivity vs ring size (oversquashing decay)")
    fig_structural(res, "effective resistance  R_eff(s,t)",
                   "resistance_vs_size.png", logy=False,
                   title="Effective resistance vs ring size")
    fig_trained(trained, cfg.task.num_classes, "trained_accuracy_vs_size.png")

    print(f"Wrote figures to {FIG_DIR}/:")
    for f in ("sensitivity_vs_size.png", "resistance_vs_size.png",
              "trained_accuracy_vs_size.png"):
        print(f"  {f}")


if __name__ == "__main__":
    main()
