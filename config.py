"""Dataclass configs for the oversquashing / rewiring harness.

Two modes are supported via ``ExperimentConfig.mode``:

* ``synthetic`` (default): self-contained, plain-PyTorch, CPU-only by default.
  Runs on an M1 in minutes. No PyTorch Geometric, no dataset downloads.
* ``benchmark``: reserved for the RunPod scaling stage (real datasets, optional
  PyG). The synthetic path never touches it.

Everything here is plain immutable dataclasses; ``run_experiment.py`` reads them.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Literal

Mode = Literal["synthetic", "benchmark"]
Device = Literal["cpu", "mps"]
Condition = Literal["none", "random", "curvature", "oracle"]

# Canonical ordering of the four rewiring conditions used everywhere.
CONDITIONS: tuple[Condition, ...] = ("none", "random", "curvature", "oracle")


@dataclass(frozen=True)
class TaskConfig:
    """Ring-Transfer (primary) and barbell (auxiliary) sweep parameters."""

    # Ring-Transfer
    ring_sizes: tuple[int, ...] = (10, 16, 22, 30)  # even; readout at distance n/2
    num_classes: int = 5  # chance accuracy = 1/C = 0.20
    # Barbell (training-free sensitivity probe only)
    barbell_sizes: tuple[int, ...] = (5, 8, 12, 16)  # cluster size m


@dataclass(frozen=True)
class ModelConfig:
    """Plain-PyTorch GNN: H <- act(A_norm @ (H @ W))."""

    hidden_dim: int = 32
    layers: tuple[int, ...] = (2, 4)  # under-powered on purpose (trained model)
    activation: str = "relu"  # trained model uses ReLU

    # Probe depth for the structural Jacobian sensitivity (diagnostics only).
    # The trained model uses the under-powered depths above; but a Jacobian at
    # depth L < graph-distance is identically zero (under-reaching), so it cannot
    # show decay. We therefore measure structural sensitivity at a single FIXED
    # depth >= the largest source->readout distance in the grid (ring n=30 has
    # distance 15). This makes "fixed L" in selfcheck literal and the signal
    # non-degenerate. Documented in README / RESULTS.md.
    probe_depth: int = 16


@dataclass(frozen=True)
class TrainConfig:
    epochs: int = 200
    lr: float = 1e-2
    weight_decay: float = 5e-4
    # Number of distinct (source-label) training graphs sampled per epoch is
    # implicit in tasks.py; Ring-Transfer is a tiny supervised classification.


@dataclass(frozen=True)
class RewireConfig:
    budgets: tuple[int, ...] = (1, 3)  # matched edge budget K
    random_repeats: int = 20  # >= 20 random placements for paired comparisons


@dataclass(frozen=True)
class ExperimentConfig:
    mode: Mode = "synthetic"
    device: Device = "cpu"
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4)  # >= 5 seeds for trained comparisons
    master_seed: int = 0  # determinism backbone
    task: TaskConfig = field(default_factory=TaskConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    rewire: RewireConfig = field(default_factory=RewireConfig)
    results_dir: str = "results"

    def with_overrides(self, **kwargs) -> "ExperimentConfig":
        """Return a new config with fields replaced (immutable update)."""
        return replace(self, **kwargs)
