# oversquash-rewiring

A small, fully reproducible harness for studying **oversquashing** and
**principled graph rewiring** in GNNs. It turns a validated micro-result into a
self-checking research scaffold.

> **Self-checking harness; check 4 is a documented genuine negative** — curvature
> rewiring fails on regular bottlenecks by design of the test, not a bug.
> Balanced-Forman curvature is 0 on every edge of a 2-regular ring, so SDRF has
> no local signal for a global bottleneck and loses to random shortcuts; the same
> code beats random on the barbell, where the bridge has curvature −1.5.

## Results at a glance

All figures and CSVs are committed under [`results/`](results/) — you can read
the findings without rerunning anything.

| Oversquashing decay (sensitivity) | Effective resistance | Trained accuracy |
|---|---|---|
| ![sensitivity](results/figures/sensitivity_vs_size.png) | ![resistance](results/figures/resistance_vs_size.png) | ![accuracy](results/figures/trained_accuracy_vs_size.png) |

Source→readout sensitivity collapses ~5 orders of magnitude as the ring grows
(`none`); a single **oracle** edge on the geodesic holds it flat, a **random**
edge helps modestly, and **curvature** tracks `none` on the ring. At the
bottleneck (n=30, L=2) the under-powered GNN solves Ring-Transfer **only** with
the oracle edge (acc 1.00) — everything else sits at chance (0.20). Placement
beats quantity.

The scientific question: on a graph with a topological bottleneck, the
sensitivity of a distant readout node to a source node decays as the bottleneck
tightens (*oversquashing*). At a **matched budget of one added edge**, a
well-placed edge helps far more than a random one — **placement beats quantity**.
The canonical principled baseline to beat is **curvature-based rewiring**
(SDRF / balanced Forman curvature).

The harness compares four rewiring conditions at **matched edge budget K**:

| condition | what it does |
|-----------|--------------|
| `none` | the raw bottlenecked graph (ring / barbell) |
| `random` | add K random edges (averaged over ≥20 placements) |
| `curvature` | add K edges by SDRF-style balanced-Forman curvature — the principled baseline |
| `oracle` | add K chords directly on the source→readout geodesic — upper-bound reference |

## What it measures

Three structural diagnostics ([diagnostics.py](diagnostics.py)) plus a trained task:

- **Jacobian sensitivity** `‖∂h_readout/∂x_source‖` on a *linear* GNN — the
  primary structural signal for oversquashing.
- **Effective resistance** `R_eff(s,t)` from the Laplacian pseudoinverse — a
  rigorous, cheap, monotone proxy.
- **Spectral gap** λ₂ of the normalized Laplacian.
- **Trained Ring-Transfer accuracy** — an under-powered ReLU GNN that must route
  a 5-way label halfway around a ring.

### A note on the sensitivity probe depth

A Jacobian at GNN depth `L` smaller than the source→readout graph distance is
*identically zero* (under-reaching) and cannot show decay. The trained model
deliberately uses shallow `L ∈ {2, 4}` so the bottleneck bites, but the
**structural sensitivity probe uses a single fixed depth** (`ModelConfig.probe_depth`,
default 16 ≥ the largest distance, ring n=30 → distance 15). This makes "fixed L"
in the self-checks literal and the signal non-degenerate. See
[config.py](config.py).

## Setup

```bash
uv venv --python 3.12 && source .venv/bin/activate   # or: python3 -m venv .venv && source .venv/bin/activate
uv pip install -r requirements.txt                   # or: pip install -r requirements.txt
```

Dependencies are only `torch`, `numpy`, `scipy`, `matplotlib`. **No PyTorch
Geometric** is used in synthetic mode — message passing is plain dense
`A_norm @ (H @ W)`. Default device is **CPU** (MPS is flaky and slower for these
tiny graphs; `--device mps` exists but is not recommended).

## Run

```bash
python run_experiment.py --mode synthetic --device cpu --seeds 0 1 2 3 4
python selfcheck.py     # 7 assertions; exits nonzero if a HARD check fails
python plots.py         # 3 figures into results/figures/
```

The full default grid runs on an M1 in well under 10 minutes (~1 min observed).

## Outputs (`results/`)

- `sensitivity.csv`, `resistance.csv`, `spectral_gap.csv`,
  `trained_accuracy.csv` — tidy long format
  (`graph, size, condition, K, L, seed, value`).
- `RESULTS.md` — auto-generated summary: self-check pass/fail with numbers, the
  key trained table, and an honest scope paragraph.
- `figures/` — sensitivity vs size (log-y), resistance vs size, trained accuracy
  vs ring size (±sd bands, dashed chance line).

## Self-checks (the verifiable backbone)

`selfcheck.py` implements seven checks. Six are **HARD** (exit nonzero on
failure); check 4 is reported honestly because the spec anticipates a possible
negative.

1. **Sensitivity decay** — `none` sensitivity strictly decreasing in size (ring & barbell).
2. **Resistance increase** — `none` resistance strictly increasing in ring size.
3. **Placement beats quantity** — `oracle` > `random` sensitivity and < resistance at matched K, |t| > 2.
4. **Principled baseline** (soft) — does `curvature` beat `random` on resistance?
   *Result:* **yes on the barbell** (sharp negative curvature at the bridge gives
   SDRF a target) but **no on the uniform ring** (every edge has curvature 0, so
   local curvature cannot see the global bottleneck). A genuine, documented
   limitation of curvature-based rewiring — not a bug.
5. **Determinism** — same master seed ⇒ identical metrics (< 1e-6).
6. **Chance sanity** — untrained accuracy within 3·sd of 1/C.
7. **Trained ordering** — at the bottleneck (largest n, L=2): `oracle ≥ curvature ≥ none`;
   `random` is *not* assumed to beat `none`.

## Headline finding

At n=30, L=2, K=1 the under-powered GNN **only** solves Ring-Transfer with the
`oracle` edge (acc 1.00); `none`, `random`, and `curvature` all sit at chance
(0.20). Placement beats quantity, and local curvature cannot relieve a global
ring bottleneck.

## Later: scaling to a real benchmark (RunPod)

`--mode benchmark` is reserved for the GPU stage and reuses the same models,
rewiring, diagnostics, and self-checks — only the data/graph source changes, and
PyG becomes an optional extra (`requirements-benchmark.txt`). Debug and lock the
harness on M1 in synthetic mode first; only move to RunPod once `selfcheck.py` is
green. Never burn GPU credits debugging plumbing.

## Repo layout

```
config.py          dataclass configs; synthetic|benchmark switch
graphs.py          graph builders + random/oracle rewiring (immutable Graph)
curvature.py       balanced Forman curvature + SDRF-style rewiring
diagnostics.py     sensitivity, effective resistance, spectral gap
model.py           plain-PyTorch GNN: H <- act(A_norm @ (H @ W))
tasks.py           Ring-Transfer generator (primary) + barbell (aux)
train.py           train/eval loop, strict seed control
run_experiment.py  orchestrates the grid, writes results/
selfcheck.py       the 7 assertions; writes RESULTS.md
plots.py           the 3 figures (light theme)
```
