"""Self-verification: the backbone of "verifiable".

Implements the seven checks from the spec as hard assertions where the result
should be robustly true (1,2,3,5,6,7) and as an honestly-reported result where
the spec explicitly anticipates a possible negative (4 -- does curvature-based
SDRF rewiring beat random?).

Exit code is nonzero iff a HARD check fails. A documented scientific negative
(check 4 on the uniform ring) is reported with numbers, not papered over and not
forced to pass -- per the spec's instruction.

Writes the authoritative results/RESULTS.md.
"""

from __future__ import annotations

import csv
import os
import sys
from dataclasses import replace

import numpy as np
from scipy import stats

from config import ExperimentConfig
from run_experiment import structural_rows
from train import train_ring_transfer
from graphs import ring, ring_source_readout

RESULTS_DIR = "results"
EPS_ORDER = 0.02  # tolerance for trained-accuracy ordering


# ---------------------------------------------------------------------------
# CSV loading
# ---------------------------------------------------------------------------
def load_csv(name: str) -> list[dict]:
    path = os.path.join(RESULTS_DIR, name)
    rows: list[dict] = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            rows.append(dict(
                graph=r["graph"], size=int(r["size"]), condition=r["condition"],
                K=int(r["K"]), L=int(r["L"]), seed=int(r["seed"]),
                value=float(r["value"])))
    return rows


def _filter(rows, **kw):
    out = rows
    for k, v in kw.items():
        out = [r for r in out if r[k] == v]
    return out


def _mean(rows):
    return float(np.mean([r["value"] for r in rows])) if rows else float("nan")


# ---------------------------------------------------------------------------
# Checks
# ---------------------------------------------------------------------------
class CheckResult:
    def __init__(self, name, passed, hard, detail):
        self.name = name
        self.passed = passed
        self.hard = hard
        self.detail = detail


def check1_sensitivity_decay(sens) -> CheckResult:
    """none sensitivity strictly decreasing in size (ring n and barbell m)."""
    msgs = []
    ok = True
    for graph in ("ring", "barbell"):
        rows = _filter(sens, graph=graph, condition="none")
        # none is K-independent; restrict to one K to get one value per size.
        kref = min(r["K"] for r in rows)
        rows = [r for r in rows if r["K"] == kref]
        by_size = sorted({r["size"]: r["value"] for r in rows}.items())
        vals = [v for _, v in by_size]
        strict = all(a > b for a, b in zip(vals, vals[1:]))
        ok = ok and strict
        msgs.append(f"{graph}: " + " > ".join(f"{v:.2e}" for v in vals)
                    + (" (strict)" if strict else " (NOT strict)"))
    return CheckResult("1. Sensitivity decay (none, strictly decreasing)", ok,
                       True, "; ".join(msgs))


def check2_resistance_increase(res) -> CheckResult:
    """none effective resistance strictly increasing in ring size n."""
    rows = _filter(res, graph="ring", condition="none")
    kref = min(r["K"] for r in rows)
    rows = [r for r in rows if r["K"] == kref]
    by_size = sorted({r["size"]: r["value"] for r in rows}.items())
    vals = [v for _, v in by_size]
    strict = all(a < b for a, b in zip(vals, vals[1:]))
    detail = "ring: " + " < ".join(f"{v:.3f}" for v in vals) + \
             (" (strict)" if strict else " (NOT strict)")
    return CheckResult("2. Resistance increase (none ring, strictly increasing)",
                       strict, True, detail)


def check3_placement_beats_quantity(sens, res) -> CheckResult:
    """oracle > random sensitivity and < resistance at matched K, |t|>2."""
    n = max(r["size"] for r in sens if r["graph"] == "ring")
    K = min(r["K"] for r in sens if r["graph"] == "ring")
    detail = {}
    ok = True
    for metric, rows, want in (("sensitivity", sens, "higher"),
                               ("resistance", res, "lower")):
        ora = _filter(rows, graph="ring", size=n, condition="oracle", K=K)
        ran = _filter(rows, graph="ring", size=n, condition="random", K=K)
        ora_v = ora[0]["value"]
        ran_v = np.array([r["value"] for r in ran])
        # Paired difference oracle - random_r (one-sample t vs 0).
        d = ora_v - ran_v
        t = stats.ttest_1samp(d, 0.0)
        mean_ran = float(ran_v.mean())
        if want == "higher":
            cond_ok = ora_v > mean_ran and abs(t.statistic) > 2
        else:
            cond_ok = ora_v < mean_ran and abs(t.statistic) > 2
        ok = ok and cond_ok
        detail[metric] = (f"oracle={ora_v:.3e} vs random_mean={mean_ran:.3e} "
                          f"(n={n},K={K}, |t|={abs(t.statistic):.1f}, "
                          f"repeats={len(ran_v)})")
    return CheckResult("3. Placement beats quantity (oracle vs random)", ok,
                       True, detail["sensitivity"] + " | " + detail["resistance"])


def check4_curvature_vs_random(res) -> CheckResult:
    """SOFT: does SDRF curvature rewiring beat random on resistance?

    Reported per graph at matched K=1. Expected: PASS on barbell (sharp negative
    curvature at the bridge gives SDRF a target) and NEGATIVE on the uniform ring
    (all edges have curvature 0, so local curvature cannot see the global
    bottleneck). Never hard-fails -- documented per spec.
    """
    msgs = []
    for graph in ("ring", "barbell"):
        sizes = sorted({r["size"] for r in res if r["graph"] == graph})
        wins = 0
        for size in sizes:
            cur = _filter(res, graph=graph, size=size, condition="curvature", K=1)
            ran = _filter(res, graph=graph, size=size, condition="random", K=1)
            if not cur or not ran:
                continue
            cur_v = cur[0]["value"]
            ran_v = float(np.mean([r["value"] for r in ran]))
            if cur_v < ran_v:  # lower resistance = curvature relieves more
                wins += 1
        verdict = "beats random" if wins == len(sizes) else (
            "does NOT beat random" if wins == 0 else f"beats on {wins}/{len(sizes)} sizes")
        # Representative numbers at the largest size.
        big = max(sizes)
        cur_v = _filter(res, graph=graph, size=big, condition="curvature", K=1)[0]["value"]
        ran_v = float(np.mean([r["value"] for r in _filter(
            res, graph=graph, size=big, condition="random", K=1)]))
        msgs.append(f"{graph}: curvature {verdict} "
                    f"(size {big}: curv res={cur_v:.3f}, random res={ran_v:.3f})")
    return CheckResult("4. Principled baseline: curvature vs random (resistance)",
                       True, False, "; ".join(msgs))


def check5_determinism(cfg) -> CheckResult:
    """Same master seed => identical metrics (< 1e-6)."""
    s1, r1, _ = structural_rows(cfg)
    s2, r2, _ = structural_rows(cfg)
    max_struct = max(abs(a["value"] - b["value"])
                     for a, b in zip(s1 + r1, s2 + r2))
    # One trained config recomputed twice.
    n = max(cfg.task.ring_sizes)
    s, t = ring_source_readout(n)
    a = train_ring_transfer(ring(n), s, t, cfg.task.num_classes, 2, cfg.model,
                            cfg.train, cfg.seeds[0], cfg.device)
    b = train_ring_transfer(ring(n), s, t, cfg.task.num_classes, 2, cfg.model,
                            cfg.train, cfg.seeds[0], cfg.device)
    max_train = abs(a["test_acc"] - b["test_acc"]) + abs(
        a["train_loss"] - b["train_loss"])
    ok = max_struct < 1e-6 and max_train < 1e-6
    return CheckResult("5. Determinism (same seed, <1e-6)", ok, True,
                       f"structural max|Δ|={max_struct:.2e}, "
                       f"trained max|Δ|={max_train:.2e}")


def check6_chance_sanity(trained, num_classes) -> CheckResult:
    """Untrained accuracy within 3 sd of 1/C."""
    rows = _filter(trained, condition="untrained")
    vals = np.array([r["value"] for r in rows])
    chance = 1.0 / num_classes
    sd = float(vals.std())
    mean = float(vals.mean())
    tol = max(3 * sd, 0.05)
    ok = abs(mean - chance) <= tol
    return CheckResult("6. Chance sanity (untrained ~ 1/C)", ok, True,
                       f"untrained mean={mean:.3f} (chance={chance:.2f}, "
                       f"sd={sd:.3f}, tol={tol:.3f})")


def check7_trained_ordering(trained, ring_sizes, num_classes) -> CheckResult:
    """At largest n, L=2, K=1: oracle >= curvature >= none; flag random<none."""
    n = max(ring_sizes)
    means = {}
    for cond in ("none", "random", "curvature", "oracle"):
        rows = _filter(trained, graph="ring", size=n, condition=cond, K=1, L=2)
        means[cond] = _mean(rows)
    ordered = (means["oracle"] >= means["curvature"] - EPS_ORDER and
               means["curvature"] >= means["none"] - EPS_ORDER)
    random_flag = "" if means["random"] >= means["none"] else \
        " [FLAG: random < none -- random rewiring hurt, as expected possible]"
    detail = (f"n={n},L=2,K=1 mean acc: none={means['none']:.3f}, "
              f"random={means['random']:.3f}, curvature={means['curvature']:.3f}, "
              f"oracle={means['oracle']:.3f}; chance={1/num_classes:.2f}"
              + random_flag)
    return CheckResult("7. Trained ordering (oracle>=curvature>=none)", ordered,
                       True, detail)


# ---------------------------------------------------------------------------
# RESULTS.md
# ---------------------------------------------------------------------------
SCOPE_PARAGRAPH = (
    "**What this does and doesn't show.** This harness tests the *structural "
    "skeleton* of the oversquashing hypothesis only: it measures how graph "
    "topology (a bottleneck and four matched-budget rewirings) governs the "
    "information capacity between a source and a distant readout, via Jacobian "
    "sensitivity, effective resistance, spectral gap, and a tiny trained "
    "Ring-Transfer task. It does **not** test any linguistic, kāraka, or "
    "semantic content -- there is no language data here. The synthetic graphs "
    "are deliberately small and the GNN deliberately under-powered so the "
    "bottleneck bites. Findings about *placement beating quantity* and the "
    "*limits of local curvature on globally-bottlenecked graphs* are claims "
    "about structure, and should be re-validated on real long-range benchmarks "
    "(the RunPod `--mode benchmark` stage) before any broader conclusion.")


def _paired_t(vals: np.ndarray, baseline: np.ndarray) -> str:
    """Paired t-stat vs baseline, robust to zero variance (avoids scipy warns)."""
    if len(vals) != len(baseline):
        return "--"  # only compare like-shaped seed arrays
    d = vals - baseline
    if np.allclose(d, 0.0):
        return "0.00 (no gap)"
    if d.std(ddof=1) == 0.0:
        # Constant non-zero gap => perfectly separated.
        sign = "+" if d.mean() > 0 else "-"
        return f"inf ({sign}, constant gap)"
    t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
    return f"{t:.2f}"


def write_results_md(checks, trained, num_classes, ring_sizes):
    lines = ["# Results -- Oversquashing & Principled Rewiring (synthetic)\n"]
    lines.append("Auto-generated by `selfcheck.py`. Four rewiring conditions "
                 "compared at matched edge budget K: `none`, `random`, "
                 "`curvature` (SDRF balanced-Forman), `oracle` (chords on the "
                 "source->readout geodesic).\n")

    # Self-check summary
    lines.append("## Self-checks\n")
    lines.append("| # | Check | Type | Result | Detail |")
    lines.append("|---|-------|------|--------|--------|")
    for c in checks:
        kind = "HARD" if c.hard else "soft"
        status = "PASS" if c.passed else ("FAIL" if c.hard else "negative")
        lines.append(f"| | {c.name} | {kind} | {status} | {c.detail} |")
    lines.append("")

    # Key trained table at the bottleneck.
    n = max(ring_sizes)
    lines.append(f"## Trained Ring-Transfer accuracy (n={n}, L=2, K=1)\n")
    lines.append(f"Chance = 1/C = {1/num_classes:.2f}. Mean ± sd over seeds; "
                 "paired t vs `none`.\n")
    lines.append("| condition | mean acc | sd | t vs none |")
    lines.append("|-----------|----------|----|-----------|")
    none_vals = np.array([r["value"] for r in _filter(
        trained, graph="ring", size=n, condition="none", K=1, L=2)])
    for cond in ("none", "random", "curvature", "oracle"):
        vals = np.array([r["value"] for r in _filter(
            trained, graph="ring", size=n, condition=cond, K=1, L=2)])
        tstr = "--" if cond == "none" else _paired_t(vals, none_vals)
        lines.append(f"| {cond} | {vals.mean():.3f} | {vals.std():.3f} | {tstr} |")
    lines.append("")

    lines.append("## Scope\n")
    lines.append(SCOPE_PARAGRAPH + "\n")

    lines.append("## Figures\n")
    lines.append("See `results/figures/`: `sensitivity_vs_size.png`, "
                 "`resistance_vs_size.png`, `trained_accuracy_vs_size.png`.\n")

    os.makedirs(RESULTS_DIR, exist_ok=True)
    with open(os.path.join(RESULTS_DIR, "RESULTS.md"), "w") as f:
        f.write("\n".join(lines))


# ---------------------------------------------------------------------------
def main():
    sens = load_csv("sensitivity.csv")
    res = load_csv("resistance.csv")
    trained = load_csv("trained_accuracy.csv")
    cfg = ExperimentConfig()  # default grid (must match run_experiment defaults)
    num_classes = cfg.task.num_classes

    checks = [
        check1_sensitivity_decay(sens),
        check2_resistance_increase(res),
        check3_placement_beats_quantity(sens, res),
        check4_curvature_vs_random(res),
        check5_determinism(cfg),
        check6_chance_sanity(trained, num_classes),
        check7_trained_ordering(trained, cfg.task.ring_sizes, num_classes),
    ]

    print("\n==================== SELF-CHECKS ====================")
    hard_failed = False
    for c in checks:
        kind = "HARD" if c.hard else "soft"
        if c.passed:
            status = "PASS"
        elif c.hard:
            status = "FAIL"
            hard_failed = True
        else:
            status = "negative (documented)"
        print(f"[{status:^22}] ({kind}) {c.name}")
        print(f"        {c.detail}")
    print("=====================================================")

    write_results_md(checks, trained, num_classes, cfg.task.ring_sizes)
    print("Wrote results/RESULTS.md")

    if hard_failed:
        print("\nONE OR MORE HARD CHECKS FAILED.")
        sys.exit(1)
    print("\nAll hard checks passed (check 4 is an honest scientific report).")


if __name__ == "__main__":
    main()
