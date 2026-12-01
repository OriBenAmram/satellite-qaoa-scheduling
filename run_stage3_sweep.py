"""
Stage 3, item 3.1h - size sweep: how does QAOA compare with random as the
time-window problem grows from 6 to 12 qubits?

For n = 6, 8, 10, 12 targets (= qubits) and the same five seeds:
  - classical optimum by exhaustive enumeration, cross-checked with the DP
  - uniform random: P(opt) = n_optimal / 2^n, P(feas) = n_feasible / 2^n (exact)
  - QAOA at fixed depth P_DEPTH, linear-ramp start + COBYLA, delta chosen by
    lowest <H> from the same grid as the tuning run (never by P(opt))
All probabilities are exact (statevector), no shots.

P_DEPTH = 2 is the depth we can afford on hardware, so the sweep shows how
that same circuit depth holds up as the problem grows.

Outputs:
  results/stage3_sweep.json      all numbers (gitignored)
  docs/figures/size_sweep.png    one chart: P(opt) vs qubits, QAOA vs random,
                                 classical optimum as reference, plus the
                                 12-qubit Stage 2 result (3 satellites x 4
                                 targets) as a separate point
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from hamiltonian import qubo_hamiltonian
from qubo import build_time_window_qubo
from time_window_instance import make_time_window_instance
from run_stage3_tuning import (DELTA_GRID, INSTANCE_SEEDS, classify_basis_states,
                               scaled_hamiltonian, tuned_run)

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

SIZES      = [6, 8, 10, 12]
P_DEPTH    = 2
OUT_PATH   = os.path.join("results", "stage3_sweep.json")
FIG_PATH   = os.path.join("docs", "figures", "size_sweep.png")
STAGE2_JSON = os.path.join("results", "stage2_exact.json")
# Fallback if results/stage2_exact.json is missing (value from docs/DECISIONS.md,
# 2026-12-01: median P(opt) of QAOA p=2, lowest-<H> start, 12 qubits).
STAGE2_P2_MEDIAN_POPT = 0.00043


# ---------------------------------------------------------------------------
# Sweep
# ---------------------------------------------------------------------------

def evaluate(n: int, seed: int) -> dict:
    inst = make_time_window_instance(n, seed=seed)
    H, scale = scaled_hamiltonian(qubo_hamiltonian(build_time_window_qubo(**inst)))
    feasible, optimal, best_reward = classify_basis_states(inst)
    runs = [tuned_run(H, n, P_DEPTH, d, feasible, optimal) for d in DELTA_GRID]
    chosen = min(runs, key=lambda r: r["expectation_value"])          # lowest <H>
    return {
        "n": n, "seed": seed, "optimum": best_reward,
        "n_conflicts": len(inst["conflicts"]),
        "n_feasible": int(feasible.sum()), "n_optimal": int(optimal.sum()),
        "random": {"p_feasible": float(feasible.mean()), "p_optimal": float(optimal.mean())},
        "qaoa": chosen,
    }


def summarise(rows: list[dict]) -> dict:
    """Per size: median / min / max of QAOA P(opt), median random P(opt), ratios."""
    out = {}
    for n in SIZES:
        rs = [r for r in rows if r["n"] == n]
        q = np.array([r["qaoa"]["p_optimal"] for r in rs])
        rnd = np.array([r["random"]["p_optimal"] for r in rs])
        qf = np.array([r["qaoa"]["p_feasible"] for r in rs])
        rf = np.array([r["random"]["p_feasible"] for r in rs])
        out[n] = {
            "qaoa_popt_median": float(np.median(q)),
            "qaoa_popt_min": float(q.min()), "qaoa_popt_max": float(q.max()),
            "random_popt_median": float(np.median(rnd)),
            "ratio_popt_median": float(np.median(q / rnd)),     # per instance, then median
            "qaoa_pfeas_median": float(np.median(qf)),
            "random_pfeas_median": float(np.median(rf)),
            "ratio_pfeas_median": float(np.median(qf / rf)),
        }
    return out


def print_summary(summary: dict) -> None:
    print("\n" + "=" * 84)
    print(f"  SIZE SWEEP (time-window problem, QAOA p={P_DEPTH}, exact, median over "
          f"{len(INSTANCE_SEEDS)} seeds)")
    print("=" * 84)
    print(f"{'qubits':>6}  {'QAOA P(opt)':>11} {'[min, max]':>18} {'random':>9} {'xRandom':>8}"
          f"   {'QAOA P(feas)':>12} {'random':>8} {'xRandom':>8}")
    for n, s in summary.items():
        print(f"{n:>6}  {100 * s['qaoa_popt_median']:10.3f}% "
              f"[{100 * s['qaoa_popt_min']:6.3f}, {100 * s['qaoa_popt_max']:6.3f}]% "
              f"{100 * s['random_popt_median']:8.3f}% {s['ratio_popt_median']:8.1f}"
              f"   {100 * s['qaoa_pfeas_median']:11.2f}% {100 * s['random_pfeas_median']:7.2f}% "
              f"{s['ratio_pfeas_median']:8.1f}")
    print("Classical (DP / OR-Tools): P(opt) = 100% at every size.")


# ---------------------------------------------------------------------------
# Chart
# ---------------------------------------------------------------------------

def stage2_point() -> float:
    """Median P(opt) of Stage 2 QAOA p=2 (12 qubits, 3 satellites x 4 targets)."""
    try:
        with open(STAGE2_JSON) as f:
            data = json.load(f)
        vals = [inst["qaoa"]["2"]["chosen"]["p_optimal"] for inst in data["instances"]]
        return float(np.median(vals))
    except (OSError, KeyError):
        return STAGE2_P2_MEDIAN_POPT


def make_chart(summary: dict, path: str) -> None:
    """
    One chart, log y-axis: fraction of probability on the true optimum.
    Colors are slots 1-3 of the reference categorical palette (validated
    as a set); every series is also direct-labeled and has a distinct marker,
    so identity never depends on color alone.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"
    TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

    ns = np.array(SIZES)
    q_med = np.array([summary[n]["qaoa_popt_median"] for n in SIZES])
    q_min = np.array([summary[n]["qaoa_popt_min"] for n in SIZES])
    q_max = np.array([summary[n]["qaoa_popt_max"] for n in SIZES])
    r_med = np.array([summary[n]["random_popt_median"] for n in SIZES])

    fig, ax = plt.subplots(figsize=(7.5, 4.8), dpi=150)
    fig.patch.set_facecolor("white")

    # Classical optimum: a reference line, not a data series
    ax.axhline(1.0, color=TEXT2, lw=1, ls="--", zorder=1)
    ax.text(6.05, 1.0 * 1.25, "Classical solver (exact): 100%", color=TEXT2, fontsize=9)

    # QAOA: median line + min-max band over the five seeds
    ax.fill_between(ns, q_min, q_max, color=BLUE, alpha=0.15, lw=0, zorder=2)
    ax.plot(ns, q_med, color=BLUE, lw=2, marker="o", ms=8, zorder=4,
            markeredgecolor="white", markeredgewidth=2, label=f"QAOA p={P_DEPTH} (median, min–max band)")
    # Random guessing
    ax.plot(ns, r_med, color=ORANGE, lw=2, marker="s", ms=8, zorder=3,
            markeredgecolor="white", markeredgewidth=2, label="Random guessing")
    # Stage 2 point
    s2 = stage2_point()
    ax.plot([12], [s2], color=AQUA, marker="D", ms=9, ls="none", zorder=5,
            markeredgecolor="white", markeredgewidth=2,
            label="Stage 2: 3 satellites × 4 targets, QAOA p=2")

    # Selective direct labels at the right end of each series (not on every point)
    ax.annotate(f"QAOA  {100 * q_med[-1]:.2f}%", (ns[-1], q_med[-1]), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.annotate(f"Random  {100 * r_med[-1]:.3f}%", (ns[-1], r_med[-1]), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.annotate(f"Stage 2  {100 * s2:.3f}%", (12, s2), xytext=(10, 0),
                textcoords="offset points", va="center", fontsize=9, color=TEXT)

    ax.set_yscale("log")
    ax.set_xticks(ns)
    ax.set_xlim(5.5, 14.2)
    ax.set_xlabel("Number of qubits (= targets)", color=TEXT)
    ax.set_ylabel("P(optimal bitstring)", color=TEXT)
    ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{100 * v:g}%"))
    ax.set_title("Single-satellite time-window problem: probability of measuring the optimum",
                 fontsize=11, color=TEXT, loc="left")

    # Recessive axes and grid
    ax.grid(True, which="major", axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=TEXT2)
    ax.legend(loc="lower left", frameon=False, fontsize=9, labelcolor=TEXT)

    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, facecolor="white")
    plt.close(fig)


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print(f"Stage 3.1h - size sweep | sizes={SIZES} | seeds={INSTANCE_SEEDS} | p={P_DEPTH} "
          f"| delta grid={DELTA_GRID}")
    rows = []
    for n in SIZES:
        t1 = time.time()
        for seed in INSTANCE_SEEDS:
            r = evaluate(n, seed)
            rows.append(r)
            print(f"  n={n:<3} seed={seed:<4} feasible={r['n_feasible']:>4}/{2**n:<5} "
                  f"optimal={r['n_optimal']}  QAOA P(opt)={100 * r['qaoa']['p_optimal']:7.3f}%  "
                  f"random={100 * r['random']['p_optimal']:7.3f}%")
        print(f"  -- n={n} done in {time.time() - t1:.0f}s")

    summary = summarise(rows)
    print_summary(summary)

    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"config": {"sizes": SIZES, "seeds": INSTANCE_SEEDS, "p": P_DEPTH,
                              "delta_grid": DELTA_GRID},
                   "instances": rows, "summary": summary}, f, indent=2)
    make_chart(summary, FIG_PATH)
    print(f"\nSaved {OUT_PATH} and {FIG_PATH}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
