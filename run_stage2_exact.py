"""
Stage 2, item 2.6 - exact-probability evaluation across several instances.

Why this exists
---------------
The 2.5 runner estimated P(feasible) and P(optimal) from 4096 shots. With
only ~6 feasible states out of 4096, that meant 3-8 feasible shots per run:
pure shot noise. Here we instead take the final QAOA statevector and sum
|amplitude|^2 over the feasible / optimal basis states exactly.

What it does
------------
For each instance seed:
  1. Classical reference: enumerate all 2^12 bitstrings to find the feasible
     set and the optimal set, and check the optimum against OR-Tools.
  2. Random baseline, exactly: uniform sampling gives
     P(feas) = |feasible| / 4096 and P(opt) = |optimal| / 4096.
  3. QAOA for p in {1, 2, 3} from N_STARTS random initial angles.
     For each (seed, p) we report:
       - "chosen" run: the start with the LOWEST <H>. This is the run you
         would pick in practice without knowing the answer, so it is not
         selection-biased the way "max P(opt) over starts" was in 2.5.
       - median over starts, to show the typical outcome.

Across seeds we report medians, plus the ratio QAOA / random, which is
the honest question: does QAOA concentrate probability on good states
better than guessing?

No penalty or warm-start tuning here, on purpose (see docs/DECISIONS.md).
Results are saved to results/stage2_exact.json.
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from classical_solver import assignment_reward, ortools_solve
from hamiltonian import qubo_hamiltonian
from optimize import run_qaoa_hamiltonian
from qubo import build_qubo
from satellite_instance import make_instance

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INSTANCE_SEEDS = [42, 0, 7, 99, 123]
P_VALUES       = [1, 2, 3]
N_STARTS       = 5      # random initial angles per (seed, p); ~20 min total
MASTER_SEED    = 0      # seeds the x0 generator for reproducibility
OUT_PATH       = os.path.join("results", "stage2_exact.json")


# ---------------------------------------------------------------------------
# Classical side: which basis states are feasible / optimal?
# ---------------------------------------------------------------------------

def is_feasible(x: np.ndarray, inst: dict) -> bool:
    """Same constraints as the QUBO and OR-Tools (conflicts: same target only)."""
    a = x.reshape(inst["n_satellites"], inst["n_targets"])
    if not np.all(a.sum(axis=1) == 1):   # each satellite: exactly one target
        return False
    if not np.all(a.sum(axis=0) <= 1):   # each target: at most one satellite
        return False
    if np.any(a[~inst["visibility"]]):   # no invisible pairs
        return False
    for ci, ck in inst["conflicts"]:     # conflicting satellites: not same target
        if np.any(a[ci] & a[ck]):
            return False
    return True


def classify_basis_states(inst: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Enumerate all 2^n basis states.

    Index k matches the index of the probabilities array from
    run_qaoa_hamiltonian: bit b of k is qubit b, i.e. x_b = (k >> b) & 1.

    Returns (feasible_mask, optimal_mask, best_reward).
    """
    n = inst["n_satellites"] * inst["n_targets"]
    feasible = np.zeros(2**n, dtype=bool)
    reward = np.full(2**n, -1, dtype=int)
    for k in range(2**n):
        x = np.array([(k >> b) & 1 for b in range(n)], dtype=int)
        if is_feasible(x, inst):
            feasible[k] = True
            reward[k] = assignment_reward(x, inst["rewards"],
                                          inst["n_satellites"], inst["n_targets"])
    best_reward = int(reward.max())
    optimal = feasible & (reward == best_reward)
    return feasible, optimal, best_reward


# ---------------------------------------------------------------------------
# One instance
# ---------------------------------------------------------------------------

def evaluate_instance(seed: int, rng: np.random.Generator) -> dict:
    inst = make_instance(seed=seed)
    n = inst["n_satellites"] * inst["n_targets"]
    H = qubo_hamiltonian(build_qubo(**inst))

    # Classical reference: brute force and OR-Tools must agree
    feasible, optimal, best_reward = classify_basis_states(inst)
    ortools_reward, _ = ortools_solve(**inst)
    assert int(ortools_reward) == best_reward, (
        f"seed={seed}: brute force {best_reward} != OR-Tools {ortools_reward}")

    row = {
        "seed": seed,
        "optimum": best_reward,
        "n_feasible": int(feasible.sum()),
        "n_optimal": int(optimal.sum()),
        # Uniform random guessing, computed exactly (no sampling needed)
        "random": {"p_feasible": feasible.mean(), "p_optimal": optimal.mean()},
        "qaoa": {},
    }
    print(f"\nseed={seed:<4} optimum={best_reward}  "
          f"feasible={row['n_feasible']}/{2**n}  optimal={row['n_optimal']}")

    for p in P_VALUES:
        t0 = time.time()
        runs = []
        for _ in range(N_STARTS):
            x0 = rng.uniform(0, 2 * np.pi, 2 * p)
            res = run_qaoa_hamiltonian(H, n_qubits=n, p=p, x0=x0)
            P = res["probabilities"]
            runs.append({
                "expectation_value": res["expectation_value"],
                "p_feasible": float(P[feasible].sum()),   # exact
                "p_optimal":  float(P[optimal].sum()),    # exact
                "optimal_params": res["optimal_params"].tolist(),
            })
        chosen = min(runs, key=lambda r: r["expectation_value"])  # lowest <H>
        row["qaoa"][p] = {
            "runs": runs,
            "chosen": chosen,
            "median_p_feasible": float(np.median([r["p_feasible"] for r in runs])),
            "median_p_optimal":  float(np.median([r["p_optimal"]  for r in runs])),
        }
        print(f"  p={p}  {time.time() - t0:6.1f}s  chosen(<H>={chosen['expectation_value']:8.2f}): "
              f"P(feas)={100 * chosen['p_feasible']:.3f}%  "
              f"P(opt)={100 * chosen['p_optimal']:.3f}%")
    return row


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def pct(x: float) -> str:
    return f"{100 * x:8.3f}%"


def print_summary(rows: list[dict]) -> None:
    print("\n" + "=" * 78)
    print("  PER-INSTANCE (exact probabilities; QAOA = lowest-<H> start)")
    print("=" * 78)
    print(f"{'seed':>5} {'method':<10} {'P(feas)':>10} {'xRandom':>8} {'P(opt)':>10} {'xRandom':>8}")
    for r in rows:
        rf, ro = r["random"]["p_feasible"], r["random"]["p_optimal"]
        print(f"{r['seed']:>5} {'random':<10} {pct(rf)} {'1.00':>8} {pct(ro)} {'1.00':>8}")
        for p in P_VALUES:
            c = r["qaoa"][p]["chosen"]
            print(f"{'':>5} {'QAOA p=' + str(p):<10} {pct(c['p_feasible'])} "
                  f"{c['p_feasible'] / rf:8.2f} {pct(c['p_optimal'])} {c['p_optimal'] / ro:8.2f}")

    print("\n" + "=" * 78)
    print(f"  MEDIAN ACROSS {len(rows)} INSTANCES")
    print("=" * 78)
    print(f"{'method':<28} {'P(feas)':>10} {'xRandom':>8} {'P(opt)':>10} {'xRandom':>8}")
    med = lambda v: float(np.median(v))
    print(f"{'Random uniform':<28} {pct(med([r['random']['p_feasible'] for r in rows]))} "
          f"{'1.00':>8} {pct(med([r['random']['p_optimal'] for r in rows]))} {'1.00':>8}")
    for p in P_VALUES:
        for label, key_f, key_o in [("lowest <H>", "chosen", "chosen"),
                                    ("median of starts", None, None)]:
            if key_f:
                f = [r["qaoa"][p]["chosen"]["p_feasible"] for r in rows]
                o = [r["qaoa"][p]["chosen"]["p_optimal"] for r in rows]
            else:
                f = [r["qaoa"][p]["median_p_feasible"] for r in rows]
                o = [r["qaoa"][p]["median_p_optimal"] for r in rows]
            # Ratio to random is computed per instance, then the median is taken
            rf = med([fi / r["random"]["p_feasible"] for fi, r in zip(f, rows)])
            ro = med([oi / r["random"]["p_optimal"] for oi, r in zip(o, rows)])
            print(f"{'QAOA p=' + str(p) + ', ' + label:<28} {pct(med(f))} {rf:8.2f} "
                  f"{pct(med(o))} {ro:8.2f}")
    print(f"{'OR-Tools (exact)':<28} {pct(1.0)} {'-':>8} {pct(1.0)} {'-':>8}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print("=" * 78)
    print(f"  Stage 2.6 - exact probabilities | seeds={INSTANCE_SEEDS} | "
          f"p={P_VALUES} | {N_STARTS} starts")
    print("=" * 78)

    rng = np.random.default_rng(MASTER_SEED)
    rows = [evaluate_instance(s, rng) for s in INSTANCE_SEEDS]
    print_summary(rows)

    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"config": {"seeds": INSTANCE_SEEDS, "p_values": P_VALUES,
                              "n_starts": N_STARTS, "master_seed": MASTER_SEED},
                   "instances": rows}, f, indent=2, default=float)
    print(f"\nSaved to {OUT_PATH}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
