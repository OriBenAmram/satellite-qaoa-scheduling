"""
Stage 3, item 3.1g - QAOA tuning on the 6-qubit time-window instance.

Everything here uses exact statevector probabilities (no shots), as in 2.6.

For each instance seed and each depth p:
  1. Build the Hamiltonian and rescale it by its largest non-constant
     coefficient, so one grid of ramp sizes fits every instance. Rescaling
     only changes the units of gamma, never which state is optimal.
  2. For every delta in DELTA_GRID: start from the linear ramp
     linear_ramp_x0(p, delta) and let COBYLA refine the angles.
  3. Keep the delta whose optimised angles give the LOWEST <H>.
     We never pick by P(opt): that would use the answer to tune the method.

We report P(feasible) and P(optimal) of the chosen run, their ratio to
uniform random guessing, and the same numbers for the plain ramp before
COBYLA (to see how much the optimiser adds).

The seed=42 results for p=1 and p=2 are stored as hardware candidates for
the noisy rehearsal in 3.6a (see docs/DECISIONS.md, 2026-12-01).
Results: results/stage3_tuning.json
"""
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from classical_solver import weighted_interval_dp
from hamiltonian import qubo_hamiltonian
from optimize import exact_probabilities, linear_ramp_x0, run_qaoa_hamiltonian
from qaoa_circuit import build_qaoa_circuit_from_hamiltonian
from qubo import build_time_window_qubo
from time_window_instance import is_feasible_tw, make_time_window_instance

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

N_TARGETS      = 6                      # qubits
INSTANCE_SEEDS = [42, 0, 7, 99, 123]
HARDWARE_SEED  = 42                     # pre-registered hardware instance
P_VALUES       = [1, 2, 3, 4]
DELTA_GRID     = [0.25, 0.5, 0.75, 1.0, 1.5, 2.0]
OUT_PATH       = os.path.join("results", "stage3_tuning.json")


# ---------------------------------------------------------------------------
# Helpers (shared with run_stage3_sweep.py)
# ---------------------------------------------------------------------------

def scaled_hamiltonian(H):
    """Divide H by its largest non-constant |coefficient|. Returns (H_scaled, scale)."""
    not_identity = [i for i, pl in enumerate(H.paulis) if pl.z.any() or pl.x.any()]
    scale = float(np.max(np.abs(H.coeffs[not_identity])))
    return H / scale, scale


def classify_basis_states(inst: dict) -> tuple[np.ndarray, np.ndarray, int]:
    """
    Enumerate all 2^n basis states (index k: bit b of k = qubit b = target b).
    Returns (feasible_mask, optimal_mask, best_reward), with the optimum
    cross-checked against the dynamic-programming solver.
    """
    n = inst["n_targets"]
    feasible = np.zeros(2**n, dtype=bool)
    reward = np.full(2**n, -1, dtype=int)
    for k in range(2**n):
        x = np.array([(k >> b) & 1 for b in range(n)], dtype=int)
        if is_feasible_tw(x, inst):
            feasible[k] = True
            reward[k] = int(inst["rewards"] @ x)
    best_reward = int(reward.max())
    dp_reward, _ = weighted_interval_dp(**inst)
    assert dp_reward == best_reward, "enumeration and DP disagree"
    return feasible, feasible & (reward == best_reward), best_reward


def ramp_only(H_scaled, p: int, delta: float, feasible, optimal) -> dict:
    """P(feas), P(opt) of the plain linear ramp, before any optimisation."""
    qc = build_qaoa_circuit_from_hamiltonian(H_scaled, p)
    P = exact_probabilities(qc, linear_ramp_x0(p, delta))
    return {"p_feasible": float(P[feasible].sum()), "p_optimal": float(P[optimal].sum())}


def tuned_run(H_scaled, n: int, p: int, delta: float, feasible, optimal) -> dict:
    """Linear ramp start, then COBYLA. Exact P(feas), P(opt) at the optimum."""
    res = run_qaoa_hamiltonian(H_scaled, n_qubits=n, p=p, x0=linear_ramp_x0(p, delta))
    P = res["probabilities"]
    return {
        "delta": delta,
        "expectation_value": res["expectation_value"],   # in scaled units
        "p_feasible": float(P[feasible].sum()),
        "p_optimal": float(P[optimal].sum()),
        "optimal_params": res["optimal_params"].tolist(),
    }


# ---------------------------------------------------------------------------
# One instance
# ---------------------------------------------------------------------------

def tune_instance(seed: int) -> dict:
    inst = make_time_window_instance(N_TARGETS, seed=seed)
    n = inst["n_targets"]
    H, scale = scaled_hamiltonian(qubo_hamiltonian(build_time_window_qubo(**inst)))
    feasible, optimal, best_reward = classify_basis_states(inst)

    row = {
        "seed": seed, "optimum": best_reward, "scale": scale,
        "n_conflicts": len(inst["conflicts"]),
        "n_feasible": int(feasible.sum()), "n_optimal": int(optimal.sum()),
        "random": {"p_feasible": float(feasible.mean()), "p_optimal": float(optimal.mean())},
        "qaoa": {},
    }
    print(f"\nseed={seed:<4} optimum={best_reward}  conflicts={row['n_conflicts']}  "
          f"feasible={row['n_feasible']}/{2**n}  optimal={row['n_optimal']}")

    for p in P_VALUES:
        runs = [tuned_run(H, n, p, d, feasible, optimal) for d in DELTA_GRID]
        chosen = min(runs, key=lambda r: r["expectation_value"])        # lowest <H>
        ramp = ramp_only(H, p, chosen["delta"], feasible, optimal)
        row["qaoa"][p] = {"runs": runs, "chosen": chosen, "ramp_only": ramp}
        print(f"  p={p}  delta={chosen['delta']:<5}  <H>={chosen['expectation_value']:7.3f}  "
              f"P(feas)={100 * chosen['p_feasible']:6.2f}%  P(opt)={100 * chosen['p_optimal']:6.2f}%   "
              f"(ramp only: P(opt)={100 * ramp['p_optimal']:6.2f}%)")
    return row


# ---------------------------------------------------------------------------
# Summary
# ---------------------------------------------------------------------------

def print_summary(rows: list[dict]) -> None:
    med = lambda v: float(np.median(v))
    print("\n" + "=" * 86)
    print(f"  MEDIAN ACROSS {len(rows)} INSTANCES  ({N_TARGETS} qubits, exact probabilities, "
          f"delta chosen by lowest <H>)")
    print("=" * 86)
    print(f"{'method':<22} {'P(feas)':>9} {'xRandom':>8} {'P(opt)':>9} {'xRandom':>8}"
          f"   {'ramp-only P(opt)':>16}")
    rf = [r["random"]["p_feasible"] for r in rows]
    ro = [r["random"]["p_optimal"] for r in rows]
    print(f"{'Random uniform':<22} {100 * med(rf):8.2f}% {1:8.2f} {100 * med(ro):8.2f}% {1:8.2f}")
    for p in P_VALUES:
        f = [r["qaoa"][p]["chosen"]["p_feasible"] for r in rows]
        o = [r["qaoa"][p]["chosen"]["p_optimal"] for r in rows]
        ramp = [r["qaoa"][p]["ramp_only"]["p_optimal"] for r in rows]
        # ratios to random are taken per instance, then the median
        xf = med([a / b for a, b in zip(f, rf)])
        xo = med([a / b for a, b in zip(o, ro)])
        print(f"{'QAOA p=' + str(p):<22} {100 * med(f):8.2f}% {xf:8.2f} {100 * med(o):8.2f}% {xo:8.2f}"
              f"   {100 * med(ramp):15.2f}%")
    print(f"{'Classical (DP/OR-Tools)':<22} {100:8.2f}% {'-':>8} {100:8.2f}% {'-':>8}")


def hardware_candidates(rows: list[dict]) -> dict:
    """The seed=42 tuned runs for p=1 and p=2, for the noisy rehearsal in 3.6a."""
    row = next(r for r in rows if r["seed"] == HARDWARE_SEED)
    return {
        "seed": HARDWARE_SEED, "n_targets": N_TARGETS, "scale": row["scale"],
        "random_p_optimal": row["random"]["p_optimal"],
        "random_p_feasible": row["random"]["p_feasible"],
        "candidates": {p: row["qaoa"][p]["chosen"] for p in (1, 2)},
    }


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    t0 = time.time()
    print("=" * 86)
    print(f"  Stage 3.1g - linear-ramp QAOA tuning | {N_TARGETS} qubits | seeds={INSTANCE_SEEDS} "
          f"| p={P_VALUES} | delta grid={DELTA_GRID}")
    print("=" * 86)

    rows = [tune_instance(s) for s in INSTANCE_SEEDS]
    print_summary(rows)
    hw = hardware_candidates(rows)
    print(f"\nHardware candidates (seed={HARDWARE_SEED}): " + ", ".join(
        f"p={p}: delta={c['delta']}, P(opt)={100 * c['p_optimal']:.2f}%"
        for p, c in hw["candidates"].items()))

    os.makedirs("results", exist_ok=True)
    with open(OUT_PATH, "w") as f:
        json.dump({"config": {"n_targets": N_TARGETS, "seeds": INSTANCE_SEEDS,
                              "p_values": P_VALUES, "delta_grid": DELTA_GRID},
                   "instances": rows, "hardware": hw}, f, indent=2)
    print(f"Saved to {OUT_PATH}   (total {time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
