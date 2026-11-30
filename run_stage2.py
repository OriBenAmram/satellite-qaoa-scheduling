"""
Stage 2 runner: satellite scheduling QUBO solved with QAOA on the simulator.

Tuning sweep: p ∈ {1, 2, 3} layers, 4 random starting points per p.
Each (p, x0_seed) combination is deterministic — same seeds always produce
identical output.

Results are saved to results/stage2.json and printed as a comparison table.
"""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from classical_solver import assignment_reward, decode_assignment, ortools_solve
from hamiltonian import qubo_hamiltonian
from optimize import run_qaoa_hamiltonian
from qubo import build_qubo
from satellite_instance import make_instance

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

INSTANCE_SEED = 42
P_VALUES = [1, 2, 3]
X0_SEEDS = [0, 1, 2, 3]   # four starting points per p
SHOTS = 4096


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def bitstring_to_array(bs: str) -> np.ndarray:
    """Qiskit bitstring (qubit n-1 leftmost) → flat binary numpy array."""
    return np.array([int(c) for c in reversed(bs)], dtype=int)


def array_to_bitstring(x: np.ndarray) -> str:
    """Flat binary array → Qiskit bitstring (qubit n-1 leftmost)."""
    return "".join(str(b) for b in reversed(x))


def is_feasible(x: np.ndarray, inst: dict) -> bool:
    """Return True iff flat binary vector x satisfies all scheduling constraints."""
    n_sat, n_tgt = inst["n_satellites"], inst["n_targets"]
    a = x.reshape(n_sat, n_tgt)
    if not np.all(a.sum(axis=1) == 1):        # each satellite assigned exactly once
        return False
    if not np.all(a.sum(axis=0) <= 1):         # each target at most once
        return False
    if np.any(a[~inst["visibility"]] != 0):    # only visible targets
        return False
    for ci, ck in inst["conflicts"]:            # no same-target conflict
        if np.any(a[ci] & a[ck]):
            return False
    return True


def p_optimal(counts: dict, opt_x: np.ndarray, shots: int) -> float:
    """Fraction of shots that produced the classical optimal bitstring."""
    return counts.get(array_to_bitstring(opt_x), 0) / shots


def best_feasible_in_counts(counts: dict, inst: dict) -> tuple[int | None, str | None]:
    """Scan all measured bitstrings and return the highest reward among feasible ones."""
    best_reward, best_bs = None, None
    for bs in counts:
        x = bitstring_to_array(bs)
        if is_feasible(x, inst):
            r = assignment_reward(x, inst["rewards"], inst["n_satellites"], inst["n_targets"])
            if best_reward is None or r > best_reward:
                best_reward, best_bs = r, bs
    return best_reward, best_bs


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inst = make_instance(seed=INSTANCE_SEED)
    Q = build_qubo(**inst)
    H = qubo_hamiltonian(Q)
    n_qubits = inst["n_satellites"] * inst["n_targets"]

    # --- Classical reference ------------------------------------------------
    classical_reward, classical_assignment = ortools_solve(**inst)
    classical_x = classical_assignment.flatten()

    print("=" * 55)
    print("  Satellite Scheduling - Stage 2")
    print("=" * 55)
    print(f"Instance seed : {INSTANCE_SEED}")
    print(f"Satellites    : {inst['n_satellites']}   Targets : {inst['n_targets']}")
    print(f"Classical optimum reward : {int(classical_reward)}")
    print(f"Optimal assignment :\n{classical_assignment}\n")

    # --- QAOA tuning sweep --------------------------------------------------
    print(f"QAOA sweep -- p in {P_VALUES}, {len(X0_SEEDS)} starting points each")
    print(f"{'p':>3}  {'x0_seed':>7}  {'top_feas':>8}  {'best_feas_r':>11}  "
          f"{'<H>':>8}  {'P(opt)':>7}")
    print("-" * 60)

    sweep = []
    for p in P_VALUES:
        for x0_seed in X0_SEEDS:
            rng = np.random.default_rng(x0_seed)
            x0 = rng.uniform(0, np.pi, 2 * p)

            result = run_qaoa_hamiltonian(
                H, n_qubits=n_qubits, p=p, shots=SHOTS, seed=0, x0=x0
            )

            top_x = bitstring_to_array(result["top_bitstring"])
            top_feasible = is_feasible(top_x, inst)
            best_feas_r, best_feas_bs = best_feasible_in_counts(result["counts"], inst)
            p_opt = p_optimal(result["counts"], classical_x, SHOTS)

            entry = {
                "p": p,
                "x0_seed": x0_seed,
                "optimal_params": result["optimal_params"].tolist(),
                "expectation_value": round(result["expectation_value"], 4),
                "top_bitstring": result["top_bitstring"],
                "top_feasible": top_feasible,
                "best_feasible_reward": best_feas_r,
                "best_feasible_bitstring": best_feas_bs,
                "p_optimal_pct": round(100 * p_opt, 2),
            }
            sweep.append(entry)

            best_r_str = str(best_feas_r) if best_feas_r is not None else "none"
            print(f"{p:>3}  {x0_seed:>7}  "
                  f"{'yes' if top_feasible else 'no':>8}  "
                  f"{best_r_str:>11}  "
                  f"{result['expectation_value']:>8.2f}  "
                  f"{100 * p_opt:>6.1f}%")

    # --- Summary ------------------------------------------------------------
    # Best feasible solution found anywhere across all shots in the sweep
    all_feas = [
        (e["best_feasible_reward"], e)
        for e in sweep if e["best_feasible_reward"] is not None
    ]
    if all_feas:
        best_feas_r, best_feas_e = max(all_feas, key=lambda t: t[0])
        gap_pct = round(100 * (classical_reward - best_feas_r) / classical_reward, 1)
    else:
        best_feas_r, best_feas_e, gap_pct = None, None, None

    # Run with lowest expectation value (deepest in QUBO landscape)
    best_ev = min(sweep, key=lambda r: r["expectation_value"])

    print("-" * 60)
    print(f"\n--- Summary ---")
    print(f"Classical optimum  :  reward = {int(classical_reward)}")
    if best_feas_r is not None:
        print(f"Best QAOA feasible :  reward = {best_feas_r}  "
              f"(p={best_feas_e['p']}, x0_seed={best_feas_e['x0_seed']})")
        print(f"Gap to optimum     :  {gap_pct} %")
    else:
        total_shots = SHOTS * len(sweep)
        print(f"Best QAOA feasible :  none found in {total_shots:,} total shots")
        print(f"Gap to optimum     :  N/A")
    print(f"P(opt bitstring)   :  {best_ev['p_optimal_pct']} %  "
          f"(p={best_ev['p']}, x0_seed={best_ev['x0_seed']})")
    print()
    print("Note: p=1..3 QAOA rarely finds feasible solutions on a 12-qubit QUBO.")
    print("Only ~0.6% of all 4096 bitstrings are feasible (24 valid assignments).")
    print("Higher p or a constraint-aware ansatz would improve success rate.")

    # --- Save ---------------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    output = {
        "instance_seed": INSTANCE_SEED,
        "classical": {
            "reward": int(classical_reward),
            "assignment": classical_assignment.tolist(),
        },
        "sweep": sweep,
        "summary": {
            "classical_reward": int(classical_reward),
            "best_feasible_reward": best_feas_r,
            "gap_pct": gap_pct,
            "best_ev_p": best_ev["p"],
            "best_ev_x0_seed": best_ev["x0_seed"],
            "best_ev_p_optimal_pct": best_ev["p_optimal_pct"],
        },
    }
    outpath = os.path.join("results", "stage2.json")
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved  :  {outpath}")


if __name__ == "__main__":
    main()
