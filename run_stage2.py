"""
Stage 2 runner: satellite scheduling QUBO solved with QAOA on the simulator.

Tuning sweep: p in {1, 2, 3} layers, 4 random starting points per p.
Uniform-random baseline: 4096 shots drawn uniformly from {0,1}^12.

Both methods report the same four metrics so the comparison is fair:
  P(feasible)  - fraction of shots that satisfied all constraints
  P(opt)       - fraction of shots that produced ANY optimal-reward solution
  best reward  - highest reward found among feasible shots
  top feasible - whether the single most-measured bitstring is feasible

Results are saved to results/stage2.json and printed as a comparison table.
"""
import json
import os
import sys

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

INSTANCE_SEED = 42
P_VALUES = [1, 2, 3]
X0_SEEDS = [0, 1, 2, 3]       # four starting points per p
BASELINE_SEEDS = [0, 1, 2]    # three independent random baselines
SHOTS = 4096


# ---------------------------------------------------------------------------
# Helpers shared by both QAOA and baseline
# ---------------------------------------------------------------------------

def bitstring_to_array(bs: str) -> np.ndarray:
    """Qiskit bitstring (qubit n-1 leftmost) -> flat binary numpy array."""
    return np.array([int(c) for c in reversed(bs)], dtype=int)


def array_to_bitstring(x: np.ndarray) -> str:
    """Flat binary array -> Qiskit bitstring (qubit n-1 leftmost)."""
    return "".join(str(b) for b in reversed(x))


def is_feasible(x: np.ndarray, inst: dict) -> bool:
    """True iff flat binary vector x satisfies all scheduling constraints."""
    n_sat, n_tgt = inst["n_satellites"], inst["n_targets"]
    a = x.reshape(n_sat, n_tgt)
    if not np.all(a.sum(axis=1) == 1):
        return False
    if not np.all(a.sum(axis=0) <= 1):
        return False
    if np.any(a[~inst["visibility"]] != 0):
        return False
    for ci, ck in inst["conflicts"]:
        if np.any(a[ci] & a[ck]):
            return False
    return True


def metrics_from_counts(counts: dict, inst: dict, opt_reward: int, shots: int) -> dict:
    """
    Compute the four comparison metrics from a {bitstring: count} dict.

    Returns p_feasible_pct, p_optimal_pct, best_feasible_reward, top_feasible.
    P(opt) counts any feasible bitstring whose reward equals opt_reward.
    """
    n_feas = 0
    n_opt = 0
    best_r = None

    for bs, count in counts.items():
        x = bitstring_to_array(bs)
        if is_feasible(x, inst):
            n_feas += count
            r = assignment_reward(x, inst["rewards"], inst["n_satellites"], inst["n_targets"])
            if best_r is None or r > best_r:
                best_r = r
            if r == opt_reward:
                n_opt += count

    top_bs = max(counts, key=counts.get)
    top_feas = is_feasible(bitstring_to_array(top_bs), inst)

    return {
        "p_feasible_pct": round(100 * n_feas / shots, 2),
        "p_optimal_pct": round(100 * n_opt / shots, 2),
        "best_feasible_reward": best_r,
        "top_feasible": top_feas,
    }


# ---------------------------------------------------------------------------
# Random baseline
# ---------------------------------------------------------------------------

def random_baseline(inst: dict, opt_reward: int, shots: int, seed: int) -> dict:
    """
    Sample `shots` bitstrings uniformly at random from {0,1}^n.
    Returns the four comparison metrics plus the seed.
    """
    rng = np.random.default_rng(seed)
    n = inst["n_satellites"] * inst["n_targets"]

    counts = {}
    for _ in range(shots):
        bs = array_to_bitstring(rng.integers(0, 2, size=n))
        counts[bs] = counts.get(bs, 0) + 1

    m = metrics_from_counts(counts, inst, opt_reward, shots)
    return {"method": f"random seed={seed}", "seed": seed, **m}


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    inst = make_instance(seed=INSTANCE_SEED)
    Q = build_qubo(**inst)
    H = qubo_hamiltonian(Q)
    n_qubits = inst["n_satellites"] * inst["n_targets"]

    # Classical reference
    classical_reward, classical_assignment = ortools_solve(**inst)

    print("=" * 60)
    print("  Satellite Scheduling - Stage 2")
    print("=" * 60)
    print(f"Instance seed : {INSTANCE_SEED}")
    print(f"Satellites    : {inst['n_satellites']}   Targets : {inst['n_targets']}")
    print(f"Classical optimum reward : {int(classical_reward)}")
    print(f"Optimal assignment:\n{classical_assignment}\n")

    # --- Random baseline ----------------------------------------------------
    print(f"Random baselines ({SHOTS} shots each, {len(BASELINE_SEEDS)} seeds)")
    baselines = [
        random_baseline(inst, int(classical_reward), SHOTS, s)
        for s in BASELINE_SEEDS
    ]

    # --- QAOA tuning sweep --------------------------------------------------
    print(f"\nQAOA sweep -- p in {P_VALUES}, {len(X0_SEEDS)} starting points each")
    print(f"{'p':>3}  {'x0_s':>4}  {'P(feas)':>8}  {'P(opt)':>7}  "
          f"{'best_r':>6}  {'top_feas':>8}  {'<H>':>8}")
    print("-" * 65)

    sweep = []
    for p in P_VALUES:
        for x0_seed in X0_SEEDS:
            rng = np.random.default_rng(x0_seed)
            x0 = rng.uniform(0, np.pi, 2 * p)

            result = run_qaoa_hamiltonian(
                H, n_qubits=n_qubits, p=p, shots=SHOTS, seed=0, x0=x0
            )

            m = metrics_from_counts(result["counts"], inst, int(classical_reward), SHOTS)

            entry = {
                "method": f"qaoa p={p} x0_seed={x0_seed}",
                "p": p,
                "x0_seed": x0_seed,
                "optimal_params": result["optimal_params"].tolist(),
                "expectation_value": round(result["expectation_value"], 4),
                "top_bitstring": result["top_bitstring"],
                **m,
            }
            sweep.append(entry)

            best_r_s = str(m["best_feasible_reward"]) if m["best_feasible_reward"] is not None else "none"
            print(f"{p:>3}  {x0_seed:>4}  "
                  f"{m['p_feasible_pct']:>7.2f}%  "
                  f"{m['p_optimal_pct']:>6.2f}%  "
                  f"{best_r_s:>6}  "
                  f"{'yes' if m['top_feasible'] else 'no':>8}  "
                  f"{result['expectation_value']:>8.2f}")

    # --- Comparison table ---------------------------------------------------
    # Pick best QAOA run per p (highest best_feasible_reward, then highest p_feasible)
    best_per_p = {}
    for entry in sweep:
        p = entry["p"]
        cur = best_per_p.get(p)
        r = entry["best_feasible_reward"] or -1
        cur_r = cur["best_feasible_reward"] or -1 if cur else -999
        if cur is None or r > cur_r or (r == cur_r and entry["p_feasible_pct"] > cur["p_feasible_pct"]):
            best_per_p[p] = entry

    print("\n" + "=" * 72)
    print("  Comparison: uniform random baseline vs QAOA vs classical")
    print("=" * 72)
    hdr = f"{'Method':<28}  {'P(feas)':>8}  {'P(opt)':>7}  {'Best r':>6}  {'Top feas?':>9}"
    print(hdr)
    print("-" * 72)

    for b in baselines:
        best_r_s = str(b["best_feasible_reward"]) if b["best_feasible_reward"] is not None else "none"
        print(f"{'Random uniform (seed=' + str(b['seed']) + ')':<28}  "
              f"{b['p_feasible_pct']:>7.2f}%  "
              f"{b['p_optimal_pct']:>6.2f}%  "
              f"{best_r_s:>6}  "
              f"{'yes' if b['top_feasible'] else 'no':>9}")

    print("-" * 72)

    for p in P_VALUES:
        e = best_per_p[p]
        best_r_s = str(e["best_feasible_reward"]) if e["best_feasible_reward"] is not None else "none"
        label = f"QAOA p={p} (best: x0_seed={e['x0_seed']})"
        print(f"{label:<28}  "
              f"{e['p_feasible_pct']:>7.2f}%  "
              f"{e['p_optimal_pct']:>6.2f}%  "
              f"{best_r_s:>6}  "
              f"{'yes' if e['top_feasible'] else 'no':>9}")

    print("-" * 72)
    print(f"{'Classical (OR-Tools)':<28}  "
          f"{'100.00%':>8}  {'100.00%':>7}  "
          f"{int(classical_reward):>6}  {'yes':>9}")
    print("=" * 72)

    # --- Save ---------------------------------------------------------------
    os.makedirs("results", exist_ok=True)
    output = {
        "instance_seed": INSTANCE_SEED,
        "classical": {
            "reward": int(classical_reward),
            "assignment": classical_assignment.tolist(),
        },
        "baselines": baselines,
        "sweep": sweep,
    }
    outpath = os.path.join("results", "stage2.json")
    with open(outpath, "w") as f:
        json.dump(output, f, indent=2)
    print(f"\nResults saved  :  {outpath}")


if __name__ == "__main__":
    main()
